from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

import dfo_apis.search.runtime.config as config
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.sent import SentRequests
from dfo_apis.search.runtime.errors import (
    SCHEMA_REFUSAL,
    LLMInfraError,
    LLMOutputInvalid,
    LLMOutputRefused,
)
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

if TYPE_CHECKING:
    from google import genai
    from google.genai.types import GenerateContentConfig, ThinkingConfig


SchemaT = TypeVar("SchemaT", bound=BaseModel)


logger = logging.getLogger(__name__)


CLIENT = None


DETACHED_CLIENT = None


# Memo hits report zero usage; live calls return None when Gemini omits usage.
MEMO_HIT_USAGE: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


# Counts calls sent whose tokens cannot be counted.
UNCOUNTED_CALLS = "uncounted_calls"


def sum_usage(a: dict | None, b: dict | None) -> dict | None:
    """Sum two usage dicts key by key; None when both are None."""
    if a is None:
        return b
    if b is None:
        return a
    return {key: a.get(key, 0) + b.get(key, 0) for key in a | b}


# `HttpOptions.timeout` applies per phase, so followers need an overall bound.
LLM_WAITER_DEADLINE_EXCEEDED_DETAIL = (
    "the Gemini structured-output call exceeded SEARCH_LLM_TIMEOUT_S"
)


# The leader's error detail belongs to its caller.
LLM_MEMO_LEADER_FAILED_DETAIL = "the shared in-flight Gemini structured-output call failed"


class SentCall:
    """Whether a Gemini call was sent or refused. One call sends one request: one attempt and no
    redirects.
    """

    def __init__(self) -> None:
        self.spend_refused = False
        self.sent = SentRequests()

    @property
    def headers_sent(self) -> bool:
        """Whether the call may have billed."""
        return self.sent.count > 0


SENT_CALL: ContextVar[SentCall | None] = ContextVar("llm_sent_call", default=None)


class LoopLocalTransport(httpx.AsyncBaseTransport):
    """One `max_connections` pool per event loop, since connections belong to their loop."""

    def __init__(self, *, max_connections: int) -> None:
        self._limits = httpx.Limits(
            max_connections=max_connections, max_keepalive_connections=max_connections
        )
        self._pools: LoopLocal[httpx.AsyncHTTPTransport] = LoopLocal()

    def _pool(self) -> httpx.AsyncHTTPTransport:
        return self._pools.get(lambda: httpx.AsyncHTTPTransport(limits=self._limits))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if (call := SENT_CALL.get()) is not None:
            call.sent.attach(request.extensions)
        request.headers.update(outbound_trace_headers())
        return await self._pool().handle_async_request(request)

    async def aclose(self) -> None:
        pool = self._pools.pop()
        if pool is not None:
            await pool.aclose()


def build_client(api_key: str, *, max_connections: int) -> genai.Client:
    """Build a Gemini client using one-attempt httpx requests.

    An httpx client avoids aiohttp's 1 to 10 second retry, and passing it stops google-genai's
    wrapper finalisers closing the shared pool. `api_version` is `v1beta` because `v1` lacks the
    `-latest` aliases.
    """
    try:
        from google import genai
        from google.genai.types import HttpOptions
    except ImportError as exc:
        raise LLMInfraError(
            "search.engine requires the 'engine' extra. "
            "Install with: uv sync --extra engine (or pip install 'search[engine]')."
        ) from exc
    async_client = http_client(max_connections=max_connections)
    # `HttpOptions.timeout` is in milliseconds.
    return genai.Client(
        api_key=api_key,
        http_options=HttpOptions(
            api_version="v1beta",
            timeout=int(config.settings().llm_timeout_s * 1000),
            httpx_async_client=async_client,
        ),
    )


def http_client(*, max_connections: int) -> httpx.AsyncClient:
    """No redirects, so one reservation covers the one request a call sends."""
    return httpx.AsyncClient(
        transport=LoopLocalTransport(max_connections=max_connections),
        timeout=None,
        follow_redirects=False,
    )


def get_client() -> genai.Client:
    """The client of served calls.

    Raises:
        LLMInfraError: `GEMINI_API_KEY` is absent.
    """
    global CLIENT
    if CLIENT is None:
        CLIENT = build_client(
            _required_api_key(), max_connections=config.settings().llm_max_concurrency
        )
    return CLIENT


def get_detached_client() -> genai.Client:
    global DETACHED_CLIENT
    if DETACHED_CLIENT is None:
        DETACHED_CLIENT = build_client(
            _required_api_key(), max_connections=config.settings().jev_shadow_max_inflight
        )
    return DETACHED_CLIENT


def _required_api_key() -> str:
    api_key = config.settings().gemini_api_key
    if not api_key:
        raise LLMInfraError(
            "GEMINI_API_KEY is required for live LLM calls. "
            "Set the environment variable or use FakeLLM in tests."
        )
    return api_key


_GEMINI_3_MINOR_RE = re.compile(r"^gemini-3\.(\d+)")


_GEMINI_3_5_PLUS_ALIASES = ("gemini-flash-latest", "gemini-flash-lite-latest")


def _is_gemini_3_5_plus(model: str) -> bool:
    if model in _GEMINI_3_5_PLUS_ALIASES:
        return True
    match = _GEMINI_3_MINOR_RE.match(model)
    return match is not None and int(match.group(1)) >= 5


def temperature_for_model(model: str) -> float | None:
    """The pinned temperature, or None for Gemini 3.5+, which disregards it and may come to reject
    it.
    """
    if _is_gemini_3_5_plus(model):
        return None
    return 0.0


_THINKING_LEVEL_NAMES = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH"}


# An instance or config level overrides these.
STAGE_THINKING_LEVELS: dict[str, str | None] = {
    "bind": "minimal",
    "stated_words": "minimal",
}

type Stage = Literal["query_read", "bind", "stated_words"]
STAGE_OUTPUT_TOKENS: dict[Stage, int] = {
    "query_read": 8_192,
    "bind": 16_384,
    "stated_words": 1_024,
}
"""Output cap per stage under a metered scope, thinking included: eight times the largest output
observed, rounded up to a power of two.
"""


def validate_stage_thinking_levels() -> None:
    for stage_name, stage_level in STAGE_THINKING_LEVELS.items():
        if stage_level is not None and stage_level not in _THINKING_LEVEL_NAMES:
            raise ValueError(
                f"STAGE_THINKING_LEVELS[{stage_name!r}] = {stage_level!r} is not a valid "
                f"thinking level; must be one of {sorted(_THINKING_LEVEL_NAMES)} or None"
            )


def thinking_config_for_model(
    model: str, level_override: str | None = None
) -> ThinkingConfig | None:
    """The model's `ThinkingConfig`, or None. Gemini 2.5 takes a budget instead of a level, and the
    two are mutually exclusive.
    """
    from google.genai.types import ThinkingConfig, ThinkingLevel

    def _level(default: ThinkingLevel) -> ThinkingLevel:
        if level_override is None:
            return default
        return getattr(ThinkingLevel, _THINKING_LEVEL_NAMES[level_override])

    if _is_gemini_3_5_plus(model):
        return ThinkingConfig(thinking_level=_level(ThinkingLevel.LOW))
    if "gemini-3" in model:
        return ThinkingConfig(thinking_level=_level(ThinkingLevel.MINIMAL))
    if "gemini-2.5" in model:
        return ThinkingConfig(thinking_budget=0, include_thoughts=False)
    if "gemma" in model:
        return None
    if "gemini" in model:
        return ThinkingConfig(thinking_level=_level(ThinkingLevel.MINIMAL))
    return None


def parse[SchemaT: BaseModel](
    text: str | bytes | None, schema: type[SchemaT], *, model: str, usage: dict | None
) -> SchemaT:
    """Validate the model's `text`, the one parse every holder of a call runs.

    Raises:
        LLMOutputRefused: every error is a deliberate schema refusal.
        LLMOutputInvalid: any other unreadable answer.
    """
    detail = f"LLM output failed schema validation (model={model!r}, schema={schema.__name__!r})"
    if not text:
        raise LLMOutputInvalid(detail, usage=usage)
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        if all(error["type"] == SCHEMA_REFUSAL for error in exc.errors()):
            raise LLMOutputRefused(detail, usage=usage) from exc
        raise LLMOutputInvalid(detail, usage=usage) from exc


class SupportsLLM(Protocol):
    async def generate_structured(
        self,
        *,
        prompt: str,
        system: str,
        schema: type[SchemaT],
    ) -> tuple[SchemaT, dict | None]: ...


class SpentUsage:
    def __init__(self) -> None:
        self.calls: list[dict] = []


_SPENT: ContextVar[SpentUsage | None] = ContextVar("llm_spent_usage", default=None)


@contextmanager
def recording_llm_usage() -> Generator[SpentUsage]:
    """Collect the usage of every model call in the block and the tasks it starts."""
    outer = _SPENT.get()
    record = SpentUsage()
    token = _SPENT.set(record)
    try:
        yield record
    finally:
        _SPENT.reset(token)
        if outer is not None:
            outer.calls.extend(record.calls)


@contextmanager
def unrecorded_llm_usage() -> Generator[None]:
    """Keep a detached comparison's usage out of the answer's record."""
    token = _SPENT.set(None)
    try:
        yield
    finally:
        _SPENT.reset(token)


def note_spent_usage(usage: dict | None) -> None:
    """Record the usage of a call whose answer no result includes."""
    record = _SPENT.get()
    if record is not None and usage is not None:
        record.calls.append(usage)


class Sampled[T](NamedTuple):
    answer: T
    usage: dict | None


def served[SchemaT: BaseModel](
    value: bytes, schema: type[SchemaT], *, model: str
) -> Sampled[SchemaT]:
    """The answer in a memo value, with zero usage."""
    answer = parse(value, schema, model=model, usage=dict(MEMO_HIT_USAGE))
    return Sampled(answer, dict(MEMO_HIT_USAGE))


# The loop keeps only weak task references.
INFLIGHT_LEADERS: set[asyncio.Task] = set()


def forget_leader(task: asyncio.Task) -> None:
    """Drop the leader and consume its exception, so asyncio does not warn that it was never
    retrieved.
    """
    INFLIGHT_LEADERS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.info("LLM memo leader call failed with no awaiter left: %s", exc)


# `HttpOptions.timeout` bounds each phase alone, so the whole check is bounded around the call.
WARM_TIMEOUT_S = 10.0


# The errors that reject the key or model outright.
WARM_REJECTION_CODES = frozenset({400, 401, 403, 404})


LLMMemo = ResponseCache


def build_memo() -> LLMMemo | None:
    """A configured memo, or None when max bytes is 0."""
    max_bytes = config.settings().llm_memo_max_bytes
    if max_bytes == 0:
        return None
    return LLMMemo(
        max_bytes=max_bytes,
        max_entry_bytes=config.settings().llm_memo_max_entry_bytes,
        ttl_s=config.settings().llm_memo_ttl_s,
    )


@functools.cache
def schema_digest(schema: type[BaseModel]) -> str:
    canonical = json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def memo_key(
    *,
    model: str,
    prompt: str,
    schema: type[BaseModel],
    config: GenerateContentConfig,
    metered: bool = False,
) -> str:
    """Hash everything that decides the answer, plus the metering policy.

    The schema enters as its name and JSON schema hash, so a field added without a rename moves the
    key. ASCII escaping keys a lone surrogate.
    """
    document = {
        "model": model,
        "prompt": prompt,
        "schema": f"{schema.__module__}.{schema.__qualname__}",
        "schema_fields": schema_digest(schema),
        "config": config.model_dump(mode="json", exclude={"response_schema"}),
    }
    if metered:
        document["spend"] = "metered"
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return "llm_" + hashlib.sha256(canonical).hexdigest()


class ApiKeyClients:
    """The served and detached clients of an `LLM` built with an api key, shared with its clones."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @functools.cached_property
    def served(self) -> genai.Client:
        return build_client(self._api_key, max_connections=config.settings().llm_max_concurrency)

    @functools.cached_property
    def detached(self) -> genai.Client:
        return build_client(
            self._api_key, max_connections=config.settings().jev_shadow_max_inflight
        )
