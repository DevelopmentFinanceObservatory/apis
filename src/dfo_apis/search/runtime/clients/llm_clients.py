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


# Lazy singletons, built on first call to generate_structured: the served calls' client, and
# the client of detached calls (`detached`) with its pools.
CLIENT = None


DETACHED_CLIENT = None


# Memo hits report zero usage because they skip Gemini. Live calls return None
# when Gemini omits usage metadata.
MEMO_HIT_USAGE: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


# The usage key counting the model calls a request sent whose tokens it cannot count.
UNCOUNTED_CALLS = "uncounted_calls"


def sum_usage(a: dict | None, b: dict | None) -> dict | None:
    """Sum two LLM usage dicts key by key, over every key present, in the order they
    first appear: the Gemini counts, ``jev_input_tokens`` and ``jev_output_tokens`` from a
    Jev call, ``decision_input_tokens`` and ``decision_output_tokens`` from a decision
    model call, and ``uncounted_calls``. Return `None` when both are `None`."""
    if a is None:
        return b
    if b is None:
        return a
    return {key: a.get(key, 0) + b.get(key, 0) for key in a | b}


# Follower wait limit. HttpOptions.timeout is per phase, so a stalled
# connection can outlast it. This overall wait uses the same configured bound.
LLM_WAITER_DEADLINE_EXCEEDED_DETAIL = (
    "the Gemini structured-output call exceeded SEARCH_LLM_TIMEOUT_S"
)


# Followers receive this generic error when the leader fails.
# The leader's detail belongs to its caller.
LLM_MEMO_LEADER_FAILED_DETAIL = "the shared in-flight Gemini structured-output call failed"


class SentCall:
    """What became of one Gemini call before its answer: whether it was sent, and whether its
    request's spend scope refused it. The client makes one attempt per call and follows no
    redirect (`build_client`), so a call sends one request. `sent` counts the call's requests
    that began to send their headers (`sent.SentRequests`), which `LoopLocalTransport` traces."""

    def __init__(self) -> None:
        # The request's spend scope refused the call's reservation, so it was never sent.
        self.spend_refused = False
        self.sent = SentRequests()

    @property
    def headers_sent(self) -> bool:
        """Whether a request of the call began to send its headers, so it may have billed."""
        return self.sent.count > 0


SENT_CALL: ContextVar[SentCall | None] = ContextVar("llm_sent_call", default=None)


class LoopLocalTransport(httpx.AsyncBaseTransport):
    """Keep one ``max_connections`` pool per event loop.

    Connections belong to their creating loop, so calls on different loops
    need separate pools (`loop_local.LoopLocal`).
    HTTP/1.1 uses one request per connection, so the limit bounds each
    loop's concurrent Gemini requests. Pool waits use the request timeout.
    """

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

    Passing an async httpx client selects google-genai's httpx path, avoiding
    aiohttp's 1-10 second retry. Passing the client itself also prevents
    google-genai from wrapping the shared transport in extra clients whose
    finalisers can close its loop's pool and exceed the connection cap.

    ``HttpOptions.timeout`` is converted from milliseconds to seconds and
    bounds connect, read, write, and pool waits. Saturated pools raise
    ``httpx.PoolTimeout``, translated to ``LLMInfraError`` by the caller.
    ``max_connections`` caps each event loop's pool.

    ``api_version`` names ``v1beta``: google-genai defaults to ``v1``, which lacks the
    ``gemini-flash-latest`` and ``gemini-flash-lite-latest`` aliases the engine accepts.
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
    # HttpOptions.timeout uses milliseconds. Convert the seconds-based setting here.
    return genai.Client(
        api_key=api_key,
        http_options=HttpOptions(
            api_version="v1beta",
            timeout=int(config.settings().llm_timeout_s * 1000),
            httpx_async_client=async_client,
        ),
    )


def http_client(*, max_connections: int) -> httpx.AsyncClient:
    """The httpx client `build_client` passes to google-genai. It follows no redirect, so
    one reservation covers the one request a call sends (`SentCall`)."""
    return httpx.AsyncClient(
        transport=LoopLocalTransport(max_connections=max_connections),
        # Every request includes HttpOptions.timeout.
        timeout=None,
        follow_redirects=False,
    )


def get_client() -> genai.Client:
    """Return (or build) the singleton genai.Client of served calls, with
    ``llm_max_concurrency`` connections per event loop.

    Raises LLMInfraError only when a live call is attempted and GEMINI_API_KEY
    is absent. Tests use FakeLLM instead, bypassing this path.
    """
    global CLIENT
    if CLIENT is None:
        CLIENT = build_client(
            _required_api_key(), max_connections=config.settings().llm_max_concurrency
        )
    return CLIENT


def get_detached_client() -> genai.Client:
    """Return (or build) the singleton genai.Client of detached calls, with
    ``jev_shadow_max_inflight`` connections per event loop."""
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


# Shared by temperature and thinking-config selection for Gemini 3.5+ models.
_GEMINI_3_5_PLUS_ALIASES = ("gemini-flash-latest", "gemini-flash-lite-latest")


def _is_gemini_3_5_plus(model: str) -> bool:
    """True for Gemini 3.5, 3.6, and later (and the -latest aliases)."""
    if model in _GEMINI_3_5_PLUS_ALIASES:
        return True
    match = _GEMINI_3_MINOR_RE.match(model)
    return match is not None and int(match.group(1)) >= 5


def temperature_for_model(model: str) -> float | None:
    """Return the pinned temperature, or ``None`` to omit it.

    Gemini 3.5+ models and their latest aliases disregard temperature,
    ``top_p``, and ``top_k``. Future models may reject them. Older models
    use the pinned ``0.0`` temperature.
    """
    if _is_gemini_3_5_plus(model):
        return None
    return 0.0


# Maps the llm_thinking_level setting's validated lowercase strings to the ThinkingLevel
# enum member name, so thinking_config_for_model's override branches can getattr
# into the lazily-imported enum without a second mapping at each call site.
_THINKING_LEVEL_NAMES = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH"}


# Bind and the stated-words read default to minimal. An instance-level or
# config override takes precedence in for_stage().
STAGE_THINKING_LEVELS: dict[str, str | None] = {
    "bind": "minimal",
    "stated_words": "minimal",
}

type Stage = Literal["query_read", "bind", "stated_words"]
"""The answer stages that call Gemini through `generate_structured_async`, each wrapping its
client in `for_stage`."""

STAGE_OUTPUT_TOKENS: dict[Stage, int] = {
    "query_read": 8_192,
    "bind": 16_384,
    "stated_words": 1_024,
}
"""The `max_output_tokens` each stage's call is sent with under a metered spend scope, thinking
and answer together: eight times the largest output the stage was seen to give, rounded up
to a power of two, and at least 1,024. The parser fallback's largest of 130 live calls was
861 tokens (719 of them thinking); bind's largest finished answer in the bank was 2,044
tokens and the stated-words read's 112."""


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
    """Build a model-specific ``ThinkingConfig``, or return ``None``.

    Gemini 3.5+ defaults to ``LOW``. Older Gemini 3 and unknown Gemini models
    default to ``MINIMAL``. Latest aliases use the same generation check.
    Gemini 2.5 uses ``thinking_budget=0``. Gemma and non-Gemini models omit
    thinking config. A level override applies to branches that set
    ``thinking_level`` because budget and level are mutually exclusive.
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
        # Unknown gemini-* models use a forward-compatible default.
        return ThinkingConfig(thinking_level=_level(ThinkingLevel.MINIMAL))
    return None


def parse[SchemaT: BaseModel](
    text: str | bytes | None, schema: type[SchemaT], *, model: str, usage: dict | None
) -> SchemaT:
    """Validate the model's `text` against `schema`, the one parse every holder of a call
    runs: the live caller, a memo leader, its followers and a memo hit.

    Raises `LLMOutputRefused` with `usage` when every validation error is of type
    `SCHEMA_REFUSAL`. Empty or unparsable text, a missing field, a wrong type, or a value
    past a length limit raises `LLMOutputInvalid` with `usage`."""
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
    """Structural interface for injected LLM clients and test doubles."""

    async def generate_structured(
        self,
        *,
        prompt: str,
        system: str,
        schema: type[SchemaT],
    ) -> tuple[SchemaT, dict | None]: ...


class SpentUsage:
    """The token usage of each model call made inside `recording_llm_usage`."""

    def __init__(self) -> None:
        self.calls: list[dict] = []


_SPENT: ContextVar[SpentUsage | None] = ContextVar("llm_spent_usage", default=None)


@contextmanager
def recording_llm_usage() -> Generator[SpentUsage]:
    """Collect, for the body of the `with` block and the tasks it starts, the usage of every
    call `generate_structured_async` makes, a refused answer's included. An enclosing record
    gains them when the block closes."""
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
    """Keep the usage of every call in the body of the `with` block out of the enclosing
    `recording_llm_usage` record: the calls of a detached comparison are not the answer's."""
    token = _SPENT.set(None)
    try:
        yield
    finally:
        _SPENT.reset(token)


def note_spent_usage(usage: dict | None) -> None:
    """Add `usage`, that of a call whose answer no result includes, to the enclosing
    `recording_llm_usage` record, if any."""
    record = _SPENT.get()
    if record is not None and usage is not None:
        record.calls.append(usage)


class Sampled[T](NamedTuple):
    """One structured-output answer (`generate_structured_async`): the answer and its usage."""

    answer: T
    usage: dict | None


def served[SchemaT: BaseModel](
    value: bytes, schema: type[SchemaT], *, model: str
) -> Sampled[SchemaT]:
    """The answer in a memo value, the model's text, for a caller that did not make any
    call: its text parsed, with zero usage. A refusal reaches that caller as
    `LLMOutputRefused` with zero usage."""
    answer = parse(value, schema, model=model, usage=dict(MEMO_HIT_USAGE))
    return Sampled(answer, dict(MEMO_HIT_USAGE))


# The loop keeps weak task refs. This set retains leaders serving followers after cancellation.
INFLIGHT_LEADERS: set[asyncio.Task] = set()


def forget_leader(task: asyncio.Task) -> None:
    """Drop the leader reference and consume an exception with no awaiter.

    This prevents asyncio's unretrieved-exception warning for a leader that
    outlives its caller. Cancelled orphan tasks do not need any exception retrieval.
    """
    INFLIGHT_LEADERS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.info("LLM memo leader call failed with no awaiter left: %s", exc)


# The startup key check's whole models.get, connect to last byte. HttpOptions.timeout bounds
# each phase of a request alone, so the bound is set around the call.
WARM_TIMEOUT_S = 10.0


# The client errors that reject the key or the model outright: 400 INVALID_ARGUMENT for an
# invalid key, 401 and 403 for credentials Gemini refuses, 404 for an unknown model.
WARM_REJECTION_CODES = frozenset({400, 401, 403, 404})


# LLMMemo stores the model's text by `memo_key`. ResponseCache supplies the byte limits, TTL, and single-flight
# behaviour.
LLMMemo = ResponseCache


def build_memo() -> LLMMemo | None:
    """Build a configured memo, or return ``None`` when max bytes is ``0``.

    Construct ``LLMMemo`` directly to set custom bounds.
    """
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
    """SHA-256 of `schema`'s JSON schema, computed once per class."""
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
    """Hash the resolved model, prompt, schema, generation config and spend policy.

    `config` is the configuration the call is sent with, so a metered call's output-token
    cap enters it. A metered call's key also names its policy, so a metered and an unmetered
    call never share a flight or an entry. An unmetered key has no policy field.

    The config dump excludes ``response_schema``. The schema enters as its
    qualified name and a hash of its JSON schema, so a field added without a
    rename moves the key. Other config fields, including the system
    instruction, temperature, thinking config, and seed, enter the key.
    A floating model alias keeps its key until the memo entry expires.

    ASCII-escaped JSON keys any prompt, a lone surrogate included, though the
    request models refuse one in every text a prompt is built from.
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
    """The two clients of an `LLM` built with its api key, the served calls' and the
    detached calls', each built on first use with the pool size its singleton has. Clones of
    the `LLM` have this same object, so they share both clients."""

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
