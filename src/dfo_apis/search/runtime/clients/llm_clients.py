from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import re
import struct
import time
from collections.abc import Callable, Coroutine, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

import dfo_apis.search.runtime.config as config
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.sent import SentRequests
from dfo_apis.search.runtime.errors import LLMInfraError, LLMOutputRefused
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

if TYPE_CHECKING:
    from google import genai
    from google.genai.types import GenerateContentConfig, ThinkingConfig


SchemaT = TypeVar("SchemaT", bound=BaseModel)


logger = logging.getLogger(__name__)


# Lazy singletons, built on first call to generate_structured: the served calls' client, and
# the client of detached calls (`detached`) with its pools.
CLIENT = None


DETACHED_CLIENT = None


# Memo and extraction-store hits report zero usage because they skip Gemini. Live calls return None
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


class CallTiming:
    """When the memo-writing call using this record (`_lead`) left the connection pool's
    queue: the first httpcore trace event of its latest request (`LoopLocalTransport`).
    The client makes one attempt per call and follows no redirect (`build_client`), so a call
    sends one request. A connection it opens counts, its handshake included, since a fresh
    call pays it too. `sent` counts the call's requests that began to send their headers
    (`sent.SentRequests`)."""

    def __init__(self) -> None:
        self.sent_at: float | None = None
        # The request's spend scope refused the call's reservation, so it was never sent.
        self.spend_refused = False
        self.sent = SentRequests(then=self._first_event)

    @property
    def headers_sent(self) -> bool:
        """Whether a request of the call began to send its headers, so it may have billed."""
        return self.sent.count > 0

    async def _first_event(self, _event: str, _info: dict[str, Any]) -> None:
        if self.sent_at is None:
            self.sent_at = asyncio.get_running_loop().time()


CALL_TIMING: ContextVar[CallTiming | None] = ContextVar("llm_call_timing", default=None)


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
        timing = CALL_TIMING.get()
        if timing is not None and timing.sent.attach(request.extensions):
            # httpcore traces a request only once the pool has handed it a connection, so the
            # first event ends the pool wait.
            timing.sent_at = None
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
    one reservation covers the one request a call sends (`CallTiming`)."""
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


# Extract keeps the instance's resolved level. Bind, the quantity read, the stated-words read
# and the exclusion read default to minimal. An instance-level or config override takes
# precedence in for_stage().
STAGE_THINKING_LEVELS: dict[str, str | None] = {
    "extract": None,
    "bind": "minimal",
    "quantity": "minimal",
    "stated_words": "minimal",
    "exclusion_read": "minimal",
}


def validate_stage_thinking_levels() -> None:
    for stage_name, stage_level in STAGE_THINKING_LEVELS.items():
        if stage_level is not None and stage_level not in _THINKING_LEVEL_NAMES:
            raise ValueError(
                f"STAGE_THINKING_LEVELS[{stage_name!r}] = {stage_level!r} is not a valid "
                f"thinking level; must be one of {sorted(_THINKING_LEVEL_NAMES)} or None"
            )


class SecondSampleCut(Exception):
    """A second sample still running once its first was read and it reached the earlier of
    its deadlines: `llm_second_sample_settle_s` after that read, widened by a memo-served
    first's live time, or `llm_timeout_s` from its start (`Agreement.read_first`).
    Its read is not judged."""


# How a read's two samples ended (`Ended`): judged `agreed` or `disagreed`, or unjudged, the
# second `cut` (past the settle bound or its model deadline once its first was read, or
# cancelled with its request) or `failed` (a model error or refusal, an extraction-store
# write that failed, or a defect).
type Outcome = Literal["agreed", "disagreed", "cut", "failed"]


@dataclass(frozen=True, slots=True)
class Ended:
    """How a read's second sample ended, recorded once by its task (`Agreement`):
    the outcome, what the second sample cost, and the exception a defect raised, set only
    with outcome `failed`."""

    outcome: Outcome
    usage: dict | None
    defect: Exception | None = None


def _cut(usage: dict | None = None) -> Ended:
    """The end of a second sample cancelled or cut, a fresh value each time: `usage` where
    it is known, else one uncounted call, its request sent and no response reporting its
    tokens."""
    return Ended("cut", usage if usage is not None else {UNCOUNTED_CALLS: 1})


class Agreement:
    """The second sample of a read (`two_samples`) and how it ended (`ended`).

    Its task runs the call under a deadline, `llm_timeout_s` from its start or earlier, the
    cut `read_first` sets once the first sample is read; either reschedules the task's
    `asyncio.timeout`, so the cut stops the call wherever it is. Once the call answers and
    the first is read, the task judges the second against the first (`read_first`'s judge,
    which writes an agreed read to the extraction store). It returns how the read ended
    (`Ended`) and raises nothing but its cancellation, so each ending is classified, judged
    and logged once, by the task:

    - Once the first is read, either deadline cuts the sample (`SecondSampleCut`) and logs
      one info line naming `stage`, the deadline and the time it allowed. Before then the
      model's deadline is a model failure (`LLMInfraError`), as a memo follower's is.
    - A model failure or refusal (`LLMInfraError`, `LLMOutputRefused`) is `failed` and logs
      a warning naming `stage`.
    - A judge whose extraction-store write fails (`OSError`) is `failed` and logs an error
      naming `stage`.
    - Any other exception, from the call or the judge, is a defect: `failed` with the
      exception kept (`Ended.defect`), logged once at error with its traceback and `stage`.
      Inside a request the reading is unjudged and the answer intact. A caller outside one
      has it raised (`two_samples`)."""

    def __init__(
        self, call: Callable[[], Coroutine[Any, Any, Sampled[Any]]], *, stage: str
    ) -> None:
        self.stage = stage
        self._model_at: float | None = None
        self._cut_at: float | None = None
        # When the first sample was read (`read_first`).
        self._read_at: float | None = None
        self._scope: asyncio.Timeout | None = None
        # Whether the call was made, and its answer once it came (`_ending`).
        self._called = False
        self._answer: Sampled[Any] | None = None
        # The judge of the second's answer, set with the cut when the first is read.
        self._judge: asyncio.Future[Callable[[Any], bool]] = (
            asyncio.get_running_loop().create_future()
        )
        self.task: asyncio.Task[Ended] = asyncio.create_task(self._run(call))

    def _when(self) -> float | None:
        ends = [at for at in (self._model_at, self._cut_at) if at is not None]
        return min(ends, default=None)

    def _clamped(self) -> None:
        """Keep the cut no later than the model's deadline."""
        if self._cut_at is not None and self._model_at is not None:
            self._cut_at = min(self._cut_at, self._model_at)

    def read_first(self, judge: Callable[[Any], bool], *, delay_s: float) -> None:
        """Take the first sample's `judge` of the second's answer and end the sample
        `delay_s` from now, or at the model's deadline if that comes first. A sample
        already ending, or ended, keeps its end."""
        self._read_at = asyncio.get_running_loop().time()
        self._cut_at = self._read_at + delay_s
        self._clamped()
        if self._scope is not None and not self._scope.expired():
            self._scope.reschedule(self._when())
        self._judge.set_result(judge)

    async def ended(self) -> Ended:
        """How the sample ended, awaiting its task (`ending`). Cancelling this await leaves
        the task running for its holder to close (`SecondSamples.aclose`)."""
        if not self.task.done():
            await asyncio.wait([self.task])
        return self.ending()

    def ending(self) -> Ended:
        """How the finished sample ended. A cancelled one is `cut`, costing what its answer
        reports where it had answered, one uncounted call where it had called the model,
        and nothing where it was cancelled before it called."""
        if not self.task.cancelled():
            return self.task.result()
        if self._answer is not None:
            return Ended("cut", self._answer.usage)
        return _cut() if self._called else Ended("cut", None)

    async def _run(self, call: Callable[[], Coroutine[Any, Any, Sampled[Any]]]) -> Ended:
        try:
            second = await self._sample(call)
        except SecondSampleCut:
            return _cut()
        except (LLMInfraError, LLMOutputRefused) as exc:
            logger.warning(
                "%s: second sample failed; the read is unjudged",
                self.stage,
                exc_info=exc,
                extra={JSON_FIELDS_ATTR: {"stage": self.stage}},
            )
            refused = exc.usage if isinstance(exc, LLMOutputRefused) else None
            return Ended("failed", refused or {UNCOUNTED_CALLS: 1})
        except Exception as defect:
            return self._defect(defect, usage={UNCOUNTED_CALLS: 1})
        self._answer = second
        judge = await self._judge
        try:
            agreed = judge(second.answer)
        except OSError:
            logger.exception(
                "%s: storing the agreed read failed; the read is unjudged",
                self.stage,
                extra={JSON_FIELDS_ATTR: {"stage": self.stage}},
            )
            return Ended("failed", second.usage)
        except Exception as defect:
            return self._defect(defect, usage=second.usage)
        return Ended("agreed" if agreed else "disagreed", second.usage)

    def _defect(self, defect: Exception, *, usage: dict | None) -> Ended:
        logger.error(
            "%s: second sample raised a defect; the read is unjudged",
            self.stage,
            exc_info=defect,
            extra={JSON_FIELDS_ATTR: {"stage": self.stage}},
        )
        return Ended("failed", usage, defect=defect)

    async def _sample(self, call: Callable[[], Coroutine[Any, Any, Sampled[Any]]]) -> Sampled[Any]:
        """`call()` within this deadline. Cancelling a memo leader's caller releases its
        lease, and the memo then cancels the live call (`_lead`). The coroutine is made
        here, so a task cancelled before it starts leaves none unawaited."""
        self._model_at = asyncio.get_running_loop().time() + config.settings().llm_timeout_s
        self._clamped()
        self._called = True
        fired_at: float | None = None
        try:
            async with asyncio.timeout_at(self._when()) as scope:
                self._scope = scope
                try:
                    return await call()
                finally:
                    fired_at = scope.when()
                    self._scope = None
        except TimeoutError as exc:
            # The deadline that fired is the one scheduled when it fired: the cut where the
            # first was read by then, else the model's deadline, even if the first is read in
            # the moment before this task runs on.
            if self._read_at is not None and fired_at is not None and self._read_at <= fired_at:
                assert self._cut_at is not None
                deadline = "llm_timeout_s" if fired_at >= self._model_at else "settle_bound"
                allowed_s = max(0.0, fired_at - self._read_at)
                logger.info(
                    "%s: second sample reached its %s %.2f s after its first was read; cut, "
                    "its read unjudged",
                    self.stage,
                    "llm_timeout_s" if deadline == "llm_timeout_s" else "settle bound",
                    allowed_s,
                    extra={
                        JSON_FIELDS_ATTR: {
                            "stage": self.stage,
                            "deadline": deadline,
                            "allowed_s": allowed_s,
                        }
                    },
                )
                raise SecondSampleCut from exc
            raise LLMInfraError(f"Gemini API error: {LLM_WAITER_DEADLINE_EXCEEDED_DETAIL}") from exc


@dataclass(frozen=True)
class FixedAgreement:
    """A verdict known without a second sample: a stored read, or one built outside
    `two_samples`."""

    verdict: bool

    async def ended(self) -> Ended:
        return Ended("agreed" if self.verdict else "disagreed", None)


# The agreement of a read's samples, judged or known (`settle`).
type AnyAgreement = Agreement | FixedAgreement


async def settle(agreements: Sequence[AnyAgreement]) -> bool | None:
    """The joint verdict of `agreements` (`Agreement.ended`), each already bounded by its
    second's deadline: False when any read disagreed, True when every read agreed, and
    None otherwise, some read being unjudged. Each ending logs where it happens."""
    outcomes = [(await agreement.ended()).outcome for agreement in agreements]
    if "disagreed" in outcomes:
        return False
    return True if all(outcome == "agreed" for outcome in outcomes) else None


def agreement_verdict(agreement: AnyAgreement) -> bool | None:
    """The verdict of `agreement` as it stands, without awaiting it: True when agreed,
    False when disagreed, and None while its second sample runs or when it was cut or
    failed."""
    if isinstance(agreement, FixedAgreement):
        return agreement.verdict
    if not agreement.task.done():
        return None
    outcome = agreement.ending().outcome
    if outcome == "agreed":
        return True
    if outcome == "disagreed":
        return False
    return None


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


SCHEMA_REFUSAL = "schema_refusal"
"""The pydantic error type of a rule a response schema refuses an answer on, raised as
`pydantic_core.PydanticCustomError(SCHEMA_REFUSAL, ...)`. Such an answer is the model's,
so it raises `LLMOutputRefused`, which a caller may answer for and the response cache
stores; any other validation error is an infrastructure failure."""


def parse[SchemaT: BaseModel](
    text: str | bytes | None, schema: type[SchemaT], *, model: str, usage: dict | None
) -> SchemaT:
    """Validate the model's `text` against `schema`, the one parse every holder of a call
    runs: the live caller, a memo leader, its followers and a memo hit.

    Raises `LLMOutputRefused` with `usage` when every validation error is of type
    `SCHEMA_REFUSAL`. Empty or unparsable text, a missing field, a wrong type, or a value
    past a length limit raises `LLMInfraError`."""
    detail = f"LLM output failed schema validation (model={model!r}, schema={schema.__name__!r})"
    if not text:
        raise LLMInfraError(detail)
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        if all(error["type"] == SCHEMA_REFUSAL for error in exc.errors()):
            raise LLMOutputRefused(detail, usage=usage) from exc
        raise LLMInfraError(detail) from exc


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
    """One structured-output answer (`generate_structured_async`): the answer, its usage, and, for
    an answer the LLM memo served, how long the live call it kept took (`memo_value`),
    None for a call made live."""

    answer: T
    usage: dict | None
    memo_live_s: float | None


# A memo value: the live call's latency in seconds, a little-endian double, then the model's
# text (`memo_value`).
_LIVE_S = struct.Struct("<d")


def memo_value(text: str, *, live_s: float) -> bytes:
    """The memo's value for a live call that answered `text` `live_s` seconds after it
    left the connection pool's queue (`CallTiming`)."""
    return _LIVE_S.pack(live_s) + text.encode()


def served[SchemaT: BaseModel](
    value: bytes, schema: type[SchemaT], *, model: str
) -> Sampled[SchemaT]:
    """The answer in a memo value (`memo_value`), for a caller that did not make any call: its
    text parsed, zero usage, and the live call's time. A refusal reaches that caller as
    `LLMOutputRefused` with zero usage."""
    (live_s,) = _LIVE_S.unpack_from(value)
    text = value[_LIVE_S.size :]
    answer = parse(text, schema, model=model, usage=dict(MEMO_HIT_USAGE))
    return Sampled(answer, dict(MEMO_HIT_USAGE), live_s)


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


# LLMMemo stores, by `memo_key`, an envelope of the model's text and how long its live call
# took (`memo_value`). ResponseCache supplies the byte limits, TTL, and single-flight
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
    call never share a flight or an entry. An unmetered key holds no policy field.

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


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def gemini_finish_reason(response: object) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return None if reason is None else str(getattr(reason, "name", reason))


class MistralClients:
    """The Mistral API key and one HTTP client per event loop, shared by every replay
    request of the process (`mistral_clients`)."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._clients: LoopLocal[httpx.AsyncClient] = LoopLocal()

    def get(self) -> httpx.AsyncClient:
        return self._clients.get(
            lambda: httpx.AsyncClient(
                base_url="https://api.mistral.ai",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=config.settings().llm_timeout_s,
            )
        )


_MISTRAL_CLIENTS: MistralClients | None = None


def mistral_clients() -> MistralClients:
    """The process's Mistral clients. Raises `LLMInfraError` when `MISTRAL_API_KEY` is
    unset."""
    global _MISTRAL_CLIENTS
    if _MISTRAL_CLIENTS is None:
        api_key = config.settings().mistral_api_key.get_secret_value()
        if not api_key:
            raise LLMInfraError("MISTRAL_API_KEY is required for parser replay requests")
        _MISTRAL_CLIENTS = MistralClients(api_key)
    return _MISTRAL_CLIENTS
