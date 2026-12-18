"""Gemini structured-output client for Search.

``generate_structured`` always calls Gemini. The async engine uses
``generate_structured_async`` to single-flight identical requests when the
LLM has a memo. The client is built lazily. The first live call checks
``GEMINI_API_KEY``.

The default model is the concrete ``gemini-3.5-flash-lite`` id so evaluation
runs use a stable model. Callers can choose a ``-latest`` alias. Model
configuration handles those aliases too.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import json
import time
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any, Literal, override

import httpx
from pydantic import BaseModel

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.runtime import durable_memo
from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.llm_clients import (
    CALL_TIMING,
    INFLIGHT_LEADERS,
    LLM_MEMO_LEADER_FAILED_DETAIL,
    LLM_WAITER_DEADLINE_EXCEEDED_DETAIL,
    STAGE_THINKING_LEVELS,
    WARM_REJECTION_CODES,
    WARM_TIMEOUT_S,
    Agreement,
    ApiKeyClients,
    CallTiming,
    LLMMemo,
    MistralClients,
    Sampled,
    SchemaT,
    SupportsLLM,
    elapsed_ms,
    forget_leader,
    gemini_finish_reason,
    get_client,
    get_detached_client,
    logger,
    memo_key,
    memo_value,
    note_spent_usage,
    parse,
    schema_digest,
    served,
    sum_usage,
    temperature_for_model,
    thinking_config_for_model,
    validate_stage_thinking_levels,
)
from dfo_apis.search.runtime.errors import LLMInfraError, LLMOutputRefused
from dfo_apis.search.runtime.response_cache import Lease
from dfo_data_tools.platform.telemetry.request_metrics import timed_read

if TYPE_CHECKING:
    from google import genai
    from google.genai.types import GenerateContentConfig

    from dfo_apis.search.runtime.extraction_store import ExtractionStore
    from search.engine.parser_replay import ReplayRecord

validate_stage_thinking_levels()


def for_stage(
    llm: SupportsLLM,
    stage: Literal["extract", "bind", "quantity", "stated_words", "exclusion_read"],
) -> SupportsLLM:
    """Return ``llm`` or a shallow copy with the stage's thinking level.

    The original object wins when the stage has no override, the LLM is a
    test double, or its instance/config already sets a level. Otherwise the
    copy pins the stage value without rerunning ``__init__``'s config fallback.
    It shares the original client, connection pool, and concurrency cap.
    """
    level = STAGE_THINKING_LEVELS.get(stage)
    if level is None or not isinstance(llm, LLM) or llm._thinking_level is not None:
        return llm
    clone = copy.copy(llm)
    clone._thinking_level = level
    return clone


def reseeded(llm: SupportsLLM) -> SupportsLLM:
    """`llm` sampling under another seed: a shallow copy whose seed is one past `llm`'s, or
    1 for an unseeded client. It shares the original's client, memo and extraction store,
    and the seed enters the memo key (`memo_key`), so the memo keeps the two answers apart.
    Any other `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._seed = 1 if llm._seed is None else llm._seed + 1
    return clone


class SecondSamples:
    """The second samples one request's reads start (`two_samples`), owned until the
    request ends. `bind` gives a copy of an `LLM` whose reads hand their second sample to
    this holder and serve their first at once. `aclose` cancels every second sample still
    running and awaits it, so no model call outlives the request, and a sample started
    after it is cancelled before it calls the model. `usage` sums what the second samples of
    served first samples cost. `CacheScope` has one per request and closes it on every
    exit (`CacheScope.release`).

    A second sample runs at most `llm_second_sample_settle_s` after its first is read
    (`Agreement.read_first`); past it the sample is cut, releases its pool connection, and
    its read is not judged. A second that answers in time is judged once it answers and its
    first is read, and an agreed read is written to the extraction store then, whatever
    happens to the request after. An SSE answer never waits for a second sample. `done`,
    and so the buffered JSON response, waits at most that bound after the extraction's first
    sample, because layer 1 stores the answer only once every agreement has ended and an
    extraction store takes an agreed read only from a second that ends. A first sample the
    LLM memo serves returns at once, so its second also gets the time the memo's live call
    took (`two_samples`): a buffered repeat of a wording whose second was cut waits about
    one model call once, its second then reaches the memo, and later repeats hit layer 1. A
    second that takes longer than that and the bound is cut on every repeat."""

    def __init__(self) -> None:
        self._started: list[Agreement] = []
        self._served: list[Agreement] = []
        self._closed = False

    def bind(self, llm: SupportsLLM) -> SupportsLLM:
        """`llm` with its reads' second samples here: a shallow copy sharing its client,
        memo and extraction store. Any other `SupportsLLM` comes back as it is."""
        if not isinstance(llm, LLM):
            return llm
        clone = copy.copy(llm)
        clone._second_samples = self
        return clone

    def start(
        self, call: Callable[[], Coroutine[Any, Any, Sampled[Any]]], *, stage: str
    ) -> Agreement:
        """Run `call()` as a second sample registered here (`Agreement`), cancelled before it
        calls the model when this holder is closed."""
        agreement = Agreement(call, stage=stage)
        if self._closed:
            agreement.task.cancel()
        self._started.append(agreement)
        return agreement

    def count(self, agreement: Agreement) -> None:
        """Count `agreement`'s second sample in `usage`, whether or not its first was
        served: a second cancelled with a failed first still reports what it cost
        (`Agreement.ending`)."""
        self._served.append(agreement)

    def usage(self) -> dict | None:
        """The summed usage of the counted second samples that have finished
        (`Ended.usage`); after `aclose`, all of them."""
        total: dict | None = None
        for agreement in self._served:
            if agreement.task.done():
                total = sum_usage(total, agreement.ending().usage)
        return total

    async def aclose(self) -> None:
        """Close the holder, cancel every second sample still running and await them.

        A second whose call has answered and whose first was read in the same step, with no
        await between that read and this close, is cancelled before it runs its judge, so
        it ends `cut` and stores nothing. Leaving alone a task whose call has answered and
        whose judge is set, and gathering it with the rest, would close that window. It is
        left open because a request almost always awaits between the two and the loss is
        one unjudged read, which does not justify the extra state."""
        self._closed = True
        running = [agreement.task for agreement in self._started if not agreement.task.done()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    def adopt(self, other: SecondSamples) -> None:
        """Take over `other`'s second samples, the counted ones included, so this holder's
        `aclose` and `usage` cover them and `other` contains none. A closed holder cancels the
        ones still running."""
        self._started.extend(other._started)
        self._served.extend(other._served)
        other._started, other._served = [], []
        if self._closed:
            for agreement in self._started:
                agreement.task.cancel()


def held_by(llm: SupportsLLM) -> SecondSamples | None:
    """The request holder `llm` hands its reads' second samples to (`SecondSamples.bind`),
    None when it settles each read before returning."""
    return llm._second_samples if isinstance(llm, LLM) else None


async def two_samples[T, R](
    sample: Callable[[SupportsLLM], Coroutine[Any, Any, Sampled[T]]],
    llm: SupportsLLM,
    *,
    stage: str,
    read: Callable[[T], R],
    judge: Callable[[T, R, T], bool],
) -> tuple[R, dict | None, Agreement]:
    """Two concurrent samples of one call, `sample(llm)` and `sample(reseeded(llm))`: the
    first as `read` makes it, its usage, and the `Agreement` that judges the second against
    it (`judge(first, read(first), second)`). A first sample that fails, or that `read`
    refuses, raises and cancels the second, which is then never judged. Once the first is
    read, the second runs at most `llm_second_sample_settle_s` more, and at most
    `llm_timeout_s` from its start (`Agreement.read_first`). A first served from the memo
    did not take any model call, so the second also gets what the call the memo kept took live beyond
    the first's wait (`Sampled.memo_live_s`): a fresh call of the same wording needs about
    that long. A second slower than that and the bound is cut on every repeat.

    An `llm` bound to a request's `SecondSamples` returns once the first is read, with the
    first's usage: the second runs on under that holder, which counts its cost and closes
    it when the request ends, and is judged once it answers and its first is read. Any
    other `llm` awaits the second's end before returning, and the usage adds the second's
    (`Ended.usage`). A defect in the second sample or the judge, logged where it happened,
    raises here.
    `stage` names the call in the lines a cut, failed or defective second logs."""
    held = held_by(llm)
    samples = held if held is not None else SecondSamples()
    try:
        agreement = samples.start(lambda: sample(reseeded(llm)), stage=stage)
        samples.count(agreement)
        started = asyncio.get_running_loop().time()
        try:
            first = await sample(llm)
            served = read(first.answer)
        except BaseException:
            agreement.task.cancel()
            await asyncio.gather(agreement.task, return_exceptions=True)
            raise
        waited_s = asyncio.get_running_loop().time() - started
        agreement.read_first(
            lambda second: judge(first.answer, served, second),
            delay_s=max(0.0, (first.memo_live_s or 0.0) - waited_s)
            + config.settings().llm_second_sample_settle_s,
        )
        if held is not None:
            return served, first.usage, agreement
        ended = await agreement.ended()
        if ended.defect is not None:
            raise ended.defect
        return served, sum_usage(first.usage, ended.usage), agreement
    finally:
        if held is None:
            await samples.aclose()


def detached(llm: SupportsLLM) -> SupportsLLM:
    """`llm` for a call no answer waits on: a shallow copy with no memo, so the call reaches
    the model even when an identical request is in flight or stored, on the detached
    client, whose connections are separate, so the call never takes a served call's
    connection. Any other `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._memo = None
    clone._detached = True
    return clone


def uncached(llm: SupportsLLM) -> SupportsLLM:
    """`llm` with every call live: a shallow copy with no memo and no extraction store,
    sharing its client. A parser replay's other stages and a skip_cache resolve call it.
    Any other `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._memo = None
    clone.extraction_store = None
    return clone


async def generate_structured_async[SchemaT: BaseModel](
    llm: SupportsLLM,
    *,
    prompt: str,
    system: str,
    schema: type[SchemaT],
) -> Sampled[SchemaT]:
    """Run one structured-output request through `_generate_structured`, and note its usage
    in the enclosing `recording_llm_usage` record."""
    try:
        sampled = await _generate_structured(llm, prompt=prompt, system=system, schema=schema)
    except LLMOutputRefused as refusal:
        note_spent_usage(refusal.usage)
        raise
    note_spent_usage(sampled.usage)
    return sampled


async def _generate_structured[SchemaT: BaseModel](
    llm: SupportsLLM,
    *,
    prompt: str,
    system: str,
    schema: type[SchemaT],
) -> Sampled[SchemaT]:
    """Run one structured-output request, single-flighted when memoised.

    The resolved request forms the memo key. The memo has the model's text with how long
    the live call took (`memo_value`). A hit returns freshly validated JSON with zero
    usage and that live time. One leader calls Gemini in a shielded task and publishes the
    model's text, an answer its schema refuses included. Followers wait up to
    ``llm_timeout_s`` and parse that text as the leader did, with its live time, so a
    refusal reaches them as ``LLMOutputRefused``. A leader whose spend scope refused the
    call's reservation sent nothing, so its followers acquire the key again and one of them
    leads under its scope. Other leader failures reach followers as ``LLMInfraError``
    without another Gemini call.

    Every holder releases its lease on success, failure, timeout, or
    cancellation. The leader serves followers until its last lease is released.
    The memo then detaches the key and cancels the call. LLMs without a memo,
    including test doubles, run directly and cancellation stops their request.
    """
    request = durable_memo.current()
    if not isinstance(llm, LLM) or llm._memo is None or (request and not request.can_share):
        answer, usage = await llm.generate_structured(prompt=prompt, system=system, schema=schema)
        return Sampled(answer, usage, None)

    memo = llm._memo
    config_obj = llm._resolve_config(system=system, schema=schema)
    key = memo_key(
        model=llm._model, prompt=prompt, schema=schema, **_sent_config(llm._model, config_obj)
    )

    if request is not None:
        key = f"durable:{request.local_generation}:{key}"
    stored, lease = await memo.acquire(key)
    if stored is not None:
        logger.info("LLM memo hit: schema=%s", schema.__name__)
        # Each hit builds a fresh instance so callers can mutate their results independently.
        return served(stored, schema, model=llm._model)

    assert lease is not None  # acquire() returns a lease exactly when it missed
    if lease.is_leader:
        answer, usage = await _lead(
            memo, lease, llm=llm, prompt=prompt, schema=schema, config=config_obj
        )
        return Sampled(answer, usage, None)

    try:
        published = await asyncio.wait_for(
            memo.await_leader(lease), timeout=config.settings().llm_timeout_s
        )
    except TimeoutError as exc:
        # await_leader raises TimeoutError at the follower's deadline. Live Gemini
        # timeouts use the same type, giving followers and leaders one outcome.
        raise LLMInfraError(f"Gemini API error: {LLM_WAITER_DEADLINE_EXCEEDED_DETAIL}") from exc
    finally:
        memo.leave(lease)
    if published is None:
        if lease.rejoin:
            # The leader's spend scope refused the call before it was sent, so the key did
            # not fail. This caller acquires it again, to lead under its scope.
            return await _generate_structured(llm, prompt=prompt, system=system, schema=schema)
        # A failed leader stores nothing and hands every parked caller None.
        # Re-acquiring the key here would re-issue the Gemini call that is
        # failing, once per parked request.
        raise LLMInfraError(f"Gemini API error: {LLM_MEMO_LEADER_FAILED_DETAIL}")
    # Followers report zero usage. The leader's live call reports its token cost.
    logger.info("LLM memo hit: schema=%s", schema.__name__)
    return served(published.value, schema, model=llm._model)


def _sent_config(model: str, config: GenerateContentConfig) -> dict[str, Any]:
    """The `memo_key` arguments of a call's flight: the configuration it is sent with, with
    the output-token cap its request's spend scope sends (`SpendScope.output_cap`), and
    whether it is metered. A request with no scope keys as unmetered. Its call raises
    `NoSpendScope` before it is sent."""
    try:
        scope = spend.active_scope()
    except spend.NoSpendScope:
        scope = None
    if scope is None:
        return {"config": config}
    cap = scope.output_cap(model)
    if cap is not None:
        config = config.model_copy(update={"max_output_tokens": cap})
    return {"config": config, "metered": True}


async def _lead[SchemaT: BaseModel](
    memo: LLMMemo,
    lease: Lease,
    *,
    llm: LLM,
    prompt: str,
    schema: type[SchemaT],
    config: GenerateContentConfig,
) -> tuple[SchemaT, dict | None]:
    """Run the live call in a shielded task that publishes or abandons its key.

    Caller cancellation releases only its lease. The task serves remaining
    followers. The orphan callback cancels it when the last holder leaves.
    """

    request = durable_memo.current()
    generation = request.local_generation if request is not None else None

    async def publish(text: str, live_s: float) -> None:
        # Preserve the caller's outcome if memo publication fails.
        try:
            payload = memo_value(text, live_s=live_s)
            await memo.publish(
                lease,
                payload,
                size=len(payload),
                storable=request is None
                or (request.can_share and request.local_generation == generation),
            )
        except BaseException:
            logger.exception(
                "LLM memo publish failed after a successful fetch; serving "
                "this caller's answer uncached and freeing the key"
            )
            await memo.abandon(lease)

    async def lead_and_settle():
        # The memo keeps how long the model took (`CallTiming`), which a second sample
        # served this answer's twin is given (`two_samples`).
        timing = CallTiming()
        token = CALL_TIMING.set(timing)
        started = asyncio.get_running_loop().time()
        try:
            with timed_read("model"):
                text, usage = await llm._fetch_text(prompt=prompt, config=config)
        except BaseException:
            await memo.abandon(lease, rejoin=timing.spend_refused)
            raise
        finally:
            CALL_TIMING.reset(token)
        live_s = asyncio.get_running_loop().time() - (timing.sent_at or started)
        try:
            parsed = parse(text, schema, model=llm._model, usage=usage)
        except LLMOutputRefused:
            # A refusal is the model's answer, so the memo stores it like any other.
            await publish(text, live_s)
            raise
        except BaseException:
            await memo.abandon(lease)
            raise
        await publish(text, live_s)
        return parsed, usage

    task = asyncio.create_task(lead_and_settle())
    INFLIGHT_LEADERS.add(task)
    task.add_done_callback(forget_leader)

    def cancel_orphan() -> None:
        logger.info("LLM memo cancelled an orphaned Gemini call: schema=%s", schema.__name__)
        task.cancel()

    # Registered before the first await, so the callback is in place before
    # any caller with this flight can leave it.
    memo.on_orphaned(lease, cancel_orphan)
    try:
        return await asyncio.shield(task)
    finally:
        memo.leave(lease)


async def warm() -> None:
    """Build the singleton at startup and check the key with one models.get on the engine
    model, which spends no tokens.

    A missing key or dependency, and a client error in ``WARM_REJECTION_CODES``, raise
    ``LLMInfraError``, so the instance never serves. Any other failure, a 5xx, a 408 or 429,
    a transport error, an answer the SDK cannot read or ``WARM_TIMEOUT_S`` passing, logs a
    WARNING and returns: the instance serves, and searches answer 503 until Gemini answers.
    """
    client = get_client()
    from google.genai import errors

    model = config.settings().engine_model
    try:
        async with asyncio.timeout(WARM_TIMEOUT_S):
            await client.aio.models.get(model=model)
    except Exception as exc:
        if isinstance(exc, errors.ClientError) and exc.code in WARM_REJECTION_CODES:
            raise LLMInfraError(f"Gemini rejected the startup key check: {exc}") from exc
        # Searches report any other failure, request by request, as they did before the check.
        logger.warning("Gemini key check failed; serving without it: %r", exc)
    else:
        logger.info("Gemini key check passed (model=%s)", model)


class LLM:
    """Async Gemini structured-output wrapper over ``client.aio.models``.

    Usage::

        llm = LLM()
        result: MySchema = await llm.generate_structured(
            prompt="...", system="...", schema=MySchema
        )

    Calls are always live. The engine uses ``generate_structured_async`` for
    memoisation. ``extraction_store`` has the extractions ``extract()`` reads
    before it calls the model. Tests inject ``FakeLLM``. Subclasses that skip
    ``__init__`` inherit ``_memo = None`` and ``extraction_store = None`` and keep
    the live-call behaviour.
    """

    # Class-level defaults let subclasses that skip __init__ access both stores.
    # Store-including instances override them in __init__.
    _memo: LLMMemo | None = None
    extraction_store: ExtractionStore | None = None
    # The request's holder of second samples (`SecondSamples.bind`). None settles each
    # read's agreement before it returns (`two_samples`).
    _second_samples: SecondSamples | None = None
    _detached = False

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        seed: int | None = None,
        thinking_level: str | None = None,
        memo: LLMMemo | None = None,
        extraction_store: ExtractionStore | None = None,
    ):
        # An instance api_key gets its clients, each built on its first call and shared
        # with the instance's clones. Otherwise _client() uses the singletons.
        self._model = model or config.settings().engine_model
        self._own_clients = ApiKeyClients(api_key) if api_key else None
        # Explicit seed and thinking_level kwargs override settings.
        # Unset kwargs use process defaults.
        self._seed = seed if seed is not None else config.settings().llm_seed
        self._thinking_level = (
            thinking_level if thinking_level is not None else config.settings().llm_thinking_level
        )
        # A shared memo serves both app surfaces, and for_stage clones share it.
        # None keeps every call live.
        self._memo = memo
        self.extraction_store = extraction_store

    @property
    def model_name(self) -> str:
        """The model selected by this client, including an explicit override."""
        return self._model

    def sampling_identity(self) -> dict[str, object]:
        """The model id, seed and thinking level that, with the request, decide the answer."""
        return {"model": self._model, "seed": self._seed, "thinking_level": self._thinking_level}

    def _client(self) -> genai.Client:
        own = self._own_clients
        if self._detached:
            return own.detached if own is not None else get_detached_client()
        return own.served if own is not None else get_client()

    def _resolve_config(self, *, system: str, schema: type[BaseModel]) -> GenerateContentConfig:
        """Build the config shared by live calls and the memo key."""
        try:
            from google.genai.types import GenerateContentConfig
        except ImportError as exc:
            raise LLMInfraError(
                "search.engine requires the 'engine' extra. "
                "Install with: uv sync --extra engine (or pip install 'search[engine]')."
            ) from exc

        config_kwargs: dict = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            # Pass the Pydantic class directly so response.parsed is a typed instance.
            "response_schema": schema,
            "temperature": temperature_for_model(self._model),
            "thinking_config": thinking_config_for_model(self._model, self._thinking_level),
        }
        # Seed applies to every model. It is omitted only when the kwarg and setting are unset.
        if self._seed is not None:
            config_kwargs["seed"] = self._seed
        return GenerateContentConfig(**config_kwargs)

    async def generate_structured(
        self,
        *,
        prompt: str,
        system: str,
        schema: type[SchemaT],
    ) -> tuple[SchemaT, dict | None]:
        """Call Gemini and return ``(parsed, usage)``.

        ``usage`` has ``input_tokens``, ``output_tokens``, and ``cached_tokens`` keys, or ``None``
        when Gemini omits usage metadata. This method always makes a live call.
        the engine uses ``generate_structured_async`` for memoisation.
        Cancellation stops the underlying HTTP request. Transport/API errors
        and text the schema cannot read raise ``LLMInfraError``. An answer the
        schema refuses on purpose raises ``LLMOutputRefused``.
        """
        config = self._resolve_config(system=system, schema=schema)
        with timed_read("model"):
            text, usage = await self._fetch_text(prompt=prompt, config=config)
        return parse(text, schema, model=self._model, usage=usage), usage

    async def _fetch_text(
        self, *, prompt: str, config: GenerateContentConfig
    ) -> tuple[str, dict | None]:
        """One live generate_content call: the model's text, empty when it sent none, and
        its usage. `parse` reads the text against the request's schema.

        The call runs under the request's spend scope (`spend.active_scope`), and raises
        `NoSpendScope` unsent outside one. Under a metered scope the call first reserves its
        maximum cost, is sent with the reservation's output-token limit as its
        `max_output_tokens`, and settles to its prompt, answer and thinking tokens. The limit
        is set on a copy of `config` here. The memo key has the same limit
        (`_sent_config`). A call that fails or is cancelled before any request began to send
        its headers (`CallTiming.headers_sent`) was never sent and releases its reservation. A
        call that fails once sent keeps its reservation, and so does an answer the limit cut
        short, which raises `LLMInfraError`. A reply that lacks its prompt or candidate token
        count settles as one unmeasured call, at the whole reservation. A refused
        reservation is marked on the call's `CallTiming`, so a memo leader's followers know the
        call was never sent."""
        client = self._client()
        scope = spend.active_scope()
        hold: spend.SpendHold | None = None
        if scope is not None:
            try:
                hold = await scope.reserve(
                    model=self._model, input_tokens=_input_bound(prompt, config), capped=True
                )
            except BaseException:
                if (timing := CALL_TIMING.get()) is not None:
                    timing.spend_refused = True
                raise
            if hold.max_output_tokens is not None:
                config = config.model_copy(update={"max_output_tokens": hold.max_output_tokens})
        timing = CALL_TIMING.get()
        token = None
        if timing is None:
            timing = CallTiming()
            token = CALL_TIMING.set(timing)
        try:
            response = await client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
        except BaseException as exc:
            if scope is not None and hold is not None and not timing.headers_sent:
                # No request began to send its headers, so the call was never billed.
                # Shielded, so the release runs even when a cancellation ended the call.
                await asyncio.shield(spend.release(scope, hold))
            if isinstance(exc, Exception):
                raise LLMInfraError(f"Gemini API error: {exc}") from exc
            raise
        finally:
            if token is not None:
                CALL_TIMING.reset(token)
        if scope is not None and hold is not None:
            if (
                hold.max_output_tokens is not None
                and gemini_finish_reason(response) == "MAX_TOKENS"
            ):
                raise LLMInfraError(
                    f"Gemini API error: the answer passed {hold.max_output_tokens} output tokens"
                )
            meta = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(meta, "prompt_token_count", None)
            candidate_tokens = getattr(meta, "candidates_token_count", None)
            if prompt_tokens is None or candidate_tokens is None:
                # Settled as one unmeasured call, which charges the whole reservation.
                await scope.settle(hold, input_tokens=0, output_tokens=0, calls=0, unmeasured=1)
            else:
                await scope.settle(
                    hold,
                    input_tokens=prompt_tokens,
                    output_tokens=candidate_tokens
                    + (getattr(meta, "thoughts_token_count", 0) or 0),
                    calls=1,
                )

        usage: dict | None = None
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is not None:
            usage = {
                "input_tokens": getattr(usage_meta, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(usage_meta, "candidates_token_count", 0) or 0,
                "cached_tokens": getattr(usage_meta, "cached_content_token_count", 0) or 0,
            }
            total = usage["input_tokens"] + usage["output_tokens"]
            cache_hit_pct = (
                (usage["cached_tokens"] / usage["input_tokens"] * 100)
                if usage["input_tokens"] > 0
                else 0.0
            )
            logger.info(
                "LLM usage: input=%d output=%d cached=%d total=%d cache_hit_pct=%.1f%%",
                usage["input_tokens"],
                usage["output_tokens"],
                usage["cached_tokens"],
                total,
                cache_hit_pct,
            )

        return response.text or "", usage


@functools.cache
def _schema_bytes(schema: type[BaseModel]) -> int:
    """The UTF-8 length of `schema`'s JSON schema, computed once per class."""
    return len(json.dumps(schema.model_json_schema()).encode())


def _input_bound(prompt: str, config: GenerateContentConfig) -> int:
    """A ceiling on a call's input tokens: the UTF-8 length of its system instruction, prompt
    and schema, since no token is shorter than a byte."""
    schema = config.response_schema
    schema_bytes = (
        _schema_bytes(schema) if isinstance(schema, type) and issubclass(schema, BaseModel) else 0
    )
    system = str(config.system_instruction or "")
    return len(system.encode()) + len(prompt.encode()) + schema_bytes


def _unmetered_only() -> None:
    """Refuse a replay call outside an `UNMETERED` request, before it is sent.

    Raises:
        NoSpendScope: no scope was set.
        RuntimeError: the request is metered, and a replay call reserves nothing.
    """
    if spend.active_scope() is not None:
        raise RuntimeError("a parser replay call ran in a metered request")


class _ReplayLLM(LLM):
    """An extraction client of a parser replay (`search.engine.parser_replay`): no memo,
    no extraction store, and one `ReplayRecord` entry per provider call. Only `_fetch_text`
    differs from `LLM`, so the request's second samples, reseeding and parsing stay the
    service's. `reseeded` changes only `_seed`, so a call under another seed than
    `_base_seed` is the second sample. Its `_fetch_text` reserves no spend: a parser replay
    is a dev comparison of the v1 route, so it runs only `UNMETERED` and refuses any other
    scope unsent (`_unmetered_only`)."""

    def __init__(self, *, model: str, recorder: ReplayRecord, stream: bool) -> None:
        super().__init__(model=model)
        self._recorder = recorder
        self._stream = stream
        self._base_seed = self._seed

    def _note(
        self,
        *,
        provider: Literal["gemini", "mistral"],
        prompt: str,
        system: str,
        schema: type[BaseModel],
        started: float,
        first_content_ms: float | None,
        usage: dict | None = None,
        finish_reason: str | None = None,
        error: str | None = None,
        http_status: int | None = None,
    ) -> None:
        self._recorder.note_call(
            provider=provider,
            model=self._model,
            prompt=prompt,
            attempt="first" if self._seed == self._base_seed else "second",
            prompt_digest=hashlib.sha256(system.encode()).hexdigest(),
            schema_digest=schema_digest(schema),
            duration_ms=elapsed_ms(started),
            first_content_ms=first_content_ms,
            usage=usage,
            finish_reason=finish_reason,
            error=error,
            http_status=http_status,
        )


class ReplayGeminiLLM(_ReplayLLM):
    """A parser replay's Gemini extraction client. With `stream` it reads the answer
    through `generate_content_stream` and records when the first text arrived."""

    @override
    async def _fetch_text(
        self, *, prompt: str, config: GenerateContentConfig
    ) -> tuple[str, dict | None]:
        _unmetered_only()
        client = self._client()
        system = str(config.system_instruction or "")
        schema = config.response_schema
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        started = time.perf_counter()
        first_content_ms: float | None = None
        try:
            if self._stream:
                chunks: list[str] = []
                response = None
                async for chunk in await client.aio.models.generate_content_stream(
                    model=self._model, contents=prompt, config=config
                ):
                    if chunk.text and first_content_ms is None:
                        first_content_ms = elapsed_ms(started)
                    chunks.append(chunk.text or "")
                    response = chunk
                text = "".join(chunks)
            else:
                response = await client.aio.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
                text = response.text or ""
        except asyncio.CancelledError:
            self._note(
                provider="gemini",
                prompt=prompt,
                system=system,
                schema=schema,
                started=started,
                first_content_ms=first_content_ms,
                error="cancelled",
            )
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            self._note(
                provider="gemini",
                prompt=prompt,
                system=system,
                schema=schema,
                started=started,
                first_content_ms=first_content_ms,
                error=type(exc).__name__,
                http_status=code if isinstance(code, int) else None,
            )
            # The provider's message can quote the request, so the error names only the call.
            raise LLMInfraError("Gemini API request failed") from None

        usage_meta = getattr(response, "usage_metadata", None)
        usage = (
            None
            if usage_meta is None
            else {
                "input_tokens": usage_meta.prompt_token_count or 0,
                "output_tokens": usage_meta.candidates_token_count or 0,
                "cached_tokens": usage_meta.cached_content_token_count or 0,
            }
        )
        self._note(
            provider="gemini",
            prompt=prompt,
            system=system,
            schema=schema,
            started=started,
            first_content_ms=first_content_ms,
            usage=(
                None
                if usage is None or usage_meta is None
                else {**usage, "thought_tokens": usage_meta.thoughts_token_count or 0}
            ),
            finish_reason=gemini_finish_reason(response),
        )
        return text, usage


class MistralLLM(_ReplayLLM):
    """A parser replay's Mistral extraction client on Mistral's chat completions API.

    It sends the request's system instruction with `instruction` appended, its seed, and
    `schema` as a strict JSON schema, and leaves sampling at the provider's defaults, as
    production Gemini does. The inherited parse validates the answer against the
    request's schema. With `stream` it reads server-sent chunks and records when the
    first text arrived."""

    def __init__(
        self,
        *,
        model: str,
        clients: MistralClients,
        schema: type[BaseModel],
        instruction: str,
        recorder: ReplayRecord,
        stream: bool,
    ) -> None:
        super().__init__(model=model, recorder=recorder, stream=stream)
        self._clients = clients
        self._schema = schema
        self._instruction = instruction

    def payload(self, *, prompt: str, system: str, seed: int | None) -> dict[str, object]:
        """The chat completions request body for one sample."""
        response_schema = self._schema.model_json_schema()
        response_schema["title"] = "Extraction"
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "random_seed": seed,
            "prompt_cache_key": "dfo-parser-replay-v1",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "dfo_extraction",
                    "strict": True,
                    "schema": response_schema,
                },
            },
        }
        if self._stream:
            payload["stream"] = True
        return payload

    @override
    async def _fetch_text(
        self, *, prompt: str, config: GenerateContentConfig
    ) -> tuple[str, dict | None]:
        _unmetered_only()
        system = str(config.system_instruction or "") + self._instruction
        payload = self.payload(prompt=prompt, system=system, seed=config.seed)
        started = time.perf_counter()
        first_content_ms: float | None = None
        finish_reason: str | None = None
        try:
            client = self._clients.get()
            if self._stream:
                chunks: list[str] = []
                usage_data: dict[str, Any] = {}
                async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        data = line.removeprefix("data: ")
                        if data == line or data == "[DONE]":
                            continue
                        chunk = json.loads(data)
                        usage_data = chunk.get("usage") or usage_data
                        choice = (chunk.get("choices") or [{}])[0]
                        finish_reason = choice.get("finish_reason") or finish_reason
                        if content := (choice.get("delta") or {}).get("content"):
                            if first_content_ms is None:
                                first_content_ms = elapsed_ms(started)
                            chunks.append(content)
                text = "".join(chunks)
            else:
                response = await client.post("/v1/chat/completions", json=payload)
                response.raise_for_status()
                body = response.json()
                choice = body["choices"][0]
                text = choice["message"]["content"]
                finish_reason = choice.get("finish_reason")
                usage_data = body.get("usage") or {}
            usage = {
                "mistral_input_tokens": usage_data.get("prompt_tokens", 0),
                "mistral_output_tokens": usage_data.get("completion_tokens", 0),
                "mistral_cached_tokens": (usage_data.get("prompt_tokens_details") or {}).get(
                    "cached_tokens", 0
                ),
            }
        except asyncio.CancelledError:
            self._note(
                provider="mistral",
                prompt=prompt,
                system=system,
                schema=self._schema,
                started=started,
                first_content_ms=first_content_ms,
                error="cancelled",
            )
            raise
        except (
            httpx.HTTPError,
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ) as exc:
            self._note(
                provider="mistral",
                prompt=prompt,
                system=system,
                schema=self._schema,
                started=started,
                first_content_ms=first_content_ms,
                finish_reason=finish_reason,
                error=type(exc).__name__,
                http_status=(
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                ),
            )
            # A malformed body's error can quote the answer, so the error names only the call.
            raise LLMInfraError("Mistral API request failed") from None
        if finish_reason == "error":
            # Mistral reports a generation that failed mid-answer as a finish reason, with
            # the tokens it billed, so the call is a failure that still includes usage.
            self._note(
                provider="mistral",
                prompt=prompt,
                system=system,
                schema=self._schema,
                started=started,
                first_content_ms=first_content_ms,
                usage=usage,
                finish_reason=finish_reason,
                error="provider_error",
            )
            raise LLMInfraError("Mistral API request failed")
        self._note(
            provider="mistral",
            prompt=prompt,
            system=system,
            schema=self._schema,
            started=started,
            first_content_ms=first_content_ms,
            usage=usage,
            finish_reason=finish_reason,
        )
        return text, usage
