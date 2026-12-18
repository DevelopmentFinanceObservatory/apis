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
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.runtime.clients.llm_clients import (
    INFLIGHT_LEADERS,
    LLM_MEMO_LEADER_FAILED_DETAIL,
    LLM_WAITER_DEADLINE_EXCEEDED_DETAIL,
    STAGE_THINKING_LEVELS,
    WARM_REJECTION_CODES,
    WARM_TIMEOUT_S,
    ApiKeyClients,
    LLMMemo,
    Sampled,
    SchemaT,
    SupportsLLM,
    forget_leader,
    get_client,
    get_detached_client,
    logger,
    memo_key,
    note_spent_usage,
    parse,
    served,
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


validate_stage_thinking_levels()


def for_stage(
    llm: SupportsLLM,
    stage: Literal["bind", "stated_words"],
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


def wire_config(config: GenerateContentConfig) -> GenerateContentConfig:
    """`config` as Gemini takes it. Gemini's `response_schema` refuses the
    `additionalProperties` a model forbidding extra fields states (400 INVALID_ARGUMENT), as
    the parser contract's `Target` does, so such a schema goes as `response_json_schema`;
    any other config goes as it is."""
    schema = config.response_schema
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        return config
    if schema.model_config.get("extra") != "forbid":
        return config
    return config.model_copy(
        update={"response_schema": None, "response_json_schema": schema.model_json_schema()}
    )


def with_model(llm: SupportsLLM, model: str) -> SupportsLLM:
    """`llm` answering with `model`: a shallow copy sharing its client, memo, seed and
    thinking level, or `llm` itself when it already uses `model`. The model enters the memo
    key (`memo_key`), so the memo keeps the two models' answers apart. Any other
    `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM) or llm._model == model:
        return llm
    clone = copy.copy(llm)
    clone._model = model
    return clone


def reseeded(llm: SupportsLLM) -> SupportsLLM:
    """`llm` sampling under another seed: a shallow copy whose seed is one past `llm`'s, or
    1 for an unseeded client. It shares the original's client and memo, and the seed enters
    the memo key (`memo_key`), so the memo keeps the two answers apart. Any other
    `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._seed = 1 if llm._seed is None else llm._seed + 1
    return clone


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
    """`llm` with every call live: a shallow copy with no memo, sharing its client. A
    skip_cache resolve calls it. Any other `SupportsLLM` comes back as it is."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._memo = None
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

    The resolved request forms the memo key. The memo has the model's text. A hit returns
    freshly validated JSON with zero usage. One leader calls Gemini in a shielded task and
    publishes the model's text, an answer its schema refuses included. Followers wait up to
    ``llm_timeout_s`` and parse that text as the leader did, so a refusal reaches them as ``LLMOutputRefused``. Other leader failures reach followers as
    ``LLMInfraError`` without another Gemini call.

    Every holder releases its lease on success, failure, timeout, or
    cancellation. The leader serves followers until its last lease is released.
    The memo then detaches the key and cancels the call. LLMs without a memo,
    including test doubles, run directly and cancellation stops their request.
    """
    if not isinstance(llm, LLM) or llm._memo is None:
        answer, usage = await llm.generate_structured(prompt=prompt, system=system, schema=schema)
        return Sampled(answer, usage)

    memo = llm._memo
    config_obj = llm._resolve_config(system=system, schema=schema)
    key = memo_key(model=llm._model, prompt=prompt, schema=schema, config=config_obj)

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
        return Sampled(answer, usage)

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
        # A failed leader stores nothing and hands every parked caller None.
        # Re-acquiring the key here would re-issue the Gemini call that is
        # failing, once per parked request.
        raise LLMInfraError(f"Gemini API error: {LLM_MEMO_LEADER_FAILED_DETAIL}")
    # Followers report zero usage. The leader's live call reports its token cost.
    logger.info("LLM memo hit: schema=%s", schema.__name__)
    return served(published.value, schema, model=llm._model)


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

    async def publish(text: str) -> None:
        # Preserve the caller's outcome if memo publication fails.
        try:
            payload = text.encode()
            await memo.publish(lease, payload, size=len(payload))
        except BaseException:
            logger.exception(
                "LLM memo publish failed after a successful fetch; serving "
                "this caller's answer uncached and freeing the key"
            )
            await memo.abandon(lease)

    async def lead_and_settle():
        try:
            with timed_read("model"):
                text, usage = await llm._fetch_text(prompt=prompt, config=config)
        except BaseException:
            await memo.abandon(lease)
            raise
        try:
            parsed = parse(text, schema, model=llm._model, usage=usage)
        except LLMOutputRefused:
            # A refusal is the model's answer, so the memo stores it like any other.
            await publish(text)
            raise
        except BaseException:
            await memo.abandon(lease)
            raise
        await publish(text)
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
    memoisation. Tests inject ``FakeLLM``. Subclasses that skip ``__init__`` inherit
    ``_memo = None`` and keep the live-call behaviour.
    """

    # A class-level default lets subclasses that skip __init__ read the memo. A memo-including
    # instance overrides it in __init__.
    _memo: LLMMemo | None = None
    _detached = False

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        seed: int | None = None,
        thinking_level: str | None = None,
        memo: LLMMemo | None = None,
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
        its usage. `parse` reads the text against the request's schema."""
        client = self._client()
        try:
            response = await client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=wire_config(config),
            )
        except Exception as exc:
            raise LLMInfraError(f"Gemini API error: {exc}") from exc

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
