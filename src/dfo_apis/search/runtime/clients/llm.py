"""Gemini structured-output client for Search.

`generate_structured` always calls Gemini; `generate_structured_async` single-flights identical
requests through a memo. The default model is a concrete id so evaluation runs are stable.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.llm_clients import (
    INFLIGHT_LEADERS,
    LLM_MEMO_LEADER_FAILED_DETAIL,
    LLM_WAITER_DEADLINE_EXCEEDED_DETAIL,
    SENT_CALL,
    STAGE_OUTPUT_TOKENS,
    STAGE_THINKING_LEVELS,
    WARM_REJECTION_CODES,
    WARM_TIMEOUT_S,
    ApiKeyClients,
    LLMMemo,
    Sampled,
    SchemaT,
    SentCall,
    Stage,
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
from dfo_apis.search.runtime.errors import LLMInfraError, LLMOutputInvalid, LLMOutputRefused
from dfo_apis.search.runtime.response_cache import Lease
from dfo_data_tools.platform.telemetry.request_metrics import timed_read

if TYPE_CHECKING:
    from google import genai
    from google.genai.types import GenerateContentConfig


validate_stage_thinking_levels()


def for_stage(llm: SupportsLLM, stage: Stage) -> SupportsLLM:
    """`llm` or a copy with the stage's output-token cap and thinking level, sharing its client. An
    explicit thinking level wins, and a test double is returned as it is.
    """
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._output_tokens = STAGE_OUTPUT_TOKENS[stage]
    level = STAGE_THINKING_LEVELS.get(stage)
    if level is not None and llm._thinking_level is None:
        clone._thinking_level = level
    return clone


def wire_config(config: GenerateContentConfig) -> GenerateContentConfig:
    """Gemini's `response_schema` refuses `additionalProperties` (400), so such a schema goes as
    `response_json_schema`.
    """
    schema = config.response_schema
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        return config
    if schema.model_config.get("extra") != "forbid":
        return config
    return config.model_copy(
        update={"response_schema": None, "response_json_schema": schema.model_json_schema()}
    )


def with_model(llm: SupportsLLM, model: str) -> SupportsLLM:
    """`llm` answering with `model`, its memo entries kept apart by the key."""
    if not isinstance(llm, LLM) or llm._model == model:
        return llm
    clone = copy.copy(llm)
    clone._model = model
    return clone


def reseeded(llm: SupportsLLM) -> SupportsLLM:
    """`llm` sampling under the next seed, memoised separately."""
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._seed = 1 if llm._seed is None else llm._seed + 1
    return clone


def detached(llm: SupportsLLM) -> SupportsLLM:
    """A copy for a call no answer waits on: no memo, and a separate client so it never takes a
    served call's connection.
    """
    if not isinstance(llm, LLM):
        return llm
    clone = copy.copy(llm)
    clone._memo = None
    clone._detached = True
    return clone


def uncached(llm: SupportsLLM) -> SupportsLLM:
    """A copy with no memo, for `skip_cache`."""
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
    try:
        sampled = await _generate_structured(llm, prompt=prompt, system=system, schema=schema)
    except LLMOutputInvalid as refusal:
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
    """Run one request, single-flighted when memoised.

    A hit reports zero usage. The leader runs in a shielded task and followers wait up to
    `llm_timeout_s`. A refusal is memoised and reaches followers as `LLMOutputRefused`. If the
    leader's spend scope refused, a follower takes over; any other leader failure raises
    `LLMInfraError` without another call.
    """
    if not isinstance(llm, LLM) or llm._memo is None:
        answer, usage = await llm.generate_structured(prompt=prompt, system=system, schema=schema)
        return Sampled(answer, usage)

    memo = llm._memo
    config_obj = llm._resolve_config(system=system, schema=schema)
    key = memo_key(model=llm._model, prompt=prompt, schema=schema, **_sent_config(llm, config_obj))
    stored, lease = await memo.acquire(key)
    if stored is not None:
        logger.info("LLM memo hit: schema=%s", schema.__name__)
        # Each hit builds a fresh instance, so callers can mutate their results.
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
        # A follower's deadline and a live timeout raise the same type, so both get one outcome.
        raise LLMInfraError(f"Gemini API error: {LLM_WAITER_DEADLINE_EXCEEDED_DETAIL}") from exc
    finally:
        memo.leave(lease)
    if published is None:
        if lease.rejoin:
            # The leader was refused before sending, so the key did not fail and this caller may
            # lead.
            return await _generate_structured(llm, prompt=prompt, system=system, schema=schema)
        # Acquiring the key again would re-issue a failing call once per parked request.
        raise LLMInfraError(f"Gemini API error: {LLM_MEMO_LEADER_FAILED_DETAIL}")
    logger.info("LLM memo hit: schema=%s", schema.__name__)
    return served(published.value, schema, model=llm._model)


def _sent_config(llm: LLM, config: GenerateContentConfig) -> dict[str, Any]:
    """The `memo_key` arguments of a flight, with the output cap and metering as sent."""
    try:
        scope = spend.active_scope()
    except spend.NoSpendScope:
        scope = None
    if scope is None:
        return {"config": config}
    cap = scope.output_cap(llm._model, output_tokens=llm._output_tokens)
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
    """Run the live call in a shielded task, so a cancelled caller releases only its lease while
    followers are still served.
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
        call = SentCall()
        token = SENT_CALL.set(call)
        try:
            with timed_read("model"):
                text, usage = await llm._fetch_text(prompt=prompt, config=config)
        except BaseException:
            await memo.abandon(lease, rejoin=call.spend_refused)
            raise
        finally:
            SENT_CALL.reset(token)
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

    # Registered before the first await, so no caller can leave before it is in place.
    memo.on_orphaned(lease, cancel_orphan)
    try:
        return await asyncio.shield(task)
    finally:
        memo.leave(lease)


def _error_status(exc: BaseException) -> int | None:
    from google.genai import errors

    return exc.code if isinstance(exc, errors.APIError) else None


async def warm() -> None:
    """Build the client at startup and check the key with a `models.get`, which spends no tokens.

    A missing key or rejecting client error raises `LLMInfraError` so the instance never serves. Any
    other failure only logs.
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
        logger.warning("Gemini key check failed; serving without it: %r", exc)
    else:
        logger.info("Gemini key check passed (model=%s)", model)


class LLM:
    """Async Gemini structured-output client. Calls are always live."""

    # A class default, so subclasses that skip `__init__` make live calls.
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
        # Clients for an instance `api_key` are shared with its clones.
        self._model = model or config.settings().engine_model
        self._own_clients = ApiKeyClients(api_key) if api_key else None
        self._seed = seed if seed is not None else config.settings().llm_seed
        self._thinking_level = (
            thinking_level if thinking_level is not None else config.settings().llm_thinking_level
        )
        # The stage's cap, set by `for_stage`; None sends the price row's.
        self._output_tokens: int | None = None
        # None keeps every call live.
        self._memo = memo

    def sampling_identity(self) -> dict[str, object]:
        return {"model": self._model, "seed": self._seed, "thinking_level": self._thinking_level}

    def _client(self) -> genai.Client:
        own = self._own_clients
        if self._detached:
            return own.detached if own is not None else get_detached_client()
        return own.served if own is not None else get_client()

    def _resolve_config(self, *, system: str, schema: type[BaseModel]) -> GenerateContentConfig:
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
            # The class itself is passed so `response.parsed` is typed.
            "response_schema": schema,
            "temperature": temperature_for_model(self._model),
            "thinking_config": thinking_config_for_model(self._model, self._thinking_level),
        }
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
        """Call Gemini live and return `(parsed, usage)`; `usage` is None when Gemini omits it.

        Raises:
            LLMInfraError: transport or API errors, or unreadable text.
            LLMOutputRefused: the schema refuses the answer on purpose.
        """
        config = self._resolve_config(system=system, schema=schema)
        with timed_read("model"):
            text, usage = await self._fetch_text(prompt=prompt, config=config)
        return parse(text, schema, model=self._model, usage=usage), usage

    async def _fetch_text(
        self, *, prompt: str, config: GenerateContentConfig
    ) -> tuple[str, dict | None]:
        """One live call, under the request's spend scope.

        A metered call reserves its maximum and settles to actual tokens. A call that never sent
        headers releases the reservation; one that fails once sent is charged in full, outside the
        caller's cap if the provider failed it.

        Raises:
            NoSpendScope: called outside a spend scope.
            LLMInfraError: the output limit cut the answer short.
        """
        client = self._client()
        scope = spend.active_scope()
        hold: spend.SpendHold | None = None
        if scope is not None:
            try:
                hold = await scope.reserve(
                    model=self._model,
                    input_tokens=_input_bound(prompt, config),
                    capped=True,
                    output_tokens=self._output_tokens,
                )
            except BaseException:
                if (call := SENT_CALL.get()) is not None:
                    call.spend_refused = True
                raise
            if hold.max_output_tokens is not None:
                config = config.model_copy(update={"max_output_tokens": hold.max_output_tokens})
        call = SENT_CALL.get()
        token = None
        if call is None:
            call = SentCall()
            token = SENT_CALL.set(call)
        try:
            response = await client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=wire_config(config),
            )
        except BaseException as exc:
            if scope is not None and hold is not None:
                if not call.headers_sent:
                    # No headers were sent, so nothing was billed. Shielded against cancellation.
                    await asyncio.shield(spend.release(scope, hold))
                elif spend.is_provider_fault(exc, status=_error_status(exc), writes_output=True):
                    scope.provider_failed(hold)
            if isinstance(exc, Exception):
                raise LLMInfraError(f"Gemini API error: {exc}") from exc
            raise
        finally:
            if token is not None:
                SENT_CALL.reset(token)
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
                # Charges the whole reservation.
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
    return len(json.dumps(schema.model_json_schema()).encode())


def _input_bound(prompt: str, config: GenerateContentConfig) -> int:
    """An upper bound on input tokens, since no token is shorter than a byte."""
    schema = config.response_schema
    schema_bytes = (
        _schema_bytes(schema) if isinstance(schema, type) and issubclass(schema, BaseModel) else 0
    )
    system = str(config.system_instruction or "")
    return len(system.encode()) + len(prompt.encode()) + schema_bytes


def gemini_finish_reason(response: object) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return None if reason is None else str(getattr(reason, "name", reason))
