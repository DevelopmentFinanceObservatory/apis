"""The Jev binder with the Gemini binder behind it.

`FallbackBinder` serves each quantity read and bind call from its primary, the Jev binder,
and from its fallback, the Gemini binder, when the Jev path did not give any answer: a
`jev.JevFailure` (a timeout or overrun ceiling, a 429, a 5xx, a 402, an open breaker, a
request too large to send, any other Jev error), or any other exception, which is a defect
and is logged as one. Every call it serves from the fallback is noted in the enclosing
`recording_fallbacks` record, so the request that has it can decline to cache
an answer its configured binder did not give. A successful fallback is a normal answer and
marks nothing degraded.

A part whose Jev call fell back sends its later calls straight to the fallback, so a slow
Jev costs each part one Jev ceiling (`Settings.jev_ceiling_s`), not one per call. Those
later calls log ``fallback=inherited`` on their ``binder_part`` line, so only a call whose
Jev request failed includes a ``jev_error``.

A Jev request fails before its answer is assembled, so the house policies have not run when
the fallback starts. A bind call whose Jev path raised after they ran raises
`PolicyContractError` from it, so each bind call runs them at most once whichever binder
serves it, and the part refuses.

A part may send its Jev quantity read early (`FallbackBinder.start_quantity`), before
recall, from what extraction fixed. The part's quantity read takes that answer when it
asks an equal request (`QuantityRequest` equality) and sends its request otherwise, so the
early read never changes what a part reads. An early read of the part's request that failed
is the part's failed Jev call, so the part falls back on it without a second Jev request
and a Jev outage costs the part one ceiling. One the part never asked records no failure and
falls back on nothing. One the part does not read and Jev answered costs its tokens, and
the part books its usage once, in the usage of the read that settles it or, when no
read does, from `FallbackBinder.drop_quantity`. A read that raises books it in the
enclosing `recording_llm_usage` record instead. Each early read logs one
``early_quantity`` line with its outcome and tokens.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.binding.binders.base import (
    ApplyPolicies,
    BindRequest,
    BindResult,
    PolicyContractError,
    QuantityRequest,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
from dfo_apis.search.binding.binders.jev.binder import FallbackCause, JevCall, JevFailure
from dfo_apis.search.binding.binders.part_log import Call, elapsed_ms, log_binder_part
from dfo_apis.search.runtime.clients.llm_clients import note_spent_usage, sum_usage
from dfo_apis.search.runtime.errors import LLMInfraError

if TYPE_CHECKING:
    from dfo_apis.search.binding.binders.base import Binder
    from dfo_apis.search.binding.binders.jev.binder import JevBinder
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

logger = logging.getLogger(__name__)


@dataclass
class Fallbacks:
    """The reasons of the calls a request served from a fallback binder, in call order."""

    reasons: list[FallbackCause] = field(default_factory=list)


_RECORD: ContextVar[Fallbacks | None] = ContextVar("search_binder_fallbacks", default=None)


@contextmanager
def recording_fallbacks() -> Generator[Fallbacks]:
    """Collect, for the body of the `with` block and the tasks it starts, the reason of
    each call a `FallbackBinder` serves from its fallback."""
    record = Fallbacks()
    token = _RECORD.set(record)
    try:
        yield record
    finally:
        _RECORD.reset(token)


def _note_fallback(reason: FallbackCause) -> None:
    record = _RECORD.get()
    if record is not None:
        record.reasons.append(reason)


@dataclass(frozen=True, slots=True)
class _EarlyQuantity:
    """A Jev quantity read a part sent early (`FallbackBinder.start_quantity`): its request
    and the running call."""

    request: QuantityRequest
    task: asyncio.Task[tuple[QuantityOutput, JevCall]]


type _EarlyOutcome = Literal["served", "differs", "failed", "unused"]


def _log_early(
    request: QuantityRequest,
    outcome: _EarlyOutcome,
    *,
    call: JevCall | None = None,
    error: str = "-",
) -> None:
    """Log the ``early_quantity`` line: what became of the early read of `request`'s part,
    with the tokens of `call`, the Jev request when it answered. ``served`` answered the
    part's read, ``differs`` met a different request, ``failed`` raised `error` and the
    part sent a read, and ``unused`` met no read, or one an earlier fallback of the part
    sent to the fallback."""
    logger.info(
        "early_quantity part=%s pool=%s outcome=%s error=%s jev_input_tokens=%s "
        "jev_output_tokens=%s",
        request.part,
        request.pool,
        outcome,
        error,
        "-" if call is None else call.input_tokens,
        "-" if call is None else call.output_tokens,
    )


async def _settle(early: _EarlyQuantity, outcome: _EarlyOutcome) -> dict | None:
    """The usage of `early`'s call when Jev has answered it, which the part books though it
    reads another answer, else None. A call still running is cancelled and awaited, and a
    failure is read and dropped, so nothing reports it unread. Logs `outcome`, or
    ``failed`` when the call raised."""
    task = early.task
    if not task.done():
        task.cancel()
        # The callback reads a failure that lands after a cancellation of this caller
        # interrupts the wait. `asyncio.wait` propagates that cancellation and never
        # raises the task's exception.
        task.add_done_callback(_drop_result)
        await asyncio.wait({task})
    if task.cancelled():
        _log_early(early.request, outcome)
        return None
    if (exc := task.exception()) is not None:
        _log_early(early.request, "failed", error=type(exc).__name__)
        return None
    _output, call = task.result()
    _log_early(early.request, outcome, call=call)
    return call.usage


def _drop_result(task: asyncio.Task[tuple[QuantityOutput, JevCall]]) -> None:
    if not task.cancelled():
        task.exception()


class FallbackBinder:
    """`primary` (Jev) for every call, and `fallback` (Gemini) for a call the Jev path did
    not answer. Its name and model are the primary's, which the response cache key includes.
    It serves one request, whose parts its calls name (`QuantityRequest.part`,
    `BindRequest.part`).

    A `JevFailure` falls back under its cause. Any other exception from the Jev path is
    a defect. It is logged at ERROR with its traceback and falls back under ``error``, so
    the part still answers. Every later call of a part that fell back goes to the fallback
    under the same cause without a Jev request. A bind call whose Jev path raised after the
    house policies ran on its election raises `PolicyContractError` from it instead, since
    the fallback's election would run them a second time. Cancellation propagates."""

    def __init__(self, *, primary: JevBinder, fallback: Binder) -> None:
        self.primary = primary
        self.fallback = fallback
        self._failures: dict[int, JevFailure] = {}
        self._early: dict[int, _EarlyQuantity] = {}

    @property
    def name(self) -> str:
        return self.primary.name

    @property
    def model(self) -> str:
        return self.primary.model

    @property
    def reads_query_text(self) -> bool:
        return self.primary.reads_query_text

    def start_quantity(self, request: QuantityRequest) -> None:
        """Send `request`'s Jev quantity read now, ahead of its part's
        (`read_quantity`), which takes its answer when it asks an equal request. A part with
        no index, one whose Jev call fell back, or one with an early read not yet taken
        sends none."""
        part = request.part
        if part is None or part in self._failures or part in self._early:
            return
        task = asyncio.create_task(self.primary.quantity(request))
        self._early[part] = _EarlyQuantity(request, task)

    async def drop_quantity(self, part: int) -> dict | None:
        """Drop the early quantity read of `part` (`start_quantity`) when no read of the
        part took it, and return its usage when Jev answered it, for the part to book."""
        early = self._early.pop(part, None)
        return None if early is None else await _settle(early, "unused")

    async def read_quantity(
        self, request: QuantityRequest, *, llm: SupportsLLM
    ) -> tuple[QuantityOutput, dict | None]:
        """The part's quantity read. The part's early read (`start_quantity`) of the same
        pass answers it when its request is equal, and when it failed the read falls back
        on its failure without another Jev request. Another early read is settled once this
        read is answered, and its usage, when Jev answered it, joins this read's, or the
        enclosing `recording_llm_usage` record when this read raises, so the part books
        each Jev request once."""
        started = time.perf_counter()
        part = request.part
        early = None if part is None else self._early.get(part)
        if part is None or early is None or early.request.pool != request.pool:
            return await self._read_quantity(request, llm=llm, started=started)
        del self._early[part]
        if early.request == request and part not in self._failures:
            try:
                output, call = await early.task
            except Exception as exc:
                _log_early(early.request, "failed", error=type(exc).__name__)
                failure = self._failure("quantity", exc, part=part)
                return await self._fall_back_quantity(
                    request, llm=llm, started=started, failure=failure, inherited=False
                )
            _log_early(early.request, "served", call=call)
            log_binder_part(
                call="quantity",
                binder=self.name,
                served_by=self.name,
                ms=elapsed_ms(started),
                jev=call,
            )
            return output, call.usage
        outcome: _EarlyOutcome = "differs" if early.request != request else "unused"
        try:
            output, usage = await self._read_quantity(request, llm=llm, started=started)
        except BaseException:
            note_spent_usage(await _settle(early, outcome))
            raise
        return output, sum_usage(usage, await _settle(early, outcome))

    async def _read_quantity(
        self, request: QuantityRequest, *, llm: SupportsLLM, started: float
    ) -> tuple[QuantityOutput, dict | None]:
        failure = self._earlier_failure(request.part)
        inherited = failure is not None
        if failure is None:
            try:
                output, call = await self.primary.quantity(request)
            except Exception as exc:
                failure = self._failure("quantity", exc, part=request.part)
            else:
                log_binder_part(
                    call="quantity",
                    binder=self.name,
                    served_by=self.name,
                    ms=elapsed_ms(started),
                    jev=call,
                )
                return output, call.usage
        return await self._fall_back_quantity(
            request, llm=llm, started=started, failure=failure, inherited=inherited
        )

    async def _fall_back_quantity(
        self,
        request: QuantityRequest,
        *,
        llm: SupportsLLM,
        started: float,
        failure: JevFailure,
        inherited: bool,
    ) -> tuple[QuantityOutput, dict | None]:
        answer = await self.fallback.read_quantity(request, llm=llm)
        log_binder_part(
            call="quantity",
            binder=self.name,
            served_by=self.fallback.name,
            ms=elapsed_ms(started),
            failure=failure,
            inherited=inherited,
        )
        return answer

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        started = time.perf_counter()
        policies_ran = False

        def apply_policies(
            pool: PolicyPool,
            *,
            ratings: Mapping[int, float] | None = None,
            holds: Mapping[int, bool] | None = None,
            drafts: Sequence[SlotBindingDraft] | None = None,
        ) -> PolicyChoice:
            nonlocal policies_ran
            policies_ran = True
            return request.apply_policies(pool, ratings=ratings, holds=holds, drafts=drafts)

        step: ApplyPolicies = apply_policies
        failure = self._earlier_failure(request.part)
        inherited = failure is not None
        sent = False
        if failure is None:
            try:
                result, call = await self.primary.elect(
                    dataclasses.replace(request, apply_policies=step)
                )
            except Exception as exc:
                if policies_ran:
                    raise PolicyContractError(
                        "the jev bind call raised after the house policies ran"
                    ) from exc
                sent = isinstance(exc, JevFailure)
                failure = self._failure("bind", exc, part=request.part)
            else:
                log_binder_part(
                    call="bind",
                    binder=self.name,
                    served_by=self.name,
                    ms=elapsed_ms(started),
                    jev=call,
                )
                return result, call.usage
        result, usage = await self.fallback.bind(request, llm=llm)
        if failure is not None and not inherited:
            # A Jev time books only when a request included it. A defect that raised
            # outside a request records none.
            result = dataclasses.replace(result, jev_ms=failure.call.ms if sent else None)
        log_binder_part(
            call="bind",
            binder=self.name,
            served_by=self.fallback.name,
            ms=elapsed_ms(started),
            failure=failure,
            inherited=inherited,
        )
        return result, usage

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        """The fallback's rating when the fallback answered the bind call
        (`BindResult.binder`) or no bind decision stands, else the primary's
        (`JevBinder.restated`). That covers a bind no model answered
        (`code_pinned.CODE_PINNED_BINDER`). A primary request logs a `binder_part` line for that request. A failed one falls back on nothing: it raises `LLMInfraError`, so each word
        it was asked counts as stated and the read is noted as lost, since the bind's
        rating described the shape before any value was bound."""
        decision = request.decision
        if decision is None or decision.binder == self.fallback.name:
            return await self.fallback.rate_words_stated(request, llm=llm)
        started = time.perf_counter()
        try:
            ratings, call = await self.primary.restated(request)
        except Exception as exc:
            failure = exc
            if not isinstance(failure, JevFailure):
                logger.error("jev stated call raised", exc_info=exc)
                failure = JevFailure("error", type(exc).__name__, JevCall(ms=elapsed_ms(started)))
            log_binder_part(
                call="stated",
                binder=self.name,
                served_by="-",
                ms=elapsed_ms(started),
                failure=failure,
            )
            raise LLMInfraError(f"jev stated words read: {failure.kind}") from exc
        if call is None:
            return ratings, None
        log_binder_part(
            call="stated", binder=self.name, served_by=self.name, ms=elapsed_ms(started), jev=call
        )
        return ratings, call.usage

    def _earlier_failure(self, part: int | None) -> JevFailure | None:
        """The failure an earlier call of `part` fell back on, recorded for this call as one
        that did not send any request, or None when no call of `part` fell back."""
        earlier = None if part is None else self._failures.get(part)
        if earlier is None:
            return None
        _note_fallback(earlier.reason)
        return JevFailure(earlier.reason, earlier.kind, JevCall(ms=0))

    def _failure(self, call: Call, exc: Exception, *, part: int | None) -> JevFailure:
        """`exc` as the failure a fallback records: itself when it is a `JevFailure`, else
        a defect logged at ERROR and recorded under ``error``. Later calls of `part` fall
        back on it."""
        if not isinstance(exc, JevFailure):
            logger.error("jev %s call raised; falling back to Gemini", call, exc_info=exc)
            exc = JevFailure("error", type(exc).__name__, JevCall(ms=0))
        _note_fallback(exc.reason)
        if part is not None:
            self._failures[part] = exc
        return exc
