"""The Jev binder with the Gemini binder behind it.

A fallback answer is recorded so the request can decline to cache it. A part that fell back sends
its later calls straight to Gemini, so a slow Jev costs each part one ceiling. Each bind call runs
the house policies at most once: a Jev path that raised after they ran does not fall back.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dfo_apis.search.binding.binders.base import (
    ApplyPolicies,
    BindRequest,
    BindResult,
    PolicyContractError,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
from dfo_apis.search.binding.binders.jev.binder import FallbackCause, JevCall, JevFailure
from dfo_apis.search.binding.binders.part_log import Call, elapsed_ms, log_binder_part
from dfo_apis.search.runtime.errors import LLMInfraError

if TYPE_CHECKING:
    from dfo_apis.search.binding.binders.base import Binder
    from dfo_apis.search.binding.binders.jev.binder import JevBinder
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

logger = logging.getLogger(__name__)


@dataclass
class Fallbacks:
    reasons: list[FallbackCause] = field(default_factory=list)


_RECORD: ContextVar[Fallbacks | None] = ContextVar("search_binder_fallbacks", default=None)


@contextmanager
def recording_fallbacks() -> Generator[Fallbacks]:
    """Collect the reason of each fallback in the `with` block and the tasks it starts."""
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


class FallbackBinder:
    """`primary` for every call, `fallback` for one it did not answer. Serves one request.

    Name and model are the primary's, which the response cache key includes. A non-`JevFailure`
    exception is a defect, logged at ERROR, and still falls back. A bind that raised after the house
    policies ran raises `PolicyContractError` instead. Cancellation propagates.
    """

    def __init__(self, *, primary: JevBinder, fallback: Binder) -> None:
        self.primary = primary
        self.fallback = fallback
        self._failures: dict[int, JevFailure] = {}

    @property
    def name(self) -> str:
        return self.primary.name

    @property
    def model(self) -> str:
        return self.primary.model

    @property
    def reads_query_text(self) -> bool:
        return self.primary.reads_query_text

    @property
    def fell_back(self) -> bool:
        return bool(self._failures)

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
            # A Jev time counts only when a request was sent.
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
        """The fallback's rating if it answered the bind call, else the primary's.

        A failed primary read does not fall back, since the bind's rating described the shape before
        values were bound. It raises `LLMInfraError`, so every asked word counts as stated.
        """
        decision = request.decision
        if decision is None or decision.binder == self.fallback.name:
            return await self.fallback.rate_words_stated(request, llm=llm)
        started = time.perf_counter()
        try:
            ratings, call = await self.primary.restated(request)
        except Exception as exc:
            if isinstance(exc, JevFailure):
                failure = _without_traceback(exc)
            else:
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
        earlier = None if part is None else self._failures.get(part)
        if earlier is None:
            return None
        _note_fallback(earlier.reason)
        return JevFailure(earlier.reason, earlier.kind, JevCall(ms=0))

    def _failure(self, call: Call, exc: Exception, *, part: int | None) -> JevFailure:
        if isinstance(exc, JevFailure):
            failure = _without_traceback(exc)
        else:
            logger.error("jev %s call raised; falling back to Gemini", call, exc_info=exc)
            failure = JevFailure("error", type(exc).__name__, JevCall(ms=0))
        _note_fallback(failure.reason)
        if part is not None:
            self._failures[part] = failure
        return failure


def _without_traceback(failure: JevFailure) -> JevFailure:
    """A copy without a traceback, which would keep the bind request and part state alive."""
    return JevFailure(failure.reason, failure.kind, failure.call)
