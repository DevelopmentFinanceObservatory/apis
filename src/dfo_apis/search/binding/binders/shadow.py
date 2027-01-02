"""The Gemini binder answering, with a second binder run beside it on a sample of calls.

The control share runs Gemini again, to measure its disagreement with itself. The served path never
awaits the shadow. Shadow tokens, degraded reads and spend stay off the caller's answer. The control
skips the LLM memo and uses a detached client, so it never takes a served connection.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.jev.binder import JevFailure
from dfo_apis.search.binding.binders.part_log import Call, elapsed_ms, log_binder_part
from dfo_apis.search.runtime.clients.llm import detached
from dfo_apis.search.runtime.clients.llm_clients import unrecorded_llm_usage
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, NoSpendScope, service_scope
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads

if TYPE_CHECKING:
    from dfo_apis.search.binding.bind import _UniversalBindOutput
    from dfo_apis.search.binding.binders.base import Binder
    from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevCall
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

logger = logging.getLogger(__name__)

type Mode = Literal["jev", "control"]

# Held so the loop does not collect tasks mid-flight, and counted against the in-flight cap.
_RUNNING: LoopLocal[set[asyncio.Task[Any]]] = LoopLocal()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Spent:
    """`None` where the request reports nothing."""

    ms: int
    questions: int | None = None
    chunks: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    jev: JevCall | None = None

    @staticmethod
    def of_jev(call: JevCall) -> _Spent:
        return _Spent(
            ms=call.ms,
            questions=call.questions,
            chunks=call.chunks,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            jev=call,
        )


class ShadowBinder:
    """`served` answers every call, so its name and model are the binder's."""

    def __init__(
        self,
        *,
        served: Binder,
        shadow: JevBinder,
        sample: float,
        control: float = 0.0,
        draw: Callable[[], float] = random.random,
    ) -> None:
        self.served = served
        self.shadow = shadow
        self.sample = sample
        self.control = control
        self._draw = draw

    @property
    def name(self) -> str:
        return self.served.name

    @property
    def model(self) -> str:
        return self.served.model

    @property
    def reads_query_text(self) -> bool:
        return self.served.reads_query_text

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        mode = self._mode()
        shadow = None
        if mode is not None:
            own_step = dataclasses.replace(
                request, apply_policies=copy.copy(request.apply_policies)
            )
            shadow = _detach(
                _jev(self.shadow.elect(own_step))
                if mode == "jev"
                else _control(self.served.bind(own_step, llm=detached(llm)))
            )
        started = time.perf_counter()
        answer = await _served(shadow, self.served.bind(request, llm=llm))
        ms = elapsed_ms(started)
        if shadow is None:
            log_binder_part(call="bind", binder="shadow", served_by=self.served.name, ms=ms)
            return answer
        shapes = request.shapes
        record: dict[str, object] = {
            "call": "bind",
            "part": request.part,
            "pass": request.pool,
            "control": mode == "control",
            "phrase": request.variable,
            "menu": [shape.shape_id for shape in shapes],
        }
        _log_when_done(
            shadow,
            record,
            served=_bind_reading(answer[0].output, shapes),
            reading=lambda result: _bind_reading(result.output, shapes),
            served_by=self.served.name,
            started=started,
        )
        return answer

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        return await self.served.rate_words_stated(request, llm=llm)

    def _mode(self) -> Mode | None:
        if self._draw() >= self.sample:
            return None
        mode: Mode = "control" if self._draw() < self.control else "jev"
        if len(_RUNNING.get(set)) >= settings().jev_shadow_max_inflight:
            return None
        return mode


async def _jev[R](call: Awaitable[tuple[R, JevCall]]) -> tuple[R, _Spent]:
    answer, jev_call = await call
    return answer, _Spent.of_jev(jev_call)


async def _control[R](call: Awaitable[tuple[R, dict | None]]) -> tuple[R, _Spent]:
    started = time.perf_counter()
    answer, usage = await call
    usage = usage or {}
    spent = _Spent(
        ms=elapsed_ms(started),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
    )
    return answer, spent


async def _isolated[T](call: Coroutine[Any, Any, T]) -> T:
    """Keep `call`'s usage and swallowed reads out of the request's records, which the task's
    context copy still points at. Spend is the service's. Raises `NoSpendScope` without a scope.
    """
    try:
        scope = service_scope()
    except NoSpendScope:
        call.close()
        raise
    spend_token = SPEND_SCOPE.set(scope)
    try:
        with unrecorded_llm_usage(), recording_degraded_reads(detached=True):
            return await call
    finally:
        SPEND_SCOPE.reset(spend_token)


def _detach[T](call: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
    task = asyncio.create_task(_isolated(call))
    running = _RUNNING.get(set)
    running.add(task)
    task.add_done_callback(running.discard)
    return task


async def _served[T](shadow: asyncio.Task[Any] | None, call: Coroutine[Any, Any, T]) -> T:
    """A served call that raises cancels the shadow."""
    try:
        return await call
    except BaseException:
        if shadow is not None:
            shadow.cancel()
        raise


def _log_when_done[R](
    shadow: asyncio.Task[tuple[R, _Spent]],
    record: dict[str, object],
    *,
    served: dict[str, object],
    reading: Callable[[R], dict[str, object]],
    served_by: str,
    started: float,
) -> None:
    """A cancelled shadow logs only the `binder_part` line."""
    call: Call = "bind"
    ms = elapsed_ms(started)

    def done(task: asyncio.Task[tuple[R, _Spent]]) -> None:
        if task.cancelled():
            log_binder_part(call=call, binder="shadow", served_by=served_by, ms=ms)
            return
        exc = task.exception()
        shadow_reading: dict[str, object] | None = None
        failure: str | None = None
        if exc is None:
            answer, spent = task.result()
            shadow_reading = reading(answer)
        elif isinstance(exc, JevFailure):
            spent, failure = _Spent.of_jev(exc.call), exc.reason
        else:
            logger.warning("shadow %s call raised", call, exc_info=exc)
            spent, failure = _Spent(ms=elapsed_ms(started)), "error"
        log_binder_part(call=call, binder="shadow", served_by=served_by, ms=ms, jev=spent.jev)
        line = record | {
            "shadow_binder": "gemini" if record["control"] else "jev",
            **_agreement(served, shadow_reading),
            "failure": failure,
            "served": served,
            "shadow": shadow_reading,
            "served_ms": ms,
            "shadow_ms": spent.ms,
            "questions": spent.questions,
            "chunks": spent.chunks,
            "input_tokens": spent.input_tokens,
            "output_tokens": spent.output_tokens,
        }
        logger.info("binder_shadow %s", json.dumps(line, separators=(",", ":")))

    shadow.add_done_callback(done)


def _agreement(
    served: dict[str, object], shadow: dict[str, object] | None
) -> dict[str, bool | None]:
    """`None` when the shadow gave no answer. Alternates compare in any order."""
    if shadow is None:
        return {"agree": None, "agree_bindings": None, "agree_also_plausible": None}
    return {
        "agree": all(served[key] == shadow[key] for key in ("shape", "ask")),
        "agree_bindings": served["bindings"] == shadow["bindings"],
        "agree_also_plausible": sorted(cast("list[str]", served["also_plausible"]))
        == sorted(cast("list[str]", shadow["also_plausible"])),
    }


def _bind_reading(output: _UniversalBindOutput, shapes: list[ShapeDraft]) -> dict[str, object]:
    """Open slots are left out, since binders differ in whether they list one."""
    elects = not output.ask and 0 <= output.chosen_shape_index < len(shapes)
    return {
        "shape": shapes[output.chosen_shape_index].shape_id if elects else None,
        "ask": bool(output.ask),
        "bindings": sorted(
            f"{draft.property_dcid}={_bound_values(draft)}"
            for draft in output.bindings
            if draft.value_dcids or draft.evidence == "requested_all"
        ),
        "also_plausible": [
            shapes[i].shape_id for i in output.also_plausible or () if 0 <= i < len(shapes)
        ],
    }


def _bound_values(draft: SlotBindingDraft) -> str:
    return "*" if draft.evidence == "requested_all" else ",".join(draft.value_dcids)
