"""Route 4, `POST /v2/search/resolve`: the answer, buffered or as a stream of events.

No event naming a dataset id leaves before the id's definition row is stored (`emitted`). The caller
is screened and then takes its place in the instance before any token or count is taken, so that a
refusal at capacity charges nothing. An answer is charged the parts its response delivered. The run
is a task outside the request, so it goes on after a client disconnects. A failure after `accepted`
is the stream's `error` event, and one before it a problem response on either transport. A refusal
of the question or a part stays inside the answer.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import Any

import jsonschema
from fastapi import APIRouter, Depends, Request, Response
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from dfo_apis.contract import code_rules, document
from dfo_apis.datasets.admission.classes import WorkClaims, WorkClass, current_classes
from dfo_apis.datasets.admission.ledger import admitting_as
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.search.models.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.answer_profile import V2, answering
from dfo_apis.search.runtime.errors import (
    ENGINE_INFRA_ERROR_EVENT,
    EngineInfraError,
    EngineInputError,
    QuestionUnread,
)
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_apis.v2.answer.base import base_answer, project_checked, withhold_quarantined
from dfo_apis.v2.answer.expand import expand_candidates, withheld
from dfo_apis.v2.answer.projection import (
    Projected,
    ProjectionContext,
    project_route,
    projection_context,
)
from dfo_apis.v2.answer.request_map import (
    BaseRequest,
    RequestInvalid,
    metered_class,
    over_part_cap,
    question_text,
    to_resolve_request,
)
from dfo_apis.v2.answer.restore import Edit, SavedSearch, warn_dropped_edits
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, address_caller, publishes, v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.edit_checks import EditChecks
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, SpendLedger
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.limits.spend import RequestSpend, live_ledger, spending
from dfo_apis.v2.naming import Named, UnnamedDataset, write_named
from dfo_apis.v2.problems import ProblemError, problem_body, problem_response
from dfo_apis.v2.search import bound_search_deps
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.work import class_full
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.runtime.executor import holding_threads
from dfo_data_tools.platform.runtime.request_deadline import request_deadline, until_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import (
    log_event,
    withholding_exception_messages,
)
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from search.engine.core import (
    RequestBudget,
    ResolveRecord,
    note_metrics,
    request_budget,
    resolve_async,
    resolve_line,
)
from search.engine.deps import SearchDeps, SearchDepsCell, pipeline_deps
from search.engine.events import InterpretationEvent, RouteEvent
from search.engine.withheld_figures import off_the_loop

logger = logging.getLogger(__name__)

PATH = "/v2/search/resolve"
KEEPALIVE_S = 15.0
RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")

_ROUTE_CODES = frozenset(
    document()["paths"][PATH]["post"]["x-problem-codes"],
)


@dataclass(frozen=True, slots=True)
class AnswerEvent:
    kind: str
    data: Mapping[str, Any]


def dumps(data: object) -> str:
    """The one JSON text of an event's data and of the buffered body."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


async def answer_events(
    body: Mapping[str, Any],
    request: ResolveRequest | BaseRequest,
    *,
    deps: SearchDeps,
    definitions: DatasetStore,
    spend: RequestSpend,
    record: ResolveRecord,
    release: str,
    store: Callable[[], DatasetStore],
    checks: Callable[[], EditChecks],
    user_agent: str | None = None,
    dropped_edits: Sequence[Edit] = (),
) -> AsyncGenerator[AnswerEvent]:
    """The answer to `body`, mapped to `request` (`mapped_request`), as its events.

    The answer waits for every leg until the hard deadline, and the readings of ambiguous names stop
    at the soft one. A part naming a quarantined id, which route 6 refuses, is withheld before any
    event leaves, so no event names the id.

    Raises `ProblemError`, which the buffered response answers with and the stream sends as its
    `error` event, and any unexpected exception, which the route answers `internal_error`.
    """
    named = Named()
    budget = request_budget(
        kind="dataset_resubmit" if isinstance(request, BaseRequest) else request.input.kind
    )
    as_of = budget.day
    emit = functools.partial(emitted, named=named, definitions=definitions, deadline=budget.hard)
    yield await emit("accepted", {"release": release, "trace_id": get_trace_id()})
    if isinstance(request, BaseRequest):
        with spending(spend):
            async with until_deadline(budget.hard):
                projected = await base_answer(
                    request,
                    deps=deps,
                    store=store(),
                    release=release,
                    as_of=as_of,
                    named=named,
                    budget=budget,
                    checks=checks(),
                    on_described=lambda: record.mark("engine"),
                )
        record.mark("project_checked")
        early = None
    else:
        question = body["question"] if "question" in body else question_text(body["parts"])
        context = projection_context(release=release, as_of=as_of, question=question)
        read = _EarlyInterpretation(question=question)

        def interpreted(reading: InterpretationEvent, offer: RouteEvent | None) -> None:
            # The parts the read found past those asked reserve before their calls are sent.
            spend.found_parts(len(reading.part_texts))
            read.read(reading, offer)

        run = asyncio.ensure_future(
            _engine_answer(
                request,
                deps=deps,
                checks=checks,
                spend=spend,
                budget=budget,
                context=context,
                record=record,
                named=named,
                on_interpretation=interpreted,
            )
        )
        try:
            await asyncio.wait({run, read.interpretation}, return_when=asyncio.FIRST_COMPLETED)
            early = read.interpretation.result() if read.interpretation.done() else None
            if early is not None:
                yield await emit("interpretation", early)
            projected = await run
        finally:
            if not run.done():
                run.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run
    answer = projected.answer
    parts = answer["parts"]
    # The quarantine read's statement and borrow run under the deadline too.
    with request_deadline(budget.hard):
        await _by_deadline(withhold_quarantined(answer, store=definitions), budget.hard)
    warn_dropped_edits(answer, dropped_edits)
    record.mark("withhold_quarantined")
    if early is None:
        interpretation: dict[str, Any] = {
            "parts": _interpretation_parts(
                [part.get("question") for part in parts], answer["question"]
            )
        }
        if "route" in answer:
            interpretation["route"] = answer["route"]
        yield await emit("interpretation", interpretation)
    # A question's or parts body's answer counts every part before its event leaves. A `base` is a
    # `read-heavy` read, counted at admission.
    metered = not isinstance(request, BaseRequest)
    await stored_rows("part", parts, named=named, definitions=definitions, deadline=budget.hard)
    record.mark("stored_rows")
    for position, part in enumerate(parts):
        if metered:
            await _by_deadline(spend.count_to(position + 1, deadline=budget.hard), budget.hard)
            record.mark("count_to")
        event = await emit("part", part)
        if position == 0:
            record.mark("first_part_emitted")
        yield event
    yield await emit("result", answer)


def _asked_parts(body: Mapping[str, Any]) -> int:
    if "base" in body:
        return 0
    return len(body["parts"]) if "parts" in body else 1


def _interpretation_parts(texts: Sequence[str | None], question: str) -> list[dict[str, Any]]:
    return [{"index": i, "question": text or question} for i, text in enumerate(texts)]


class _EarlyInterpretation:
    """The `interpretation` event the engine's reading gives before its fan-out, projected as the
    answer projects it.
    """

    def __init__(self, *, question: str) -> None:
        self._question = question
        self.interpretation: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )

    def read(self, reading: InterpretationEvent, offer: RouteEvent | None) -> None:
        if self.interpretation.done():
            return
        interpretation: dict[str, Any] = {
            "parts": _interpretation_parts(reading.part_texts, self._question)
        }
        if offer is not None:
            interpretation["route"] = project_route(
                {"mode": offer.mode, "probability": offer.probability}
            )
        self.interpretation.set_result(interpretation)


async def _by_deadline[T](work: Coroutine[Any, Any, T], deadline: float) -> T:
    """What `work` returns, or `TimeoutError` at `deadline`, a `time.monotonic` instant.

    Work due after `deadline` is never started. A worker thread still going at it runs to its end,
    and the answer keeps its permit until then (`WorkClaims`).
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        work.close()
        raise TimeoutError
    async with asyncio.timeout(remaining):
        return await work


async def emitted(
    kind: str,
    data: Mapping[str, Any],
    *,
    named: Named,
    definitions: DatasetStore,
    deadline: float,
) -> AnswerEvent:
    """The event `kind` with `data`, once the definition row of every dataset id `data` names is
    stored.

    Raises `ProblemError` (`upstream_unavailable` when the rows cannot be written, `internal_error`
    for an id missing from `named`) and `TimeoutError` at `deadline`.
    """
    await stored_rows(kind, data, named=named, definitions=definitions, deadline=deadline)
    return AnswerEvent(kind, data)


async def stored_rows(
    kind: str,
    data: object,
    *,
    named: Named,
    definitions: DatasetStore,
    deadline: float,
) -> None:
    """Store, in one statement bounded by `deadline`, the rows of the ids `data` names that `named`
    has not yet written. Raises as `emitted` does.
    """
    try:
        rows = named.unwritten(data)
    except UnnamedDataset as exc:
        logger.error(
            "route 4's %s event names %s with no definition", kind, sorted(exc.dataset_ids)
        )
        raise ProblemError(
            "internal_error", detail="The answer names a dataset it cannot store."
        ) from exc
    if rows:
        await _by_deadline(
            asyncio.to_thread(write_named, definitions, rows, deadline=deadline), deadline
        )
        named.wrote(rows)


async def _engine_answer(
    request: ResolveRequest,
    *,
    deps: SearchDeps,
    checks: Callable[[], EditChecks],
    spend: RequestSpend,
    budget: RequestBudget,
    context: ProjectionContext,
    record: ResolveRecord,
    named: Named,
    on_interpretation: Callable[[InterpretationEvent, RouteEvent | None], None],
) -> Projected:
    """The projected answer to `request`, with every id the projection mints put into `named`.

    A refusal of the ledger raises here even where code between this call and the model caught it,
    since every model call runs under a reservation.
    """
    options = request.response_options
    skip_cache = options is not None and options.skip_cache
    bound = pipeline_deps(deps, uncached=skip_cache)
    if deps.withdrawn_datasets is not None:
        deps.withdrawn_datasets.begin()

    async def run(parsed: ParsedInput) -> ResolveResponse:
        return await resolve_async(
            ResolveRequest(input=parsed, response_options=options),
            identity_version=2,
            budget=budget,
            **bound,
        )

    with (
        record.measuring(),
        spending(spend),
        # A question body posts no base: the engine reads one from the words.
        answering(replace(V2, unread_base_warned=isinstance(request.input, ParsedInput))),
    ):
        async with until_deadline(budget.hard):
            response = await resolve_async(
                request,
                identity_version=2,
                budget=budget,
                record=record,
                on_interpretation=on_interpretation,
                **bound,
            )
            if spend.refusal is not None:
                raise spend.refusal
            expanded = await expand_candidates(response, run=run, deadline=budget.soft)
            if spend.refusal is not None:
                raise spend.refusal
            if deps.withdrawn_datasets is not None:
                withdrawn = await deps.withdrawn_datasets.current()
                rows = deps.withdrawn_datasets.rows()
                expanded = await off_the_loop(
                    functools.partial(withheld, expanded, withdrawn, rows=rows), withdrawn, rows
                )
    record.mark("engine")
    # The edit checks read the graph, so the projection's worker thread ends its reads, and gives up
    # the answer's permit, at the deadline.
    with request_deadline(budget.hard):
        projected = await _by_deadline(
            project_checked(expanded, context=context, named=named, checks=checks()),
            budget.hard,
        )
    record.mark("project_checked")
    return projected


_PHASES = {None: "engine", "engine": "projection"}
"""The phase of an answer that ends after each stage `ResolveRecord.stages` can end on."""


def _log_timeout(record: ResolveRecord) -> None:
    last = record.stages[-1][0] if record.stages else None
    logger.warning(
        "route 4's answer ran out of time in its %s phase after %d ms; stages ended: %s",
        _PHASES.get(last, "delivery"),
        round((time.monotonic() - record.started) * 1000),
        ", ".join(f"{stage} at {ms} ms" for stage, ms in record.stages) or "none",
    )


_OUT_OF_TIME = TimeoutError | GraphDeadlineExceededError


def _log_failure(exc: Exception, problem: ProblemError, record: ResolveRecord) -> None:
    """Log the cause of a 5xx, which the caller is not told. The alert on searches counts the lines
    of a model or graph failure by their event.
    """
    if isinstance(exc, _OUT_OF_TIME):
        _log_timeout(record)
    if isinstance(exc, EngineInfraError):
        log_event(
            logger,
            logging.ERROR,
            ENGINE_INFRA_ERROR_EVENT,
            exc_info=exc,
            error=type(exc).__name__,
            upstream_status=getattr(exc, "upstream_status", None),
        )
    elif code_rules()[problem.code].status >= 500 and not isinstance(exc, _OUT_OF_TIME):
        logger.error("route 4's answer failed", exc_info=exc)


def problem_of(exc: BaseException) -> ProblemError:
    if isinstance(exc, ProblemError):
        return exc
    if isinstance(exc, EngineInputError):
        code = exc.code if exc.code in _ROUTE_CODES and exc.code in code_rules() else None
        if code is not None:
            return ProblemError(code, detail=str(exc), pointer=exc.pointer)
        return ProblemError("request_invalid", pointer=exc.pointer)
    if isinstance(exc, FamilyUnplaced):
        return ProblemError("facet_not_available", detail=exc.detail)
    if isinstance(exc, QuestionUnread):
        return ProblemError("service_unavailable", detail=exc.detail)
    if isinstance(exc, EngineInfraError | _OUT_OF_TIME) or _store_is_unavailable(exc):
        return ProblemError("service_unavailable", detail="The answer could not be completed.")
    return ProblemError("internal_error")


def _store_is_unavailable(exc: BaseException) -> bool:
    """Whether `exc` is the store's or the registry's, and a later try can succeed."""
    import pg8000.exceptions

    from dfo_apis.stores.database.connection import store_is_unavailable
    from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError
    from dfo_apis.stores.specs.errors import registry_is_unavailable

    if registry_is_unavailable(exc):
        return True
    raised_by_the_store = DatasetStoreConnectionError | PoolTimeoutError | pg8000.exceptions.Error
    return isinstance(exc, raised_by_the_store) and store_is_unavailable(exc)


def _served_code(exc: Exception) -> str:
    return problem_of(exc).code


@dataclass(frozen=True, slots=True)
class _Failed:
    problem: ProblemError


type _Item = AnswerEvent | _Failed

_RUNS: set[asyncio.Task[None]] = set()
"""Runs in flight, held so that a run whose request has gone is not collected."""


@dataclass(slots=True)
class Delivery:
    """The parts of one answer its response has delivered, and whether the response is done.

    Delivered means that the server's `send` returned, which does not prove the bytes reached the
    client. `sending` is the parts of a `send` that has not returned.
    """

    sent: int = 0
    sending: int = 0
    progress: int = 0
    closed: asyncio.Event = field(default_factory=asyncio.Event)


DELIVERY_WAIT_S = 5.0
"""How long a run whose events have ended waits for its response to make progress before it ends the
response and settles.
"""


class _Run:
    """One answer's events, produced by a task outside the request that keeps `permit`.

    The permit bounds compute: it is given back once the events, and every worker thread and shared
    describe they started, have ended. The part count settles to the parts the response delivered,
    so a caller is charged the parts it was sent. Model spend settles to what every call cost,
    whatever is delivered.
    """

    def __init__(
        self,
        events: AsyncGenerator[AnswerEvent],
        permit: WorkClaims,
        *,
        spend: RequestSpend,
        record: ResolveRecord,
        request: ResolveRequest | BaseRequest,
        user_agent: str | None,
    ) -> None:
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        self.delivery = Delivery()
        self.record = record
        self._spend = spend
        self._request = request
        line: contextlib.AbstractAsyncContextManager[None] = contextlib.nullcontext()
        if isinstance(request, ResolveRequest):
            line = resolve_line(
                request, record, caller=user_agent, transport="v2", served_code=_served_code
            )
        self._computed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        permit.hold(self._computed)
        task = asyncio.create_task(self._produce(events, permit, line))
        _RUNS.add(task)
        task.add_done_callback(_RUNS.discard)
        self.task = task

    async def _produce(
        self,
        events: AsyncGenerator[AnswerEvent],
        permit: WorkClaims,
        line: contextlib.AbstractAsyncContextManager[None],
    ) -> None:
        # The failure is queued for the response and read by `line`, which records it.
        with contextlib.suppress(Exception), withholding_exception_messages():
            async with line:
                try:
                    with holding_threads(permit.hold):
                        async with aclosing(events):
                            async for event in events:
                                if event.kind == "result":
                                    self._note_metrics()
                                self._queue.put_nowait(event)
                except Exception as exc:
                    problem = problem_of(exc)
                    _log_failure(exc, problem, self.record)
                    self.record.error_code = problem.code
                    self.record.spend_refused_by = getattr(problem, "refused_by", None)
                    self._note_metrics()
                    self._queue.put_nowait(_Failed(problem))
                    raise
                finally:
                    if not self._computed.done():
                        self._computed.set_result(None)
                    await self._close_spend()
                    await self._settle()

    def _note_metrics(self) -> None:
        """The metrics are logged when the response ends and the `resolve` line comes later."""
        if isinstance(self._request, ResolveRequest):
            note_metrics(self._request, self.record)

    async def _close_spend(self) -> None:
        try:
            await self._spend.close()
        except Exception:
            logger.exception("route 4's model spend was not settled")

    async def _settle(self) -> None:
        delivery = self.delivery
        sent = await self._delivered()
        if sent is None:
            # No part follows in the response, and a send in flight is charged.
            delivery.closed.set()
            sent = delivery.sent + delivery.sending
            log_event(
                logger,
                logging.WARNING,
                "route4_delivery_cut",
                trace_id=get_trace_id(),
                sent=delivery.sent,
                sending=delivery.sending,
            )
        try:
            await self._spend.settle_parts(sent)
        except Exception:
            logger.exception("route 4's part count was not settled")
        self.record.mark("settled")
        if self._spend.skipped_settles:
            log_event(
                logger,
                logging.WARNING,
                "route4_settle_skipped",
                trace_id=get_trace_id(),
                skipped=self._spend.skipped_settles,
            )

    async def _delivered(self) -> int | None:
        """`None` when there was no progress for `DELIVERY_WAIT_S`."""
        delivery = self.delivery
        while True:
            seen = delivery.progress
            try:
                async with asyncio.timeout(DELIVERY_WAIT_S):
                    await delivery.closed.wait()
            except TimeoutError:
                if delivery.progress == seen:
                    return None
                continue
            return delivery.sent

    async def next(self, timeout: float | None = None) -> _Item:
        async with asyncio.timeout(timeout):
            return await self._queue.get()


def _line_fields(spend: RequestSpend, record: ResolveRecord) -> dict[str, object]:
    """What the answer adds to its request's `v2_request` line, read when the response ends. A run
    whose client has left goes on after the line is written.
    """
    sent = next((ms for stage, ms in record.stages if stage == "first_part_sent"), None)
    return {
        **spend.log_fields(),
        **record.reading_fields(),
        "cache": record.cache,
        "first_part_ms": sent,
    }


class _Slot:
    """One open stream's seat, given back by the first `release`."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._release = release
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._release()


class _AnswerStream(StreamingResponse):
    """Gives its slot back and ends its delivery however the response ends."""

    def __init__(
        self,
        frames: AsyncIterator[str],
        *,
        slot: _Slot,
        delivery: Delivery,
        headers: Mapping[str, str],
    ):
        super().__init__(frames, media_type="text/event-stream", headers=headers)
        self._slot = slot
        self._delivery = delivery

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._slot.release()
            self._delivery.closed.set()


class _BufferedAnswer(Response):
    """The buffered answer's `200` body, which delivers its parts when its sends return without
    raising.

    A run that stopped waiting for it before it started answers `service_unavailable` instead, so no
    part leaves uncharged.
    """

    def __init__(self, body: bytes, *, parts: int, delivery: Delivery, headers: Mapping[str, str]):
        super().__init__(body, media_type="application/json", headers=headers)
        self._parts = parts
        self._delivery = delivery
        self._route_headers = headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        delivery = self._delivery
        try:
            if delivery.closed.is_set():
                late = ProblemError("service_unavailable", detail="The answer could not be sent.")
                await _problem(late, self._route_headers)(scope, receive, send)
                return
            delivery.sending = self._parts
            await super().__call__(scope, receive, send)
            delivery.sending = 0
            delivery.sent = self._parts
        finally:
            delivery.closed.set()


@dataclass(frozen=True, slots=True)
class AnswerCallers:
    principals: Principals
    caller: CallerSettings

    @classmethod
    def from_env(cls) -> AnswerCallers:
        from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

        settings = DatasetsBuildSettings.from_env()
        return cls(principals=Principals.resolve(settings=settings), caller=settings.caller)

    def caller_of(self, request: Request) -> V2Caller:
        return v2_caller(request, principals=self.principals, caller=self.caller)

    def address_of(self, request: Request) -> V2Caller:
        return address_caller(request, self.caller, grants=self.principals.parse(request).grants)

    def first_party(self, request: Request, caller: V2Caller) -> bool:
        return publishes(request, caller, principals=self.principals)


def _bound_release_id() -> str | None:
    release = bound_release_or_none()
    return release.release_id if release is not None else None


@dataclass(frozen=True, kw_only=True)
class AnswerServices:
    """What route 4 reads besides Search's dependencies.

    Omitted, `definitions` is the dataset store a `base` body is read from, and `checks` the
    Datasets runtime's, route 5's (`definitions.stored_edit_checks`).
    """

    callers: AnswerCallers
    ledger: Callable[[], SpendLedger] = live_ledger
    definitions: Callable[[], DatasetStore] | None = None
    checks: Callable[[], EditChecks] | None = None
    release_id: Callable[[], str | None] = _bound_release_id
    buckets: MinuteBuckets = field(default_factory=MinuteBuckets)

    @property
    def admission(self) -> Admission:
        return Admission(
            caller_of=self.callers.caller_of,
            address_of=self.callers.address_of,
            buckets=self.buckets,
            ledger=self.ledger,
        )


def _accepts_sse(request: Request) -> bool:
    for item in request.headers.get("accept", "").split(","):
        media, *params = (piece.strip() for piece in item.split(";"))
        if media.lower() != "text/event-stream":
            continue
        q = next((p.partition("=")[2] for p in params if p.lower().startswith("q=")), "1")
        try:
            if float(q) > 0:
                return True
        except ValueError:
            continue
    return False


@functools.cache
def _request_validator() -> jsonschema.protocols.Validator:
    root = {
        "$ref": "#/components/schemas/AnswerRequest",
        "components": document()["components"],
    }
    return jsonschema.Draft202012Validator(root)


def _check_schema(body: object) -> Mapping[str, Any]:
    """Raises `ProblemError` (`request_invalid`) with the pointer of the member that fails."""
    error = jsonschema.exceptions.best_match(_request_validator().iter_errors(body))
    if error is not None:
        if isinstance(body, Mapping) and (over := over_part_cap(body)):
            raise ProblemError("request_invalid", detail=over, pointer="/parts")
        error = _branch_error(error)
        raise ProblemError("request_invalid", detail=error.message, pointer=_pointer(error))
    assert isinstance(body, Mapping)
    return body


def mapped_request(body: Mapping[str, Any]) -> ResolveRequest | BaseRequest:
    """Raises `ProblemError` (`request_invalid`) pointing at the member the engine refuses."""
    try:
        return to_resolve_request(body)
    except RequestInvalid as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer=exc.pointer) from exc


def _branch_error(error: jsonschema.ValidationError) -> jsonschema.ValidationError:
    """The error inside the one `oneOf` branch whose required members the object has, so that the
    pointer names the member that fails there.
    """
    if error.validator != "oneOf" or not isinstance(error.instance, Mapping):
        return error
    branches = [
        index
        for index, branch in enumerate(error.validator_value)
        if branch.get("required") and error.instance.keys() >= set(branch["required"])
    ]
    if len(branches) != 1:
        return error
    inside = [e for e in error.context or () if e.relative_schema_path[0] == branches[0]]
    if not inside:
        return error
    best = jsonschema.exceptions.best_match(inside)
    return error if best is None else _branch_error(best)


def _pointer(error: jsonschema.ValidationError) -> str:
    path = [str(step) for step in error.absolute_path]
    if isinstance(error.instance, Mapping):
        if error.validator == "required":
            path += [k for k in error.validator_value if k not in error.instance][:1]
        elif error.validator == "additionalProperties" and isinstance(error.schema, Mapping):
            known = error.schema.get("properties", {})
            path += sorted(k for k in error.instance if k not in known)[:1]
    return "".join(f"/{step}" for step in path)


def _headers(window_headers: Mapping[str, str]) -> dict[str, str]:
    return {
        "Cache-Control": CacheClass.NO_STORE.cache_control,
        **window_headers,
        "Access-Control-Expose-Headers": ", ".join(RATE_LIMIT_HEADERS),
    }


def _problem(problem: ProblemError, headers: Mapping[str, str]) -> Response:
    merged = dict(headers) | dict(problem.headers or {})
    return problem_response(
        problem.code,
        detail=problem.detail,
        retry_after=problem.retry_after,
        pointer=problem.pointer,
        cause=problem.cause,
        params=problem.params,
        next_requests=problem.next_requests,
        headers=merged,
    )


def _error_frame(problem: ProblemError) -> str:
    body = problem_body(
        problem.code,
        detail=problem.detail,
        retry_after=problem.retry_after,
        pointer=problem.pointer,
        cause=problem.cause,
        params=problem.params,
        next_requests=problem.next_requests,
    )
    return f"event: error\ndata: {dumps(body)}\n\n"


def _frame(event: AnswerEvent) -> str:
    return f"event: {event.kind}\ndata: {dumps(event.data)}\n\n"


async def _frames(first: AnswerEvent, run: _Run) -> AsyncIterator[str]:
    """The stream's frames. Leaving early closes the stream and leaves the run going.

    A `part` frame is delivered when the generator resumes after yielding it. A run that stopped
    waiting has settled, so the stream ends with `service_unavailable` before any later event.
    """
    delivery = run.delivery
    yield _frame(first)
    while True:
        try:
            item = await run.next(timeout=KEEPALIVE_S)
        except TimeoutError:
            yield ": keepalive\n\n"
            continue
        delivery.progress += 1
        if delivery.closed.is_set():
            yield _error_frame(
                ProblemError("service_unavailable", detail="The answer could not be sent.")
            )
            return
        if isinstance(item, _Failed):
            yield _error_frame(item.problem)
            return
        if item.kind != "part":
            yield _frame(item)
            if item.kind == "result":
                return
            continue
        delivery.sending = 1
        yield _frame(item)
        delivery.sending = 0
        delivery.sent += 1
        delivery.progress += 1
        if delivery.sent == 1:
            run.record.mark("first_part_sent")


async def _buffered(run: _Run, headers: Mapping[str, str]) -> Response:
    while True:
        item = await run.next()
        if isinstance(item, _Failed):
            return _problem(item.problem, headers)
        if item.kind == "result":
            return _BufferedAnswer(
                dumps(item.data).encode(),
                parts=len(item.data["parts"]),
                delivery=run.delivery,
                headers=headers,
            )


def answer_router(
    cell: SearchDepsCell,
    services: AnswerServices,
    *,
    store: Callable[[], DatasetStore],
    checks: Callable[[], EditChecks],
    allowed_origins: frozenset[str],
) -> APIRouter:
    """A store that is unavailable answers its problem before any work."""
    router = APIRouter()
    checked_body = json_body(allowed_origins=allowed_origins)
    definitions_store = services.definitions or store

    async def bound_events(
        body: Mapping[str, Any],
        mapped: ResolveRequest | BaseRequest,
        spend: RequestSpend,
        record: ResolveRecord,
        definitions: DatasetStore,
        user_agent: str | None,
        dropped_edits: Sequence[Edit],
    ) -> AsyncGenerator[AnswerEvent]:
        async with bound_search_deps(cell) as deps:
            release = services.release_id()
            if release is None:
                raise ProblemError("service_unavailable", detail="No graph release is bound.")
            events = answer_events(
                body,
                mapped,
                deps=deps,
                definitions=definitions,
                spend=spend,
                record=record,
                release=release,
                store=store,
                checks=checks,
                user_agent=user_agent,
                dropped_edits=dropped_edits,
            )
            async with aclosing(events):
                async for event in events:
                    yield event

    private = APIRouter(route_class=first_party_route_class(lambda: services.callers.principals))

    @private.post("/internal/search/restore", include_in_schema=False)
    async def restore(request: Request, body: object = Depends(checked_body)) -> Response:
        return await serve(request, body, restoring=True)

    router.include_router(private)

    @router.post(PATH)
    async def post_answer(
        request: Request,
        # A default parameter, since the module's postponed annotations cannot name this function's
        # local `checked_body` inside `Annotated`.
        body: object = Depends(checked_body),
    ) -> Response:
        return await serve(request, body, restoring=False)

    async def serve(request: Request, body: object, *, restoring: bool) -> Response:
        metered = ANSWER_CLASS if restoring else metered_class(body)
        streamed = _accepts_sse(request)
        # A caller that fails its check, or whose bucket is empty, is refused first, and capacity
        # next, before the token is taken, so a refusal at capacity charges nothing.
        try:
            caller = services.admission.screen(request, metered)
        except ProblemError as refused:
            return _problem(refused, _headers({}))
        classes = current_classes()
        slot: _Slot | None = None
        if streamed:
            stream_seat = classes.take(WorkClass.stream, caller.tier)
            if stream_seat is None:
                return _problem(class_full(WorkClass.stream), _headers({}))
            slot = _Slot(stream_seat.release)
        answer_seat = classes.take(WorkClass.answer, caller.tier)
        permit = WorkClaims(answer_seat.release) if answer_seat is not None else None
        run: _Run | None = None
        try:
            if answer_seat is None or permit is None:
                return _problem(class_full(WorkClass.answer), _headers({}))
            try:
                admitted = await services.admission.admit(
                    request, metered, count_daily=False, caller=caller
                )
            except ProblemError as refused:
                return _problem(refused, _headers({}))
            headers = _headers(admitted.window.headers())
            try:
                saved = SavedSearch.read(body) if restoring else None
                checked = _check_schema({"question": saved.query} if saved else body)
                await services.admission.count_daily_request(caller, metered)
                if checked.get("skip_cache") and not services.callers.first_party(request, caller):
                    raise ProblemError(
                        "forbidden",
                        detail="skip_cache is open to first-party callers only.",
                        pointer="/skip_cache",
                    )
                mapped = mapped_request(checked)
                definitions = definitions_store()
                ledger = services.ledger()
            except ProblemError as refused:
                return _problem(refused, headers)
            user_agent = request.headers.get("user-agent")
            spend = RequestSpend(
                ledger=ledger, caller=caller, parts=_asked_parts(checked), per_answer=True
            )
            record = ResolveRecord()
            request.state.answer_fields = functools.partial(_line_fields, spend, record)
            dropped_edits = saved.edits if saved else []
            events = bound_events(
                checked, mapped, spend, record, definitions, user_agent, dropped_edits
            )
            with admitting_as(answer_seat.caller):
                run = _Run(
                    events,
                    permit,
                    spend=spend,
                    record=record,
                    request=mapped,
                    user_agent=user_agent,
                )
            if not streamed:
                response = await _buffered(run, headers)
                if isinstance(response, _BufferedAnswer):
                    run = None  # the response ends the delivery
                return response
            assert slot is not None
            first = await run.next()
            if isinstance(first, _Failed):
                return _problem(first.problem, headers)
            stream = _AnswerStream(
                _frames(first, run),
                slot=slot,
                delivery=run.delivery,
                headers=headers | {"X-Accel-Buffering": "no"},
            )
            slot = None  # the response gives it back
            run = None  # and ends the delivery
            return stream
        finally:
            if permit is not None:
                permit.drop()
            if slot is not None:
                slot.release()
            if run is not None:
                # No response delivers a part, so the run settles at once.
                run.delivery.closed.set()

    return router
