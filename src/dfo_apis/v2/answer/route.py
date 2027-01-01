"""Route 4, `POST /v2/search/resolve`: the answer, buffered or as the five-event stream.

`answer_events` is the one sequence both transports drain. It sends `accepted` and builds the
request's one budget (`request_budget`). Its absolute deadlines bound whichever leg runs. The legs
are the describe of a `base`, or for a question or parts the engine run, buffered with its
observations under the caller's spend scope, and the readings of every ambiguous name
(`expand.expand_candidates`). The readings stop at the soft deadline. The answer waits for every
leg until the hard deadline, the one a describe it starts ends at too. A describe it joined can go
on for the request that started it (`described.DescribedParts.run_or_join`). It projects the answer
once, off the event loop (`base.project_checked`), and sends `interpretation`, then every part in
order, the same object as `result.parts[i]`, and last `result`, the answer and the buffered body.
The projection, the definition-row writes and the daily count start only before the hard deadline
and stop being awaited at it (`_by_deadline`), so no step runs the answer past its budget.

One event leaves before the run ends. When the engine reads a question or parts before its
fan-out (`resolve_async`'s `on_interpretation`), `interpretation` is sent at once. It has every
part's question as the engine reads it, and the route of a Studio offer that preceded it, and
is not sent again. A run that has no interpretation to send, such as a cached answer, sends it from
the answer.

Before the interpretation or any part leaves, a part that names a quarantined dataset id, which
route 6 refuses, becomes an `unsupported` part with the `identity_quarantined` refusal
(`base.withhold_quarantined`), so no event names the id.

Every event leaves through `emitted`, the one emit function. It walks the event's data for
every dataset id it names (part datasets, candidates, alternatives, edit bases, refusal and
base links). It takes every one's definition row from the request's `naming.Named` map, which the
projection and the described base fill. It writes the rows the request has not yet written
before the event leaves. An id missing from the map is logged and fails the answer with `500
internal_error`, and no event naming it is sent. The engine writes the durable answer
memo when its run completes, before projection. A timed-out run is not memoised, and the
memo stores the answer before its names are read, so a partial reading is not memoised
either.

The stream sends every event as `event: <kind>` and one line of JSON, and a comment every
`KEEPALIVE_S` seconds. A failure after `accepted` that would have made the buffered response
a non-2xx status is the `error` event, a problem, and ends the stream; a failure before it is
a problem response on either transport. A refusal of the question or a part stays inside the
answer. The buffered body is the `result` event's data, or the problem with its status.

The run is a task outside the request, so it writes its definition rows and the memo after a client
disconnects. Every instance bounds two things apart from v1's streams and the version request's
open waits. One is the answers whose work runs (`ActiveAnswers`), buffered and streamed alike.
Every answer keeps its permit until its run's events end, a run whose client has gone included, and
until every worker thread and shared describe the run started has ended, one it left at a deadline
included (`executor.holding_threads`). Delivering the answer is outside the permit. The other is
the open answer streams (`OpenStreams`), a stream taking a slot until its socket closes.

An answer to a question or parts stores the definitions it names, so while `DFO_V2_IDENTITY`
is off (`stores.specs.runtime.opens_new_definitions`) the route answers those bodies `503
service_unavailable` and answers a `base` alone.

Before any work the route screens the caller (`admission.Admission.screen`): `401 unauthenticated`
for a caller principal that fails its check, and `429 rate_limited` for an empty per-minute bucket,
neither taking a token. It then takes its place in the instance, a work permit and, for a stream, a
socket slot, so a `503 capacity_exhausted` charges nothing. It then admits the request
(`admission.Admission.admit`) as its metered class: `answer` for a question or parts, `read-heavy`
for a base. Admission takes the per-minute token before the body is parsed. A base adds one to the
caller's daily `read-heavy` count once its body passes the schema, so a malformed body is not
counted. It then refuses `skip_cache` from a caller without the Datasets publish principal with `403
forbidden`, and maps the body to the engine's request (`mapped_request`, `400 request_invalid` with
a pointer for a body the engine's request models refuse). The parts an answer asks are counted in
the caller's daily `answer` count by the answer's first reservation, in the same statement
(`RequestSpend`). Parts no reservation counted are those of an answer that did not call a model and
a question's parts past its first. They are counted under the hard deadline on either transport, a
part at a time after the answer's rows are written and before its `part` event leaves. Every count
is a reservation. The run owns the count. Every exit of the answer, a failure, a cut or a success,
settles it to the parts the response delivered once the response has ended (`_Run`, `Delivery`). So
an answer is charged the parts it delivered, a stream whose client left is charged the `part` frames
sent before it left. A buffered answer that fails or whose client left before the body is charged
none. Every admitted response has the bucket's `X-RateLimit-*` headers. A capacity refusal takes
nothing from the bucket and has none.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import threading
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
from dfo_apis.datasets.admission.classes import (
    ANSWER_LIMIT,
    STREAM_LIMIT,
    WorkClaims,
    WorkClass,
    current_classes,
)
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
    graph_read_cut,
)
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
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
from dfo_apis.v2.answer.restore import SavedSearch, warn_stale_edits
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, address_caller, publishes, v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.edit_checks import EditChecks
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, READ_HEAVY_CLASS, SpendLedger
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
OPEN_STREAMS_PER_INSTANCE = STREAM_LIMIT
"""Open streams an instance serves at once, the version request's figure for open waits
(`runtime.OPEN_WAITS_PER_INSTANCE`)."""
ACTIVE_ANSWERS_PER_INSTANCE = ANSWER_LIMIT
"""Answers whose work an instance runs at once, buffered and streamed together, the same
figure as its open streams."""
RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
_CLOSED_RETRY_AFTER_S = 3600
"""Seconds the refusal of a question asks a caller to wait while `DFO_V2_IDENTITY` is off, which
a deployment alone changes."""

_ROUTE_CODES = frozenset(
    document()["paths"][PATH]["post"]["x-problem-codes"],
)


@dataclass(frozen=True, slots=True)
class AnswerEvent:
    """One event of the answer sequence: `kind` is `accepted`, `interpretation`, `part` or
    `result`, and `data` its contract object."""

    kind: str
    data: Mapping[str, Any]


def dumps(data: object) -> str:
    """The one JSON text of an event's data and of the buffered body."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- the sequence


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
    saved: SavedSearch | None = None,
) -> AsyncGenerator[AnswerEvent]:
    """The answer to `body`, a route 4 body that passed the contract's `AnswerRequest`
    schema, mapped to `request` (`mapped_request`), as its events (module docstring). A
    `base` body reads its stored definition from the dataset store `store` returns. The
    definition rows go to `definitions`. Every edit the answer offers is checked by the checks
    `checks` returns, route 5's. The model calls reserve through `spend`, which counts every
    part of a question or parts body before its event leaves. The run settles the count
    (`_Run`). The engine's end and every stage after it are marked on `record` (`ResolveRecord.mark`).

    Raises:
        ProblemError: the failure the buffered response answers with, and the stream's
            `error` event after `accepted`.
        Exception: an unexpected failure, which the route answers `internal_error`.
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
        stale: list[int] = []
    else:
        question = body["question"] if "question" in body else question_text(body["parts"])
        context = projection_context(release=release, as_of=as_of, question=question)
        read = _EarlyInterpretation(question=question)

        def interpreted(reading: InterpretationEvent, offer: RouteEvent | None) -> None:
            # The parts the read found past those asked reserve before their calls are sent.
            spend.found_parts(len(reading.part_texts))
            # Only the edited answer describes a restored link.
            if saved is None:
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
                saved=saved,
            )
        )
        try:
            await asyncio.wait({run, read.interpretation}, return_when=asyncio.FIRST_COMPLETED)
            early = read.interpretation.result() if read.interpretation.done() else None
            if early is not None:
                yield await emit("interpretation", early)
            projected, stale = await run
        finally:
            if not run.done():
                run.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run
    answer = projected.answer
    parts = answer["parts"]
    # The quarantine read's statement and borrow run under the deadline too
    # (`quarantined_named`).
    with request_deadline(budget.hard):
        await _by_deadline(withhold_quarantined(answer, store=definitions), budget.hard)
    if stale:
        warn_stale_edits(answer, stale)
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
    # A question's or parts body's answer counts every part before its event leaves, on
    # either transport. A `base` is a `read-heavy` read, counted at admission.
    metered = not isinstance(request, BaseRequest)
    # One write stores every part's rows, before the first part leaves.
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
    """The parts a body asks before the engine reads it: none for a `base`, which is a
    `read-heavy` read, one for a question, and one per part of a `parts` body."""
    if "base" in body:
        return 0
    return len(body["parts"]) if "parts" in body else 1


def _interpretation_parts(texts: Sequence[str | None], question: str) -> list[dict[str, Any]]:
    """The `interpretation` event's parts: every part's question is the text the part answers,
    the engine's `variable_text` that the projection puts on `result.parts[i]`, or `question`,
    the answer's question, for a part with none."""
    return [{"index": i, "question": text or question} for i, text in enumerate(texts)]


class _EarlyInterpretation:
    """The `interpretation` event the engine's reading gives before its fan-out. It has every part's
    question from the text the part will answer (`InterpretationEvent.part_texts`), as the
    answer's parts state it. It also has the route of the Studio offer that preceded it, projected as
    the answer projects it. `interpretation` resolves on the first reading."""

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

    Work due after `deadline` is never started. A worker thread still going at it cannot be
    stopped and runs to its end, and the answer keeps its permit until then (`WorkClaims`).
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
    """The event `kind` with `data`, once the definition row of every dataset id `data` names
    is stored (`stored_rows`).

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written, and
            `internal_error`, logged, when `data` names an id missing from `named`.
        TimeoutError: the rows were not written by `deadline`.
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
    """Store the definition row of every dataset id `data`, a `kind` event's data, names:
    the rows `named` has not yet written go to `definitions` in one statement, bounded by
    `deadline` (`_by_deadline`).

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written, and
            `internal_error`, logged, when `data` names an id missing from `named`.
        TimeoutError: the rows were not written by `deadline`.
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
        # The write's statement runs under the deadline too (`write_definition_rows`).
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
    saved: SavedSearch | None = None,
) -> tuple[Projected, list[int]]:
    """Return the edited answer and the indices of skipped edits after projection,
    putting every id the projection mints into `named`. The run fills `record`, the request's
    `resolve` line (`_Run`), and marks the projection on it. The line's request counts and
    processor time cover the edited run and the readings too (`ResolveRecord.measuring`). The
    run and the readings share `budget`. The readings stop at its soft deadline and both end at
    its hard one.
    `on_interpretation` gets the engine's reading, and any Studio offer before it, while the
    run goes on (`resolve_async`). The projection starts only before the hard deadline and is
    awaited at most as long as it (`_by_deadline`). The graph reads its edit checks make run
    under the same deadline (`request_deadline`), so a cut projection's worker thread ends
    its reads, and gives up the answer's permit, at the deadline too.

    A refusal of the ledger raises here even where code between this call and the model
    caught it, since every model call runs under a reservation. The run answers under
    `answer_profile.V2`, and on a parts body it warns of a posted base it reads no base from.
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
            stale: list[int] = []
            if saved is not None:
                # The fresh reading supplies only the edit bases. Project and store the
                # edited answer once, under the same release, spend and hard deadline.
                edited, stale = saved.apply(response)
                if edited is not None:
                    response = await resolve_async(
                        edited, identity_version=2, budget=budget, **bound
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
    # The edit checks read the graph, so their reads keep the request deadline.
    with request_deadline(budget.hard):
        projected = await _by_deadline(
            project_checked(expanded, context=context, named=named, checks=checks()),
            budget.hard,
        )
    record.mark("project_checked")
    return projected, stale


_PHASES = {None: "engine", "engine": "projection"}
"""The phase of an answer that ends after each stage `ResolveRecord.stages` can end on, the
rest being the writes of its rows."""


def _log_timeout(record: ResolveRecord) -> None:
    """Log the phase the deadline ended an answer in, the milliseconds from the request's
    start to that end, and those of every stage before it."""
    last = record.stages[-1][0] if record.stages else None
    logger.warning(
        "route 4's answer ran out of time in its %s phase after %d ms; stages ended: %s",
        _PHASES.get(last, "delivery"),
        round((time.monotonic() - record.started) * 1000),
        ", ".join(f"{stage} at {ms} ms" for stage, ms in record.stages) or "none",
    )


_OUT_OF_TIME = TimeoutError | GraphDeadlineExceededError


def _log_failure(exc: Exception, problem: ProblemError, record: ResolveRecord) -> None:
    """Log the cause of an answer that ends in a 5xx, which the caller is not told. The alert on
    searches counts the lines of a model or graph failure by their event."""
    if isinstance(exc, _OUT_OF_TIME):
        _log_timeout(record)
    if isinstance(exc, EngineInfraError) or graph_read_cut(exc):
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
    """The `/v2` problem route 4 answers for `exc`."""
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


# ---------------------------------------------------------------- the run


@dataclass(frozen=True, slots=True)
class _Failed:
    problem: ProblemError


type _Item = AnswerEvent | _Failed

_RUNS: set[asyncio.Task[None]] = set()
"""Runs in flight, held so a run whose request has gone is not collected."""


class ActiveAnswers:
    """The answers whose work runs in this process, at most `instance_limit`, buffered and
    streamed alike. An answer keeps its permit (`WorkClaims`) from `try_acquire`, before any
    count is charged, until the route has answered and its run's events, and every worker
    thread and shared describe the run started, have ended, a run whose client has gone included."""

    def __init__(self, instance_limit: int = ACTIVE_ANSWERS_PER_INSTANCE) -> None:
        self.instance_limit = instance_limit
        self.active = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> WorkClaims | None:
        """A permit, or `None` when `instance_limit` answers are running."""
        with self._lock:
            if self.active >= self.instance_limit:
                return None
            self.active += 1
        return WorkClaims(self._release)

    def _release(self) -> None:
        with self._lock:
            self.active -= 1


@dataclass(slots=True)
class Delivery:
    """The parts of one answer its response has delivered, and whether the response is done.

    Delivered means, on a stream, that the server's `send` of the part's `part` frame
    returned (`_frames`), and in a buffered answer, that the response's sends returned
    without raising (`_BufferedAnswer`). Neither proves the bytes reached the client: a
    server buffers what it was handed, and a client can go after its last send. `sending` is
    the parts of a `send` that has not returned. `progress` counts the items the response has
    taken from the run and the parts it has sent. `closed` is set when the response has
    ended, however it ended, or when the run stops waiting for it (`DELIVERY_WAIT_S`), which
    ends the response before it sends another part.
    """

    sent: int = 0
    sending: int = 0
    progress: int = 0
    closed: asyncio.Event = field(default_factory=asyncio.Event)


DELIVERY_WAIT_S = 5.0
"""How long a run whose events have ended waits for its response to make progress
(`Delivery.progress`) before it ends the response (`Delivery.closed`) and settles."""


class _Run:
    """One answer's events, produced by a task outside the request that keeps `permit`.

    The permit bounds compute: the run gives it back when its events, and every worker thread and
    shared describe they started, have ended. The run owns the answer's part count. Once its events
    end, on every path, it waits for the response to end (`Delivery.closed`), as long as the
    response takes an item or sends a part at least every `DELIVERY_WAIT_S`. It then settles the
    parts `spend` counted to those the response delivered (`RequestSpend.settle_parts`), so a
    caller is charged the parts it was sent and no others. Model spend settles once, to what every
    call cost, when the events end, whatever is delivered (`RequestSpend.close`). `line` wraps the
    run and the settlement, and writes the request's `resolve` line (`resolve_line`) after both,
    with `record`'s stages.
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
        """Note the resolve's fields on the request's metrics before the response leaves,
        since the metrics are logged when the response ends and the line comes later."""
        if isinstance(self._request, ResolveRequest):
            note_metrics(self._request, self.record)

    async def _close_spend(self) -> None:
        """Settle the answer's model spend once its events have ended, before the response
        has delivered them (`RequestSpend.close`)."""
        try:
            await self._spend.close()
        except Exception:
            logger.exception("route 4's model spend was not settled")

    async def _settle(self) -> None:
        """Settle the parts counted to those delivered once the response has ended."""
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
        """The parts delivered once the response has ended, or None when there was no progress
        for `DELIVERY_WAIT_S`."""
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
        """The next event or the failure, or `TimeoutError` after `timeout` seconds."""
        async with asyncio.timeout(timeout):
            return await self._queue.get()


# ---------------------------------------------------------------- the route


def _line_fields(spend: RequestSpend, record: ResolveRecord) -> dict[str, object]:
    """What the answer adds to its request's `v2_request` line (`mount.RequestLine`), read when
    the response ends: its model use, its response cache outcome, and on a stream the milliseconds
    to its first part. A run whose client has left goes on after the line is written."""
    sent = next((ms for stage, ms in record.stages if stage == "first_part_sent"), None)
    return {**spend.log_fields(), "cache": record.cache, "first_part_ms": sent}


class OpenStreams:
    """The answer streams open in this process, at most `instance_limit`. A stream has its
    slot from `try_open` until `close`; route 4 closes through `_Slot`, which closes once."""

    def __init__(self, instance_limit: int = OPEN_STREAMS_PER_INSTANCE) -> None:
        self.instance_limit = instance_limit
        self.open = 0
        self._lock = threading.Lock()

    def try_open(self) -> bool:
        with self._lock:
            if self.open >= self.instance_limit:
                return False
            self.open += 1
            return True

    def close(self) -> None:
        with self._lock:
            self.open -= 1


class _Slot:
    """One open stream's slot in `streams`, given back by the first `release`."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._release = release
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._release()


class _AnswerStream(StreamingResponse):
    """The answer stream, which gives its slot back and ends its delivery however the
    response ends: its frames finished, the client gone before the first frame, or the send
    cancelled."""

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
    """The buffered answer's `200` body, which delivers its `parts` parts when its sends return
    without raising (`Delivery`); a send that raises, as a server's does for a client that
    has gone, delivers none. A run that stopped waiting for it before it started
    (`DELIVERY_WAIT_S`) answers `service_unavailable` instead, so no part leaves
    uncharged."""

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
    """How route 4 knows its caller, from the Datasets principals and the caller settings."""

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
        """Whether the caller may use the first-party answer options (`callers.publishes`)."""
        return publishes(request, caller, principals=self.principals)


def _bound_release_id() -> str | None:
    release = bound_release_or_none()
    return release.release_id if release is not None else None


@dataclass(frozen=True, kw_only=True)
class AnswerServices:
    """What route 4 reads besides Search's dependencies. Every instance keeps one.

    `definitions` returns the store the definition rows go to. Omitted, the rows go to the
    dataset store the route reads a `base` body from, the Datasets runtime's store, which the
    `/v2` app's lifespan builds once over a borrow of the shared pool and releases. `checks`
    returns the checks every offered edit is checked by; omitted, they are the Datasets
    runtime's, route 5's (`definitions.stored_edit_checks`). Routes 4 and 7 read the same.
    """

    callers: AnswerCallers
    ledger: Callable[[], SpendLedger] = live_ledger
    definitions: Callable[[], DatasetStore] | None = None
    checks: Callable[[], EditChecks] | None = None
    release_id: Callable[[], str | None] = _bound_release_id
    buckets: MinuteBuckets = field(default_factory=MinuteBuckets)
    streams: OpenStreams = field(default_factory=OpenStreams)
    answers: ActiveAnswers = field(default_factory=ActiveAnswers)

    @property
    def admission(self) -> Admission:
        """The search group's admission over these callers, buckets and ledger."""
        return Admission(
            caller_of=self.callers.caller_of,
            address_of=self.callers.address_of,
            buckets=self.buckets,
            ledger=self.ledger,
        )


def _accepts_sse(request: Request) -> bool:
    """Whether `Accept` names `text/event-stream` with a nonzero `q`."""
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
    """`body` when it passes the contract's `AnswerRequest` schema.

    Raises:
        ProblemError: `request_invalid`, with the pointer of the member that fails.
    """
    error = jsonschema.exceptions.best_match(_request_validator().iter_errors(body))
    if error is not None:
        if isinstance(body, Mapping) and (over := over_part_cap(body)):
            raise ProblemError("request_invalid", detail=over, pointer="/parts")
        error = _branch_error(error)
        raise ProblemError("request_invalid", detail=error.message, pointer=_pointer(error))
    assert isinstance(body, Mapping)
    return body


def mapped_request(body: Mapping[str, Any]) -> ResolveRequest | BaseRequest:
    """The engine request `body`, a body that passed the schema, asks (`to_resolve_request`).

    Raises:
        ProblemError: `request_invalid`, with the pointer of the member the engine's request
            models refuse.
    """
    try:
        return to_resolve_request(body)
    except RequestInvalid as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer=exc.pointer) from exc


def _branch_error(error: jsonschema.ValidationError) -> jsonschema.ValidationError:
    """The error inside the one `oneOf` branch whose required members the object has, such
    as the `base` branch for a body with `base`, so the pointer names the member that fails
    there. An object that has the required members of no branch or of several keeps the
    `oneOf` error."""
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
    """The JSON pointer of the member `error` refuses: a missing required member or an
    unexpected one by name, any other by the path to it."""
    path = [str(step) for step in error.absolute_path]
    if isinstance(error.instance, Mapping):
        if error.validator == "required":
            path += [k for k in error.validator_value if k not in error.instance][:1]
        elif error.validator == "additionalProperties" and isinstance(error.schema, Mapping):
            known = error.schema.get("properties", {})
            path += sorted(k for k in error.instance if k not in known)[:1]
    return "".join(f"/{step}" for step in path)


def _headers(window_headers: Mapping[str, str]) -> dict[str, str]:
    """The headers of every route 4 response: `no-store` and the rate-limit headers, exposed
    to browser scripts."""
    return {
        "Cache-Control": CacheClass.NO_STORE.cache_control,
        **window_headers,
        "Access-Control-Expose-Headers": ", ".join(RATE_LIMIT_HEADERS),
    }


def _problem(problem: ProblemError, headers: Mapping[str, str]) -> Response:
    """The problem response for `problem`, with `headers` overridden by the problem's headers."""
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
    """The stream's frames, from `first` to `result` or `error`, with a comment every
    `KEEPALIVE_S` seconds. Leaving early closes the stream and leaves the run going.

    A `part` frame is delivered when the generator resumes after yielding it, which is when
    the server's `send` of it returned (`Delivery`). A run that stopped waiting for the
    stream (`DELIVERY_WAIT_S`) has settled, so the stream ends with `service_unavailable`
    before any later event."""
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
    """The buffered response: the `result` event's data, or the failure's problem."""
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
    """Route 4 over the Search dependencies in `cell`, reading the stored definition a
    `base` body names from the dataset store `store` returns. The definition rows go to
    `services.definitions`, or to `store` when it is omitted, and every offered edit is
    checked by the checks `checks` returns. A store that is unavailable answers its problem
    before any work."""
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
        saved: SavedSearch | None,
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
                saved=saved,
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
        # A default parameter, since the module's postponed annotations cannot name this
        # function's local `checked_body` inside `Annotated`.
        body: object = Depends(checked_body),
    ) -> Response:
        return await serve(request, body, restoring=False)

    async def serve(request: Request, body: object, *, restoring: bool) -> Response:
        metered = ANSWER_CLASS if restoring else metered_class(body)
        reads = metered == READ_HEAVY_CLASS
        streamed = _accepts_sse(request)
        # A caller that fails its check, or whose bucket is empty, is refused first, and
        # capacity next, before the token is taken, so a refusal at capacity charges nothing.
        try:
            caller = services.admission.screen(request, metered)
        except ProblemError as refused:
            return _problem(refused, _headers({}))
        if not reads and not identity_runtime.opens_new_definitions():
            return _problem(
                ProblemError(
                    "service_unavailable",
                    detail="New questions are not answered now. A stored dataset is, by its `base`.",
                    retry_after=_CLOSED_RETRY_AFTER_S,
                ),
                _headers({}),
            )
        classes = current_classes()
        slot: _Slot | None = None
        if streamed:
            if classes is not None:
                stream_seat = classes.take(WorkClass.stream, caller.tier)
                if stream_seat is None:
                    return _problem(class_full(WorkClass.stream), _headers({}))
                slot = _Slot(stream_seat.release)
            elif services.streams.try_open():
                slot = _Slot(services.streams.close)
            else:
                return _problem(
                    ProblemError("capacity_exhausted", detail="Too many answers are streaming."),
                    _headers({}),
                )
        answer_seat = classes.take(WorkClass.answer, caller.tier) if classes is not None else None
        if classes is None:
            permit = services.answers.try_acquire()
        else:
            permit = WorkClaims(answer_seat.release) if answer_seat is not None else None
        run: _Run | None = None
        try:
            if permit is None:
                return _problem(
                    class_full(WorkClass.answer)
                    if classes is not None
                    else ProblemError("capacity_exhausted", detail="Too many answers are running."),
                    _headers({}),
                )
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
            # The run settles the parts `spend` counts once the response has delivered them.
            spend = RequestSpend(
                ledger=ledger, caller=caller, parts=_asked_parts(checked), per_answer=True
            )
            record = ResolveRecord()
            request.state.answer_fields = functools.partial(_line_fields, spend, record)
            events = bound_events(checked, mapped, spend, record, definitions, user_agent, saved)
            with (
                admitting_as(answer_seat.caller)
                if answer_seat is not None
                else contextlib.nullcontext()
            ):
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
