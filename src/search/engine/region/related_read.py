"""Run a definite answer's related-measures reads beside its other reads.

The pass that starts a read waits for it however the pass ends, so no read outlives the answer. A
cancelled pass cancels its tasks instead, since waiting would swallow the cancellation. A read can
delay the answer by at most its deadline. A lost or cut read leaves the Spec stating none and stops
caches storing the answer.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from typing import Any

from dfo_apis.search.families.values.measure_election import (
    entity_role_keys,
    shape_query,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    observed_measure_family,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import RequestedWindow
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.graph_reads.related import Related, read_related, related_measures
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.runtime.budgets.deadline import await_read
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import ReadBudget, note_lost_read
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.platform.runtime.executor import submit_with_context
from search.engine.region.grounding import requested_window_from_date_request
from search.engine.region.state import MeasureFamily, ResolveState

logger = logging.getLogger(__name__)

# Tests join the threads of `ReadRunner.submit`'s pools by this name prefix.
RELATED_THREAD_PREFIX = "related"


class ReadRunner:
    def start[R](self, read: Callable[[], R], *, deadline: float) -> Awaitable[R]:
        return await_read(read, deadline=deadline)

    def submit[R](self, read: Callable[[], R]) -> Future[R]:
        """Start `read` on a dedicated one-worker pool, under a copy of the caller's context."""
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=RELATED_THREAD_PREFIX)
        future = submit_with_context(pool, read)
        pool.shutdown(wait=False)
        return future


# The offline engine tests replace it with one that runs each read before returning.
read_runner = ReadRunner()


@dataclass(frozen=True, slots=True)
class LostRelated:
    """`cut` is decided as the read ends, since the answer may join it after the deadline has
    passed.
    """

    exc: Exception
    cut: bool


@dataclass(frozen=True, slots=True)
class RelatedRead:
    stat_var: str
    window: RequestedWindow | None
    task: asyncio.Task[Related | LostRelated]


@dataclass(frozen=True, slots=True)
class PendingRelated:
    stat_var: str
    future: Future[Related | LostRelated]
    budget: ReadBudget


def start_answer_related_read(state: ResolveState, mat_result: Materialised) -> None:
    """Keeps a read the pass already started if it still matches the answer, else cancels it."""
    family = _elected_measure_family(state, mat_result)
    state.measure_family = family
    related_read_for(
        state,
        stat_vars=mat_result.sv_dcids,
        measure_partition=family[0],
        places=state.place.roles.roles,
        arcs=state.shape_draft.sv_arc_facts,
        date_request=state.date_request,
    )


def _elected_measure_family(state: ResolveState, mat_result: Materialised) -> MeasureFamily:
    served_member_facts = mat_result.member_facts or {}
    role_keys = entity_role_keys(
        state.place.roles.resolved_entities,
        open_axes=state.place.roles.open_axes,
    )
    return observed_measure_family(
        state.shape_draft,
        get_index(),
        get_measure_index().axes,
        shape_query(
            state.shape_draft,
            state.bindings,
            role_keys.bound,
            open_role_keys=role_keys.open,
        ),
        # Every real resolve supplies member facts for each `StatVar`, so a missing entry raises.
        [served_member_facts[dcid] for dcid in mat_result.sv_dcids],
    )


def start_related_read(
    state: ResolveState,
    *,
    stat_vars: Sequence[str],
    measure_partition: MeasurePartition | None,
    places: Sequence[tuple[str, EntityRoleKey]],
    arcs: Mapping[str, Mapping] | None,
    date_request: DateRequest | None,
) -> RelatedRead | None:
    """Start the reads in a task for an answer that qualifies, else return None."""
    if not _qualifies(stat_vars, measure_partition, places):
        return None
    stat_var = stat_vars[0]
    window = requested_window_from_date_request(date_request)
    budget = _read_budget(state.deadline)
    read = read_runner.start(
        functools.partial(
            read_related,
            stat_var=stat_var,
            arcs=(arcs or {}).get(stat_var),
            places=[dcid for dcid, _role in places],
            window=window,
            graph=state.graph,
            deadline=budget.deadline,
        ),
        deadline=budget.deadline,
    )
    started = RelatedRead(
        stat_var=stat_var,
        window=window,
        task=asyncio.create_task(_within(read, stat_var=stat_var, budget=budget)),
    )
    state.related_reads.append(started)
    return started


async def settle_related_reads(reads: Sequence[RelatedRead]) -> None:
    """Wait for every read. One cancelled independently counts as settled, so it does not replace
    the pass's result.
    """
    await asyncio.gather(*(read.task for read in reads), return_exceptions=True)


def cancel_related_reads(reads: Sequence[RelatedRead]) -> None:
    """A running thread ends by its deadline."""
    for read in reads:
        read.task.cancel()


def related_read_for(
    state: ResolveState,
    *,
    stat_vars: Sequence[str],
    measure_partition: MeasurePartition | None,
    places: Sequence[tuple[str, EntityRoleKey]],
    arcs: Mapping[str, Mapping] | None,
    date_request: DateRequest | None,
) -> RelatedRead | None:
    held = state.related_read
    if (
        held is not None
        and list(stat_vars) == [held.stat_var]
        and measure_partition is None
        and held.window == requested_window_from_date_request(date_request)
    ):
        return held
    if held is not None:
        cancel_related_reads((held,))
    state.related_read = start_related_read(
        state,
        stat_vars=stat_vars,
        measure_partition=measure_partition,
        places=places,
        arcs=arcs,
        date_request=date_request,
    )
    return state.related_read


async def with_related(spec: Spec, read: RelatedRead | None) -> Spec:
    if read is None:
        return spec
    related = await read.task
    if isinstance(related, LostRelated):
        note_lost_read("related measures", related.exc, cut=related.cut, beside=True)
        return spec
    return stating_related(spec, related)


def submit_related_read(
    *,
    stat_vars: Sequence[str],
    measure_partition: MeasurePartition | None,
    places: Sequence[tuple[str, EntityRoleKey]],
    arcs: Mapping[str, Mapping] | None,
    window: RequestedWindow | None,
    graph: EngineGraphClient,
    request_deadline: float | None,
) -> PendingRelated | None:
    """`start_related_read` on a background thread, for the synchronous resubmit door."""
    if not _qualifies(stat_vars, measure_partition, places):
        return None
    stat_var = stat_vars[0]
    budget = _read_budget(request_deadline)
    future = read_runner.submit(
        functools.partial(
            _logged_read,
            stat_var=stat_var,
            arcs=(arcs or {}).get(stat_var),
            places=[dcid for dcid, _role in places],
            window=window,
            graph=graph,
            budget=budget,
        )
    )
    return PendingRelated(stat_var=stat_var, future=future, budget=budget)


def joined_related(pending: PendingRelated | None) -> Related | None:
    """`pending`'s result, or None. A failed or late read is noted in the caller's record as lost or
    cut.
    """
    if pending is None:
        return None
    try:
        related = pending.future.result(
            timeout=max(0.0, pending.budget.deadline - time.monotonic())
        )
    except TimeoutError as exc:
        _log_unavailable(pending.stat_var, exc)
        related = LostRelated(exc, cut=pending.budget.ran_out(exc))
    if isinstance(related, LostRelated):
        note_lost_read("related measures", related.exc, cut=related.cut, beside=True)
        return None
    return related


def settle_pending_related(pending: PendingRelated | None) -> None:
    if pending is not None:
        wait_futures([pending.future], timeout=max(0.0, pending.budget.deadline - time.monotonic()))


def stating_related(spec: Spec, related: Related | None) -> Spec:
    if related is None:
        return spec
    resolved = spec.resolved.model_copy(
        update={
            "related_group": related.group,
            "related_measures": related_measures(related, spec.definition.identity),
        }
    )
    return spec.model_copy(update={"resolved": resolved})


def _qualifies(
    stat_vars: Sequence[str],
    measure_partition: MeasurePartition | None,
    places: Sequence[tuple[str, EntityRoleKey]],
) -> bool:
    return (
        len(stat_vars) == 1
        and measure_partition is None
        and bool(places)
        and all(role == "observationAbout" for _dcid, role in places)
    )


def _read_budget(request_deadline: float | None) -> ReadBudget:
    return ReadBudget.from_now(
        settings().related_measures_timeout_s, request_deadline=request_deadline
    )


def _logged_read(*, stat_var: str, budget: ReadBudget, **kwargs: Any) -> Related | LostRelated:
    """The failure is logged here, so it surfaces however the pass ends."""
    try:
        return read_related(stat_var=stat_var, deadline=budget.deadline, **kwargs)
    except Exception as exc:
        _log_unavailable(stat_var, exc)
        return LostRelated(exc, cut=budget.ran_out(exc))


async def _within(
    read: Awaitable[Related], *, stat_var: str, budget: ReadBudget
) -> Related | LostRelated:
    try:
        return await read
    except Exception as exc:
        _log_unavailable(stat_var, exc)
        return LostRelated(exc, cut=budget.ran_out(exc))


def _log_unavailable(stat_var: str, exc: Exception) -> None:
    """Any exception but a graph failure or timeout is a defect, logged at error. The answer still
    stands, since related measures are optional.
    """
    if isinstance(exc, GraphInfraError | TimeoutError):
        logger.warning("related measures unavailable for %s: %r", stat_var, exc)
    else:
        logger.error("related measures read failed for %s", stat_var, exc_info=exc)
