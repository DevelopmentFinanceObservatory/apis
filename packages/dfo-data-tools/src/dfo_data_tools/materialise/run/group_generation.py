from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_analysis_engine.run.anchor import SharedYear
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.results import observation_columns
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.member_conversion import MemberConversionPlan
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.facets.candidates import (
    MemberProbe,
    default_scope_of,
)
from dfo_data_tools.materialise.facets.facets import probe_collection_candidates
from dfo_data_tools.materialise.facets.group_facets import (
    group_breadth,
    group_variable_breadth,
    select_group_facets,
)
from dfo_data_tools.materialise.facets.held_runs import read_runs
from dfo_data_tools.materialise.facets.selection import FacetSelection, selected_continued_series
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.content_version import stream_frame_sha256
from dfo_data_tools.materialise.frames.frame_build import (
    ParquetFrameSink,
    build_frame_from_member_tables,
    fold_method_periods,
    period_grains,
)
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import EntityCurrencies, resolve_entity_currencies
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import (
    NO_DEFAULT_SCOPE,
    AvailabilityReader,
    DefaultPlaceScope,
)
from dfo_data_tools.materialise.run.generation import (
    MemberFetchPlan,
    ShapeChunk,
    dispatch_refresh,
    generate_chunk,
    plan_collection_chunks,
    plan_conversion,
    planning_graph,
    require_pinned_period,
    servable_rows,
    shared_probe_year,
)
from dfo_data_tools.materialise.run.served_rows import (
    ElectedRead,
    GroupOutcome,
    MemberElection,
    RawRowBudget,
    ReadLog,
    admitted,
    bare_stat_var_ref,
    check_servable_ceiling,
    convert_by_series,
    elected_entities,
    family_latest_year,
    latest_years,
    read_series,
    served_series,
    share_totals,
    stated_unit_entries,
)
from dfo_data_tools.materialise.vocabulary.ceiling import check_ceiling
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.materialise.vocabulary.errors import MixedGrainError
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    LatestYear,
    ReadSeries,
    compute_applied_window,
    latest_period,
    recorded_period,
)
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.timings import phase

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest


FRAME_CHUNK_TARGET_ROWS = 100_000
"""Members stay whole and sort by dcid, so each chunk's keys are above the last, as streaming frame
hashing requires.
"""


_DISPATCH_CHUNK_TARGET_MEMBERS = 16
"""Fetching members per combined request, whatever the concurrency.

One shared scope with only `member_concurrency` lanes would put the whole group in the first wave.
This bounds the completed member tables held ahead of the oldest unconsumed chunk.

A larger target fetches no faster, since the slowest reply sets the time, and lowers the sync
estimate, so a large composite could fall within `sync_budget_requests` and run inline. Past about
70 variables over 254 places, one request starts to fail.
"""


_DISPATCH_LANE_FLOOR = 4
"""A small group still spreads over the fetch workers; a floor rising with the workers would only
add requests, and with them the sync estimate.
"""


DISPATCH_LOOK_AHEAD_POOLS = 2
"""Bounds the completed chunks waiting on a stalled one."""


def dispatch_lanes(member_concurrency: int, request_count: int) -> int:
    """Admission estimates use the same formula, so predicted and dispatched request counts agree."""
    return max(
        min(member_concurrency, _DISPATCH_LANE_FLOOR),
        math.ceil(request_count / _DISPATCH_CHUNK_TARGET_MEMBERS),
    )


class _PooledCoverageTotals:
    def __init__(self, *, shared_roles: tuple[str, ...]) -> None:
        self.rows = 0
        self.entity_refs: dict[str, frozenset[str | int]] = {
            label: frozenset() for label in (*shared_roles, "years")
        }
        self.served: dict[str, set[str]] = {}
        self.year_min: int | None = None
        self.year_max: int | None = None

    def fold(self, chunk_table: pa.Table, *, shared_roles: tuple[str, ...]) -> None:
        """Call before the member tables are released."""
        self.rows += chunk_table.num_rows
        chunk_coverage = columnar.coverage(
            chunk_table, declared_roles=shared_roles, applied_window=None
        )
        for label, refs in chunk_coverage.entity_refs.items():
            self.entity_refs[label] = self.entity_refs[label] | refs
        for role, dcids in columnar.served_entities_by_role(
            chunk_table, roles=shared_roles
        ).items():
            self.served.setdefault(role, set()).update(dcids)
        bounds = columnar.served_year_bounds(chunk_table)
        if bounds is not None:
            chunk_min, chunk_max = bounds
            self.year_min = chunk_min if self.year_min is None else min(self.year_min, chunk_min)
            self.year_max = chunk_max if self.year_max is None else max(self.year_max, chunk_max)

    def year_bounds(self) -> tuple[int, int] | None:
        if self.year_min is None or self.year_max is None:
            return None
        return self.year_min, self.year_max


def _probe_group_members(
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    availability: AvailabilityReader,
    coverage_index: CoverageIndex | None,
    deadline: float | None,
) -> tuple[MemberProbe, ...]:
    probed_members = probe_collection_candidates(
        requests,
        graph=graph,
        availability=availability,
        settle=True,
        coverage=coverage_index,
        deadline=deadline,
    )
    return tuple(
        admitted(probe, request) for probe, request in zip(probed_members, requests, strict=True)
    )


@dataclass(frozen=True)
class _GroupPlan:
    """The group's shared selections and per-member fetch plans, in request order.

    Members left out serve nothing: `off_cadence_members` have points in the window at another
    observation period (grain), `out_of_window_members` have points only outside it, and
    `unserved_members` sit under another source, unit or method.
    """

    selections: dict[str, FacetSelection]
    plans: list[MemberFetchPlan]
    off_cadence_members: tuple[str, ...] = ()
    out_of_window_members: tuple[str, ...] = ()
    unserved_members: tuple[str, ...] = ()


def _plan_group_members(
    requests: Sequence[MaterialisationRequest],
    probes: Sequence[MemberProbe],
    *,
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache | None,
    deadline: float | None,
) -> _GroupPlan:
    """One shared facet selection, then each member's conversion plan.

    Members dispatch only facets at the group's one cadence. A request-form unit with no rate cache
    raises `MaterialisationUsageError`.
    """
    graph = planning_graph(requests, graph=graph)
    group = select_group_facets(
        requests,
        [probe.candidates for probe in probes],
        graph=graph,
        breadth=group_breadth(probes, window=requests[0].window),
        variable_breadth=group_variable_breadth(probes),
    )
    election = group.election
    selections = election.selections
    conversion_plans = [
        None
        if index in group.unserved
        else plan_conversion(
            request=request,
            selections=selections,
            graph=graph,
            sdmx=sdmx,
            rate_cache=rate_cache,
            deadline=deadline,
        )
        for index, request in enumerate(requests)
    ]
    plans = [
        MemberFetchPlan(
            selections=selections,
            dispatch_ids=group.dispatch_ids[index],
            admission=probes[index].admission,
            conversion_plan=conversion_plans[index],
            continuing_ids=group.continuing_ids[index],
            unserved=index in group.unserved,
        )
        for index in range(len(requests))
    ]
    # `None` when the member is counted or unpopulated.
    uncounted = [
        (request.stat_var, kind) for request, kind in zip(requests, group.uncounted, strict=True)
    ]
    return _GroupPlan(
        selections=selections,
        plans=plans,
        off_cadence_members=tuple(ref for ref, kind in uncounted if kind == "off_cadence"),
        out_of_window_members=tuple(ref for ref, kind in uncounted if kind == "out_of_window"),
        unserved_members=tuple(ref for ref, kind in uncounted if kind == "unserved"),
    )


def _dispatches_member_provenance(
    probes: Sequence[MemberProbe], plans: Sequence[MemberFetchPlan]
) -> bool:
    """Chunks share one column order, so `reporting_organisation` is decided before any is read."""
    return any(
        candidate.provenance_id is not None
        and dataset_of(candidate.provenance_id) != candidate.provenance_id
        for probe, plan in zip(probes, plans, strict=True)
        for candidate in probe.candidates
        if candidate.facet_id in plan.dispatch_ids
    )


def _empty_group_plan(probes: Sequence[MemberProbe]) -> _GroupPlan:
    return _GroupPlan(
        selections={},
        plans=[
            MemberFetchPlan(
                selections={}, dispatch_ids=(), admission=probe.admission, conversion_plan=None
            )
            for probe in probes
        ],
    )


@dataclass(frozen=True)
class _DcidOrderedGroup:
    dcid_requests: list[tuple[str, MaterialisationRequest]]
    dcid_plans: list[MemberFetchPlan]
    chunks: list[ShapeChunk]


def order_group_by_dcid(
    requests: Sequence[MaterialisationRequest],
    plans: Sequence[MemberFetchPlan],
    *,
    member_concurrency: int,
    places: Sequence[Sequence[str]],
) -> _DcidOrderedGroup:
    """Order fetches by dcid for row coalescing; planning errors keep request order.

    Group roles must agree, while entity bindings may vary by member.
    """
    dcid_order = sorted(range(len(requests)), key=lambda i: bare_stat_var_ref(requests[i].stat_var))
    dcid_requests = [
        (str(original_index), requests[original_index]) for original_index in dcid_order
    ]
    dcid_plans = [plans[original_index] for original_index in dcid_order]
    idle = frozenset(position for position, plan in enumerate(dcid_plans) if not plan.dispatch_ids)
    chunks = plan_collection_chunks(
        dcid_requests,
        places=[places[original_index] for original_index in dcid_order],
        lanes=dispatch_lanes(member_concurrency, len(requests) - len(idle)),
        idle=idle,
    )
    return _DcidOrderedGroup(dcid_requests=dcid_requests, dcid_plans=dcid_plans, chunks=chunks)


@dataclass(frozen=True)
class _ConvertedMember:
    """A `latest` member with no family year is `deferred`, unconverted, as its period is settled
    only once every chunk lands.
    """

    table: pa.Table
    conversion_record: ConversionRecord | None
    recipe_id: str | None
    series_conversions: dict[SeriesKey, SeriesConversion]
    omitted: tuple[tuple[str, str], ...] = ()
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    deferred: bool = False
    currencies: EntityCurrencies | None = None


class GroupRowStreamer:
    """Fetches group members and yields dcid-sorted frames. Call `stream_rows()` once, to
    exhaustion.

    Every group yields at least one chunk. A `latest` group serves one period: the elected family
    year, or, with none elected or no member having it, the newest period any member has. Results
    are consumed in dcid order, which picks the visible fetch error.
    """

    def __init__(
        self,
        *,
        dcid_requests: Sequence[tuple[str, MaterialisationRequest]],
        dcid_plans: Sequence[MemberFetchPlan],
        chunks: Sequence[ShapeChunk],
        sdmx: SdmxClient,
        graph: GraphReader,
        ceiling: int,
        raw_budget: RawRowBudget,
        coverage_index: CoverageIndex | None,
        deadline: float | None,
        shared_roles: tuple[str, ...],
        member_concurrency: int,
        progress: RowProgress | None,
        continuing: Sequence[ContinuedSeries],
        reporting_organisation: bool,
        family_year: int | None = None,
        shared: SharedYear | None = None,
    ) -> None:
        self._dcid_requests = dcid_requests
        self._shared = shared
        self._family_year = family_year
        # Recorded even when no member has a row of it.
        self._elected_year = family_year
        # The one period served by a group with no elected year, or whose year no member has.
        self._served_period: str | None = None
        self._reporting_organisation = reporting_organisation
        self._dcid_plans = dcid_plans
        self._chunks = chunks
        self._sdmx = sdmx
        self._graph = graph
        self._ceiling = ceiling
        self._raw_budget = raw_budget
        self._coverage_index = coverage_index
        self._deadline = deadline
        self._shared_roles = shared_roles
        self._shared_columns = observation_columns(shared_roles)
        self._member_concurrency = member_concurrency
        self._progress = progress
        self.observation_counts: dict[str, int] = {}
        self.conversion_records: dict[str, ConversionRecord | None] = {}
        self.conversion_recipe_ids: dict[str, str | None] = {}
        self.series_conversions: dict[SeriesKey, SeriesConversion] = {}
        self.latest_windows: list[AppliedWindow | None] = []
        self.latest_years: dict[str, LatestYear] = {}
        self.latest_served: dict[str, pa.Table] = {}
        self.read_series: dict[str, ReadSeries] = {}
        self.frame_columns: list[tuple[str, ...]] = []
        self.grains: dict[str, str] = {}
        self.method_periods: dict[str, tuple[str, str]] = {}
        # Several workers add to it.
        self.filled: set[str] = set()
        self.totals = _PooledCoverageTotals(shared_roles=shared_roles)
        self.parquet_sink = ParquetFrameSink()
        self.statistics_sink = SeriesStatisticsSink(continuing=continuing)
        self.year_totals: dict[tuple[str | None, str], YearTotals] = {}

    def _generate_one_chunk(self, chunk: ShapeChunk) -> dict[int, _ConvertedMember]:
        """Fetch a chunk and convert each member in one pool worker, with no per-member ceiling
        check after the fetch.

        Keys are dcid-sorted positions. Worker timings run in parallel, so they sum past wall time.
        """
        with phase("chunk_fetch"):
            fetch_results = generate_chunk(
                chunk,
                self._dcid_requests,
                self._dcid_plans,
                sdmx=self._sdmx,
                graph=self._graph,
                ceiling=self._ceiling,
                raw_budget=self._raw_budget,
                coverage=self._coverage_index,
                deadline=self._deadline,
                year=self._family_year,
                period=self._served_period,
                filled=self.filled,
            )
        family_year = self._family_year
        outcomes: dict[int, _ConvertedMember] = {}
        for index, fetch_result in fetch_results.items():
            request = self._dcid_requests[index][1]
            plan = self._dcid_plans[index]
            reads = ReadLog(fetch_result.read_year) if fetch_result.read_year is not None else None
            table, currencies, _year, omitted = servable_rows(
                fetch_result.table,
                window=request.window,
                selections=plan.selections,
                admission=plan.admission,
                conversion_plan=plan.conversion_plan,
                ceiling_check=partial(
                    check_servable_ceiling,
                    request,
                    selections=plan.selections,
                    conversion_plan=plan.conversion_plan,
                    ceiling=self._ceiling,
                ),
                elected=(
                    ElectedRead(
                        elect=lambda _omitted, year=family_year: year,
                        read=reads,
                        counted=partial(
                            elected_entities,
                            request,
                            coverage=self._coverage_index,
                            facet_ids=plan.dispatch_ids,
                        ),
                    )
                    if reads is not None
                    else None
                ),
            )
            latest = request.window.kind == "latest"
            pinned = recorded_period(request.window)
            if family_year is not None and latest:
                table = columnar.family_rows(table, year=family_year, pinned=pinned)
            if pinned is not None:
                table = columnar.elected_rows(table, year=family_year, pinned=pinned)
            elif self._served_period is not None and latest:
                table = table.filter(
                    pc.equal(table["TIME_PERIOD"], pa.scalar(self._served_period, pa.string()))
                )
            check_servable_ceiling(
                request,
                table,
                selections=plan.selections,
                conversion_plan=plan.conversion_plan,
                ceiling=self._ceiling,
            )
            deferred = family_year is None and latest and self._served_period is None
            conversion_record: ConversionRecord | None = None
            series_conversions: dict[SeriesKey, SeriesConversion] = {}
            if not deferred:
                with phase("chunk_convert"):
                    table, conversion_record, series_conversions = convert_by_series(
                        plan.conversion_plan, table, request=request, currencies=currencies
                    )
            recipe_id = (
                plan.conversion_plan.recipe.recipe_id
                if plan.conversion_plan is not None and plan.conversion_plan.recipe is not None
                else None
            )
            year_totals = share_totals(
                request,
                fetch_result.table,
                share=fetch_result.share,
                selections=plan.selections,
                admission=plan.admission,
                reads=reads,
            )
            outcomes[index] = _ConvertedMember(
                table=table,
                conversion_record=conversion_record,
                recipe_id=recipe_id,
                series_conversions=series_conversions,
                omitted=omitted,
                year_totals=year_totals,
                deferred=deferred,
                currencies=currencies,
            )
        return outcomes

    def _settled(
        self, index: int, member: _ConvertedMember, *, period: str | None
    ) -> _ConvertedMember:
        rows = member.table
        # A null period, and every period when no member has one, keeps no row.
        at_period = pc.equal(rows["TIME_PERIOD"], pa.scalar(period, type=pa.string()))
        request = self._dcid_requests[index][1]
        with phase("chunk_convert"):
            table, record, series_conversions = convert_by_series(
                self._dcid_plans[index].conversion_plan,
                rows.filter(at_period),
                request=request,
                currencies=member.currencies,
            )
        return replace(
            member,
            table=table,
            conversion_record=record,
            series_conversions=series_conversions,
            deferred=False,
        )

    def _close_row_chunk(self, members: list[tuple[MaterialisationRequest, pa.Table]]) -> Frame:
        """Build one row chunk's `Frame` and write it to the Parquet, coverage and statistics sinks.

        An observation group never spans a chunk boundary. Duplicate grain and `MixedGrainError`
        refusals raise here, so they precede the pooled ceiling check.
        """
        frame = build_frame_from_member_tables(
            [(request.stat_var, table) for request, table in members],
            role_keys=self._shared_roles,
            reporting_organisation=self._reporting_organisation,
        )
        if not self.frame_columns:
            self.frame_columns.append(frame.columns)
        for grain, period in period_grains(frame).items():
            self.grains[grain] = min(period, self.grains.get(grain, period))
        if len(self.grains) > 1:
            raise MixedGrainError(
                self.grains, stat_vars=[request.stat_var for _, request in self._dcid_requests]
            )
        fold_method_periods(self.method_periods, frame)
        self.parquet_sink.write(frame.table)
        chunk_table = pa.concat_tables([table.select(self._shared_columns) for _, table in members])
        self.totals.fold(chunk_table, shared_roles=self._shared_roles)
        self.statistics_sink.write(compute_series_statistics_table(frame))
        if self._progress is not None:
            self._progress.add(frame.table.num_rows)
        return frame

    def _record_member(self, index: int, member: _ConvertedMember) -> pa.Table:
        """Called in dcid order, which every mapping it fills keeps."""
        request = self._dcid_requests[index][1]
        table = member.table
        plan = self._dcid_plans[index]
        require_pinned_period(request, table)
        self.observation_counts[request.stat_var] = table.num_rows
        self.conversion_records[request.stat_var] = member.conversion_record
        self.conversion_recipe_ids[request.stat_var] = member.recipe_id
        self.series_conversions.update(member.series_conversions)
        for pair, totals in member.year_totals.items():
            self.year_totals.setdefault(pair, YearTotals()).add(totals)
        read = read_series(plan.dispatch_ids, plan.continuing_ids, member.omitted)
        self.read_series[request.stat_var] = read
        if request.window.kind == "latest":
            self.latest_served[request.stat_var] = served_series(table, request.declared_roles)
            applied_window = compute_applied_window(
                request.window, columnar.served_year_bounds(table)
            )
            self.latest_windows.append(applied_window)
            self.latest_years.update(
                latest_years(
                    request,
                    elected=self._elected_year,
                    applied_window=applied_window,
                    read=read,
                    served_period=columnar.newest_period(table),
                    shared=self._shared,
                )
            )
        return table

    def _members_in_order(
        self, chunks: Sequence[ShapeChunk] | None = None
    ) -> Iterator[tuple[int, _ConvertedMember]]:
        chunks = self._chunks if chunks is None else chunks
        positions = sorted(index for chunk in chunks for index in chunk.member_indices)
        pending_members: dict[int, _ConvertedMember] = {}
        cursor = 0
        max_workers = max(1, min(self._member_concurrency, len(chunks)))
        look_ahead = DISPATCH_LOOK_AHEAD_POOLS * max_workers
        pool = ThreadPoolExecutor(max_workers=max_workers)
        in_flight: dict[Future[dict[int, _ConvertedMember]], int] = {}
        ready: dict[int, Future[dict[int, _ConvertedMember]]] = {}
        next_chunk = 0
        failed = False

        def collect(finished: set[Future[dict[int, _ConvertedMember]]]) -> bool:
            for future in finished:
                ready[in_flight.pop(future)] = future
            return any(future.exception() is not None for future in finished)

        # No local names a future: a failed chunk's error references this frame through its
        # traceback, which would keep the landed rows until a garbage collection.
        try:
            for head in range(len(chunks)):
                while True:
                    failed = collect(wait(in_flight, timeout=0)[0]) or failed
                    dispatch_end = min(len(chunks), head + look_ahead)
                    while not failed and next_chunk < dispatch_end and len(in_flight) < max_workers:
                        in_flight[
                            submit_with_context(pool, self._generate_one_chunk, chunks[next_chunk])
                        ] = next_chunk
                        next_chunk += 1
                    if head in ready:
                        break
                    failed = collect(wait(in_flight, return_when=FIRST_COMPLETED)[0]) or failed
                pending_members.update(ready.pop(head).result())
                while cursor < len(positions) and positions[cursor] in pending_members:
                    yield positions[cursor], pending_members.pop(positions[cursor])
                    cursor += 1
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _serve_period(
        self,
        period: str,
        chunks: Sequence[ShapeChunk],
        add: Callable[[int, _ConvertedMember], Frame | None],
    ) -> Iterator[Frame]:
        """Read `chunks` again at exactly `period`, under a separate raw-row budget."""
        self._served_period = period
        self._family_year = None
        self._raw_budget = RawRowBudget(self._ceiling)
        for index, member in self._members_in_order(chunks):
            if (closed := add(index, member)) is not None:
                yield closed

    def stream_rows(self) -> Iterator[Frame]:
        """Fetch the chunks on a full pool and yield row chunks in dcid order.

        Dispatch stays within `DISPATCH_LOOK_AHEAD_POOLS * member_concurrency` chunks of the oldest
        not yet consumed, and the first failed chunk in order is what raises. Finished fetches are
        collected before submitting, so nothing is submitted after a failure. Shutdown waits for
        submitted fetches.
        """
        accumulator: list[tuple[MaterialisationRequest, pa.Table]] = []
        accumulator_rows = 0

        def add(index: int, member: _ConvertedMember) -> Frame | None:
            nonlocal accumulator, accumulator_rows
            request = self._dcid_requests[index][1]
            table = self._record_member(index, member)
            if self._dcid_plans[index].unserved:
                # With no conversion planned its `unit` is a string where converted members' is the
                # struct.
                return None
            closed = None
            if accumulator and accumulator_rows + table.num_rows > FRAME_CHUNK_TARGET_ROWS:
                closed = self._close_row_chunk(accumulator)
                accumulator = []
                accumulator_rows = 0
            accumulator.append((request, table))
            accumulator_rows += table.num_rows
            return closed

        def latest(index: int) -> bool:
            return self._dcid_requests[index][1].window.kind == "latest"

        # With an elected year, hold `latest` members unrecorded until one has a row of it.
        waiting: list[tuple[int, _ConvertedMember]] | None = (
            [] if self._family_year is not None else None
        )
        undecided = self._family_year is None
        periods: set[str] = set()
        shells: list[tuple[int, _ConvertedMember]] = []

        def found(index: int, member: _ConvertedMember) -> None:
            periods.update(
                period
                for period in cast(
                    "list[str | None]", pc.unique(member.table["TIME_PERIOD"]).to_pylist()
                )
                if period is not None
            )
            shells.append((index, replace(member, table=member.table.schema.empty_table())))

        for index, member in self._members_in_order():
            if not latest(index) or (waiting is None and not undecided):
                if (closed := add(index, member)) is not None:
                    yield closed
            elif undecided:
                found(index, member)
            else:
                assert waiting is not None
                waiting.append((index, member))
                if member.table.num_rows:
                    for waiting_index, waiting_member in waiting:
                        if (closed := add(waiting_index, waiting_member)) is not None:
                            yield closed
                    waiting = None
        chunks = [c for c in self._chunks if any(latest(i) for i in c.member_indices)]
        if waiting:
            waiting = None
            self._family_year = None
            self._raw_budget = RawRowBudget(self._ceiling)
            for index, member in self._members_in_order(chunks):
                found(index, member)
        if shells:
            period = latest_period(periods)
            if period is None:
                for index, shell in shells:
                    if (closed := add(index, self._settled(index, shell, period=None))) is not None:
                        yield closed
            else:
                for closed in self._serve_period(period, chunks, add):
                    yield closed
        if accumulator:
            yield self._close_row_chunk(accumulator)


def _assemble_group_outcome(
    streamer: GroupRowStreamer,
    requests: Sequence[MaterialisationRequest],
    *,
    selections: dict[str, FacetSelection],
    ceiling: int,
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE,
    off_cadence_members: tuple[str, ...] = (),
    out_of_window_members: tuple[str, ...] = (),
    unserved_members: tuple[str, ...] = (),
    probe_empty: bool = False,
) -> GroupOutcome:
    """Drive the streamer to completion and assemble the `GroupOutcome`.

    Hashing pulls one chunk at a time, so at most one chunk's rows are in memory. The pooled ceiling
    check runs once at the end, so a conversion refusal such as `rate_coverage_gap` preempts it, and
    nothing is stored before it passes. It catches members that are each under `ceiling` but sum
    past it.
    """
    frame_sha256 = stream_frame_sha256(streamer.stream_rows())

    year_bounds = streamer.totals.year_bounds()
    if requests[0].window.kind == "latest":
        applied_window = _merge_latest_windows(streamer.latest_windows)
    else:
        applied_window = compute_applied_window(requests[0].window, year_bounds)
    shared_roles = requests[0].declared_roles
    coverage = Coverage(
        rows=streamer.totals.rows,
        dimensions=tuple(
            {"label": label, "count": len(streamer.totals.entity_refs[label])}
            for label in (*shared_roles, "years")
        ),
        window=applied_window.as_trace_entry() if applied_window is not None else None,
        entity_refs=streamer.totals.entity_refs,
    )
    check_ceiling(coverage, ceiling=ceiling)

    return GroupOutcome(
        frame_chunks=streamer.parquet_sink.finish(columns=streamer.frame_columns[0]),
        frame_sha256=frame_sha256,
        series_statistics=streamer.statistics_sink.finish(),
        row_count=coverage.rows,
        served_entities_by_role=streamer.totals.served,
        selections=selections,
        coverage=coverage,
        applied_window=applied_window,
        member_observation_counts=streamer.observation_counts,
        member_conversion_records=streamer.conversion_records,
        member_conversion_recipe_ids=streamer.conversion_recipe_ids,
        default_scope=default_scope,
        series_conversions=streamer.series_conversions,
        off_cadence_members=off_cadence_members,
        out_of_window_members=out_of_window_members,
        unserved_members=unserved_members,
        probe_empty=probe_empty,
        method_periods=streamer.method_periods,
        latest_years=streamer.latest_years,
        latest_served=streamer.latest_served,
        read_series=streamer.read_series,
        year_totals=streamer.year_totals,
        stated_units=stated_unit_entries(
            sorted(requests, key=lambda request: request.stat_var), streamer.filled
        ),
    )


def generate_group(
    requests: Sequence[MaterialisationRequest],
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int,
    member_concurrency: int,
    rate_cache: RateTableCache | None = None,
    # `coverage_index`, as this function already binds `coverage` to a `Coverage`.
    coverage_index: CoverageIndex | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> GroupOutcome:
    """One outcome, facet selection, digest and pooled ceiling check for a group of two or more
    members.

    Phases: probe, plan, order by dcid, fetch. `deadline` is absolute monotonic time for every
    phase's reads. Raises `DefaultFacetUndefinedError`, `FacetNotAvailableError`,
    `MaterialisationUsageError`, `NonCurrencyUnitError` or `OverCeilingError`.
    """
    probed = _probe_group_members(
        requests,
        graph=graph,
        availability=sdmx,
        coverage_index=coverage_index,
        deadline=deadline,
    )
    probe_empty = not any(member.candidates for member in probed)
    group_plan = (
        _empty_group_plan(probed)
        if probe_empty
        else _plan_group_members(
            requests,
            probed,
            graph=graph,
            sdmx=sdmx,
            rate_cache=rate_cache,
            deadline=deadline,
        )
    )
    provenance_refresh = dispatch_refresh(group_plan.selections, graph=graph)
    ordered = order_group_by_dcid(
        requests,
        group_plan.plans,
        member_concurrency=member_concurrency,
        places=[member.places for member in probed],
    )
    family_year, shared = _family_election(
        ordered.dcid_requests, ordered.dcid_plans, probed=probed, coverage=coverage_index
    )
    streamer = GroupRowStreamer(
        dcid_requests=ordered.dcid_requests,
        dcid_plans=ordered.dcid_plans,
        family_year=family_year,
        shared=shared,
        chunks=ordered.chunks,
        sdmx=sdmx,
        graph=graph,
        ceiling=ceiling,
        raw_budget=RawRowBudget(ceiling),
        coverage_index=coverage_index,
        deadline=deadline,
        shared_roles=requests[0].declared_roles,
        member_concurrency=member_concurrency,
        progress=progress,
        continuing=selected_continued_series(group_plan.selections),
        reporting_organisation=_dispatches_member_provenance(probed, group_plan.plans),
    )
    outcome = _assemble_group_outcome(
        streamer,
        requests,
        selections=group_plan.selections,
        ceiling=ceiling,
        default_scope=default_scope_of(probed),
        off_cadence_members=group_plan.off_cadence_members,
        out_of_window_members=group_plan.out_of_window_members,
        unserved_members=group_plan.unserved_members,
        probe_empty=probe_empty,
    )
    return replace(
        outcome,
        provenance_refresh=provenance_refresh,
        candidate_provenances=frozenset(
            candidate.provenance_id for member in probed for candidate in member.candidates
        ),
        member_provenances={
            request.stat_var: frozenset(candidate.provenance_id for candidate in member.candidates)
            for request, member in zip(requests, probed, strict=True)
        },
        held_runs=read_runs(
            (member.candidates, frozenset(plan.dispatch_ids))
            for member, plan in zip(probed, group_plan.plans, strict=True)
        ),
    )


def _family_election(
    dcid_requests: Sequence[tuple[str, MaterialisationRequest]],
    dcid_plans: Sequence[MemberFetchPlan],
    *,
    probed: Sequence[MemberProbe],
    coverage: CoverageIndex | None,
) -> tuple[int | None, SharedYear | None]:
    """The one year a `latest` group serves, elected before dispatch, or `None`.

    Each member counts the facets it dispatches. A role-shaped conversion counts without entities
    that no single currency names, as `servable_rows` leaves their rows out.
    """
    counted: dict[int, tuple[str, tuple[str, ...]]] = {}
    resolving_plan: MemberConversionPlan | None = None
    for index, ((position, request), plan) in enumerate(
        zip(dcid_requests, dcid_plans, strict=True)
    ):
        conversion = plan.conversion_plan
        if (
            plan.unserved
            or request.window.kind != "latest"
            or conversion is None
            or conversion.spec_role is None
        ):
            continue
        role = conversion.graph_role
        assert role is not None  # `MemberConversionDecision`: set with `spec_role`
        resolving_plan = conversion
        counted[index] = (
            role,
            elected_entities(
                request,
                role,
                coverage=coverage,
                facet_ids=plan.dispatch_ids,
                probe=probed[int(position)],
            ),
        )
    entities = sorted({entity for _, found in counted.values() for entity in found})
    unmapped = (
        frozenset(
            resolve_entity_currencies(
                resolving_plan.graph, entities=entities, deadline=resolving_plan.deadline
            ).unmapped
        )
        if entities and resolving_plan is not None
        else frozenset()
    )
    members: list[MemberElection] = []
    probes: list[MemberProbe] = []
    for index, ((position, request), plan) in enumerate(
        zip(dcid_requests, dcid_plans, strict=True)
    ):
        if plan.unserved or request.window.kind != "latest":
            continue
        probes.append(probed[int(position)])
        role, found = counted.get(index, ("", ()))
        members.append(
            (
                request,
                plan.dispatch_ids,
                tuple((role, entity) for entity in found if entity in unmapped),
            )
        )
    shared = shared_probe_year(zip(members, probes, strict=True))
    if shared is not None:
        return shared.year, shared
    return family_latest_year(members, coverage=coverage), None


def _merge_latest_windows(windows: Sequence[AppliedWindow | None]) -> AppliedWindow | None:
    """A `latest` group serves one period, so every window names the same year."""
    start_years: list[int] = []
    end_years: list[int] = []
    for member_window in windows:
        if member_window is None:
            continue
        assert member_window.start_year is not None
        assert member_window.end_year is not None
        start_years.append(member_window.start_year)
        end_years.append(member_window.end_year)
    if not start_years:
        return None
    return AppliedWindow(
        kind="latest", start_year=min(start_years), end_year=max(end_years), origin="query"
    )
