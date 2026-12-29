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
    CollectionFacetProbe,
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
"""Group rows are coalesced into chunks of about 100,000 before frame and Parquet writes.

Members stay whole and sort by dcid. This keeps each chunk's row-sort keys
above the previous chunk's keys, as required by streaming frame hashing."""


_DISPATCH_CHUNK_TARGET_MEMBERS = 16
"""Group fetches target sixteen fetching members per combined request, regardless of
concurrency.

With one shared entity scope, using only `member_concurrency` lanes would
place the whole group in its first dispatch wave and defeat row coalescing.
`dispatch_lanes` bounds each chunk to about sixteen members that fetch. With the dispatch
look-ahead (`_DISPATCH_LOOK_AHEAD_POOLS`), up to `2 * member_concurrency - 1`
completed chunks wait ahead of the oldest one not yet consumed, so resident
member tables reach about `(2 * member_concurrency - 1) * 16`, plus the members
held in `pending_members` (`_GroupRowStreamer.stream_rows`). That product is the memory
this target bounds.

Sixteen halves the requests of eight at no cost in fetch time. The total-ODA composite's
1,221 fetching members take 77 requests at sixteen against 154 at eight, its fetch window on
16 workers against the dev mixer runs 4.6 to 5.5 s against 5.3 to 6.1 s, and its largest
reply grows from 127 KB to 207 KB on the wire. Larger targets fetch no faster, since the
slowest reply sets the window: 4.4 to 10.6 s at 32 and 4.5 to 5.1 s at 56, with replies of
up to 379 KB and 654 KB and a resident bound that grows with the target. At 32 that mint's
estimate also falls to 39 requests, inside the sync budget of 40
(`DatasetsBuildSettings.sync_budget_requests`), so it would run inline. The URL byte budget
(`dfo_data_tools.datacommons.sdmx.query.DEFAULT_URL_BUDGET_BYTES`) splits any chunk whose StatVar list overruns
it, so the target sets no URL length; sixteen CRS StatVars take about 2.3 KB of its 7.8 KB."""


_DISPATCH_LANE_FLOOR = 4
"""A group splits into at least this many requests, or `member_concurrency` when that is
fewer, so a small group still spreads over the fetch workers. The floor stays apart from the
worker count: the mixer answers a request of two members and one of eight in about the same
0.09 s, and 16 workers send every chunk of a group under 256 fetching members in one wave
whatever the floor, so a floor that rose with the workers would only add requests, and with
them the sync estimate (`datasets_api.admission.sync_estimate`) that decides whether a mint
runs inline."""


DISPATCH_LOOK_AHEAD_POOLS = 2
"""A group fetch dispatches chunks only within two pools' worth of the oldest chunk not yet
consumed (`_GroupRowStreamer.stream_rows`), so a stalled chunk lets the workers run that far
ahead and the completed chunks waiting on it stay bounded."""


def dispatch_lanes(member_concurrency: int, request_count: int) -> int:
    """Returns the lane count used by group fetches: chunks of about
    `_DISPATCH_CHUNK_TARGET_MEMBERS` members, and at least `_DISPATCH_LANE_FLOOR` of them, or
    `member_concurrency` when that is fewer.

    Admission estimates use the same formula so predicted and dispatched
    request counts agree.
    """
    return max(
        min(member_concurrency, _DISPATCH_LANE_FLOOR),
        math.ceil(request_count / _DISPATCH_CHUNK_TARGET_MEMBERS),
    )


class _PooledCoverageTotals:
    """Accumulates pooled coverage and served-entity totals one row chunk at a time."""

    def __init__(self, *, shared_roles: tuple[str, ...]) -> None:
        self.rows = 0
        self.entity_refs: dict[str, frozenset[str | int]] = {
            label: frozenset() for label in (*shared_roles, "years")
        }
        self.served: dict[str, set[str]] = {}
        self.year_min: int | None = None
        self.year_max: int | None = None

    def fold(self, chunk_table: pa.Table, *, shared_roles: tuple[str, ...]) -> None:
        """Folds a concatenated chunk narrowed to `observation_columns(shared_roles)`.

        Called before the member tables are released.
        """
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
    precomputed_probe: CollectionFacetProbe | None,
    deadline: float | None,
) -> tuple[MemberProbe, ...]:
    """Returns every member's probe in request order, each with the places a member that
    binds no entity is fetched at.

    A precomputed probe needs one member probe per request in that order. Otherwise the group
    is probed in batches by entity scope.
    """
    if precomputed_probe is not None:
        probed_members = precomputed_probe.members
    else:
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
    """Shared group selections and per-member fetch plans in request order.
    Each member whose probe jointly matches the selections and whom the election did not
    count (`FacetElection.members`) serves nothing, and is named, in request order, in one of
    two tuples. `off_cadence_members` has those with a jointly matching facet with a point
    in the requested window (`facets.overlaps_window`, every facet under a window that is not
    a range): their observations in those years are at another observation period than the
    group's, so the frame leaves them out. `out_of_window_members` has those with no such
    facet: they have observations only outside the requested years. `unserved_members` lists,
    in request order, the populated members the elected group does not have, with no facet
    jointly matching its selections (`group_facets.GroupElection.unserved`): their
    observations sit under another source, unit or method, so they serve nothing."""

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
    """Resolves one shared facet selection and each member's conversion plan before fetch.

    Each conversion uses the member's `StatVar` and roles with the shared
    selections. A request-form unit with no rate cache raises
    `MaterialisationUsageError` in request order. Ref and unbound units do
    not need any conversion plan.

    Each member dispatches only its facets at the group's one cadence
    (`FacetElection.cadence`, the one serving the most members). A member the election did
    not count, or that has no facet of the elected group, serves nothing and is named in
    `off_cadence_members`, `out_of_window_members` or `unserved_members` (`_GroupPlan`), for
    `finish.build_warnings` to report.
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
    # A member the group leaves out dispatches no rows, so it has no conversion to plan.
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
    # Each member's dcid and how it is left out, `None` when it is counted or unpopulated.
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
    """Whether a member dispatches a facet of a declared dataset's member provenance, whose
    rows name that member (`columnar.dataset_cells`). The group's frame is built in chunks
    that share one column order, so it includes `reporting_organisation` when this condition is met,
    before any chunk is read."""
    return any(
        candidate.provenance_id is not None
        and dataset_of(candidate.provenance_id) != candidate.provenance_id
        for probe, plan in zip(probes, plans, strict=True)
        for candidate in probe.candidates
        if candidate.facet_id in plan.dispatch_ids
    )


def _empty_group_plan(probes: Sequence[MemberProbe]) -> _GroupPlan:
    """The plan of a group none of whose probes returned a candidate: no selection, and for
    each member no dispatch id and no conversion, so `generate_chunk` fetches nothing and
    every member contributes its empty table."""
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
    """Dcid-sorted requests and plans, with chunks planned over that order."""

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
    """Orders fetches by dcid for row coalescing. Planning errors retain request order.

    Chunks group matching roles, entity scope, and latest-window status, with
    bounded width and one request per chunk. Scope or window differences
    produce singleton chunks. Group roles must agree, while entity bindings
    may vary by member. Members that dispatch no facet are chunked apart and fetch nothing
    (`plan_collection_chunks`), and the lanes (`dispatch_lanes`) count only the members
    that fetch, as admission's estimate does (`dfo_apis.datasets.admission.admission.sync_estimate`).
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
    """One group member's converted rows and records, the `omitted` rows its `latest` read
    counted without (`_omitted_rows`), and its year sums (`share_totals`), from its chunk's
    pool worker. A `latest` member read with no family year has its servable rows
    unconverted (`deferred`) with the `currencies` their conversion reads, since the period
    it serves is settled only once every chunk lands (`GroupRowStreamer._settled`)."""

    table: pa.Table
    conversion_record: ConversionRecord | None
    recipe_id: str | None
    series_conversions: dict[SeriesKey, SeriesConversion]
    omitted: tuple[tuple[str, str], ...] = ()
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    deferred: bool = False
    currencies: EntityCurrencies | None = None


class GroupRowStreamer:
    """Fetches group members and yields dcid-sorted frames of about 100,000 rows.

    Call `stream_rows()` once to exhaustion. It fills per-member results,
    pooled totals, and both Parquet sinks. Every group yields at least one
    chunk, including groups whose members have zero rows.

    A `latest` group serves one period for the whole read. `family_year` is the year its
    family election chose before any chunk was dispatched (`_family_election`): every chunk
    reads that year alone and each member serves its rows at the newest period in it, or
    nothing (`columnar.family_rows`). With no year elected, or with one no member has a row
    of, as when the index runs ahead of SDMX, each member reduces its rows to its newest
    period, read at `LATEST`, and `stream_rows` has every member until the last chunk
    lands, then serves only the rows at the newest period any member has.

    `member_concurrency` bounds in-flight fetches. Results are consumed in
    dcid order, so that order selects the visible fetch error; chunks already
    in flight when a fetch fails finish before it surfaces, and no chunk is
    submitted after it. Successful rows and pooled coverage stay independent
    of concurrency and of completion order.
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
        # The year the family elected, recorded for every member even when no member has
        # a row of it and the group serves the newest period of the read instead.
        self._elected_year = family_year
        # The one period a group that elected no year, or whose year no member has, serves,
        # once `stream_rows` has found it: a read then keeps each member's rows at it alone.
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
        # `GroupOutcome.latest_served`.
        self.latest_served: dict[str, pa.Table] = {}
        self.read_series: dict[str, ReadSeries] = {}
        self.frame_columns: list[tuple[str, ...]] = []
        self.grains: dict[str, str] = {}
        self.method_periods: dict[str, tuple[str, str]] = {}
        # The bare dcid of each member whose rows a read wrote a stated unit into
        # (`stated_unit.fill_stated_units`). Chunks run on several workers, and each adds to it.
        self.filled: set[str] = set()
        self.totals = _PooledCoverageTotals(shared_roles=shared_roles)
        self.parquet_sink = ParquetFrameSink()
        self.statistics_sink = SeriesStatisticsSink(continuing=continuing)
        self.year_totals: dict[tuple[str | None, str], YearTotals] = {}

    def _generate_one_chunk(self, chunk: ShapeChunk) -> dict[int, _ConvertedMember]:
        """Runs fully inside one pool worker: `generate_chunk` is this
        chunk's shared fetch (one `stream_observation_batches` call
        naming every member in `chunk` at once), then each member's
        servable rows (`servable_rows`) and per-observation group unit
        conversion (`convert_by_series`), without a per-member
        `check_ceiling` call (`stream_rows` runs one pooled ceiling check
        after every row chunk has closed). Keys its returned dict, and
        reads `chunk.member_indices` in the
        dcid-sorted position space, rather than the order in `requests`.

        Adds its worker time to the call's timings: `chunk_fetch` for the fetch, which includes
        `chunk_route` (routing and masking each SDMX batch), and `chunk_convert` for the
        per-observation group conversion. Workers run in parallel, so these sum past wall time.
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
        for index in list(fetch_results):
            # A member's raw rows are freed once it is built, before the chunk ends.
            fetch_result = fetch_results.pop(index)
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
                        # The family election ran before dispatch, counted without the
                        # entities `counted` leaves out, as this read omits them.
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
            # With no family year the period is settled across every chunk, and only the
            # rows at it are converted (`_settled`).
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
        """The deferred member at dcid position `index` at the read's one `period`: its rows
        at that period, converted as the family-year path converts its rows. A member with
        no row at it converts an empty table, as a member with no row in the family year
        does."""
        rows = member.table
        # A null period, and every period when no member has one, does not keep any row.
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
        """One row chunk's tail, run once as it closes: builds its
        `Frame` (`Frame.build`'s grain-sort and duplicate-grain refusal
        run here, per chunk; every row still includes exactly one
        provenance, since `generate_group`'s callers dispatch every member
        from the one selection the group shares, so
        `dfo_apis.datasets.frames.groupby.refuse_provenance_disagreement` never sees
        two provenances in one chunk this builds. A group both over
        ceiling and with a duplicate grain raises this refusal first,
        since a row chunk always closes before `_assemble_group_outcome`'s
        pooled ceiling check runs), refuses with `MixedGrainError` once the
        the chunks closed so far include periods at two grains (`self.grains`, each
        grain's earliest period), widens each method's period bounds
        (`self.method_periods`), writes that `Frame`'s
        canonical Arrow table as one Parquet row group
        (`self.parquet_sink`), folds it into the group's pooled coverage
        (`self.totals`), and writes its statistics table as one row
        group of the group's statistics Parquet build
        (`self.statistics_sink`, fed
        `statistics.compute_series_statistics_table(frame)`, correct per
        chunk since an observation group's key includes `stat_var` and this class's
        caller never splits one member across two chunks, so no observation group's
        rows ever span a chunk boundary). Returns the `Frame` for the
        caller to yield onward into the streaming content-version hash.
        `members`' tables are never referenced again once this
        returns. Increments `self._progress`, when given, by this chunk's
        row count after building the chunk's `Frame`.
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
        """Records the member at dcid position `index`'s counts, conversion and read, and
        returns its table. `stream_rows` records members in dcid order, so every mapping
        this fills has them in that order whichever chunk served them."""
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
        """Dispatches `chunks`, every chunk of the group by default, on the pool
        `stream_rows` describes and yields each of their members' converted rows with its
        dcid position, in dcid order."""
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

        try:
            for head in range(len(chunks)):
                while True:
                    failed = collect(wait(in_flight, timeout=0)[0]) or failed
                    dispatch_end = min(len(chunks), head + look_ahead)
                    while not failed and next_chunk < dispatch_end and len(in_flight) < max_workers:
                        future = submit_with_context(
                            pool, self._generate_one_chunk, chunks[next_chunk]
                        )
                        in_flight[future] = next_chunk
                        next_chunk += 1
                    if head in ready:
                        break
                    completed, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    failed = collect(completed) or failed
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
        """Reads `chunks` again keeping each member's rows at `period` alone, the one period
        the group serves, and adds each member, yielding every row chunk that closes. The
        read names that exact period, a year, month or day as discovery found it, under a
        separate raw-row budget. A member's
        rows at `period` convert as the family-year path converts them."""
        self._served_period = period
        self._family_year = None
        self._raw_budget = RawRowBudget(self._ceiling)
        for index, member in self._members_in_order(chunks):
            if (closed := add(index, member)) is not None:
                yield closed

    def stream_rows(self) -> Iterator[Frame]:
        """Dispatches `self._chunks` (already `dcid:`-sorted) on a pool kept
        full: at most `member_concurrency` chunks' fetches in flight,
        and a new chunk submitted, in chunk order, whenever any in-flight
        chunk completes. A slow chunk therefore has one worker. Dispatch
        stays within `DISPATCH_LOOK_AHEAD_POOLS * member_concurrency`
        chunks of the oldest chunk not yet consumed, so a stalled chunk
        lets the pool run that far ahead and no further. Completed chunks
        wait in `ready` until every chunk before them has been consumed, so
        results are consumed in chunk order whatever order the fetches
        finish in, and the first failed chunk in that order is what raises.
        Every pass of the dispatch loop first moves each finished fetch out
        of the in-flight set without blocking, so a finished fetch frees its
        worker for the submissions of that pass and a failure is seen before
        them: once any chunk has failed, no further chunk is submitted, even
        while the head chunk is already waiting in `ready`.

        Each consumed chunk's member outcomes are put into
        `pending_members`, keyed by dcid position, and `cursor` then walks
        forward through however much of that keyspace has become
        contiguous: while `cursor` names a position `pending_members`
        already includes, that member is recorded (`_record_member`) and
        folded into the row chunk being assembled (closing and
        yielding it first, via `_close_row_chunk`, when the next member
        would put it over `FRAME_CHUNK_TARGET_ROWS`), and its table is
        dropped from `pending_members` in the same step.
        `plan_collection_chunks` splits each entity-scope/`"latest"`-ness
        batch into runs of the positions that fetch, puts the positions that
        fetch nothing in a separate chunk, and sorts the chunks by
        first position. In a one-batch group only the chunk consumed
        before the idle chunk can contain positions above its
        first, so `pending_members` has at most that chunk's members and
        the idle members' empty tables. When the group spans several batches
        their positions interleave across chunks, and a consumed chunk's
        members wait in `pending_members` until the chunk of every lower
        position has been consumed.

        Peak memory is the sum of three parts. `ready` has at most
        `DISPATCH_LOOK_AHEAD_POOLS * member_concurrency - 1` completed
        chunks ahead of the oldest one not yet consumed. `pending_members`
        contains, for a one-batch group, the members above, and up to every
        member of the consumed chunks for a multi-batch group. The third
        part is the one row chunk being assembled. A `latest` group that elected no year,
        or one whose year no member has a row of, first reads to find the newest period
        across the read, recording each `latest` member's periods and an empty table, then reads the chunks with `latest` members again keeping each member's
        rows at that period alone (`_serve_period`), so it has no row of another period.
        Each of those reads runs under a separate raw-row budget. A group that elected a
        year has its members until the first one with a row of it, and when none does
        finds the period with a `LATEST` read of the chunks with `latest` members.

        `finally: pool.shutdown(wait=True, cancel_futures=True)` blocks for
        every already-submitted chunk's fetch to finish, past whichever
        future raised, before this generator re-raises.
        """
        accumulator: list[tuple[MaterialisationRequest, pa.Table]] = []
        accumulator_rows = 0

        def add(index: int, member: _ConvertedMember) -> Frame | None:
            """Records the member at dcid position `index` and adds its rows to the row
            chunk being assembled, returning that chunk closed first when the rows would put
            it over `FRAME_CHUNK_TARGET_ROWS`."""
            nonlocal accumulator, accumulator_rows
            request = self._dcid_requests[index][1]
            table = self._record_member(index, member)
            if self._dcid_plans[index].unserved:
                # Its table has no row, and with no conversion planned its `unit`
                # column stays a string where converted members' have the struct.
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

        # A group that elected a year has its `latest` members, unrecorded, until one has
        # a row of that year. A group that elected none, or whose year no member has a row
        # of, serves the newest period across the read: it first reads to find that period,
        # keeping of each `latest` member its periods and an empty shell, then reads
        # the period alone (`_serve_period`), so it never has a row of another period.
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
            # No member has the elected year, so a read of each observation group's newest period finds
            # the one the group serves, under a separate raw-row budget.
            waiting = None
            self._family_year = None
            self._raw_budget = RawRowBudget(self._ceiling)
            for index, member in self._members_in_order(chunks):
                found(index, member)
        if shells:
            period = latest_period(periods)
            if period is None:
                # No member has a row: each serves its empty shell.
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
    """Drives `streamer`'s streaming fetch to completion, then assembles
    the group's `GroupOutcome` from what it accumulated.

    `stream_frame_sha256` pulls one `Frame` at a time from
    `streamer.stream_rows()` (`dfo_frame_grammar
    .stream_canonical_frame_bytes`'s docstring: never more than one
    chunk's rows, or its serialised bytes, in memory at once), which is
    what drives the fetch/coalesce pass: every chunk's
    Parquet write, coverage fold, and observation group-statistics append
    (`streamer._close_row_chunk`) runs as a side effect of this one pull,
    before that chunk's `Frame` is handed to the hasher. This computes
    only the digest. `dfo_data_tools.materialise.run.finish.finish_group` mints the token
    from it afterwards (`content_version.mint_version_from_digest`),
    without a second read of these rows. A `materialise_group` call mints
    exactly one `content_version` this way.

    The ceiling check runs once, here, after every row chunk has already
    closed and every member's conversion has already run, so a
    member's `rate_coverage_gap` (or any other conversion refusal)
    always preempts this pooled `OverCeilingError`. Since every row chunk's
    bytes already stream into the canonical Parquet build by the
    time this check runs, a breach here discards that in-memory build
    rather than ever exposing it: no artefact is stored anywhere until a
    caller downstream of a successful `materialise_group` return writes
    one. `generate_chunk`'s mid-stream abort, inside the fetch itself,
    fires when one member's survivors, within its chunk, exceed
    `ceiling`; this aggregate check instead catches several members each
    individually under `ceiling` but summing past it.
    """
    frame_sha256 = stream_frame_sha256(streamer.stream_rows())

    year_bounds = streamer.totals.year_bounds()
    if requests[0].window.kind == "latest":
        applied_window = _merge_latest_windows(streamer.latest_windows)
    else:
        applied_window = compute_applied_window(requests[0].window, year_bounds)
    # Every member shares one role set (`_check_group_role_agreement`) and one
    # requested window (the same identity's scope), so the first
    # member's copy of each stands in for the whole group here.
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
    # Named `coverage_index`, not `coverage`, only in this one function:
    # `_assemble_group_outcome` already binds the local name `coverage` to
    # a `dfo_data_tools.materialise.vocabulary.window.Coverage` (the row/dimension/window report,
    # `GroupOutcome.coverage`'s field), a different type sharing the
    # more natural name. Every other function in this module keeps the
    # shorter `coverage: CoverageIndex | None = None` parameter name. This
    # is the only one with a same-scope collision to avoid.
    coverage_index: CoverageIndex | None = None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> GroupOutcome:
    """Runs once for `len(requests) >= 2` and returns one `GroupOutcome` for the group, with one
    facet selection shared by every member, pooled coverage folded from every member's surviving
    rows, and exactly one `content_version`-worthy digest bounded by exactly one ceiling check over
    the pooled total.

    Runs in four phases, each of which raises before the later phases'
    work is attempted: `_probe_group_members` probes every member's
    facet candidates. `_plan_group_members` resolves the group's one shared facet
    selection and each member's conversion plan, raising
    `DefaultFacetUndefinedError`/`FacetNotAvailableError`/
    `MaterialisationUsageError`/`NonCurrencyUnitError` as appropriate, and is
    skipped for `_empty_group_plan` when no member's probe returned a candidate
    (`GroupOutcome.probe_empty`).
    `order_group_by_dcid` reorders the members by bare `stat_var` and
    plans the shared SDMX chunks; and `_assemble_group_outcome` drives
    `GroupRowStreamer`'s chunked fetch to completion and raises
    `OverCeilingError` on either a raw-fetch guard breach, a mid-stream
    per-chunk breach, or the final pooled-coverage breach. See each
    function's docstring for its phase's rationale.

    `precomputed_probe`/`coverage_index` are forwarded to
    `_probe_group_members`; `progress` is forwarded to
    `GroupRowStreamer`, incremented once per closed row chunk by that
    chunk's row count. `deadline`, when supplied, is one absolute
    `time.monotonic()` timestamp forwarded to every phase's SDMX/graph
    calls, each of which honours whichever of its transport timeout
    and this deadline expires first.
    """
    probed = _probe_group_members(
        requests,
        graph=graph,
        availability=sdmx,
        coverage_index=coverage_index,
        precomputed_probe=precomputed_probe,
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
    provenance_refresh = dispatch_refresh(
        group_plan.selections, precomputed_probe=precomputed_probe, graph=graph
    )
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
    """The one year a `latest` group serves every `latest` member (`family_latest_year`, or
    `shared_probe_year` over `probed`, the members' probes in request order, where they share one,
    which is given beside it),
    elected before any chunk is dispatched. None for a group with no `latest` member and for
    one the index elects no year for.

    Each member counts the observation group of the facets it dispatches. A member whose role-shaped
    conversion leaves out the rows of entities no single currency names counts without the
    observation group of those its election counts (`elected_entities`), read here in one currency read
    for every member, as `servable_rows` leaves them out of the member's rows. A member the
    group's election leaves unserved counts nothing."""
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
    """Group-level applied window for `window.kind == "latest"`, spanning the earliest
    through the latest year any member served.

    Each entry of `windows` is one member's applied window, computed by
    `GroupRowStreamer._record_member` from the rows it serves, `None` when it serves none.
    A `latest` group serves one period for the whole read (`GroupRowStreamer`), so every
    window names the same year and the merge states that year. A stored `latest` frame whose
    window spans several years refuses a sum across its statistical variables
    (`dfo_apis.datasets.frames.groupby.refuse_mixed_latest_sum`).
    """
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
