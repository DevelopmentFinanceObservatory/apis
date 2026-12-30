from __future__ import annotations

import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING, Final, Literal

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_analysis_engine.run.anchor import SharedYear
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn, EntityFilter
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import with_stated_unit
from dfo_data_tools.indexes.series_coverage.coverage_types import SeriesSelection
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.member_conversion import (
    MemberConversionPlan,
    apply_member_conversion,
    apply_member_conversion_by_series,
)
from dfo_data_tools.materialise.conversion.series_conversion import (
    SeriesConversion,
    SeriesKey,
    series_key,
)
from dfo_data_tools.materialise.facets.candidates import (
    FACET_AXES,
    SUBJECT_ROLE_ONLY,
    FacetBinding,
    MemberProbe,
    RowAdmission,
    VariableBreadth,
    admitted_candidates,
    bound_roles_for_coverage,
    dataset_candidates,
    read_as_datasets,
    role_bearing_facet_candidates,
)
from dfo_data_tools.materialise.facets.facets import cadences_by_member, declared_default_policies
from dfo_data_tools.materialise.facets.group_facets import as_issue
from dfo_data_tools.materialise.facets.held_runs import HeldRun
from dfo_data_tools.materialise.facets.national_currency import (
    CoverageGap,
    narrow_to_national_currency,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetElection,
    FacetSelection,
    capped_alternatives,
    continued_election,
    facet_election,
    joint_matches,
    select_facet,
)
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.columnar import row_positions
from dfo_data_tools.materialise.frames.reported_share import YearTotals, fold_observations
from dfo_data_tools.materialise.frames.statistics import SeriesStatisticsFile
from dfo_data_tools.materialise.rates.recipes import EntityCurrencies, NonCurrencyUnitError
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import NO_DEFAULT_SCOPE, DefaultPlaceScope
from dfo_data_tools.materialise.vocabulary.ceiling import check_ceiling
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationError,
    MaterialisationIssue,
    OverCeilingError,
    UpstreamResponseError,
)
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    LatestYear,
    ReadSeries,
    RequestedWindow,
    compute_applied_window,
    recorded_period,
    recorded_periods,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest


# Mirrors `frame_build._STAT_VAR_REF_PREFIX`. Graph and SDMX filters use bare
# dcids, so this module strips the prefix only at wire call sites.
_STAT_VAR_REF_PREFIX = "dcid:"


def bare_stat_var_ref(stat_var: str) -> str:
    """Returns the bare dcid used by graph probes and SDMX filters.

    Requests keep the `dcid:` prefix required by `build_frame_from_table`.
    """
    return stat_var.removeprefix(_STAT_VAR_REF_PREFIX)


# Raw SDMX rows are capped at 20 x `ceiling`. All/range reads fetch full
# histories, so survivor limits cannot bound responses whose filters retain
# few rows. Latest reads fetch one row per matched observation group, then reduce again
# to the member's one period. A member read again at the year it elected
# (`with_elected_year`) returns at most one row per observation group the first read had.
#
# A single-member fetch gets its 20 x limit. Group chunks share one
# 20 x `ceiling` total across workers. The total bounds
# cumulative rows, not peak memory. Each stream also has `max_rows=total`.
# Checks run after each batch, so the total can overshoot by one batch per
# active chunk.
RAW_FETCH_ROWS_GUARD_MULTIPLIER = 20


class RawRowBudget:
    """Thread-safe `20 * ceiling` row budget shared by all group chunks.

    It bounds cumulative rows, while peak memory depends on in-flight chunks.
    Single-member fetches use a separate local `20 * ceiling` guard.
    """

    def __init__(self, ceiling: int) -> None:
        self.total = RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
        self._used = 0
        self._lock = threading.Lock()

    def consume(self, rows: int = 1) -> int:
        """Adds `rows` under a lock and returns the shared running total.

        The caller raises `OverCeilingError` with chunk-specific context.
        """
        with self._lock:
            self._used += rows
            return self._used


type Grains = frozenset[Literal["year", "month", "day"]]
"""The period grains a read of one year asks for (`_time_period_for_window`)."""


YEAR_GRAIN: Grains = frozenset({"year"})


def time_period_for_window(
    window: RequestedWindow, *, year: int | None = None, grains: Grains = YEAR_GRAIN
) -> Literal["LATEST"] | list[str] | None:
    """Uses server-side `LATEST` for latest windows and no time filter otherwise. A latest
    window that repeats a recorded read asks for its recorded periods alone
    (`recorded_periods`), whatever `year` is, so upstream never returns another. With
    `year`, a year a latest read's member reads again, every period of that year at each of
    `grains`: its four digits, its twelve months, its days.

    The client still selects the member's one period because SDMX returns one latest row
    per matched observation group. SDMX takes exact period strings alone, so a year is asked for by
    its four digits, the period a yearly facet dates it by. A member elects a year only
    when no facet of its states a period finer than a year, so an election reads the year
    alone. A partial cut reads a sub-annual observation group's year at its grain
    (`without_held_back`).
    """
    if (recorded := recorded_periods(window)) is not None:
        return recorded
    if year is not None:
        periods = [str(year)] if "year" in grains else []
        if "month" in grains:
            periods += [f"{year}-{month:02d}" for month in range(1, 13)]
        if "day" in grains:
            first = date(year, 1, 1)
            periods += [
                (first + timedelta(days=offset)).isoformat()
                for offset in range((date(year + 1, 1, 1) - first).days)
            ]
        return periods
    return "LATEST" if window.kind == "latest" else None


type YearRead = Callable[[int, Grains], pa.Table]
"""A `latest` read of one member's rows again at one year, at the given period grains."""


type Election = Callable[[Sequence[tuple[str, str]]], int | None]
"""The year a `latest` read of one member elected, None when it elects none. It is given
the `(graph role, entity)` rows a conversion leaves out of the member's rows, since the
year is counted over the series the read keeps."""


@dataclass(frozen=True)
class ElectedRead:
    """How a `latest` read of one member learns the year it elected (`elect`) and reads the
    member's rows at a year (`read`), which hands them over as the `LATEST` rows arrived:
    under the member's dispatched facets and the read's row filters. `counted` gives
    the entities on a graph role whose observation group the election counts (`elected_entities`), so
    a conversion's omissions among them are known before it elects. None for an election
    that leaves its omissions out, as Search's plan does."""

    elect: Election
    read: YearRead
    counted: Callable[[str], Sequence[str]] | None = None


def elected_latest_year(
    request: MaterialisationRequest,
    omitted: Sequence[tuple[str, str]],
    *,
    coverage: CoverageIndex | None,
    facet_ids: Sequence[str],
) -> int | None:
    """The year a `latest` read of role-bearing `request` alone serves: its family year
    (`family_latest_year`) as a family of one member, over the observation group of `facet_ids`, the
    facets the read dispatches, less the `omitted` `(graph role, entity)` rows a conversion
    leaves out. None where the family elects none.

    A mint of one `StatVar` calls it once and records the year with `facet_ids` and `omitted`
    (`window.LatestYear`), so a later call with those arguments tells whether the index
    still elects that year."""
    return family_latest_year([(request, facet_ids, omitted)], coverage=coverage)


type MemberElection = tuple[MaterialisationRequest, Sequence[str], Sequence[tuple[str, str]]]
"""One member of a `latest` read as its family election counts it (`family_latest_year`): its
request, the facets it dispatches, and the `(graph role, entity)` rows a conversion leaves out
of its series."""


def family_latest_year(
    members: Iterable[MemberElection], *, coverage: CoverageIndex | None
) -> int | None:
    """The year a `latest` read of `members` serves every member, elected by the coverage
    index over the observation groups for all member indicators
    (`CoverageIndex.elected_family_year`): each member's observation group of the facets it dispatches,
    under its bound roles and the source scope in context, less the rows a conversion leaves
    out of it. The election excludes partial and projected years unless the window opts in
    (`RequestedWindow.include`). The mint also cuts their rows.

    A member does not add any observation groups for a window other than `latest`, a subject-only request (the
    index has no `StatVar` that declares no flow role, `dfo_data_tools.release.parts.coverage.role_map`), a
    read without coverage or dispatching no facet, and a `StatVar` the index has no role
    names for. None when no member adds an observation group with a year up to the index's build
    year: the read then serves the newest period present in any observation group.

    A `latest` read serves one period for the whole read: the year the coverage index elects
    across the observation groups for all member indicators, and an observation group with no row in that year serves
    nothing. A group mint elects through it once, before it dispatches a chunk
    (`_family_election`), a mint of one `StatVar` through `elected_latest_year`, and the
    staleness recheck (`dfo_data_tools.materialise.run.dependencies.refreshed_dependencies`) through both.

    A `latest` member whose window repeats a recorded year (`RecordedRead.year`) elects nothing:
    the read serves the newest pinned year of its members, whatever the index contains."""
    members = list(members)
    pinned = [
        request.window.recorded.year
        for request, _, _ in members
        if request.window.kind == "latest"
        and request.window.recorded is not None
        and request.window.recorded.year is not None
    ]
    if pinned:
        return max(pinned)
    if coverage is None:
        return None
    # Members binding their roles alike share one selection, so the index reads each
    # variable block once per binding rather than once per member.
    bindings: dict[tuple[object, ...], BoundRoles] = {}
    variables: dict[tuple[object, ...], list[str]] = {}
    served: dict[tuple[object, ...], list[tuple[str, str, str | None, str | None]]] = {}
    excluded: dict[tuple[object, ...], list[tuple[str, Role, str]]] = {}
    include: frozenset[str] = frozenset()
    for request, facet_ids, omitted in members:
        scope = _election_scope(request, coverage=coverage, facet_ids=facet_ids)
        if scope is None:
            continue
        stat_var, names, bound = scope
        include = request.window.include
        coverage_role: dict[str | None, Role] = {
            names.donor: "donor",
            names.recipient: "recipient",
        }
        key = tuple(sorted((role, tuple(sorted(dcids))) for role, dcids in bound.items()))
        bindings[key] = bound
        variables.setdefault(key, []).append(stat_var)
        served.setdefault(key, []).extend(
            (stat_var, facet_id, None, None) for facet_id in facet_ids
        )
        excluded.setdefault(key, []).extend(
            (stat_var, coverage_role[role], entity)
            for role, entity in omitted
            if role in coverage_role
        )
    if not bindings:
        return None
    selections = [
        SeriesSelection(
            variables=variables[key],
            bound=bound,
            served=served[key],
            excluded=excluded.get(key, ()),
        )
        for key, bound in bindings.items()
    ]
    return coverage.elected_family_year(selections=selections, include=include)


def elected_entities(
    request: MaterialisationRequest,
    graph_role: str,
    *,
    coverage: CoverageIndex | None,
    facet_ids: Sequence[str],
    probe: MemberProbe | None = None,
) -> tuple[str, ...]:
    """The entities on `graph_role` of the observation group `elected_latest_year` counts for
    `request` over `facet_ids`, in dcid order, whether or not a row of theirs has a
    value. Empty where it elects nothing, and for a role the index does not key. A read whose
    places share a year (`RequestedWindow.shared`) counts those `probe` has."""
    if request.window.shared and probe is not None:
        return tuple(sorted(probe.by_place))
    scope = _election_scope(request, coverage=coverage, facet_ids=facet_ids)
    if scope is None:
        return ()
    stat_var, names, bound = scope
    assert coverage is not None  # `_election_scope` has none without it
    position = {names.recipient: 1, names.donor: 2}.get(graph_role)
    found = coverage.series_years(
        variables=[stat_var],
        bound=bound,
        served=[(stat_var, facet_id, None, None) for facet_id in facet_ids],
        include=request.window.include,
    )
    if position is None or found is None:
        return ()
    series = found.keys()
    return tuple(sorted({key[position] for key in series} - {ABSENT_ENTITY}))


def _election_scope(
    request: MaterialisationRequest, *, coverage: CoverageIndex | None, facet_ids: Sequence[str]
) -> tuple[str, RoleNames, BoundRoles] | None:
    """`request`'s bare `StatVar`, the index's role names for it and its bound roles, for a
    `latest` read of a role-bearing request over some dispatched facet of a `StatVar` the
    index has role names for. None otherwise."""
    stat_var = bare_stat_var_ref(request.stat_var)
    if (
        request.window.kind != "latest"
        or coverage is None
        or not facet_ids
        or request.declared_roles == SUBJECT_ROLE_ONLY
    ):
        return None
    names = coverage.role_names.get(stat_var)
    bound = bound_roles_for_coverage(request.role_bindings, coverage=coverage, stat_var=stat_var)
    if names is None or bound is None:
        return None
    return stat_var, names, bound


def omitted_rows(
    conversion_plan: MemberConversionPlan | None,
    currencies: EntityCurrencies | None,
    *,
    also: Collection[str] = (),
) -> tuple[tuple[str, str], ...]:
    """The `(graph role, entity)` rows a role-shaped conversion leaves out, in dcid order:
    the entities in `currencies` marked unmapped by `omit_unmapped_rows` and `also`, on the
    plan's role."""
    if conversion_plan is None or conversion_plan.graph_role is None or currencies is None:
        return ()
    role = conversion_plan.graph_role
    return tuple((role, entity) for entity in sorted({*currencies.unmapped, *also}))


def read_series(
    dispatch_ids: Sequence[str], continuing_ids: Sequence[str], omitted: Sequence[tuple[str, str]]
) -> ReadSeries:
    """The observation group a member's read has of its selection: those of `dispatch_ids` less the
    facets of a method continuing them (`continuing_ids`), less `omitted`. They are the
    observation group a `latest` read of the request has, which no method continues, so a named
    year's counts are those a `latest` frame states."""
    continuing = set(continuing_ids)
    return ReadSeries(
        facet_ids=tuple(facet_id for facet_id in dispatch_ids if facet_id not in continuing),
        omitted=tuple(omitted),
    )


def served_series(table: pa.Table, roles: Sequence[str]) -> pa.Table:
    """The observation group `table`, the rows a `latest` read of one `StatVar` serves after every
    filter deciding what it serves, contains: distinct rows on the columns in `roles`,
    found in Arrow without decoding any dcid."""
    present = [role for role in roles if role in table.column_names]
    keys = table.select(present)
    if not present or keys.num_rows == 0:
        return keys.slice(0, min(keys.num_rows, 1))
    return keys.group_by(present, use_threads=False).aggregate([])


def latest_years(
    request: MaterialisationRequest,
    *,
    elected: int | None,
    applied_window: AppliedWindow | None,
    read: ReadSeries,
    served_period: str | None = None,
    shared: SharedYear | None = None,
) -> dict[str, LatestYear]:
    """`request`'s entry of a result's `latest_years`: the year it elected over the observation group
    it `read`, and the year its rows have (`applied_window`) and their newest period,
    `served_period`. Empty for a window other than `latest`. The newer year is that of `shared`, the
    year its named places share, where its rows are of that year, or the one a rebuild repeats."""
    if request.window.kind != "latest":
        return {}
    served = applied_window.end_year if applied_window is not None else None
    newer = shared.newer if shared is not None and shared.year == served else None
    if request.window.recorded is not None:
        newer = request.window.recorded.newer
    return {
        request.stat_var: LatestYear(
            elected=elected,
            served=served,
            facet_ids=read.facet_ids,
            omitted=read.omitted,
            served_period=served_period,
            newer=newer,
        )
    }


@dataclass(frozen=True)
class MemberOutcome:
    """One member's frame and summary, consumed by `dfo_data_tools.materialise.run.finish` after revision reads.

    `coverage` and `served_entities_by_role` replace the survivor table to
    avoid retaining rows across a group generation. `conversion_record`
    is `None` when no arithmetic ran. `conversion_recipe_id` is `None` for a
    native or non-request unit. A conversion plan resolves it before fetch.
    `default_scope` is the member's default place scope (`MemberProbe.scope`), for a
    request that binds no entity. `series_conversions` has each converted observation group's record
    (`convert_by_series`). `probe_empty` is true when the member's probe returned zero
    candidate, and the outcome then has no row and no selection. `provenance_refresh` records
    the dispatched provenance's refresh dates, read before the fetch (`_dispatch_refresh`).
    `candidate_provenances` has the provenance of every candidate its election ranked.
    `coverage_gaps` has the places a national-currency unit binding serves no row at
    (`national_currency_probe`). `latest_years` has the member's year under a `latest`
    window (`latest_years`), and `read_series` the observation group its read has under any window.
    `year_totals` has the year sums a partial year's reported share is read from
    (`share_totals`), whatever the window opts in to. `held_runs` lists the runs of partial and projected years the member's sources mark beyond
    its served actual years, whatever its
    window (`held_runs.read_runs`). `latest_served` records, under a `latest` window, the
    observation group in the member's served rows (`served_series`), the cross-section its
    `missing_year` is counted against (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`), and
    `served_period` their newest period (`columnar.newest_period`). `stated_units` has the
    trace entry of the unit the mint wrote into a row it read whose source states none
    (`stated_unit.fill_stated_units`), empty when every row it read states one.
    """

    frame: Frame
    served_entities_by_role: dict[str, set[str]]
    selections: dict[str, FacetSelection]
    coverage: Coverage
    applied_window: AppliedWindow | None
    conversion_record: ConversionRecord | None
    conversion_recipe_id: str | None
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    series_conversions: dict[SeriesKey, SeriesConversion] = field(default_factory=dict)
    probe_empty: bool = False
    provenance_refresh: Mapping[str, ProvenanceRefresh] = field(default_factory=dict)
    candidate_provenances: frozenset[str | None] = frozenset()
    coverage_gaps: tuple[CoverageGap, ...] = ()
    latest_years: Mapping[str, LatestYear] = field(default_factory=dict)
    read_series: Mapping[str, ReadSeries] = field(default_factory=dict)
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    held_runs: tuple[HeldRun, ...] = ()
    latest_served: Mapping[str, pa.Table] = field(default_factory=dict)
    served_period: str | None = None
    stated_units: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class GroupOutcome:
    """One aggregate group result, consumed by `dfo_data_tools.materialise.run.finish` after revision reads.

    The frame is rebuilt on demand from in-memory canonical Parquet, one row
    group at a time. `frame_sha256` and `series_statistics` are computed during
    the fetch pass, avoiding a second read. Pooled coverage and served entities
    summarise all rows. Per-member counts and conversion details remain keyed
    by `stat_var` for trace and preview consumers. A conversion record is
    `None` when no arithmetic ran. Recipe IDs are `None` for ref/unbound or
    native-satisfied units. `default_scope` is the group's default place
    scope, for members that bind no entity. `series_conversions` has every
    member's converted observation group's records (`convert_by_series`). `off_cadence_members`,
    `out_of_window_members` and `unserved_members` are `_GroupPlan`'s. `probe_empty` is true
    when no member's probe returned a candidate, and the outcome then has no row and no
    selection. `provenance_refresh` is
    `MemberOutcome.provenance_refresh` for the group's shared selection, and
    `candidate_provenances` every member's as `MemberOutcome.candidate_provenances` has it. `method_periods`
    maps each `measurementMethod` the rows name to the earliest and latest period in its rows
    (`frame_build.fold_method_periods`). `latest_years` has each member's year under
    a `latest` window (`latest_years`), and `read_series` identifies the observation group each member's read includes
    under any window. `year_totals` is every member's `MemberOutcome.year_totals`, and
    `held_runs` every member's `MemberOutcome.held_runs`, merged per kind and source.
    `member_provenances` maps each member's `stat_var` to the provenances of its probe's
    candidates, which an absent member's zero reads (`absent_zero_members`). A `latest`
    group states each member's served observation group in `latest_served`, one row of its role
    columns each (`served_series`), for the coverage index to count the rest against
    (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`). `stated_units` has the trace entry of each
    member a read wrote a unit into a row of (`MemberOutcome.stated_units`), by
    `stat_var`.
    """

    frame_chunks: Callable[[], Iterator[Frame]]
    frame_sha256: str
    series_statistics: SeriesStatisticsFile
    row_count: int
    served_entities_by_role: dict[str, set[str]]
    selections: dict[str, FacetSelection]
    coverage: Coverage
    applied_window: AppliedWindow | None
    member_observation_counts: dict[str, int]
    member_conversion_records: dict[str, ConversionRecord | None]
    member_conversion_recipe_ids: dict[str, str | None]
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    series_conversions: dict[SeriesKey, SeriesConversion] = field(default_factory=dict)
    off_cadence_members: tuple[str, ...] = ()
    out_of_window_members: tuple[str, ...] = ()
    unserved_members: tuple[str, ...] = ()
    probe_empty: bool = False
    provenance_refresh: Mapping[str, ProvenanceRefresh] = field(default_factory=dict)
    candidate_provenances: frozenset[str | None] = frozenset()
    method_periods: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    latest_years: Mapping[str, LatestYear] = field(default_factory=dict)
    read_series: Mapping[str, ReadSeries] = field(default_factory=dict)
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    held_runs: tuple[HeldRun, ...] = ()
    member_provenances: Mapping[str, frozenset[str | None]] = field(default_factory=dict)
    latest_served: Mapping[str, pa.Table] = field(default_factory=dict)
    stated_units: tuple[dict[str, object], ...] = ()


def admitted(probe: MemberProbe, request: MaterialisationRequest) -> MemberProbe:
    """`probe` with its candidates read as their datasets' (`facets.read_as_datasets`), each
    one stating no unit in the unit `request` states (`stat_type_units.with_stated_unit`),
    and only those the request's facet filter admits (`admitted_candidates`), which every
    election, dispatch and the read that accounts for exclusions then takes. Its row
    admission is kept."""
    stated = request.stated_unit
    candidates = read_as_datasets(
        with_stated_unit(probe.candidates, None if stated is None else stated.unit)
    )
    return replace(
        probe, candidates=tuple(admitted_candidates(candidates, request.candidate_filter))
    )


def stated_units(requests: Iterable[MaterialisationRequest]) -> dict[str, str]:
    """The unit each of `requests` states for its rows with none, by bare `StatVar` dcid, as
    a read fills its rows' null `unit` cells (`stated_unit.fill_stated_units`)."""
    return {
        bare_stat_var_ref(request.stat_var): request.stated_unit.unit
        for request in requests
        if request.stated_unit is not None
    }


def stated_unit_entries(
    requests: Iterable[MaterialisationRequest], filled: AbstractSet[str]
) -> tuple[dict[str, object], ...]:
    """The trace entry of the unit each of `requests` stated (`StatedUnit.as_trace_entry`),
    for those whose rows a read filled (`filled`, bare dcids), in `requests` order."""
    return tuple(
        request.stated_unit.as_trace_entry(request.stat_var)
        for request in requests
        if request.stated_unit is not None and bare_stat_var_ref(request.stat_var) in filled
    )


def national_currency_probe(
    request: MaterialisationRequest,
    probe: MemberProbe,
    *,
    graph: GraphReader,
    deadline: float | None,
) -> tuple[MemberProbe, tuple[CoverageGap, ...]]:
    """`probe` narrowed to facets denominated in each place's currency when the request's unit binds
    each place's national currency (`national_currency.narrow_to_national_currency`), with
    the places it leaves out. Otherwise `probe` and no gap."""
    binding = request.facet_bindings.get("unit")
    if binding is None or binding.national_currency is None:
        return probe, ()
    return narrow_to_national_currency(
        probe, binding.national_currency, reader=graph, deadline=deadline
    )


def select_member_facets(
    request: MaterialisationRequest,
    candidates: Sequence[Facet],
    *,
    graph: GraphReader,
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
) -> FacetElection:
    """Resolves all facet axes for one member from the probed candidates, ranked with
    `breadth`, each facet's observation groups count under `request.window` (`MemberProbe.breadth_in`),
    with `variable_breadth` (`MemberProbe.variable_breadth`) breaking a tie before the unit,
    and the cadence its dispatch serves: the cadence of the facet the same ranking puts first
    among the candidates matching every selected ref (`facets.dispatch_cadence`).

    The helper reads no observations, so a group can plan each member
    before fetching them. Its one graph read is each axis's declared default
    (`facets.declared_default_policies`). Declared defaults resolve first, and
    the deployment-fallback pool keeps the facets that include them before
    `request.window` narrows it to facets overlapping the requested years
    (`facets.fallback_pool`). It evaluates all axes and aggregates
    failures. `DefaultFacetUndefinedError` takes priority over
    `FacetNotAvailableError`; a lone `NonCurrencyUnitError` passes through,
    while mixed failures include it in the aggregate.

    With fewer than two bound axes, the selected refs must match one candidate
    jointly. Otherwise the helper raises `FacetNotAvailableError` with one
    issue per axis. An unbound method axis whose served observation group ends before a range window
    does names the estimated method that continues it (`facets.continued_election`). Two or more explicit bound axes skip this system-coherence
    check, so a valid caller filter that matches no candidate yields an empty
    result.

    A member of an index-resolved family selects among the candidates its elected
    dataset publishes (`facets.dataset_candidates`), so the selected provenance is that
    dataset's. The facets of a declared dataset's member provenances include its id
    (`facets.read_as_datasets`), so they elect as one table under that id.
    """
    # The candidates its dispatch reads, each merged across places with the AND of its
    # places' annual evidence (`Facet.reads_annual`).
    (cadence_of,) = cadences_by_member([candidates])
    candidates = dataset_candidates(request, candidates)
    selections: dict[str, FacetSelection] = {}
    issues: list[MaterialisationIssue] = []
    codes_seen: set[str] = set()
    unit_error: NonCurrencyUnitError | None = None
    # One policy read per axis, shared so each fallback axis ranks only facets that include
    # the other axes' declared defaults.
    policies = declared_default_policies(
        request.facet_bindings, graph=graph, stat_var=request.stat_var
    )
    for axis in FACET_AXES:
        binding = request.facet_bindings.get(axis, FacetBinding(state="unbound"))
        try:
            selections[axis] = select_facet(
                axis,
                binding,
                candidates=candidates,
                graph=graph,
                # `select_facet` calls `graph.default_facet_policy`, a
                # separate wire call from `graph.observation_facets_batch` --
                # only the latter keys on the bare dcid, so this keeps the
                # request's canonical `dcid:`-prefixed form.
                stat_var=request.stat_var,
                window=request.window,
                all_bindings=request.facet_bindings,
                policies=policies,
                breadth=breadth,
                variable_breadth=variable_breadth,
                requires_provenance=request.requires_provenance,
            )
        except NonCurrencyUnitError as exc:
            unit_error = exc
            codes_seen.add(exc.code)
            issues.append(as_issue(axis, exc))
        except MaterialisationError as exc:
            codes_seen.add(exc.code)
            issues.append(as_issue(axis, exc))
    if unit_error is not None and len(issues) == 1:
        raise unit_error
    if issues:
        if "default_facet_undefined" in codes_seen:
            raise DefaultFacetUndefinedError(
                "one or more facet axes could not be resolved",
                issues=tuple(issues),
                request=request,
            )
        raise FacetNotAvailableError(
            "one or more facet axes could not be resolved",
            issues=tuple(issues),
        )
    bound_axis_count = sum(1 for selection in selections.values() if selection.basis == "bound")
    matching = joint_matches(candidates, selections)
    if bound_axis_count < 2 and not matching:
        dispatchable = [c for c in candidates if c.facet_id is not None]
        coherence_issues: list[MaterialisationIssue] = []
        for axis in FACET_AXES:
            alternatives, truncated = capped_alternatives(dispatchable, axis, graph)
            coherence_issues.append(
                as_issue(
                    axis,
                    FacetNotAvailableError(
                        facet_pointer=f"/facets/{axis}",
                        alternatives=alternatives,
                        alternatives_truncated=truncated,
                    ),
                )
            )
        raise FacetNotAvailableError(
            "each facet axis resolved on its own, but no probed candidate carries "
            "all three selected refs at once",
            issues=tuple(coherence_issues),
        )
    election = facet_election(
        selections,
        matching=matching,
        member_matches=[matching],
        cadence_of=[cadence_of],
        stat_vars=[request.stat_var],
        window=request.window,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    return continued_election(election, [candidates], window=request.window, breadth=breadth)


def validate_empty_member_probe(
    request: MaterialisationRequest,
    *,
    coverage: CoverageIndex | None,
    graph: GraphReader,
) -> None:
    """Validate explicit facet pins before an empty served role probe returns.

    The served probe respects the active source scope and per-observation group DFO
    precedence.  When that leaves it empty, a bound facet still needs the
    globally-admitted candidate view so an unavailable pin is reported as a
    client-correctable facet refusal.  No bound pin, no coverage index, or no
    global candidate stays the ordinary empty/no-data outcome.
    """
    if coverage is None or not any(
        binding.state == "bound" for binding in request.facet_bindings.values()
    ):
        return
    candidates = role_bearing_facet_candidates(
        stat_var=bare_stat_var_ref(request.stat_var),
        role_bindings=request.role_bindings,
        coverage=coverage,
    )
    if candidates:
        select_member_facets(request, candidates, graph=graph)


def raw_fetch_guard_error(
    request: MaterialisationRequest, exc: SdmxCapExceededError, *, raw_guard: int, ceiling: int
) -> OverCeilingError:
    """Builds the raw-fetch `OverCeilingError` for a single member.

    The cap applies before window and facet filtering, so `exc.observed`
    describes raw rows or bytes, not surviving coverage. Latest reads return
    one row per matched observation group. The exception reports the cap unit and count.
    """
    observed_unit = "bytes" if exc.cap_kind == "bytes" else "rows"
    return OverCeilingError(
        f"the raw SDMX upstream response for stat_var {request.stat_var!r} was "
        f"too large to filter synchronously (observed {exc.observed} "
        f"{observed_unit}, past the raw fetch guard of {raw_guard} rows)",
        detail=(
            f"the SDMX upstream read for stat_var {request.stat_var!r} was "
            f"aborted after {exc.observed} {observed_unit}, past the raw "
            f"fetch guard of {raw_guard} rows. This guard bounds "
            f"memory and transport on the unfiltered upstream response only. "
            f"Whether this request's actual (post-window/facet-filter) "
            f"coverage would have exceeded the sync materialisation ceiling "
            f"of {ceiling} rows was not measured"
        ),
        ceiling_kind=observed_unit,
        count=exc.observed,
        cap=exc.cap,
    )


def split_by_roles(table: pa.Table, roles: Sequence[str]) -> list[tuple[tuple[str, ...], pa.Table]]:
    """`table`'s rows grouped by their dcids on `roles`, in first-seen order: one group per
    observation group of a read that leaves those roles open."""
    columns = [table[role].to_pylist() for role in roles]
    rows_by_key: dict[tuple[str, ...], list[int]] = {}
    for row, key in enumerate(zip(*columns, strict=True)):
        rows_by_key.setdefault(key, []).append(row)
    return [(key, table.take(pa.array(rows, type=pa.int64()))) for key, rows in rows_by_key.items()]


def convert_by_series(
    plan: MemberConversionPlan | None,
    table: pa.Table,
    *,
    request: MaterialisationRequest,
    currencies: EntityCurrencies | None,
) -> tuple[pa.Table, ConversionRecord | None, dict[SeriesKey, SeriesConversion]]:
    """Converts a mint's servable rows in one call that keeps each observation group apart, as a preview
    read with `series_roles` converts each observation group independently, and returns the converted rows,
    the member's record, and each observation group's record keyed by `series_key`.

    an observation group is one dcid on every declared role. `apply_member_conversion_by_series` ranks
    facets within each observation group and splits the conversion's fallback and projection markers by
    observation group, so each observation group's record counts that observation group's rows alone and the member's record is
    `convert.merged_record` of them. A plan with no arithmetic, or a table with no rows,
    converts whole and records no observation group, so an empty converted member keeps its zero-count
    record."""
    roles = request.declared_roles
    if plan is None or plan.natively_satisfied or not table.num_rows or not roles:
        converted, record = apply_member_conversion(
            plan, table, declared_roles=roles, currencies=currencies
        )
        return converted, record, {}
    converted, record, records = apply_member_conversion_by_series(
        plan, table, declared_roles=roles, currencies=currencies
    )
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    return (
        converted,
        record,
        {
            series_key(bare_stat_var, roles, dcids): SeriesConversion.from_record(series_record)
            for dcids, series_record in records.items()
        },
    )


def admitted_series_rows(
    table: pa.Table, roles: Sequence[str], allowed: frozenset[tuple[str, ...]] | None
) -> pa.Table:
    """Keep only planned open-role tuples before omissions and latest reduction."""
    if not roles or allowed is None:
        return table
    keys = list(zip(*(table[role].to_pylist() for role in roles), strict=True))
    return table.filter(pa.array([key in allowed for key in keys], type=pa.bool_()))


def most_recent_rows(table: pa.Table, limit: int) -> pa.Table:
    """`table`'s `limit` rows with the greatest `TIME_PERIOD` string, in period order, or
    `table` itself when it has no more. Null periods sort first, so they are cut first, and
    a tie at the boundary period keeps the later rows in `table`'s order. A row-index column
    and `pc.sort_indices` (`null_placement="at_start"`, ascending on `TIME_PERIOD` then the
    row index) apply that stable-sort-then-tail rule columnwise."""
    if table.num_rows <= limit:
        return table
    indexed = table.append_column("_row_index", row_positions(table.num_rows))
    order = pc.sort_indices(
        indexed,
        sort_keys=[("TIME_PERIOD", "ascending"), ("_row_index", "ascending")],
        null_placement="at_start",
    )
    return indexed.take(order[-limit:]).drop_columns(["_row_index"])


def with_elected_year(
    table: pa.Table, *, year: int, admission: RowAdmission, read: YearRead
) -> pa.Table:
    """`table`, the rows a `LATEST` read includes for one member in its elected `year`.

    A `LATEST` read has each observation group at its newest period, so an observation group ending after
    `year` does not show any row in it. When an admitted row is newer than `year`, `read(year)`
    reads the member at that year, and its rows replace those `table` has in `year`,
    which the second read returns again. When no observation group ends after `year`, the first read contains every row for that year, so no
    second read is needed. An observation group ending before `year` has no row in that year on either
    read.
    """
    bounds = columnar.served_year_bounds(
        table.filter(columnar.admission_mask(table, admission=admission))
    )
    if bounds is None or bounds[1] <= year:
        return table

    again = read(year, YEAR_GRAIN)
    return pa.concat_tables(
        [
            table.filter(pc.invert(columnar.year_mask(table, year=year))),
            again.filter(columnar.year_mask(again, year=year)),
        ]
    )


def apply_latest_reduction(
    table: pa.Table,
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    year: int | None = None,
) -> pa.Table:
    """Reduces latest-window rows to the member's one latest period (`columnar.latest_rows`,
    by `window.latest_period`), then filters them. With `year`, the year the member
    elected, the rows at the newest period in `year` stay beside them, and
    `columnar.elected_rows` chooses between the two once the rows are filtered.

    SDMX's `LATEST` filter returns one row per observation group. Admission filters
    before the reduction, so a withheld row cannot set the member's latest
    period. Other window kinds arrive pre-filtered and pass through unchanged.
    """
    if window.kind != "latest":
        return table
    table = table.filter(columnar.admission_mask(table, admission=admission))
    table = columnar.latest_rows(table, year=year, pinned=recorded_period(window))
    return table.filter(
        columnar.survivor_mask(table, selections=selections, window=window, admission=admission)
    )


def without_held_back(
    table: pa.Table,
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    elected: ElectedRead | None,
) -> tuple[pa.Table, ElectedRead | None]:
    """A `latest` read excludes rows the window cuts (`columnar.held_back_mask`). The rows
    `elected` reads for a year are cut by the same rule.

    The initial `LATEST` response contains only the newest row for each observation
    group. If that row is excluded, the initial response has no earlier row
    for the same group. When a served row (one the selection
    and admission keep) in a source's partial period is excluded, the member is read again
    through `elected` at the newest year before that period (`columnar.held_back_through`), at
    the grains of the excluded rows. Those returned rows replace the rows `table` has in that
    year, so every observation group with a row there serves it. For an excluded row finer than a year,
    the read also includes the partial period's calendar year, whose periods before the mark are
    complete. Projected rows are excluded without another read because their method has no
    actual year. The group serves only rows from other methods. With no `elected`, the
    kept rows are served as they are."""

    def kept(rows: pa.Table) -> pa.Table:
        return rows.filter(pc.invert(columnar.held_back_mask(rows, include=window.include)))

    if elected is not None:
        read = elected.read
        elected = replace(elected, read=lambda year, grains: kept(read(year, grains)))
    held = columnar.held_back_mask(table, include=window.include)
    if not pc.any(held).as_py():
        return table, elected
    served_held = table.filter(
        pc.and_(
            held,
            pc.and_(
                columnar.selection_mask(table, selections=selections),
                columnar.admission_mask(table, admission=admission),
            ),
        )
    )
    table = table.filter(pc.invert(held))
    through = columnar.held_back_through(served_held)
    if through is None or elected is None:
        return table, elected
    grains = columnar.period_grains(served_held)
    years = (through,) if grains == YEAR_GRAIN else (through, through + 1)
    for year in years:
        again = elected.read(year, grains)
        table = pa.concat_tables(
            [
                table.filter(pc.invert(columnar.year_mask(table, year=year))),
                again.filter(columnar.year_mask(again, year=year)),
            ]
        )
    return table, elected


def row_pass_mask(
    table: pa.Table,
    *,
    selections: Mapping[str, FacetSelection],
    window: RequestedWindow,
    observed: pa.BooleanArray | None = None,
) -> tuple[pa.BooleanArray, pa.BooleanArray | None]:
    """The rows a mint's row pass keeps, as two masks over `table`: the selected, observed
    rows (`columnar.selection_mask`, `columnar.observed_mask`) that `window` serves
    (`_window_mask`, as `columnar.selected_mask` keeps them), and the other selected,
    observed rows that a partial year's reported share is counted over (`_share_mask`), so a
    share is counted whether or not the read serves the year. The second mask is `None` with
    no origin catalogue bound, when no share is counted. Only the first mask's rows are
    served, counted against the ceiling or warned over; the second's go to their buffer
    (`ShareRows`). `observed` is `columnar.observed_mask(table)`, computed here when not
    given."""
    if observed is None:
        observed = columnar.observed_mask(table)
    selected = pc.and_(columnar.selection_mask(table, selections=selections), observed)
    serves = _window_mask(table, window=window)
    served = pc.and_(selected, serves)
    share = _share_mask(table)
    if share is None:
        return served, None
    return served, pc.and_(pc.and_(selected, share), pc.invert(serves))


def _share_mask(table: pa.Table) -> pa.BooleanArray | None:
    """The rows of a partial year and the year before it (`columnar.share_year_mask`) under
    the origin catalogue bound to the read; `None` with none bound, when no share is
    counted."""
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        return None
    return columnar.share_year_mask(table, catalogue=catalogue)


def _window_mask(table: pa.Table, *, window: RequestedWindow) -> pa.BooleanArray:
    """Which rows `window` serves: those left after its exclusion filter (`columnar.held_back_mask`)
    and, for a range, those in its years."""
    mask = pc.invert(columnar.held_back_mask(table, include=window.include))
    if window.kind == "range":
        mask = pc.and_(mask, columnar.range_window_mask(table, window=window))
    return mask


@dataclass
class ShareRows:
    """One member's rows read only to count a partial year's reported share (`row_pass_mask`),
    kept apart from the rows it serves. It has at most `cap` rows, the mint's row ceiling.
    Past the cutoff it releases the retained rows and keeps only the `provenance` cells of every row
    it was given, `dropped`, whose pairs then state no share (`share_totals`)."""

    cap: int
    tables: list[pa.Table] = field(default_factory=list)
    rows: int = 0
    dropped: set[str | None] | None = None

    def add(self, rows: pa.Table | pa.RecordBatch) -> None:
        """Has `rows`, or notes their provenances once past `cap`."""
        if rows.num_rows == 0:
            return
        table = rows if isinstance(rows, pa.Table) else pa.Table.from_batches([rows])
        if self.dropped is None:
            self.rows += table.num_rows
            if self.rows <= self.cap:
                self.tables.append(table)
                return
            self.dropped = set()
            for held in self.tables:
                self.dropped.update(_provenances(held))
            self.tables = []
        self.dropped.update(_provenances(table))


# The raw observation column a share's pair is named by (`reported_share.fold_observations`).
_RAW_PROVENANCE_COLUMN: Final = "provenance"


def _provenances(rows: pa.Table) -> list[str | None]:
    return pc.unique(rows[_RAW_PROVENANCE_COLUMN]).to_pylist()


# Keeps every row the exclusion filter checks, for rows read only to count a share.
_UNCUT: Final = RequestedWindow(kind="all", include=frozenset({"partial", "projected"}))


@dataclass
class ReadLog:
    """A member's read at a year (`ElectedRead.read`) that keeps the rows each call read, as
    they arrived, by year, so a `latest` read's share counts the year before its partial year
    from the read after the exclusion filter (`without_held_back`)."""

    read: YearRead
    tables: dict[int, pa.Table] = field(default_factory=dict)

    def __call__(self, year: int, grains: Grains) -> pa.Table:
        table = self.read(year, grains)
        self.tables[year] = table
        return table


def share_totals(
    request: MaterialisationRequest,
    rows: pa.Table,
    *,
    share: ShareRows | None,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    reads: ReadLog | None,
) -> dict[tuple[str | None, str], YearTotals]:
    """The year sums a partial year's reported share is read from
    (`reported_share.fold_observations`), over the rows a member read of its sources' partial
    years and the years before them (`columnar.share_year_mask`), unconverted and under the
    facet, admission, observed-value and continuing-method rules a served row passes, before
    any window or exclusion filter.

    A range or `all` read's `rows` are the rows its row pass serves, and `share` the rows it
    read only to count the share (`row_pass_mask`). When `share` let its rows go past the
    mint's row ceiling, each pair of a provenance it let go of is marked `capped`, so it
    states no share (`reported_share.reported_share`). A `latest` read's `rows` have each
    observation group's newest row, so the year before a partial year comes from `reads`, the member's
    read of that year: the one after the exclusion filter, or, when its window opts in to partial
    years, one read here. That read replaces the rows `rows` have in the year, so no observation group
    counts twice, and states no share when no read of the year was made. Either read counts
    on the value basis where its rows state one currency (`reported_share.reported_share`).
    Empty with no origin catalogue bound."""
    if request.window.kind == "latest":
        rows = rows.filter(
            columnar.survivor_mask(rows, selections=selections, window=_UNCUT, admission=admission)
        )
        prior = _latest_prior_rows(rows, window=request.window, reads=reads)
        if prior is None:
            return {}
        through, read = prior
        read = read.filter(
            columnar.survivor_mask(read, selections=selections, window=_UNCUT, admission=admission)
        )
        rows = pa.concat_tables(
            [rows.filter(pc.invert(columnar.year_mask(rows, year=through))), read]
        )
    elif share is not None and share.tables:
        rows = pa.concat_tables([rows, *share.tables])
    mask = _share_mask(rows)
    if mask is None:
        return {}
    rows = rows.filter(mask)
    rows = rows.filter(columnar.continuation_mask(rows, selections=selections))
    totals = fold_observations(rows, stat_var=request.stat_var, roles=request.declared_roles)
    if share is not None and share.dropped is not None:
        for provenance in share.dropped:
            totals.setdefault((provenance, request.stat_var), YearTotals()).capped = True
    return totals


def _latest_prior_rows(
    rows: pa.Table, *, window: RequestedWindow, reads: ReadLog | None
) -> tuple[int, pa.Table] | None:
    """The newest year before the partial periods a `latest` read's `rows` reach
    (`columnar.held_back_through`) and the read's rows of it, from `reads`; `None` when they
    reach none, no catalogue is bound, or no read of that year was made and the window does
    not opt in to partial years."""
    if reads is None:
        return None
    try:
        through = columnar.held_back_through(rows)
    except CatalogueNotBound:
        return None
    if through is None:
        return None
    if through not in reads.tables:
        if "partial" not in window.include:
            return None
        reads(through, YEAR_GRAIN)
    prior = reads.tables[through]
    return through, prior.filter(columnar.year_mask(prior, year=through))


def holding_a_value(
    currencies: EntityCurrencies | None,
    conversion_plan: MemberConversionPlan | None,
    *tables: pa.Table,
) -> EntityCurrencies | None:
    """`currencies` with only the unmapped entities that some row of `tables` binds, on the
    plan's role, with a value (`columnar.observed_mask`). An entity with no such row serves
    nothing, and a conversion leaves nothing of it out."""
    if currencies is None or conversion_plan is None or conversion_plan.graph_role is None:
        return currencies
    role = conversion_plan.graph_role
    holding = {
        entity
        for table in tables
        for entity in table.filter(columnar.observed_mask(table))[role].to_pylist()
    }
    return replace(
        currencies, unmapped=tuple(entity for entity in currencies.unmapped if entity in holding)
    )


def _counts_after_conversion(conversion_plan: MemberConversionPlan | None) -> bool:
    """Whether a member's served rows are counted only once converted (`_finish_member_table`).
    A constant-price conversion leaves out the rows a deflator lacks
    (`ConversionRecord.deflator_omitted`), which are known only when its terms are gathered,
    so a count of its rows before conversion would refuse a file whose served rows fit."""
    return (
        conversion_plan is not None
        and not conversion_plan.natively_satisfied
        and conversion_plan.unit_request.prices == "constant"
    )


def streaming_ceiling(
    conversion_plan: MemberConversionPlan | None,
    selections: Mapping[str, FacetSelection],
    ceiling: int,
) -> int | None:
    """The survivor ceiling a member's rows are checked against as they stream: `ceiling`,
    or None for a selection a method continues or a conversion that omits rows. A continuing
    method's rows serve only past each observation group's last served period
    (`columnar.continuation_mask`), known only once every row has arrived, so its rows are
    counted once filtered and before conversion (`check_servable_ceiling`). A role-shaped
    conversion omits the rows of entities no single currency names (`_servable_rows`), known
    only once every row has arrived, so its survivors are counted after omission and before
    conversion (`check_servable_ceiling`). A constant-price conversion omits rows a deflator
    lacks, so its rows are counted after conversion (`_counts_after_conversion`).
    `too_many_rows` therefore precedes every conversion refusal on a filtered window of a
    current-price member: a rate or recipe gap, which conversion raises, and a failed
    currency read, before which the rows are counted as they arrived. A constant-price
    member, and a `latest` window, convert before they count, so their conversion refusals
    precede `too_many_rows`. The raw-fetch guard still bounds what the read has."""
    if any(selection.continued_by is not None for selection in selections.values()):
        return None
    if conversion_plan is not None and (
        conversion_plan.spec_role is not None or _counts_after_conversion(conversion_plan)
    ):
        return None
    return ceiling


def check_servable_ceiling(
    request: MaterialisationRequest,
    table: pa.Table,
    *,
    selections: Mapping[str, FacetSelection],
    conversion_plan: MemberConversionPlan | None,
    ceiling: int,
) -> None:
    """Raises `OverCeilingError` when the servable rows (`_servable_rows`) of a member whose
    rows skipped the check as they streamed (`streaming_ceiling`) pass `ceiling`, before
    `apply_member_conversion` runs: a selection a method continues, or a role-shaped
    current-price conversion. Every other plan was checked as its rows arrived, and a
    constant-price plan is checked on its converted rows (`_counts_after_conversion`)."""
    if streaming_ceiling(
        conversion_plan, selections, ceiling
    ) is not None or _counts_after_conversion(conversion_plan):
        return
    applied_window = compute_applied_window(request.window, columnar.served_year_bounds(table))
    check_ceiling(
        columnar.coverage(
            table, declared_roles=request.declared_roles, applied_window=applied_window
        ),
        ceiling=ceiling,
    )


def dispatch_entities_and_roles(
    *,
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    bare_stat_vars: Sequence[str],
    coverage: CoverageIndex | None,
) -> tuple[Mapping[str, EntityFilter], tuple[str, ...] | None]:
    """Builds the `entities` and `roles` arguments for a shared-shape fetch.

    Role-bearing requests send `declared_roles`. Subject-only requests send
    `None`. Explicit roles skip SDMX's header pre-scan, reducing a Kenya-scale
    fetch from about 70 requests to 35. A role mismatch raises in the stream.

    Empty `role_bindings` use `CoverageIndex.exhaustive_single_axis_filter`
    when role names are available. Shared stat vars have the same role names.
    That filter covers every year, as the facet probe's coverage candidates
    do, so a fetch that has dispatch facets has entities, and
    `dfo_apis.datasets.admission.admission.sync_estimate` prices the same list. Rows outside
    a member's window are dropped as batches arrive. Without coverage or role
    names, SDMX raises its required-entity-filter error.
    """
    if declared_roles == SUBJECT_ROLE_ONLY:
        return role_bindings, None
    if role_bindings or coverage is None or not bare_stat_vars:
        return role_bindings, declared_roles
    names = coverage.role_names.get(bare_stat_vars[0])
    if names is None:
        return role_bindings, declared_roles
    exhaustive = coverage.exhaustive_single_axis_filter(
        variables=bare_stat_vars, donor_role=names.donor, recipient_role=names.recipient
    )
    return exhaustive, declared_roles


def check_role_divergence(roles: tuple[str, ...], request: MaterialisationRequest) -> None:
    """Raises `UpstreamResponseError` naming both sets when the SDMX
    response's header roles disagree with `request.declared_roles` as
    sets. The two are minted at different times over the same `StatVar`
    (`declared_roles` at shape resolution, `roles` at this fetch), so a graph
    write landing between them (e.g. an `observationProperties` edit) is the
    reachable cause, not a caller mistake. Comparison ignores order: wire
    order has no meaning `Frame.build`'s `role_keys` depends on.
    """
    reported = set(roles)
    expected = set(request.declared_roles)
    if reported != expected:
        raise UpstreamResponseError(
            f"SDMX response for stat_var {request.stat_var!r} reports role "
            f"columns {sorted(reported)!r}, but the resolved shape declares "
            f"{sorted(expected)!r}"
        )


def flatten_bound_entities(role_bindings: Mapping[str, EntityFilter]) -> tuple[str, ...]:
    """Every plain dcid across every `Sequence[str]`-bound role, deduped
    (first-seen order). A `ContainedIn`-bound role is skipped fully (its
    expansion isn't known upfront), a documented limitation shared with
    the note in `probe_facets`. An `Among`-bound role is skipped too: its members are a
    population no caller named.
    """
    seen: set[str] = set()
    entities: list[str] = []
    for filt in role_bindings.values():
        if isinstance(filt, ContainedIn | Among):
            continue
        for dcid in filt:
            if dcid not in seen:
                seen.add(dcid)
                entities.append(dcid)
    return tuple(entities)
