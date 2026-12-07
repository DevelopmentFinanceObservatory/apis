"""Generates member, group, and preview frames.

`dfo_data_tools.materialise.run.finish` builds content versions, warnings, statistics, and traces
once generation returns.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import cache, partial
from typing import TYPE_CHECKING, Final, Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import array_kernel

from dfo_data_tools.datacommons.sdmx.client import (
    SdmxClient,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxIncompatibleVariablesError,
    SdmxResponseError,
)
from dfo_data_tools.datacommons.sdmx.query import (
    DEFAULT_PLANNING_LANES,
    Among,
    ContainedIn,
    EntityFilter,
)
from dfo_data_tools.datacommons.sdmx.results import (
    observation_columns,
    observation_schema,
)
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import with_stated_unit
from dfo_data_tools.indexes.series_coverage.coverage_types import SeriesSelection
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.materialise.conversion.convert import ConversionRecord, merged_record
from dfo_data_tools.materialise.conversion.member_conversion import (
    MemberConversionPlan,
    apply_member_conversion,
    apply_member_conversion_by_series,
    conversion_graph_reader,
    omit_unmapped_rows,
    plan_member_conversion,
    without_unmapped,
)
from dfo_data_tools.materialise.conversion.series_conversion import (
    SeriesConversion,
    SeriesKey,
    series_key,
)
from dfo_data_tools.materialise.facets.candidates import (
    _SUBJECT_ROLE_ONLY,
    FACET_AXES,
    CollectionFacetProbe,
    CoverageAdmission,
    FacetBinding,
    MemberProbe,
    RowAdmission,
    VariableBreadth,
    _bound_roles_for_coverage,
    _probe_provenance_refresh,
    admitted_candidates,
    dataset_candidates,
    default_scope_of,
    fetch_role_bindings,
    read_as_datasets,
    request_scope_key,
    role_bearing_facet_candidates,
)
from dfo_data_tools.materialise.facets.facets import (
    cadences_by_member,
    declared_default_policies,
    probe_collection_candidates,
    probe_facets,
    probe_from_candidates,
)
from dfo_data_tools.materialise.facets.group_facets import (
    _as_issue,
    group_breadth,
    group_variable_breadth,
    select_group_facets,
)
from dfo_data_tools.materialise.facets.held_runs import HeldRun, read_runs
from dfo_data_tools.materialise.facets.national_currency import (
    CoverageGap,
    narrow_to_national_currency,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetElection,
    FacetSelection,
    _alternatives,
    continued_election,
    continuing_facet_ids,
    facet_election,
    joint_dispatch_facet_ids,
    joint_matches,
    select_facet,
    selected_continued_series,
)
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.columnar import row_positions
from dfo_data_tools.materialise.frames.content_version import stream_frame_sha256
from dfo_data_tools.materialise.frames.facet_collapse import FacetRank
from dfo_data_tools.materialise.frames.frame_build import (
    Frame,
    ParquetFrameSink,
    build_frame_from_member_tables,
    build_frame_from_table,
    fold_method_periods,
    names_reporters,
    period_grains,
)
from dfo_data_tools.materialise.frames.observation_rows import stream_observation_batches
from dfo_data_tools.materialise.frames.reported_share import YearTotals, fold_observations
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsFile,
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    EntityCurrencies,
    NonCurrencyUnitError,
    resolve_entity_currencies,
)
from dfo_data_tools.materialise.reads.graph import (
    Facet,
    GraphReader,
    GraphReadError,
    ProvenanceRefresh,
)
from dfo_data_tools.materialise.reads.place_scope import (
    NO_DEFAULT_SCOPE,
    AvailabilityReader,
    DefaultPlaceScope,
)
from dfo_data_tools.materialise.vocabulary.ceiling import check_ceiling
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationError,
    MaterialisationIssue,
    MaterialisationUsageError,
    MembersNotHeldError,
    MixedGrainError,
    OverCeilingError,
    UpstreamResponseError,
)
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    LatestYear,
    ReadSeries,
    RequestedWindow,
    compute_applied_window,
    latest_period,
)
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.timings import phase, record_elapsed

if TYPE_CHECKING:
    # Annotation-only import. `dfo_data_tools.indexes.series_coverage.index` requires NumPy, absent
    # from `materialise`'s pure install.
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

logger = logging.getLogger(__name__)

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
# (`_with_elected_year`) returns at most one row per observation group the first read had.
#
# A single-member fetch gets its 20 x limit. Group chunks share one
# 20 x `ceiling` total across workers. The total bounds
# cumulative rows, not peak memory. Each stream also has `max_rows=total`.
# Checks run after each batch, so the total can overshoot by one batch per
# active chunk.
_RAW_FETCH_ROWS_GUARD_MULTIPLIER = 20


class _RawRowBudget:
    """Thread-safe `20 * ceiling` row budget shared by all group chunks.

    It bounds cumulative rows, while peak memory depends on in-flight chunks.
    Single-member fetches use a separate local `20 * ceiling` guard.
    """

    def __init__(self, ceiling: int) -> None:
        self.total = _RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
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

_YEAR_GRAIN: Grains = frozenset({"year"})


def _time_period_for_window(
    window: RequestedWindow, *, year: int | None = None, grains: Grains = _YEAR_GRAIN
) -> Literal["LATEST"] | list[str] | None:
    """Uses server-side `LATEST` for latest windows and no time filter otherwise. With
    `year`, a year a latest read's member reads again, every period of that year at each of
    `grains`: its four digits, its twelve months, its days.

    The client still selects the member's one period because SDMX returns one latest row
    per matched observation group. SDMX takes exact period strings alone, so a year is asked for by
    its four digits, the period a yearly facet dates it by. A member elects a year only
    when no facet of its states a period finer than a year, so an election reads the year
    alone. A partial cut reads a sub-annual observation group's year at its grain
    (`_without_held_back`).
    """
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


type _YearRead = Callable[[int, Grains], pa.Table]
"""A `latest` read of one member's rows again at one year, at the given period grains."""


type _Election = Callable[[Sequence[tuple[str, str]]], int | None]
"""The year a `latest` read of one member elected, None when it elects none. It is given
the `(graph role, entity)` rows a conversion leaves out of the member's rows, since the
year is counted over the series the read keeps."""


@dataclass(frozen=True)
class _ElectedRead:
    """How a `latest` read of one member learns the year it elected (`elect`) and reads the
    member's rows at a year (`read`), which hands them over as the `LATEST` rows arrived:
    under the member's dispatched facets and the read's row filters. `counted` gives
    the entities on a graph role whose observation group the election counts (`elected_entities`), so
    a conversion's omissions among them are known before it elects. None for an election
    that leaves its omissions out, as Search's plan does."""

    elect: _Election
    read: _YearRead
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
    staleness recheck (`dfo_data_tools.materialise.run.dependencies.refreshed_dependencies`) through both."""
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
) -> tuple[str, ...]:
    """The entities on `graph_role` of the observation group `elected_latest_year` counts for
    `request` over `facet_ids`, in dcid order, whether or not a row of theirs has a
    value. Empty where it elects nothing, and for a role the index does not key."""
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
        or request.declared_roles == _SUBJECT_ROLE_ONLY
    ):
        return None
    names = coverage.role_names.get(stat_var)
    bound = _bound_roles_for_coverage(request.role_bindings, coverage=coverage, stat_var=stat_var)
    if names is None or bound is None:
        return None
    return stat_var, names, bound


def _omitted_rows(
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


def _read_series(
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


def _served_series(table: pa.Table, roles: Sequence[str]) -> pa.Table:
    """The observation group `table`, the rows a `latest` read of one `StatVar` serves after every
    filter deciding what it serves, contains: distinct rows on the columns in `roles`,
    found in Arrow without decoding any dcid."""
    present = [role for role in roles if role in table.column_names]
    keys = table.select(present)
    if not present or keys.num_rows == 0:
        return keys.slice(0, min(keys.num_rows, 1))
    return keys.group_by(present, use_threads=False).aggregate([])


def _latest_years(
    request: MaterialisationRequest,
    *,
    elected: int | None,
    applied_window: AppliedWindow | None,
    read: ReadSeries,
    served_period: str | None = None,
) -> dict[str, LatestYear]:
    """`request`'s entry of a result's `latest_years`: the year it elected over the observation group
    it `read`, and the year its rows have (`applied_window`) and their newest period,
    `served_period`. Empty for a window other than `latest`."""
    if request.window.kind != "latest":
        return {}
    return {
        request.stat_var: LatestYear(
            elected=elected,
            served=applied_window.end_year if applied_window is not None else None,
            facet_ids=read.facet_ids,
            omitted=read.omitted,
            served_period=served_period,
        )
    }


@dataclass(frozen=True)
class _MemberOutcome:
    """One member's frame and summary, consumed by `dfo_data_tools.materialise.run.finish` after revision reads.

    `coverage` and `served_entities_by_role` replace the survivor table to
    avoid retaining rows across a group generation. `conversion_record`
    is `None` when no arithmetic ran. `conversion_recipe_id` is `None` for a
    native or non-request unit. A conversion plan resolves it before fetch.
    `default_scope` is the member's default place scope (`MemberProbe.scope`), for a
    request that binds no entity. `series_conversions` has each converted observation group's record
    (`_convert_by_series`). `probe_empty` is true when the member's probe returned zero
    candidate, and the outcome then has no row and no selection. `provenance_refresh` records
    the dispatched provenance's refresh dates, read before the fetch (`_dispatch_refresh`).
    `candidate_provenances` has the provenance of every candidate its election ranked.
    `coverage_gaps` has the places a national-currency unit binding serves no row at
    (`_national_currency_probe`). `latest_years` has the member's year under a `latest`
    window (`_latest_years`), and `read_series` the observation group its read has under any window.
    `year_totals` has the year sums a partial year's reported share is read from
    (`_share_totals`), whatever the window opts in to. `held_runs` lists the runs of partial and projected years the member's sources mark beyond
    its served actual years, whatever its
    window (`held_runs.read_runs`). `latest_served` records, under a `latest` window, the
    observation group in the member's served rows (`_served_series`), the cross-section its
    `missing_year` is counted against (`dfo_data_tools.indexes.series_coverage.index.missing_year`), and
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
class _GroupOutcome:
    """One aggregate group result, consumed by `dfo_data_tools.materialise.run.finish` after revision reads.

    The frame is rebuilt on demand from in-memory canonical Parquet, one row
    group at a time. `frame_sha256` and `series_statistics` are computed during
    the fetch pass, avoiding a second read. Pooled coverage and served entities
    summarise all rows. Per-member counts and conversion details remain keyed
    by `stat_var` for trace and preview consumers. A conversion record is
    `None` when no arithmetic ran. Recipe IDs are `None` for ref/unbound or
    native-satisfied units. `default_scope` is the group's default place
    scope, for members that bind no entity. `series_conversions` has every
    member's converted observation group's records (`_convert_by_series`). `off_cadence_members`,
    `out_of_window_members` and `unserved_members` are `_GroupPlan`'s. `probe_empty` is true
    when no member's probe returned a candidate, and the outcome then has no row and no
    selection. `provenance_refresh` is
    `_MemberOutcome.provenance_refresh` for the group's shared selection, and
    `candidate_provenances` every member's as `_MemberOutcome.candidate_provenances` has it. `method_periods`
    maps each `measurementMethod` the rows name to the earliest and latest period in its rows
    (`frame_build.fold_method_periods`). `latest_years` has each member's year under
    a `latest` window (`_latest_years`), and `read_series` identifies the observation group each member's read includes
    under any window. `year_totals` is every member's `_MemberOutcome.year_totals`, and
    `held_runs` every member's `_MemberOutcome.held_runs`, merged per kind and source.
    `member_provenances` maps each member's `stat_var` to the provenances of its probe's
    candidates, which an absent member's zero reads (`absent_zero_members`). A `latest`
    group states each member's served observation group in `latest_served`, one row of its role
    columns each (`_served_series`), for the coverage index to count the rest against
    (`dfo_data_tools.indexes.series_coverage.index.missing_year`). `stated_units` has the trace entry of each
    member a read wrote a unit into a row of (`_MemberOutcome.stated_units`), by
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


@dataclass(frozen=True)
class _PreviewOutcome:
    """Preview result with a limited frame and full-survivor summary.

    `total_rows`, coverage, and served entities describe every survivor.
    `frame` includes at most `limit` rows, or for a read with `series_roles`
    at most `series_limit` rows of each observation group the read returned.
    `series_total_rows` has each observation group's survivors for a read with
    `series_roles`, keyed by the observation group's dcids on those roles, and is empty
    otherwise. `conversion_record` is `None` when
    no arithmetic ran. `conversion_recipe_id` is `None` for ref/unbound or
    native-satisfied units.

    `full_frame` contains all survivors only when `mint_full_frame=True`, for
    hashing a preview's content version. Otherwise it is `None` to avoid a
    second frame build. `default_scope` is `_MemberOutcome.default_scope`.

    `series_conversion_records` has one record per observation group of a preview read
    with `series_roles`, keyed by the observation group's dcids on those roles, when
    conversion ran arithmetic. It is empty otherwise.
    """

    frame: Frame
    full_frame: Frame | None
    served_entities_by_role: dict[str, set[str]]
    selections: dict[str, FacetSelection]
    coverage: Coverage
    applied_window: AppliedWindow | None
    total_rows: int
    truncated: bool
    conversion_record: ConversionRecord | None
    conversion_recipe_id: str | None
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    series_conversion_records: dict[tuple[str, ...], ConversionRecord] = field(default_factory=dict)
    series_total_rows: dict[tuple[str, ...], int] = field(default_factory=dict)


@dataclass(frozen=True)
class SpanRead:
    """How a preview reads the span of years its caller serves inside the request's window,
    as a mint of the request elects, masks and collapses its rows under the whole window and
    keeps the span afterwards (`dfo_data_tools.materialise.run.composite.compose_components`).

    `served`, a closed range, is the span. The preview keeps the rows in it alone once they
    are masked, collapsed and converted, before it counts, truncates or builds them.
    `fetched`, a closed range inside the request's window with `served`, is the years the
    SDMX read asks for, each by its four digits, the period a yearly facet dates it by; None
    asks for every period of the window. An observation group's continuation mask
    (`columnar.continuation_mask`) reads every selected row at or after the span's first year,
    so a read whose facets a method may continue fetches to the window's end.

    `ranks` has each observation group's facet collapse ranks over the whole window
    (`facet_collapse.facet_rank`), keyed by the observation group's dcids on the read's `series_roles`, or
    `()` for a read leaving no role open. A read fetching part of the window ranks the facets
    two contest by them, because part of the window can omit rows it needs to rank the facets. An observation group
    `ranks` lacks, or one with a facet its ranks lack, ranks every facet by its rows
    (`facet_collapse.collapse_duplicate_identity_facets_table`)."""

    served: RequestedWindow
    fetched: RequestedWindow | None = None
    ranks: Mapping[tuple[str, ...], Mapping[str | None, FacetRank]] | None = None

    def check(self, window: RequestedWindow) -> None:
        """Raise `MaterialisationUsageError` unless `served` is a closed range inside
        `fetched`, and `fetched` a closed range inside `window`, a range or every date."""
        if window.kind == "latest":
            raise MaterialisationUsageError("a span read reads a range or every date")
        if self.fetched is not None:
            _check_inside(self.fetched, window, name="fetched")
        _check_inside(self.served, self.fetched or window, name="served")

    @property
    def fetched_periods(self) -> tuple[str, ...] | None:
        """The periods the SDMX read asks for: each year of `fetched`, or None for every one."""
        if self.fetched is None:
            return None
        assert self.fetched.start_year is not None and self.fetched.end_year is not None
        return tuple(
            str(year) for year in range(self.fetched.start_year, self.fetched.end_year + 1)
        )


def _check_inside(years: RequestedWindow, window: RequestedWindow, *, name: str) -> None:
    """Raise `MaterialisationUsageError` unless `years` is a closed range inside `window`."""
    first, last = years.start_year, years.end_year
    if years.kind != "range" or first is None or last is None:
        raise MaterialisationUsageError(f"a span read's {name} years are a closed range")
    if (window.start_year is not None and first < window.start_year) or (
        window.end_year is not None and last > window.end_year
    ):
        raise MaterialisationUsageError(
            f"a span read's {name} years {first}-{last} lie outside "
            f"{window.start_year}-{window.end_year}"
        )


@dataclass(frozen=True)
class _PreparedPreview:
    """A preview after selection, admission and latest reduction, before arithmetic.

    Search uses this short-lived state to choose one actual latest period across
    several reads.  It is deliberately kept internal: ``pipeline`` exposes only
    the periods needed for that coordination and finalises it into a PreviewResult.
    `year` is the year a `latest` read elected, None when it elected none. `table` then
    has the rows in that year beside each observation group's latest (`columnar.latest_rows`).
    """

    request: MaterialisationRequest
    probe: MemberProbe
    selections: Mapping[str, FacetSelection]
    conversion_plan: MemberConversionPlan | None
    table: pa.Table
    currencies: EntityCurrencies | None
    series_currencies: Mapping[tuple[str, ...], EntityCurrencies | None]
    limit: int
    ceiling: int
    mint_full_frame: bool
    series_roles: tuple[str, ...]
    series_limit: int | None
    year: int | None = None

    @property
    def latest_period(self) -> str | None:
        """The greatest retained period after admission and currency omissions."""
        if not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist())

    @property
    def elected_period(self) -> str | None:
        """The newest retained period in the year the read elected. None when it elected
        none or retains no row in that year."""
        if self.year is None or not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist(), year=self.year)


def _admitted(probe: MemberProbe, request: MaterialisationRequest) -> MemberProbe:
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


def _stated_units(requests: Iterable[MaterialisationRequest]) -> dict[str, str]:
    """The unit each of `requests` states for its rows with none, by bare `StatVar` dcid, as
    a read fills its rows' null `unit` cells (`stated_unit.fill_stated_units`)."""
    return {
        bare_stat_var_ref(request.stat_var): request.stated_unit.unit
        for request in requests
        if request.stated_unit is not None
    }


def _stated_unit_entries(
    requests: Iterable[MaterialisationRequest], filled: AbstractSet[str]
) -> tuple[dict[str, object], ...]:
    """The trace entry of the unit each of `requests` stated (`StatedUnit.as_trace_entry`),
    for those whose rows a read filled (`filled`, bare dcids), in `requests` order."""
    return tuple(
        request.stated_unit.as_trace_entry(request.stat_var)
        for request in requests
        if request.stated_unit is not None and bare_stat_var_ref(request.stat_var) in filled
    )


def _national_currency_probe(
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


def _select_member_facets(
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
            issues.append(_as_issue(axis, exc))
        except MaterialisationError as exc:
            codes_seen.add(exc.code)
            issues.append(_as_issue(axis, exc))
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
            alternatives, truncated = _alternatives(dispatchable, axis, graph)
            coherence_issues.append(
                _as_issue(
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


def _validate_empty_member_probe(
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
        _select_member_facets(request, candidates, graph=graph)


def _log_no_joint_facet_match(stat_var: str, selections: Mapping[str, FacetSelection]) -> None:
    """Logs a skipped fetch when no candidate matches every selected ref.

    This DEBUG message has no wire or trace effect. `.get` handles group
    selections that omit unbound `measurementMethod` for index-sourced groups.
    """
    provenance = selections.get("provenance")
    measurement_method = selections.get("measurementMethod")
    unit = selections.get("unit")
    logger.debug(
        "no probed candidate jointly matched every selected facet ref for "
        "stat_var=%r; skipping the SDMX fetch (provenance=%r, measurementMethod=%r, "
        "unit=%r)",
        stat_var,
        provenance.ref if provenance is not None else None,
        measurement_method.ref if measurement_method is not None else None,
        unit.ref if unit is not None else None,
    )


def _raw_fetch_guard_error(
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


def _split_by_roles(
    table: pa.Table, roles: Sequence[str]
) -> list[tuple[tuple[str, ...], pa.Table]]:
    """`table`'s rows grouped by their dcids on `roles`, in first-seen order: one group per
    observation group of a read that leaves those roles open."""
    columns = [table[role].to_pylist() for role in roles]
    rows_by_key: dict[tuple[str, ...], list[int]] = {}
    for row, key in enumerate(zip(*columns, strict=True)):
        rows_by_key.setdefault(key, []).append(row)
    return [(key, table.take(pa.array(rows, type=pa.int64()))) for key, rows in rows_by_key.items()]


def _convert_by_series(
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


def _admitted_series_rows(
    table: pa.Table, roles: Sequence[str], allowed: frozenset[tuple[str, ...]] | None
) -> pa.Table:
    """Keep only planned open-role tuples before omissions and latest reduction."""
    if not roles or allowed is None:
        return table
    keys = list(zip(*(table[role].to_pylist() for role in roles), strict=True))
    return table.filter(pa.array([key in allowed for key in keys], type=pa.bool_()))


def _most_recent_rows(table: pa.Table, limit: int) -> pa.Table:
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


def _with_elected_year(
    table: pa.Table, *, year: int, admission: RowAdmission, read: _YearRead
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

    again = read(year, _YEAR_GRAIN)
    return pa.concat_tables(
        [
            table.filter(pc.invert(columnar.year_mask(table, year=year))),
            again.filter(columnar.year_mask(again, year=year)),
        ]
    )


def _apply_latest_reduction(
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
    table = columnar.latest_rows(table, year=year)
    return table.filter(
        columnar.survivor_mask(table, selections=selections, window=window, admission=admission)
    )


def _without_held_back(
    table: pa.Table,
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    elected: _ElectedRead | None,
) -> tuple[pa.Table, _ElectedRead | None]:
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
    years = (through,) if grains == _YEAR_GRAIN else (through, through + 1)
    for year in years:
        again = elected.read(year, grains)
        table = pa.concat_tables(
            [
                table.filter(pc.invert(columnar.year_mask(table, year=year))),
                again.filter(columnar.year_mask(again, year=year)),
            ]
        )
    return table, elected


def _servable_rows(
    table: pa.Table,
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    conversion_plan: MemberConversionPlan | None,
    ceiling_check: Callable[[pa.Table], None] | None = None,
    elected: _ElectedRead | None = None,
) -> tuple[pa.Table, EntityCurrencies | None, int | None, tuple[tuple[str, str], ...]]:
    """Omits the rows of entities no single currency names (`omit_unmapped_rows`), then
    reduces latest-window rows (`_apply_latest_reduction`), so a member's latest period is
    one a converted row has, then keeps a continuing method's rows only past each
    observation group's last served period (`columnar.continuation_mask`). Returns the rows, the
    currencies `apply_member_conversion` converts them into, the year a `latest` read
    elected, and the `(graph role, entity)` rows the election counted without
    (`_omitted_rows`).

    A `latest` read given `elected` asks it for the member's year, counted without the
    omitted entities, and reads the rows in that year a `LATEST` read lacks
    (`_with_elected_year`). The returned rows then have the newest period in that year
    alongside the latest period available across the member, and the caller serves
    the first when a row has it (`columnar.elected_rows`). A member without an
    elected year keeps the latest period present in any of its observation groups.

    A latest window's rows arrive unfiltered, so currencies resolve for the rows that pass
    the facet and admission filters, whatever their value. These are each observation group's newest
    row, and so every entity the read of the elected year can add a row of. They resolve in
    the same read for the entities the election counts (`_ElectedRead.counted`), and the
    election runs once, before any row's value is read, without the ones no currency names.
    The returned currencies name as unmapped only the entities a row of either read has a
    value for (`_holding_a_value`), which warnings and the empty result report, and one of
    those the election did not count is logged. Other window kinds arrive filtered. When the currency read fails on a filtered window
    (a `NonCurrencyUnitError`, a graph read or the deadline), `ceiling_check` runs on the
    rows before omission, a continuing method's earlier rows left out, and its
    `OverCeilingError` wins, then the failure re-raises. Those are the rows that would serve
    had no entity been omitted. A latest window converts before its ceiling check, so its
    failure raises as it is.

    A latest window's rows, and those `elected` reads, first exclude rows cut by the window
    (`_without_held_back`). Other windows' rows arrive without them
    (`columnar.selected_mask`).
    """
    if window.kind == "latest":
        table, elected = _without_held_back(
            table, window=window, selections=selections, admission=admission, elected=elected
        )
    served = (
        table.filter(
            pc.and_(
                columnar.selection_mask(table, selections=selections),
                columnar.admission_mask(table, admission=admission),
            )
        )
        if window.kind == "latest"
        else table
    )
    role = conversion_plan.graph_role if conversion_plan is not None else None
    counted = (
        elected.counted(role)
        if elected is not None
        and elected.counted is not None
        and role is not None
        and window.kind == "latest"
        else ()
    )
    try:
        _, resolved = omit_unmapped_rows(conversion_plan, table, served=served, entities=counted)
    except Exception:
        if ceiling_check is not None and window.kind != "latest":
            ceiling_check(table.filter(columnar.continuation_mask(table, selections=selections)))
        raise
    currencies = _holding_a_value(resolved, conversion_plan, served)
    table = without_unmapped(conversion_plan, table, currencies)
    left_out = set(counted).intersection(resolved.unmapped) if resolved is not None else set()
    year = None
    if elected is not None and window.kind == "latest":
        year = elected.elect(tuple((role, entity) for entity in sorted(left_out) if role))
        if year is not None:
            read = _with_elected_year(table, year=year, admission=admission, read=elected.read)
            currencies = _holding_a_value(resolved, conversion_plan, served, read)
            table = without_unmapped(conversion_plan, read, currencies)
        if elected.counted is not None and currencies is not None:
            uncounted = sorted(set(currencies.unmapped) - left_out)
            if uncounted:
                # The election counts the index's observation group, so an entity the index has no
                # observation group of changes no count. Its rows are left out as any unmapped entity's.
                logger.warning(
                    "latest read omits %d entities no currency names that the coverage "
                    "index holds no series of, so the election did not leave them out: %s",
                    len(uncounted),
                    uncounted[:10],
                )
    table = _apply_latest_reduction(
        table, window=window, selections=selections, admission=admission, year=year
    )
    rows = table.filter(columnar.continuation_mask(table, selections=selections))
    return rows, currencies, year, _omitted_rows(conversion_plan, currencies, also=left_out)


def _row_pass_mask(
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
    (`_ShareRows`). `observed` is `columnar.observed_mask(table)`, computed here when not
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
class _ShareRows:
    """One member's rows read only to count a partial year's reported share (`_row_pass_mask`),
    kept apart from the rows it serves. It has at most `cap` rows, the mint's row ceiling.
    Past the cutoff it releases the retained rows and keeps only the `provenance` cells of every row
    it was given, `dropped`, whose pairs then state no share (`_share_totals`)."""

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
class _ReadLog:
    """A member's read at a year (`_ElectedRead.read`) that keeps the rows each call read, as
    they arrived, by year, so a `latest` read's share counts the year before its partial year
    from the read after the exclusion filter (`_without_held_back`)."""

    read: _YearRead
    tables: dict[int, pa.Table] = field(default_factory=dict)

    def __call__(self, year: int, grains: Grains) -> pa.Table:
        table = self.read(year, grains)
        self.tables[year] = table
        return table


def _share_totals(
    request: MaterialisationRequest,
    rows: pa.Table,
    *,
    share: _ShareRows | None,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    reads: _ReadLog | None,
) -> dict[tuple[str | None, str], YearTotals]:
    """The year sums a partial year's reported share is read from
    (`reported_share.fold_observations`), over the rows a member read of its sources' partial
    years and the years before them (`columnar.share_year_mask`), unconverted and under the
    facet, admission, observed-value and continuing-method rules a served row passes, before
    any window or exclusion filter.

    A range or `all` read's `rows` are the rows its row pass serves, and `share` the rows it
    read only to count the share (`_row_pass_mask`). When `share` let its rows go past the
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
    rows: pa.Table, *, window: RequestedWindow, reads: _ReadLog | None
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
        reads(through, _YEAR_GRAIN)
    prior = reads.tables[through]
    return through, prior.filter(columnar.year_mask(prior, year=through))


def _holding_a_value(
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


def _streaming_ceiling(
    conversion_plan: MemberConversionPlan | None,
    selections: Mapping[str, FacetSelection],
    ceiling: int,
) -> int | None:
    """The survivor ceiling a member's rows are checked against as they stream: `ceiling`,
    or None for a selection a method continues or a conversion that omits rows. A continuing
    method's rows serve only past each observation group's last served period
    (`columnar.continuation_mask`), known only once every row has arrived, so its rows are
    counted once filtered and before conversion (`_check_servable_ceiling`). A role-shaped
    conversion omits the rows of entities no single currency names (`_servable_rows`), known
    only once every row has arrived, so its survivors are counted after omission and before
    conversion (`_check_servable_ceiling`). A constant-price conversion omits rows a deflator
    lacks, so its rows are counted after conversion (`_counts_after_conversion`).
    `over_ceiling` therefore precedes every conversion refusal on a filtered window of a
    current-price member: a rate or recipe gap, which conversion raises, and a failed
    currency read, before which the rows are counted as they arrived. A constant-price
    member, and a `latest` window, convert before they count, so their conversion refusals
    precede `over_ceiling`. The raw-fetch guard still bounds what the read has."""
    if any(selection.continued_by is not None for selection in selections.values()):
        return None
    if conversion_plan is not None and (
        conversion_plan.spec_role is not None or _counts_after_conversion(conversion_plan)
    ):
        return None
    return ceiling


def _check_servable_ceiling(
    request: MaterialisationRequest,
    table: pa.Table,
    *,
    selections: Mapping[str, FacetSelection],
    conversion_plan: MemberConversionPlan | None,
    ceiling: int,
) -> None:
    """Raises `OverCeilingError` when the servable rows (`_servable_rows`) of a member whose
    rows skipped the check as they streamed (`_streaming_ceiling`) pass `ceiling`, before
    `apply_member_conversion` runs: a selection a method continues, or a role-shaped
    current-price conversion. Every other plan was checked as its rows arrived, and a
    constant-price plan is checked on its converted rows (`_counts_after_conversion`)."""
    if _streaming_ceiling(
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


def _dispatch_entities_and_roles(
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
    `datasets_api.admission.sync_estimate` prices the same list. Rows outside
    a member's window are dropped as batches arrive. Without coverage or role
    names, SDMX raises its required-entity-filter error.
    """
    if declared_roles == _SUBJECT_ROLE_ONLY:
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


def _fetch_member_batches(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    bare_stat_var: str,
    dispatch_ids: tuple[str, ...],
    selections: Mapping[str, FacetSelection],
    probe: MemberProbe,
    ceiling: int,
    coverage: CoverageIndex | None = None,
    deadline: float | None,
    progress: RowProgress | None = None,
    streaming_ceiling: int | None,
    year: int | None = None,
    grains: Grains = _YEAR_GRAIN,
    share: _ShareRows | None = None,
    filled: set[str] | None = None,
) -> tuple[pa.Schema, list[pa.RecordBatch]]:
    """Fetches one member under a raw-row cap of `20 * ceiling`, each row's null `unit` cell
    in the unit `request` states, its `StatVar` joining `filled` when one was
    (`stated_unit.fill_stated_units`). With `year`, a year a
    `latest` read's member reads again, it fetches the member's rows in that year alone, at
    `grains` (`_time_period_for_window`). A non-latest read's rows read only to count a
    partial year's reported share go to `share` (`_collect_surviving_batches`).

    Checks header roles before consuming batches. Coverage supplies roles and
    an exhaustive entity filter for unbound role requests. A subject-only
    request that binds no entity fetches `probe.places`, and rows pass
    `probe.admission`. Non-latest batches
    are filtered as they arrive. Exceeding `streaming_ceiling` (`_streaming_ceiling`) raises
    `OverCeilingError` with up to one batch of overshoot. Latest reads buffer raw rows for a
    global period reduction, then filter. The raw cap also raises
    `OverCeilingError`. Progress counts only non-latest survivors. Heartbeats
    renew the worker lease independently.
    """
    raw_guard = _RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
    entities, dispatch_roles = _dispatch_entities_and_roles(
        role_bindings=fetch_role_bindings(
            request.role_bindings, request.declared_roles, places=probe.places
        ),
        declared_roles=request.declared_roles,
        bare_stat_vars=(bare_stat_var,),
        coverage=coverage,
    )
    try:
        with stream_observation_batches(
            sdmx=sdmx,
            graph=graph,
            variables=[bare_stat_var],
            entities=entities,
            facet_ids=dispatch_ids,
            time_period=_time_period_for_window(request.window, year=year, grains=grains),
            roles=dispatch_roles,
            max_rows=raw_guard,
            deadline=deadline,
            stated_units=_stated_units([request]),
            filled=filled,
        ) as (roles, sdmx_batches):
            _check_role_divergence(roles, request)
            schema = observation_schema(roles)
            if request.window.kind == "latest":
                batches = list(sdmx_batches)
            else:
                batches = _collect_surviving_batches(
                    sdmx_batches,
                    schema=schema,
                    window=request.window,
                    selections=selections,
                    admission=probe.admission,
                    ceiling=streaming_ceiling,
                    stat_var=request.stat_var,
                    progress=progress,
                    share=share,
                )
    except SdmxCapExceededError as exc:
        raise _raw_fetch_guard_error(request, exc, raw_guard=raw_guard, ceiling=ceiling) from exc
    return schema, batches


def _planning_graph(
    requests: Sequence[MaterialisationRequest], *, graph: GraphReader
) -> GraphReader:
    """`graph` itself unless some member binds a unit request. Then a
    `conversion_graph_reader` over every member's `StatVar`, so planning reads
    each `StatVar`'s conversion arcs in one batch and each provenance and
    currency node once, however many members share them.
    """
    if not any(
        (binding := request.facet_bindings.get("unit")) is not None and binding.state == "request"
        for request in requests
    ):
        return graph
    return conversion_graph_reader(graph, stat_vars=[request.stat_var for request in requests])


def _probe_member(
    request: MaterialisationRequest,
    *,
    graph: GraphReader,
    availability: AvailabilityReader,
    coverage: CoverageIndex | None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None,
) -> MemberProbe:
    """Returns one member's probe (`facets.probe_facets`).

    `precomputed_probe` is a one-request `CollectionFacetProbe` and skips the graph read.
    """
    if precomputed_probe is not None:
        return precomputed_probe.members[0]
    return probe_facets(
        stat_var=bare_stat_var_ref(request.stat_var),
        bound_entities=_flatten_bound_entities(request.role_bindings),
        graph=graph,
        availability=availability,
        settle=True,
        declared_roles=request.declared_roles,
        role_bindings=request.role_bindings,
        coverage=coverage,
        window=request.window,
        deadline=deadline,
    )


type AbsentRule = Callable[[str, str | None, int | None], bool]
"""Whether an observation dataset `d` carries no row for, on a series its member provenance
`p` files, in year `y`, adds zero to a sum, called as `rule(d, p, y)`, `y` `None` for a year
not known (`code_index.members.absent_reads_zero_in` over a code index and a coverage
index)."""


def absent_zero_members(
    selections: Mapping[str, FacetSelection],
    absent_reads_zero: AbsentRule | None,
    *,
    member_provenances: Mapping[str, AbstractSet[str | None]],
    window: AppliedWindow | None,
) -> frozenset[str]:
    """The members of `member_provenances` with no observation in the requested years
    that go unreported, since each adds zero in every year of `window`.

    `selections` must dispatch one dataset, the provenance selection's ref being the dataset's
    id (`facets.read_as_datasets`), and `absent_reads_zero` must read the member's absence as
    zero in each year from `window.start_year` to `window.end_year`, for each provenance of
    the dataset among the member's candidates in `member_provenances`, or for no provenance
    when none is. A window open at either end reads one year not known. Without
    `absent_reads_zero` every dataset reads unknown. The mint (`pipeline.materialise_group`)
    and the stored-warning backfill (`datasets_api.warning_backfill`) both ask this."""
    served = dispatched_provenances(selections)
    if absent_reads_zero is None or len(served) != 1:
        return frozenset()
    (dataset,) = served
    years: Sequence[int | None] = (
        range(window.start_year, window.end_year + 1)
        if window is not None and window.start_year is not None and window.end_year is not None
        else (None,)
    )
    return frozenset(
        member
        for member, provenances in member_provenances.items()
        if all(
            absent_reads_zero(dataset, provenance, year)
            for provenance in _filed_by(provenances, dataset)
            for year in years
        )
    )


def _filed_by(provenances: AbstractSet[str | None], dataset: str) -> tuple[str | None, ...]:
    """The member provenances of `dataset` among `provenances`, sorted, or one `None` when
    none is."""
    filed = sorted(p for p in provenances if p is not None and dataset_of(p) == dataset)
    return tuple(filed) or (None,)


def dispatched_provenances(selections: Mapping[str, FacetSelection]) -> list[str]:
    """The sorted provenance refs `selections` dispatch: a plain table's provenance, or a
    declared dataset's id (`facets.read_as_datasets`)."""
    return sorted(
        {
            selection.ref
            for selection in selections.values()
            if selection.axis == "provenance" and selection.ref is not None
        }
    )


def _dispatch_refresh(
    selections: Mapping[str, FacetSelection],
    *,
    precomputed_probe: CollectionFacetProbe | None,
    graph: GraphReader,
) -> dict[str, ProvenanceRefresh]:
    """The refresh dates of the provenances `selections` dispatch, called before the fetch so
    a run's source tokens are never newer than its rows. Dates in `precomputed_probe`
    serve as read. The rest come from one `node_arcs_many`. A declared dataset's id takes the
    newest of its Dataset node's date and every member's (`facets._probe_provenance_refresh`)."""
    refs = dispatched_provenances(selections)
    known = precomputed_probe.provenance_refresh if precomputed_probe is not None else {}
    missing = [ref for ref in refs if ref not in known]
    read = _probe_provenance_refresh(missing, graph=graph)
    return {ref: known[ref] if ref in known else read[ref] for ref in refs}


def _plan_conversion(
    *,
    request: MaterialisationRequest,
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache | None,
    deadline: float | None,
) -> MemberConversionPlan | None:
    """Plans unit conversion before fetch when the selection includes a request.

    Ref or unbound units return `None` without touching `rate_cache`. A
    Request-form units need the process-wide cache, which retains tables
    across calls. A missing cache raises `MaterialisationUsageError`.
    """
    unit = selections.get("unit")
    if unit is None or unit.request is None:
        return None
    if rate_cache is None:
        raise MaterialisationUsageError(
            "a request-form unit binding needs the process-wide rate_tables."
            "RateTableCache to load its conversion tables through; none was supplied"
        )
    return plan_member_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )


def _generate_member(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int,
    rate_cache: RateTableCache | None,
    coverage: CoverageIndex | None = None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> _MemberOutcome:
    """Probes, selects facets, fetches, and builds one member inside a revision read.

    It checks response roles before consuming batches. Rows must match all
    selected refs together. SDMX facet IDs only narrow the OR-set of joint
    matches. With no joint candidate, it skips the fetch and returns empty.
    Non-latest rows filter batch by batch. Latest rows buffer for a global
    period reduction. `_finish_member_table` applies conversion, collapse,
    coverage, ceiling checks, and frame construction.

    A probe with no candidate returns the empty outcome before any selection
    or conversion plan (`_MemberOutcome.probe_empty`), since the requested places have no observations for its variable.

    Conversion plans resolve before fetch. A supplied one-request
    `precomputed_probe` skips the graph probe. Otherwise the function probes
    (`_probe_member`). Rows pass the probe's admission as well as the
    selection. `coverage` supplies
    probe counts and fetch filters. `deadline` is an absolute monotonic time
    passed to SDMX. `progress` tracks non-latest survivors.
    """
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    probe, coverage_gaps = _national_currency_probe(
        request,
        _probe_member(
            request,
            graph=graph,
            availability=sdmx,
            coverage=coverage,
            precomputed_probe=precomputed_probe,
            deadline=deadline,
        ),
        graph=graph,
        deadline=deadline,
    )
    probe = _admitted(probe, request)
    if not probe.candidates:
        _validate_empty_member_probe(request, coverage=coverage, graph=graph)
        empty = _finish_member_table(
            request,
            {},
            pa.Table.from_batches([], schema=observation_schema(request.declared_roles)),
            ceiling=ceiling,
            conversion_plan=None,
            currencies=None,
            default_scope=probe.scope,
        )
        return replace(
            empty,
            probe_empty=True,
            coverage_gaps=coverage_gaps,
            latest_years=_latest_years(
                request, elected=None, applied_window=None, read=ReadSeries()
            ),
            read_series={request.stat_var: ReadSeries()},
        )

    election = _select_member_facets(
        request,
        probe.candidates,
        graph=graph,
        breadth=probe.breadth_in(request.window),
        variable_breadth=probe.variable_breadth,
    )
    selections = election.selections
    conversion_plan = _plan_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )
    provenance_refresh = _dispatch_refresh(
        selections, precomputed_probe=precomputed_probe, graph=graph
    )
    dispatch_ids = joint_dispatch_facet_ids(probe.candidates, election, member=0)
    elected: _ElectedRead | None = None
    reads: _ReadLog | None = None
    share = _ShareRows(cap=ceiling) if request.window.kind != "latest" else None
    filled: set[str] = set()
    if dispatch_ids:
        fetch = partial(
            _fetch_member_batches,
            request,
            filled=filled,
            sdmx=sdmx,
            graph=graph,
            bare_stat_var=bare_stat_var,
            dispatch_ids=dispatch_ids,
            selections=selections,
            probe=probe,
            ceiling=ceiling,
            coverage=coverage,
            deadline=deadline,
            progress=progress,
            streaming_ceiling=_streaming_ceiling(conversion_plan, selections, ceiling),
        )
        schema, batches = fetch(share=share)
        reads = _ReadLog(
            lambda year, grains: pa.Table.from_batches(
                fetch(year=year, grains=grains)[1], schema=schema
            )
        )
        elected = _ElectedRead(
            elect=partial(elected_latest_year, request, coverage=coverage, facet_ids=dispatch_ids),
            read=reads,
            counted=partial(elected_entities, request, coverage=coverage, facet_ids=dispatch_ids),
        )
    else:
        # No probed candidate's (provenance, measurementMethod, unit) jointly
        # matches all three selected refs at once, so the post-fetch per-row
        # AND-filter would keep zero rows from any fetch. This degrades to
        # empty_result (handled below/in `_finish_member`) without spending a
        # network call. Passing `dispatch_ids` through unconditionally would
        # be wrong here: `stream_observation_batches` treats a falsy
        # `facet_ids` as "no facetId filter" (fetch every facet), the
        # opposite of what an empty joint dispatch set means.
        _log_no_joint_facet_match(request.stat_var, selections)
        schema = observation_schema(request.declared_roles)
        batches = []

    survivors = pa.Table.from_batches(batches, schema=schema)
    table, currencies, year, omitted = _servable_rows(
        survivors,
        window=request.window,
        selections=selections,
        admission=probe.admission,
        conversion_plan=conversion_plan,
        ceiling_check=partial(
            _check_servable_ceiling,
            request,
            selections=selections,
            conversion_plan=conversion_plan,
            ceiling=ceiling,
        ),
        elected=elected,
    )
    served = columnar.elected_rows(table, year=year)
    outcome = _finish_member_table(
        request,
        selections,
        served,
        ceiling=ceiling,
        conversion_plan=conversion_plan,
        currencies=currencies,
        default_scope=probe.scope,
        year_totals=_share_totals(
            request,
            survivors,
            share=share,
            selections=selections,
            admission=probe.admission,
            reads=reads,
        ),
    )
    read = _read_series(
        dispatch_ids, continuing_facet_ids(probe.candidates, election, member=0), omitted
    )
    return replace(
        outcome,
        provenance_refresh=provenance_refresh,
        candidate_provenances=frozenset(c.provenance_id for c in probe.candidates),
        coverage_gaps=coverage_gaps,
        latest_years=_latest_years(
            request,
            elected=year,
            applied_window=outcome.applied_window,
            read=read,
            served_period=outcome.served_period,
        ),
        read_series={request.stat_var: read},
        held_runs=read_runs([(probe.candidates, frozenset(dispatch_ids))]),
        stated_units=_stated_unit_entries([request], filled),
    )


def _surviving_tables(
    batches: Iterator[pa.RecordBatch],
    *,
    schema: pa.Schema,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
) -> Iterator[pa.Table]:
    """Each batch filtered by window, facet, admission, and observed-value rules, as the read
    yields it."""
    for batch in batches:
        table = pa.Table.from_batches([batch], schema=schema)
        yield table.filter(
            columnar.survivor_mask(table, selections=selections, window=window, admission=admission)
        )


def _collect_surviving_batches(
    batches: Iterator[pa.RecordBatch],
    *,
    schema: pa.Schema,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    ceiling: int | None,
    stat_var: str,
    progress: RowProgress | None = None,
    share: _ShareRows | None = None,
) -> list[pa.RecordBatch]:
    """Keeps each batch's survivors, the rows its row pass serves (`_row_pass_mask`) that
    `admission` admits.

    Raises `OverCeilingError` as soon as survivors exceed `ceiling`, with up
    to one batch of overshoot, and so stops pulling batches from the read. A `None`
    ceiling keeps every survivor (`_streaming_ceiling`).
    The admitted rows read only to count a partial year's reported share go to `share`,
    and are dropped with none given. The ceiling and progress never count them.
    Progress, when supplied, counts each batch's surviving rows. Latest windows
    are reduced after buffering the response.
    """
    survivors: list[pa.RecordBatch] = []
    survivor_count = 0
    for batch in batches:
        table = pa.Table.from_batches([batch], schema=schema)
        served, share_only = _row_pass_mask(table, selections=selections, window=window)
        admitted = columnar.admission_mask(table, admission=admission)
        survivor_table = table.filter(pc.and_(served, admitted))
        if share is not None and share_only is not None:
            share.add(table.filter(pc.and_(share_only, admitted)))
        survivor_count += survivor_table.num_rows
        survivors.extend(survivor_table.to_batches())
        if progress is not None:
            progress.add(survivor_table.num_rows)
        if ceiling is not None and survivor_count > ceiling:
            message, detail = _mid_stream_ceiling_message(stat_var, chunk_size=1, ceiling=ceiling)
            raise OverCeilingError(
                message, detail=detail, ceiling_kind="rows", count=survivor_count, cap=ceiling
            )
    return survivors


def _finish_member_table(
    request: MaterialisationRequest,
    selections: dict[str, FacetSelection],
    table: pa.Table,
    *,
    ceiling: int,
    conversion_plan: MemberConversionPlan | None,
    currencies: EntityCurrencies | None,
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE,
    year_totals: Mapping[tuple[str | None, str], YearTotals] | None = None,
) -> _MemberOutcome:
    """Converts an already-filtered member table (`_servable_rows`) in one batched call that
    also records each observation group's conversion (`_convert_by_series`), summarises it, then builds
    its `Frame`. `year_totals` has the sums a partial year's reported share is read
    from (`_share_totals`), recorded as they are.

    Duplicate identity facets collapse before conversion because collapse
    reads `unit` as a string. A missing plan skips arithmetic. Coverage and
    the ceiling check use the converted rows. The grammar receives `unit`
    unchanged, whether it is a native string or converted struct. The servable rows of a
    selection a method continues, and of a role-shaped current-price member, are checked
    against the ceiling before conversion (`_check_servable_ceiling`). A frame whose periods
    have more than one grain raises `MixedGrainError` (`frame_build.period_grains`).
    """
    _check_servable_ceiling(
        request, table, selections=selections, conversion_plan=conversion_plan, ceiling=ceiling
    )
    table, conversion_record, series_conversions = _convert_by_series(
        conversion_plan, table, request=request, currencies=currencies
    )
    conversion_recipe_id = (
        conversion_plan.recipe.recipe_id
        if conversion_plan is not None and conversion_plan.recipe is not None
        else None
    )

    applied_window = compute_applied_window(request.window, columnar.served_year_bounds(table))
    coverage = columnar.coverage(
        table, declared_roles=request.declared_roles, applied_window=applied_window
    )
    check_ceiling(coverage, ceiling=ceiling)  # over_ceiling raises before Frame.build
    served_entities_by_role = columnar.served_entities_by_role(table, roles=request.declared_roles)

    frame = build_frame_from_table(
        table, role_keys=request.declared_roles, stat_var=request.stat_var
    )
    grains = period_grains(frame)
    if len(grains) > 1:
        raise MixedGrainError(grains, stat_vars=[request.stat_var])
    return _MemberOutcome(
        frame=frame,
        served_entities_by_role=served_entities_by_role,
        selections=selections,
        coverage=coverage,
        applied_window=applied_window,
        conversion_record=conversion_record,
        conversion_recipe_id=conversion_recipe_id,
        default_scope=default_scope,
        series_conversions=series_conversions,
        year_totals=dict(year_totals or {}),
        latest_served={request.stat_var: _served_series(table, request.declared_roles)}
        if request.window.kind == "latest"
        else {},
        served_period=columnar.newest_period(table) if request.window.kind == "latest" else None,
    )


@dataclass(frozen=True)
class _MemberFetchPlan:
    """Has one member's selections, dispatch IDs, admission, and conversion plan.

    Group plans include the group's shared selections and each member's admission.
    `continuing_ids` has the dispatch IDs of the method continuing the selected observation group
    (`continuing_facet_ids`). `unserved` marks a group member the election leaves out
    (`group_facets.GroupElection.unserved`): it dispatches no rows and plans no conversion.
    """

    selections: dict[str, FacetSelection]
    dispatch_ids: tuple[str, ...]
    admission: RowAdmission
    conversion_plan: MemberConversionPlan | None
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    continuing_ids: tuple[str, ...] = ()
    unserved: bool = False


def request_batch_key(request: MaterialisationRequest) -> tuple[object, ...]:
    """Keys a shared fetch by origin, declared roles, entity scope, and latest-window status.

    UN System Data Commons variables are read from the UN deployment and the
    rest from our SDMX service, so the two never share a fetch. A request
    includes one `TIME_PERIOD` filter, so latest and other windows cannot
    share. Admission estimates use the same key and `dispatch_lanes`. The roles
    and scope are `facets.request_scope_key`, which also groups the facet probe.
    """
    return (
        is_un_dcid(bare_stat_var_ref(request.stat_var)),
        *request_scope_key(request),
        request.window.kind == "latest",
    )


@dataclass(frozen=True)
class _ShapeChunk:
    """Groups members with matching roles, entity scope, and latest-window status.

    Each chunk has distinct bare statistical variables, so `index_by_stat_var` routes rows
    unambiguously. Member indices retain request order and respect the lane
    target. The shared filters apply to every member in the chunk.
    """

    member_indices: tuple[int, ...]
    bare_stat_vars: tuple[str, ...]
    role_bindings: Mapping[str, EntityFilter]
    index_by_stat_var: dict[str, int]


def _plan_collection_chunks(
    requests: Sequence[tuple[str, MaterialisationRequest]],
    *,
    places: Sequence[Sequence[str]],
    lanes: int = DEFAULT_PLANNING_LANES,
    idle: Collection[int] = frozenset(),
) -> list[_ShapeChunk]:
    """Groups requests by `request_batch_key`, then splits each group into chunks.

    Repeated bare statistical variables force a chunk boundary for unambiguous row routing.
    `lanes` defaults to 1. Dispatch callers pass their concurrency. Chunks
    retain input order so singleton fetch failures follow request order.
    `places` lists, for each request in order, the places its probe resolved
    when it is subject-only and binds no entity (`MemberProbe.places`), and is
    empty for the rest. Such requests share a chunk only when their places
    match, and the chunk includes those places as its entity filter
    (`facets.fetch_role_bindings`).

    `idle` has the positions of requests that dispatch no facet
    (`_MemberFetchPlan.dispatch_ids` is empty). They form separate chunks, one per
    group and split only at a repeated `StatVar`, which `_generate_chunk` answers with empty
    tables and no request, so no request names their statistical variables and the lane target spreads
    only the requests that fetch.
    """
    groups: dict[tuple[object, ...], list[int]] = {}
    for index, (_spec_id, request) in enumerate(requests):
        key = (index in idle, request_batch_key(request), tuple(places[index]))
        groups.setdefault(key, []).append(index)

    chunks: list[_ShapeChunk] = []
    for (idle_group, *_), indices in groups.items():
        first = requests[indices[0]][1]
        role_bindings = fetch_role_bindings(
            first.role_bindings, first.declared_roles, places=places[indices[0]]
        )
        bare_stat_vars = [bare_stat_var_ref(requests[i][1].stat_var) for i in indices]
        group_lanes = 1 if idle_group else lanes
        for position_group in stat_var_chunk_positions(bare_stat_vars, lanes=group_lanes):
            chunk_indices = [indices[position] for position in position_group]
            chunks.append(_build_shape_chunk(chunk_indices, requests, role_bindings=role_bindings))

    chunks.sort(key=lambda chunk: chunk.member_indices[0])
    return chunks


def stat_var_chunk_positions(bare_stat_vars: Sequence[str], *, lanes: int) -> list[tuple[int, ...]]:
    """Splits ordered positions into `min(lanes, len(bare_stat_vars))` runs of consecutive
    positions whose sizes differ by at most one, and cuts a run again at a repeated bare
    `StatVar`, so each group has one occurrence of each `StatVar`.

    Admission estimates use the same rule over a superset of the members a mint fetches
    (`datasets_api.admission.sync_estimate`). Since `dispatch_lanes` never falls as members
    are added, neither does the run count, so the estimate can only overshoot the requests
    sent. Runs of `ceil(n / lanes)` positions would not have this: under the lane floor of
    four, five positions make three runs and four make four.
    """
    count = len(bare_stat_vars)
    runs = min(max(1, lanes), count)
    groups: list[tuple[int, ...]] = []
    for run in range(runs):
        current: list[int] = []
        current_stat_vars: set[str] = set()
        for position in range(run * count // runs, (run + 1) * count // runs):
            if bare_stat_vars[position] in current_stat_vars:
                groups.append(tuple(current))
                current = []
                current_stat_vars = set()
            current.append(position)
            current_stat_vars.add(bare_stat_vars[position])
        groups.append(tuple(current))
    return groups


def _build_shape_chunk(
    indices: Sequence[int],
    requests: Sequence[tuple[str, MaterialisationRequest]],
    *,
    role_bindings: Mapping[str, EntityFilter],
) -> _ShapeChunk:
    member_indices = tuple(indices)
    bare_stat_vars = tuple(bare_stat_var_ref(requests[i][1].stat_var) for i in member_indices)
    index_by_stat_var = dict(zip(bare_stat_vars, member_indices, strict=True))
    return _ShapeChunk(
        member_indices=member_indices,
        bare_stat_vars=bare_stat_vars,
        role_bindings=role_bindings,
        index_by_stat_var=index_by_stat_var,
    )


@dataclass(frozen=True)
class _MemberFetchResult:
    """One routed member table, using the chunk header's schema.

    Non-latest tables have survivors, and `share` the rows read only to count a partial
    year's reported share (`_row_pass_mask`). Latest tables have raw rows for later
    reduction, with no `share`. Members with no rows still receive an empty, typed table.
    `read_year` reads a fetched `latest` member's rows at one year (`_ElectedRead.read`), and
    is None for every other member.
    """

    table: pa.Table
    read_year: _YearRead | None = None
    share: _ShareRows | None = None


def _generate_chunk(
    chunk: _ShapeChunk,
    requests: Sequence[tuple[str, MaterialisationRequest]],
    plans: Sequence[_MemberFetchPlan],
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int,
    raw_budget: _RawRowBudget,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    year: int | None = None,
    period: str | None = None,
    filled: set[str] | None = None,
) -> dict[int, _MemberFetchResult]:
    """Fetches a chunk's members in one SDMX request and routes rows by `StatVar`.

    Header roles are checked before batches are consumed. The shared
    `facetId` filter is the union of member dispatch IDs and only narrows
    the read. Each member's row mask enforces its selection and
    admission. An empty union skips the fetch. Every member keeps only rows
    under its dispatch IDs (`columnar.dispatched_rows`), so a member with
    none, whether its probe did not find any facet or none at the group's cadence,
    serves nothing. Under place admission a row naming no facet or no place
    still reaches the member's admission mask, which refuses it as malformed;
    a role-bearing member with no dispatch IDs is skipped outright, since its
    mask keeps every row.

    Batches are routed in runs (`_BatchRouter`), each run masked once for the masks its
    members share (`_batch_survivors`), and non-latest members keep the rows
    `columnar.survivor_mask` keeps. Exceeding the member's `_streaming_ceiling` raises
    `OverCeilingError`, with up to one SDMX batch of overshoot; a selection a method
    continues counts its rows once the continuation filters them, and a conversion that omits
    rows after omission (`_streaming_ceiling`). Latest chunks are
    homogeneous. A latest chunk given `year`, the year its read elected for every member
    (`_family_election`), asks SDMX for that year's periods alone, so one request per chunk
    reads every member at it. Without `year` SDMX returns one row per observation group at its newest
    period. The caller's `_servable_rows` then reduces the rows and checks their coverage.

    `raw_budget` is shared by every group chunk. Each stream
    uses `raw_budget.total` as `max_rows`, while each batch draws from the
    shared total when `_BatchRouter` routes it. A batch can overshoot that
    total before the check raises `OverCeilingError`. An SDMX cap error raises the same error. A `latest`
    member read again at the year it elected (`_MemberFetchResult.read_year`) is one more
    request naming that member alone, and its rows draw on the same total.

    SDMX rejects a chunk whose statistical variables disagree on observation properties. A
    `StatVar` with no graph node has none, so one absent member breaks the whole
    chunk. On that rejection `_absent_stat_vars` probes the chunk in `graph`:
    absent statistical variables raise `MembersNotHeldError`. A chunk with every member present, or a probe
    that fails, re-raises the SDMX error.

    `deadline` is an absolute monotonic time passed to SDMX. Its transport
    timeout or this deadline can expire first.
    """
    member_requests = {i: requests[i][1] for i in chunk.member_indices}
    chunk_facet_ids = tuple(
        sorted({fid for i in chunk.member_indices for fid in plans[i].dispatch_ids})
    )
    if not chunk_facet_ids:
        for i in chunk.member_indices:
            _log_no_joint_facet_match(member_requests[i].stat_var, plans[i].selections)
        return {
            i: _MemberFetchResult(
                table=pa.Table.from_batches(
                    [], schema=observation_schema(member_requests[i].declared_roles)
                )
            )
            for i in chunk.member_indices
        }

    latest_indices = {i for i in chunk.member_indices if member_requests[i].window.kind == "latest"}
    # `_plan_collection_chunks` never mixes a `"latest"` member with a
    # non-`"latest"` one in the same chunk, so `latest_indices` here is
    # always either every member in `chunk` or none of them.
    time_period = (
        ([period] if period is not None else None)
        or _time_period_for_window(member_requests[chunk.member_indices[0]].window, year=year)
        if latest_indices
        else None
    )
    parts: dict[int, list[pa.RecordBatch]] = {i: [] for i in chunk.member_indices}
    shares = {i: _ShareRows(cap=ceiling) for i in chunk.member_indices if i not in latest_indices}
    survivor_counts: dict[int, int] = dict.fromkeys(chunk.member_indices, 0)
    streaming_ceilings = {
        i: _streaming_ceiling(plans[i].conversion_plan, plans[i].selections, ceiling)
        for i in chunk.member_indices
    }
    # Every member in `chunk` shares one `declared_roles` (`_ShapeChunk`'s
    # docstring), so `_dispatch_entities_and_roles` needs only the
    # first member's copy of it to speak for the whole chunk. See that
    # function's docstring for `entities`/`roles`.
    chunk_declared_roles = member_requests[chunk.member_indices[0]].declared_roles
    entities, dispatch_roles = _dispatch_entities_and_roles(
        role_bindings=chunk.role_bindings,
        declared_roles=chunk_declared_roles,
        bare_stat_vars=chunk.bare_stat_vars,
        coverage=coverage,
    )

    def draw(batch: pa.RecordBatch) -> None:
        """Counts `batch` against the shared raw-row budget."""
        used = raw_budget.consume(batch.num_rows)
        if used > raw_budget.total:
            message, detail = _raw_guard_message(
                chunk,
                member_requests,
                observed=used,
                cap_kind="rows",
                raw_budget=raw_budget,
                ceiling=ceiling,
            )
            raise OverCeilingError(
                message, detail=detail, ceiling_kind="rows", count=used, cap=raw_budget.total
            )

    def over_cap(exc: SdmxCapExceededError) -> OverCeilingError:
        message, detail = _raw_guard_message(
            chunk,
            member_requests,
            observed=exc.observed,
            cap_kind=exc.cap_kind,
            raw_budget=raw_budget,
            ceiling=ceiling,
        )
        return OverCeilingError(
            message,
            detail=detail,
            ceiling_kind="bytes" if exc.cap_kind == "bytes" else "rows",
            count=exc.observed,
            cap=exc.cap,
        )

    stream = partial(
        stream_observation_batches,
        sdmx=sdmx,
        graph=graph,
        entities=entities,
        roles=dispatch_roles,
        max_rows=raw_budget.total,
        deadline=deadline,
        stated_units=_stated_units(member_requests.values()),
        filled=filled,
    )

    def read_year(index: int, schema: pa.Schema, year: int, grains: Grains) -> pa.Table:
        """Member `index`'s rows in `year` at `grains`, under its dispatch ids."""
        plan = plans[index]
        try:
            with stream(
                variables=[bare_stat_var_ref(member_requests[index].stat_var)],
                facet_ids=plan.dispatch_ids,
                time_period=_time_period_for_window(
                    member_requests[index].window, year=year, grains=grains
                ),
            ) as (_roles, sdmx_batches):
                batches: list[pa.RecordBatch] = []
                for batch in sdmx_batches:
                    draw(batch)
                    batches.append(
                        columnar.dispatched_rows(
                            batch, facet_ids=plan.dispatch_ids, admission=plan.admission
                        )
                    )
        except SdmxCapExceededError as exc:
            raise over_cap(exc) from exc
        return pa.Table.from_batches(batches, schema=schema)

    try:
        with stream(
            variables=list(chunk.bare_stat_vars),
            facet_ids=chunk_facet_ids,
            time_period=time_period,
        ) as (roles, sdmx_batches):
            for i in chunk.member_indices:
                _check_role_divergence(roles, member_requests[i])
            schema = observation_schema(roles)

            def admit(index: int, rows: _PassedRows) -> None:
                """Adds one member's survivors and share rows, and checks its streaming
                ceiling against its survivors."""
                parts[index].extend(rows.served)
                if index in latest_indices:
                    # Raw, pre-reduction rows for a `"latest"` member:
                    # bounded by the shared `raw_budget` draw alone.
                    # The caller's `_servable_rows` reduces this buffer
                    # to its single latest period and checks the
                    # resulting coverage against `ceiling` afterwards.
                    return
                for batch in rows.share:
                    shares[index].add(batch)
                survivor_counts[index] += sum(part.num_rows for part in rows.served)
                member_ceiling = streaming_ceilings[index]
                if member_ceiling is not None and survivor_counts[index] > member_ceiling:
                    message, detail = _mid_stream_ceiling_message(
                        member_requests[index].stat_var,
                        chunk_size=len(chunk.member_indices),
                        ceiling=ceiling,
                    )
                    raise OverCeilingError(
                        message,
                        detail=detail,
                        ceiling_kind="rows",
                        count=survivor_counts[index],
                        cap=ceiling,
                    )

            router = _BatchRouter(
                partial(
                    _batch_survivors,
                    index_by_bare_stat_var=chunk.index_by_stat_var,
                    plans=plans,
                    requests=member_requests,
                    latest=latest_indices,
                    schema=schema,
                ),
                admit,
                ceilings=[
                    (index, member_ceiling)
                    for index, member_ceiling in streaming_ceilings.items()
                    if member_ceiling is not None and index not in latest_indices
                ],
                survivor_counts=survivor_counts,
            )
            router.route(sdmx_batches, draw=draw)
            record_elapsed("chunk_route", router.seconds)
            result = {
                i: _MemberFetchResult(
                    table=pa.Table.from_batches(parts[i], schema=schema),
                    read_year=partial(read_year, i, schema) if i in latest_indices else None,
                    share=shares.get(i),
                )
                for i in chunk.member_indices
            }
    except SdmxCapExceededError as exc:
        raise over_cap(exc) from exc
    except SdmxIncompatibleVariablesError as exc:
        try:
            absent = _absent_stat_vars(chunk.bare_stat_vars, graph=graph, deadline=deadline)
        except GraphReadError:
            # The SDMX rejection is deterministic. A retryable probe failure must not replace it.
            logger.warning(
                "could not probe the StatVars of a chunk SDMX rejected as incompatible: %s",
                list(chunk.bare_stat_vars),
                exc_info=True,
            )
            absent = []
        if absent:
            raise MembersNotHeldError(stat_vars=absent) from exc
        raise

    return result


# Rows routed together (`_BatchRouter`). The SDMX parser yields one batch per 64 KiB read
# block, about 240 rows, and routing pays a fixed cost per batch for each member's masks.
_ROUTE_BATCH_ROWS = 1 << 14


@dataclass(frozen=True)
class _PassedRows:
    """One member's rows of a batch its row pass keeps (`_row_pass_mask`): `served`, its
    survivors, and `share`, the rows read only to count a partial year's reported share. A
    `latest` member's rows are raw, all in `served`."""

    served: list[pa.RecordBatch]
    share: list[pa.RecordBatch] = field(default_factory=list)


class _BatchRouter[T]:
    """Routes a chunk's SDMX batches in runs of up to `_ROUTE_BATCH_ROWS` rows, with the result
    routing each batch on arrival gives: the same survivors, draws, ceiling trip and refusal.

    `survivors` gives each member's survivors of a batch (`_batch_survivors`), and `admit` adds
    one member's survivors and raises on its streaming ceiling. A run is routed as one batch
    only while its rows cannot include a member in `ceilings` past its ceiling, since a member
    survives at most a run's rows; a batch that could is routed alone, so a ceiling trips at
    the batch and count it trips at batch by batch. Each batch is drawn when its run is routed,
    so the shared budget has up to a run of rows a draw has not counted yet. A joined run's
    survivors are computed before any of its batches is drawn or admitted, so when the run
    refuses (`SdmxResponseError`), its batches are drawn and routed again one at a time and the
    refusal raised, with its counts, is the first refusing batch's, and no later batch of the
    run draws. A run with no row is routed batch by batch. A read error routes the pending
    run first, as batch-by-batch routing met that run first."""

    def __init__(
        self,
        survivors: Callable[[pa.RecordBatch], Iterable[tuple[int, T]]],
        admit: Callable[[int, T], None],
        *,
        ceilings: Sequence[tuple[int, int]],
        survivor_counts: Mapping[int, int],
    ) -> None:
        self._survivors = survivors
        self._admit = admit
        self._ceilings = ceilings
        self._survivor_counts = survivor_counts
        self._pending: list[pa.RecordBatch] = []
        self._pending_rows = 0
        self.seconds = 0.0

    def route(
        self, batches: Iterable[pa.RecordBatch], *, draw: Callable[[pa.RecordBatch], None]
    ) -> None:
        """Routes every batch of `batches`, each drawn by `draw` immediately before it is routed."""
        batch_iter = iter(batches)
        while True:
            try:
                batch = next(batch_iter, None)
            except Exception:
                self._flush(draw)
                raise
            if batch is None:
                self._flush(draw)
                return
            self._add(batch, draw)

    def _may_trip(self, rows: int) -> bool:
        return any(
            self._survivor_counts[index] + rows > ceiling for index, ceiling in self._ceilings
        )

    def _add(self, batch: pa.RecordBatch, draw: Callable[[pa.RecordBatch], None]) -> None:
        rows = self._pending_rows + batch.num_rows
        if self._pending and (rows > _ROUTE_BATCH_ROWS or self._may_trip(rows)):
            self._flush(draw)
        self._pending.append(batch)
        self._pending_rows += batch.num_rows
        if self._may_trip(self._pending_rows):
            self._flush(draw)

    def _flush(self, draw: Callable[[pa.RecordBatch], None]) -> None:
        batches, rows = self._pending, self._pending_rows
        self._pending, self._pending_rows = [], 0
        started = time.perf_counter()
        try:
            if len(batches) > 1 and rows:
                (joined,) = pa.Table.from_batches(batches).combine_chunks().to_batches()
                try:
                    survivors = list(self._survivors(joined))
                except SdmxResponseError:
                    pass
                else:
                    for batch in batches:
                        draw(batch)
                    self._admit_all(survivors)
                    return
            for batch in batches:
                draw(batch)
                self._admit_all(self._survivors(batch))
        finally:
            self.seconds += time.perf_counter() - started

    def _admit_all(self, survivors: Iterable[tuple[int, T]]) -> None:
        for index, rows in survivors:
            self._admit(index, rows)


def _batch_survivors(
    batch: pa.RecordBatch,
    *,
    index_by_bare_stat_var: Mapping[str, int],
    plans: Sequence[_MemberFetchPlan],
    requests: Mapping[int, MaterialisationRequest],
    latest: Collection[int],
    schema: pa.Schema,
) -> Iterator[tuple[int, _PassedRows]]:
    """Each served member's rows of one SDMX `batch`, in `split_by_variable`'s member order:
    the rows `_member_survivors` keeps. A role-bearing member dispatching no facet serves
    nothing and is skipped: its admission mask keeps every row, so a row naming no facet would
    otherwise pass on the group's shared `selections` alone.

    The masks read each row alone, so the observed-value mask, and the selection and window
    masks of each distinct selection and window, run once over the batch, and each member
    filters the batch once for its rows and once for its survivors. The admission mask, which
    refuses malformed rows, runs on the member's dispatched rows as `_member_survivors` runs it.
    When any mask refuses, the members are masked one at a time instead, so the refusal, and
    any ceiling the caller checks between members first, is the one a member-by-member pass
    meets."""
    served = [
        index
        for index in set(index_by_bare_stat_var.values())
        if plans[index].dispatch_ids or not isinstance(plans[index].admission, CoverageAdmission)
    ]
    try:
        survivors = _survivors_by_member(
            batch,
            members=served,
            index_by_bare_stat_var=index_by_bare_stat_var,
            plans=plans,
            requests=requests,
            latest=latest,
            schema=schema,
        )
    except SdmxResponseError:
        routed = columnar.split_by_variable(batch, index_by_bare_stat_var=index_by_bare_stat_var)
        for index in served:
            yield (
                index,
                _member_survivors(
                    routed[index],
                    plan=plans[index],
                    request=requests[index],
                    latest=index in latest,
                    schema=schema,
                ),
            )
        return
    yield from survivors.items()


def _survivors_by_member(
    batch: pa.RecordBatch,
    *,
    members: Sequence[int],
    index_by_bare_stat_var: Mapping[str, int],
    plans: Sequence[_MemberFetchPlan],
    requests: Mapping[int, MaterialisationRequest],
    latest: Collection[int],
    schema: pa.Schema,
) -> dict[int, _PassedRows]:
    """`_batch_survivors` with the batch-wide masks, `members` in order."""
    table = pa.Table.from_batches([batch], schema=schema)
    targets = columnar.member_indices(batch, index_by_bare_stat_var=index_by_bare_stat_var)
    observed: pa.BooleanArray | None = None
    shared: list[tuple[tuple[object, ...], tuple[pa.BooleanArray, pa.BooleanArray | None]]] = []
    survivors: dict[int, _PassedRows] = {}
    for index in members:
        plan, request = plans[index], requests[index]
        mine = array_kernel(
            "fill_null", array_kernel("equal", targets, pa.scalar(index, pa.int64())), False
        )
        dispatched = columnar.dispatched_mask(
            batch, facet_ids=plan.dispatch_ids, admission=plan.admission
        )
        selected = pc.and_(mine, dispatched)
        rows = batch.filter(selected)
        if index in latest:
            survivors[index] = _PassedRows([rows])
            continue
        key = (plan.selections, request.window)
        masks = next((found for shared_key, found in shared if shared_key == key), None)
        if masks is None:
            if observed is None:
                observed = columnar.observed_mask(table)
            masks = _row_pass_mask(
                table, selections=plan.selections, window=request.window, observed=observed
            )
            shared.append((key, masks))
        served, share_only = masks
        admitted = columnar.admission_mask(
            pa.Table.from_batches([rows], schema=schema), admission=plan.admission
        )
        survivors[index] = _PassedRows(
            [rows.filter(pc.and_(served.filter(selected), admitted))],
            [rows.filter(pc.and_(share_only.filter(selected), admitted))]
            if share_only is not None
            else [],
        )
    return survivors


def _member_survivors(
    rows: pa.RecordBatch,
    *,
    plan: _MemberFetchPlan,
    request: MaterialisationRequest,
    latest: bool,
    schema: pa.Schema,
) -> _PassedRows:
    """The rows of `rows` a member with `plan` and `request` keeps (`_batch_survivors`)."""
    rows = columnar.dispatched_rows(rows, facet_ids=plan.dispatch_ids, admission=plan.admission)
    if latest:
        return _PassedRows([rows])
    table = pa.Table.from_batches([rows], schema=schema)
    served, share_only = _row_pass_mask(table, selections=plan.selections, window=request.window)
    admitted = columnar.admission_mask(table, admission=plan.admission)
    return _PassedRows(
        table.filter(pc.and_(served, admitted)).to_batches(),
        table.filter(pc.and_(share_only, admitted)).to_batches() if share_only is not None else [],
    )


def _absent_stat_vars(
    bare_stat_vars: Sequence[str], *, graph: GraphReader, deadline: float | None
) -> list[str]:
    """Returns the statistical variables with no graph node.

    Probes `typeOf`, which every `StatVar` present in the graph includes. A `StatVar` in the graph may lack
    `observationProperties`. The budget is unbounded because an unprobed dcid
    reads as absent.
    """
    arcs = graph.node_arcs_many(
        bare_stat_vars, properties=("typeOf",), individual_probe_budget=None, deadline=deadline
    )
    return [stat_var for stat_var in bare_stat_vars if arcs[stat_var] is None]


def _mid_stream_ceiling_message(stat_var: str, *, chunk_size: int, ceiling: int) -> tuple[str, str]:
    """Formats a member's survivor-count refusal inside a shared chunk.

    Singleton chunks match the single-member message. Larger chunks name
    their other member count. Latest-window rows are checked after reduction.
    """
    message = (
        f"stat_var {stat_var!r} was aborted mid-stream after observing more "
        f"than {ceiling} rows, past the sync materialisation ceiling"
    )
    detail = (
        f"the SDMX upstream read for stat_var {stat_var!r} was aborted "
        f"mid-stream after observing more than {ceiling} rows. "
        f"The exact coverage was not measured"
    )
    if chunk_size > 1:
        clause = (
            f" (fetched together with {chunk_size - 1} other member(s) "
            "sharing this member's own entity scope, in one combined SDMX request)"
        )
        message += clause
        detail += clause
    return message, detail


def _raw_guard_message(
    chunk: _ShapeChunk,
    member_requests: Mapping[int, MaterialisationRequest],
    *,
    observed: int,
    # Availability caps also use `"values"`. This /data path receives only
    # `"rows"` or `"bytes"`. Keep the full union to pass `exc.cap_kind` through.
    cap_kind: Literal["rows", "bytes", "values"],
    raw_budget: _RawRowBudget,
    ceiling: int,
) -> tuple[str, str]:
    """Formats a shared raw-fetch refusal for group chunks.

    `observed` and `cap_kind` describe either the stream cap or the shared
    row-budget breach. Filtering has not run, so surviving coverage remains
    unknown. Multi-member errors name every member's `StatVar` because rows
    have not yet been attributed to members.
    """
    observed_unit = "bytes" if cap_kind == "bytes" else "rows"
    raw_guard = raw_budget.total
    if len(chunk.member_indices) == 1:
        stat_var = member_requests[chunk.member_indices[0]].stat_var
        return (
            f"the raw SDMX upstream response for stat_var {stat_var!r} was "
            f"too large to filter synchronously (observed {observed} "
            f"{observed_unit}, past this call's shared raw fetch guard "
            f"of {raw_guard} rows)",
            (
                f"the SDMX upstream read for stat_var {stat_var!r} was "
                f"aborted after {observed} {observed_unit}, past this "
                f"call's shared raw fetch guard of {raw_guard} rows. "
                f"This guard bounds memory and transport, across every member of "
                f"this call, on the unfiltered "
                f"upstream response only. Whether this request's actual "
                f"(post-window/facet-filter) coverage would have exceeded "
                f"the sync materialisation ceiling of {ceiling} rows was "
                f"not measured"
            ),
        )
    stat_vars = tuple(member_requests[i].stat_var for i in chunk.member_indices)
    return (
        f"the raw SDMX upstream response for {len(stat_vars)} stat_vars {stat_vars!r} "
        f"fetched together in one combined SDMX request was too large to filter "
        f"synchronously (observed {observed} {observed_unit}, past this "
        f"call's shared raw fetch guard of {raw_guard} rows)",
        (
            f"the SDMX upstream read for stat_vars {stat_vars!r}, fetched together "
            f"in one combined SDMX request sharing an identical entity scope, was "
            f"aborted after {observed} {observed_unit}, past this call's shared "
            f"raw fetch guard of {raw_guard} rows. This guard bounds "
            f"memory and transport, across every member of this call, "
            f"on the unfiltered upstream response only. Whether any one of "
            f"these stat_vars' actual (post-window/facet-filter) coverage would have "
            f"exceeded the sync materialisation ceiling of {ceiling} rows was not "
            f"measured"
        ),
    )


_FRAME_CHUNK_TARGET_ROWS = 100_000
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
(`dc_sdmx.client._DEFAULT_URL_BUDGET_BYTES`) splits any chunk whose StatVar list overruns
it, so the target sets no URL length; sixteen CRS StatVars take about 2.3 KB of its 7.8 KB."""

_DISPATCH_LANE_FLOOR = 4
"""A group splits into at least this many requests, or `member_concurrency` when that is
fewer, so a small group still spreads over the fetch workers. The floor stays apart from the
worker count: the mixer answers a request of two members and one of eight in about the same
0.09 s, and 16 workers send every chunk of a group under 256 fetching members in one wave
whatever the floor, so a floor that rose with the workers would only add requests, and with
them the sync estimate (`datasets_api.admission.sync_estimate`) that decides whether a mint
runs inline."""

_DISPATCH_LOOK_AHEAD_POOLS = 2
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
        _admitted(probe, request) for probe, request in zip(probed_members, requests, strict=True)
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
    plans: list[_MemberFetchPlan]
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
    `finish._build_warnings` to report.
    """
    graph = _planning_graph(requests, graph=graph)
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
        else _plan_conversion(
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
        _MemberFetchPlan(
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
    probes: Sequence[MemberProbe], plans: Sequence[_MemberFetchPlan]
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
    each member no dispatch id and no conversion, so `_generate_chunk` fetches nothing and
    every member contributes its empty table."""
    return _GroupPlan(
        selections={},
        plans=[
            _MemberFetchPlan(
                selections={}, dispatch_ids=(), admission=probe.admission, conversion_plan=None
            )
            for probe in probes
        ],
    )


@dataclass(frozen=True)
class _DcidOrderedGroup:
    """Dcid-sorted requests and plans, with chunks planned over that order."""

    dcid_requests: list[tuple[str, MaterialisationRequest]]
    dcid_plans: list[_MemberFetchPlan]
    chunks: list[_ShapeChunk]


def _order_group_by_dcid(
    requests: Sequence[MaterialisationRequest],
    plans: Sequence[_MemberFetchPlan],
    *,
    member_concurrency: int,
    places: Sequence[Sequence[str]],
) -> _DcidOrderedGroup:
    """Orders fetches by dcid for row coalescing. Planning errors retain request order.

    Chunks group matching roles, entity scope, and latest-window status, with
    bounded width and one request per chunk. Scope or window differences
    produce singleton chunks. Group roles must agree, while entity bindings
    may vary by member. Members that dispatch no facet are chunked apart and fetch nothing
    (`_plan_collection_chunks`), and the lanes (`dispatch_lanes`) count only the members
    that fetch, as admission's estimate does (`datasets_api.admission.sync_estimate`).
    """
    dcid_order = sorted(range(len(requests)), key=lambda i: bare_stat_var_ref(requests[i].stat_var))
    dcid_requests = [
        (str(original_index), requests[original_index]) for original_index in dcid_order
    ]
    dcid_plans = [plans[original_index] for original_index in dcid_order]
    idle = frozenset(position for position, plan in enumerate(dcid_plans) if not plan.dispatch_ids)
    chunks = _plan_collection_chunks(
        dcid_requests,
        places=[places[original_index] for original_index in dcid_order],
        lanes=dispatch_lanes(member_concurrency, len(requests) - len(idle)),
        idle=idle,
    )
    return _DcidOrderedGroup(dcid_requests=dcid_requests, dcid_plans=dcid_plans, chunks=chunks)


@dataclass(frozen=True)
class _ConvertedMember:
    """One group member's converted rows and records, the `omitted` rows its `latest` read
    counted without (`_omitted_rows`), and its year sums (`_share_totals`), from its chunk's
    pool worker. A `latest` member read with no family year has its servable rows
    unconverted (`deferred`) with the `currencies` their conversion reads, since the period
    it serves is settled only once every chunk lands (`_GroupRowStreamer._settled`)."""

    table: pa.Table
    conversion_record: ConversionRecord | None
    recipe_id: str | None
    series_conversions: dict[SeriesKey, SeriesConversion]
    omitted: tuple[tuple[str, str], ...] = ()
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    deferred: bool = False
    currencies: EntityCurrencies | None = None


class _GroupRowStreamer:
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
        dcid_plans: Sequence[_MemberFetchPlan],
        chunks: Sequence[_ShapeChunk],
        sdmx: SdmxClient,
        graph: GraphReader,
        ceiling: int,
        raw_budget: _RawRowBudget,
        coverage_index: CoverageIndex | None,
        deadline: float | None,
        shared_roles: tuple[str, ...],
        member_concurrency: int,
        progress: RowProgress | None,
        continuing: Sequence[ContinuedSeries],
        reporting_organisation: bool,
        family_year: int | None = None,
    ) -> None:
        self._dcid_requests = dcid_requests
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
        # `_GroupOutcome.latest_served`.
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

    def _generate_one_chunk(self, chunk: _ShapeChunk) -> dict[int, _ConvertedMember]:
        """Runs fully inside one pool worker: `_generate_chunk` is this
        chunk's shared fetch (one `stream_observation_batches` call
        naming every member in `chunk` at once), then each member's
        servable rows (`_servable_rows`) and per-observation group unit
        conversion (`_convert_by_series`), without a per-member
        `check_ceiling` call (`stream_rows` runs one pooled ceiling check
        after every row chunk has closed). Keys its returned dict, and
        reads `chunk.member_indices` in the
        dcid-sorted position space, rather than the order in `requests`.

        Adds its worker time to the call's timings: `chunk_fetch` for the fetch, which includes
        `chunk_route` (routing and masking each SDMX batch), and `chunk_convert` for the
        per-observation group conversion. Workers run in parallel, so these sum past wall time.
        """
        with phase("chunk_fetch"):
            fetch_results = _generate_chunk(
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
            reads = _ReadLog(fetch_result.read_year) if fetch_result.read_year is not None else None
            table, currencies, _year, omitted = _servable_rows(
                fetch_result.table,
                window=request.window,
                selections=plan.selections,
                admission=plan.admission,
                conversion_plan=plan.conversion_plan,
                ceiling_check=partial(
                    _check_servable_ceiling,
                    request,
                    selections=plan.selections,
                    conversion_plan=plan.conversion_plan,
                    ceiling=self._ceiling,
                ),
                elected=(
                    _ElectedRead(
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
            if family_year is not None and latest:
                table = columnar.family_rows(table, year=family_year)
            if self._served_period is not None and latest:
                table = table.filter(
                    pc.equal(table["TIME_PERIOD"], pa.scalar(self._served_period, pa.string()))
                )
            _check_servable_ceiling(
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
                    table, conversion_record, series_conversions = _convert_by_series(
                        plan.conversion_plan, table, request=request, currencies=currencies
                    )
            recipe_id = (
                plan.conversion_plan.recipe.recipe_id
                if plan.conversion_plan is not None and plan.conversion_plan.recipe is not None
                else None
            )
            year_totals = _share_totals(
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
            table, record, series_conversions = _convert_by_series(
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
        provenance, since `_generate_group`'s callers dispatch every member
        from the one selection the group shares, so
        `datasets_api.groupby.refuse_provenance_disagreement` never sees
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
        self.observation_counts[request.stat_var] = table.num_rows
        self.conversion_records[request.stat_var] = member.conversion_record
        self.conversion_recipe_ids[request.stat_var] = member.recipe_id
        self.series_conversions.update(member.series_conversions)
        for pair, totals in member.year_totals.items():
            self.year_totals.setdefault(pair, YearTotals()).add(totals)
        plan = self._dcid_plans[index]
        read = _read_series(plan.dispatch_ids, plan.continuing_ids, member.omitted)
        self.read_series[request.stat_var] = read
        if request.window.kind == "latest":
            self.latest_served[request.stat_var] = _served_series(table, request.declared_roles)
            applied_window = compute_applied_window(
                request.window, columnar.served_year_bounds(table)
            )
            self.latest_windows.append(applied_window)
            self.latest_years.update(
                _latest_years(
                    request,
                    elected=self._elected_year,
                    applied_window=applied_window,
                    read=read,
                    served_period=columnar.newest_period(table),
                )
            )
        return table

    def _members_in_order(
        self, chunks: Sequence[_ShapeChunk] | None = None
    ) -> Iterator[tuple[int, _ConvertedMember]]:
        """Dispatches `chunks`, every chunk of the group by default, on the pool
        `stream_rows` describes and yields each of their members' converted rows with its
        dcid position, in dcid order."""
        chunks = self._chunks if chunks is None else chunks
        positions = sorted(index for chunk in chunks for index in chunk.member_indices)
        pending_members: dict[int, _ConvertedMember] = {}
        cursor = 0
        max_workers = max(1, min(self._member_concurrency, len(chunks)))
        look_ahead = _DISPATCH_LOOK_AHEAD_POOLS * max_workers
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
        chunks: Sequence[_ShapeChunk],
        add: Callable[[int, _ConvertedMember], Frame | None],
    ) -> Iterator[Frame]:
        """Reads `chunks` again keeping each member's rows at `period` alone, the one period
        the group serves, and adds each member, yielding every row chunk that closes. The
        read names that exact period, a year, month or day as discovery found it, under a
        separate raw-row budget. A member's
        rows at `period` convert as the family-year path converts them."""
        self._served_period = period
        self._family_year = None
        self._raw_budget = _RawRowBudget(self._ceiling)
        for index, member in self._members_in_order(chunks):
            if (closed := add(index, member)) is not None:
                yield closed

    def stream_rows(self) -> Iterator[Frame]:
        """Dispatches `self._chunks` (already `dcid:`-sorted) on a pool kept
        full: at most `member_concurrency` chunks' fetches in flight,
        and a new chunk submitted, in chunk order, whenever any in-flight
        chunk completes. A slow chunk therefore has one worker. Dispatch
        stays within `_DISPATCH_LOOK_AHEAD_POOLS * member_concurrency`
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
        would put it over `_FRAME_CHUNK_TARGET_ROWS`), and its table is
        dropped from `pending_members` in the same step.
        `_plan_collection_chunks` splits each entity-scope/`"latest"`-ness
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
        `_DISPATCH_LOOK_AHEAD_POOLS * member_concurrency - 1` completed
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
            it over `_FRAME_CHUNK_TARGET_ROWS`."""
            nonlocal accumulator, accumulator_rows
            request = self._dcid_requests[index][1]
            table = self._record_member(index, member)
            if self._dcid_plans[index].unserved:
                # Its table has no row, and with no conversion planned its `unit`
                # column stays a string where converted members' have the struct.
                return None
            closed = None
            if accumulator and accumulator_rows + table.num_rows > _FRAME_CHUNK_TARGET_ROWS:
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
            self._raw_budget = _RawRowBudget(self._ceiling)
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
    streamer: _GroupRowStreamer,
    requests: Sequence[MaterialisationRequest],
    *,
    selections: dict[str, FacetSelection],
    ceiling: int,
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE,
    off_cadence_members: tuple[str, ...] = (),
    out_of_window_members: tuple[str, ...] = (),
    unserved_members: tuple[str, ...] = (),
    probe_empty: bool = False,
) -> _GroupOutcome:
    """Drives `streamer`'s streaming fetch to completion, then assembles
    the group's `_GroupOutcome` from what it accumulated.

    `stream_frame_sha256` pulls one `Frame` at a time from
    `streamer.stream_rows()` (`dfo_frame_grammar
    .stream_canonical_frame_bytes`'s docstring: never more than one
    chunk's rows, or its serialised bytes, in memory at once), which is
    what drives the fetch/coalesce pass: every chunk's
    Parquet write, coverage fold, and observation group-statistics append
    (`streamer._close_row_chunk`) runs as a side effect of this one pull,
    before that chunk's `Frame` is handed to the hasher. This computes
    only the digest. `dfo_data_tools.materialise.run.finish._finish_group` mints the token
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
    one. `_generate_chunk`'s mid-stream abort, inside the fetch itself,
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

    return _GroupOutcome(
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
        stated_units=_stated_unit_entries(
            sorted(requests, key=lambda request: request.stat_var), streamer.filled
        ),
    )


def _generate_group(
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
    # `_GroupOutcome.coverage`'s field), a different type sharing the
    # more natural name. Every other function in this module keeps the
    # shorter `coverage: CoverageIndex | None = None` parameter name. This
    # is the only one with a same-scope collision to avoid.
    coverage_index: CoverageIndex | None = None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> _GroupOutcome:
    """Runs once for `len(requests) >= 2` and returns one `_GroupOutcome` for the group, with one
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
    (`_GroupOutcome.probe_empty`).
    `_order_group_by_dcid` reorders the members by bare `stat_var` and
    plans the shared SDMX chunks; and `_assemble_group_outcome` drives
    `_GroupRowStreamer`'s chunked fetch to completion and raises
    `OverCeilingError` on either a raw-fetch guard breach, a mid-stream
    per-chunk breach, or the final pooled-coverage breach. See each
    function's docstring for its phase's rationale.

    `precomputed_probe`/`coverage_index` are forwarded to
    `_probe_group_members`; `progress` is forwarded to
    `_GroupRowStreamer`, incremented once per closed row chunk by that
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
    provenance_refresh = _dispatch_refresh(
        group_plan.selections, precomputed_probe=precomputed_probe, graph=graph
    )
    ordered = _order_group_by_dcid(
        requests,
        group_plan.plans,
        member_concurrency=member_concurrency,
        places=[member.places for member in probed],
    )
    streamer = _GroupRowStreamer(
        dcid_requests=ordered.dcid_requests,
        dcid_plans=ordered.dcid_plans,
        family_year=_family_election(
            ordered.dcid_requests, ordered.dcid_plans, coverage=coverage_index
        ),
        chunks=ordered.chunks,
        sdmx=sdmx,
        graph=graph,
        ceiling=ceiling,
        raw_budget=_RawRowBudget(ceiling),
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
    dcid_plans: Sequence[_MemberFetchPlan],
    *,
    coverage: CoverageIndex | None,
) -> int | None:
    """The one year a `latest` group serves every `latest` member (`family_latest_year`),
    elected before any chunk is dispatched. None for a group with no `latest` member and for
    one the index elects no year for.

    Each member counts the observation group of the facets it dispatches. A member whose role-shaped
    conversion leaves out the rows of entities no single currency names counts without the
    observation group of those its election counts (`elected_entities`), read here in one currency read
    for every member, as `_servable_rows` leaves them out of the member's rows. A member the
    group's election leaves unserved counts nothing."""
    counted: dict[int, tuple[str, tuple[str, ...]]] = {}
    resolving_plan: MemberConversionPlan | None = None
    for index, ((_, request), plan) in enumerate(zip(dcid_requests, dcid_plans, strict=True)):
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
            elected_entities(request, role, coverage=coverage, facet_ids=plan.dispatch_ids),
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
    for index, ((_, request), plan) in enumerate(zip(dcid_requests, dcid_plans, strict=True)):
        if plan.unserved or request.window.kind != "latest":
            continue
        role, found = counted.get(index, ("", ()))
        members.append(
            (
                request,
                plan.dispatch_ids,
                tuple((role, entity) for entity in found if entity in unmapped),
            )
        )
    return family_latest_year(members, coverage=coverage)


def _merge_latest_windows(windows: Sequence[AppliedWindow | None]) -> AppliedWindow | None:
    """Group-level applied window for `window.kind == "latest"`, spanning the earliest
    through the latest year any member served.

    Each entry of `windows` is one member's applied window, computed by
    `_GroupRowStreamer._record_member` from the rows it serves, `None` when it serves none.
    A `latest` group serves one period for the whole read (`_GroupRowStreamer`), so every
    window names the same year and the merge states that year. A stored `latest` frame whose
    window spans several years refuses a sum across its statistical variables
    (`datasets_api.groupby.refuse_mixed_latest_sum`).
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


def _prepare_preview_member(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    limit: int,
    ceiling: int,
    rate_cache: RateTableCache | None = None,
    # Named `coverage_index`, not `coverage`, for the same reason
    # `_generate_group`'s parameter is: this function's tail binds
    # the local name `coverage` to a `dfo_data_tools.materialise.vocabulary.window.Coverage`
    # (`_PreviewOutcome.coverage`'s field), a different type sharing
    # the more natural name.
    coverage_index: CoverageIndex | None = None,
    deadline: float | None = None,
    mint_full_frame: bool = False,
    precomputed: Sequence[Facet] | None = None,
    series_roles: Sequence[str] = (),
    series_limit: int | None = None,
    allowed_series_keys: frozenset[tuple[str, ...]] | None = None,
    elect: _Election | None = None,
    span: SpanRead | None = None,
) -> _PreparedPreview:
    """Runs the exact facet-selection/dispatch machinery `_generate_member`
    runs for the same `MaterialisationRequest`: `_probe_member`,
    `_select_member_facets`, `joint_dispatch_facet_ids`,
    `stream_observation_batches` under the same raw-fetch guard, 20 times
    `ceiling`. A preview's facet selection therefore cannot diverge
    from what a real `materialise_spec` call would choose for the same
    identity. A raw read past the guard raises `SdmxCapExceededError`.

    Once `selections` is resolved, a request-form unit binding is
    planned right away (`_plan_conversion`, before any fetch), the same
    splice `_generate_member` runs. `rate_cache=None` with a request-form
    binding raises `MaterialisationUsageError` before any fetch, mirroring
    `_generate_member`'s rule. A ref or unbound unit binding plans
    nothing and passes through unconverted. The plan is applied
    (`member_conversion.apply_member_conversion`, which folds in
    `facet_collapse.collapse_duplicate_identity_facets_table` first) to the
    full survivor table before truncation, so `total_rows`/`coverage` and
    the delivered `frame` alike see converted values, and a preview shows
    only rows that clear all refusal checks. The member's
    `convert.ConversionRecord`, when conversion ran arithmetic, is
    recorded in `_PreviewOutcome.conversion_record`.

    `limit` only ever bounds what's delivered (`frame`), never what's read
    or counted (`total_rows`). Every survivor is kept, and `ceiling` sizes
    only the raw-fetch guard. A `"latest"` window fetches with
    `time_period="LATEST"` (`_time_period_for_window`, as `_generate_member`
    does), which narrows the read server-side to one row per matched observation group.
    `_servable_rows` then buffers every batch under the raw-fetch guard and
    filters afterwards, since the client-side reduction that picks the single
    latest period across the member is a global max over the whole member,
    not decidable per batch. It gets the same true-count-then-truncate
    treatment.

    A `"latest"` read elects its year as a mint of the request does
    (`elected_latest_year`) and reads it the same way (`_servable_rows`), one more request
    under the same guard when an observation group ends after that year. `elect`, when given, is the
    election in its place, for a caller reading one `StatVar` over several previews that
    elected over all of them. The prepared rows have the elected year's period beside the newest one
    (`_PreparedPreview.year`), and `_finish_preview_member` serves the first when a row
    has it. A read with `series_roles` and no `elect` elects no year.

    `mint_full_frame`, when true, also builds `_PreviewOutcome.full_frame`
    over every survivor row. That build is the same one a mint's
    `_finish_member_table` runs, so it is what a caller needs to mint a
    preview's `content_version`. A caller reporting no version (`False`,
    the default) skips it, since the frame is never read.

    Truncation, when `total_rows > limit`, keeps the `limit` most recent
    rows (`_most_recent_rows`).

    `coverage`, when given, is forwarded to `_probe_member` (real facet counts for a
    role-bearing request) -- the same instance a mint reads, so a preview's facet selection can
    never diverge from a real mint's on this account either. A role-bearing request reaching
    `probe_facets` with `coverage=None` raises `MaterialisationUsageError` before any fetch. A
    request that binds no entity previews the scope a mint fetches: the places
    `place_scope.read_default_presence` returns for a subject-only `StatVar`, and coverage's
    exhaustive filter for a role-bearing one. `precomputed` candidates skip the probe, admitting
    rows as the probe would (`facets.probe_from_candidates`). The preview does not send any explicit
    roles and keeps SDMX's header pre-scan.

    `series_roles` names roles the request leaves open whose every dcid is a
    separate observation group. `_servable_rows` processes each group's rows independently, so a
    `"latest"` window keeps each observation group's latest period, which a caller reading the
    `StatVar`'s observation group over several previews reduces to the `StatVar`'s one latest period
    (`window.latest_period`) once they all return, and conversion runs per observation group, so
    `_PreviewOutcome.series_conversion_records` has each observation group's record and
    `conversion_record` their sum (`convert.merged_record`). A gap in any
    observation group refuses the whole read, as it does without `series_roles`. Each
    observation group keeps its most recent `series_limit` rows, so a long observation group
    cannot crowd out a short or older one, and
    `_PreviewOutcome.series_total_rows` counts each observation group's survivors before
    that cut. `ceiling` still sizes the raw-fetch guard.

    `span`, where its `fetched` years are set, asks SDMX for those years alone and keeps
    the rows in them, while the facets are elected under the request's window (`SpanRead`).
    """
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    probe, _ = _national_currency_probe(
        request,
        (
            probe_from_candidates(
                precomputed,
                declared_roles=request.declared_roles,
                bound_entities=_flatten_bound_entities(request.role_bindings),
            )
            if precomputed is not None
            else _probe_member(
                request,
                graph=graph,
                availability=sdmx,
                coverage=coverage_index,
                deadline=deadline,
            )
        ),
        graph=graph,
        deadline=deadline,
    )
    probe = _admitted(probe, request)
    election = _select_member_facets(
        request,
        probe.candidates,
        graph=graph,
        breadth=probe.breadth_in(request.window),
        variable_breadth=probe.variable_breadth,
    )
    selections = election.selections
    conversion_plan = _plan_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )

    dispatch_ids = joint_dispatch_facet_ids(probe.candidates, election, member=0)
    read_year: _YearRead | None = None
    counted: Callable[[str], Sequence[str]] | None = None

    if dispatch_ids:
        raw_guard = _RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
        # The entity filter a mint's fetch sends (`_fetch_member_batches`).
        entities, _ = _dispatch_entities_and_roles(
            role_bindings=fetch_role_bindings(
                request.role_bindings, request.declared_roles, places=probe.places
            ),
            declared_roles=request.declared_roles,
            bare_stat_vars=(bare_stat_var,),
            coverage=coverage_index,
        )
        stream = partial(
            stream_observation_batches,
            sdmx=sdmx,
            graph=graph,
            variables=[bare_stat_var],
            entities=entities,
            facet_ids=dispatch_ids,
            max_rows=raw_guard,
            deadline=deadline,
            stated_units=_stated_units([request]),
        )
        fetched = span.fetched if span is not None else None
        periods = span.fetched_periods if span is not None else None
        with stream(
            time_period=periods if periods is not None else _time_period_for_window(request.window)
        ) as (roles, sdmx_batches):
            _check_role_divergence(roles, request)
            schema = observation_schema(roles)
            if request.window.kind == "latest":
                # The fetch above already includes `time_period="LATEST"`,
                # so `sdmx_batches` has one row per matched observation group. The
                # client-side reduction is still a global max over the
                # whole member. Buffer every batch of this (already
                # narrowed) response (still bounded by `raw_guard` above)
                # and apply the window/facet/value filters below, as a
                # separate pass over the assembled table. Other window
                # kinds fold that same filtering into the single-pass loop
                # that filters each batch as it streams.
                batches = list(sdmx_batches)
            else:
                batches = [
                    batch
                    for table in _surviving_tables(
                        sdmx_batches,
                        schema=schema,
                        # A UN read returns every period, whatever the read asks for.
                        window=fetched if fetched is not None else request.window,
                        selections=selections,
                        admission=probe.admission,
                    )
                    for batch in table.to_batches()
                ]

        def read_year(year: int, grains: Grains) -> pa.Table:
            with stream(
                time_period=_time_period_for_window(request.window, year=year, grains=grains)
            ) as (
                _roles,
                year_batches,
            ):
                return _admitted_series_rows(
                    pa.Table.from_batches(list(year_batches), schema=schema),
                    series_roles,
                    allowed_series_keys,
                )

        if elect is None and not series_roles:
            elect = partial(
                elected_latest_year, request, coverage=coverage_index, facet_ids=dispatch_ids
            )
            counted = partial(
                elected_entities, request, coverage=coverage_index, facet_ids=dispatch_ids
            )
    else:
        # Mirrors `_generate_member`'s no-dispatch-ids degrade: no
        # probed candidate jointly matches all three selected refs at once,
        # so the fetch is skipped and every survivor set below is trivially
        # empty.
        _log_no_joint_facet_match(request.stat_var, selections)
        schema = observation_schema(request.declared_roles)
        batches = []

    table = _admitted_series_rows(
        pa.Table.from_batches(batches, schema=schema), series_roles, allowed_series_keys
    )
    # Resolve role-shaped omissions before choosing latest, but defer all
    # arithmetic.  Search may select an exact global period after its reads
    # finish. Conversion must see only that period.
    currencies: EntityCurrencies | None = None
    series_currencies: dict[tuple[str, ...], EntityCurrencies | None] = {}
    year: int | None = None
    if series_roles and table.num_rows:
        none = table.slice(0, 0)

        @cache
        def series_rows_at(year: int, grains: Grains) -> dict[tuple[str, ...], pa.Table]:
            """Each observation group's rows in `year` at `grains`, from one read of the member however
            many observation groups end after it."""
            assert read_year is not None  # a table with rows was fetched
            return dict(_split_by_roles(read_year(year, grains), series_roles))

        prepared_tables: list[pa.Table] = []
        for key, rows in _split_by_roles(table, series_roles):
            rows, series_currencies[key], year, _omitted = _servable_rows(
                rows,
                window=request.window,
                selections=selections,
                admission=probe.admission,
                conversion_plan=conversion_plan,
                elected=(
                    _ElectedRead(
                        elect=elect,
                        read=lambda at, grains, key=key: series_rows_at(at, grains).get(key, none),
                    )
                    if elect is not None
                    else None
                ),
            )
            prepared_tables.append(rows)
        table = pa.concat_tables(prepared_tables)
    else:
        table, currencies, year, _omitted = _servable_rows(
            table,
            window=request.window,
            selections=selections,
            admission=probe.admission,
            conversion_plan=conversion_plan,
            elected=(
                _ElectedRead(elect=elect, read=read_year, counted=counted)
                if elect is not None and read_year is not None
                else None
            ),
        )
    return _PreparedPreview(
        request=request,
        probe=probe,
        selections=selections,
        conversion_plan=conversion_plan,
        table=table,
        currencies=currencies,
        series_currencies=series_currencies,
        limit=limit,
        ceiling=ceiling,
        mint_full_frame=mint_full_frame,
        series_roles=tuple(series_roles),
        series_limit=series_limit,
        year=year,
    )


def _finish_preview_member(
    prepared: _PreparedPreview,
    *,
    time_period: str | None = None,
    span: SpanRead | None = None,
) -> _PreviewOutcome:
    """Apply conversion to a prepared preview's rows at `time_period`, or with none given
    at the period a mint of the request serves (`columnar.elected_rows`). With `span`, the
    collapse ranks each observation group's facets by `SpanRead.ranks` where it has them, and the
    converted rows within `SpanRead.served` alone are kept, before anything is counted,
    truncated or built. The rows were elected and masked under the request's window,
    as a mint of it keeps them."""
    ranks = span.ranks if span is not None and span.ranks is not None else {}
    request = prepared.request
    table = prepared.table
    if time_period is not None:
        table = table.filter(pc.equal(table["TIME_PERIOD"], pa.scalar(time_period)))
    else:
        table = columnar.elected_rows(table, year=prepared.year)
    conversion_plan = prepared.conversion_plan
    series_conversion_records: dict[tuple[str, ...], ConversionRecord] = {}
    if prepared.series_roles and (table.num_rows or prepared.series_currencies):
        series_tables = dict(_split_by_roles(table, prepared.series_roles))
        empty = table.slice(0, 0)
        converted: list[pa.Table] = []
        for key in dict.fromkeys([*prepared.series_currencies, *series_tables]):
            rows = series_tables.get(key, empty)
            series_table, series_record = apply_member_conversion(
                conversion_plan,
                rows,
                declared_roles=request.declared_roles,
                currencies=prepared.series_currencies.get(key),
                ranks=ranks.get(key),
            )
            converted.append(series_table)
            if series_record is not None and (rows.num_rows or series_record.omitted_entities):
                series_conversion_records[key] = series_record
        table = pa.concat_tables(converted)
        conversion_record = merged_record(list(series_conversion_records.values()))
    else:
        table, conversion_record = apply_member_conversion(
            conversion_plan,
            table,
            declared_roles=request.declared_roles,
            currencies=prepared.currencies,
            ranks=ranks.get(()),
        )
    conversion_recipe_id = (
        conversion_plan.recipe.recipe_id
        if conversion_plan is not None and conversion_plan.recipe is not None
        else None
    )
    if span is not None:
        table = table.filter(columnar.range_window_mask(table, window=span.served))

    applied_window = compute_applied_window(request.window, columnar.served_year_bounds(table))
    coverage = columnar.coverage(
        table, declared_roles=request.declared_roles, applied_window=applied_window
    )

    # Built from `table` before the truncation branch below replaces the
    # name with the delivered subset. `_PreviewOutcome.full_frame` is the
    # only frame over every survivor. A caller minting `content_version`
    # over the full survivor set reads this one, since a mint of the same
    # request hashes every survivor row rather than a `limit`-bounded slice.
    # A caller reporting no `content_version` skips it.
    # The delivered frame takes the full frame's columns, even where its subset names no
    # reporter.
    reporting_organisation = names_reporters(table)
    full_frame = (
        build_frame_from_table(
            table,
            role_keys=request.declared_roles,
            stat_var=request.stat_var,
            reporting_organisation=reporting_organisation,
        )
        if prepared.mint_full_frame
        else None
    )

    total_rows = table.num_rows
    series_total_rows: dict[tuple[str, ...], int] = {}
    if prepared.series_roles and table.num_rows:
        assert prepared.series_limit is not None
        series_tables = _split_by_roles(table, prepared.series_roles)
        series_total_rows = {key: rows.num_rows for key, rows in series_tables}
        truncated = any(rows > prepared.series_limit for rows in series_total_rows.values())
        delivered_table = (
            pa.concat_tables(
                [_most_recent_rows(rows, prepared.series_limit) for _key, rows in series_tables]
            )
            if truncated
            else table
        )
    else:
        truncated = total_rows > prepared.limit
        delivered_table = _most_recent_rows(table, prepared.limit)

    served_entities_by_role = columnar.served_entities_by_role(table, roles=request.declared_roles)

    frame = build_frame_from_table(
        delivered_table,
        role_keys=request.declared_roles,
        stat_var=request.stat_var,
        reporting_organisation=reporting_organisation,
    )
    return _PreviewOutcome(
        frame=frame,
        full_frame=full_frame,
        served_entities_by_role=served_entities_by_role,
        selections=dict(prepared.selections),
        coverage=coverage,
        applied_window=applied_window,
        total_rows=total_rows,
        truncated=truncated,
        conversion_record=conversion_record,
        conversion_recipe_id=conversion_recipe_id,
        default_scope=prepared.probe.scope,
        series_conversion_records=series_conversion_records,
        series_total_rows=series_total_rows,
    )


def _check_role_divergence(roles: tuple[str, ...], request: MaterialisationRequest) -> None:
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


def _flatten_bound_entities(role_bindings: Mapping[str, EntityFilter]) -> tuple[str, ...]:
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
