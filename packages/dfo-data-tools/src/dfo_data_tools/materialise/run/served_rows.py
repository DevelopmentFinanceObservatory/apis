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


# Mirrors `frame_build._STAT_VAR_REF_PREFIX`; graph and SDMX filters take bare dcids.
_STAT_VAR_REF_PREFIX = "dcid:"


def bare_stat_var_ref(stat_var: str) -> str:
    return stat_var.removeprefix(_STAT_VAR_REF_PREFIX)


# Raw SDMX rows are capped at this times `ceiling`, as survivor limits cannot bound a response whose
# filters keep few rows. A group's chunks share one total, which can overshoot by a batch per chunk.
RAW_FETCH_ROWS_GUARD_MULTIPLIER = 20


class RawRowBudget:
    """Bounds cumulative rows, not peak memory."""

    def __init__(self, ceiling: int) -> None:
        self.total = RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
        self._used = 0
        self._lock = threading.Lock()

    def consume(self, rows: int = 1) -> int:
        """Returns the running total; the caller raises `OverCeilingError`."""
        with self._lock:
            self._used += rows
            return self._used


type Grains = frozenset[Literal["year", "month", "day"]]

YEAR_GRAIN: Grains = frozenset({"year"})


def time_period_for_window(
    window: RequestedWindow, *, year: int | None = None, grains: Grains = YEAR_GRAIN
) -> Literal["LATEST"] | list[str] | None:
    """`LATEST` for latest windows, else no time filter.

    A repeated recorded read asks for its recorded periods alone, whatever `year` is. SDMX takes
    exact period strings, so `year` is asked for by its four digits, its months and its days as
    `grains` says.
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

type Election = Callable[[Sequence[tuple[str, str]]], int | None]
"""Given the `(graph role, entity)` rows a conversion leaves out, which the count excludes."""


@dataclass(frozen=True)
class ElectedRead:
    """How a `latest` read learns its year and reads the member's rows at it.

    `counted` is `None` for an election that leaves its omissions out itself.
    """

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
    """The family year for `request` as a family of one, or `None`.

    A mint records it with `facet_ids` and `omitted`, so a recheck can tell whether it still elects.
    """
    return family_latest_year([(request, facet_ids, omitted)], coverage=coverage)


type MemberElection = tuple[MaterialisationRequest, Sequence[str], Sequence[tuple[str, str]]]


def family_latest_year(
    members: Iterable[MemberElection], *, coverage: CoverageIndex | None
) -> int | None:
    """The one year a `latest` read serves every member, elected over their observation groups.

    Partial and projected years are left out unless the window opts in. `None` when no member adds
    one, and the read then serves the newest period present. A repeated recorded year is not
    re-elected. The mint and the staleness recheck both elect through this.
    """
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
    # Share one selection, so the index reads each block once per binding.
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
    """Whether or not their rows have values. Empty where it elects nothing."""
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
    if conversion_plan is None or conversion_plan.graph_role is None or currencies is None:
        return ()
    role = conversion_plan.graph_role
    return tuple((role, entity) for entity in sorted({*currencies.unmapped, *also}))


def read_series(
    dispatch_ids: Sequence[str], continuing_ids: Sequence[str], omitted: Sequence[tuple[str, str]]
) -> ReadSeries:
    """Without the continuing method's facets, as a `latest` read has none, so counts agree."""
    continuing = set(continuing_ids)
    return ReadSeries(
        facet_ids=tuple(facet_id for facet_id in dispatch_ids if facet_id not in continuing),
        omitted=tuple(omitted),
    )


def served_series(table: pa.Table, roles: Sequence[str]) -> pa.Table:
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
    """Empty for a window other than `latest`."""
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
    """One member's frame and summary, for `finish` to consume after revision reads.

    Holds summaries rather than the survivor table, so a group does not retain rows.
    `provenance_refresh` is read before the fetch. With `probe_empty` there is no row and no
    selection.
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
    """One group result, for `finish` to consume after revision reads.

    The frame is rebuilt from in-memory Parquet a row group at a time. `frame_sha256` and
    `series_statistics` are computed during the fetch, so rows are not read twice.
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
    """Dataset ids, stated units and the request's facet filter applied, for election and dispatch
    alike.
    """
    stated = request.stated_unit
    candidates = read_as_datasets(
        with_stated_unit(probe.candidates, None if stated is None else stated.unit)
    )
    return replace(
        probe, candidates=tuple(admitted_candidates(candidates, request.candidate_filter))
    )


def stated_units(requests: Iterable[MaterialisationRequest]) -> dict[str, str]:
    return {
        bare_stat_var_ref(request.stat_var): request.stated_unit.unit
        for request in requests
        if request.stated_unit is not None
    }


def stated_unit_entries(
    requests: Iterable[MaterialisationRequest], filled: AbstractSet[str]
) -> tuple[dict[str, object], ...]:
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
    """Resolve every facet axis for one member, and its cadence, reading no observations.

    Declared defaults resolve before the window narrows the fallback pool. Failures are collected
    across axes, with `DefaultFacetUndefinedError` over `FacetNotAvailableError`. With fewer than
    two bound axes the selection must match one candidate jointly; with two or more, a filter
    matching none gives an empty result.
    """
    (cadence_of,) = cadences_by_member([candidates])
    candidates = dataset_candidates(request, candidates)
    selections: dict[str, FacetSelection] = {}
    issues: list[MaterialisationIssue] = []
    codes_seen: set[str] = set()
    unit_error: NonCurrencyUnitError | None = None
    # One policy read per axis, so each fallback ranks only facets with the others' declared
    # defaults.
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
                # `graph.default_facet_policy` takes the `dcid:` form, unlike
                # `observation_facets_batch`.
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

    The served probe respects source scope and DFO precedence; a pin unavailable there is checked
    against all admitted candidates, so it is reported as a client-correctable refusal.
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
    """The cap applies before filtering, so `exc.observed` is raw rows or bytes."""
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
    """Convert with each observation group (one dcid on every declared role) ranked and recorded
    apart.

    A plan with no arithmetic, or no rows, converts whole, so an empty member keeps its zero-count
    record.
    """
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
    if not roles or allowed is None:
        return table
    keys = list(zip(*(table[role].to_pylist() for role in roles), strict=True))
    return table.filter(pa.array([key in allowed for key in keys], type=pa.bool_()))


def most_recent_rows(table: pa.Table, limit: int) -> pa.Table:
    """Null periods are cut first, and a tie at the boundary keeps the later rows."""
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
    """`table` with the member's rows at `year` added from a second read.

    A `LATEST` read has only each group's newest period, so the read is needed only when an admitted
    row is newer than `year`.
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
    """Admission filters before reducing, so a withheld row cannot set the latest period."""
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
    """Cut held-back rows from a `latest` read, reading an earlier year where that removes a group's
    row.

    `LATEST` gives one row per group, so an excluded partial period leaves no earlier row. Projected
    rows are cut without another read, as their method has no actual year.
    """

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
    """Two masks: the rows served, and the other rows counted only for a partial year's reported
    share.

    The second is `None` with no catalogue bound. Only the first's rows count against the ceiling or
    warn.
    """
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
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        return None
    return columnar.share_year_mask(table, catalogue=catalogue)


def _window_mask(table: pa.Table, *, window: RequestedWindow) -> pa.BooleanArray:
    mask = pc.invert(columnar.held_back_mask(table, include=window.include))
    if window.kind == "range":
        mask = pc.and_(mask, columnar.range_window_mask(table, window=window))
    return mask


@dataclass
class ShareRows:
    """Rows read only to count a partial year's reported share.

    Past `cap` the rows are released and only their provenances kept, which then state no share.
    """

    cap: int
    tables: list[pa.Table] = field(default_factory=list)
    rows: int = 0
    dropped: set[str | None] | None = None

    def add(self, rows: pa.Table | pa.RecordBatch) -> None:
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


_RAW_PROVENANCE_COLUMN: Final = "provenance"


def _provenances(rows: pa.Table) -> list[str | None]:
    return pc.unique(rows[_RAW_PROVENANCE_COLUMN]).to_pylist()


# Keeps every row, for rows read only to count a share.
_UNCUT: Final = RequestedWindow(kind="all", include=frozenset({"partial", "projected"}))


@dataclass
class ReadLog:
    """Keeps each read's rows by year, so a share can count the year before a partial year."""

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
    """Year sums over partial years and the years before them, for a partial year's reported share.

    Taken unconverted, before window and exclusion filters. Rows from a prior year read replace that
    year's rows, so no group counts twice. A `latest` read without that year, or a provenance past
    the cap, states no share.
    """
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
    """An entity with no valued row serves nothing, so a conversion leaves nothing of it out."""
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
    """A deflator's gaps are known only after conversion, so counting before could refuse a file
    that fits.
    """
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
    """The ceiling for streaming rows, or `None` when rows can only be counted after filtering.

    So `too_many_rows` precedes conversion refusals for current-price members on a filtered window,
    while constant-price members and `latest` windows convert first.
    """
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
    """Build `entities` and `roles` for a shared fetch.

    Explicit roles skip SDMX's header pre-scan. Empty `role_bindings` use the coverage index's
    filter over every year, which `sync_estimate` also prices.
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
    """The two are read at different times, so a graph write between them can cause this, not the
    caller.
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
    """`ContainedIn` and `Among` roles are skipped."""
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
