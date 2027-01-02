"""Decide unit conversion for each resolved `StatVar` before fetching observations. Request fields,
the window included, must match the preview builder's.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import product
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    CURRENCY_UNMAPPED_OMITTED,
    DATE_COVERAGE_PARTIAL,
    DEFLATOR_MISSING_OMITTED,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.download import (
    EntityYears,
    composite_deflator_omissions,
    deflator_omissions,
)
from dfo_apis.search.retrieval.plans.elected_dataset import (
    NO_DATASETS,
    ElectedDatasets,
    provenance_axis,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    Omissions,
    PlanSeries,
    PlanYears,
    YearBounds,
    dates_within,
    facet_dates,
    plan_window,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    dated_without_complete_dates,
    read_years,
    served_dates,
    serves_nothing,
)
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    ConversionPeriod,
    CountedConversion,
    conversion_period,
    counted_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    current_conversion_catalogue,
)
from dfo_apis.search.retrieval.units.departures import (
    conversion_period_fact,
    deflator_omission_fact,
    deflator_omission_undecided_fact,
)
from dfo_apis.search.retrieval.units.rate_years import FacetKey as _FacetKey
from dfo_apis.search.retrieval.units.rate_years import (
    converted_years,
    request_base_years,
    request_rate_gap,
    served_keys,
)
from dfo_apis.search.runtime.degraded_reads import note_lost_read, note_unsettled_scope
from dfo_apis.search.runtime.errors import GraphInfraError, RateGap
from dfo_apis.search.scope.composite import served_groups, unconverted_components
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.query import EntityFilter
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.conversion.member_conversion import (
    MemberConversionDecision,
    ServedBlock,
    conversion_graph_reader,
    coverage_decision,
    require_decision_coverage,
    served_block,
)
from dfo_data_tools.materialise.facets.candidates import (
    FacetBinding,
    MemberProbe,
    UnitRequest,
    nominal_currency,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    currency_unmapped_error,
    deflator_missing_error,
    resolve_entity_currencies,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.finish import (
    currency_unmapped_omitted_warning,
    deflator_missing_omitted_warning,
)
from dfo_data_tools.materialise.run.pipeline import decide_group_unit
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
)
from search.engine.region.bound_unit_gate import bound_unit_gate_reason, unit_served
from search.engine.region.facet_probe import FacetPins, facet_pins
from search.engine.region.facets import FilteredAnswer, plan_answer

if TYPE_CHECKING:
    from dfo_apis.search.render.facts.departure_fact import DepartureFact
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.series_coverage.schema import RoleNames

logger = logging.getLogger(__name__)

_STAT_VAR_REF_PREFIX = "dcid:"
"""Matches `MaterialisationRequest.stat_var`'s precondition."""


def survivor_declared_roles(mat_result: Materialised) -> tuple[str, ...]:
    """The roles the resolved `StatVar`s declare, for a unit decision.

    A shape's `declared_roles` is a union and can name a role the survivors lack, so the survivors'
    shared signature is used. A result without `member_facts`, or whose survivors disagree, raises
    `ValueError`.
    """
    if mat_result.member_facts is None:
        raise ValueError("unit decision needs the materialised result's member_facts")
    roles_by_sv = {
        sv: mat_result.member_facts[sv].read_declared_roles() for sv in mat_result.sv_dcids
    }
    if len({frozenset(roles) for roles in roles_by_sv.values()}) > 1:
        raise ValueError(f"survivors disagree on declared roles: {roles_by_sv!r}")
    return next(iter(roles_by_sv.values()), ("observationAbout",))


def unit_request_for_materialise(request: IdentityUnitRequest) -> UnitRequest:
    """The materialise unit request. A role-object currency becomes its bare role key."""
    currency = request.currency if isinstance(request.currency, str) else request.currency.role
    return UnitRequest(currency=currency, prices=request.prices, base_year=request.base_year)


_BOUND_FACET_COMBINATIONS_MAX = 60
"""The most combinations of Set-bound axes one decision probes, since each is a real network probe
per `StatVar`. Widest Set observed in tests is 3.
"""


_REQUEST_PROBE_BUDGET_MAX = 10_000
"""The most probes, `StatVar`s times combinations, one call may pay. An ordinary family of 3,812
members at 2 combinations must pass.
"""


class BoundFacetCombinationsCeilingExceededError(Exception):
    """Raised before any unit probe when either probe budget is exceeded, with the `count` and
    `cap`.
    """

    def __init__(self, count: int, cap: int) -> None:
        self.count = count
        self.cap = cap
        super().__init__(
            f"{count} bound facet combinations exceed the {cap}-combination "
            "limit; bind fewer refs on the provenance/measurementMethod Set "
            "axis, or bind a single ref instead of a Set on one axis"
        )


BoundFacetRefs = str | None | Sequence[str]
"""A ref, None for facets with no value on the axis, or a sequence of refs."""


def bound_facet_refs(
    facets: Mapping[str, IdentityFacetBinding] | None, source_dcids: Sequence[str]
) -> dict[str, BoundFacetRefs]:
    """The non-unit pins a unit decision runs under, shared by the options and resubmit doors. An
    unpinned axis is absent and read as open.
    """
    refs: dict[str, BoundFacetRefs] = {}
    if len(source_dcids) == 1:
        refs["provenance"] = source_dcids[0]
    elif source_dcids:
        refs["provenance"] = list(source_dcids)
    method = (facets or {}).get("measurementMethod")
    if isinstance(method, IdentityBindingValue | IdentityFacetValueAbsent):
        refs["measurementMethod"] = method.ref
    elif isinstance(method, IdentityBindingSet):
        refs["measurementMethod"] = method.refs
    return refs


def _combination_count(bound_facets: Mapping[str, BoundFacetRefs]) -> int:
    return math.prod(
        1 if value is None or isinstance(value, str) else len(value)
        for value in bound_facets.values()
    )


def _bound_facet_combinations(
    bound_facets: Mapping[str, BoundFacetRefs],
) -> Iterator[dict[str, str | None]]:
    """The Cartesian product of the bound-facet choices. Raises before yielding when over the
    ceiling, since every combination probes the network.
    """
    axis_choices = [
        [(axis, value)]
        if value is None or isinstance(value, str)
        else [(axis, member) for member in value]
        for axis, value in bound_facets.items()
    ]
    combination_count = _combination_count(bound_facets)
    if combination_count > _BOUND_FACET_COMBINATIONS_MAX:
        raise BoundFacetCombinationsCeilingExceededError(
            combination_count, _BOUND_FACET_COMBINATIONS_MAX
        )
    for combo in product(*axis_choices):
        yield dict(combo)


def decide_spec_unit(
    members: Sequence[str],
    *,
    unit_request: IdentityUnitRequest,
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    bound_facets: Mapping[str, BoundFacetRefs] = {},
    years: PlanYears,
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    coverage: CoverageIndex,
    probes: Mapping[str, MemberProbe] | None = None,
    datasets: ElectedDatasets = NO_DATASETS,
    deadline: float | None = None,
) -> Mapping[str, tuple[Mapping[str, FacetSelection], ...]]:
    """Decide unit conversion for the members of one Spec under every bound-facet combination,
    electing as a mint does.

    Returns each served member's selections in combination order. A member no combination serves is
    absent. Unavailable and undefined-default combinations are skipped, the first other error is
    raised after all are tried, and if all are skipped the last is raised.

    Raises:
        BoundFacetCombinationsCeilingExceededError: before any probe.
    """
    _check_probe_budget(len(members), bound_facets)
    if not members:
        return {}
    return _decide_group(
        members,
        unit_request=unit_request,
        role_bindings=role_bindings,
        declared_roles=declared_roles,
        bound_facets=bound_facets,
        years=years,
        graph=conversion_graph_reader(graph, stat_vars=members),
        sdmx=sdmx,
        coverage=coverage,
        probes=probes,
        datasets=datasets,
        deadline=deadline,
    )


def decide_option_units(
    sv_dcids: Sequence[str],
    *,
    unit_request: IdentityUnitRequest,
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    bound_facets: Mapping[str, BoundFacetRefs] = {},
    years: PlanYears,
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    coverage: CoverageIndex,
    datasets: ElectedDatasets = NO_DATASETS,
    deadline: float | None = None,
) -> Mapping[str, tuple[Mapping[str, FacetSelection], ...]]:
    """`decide_spec_unit` for each `StatVar` alone, since the options door's are alternatives and
    not members of one Spec. Every one is returned or the first refusal raises.
    """
    _check_probe_budget(len(sv_dcids), bound_facets)
    graph = conversion_graph_reader(graph, stat_vars=sv_dcids)
    decided: dict[str, tuple[Mapping[str, FacetSelection], ...]] = {}
    for sv in sv_dcids:
        decided.update(
            _decide_group(
                [sv],
                unit_request=unit_request,
                role_bindings=role_bindings,
                declared_roles=declared_roles,
                bound_facets=bound_facets,
                years=years,
                graph=graph,
                sdmx=sdmx,
                coverage=coverage,
                probes=None,
                datasets=datasets,
                deadline=deadline,
            )
        )
    return decided


def _check_probe_budget(stat_vars: int, bound_facets: Mapping[str, BoundFacetRefs]) -> None:
    probe_budget = stat_vars * _combination_count(bound_facets)
    if probe_budget > _REQUEST_PROBE_BUDGET_MAX:
        raise BoundFacetCombinationsCeilingExceededError(probe_budget, _REQUEST_PROBE_BUDGET_MAX)


def _decide_group(
    members: Sequence[str],
    *,
    unit_request: IdentityUnitRequest,
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    bound_facets: Mapping[str, BoundFacetRefs],
    years: PlanYears,
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    coverage: CoverageIndex,
    probes: Mapping[str, MemberProbe] | None,
    datasets: ElectedDatasets,
    deadline: float | None,
) -> dict[str, tuple[Mapping[str, FacetSelection], ...]]:
    unit_binding = FacetBinding(state="request", request=unit_request_for_materialise(unit_request))
    requested_window = plan_window(years)
    index_sourced = all(sv in datasets for sv in members)
    member_probes = [
        _dispatchable(probes.get(sv) if probes is not None else None) for sv in members
    ]
    last_unavailable: FacetNotAvailableError | DefaultFacetUndefinedError | None = None
    decided = False
    by_member: dict[str, list[Mapping[str, FacetSelection]]] = {}
    for combo in _bound_facet_combinations(bound_facets):
        facet_bindings: dict[str, FacetBinding] = {
            axis: FacetBinding(state="bound", ref=ref) for axis, ref in combo.items()
        }
        facet_bindings["unit"] = unit_binding
        requests = [
            MaterialisationRequest(
                stat_var=f"{_STAT_VAR_REF_PREFIX}{sv}",
                role_bindings=role_bindings,
                declared_roles=declared_roles,
                facet_bindings=facet_bindings,
                window=requested_window,
                index_sourced=index_sourced,
                dataset=datasets.get(sv),
                # The decision selects as the answer's reads do.
                requires_provenance=False,
            )
            for sv in members
        ]
        try:
            served = decide_group_unit(
                requests,
                member_probes,
                graph=graph,
                sdmx=sdmx,
                coverage=coverage,
                settle=False,
                deadline=deadline,
                on_unsettled_scope=note_unsettled_scope,
            )
        except (FacetNotAvailableError, DefaultFacetUndefinedError) as exc:
            # Kept without its traceback, which refers to this frame and its callers'.
            last_unavailable = exc.with_traceback(None)
            continue
        decided = True
        for sv, selections in zip(members, served, strict=True):
            if selections is not None:
                by_member.setdefault(sv, []).append(selections)
    if not decided:
        assert last_unavailable is not None
        try:
            raise last_unavailable
        finally:
            del last_unavailable
    return {sv: tuple(by_member[sv]) for sv in members if sv in by_member}


def _dispatchable(probe: MemberProbe | None) -> MemberProbe | None:
    """`probe` when a candidate has a facet id a decision can dispatch, else None, so the member is
    probed itself.
    """
    if probe is None or not any(c.facet_id is not None for c in probe.candidates):
        return None
    return probe


def option_pins(
    facets: Mapping[str, IdentityFacetBinding] | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> FacetPins:
    """The pins a Spec's facet options are judged against, with a request-form unit admitted per
    `StatVar` by the elected units, as its pin refusal admits them.
    """
    return facet_pins(
        facets, elected_units=elected_unit_refs(elected) if elected is not None else None
    )


def elected_unit_refs(
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]],
) -> Mapping[str, frozenset[str]]:
    return {
        sv: frozenset(
            selections["unit"].ref
            for selections in combinations
            if selections["unit"].ref is not None
        )
        for sv, combinations in elected.items()
    }


type UnitCoverageRefusal = RateCoverageGapError | RecipeNotDeclaredError | NonCurrencyUnitError

type _ServedRows = set[ServedBlock]


def _facet_years(facet: Facet, years: PlanYears) -> set[int]:
    """The years `facet` serves under `years`."""
    if facet.dates and facet.dates_complete:
        dates = dates_within(facet.dates, years) if isinstance(years, TimeWindow) else facet.dates
        return {year for d in dates if (year := year_of(d)) is not None}
    span = facet_dates(facet, years)
    first, last = (year_of(d) for d in span) if span is not None else (None, None)
    if first is None or last is None:
        return set()
    return set(range(first, last + 1))


def _pair_rows(served: Sequence[tuple[PlanSeries, Facet, PlanYears]]) -> _ServedRows:
    rows: _ServedRows = set()
    for series, facet, years in served:
        entities = {role: (dcid,) for role, dcid in series.role_tuple}
        rows.update(served_block(year, entities) for year in _facet_years(facet, years))
    return rows


def _bulk_member_rows(candidates: Sequence[RoleFacetCandidate], years: YearBounds) -> _ServedRows:
    """A member's rows in a bulk read, by year.

    Blocks pair role members without listing tuples, which a bulk read avoids decoding. That stays
    exact because every conversion term is keyed on one entity or currency and the year.
    `candidates` must already leave out the tuples a conversion omits.
    """
    first, last = years
    rows: _ServedRows = set()
    for candidate in candidates:
        span = candidate.pairs.year_span(first_year=first, last_year=last)
        if span is None:
            continue
        for year in range(span[0], span[1] + 1):
            members = {
                role: candidate.pairs.members_with_data(first_year=year, last_year=year, role=role)
                for role in candidate.members_by_role
            }
            if any(members.values()):
                rows.add(served_block(year, members))
    return rows


def composite_rows(composite: CompositeMint) -> _ServedRows:
    """The rows `composite` converts, including those the conversion leaves out, so the check states
    them.
    """
    served = [replace(item, kept=None) for item in composite.served]
    if not any(item.served for item in served):
        served = unconverted_components(composite.identity, composite.facts)
    parties: dict[tuple[int, RoleNames], tuple[set[str], set[str]]] = {}
    for item in served:
        groups = served_groups(item, composite.facts)
        names = groups.role_names
        if names is None:
            continue
        for (recipient, donor), years in groups.pairs.items():
            for year in years:
                donors, recipients = parties.setdefault((year, names), (set(), set()))
                donors.add(donor)
                recipients.add(recipient)
    return {
        served_block(
            year,
            {
                role: entities - {ABSENT_ENTITY}
                for role, entities in ((names.donor, donors), (names.recipient, recipients))
                if role is not None
            },
        )
        for (year, names), (donors, recipients) in parties.items()
    }


def _served_keys(plan: ReadPlan) -> dict[str, dict[_FacetKey, Callable[[], _ServedRows]]]:
    """Each `StatVar`'s facet keys with the expansion of their rows, which runs only for a key whose
    rows convert.
    """
    keys = served_keys(plan)
    if isinstance(plan, BulkPlan):
        return {
            sv: {
                key: partial(_bulk_member_rows, plan.served_candidates(sv), plan.member_years(sv))
                for key in by_key
            }
            for sv, by_key in keys.items()
        }
    rows: dict[tuple[str, _FacetKey], list[tuple[PlanSeries, Facet, PlanYears]]] = {}
    for series in plan.served:
        years = plan.years
        if years == "latest":
            dates = plan.series_dates(series)
            latest = year_of(dates[1]) if dates is not None else None
            if latest is None:
                continue
            years = TimeWindow(start_year=latest, end_year=latest)
        for f in series.group:
            rows.setdefault((series.stat_var, (f.unit, provenance_axis(f))), []).append(
                (series, f, years)
            )
    return {
        sv: {key: partial(_pair_rows, rows[sv, key]) for key in by_key}
        for sv, by_key in keys.items()
    }


def served_units(plan: ReadPlan) -> frozenset[str | None]:
    return frozenset(unit for by_key in _served_keys(plan).values() for unit, _ in by_key)


def facet_selections(
    combos: Sequence[Mapping[str, FacetSelection]], key: _FacetKey
) -> Mapping[str, FacetSelection] | None:
    """The conversion input for rows keyed `key`, None when no elected unit matches. The answer's
    gate and a bulk read's conversion both use it, so rows the gate passes convert.
    """
    unit, provenance = key
    for selections in combos:
        if selections["unit"].ref != unit:
            continue
        if selections["unit"].request is None:
            return selections
        return {**selections, "provenance": replace(selections["provenance"], ref=provenance)}
    return None


@dataclass(frozen=True)
class UnitCoverage:
    """What the elected conversion does to a plan's rows: the first `refusal`, and the rows
    `omitted` because no single currency names their entity.
    """

    refusal: tuple[str, UnitCoverageRefusal] | None = None
    omitted: Omissions = frozenset()

    @property
    def omitted_entities(self) -> tuple[str, ...]:
        return tuple(sorted({entity for _sv, _role, entity in self.omitted}))

    def omitted_warning(
        self, *, catalogue: ConversionCatalogue | None, spec_id: str | None = None
    ) -> Warning | None:
        """The `currency_unmapped_omitted` warning, or None when no entity was omitted."""
        if not self.omitted_entities:
            return None
        built = currency_unmapped_omitted_warning(self.omitted_entities)
        counted = built["omitted_entities"]
        return Warning(
            code=CURRENCY_UNMAPPED_OMITTED,
            severity=built["severity"],
            message=built["message"],
            spec_id=spec_id,
            params=_omitted_params(counted["count"], counted["refs"], catalogue=catalogue),
        )


class DatedFacetReader(Protocol):
    def observation_facets_batch(
        self,
        stat_vars: list[str],
        entities: list[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]: ...


def _dated_plan(
    plan: PairPlan, reader: DatedFacetReader, *, deadline: float | None
) -> PairPlan | None:
    """`plan` with complete dates where served place groups lack them. None when none do, the
    deadline passed or the read failed, and the gate keeps the span's result.
    """
    sparse = [
        s for s in plan.served if len(s.role_tuple) == 1 and dated_without_complete_dates(s.group)
    ]
    if not sparse:
        return None
    stat_vars = sorted({s.stat_var for s in sparse})
    entities = sorted({s.role_tuple[0][1] for s in sparse})
    if deadline is not None and time.monotonic() >= deadline:
        logger.warning(
            "unit coverage dated read skipped past the deadline for stat_vars=%r "
            "entities=%r; keeping the span's result",
            stat_vars,
            entities,
        )
        note_lost_read(
            "unit coverage dates", TimeoutError("the deadline passed before the dated read")
        )
        return None
    # The read keeps the request deadline, since failing leaves the span's refusal standing.
    try:
        dated = reader.observation_facets_batch(
            stat_vars, entities, needs_dates=True, deadline=deadline
        )
    except GraphInfraError as exc:
        logger.warning(
            "unit coverage dated read failed for stat_vars=%r entities=%r; keeping the span's result",
            stat_vars,
            entities,
            exc_info=True,
        )
        note_lost_read("unit coverage dates", exc)
        return None

    def with_dates(series: PlanSeries) -> PlanSeries:
        ((_role, entity),) = series.role_tuple
        complete = {
            f.facet_id: f
            for f in dated.get(series.stat_var, {}).get(entity, ())
            if f.facet_id is not None and f.dates and f.dates_complete
        }
        return replace(series, group=tuple(complete.get(f.facet_id, f) for f in series.group))

    return replace(
        plan, series=tuple(with_dates(s) if len(s.role_tuple) == 1 else s for s in plan.series)
    )


def _coverage(
    plan: ReadPlan,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]],
    *,
    declared_roles: tuple[str, ...],
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache | None,
    deadline: float | None,
    rows: Callable[[], _ServedRows] | None = None,
) -> UnitCoverage:
    groups: dict[MemberConversionDecision, tuple[list[str], _ServedRows]] = {}
    decision_refusal: tuple[str, UnitCoverageRefusal] | None = None
    # Native rows survive as served, and expand only when an omission makes survival decide.
    native: list[Callable[[], _ServedRows]] = []
    for sv, by_key in _served_keys(plan).items():
        for key, plan_rows in by_key.items():
            role_years = plan_rows if rows is None else rows
            selections = facet_selections(elected.get(sv, ()), key)
            if selections is None:
                native.append(role_years)
                continue
            try:
                decision = coverage_decision(
                    stat_var=f"{_STAT_VAR_REF_PREFIX}{sv}",
                    declared_roles=declared_roles,
                    selections=selections,
                    graph=graph,
                    deadline=deadline,
                )
            except (RecipeNotDeclaredError, NonCurrencyUnitError) as exc:
                # A key serving no row needs no decision, so its refusal does not stand.
                if role_years():
                    decision_refusal = (sv, exc)
                    break
                continue
            if decision is None:
                native.append(role_years)
                continue
            served = role_years()
            if not served:
                continue
            svs, pooled = groups.setdefault(decision, ([], set()))
            if sv not in svs:
                svs.append(sv)
            pooled.update(served)
        if decision_refusal is not None:
            break
    survives = False
    omitted: set[tuple[str, str, str]] = set()
    deflated: set[tuple[str, int]] = set()
    first_omitting: str | None = None
    for decision, (svs, pooled) in groups.items():
        first_sv = svs[0]
        try:
            coverage = require_decision_coverage(
                decision,
                served=pooled,
                graph=graph,
                sdmx=sdmx,
                rate_cache=rate_cache,
                deadline=deadline,
            )
        except (RateCoverageGapError, NonCurrencyUnitError) as exc:
            return UnitCoverage(refusal=(first_sv, exc))
        survives = survives or coverage.survives
        deflated.update(coverage.deflator_omitted)
        if (coverage.omitted_entities or coverage.deflator_omitted) and first_omitting is None:
            first_omitting = first_sv
        role = decision.graph_role
        if role is not None:
            omitted.update((sv, role, entity) for sv in svs for entity in coverage.omitted_entities)
    if decision_refusal is not None:
        return UnitCoverage(refusal=decision_refusal)
    if first_omitting is not None and not (survives or any(rows() for rows in native)):
        entities = {entity for _sv, _role, entity in omitted}
        refusal = (
            currency_unmapped_error(entities) if entities else deflator_missing_error(deflated)
        )
        return UnitCoverage(refusal=(first_omitting, refusal))
    return UnitCoverage(omitted=frozenset(omitted))


def unit_coverage(
    plan: ReadPlan | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    *,
    declared_roles: tuple[str, ...],
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache | None,
    dated_facets: DatedFacetReader | None = None,
    deadline: float | None = None,
    composite: CompositeMint | None = None,
) -> UnitCoverage:
    """The first `StatVar` whose served rows the elected conversion cannot convert, and the rows it
    omits.

    A rate gap found over a facet's span is rechecked with complete dates where they can be read. A
    bulk plan and a `latest` plan omit first, as a read does, so an omitted group cannot set the
    latest period. A composite is checked over its rows, since the table can differ in years.
    """
    if plan is None or not elected:
        return UnitCoverage()
    graph = conversion_graph_reader(graph, stat_vars=list(elected))
    check = partial(
        _coverage,
        elected=elected,
        declared_roles=declared_roles,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
        rows=None if composite is None else cache(partial(composite_rows, composite)),
    )
    if isinstance(plan, BulkPlan) or plan.years == "latest":
        omissions = _plan_omissions(
            plan, elected, declared_roles=declared_roles, graph=graph, deadline=deadline
        )
        return _omit_then_check(plan, omissions, check=check)
    coverage = check(plan)
    rate_gap = coverage.refusal is not None and isinstance(
        coverage.refusal[1], RateCoverageGapError
    )
    if (
        not (rate_gap or coverage.omitted_entities)
        or not isinstance(plan, PairPlan)
        or dated_facets is None
        or composite is not None
    ):
        return coverage
    dated = _dated_plan(plan, dated_facets, deadline=deadline)
    return coverage if dated is None else check(dated)


def _omit_then_check(
    plan: ReadPlan,
    omissions: tuple[str, Omissions | NonCurrencyUnitError],
    *,
    check: Callable[[ReadPlan], UnitCoverage],
) -> UnitCoverage:
    """`unit_coverage` of `plan` less the rows its read omits. A plan left empty refuses
    `currency_unmapped`.
    """
    first_sv, omitted = omissions
    if isinstance(omitted, NonCurrencyUnitError):
        return UnitCoverage(refusal=(first_sv, omitted))
    if not omitted:
        return check(plan)
    narrowed = plan.omitting(omitted)
    if serves_nothing(narrowed):
        entities = {entity for _sv, _role, entity in omitted}
        return UnitCoverage(refusal=(first_sv, currency_unmapped_error(entities)))
    coverage = check(narrowed)
    if coverage.refusal is not None:
        return coverage
    return replace(coverage, omitted=coverage.omitted | omitted)


def _fetched_entities(
    plan: ReadPlan,
) -> dict[str, dict[_FacetKey, Callable[[str], frozenset[str]]]]:
    """Each `StatVar`'s facet keys among the rows the read fetches before omitting any, with the
    entities on a graph role.
    """
    if isinstance(plan, BulkPlan):
        best = plan.elected
        if best is None:
            return {}
        key: _FacetKey = (best.unit, provenance_axis(best))
        fetched: dict[str, dict[_FacetKey, Callable[[str], frozenset[str]]]] = {}
        for sv in plan.served_members:
            first, last = (None, None) if plan.years == "latest" else plan.member_years(sv)
            fetched[sv] = {key: partial(_pair_members, plan.served_candidates(sv), first, last)}
        return fetched
    by_sv: dict[str, dict[_FacetKey, list[PlanSeries]]] = {}
    for series in plan.held:
        for f in series.group:
            keys = by_sv.setdefault(series.stat_var, {})
            keys.setdefault((f.unit, provenance_axis(f)), []).append(series)
    return {
        sv: {key: partial(_series_members, held) for key, held in keys.items()}
        for sv, keys in by_sv.items()
    }


def _pair_members(
    candidates: Sequence[RoleFacetCandidate], first: int | None, last: int | None, role: str
) -> frozenset[str]:
    return frozenset().union(
        *(
            c.pairs.members_with_data(first_year=first, last_year=last, role=role)
            for c in candidates
        )
    )


def _series_members(series: Sequence[PlanSeries], role: str) -> frozenset[str]:
    return frozenset(dcid for s in series for r, dcid in s.role_tuple if r == role)


def _plan_omissions(
    plan: ReadPlan,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]],
    *,
    declared_roles: tuple[str, ...],
    graph: GraphReader,
    deadline: float | None,
) -> tuple[str, Omissions | NonCurrencyUnitError]:
    """The rows the read omits before converting: entities that no single currency names, with the
    first `StatVar` omitting any, or the `NonCurrencyUnitError`.
    """
    served: list[tuple[str, str, frozenset[str]]] = []
    for sv, by_key in _fetched_entities(plan).items():
        for key, entities_on in by_key.items():
            selections = facet_selections(elected.get(sv, ()), key)
            if selections is None:
                continue
            try:
                decision = coverage_decision(
                    stat_var=f"{_STAT_VAR_REF_PREFIX}{sv}",
                    declared_roles=declared_roles,
                    selections=selections,
                    graph=graph,
                    deadline=deadline,
                )
            except (RecipeNotDeclaredError, NonCurrencyUnitError):
                continue
            role = decision.graph_role if decision is not None else None
            if decision is None or decision.uniform_target is not None or role is None:
                continue
            if entities := entities_on(role):
                served.append((sv, role, entities))
    if not served:
        return "", frozenset()
    first_sv = served[0][0]
    try:
        currencies = resolve_entity_currencies(
            graph,
            entities=sorted(frozenset().union(*(entities for _sv, _role, entities in served))),
            deadline=deadline,
        )
    except NonCurrencyUnitError as exc:
        return first_sv, exc
    unmapped = frozenset(currencies.unmapped)
    omitted = frozenset(
        (sv, role, entity) for sv, role, entities in served for entity in entities & unmapped
    )
    first = next((sv for sv, _role, entities in served if entities & unmapped), first_sv)
    return first, omitted


@dataclass(frozen=True)
class UnitGate:
    """The bound-unit gate's verdict before conversion: `reason` is None when the conversion runs."""

    plan: ReadPlan | None
    reason: str | None


def unit_gate(
    mat: Materialised,
    plan: ReadPlan | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: GraphReader | None,
    deadline: float | None,
) -> UnitGate:
    """The bound-unit gate on the plan a read serves from.

    Under `latest` the omitted rows go first, so the gate sees the latest periods the read serves.
    """
    gate_plan = plan
    if plan is not None and plan.years == "latest" and elected and graph is not None:
        _first, omitted = _plan_omissions(
            plan,
            elected,
            declared_roles=survivor_declared_roles(mat),
            graph=conversion_graph_reader(graph, stat_vars=list(elected)),
            deadline=deadline,
        )
        if omitted and not isinstance(omitted, NonCurrencyUnitError):
            gate_plan = plan.omitting(omitted)
    return UnitGate(
        plan=gate_plan,
        reason=bound_unit_gate_reason(gate_plan, obs_entities, unit_served(elected, mat.sv_dcids)),
    )


def convertible_answer(
    mat: Materialised,
    filtered: FilteredAnswer,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    *,
    graph: GraphReader | None,
    sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    dated_facets: DatedFacetReader | None,
    deadline: float | None,
    date_request: DateRequest | None,
    coverage_index: CoverageIndex,
    composite: CompositeMint | None = None,
) -> tuple[FilteredAnswer, UnitCoverage]:
    """The answer after its elected conversion, with what that does to its rows.

    Omitted rows leave the plan, and coverage and headline are built again from it.
    """
    plan = filtered.plan
    if plan is None or not elected or graph is None or sdmx is None:
        return filtered, UnitCoverage()
    coverage = unit_coverage(
        plan,
        elected,
        declared_roles=survivor_declared_roles(mat),
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        dated_facets=dated_facets,
        deadline=deadline,
        composite=composite,
    )
    if coverage.refusal is not None or not coverage.omitted:
        return filtered, coverage
    surviving = plan_answer(
        mat,
        plan.omitting(coverage.omitted),
        date_request=date_request,
        coverage_index=coverage_index,
    )
    return surviving, coverage


def unit_request_period(
    plan: ReadPlan | None,
    unit_request: IdentityUnitRequest,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]],
    *,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue | None,
    composite: CompositeMint | None = None,
) -> ConversionPeriod | None:
    """The period `unit_request` shows when the conversion tables cover only part of the served
    years.

    A deflator gap inside the range leaves out single rows, so the period keeps both sides. None
    when the conversion runs or refuses without a narrowed period.
    """
    if catalogue is None or plan is None or plan.years == "latest":
        return None
    served = _served_span(plan)
    if served is None:
        return None
    converted = converted_years(
        plan,
        unit_request,
        lambda sv, key: _reads_tables(facet_selections(elected.get(sv, ()), key)),
        years=frozenset(range(served[0], served[1] + 1)),
        declared_roles=declared_roles,
        catalogue=catalogue,
    )
    if converted is None:
        return None
    rows = read_years(plan)
    kept = sorted(rows & converted.deflators) if composite is None else composite.years
    if kept:
        inside = frozenset(range(kept[0], kept[-1] + 1))
        converted = replace(converted, deflators=converted.deflators | inside)
    return conversion_period(served=served, rows=rows, converted=converted)


def accepted_base_years(
    mat: Materialised,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> tuple[int, ...] | None:
    """The base years at which the constant-price request converts this answer. None at current
    prices or where no row reads the tables.
    """
    plan, catalogue = mat.read_plan, current_conversion_catalogue()
    if catalogue is None or plan is None or unit_request is None:
        return None
    if unit_request.prices != "constant":
        return None
    return request_base_years(
        plan,
        unit_request,
        _reads_under(elected),
        whole=False,
        declared_roles=survivor_declared_roles(mat),
        catalogue=catalogue,
    )


def rate_gap(
    mat: Materialised,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None,
    *,
    whole: bool = False,
    composite: CompositeMint | None = None,
) -> RateGap | None:
    """What the conversion tables lack for `unit_request` on this answer, and what converts instead.
    `whole` means the answer reads every year of its window.
    """
    plan, catalogue = mat.read_plan, current_conversion_catalogue()
    if catalogue is None or plan is None or unit_request is None:
        return None
    return request_rate_gap(
        plan,
        unit_request,
        _reads_under(elected),
        whole=whole,
        declared_roles=survivor_declared_roles(mat),
        catalogue=catalogue,
        years=None if composite is None else frozenset(composite.years),
    )


def _reads_under(
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> Callable[[str, _FacetKey], bool]:
    return lambda sv, key: (
        elected is None or _reads_tables(facet_selections(elected.get(sv, ()), key))
    )


def narrowed_request(date_request: DateRequest | None, period: ConversionPeriod) -> DateRequest:
    """The request an answer narrowed to `period` reads. A window closed by the request's words
    stays closed.
    """
    return DateRequest(
        window=period.window,
        latest=False,
        reads_held=date_request.reads_held if date_request is not None else frozenset(),
    )


def over_conversion_period(
    mat: Materialised, period: ConversionPeriod, *, date_request: DateRequest
) -> Materialised:
    """`mat` with its read plan over `period`'s window. The caller filters the plan again."""
    plan = mat.read_plan
    if plan is None:
        return mat
    window = date_request.read
    assert window is not None  # a narrowed request has `period`'s window
    return replace(mat, read_plan=replace(plan.windowed(window), request_filtered=True))


def conversion_period_departure(
    period: ConversionPeriod, *, requested: TimeWindow | None, plan: ReadPlan | None
) -> tuple[Warning, DepartureFact]:
    """The warning and `year_unavailable` fact for an answer narrowed to `period`."""
    first, last = period.years
    shown = (_served_span(plan) if plan is not None else None) or period.years
    table = "exchange rates" if period.limited_by == "exchange_rates" else "deflators"
    warning = Warning(
        code=DATE_COVERAGE_PARTIAL,
        severity="warn",
        message=(
            f"the {table} this conversion reads cover {first} to {last} of the years the "
            f"data holds ({period.served[0]} to {period.served[1]}), so the answer shows "
            f"{shown[0]} to {shown[1]}."
        ),
    )
    fact = conversion_period_fact(
        served=period.served,
        converted=period.years,
        limited_by=period.limited_by,
        requested=(requested.start_year, requested.end_year) if requested is not None else None,
        shown=shown,
    )
    return warning, fact


def deflator_omission_departure(
    plan: ReadPlan | None,
    unit_request: IdentityUnitRequest,
    *,
    coverage_index: CoverageIndex | None,
    catalogue: ConversionCatalogue | None,
) -> tuple[Warning, DepartureFact] | None:
    """The warning and fact for rows a constant-price conversion leaves out for missing deflators,
    None when none.

    When the conversion cannot be read in memory it still warns, naming no entity, since the mint
    leaves those rows out. Call after `unit_request_period`.
    """
    if unit_request.prices != "constant":
        return None
    conversion = counted_conversion(
        plan, {"unit": IdentityFacetValueRequest(request=unit_request)}, catalogue=catalogue
    )
    if conversion == UNDECIDED:
        warning = Warning(
            code=DEFLATOR_MISSING_OMITTED,
            severity="warn",
            message=(
                "a constant-price conversion leaves out each entity's rows in the years the "
                "deflator table holds no value for it; the loaded conversion tables cannot "
                "say which entities, so some rows may be left out."
            ),
        )
        return warning, deflator_omission_undecided_fact()
    if plan is None or catalogue is None or not isinstance(conversion, CountedConversion):
        return None
    return _omission_departure(
        deflator_omissions(plan, coverage_index, conversion), catalogue=catalogue
    )


def composite_omission_departure(
    composite: CompositeMint, *, catalogue: ConversionCatalogue | None
) -> tuple[Warning, DepartureFact] | None:
    """`deflator_omission_departure` over every component, since the table the answer read can lack
    a row another component has.
    """
    if catalogue is None:
        return None
    return _omission_departure(
        composite_deflator_omissions(composite.identity, composite.facts, catalogue=catalogue),
        catalogue=catalogue,
    )


def _omission_departure(
    omitted: Mapping[str, EntityYears], *, catalogue: ConversionCatalogue
) -> tuple[Warning, DepartureFact] | None:
    if not omitted:
        return None
    built = deflator_missing_omitted_warning(
        (entity, year) for entity, years in omitted.items() for year in years.lost
    )
    counted = built["omitted_entity_years"]
    ranked = sorted(omitted.items(), key=lambda item: (-len(item[1].lost), item[0]))
    names = catalogue.entity_names
    fact = deflator_omission_fact(
        [
            (names[entity], tuple(sorted(years.lost)), tuple(sorted(years.kept or years.covered)))
            for entity, years in ranked
            if entity in names
        ],
        unnamed=sum(1 for entity in omitted if entity not in names),
    )
    warning = Warning(
        code=DEFLATOR_MISSING_OMITTED,
        severity=built["severity"],
        message=built["message"],
        params={
            **_omitted_params(
                counted["count"],
                [entity["ref"] for entity in counted["entities"]],
                catalogue=catalogue,
            ),
            "entity_years": [", ".join(entity["years"]) for entity in counted["entities"]],
        },
    )
    return warning, fact


def _omitted_params(
    count: int, refs: Sequence[str], *, catalogue: ConversionCatalogue | None
) -> dict[str, int | str | list[str]]:
    """The `params` of an omission warning. An entity the catalogue cannot name has an empty label."""
    names = catalogue.entity_names if catalogue is not None else {}
    entities = [ref.removeprefix(_STAT_VAR_REF_PREFIX) for ref in refs]
    return {
        "count": count,
        "entities": entities,
        "entity_labels": [names.get(entity, "") for entity in entities],
    }


def _reads_tables(selections: Mapping[str, FacetSelection] | None) -> bool:
    """Whether rows under `selections` read conversion tables. A current-price request in the
    facet's currency does not.
    """
    if selections is None or (request := selections["unit"].request) is None:
        return False
    return not (
        request.prices == "current" and request.currency == nominal_currency(selections["unit"].ref)
    )


def _served_span(plan: ReadPlan) -> tuple[int, int] | None:
    years = [year_of(date) for span in served_dates(plan).values() for date in span]
    if not years or None in years:
        return None
    known = [year for year in years if year is not None]
    return min(known), max(known)
