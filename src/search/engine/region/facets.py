"""Resolve facet metadata and apply a request's facet filter to an answer.

`facet_admitted` and `FacetAdmission` decide which facets a filter admits. `filter_answer` applies
it once, before any election.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal, Protocol, assert_never, get_args

from dfo_apis.search.families.series.equivalent_series import CLUSTER_BY_MEMBER
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    Headline,
)
from dfo_apis.search.models.spec.observations import (
    SeriesFacetRef,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueNationalCurrency,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    FacetAxis,
    FacetBasis,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.unit_lexicon import CURRENCY_DISPLAY_NAMES
from dfo_apis.search.render.observations import (
    CURRENCY_DCID_PREFIX,
    currency_unit_ref,
    series_facet_map,
)
from dfo_apis.search.retrieval.plans.coverage import (
    answer_coverage,
    answer_headline,
    citable_source_ids,
)
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.retrieval.plans.held_back import contained_kinds, held_runs
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    populated_members,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    facets_served,
    opted_in,
    series_facets,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.errors import EngineInfraError, raise_if
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.composites import provenance_account
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold, UnitRefHold
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.materialise.facets.national_currency import NationalCurrencyHold
from dfo_data_tools.materialise.vocabulary.errors import FacetBindingUnsupportedError
from search.engine.region.result import FacetAxisFilter

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.retrieval.units.unit_refs import UnitPrices
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex


_SUBJECT_ROLE: Final = "observationAbout"


def _facet_source_dcid(facet: Facet) -> str | None:
    dcids = citable_source_ids([facet])
    return dcids[0] if dcids else None


class _AxisFacetCandidate(Protocol):
    """Facets and bulk candidates satisfy this structurally."""

    @property
    def provenance_id(self) -> str | None: ...
    @property
    def measurement_method(self) -> str | None: ...
    @property
    def unit(self) -> str | None: ...


def candidate_facet_refs(candidate: _AxisFacetCandidate) -> dict[str, str]:
    """The axis refs `candidate` declares, in `FacetAxis` order.

    The provenance ref is the declared dataset's id, as the rows a mint serves include it.
    """
    result: dict[str, str] = {}
    for raw_axis in get_args(FacetAxis):
        axis: FacetAxis = raw_axis
        match axis:
            case "provenance":
                ref = provenance_axis(candidate)
            case "measurementMethod":
                ref = candidate.measurement_method
            case "unit":
                ref = candidate.unit
            case _:
                assert_never(axis)
        if ref is not None:
            result[axis] = ref
    return result


def _bulk_candidate_facet_map(
    candidate: _AxisFacetCandidate, labels: Mapping[str, str]
) -> dict[str, SeriesFacetRef]:
    return series_facet_map(candidate_facet_refs(candidate), labels)


def _resolved_facets(
    series_facet_maps: Sequence[Mapping[str, SeriesFacetRef]],
    bound_axes: Mapping[str, FacetBasis],
    *,
    request_basis: Mapping[str, FacetBasis] | None = None,
    currency_of: Callable[[str], str | None] | None = None,
    unit_prices: FacetPrices = (None, None),
) -> dict[str, ResolvedFacet]:
    """Aggregate the served observation groups' facets into `Spec.resolved.facets`.

    An axis absent from every group is omitted. Different refs, or any group missing the axis, give
    `selection="per_series"` with neither ref nor label.
    """
    result: dict[str, ResolvedFacet] = {}
    for axis in get_args(FacetAxis):
        distinct: dict[str, SeriesFacetRef] = {}
        n_with_axis = 0
        for facet_map in series_facet_maps:
            ref = facet_map.get(axis)
            if ref is not None:
                n_with_axis += 1
                distinct.setdefault(ref.ref, ref)
        if not distinct:
            continue
        basis = bound_axes.get(axis, "fallback")
        axis_request_basis = dict(request_basis) if axis == "unit" and request_basis else None
        every_series = n_with_axis == len(series_facet_maps)
        prices, stated_prices = unit_prices if axis == "unit" else (None, None)
        # A group missing this axis forces `per_series`, as distinct refs do.
        if len(distinct) == 1 and every_series:
            shared = next(iter(distinct.values()))
            result[axis] = ResolvedFacet(
                basis=basis,
                ref=shared.ref,
                label=shared.label,
                source=shared.source,
                data_commons=shared.data_commons,
                documentation=shared.documentation,
                currency=(
                    currency_of(shared.ref) if axis == "unit" and currency_of is not None else None
                ),
                account=(
                    provenance_account(get_index(), shared.ref) if axis == "provenance" else None
                ),
                prices=prices,
                stated_prices=stated_prices,
                request_basis=axis_request_basis,
            )
        else:
            result[axis] = ResolvedFacet(
                basis=basis,
                selection="per_series",
                refs=list(distinct) if axis == "unit" else None,
                prices=prices,
                stated_prices=stated_prices,
                request_basis=axis_request_basis,
            )
    return result


_PRICES_ORDER: tuple[PricesKind, ...] = ("current", "constant")

type FacetPrices = tuple[list[PricesKind] | None, list[PricesKind] | None]


def _facet_prices(
    served: Sequence[tuple[str | None, str | None]],
    *,
    prices_of: Callable[[str, str | None], UnitPrices | Literal["unread"] | None] | None,
    requested: PricesKind | None,
) -> FacetPrices:
    """Return `prices` and `stated_prices`, current before constant.

    A basis is in `stated_prices` only if none of its groups inferred it. Without a conversion
    request, both are None when `prices_of` is unavailable, a group has no unit, or a currency
    lookup failed.
    """
    if requested is not None:
        return [requested], [requested]
    if prices_of is None or any(unit is None for unit, _ in served):
        return None, None
    read = [
        unit_prices
        for unit, qualifier in dict.fromkeys(served)
        if unit is not None and (unit_prices := prices_of(unit, qualifier)) is not None
    ]
    if any(isinstance(unit_prices, str) for unit_prices in read):
        return None, None
    priced = [unit_prices for unit_prices in read if not isinstance(unit_prices, str)]
    bases = {unit_prices.prices for unit_prices in priced}
    inferred = {unit_prices.prices for unit_prices in priced if not unit_prices.stated}
    prices = [basis for basis in _PRICES_ORDER if basis in bases]
    return prices, [basis for basis in prices if basis not in inferred]


def _served_units(
    plan: ReadPlan | None,
    *,
    qualifier: str | None,
    member_facts: Mapping[str, MemberFacts] | None,
) -> list[tuple[str | None, str | None]]:
    if plan is None:
        return []
    if isinstance(plan, BulkPlan):
        served_ids = {candidate.facet_id: candidate for candidate in plan.served_facets}
        return [
            (served_ids[facet_id].unit, _member_qualifier(sv, qualifier, member_facts))
            for sv in plan.served_members
            for facet_id in plan.selected.get(sv, ())
            if facet_id in served_ids and served_ids[facet_id].by_sv.get(sv)
        ]
    return [
        (series.group[0].unit, _member_qualifier(series.stat_var, qualifier, member_facts))
        for series in plan.served
    ]


def _member_qualifier(
    sv: str, shape_qualifier: str | None, member_facts: Mapping[str, MemberFacts] | None
) -> str | None:
    """`sv`'s qualifier from its arcs or code index row, else the shape's `shape_qualifier`."""
    facts = (member_facts or {}).get(sv)
    if facts is not None:
        declared = facts.read_five_tuple().measurement_qualifier
        if declared is None and facts.constraints_known():
            declared = facts.read_constraints().get(PRICE_BASIS_AXIS)
        if declared is not None:
            return declared
    row = get_index().statvar_by_dcid(sv)
    if row is not None and row.measurement_qualifier is not None:
        return row.measurement_qualifier
    return shape_qualifier


def _currency_label(ref: str, labels: Mapping[str, str]) -> str:
    """A failed label read still names the currency and not the dcid tail."""
    if (label := labels.get(ref)) is not None:
        return label
    code = ref.removeprefix(CURRENCY_DCID_PREFIX)
    return CURRENCY_DISPLAY_NAMES.get(code, code)


def _requested_unit_ref(unit_request: IdentityUnitRequest) -> str | None:
    currency = unit_request.currency if isinstance(unit_request.currency, str) else None
    return currency_unit_ref(currency)


def answer_facet_dcids(plan: ReadPlan | None, unit_request: IdentityUnitRequest | None) -> set[str]:
    """The method and unit refs `answer_facets` labels, which grounding fetches in one batch."""
    dcids = {
        ref
        for facet in series_facets(plan)
        for ref in (facet.measurement_method, facet.unit)
        if ref is not None
    }
    if unit_request is not None and (ref := _requested_unit_ref(unit_request)) is not None:
        dcids.add(ref)
    return dcids


def _declared_bases(
    plan: ReadPlan | None, facets: Sequence[_AxisFacetCandidate]
) -> dict[str, FacetBasis]:
    if plan is None or not facets:
        return {}
    return {
        axis: "declared_default"
        for axis, policy in plan.declared_defaults.items()
        if all(candidate_facet_refs(f).get(axis) == policy.resolved_ref for f in facets)
    }


def asked_as_declared(facets: Mapping[str, ResolvedFacet]) -> dict[str, ResolvedFacet]:
    return {
        axis: facet.model_copy(update={"asked_as_declared": True}) if axis == "unit" else facet
        for axis, facet in facets.items()
    }


def answer_facets(
    plan: ReadPlan | None,
    labels: Mapping[str, str],
    *,
    bound_axes: Mapping[str, FacetBasis],
    request_basis: Mapping[str, FacetBasis] | None,
    unit_request: IdentityUnitRequest | None,
    currency_of: Callable[[str], str | None],
    prices_of: Callable[[str, str | None], UnitPrices | Literal["unread"] | None] | None = None,
    qualifier: str | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
) -> dict[str, ResolvedFacet]:
    """Build `Spec.resolved.facets` from the served plan, the same on first answers and resubmits.

    A converting `unit_request` reports the target currency, or no unit for a role currency.
    """
    converted = _requested_unit_ref(unit_request) if unit_request is not None else None
    facets = series_facets(plan)
    bound_axes = {**_declared_bases(plan, facets), **bound_axes}
    maps: list[dict[str, SeriesFacetRef]] = []
    for facet in facets:
        facet_map = _bulk_candidate_facet_map(facet, labels)
        if unit_request is not None:
            facet_map.pop("unit", None)
            if converted is not None:
                facet_map["unit"] = SeriesFacetRef(
                    ref=converted, label=_currency_label(converted, labels)
                )
        maps.append(facet_map)
    return _resolved_facets(
        maps,
        bound_axes,
        request_basis=request_basis,
        currency_of=currency_of,
        unit_prices=_facet_prices(
            _served_units(plan, qualifier=qualifier, member_facts=member_facts),
            prices_of=prices_of,
            requested=unit_request.prices if unit_request is not None else None,
        ),
    )


# A facet-bound response rebuilds every count, date and scope member from the narrowed plan, so they
# reflect the facets its observations do.


def facet_admitted(
    facet_filter: Mapping[str, FacetAxisFilter] | None, facet: _AxisFacetCandidate
) -> bool:
    """Whether every axis predicate of `facet_filter` admits `facet`.

    Coverage, headline, discovery and preview all narrow through here before they elect.
    """
    if not facet_filter:
        return True
    stub = (
        facet
        if isinstance(facet, Facet)
        else Facet(
            earliest_date=None,
            latest_date=None,
            obs_count=0,
            provenance_id=facet.provenance_id,
            measurement_method=facet.measurement_method,
            unit=facet.unit,
        )
    )
    return all(af.predicate(stub) for af in facet_filter.values())


def narrow_facets_to_filter(
    facets: list[Facet], facet_filter: Mapping[str, FacetAxisFilter] | None
) -> list[Facet]:
    if not facet_filter:
        return facets
    return [f for f in facets if facet_admitted(facet_filter, f)]


def narrow_facets_by_sv_to_filter(
    facets_by_sv: dict[str, list[Facet]] | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> dict[str, list[Facet]] | None:
    """Narrow each `StatVar`'s facets independently so its date range reflects the filter."""
    if facets_by_sv is None or not facet_filter:
        return facets_by_sv
    return {sv: narrow_facets_to_filter(fs, facet_filter) for sv, fs in facets_by_sv.items()}


def cluster_currency(
    stat_vars: Iterable[str], facets_by_sv: Mapping[str, Sequence[Facet]] | None
) -> str | None:
    """The currency of the one twin cluster containing all `stat_vars`, when facets report it beside
    others.

    IMF WEO GDP reports national currency beside US dollars and is World Bank GDP's twin in US
    dollars alone, so either serves US dollars whatever else is on the menu.
    """
    clusters = {CLUSTER_BY_MEMBER.get(dcid) for dcid in stat_vars}
    cluster = clusters.pop() if len(clusters) == 1 else None
    if cluster is None or cluster.currency is None:
        return None
    currency = cluster.currency
    units = {f.unit for facets in (facets_by_sv or {}).values() for f in facets if f.unit}
    if not any(nominal_currency(unit) == currency for unit in units) or all(
        nominal_currency(unit) == currency for unit in units
    ):
        return None
    return currency


def in_currency(facet: _AxisFacetCandidate, currency: str) -> bool:
    """A facet stating no unit does not report `currency`, as a resubmit of the binding admits only
    facets that do.
    """
    return facet.unit is not None and nominal_currency(facet.unit) == currency


@dataclass(frozen=True, slots=True)
class CurrencyHold:
    """A `UnitHold` limiting `stat_vars` to a twin cluster's `currency` while reading the part."""

    currency: str
    stat_vars: frozenset[str]

    @property
    def key(self) -> str:
        return f"currency:{self.currency}:{','.join(sorted(self.stat_vars))}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        return [facet for facet in facets if in_currency(facet, self.currency)]


def cluster_currency_filter(mat: Materialised) -> dict[str, FacetAxisFilter] | None:
    """The filter to a shared twin cluster's currency, so a resubmit gives the same facets.

    None also when the read already uses only that currency. Callers apply it only when the request
    has no unit binding.
    """
    currency = cluster_currency(mat.sv_dcids, mat.facets_by_sv)
    if currency is None:
        return None
    return currency_filter(currency)


def held_cluster_filter(mat: Materialised, held: str | None) -> dict[str, FacetAxisFilter] | None:
    """The unit filter for an answer in one twin cluster's currency.

    When the elected read already used `held`, the filter narrows nothing and only makes the
    identity bind it.
    """
    clusters = {CLUSTER_BY_MEMBER.get(dcid) for dcid in mat.sv_dcids}
    cluster = clusters.pop() if len(clusters) == 1 else None
    if held is not None and cluster is not None and cluster.currency == held:
        return currency_filter(held)
    return cluster_currency_filter(mat)


def currency_filter(currency: str) -> dict[str, FacetAxisFilter]:
    return {"unit": FacetAxisFilter(predicate=lambda f: in_currency(f, currency))}


def cluster_currency_binding(facets: Sequence[Facet]) -> IdentityFacetBinding:
    """The identity's unit binding lists the remaining facets' units, so a mint serves the same
    facets.
    """
    refs = sorted({f.unit for f in facets if f.unit is not None})
    return IdentityBindingValue(ref=refs[0]) if len(refs) == 1 else IdentityBindingSet(refs=refs)


def identity_unit_hold(
    binding: IdentityFacetBinding | None, *, stat_vars: Iterable[str]
) -> UnitHold | None:
    """The `UnitHold` for reads under an identity's unit `binding`, or None for other bindings.

    Raises `FacetBindingUnsupportedError` for the national-currency form on a role other than
    `observationAbout`, and a retryable `EngineInfraError` when no conversion catalogue is loaded.
    """
    held = frozenset(stat_vars)
    if isinstance(binding, IdentityBindingValue):
        return UnitRefHold(units=frozenset({binding.ref}), stat_vars=held)
    if isinstance(binding, IdentityBindingSet):
        return UnitRefHold(units=frozenset(binding.refs), stat_vars=held)
    if not isinstance(binding, IdentityFacetValueNationalCurrency):
        return None
    raise_if(unit_binding_unheld(binding))
    catalogue = current_conversion_catalogue()
    if catalogue is None or catalogue.national_currencies is None:
        raise EngineInfraError(
            "no conversion catalogue is loaded, so each place's national currency is unread"
        )
    return NationalCurrencyHold(
        codes={place: frozenset({code}) for place, code in catalogue.national_currencies.items()},
        stat_vars=held,
    )


def unit_binding_unheld(
    binding: IdentityFacetBinding | None,
) -> FacetBindingUnsupportedError | None:
    """The refusal of a national-currency binding on a role other than `observationAbout`.

    A Datasets mint serves the binding at its subject places alone.
    """
    if (
        not isinstance(binding, IdentityFacetValueNationalCurrency)
        or binding.national_currency.role == _SUBJECT_ROLE
    ):
        return None
    return FacetBindingUnsupportedError(
        "a national-currency unit binding serves a subject-only variable at its "
        f"{_SUBJECT_ROLE} places; this identity binds role "
        f"{binding.national_currency.role!r}",
        facet_pointer="/facets/unit",
    )


def national_currency_unservable(plan: ReadPlan | None) -> FacetBindingUnsupportedError | None:
    """The refusal of a national-currency answer whose read plan a mint would refuse.

    These are role-bearing reads, default place scopes and several variables. A mint counts resolved
    members before facet narrowing, so the plan's `members` are read even if filtering left fewer.
    """
    if plan is None:
        return None
    members = plan.members
    failed = [
        *([f"reads {len(members)} variables"] if len(members) > 1 else []),
        *(
            ["reads over a default place scope"]
            if isinstance(plan, PairPlan) and plan.scope
            else []
        ),
        *(
            ["binds roles beyond observationAbout"]
            if not isinstance(plan, PairPlan) or plan.roles is not None
            else []
        ),
    ]
    if not failed:
        return None
    return FacetBindingUnsupportedError(
        "a national-currency unit binding serves one subject-only variable at the places a "
        f"request names; this answer {_conjoined(failed)}",
        facet_pointer="/facets/unit",
    )


def _conjoined(clauses: Sequence[str]) -> str:
    return clauses[0] if len(clauses) == 1 else f"{', '.join(clauses[:-1])} and {clauses[-1]}"


@dataclass(frozen=True)
class FacetAdmission:
    """A request's facet filter: the axis predicates `axes` and the units elected per `StatVar`.

    A literal unit the identity binds and the national-currency form narrow at the read instead.
    """

    axes: Mapping[str, FacetAxisFilter] | None = None
    elected_units: Mapping[str, frozenset[str]] | None = None

    def __bool__(self) -> bool:
        return bool(self.axes) or self.elected_units is not None

    def admits(self, stat_var: str, facet: _AxisFacetCandidate) -> bool:
        if self.elected_units is not None and facet.unit not in self.elected_units.get(
            stat_var, frozenset()
        ):
            return False
        return facet_admitted(self.axes, facet)


@dataclass
class _TrackedAdmission:
    admission: FacetAdmission
    axes_narrowed: bool = False

    def __call__(self, stat_var: str, facet: _AxisFacetCandidate) -> bool:
        elected = self.admission.elected_units
        if elected is not None and facet.unit not in elected.get(stat_var, frozenset()):
            return False
        if facet_admitted(self.admission.axes, facet):
            return True
        self.axes_narrowed = True
        return False


@dataclass(frozen=True)
class FilteredAnswer:
    """An answer under a request's facet filter.

    `request` states the opt-in its window settled, and the answer reads it from here on.
    """

    coverage: Coverage
    headline: Headline | None
    plan: ReadPlan | None
    date_request: DateRequest | None


def cited_facets(plan: ReadPlan | None) -> list[Facet]:
    """The facets an answer cites: those its read plan serves.

    The sentence's source, `trace.resolved_sources` and coverage's source count all read this list.
    """
    return facets_served(plan) if plan is not None else []


def filter_answer(
    mat: Materialised,
    admission: FacetAdmission,
    *,
    date_request: DateRequest | None,
    coverage_index: CoverageIndex,
) -> FilteredAnswer:
    """Apply a request's facet filter once, before any election.

    The plan is marked `ReadPlan.request_filtered` when the axis predicates leave out a candidate
    the unit elections admit, since they elect over inputs the identity does not state. Unit
    elections leave it unmarked, because a resolve of the identity elects them again. A request
    whose words close its window settles its opt-in here, filtered or not.
    """
    if mat.read_plan is None:
        return FilteredAnswer(mat.coverage, mat.headline, None, date_request)
    if not admission or mat.coverage_form is None:
        if date_request is None or not date_request.reads_held:
            plan = with_held_runs(mat.read_plan, coverage_index=coverage_index)
            return FilteredAnswer(mat.coverage, mat.headline, plan, date_request)
        return plan_answer(
            mat, mat.read_plan, date_request=date_request, coverage_index=coverage_index
        )
    admits = _TrackedAdmission(admission)
    narrowed = mat.read_plan.narrowed(admits)
    if admits.axes_narrowed:
        narrowed = replace(narrowed, request_filtered=True)
    if admission.elected_units is not None:
        narrowed = narrowed.leaving_out(
            populated_members(mat.read_plan) - admission.elected_units.keys()
        )
    return plan_answer(mat, narrowed, date_request=date_request, coverage_index=coverage_index)


def plan_answer(
    mat: Materialised,
    plan: ReadPlan,
    *,
    date_request: DateRequest | None,
    coverage_index: CoverageIndex,
) -> FilteredAnswer:
    """The answer `plan` serves, with coverage and headline built as resolve built them.

    Excluded year runs are read here once, and later readers of the plan take them.
    """
    plan = with_held_runs(plan, coverage_index=coverage_index)
    plan, date_request = settled_opt_in(plan, date_request)
    if mat.coverage_form is None:
        return FilteredAnswer(mat.coverage, mat.headline, plan, date_request)
    return FilteredAnswer(
        coverage=answer_coverage(plan, mat.coverage_form),
        headline=answer_headline(plan, coverage_index, date_request=date_request),
        plan=plan,
        date_request=date_request,
    )


def with_held_runs(plan: ReadPlan, *, coverage_index: CoverageIndex) -> ReadPlan:
    return replace(plan, held_runs=held_runs(plan, coverage_index=coverage_index))


def settled_opt_in(
    plan: ReadPlan, date_request: DateRequest | None
) -> tuple[ReadPlan, DateRequest | None]:
    """State in `plan` and `date_request` the excluded-year opt-in their window needs.

    The opt-in joins the window's `include`, so its identity includes it. The plan was read under
    every kind the request may serve, so this preserves the read. A request that may serve no
    excluded year, such as a trailing span or `latest`, and a resubmitted range's posted opt-in,
    stay as they are. `plan` must already have its runs (`with_held_runs`).
    """
    if date_request is None or not date_request.reads_held:
        return plan, date_request
    window = date_request.window
    assert window is not None  # `DateRequest.reads_held` has a window
    if date_request.posted_opt_in:
        return opted_in(plan, window.opt_in), date_request
    assert plan.held_runs is not None  # `plan_answer` reads them first
    kinds = contained_kinds(window, plan.held_runs) & date_request.reads_held
    settled = replace(
        date_request, window=window.model_copy(update={"include": sorted(kinds) or None})
    )
    return opted_in(plan, kinds), settled


class FacetsBySvRequiredError(Exception):
    """`facets_by_sv` is None. Elected units are keyed by `StatVar`, which a flat facet list lacks."""


def narrow_by_elected_unit(
    facets_by_sv: dict[str, list[Facet]] | None,
    elected_units: Mapping[str, frozenset[str]],
) -> dict[str, list[Facet]]:
    """Narrow each `StatVar`'s facets to its elected units.

    A `StatVar` with no elected units keeps no facet. Raises `FacetsBySvRequiredError`.
    """
    if facets_by_sv is None:
        raise FacetsBySvRequiredError(
            "narrow_by_elected_unit requires facets_by_sv: elected_units is "
            "keyed by stat_var, and a flat facet list carries no stat_var of "
            "its own to narrow by."
        )
    return {
        sv: [f for f in facets if f.unit in elected_units.get(sv, frozenset())]
        for sv, facets in facets_by_sv.items()
    }
