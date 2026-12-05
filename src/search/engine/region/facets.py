"""Resolve facet metadata and apply a request's facet filter to an answer.

One matching rule (`facet_admitted`, and per `StatVar` `FacetAdmission`) decides which facets
a filter admits, over facets and role candidates alike. `filter_answer` applies it once,
before any election, and rebuilds coverage, the headline and the preview's read plan from
the admitted facets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal, Protocol, assert_never, get_args

from code_index.composites import provenance_account
from code_index.labels import PRICE_BASIS_AXIS, PricesKind
from code_index.shared import get_index
from materialise.errors import FacetBindingUnsupportedError
from materialise.facets import nominal_currency
from materialise.national_currency import NationalCurrencyHold
from origin_catalogue import UnitHold, UnitRefHold
from search.engine.clients.graph import Facet
from search.engine.errors import EngineInfraError
from search.engine.extract import DateRequest
from search.engine.region.equivalent_series import CLUSTER_BY_MEMBER
from search.engine.region.result import FacetAxisFilter
from search.engine.retrieval.coverage import (
    answer_coverage,
    answer_headline,
    citable_source_ids,
)
from search.engine.retrieval.elected_dataset import provenance_axis
from search.engine.retrieval.held_back import contained_kinds, held_runs
from search.engine.retrieval.read_plan import (
    BulkPlan,
    PairPlan,
    facets_served,
    opted_in,
    populated_members,
    series_facets,
)
from search.engine.unit.conversion_catalogue import current_conversion_catalogue
from search.engine.unit.lexicon import CURRENCY_DISPLAY_NAMES
from search.models import (
    Coverage,
    FacetAxis,
    FacetBasis,
    Headline,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityUnitRequest,
    ResolvedFacet,
    SeriesFacetRef,
)
from search.observations import CURRENCY_DCID_PREFIX, currency_unit_ref, series_facet_map

if TYPE_CHECKING:
    from search.engine.retrieval.member_facts import MemberFacts
    from search.engine.retrieval.read_plan import ReadPlan
    from search.engine.retrieval.retrieve import Materialised
    from search.engine.unit.refs import UnitPrices
    from series_coverage.index import CoverageIndex


_SUBJECT_ROLE: Final = "observationAbout"


def _facet_source_dcid(facet: Facet) -> str | None:
    """The facet's value on the provenance axis (`citable_source_ids`), which is the id of the
    declared dataset its provenance is a member of, or None when it declares no provenance."""
    dcids = citable_source_ids([facet])
    return dcids[0] if dcids else None


def binding_admits_value(
    binding: IdentityBindingValue | IdentityBindingSet | IdentityFacetValueAbsent,
    value: str | None,
) -> bool:
    """Whether a posted facet binding admits a facet whose axis value is `value`
    (`materialise.facet_axis_value`, `None` when the facet declares none).

    A ref admits an equal value and a set any member. A null ref admits a facet that
    declares no value on the axis. Materialise's `select_facet` matches a bound ref by the
    same equality, `None` included, so the facets a posted binding admits are the facets a
    pinned one serves.
    """
    if isinstance(binding, IdentityBindingSet):
        return value in binding.refs
    return value == binding.ref


class _AxisFacetCandidate(Protocol):
    """A facet's provenance, method and unit, read-only. Facets and bulk candidates satisfy
    it structurally."""

    @property
    def provenance_id(self) -> str | None: ...
    @property
    def measurement_method(self) -> str | None: ...
    @property
    def unit(self) -> str | None: ...


def candidate_facet_refs(candidate: _AxisFacetCandidate) -> dict[str, str]:
    """The axis refs `candidate` declares, in `FacetAxis` order, omitting an axis it leaves
    unset. The provenance ref is its provenance axis value (`elected_dataset.provenance_axis`),
    the declared dataset's id, as the rows a mint serves include it.

    `assert_never` makes a new `FacetAxis` value a type error and runtime assertion.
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
    """Build the sparse facet map of `candidate`'s axis refs (`candidate_facet_refs`). The
    provenance axis takes its label, source and Data Commons from the origin catalogue, else
    its label from `labels`. Other axes take `labels` (`search.observations.series_facet_map`).
    """
    return series_facet_map(candidate_facet_refs(candidate), labels)


def _resolved_facets(
    series_facet_maps: Sequence[Mapping[str, SeriesFacetRef]],
    bound_axes: Mapping[str, FacetBasis],
    *,
    request_basis: Mapping[str, FacetBasis] | None = None,
    currency_of: Callable[[str], str | None] | None = None,
    unit_prices: FacetPrices = (None, None),
) -> dict[str, ResolvedFacet]:
    """Aggregate per-series facets into `Spec.resolved.facets`.

    An axis is omitted when no series includes it. A shared ref on every series yields
    `ref` with the first-seen series' label, source, and Data Commons, and on the provenance
    axis the account its datasets declare (`code_index.composites.provenance_account`).
    Differing refs or a missing value on any series yield `selection="per_series"` without a
    ref or label, with `refs` on the unit axis listing the distinct units in series order. `bound_axes` supplies each axis's
    basis. Unbound axes use `fallback`. `request_basis` is copied to the unit axis only, and
    a shared unit takes its ISO 4217 code from `currency_of` (`unit.refs.unit_currency`).
    The unit axis states `unit_prices`, the price bases its series are in
    (`ResolvedFacet.prices`) and those the data states (`ResolvedFacet.stated_prices`),
    read per served series by `_facet_prices`. Keys follow `FacetAxis` order.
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
        # A included series lacking this axis entirely (n_with_axis short of
        # every series) forces the heterogeneous per_series branch below,
        # the same way a genuine second distinct ref would.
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
"""A unit facet's `prices` and `stated_prices`."""


def _facet_prices(
    served: Sequence[tuple[str | None, str | None]],
    *,
    prices_of: Callable[[str, str | None], UnitPrices | Literal["unread"] | None] | None,
    requested: PricesKind | None,
) -> FacetPrices:
    """The price bases a unit axis states (`ResolvedFacet.prices`) and the ones among them
    the data states (`ResolvedFacet.stated_prices`), current before constant, over
    `served`, each served series' unit and its `StatVar`'s `measurementQualifier`:
    `requested`, a converting unit request's prices, which the request states, else each
    series' `prices_of` read of its unit under its qualifier, so one unit under statistical variables
    in both bases states both. A basis is stated where every series in it states it. Both
    None where `prices_of` is missing or, with no request, some series has no unit or
    a unit's currency read failed (`unit.refs.PRICES_UNREAD`), since whether it is money
    is then unknown."""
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
    """Each series `plan` serves as its unit and its `StatVar`'s `measurementQualifier`
    (`_member_qualifier`): in bulk each `StatVar` under each facet the group's selection
    serves it (`BulkPlan.served_facets`), else each served series' lead facet."""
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
    """The `measurementQualifier` of `StatVar` `sv`: the one its fetched arcs or code index
    row declare (`member_facts`), as a five-tuple member or as a constraint on the price
    basis axis, else its code index row's, else the shape's `shape_qualifier`. A family
    walked from the graph and missing from the code index reads its members' arcs."""
    facts = (member_facts or {}).get(sv)
    if facts is not None:
        declared = facts.read_five_tuple().meas_qual_dcid
        if declared is None and facts.constraints_known():
            declared = facts.read_constraints().get(PRICE_BASIS_AXIS)
        if declared is not None:
            return declared
    row = get_index().statvar_by_dcid(sv)
    if row is not None and row.measurement_qualifier is not None:
        return row.measurement_qualifier
    return shape_qualifier


def _currency_label(ref: str, labels: Mapping[str, str]) -> str:
    """`ref`'s graph name from `labels`, else its ISO code's display name in the unit lexicon,
    else the code itself, so a failed label read still names the currency and not the dcid
    tail."""
    if (label := labels.get(ref)) is not None:
        return label
    code = ref.removeprefix(CURRENCY_DCID_PREFIX)
    return CURRENCY_DISPLAY_NAMES.get(code, code)


def _requested_unit_ref(unit_request: IdentityUnitRequest) -> str | None:
    """`currency_unit_ref` for an identity unit request. A role object names no ref."""
    currency = unit_request.currency if isinstance(unit_request.currency, str) else None
    return currency_unit_ref(currency)


def answer_facet_dcids(plan: ReadPlan | None, unit_request: IdentityUnitRequest | None) -> set[str]:
    """The method and unit refs `answer_facets` labels: those of the facets `plan` serves,
    and with `unit_request` the currency it converts to. Grounding adds them to its one label
    batch, so `answer_facets` does not make any request of its own."""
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
    """`declared_default` for each axis whose declared default (`ReadPlan.declared_defaults`)
    every one of `facets`, the facets `plan` serves, includes."""
    if plan is None or not facets:
        return {}
    return {
        axis: "declared_default"
        for axis, policy in plan.declared_defaults.items()
        if all(candidate_facet_refs(f).get(axis) == policy.resolved_ref for f in facets)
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
    """`Spec.resolved.facets` for an answer: the facets its read plan serves, aggregated
    across its series (`_resolved_facets`). Every answer builds them here at grounding, on a
    first answer and on a resubmit, whether or not its preview is read, so the preview
    setting never changes them.

    `unit_request` is the request a preview converts per elected unit
    (`observations.fetch._fetch_pair_observations`'s elected mode), None otherwise. Its
    series report the currency it converts to (`currency_unit_ref`), which a natively
    served series already includes, and no unit for a role currency. Labels come from
    `labels`, the grounding batch `answer_facet_dcids` fills, and provenance from the origin
    catalogue first (`_bulk_candidate_facet_map`). A converted currency the batch did not
    label takes its display name (`_currency_label`). A unit served by every series takes
    the ISO 4217 code `currency_of` (`unit.refs.unit_currency`) names for it. An axis whose
    declared default every series serves (`ReadPlan.declared_defaults`) and that
    `bound_axes` leaves out takes the basis `declared_default`. The unit axis states its
    price bases and those the data states (`_facet_prices`): `unit_request`'s prices, else
    each served series' unit read by `prices_of` (`unit.refs.unit_prices`) under its own
    `StatVar`'s `measurementQualifier` (`_member_qualifier`: the member's arcs or code index
    row in `member_facts`, else the code index, else the shape's `qualifier`), unstated
    with no `prices_of`."""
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


# ---------------------------------------------------------------------------
# A request's facet filter narrows the read plan, and every count, date and scope member in
# a facet-bound response is rebuilt from the narrowed plan, so it reflects the facets its
# observations do.
# ---------------------------------------------------------------------------


def facet_admitted(
    facet_filter: Mapping[str, FacetAxisFilter] | None, facet: _AxisFacetCandidate
) -> bool:
    """The request's facet matching rule: whether every axis predicate of `facet_filter`
    admits `facet`'s provenance, method and unit. Each predicate tests one axis value
    through `resubmit_request._facet_binding_admits`. Coverage, the headline, discovery and
    the preview all narrow their candidates through here before they elect."""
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


def facet_candidate_filter(
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> Callable[[Facet], bool] | None:
    """`facet_admitted` as a materialise `candidate_filter`, or None with no filter."""
    if not facet_filter:
        return None
    return lambda facet: facet_admitted(facet_filter, facet)


def narrow_facets_to_filter(
    facets: list[Facet], facet_filter: Mapping[str, FacetAxisFilter] | None
) -> list[Facet]:
    """Keep facets `facet_admitted` admits. Return the input unchanged with no filter."""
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
    """The currency an answer over `stat_vars` narrows to: that of the one twin cluster
    holding them all and naming a currency (`equivalent_series.CLUSTER_BY_MEMBER`), when
    `facets_by_sv` report it beside others. IMF WEO GDP reports national currency beside US
    dollars and is World Bank GDP's twin in US dollars alone, so either serves US dollars
    whatever else is on the menu. None for every other answer."""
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
    """Whether `facet` reports `currency` (`nominal_currency`). A facet stating no unit does
    not, as the identity binds the currency (`cluster_currency_binding`) and a resubmit of it
    admits only facets reporting that currency."""
    return facet.unit is not None and nominal_currency(facet.unit) == currency


@dataclass(frozen=True, slots=True)
class CurrencyHold:
    """A unit hold (`origin_catalogue.unit_hold.UnitHold`) keeping the facets of `stat_vars`
    that report `currency` (`in_currency`): a twin cluster's currency (`cluster_currency`)
    over the cluster's members, held while the part's answer is read
    (`phase_place_materialise._cluster_hold`)."""

    currency: str
    stat_vars: frozenset[str]

    @property
    def key(self) -> str:
        return f"currency:{self.currency}:{','.join(sorted(self.stat_vars))}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        return [facet for facet in facets if in_currency(facet, self.currency)]


def cluster_currency_filter(mat: Materialised) -> dict[str, FacetAxisFilter] | None:
    """The unit filter of an answer read with no cluster hold whose statistical variables all belong to
    one twin cluster naming a currency, when its facets report that currency beside others
    (`cluster_currency`): it keeps the facets in that currency alone, so the answer serves
    what its resubmit serves. None for every other answer, and for one read under the
    cluster's hold, whose facets all report it. A request that binds a unit decides the
    facets instead, so callers apply this only when none does."""
    currency = cluster_currency(mat.sv_dcids, mat.facets_by_sv)
    if currency is None:
        return None
    return currency_filter(currency)


def held_cluster_filter(mat: Materialised, held: str | None) -> dict[str, FacetAxisFilter] | None:
    """The unit filter of an answer whose statistical variables all belong to one twin cluster naming the
    currency `held`, the one the part's elected read held (`ResolveState.cluster_currency`):
    its facets already report only that currency, so the filter narrows nothing and marks
    the answer as one whose identity binds it (`cluster_currency_binding`). Otherwise the
    answer's cluster filter (`cluster_currency_filter`)."""
    clusters = {CLUSTER_BY_MEMBER.get(dcid) for dcid in mat.sv_dcids}
    cluster = clusters.pop() if len(clusters) == 1 else None
    if held is not None and cluster is not None and cluster.currency == held:
        return currency_filter(held)
    return cluster_currency_filter(mat)


def currency_filter(currency: str) -> dict[str, FacetAxisFilter]:
    """The unit filter keeping the facets that report `currency` (`in_currency`)."""
    return {"unit": FacetAxisFilter(predicate=lambda f: in_currency(f, currency))}


def cluster_currency_binding(facets: Sequence[Facet]) -> IdentityFacetBinding:
    """The identity's unit binding for an answer narrowed to its cluster's currency
    (`cluster_currency_filter`). It has the unit refs of its remaining facets, so a mint of
    the Spec serves the same facets."""
    refs = sorted({f.unit for f in facets if f.unit is not None})
    return IdentityBindingValue(ref=refs[0]) if len(refs) == 1 else IdentityBindingSet(refs=refs)


def identity_unit_hold(
    binding: IdentityFacetBinding | None, *, stat_vars: Iterable[str]
) -> UnitHold | None:
    """The unit have every read of an answer over `stat_vars` whose identity binds `binding`
    as its unit admits their facets under (`origin_catalogue.unit_held_reads`): a literal
    unit ref, or a set of them, keeps those units (`UnitRefHold`), and the national-currency
    form keeps each place's facets in the one currency the loaded conversion catalogue
    names for it (`NationalCurrencyHold`, `ConversionCatalogue.national_currencies`), as a
    Datasets mint of the binding keeps them. Any other `StatVar` read under the hold keeps
    every facet. None for any other binding (a null ref, a conversion request) or none.

    Raises `FacetBindingUnsupportedError` for the national-currency form on a role other
    than `observationAbout` (`unit_binding_unheld`), and a retryable `EngineInfraError` for
    it with no conversion catalogue loaded."""
    held = frozenset(stat_vars)
    if isinstance(binding, IdentityBindingValue):
        return UnitRefHold(units=frozenset({binding.ref}), stat_vars=held)
    if isinstance(binding, IdentityBindingSet):
        return UnitRefHold(units=frozenset(binding.refs), stat_vars=held)
    if not isinstance(binding, IdentityFacetValueNationalCurrency):
        return None
    if (refusal := unit_binding_unheld(binding)) is not None:
        raise refusal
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
    """The refusal of a national-currency unit binding on a role other than
    `observationAbout`: a hold keeps each place's facets in that place's currency, and a
    Datasets mint serves the binding at its subject places alone
    (`materialise.national_currency.narrow_to_currencies`). None for any other binding."""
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
    """The refusal of an answer whose unit binds each place's national currency and whose
    read plan the binding cannot serve, as a mint refuses a group binding it
    (`materialise.pipeline`): a role-bearing read, one over a default place scope, or one
    resolving to several variables. A mint counts the definition's resolved members before
    any facet narrows them, so a plan reads every member it was built over (`members`),
    held facets or not. None for a plan the binding serves, or no plan."""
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
    """`clauses` joined by commas and a final "and"."""
    return clauses[0] if len(clauses) == 1 else f"{', '.join(clauses[:-1])} and {clauses[-1]}"


@dataclass(frozen=True)
class FacetAdmission:
    """A request's facet filter as one rule over a facet's provenance, method and unit: the
    axis predicates `axes` (`facet_admitted`), and per `StatVar` the units `elected_units`
    names when a unit request was elected per `StatVar`. A literal unit the identity binds and
    the national-currency form narrow at the read instead (`identity_unit_hold`)."""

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
    """`admission.admits`, noting whether its axis predicates left out a candidate its unit
    elections admit (`axes_narrowed`)."""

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
    """An answer under a request's facet filter: the preview's read plan narrowed by the
    filter, the coverage and headline that plan states, and the request it answers, stating
    the opt-in its window settled (`plan_answer`), which the answer reads from here on.
    Grounding cites the plan's served facets (`cited_facets`)."""

    coverage: Coverage
    headline: Headline | None
    plan: ReadPlan | None
    date_request: DateRequest | None


def cited_facets(plan: ReadPlan | None) -> list[Facet]:
    """The facets an answer cites: the ones its read plan serves (`read_plan.facets_served`).

    Grounding names the sentence's source and `trace.resolved_sources` from them
    (`grounding._ground_answer`), and coverage counts its sources from the same list. A
    provenance holding data only outside the years read, or one the plan did not elect, is
    absent from all three, on a first answer and on a resubmit alike. An answer with no
    plan reads no facet and cites none."""
    return facets_served(plan) if plan is not None else []


def filter_answer(
    mat: Materialised,
    admission: FacetAdmission,
    *,
    date_request: DateRequest | None,
    coverage_index: CoverageIndex,
) -> FilteredAnswer:
    """Apply a request's facet filter once, before any election: the read plan narrows to the
    facets `admission` admits (`ReadPlan.narrowed`), and coverage and the headline are built
    from the narrowed plan as resolve built them from the unfiltered one
    (`coverage.answer_coverage`, `coverage.answer_headline`). The preview dispatch reads the
    narrowed plan. A unit decision elects a unit only for the members its group serves
    (`elected_units`), so the members with data that it elects none for are left out, and
    the narrowed plan names them (`ReadPlan.leaving_out`). With no filter, or an answer that
    read no facets, the answer is unchanged. A place the filter leaves without a
    series serves nothing, and the answer names it (`read_plan.unserved_entities`).

    The narrowed plan is marked `ReadPlan.request_filtered` when the axis predicates
    (`FacetAdmission.axes`) leave out a candidate the unit elections admit. A twin cluster's
    currency and a literal unit filter do, and each elects over inputs the answer's identity
    does not state. The unit elections (`elected_units`) leave it unmarked. They decide the
    identity's unit request (`identity.facets["unit"]`) over the members, years,
    coverage and probes a resolve of the identity reads, so that resolve elects them again.

    A request whose words close its window settles its opt-in here, filtered or not
    (`plan_answer`).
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
    """The answer `plan` serves: its coverage stated in `mat`'s form and its headline, built
    from the plan as resolve built them (`coverage.answer_coverage`,
    `coverage.answer_headline`), under the request with its opt-in settled
    (`settled_opt_in`). The plan has the runs of excluded years its sources hold, read
    here once for the answer (`with_held_runs`), which every later reader of the plan
    takes (`held_back.plan_runs`). A carrier with no coverage form keeps its coverage
    and headline."""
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
    """`plan` holding the runs of excluded years its sources hold (`ReadPlan.held_runs`),
    read for it (`held_back.held_runs`)."""
    return replace(plan, held_runs=held_runs(plan, coverage_index=coverage_index))


def settled_opt_in(
    plan: ReadPlan, date_request: DateRequest | None
) -> tuple[ReadPlan, DateRequest | None]:
    """`plan` and `date_request` stating the opt-in their window needs: the kinds the
    request may serve (`DateRequest.reads_held`) that a excluded run of the plan's sources
    has a year of inside the window (`held_back.contained_kinds`). The window states them
    as its `include`, so its identity includes them, and the plan states them as its range's
    (`read_plan.opted_in`). The plan was read under every kind the request may serve
    (`DateRequest.read`), and a kind the window has no year of serves nothing in it, so
    its reads stand. Runs are stated whatever the window, so this holds for any window the
    plan is read over, a narrowed one included. A request that may serve no excluded year,
    such as a trailing span or `latest`, keeps both as they are. A resubmitted range's
    posted opt-in stands as posted (`DateRequest.posted_opt_in`), which the plan states.
    `plan` has its runs (`with_held_runs`)."""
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
    """Raised when `facets_by_sv` is None. Elected units are keyed by `StatVar`."""


def narrow_by_elected_unit(
    facets_by_sv: dict[str, list[Facet]] | None,
    elected_units: Mapping[str, frozenset[str]],
) -> dict[str, list[Facet]]:
    """Narrow each `StatVar`'s facets to its elected units, so one `StatVar`'s elected
    units never apply to another's.

    A `StatVar` absent from `elected_units`, or present with an empty set, does not keep any facet.
    `facets_by_sv=None` raises `FacetsBySvRequiredError` because a flat facet list lacks
    `StatVar` keys.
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
