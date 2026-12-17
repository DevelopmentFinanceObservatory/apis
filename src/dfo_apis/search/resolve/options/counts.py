from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.shape import ShapeDraft, role_names_by_axis
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    SeriesRows,
    ServedSeries,
    ServedSeriesRows,
    members_by_value,
    shape_query,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import OPTION_COVERAGE_PROBE_FAILED
from dfo_apis.search.models.spec.options import EntityOptions, SlotOption, SlotOptions
from dfo_apis.search.models.terms.entity import Entity
from dfo_apis.search.models.terms.grammar import GraphRef, Slot, SlotValue, TimeWindow
from dfo_apis.search.models.terms.identity import IdentityFacetValueNationalCurrency
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.resolve.records.facet_probe import FacetPins, FacetProbe
from dfo_apis.search.resolve.records.spec.spec_parts import RoleAxisFactInput
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.download import series_rows
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.role_scope import open_role_axis_members
from dfo_apis.search.retrieval.plans.elected_dataset import NO_DATASETS, ElectedDatasets, published
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan, ReadPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanYears, opt_in
from dfo_apis.search.retrieval.plans.read_plan import (
    minimal_constraint_svs,
    points_in_years,
    served_role_entities,
)
from dfo_apis.search.retrieval.units.conversion import (
    CountConversion,
    CountedConversion,
    counted_exact,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInfraError, GraphInfraError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import unit_lifted_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import eligible_datasets, index_decides
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.statvar_members.role_elections import covers_role_keys
from dfo_data_tools.materialise.facets.candidates import role_bearing_facet_candidates_of
from dfo_data_tools.materialise.facets.facets import currency_native_matches
from dfo_data_tools.materialise.reads.enrichment import read_party_kinds
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

logger = logging.getLogger(__name__)


def role_axis_facts_for_materialised(
    mat: Materialised, *, shape: ShapeDraft, plan: ReadPlan | None
) -> list[RoleAxisFactInput]:
    """Return one fact per open directional role axis, reusing `mat`'s resolved populations.

    An open origin uses `open_origin_dcids`. Discovered scope supplies its axis and members.
    When both axes are open, the companion population comes from `role_index_by_sv`.
    Use the population the answer's `plan` serves on the role (`read_plan.served_role_entities`)
    so the count reflects the parties served by the plan. The resolver can include parties
    outside the plan's observations. Use its population if there is no plan or the shape
    declares no role on the axis. Unknown role-index data yields
    `member_dcids=None`. A known empty population is an empty set. Returns `[]` when no
    role axis is open. These facts do not add any SDMX reads and feed both the resolved spec and
    entity options.
    """
    role_names = role_names_by_axis(shape)

    def fact(axis: RoleAxis, population: frozenset[str] | None) -> RoleAxisFactInput:
        role_name = role_names.get(axis)
        if plan is not None and population is not None and role_name is not None:
            population = served_role_entities(plan, role_name)
        return RoleAxisFactInput(role=axis, member_dcids=population)

    if mat.open_origin_dcids is not None:
        return [fact("origin", mat.open_origin_dcids)]
    if mat.discovered_scope is None:
        return []
    facts: list[RoleAxisFactInput] = []
    discovered_axis = mat.discovered_scope.axis
    if discovered_axis in ("origin", "destination"):
        # Materialised.discovered_scope exists only for role-bearing resolves. This check
        # narrows its EntityRoleKey to the two accepted axes.
        facts.append(fact(discovered_axis, frozenset(mat.discovered_scope.member_dcids)))
    companion_axis = mat.also_defaulted_axis
    if companion_axis is not None:
        companion_dcids: frozenset[str] | None = None
        if mat.role_index_by_sv is not None:
            companion_role_name = role_names.get(companion_axis)
            if companion_role_name is not None:
                companion_dcids = open_role_axis_members(
                    mat.role_index_by_sv, role_name=companion_role_name, svs=mat.sv_dcids
                )
        facts.append(fact(companion_axis, companion_dcids))
    return facts


def _entity_options_from_facts(role_axis_facts: Sequence[RoleAxisFactInput]) -> list[EntityOptions]:
    """Build one unlabeled entry per open axis without a graph call.

    Each entry has `entity_ref=None`. Known members use their dcids as labels. Unknown
    membership (`member_dcids=None`) yields empty options with `truncated=True`.
    """
    result: list[EntityOptions] = []
    for fact in role_axis_facts:
        if fact.member_dcids is None:
            result.append(
                EntityOptions(
                    entity_ref=None, role=fact.role, options=[], truncated=True, source="observed"
                )
            )
            continue
        ranked = sorted(fact.member_dcids)
        truncated = len(ranked) > settings().max_options
        options = [
            SlotOption(value=SlotValue(ref=GraphRef(ref=dcid, label=dcid), value_kind="entity"))
            for dcid in ranked[: settings().max_options]
        ]
        result.append(
            EntityOptions(
                entity_ref=None,
                role=fact.role,
                options=options,
                truncated=truncated,
                source="observed",
            )
        )
    return result


def _entity_options_count_only(
    role_axis_facts: Sequence[RoleAxisFactInput],
) -> list[EntityOptions]:
    """Return empty option lists and mark withheld or unknown membership as truncated.

    A known empty population is complete and has `truncated=False`. Axis facts and member
    counts stay available on `ResolvedSpec.role_axis_facts`.
    """
    return [
        EntityOptions(
            entity_ref=None,
            role=fact.role,
            options=[],
            truncated=not (fact.member_dcids is not None and len(fact.member_dcids) == 0),
            source="observed",
        )
        for fact in role_axis_facts
    ]


def _enrich_entity_options(
    entity_options: list[EntityOptions],
    *,
    graph: EngineGraphClient,
    sv_dcids: Iterable[str],
) -> list[EntityOptions]:
    """Resolve member labels in one batch, using the dcid when a label lookup misses, and give
    each member the party kind the code index lists for it on its axis in the datasets that
    publish the Spec's member statistical variables `sv_dcids` (`dfo_data_tools.materialise.reads.enrichment.read_party_kinds`).
    Without such a dataset every dataset is read, where a party whose kind differs between
    datasets has none.

    Membership and counts come from the materialised result, so only labels require a read.
    """
    all_dcids = sorted(
        {o.value.ref.ref for eo in entity_options for o in eo.options if o.value.ref is not None}
    )
    labels = graph.node_labels_batch(all_dcids) if all_dcids else {}
    index = get_index()
    kinds = read_party_kinds(
        (
            (eo.role, o.value.ref.ref)
            for eo in entity_options
            for o in eo.options
            if o.value.ref is not None
        ),
        parties=index.parties,
        datasets=index.statvar_provenances(sv_dcids),
    )
    return [
        eo.model_copy(
            update={
                "options": [
                    SlotOption(
                        value=SlotValue(
                            ref=GraphRef(
                                ref=o.value.ref.ref,
                                label=labels.get(o.value.ref.ref, o.value.ref.ref),
                            ),
                            value_kind="entity",
                        ),
                        party_kind=kinds.get((eo.role, o.value.ref.ref)),
                    )
                    for o in eo.options
                    if o.value.ref is not None
                ]
            }
        )
        for eo in entity_options
    ]


class _FacetSource(NamedTuple):
    """A coverage facet's provenance, the field an elected dataset's test reads."""

    provenance_id: str | None


def _plan_series(
    plan: PairPlan, *, facets_pinned: bool, conversion: CountConversion
) -> Mapping[str, ServedSeriesRows]:
    """Group the plan's served observations by `StatVar` and count each group's rows
    in the years `conversion` keeps (`download.series_rows`). Treat counts as upper
    bounds under `facets_pinned`. Otherwise use the download's exactness rule
    (`unit.conversion.counted_exact`)."""
    counted = conversion if isinstance(conversion, CountedConversion) else None
    found: dict[str, dict[ServedSeries, SeriesRows]] = {}
    for s in plan.served:
        kept = counted.kept_years(dict(s.role_tuple)) if counted is not None else None
        rows, exact = series_rows(s, plan.years, kept)
        if rows:
            found.setdefault(s.stat_var, {})[s.key] = SeriesRows(
                rows=rows,
                exact=counted_exact(
                    exact and not facets_pinned, conversion, units=(f.unit for f in s.group)
                ),
            )
    return found


@dataclass(frozen=True)
class _PickPopulation:
    """The members a pick of some slot's options reads from, before antichain reduction,
    and their constraints."""

    members: Mapping[str, MemberFacts]
    constraints: Mapping[str, Mapping[str, str]]

    def picks(self, prop: str, values: Sequence[str]) -> dict[str, list[str]]:
        """For each of `values`, the members a pick of it on `prop` reads: those including it
        or a descendant, reduced to their antichain-minimal members as a mint reduces the
        family that pick resolves."""
        admitted = members_by_value({sv: c.get(prop) for sv, c in self.constraints.items()}, values)
        return {
            value: minimal_constraint_svs(svs, {sv: self.constraints[sv] for sv in svs})
            for value, svs in admitted.items()
        }


type _PickGroup = tuple[Literal["elected", "population"], str | None]
"""The members a pick is counted over (`option_axis_facts`): those of the dataset its
election serves, by provenance, or those of the population it is drawn from, by the bound
property it leaves open, None for the answer's own."""


class _IndexPick(NamedTuple):
    """The members a pick of one option reads where the code index decides the picks, and
    the dataset its election serves them from."""

    dataset: str | None
    members: dict[str, MemberFacts]
    """The antichain-minimal members of the family the pick elects, in pick order."""


def _options_may_elect_elsewhere(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> bool:
    """Whether a pick of an option of an answer over `shape` under `bindings` may elect a
    dataset other than the answer's: the code index decides the family and more than one
    dataset is eligible for it (`dfo_data_tools.indexes.code_index.views.members.eligible_datasets`). The answer's plan
    has only its dataset's observations, so it cannot count such an option."""
    query = shape_query(shape, bindings, ())
    index = get_index()
    return index_decides(index, query) and len(eligible_datasets(index, query)) > 1


def _pick_series(
    served: Mapping[str, ServedSeriesRows], members: Sequence[str]
) -> ServedSeriesRows:
    """The served observation groups for a pick of `members`."""
    return {key: rows for sv in members for key, rows in served.get(sv, {}).items()}


def _serving_open_keys(
    facts: Mapping[str, MemberFacts], members: Sequence[str], open_keys: frozenset[str]
) -> list[str]:
    """The members a pick reading `members` counts under an answer leaving `open_keys`
    open: all of them when each declares a role on every open key (`covers_role_keys`),
    else none. A pick whose elected members leave an open axis undeclared serves the
    total, and its resubmit, which inherits the answer's `open_roles`, refuses
    `open_role_unavailable`, so its option gets a zero count."""
    if not open_keys:
        return list(members)
    if all(covers_role_keys(facts[sv].read_declared_roles(), open_keys) for sv in members):
        return list(members)
    return []


def _drifted(
    fact: OptionServedFact,
    picks: Mapping[str, Sequence[str]],
    *,
    current: Sequence[str] | None,
    shape_id: str,
) -> bool:
    """Whether `fact` counts zero for every option while members include some
    of them (`picks`), logged as a warning. A definite answer serves its bound slot's
    `current` values or, for an unbound slot, the family its options partition. `current`
    has the bound values as `CodeIndex.expansion` widens them
    (`bound_values_from_bindings`): with their descendants in a system declared
    `disjoint_from_children`, and alone in one whose parent is the total of its children
    (`dac1AidType`, `dac2aAidType`). An empty count is the coverage index disagreeing with
    the members, which would hide the dimension from the reader, when the slot is unbound
    or an option overlaps the current values: it lies under one of them, as the current
    value itself or a child does, or one lies under it, as under the parent. A bound root's
    menu of the other roots alone may count
    zero throughout, as may a menu none of whose options any member includes; each serves
    nothing and is dropped."""
    if any(fact.served.values()) or not any(picks.values()):
        return False
    if current is not None:
        index = get_index()
        bound = set(current)
        below = {d for value in current for d in index.descendants(value)}
        if not any(
            option in below or bound.intersection(index.descendants(option)) for option in picks
        ):
            return False
    logger.warning(
        "option counting found no served series for any option of %r on shape_id=%r; "
        "leaving the menu to the coverage probe",
        fact.property,
        shape_id,
    )
    return True


def _plan_facts(
    properties: Sequence[str],
    menus: Mapping[str, Sequence[str]],
    *,
    plan: PairPlan,
    member_facts: Mapping[str, MemberFacts],
    facets_pinned: bool,
    conversion: CountConversion,
) -> tuple[OptionServedFact, ...]:
    """Count served groups whose variables declare each option in `properties`. Skip a
    property that none of the served variables declares (`option_axis_facts`)."""
    served = _plan_series(plan, facets_pinned=facets_pinned, conversion=conversion)
    constraints = {sv: m.read_constraints() for sv, m in member_facts.items() if sv in served}
    facts: list[OptionServedFact] = []
    for prop in properties:
        values = {sv: c.get(prop) for sv, c in constraints.items()}
        # Served statistical variables none of which declares the slot are its family total, and an
        # option binds a part the answer does not read: they cannot count it.
        if all(value is None for value in values.values()):
            continue
        admitted = members_by_value(values, menus[prop])
        facts.append(
            OptionServedFact(
                property=prop,
                served={value: _pick_series(served, svs) for value, svs in admitted.items()},
            )
        )
    return tuple(facts)


def _current_values(slots: Sequence[Slot]) -> dict[str, frozenset[str]]:
    """Each bound slot's property and the value dcids it is bound to."""
    current: dict[str, frozenset[str]] = {}
    for slot in slots:
        if slot.key.property is None:
            continue
        binding = slot.binding
        if binding.kind == "value":
            refs = [binding.value.ref]
        elif binding.kind == "set":
            refs = [v.ref for v in binding.values]
        else:
            continue
        current[slot.key.property.ref] = frozenset(r.ref for r in refs if r is not None)
    return current


def count_slot_options(
    slot_options: Sequence[SlotOptions],
    facts: Sequence[OptionServedFact],
    slots: Sequence[Slot],
) -> list[SlotOptions]:
    """Count each slot menu `facts` covers and drop the options it would serve nothing for.

    Every producer of slot menus passes its menus through here before the Spec is built, and
    the coverage probe and trailing `slot_options` events start from the result, so an
    option dropped here reaches none of them. An option's `served_rows` and
    `served_rows_exact` are the rows its slot's fact says a pick of it would serve
    (`OptionServedFact.rows`). The current value of a bound slot in `slots` stays whatever
    its count. A menu no fact covers is returned as given, uncounted; a menu left with no
    option is dropped.
    """
    by_property = {fact.property: fact for fact in facts}
    current = _current_values(slots)
    counted: list[SlotOptions] = []
    for so in slot_options:
        fact = by_property.get(so.key.property.ref) if so.key.property is not None else None
        if fact is None:
            counted.append(so)
            continue
        kept = current.get(fact.property, frozenset())
        options: list[SlotOption] = []
        for o in so.options:
            if o.value.ref is None:
                options.append(o)
                continue
            found = fact.rows(o.value.ref.ref)
            if found.rows or o.value.ref.ref in kept:
                options.append(
                    o.model_copy(
                        update={"served_rows": found.rows, "served_rows_exact": found.exact}
                    )
                )
        if options:
            counted.append(so.model_copy(update={"options": options}))
    return counted


class CountedSlotOptions(NamedTuple):
    """An answer's counted slot menus and the facts they were counted from, which a
    same-shape merge unions to count the merged menus (`RegionResult.option_axis_facts`)."""

    options: list[SlotOptions]
    facts: tuple[OptionServedFact, ...]


def _uncounted(so: SlotOptions) -> bool:
    """Whether no option of `so` includes served rows, so the coverage probe counts it."""
    return all(o.served_rows is None for o in so.options)


def _counted_from_probe(so: SlotOptions, kept: frozenset[str]) -> SlotOptions:
    """`so` after the coverage probe: each option the probe counted dropped when it serves
    nothing, unless it is the slot's current value (`kept`). An option the probe could not
    count does not keep any count."""
    return so.model_copy(
        update={
            "options": [
                o
                for o in so.options
                if o.served_rows != 0 or (o.value.ref is not None and o.value.ref.ref in kept)
            ]
        }
    )


def _build_and_enrich_entity_options(
    shape_draft: ShapeDraft,
    role_entities: Mapping[str, list[str]],
    entities: list[Entity],
    sv_dcids: list[str],
    *,
    date_request: DateRequest | None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    include_option_coverage: bool,
    role_axis_facts: Sequence[RoleAxisFactInput] = (),
    place_dcids: list[str] | None = None,
) -> tuple[list[EntityOptions], list[EntityOptions], Warning | None]:
    """Build open-role options and return raw options, response options, and an optional warning.

    Raw options retain known dcids with dcid labels for streamed probes. Coverage enables real
    labels in response options. Disabled coverage returns empty response lists, while role facts
    and counts are available on `ResolvedSpec`. A label lookup failure returns raw options with
    `OPTION_COVERAGE_PROBE_FAILED`. Empty facts return two empty lists and no warning.
    The shared call signature includes `role_entities` and `entities`. Confirmed populations
    come from `role_axis_facts`, and their party kinds from the datasets of `sv_dcids`.
    """
    raw = _entity_options_from_facts(role_axis_facts)
    if not raw:
        return [], [], None
    if not include_option_coverage:
        return raw, _entity_options_count_only(role_axis_facts), None
    try:
        return raw, _enrich_entity_options(raw, graph=graph, sv_dcids=sv_dcids), None
    except GraphInfraError:
        logger.warning(
            "entity_options label probe failed for shape_id=%r; returning unlabelled entity_options",
            shape_draft.shape_id,
            exc_info=True,
        )
        return (
            raw,
            raw,
            Warning(
                code=OPTION_COVERAGE_PROBE_FAILED,
                severity="warn",
                message=(
                    f"entity options label probe failed for shape {shape_draft.shape_id!r}; "
                    "entity options returned with dcid-only labels."
                ),
            ),
        )


class _ObservedFacets(NamedTuple):
    """`by_sv`: each `StatVar`'s candidate facets, the ones a pin's refusal is judged against.
    `windowed`: every candidate with a point inside the window, its `StatVar` and its in-window
    points. `every_unit`: under a national-currency unit pin, the same read before each
    place keeps only its facets in its currency, which the unit axis lists; None when
    no such pin narrowed the read."""

    by_sv: dict[str, list[Facet]]
    windowed: list[tuple[str, Facet, int]]
    every_unit: _ObservedFacets | None = None


def _pinned_national_currencies(pins: FacetPins) -> Mapping[str, str] | None:
    """Each place's national currency by ISO code when `pins` bind the unit to it
    (`ConversionCatalogue.national_currencies`), None for any other unit pin. With no
    conversion catalogue loaded, raises a retryable `EngineInfraError`."""
    if not isinstance(pins.bindings.get("unit"), IdentityFacetValueNationalCurrency):
        return None
    catalogue = current_conversion_catalogue()
    if catalogue is None:
        raise EngineInfraError(
            "no conversion catalogue is loaded, so each place's national currency is unread"
        )
    return catalogue.national_currencies


def _observed_facets(
    sv_dcids: Sequence[str],
    probe_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    graph: EngineGraphClient,
    coverage: CoverageIndex,
    datasets: ElectedDatasets = NO_DATASETS,
    national_currencies: Mapping[str, str] | None = None,
) -> _ObservedFacets:
    """Read each `StatVar`'s candidate facets from the source its pin refusal reads, a member
    of an index-resolved family keeping only those its elected dataset publishes
    (`datasets`), the facets a mint of the Spec can serve.

    Under a unit pinned to each place's national currency (`national_currencies`, each
    place's ISO code), each subject entity keeps only its facets in its currency, as the
    answer serves it (`facets.currency_native_matches`), and a place with no national
    currency, or a role-bearing read, which knows no place's currency, keeps none. The
    read before that narrowing is `_ObservedFacets.every_unit`.

    Subject entities (`observationAbout`) read cached graph facets per entity, the facets
    `facet_refusals.facet_refusal` judges unwindowed. Include a facet in the window if it
    has a point under `years`, and count the points every plan
    election weighs it by (`read_plan.points_in_years`).
    Role-bearing statistical variables read `dfo_data_tools.materialise.facets.candidates.role_bearing_facets` over the coverage index
    instead: the bound roles' rows within `years`, with a role the map omits left open, the
    rows the role paths' refusals judge, each containing the points served under `years`
    (`plan_series.opt_in`): with no opt-in, none of a source's partial period and none of a
    projection pair, so a facet a read serves nothing of is left out, as
    `points_in_years` counts a subject facet. Materialisation selects from the same
    candidates. No graph or SDMX request is made on that path, and a `StatVar` the index does
    not cover is left out. With no range, or `latest`, every observation counts. The one
    period a `latest` read serves each `StatVar` (`dfo_data_tools.materialise.vocabulary.window.latest_period`) does not
    narrow a facet's weight.
    """
    year_window = years if isinstance(years, TimeWindow) else None
    subject = list(probe_entities.get("observationAbout") or [])
    by_sv: dict[str, list[Facet]] = {}
    windowed: list[tuple[str, Facet, int]] = []
    if subject:
        # The unit menu lists every currency the scope admits. Lift the publisher code's
        # unit filter (`dfo_data_tools.indexes.binding.catalogue.unit_lifted_reads`) and apply the identity's unit below.
        with unit_lifted_reads():
            facets_batch = graph.observation_facets_batch(list(sv_dcids), subject, needs_dates=True)
        for sv in sv_dcids:
            by_sv[sv] = published(
                datasets,
                sv,
                (f for entity in subject for f in facets_batch.get(sv, {}).get(entity, [])),
            )
            windowed.extend(
                (sv, facet, n) for facet in by_sv[sv] if (n := points_in_years(facet, years))
            )
        if national_currencies is None:
            return _ObservedFacets(by_sv, windowed)
        own_by_sv = {
            sv: published(
                datasets,
                sv,
                (
                    f
                    for entity in subject
                    if (code := national_currencies.get(entity)) is not None
                    for f in currency_native_matches(
                        facets_batch.get(sv, {}).get(entity, []), "unit", code
                    )
                ),
            )
            for sv in sv_dcids
        }
        return _ObservedFacets(
            own_by_sv,
            [
                (sv, facet, n)
                for sv, facets in own_by_sv.items()
                for facet in facets
                if (n := points_in_years(facet, years))
            ],
            every_unit=_ObservedFacets(by_sv, windowed),
        )
    for sv, facets in role_bearing_facet_candidates_of(
        stat_vars=sv_dcids,
        role_bindings=probe_entities,
        coverage=coverage,
        first_year=year_window.start_year if year_window is not None else None,
        last_year=year_window.end_year if year_window is not None else None,
        include=opt_in(years),
    ).items():
        by_sv[sv] = published(datasets, sv, facets)
        windowed.extend((sv, facet, facet.obs_count) for facet in by_sv[sv])
    if national_currencies is None:
        return _ObservedFacets(by_sv, windowed)
    return _ObservedFacets(
        {sv: [] for sv in by_sv}, [], every_unit=_ObservedFacets(by_sv, windowed)
    )


# Probe inputs follow _stream_slot_options_events' positional fields, then its
# `facets_pinned`, `variable_labels` and `date_request` from the probed Spec. A missing
# facet probe skips facets. `entity_options` includes the raw list for streamed events.
_SlotOptionsProbe = tuple[
    str,
    ShapeDraft,
    list[SlotBindingDraft],
    list[SlotOptions],
    Mapping[str, list[str]],
    frozenset[RoleAxis],
    "list[str] | None",
    "list[EntityOptions] | None",
    "FacetProbe | None",
    bool,
    Mapping[str, str],
    "DateRequest | None",
]
