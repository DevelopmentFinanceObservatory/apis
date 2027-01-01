"""Merge grounded regions that share a shape.

The merge makes no LLM read. The caller injects its graph readers and request clients.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, Literal, NamedTuple

from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    ServedSeriesRows,
    StatedMembers,
    identity_query,
    union_served,
    walk_key,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
)
from dfo_apis.search.models.parts.warning_codes import (
    DEFLATOR_PROJECTED,
    ELECTED_SHAPE_NO_DATA,
    STATED_CHOICE_NOT_APPLIED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.coverage import (
    YearsWithData,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    ProvenanceRef,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityShapeSchema,
)
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    StatVar,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.observations import provenance_refs
from dfo_apis.search.retrieval.materialise.merged_plan import merged_read_plan
from dfo_apis.search.retrieval.plans.coverage import (
    answer_coverage,
    answer_headline,
    citable_source_ids,
)
from dfo_apis.search.retrieval.plans.held_back import merged_held_back
from dfo_apis.search.retrieval.plans.read_plan import opted_in, served_dates, serves_nothing
from dfo_apis.search.retrieval.units.conversion import with_unit_conversion
from dfo_apis.search.retrieval.units.unit_refs import (
    UnitPrices,
    prices_in_currency,
    unit_currency,
    unit_prices,
)
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    DegradedReads,
    fail_open_reads,
    recording_degraded_reads,
)
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from search.engine.envelope import now_ms
from search.engine.region.facet_probe import FacetProbe, merge_facet_probes
from search.engine.region.facets import answer_facets, asked_as_declared, cited_facets
from search.engine.region.observations.dispatch import PreviewRead, _attach_observations
from search.engine.region.option_coverage import (
    count_slot_options,
    measure_served_counter,
    merged_served_filter,
)
from search.engine.region.un_system import member_labels
from search.engine.region.unshown_reads import (
    composite_reads_early,
    shows_composite_preview,
    shows_preview,
)
from search.engine.region.whole_totals import (
    newer_year_warnings,
    official_donors_facts,
    whole_total_unpublished_facts,
)
from search.engine.spec_build import (
    AnswerIdentity,
    RoleAxisFactInput,
    answer_identity,
    bind_when_slot,
    build_spec,
    elected_sources,
    entity_from_resolved,
    spec_named_groups,
)

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.models.parts.envelope import (
        Warning,
    )
    from dfo_apis.search.models.spec.coverage import (
        Coverage,
        Headline,
    )
    from dfo_apis.search.models.spec.observations import (
        SpecObservations,
    )
    from dfo_apis.search.models.spec.options import (
        FacetOptions,
        SlotOptions,
    )
    from dfo_apis.search.models.spec.resolved_facts import (
        ResolvedFacet,
        ResolvedScope,
    )
    from dfo_apis.search.models.spec.spec import (
        Spec,
    )
    from dfo_apis.search.models.spec.trace import (
        ResolvedQualifier,
    )
    from dfo_apis.search.models.terms.entity import (
        Entity,
        ResolvedEntity,
    )
    from dfo_apis.search.models.terms.grammar import (
        GraphRef,
        RequestedWindow,
        Slot,
    )
    from dfo_apis.search.models.terms.identity import (
        BaseIdentity,
    )
    from dfo_apis.search.models.terms.vocab import EntityRoleKey
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.scope.composite import CompositeMint, ServedComponent
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.platform.vocabulary.roles import (
        RoleAxis,
    )
    from search.engine.region.composite_answer import (
        ComponentReads,
        PendingPreview,
    )
    from search.engine.region.option_coverage import RoleServedFilter
    from search.engine.region.result import RegionResult
    from search.engine.region.scope_decision import ScopeDecision

ScopeReader = Callable[["RegionResult", "Sequence[RegionResult]"], "ScopeDecision | None"]
"""Decide the scope of a merged region, and that scope's warnings, from it and the group it folds.
"""

FacetOptionsReader = Callable[[FacetProbe], "tuple[list[FacetOptions], Warning | None]"]
"""Build facet options over a probe, with a warning when the read fails."""


def five_tuple_key(
    spec: Spec,
) -> tuple[str | None, str | None, str | None, str | None, str | None, bool]:
    """Structural key that groups same-shape specs. The last element keeps a dangling arc apart from
    a resolved target with the same dcid.
    """
    sh = spec.resolved.shape
    return (
        sh.population_type.ref if sh.population_type else None,
        sh.measured_property.ref if sh.measured_property else None,
        sh.stat_type.ref if sh.stat_type else None,
        sh.measurement_qualifier.ref if sh.measurement_qualifier else None,
        sh.measurement_denominator.ref if sh.measurement_denominator else None,
        sh.measurement_denominator_unresolved,
    )


def fold_key(region: RegionResult) -> tuple[object, ...]:
    """Definite regions with equal keys fold into one answer. Compared regions never fold, nor do
    regions excluding different sources, since a merged scope reads one set of exclusions.
    """
    if region.separate:
        return ("separate", region.earliest_index)
    if region.excluded_sources:
        return ("excluding", tuple(sorted(region.excluded_sources)), five_tuple_key(region.spec))
    return five_tuple_key(region.spec)


def _slot_key_t(slot) -> tuple[str, str | None]:
    return (slot.key.axis, slot.key.property.ref if slot.key.property else None)


def _slot_signature(slots_by_key: Mapping, key: tuple[str, str | None]) -> tuple[str | None, ...]:
    """A slot's binding in comparable form, absent and unbound being equal."""
    s = slots_by_key.get(key)
    if s is None or s.binding.kind == "unbound":
        return ("unbound",)
    if s.binding.kind == "value":
        ref = s.binding.value.ref
        return ("value", ref.ref if ref else None)
    return ("set", *sorted(v.ref.ref for v in s.binding.values if v.ref))


def _union_slot_options(
    group: list[RegionResult], merged_slots: Sequence[Slot]
) -> tuple[list[SlotOptions], tuple[OptionServedFact, ...]]:
    """Union options by slot key over every member, as resolved recipients can differ. An option the
    unioned facts do not count loses its counts, since overlapping populations cannot be summed.
    """
    by_key: dict[tuple[str, str | None], SlotOptions] = {}
    seen_dcids: dict[tuple[str, str | None], set[str]] = {}
    for r in group:
        for so in r.spec.resolved.slot_options:
            key = _slot_key_t(so)
            if key not in by_key:
                by_key[key] = so
                seen_dcids[key] = {o.value.ref.ref for o in so.options if o.value.ref}
                continue
            existing = by_key[key]
            seen = seen_dcids[key]
            merged_options = list(existing.options)
            for o in so.options:
                dcid = o.value.ref.ref if o.value.ref else None
                if dcid is not None and dcid not in seen:
                    seen.add(dcid)
                    merged_options.append(o)
            by_key[key] = existing.model_copy(
                update={
                    "options": merged_options,
                    "truncated": existing.truncated or so.truncated,
                }
            )
    facts = _union_option_axis_facts(group)
    unioned = [
        so.model_copy(
            update={
                "options": [
                    o.model_copy(update={"served_rows": None, "served_rows_exact": None})
                    for o in so.options
                ]
            }
        )
        for so in by_key.values()
    ]
    counted = count_slot_options(unioned, facts, merged_slots)
    return [
        so.model_copy(
            update={
                "options": so.options[: settings().max_options],
                "truncated": so.truncated or len(so.options) > settings().max_options,
            }
        )
        for so in counted
    ], facts


def _union_option_axis_facts(group: list[RegionResult]) -> tuple[OptionServedFact, ...]:
    """Union counting facts so a shared observation group counts once. An option is undecided if any
    member leaves it so, or members elect different `latest` periods.
    """
    shared = [
        fact.property
        for fact in group[0].option_axis_facts
        if all(any(f.property == fact.property for f in r.option_axis_facts) for r in group)
    ]
    merged: list[OptionServedFact] = []
    for prop in shared:
        served: dict[str, ServedSeriesRows] = {}
        undecided: set[str] = set()
        elected: dict[str, str] = {}
        for r in group:
            for fact in r.option_axis_facts:
                if fact.property == prop:
                    undecided |= fact.undecided
                    undecided |= {
                        value
                        for value, period in fact.elected.items()
                        if elected.setdefault(value, period) != period
                    }
                    for value, found in fact.served.items():
                        served[value] = union_served(served.get(value, {}), found)
        merged.append(
            OptionServedFact(
                property=prop,
                served={v: found for v, found in served.items() if v not in undecided},
                undecided=frozenset(undecided),
                elected={v: period for v, period in elected.items() if v not in undecided},
            )
        )
    return tuple(merged)


def _merge_facet_options(
    group: list[RegionResult],
    merged_spec: Spec,
    facet_options_for: FacetOptionsReader | None,
) -> tuple[Spec, FacetProbe | None, Warning | None]:
    """Judge facet options over the members' merged probe, so that an offered value is one a pin on
    the merged spec serves. A group offering none needs no read.
    """
    probes = [r.facet_probe for r in group if r.facet_probe is not None]
    merged_probe = (
        # Same-shape members share one identity, so one window and the years it reads.
        merge_facet_probes(probes, years=probes[0].years) if probes else None
    )
    if not any(r.spec.resolved.facet_options for r in group):
        return merged_spec, merged_probe, None
    if merged_probe is None or len(probes) != len(group) or facet_options_for is None:
        raise ValueError(
            "a same-shape merge whose members offer facet options needs every member's "
            "facet_probe and a facet_options_for reader"
        )
    facet_options, warning = facet_options_for(merged_probe)
    merged_spec = merged_spec.model_copy(
        update={
            "resolved": merged_spec.resolved.model_copy(update={"facet_options": facet_options})
        }
    )
    if warning is not None:
        warning = warning.model_copy(update={"spec_id": merged_spec.spec_id})
    return merged_spec, merged_probe, warning


def _union_equivalent_readings(group: list[RegionResult]) -> list[Spec] | None:
    """Union member twins by `spec_id`, or None. The merged spec spans every member's variables, so
    it needs each member's twins.
    """
    seen: set[str] = set()
    merged: list[Spec] = []
    for r in group:
        for twin in r.spec.resolved.equivalent_readings or []:
            if twin.spec_id not in seen:
                seen.add(twin.spec_id)
                merged.append(twin)
    return merged or None


def _union_query_qualifiers(group: list[RegionResult]) -> list[ResolvedQualifier]:
    """Union qualifier records, first seen winning. Offsets and selected codes are in the key, so
    that every member's operation survives.
    """
    seen: set[tuple[object, ...]] = set()
    merged: list[ResolvedQualifier] = []
    for r in group:
        for q in r.spec.resolved.trace.query_qualifiers:
            key = (q.text, q.start, q.end, q.operation, tuple(ref.ref for ref in q.selected))
            if key not in seen:
                seen.add(key)
                merged.append(q)
    return merged


def _nests(codes: Collection[str]) -> bool:
    """Whether one of `codes` descends from another, so one part's figure lies within another's."""
    index = get_index()
    return any(
        descendant in codes and descendant != code
        for code in codes
        for descendant in index.descendants(code)
    )


def _union_open_axis_facts(group: list[RegionResult]) -> tuple[OpenAxisFact, ...]:
    """Union each property's per-member values, keyed by member dcid so a `StatVar` served by
    several members counts once. A member with no fact for a property leaves its variables
    undeclared there.
    """
    order: list[str] = []
    for r in group:
        for fact in r.open_axis_facts:
            if fact.property not in order:
                order.append(fact.property)
    merged: list[OpenAxisFact] = []
    for prop in order:
        member_values: dict[str, str | None] = {}
        value_names: dict[str, str] = {}
        bound = False
        for r in group:
            fact = next((f for f in r.open_axis_facts if f.property == prop), None)
            if fact is None:
                member_values.update(dict.fromkeys(_served_member_dcids(r)))
            else:
                member_values.update(fact.member_values)
                value_names |= fact.value_names
                bound = bound or fact.bound
        merged.append(
            OpenAxisFact(
                property=prop, member_values=member_values, value_names=value_names, bound=bound
            )
        )
    return tuple(merged)


def _served_member_dcids(region: RegionResult) -> list[str]:
    if region.open_axis_facts:
        return list(region.open_axis_facts[0].member_values)
    return [sv.ref.ref for sv in region.spec.resolved.members]


def _merge_option_dcids(opts: Sequence[EntityOptions]) -> tuple[list, set[str]]:
    seen: set[str] = set()
    merged: list = []
    for eo in opts:
        for o in eo.options:
            dcid = o.value.ref.ref if o.value.ref else None
            if dcid is not None and dcid not in seen:
                seen.add(dcid)
                merged.append(o)
    return merged, seen


def _union_role_axis_facts(
    group: list[RegionResult],
) -> tuple[list[RoleAxisFactInput], list[EntityOptions]]:
    """Merge role facts and entity options together so their counts agree.

    Overlapping populations are counted as their union, only when every member records one. Options
    are listed only when every member lists the role in full.
    """
    order: list[RoleAxis] = []
    populations: dict[RoleAxis, list[frozenset[str] | None]] = {}
    options_by_role: dict[RoleAxis, list[EntityOptions]] = {}
    for r in group:
        for fact in r.role_axis_facts:
            if fact.role not in populations:
                order.append(fact.role)
            populations.setdefault(fact.role, []).append(fact.member_dcids)
        for eo in r.spec.resolved.entity_options:
            if eo.role not in options_by_role and eo.role not in order:
                order.append(eo.role)
            options_by_role.setdefault(eo.role, []).append(eo)

    role_inputs: list[RoleAxisFactInput] = []
    merged_options: list[EntityOptions] = []
    cap = settings().max_options
    for role in order:
        members = populations.get(role)
        opts = options_by_role.get(role, [])

        if members is None:
            merged_slot_options, _ = _merge_option_dcids(opts)
            merged_options.append(
                opts[0].model_copy(
                    update={
                        "options": merged_slot_options[:cap],
                        "truncated": any(eo.truncated for eo in opts)
                        or len(merged_slot_options) > cap,
                    }
                )
            )
            continue

        member_dcids: frozenset[str] | None = None
        if len(members) == len(group) and all(m is not None for m in members):
            member_dcids = frozenset().union(*(m for m in members if m is not None))
        role_inputs.append(RoleAxisFactInput(role=role, member_dcids=member_dcids))

        if len(opts) == len(group) and not any(eo.truncated for eo in opts):
            merged_slot_options, _ = _merge_option_dcids(opts)
            options = merged_slot_options[:cap]
            truncated = len(merged_slot_options) > cap
        else:
            options = []
            truncated = member_dcids is None or len(member_dcids) > 0
        merged_options.append(
            EntityOptions(
                entity_ref=None, role=role, options=options, truncated=truncated, source="observed"
            )
        )
    return role_inputs, merged_options


def _bound_facet_axes(group: list[RegionResult]) -> set[str]:
    """Facet axes bound by the request, which the merge gates compare."""
    axes: set[str] = set()
    for r in group:
        for axis, facet in r.spec.resolved.facets.items():
            if facet.basis == "bound" or facet.request_basis is not None:
                axes.add(axis)
    return axes


def _merge_resolved_facets(
    group: list[RegionResult], bound_axes: set[str]
) -> dict[str, ResolvedFacet]:
    """Merge resolved facets. Request-bound axes are unchanged, and another is `per_series` unless
    every member reports the same scalar selection.
    """
    from dfo_apis.search.models.spec.resolved_facts import ResolvedFacet

    all_axes: set[str] = set()
    for r in group:
        all_axes |= set(r.spec.resolved.facets)

    result: dict[str, ResolvedFacet] = {}
    for axis in all_axes:
        facets = [r.spec.resolved.facets.get(axis) for r in group]
        if axis in bound_axes:
            result[axis] = next(f for f in facets if f is not None)
            continue

        present = [f for f in facets if f is not None]
        basis = present[0].basis
        heterogeneous = len(present) != len(group)
        distinct: dict[str, ResolvedFacet] = {}
        for f in present:
            if f.selection == "per_series" or f.ref is None:
                heterogeneous = True
                continue
            distinct.setdefault(f.ref, f)
        if not heterogeneous and len(distinct) == 1:
            shared = next(iter(distinct.values()))
            prices, stated_prices = _merged_prices(present, every_member=not heterogeneous)
            result[axis] = ResolvedFacet(
                basis=basis,
                ref=shared.ref,
                label=shared.label,
                source=shared.source,
                data_commons=shared.data_commons,
                documentation=shared.documentation,
                currency=shared.currency,
                account=shared.account,
                prices=prices,
                stated_prices=stated_prices,
            )
        else:
            prices, stated_prices = _merged_prices(present, every_member=len(present) == len(group))
            refs = (ref for f in present for ref in ([f.ref] if f.ref else f.refs or ()))
            result[axis] = ResolvedFacet(
                basis=basis,
                selection="per_series",
                refs=list(dict.fromkeys(refs)) if axis == "unit" else None,
                prices=prices,
                stated_prices=stated_prices,
            )
    return result


def _source_labels(sources: Sequence[ProvenanceRef]) -> dict[str, str]:
    return {source.ref: source.label for source in sources}


def _citing_plan(
    answer: AnswerIdentity, plan: ReadPlan, read: Sequence[ProvenanceRef]
) -> AnswerIdentity:
    """`answer` citing the sources the merged plan serves, which can be fewer than, or differ from,
    those in `read`. The identity stays the one minted over `read`.
    """
    served = provenance_refs(citable_source_ids(cited_facets(plan)), _source_labels(read))
    return dataclasses.replace(answer, resolved_sources=elected_sources(served, answer.identity))


class _HeldFacets(NamedTuple):
    """None marks a label no answer found, or a unit that is no currency."""

    labels: dict[str, str | None]
    currencies: dict[str, str | None]


def _held_facets(group: Sequence[RegionResult]) -> _HeldFacets:
    """Labels and currencies the answers of `group` state. A unit with no `prices` may have lost its
    currency read, so its currency is left out.
    """
    held = _HeldFacets({}, {})
    for region in group:
        for axis, facet in region.spec.resolved.facets.items():
            if axis == "provenance" or facet.ref is None:
                continue
            if held.labels.get(facet.ref) is None:
                held.labels[facet.ref] = facet.label
            if axis == "unit" and facet.prices is not None:
                held.currencies.setdefault(facet.ref, facet.currency)
    for region in group:
        for offered in region.spec.resolved.facet_options:
            for option in offered.options:
                ref = option.value.ref
                if offered.axis == "provenance" or ref is None or ref.label == ref.ref:
                    continue
                if held.labels.get(ref.ref) is None:
                    held.labels[ref.ref] = ref.label
    return held


def _with_plan_facets(
    facets: Mapping[str, ResolvedFacet],
    plan: ReadPlan,
    group: Sequence[RegionResult],
    *,
    bound_axes: Collection[str],
    source_labels: Mapping[str, str],
    qualifier: str | None,
    reads: ComponentReads,
) -> dict[str, ResolvedFacet]:
    """`facets` with each unbound axis as the merged plan serves it. A lost graph read leaves a
    value unlabelled and notes a degraded read.
    """
    held = _held_facets(group)
    state = partial(
        answer_facets,
        plan,
        bound_axes={},
        request_basis=None,
        unit_request=None,
        qualifier=qualifier,
        member_facts=_previewed_facts(group),
    )
    unread = state(source_labels, currency_of=lambda _ref: None)
    missing = sorted(
        facet.ref
        for axis, facet in unread.items()
        if axis != "provenance"
        and axis not in bound_axes
        and facet.ref is not None
        and facet.ref not in held.labels
    )
    budget_s = settings().fail_open_read_budget_s
    read: Mapping[str, str] = {}
    if missing:
        with fail_open_reads(
            "merged facet labels", budget_s=budget_s, about={"dcids": missing}, beside=True
        ):
            read = reads.graph.node_labels_batch(missing)
    stated = {ref: label for ref, label in held.labels.items() if label is not None}
    labels = {**stated, **read, **source_labels}

    def currency_of(unit: str) -> str | None:
        if unit in held.currencies:
            return held.currencies[unit]
        return unit_currency(reads.graph, unit, deadline=reads.deadline)

    def prices_of(unit: str, qualifier: str | None) -> UnitPrices | Literal["unread"] | None:
        if unit in held.currencies:
            return prices_in_currency(unit, qualifier, held.currencies[unit])
        return unit_prices(reads.graph, unit, qualifier, deadline=reads.deadline)

    served: dict[str, ResolvedFacet] | None = None
    if "unit" in unread and "unit" not in bound_axes:
        with fail_open_reads("merged unit currency", budget_s=budget_s):
            served = state(labels, currency_of=currency_of, prices_of=prices_of)
    if served is None:
        served = state(labels, currency_of=lambda _ref: None)
    return {
        **{axis: facet for axis, facet in facets.items() if axis in bound_axes},
        **{axis: facet for axis, facet in served.items() if axis not in bound_axes},
    }


def _dated_by_plan(stat_vars: Sequence[StatVar], plan: ReadPlan) -> list[StatVar]:
    served = served_dates(plan)
    return [
        sv.model_copy(
            update={
                "data_date_range": DateRange(start=span[0], end=span[1])
                if (span := served.get(sv.ref.ref)) is not None
                else None
            }
        )
        for sv in stat_vars
    ]


def _merged_prices(
    facets: Sequence[ResolvedFacet], *, every_member: bool
) -> tuple[list[PricesKind] | None, list[PricesKind] | None]:
    """`ResolvedFacet.prices` and `stated_prices` for a merged unit facet, both None where any
    member states no prices.
    """
    if not every_member or any(f.prices is None for f in facets):
        return None, None
    held = {prices for f in facets for prices in f.prices or ()}
    inferred = {
        prices for f in facets for prices in f.prices or () if prices not in (f.stated_prices or ())
    }
    order: tuple[PricesKind, ...] = ("current", "constant")
    merged = [prices for prices in order if prices in held]
    return merged, [prices for prices in merged if prices not in inferred]


def _union_entities(group: list[RegionResult]) -> list[Entity]:
    seen_role_dcid: set[tuple[str, str]] = set()
    entities: list[Entity] = []
    for r in group:
        for re in r.spec.resolved.entities:
            key = (re.role, re.ref)
            if key not in seen_role_dcid:
                seen_role_dcid.add(key)
                entities.append(entity_from_resolved(re))
    return entities


def _union_sources(group: list[RegionResult]) -> list[ProvenanceRef]:
    sources: dict[str, ProvenanceRef] = {}
    for r in group:
        for source in r.spec.resolved.trace.resolved_sources:
            sources.setdefault(source.ref, source)
    return list(sources.values())


def _identity_entity_bucket_diff(group: list[RegionResult]) -> set[str]:
    """Identity role buckets whose dcid sets differ across members, which the slot comparisons
    cannot see.
    """
    base = {
        role: frozenset(dcids) for role, dcids in group[0].spec.definition.identity.entities.items()
    }
    all_roles: set[str] = set(base)
    for r in group[1:]:
        all_roles |= set(r.spec.definition.identity.entities)

    diff: set[str] = set()
    for role in all_roles:
        base_bucket = base.get(role, frozenset())
        for r in group[1:]:
            bucket = frozenset(r.spec.definition.identity.entities.get(role, ()))
            if bucket != base_bucket:
                diff.add(role)
                break
    return diff


def _union_identity_entities(group: list[RegionResult]) -> list[Entity]:
    """Union the definition's entity buckets, since displayed entities can collapse provider and
    recipient.
    """
    from dfo_apis.search.models.terms.entity import ResolvedEntity

    seen_role_dcid: set[tuple[str, str]] = set()
    entities: list[Entity] = []
    for r in group:
        for role_key, dcids in r.spec.definition.identity.entities.items():
            for dcid in dcids:
                key = (role_key, dcid)
                if key not in seen_role_dcid:
                    seen_role_dcid.add(key)
                    entities.append(
                        entity_from_resolved(
                            ResolvedEntity(
                                ref=dcid,
                                label=None,
                                entity_type=None,
                                role=role_key,  # ty: ignore[invalid-argument-type]
                                confidence=None,
                            )
                        )
                    )
    return entities


def collapse_same_shape(
    definite: list[RegionResult],
    *,
    identity_version: IdentityVersion,
    set_ref_for: Callable[[list[str]], GraphRef | None] | None = None,
    facet_options_for: FacetOptionsReader | None = None,
    scope_for: ScopeReader | None = None,
    preview_reads: ComponentReads | None = None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge definite regions with the same `fold_key` when their identities align.

    A merge needs equal window, scope, identity facets and bound values, with at most one slot
    differing by disjoint, unnested values. Only a where difference may widen an entity bucket, else
    it would claim combinations no member resolved. A refused group keeps its first region and
    returns the rest as `(variable_text, earliest_index)` residuals.
    """
    if not definite:
        return [], []

    groups: dict[tuple, list[RegionResult]] = {}
    for r in definite:
        groups.setdefault(fold_key(r), []).append(r)

    effective: list[RegionResult] = []
    residual_texts: list[tuple[str | None, int]] = []
    unread: list[RegionResult] = []
    for group in groups.values():
        group_effective, group_residual = _collapse_group(
            group, identity_version, set_ref_for, facet_options_for, scope_for, preview_reads
        )
        merged = group_effective[0]
        if merged.pending_preview is not None:
            unread.append(merged)
        effective.extend(group_effective)
        residual_texts.extend(group_residual)
    if unread:
        read = dict(zip(map(id, unread), _read_merged_previews(unread), strict=True))
        effective = [read.get(id(r), r) for r in effective]
    return effective, residual_texts


class _RefuseMerge(Exception):
    """A group fails a merge gate."""


def _collapse_group(
    group: list[RegionResult],
    identity_version: IdentityVersion,
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    scope_for: ScopeReader | None,
    preview_reads: ComponentReads | None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge one group, or keep the first member and residualise the rest.

    A merged scope compiling to another identity refuses, since it would label the answer with a
    choice it does not serve.
    """
    if len(group) == 1:
        return [group[0]], []
    try:
        if preview_reads is None and _binds_composite(group[0].spec):
            raise _RefuseMerge
        merged_region = _merge_group(
            group, identity_version, set_ref_for, facet_options_for, preview_reads
        )
        decision = scope_for(merged_region, group) if scope_for is not None else None
        scope = None if decision is None else decision.scope
        if scope is not None and scope.compiled.spec_id != merged_region.spec.spec_id:
            raise _RefuseMerge
    except (_RefuseMerge, FamilyUnplaced):
        residual = [(r.variable_text, r.earliest_index) for r in group[1:]]
        return [group[0]], residual
    return [dataclasses.replace(merged_region, scope_choices=scope, scope_decision=decision)], []


def _binds_composite(spec: Spec) -> bool:
    return binds_composite(spec.definition.identity.model_dump(mode="json", include={"facets"}))


def _stated_scope(spec: Spec) -> tuple[EntityRoleKey, list[ResolvedEntity]] | None:
    """The defaulted scope's axis and members, without `unsettled`, which the merge states for the
    whole group.
    """
    scope = spec.resolved.scope
    return None if scope is None else (scope.axis, scope.members)


def _check_merge_gates(group: list[RegionResult], base_spec: Spec) -> None:
    """Reject differences that would be lost because the field becomes group-wide after merging.

    Windows are compared without their opt-in, which the merge settles again for the union.
    """
    base_window = _without_opt_in(base_spec.resolved.trace.requested_window)
    if any(
        _without_opt_in(r.spec.resolved.trace.requested_window) != base_window for r in group[1:]
    ):
        raise _RefuseMerge
    base_scope = _stated_scope(base_spec)
    if any(_stated_scope(r.spec) != base_scope for r in group[1:]):
        raise _RefuseMerge

    base_facets = base_spec.definition.identity.facets
    if any(r.spec.definition.identity.facets != base_facets for r in group[1:]):
        raise _RefuseMerge
    if len({_binds_composite(r.spec) for r in group}) > 1:
        raise _RefuseMerge

    base_open_roles = base_spec.definition.identity.open_roles
    if any(r.spec.definition.identity.open_roles != base_open_roles for r in group[1:]):
        raise _RefuseMerge

    base_unit_lexicon_version = base_spec.resolved.unit_lexicon_version
    if any(r.spec.resolved.unit_lexicon_version != base_unit_lexicon_version for r in group[1:]):
        raise _RefuseMerge

    base_declaration_version = base_spec.resolved.declaration_version
    if any(r.spec.resolved.declaration_version != base_declaration_version for r in group[1:]):
        raise _RefuseMerge

    bound_facet_axes = _bound_facet_axes(group)
    if any(
        r.spec.resolved.facets.get(axis) != base_spec.resolved.facets.get(axis)
        for axis in bound_facet_axes
        for r in group[1:]
    ):
        raise _RefuseMerge


def _resolve_diff_key(
    group: list[RegionResult],
    base_slots: Mapping[tuple[str, str | None], object],
) -> tuple[str, str | None] | None:
    """The one differing slot key, or None when only the unbound rosters differ. Refuses exact
    duplicates and several differing keys.
    """
    member_slots_by_key: list[Mapping[tuple[str, str | None], object]] = [base_slots]
    all_keys: set[tuple[str, str | None]] = set(base_slots)
    for r in group[1:]:
        r_slots = {_slot_key_t(s): s for s in r.spec.resolved.slots}
        member_slots_by_key.append(r_slots)
        all_keys |= set(r_slots)

    differing_keys: set[tuple[str, str | None]] = set()
    asymmetric_roster = False
    for k in all_keys:
        present_count = sum(1 for m in member_slots_by_key if k in m)
        if 0 < present_count < len(member_slots_by_key):
            asymmetric_roster = True
        signatures = {_slot_signature(m, k) for m in member_slots_by_key}
        if len(signatures) > 1:
            differing_keys.add(k)

    if len(differing_keys) == 0 and asymmetric_roster:
        return None
    if len(differing_keys) == 1:
        return next(iter(differing_keys))
    raise _RefuseMerge


def _build_merged_slots(
    group: list[RegionResult],
    base_spec: Spec,
    base_slots: Mapping[tuple[str, str | None], object],
    diff_key: tuple[str, str | None] | None,
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
) -> list[Slot]:
    """`set_ref_for` labels what and how sets alone, because `isPartOf` also represents geographic
    containment.
    """
    if diff_key is None:
        merged_slots = list(base_spec.resolved.slots)
        seen_keys = set(base_slots)
        for r in group[1:]:
            for sl in r.spec.resolved.slots:
                k = _slot_key_t(sl)
                if k not in seen_keys:
                    seen_keys.add(k)
                    merged_slots.append(sl)
        return merged_slots

    bindings: list[BindingValue | BindingSet] = []
    for r in group:
        s = next((sl for sl in r.spec.resolved.slots if _slot_key_t(sl) == diff_key), None)
        if s is None or isinstance(s.binding, BindingUnbound):
            raise _RefuseMerge
        if isinstance(s.binding, BindingSet) and diff_key[0] == "where":
            # A place set reads a region, and this merge reads no containment of places.
            raise _RefuseMerge
        bindings.append(s.binding)
    member_values = [[b.value] if isinstance(b, BindingValue) else b.values for b in bindings]
    member_refs = [[value.ref for value in values if value.ref] for values in member_values]
    if any(
        len(refs) < len(values) for refs, values in zip(member_refs, member_values, strict=True)
    ):
        # A literal or a window names no code to union.
        raise _RefuseMerge
    member_codes = [frozenset(ref.ref for ref in refs) for refs in member_refs]
    # Members that share a code would count it in two parts of one answer.
    distinct_codes = set(member_codes)
    if sum(len(codes) for codes in distinct_codes) != len(frozenset().union(*distinct_codes)):
        raise _RefuseMerge

    diff_refs: list[GraphRef] = []
    seen_dcids: set[str] = set()
    for ref in (ref for refs in member_refs for ref in refs):
        if ref.ref not in seen_dcids:
            seen_dcids.add(ref.ref)
            diff_refs.append(ref)
    if len(diff_refs) < 2 or _nests(seen_dcids):
        raise _RefuseMerge

    source_vk = member_values[0][0].value_kind
    merged_set_ref = (
        set_ref_for([ref.ref for ref in diff_refs])
        if diff_key[0] in ("what", "how") and set_ref_for is not None
        else None
    )
    binding = BindingSet(
        values=[SlotValue(ref=ref, value_kind=source_vk) for ref in diff_refs],
        set_ref=merged_set_ref,
    )
    return [
        sl.model_copy(update={"binding": binding}) if _slot_key_t(sl) == diff_key else sl
        for sl in base_spec.resolved.slots
    ]


def _merge_stat_vars(
    group: list[RegionResult],
    is_where: bool,
    diff_key: tuple[str, str | None] | None,
) -> tuple[list[StatVar], int, bool]:
    """Populations can overlap, so the merged member count is often only a lower bound."""
    all_stat_vars: list[StatVar] = []
    seen_sv_dcids: set[str] = set()
    for r in group:
        for sv in r.spec.resolved.members:
            if sv.ref.ref not in seen_sv_dcids:
                seen_sv_dcids.add(sv.ref.ref)
                all_stat_vars.append(sv)

    if is_where:
        return (
            all_stat_vars,
            max(len(all_stat_vars), max(r.spec.resolved.stat_vars.member_count for r in group)),
            False,
        )
    if diff_key is None:
        return (
            all_stat_vars,
            max(r.spec.resolved.stat_vars.member_count for r in group),
            any(r.spec.resolved.stat_vars.member_count_exact for r in group),
        )
    if all(
        r.spec.resolved.stat_vars.member_count_exact
        and len(r.spec.resolved.members) >= r.spec.resolved.stat_vars.member_count
        for r in group
    ):
        return all_stat_vars, len(all_stat_vars), True
    return (
        all_stat_vars,
        max(len(all_stat_vars), max(r.spec.resolved.stat_vars.member_count for r in group)),
        False,
    )


def _merge_shape(group: list[RegionResult], base_spec: Spec, is_where: bool):
    """The union of admitted dcids is a count only when every population is exact and the merge is
    not on the where axis. A `member_count` beside a digest is a family size.
    """
    if not is_where and all(
        r.member_population is not None and r.member_population.exact for r in group
    ):
        admitted_dcids: set[str] = set()
        for r in group:
            assert r.member_population is not None  # the all() check above guarantees this
            admitted_dcids.update(r.member_population.admitted_dcids)
        merged_member_count = len(admitted_dcids)
    else:
        merged_member_count = max(
            r.member_population.admitted
            if r.member_population is not None
            else r.spec.resolved.shape.member_count
            for r in group
        )
    return base_spec.resolved.shape.model_copy(
        update={
            "label": base_spec.resolved.built_shape_label,
            "member_count": merged_member_count,
        }
    )


def _merged_walked(group: list[RegionResult]) -> WalkedMembers | None:
    """The mint's statement about every merged Spec's members, when each states the same served
    count and family digest for the same walk. None where the parts' walk does not resolve the
    merged identity.
    """
    statements = {
        (
            r.spec.resolved.stat_vars.served_count,
            None
            if r.spec.resolved.shape.member_digest is None
            else MemberFamily(
                digest=r.spec.resolved.shape.member_digest,
                count=r.spec.resolved.shape.member_count,
            ),
        )
        for r in group
    }
    identities = [r.spec.definition.identity for r in group]
    if len(statements) != 1 or not all(
        isinstance(identity.shape, IdentityShapeSchema) for identity in identities
    ):
        return None
    ((served_count, family),) = statements
    keys = {walk_key(identity_query(identity)) for identity in identities}
    if served_count is None or len(keys) != 1:
        return None
    return WalkedMembers(
        key=keys.pop(), stated=StatedMembers(served_count=served_count, family=family)
    )


def _merge_slot_flags(
    group: list[RegionResult], merged_slots: list[Slot]
) -> tuple[list[str], list[str]]:
    """Merged (inapplicable, unresolved) slots. A property is inapplicable only if all members say
    so.
    """
    merged_inapplicable = set(group[0].spec.resolved.inapplicable_slots)
    for r in group[1:]:
        merged_inapplicable &= set(r.spec.resolved.inapplicable_slots)

    merged_bound_props = {
        sl.key.property.ref
        for sl in merged_slots
        if sl.key.axis in ("what", "how")
        and sl.key.property is not None
        and sl.binding.kind != "unbound"
    }
    merged_unresolved: set[str] = set()
    for r in group:
        merged_unresolved.update(r.spec.resolved.unresolved_slots)
    merged_unresolved -= merged_bound_props

    return sorted(merged_inapplicable), sorted(merged_unresolved)


class _MergedCounts(NamedTuple):
    plan: ReadPlan
    coverage: Coverage
    headline: Headline | None
    coverage_index: CoverageIndex


def _without_opt_in(window: RequestedWindow | None) -> RequestedWindow | None:
    return window.model_copy(update={"include": None}) if isinstance(window, TimeWindow) else window


def _merged_window(group: list[RegionResult]) -> RequestedWindow | None:
    """The years every member asks for, opting in to each kind any member opts in to."""
    window = group[0].spec.resolved.trace.requested_window
    if not isinstance(window, TimeWindow):
        return window
    kinds = {
        kind
        for region in group
        if isinstance(member := region.spec.resolved.trace.requested_window, TimeWindow)
        for kind in member.include or ()
    }
    return window.model_copy(update={"include": sorted(kinds) or None})


def _with_merged_held_back(spec: Spec, group: list[RegionResult]) -> Spec:
    """`spec` stating the members' held-back runs, merged per kind and source, for a merge with no
    merged read plan.
    """
    stated = [held for region in group for held in region.spec.resolved.coverage.held_back or ()]
    if not stated:
        return spec
    held = merged_held_back(spec.definition.identity.requested_window, stated)
    coverage = spec.resolved.coverage.model_copy(update={"held_back": held})
    return spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"coverage": coverage})}
    )


def _merged_counts(
    group: list[RegionResult],
    base_spec: Spec,
    *,
    window: RequestedWindow | None,
    diff_key: tuple[str, str | None] | None,
    reads: ComponentReads | None,
    definition: DefinitionPlan,
) -> _MergedCounts | None:
    """Rebuild in memory the read plan a resolve of the merged identity would build.

    It elects only among facets `definition` admits, and raises `_RefuseMerge` when none serves a
    row. None where it cannot be rebuilt without a read, for a composite, and where elected units
    narrowed a member's plan.
    """
    if (
        reads is None
        or _binds_composite(base_spec)
        or any(region.units_elected for region in group)
    ):
        return None
    forms = {region.coverage_form for region in group}
    if len(forms) != 1 or any(len(region.served_plans) != 1 for region in group):
        return None
    (form,) = forms
    if form is None:
        return None
    read = group if diff_key is not None else group[:1]
    coverage_index = reads.coverage.index
    # Each member's plan states the opt-in its runs settle, so it states the merged window's alike.
    include = (window.include or ()) if isinstance(window, TimeWindow) else ()
    plan = merged_read_plan(
        [opted_in(region.served_plans[0], include) for region in read],
        coverage_index=coverage_index,
        admits_source=definition.admits_facet if definition.scopes_facets else None,
        deadline=reads.deadline,
    )
    if plan is None:
        return None
    if definition.scopes_facets and serves_nothing(plan):
        raise _RefuseMerge
    date_request = (
        None
        if window is None
        else DateRequest(window=None, latest=True)
        if window == "latest"
        else DateRequest(window=window, latest=False)
    )
    return _MergedCounts(
        plan=plan,
        coverage=answer_coverage(plan, form),
        headline=answer_headline(plan, coverage_index, date_request=date_request),
        coverage_index=coverage_index,
    )


def _previewed_facts(group: Sequence[RegionResult]) -> dict[str, MemberFacts]:
    return {
        dcid: facts
        for region in group
        if region.preview_read is not None
        for dcid, facts in (region.preview_read.member_facts or {}).items()
    }


def _merged_preview_read(group: list[RegionResult], plan: ReadPlan) -> PreviewRead | None:
    """None unless the members agree on roles, facet filter, bulk-read places, unit selections and
    party-totals cut, which apply to the whole identity.
    """
    reads = [region.preview_read for region in group]
    if any(read is None for read in reads):
        return None
    first, *rest = (read for read in reads if read is not None)
    if any(
        set(read.obs_entities) != set(first.obs_entities)
        or read.facet_filter != first.facet_filter
        or read.bulk_places != first.bulk_places
        or read.unit_request != first.unit_request
        or read.elected != first.elected
        or read.party_totals != first.party_totals
        for read in rest
    ):
        return None
    every = (first, *rest)
    return PreviewRead(
        sv_dcids=tuple(dict.fromkeys(sv for read in every for sv in read.sv_dcids)),
        obs_entities={
            role: list(dict.fromkeys(dcid for read in every for dcid in read.obs_entities[role]))
            for role in first.obs_entities
        },
        plan=plan,
        facet_filter=first.facet_filter,
        bulk_places=first.bulk_places,
        member_facts=_previewed_facts(group) or None,
        unit_request=first.unit_request,
        elected=first.elected,
        years=None,
        party_totals=first.party_totals,
    )


def _merge_coverage(group: list[RegionResult], base_spec: Spec):
    """Downgrade exact coverage, whose count covers the base member alone, keeping `has_data` from
    any member.
    """
    from dfo_apis.search.models.spec.coverage import CoverageBare, CoverageBreadth

    base_cov = base_spec.resolved.coverage
    if base_cov.kind != "exact":
        return base_cov
    merged_has_data = any(r.spec.resolved.coverage.has_data for r in group)
    if base_cov.dimensions:
        return CoverageBreadth(
            has_data=merged_has_data, dimensions=base_cov.dimensions, window=base_cov.window
        )
    return CoverageBare(has_data=merged_has_data, window=base_cov.window)


def _merge_slot_filter_properties(
    group: list[RegionResult],
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Keep each property in one provenance set, as `build_spec` requires: text-recognised over
    measure-elected over defaulted.
    """
    grouped_somewhere = frozenset(
        sf.key.property.ref
        for r in group
        for sf in r.spec.resolved.trace.slot_filters
        if sf.provenance == "declared_grouping" and sf.key.property is not None
    )
    named_somewhere = frozenset(
        sf.key.property.ref
        for r in group
        for sf in r.spec.resolved.trace.slot_filters
        if sf.provenance == "text_recognized" and sf.key.property is not None
    )
    grouped = grouped_somewhere - named_somewhere
    text_recognized = grouped_somewhere | named_somewhere
    measure_elected = (
        frozenset(
            sf.key.property.ref
            for r in group
            for sf in r.spec.resolved.trace.slot_filters
            if sf.provenance == "measure_elected" and sf.key.property is not None
        )
        - text_recognized
    )
    defaulted = (
        frozenset(
            sf.key.property.ref
            for r in group
            for sf in r.spec.resolved.trace.slot_filters
            if sf.provenance == "declared_default" and sf.key.property is not None
        )
        - text_recognized
        - measure_elected
    )
    return text_recognized, grouped, measure_elected, defaulted


def _merge_measure_partition(
    group: list[RegionResult],
) -> tuple[MeasurePartition | None, tuple[MeasurePartition, ...]]:
    """Keep the measure partition only when every member agrees on its values."""
    partition_values = {
        r.measure_partition.values if r.measure_partition is not None else None for r in group
    }
    if len(partition_values) == 1 and group[0].measure_partition is not None:
        return group[0].measure_partition, group[0].measure_siblings
    return None, ()


def _dedupe_merged_warnings(warnings: Sequence[Warning]) -> tuple[Warning, ...]:
    """Keep one warning per (code, severity, message, spec_id). `elected_shape_no_data` warnings
    union their `no_data` and `elected` lists.
    """
    merged: dict[tuple[str, str, str, str | None], Warning] = {}
    for w in warnings:
        key = (w.code, w.severity, w.message, w.spec_id)
        kept = merged.get(key)
        if kept is None or w.code != ELECTED_SHAPE_NO_DATA:
            merged[key] = w
            continue
        merged[key] = kept.model_copy(
            update={
                "params": {
                    name: list(dict.fromkeys([*_labels(kept, name), *_labels(w, name)]))
                    for name in ("no_data", "elected")
                }
            }
        )
    return tuple(merged.values())


def _labels(warning: Warning, name: str) -> list[str]:
    value = (warning.params or {}).get(name)
    return value if isinstance(value, list) else []


def _finalize_merged_region(
    group: list[RegionResult],
    merged_spec: Spec,
    *,
    preview_reads: ComponentReads | None,
    preview_read: PreviewRead | None,
    facet_probe: FacetProbe | None,
    facet_warning: Warning | None,
    measure_partition: MeasurePartition | None,
    measure_siblings: tuple[MeasurePartition, ...],
    open_axis_facts: tuple[OpenAxisFact, ...],
    option_axis_facts: tuple[OptionServedFact, ...],
    role_axis_facts: Sequence[RoleAxisFactInput],
    served_filter: RoleServedFilter | None,
    served_members: tuple[MemberFacts, ...],
    served_plans: tuple[ReadPlan, ...],
    composite: CompositeMint | None = None,
    lost: DegradedReads | None = None,
    planned: bool = False,
) -> RegionResult:
    """Group warnings move to the merged spec id so they stay attached. Members'
    `stated_choice_not_applied` are dropped, since each part states them itself.
    """
    base_resolved = group[0].spec.resolved
    merged_spec = merged_spec.model_copy(
        update={
            "resolved": merged_spec.resolved.stating_unit_lexicon_version(
                base_resolved.unit_lexicon_version
            ).stating_declaration_version(base_resolved.declaration_version)
        }
    )

    units = [r.spec.resolved.facets.get("unit") for r in group]
    if all(unit is not None and unit.asked_as_declared for unit in units):
        merged_spec = merged_spec.model_copy(
            update={
                "resolved": merged_spec.resolved.model_copy(
                    update={"facets": asked_as_declared(merged_spec.resolved.facets)}
                )
            }
        )

    group_spec_ids = {r.spec.spec_id for r in group}
    newer = newer_year_warnings(merged_spec) if planned else []
    replaced = {w.message for r in group for w in newer_year_warnings(r.spec)} if planned else ()
    remapped = (
        w.model_copy(update={"spec_id": merged_spec.spec_id}) if w.spec_id in group_spec_ids else w
        for r in group
        for w in r.warnings
        if not (w.code == STATED_CHOICE_NOT_APPLIED and w.spec_id in group_spec_ids)
        and w.message not in replaced
    )
    facet_warnings = (facet_warning,) if facet_warning is not None else ()
    # The merged answer is one part, so what any member named reads as named, and its unpublished
    # wholes are read against the merged Spec.
    whole_named = {
        text: tuple(dict.fromkeys(party for r in group for party in r.whole_named.get(text, ())))
        for text in dict.fromkeys(text for r in group for text in r.whole_named)
    }
    withheld = frozenset(
        donor for r in group for donor in r.withheld_donors.get(r.spec.spec_id, ())
    )
    unpublished = [
        *whole_total_unpublished_facts(merged_spec, whole_named),
        *official_donors_facts(merged_spec, withheld=withheld, whole_named=whole_named),
    ]
    merged = dataclasses.replace(
        group[0],
        variable_text=" and ".join(r.variable_text for r in group if r.variable_text),
        specs=(merged_spec,),
        warnings=_dedupe_merged_warnings((*newer, *remapped, *facet_warnings)),
        timing_by_step=dict(group[0].timing_by_step),
        earliest_index=min(r.earliest_index for r in group),
        facet_probe=facet_probe,
        # Any member may admit a phrase that suppresses a request-wide warning.
        admitted_qualifier_phrases=frozenset(
            p for r in group for p in r.admitted_qualifier_phrases
        ),
        every_member_axes=frozenset(axis for r in group for axis in r.every_member_axes),
        entity_refs=_merged_entity_refs(group),
        whole_named=whole_named,
        unpublished_whole_facts=({merged_spec.spec_id: tuple(unpublished)} if unpublished else {}),
        withheld_donors={merged_spec.spec_id: withheld} if withheld else {},
        # A fact survives with its warning, so every member's facts are kept.
        departure_facts={key: fact for r in group for key, fact in r.departure_facts.items()},
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        option_axis_facts=option_axis_facts,
        role_axis_facts=tuple(role_axis_facts),
        served_filter=served_filter,
        served_members=served_members,
        served_plans=served_plans,
        degraded=(lost is not None and lost.degraded) or any(region.degraded for region in group),
        search_unfinished=(lost is not None and bool(lost.unfinished))
        or any(region.search_unfinished for region in group),
    )
    return _with_merged_preview(
        merged, group, reads=preview_reads, preview_read=preview_read, composite=composite
    )


def _merged_entity_refs(group: Sequence[RegionResult]) -> dict[str, tuple[str, ...]]:
    refs: dict[str, dict[str, None]] = {}
    for region in group:
        for text, dcids in region.entity_refs.items():
            refs.setdefault(text, {}).update(dict.fromkeys(dcids))
    return {text: tuple(dcids) for text, dcids in refs.items()}


def _with_merged_preview(
    merged: RegionResult,
    group: list[RegionResult],
    *,
    reads: ComponentReads | None,
    preview_read: PreviewRead | None,
    composite: CompositeMint | None = None,
) -> RegionResult:
    """Set the preview `merged` still has to read, from the merged plan where rebuilt so preview and
    download agree.

    Raises:
        ValueError: the members are composites or preview and `reads` is None.
    """
    previews = any(r.spec.resolved.observations is not None for r in group)
    binds = _binds_composite(group[0].spec)
    unread = dataclasses.replace(merged, preview_read=None)
    if not previews and not binds:
        return unread
    if reads is None:
        raise ValueError(
            "a merge of composite or previewing regions needs the request's preview reads"
        )
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from search.engine.region.composite_answer import (
        PREVIEW_WARNING_CODES,
        CompositePreview,
        IdentityPreview,
        PlanPreview,
    )

    # `un_system_unavailable` is left out because a member's resolve can raise it too.
    member_codes = (PREVIEW_WARNING_CODES - {UN_SYSTEM_UNAVAILABLE}) | {DEFLATOR_PROJECTED}
    warnings = tuple(w for w in merged.warnings if w.code not in member_codes)
    unread = dataclasses.replace(unread, warnings=warnings)
    if not binds and preview_read is not None:
        if not shows_preview(preview_read, merged.spec):
            return dataclasses.replace(unread, preview_read=preview_read)
        return dataclasses.replace(
            unread,
            preview_read=preview_read,
            pending_preview=PlanPreview(
                preview=preview_read,
                reads=reads,
                variable_labels=member_labels((merged.spec,)),
            ),
        )
    if not binds:
        return dataclasses.replace(
            unread, pending_preview=IdentityPreview(spec=merged.spec, reads=reads)
        )
    deadlines = [
        deadline
        for deadline in (reads.deadline, *(r.reads_deadline for r in group))
        if deadline is not None
    ]
    if deadlines:
        reads = dataclasses.replace(reads, deadline=max(deadlines))
    if composite is not None:
        warnings = composite.role_scope_warnings(warnings, merged.spec)
    pending = CompositePreview(
        spec=merged.spec, reads=reads, served=None if composite is None else composite.served
    )
    if answer_profile.current().unshown_left_out:
        previews = _composite_previews(
            merged.spec, group, served=() if composite is None else composite.served
        )
    return dataclasses.replace(
        unread,
        warnings=warnings,
        pending_preview=pending if previews else None,
    )


def _composite_previews(
    spec: Spec, group: Sequence[RegionResult], *, served: Sequence[ServedComponent]
) -> bool:
    """Whether the merged composite reads its preview where the answer leaves the unshown out.

    A member that embeds its preview counts as an unknown plan.
    """
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from search.engine.region.composite_answer import component_facets

    facets = [component_facets(item) for item in served if item.preview_years]
    return composite_reads_early(spec, facets) or shows_composite_preview(
        None for region in group if region.spec.resolved.observations is not None
    )


_COMBINE_TAIL_S = 0.25
"""Seconds before the request deadline at which merged reads end, leaving time to build the
response.
"""


def _read_merged_previews(pending: Sequence[RegionResult]) -> list[RegionResult]:
    """Read the preview still pending on each merged region.

    They run on a loop in this worker thread, without the request semaphore, which belongs to the
    request's loop. A read cut at the deadline notes a degraded read, so no cache stores its region.
    """
    from search.engine.region.composite_answer import cut_merged_preview

    started = now_ms()
    previews = [r.pending_preview for r in pending if r.pending_preview is not None]
    # A composite's reads may run past the client deadline, to its latest member's.
    deadlines = [r.reads.deadline for r in previews if r.reads.deadline is not None]
    bound = bounded_deadline(max(deadlines) - _COMBINE_TAIL_S if deadlines else None)
    with request_deadline(bound) if bound is not None else nullcontext():
        bounded = [
            dataclasses.replace(preview, reads=dataclasses.replace(preview.reads, deadline=bound))
            for preview in previews
        ]
        outcomes = _run_together(bounded, deadline=bound)
    elapsed = now_ms() - started
    read: list[RegionResult] = []
    for region, outcome in zip(pending, outcomes, strict=True):
        if outcome is None:
            observations, raised = cut_merged_preview()
            degraded = True
        else:
            observations, raised, degraded = outcome
        spec = region.spec
        warnings = list(region.warnings)
        keyed = (w.model_copy(update={"spec_id": spec.spec_id}) for w in raised)
        warnings.extend(w for w in keyed if w not in warnings)
        spec = _attach_observations(spec, (observations, None), warnings)
        if spec.resolved.download is None and observations.series:
            # With no merged plan, the list joins each member's plan, and the merged answer can
            # serve fewer.
            spec = _without_per_series_members(spec)
        read.append(
            dataclasses.replace(
                region,
                specs=(spec,),
                warnings=tuple(warnings),
                degraded=region.degraded or degraded,
                pending_preview=None,
                timing_by_step={**region.timing_by_step, "merged_preview": elapsed},
            )
        )
    return read


def _without_per_series_members(spec: Spec) -> Spec:
    stat_vars = spec.resolved.stat_vars.model_copy(update={"per_series_members": None})
    resolved = spec.resolved.model_copy(update={"stat_vars": stat_vars})
    return spec.model_copy(update={"resolved": resolved})


type _MergedRead = tuple[SpecObservations, tuple[Warning, ...], bool]


def _run_together(
    previews: Sequence[PendingPreview],
    *,
    deadline: float | None,
) -> list[_MergedRead | None]:
    """Run `previews` together until `deadline`, None marking one cancelled.

    The loop closes without waiting for worker threads, so a stalled thread cannot pass `deadline`.
    """

    async def one(preview: PendingPreview) -> _MergedRead:
        with recording_degraded_reads() as lost:
            observations, raised = await preview.read(semaphore=None)
        return observations, raised, lost.degraded

    async def every() -> list[_MergedRead | None]:
        tasks = [asyncio.ensure_future(one(preview)) for preview in previews]
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        _done, running = await asyncio.wait(tasks, timeout=timeout)
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        return [None if task in running else task.result() for task in tasks]

    loop = asyncio.SelectorEventLoop()
    # This pool passes context on, so every thread a read starts is tracked.
    loop.set_default_executor(ContextCarryingExecutor(thread_name_prefix="same-shape"))
    try:
        return loop.run_until_complete(every())
    finally:
        # Does not join the default executor's threads.
        loop.close()


def _merged_unserved(group: list[RegionResult], merged_spec: Spec) -> tuple[tuple[str, str], ...]:
    """`(role, dcid)` pairs some member's plan serves nothing at and no member serves."""
    unserved = {pair for region in group for pair in region.spec.resolved.unserved_entities}
    served = {
        (entity.role, entity.ref)
        for region in group
        for entity in region.spec.resolved.entities
        if (entity.role, entity.ref) not in region.spec.resolved.unserved_entities
    }
    return tuple(
        (entity.role, entity.ref)
        for entity in merged_spec.resolved.entities
        if (entity.role, entity.ref) in unserved - served
    )


def _merged_unserved_members(group: list[RegionResult]) -> tuple[GraphRef, ...]:
    """Members unserved by every answer in the group."""
    served = {
        member.ref.ref
        for region in group
        for member in region.spec.resolved.members
        if member.ref.ref not in {ref.ref for ref in region.spec.resolved.unserved_members}
    }
    named: dict[str, GraphRef] = {}
    for region in group:
        for ref in region.spec.resolved.unserved_members:
            if ref.ref not in served:
                named.setdefault(ref.ref, ref)
    return tuple(named.values())


def _merged_scope(group: list[RegionResult]) -> ResolvedScope | None:
    scopes = [region.spec.resolved.scope for region in group]
    return next((scope for scope in scopes if scope is not None and scope.unsettled), scopes[0])


def _merged_data_years(group: list[RegionResult]) -> tuple[int, int] | None:
    spans = [years for region in group if (years := region.spec.resolved.data_years)]
    if not spans:
        return None
    return min(first for first, _last in spans), max(last for _first, last in spans)


def _merged_years_with_data(group: list[RegionResult]) -> YearsWithData | None:
    """The union of the members' years with data, or None if any member states none, since its
    absent years may hold data its siblings lack.
    """
    stated = [region.spec.resolved.years_with_data for region in group]
    if any(years is None for years in stated):
        return None
    held: set[int] = set()
    known = True
    for years in stated:
        assert years is not None
        known = known and years.gaps_known
        held |= set(range(years.start_year, years.end_year + 1)) - set(years.gap_years or ())
    start, end = min(held), max(held)
    if not known:
        return YearsWithData(start_year=start, end_year=end, gaps_known=False)
    gaps = [year for year in range(start, end + 1) if year not in held]
    return YearsWithData(start_year=start, end_year=end, gap_years=gaps or None)


def _merged_composite(
    identity: BaseIdentity, member: Spec, *, reads: ComponentReads | None
) -> CompositeMint:
    """Each member was read within the composite's population, so the mint reads none.

    Raises:
        ValueError: `reads` is None.
    """
    if reads is None:
        raise ValueError("a merge of composite answers needs the request's preview reads")
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from dfo_apis.search.retrieval.download import composite_facts
    from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
    from dfo_apis.search.scope.composite import CompositeMint
    from search.engine.region.composite_answer import composite_served

    composite = identity.model_copy(update={"facets": member.definition.identity.facets})
    return CompositeMint(
        identity=composite,
        spec_id=identity_spec_id(composite),
        served=tuple(composite_served(composite, reads=reads)),
        facts=composite_facts(
            reads.coverage,
            identity_version=reads.identity_version,
            catalogue=current_conversion_catalogue(),
        ),
        catalogue=reads.catalogue,
    )


def _merge_group(
    group: list[RegionResult],
    identity_version: IdentityVersion,
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    preview_reads: ComponentReads | None,
) -> RegionResult:
    """Merge at least two regions, or raise `_RefuseMerge`."""
    base_spec = group[0].spec
    _check_merge_gates(group, base_spec)

    base_slots = {_slot_key_t(s): s for s in base_spec.resolved.slots}
    diff_key = _resolve_diff_key(group, base_slots)

    # Identity slots omit where, so entity differences need a separate gate.
    diff_buckets = _identity_entity_bucket_diff(group)
    is_where = diff_key is not None and diff_key[0] == "where"
    merge_allowed = len(diff_buckets) <= 1 if is_where else len(diff_buckets) == 0
    if not merge_allowed:
        raise _RefuseMerge

    merged_slots = _build_merged_slots(group, base_spec, base_slots, diff_key, set_ref_for)
    merged_slot_options, option_axis_facts = _union_slot_options(group, merged_slots)
    all_stat_vars, stat_vars_member_count, stat_vars_member_count_exact = _merge_stat_vars(
        group, is_where, diff_key
    )
    merged_shape = _merge_shape(group, base_spec, is_where)
    inapplicable_slots, unresolved_slots = _merge_slot_flags(group, merged_slots)
    requested_window = _merged_window(group)
    text_recognized, grouped, measure_elected, defaulted = _merge_slot_filter_properties(group)
    measure_partition, measure_siblings = _merge_measure_partition(group)
    open_axis_facts = _union_open_axis_facts(group)
    role_axis_facts, entity_options = _union_role_axis_facts(group)
    bound_facet_axes = _bound_facet_axes(group)
    served_filter = merged_served_filter([r.served_filter for r in group])
    served_members = tuple(member for r in group for member in r.served_members)
    served_plans = tuple(plan for r in group for plan in r.served_plans)

    entities = _union_entities(group)
    # Identity slots omit where, so the hashed entity buckets define the merged identity.
    identity_entities = _union_identity_entities(group)
    open_roles = base_spec.definition.identity.open_roles or ()
    facet_bindings = base_spec.definition.identity.facets
    facets = _merge_resolved_facets(group, bound_facet_axes)
    resolved_sources = _union_sources(group)
    named_groups = [named for region in group for named in spec_named_groups(region.spec)]
    answer = answer_identity(
        merged_shape,
        merged_slots,
        all_stat_vars,
        entities,
        identity_version=identity_version,
        identity_entities=identity_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        facet_bindings=facet_bindings,
        facets=facets,
        resolved_sources=resolved_sources,
        plan=None,
        pin_scope=None,
        named_groups=named_groups,
    )
    # The identity decides which sources the merged plan reads, so it is minted first.
    definition = definition_plan(answer.identity.model_dump(mode="json", exclude_none=True))
    with recording_degraded_reads() as lost:
        counted = _merged_counts(
            group,
            base_spec,
            window=requested_window,
            diff_key=diff_key,
            reads=preview_reads,
            definition=definition,
        )
        plan = counted.plan if counted is not None else None
        if counted is not None and plan is not None and preview_reads is not None:
            all_stat_vars = _dated_by_plan(all_stat_vars, plan)
            slots = bind_when_slot(answer.slots, window=counted.coverage.window)
            qualifier = merged_shape.measurement_qualifier
            facets = _with_plan_facets(
                facets,
                plan,
                group,
                bound_axes=bound_facet_axes,
                source_labels=_source_labels(resolved_sources),
                qualifier=None if qualifier is None else qualifier.ref,
                reads=preview_reads,
            )
            answer = _citing_plan(
                dataclasses.replace(answer, slots=slots, facets=facets), plan, resolved_sources
            )
    composite = (
        _merged_composite(answer.identity, base_spec, reads=preview_reads)
        if _binds_composite(base_spec)
        else None
    )
    headline = counted.headline if counted is not None else None
    if composite is not None and headline is None:
        headline = base_spec.resolved.headline

    merged_spec = build_spec(
        identity_version=identity_version,
        composite=composite,
        answer=answer,
        shape=merged_shape,
        slots=merged_slots,
        stat_vars=all_stat_vars,
        stat_vars_member_count=stat_vars_member_count,
        stat_vars_member_count_exact=stat_vars_member_count_exact,
        walked=_merged_walked(group),
        entities=entities,
        identity_entities=identity_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        coverage=counted.coverage if counted is not None else _merge_coverage(group, base_spec),
        headline=headline,
        plan=plan,
        member_plans=served_plans,
        coverage_index=counted.coverage_index if counted is not None else None,
        resolved_sources=resolved_sources,
        slot_options=merged_slot_options,
        entity_options=entity_options,
        scope=_merged_scope(group),
        inapplicable_slots=inapplicable_slots,
        unresolved_slots=unresolved_slots,
        facet_bindings=facet_bindings,
        facets=facets,
        facet_options=[],
        equivalent_readings=_union_equivalent_readings(group),
        text_recognized_properties=text_recognized,
        grouped_properties=grouped,
        query_qualifiers=_union_query_qualifiers(group),
        # Every member comes from one leg, with one default reading.
        default_reading=base_spec.resolved.trace.default_reading,
        measure_elected_properties=measure_elected,
        defaulted_properties=defaulted,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        role_axis_facts=role_axis_facts,
        named_groups=named_groups,
        measure_served_rows=measure_served_counter(served_filter),
    )
    merged_spec = with_unit_conversion(merged_spec, members=served_members, plans=served_plans)
    if counted is None:
        # With no merged plan, `build_spec` states none of these, so they come from the members.
        resolved = (
            merged_spec.resolved.stating_unserved(_merged_unserved(group, merged_spec))
            .stating_unserved_members(_merged_unserved_members(group))
            .stating_continued(any(region.spec.resolved.continued for region in group))
        )
        if composite is None:
            resolved = resolved.stating_data_years(_merged_data_years(group)).model_copy(
                update={"years_with_data": _merged_years_with_data(group)}
            )
        merged_spec = _with_merged_held_back(
            merged_spec.model_copy(update={"resolved": resolved}), group
        )

    merged_spec, merged_probe, facet_warning = _merge_facet_options(
        group, merged_spec, facet_options_for
    )
    return _finalize_merged_region(
        group,
        merged_spec,
        composite=composite,
        preview_reads=preview_reads,
        preview_read=None if counted is None else _merged_preview_read(group, counted.plan),
        facet_probe=merged_probe,
        facet_warning=facet_warning,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        option_axis_facts=option_axis_facts,
        role_axis_facts=role_axis_facts,
        served_filter=served_filter,
        served_members=served_members,
        served_plans=served_plans,
        lost=lost,
        planned=plan is not None,
    )
