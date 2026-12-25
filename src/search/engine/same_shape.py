"""Merge grounded regions that share a shape.

The merge itself does not make any LLM read. The caller injects the two graph readers a merge can
need: `set_ref_for` names a merged value set, and `facet_options_for` judges the merged spec's
facet options over its merged `FacetProbe`. A merged answer's preview reads its merged
identity, a composite's components, the merged read plan where the merge rebuilds it, or else
one resubmit, through the request clients the caller passes (`preview_reads`): a streamed
merge launches it as a trailing task, and a buffered one reads it in the calling thread
(`_with_merged_preview`).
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
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from search.engine.envelope import now_ms
from search.engine.region.facet_probe import FacetProbe, merge_facet_probes
from search.engine.region.facets import answer_facets, cited_facets
from search.engine.region.observations.dispatch import PreviewRead, _attach_observations
from search.engine.region.option_coverage import (
    count_slot_options,
    measure_served_counter,
    merged_served_filter,
)
from search.engine.region.un_system import member_labels
from search.engine.region.unshown_reads import shows_preview
from search.engine.region.whole_totals import official_donors_facts, whole_total_unpublished_facts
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
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.platform.vocabulary.roles import (
        RoleAxis,
    )
    from search.engine.region.composite_answer import (
        ComponentReads,
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
    )
    from search.engine.region.option_coverage import RoleServedFilter
    from search.engine.region.result import RegionResult
    from search.engine.region.scope_decision import ScopeDecision

ScopeReader = Callable[["RegionResult", "Sequence[RegionResult]"], "ScopeDecision | None"]
"""Decide the scope of a merged region, and the warnings that scope states, from it and
the group it folds (`region.pipeline.merged_scope_choices` bound to the request's coverage
snapshot)."""

FacetOptionsReader = Callable[[FacetProbe], "tuple[list[FacetOptions], Warning | None]"]
"""Build facet options over a probe, with a warning when the read fails
(`option_coverage._maybe_build_facet_options` bound to the request's clients)."""


def five_tuple_key(
    spec: Spec,
) -> tuple[str | None, str | None, str | None, str | None, str | None, bool]:
    """Return the structural key used to group same-shape specs.

    The five dimensions are population type, measured property, stat type,
    qualifier, and denominator. The sixth component distinguishes dangling
    arcs from resolved targets with the same dcid. Each may be ``None`` when
    the `StatVar` does not assert it.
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
    """Return the key that decides which definite regions fold into one answer.

    Regions fold when they share a five-tuple (`five_tuple_key`). A region compared with
    the others (`RegionResult.separate`) keys on its position, so it never folds and
    no other region folds into it. A region whose part excludes sources
    (`RegionResult.excluded_sources`) folds only with regions excluding the same ones, since a
    merged scope reads one set of exclusions (`PartFacts.excluded`), and a part that excludes
    a composite's table must not be offered it beside one that does not.
    `collapse_same_shape` and the combiner's grouping (`conjoin._group_definite_regions`) both
    group by this key.
    """
    if region.separate:
        return ("separate", region.earliest_index)
    if region.excluded_sources:
        return ("excluding", tuple(sorted(region.excluded_sources)), five_tuple_key(region.spec))
    return five_tuple_key(region.spec)


def _slot_key_t(slot) -> tuple[str, str | None]:
    """Return a slot's axis/property key for Slot or SlotOptions."""
    return (slot.key.axis, slot.key.property.ref if slot.key.property else None)


def _slot_signature(slots_by_key: Mapping, key: tuple[str, str | None]) -> tuple[str | None, ...]:
    """Return a comparable slot binding, treating absent and unbound as equal.

    Value and set signatures retain their dcids, so bound/unbound differences
    remain conflicts.
    """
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
    """Union options by slot key, deduplicating values in group order, and count the union
    from the members' unioned counting facts (`_union_option_axis_facts`,
    `option_coverage.count_slot_options`).

    Member-specific options can include resolved recipients, so taking only the
    first member would omit values in a merged BindingSet. A menu or option the unioned facts
    do not count loses its members' counts, which overlapping populations cannot sum. The union is
    capped at ``max_options``. ``truncated`` combines member flags and overflow. First-seen
    order and source are retained. Returns the menus and the facts they were counted from.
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
    """Union each property's counting fact across regions, option by option, so an observation group
    several members serve counts once, its year masks ORed (`measure_election.union_served`).
    A property some member has no fact for is left out, and an option some member leaves
    undecided stays undecided: that member did not count it, so the union cannot be. An
    option whose members elect different periods under `latest` is undecided too, since a
    pick of it on the merged answer reads one period for all of them."""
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
    """Judge the merged spec's facet options over the members' merged probe.

    The merged probe covers every member's statistical variables and entities, the merged spec's preview
    window and the shared pins, so an offered value is one a pin on the merged spec serves.
    A value every merged `StatVar` includes is offered by at least one member, so a group whose
    members offer nothing. No read is needed. Returns the spec with its
    options, the merged probe, and the read's warning. A group that offers options without
    a probe on every member, or without `facet_options_for`, is a caller error.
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
    """Union member twins by ``spec_id`` in group order, or return ``None``.

    The merged spec spans every member's statistical variables, so it needs each member's twins.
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
    """Union qualifier records in group order, one per text, offsets, operation and
    selected codes.

    Records alike in those five are one record, and first-seen keeps the base member's
    verdict. Records of one text that sit at different offsets, or that a union
    or refinement joined to different codes (`ResolvedQualifier.selected`), all survive,
    so the merged trace keeps every member's operation.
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


def _simplify_merged_union(refs: list[GraphRef]) -> list[GraphRef]:
    """Drop each of `refs` that descends from another of them.

    A fold reads its members as a union, as the bind of one part reads codes a union
    connective joins (`phase_rank_bind._combine_matches`): HIV/AIDS (13040) folded with
    reproductive health (130) binds 130, since 130 already includes 13040. Codes that do not
    nest keep their values, so health (120) and HIV/AIDS (13040) stay a set.
    """
    index = get_index()
    nested = {
        descendant
        for ref in refs
        for descendant in index.descendants(ref.ref)
        if descendant != ref.ref
    }
    return [ref for ref in refs if ref.ref not in nested]


def _union_open_axis_facts(group: list[RegionResult]) -> tuple[OpenAxisFact, ...]:
    """Union each property's per-member values across the group.

    A where-axis merge can serve one `StatVar` in several members, so the union is keyed
    by member dcid and counts each served `StatVar` once. A member with no fact for a
    property serves no `StatVar` asserting it, so its served statistical variables count as undeclared
    there. Properties keep first-seen group order.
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
    """The statistical variables ``region`` serves.

    Every axis fact keys all served members. A region with no fact reads its
    Spec's members.
    """
    if region.open_axis_facts:
        return list(region.open_axis_facts[0].member_values)
    return [sv.ref.ref for sv in region.spec.resolved.members]


def _merge_option_dcids(opts: Sequence[EntityOptions]) -> tuple[list, set[str]]:
    """Merge entity options by dcid in first-seen order, returning values and dcids."""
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

    Open role populations can overlap across members, so the merged count is the size of
    the union of the members' populations (`RegionResult.role_axis_facts`). It is known
    only when every member records the role's population. The role's options are the
    members' lists merged by dcid in group order when every member lists the role in
    full. Otherwise they are withheld as a single answer withholds them
    (`option_coverage._entity_options_count_only`): an empty list, truncated unless the
    merged population is known to be empty. Entity options without role facts are
    bound-axis seed lists. Union and cap them without creating a role fact.

    Returns one role-fact input and matching option entry per named role, in
    first-seen group order.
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
            # Bound-axis seed options have no open-role population to count.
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
    """Return request-bound facet axes across the group.

    Bound means ``basis == "bound"`` or a unit facet has ``request_basis``.
    Merge gates compare these values because they come from the request, not
    observation enrichment.
    """
    axes: set[str] = set()
    for r in group:
        for axis, facet in r.spec.resolved.facets.items():
            if facet.basis == "bound" or facet.request_basis is not None:
                axes.add(axis)
    return axes


def _merge_resolved_facets(
    group: list[RegionResult], bound_axes: set[str]
) -> dict[str, ResolvedFacet]:
    """Merge resolved facets, keeping request-bound axes unchanged.

    Other axes retain one reference only when every member reports the same
    scalar selection. Missing values, differing refs, or any ``per_series``
    selection produce a merged ``per_series`` facet, which on the unit axis lists every
    member's units in group order. The unit axis states the union of its members' price
    bases (`ResolvedFacet.prices`), unstated where some member states none, and of those
    the bases no member infers (`ResolvedFacet.stated_prices`).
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
    """`answer` citing the sources the merged read plan `plan` serves. The plan elects once over
    every member's groups, so it may serve fewer than `read`, the sources the members elected
    apart, and one no member elected. The identity stays the one minted over `read`, whose
    dataset family publishes every source `plan` serves (`_merged_counts`)."""
    served = provenance_refs(citable_source_ids(cited_facets(plan)), _source_labels(read))
    return dataclasses.replace(answer, resolved_sources=elected_sources(served, answer.identity))


class _HeldFacets(NamedTuple):
    """What the answers of a group state of the methods and units they serve or offer: each
    ref's label, None where its answer found none, and each unit's currency, None where it is
    no currency."""

    labels: dict[str, str | None]
    currencies: dict[str, str | None]


def _held_facets(group: Sequence[RegionResult]) -> _HeldFacets:
    """The labels and currencies the answers of `group` state (`ResolvedSpec.facets`), then
    the labels their facet options give. An option labelled with its own ref has no label. A
    unit with no `prices` may have lost its currency read, so its currency is not held."""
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
    """`facets` with every axis the caller left unbound as the merged read plan `plan` serves
    it, which is how a resolve of the merged identity states it (`facets.answer_facets`). An
    axis no served facet declares is left out.

    Labels and currencies are the ones the answers of `group` state (`_held_facets`), so the
    usual merge reads no graph. A method or unit none of them holds is read through
    `reads.graph` under the fail-open budget. A lost read leaves that value without its label,
    or the unit without its currency and price basis, and notes a degraded read."""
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
    # A facet states a label for one shared ref alone, and a bound axis is left as bound.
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
        with fail_open_reads("merged facet labels", budget_s=budget_s, about={"dcids": missing}):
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
    """`stat_vars` with the first and last dates the merged read plan `plan` serves for each."""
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
    """The price bases a merged unit facet states: `ResolvedFacet.prices`, the union of
    prices in `facets`, current before constant, and `ResolvedFacet.stated_prices`, those that
    no facet infers. Both None where a member has no unit facet (`every_member` false)
    or some facet states none."""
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
    """Union displayed entities by ``(role, dcid)`` in group order.

    One dcid can appear under different roles across members.
    """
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
    """Union the members' cited sources by dcid in group order. Each member cites the
    sources its read plan serves. A merge that rebuilds its read plan cites that plan's
    (`_merge_group`)."""
    sources: dict[str, ProvenanceRef] = {}
    for r in group:
        for source in r.spec.resolved.trace.resolved_sources:
            sources.setdefault(source.ref, source)
    return list(sources.values())


def _identity_entity_bucket_diff(group: list[RegionResult]) -> set[str]:
    """Return identity role buckets whose dcid sets differ across members.

    Missing buckets count as empty. The merge gate uses this to catch entity
    differences hidden from slot comparisons. Non-where merges require equal
    buckets; a where merge may differ in one, but a second signals another axis.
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
    """Union identity entities from the buckets that fed each member's spec id.

    Use definition buckets rather than displayed entities: the dev-finance
    ``place_as_constraint=False`` path collapses displayed roles to a subject,
    while identity still distinguishes provider from recipient. Deduplicate by
    ``(role_key, dcid)`` in group order. Rebuilt display fields do not affect the
    hash, which reads only role and dcid.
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
    set_ref_for: Callable[[list[str]], GraphRef | None] | None = None,
    facet_options_for: FacetOptionsReader | None = None,
    scope_for: ScopeReader | None = None,
    preview_reads: ComponentReads | None = None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge definite regions with the same fold key (`fold_key`) when their identities
    align.

    A multi-member group must share its window, scope, identity facets,
    ``unit_lexicon_version``, ``declaration_version``, and request-bound facet
    values. Unbound resolved facets may vary.
    Slot comparison treats an absent slot like ``BindingUnbound``.

    The group merges in either case:
    - No binding differs and at least one unbound slot appears in only some
      members. Union the slot rosters without adding a ``BindingSet``.
    - Exactly one slot differs, every member binds it to a value or, off the where axis,
      a set (a value reads as a set of one), different sets are disjoint, the union has
      at least two distinct refs, and entity buckets meet the
      dimensionality rule. The refs drop each one nested under another
      (`_simplify_merged_union`), and one ref left binds a value.

    A member answering a dataset_resubmit's posted identity (`RegionResult.posted_identity`)
    refuses a merge that would drop one of its codes under another member's, since a posted
    Spec answers the figure its identity names (`_build_merged_slots`).

    A ``where`` difference may widen one identity-entity bucket. Roster-only
    and other slot merges require identical buckets. Otherwise the merge would
    claim combinations no member resolved. Differing resolved facets merge as
    ``per_series`` when members select different values. Failed gates, exact duplicates, or
    multiple differing slots keep the first region and return the rest as
    ``SAME_SHAPE_MULTISLOT`` residuals.

    Merges rebuild the spec id and slot filters, union slot and entity options, judge
    facet options over the merged spec (`_merge_facet_options`), preserve shared
    identity facets, and set ``earliest_index`` to the group's minimum. A merged region
    states the scope ``scope_for`` builds over the merged identity, none without it, and a
    group whose scope compiles to another identity does not merge (`_collapse_group`). A group
    of composite answers merges into the composite over the merged identity, minted from the
    members' facets (`_merged_composite`), and refuses without ``preview_reads``, the
    request's clients. Where its members preview, a merged region previews the read of its
    merged identity through ``preview_reads`` (`_with_merged_preview`). The merged regions
    whose members embed their previews read theirs together in the calling thread
    (`_read_merged_previews`). Returns
    effective regions and residual ``(variable_text, earliest_index)`` pairs.
    ``variable_text`` may be ``None`` for dataset-resubmit entries.
    """
    if not definite:
        return [], []

    groups: dict[tuple, list[RegionResult]] = {}
    for r in definite:
        groups.setdefault(fold_key(r), []).append(r)

    effective: list[RegionResult] = []
    residual_texts: list[tuple[str | None, int]] = []
    # The merged regions whose members embed their previews, which read theirs here.
    buffered: list[RegionResult] = []
    for group in groups.values():
        group_effective, group_residual = _collapse_group(
            group, set_ref_for, facet_options_for, scope_for, preview_reads
        )
        merged = group_effective[0]
        if merged.observations_relaunch is not None and any(
            r.spec.resolved.observations is not None for r in group
        ):
            buffered.append(merged)
        effective.extend(group_effective)
        residual_texts.extend(group_residual)
    if buffered:
        read = dict(zip(map(id, buffered), _read_merged_previews(buffered), strict=True))
        effective = [read.get(id(r), r) for r in effective]
    return effective, residual_texts


class _RefuseMerge(Exception):
    """Internal signal that a group fails a merge gate."""


def _collapse_group(
    group: list[RegionResult],
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    scope_for: ScopeReader | None,
    preview_reads: ComponentReads | None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge one group; keep the first member and residualise the rest on refusal, so each
    member answers its Spec. A group of composite answers, which merges into the
    composite over the merged identity (`_with_merged_preview`), refuses without
    `preview_reads`. The merged region states the scope `scope_for` decides over its
    identity, none without it, and carries that decision (`RegionResult.scope_decision`). It
    carries none of its members' `stated_choice_not_applied` warnings: each part of the group
    states the rows of that scope its own words stated and their warnings
    (`conjoin._merged_part_scope`, `conjoin._merged_stated_warnings`).

    A group whose merged answer no one dataset family holds (`FamilyUnplaced`) refuses too.

    A group whose merged scope compiles to another identity refuses, and the whole group
    answers apart: the members' entries would label the merged answer with a choice it does
    not serve, as bilateral ODA folded with DAC1's total, whose union keeps the total alone
    (`_simplify_merged_union`), would label the total bilateral."""
    if len(group) == 1:
        return [group[0]], []
    try:
        if preview_reads is None and _binds_composite(group[0].spec):
            raise _RefuseMerge
        merged_region = _merge_group(group, set_ref_for, facet_options_for, preview_reads)
        decision = scope_for(merged_region, group) if scope_for is not None else None
        scope = None if decision is None else decision.scope
        if scope is not None and scope.compiled.spec_id != merged_region.spec.spec_id:
            raise _RefuseMerge
    except (_RefuseMerge, FamilyUnplaced):
        residual = [(r.variable_text, r.earliest_index) for r in group[1:]]
        return [group[0]], residual
    return [dataclasses.replace(merged_region, scope_choices=scope, scope_decision=decision)], []


def _binds_composite(spec: Spec) -> bool:
    """Whether `spec`'s identity binds a declared composite provenance
    (`dfo_data_tools.indexes.code_index.model.composites.binds_composite`)."""
    return binds_composite(spec.definition.identity.model_dump(mode="json", include={"facets"}))


def _stated_scope(spec: Spec) -> tuple[EntityRoleKey, list[ResolvedEntity]] | None:
    """The axis and members of `spec`'s defaulted scope, without whether the place check
    behind it settled (`ResolvedScope.unsettled`), which the merge states for the group
    (`_merged_scope`). None when it defaulted none."""
    scope = spec.resolved.scope
    return None if scope is None else (scope.axis, scope.members)


def _check_merge_gates(group: list[RegionResult], base_spec: Spec) -> None:
    """Reject differences in shared window, scope, identity facets and open roles, trace
    versions, or request-bound facet values, and a composite answer beside one that is not
    (`_binds_composite`).

    These fields become group-wide after merging, so a difference would be lost. The
    windows are compared without their opt-in (`TimeWindow.include`), which each member
    settles from runs in its read, and which the merge settles again for the
    union (`_merged_window`).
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
    # A composite answer merges only with composites, so the merge mints the composite.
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
    """Return the sole differing key, or ``None`` for an asymmetric unbound roster.

    Absent and explicit unbound slots compare equal. Refuse exact duplicates
    and groups with multiple differing keys.
    """
    member_slots_by_key: list[Mapping[tuple[str, str | None], object]] = [base_slots]
    all_keys: set[tuple[str, str | None]] = set(base_slots)
    for r in group[1:]:
        r_slots = {_slot_key_t(s): s for s in r.spec.resolved.slots}
        member_slots_by_key.append(r_slots)
        all_keys |= set(r_slots)

    # Presence distinguishes exact duplicates from differing unbound rosters.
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
    """Build merged slots from a roster union or the union of one differing binding.

    A ``None`` key unions unbound slots after the base roster. Otherwise every
    member must bind the differing slot to graph refs, a value as a set of one and a set
    only off the where axis. Different sets must be disjoint, and the
    sets must union to at least two distinct refs. Each ref nested under another drops
    (`_simplify_merged_union`), except that a member answering a posted identity
    (`RegionResult.posted_identity`) refuses a merge that would drop one of its codes. One
    ref left binds a ``BindingValue``, more bind a ``BindingSet``. The set keeps the
    ``set_ref`` of a member whose set it equals, else ``set_ref_for`` labels it, on what/how
    only because ``isPartOf`` also represents geographic containment.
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
    if len(diff_refs) < 2:
        raise _RefuseMerge
    kept = _simplify_merged_union(diff_refs)
    dropped = {ref.ref for ref in diff_refs} - {ref.ref for ref in kept}
    if any(
        region.posted_identity and codes & dropped
        for region, codes in zip(group, member_codes, strict=True)
    ):
        # A posted Spec answers the figure its identity names.
        raise _RefuseMerge
    diff_refs = kept

    # Slot values may be enum values, so retain the source value_kind.
    source_vk = member_values[0][0].value_kind
    values = [SlotValue(ref=ref, value_kind=source_vk) for ref in diff_refs]
    binding: BindingValue | BindingSet
    if len(values) == 1:
        binding = BindingValue(value=values[0])
    else:
        # A member whose set the merge leaves whole keeps naming its group.
        merged_codes = frozenset(ref.ref for ref in diff_refs)
        merged_set_ref = next(
            (
                b.set_ref
                for b, codes in zip(bindings, member_codes, strict=True)
                if isinstance(b, BindingSet) and b.set_ref is not None and codes == merged_codes
            ),
            None,
        )
        if merged_set_ref is None and diff_key[0] in ("what", "how") and set_ref_for is not None:
            merged_set_ref = set_ref_for([r.ref for r in diff_refs])
        binding = BindingSet(values=values, set_ref=merged_set_ref)
    return [
        sl.model_copy(update={"binding": binding}) if _slot_key_t(sl) == diff_key else sl
        for sl in base_spec.resolved.slots
    ]


def _merge_stat_vars(
    group: list[RegionResult],
    is_where: bool,
    diff_key: tuple[str, str | None] | None,
) -> tuple[list[StatVar], int, bool]:
    """Union the members' served statistical variables by ref and derive the merged population count.

    Where merges can overlap, the larger of the union size and
    ``max(member_count)`` is a lower bound. Roster-only merges share
    one identity, so the maximum is exact when any member's count is exact. Other
    slot differences can also overlap when a `StatVar` omits that constraint. Their
    union count is exact only when every member count is exact and the member serves
    that many statistical variables. Otherwise use the larger of the union size and the largest
    member count as a lower bound.
    """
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
    """Recompute shape population metadata across the merged group.

    Count the union of admitted dcids only when every population is present and exact,
    and the merge is not on the where axis. Otherwise report the largest admitted population
    as a lower bound, counting a part with no measured population by its shape's
    `member_count`. A part's `member_count` is a family size wherever it states a digest, so
    it stands for the part's admitted members only where no population was measured.
    `build_spec` states the merged Spec's `member_digest`, and labels the
    shape for the merged members from the label the base's shape was built with
    (`ResolvedSpec.built_shape_label`).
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
    """The mint's statement about the members of every merged Spec when each states the
    same served count and family digest for the same walk (`walk_key`). A where-axis merge
    binds one identity's members at more places, so `build_spec` keeps the statement.
    It states none for a merge whose identity the parts' walk does not resolve
    (`stated_members`). A Spec stating a digest counts that family as its
    `shape.member_count`, which the statement includes as its family count."""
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
    """Return the merged spec's (inapplicable_slots, unresolved_slots), sorted.

    Inapplicable properties intersect across members. Unresolved properties
    union, then exclude properties bound in the merged slots.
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


def _slot_codes(slot: Slot) -> frozenset[str]:
    """The codes a slot binds, a value as a set of one, and none for an unbound slot."""
    binding = slot.binding
    if isinstance(binding, BindingValue):
        values = [binding.value]
    elif isinstance(binding, BindingSet):
        values = binding.values
    else:
        return frozenset()
    return frozenset(value.ref.ref for value in values if value.ref is not None)


def _read_members(
    group: list[RegionResult],
    merged_slots: list[Slot],
    diff_key: tuple[str, str | None] | None,
) -> list[RegionResult] | None:
    """The members whose plans a resolve of the merged identity reads: every member, save one
    binding the differing slot only to codes nested under another member's, which the merged
    identity drops (`_simplify_merged_union`). None where a member binds both a code the
    identity keeps and one it drops, since its plan reads the observations for both."""
    if diff_key is None:
        return group
    (merged,) = (slot for slot in merged_slots if _slot_key_t(slot) == diff_key)
    kept = _slot_codes(merged)
    members: list[RegionResult] = []
    for region in group:
        (slot,) = (s for s in region.spec.resolved.slots if _slot_key_t(s) == diff_key)
        codes = _slot_codes(slot)
        if codes <= kept:
            members.append(region)
        elif codes & kept:
            return None
    return members


class _MergedCounts(NamedTuple):
    """The merged answer's read plan (`merged_plan.merged_read_plan`), and the coverage and
    headline stated from it, read from the request's coverage index."""

    plan: ReadPlan
    coverage: Coverage
    headline: Headline | None
    coverage_index: CoverageIndex


def _without_opt_in(window: RequestedWindow | None) -> RequestedWindow | None:
    """`window` without its opt-in (`TimeWindow.include`): the years it asks for."""
    return window.model_copy(update={"include": None}) if isinstance(window, TimeWindow) else window


def _merged_window(group: list[RegionResult]) -> RequestedWindow | None:
    """The window the merged answer of `group` requests: the years every member asks for,
    which the merge gate contains them to (`_check_merge_gates`), opting in to each kind some
    member's window opts in to. Each member settled its opt-in as the kinds of the runs its
    read includes inside the window that the request may serve (`facets.settled_opt_in`), so
    their union is the opt-in the union of the members' runs settles."""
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
    """`spec`, the merged answer of `group` with no merged read plan, stating the runs its
    members state (`Coverage.held_back`), merged per kind and source and each served as the
    merged identity's window serves it (`held_back.merged_held_back`). The result combines
    runs across member reads the same way a composite combines its components' runs."""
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
    """The read plan a resolve of the merged identity builds, rebuilt in memory from the
    plans of `group`, the members whose codes that identity keeps (`_read_members`), and the
    coverage and headline a single answer states from its plan
    (`coverage.answer_coverage` in the members' `RegionResult.coverage_form`,
    `coverage.answer_headline`), so `build_spec` states the merged answer's download from it
    too. With identical slots, members have one identity. Use the base's plan alone.

    A member's plan narrowed to its twin cluster's currency (`facets.cluster_currency_filter`)
    is narrowed as the merged one is: that narrowing binds the identity's unit to the units it
    keeps (`facets.cluster_currency_binding`), the merge gate requires the same identity
    facet binding for every member, and a resolve of the merged identity keeps a facet by that
    binding, which keeps exactly the facets each member's narrowing kept.

    The plans are read under `window`, the merged answer's (`_merged_window`), whose opt-in
    each states (`read_plan.opted_in`).

    `definition` is the merged identity's definition plan. The merged plan elects only among
    the facets it admits (`DefinitionPlan.admits_facet`), those of the datasets its family
    publishes, as a resubmit of the identity does (`resubmit_request.plan_scoped_reads`).
    Raises `_RefuseMerge` when none of them serves a row, so the members answer apart.

    The result is None, and the merged spec states the coverage, excluded runs, unserved
    entities and members, data years and continuation the members state (`_merge_coverage`,
    `_with_merged_held_back`, `_merged_unserved`) and no download, where

    - `reads`, the request's clients, is absent;
    - the merge is a composite, which states its components' download and years
      (`_merged_composite`).
    - a member's plan was narrowed to the units a unit request elected over that member's
      group (`RegionResult.units_elected`), which a resolve of the merged identity elects over
      the merged group.
    - a member has no single plan, or the members state coverage in different forms;
    - `merged_read_plan` cannot rebuild the plan without a read."""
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
    # Each member's plan includes every excluded kind its request may opt into and states
    # the opt-in its runs settle, so it states the merged window's alike.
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
    """The facts of every member the answers of `group` preview, by StatVar."""
    return {
        dcid: facts
        for region in group
        if region.preview_read is not None
        for dcid, facts in (region.preview_read.member_facts or {}).items()
    }


def _merged_preview_read(group: list[RegionResult], plan: ReadPlan) -> PreviewRead | None:
    """What a read of the merged answer's read plan `plan` (`_merged_counts`) previews, built
    from what each member of `group` previews (`RegionResult.preview_read`): the members'
    statistical variables and member facts unioned, and their entities unioned by role, each in group
    order. The preview reads the variables `plan` serves from that union
    (`fetch._build_observations`). The facet filter, the places a scope-defaulted bulk read
    names, the request-form unit, the elected unit selections and the party-totals cut apply to
    the whole merged identity, so the members must agree on every one. The result is None where a member has no
    preview read, the members name different roles, or they disagree on any of those five."""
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
    """Downgrade exact coverage because its count covers only the base member, for a merge
    whose plan `_merged_counts` does not rebuild.

    Preserve positive ``has_data`` from any member. This pure merge cannot
    recount observations over the union.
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
    """Union slot-filter properties by provenance across the group: the text-recognised,
    the grouped, the measure-elected and the defaulted.

    Query-recognised properties outrank measure elections, which outrank
    defaults. Subtraction keeps each property in one set, as ``build_spec``
    requires. A property every member that names it binds by a sector concept's declared
    grouping is grouped on the merge, and text-recognised too, as ``build_spec`` requires.
    A slot filter states one provenance, so a property one member grouped and another
    named by its code ("health and education") is only text-recognised, which applies to
    every value it binds.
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
    """Keep the partition only when every member agrees on its values.

    ``build_spec`` re-mints siblings against the merged identity.
    """
    partition_values = {
        r.measure_partition.values if r.measure_partition is not None else None for r in group
    }
    if len(partition_values) == 1 and group[0].measure_partition is not None:
        return group[0].measure_partition, group[0].measure_siblings
    return None, ()


def _dedupe_merged_warnings(warnings: Sequence[Warning]) -> tuple[Warning, ...]:
    """Keep one warning per (code, severity, message, spec_id), in first-seen key order.

    Members' ``elected_shape_no_data`` warnings share a key but name their readings,
    so the kept warning's ``no_data`` and ``elected`` become the first-seen unions.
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
    """The shape labels an ``elected_shape_no_data`` warning lists under ``name``."""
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
    degraded: bool = False,
) -> RegionResult:
    """Assemble the merged region and preserve group-wide trace data.

    Copy the agreed lexicon and declaration versions from the base spec.
    Clear pending option tasks so enrichment can relaunch them for the new
    spec id, and retain place-option relaunch state. Remap group warnings to the merged spec
    id so they remain attached to their result, and add the facet-options read's warning.
    A member's `stated_choice_not_applied` warning is dropped. Each part of the group states
    its own from the merged scope (`conjoin._merged_stated_warnings`), so each has its
    `dropped_entries` row there.
    The merged region is one answer, so a warning several members raise appears once. Its
    preview is a read of the merged identity, of `preview_read` where the merge rebuilt its
    read plan (`_with_merged_preview`). `composite` is the composite `merged_spec` was
    minted as (`_merged_composite`), None where the merge minted none. `degraded` says whether
    the merge lost a read of its own, which marks the region as a member's lost read does.
    """
    base_resolved = group[0].spec.resolved
    merged_spec = merged_spec.model_copy(
        update={
            "resolved": merged_spec.resolved.stating_unit_lexicon_version(
                base_resolved.unit_lexicon_version
            ).stating_declaration_version(base_resolved.declaration_version)
        }
    )

    group_spec_ids = {r.spec.spec_id for r in group}
    remapped = (
        w.model_copy(update={"spec_id": merged_spec.spec_id}) if w.spec_id in group_spec_ids else w
        for r in group
        for w in r.warnings
        if not (w.code == STATED_CHOICE_NOT_APPLIED and w.spec_id in group_spec_ids)
    )
    facet_warnings = (facet_warning,) if facet_warning is not None else ()
    # The merged answer is one part whose `asked` records every member's question, so a
    # side or whole population any member named reads as named, with the parties every
    # member's text named, and its unpublished
    # wholes are read against the merged Spec, as a rebuilt part reads them
    # (`asked.restored_question`).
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
        warnings=_dedupe_merged_warnings((*remapped, *facet_warnings)),
        timing_by_step=dict(group[0].timing_by_step),
        earliest_index=min(r.earliest_index for r in group),
        slot_options_task=None,
        place_options_task=None,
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
        # The merged answer states every member's notes, so its `asked` records each word.
        noted_words=tuple(dict.fromkeys(word for r in group for word in r.noted_words)),
        noted_warnings=_dedupe_merged_warnings([w for r in group for w in r.noted_warnings]),
        # A fact survives with its warning, so every member's facts retain.
        departure_facts={key: fact for r in group for key, fact in r.departure_facts.items()},
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        option_axis_facts=option_axis_facts,
        role_axis_facts=tuple(role_axis_facts),
        served_filter=served_filter,
        served_members=served_members,
        served_plans=served_plans,
        degraded=degraded or any(region.degraded for region in group),
    )
    return _with_merged_preview(
        merged, group, reads=preview_reads, preview_read=preview_read, composite=composite
    )


def _merged_entity_refs(group: Sequence[RegionResult]) -> dict[str, tuple[str, ...]]:
    """The places each entity text of any member of `group` binds
    (`RegionResult.entity_refs`), a text two members share binding the places of both."""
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
    """`merged`, the region `group` merged into, with the relaunch that previews it when the
    members preview. The shared composite binding (`_binds_composite`) chooses the relaunch.
    A group of composite answers
    merges into the composite over the merged identity, minted as `composite`
    (`_merged_composite`), whose `CompositeRelaunch` reads the components it serves to the
    later of the deadline of `reads` and the latest any member's reads ran to
    (`RegionResult.reads_deadline`), and whose `role_scope_defaulted` warnings count the
    composite's parties (`CompositeMint.role_scope_warnings`). Its trailing slot and place
    options read the one table the merge resolved, so it includes none. With `preview_read`,
    what a read of the merged read plan the merge rebuilt previews
    (`_merged_preview_read`), any other merge reads that, as one answer reads its preview,
    and states it as its `preview_read` (`composite_answer.PlanPreview`), so its preview and
    its download come from one plan, unless the merged answer does not show it
    (`unshown_reads.shows_preview`). Without it, it previews by one resubmit of its identity
    (`composite_answer.IdentityPreview`). Each reads through `reads`, the request's clients.
    Replace member preview warnings with the merged preview's warnings.
    Where the members do not preview, the merged region reads no preview.

    Where the members stream their previews, `enrichment._reconcile_after_collapse` launches
    the relaunch and cancels the members' tasks. Where they embed them,
    `collapse_same_shape` reads it (`_read_merged_previews`).

    Raises `ValueError` when the members are composite answers or preview and `reads` is
    None: every door that combines previewing regions passes its clients, and
    `_collapse_group` refuses a composite group without them."""
    streamed = any(r.observations_relaunch is not None for r in group)
    embedded = any(r.spec.resolved.observations is not None for r in group)
    previews = streamed or embedded
    binds = _binds_composite(group[0].spec)
    unread = dataclasses.replace(
        merged, observations_task=None, observations_relaunch=None, preview_read=None
    )
    if not previews and not binds:
        return unread
    if reads is None:
        raise ValueError(
            "a merge of composite or previewing regions needs the request's preview reads"
        )
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from search.engine.region.composite_answer import (
        PREVIEW_WARNING_CODES,
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
    )

    # The codes only a preview read raises, without `un_system_unavailable`, which a member's
    # resolve can raise too.
    member_codes = (PREVIEW_WARNING_CODES - {UN_SYSTEM_UNAVAILABLE}) | {DEFLATOR_PROJECTED}
    warnings = tuple(w for w in merged.warnings if w.code not in member_codes)
    unread = dataclasses.replace(unread, warnings=warnings)
    if not binds and preview_read is not None:
        if not shows_preview(preview_read, merged.spec):
            return dataclasses.replace(unread, preview_read=preview_read)
        return dataclasses.replace(
            unread,
            preview_read=preview_read,
            observations_relaunch=PlanPreview(
                preview=preview_read,
                reads=reads,
                variable_labels=member_labels((merged.spec,)),
            ),
        )
    if not binds:
        return dataclasses.replace(
            unread, observations_relaunch=IdentityPreview(spec=merged.spec, reads=reads)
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
    relaunch = CompositeRelaunch(
        spec=merged.spec, reads=reads, served=None if composite is None else composite.served
    )
    return dataclasses.replace(
        unread,
        warnings=warnings,
        slot_options_relaunch=None,
        place_options_relaunch=None,
        observations_relaunch=relaunch if previews else None,
    )


_COMBINE_TAIL_S = 0.25
"""How long before the deadline of the reads' clients (`ComponentReads.deadline`, the bound
the door awaits the combine under) the merged reads end, leaving the combine time to embed
them and build the response in memory."""


def _read_merged_previews(pending: Sequence[RegionResult]) -> list[RegionResult]:
    """Each of `pending`, merged regions whose members embedded their previews, embedding the
    preview its relaunch reads (`_with_merged_preview`), as one answer's buffered preview is
    (`dispatch._attach_observations`), with its relaunch dropped.

    The reads run together on an event loop in the calling thread, a worker
    thread off the request's loop (`combine_regions`), without taking a permit from the request
    semaphore, which belongs to the request's loop. The loop's tasks copy the thread's
    context, so the request deadline, the catalogue and the bound below reach every read.
    A merged preview is its answer's preview, a full observation read, so like a single
    answer's buffered preview it reads to the deadline without using the fail-open budget: the
    latest read deadline (`ComponentReads.deadline`) less `_COMBINE_TAIL_S`,
    so the reads end before the door's bound on the combine. A read still running at that
    bound is cut: it previews its omission (`cut_merged_preview`) and notes a degraded
    read, as does a read that swallowed one, so no cache stores its region. Abandoned
    worker threads run on, and the loop does not wait for them. The reads are timed as the
    `merged_preview` step. A code fault in a read propagates."""
    from search.engine.region.composite_answer import (
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
        cut_merged_preview,
    )

    started = now_ms()
    relaunches: list[CompositeRelaunch | IdentityPreview | PlanPreview] = []
    for region in pending:
        relaunch = region.observations_relaunch
        assert isinstance(relaunch, CompositeRelaunch | IdentityPreview | PlanPreview)
        relaunches.append(relaunch)
    # A composite's reads run to its latest member's (`_with_merged_preview`), which may pass
    # the deadline in the request's client configuration.
    deadlines = [r.reads.deadline for r in relaunches if r.reads.deadline is not None]
    bound = bounded_deadline(max(deadlines) - _COMBINE_TAIL_S if deadlines else None)
    with request_deadline(bound) if bound is not None else nullcontext():
        bounded = [
            dataclasses.replace(relaunch, reads=dataclasses.replace(relaunch.reads, deadline=bound))
            for relaunch in relaunches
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
            # With no merged plan, the list joins what each member's own plan serves, and the
            # merged answer can serve fewer: at the latest year a member's can end earlier.
            # The preview, read under the merged identity, names what the answer serves.
            spec = _without_per_series_members(spec)
        read.append(
            dataclasses.replace(
                region,
                specs=(spec,),
                warnings=tuple(warnings),
                degraded=region.degraded or degraded,
                observations_relaunch=None,
                timing_by_step={**region.timing_by_step, "merged_preview": elapsed},
            )
        )
    return read


def _without_per_series_members(spec: Spec) -> Spec:
    """`spec` with no `per_series_members`, so its preview names those variables."""
    stat_vars = spec.resolved.stat_vars.model_copy(update={"per_series_members": None})
    resolved = spec.resolved.model_copy(update={"stat_vars": stat_vars})
    return spec.model_copy(update={"resolved": resolved})


type _MergedRead = tuple[SpecObservations, tuple[Warning, ...], bool]


def _run_together(
    relaunches: Sequence[CompositeRelaunch | IdentityPreview | PlanPreview],
    *,
    deadline: float | None,
) -> list[_MergedRead | None]:
    """Each of `relaunches` read (`read`), with whether it swallowed a read, all together on
    a new event loop run in the calling thread until `deadline` (to the end with none), and
    None for a read still running then, which is cancelled. The loop is closed without
    waiting for the worker threads its reads started, so a stalled thread has nothing past
    `deadline`."""

    async def one(relaunch: CompositeRelaunch | IdentityPreview | PlanPreview) -> _MergedRead:
        with recording_degraded_reads() as lost:
            observations, raised = await relaunch.read(semaphore=None)
        return observations, raised, lost.degraded

    async def every() -> list[_MergedRead | None]:
        tasks = [asyncio.ensure_future(one(relaunch)) for relaunch in relaunches]
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        _done, running = await asyncio.wait(tasks, timeout=timeout)
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        return [None if task in running else task.result() for task in tasks]

    loop = asyncio.SelectorEventLoop()
    # A pool that passes context on, so every thread a read starts is tracked as the platform's are.
    loop.set_default_executor(ContextCarryingExecutor(thread_name_prefix="same-shape"))
    try:
        return loop.run_until_complete(every())
    finally:
        # Shuts the loop's default executor down without joining its threads.
        loop.close()


def _merged_unserved(group: list[RegionResult], merged_spec: Spec) -> tuple[tuple[str, str], ...]:
    """The merged Spec's `unserved_entities`: the `(role, dcid)` pairs some member's read
    plan serves no point at (`ResolvedSpec.unserved_entities`) and no member serves, in the
    merged Spec's entity order. A member serves its listed role entities except those it
    lists as unserved. A place served by any member on a role is served by the merge."""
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
    """The merged Spec's `unserved_members`: refs from `ResolvedSpec.unserved_members`
    that no answer in the group serves, in group order, once each."""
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
    """The scope the members share, `unsettled` when any member's is."""
    scopes = [region.spec.resolved.scope for region in group]
    return next((scope for scope in scopes if scope is not None and scope.unsettled), scopes[0])


def _merged_data_years(group: list[RegionResult]) -> tuple[int, int] | None:
    """The merged Spec's `data_years`: the earliest first and latest last year over the
    members' spans (`ResolvedSpec.data_years`), or `None` if none states a span."""
    spans = [years for region in group if (years := region.spec.resolved.data_years)]
    if not spans:
        return None
    return min(first for first, _last in spans), max(last for _first, last in spans)


def _merged_years_with_data(group: list[RegionResult]) -> YearsWithData | None:
    """The merged Spec's `years_with_data`: the union of the years the members state, with
    the gaps recomputed over the union, `None` when any member states none (a member's
    absent years may hold data its siblings lack). The union's gaps are unknown when any
    member's are."""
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
    """The composite a merge of composite answers mints its Spec as
    (`spec_build.build_spec(composite=)`): `identity`, the merged table identity, binding
    `member`'s facets, the composite provenance among them, which the merge gate has every
    member to, with the components it serves read through `reads`, the request's clients
    (`composite_answer.composite_served`). The merge rebuilds its Spec from its members'
    slots, which bind no composite, so the identity it mints is the table identity over
    every member's entities. Each member was read within the composite's population, so
    the mint reads none.

    Raises `ValueError` where `reads` is None: `_collapse_group` refuses a composite group
    without them."""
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
        facts=composite_facts(reads.coverage, catalogue=current_conversion_catalogue()),
        catalogue=reads.catalogue,
    )


def _merge_group(
    group: list[RegionResult],
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    preview_reads: ComponentReads | None,
) -> RegionResult:
    """Merge a group of at least two regions or raise ``_RefuseMerge``."""
    base_spec = group[0].spec
    _check_merge_gates(group, base_spec)

    base_slots = {_slot_key_t(s): s for s in base_spec.resolved.slots}
    diff_key = _resolve_diff_key(group, base_slots)

    # Identity slots omit where, so entity differences need a separate gate.
    # Only a where merge may widen one entity bucket. Other merges require none.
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
    read_members = _read_members(group, merged_slots, diff_key)
    # The members share the years they ask for and opt in to the kinds any of them does.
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
    # Identity slots omit where. Its entity buckets define the merged identity.
    # Use each member's hashed buckets, not its displayed entity projection.
    identity_entities = _union_identity_entities(group)
    # The merge gate requires all members to use the base's open roles.
    open_roles = base_spec.definition.identity.open_roles or ()
    # Shared identity facets pass through. build_spec derives provenance from merged slots.
    facet_bindings = base_spec.definition.identity.facets
    facets = _merge_resolved_facets(group, bound_facet_axes)
    resolved_sources = _union_sources(group)
    # A member's group survives on a role the merge leaves unchanged.
    named_groups = [named for region in group for named in spec_named_groups(region.spec)]
    answer = answer_identity(
        merged_shape,
        merged_slots,
        all_stat_vars,
        entities,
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
        counted = (
            None
            if read_members is None
            else _merged_counts(
                read_members,
                base_spec,
                window=requested_window,
                diff_key=diff_key,
                reads=preview_reads,
                definition=definition,
            )
        )
        plan = counted.plan if counted is not None else None
        if counted is not None and plan is not None and preview_reads is not None:
            all_stat_vars = _dated_by_plan(all_stat_vars, plan)
            # A part's time slot states the years its own plan serves.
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
        # The composite's headline names the request's window, which the gate has every
        # member to.
        headline = base_spec.resolved.headline

    merged_spec = build_spec(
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
        # Every member comes from one leg, which applied one default reading.
        default_reading=base_spec.resolved.trace.default_reading,
        measure_elected_properties=measure_elected,
        defaulted_properties=defaulted,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        role_axis_facts=role_axis_facts,
        named_groups=named_groups,
        # The merged identity's alternatives read every member's entities.
        measure_served_rows=measure_served_counter(served_filter),
    )
    merged_spec = with_unit_conversion(merged_spec, members=served_members, plans=served_plans)
    if counted is None:
        # With no merged plan, `build_spec` states none of these, so they come from the
        # members. A rebuilt plan states them as its download counts them. A composite
        # states the years its components serve.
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
        degraded=lost.degraded,
    )
