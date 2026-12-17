from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    ServedSeriesRows,
    StatedMembers,
    identity_query,
    union_served,
    walk_key,
)
from dfo_apis.search.families.values.measure_families import OpenAxisFact
from dfo_apis.search.families.values.walked_members import WalkedMembers
from dfo_apis.search.models.spec.options import EntityOptions
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    ProvenanceRef,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import IdentityShapeSchema
from dfo_apis.search.models.terms.statvar import StatVar
from dfo_apis.search.resolve.options.coverage import count_slot_options
from dfo_apis.search.resolve.records.facet_probe import FacetProbe, merge_facet_probes
from dfo_apis.search.resolve.records.spec.spec_parts import RoleAxisFactInput, entity_from_resolved
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind

if TYPE_CHECKING:
    from dfo_apis.search.models.parts.envelope import Warning
    from dfo_apis.search.models.spec.coverage import Coverage, Headline
    from dfo_apis.search.models.spec.options import FacetOptions, SlotOptions
    from dfo_apis.search.models.spec.resolved_facts import ResolvedFacet
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.models.spec.trace import ResolvedQualifier
    from dfo_apis.search.models.terms.entity import Entity
    from dfo_apis.search.models.terms.grammar import GraphRef, RequestedWindow, Slot
    from dfo_apis.search.resolve.facets.scope_decision import ScopeDecision
    from dfo_apis.search.resolve.records.result import RegionResult
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis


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
    first member would omit values in a merged BindingSet. A menu the unioned facts do not
    cover loses its members' counts, which overlapping populations cannot sum. The union is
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
    covered = {fact.property for fact in facts}
    unioned = [
        so
        if so.key.property is not None and so.key.property.ref in covered
        else so.model_copy(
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
    A property some member has no fact for is left out: that member's menu was not
    counted, so the union cannot be."""
    shared = [
        fact.property
        for fact in group[0].option_axis_facts
        if all(any(f.property == fact.property for f in r.option_axis_facts) for r in group)
    ]
    merged: list[OptionServedFact] = []
    for prop in shared:
        served: dict[str, ServedSeriesRows] = {}
        for r in group:
            for fact in r.option_axis_facts:
                if fact.property == prop:
                    for value, found in fact.served.items():
                        served[value] = union_served(served.get(value, {}), found)
        merged.append(OptionServedFact(property=prop, served=served))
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
    connective joins (`qualifier_admission._combine_matches`): HIV/AIDS (13040) folded with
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
        for r in group:
            fact = next((f for f in r.open_axis_facts if f.property == prop), None)
            if fact is None:
                member_values.update(dict.fromkeys(_served_member_dcids(r)))
            else:
                member_values.update(fact.member_values)
                value_names |= fact.value_names
        merged.append(
            OpenAxisFact(property=prop, member_values=member_values, value_names=value_names)
        )
    return tuple(merged)


def _served_member_dcids(region: RegionResult) -> list[str]:
    """The statistical variables ``region`` serves.

    Every open-axis fact keys all served members. A region with no fact reads its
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
    sources its read plan serves, and the merged answer serves every member's."""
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


class _RefuseMerge(Exception):
    """Internal signal that a group fails a merge gate."""


def _binds_composite(spec: Spec) -> bool:
    """Whether `spec`'s identity binds a declared composite provenance
    (`dfo_data_tools.indexes.code_index.model.composites.binds_composite`)."""
    return binds_composite(spec.definition.identity.model_dump(mode="json", include={"facets"}))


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
    if any(r.spec.resolved.scope != base_spec.resolved.scope for r in group[1:]):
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
