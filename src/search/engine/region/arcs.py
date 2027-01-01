"""Build standard-shape bindings and sibling `StatVar` candidates from graph facts. Sibling
candidates require arc confirmation before use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import shape_population_arcs
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.grammar import Slot

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts


def standard_bindings_from_arcs(
    *,
    shape: ShapeDraft,
    rep_sv_dcid: str,
) -> list[SlotBindingDraft]:
    """Bindings for the constraint slots from the representative's arcs: `value`, or `absent` where
    it has none.
    """
    constraint_slots = [
        slot
        for slot in shape.slot_keys
        if slot.property_dcid is not None and slot.axis not in ("when", "source")
    ]
    if not constraint_slots:
        return []

    rep_arcs = shape_population_arcs(shape).get(rep_sv_dcid, {})
    sv_constraints = read_constraints(rep_arcs)

    result: list[SlotBindingDraft] = []
    for slot in constraint_slots:
        prop = slot.property_dcid
        value = sv_constraints.get(prop)
        if value is not None:
            result.append(
                SlotBindingDraft(
                    axis=slot.axis,
                    property_dcid=prop,
                    kind="value",
                    value_dcids=[value],
                )
            )
        else:
            result.append(
                SlotBindingDraft(
                    axis=slot.axis,
                    property_dcid=prop,
                    kind="absent",
                    value_dcids=[],
                )
            )

    return result


def _declared_props_from_facts(
    member_facts: Mapping[str, MemberFacts],
    sv_dcids: Sequence[str],
) -> set[str]:
    declared: set[str] = set()
    for sv in sv_dcids:
        member = member_facts.get(sv)
        if member is None:
            continue
        declared.update(member.read_constraints())
        declared.update(member.read_unresolved_constraints())
    return declared


def declared_props_from_arcs(
    *,
    sv_dcids: list[str],
    arcs_by_sv: Mapping[str, dict | None],
) -> set[str]:
    """Properties any listed member declares, resolved or not."""
    member_facts = {sv: ArcsMemberFacts(arcs=a) for sv, a in arcs_by_sv.items() if a is not None}
    return _declared_props_from_facts(member_facts, sv_dcids)


def inapplicable_slots_from_arcs(
    *,
    slots: list[Slot],
    sv_dcids: list[str],
    arcs_by_sv: Mapping[str, dict | None],
) -> list[str]:
    """Unbound what/how properties that no member declares.

    The wire shows both absent constraints and deliberate widens as unbound, and confirmed arcs tell
    them apart. Pass the grounded `slots`, so a property reported here is unbound on the wire too.
    """
    member_facts = {sv: ArcsMemberFacts(arcs=a) for sv, a in arcs_by_sv.items() if a is not None}
    return _inapplicable_slots_from_facts(slots=slots, sv_dcids=sv_dcids, member_facts=member_facts)


def _inapplicable_slots_from_facts(
    *,
    slots: list[Slot],
    sv_dcids: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
) -> list[str]:
    applies = _declared_props_from_facts(member_facts, sv_dcids)
    result: list[str] = []
    for slot in slots:
        if slot.key.axis not in ("what", "how") or slot.key.property is None:
            continue
        if slot.binding.kind != "unbound":
            continue
        prop = slot.key.property.ref
        if prop not in applies:
            result.append(prop)
    return result


def inapplicable_slots_from_member_facts(
    *,
    slots: list[Slot],
    sv_dcids: list[str],
    member_facts: Mapping[str, MemberFacts],
) -> list[str]:
    return _inapplicable_slots_from_facts(slots=slots, sv_dcids=sv_dcids, member_facts=member_facts)


def unresolved_slots_from_arcs(
    *,
    slots: list[Slot],
    sv_dcids: list[str],
    arcs_by_sv: Mapping[str, dict | None],
) -> list[str]:
    """Unbound what/how properties that the graph asserts on a member but cannot resolve."""
    member_facts = {sv: ArcsMemberFacts(arcs=a) for sv, a in arcs_by_sv.items() if a is not None}
    return _unresolved_slots_from_facts(slots=slots, sv_dcids=sv_dcids, member_facts=member_facts)


def _unresolved_slots_from_facts(
    *,
    slots: list[Slot],
    sv_dcids: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
) -> list[str]:
    unresolved: set[str] = set()
    for sv in sv_dcids:
        member = member_facts.get(sv)
        if member is None:
            continue
        unresolved.update(member.read_unresolved_constraints())
    result: list[str] = []
    for slot in slots:
        if slot.key.axis not in ("what", "how") or slot.key.property is None:
            continue
        if slot.binding.kind != "unbound":
            continue
        prop = slot.key.property.ref
        if prop in unresolved:
            result.append(prop)
    return result


def unresolved_slots_from_member_facts(
    *,
    slots: list[Slot],
    sv_dcids: list[str],
    member_facts: Mapping[str, MemberFacts],
) -> list[str]:
    return _unresolved_slots_from_facts(slots=slots, sv_dcids=sv_dcids, member_facts=member_facts)
