"""The checks every binder runs to move an election."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    covered_leaves,
    grounded_drafts,
    reads_bound_values_alike,
    stated_reading,
)
from dfo_apis.search.binding.bind_repair import label_named_in_text
from dfo_apis.search.binding.binders.base import PolicyContractError
from dfo_apis.search.families.values.measure_election import pair_datasets
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)

if TYPE_CHECKING:
    from dfo_apis.search.binding.binders.house_policy import PolicyChoice
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch


def same_reading(a: ShapeDraft, b: ShapeDraft) -> bool:
    return _reading(a) == _reading(b)


def _reading(shape: ShapeDraft) -> tuple[object, ...]:
    stated = stated_reading(shape)
    return (
        stated.population_type,
        stated.measured_property,
        stated.stat_type,
        stated.qualifier,
        stated.denominator,
    )


def holds_mentioned_values(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether `shape` has each named value drafted on `chosen` and every value of each slot
    requested in full, so "across all flows" keeps every flow type.
    """
    return holds_drafted_values(chosen, shape, mentioned_drafts(bindings)) and (
        holds_requested_slots(chosen, shape, bindings)
    )


def holds_values_on_its_slots(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """`holds_mentioned_values` over the drafts a move keeps (`held_on_move`)."""
    return holds_mentioned_values(chosen, shape, held_on_move(chosen, shape, bindings))


def held_on_move(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """`bindings` less each named value on a property `chosen` keys by and `shape` lacks.

    The house move asks whether the query narrows by such a property, so a move drops it. A value on
    a property `chosen` lacks too stays, for the qualifier check to refuse.
    """
    own, held = _slot_property_dcids(chosen), _slot_property_dcids(shape)
    judged = [
        d
        for d in mentioned_drafts(bindings)
        if d.property_dcid in own and d.property_dcid not in held
    ]
    return [d for d in bindings if d not in judged]


def holds_requested_slots(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether `shape` covers every leaf code `chosen` covers on each `requested_all` slot."""
    own, held = chosen.slot_taxonomy or {}, shape.slot_taxonomy or {}
    keys = [f"{d.axis}:{d.property_dcid}" for d in bindings if d.evidence == "requested_all"]
    if not keys:
        return True
    datasets = pair_datasets(chosen, shape)
    return all(
        covered_leaves(own.get(key, ()), datasets=datasets)
        <= covered_leaves(held.get(key, ()), datasets=datasets)
        for key in keys
    )


def holds_drafted_values(
    chosen: ShapeDraft, shape: ShapeDraft, drafts: Sequence[SlotBindingDraft]
) -> bool:
    """Whether `shape` reads each value drafted on `chosen` over the same codes as `chosen`."""
    return {draft.property_dcid for draft in drafts} <= _slot_property_dcids(
        shape
    ) and reads_bound_values_alike(chosen, shape, drafts)


def reelect(
    output: _UniversalBindOutput,
    choice: PolicyChoice,
    shapes: Sequence[ShapeDraft],
    admitted_qualifiers: Sequence[Sequence[QualifierMatch]] = (),
    *,
    judged: tuple[ShapeDraft, Sequence[SlotBindingDraft]] | None = None,
) -> _UniversalBindOutput:
    """`output` electing the shape the house policies chose.

    On a move a `sole_option` draft the new shape reads differently is dropped, and the rest are
    grounded afresh from the reply as written, so the old shape's narrowing does not persist.
    `judged` names the shape and drafts the pool admitted the new shape on, if not `output`'s.

    Raises `PolicyContractError` on a move to a shape lacking a named value.
    """
    elected = choice.survivor
    old = output.chosen_shape_index
    moved = elected != old
    if not moved and not choice.dropped:
        return output
    update: dict[str, object] = {"chosen_shape_index": elected}
    if output.also_plausible is not None:
        update["also_plausible"] = [
            index
            for index in output.also_plausible
            if index != elected and index not in choice.dropped
        ]
    if moved:
        shape = shapes[elected]
        chosen, drafts = judged or (shapes[old], output.bindings)
        if not holds_mentioned_values(chosen, shape, drafts):
            raise PolicyContractError(
                f"house policies moved the election to {shape.shape_id!r}, which does not "
                "hold a value the phrase names"
            )
        slots = _slot_property_dcids(shape)
        written = output.bindings if output.drafted is None else output.drafted
        kept = [
            draft
            for draft in written
            if draft.evidence != "sole_option"
            or (
                draft.property_dcid in slots
                and reads_bound_values_alike(shapes[old], shape, [draft])
            )
        ]
        update["bindings"] = grounded_drafts(kept, shape)
        admitted = admitted_qualifiers[elected] if admitted_qualifiers else ()
        update["unplaced"] = still_unplaced(output.unplaced, admitted)
    return output.model_copy(update=update)


def still_unplaced(unplaced: Sequence[str], admitted: Sequence[QualifierMatch]) -> list[str]:
    """The unplaced phrases that no qualifier admitted on the new shape reads."""
    return [
        phrase
        for phrase in unplaced
        if not any(label_named_in_text(match.matched_text, phrase) for match in admitted)
    ]


def mentioned_drafts(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    return [
        draft
        for draft in bindings
        if draft.kind in ("value", "set")
        and draft.evidence == "mentioned"
        and draft.property_dcid is not None
    ]


def _slot_property_dcids(shape: ShapeDraft) -> frozenset[str | None]:
    return frozenset(slot.property_dcid for slot in shape.slot_keys)
