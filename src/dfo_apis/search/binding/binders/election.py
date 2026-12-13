"""The checks every binder runs to move an election: whether a shape has the values a
reply drafted on another (`holds_mentioned_values`), whether it states the other's reading
(`same_reading`), and the reply re-drafted onto the shape the house policies elect
(`reelect`)."""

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
from dfo_apis.search.binding.bind_repair import _label_named_in_text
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
    """Whether `a` and `b` state one population, measured property, statistic type,
    qualifier and denominator (`stated_reading`)."""
    return _reading(a) == _reading(b)


def _reading(shape: ShapeDraft) -> tuple[object, ...]:
    """The population, measured property, statistic type, qualifier and denominator
    `shape` states (`stated_reading`)."""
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
    """Whether `shape` has each value of `bindings`, drafted on `chosen`, that the phrase
    names (`holds_drafted_values` over `mentioned_drafts`), and all of `chosen`'s values for each slot requested in full (`holds_requested_slots`), so "across all
    flows" keeps every flow type."""
    return holds_drafted_values(chosen, shape, mentioned_drafts(bindings)) and (
        holds_requested_slots(chosen, shape, bindings)
    )


def holds_values_on_its_slots(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether `shape` has what `bindings`, drafted on `chosen`, take from the phrase on
    the properties `shape` keys by: `holds_mentioned_values` over the drafts retained by the move (`held_on_move`). So DAC2a, which has no CRS flow type, can answer the "ODA" the
    CRS flow type names, and a value named on a property neither shape keys by keeps the
    election where it is."""
    return holds_mentioned_values(chosen, shape, held_on_move(chosen, shape, bindings))


def held_on_move(
    chosen: ShapeDraft, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> list[SlotBindingDraft]:
    """`bindings`, drafted on `chosen`, less each value the phrase names on a property
    `chosen` keys by and `shape` lacks. Whether the query narrows the measure by such a
    property is the house move's question, asked of the binder or the decision model
    (`phase_rank_bind._judge_move`), so a move to `shape` drops those values: DAC2a answers
    "ODA" with its aid type 206 and drops the CRS flow type. A value named on a property
    `chosen` lacks too is no slot the move asks about, so it stays for the qualifier check
    to refuse, as it does on `chosen`."""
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
    """Whether, for each ``requested_all`` draft of `bindings`, `shape`'s slot on its
    property covers every leaf code `chosen`'s slot covers, both read within the pair's
    datasets (`bind.covered_leaves` of `pair_datasets`)."""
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
    """Whether `shape` has each value `drafts` bind on `chosen` as `chosen` does: it has
    a slot for each drafted property, and each value applies to the same taxonomy codes of
    its slot has the same specificity as `chosen`'s slot (`bind.reads_bound_values_alike`)."""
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
    """`output` electing the shape the house policies chose (`choice`), without the shapes
    they set aside in `also_plausible`.

    The reply drafted its bindings and judged its `unplaced` phrases on the shape it
    elected. On a move, drop a `sole_option` draft if the new shape lacks the slot or reads
    the value differently (`bind.reads_bound_values_alike`). The original slot offered
    one value. The rest are
    grounded on the new shape (`bind.grounded_drafts`) as the reply wrote them
    (`_UniversalBindOutput.drafted`), so a set the old shape narrowed is narrowed on the new
    shape's values alone. The pool admitted the new shape only if it
    has each value the phrase names (`holds_mentioned_values`), and a move to one that does
    not raises `PolicyContractError`. The check reads `output`'s drafts on its elected
    shape, or the shape and drafts `judged` names, the ones the pool admitted the new shape
    on. An unplaced phrase leaves `unplaced` when the
    new shape admits a qualifier read from its words (`admitted_qualifiers` from the bind request for that menu shape), since that shape's vocabulary reads it.
    An output the policies leave as it was is returned as it is."""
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
        # The reply as written, before its grounding on the old shape narrowed a set.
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
    """The phrases of `unplaced`, judged unplaced on the shape a reply elected, that no
    qualifier `admitted` on the shape the election moved to reads (`matched_text`), since
    that shape's vocabulary places them."""
    return [
        phrase
        for phrase in unplaced
        if not any(_label_named_in_text(match.matched_text, phrase) for match in admitted)
    ]


def mentioned_drafts(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """The value and set drafts of `bindings` the phrase names (evidence ``mentioned``)."""
    return [
        draft
        for draft in bindings
        if draft.kind in ("value", "set")
        and draft.evidence == "mentioned"
        and draft.property_dcid is not None
    ]


def _slot_property_dcids(shape: ShapeDraft) -> frozenset[str | None]:
    return frozenset(slot.property_dcid for slot in shape.slot_keys)
