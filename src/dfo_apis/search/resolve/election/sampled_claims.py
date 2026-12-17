from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.search.families.values.measure_election import without_values
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft


def sampled_claim_drafts(bindings: Sequence[SlotBindingDraft]) -> dict[str, SlotBindingDraft]:
    """Each bound ``sole_option`` claim of the reply in `bindings` that rests on a recall
    sample (`SlotBindingDraft.sampled`), by its property."""
    return {
        b.property_dcid: b
        for b in bindings
        if b.sampled and b.kind == "value" and b.property_dcid is not None
    }


def sampled_claims(bindings: Sequence[SlotBindingDraft]) -> dict[str, str]:
    """The value each claim resting on a recall sample in `bindings`
    (`sampled_claim_drafts`) claims, by its property."""
    return {prop: b.value_dcids[0] for prop, b in sampled_claim_drafts(bindings).items()}


def without_sampled_claims(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """`bindings` with the slot of each claim resting on a recall sample
    (`sampled_claims`) left unbound: a sampled claim selects no member until the walk of
    the family confirms it.

    Every rule before the walk that asks whether a slot is bound reads the bindings so: a
    claim has no slot against a rule that would bind, open or narrow it. Where such a
    rule writes the slot, its binding replaces the claim; the claim returns to each slot
    the rules leave open (`with_sampled_claims`), for the walk to judge."""
    sampled = sampled_claims(bindings)
    return without_values(bindings, sampled.keys()) if sampled else list(bindings)
