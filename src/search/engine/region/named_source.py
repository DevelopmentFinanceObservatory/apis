"""Write the dataset a shape names into the bindings a family is elected from.

The engine writes that source binding only here on a first resolve, for the elected shape and each
alternate alike, so an alternate's identity matches the one a question electing its shape mints.
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_named_source, source_binding
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft


def without_dataset_drafts(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """No model draft names a dataset: `with_named_source` writes the only binding that does."""
    return [binding for binding in bindings if binding.axis != "source"]


def with_named_source(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft
) -> list[SlotBindingDraft]:
    """Replace every dataset draft with the binding of the dataset `shape` names, if any."""
    kept = without_dataset_drafts(bindings)
    source = shape_named_source(shape)
    if source is None:
        return kept
    return [*kept, source_binding(source)]
