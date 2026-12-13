"""Project a resolved Spec onto the graph dcids its shape, bound slots, and
selected provenance name, and match those dcids against the shared skills index.

Pure and dcid-keyed like ``dfo_data_tools.indexes.skills_index.match``. Graph access belongs to the skills index.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dfo_apis.search.models.terms.grammar import BindingSet, BindingValue
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.skills_index.match import match_dcids
from dfo_data_tools.indexes.skills_index.types import SkillsIndex

if TYPE_CHECKING:
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.models.terms.vocab import Axis

_PROJECTED_AXES: frozenset[Axis] = frozenset({"what", "how"})


def project_spec_dcids(spec: Spec) -> set[str]:
    """Return the Spec's five shape anchors, its bound constraint slots' dcids, and
    its selected provenance.

    For a value or set binding on `what` or `how`, add the slot's constraint
    property and its bound `enum_value` dcids if the slot has a constraint property.
    Slots on ``where``, ``when``, and ``source`` add nothing, even when a
    constraint property backs them, and neither does an unbound slot.
    The provenance facet adds its ``ref``, the shared provenance across all served groups, or a composite's component tables in its place
    (``dfo_data_tools.indexes.code_index.model.composites.provenance_datasets``), which match skills attached
    on ``skillAppliesToProvenance``.
    A provenance facet selected per observation group, and every other facet axis, add
    nothing. ``expansion.added``, entities, and the resolved statistical variables add
    nothing either. Every Spec ``with_skills`` reaches is projected this way,
    candidates and no_data specs included, so each includes its selected
    provenance too. A spec bound to a code therefore reaches skills attached at
    or above that code through the index's downward reach, and none attached
    only beneath it. Equivalent readings are projected separately by calling
    this function on each twin.
    """
    dcids: set[str] = set()
    shape = spec.resolved.shape
    for ref in (
        shape.population_type,
        shape.measured_property,
        shape.stat_type,
        shape.measurement_qualifier,
        shape.measurement_denominator,
    ):
        if ref is not None:
            dcids.add(ref.ref)
    provenance = spec.resolved.facets.get("provenance")
    if provenance is not None and provenance.ref is not None:
        dcids.update(provenance_datasets(provenance.ref))
    for slot in spec.resolved.slots:
        if slot.key.axis not in _PROJECTED_AXES or slot.key.property is None:
            continue
        binding = slot.binding
        if isinstance(binding, BindingValue):
            values = [binding.value]
        elif isinstance(binding, BindingSet):
            values = binding.values
        else:
            continue
        dcids.add(slot.key.property.ref)
        dcids.update(
            value.ref.ref
            for value in values
            if value.value_kind == "enum_value" and value.ref is not None
        )
    return dcids


def match_spec_skills(spec: Spec, *, index: SkillsIndex) -> list[str]:
    """Return skill ids matching the Spec's projected dcids, in index order."""
    return match_dcids(project_spec_dcids(spec), index=index)
