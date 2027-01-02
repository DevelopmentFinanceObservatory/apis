"""Match the graph dcids a resolved Spec names against the shared skills index."""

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
    """The Spec's five shape anchors, bound constraint slot dcids and selected provenance.

    `where`, `when` and `source` slots, per-group provenance, other facets and entities add nothing.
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
    return match_dcids(project_spec_dcids(spec), index=index)
