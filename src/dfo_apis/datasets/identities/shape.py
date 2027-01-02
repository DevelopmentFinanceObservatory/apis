"""Reads a `dcid:` `StatVar`'s roles and constraint bindings from the graph. Absent or empty
`observationProperties` mean `observationAbout`, so a declared `observationAbout` is refused.
Measured property and population type stay optional, since an absent node cannot be told from an
absent arc.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dfo_apis.datasets.wire.codes.materialise import MemberNotResolvable
from dfo_data_tools.indexes.code_index.model.composites import ComponentIdentity
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.materialise.facets.candidates import ElectedDataset
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.declared_roles import DegenerateObservationProperties
from dfo_data_tools.platform.vocabulary.declared_roles import (
    declared_roles as derive_declared_roles,
)

_STAT_VAR_PREFIX = "dcid:"

_TYPE_OF = "typeOf"
_STATISTICAL_VARIABLE = "StatisticalVariable"
_OBSERVATION_PROPERTIES = "observationProperties"
_MEASURED_PROPERTY = "measuredProperty"
_POPULATION_TYPE = "populationType"
_CONSTRAINT_PROPERTIES = "constraintProperties"
_STAT_TYPE = "statType"
_MEASUREMENT_DENOMINATOR = "measurementDenominator"


@dataclass(frozen=True)
class StatVarShape:
    """`slots` pairs each constraint with its value, or `None` if unbound. `dataset` is `None` for a
    shape read from the graph, and `family` is `None` when resolution could not state it.
    `multi_valued_candidates` entries have an unchecked `typeOf`. `stat_type` and
    `measurement_denominator` have no default, so every builder states both.
    """

    stat_var: str
    declared_roles: tuple[str, ...]
    slots: tuple[tuple[str, str | None], ...]
    measured_property: str | None
    population_type: str | None
    stat_type: str | None
    measurement_denominator: str | None
    dataset: ElectedDataset | None = None
    family: MemberFamily | None = None
    stub_candidates: tuple[str, ...] = ()
    multi_valued_candidates: tuple[str, ...] = ()
    component: ComponentIdentity | None = field(default=None, compare=False)


def resolve_shape(stat_var: str, *, graph: GraphReader) -> StatVarShape:
    assert stat_var.startswith(_STAT_VAR_PREFIX), (
        f"resolve_shape received a non-dcid-prefixed statvar {stat_var!r}"
    )
    dcid = stat_var[len(_STAT_VAR_PREFIX) :]

    arcs = graph.node_arc_values(
        dcid,
        properties=(
            _TYPE_OF,
            _OBSERVATION_PROPERTIES,
            _MEASURED_PROPERTY,
            _POPULATION_TYPE,
            _CONSTRAINT_PROPERTIES,
            _STAT_TYPE,
            _MEASUREMENT_DENOMINATOR,
        ),
    )
    if _STATISTICAL_VARIABLE not in arcs.get(_TYPE_OF, ()):
        raise MemberNotResolvable(members=(stat_var,))

    try:
        roles = derive_declared_roles(arcs.get(_OBSERVATION_PROPERTIES, ()))
    except DegenerateObservationProperties as exc:
        raise MemberNotResolvable(members=(stat_var,)) from exc

    constraint_properties = sorted(arcs.get(_CONSTRAINT_PROPERTIES, ()))
    constraint_values = (
        graph.node_arc_values(dcid, properties=tuple(constraint_properties))
        if constraint_properties
        else {}
    )
    slots: list[tuple[str, str | None]] = []
    for prop in constraint_properties:
        values = constraint_values.get(prop, ())
        if len(values) > 1:
            # A first-value choice would hide data.
            raise MemberNotResolvable(members=(stat_var,)) from ValueError(
                f"constraint property {prop!r} on {stat_var!r} carries {len(values)} "
                f"bound values, not one: {values!r}"
            )
        slots.append((prop, values[0] if values else None))

    measured_values = arcs.get(_MEASURED_PROPERTY, ())
    measured_property = measured_values[0] if measured_values else None

    population_values = arcs.get(_POPULATION_TYPE, ())
    population_type = population_values[0] if population_values else None
    stat_types = arcs.get(_STAT_TYPE, ())
    denominators = arcs.get(_MEASUREMENT_DENOMINATOR, ())

    return StatVarShape(
        stat_var=stat_var,
        declared_roles=roles,
        slots=tuple(slots),
        measured_property=measured_property,
        population_type=population_type,
        stat_type=stat_types[0] if stat_types else None,
        measurement_denominator=denominators[0] if denominators else None,
    )
