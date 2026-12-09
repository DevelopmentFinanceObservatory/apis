"""Resolve a `dcid:` `StatVar`'s roles, constraint bindings, measured property,
population type, `statType` and `measurementDenominator` for materialisation and role
validation.

`observationProperties` declares entity roles. Absent and empty arcs both
read as `()` and default to `observationAbout`. `constraintProperties`
names fixed values on the `StatVar` itself. The two sets are independent,
and `slots` contains only constraint bindings. Other arcs, including
`statType` and `measurementQualifier`, also distinguish quantities.

The reader requires `typeOf=StatisticalVariable`. It refuses `member_not_resolvable` for a missing or
wrongly typed node or a constraint with multiple values, and refuses a declared
`observationAbout` role. Measured property and population type stay
optional because `node_arcs` cannot distinguish an absent node from an
absent arc.

The read marks a target the graph cannot resolve (`UNRESOLVED_NODE`), so a
`measurementDenominator` whose node the graph does not hold still reads as a denominator
(`StatVarShape.denominator_unresolved`). Every other arc leaves such a target out.

Materialisation and role validation use the returned shape. Minted identities include the
caller's dcid, and those operations re-read the graph when they run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from code_index.composites import ComponentIdentity
from datasets_api.codes_materialise import MemberNotResolvable
from materialise.facets import ElectedDataset
from materialise.graph import UNRESOLVED_NODE, GraphReader
from materialise.roles import DegenerateObservationProperties
from materialise.roles import declared_roles as derive_declared_roles
from statvar_members import MemberFamily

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
    """`slots` pairs each declared constraint with its value, or `None` if unbound.
    Materialisation and role validation use these fields. Minted identities use the caller's dcid.
    `dataset` is the dataset elected for a family the code index resolved, and `None` for a
    shape read from the graph. `family` is the whole population the identity the shape was
    resolved for admits, and `None` when member resolution could not state it.
    `stub_candidates` has the `dcid:` refs the graph walk left out of that family because
    a trusted read of each has no definition arc or does not find any node, and no read showed one
    (`MemberGroup.stub_candidates`). `multi_valued_candidates` has those it left out of
    that family because a constraint arc of each includes two values
    (`MemberGroup.multi_valued_candidates`), empty when `family` is `None`. Its entries keep
    batch-read standing: their `typeOf` is unchecked.
    `component` is the component of a composite identity the shape was resolved for
    (`code_index.composites.component_identities`), and `None` for a plain identity's shape.
    `stat_type` and `measurement_denominator` are the `StatVar`'s arcs as `resolve_shape` reads
    them, which the trace states for the move facts (`code_index.additivity`); `None` on a
    shape member resolution builds, whose arcs the identity or the code index states.
    `denominator_unresolved` is whether the `StatVar` has a `measurementDenominator` the
    graph cannot resolve, which `measurement_denominator` cannot name.
    """

    stat_var: str
    declared_roles: tuple[str, ...]
    slots: tuple[tuple[str, str | None], ...]
    measured_property: str | None
    population_type: str | None
    dataset: ElectedDataset | None = None
    family: MemberFamily | None = None
    stub_candidates: tuple[str, ...] = ()
    multi_valued_candidates: tuple[str, ...] = ()
    component: ComponentIdentity | None = field(default=None, compare=False)
    stat_type: str | None = None
    measurement_denominator: str | None = None
    denominator_unresolved: bool = False


def resolve_shape(stat_var: str, *, graph: GraphReader) -> StatVarShape:
    # Callers supply `dcid:`-prefixed refs.
    # This assertion checks that precondition.
    assert stat_var.startswith(_STAT_VAR_PREFIX), (
        f"resolve_shape received a non-dcid-prefixed statvar {stat_var!r}"
    )
    dcid = stat_var[len(_STAT_VAR_PREFIX) :]

    marked = graph.node_arc_values(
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
        mark_unresolved=True,
    )
    arcs = {
        prop: tuple(value for value in values if value != UNRESOLVED_NODE)
        for prop, values in marked.items()
    }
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
            # A first-value choice would hide data. `issue["member"]` names the `StatVar`.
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
        denominator_unresolved=not denominators
        and UNRESOLVED_NODE in marked.get(_MEASUREMENT_DENOMINATOR, ()),
    )
