"""Record what a question asked of the measure, window, sources and sides of its answer
(`models.PartAsked`).

The sources offered beside an answer are minted from it, and three facts they read are not in
its identity: whether the request named each measure value or the measure election chose it,
whether a one-year window was a named year or the latest year a provider composite elected
(`scope.provider.elect_latest_window`), and the datasets its source mentions excluded. A
fourth, each flow side it reads whole that the question named nothing on, tells the answer
which totals the engine chose. `part_asked` records all four on the part, outside the
identity and its `spec_id`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.families.values.measure_families import MEASURE_AXIS_SHAPE_FIELDS
from dfo_apis.search.models.parts.asked import (
    MAX_SIDE_ENTITIES,
    AskedMeasure,
    AskedSide,
    PartAsked,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import SLOT_DEFAULTED
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedFilter,
)
from dfo_apis.search.models.terms.grammar import (
    RequestedWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityShapeSchema,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.vocab import (
    WindowAskedKind,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.retrieval.units.departures import served_datasets
from dfo_apis.search.scope.axes.basis import entry_measure
from dfo_apis.search.scope.state import ScopeState
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    NETTING_BASIS_SLOT,
    BasisMeasure,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)

if TYPE_CHECKING:
    from search.engine.region.result import RegionResult

# Slot provenances that say the request's words bound the slot's value.
_NAMED_PROVENANCES = frozenset({"text_recognized", "declared_grouping"})


def basis_values(basis: BasisMeasure) -> frozenset[tuple[str, str]]:
    """Population type, measured property, flow type and any netting basis bound by
    an identity counted on `basis`."""
    pairs = {
        ("populationType", basis.population_type),
        ("measuredProperty", basis.measured_property),
        basis.flow_type,
    }
    if basis.netting_basis is not None:
        pairs.add((NETTING_BASIS_SLOT, basis.netting_basis))
    return frozenset(pairs)


def named_measure_values(
    matches: Sequence[QualifierMatch], scope: ScopeState
) -> frozenset[tuple[str, str]]:
    """The measure-axis values a part's request named: each value the question's words name
    on a measure axis, `matches` (`ResolveState.measure_query_matches`), and each value the
    part's stated or included measure-basis entry binds (`scope.basis.entry_measure`)."""
    named = {(match.code_system, match.code_dcid) for match in matches}
    if (asked := entry_measure(scope.entries_on("measure_basis"))) is not None:
        named |= basis_values(asked[1])
    return frozenset(named)


def part_asked(
    spec: Spec,
    *,
    named: Collection[tuple[str, str]],
    posted: bool,
    excluded: Collection[str],
    whole_sides: Sequence[AskedSide] = (),
) -> PartAsked:
    """What the request of a definite part answering with `spec` asked of its measure and
    window, the datasets it excluded and the sides it left unnamed (`unnamed_whole_sides`).

    Each measure-axis value the identity has reads as named when the request named it: a value
    in ``named`` (`RegionResult.named_measure`), one a slot on the axis bound from the
    question's words, or, on a described dataset (``posted``), any, since its identity binds
    each. Every other value reads as elected.

    A request asking for the latest year reads "latest" whatever window the identity has, and
    an identity's window reads "named" for a range, "latest" for a latest window and "all" for
    none. The excluded datasets are the declared datasets of ``excluded``, the member
    provenances the part's source mentions remove (`RegionResult.excluded_sources`)."""
    identity = spec.definition.identity
    named_values = set(named) | _words_bound(spec.resolved.trace.slot_filters)
    return PartAsked(
        measure=[
            AskedMeasure(
                axis=axis,
                value=value,
                kind="named" if posted or (axis, value) in named_values else "elected",
            )
            for axis, value in _measure_values(identity)
        ],
        window=_window(identity, spec.resolved.trace.requested_window),
        excluded_datasets=excluded_datasets_of(excluded),
        whole_sides=list(whole_sides),
    )


def unnamed_whole_sides(region: RegionResult, spec: Spec) -> list[AskedSide]:
    """Each side `spec`, the answer of `region`'s part, reads whole (`whole_sides_of`) that its
    question named nothing on, with the totals bound there. The question names a side whose
    identity entities include a place a text of the part bound (`RegionResult.entity_refs`),
    one it asked every member of (`RegionResult.every_member_axes`) and the side of each whole
    population it named (`RegionResult.whole_named`). A side binding more than
    `MAX_SIDE_ENTITIES` is left out. A described dataset gives none, since no question
    answered."""
    if region.posted_identity or region.entity_words is None:
        return []
    bound = {dcid for refs in region.entity_refs.values() for dcid in refs}
    named = {
        axis
        for role, dcids in spec.definition.identity.entities.items()
        if (axis := role_key_axis(role)) is not None and bound.intersection(dcids)
    }
    named |= region.every_member_axes
    named |= _population_sides(region.whole_named)
    return [
        AskedSide(axis=axis, entities=list(entities))
        for axis, entities in whole_sides_of(spec)
        if axis not in named and len(entities) <= MAX_SIDE_ENTITIES
    ]


def whole_sides_of(spec: Spec) -> list[tuple[RoleAxis, tuple[str, ...]]]:
    """Each flow side `spec` reads as its whole population (`EntityGroup.whole_of`), with the
    entities its identity binds there, sorted, in flow-axis order."""
    entities = spec.definition.identity.entities
    sides: dict[RoleAxis, tuple[str, ...]] = {}
    for role, group in (spec.resolved.entity_groups or {}).items():
        axis = role_key_axis(role)
        if group.whole_of and axis is not None and entities.get(role):
            sides[axis] = tuple(sorted(entities[role]))
    return [(axis, sides[axis]) for axis in _FLOW_AXES if axis in sides]


# The flow sides, in the order a record lists them.
_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def _population_sides(whole_named: Mapping[str, tuple[str, ...]]) -> set[RoleAxis]:
    """The flow side of each whole population in `whole_named`, read off its first party
    (`PartyRow.sole_axis`), as `whole_totals.whole_total_unpublished_facts` reads it."""
    parties = get_index().parties
    return {
        axis
        for dcids in whole_named.values()
        if dcids and (row := parties.get(dcids[0])) is not None and (axis := row.sole_axis())
    }


def noted_warnings(
    spec: Spec, words: Collection[str], *, spec_id: str | None = None
) -> list[Warning]:
    """The note each dataset `spec` is served from (`departures.served_datasets`) declares
    on one of `words` (`DatasetDeclaration.noted_words`), each note once, in the code
    index's dataset order, warned `slot_defaulted` under `spec_id`. ONE Data Climate
    Finance notes "aid", since its numbers count other official flows as well as ODA; a
    dataset noting none of `words` adds none."""
    if not words:
        return []
    index = get_index()
    served = {index.dataset_of(ref) for ref in served_datasets(spec)}
    notes = dict.fromkeys(
        noted.note
        for dataset_id, dataset in index.datasets.items()
        if dataset_id in served
        for noted in dataset.noted_words
        if noted.word in words
    )
    return [
        Warning(code=SLOT_DEFAULTED, severity="warn", message=note, spec_id=spec_id)
        for note in notes
    ]


def excluded_datasets_of(excluded: Collection[str]) -> list[str]:
    """Sorted declared datasets (`CodeIndex.datasets`) for the excluded member provenances."""
    index = get_index()
    return sorted({index.dataset_of(ref) for ref in excluded} & index.datasets.keys())


def _words_bound(slot_filters: Sequence[ResolvedFilter]) -> set[tuple[str, str]]:
    """The (property, value) pairs of each slot the question's words bound."""
    return {
        (slot_filter.key.property.ref, ref.ref)
        for slot_filter in slot_filters
        if slot_filter.provenance in _NAMED_PROVENANCES and slot_filter.key.property is not None
        for ref in slot_filter.refs
    }


def _measure_values(identity: BaseIdentity) -> list[tuple[str, str]]:
    """The value `identity` has on each measure axis of the code index, in axis order:
    its shape's field for a shape axis, the value its slot binds for a constraint axis.
    An axis the identity has no single value on is left out, and an identity pinning a
    `StatVar` contains none."""
    shape = identity.shape
    if not isinstance(shape, IdentityShapeSchema):
        return []
    slots = {
        slot.property: slot.binding.ref
        for slot in legacy_read_identity(identity).slots
        if isinstance(slot.binding, IdentityBindingValue)
    }
    values: list[tuple[str, str]] = []
    for axis in get_measure_index().axes:
        if axis.kind == "shape":
            value = getattr(shape, MEASURE_AXIS_SHAPE_FIELDS[axis.axis], None)
        else:
            value = slots.get(axis.axis)
        if isinstance(value, str):
            values.append((axis.axis, value))
    return values


def _window(identity: BaseIdentity, requested: RequestedWindow | None) -> WindowAskedKind:
    """The years requested: "latest" when it asked for the latest year,
    which a provider composite's identity selects as the one year it elects, else read off
    the identity's window."""
    if requested == "latest":
        return "latest"
    kind = identity.requested_window.kind
    return "named" if kind == "range" else kind
