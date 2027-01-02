"""Record what a question asked of its answer's measure, window, sources and sides
(`models.PartAsked`). Offered sources are minted from it, and these facts are not in the
identity, so they stay outside it and its `spec_id`.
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

_NAMED_PROVENANCES = frozenset({"text_recognized", "declared_grouping"})


def basis_values(basis: BasisMeasure) -> frozenset[tuple[str, str]]:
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
    """The measure-axis values the request named, in its words or its measure-basis entry."""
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
    """What a definite part's request asked of its measure and window, and what it excluded.

    A described dataset (`posted`) reads every value as named, since its identity binds each.
    """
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
    """Each side read whole that the question named nothing on. A side over `MAX_SIDE_ENTITIES` is
    left out, and a described dataset gives none.
    """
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
    entities = spec.definition.identity.entities
    sides: dict[RoleAxis, tuple[str, ...]] = {}
    for role, group in (spec.resolved.entity_groups or {}).items():
        axis = role_key_axis(role)
        if group.whole_of and axis is not None and entities.get(role):
            sides[axis] = tuple(sorted(entities[role]))
    return [(axis, sides[axis]) for axis in _FLOW_AXES if axis in sides]


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def _population_sides(whole_named: Mapping[str, tuple[str, ...]]) -> set[RoleAxis]:
    parties = get_index().parties
    return {
        axis
        for dcids in whole_named.values()
        if dcids and (row := parties.get(dcids[0])) is not None and (axis := row.sole_axis())
    }


def noted_warnings(
    spec: Spec, words: Collection[str], *, spec_id: str | None = None
) -> list[Warning]:
    """The datasets' notes on any of `words`, each once. ONE Data Climate Finance notes "aid", since
    its numbers count other official flows as well as ODA.
    """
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
    index = get_index()
    return sorted({index.dataset_of(ref) for ref in excluded} & index.datasets.keys())


def _words_bound(slot_filters: Sequence[ResolvedFilter]) -> set[tuple[str, str]]:
    return {
        (slot_filter.key.property.ref, ref.ref)
        for slot_filter in slot_filters
        if slot_filter.provenance in _NAMED_PROVENANCES and slot_filter.key.property is not None
        for ref in slot_filter.refs
    }


def _measure_values(identity: BaseIdentity) -> list[tuple[str, str]]:
    """Axes with no single value are left out, and an identity pinning a `StatVar` gives none."""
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
    """A provider composite elects one year for "latest", so the request decides before the window."""
    if requested == "latest":
        return "latest"
    kind = identity.requested_window.kind
    return "named" if kind == "range" else kind
