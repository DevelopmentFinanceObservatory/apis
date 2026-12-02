"""What a request asked of its answer's measure and window (`models.PartAsked`).

The sources offered beside an answer are minted from its first answer, and two facts of
that answer are not in its identity: whether the request named each measure value or the
measure election chose it, and whether a one-year window was a named year or the latest
year a provider composite elected (`scope.provider.elect_latest_window`). `part_asked`
records both on the part, outside the identity and its `spec_id`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from code_index.scope_conventions import NETTING_BASIS_SLOT, BasisMeasure
from code_index.shared import get_measure_index
from search.models import (
    AskedMeasure,
    BaseIdentity,
    IdentityBindingValue,
    IdentityShapeSchema,
    PartAsked,
    PartOrigin,
    RequestedWindow,
    ResolvedFilter,
    Spec,
    WindowAskedKind,
)
from search.scope.basis import entry_measure
from search.scope.state import ScopeState

from .qualifier_match import QualifierMatch

# The identity shape field each shape measure axis reads.
_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}

# Slot provenances that say the request's words bound the slot's value.
_NAMED_PROVENANCES = frozenset({"text_recognized", "declared_grouping"})


def basis_values(basis: BasisMeasure) -> frozenset[tuple[str, str]]:
    """The measure-axis values an identity counted on `basis` holds: its population type,
    its measured property, its flow type and its netting basis where it binds one."""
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
    part's stated or carried measure-basis entry binds (`scope.basis.entry_measure`)."""
    named = {(match.code_system, match.code_dcid) for match in matches}
    if (asked := entry_measure(scope.entries_on("measure_basis"))) is not None:
        named |= basis_values(asked[1])
    return frozenset(named)


def part_asked(
    spec: Spec,
    *,
    named: Collection[tuple[str, str]],
    posted: bool,
    origin: PartOrigin | None,
) -> PartAsked:
    """What the request of a definite part answering with `spec` asked of its measure and
    window.

    Each measure-axis value the identity holds reads as named when the request named it:
    on a part a question answers, a value in ``named`` (`RegionResult.named_measure`) or one
    a slot on the axis bound from the question's words; on a part a dataset_resubmit
    identity entry posted (``posted``), every value, since the entry binds each, unless the
    entry carries ``origin``, when a value reads as named where the origin named the same
    value on the same axis. Every other value reads as elected.

    The window is the origin's where the entry carries one, since a switch keeps the first
    answer's years. Otherwise a request asking for the latest year reads "latest" whatever
    window the identity holds, and an identity's window reads "named" for a range, "latest"
    for a latest window and "all" for none."""
    identity = spec.definition.identity
    if origin is not None:
        named_values = {
            (item.axis, item.value) for item in origin.asked.measure if item.kind == "named"
        }
    else:
        named_values = set(named) | _words_bound(spec.resolved.trace.slot_filters)
    measure = [
        AskedMeasure(
            axis=axis,
            value=value,
            kind="named"
            if (posted and origin is None) or (axis, value) in named_values
            else "elected",
        )
        for axis, value in _measure_values(identity)
    ]
    window = (
        origin.asked.window
        if origin is not None
        else _window(identity, spec.resolved.trace.requested_window)
    )
    return PartAsked(measure=measure, window=window)


def _words_bound(slot_filters: Sequence[ResolvedFilter]) -> set[tuple[str, str]]:
    """The (property, value) pairs of each slot the question's words bound."""
    return {
        (slot_filter.key.property.ref, ref.ref)
        for slot_filter in slot_filters
        if slot_filter.provenance in _NAMED_PROVENANCES and slot_filter.key.property is not None
        for ref in slot_filter.refs
    }


def _measure_values(identity: BaseIdentity) -> list[tuple[str, str]]:
    """The value `identity` holds on each measure axis of the code index, in axis order:
    its shape's field for a shape axis, the value its slot binds for a constraint axis.
    An axis the identity holds no single value on is left out, and an identity pinning a
    StatVar holds none."""
    shape = identity.shape
    if not isinstance(shape, IdentityShapeSchema):
        return []
    slots = {
        slot.property: slot.binding.ref
        for slot in identity.slots
        if isinstance(slot.binding, IdentityBindingValue)
    }
    values: list[tuple[str, str]] = []
    for axis in get_measure_index().axes:
        if axis.kind == "shape":
            value = getattr(shape, _SHAPE_FIELDS[axis.axis], None)
        else:
            value = slots.get(axis.axis)
        if isinstance(value, str):
            values.append((axis.axis, value))
    return values


def _window(identity: BaseIdentity, requested: RequestedWindow | None) -> WindowAskedKind:
    """What a request asked of its years: "latest" when it asked for the latest year,
    which a provider composite's identity holds as the one year it elects, else read off
    the identity's window."""
    if requested == "latest":
        return "latest"
    kind = identity.requested_window.kind
    return "named" if kind == "range" else kind
