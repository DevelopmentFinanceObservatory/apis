"""What a request asked of its answer's measure and window (`models.PartAsked`).

The sources offered beside an answer are minted from its first answer, and two facts of
that answer are not in its identity: whether the request named each measure value or the
measure election chose it, and whether a one-year window was a named year or the latest
year a provider composite elected (`scope.provider.elect_latest_window`). A third, the
datasets its source mentions excluded, travels with the part only as the provenances a
composite reads (`DefinitePart.excluded_sources`). `part_asked` records all three on the
part, outside the identity and its `spec_id`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from code_index.scope_conventions import NETTING_BASIS_SLOT, BasisMeasure
from code_index.shared import get_index, get_measure_index
from search.engine.retrieval.bound_values import MEASURE_AXIS_SHAPE_FIELDS
from search.models import (
    AskedExclusion,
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
from search.models.asked import MAX_ASKED_EXCLUSIONS, MAX_EXCLUSION_PHRASE_CHARS
from search.scope.basis import entry_measure
from search.scope.state import ScopeState

from .qualifier_match import QualifierMatch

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
    excluded: Collection[str],
    carried: PartAsked | None = None,
    organisations: Sequence[AskedExclusion] = (),
    idle: Sequence[str] = (),
) -> PartAsked:
    """What the request of a definite part answering with `spec` asked of its measure and
    window, and the datasets it excluded.

    Each measure-axis value the identity holds reads as named when the request named it. On
    a part a question answers, that is a value in ``named`` (`RegionResult.named_measure`)
    or one a slot on the axis bound from the question's words. On a part a dataset_resubmit
    identity entry posted (``posted``), every value reads as named, since the entry binds
    each, unless the entry carries ``origin``, when a value reads as named where the origin
    named the same value on the same axis. Every other value reads as elected.

    The window is the origin's where the entry carries one, since a switch keeps the first
    answer's years. Otherwise a request asking for the latest year reads "latest" whatever
    window the identity holds, and an identity's window reads "named" for a range, "latest"
    for a latest window and "all" for none.

    The excluded datasets are the origin's where the entry carries one, since an entry
    echoes only the exclusions a composite reads. Otherwise they are the declared datasets
    of ``excluded``, the member provenances the part's source mentions remove
    (`RegionResult.excluded_sources`).

    A posted part that is its own origin, its entry carrying none or its edit leaving the
    origin's offers, reads what the door carried of its entry's echo, ``carried``
    (`RegionResult.carried_asked`): its excluded datasets and window, and each measure value
    the identity still holds on the same axis as the echo's kind, any other as named.

    The exclusions whose warnings a rebuilt part states again (`PartAsked.exclusions`) are,
    like the excluded datasets, the origin's or the carried echo's. A part a question
    answers records the exclusions that left ``organisations`` out as a source
    (`RegionResult.asked_exclusions`), then each ``idle`` mention, one that removed nothing
    (`RegionResult.idle_exclusions`), under `spec`'s spec_id, at most
    `MAX_ASKED_EXCLUSIONS`."""
    identity = spec.definition.identity
    if origin is None and carried is not None:
        kinds = {(item.axis, item.value): item.kind for item in carried.measure}
        return PartAsked(
            measure=[
                AskedMeasure(axis=axis, value=value, kind=kinds.get((axis, value), "named"))
                for axis, value in _measure_values(identity)
            ],
            window=carried.window,
            excluded_datasets=carried.excluded_datasets,
            exclusions=carried.exclusions,
        )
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
    excluded_datasets = (
        origin.asked.excluded_datasets if origin is not None else excluded_datasets_of(excluded)
    )
    exclusions = (
        origin.asked.exclusions
        if origin is not None
        else [
            *organisations,
            *(
                AskedExclusion(phrase=words[:MAX_EXCLUSION_PHRASE_CHARS], idle_spec_id=spec.spec_id)
                for words in idle
                if words
            ),
        ][:MAX_ASKED_EXCLUSIONS]
    )
    return PartAsked(
        measure=measure, window=window, excluded_datasets=excluded_datasets, exclusions=exclusions
    )


def carried_asked(echo: PartAsked, posted: BaseIdentity) -> PartAsked:
    """What a dataset_resubmit part that is its own origin keeps of `echo`, the `asked` its
    entry carries (`RegionResult.carried_asked`): the excluded datasets and each measure
    value's kind, which `part_asked` reads where the identity still holds the value, and the
    window `posted`, the identity the entry posts, asks for: latest for a latest window, as
    a latest question's entry posts it (`Part.entry`), named for a range, all for none."""
    kind = posted.requested_window.kind
    return echo.model_copy(update={"window": "named" if kind == "range" else kind})


def excluded_datasets_of(excluded: Collection[str]) -> list[str]:
    """The declared datasets (`CodeIndex.datasets`) holding one of the member provenances
    `excluded`, sorted."""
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
            value = getattr(shape, MEASURE_AXIS_SHAPE_FIELDS[axis.axis], None)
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
