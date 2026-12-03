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
from typing import cast, get_args

from code_index.scope_conventions import NETTING_BASIS_SLOT, BasisMeasure
from code_index.shared import get_index, get_measure_index
from search.engine.departures import served_datasets
from search.engine.region.codes import SLOT_DEFAULTED
from search.engine.region.source_choice import asked_exclusion_warnings
from search.engine.retrieval.bound_values import MEASURE_AXIS_SHAPE_FIELDS
from search.engine.spec_id import identity_spec_id
from search.models import (
    MAX_ASKED_EXCLUSIONS,
    MAX_ASKED_WARNING_CHARS,
    MAX_ASKED_WARNINGS,
    MAX_EXCLUSION_PHRASE_CHARS,
    MAX_NOTED_WORDS,
    AskedExclusion,
    AskedMeasure,
    AskedWarning,
    BaseIdentity,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentityWindowAll,
    PartAsked,
    PartOrigin,
    ReadingWarningCode,
    RequestedWindow,
    ResolvedFilter,
    Spec,
    Warning,
    WindowAskedKind,
)
from search.scope.basis import entry_measure
from search.scope.state import ScopeState

from .qualifier_match import QualifierMatch

# The warning codes about how the question was read (`PartAsked.warnings`).
READING_WARNING_CODES: frozenset[str] = frozenset(get_args(ReadingWarningCode.__value__))
# Those a part states itself; the exclusions it records state its query_qualifier_dropped.
_PART_READING_CODES = READING_WARNING_CODES - {"query_qualifier_dropped"}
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
    warnings: Sequence[Warning] = (),
    stated: Sequence[Warning] = (),
    noted: Sequence[str] = (),
    noted_stated: Collection[Warning] = (),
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
    (`RegionResult.idle_exclusions`), under `spec`'s measure_id (`measure_id`), at most
    `MAX_ASKED_EXCLUSIONS`, and the warnings about how the question was read among
    ``warnings``, the part's own (`PartAsked.warnings`, `reading_warnings`), and among
    ``stated``, the response's that the part leaves unapplied, under the same measure_id; a
    posted part carries its origin's or its echo's.

    The noted words (`PartAsked.noted_words`) are, likewise, the origin's or the carried
    echo's. A part a question answers records ``noted``, the words its datasets note that
    the question uses (`RegionResult.noted_words`), where `spec` states a note on one of
    them (`noted_warnings`), and its reading warnings leave out ``noted_stated``, the notes
    the part states on them (`RegionResult.noted_warnings`), so each note is recorded once,
    as words."""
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
            warnings=carried.warnings,
            noted_words=carried.noted_words,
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
                AskedExclusion(
                    phrase=words[:MAX_EXCLUSION_PHRASE_CHARS], idle_measure=measure_id(identity)
                )
                for words in idle
                if words
            ),
        ][:MAX_ASKED_EXCLUSIONS]
    )
    read = (
        origin.asked.warnings
        if origin is not None
        else reading_warnings(
            spec, [warning for warning in warnings if warning not in noted_stated], stated=stated
        )
    )
    if origin is not None:
        noted_words = origin.asked.noted_words
    else:
        noted_words = (
            list(dict.fromkeys(noted))[:MAX_NOTED_WORDS] if noted_warnings(spec, noted) else None
        )
    return PartAsked(
        measure=measure,
        window=window,
        excluded_datasets=excluded_datasets,
        exclusions=exclusions,
        warnings=read,
        noted_words=noted_words,
    )


def measure_id(identity: BaseIdentity) -> str:
    """The measure an identity reads, hashed: "measure_" and the spec_id hash of its shape
    and slots alone, its places, window, facets and breakdowns left out, so an edit of the
    date or a place keeps it and an edit of the measure moves it."""
    measure = identity.model_copy(
        update={
            "entities": {},
            "requested_window": IdentityWindowAll(),
            "facets": None,
            "open_roles": None,
        }
    )
    return "measure_" + identity_spec_id(measure).removeprefix("spec_")


def reading_warnings(
    spec: Spec, warnings: Sequence[Warning], *, stated: Sequence[Warning] = ()
) -> list[AskedWarning]:
    """`spec`'s `asked` record of the warnings about how its question was read, under its
    measure_id, at most `MAX_ASKED_WARNINGS`: each of `warnings`, the part's own, unscoped
    or under `spec`'s spec_id, whose code a part states (`retrieval_score_weak`,
    `slot_defaulted`), then each of `stated`, the response's warnings whose phrase this
    part leaves unapplied (`RegionResult.unapplied_qualifier_warnings`), on the response."""
    measure = measure_id(spec.definition.identity)
    own = [
        AskedWarning(
            code=cast("ReadingWarningCode", warning.code),
            severity=warning.severity,
            message=warning.message[:MAX_ASKED_WARNING_CHARS],
            measure=measure,
        )
        for warning in warnings
        if warning.code in _PART_READING_CODES and warning.spec_id in (None, spec.spec_id)
    ]
    response = [
        AskedWarning(
            code=cast("ReadingWarningCode", warning.code),
            severity=warning.severity,
            message=warning.message[:MAX_ASKED_WARNING_CHARS],
            measure=measure,
            on="response",
        )
        for warning in stated
        if warning.code in READING_WARNING_CODES
    ]
    return [*own, *response][:MAX_ASKED_WARNINGS]


def restated_warnings(
    spec: Spec, asked: PartAsked, *, noted_under: str | None = None
) -> list[Warning]:
    """The warnings `spec`, a rebuilt part's answer, states again from `asked`, what its
    entry echoed, with no model call: each reading warning raised on its measure
    (`PartAsked.warnings`), each mention that removed nothing from its measure, and each
    organisation an exclusion left out as a source that `spec` counts or may count as a
    party (`source_choice.asked_exclusion_warnings`). A date or place edit keeps the
    measure; a measure edit or a switch to another dataset's shape moves it.

    It also states the notes the datasets `spec` serves declare on the question's noted
    words (`PartAsked.noted_words`, `noted_warnings`), whatever measure it reads: a switch
    to another publisher states that publisher's note, and a switch to a dataset noting
    none of the words states none. The notes are stated under `noted_under`, a reading's
    spec_id in a rebuilt candidates set, else unscoped. An `asked` recorded before the
    words were, which holds each note as a `slot_defaulted` warning, states it again
    verbatim on the same measure."""
    measure = measure_id(spec.definition.identity)
    found = [
        Warning(code=item.code, severity=item.severity, message=item.message)
        for item in asked.warnings
        if item.on == "part" and item.measure == measure
    ]
    noted = noted_warnings(spec, asked.noted_words or (), spec_id=noted_under)
    return [
        *found,
        *(warning for warning in noted if warning not in found),
        *asked_exclusion_warnings(spec, asked.exclusions, measure=measure),
    ]


def noted_warnings(
    spec: Spec, words: Collection[str], *, spec_id: str | None = None
) -> list[Warning]:
    """The note each dataset `spec` is served from (`departures.served_datasets`) declares
    on one of `words` (`DatasetDeclaration.noted_words`), each note once, in the code
    index's dataset order, warned `slot_defaulted` under `spec_id`. ONE Data Climate
    Finance notes "aid", since its figures count other official flows as well as ODA; a
    dataset noting none of `words` adds none. Both the first answer
    (`pipeline._stating_noted_words`) and a rebuilt part (`restated_warnings`) state notes
    through it."""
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


def restated_response_warnings(spec: Spec, asked: PartAsked) -> list[Warning]:
    """The response's warnings `spec`, a rebuilt part's answer, carries again from `asked`
    while it reads the measure they were raised on: each phrase of the question no part
    applied, which the response states once (`PartAsked.warnings` on "response")."""
    measure = measure_id(spec.definition.identity)
    return [
        Warning(code=item.code, severity=item.severity, message=item.message)
        for item in asked.warnings
        if item.on == "response" and item.measure == measure
    ]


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
