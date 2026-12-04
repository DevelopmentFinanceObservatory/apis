"""What a request asked of its answer's measure and window (`models.PartAsked`).

The sources offered beside an answer are minted from its first answer, and two facts of
that answer are not in its identity: whether the request named each measure value or the
measure election chose it, and whether a one-year window was a named year or the latest
year a provider composite elected (`scope.provider.elect_latest_window`). A third, the
datasets its source mentions excluded, travels with the part only as the provenances a
composite reads (`DefinitePart.excluded_sources`). `part_asked` records all three on the
part, outside the identity and its `spec_id`.

A part a question answered also records what the question gave its departures and dataset
notes (`AskedQuestion`, `asked_question`): the question's words for each group, the flow
sides it named, each whole population it named, the place it named without a direction and
the words some dataset notes. A rebuilt part reads them back onto its region
(`restored_question`) and states its departures and notes from them against the identity
it then answers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, get_args

from code_index.scope_conventions import NETTING_BASIS_SLOT, BasisMeasure
from code_index.shared import get_index, get_measure_index
from dfo_platform.roles import role_key_axis
from search.engine.departures import direction_inferred, served_datasets
from search.engine.region.codes import SLOT_DEFAULTED
from search.engine.region.source_choice import asked_exclusion_warnings
from search.engine.region.whole_totals import whole_total_unpublished_facts
from search.engine.retrieval.bound_values import MEASURE_AXIS_SHAPE_FIELDS
from search.engine.spec_id import identity_spec_id
from search.heading.departure_fact import DepartureFact, StatedDirection
from search.models import (
    MAX_ASKED_EXCLUSIONS,
    MAX_ASKED_NAME_CHARS,
    MAX_ASKED_NAMES,
    MAX_ASKED_POPULATIONS,
    MAX_ASKED_WARNING_CHARS,
    MAX_ASKED_WARNINGS,
    MAX_DECLARING_DATASETS,
    MAX_EXCLUSION_PHRASE_CHARS,
    MAX_NOTED_WORD_CHARS,
    MAX_NOTED_WORDS,
    MAX_POPULATION_PARTIES,
    MAX_SIDE_ENTITIES,
    MAX_UNDIRECTED_PLACES,
    AskedDirection,
    AskedExclusion,
    AskedMeasure,
    AskedPopulation,
    AskedQuestion,
    AskedSide,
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
    RoleAxis,
    Spec,
    Warning,
    WindowAskedKind,
)
from search.scope.basis import entry_measure
from search.scope.state import ScopeState

from .qualifier_match import QualifierMatch

if TYPE_CHECKING:
    from search.engine.region.result import RegionResult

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


@dataclass(frozen=True, slots=True)
class QuestionInputs:
    """What a part's question gave its departures and notes, read off the region its door
    built (`of`), which `asked_question` records on the part as `AskedQuestion`.

    `entity_words` are the question's words for each name (`RegionResult.entity_words`),
    `members_in_words` whether the door asks for a side's members in words,
    `entity_refs` the places the binding holds for each text of the part,
    `every_member_axes` the sides it asked every member of, `whole_named` each whole
    population a text names, `direction` the place it named without a direction that the
    answer states, and `noted_words` the words some declared dataset notes."""

    entity_words: Mapping[str, str]
    members_in_words: bool = False
    entity_refs: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    every_member_axes: frozenset[RoleAxis] = frozenset()
    whole_named: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    direction: StatedDirection | None = None
    noted_words: tuple[str, ...] = ()

    @classmethod
    def of(cls, region: RegionResult) -> QuestionInputs | None:
        """What `region`'s question gave, None where no question answered it: a region a
        dataset_resubmit identity or candidate post built, which holds no words of one."""
        if region.posted_identity or region.entity_words is None:
            return None
        return cls(
            entity_words=region.entity_words,
            members_in_words=region.members_in_words,
            entity_refs=region.entity_refs,
            every_member_axes=region.every_member_axes,
            whole_named=region.whole_named,
            direction=region.stated_direction,
            noted_words=region.noted_words,
        )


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
    question: QuestionInputs | None = None,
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

    The question record (`PartAsked.question`) is, likewise, the origin's or the carried
    echo's, read against `spec` (`rebuilt_question`). A part a question answers records
    ``question`` (`QuestionInputs`, `asked_question`), and its reading warnings leave out
    ``noted_stated``, the dataset notes the part states (`RegionResult.noted_warnings`), so
    each note is recorded once, as the question's words. A part a bare identity post built
    records none."""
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
            question=(
                None
                if carried.question is None
                else rebuilt_question(spec, carried.question, compare=True)
            ),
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
        recorded = (
            None
            if origin.asked.question is None
            else rebuilt_question(spec, origin.asked.question, compare=False)
        )
    else:
        recorded = None if posted or question is None else asked_question(spec, question)
    return PartAsked(
        measure=measure,
        window=window,
        excluded_datasets=excluded_datasets,
        exclusions=exclusions,
        warnings=read,
        question=recorded,
    )


def asked_question(spec: Spec, question: QuestionInputs) -> AskedQuestion:
    """The record of what `question` gave the departures and notes of the part answering
    with `spec` (`AskedQuestion`):

    - the question's words for each group label of `spec` (`EntityGroup.label`) that
      `question.entity_words` holds;
    - the flow sides it named: each side whose identity entities include a place a text of
      the part bound (`QuestionInputs.entity_refs`), each side it asked every member of, and
      the side of each whole population it named;
    - each side `spec` reads whole that it named nothing on, with the totals bound there
      (`whole_sides_of`);
    - each whole population a text named, the place it named without a direction that the
      answer states (`StatedDirection`), and the words some declared dataset notes.

    An entry over a bound of the record is left out, so the record always validates; a
    place set or a dataset list over its bound keeps its first entries."""
    identity = spec.definition.identity
    labels = [group.label for group in (spec.resolved.entity_groups or {}).values()]
    entity_words = {
        label: words
        for label in dict.fromkeys(labels)
        if label
        and (words := question.entity_words.get(label))
        and len(label) <= MAX_ASKED_NAME_CHARS
        and len(words) <= MAX_ASKED_NAME_CHARS
    }
    bound = {dcid for refs in question.entity_refs.values() for dcid in refs}
    named = {
        axis
        for role, dcids in identity.entities.items()
        if (axis := role_key_axis(role)) is not None and bound.intersection(dcids)
    }
    named |= question.every_member_axes
    named |= _population_sides(question.whole_named)
    named_sides = [axis for axis in _FLOW_AXES if axis in named]
    noted = [word for word in question.noted_words if len(word) <= MAX_NOTED_WORD_CHARS]
    return AskedQuestion(
        members_in_words=question.members_in_words,
        entity_words=dict(list(entity_words.items())[:MAX_ASKED_NAMES]),
        named_sides=named_sides,
        whole_sides=_unnamed_whole_sides(spec, frozenset(named_sides)),
        whole_named=[
            AskedPopulation(words=words, parties=list(parties))
            for words, parties in question.whole_named.items()
            if words
            and parties
            and len(words) <= MAX_ASKED_NAME_CHARS
            and len(parties) <= MAX_POPULATION_PARTIES
        ][:MAX_ASKED_POPULATIONS],
        undirected=_asked_direction(question.direction),
        noted_words=list(dict.fromkeys(noted))[:MAX_NOTED_WORDS] or None,
    )


def rebuilt_question(spec: Spec, recorded: AskedQuestion, *, compare: bool) -> AskedQuestion:
    """`recorded`, the question record a rebuilt part answering with `spec` carries, read
    against `spec`: each side `spec` reads whole that the record leaves unnamed, with the
    totals bound there now (`AskedQuestion.whole_sides`).

    Where `compare`, on a part that is its own origin, whose entry a verbatim replay and an
    edit both post, a side `spec` reads whole whose totals differ from those the record
    holds for it, or that it holds none for, was named by the edit and joins `named_sides`:
    its `whole_total_read` no longer states that nothing was named there. A replay and an
    edit of the date or another side keep the totals. A switch to another dataset compares
    nothing, since it binds that dataset's totals, and its record holds them for the next
    edit."""
    named = set(recorded.named_sides)
    if compare:
        held = {side.axis: tuple(side.entities) for side in recorded.whole_sides}
        named |= {axis for axis, entities in whole_sides_of(spec) if held.get(axis) != entities}
    named_sides = [axis for axis in _FLOW_AXES if axis in named]
    return recorded.model_copy(
        update={
            "named_sides": named_sides,
            "whole_sides": _unnamed_whole_sides(spec, frozenset(named_sides)),
        }
    )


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


def restated_direction(spec: Spec, direction: AskedDirection | None) -> tuple[DepartureFact, ...]:
    """The `direction_inferred` departure a rebuilt part answering with `spec` states again
    from `direction` (`AskedQuestion.undirected`): while its identity binds one of the
    recorded places on the recorded side and none on another, with the recorded words and
    reason. An edit that moves the place to the other side, or replaces it, drops it.

    The reason's dataset, for `declaration`, is the first of the declaring datasets `spec`
    is served from (`departures.served_datasets`), named as its sources name it, so a click
    to another declaring dataset cites that dataset, as a fresh question answered from it
    does; else the dataset the first answer cited."""
    if direction is None:
        return ()
    places = set(direction.places)
    here: set[str] = set()
    elsewhere: set[str] = set()
    for role, dcids in spec.definition.identity.entities.items():
        (here if role_key_axis(role) == direction.axis else elsewhere).update(dcids)
    if not places & here or places & elsewhere:
        return ()
    listed = direction.listed_label
    if direction.read_by == "declaration":
        served = sorted(served_datasets(spec).intersection(direction.listed_by))
        labels = {source.ref: source.label for source in spec.resolved.trace.resolved_sources}
        if served and (label := labels.get(served[0])):
            listed = label
    return (
        direction_inferred(
            direction.words, direction.axis, read_by=direction.read_by, listed_by=listed
        ),
    )


def restored_question[R: RegionResult](region: R, asked: PartAsked | None, *, compare: bool) -> R:
    """`region`, a definite part the dataset_resubmit door rebuilt, carrying what its
    question gave its departures (`asked.question`), read against its answer
    (`rebuilt_question`, `compare` on a part that is its own origin): the question's words
    for its groups and its door's form (`RegionResult.entity_words`, `members_in_words`),
    the sides it named (`RegionResult.named_sides`), the place it named without a direction
    (`restated_direction`), and the whole populations it named that the answer's dataset
    publishes no total of (`whole_totals.whole_total_unpublished_facts`). A part with no
    record, a bare identity post's or an entry issued before the record existed, is
    returned as it is, and states its departures without the question's words."""
    if region.status != "definite" or asked is None or asked.question is None:
        return region
    spec = region.specs[0]
    question = rebuilt_question(spec, asked.question, compare=compare)
    unpublished = whole_total_unpublished_facts(
        spec, {population.words: tuple(population.parties) for population in question.whole_named}
    )
    return dataclasses.replace(
        region,
        entity_words=dict(question.entity_words),
        members_in_words=question.members_in_words,
        named_sides=frozenset(question.named_sides),
        inferred_facts=(*region.inferred_facts, *restated_direction(spec, question.undirected)),
        unpublished_whole_facts=(
            {**region.unpublished_whole_facts, spec.spec_id: tuple(unpublished)}
            if unpublished
            else region.unpublished_whole_facts
        ),
    )


# The flow sides, in the order a record lists them.
_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def _unnamed_whole_sides(spec: Spec, named: frozenset[RoleAxis]) -> list[AskedSide]:
    """Each side `spec` reads whole that is not in `named`, with its totals, as a record
    holds it (`AskedQuestion.whole_sides`)."""
    return [
        AskedSide(axis=axis, entities=list(entities))
        for axis, entities in whole_sides_of(spec)
        if axis not in named and len(entities) <= MAX_SIDE_ENTITIES
    ]


def _population_sides(whole_named: Mapping[str, tuple[str, ...]]) -> set[RoleAxis]:
    """The flow side of each whole population in `whole_named`, read off its first party
    (`PartyRow.sole_axis`), as `whole_totals.whole_total_unpublished_facts` reads it."""
    parties = get_index().parties
    return {
        axis
        for dcids in whole_named.values()
        if dcids and (row := parties.get(dcids[0])) is not None and (axis := row.sole_axis())
    }


def _asked_direction(direction: StatedDirection | None) -> AskedDirection | None:
    """The record of the `direction_inferred` departure `direction` states, None where it
    states none or its words or places fall outside the record's bounds."""
    if direction is None:
        return None
    fact = direction.fact
    words = fact.asked or ""
    if (
        not words
        or len(words) > MAX_ASKED_NAME_CHARS
        or not direction.places
        or fact.over is None
        or fact.read_by is None
    ):
        return None
    label = fact.listed_by
    return AskedDirection(
        words=words,
        places=list(direction.places[:MAX_UNDIRECTED_PLACES]),
        axis=fact.over,
        read_by=fact.read_by,
        listed_by=list(direction.listed_by[:MAX_DECLARING_DATASETS]),
        listed_label=label if label and len(label) <= MAX_ASKED_NAME_CHARS else None,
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

    It also states the notes the datasets `spec` serves declare on the question's words
    (`AskedQuestion.noted_words`, `noted_warnings`), whatever measure it reads: a switch
    to another publisher states that publisher's note, and a switch to a dataset noting
    none of the words states none. The notes are stated under `noted_under`, a reading's
    spec_id in a rebuilt candidates set, else unscoped. An `asked` recorded before the
    question record existed, which holds each note as a `slot_defaulted` warning, states it
    again verbatim on the same measure."""
    measure = measure_id(spec.definition.identity)
    found = [
        Warning(code=item.code, severity=item.severity, message=item.message)
        for item in asked.warnings
        if item.on == "part" and item.measure == measure
    ]
    words = () if asked.question is None else asked.question.noted_words or ()
    noted = noted_warnings(spec, words, spec_id=noted_under)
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
