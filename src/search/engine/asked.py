"""Record the requested measure and window (`models.PartAsked`).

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
import logging
import threading
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, get_args

from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.families.values.measure_families import MEASURE_AXIS_SHAPE_FIELDS
from dfo_apis.search.models.doors.request import (
    PartOrigin,
)
from dfo_apis.search.models.parts.asked import (
    MAX_ASKED_EXCLUSIONS,
    MAX_ASKED_NAME_CHARS,
    MAX_ASKED_NAMES,
    MAX_ASKED_POPULATIONS,
    MAX_ASKED_SETS,
    MAX_ASKED_WARNING_CHARS,
    MAX_ASKED_WARNINGS,
    MAX_DECLARING_DATASETS,
    MAX_EXCLUSION_PHRASE_CHARS,
    MAX_NOTED_WORD_CHARS,
    MAX_NOTED_WORDS,
    MAX_POPULATION_PARTIES,
    MAX_SET_MEMBERS,
    MAX_SIDE_ENTITIES,
    MAX_UNDIRECTED_PLACES,
    AskedDirection,
    AskedExclusion,
    AskedMeasure,
    AskedPopulation,
    AskedQuestion,
    AskedReading,
    AskedSet,
    AskedSide,
    AskedWarning,
    PartAsked,
    ReadingWarningCode,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import SLOT_DEFAULTED, STATED_CHOICE_NOT_APPLIED
from dfo_apis.search.models.spec.scope import (
    Entry,
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.spec.trace import (
    ResolvedFilter,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    RequestedWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentityWindowAll,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.vocab import (
    WindowAskedKind,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.render.facts.departure_fact import DepartureFact, StatedDirection
from dfo_apis.search.retrieval.units.departures import direction_inferred, served_datasets
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.axes.basis import entry_measure
from dfo_apis.search.scope.axes.region import region_residuals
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
from dfo_data_tools.platform.wire.validation import pointer_segment
from search.engine.region.source_choice import asked_exclusion_warnings
from search.engine.region.whole_totals import official_donors_facts, whole_total_unpublished_facts

if TYPE_CHECKING:
    from search.engine.region.result import RegionResult

logger = logging.getLogger(__name__)

# The warning codes about how the question was read (`PartAsked.warnings`).
READING_WARNING_CODES: frozenset[str] = frozenset(get_args(ReadingWarningCode.__value__))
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


@dataclass(frozen=True, slots=True)
class QuestionInputs:
    """What a part's question gave its departures and notes, read off the region its door
    built (`of`), which `asked_question` records on the part as `AskedQuestion`.

    `entity_words` are the question's words for each name (`RegionResult.entity_words`),
    `entity_readings` the reading each group label of them names,
    `members_in_words` whether the door asks for a side's members in words,
    `entity_refs` the places the binding matches for each text of the part,
    `every_member_axes` the sides it asked every member of, `whole_named` each whole
    population a text names, `direction` the place it named without a direction that the
    answer states, `noted_words` the words some declared dataset notes, and `stated_scope`
    the scope entries its words stated that the scope it attaches leaves out
    (`stated_scope_rows`). `folded` marks
    a part folded into an earlier part's merged answer (`conjoin._status_part`), which
    states neither its direction, nor a population its dataset publishes no total of, nor a
    dataset note, so its record contains none of them."""

    entity_words: Mapping[str, str]
    entity_readings: Mapping[str, AskedReading] = dataclasses.field(default_factory=dict)
    members_in_words: bool = False
    entity_refs: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    every_member_axes: frozenset[RoleAxis] = frozenset()
    whole_named: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    direction: StatedDirection | None = None
    noted_words: tuple[str, ...] = ()
    stated_scope: tuple[Entry, ...] = ()
    folded: bool = False

    @classmethod
    def of(
        cls, region: RegionResult, *, folded: bool = False, scope: PartScope | None = None
    ) -> QuestionInputs | None:
        """What `region`'s question gave, None where no question answered it: a region a
        dataset_resubmit identity or candidate post built, which has no words of one.
        `folded` where the part is folded into an earlier part's answer, and `scope` the
        scope the part attaches (`RegionResult.scope_choices`, or a merge's
        `conjoin._merged_part_scope`), whose stated rows it records."""
        if region.posted_identity or region.entity_words is None:
            return None
        return cls(
            entity_words=region.entity_words,
            entity_readings=region.entity_readings,
            members_in_words=region.members_in_words,
            entity_refs=region.entity_refs,
            every_member_axes=region.every_member_axes,
            whole_named=region.whole_named,
            direction=region.stated_direction,
            noted_words=region.noted_words,
            stated_scope=stated_scope_rows(scope),
            folded=folded,
        )


def stated_scope_rows(scope: PartScope | None) -> tuple[Entry, ...]:
    """The entries the request's words stated that `scope` leaves out: each
    `stated_choice_not_applied` row of its `dropped_entries` whose entry is explicit with a
    text origin, once, in row order. A part's words state one option per axis at most
    (`stated_scope.read_stated_scope`), and a merge keeps only the rows a part's words
    stated (`conjoin._merged_part_scope`), so the rows list one entry per axis."""
    rows: list[Entry] = []
    for dropped in () if scope is None else scope.dropped_entries:
        entry = dropped.entry
        if (
            dropped.code == STATED_CHOICE_NOT_APPLIED
            and entry.provenance == "explicit"
            and entry.read_from_text
            and entry not in rows
        ):
            rows.append(entry)
    return tuple(rows)


def posted_stated_scope(question: AskedQuestion | None) -> tuple[Entry, ...]:
    """The stated entries a posted question record holds (`AskedQuestion.stated_scope`),
    which a dataset_resubmit judges again against the identity it answers."""
    if question is None:
        return ()
    return tuple(question.stated_scope or ())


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

    Each measure-axis value the identity has reads as named when the request named it. On
    a part a question answers, that is a value in ``named`` (`RegionResult.named_measure`)
    or one a slot on the axis bound from the question's words. On a part a dataset_resubmit
    identity entry posted (``posted``), every value reads as named, since the entry binds
    each, unless the entry includes ``origin``, when a value reads as named where the origin
    named the same value on the same axis. Every other value reads as elected.

    The window is the origin's where the entry includes one, since a switch keeps the first
    answer's years. Otherwise a request asking for the latest year reads "latest" whatever
    window the identity has, and an identity's window reads "named" for a range, "latest"
    for a latest window and "all" for none.

    The excluded datasets are the origin's where the entry includes one, since an entry
    echoes only the exclusions a composite reads. Otherwise they are the declared datasets
    of ``excluded``, the member provenances the part's source mentions remove
    (`RegionResult.excluded_sources`).

    A posted part that is its origin, its entry including none or its edit leaving the
    origin's offers, reads what the door included of its entry's echo, ``carried``
    (`RegionResult.carried_asked`): its excluded datasets and window, and each measure value
    the identity keeps, with its echoed kind. An added or changed axis value is named.

    The exclusions whose warnings a rebuilt part states again (`PartAsked.exclusions`) are,
    like the excluded datasets, the origin's or the included echo's. A part a question
    answers records the exclusions that left ``organisations`` out as a source
    (`RegionResult.asked_exclusions`), then each ``idle`` mention, one that removed nothing
    (`RegionResult.idle_exclusions`), under `spec`'s measure_id (`measure_id`), at most
    `MAX_ASKED_EXCLUSIONS`, and the warnings about how the question was read among
    ``warnings``, the part's less those the exclusions record states again
    (`PartAsked.warnings`, `reading_warnings`), and among
    ``stated``, the response's that the part leaves unapplied, under the same measure_id; a
    posted part includes its origin's or its echo's.

    The question record (`PartAsked.question`) is, likewise, the origin's or the included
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
    if origin is None:
        # The exclusions record states its warnings again, so the reading warnings
        # leave those out (`source_choice.asked_exclusion_warnings`).
        restated = {
            (warning.code, warning.message)
            for warning in asked_exclusion_warnings(spec, exclusions, measure=measure_id(identity))
        }
        read = reading_warnings(
            spec,
            [
                warning
                for warning in warnings
                if warning not in noted_stated and (warning.code, warning.message) not in restated
            ],
            stated=stated,
        )
    else:
        read = origin.asked.warnings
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

    - the question's words for each label a set of the question can take
      (`question.entity_words`, `place_roles.group_request_names`): the graph's, the
      registry's, its OECD reading's and its total's, those of `spec`'s groups first, so a
      resubmit that reads a set another way still finds its words, and the reading of the
      set each recorded label names (`question.entity_readings`).
    - the flow sides it named: each side whose identity entities include a place a text of
      the part bound (`QuestionInputs.entity_refs`), each side it asked every member of, and
      the side of each whole population it named.
    - each side `spec` reads whole that it named nothing on, with the totals bound there
      (`whole_sides_of`), and the dataset the code index elects for `spec`'s family
      (`measure_election.identity_dataset`).
    - each set the question named whose every member a role binds beside other places
      (`ResolvedSpec.named_sets`), with the members it named individually;
    - each whole population a text named, the place it named without a direction that the
      answer states (`StatedDirection`), and the words some declared dataset notes.
    - the scope entries its words stated that the scope the part attaches leaves out
      (`QuestionInputs.stated_scope`), the first on each axis, which a dataset_resubmit
      judges again (`dataset_resubmit._served_entry`). A folded part records the rows its
      own words earn.

    A folded part's record (`QuestionInputs.folded`) has no population, direction or
    noted word, since the part states no departure or note from them; the sides a
    population names still read as named. An entry over a bound of the record is left out,
    so the record always validates. A place set or a dataset list over its bound keeps its
    first entries. Each field that leaves an entry out is logged once per request
    (`noting_left_out_once`)."""
    identity = spec.definition.identity
    labels = [
        *(group.label for group in (spec.resolved.entity_groups or {}).values()),
        *(group.label for _role, group, _members in spec.resolved.named_sets),
        *question.entity_words,
    ]
    named_words = {
        label: words
        for label in dict.fromkeys(labels)
        if label and (words := question.entity_words.get(label))
    }
    entity_words = dict(
        [
            (label, words)
            for label, words in named_words.items()
            if len(label) <= MAX_ASKED_NAME_CHARS and len(words) <= MAX_ASKED_NAME_CHARS
        ][:MAX_ASKED_NAMES]
    )
    _note_left_out("entity_words", len(named_words) - len(entity_words))
    entity_readings = {
        label: reading
        for label in entity_words
        if (reading := question.entity_readings.get(label)) is not None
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
    populations = [
        (words, parties)
        for words, parties in question.whole_named.items()
        if words and parties and not question.folded
    ]
    whole_named = [
        AskedPopulation(words=words, parties=list(parties))
        for words, parties in populations
        if len(words) <= MAX_ASKED_NAME_CHARS and len(parties) <= MAX_POPULATION_PARTIES
    ][:MAX_ASKED_POPULATIONS]
    _note_left_out("whole_named", len(populations) - len(whole_named))
    named_sets = [
        AskedSet(
            role=role,
            group=group,
            members=sorted(members),
            named_alone=sorted(
                dcid
                for alone_role, dcid in spec.resolved.named_alone
                if alone_role == role
                and dcid in members | region_residuals(group, members, get_index())
            ),
        )
        for role, group, members in spec.resolved.named_sets
        if len(members) <= MAX_SET_MEMBERS
    ][:MAX_ASKED_SETS]
    _note_left_out("named_sets", len(spec.resolved.named_sets) - len(named_sets))
    words = [] if question.folded else list(dict.fromkeys(question.noted_words))
    noted = [word for word in words if len(word) <= MAX_NOTED_WORD_CHARS][:MAX_NOTED_WORDS]
    _note_left_out("noted_words", len(words) - len(noted))
    stated_scope = [
        entry
        for n, entry in enumerate(question.stated_scope)
        if all(other.axis != entry.axis for other in question.stated_scope[:n])
    ]
    _note_left_out("stated_scope", len(question.stated_scope) - len(stated_scope))
    return AskedQuestion(
        members_in_words=question.members_in_words,
        entity_words=entity_words,
        entity_readings=entity_readings or None,
        named_sides=named_sides,
        whole_sides=_unnamed_whole_sides(spec, frozenset(named_sides)),
        dataset=identity_dataset(identity),
        named_sets=named_sets,
        whole_named=whole_named,
        undirected=None if question.folded else _asked_direction(question.direction),
        noted_words=noted or None,
        stated_scope=stated_scope or None,
    )


def rebuilt_question(spec: Spec, recorded: AskedQuestion, *, compare: bool) -> AskedQuestion:
    """`recorded`, the question record a rebuilt part answering with `spec` includes, read
    against `spec`: each side `spec` reads whole that the record leaves unnamed, with the
    totals bound there now (`AskedQuestion.whole_sides`).

    On an origin replay or edit (`compare`), compare totals only when `spec` uses the
    recorded dataset (`AskedQuestion.dataset`). A whole side with different or absent
    recorded totals joins `named_sides`. A replay or a date or other-side edit keeps
    the totals. A dataset switch, including one caused by a measure edit, records the
    new dataset and its totals for the next edit without comparing them."""
    dataset = identity_dataset(spec.definition.identity)
    named = set(recorded.named_sides)
    if compare and dataset == recorded.dataset:
        held = {side.axis: tuple(side.entities) for side in recorded.whole_sides}
        named |= {axis for axis, entities in whole_sides_of(spec) if held.get(axis) != entities}
    named_sides = [axis for axis in _FLOW_AXES if axis in named]
    return recorded.model_copy(
        update={
            "named_sides": named_sides,
            "whole_sides": _unnamed_whole_sides(spec, frozenset(named_sides)),
            "dataset": dataset,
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
    does. Else the dataset the first answer cited."""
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
    """`region`, a definite part the dataset_resubmit door rebuilt, including what its
    question gave its departures (`asked.question`), read against its answer
    (`rebuilt_question`, `compare` on a part that is its origin): the question's words
    for its groups, the reading each of their labels names and its door's form
    (`RegionResult.entity_words`, `entity_readings`, `members_in_words`),
    the sides it named (`RegionResult.named_sides`), the place it named without a direction
    (`restated_direction`), and the whole populations it named that the answer's dataset
    publishes no total of (`whole_totals.whole_total_unpublished_facts`), and those containing a
    provider its dataset leaves out of ODA (`whole_totals.official_donors_facts`). A part with no
    record, a bare identity post's or an entry issued before the record existed, is
    returned as it is, and states its departures without the question's words. Its Spec
    names again each recorded set whose every member a role still binds
    (`_with_named_sets`)."""
    if region.status != "definite" or asked is None or asked.question is None:
        return region
    spec = _with_named_sets(region.specs[0], asked.question.named_sets)
    question = rebuilt_question(spec, asked.question, compare=compare)
    populations = {
        population.words: tuple(population.parties) for population in question.whole_named
    }
    unpublished = [
        *whole_total_unpublished_facts(spec, populations),
        *(
            fact
            for fact in official_donors_facts(
                spec,
                withheld=region.withheld_donors.get(region.specs[0].spec_id, ()),
                whole_named=populations,
            )
            if fact.asked is not None and not fact.named
        ),
    ]
    return dataclasses.replace(
        region,
        specs=(spec, *region.specs[1:]),
        entity_words=dict(question.entity_words),
        entity_readings=dict(question.entity_readings or {}),
        members_in_words=question.members_in_words,
        named_sides=frozenset(question.named_sides),
        inferred_facts=(*region.inferred_facts, *restated_direction(spec, question.undirected)),
        unpublished_whole_facts=(
            {
                **region.unpublished_whole_facts,
                spec.spec_id: (
                    *region.unpublished_whole_facts.get(spec.spec_id, ()),
                    *unpublished,
                ),
            }
            if unpublished
            else region.unpublished_whole_facts
        ),
    )


def refuse_inconsistent_populations(question: AskedQuestion, *, pointer: str) -> None:
    """Refuse a posted record whose whole populations (`AskedQuestion.whole_named`) the code
    index cannot place on one flow side: a party it has no row for, one published on no
    axis or on both (`PartyRow.sole_axis`), or parties on different sides.
    `restored_question` reads each population's side off its parties, so such a record
    would fail there. `pointer` is the record's JSON pointer in the request.

    Raises:
        EngineInputError: request_invalid, 422, at the population's `parties`.
    """
    parties = get_index().parties
    for index, population in enumerate(question.whole_named):
        rows = [parties.get(dcid) for dcid in population.parties]
        try:
            axes = {row.sole_axis() for row in rows if row is not None}
        except ValueError:
            axes = set()
        if None in rows or len(axes) != 1:
            raise EngineInputError(
                "a whole population names parties the code index does not place on one flow side",
                code="request_invalid",
                status=422,
                pointer=f"{pointer}/whole_named/{index}/parties",
            )


def refuse_unworded_readings(question: AskedQuestion, *, pointer: str) -> None:
    """Refuse a posted record stating a reading (`AskedQuestion.entity_readings`) under a
    label its `entity_words` lacks, since a reading states what a recorded label names.
    `pointer` is the record's JSON pointer in the request.

    Raises:
        EngineInputError: request_invalid, 422, at the first such reading.
    """
    for label in question.entity_readings or {}:
        if label not in question.entity_words:
            raise EngineInputError(
                "a reading is stated under a label the record holds no words for",
                code="request_invalid",
                status=422,
                pointer=f"{pointer}/entity_readings/{pointer_segment(label)}",
            )


def _with_named_sets(spec: Spec, recorded: Sequence[AskedSet]) -> Spec:
    """`spec` naming each set of `recorded` whose every member the recorded role of its
    identity binds, and none at its node, as the first answer's Spec named it
    (`spec_build.role_named_sets`, `ResolvedSpec.named_sets`), with the members,
    and the residuals bound beside them, the question also named individually. Reattaching
    the set records its named members even if the rebuilt Spec serves some of them without
    values. A Spec that names
    sets already, or one whose identity binds no recorded set whole, is returned as it is."""
    if spec.resolved.named_sets or not recorded:
        return spec
    entities = spec.definition.identity.entities
    sets: list[tuple[str, EntityGroup, frozenset[str]]] = []
    alone: set[tuple[str, str]] = set()
    for item in recorded:
        bound = set(entities.get(item.role, ()))
        members = frozenset(item.members)
        if members <= bound and (item.group.ref is None or item.group.ref not in bound):
            sets.append((item.role, item.group, members))
            held = members | region_residuals(item.group, members, get_index())
            alone |= {(item.role, dcid) for dcid in item.named_alone if dcid in held}
    if not sets:
        return spec
    return spec.model_copy(
        update={"resolved": spec.resolved.stating_named_sets(tuple(sets), frozenset(alone))}
    )


# The flow sides, in the order a record lists them.
_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def _unnamed_whole_sides(spec: Spec, named: frozenset[RoleAxis]) -> list[AskedSide]:
    """Each side `spec` reads whole that is not in `named`, with its totals, as a record
    contains it (`AskedQuestion.whole_sides`). A side binding more than `MAX_SIDE_ENTITIES`
    totals is left out and logged (`_note_left_out`)."""
    unnamed = [(axis, entities) for axis, entities in whole_sides_of(spec) if axis not in named]
    sides = [
        AskedSide(axis=axis, entities=list(entities))
        for axis, entities in unnamed
        if len(entities) <= MAX_SIDE_ENTITIES
    ]
    _note_left_out("whole_sides", len(unnamed) - len(sides))
    return sides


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
    states none or its words or places fall outside the record's bounds. Places, declaring
    datasets or a label over their bounds are left out and logged (`_note_left_out`)."""
    if direction is None:
        return None
    fact = direction.fact
    words = fact.asked or ""
    if not words or not direction.places or fact.over is None or fact.read_by is None:
        return None
    if len(words) > MAX_ASKED_NAME_CHARS:
        _note_left_out("undirected", 1)
        return None
    label = fact.listed_by
    fits = label is not None and len(label) <= MAX_ASKED_NAME_CHARS
    _note_left_out("undirected.places", len(direction.places) - MAX_UNDIRECTED_PLACES)
    _note_left_out("undirected.listed_by", len(direction.listed_by) - MAX_DECLARING_DATASETS)
    _note_left_out("undirected.listed_label", int(bool(label) and not fits))
    return AskedDirection(
        words=words,
        places=list(direction.places[:MAX_UNDIRECTED_PLACES]),
        axis=fact.over,
        read_by=fact.read_by,
        listed_by=list(direction.listed_by[:MAX_DECLARING_DATASETS]),
        listed_label=label if fits else None,
    )


_LEFT_OUT: ContextVar[set[tuple[str, str]] | None] = ContextVar(
    "search_asked_left_out", default=None
)
"""The records and fields that have left an entry out over a bound in the bound request
(`noting_left_out_once`). The request's threads share the set, so `_left_out_lock` guards
it."""

_left_out_lock = threading.Lock()


@contextmanager
def noting_left_out_once() -> Generator[None]:
    """Bind a record of the fields that have left an entry out over a bound (`note_left_out`),
    or keep the one bound, so each such field is logged at WARNING once per request however
    many parts and source rows build a record. Search binds one for each request
    (`core.resolve_events`). Outside a binding every left-out entry is logged."""
    if _LEFT_OUT.get() is not None:
        yield
        return
    token = _LEFT_OUT.set(set())
    try:
        yield
    finally:
        _LEFT_OUT.reset(token)


def _note_left_out(field: str, count: int) -> None:
    """Log that the question record left `count` entries of `field` out over its bound
    (`note_left_out`). A side left out of `whole_sides` reads as named on the next edit of
    the part, so the log is where a lost "nothing was named" departure is traced."""
    note_left_out("asked question record", field, count)


def note_left_out(record: str, field: str, count: int) -> None:
    """Log at WARNING that `record` left `count` entries of `field` out over its bound,
    unless `count` is none or the bound request has logged `field` of `record` already
    (`noting_left_out_once`)."""
    if count <= 0:
        return
    logged = _LEFT_OUT.get()
    if logged is not None:
        with _left_out_lock:
            if (record, field) in logged:
                return
            logged.add((record, field))
    logger.warning(
        "%s left %d %s entries out over their bound",
        record,
        count,
        field,
        extra={"record": record, "field": field, "left_out": count},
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
    measure_id, at most `MAX_ASKED_WARNINGS`: each of `warnings`, the part's, unscoped
    or under `spec`'s spec_id, with a reading code (`retrieval_score_weak`,
    `slot_defaulted`, or `query_qualifier_dropped` for a phrase the part leaves
    unapplied), then each of `stated`, the response's warnings whose phrase this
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
        if warning.code in READING_WARNING_CODES and warning.spec_id in (None, spec.spec_id)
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
    measure. A measure edit or a switch to another dataset's shape moves it.

    It also states the notes the datasets `spec` serves declare on the question's words
    (`AskedQuestion.noted_words`, `noted_warnings`), whatever measure it reads: a switch
    to another publisher states that publisher's note, and a switch to a dataset noting
    none of the words states none. The notes are stated under `noted_under`, a reading's
    spec_id in a rebuilt candidates set, else unscoped. An `asked` recorded before the
    question record existed, which has each note as a `slot_defaulted` warning, states it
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
    Finance notes "aid", since its numbers count other official flows as well as ODA; a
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
    """The response's warnings `spec`, a rebuilt part's answer, includes again from `asked`
    while it reads the measure they were raised on: each phrase of the question no part
    applied, which the response states once (`PartAsked.warnings` on "response")."""
    measure = measure_id(spec.definition.identity)
    return [
        Warning(code=item.code, severity=item.severity, message=item.message)
        for item in asked.warnings
        if item.on == "response" and item.measure == measure
    ]


def carried_asked(echo: PartAsked, posted: BaseIdentity) -> PartAsked:
    """What a dataset_resubmit part that is its origin keeps of `echo`, the `asked` its
    entry includes (`RegionResult.carried_asked`): the excluded datasets and each measure
    value's kind, which `part_asked` reads where the identity still has the value, and the
    window `posted`, the identity the entry posts, asks for: latest for a latest window, as
    a latest question's entry posts it (`Part.entry`), named for a range, all for none."""
    kind = posted.requested_window.kind
    return echo.model_copy(update={"window": "named" if kind == "range" else kind})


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
