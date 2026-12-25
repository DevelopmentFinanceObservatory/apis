"""Read a parser service reply's parts as the raw-text door's extraction reads the query.

The parser posts every place, group and party it finds as an entity, with the side of the
flow it stands on. A party class with no place behind it reads differently on the raw-text
door, where the extraction keeps its words in the measure, and `read_parser_parts` gives the
parsed door the same reading from the request's one batch of entity resolutions (`fanout`
`_resolve_entities_bounded`, which the legs read again from the resolver's cache):
"multilateral creditors" in "Ghana debt service to multilateral creditors" resolves to
nothing, so it is a word of the measure ("debt service to multilateral creditors"), whose
bind reads the creditor class, and no entity of the part (`_unplaced`). A group a plural
member noun names ("DAC donors", "EU members") lists its members as posted.

The parser states a question about every country in a part's `members` alone ("GDP of every
country"), or also posts the set's words, or the World, as an entity ("GDP of all countries").
Such an entity names no place to resolve, so it leaves the part and its side stays open
(`_with_open_sides`), and both readings answer alike. So does an axis word of the contract
posted as an entity ("destination") for a side the part opens. One that stays refuses the
part, in the query's word for it (`axis_entity_words`).

The parser fixes a place's spelling and posts no words of the query for it, so
`parser_name_corrections` finds the words a corrected name stands for, which the answer
states as the raw-text door states its extraction's corrections (`NameCorrection`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart, SourceMention
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedItem, SourceRequest
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.matches.source_scan import SourcesAlone, sources_alone
from dfo_apis.search.reading.matches.source_spans import read_sources, unclaimed_stretches
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_sets import (
    GivingRole,
    MeasurePlace,
    giver_word,
    listed_receiver,
    lists_givers,
    measure_places,
)
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients.parser_contract import MEMBER_AXES
from dfo_apis.search.runtime.degraded_reads import LOST_READ_ERRORS, note_lost_read
from dfo_apis.search.scope.sources import match_source_words, source_dictionary
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    DEFAULT_KINDS,
    Ambiguous,
    NotFound,
    Resolution,
    Resolved,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis, whole_set
from search.engine.entry.parsed_fields import qualifier_phrases
from search.engine.entry.sector_words import (
    compared_sectors,
    sectors_named,
    with_sector_for_place,
    with_sector_words,
)
from search.engine.fanout import _resolve_entities_bounded
from search.engine.region.whole_totals import named_whole

logger = logging.getLogger(__name__)

# The World as the parser contract names it (`parser_contract.TargetEntity.text`).
_WORLD_WORD = "world"


async def read_parser_parts(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """`parts`, which `read_parser_query` read against `query`, each with its unplaced party
    classes moved into its measure (`_unplaced`). Only entities on a flow side (`role_text`)
    without a pin are read, in one resolver call bounded by `deadline`; a part with none is
    returned as it is. When the call is lost to a read failure or its deadline
    (`degraded_reads.LOST_READ_ERRORS`) every part is, and the lost read is noted
    (`note_lost_read`), so no cache stores the answer; any other error raises."""
    names = list(dict.fromkeys(entity.identity for part in parts for entity in _directed(part)))
    if not names:
        return list(parts)
    try:
        resolutions = await _resolve_entities_bounded(names, resolver=resolver, deadline=deadline)
    except LOST_READ_ERRORS as exc:
        logger.warning(
            "parser parts: entity resolution failed; parts read as posted", exc_info=True
        )
        note_lost_read("parser_parts", exc, cut=True)
        return list(parts)
    return [_read_part(part, query=query, resolutions=resolutions) for part in parts]


def _with_open_sides(part: ParsedPart) -> tuple[ParsedPart, bool]:
    """`part` without the entities that name a set in place of a place: every place
    (`_asks_every_place`) or an axis the part opens (`_asks_open_axis`). Each one on a flow side that
    asks for its members opens that side as `open_roles` does; the rest leave the scope to the
    sides the part already opens, or to every place. With it, whether one of them named every
    place in the query's words ("World", "all countries"), which the part then no longer says. The
    contract's own word "place" is no word of the query.

    Beside a named place a set leaves only where it has a side, its own or the one its word
    names, that no named place is on, and every named place has a side. Otherwise dropping it would
    answer for the named place alone ("GDP of Kenya and all countries", "exports of Kenya and
    every recipient" with no side for Kenya), so it stays and the part refuses."""
    entities = part.entities or []
    sets = [
        entity
        for entity in entities
        if _asks_every_place(entity, part) or _asks_open_axis(entity, part)
    ]
    set_ids = {id(entity) for entity in sets}
    named = {
        role_axis_for_text(entity.role_text)
        for entity in entities
        if id(entity) not in set_ids and not entity.excluded
    }
    dropped = [
        entity
        for entity in sets
        if not named
        or (None not in named and (axis := _set_axis(entity)) is not None and axis not in named)
    ]
    if not dropped:
        return part, False
    open_roles = list(part.open_roles or ())
    for entity in dropped:
        axis = role_axis_for_text(entity.role_text)
        if axis is not None and entity.members and axis not in map(role_axis_for_text, open_roles):
            open_roles.append(axis)
    dropped_ids = {id(entity) for entity in dropped}
    kept = [entity for entity in entities if id(entity) not in dropped_ids]
    named_every_place = any(
        entity.text not in MEMBER_AXES and _asks_every_place(entity, part) for entity in dropped
    )
    opened = part.model_copy(update={"entities": kept or None, "open_roles": open_roles or None})
    return opened, named_every_place


def _set_axis(entity: ParsedEntity) -> RoleAxis | None:
    """The side of a set of places: its own, or the side an axis word names. None for a set
    with neither ("all countries")."""
    return role_axis_for_text(entity.role_text) or (
        role_axis_for_text(entity.text) if entity.text in MEMBER_AXES else None
    )


def _asks_open_axis(entity: ParsedEntity, part: ParsedPart) -> bool:
    """Whether `entity` is the contract's word for a side (`parser_contract.MEMBER_AXES`) that
    the part asks for member by member, as the parser writes "destination" for the recipients
    of "exports of every recipient". A word on the other side, or for a side the part does not
    open, is not. "place" names a class of places
    (`whole_sets.whole_set`), which `_asks_every_place` reads."""
    if entity.dcid is not None or entity.excluded or entity.text not in MEMBER_AXES:
        return False
    axis = role_axis_for_text(entity.text)
    if axis is None:
        return False
    if entity.role_text is None:
        return axis in map(role_axis_for_text, part.open_roles or ())
    return entity.members is True and role_axis_for_text(entity.role_text) == axis


def _asks_every_place(entity: ParsedEntity, part: ParsedPart) -> bool:
    """Whether `entity` names no place but every one: a whole set no other word narrows ("all
    countries", `whole_sets.whole_set`), or the World where the part asks for members, its own
    or, for a World on no side, those of a side the part opens. The World of a part that
    asks for one figure ("world population") is the place itself. A set named by a role word
    ("all donors", "all donor countries") holds the parties of that role alone, so it stays
    an entity, which the engine reads as a population of its side or refuses."""
    if entity.dcid is not None or entity.excluded:
        return False
    named = whole_set(entity.text)
    if named is not None:
        return named.role is None and not named.narrowed
    if entity.text.casefold() != _WORLD_WORD:
        return False
    return bool(entity.members) or (entity.role_text is None and bool(part.open_roles))


def axis_entity_words(part: ParsedPart, *, query: str) -> dict[str, str]:
    """The word of `query` for each unpinned entity of `part` whose text is an axis word of the
    contract (`parser_contract.MEMBER_AXES`), by the entity's identity: "recipient" for
    "destination" in "aid to Kenya and every recipient". An axis no noun of the query names,
    or several do, has none."""
    words: dict[str, str] = {}
    for entity in part.entities or ():
        if entity.dcid is not None or entity.text not in MEMBER_AXES:
            continue
        nouns = {
            token.text.casefold()
            for token in word_tokens(query)
            if class_noun_axis(token.text) == entity.text
        }
        if len(nouns) == 1:
            words[entity.identity] = nouns.pop()
    return words


def _directed(part: ParsedPart) -> list[ParsedEntity]:
    """The part's entities on a flow side with no pin. An entity the part leaves out
    (`ParsedEntity.excluded`) is none of them: its words are an exclusion's stretch
    (`parsed_fields.parsed_exclusions`), which as a measure word would ask for it. An axis
    word (`parser_contract.MEMBER_AXES`) is none either: the parser wrote it, not the query,
    so it is no word of the measure and refuses the part."""
    return [
        entity
        for entity in part.entities or ()
        if entity.dcid is None
        and not entity.excluded
        and entity.text not in MEMBER_AXES
        and role_axis_for_text(entity.role_text) is not None
    ]


def _read_part(
    part: ParsedPart, *, query: str, resolutions: Mapping[str, Resolution]
) -> ParsedPart:
    directed = {id(entity) for entity in _directed(part)}
    kept: list[ParsedEntity] = []
    measure = part.variable_text
    for entity in part.entities or ():
        resolution = resolutions.get(entity.identity)
        if id(entity) not in directed or resolution is None:
            kept.append(entity)
        elif _unplaced(entity, resolution):
            measure = _with_words(measure, entity.text, query=query)
        else:
            kept.append(entity)
    if measure == part.variable_text and kept == list(part.entities or ()):
        return part
    return part.model_copy(update={"variable_text": measure, "entities": kept or None})


def _unplaced(entity: ParsedEntity, resolution: Resolution) -> bool:
    """Whether `entity` names a class of parties and no place: the resolver finds nothing
    for its words, lacks the near match a misspelt place would have, and the words name no
    whole population of a side (`whole_totals.named_whole`, "official donors"). A number after a
    class or "code" ("recipient code 236") names one party, so the words stay a place."""
    words = folded_words(entity.identity)
    if any(
        number.isdigit() and (word in {"code", "codes"} or class_noun_axis(word) is not None)
        for word, number in pairwise(words)
    ):
        return False
    return (
        isinstance(resolution, NotFound)
        and not resolution.near_matches
        and not resolution.removed
        and named_whole(entity.identity, None) is None
    )


def _with_words(measure: str, words: str, *, query: str) -> str:
    """`measure` with `words` joined after it as the query writes them: the stretch of
    `query` from the measure to the words where only function words ("to", "from the")
    stand between them, else the two joined by a space."""
    tokens = word_tokens(query)
    folded = [token.text.casefold() for token in tokens]
    measure_run, words_run = folded_words(measure), folded_words(words)
    for start in run_starts(folded, measure_run):
        end = start + len(measure_run)
        for at in run_starts(folded, words_run):
            if at >= end and all(word in FUNCTION_WORDS for word in folded[end:at]):
                return query[tokens[start].start : tokens[at + len(words_run) - 1].end]
    return f"{measure} {words}"


@dataclass(frozen=True, slots=True)
class ParserQueryReading:
    """What a query's words say about the parts the parser service read from it, as the
    raw-text door reads them about its extraction. `parts` are the parts, each one the query
    compares with another marked `separate` (`source_spans.read_sources`), so "health ODA
    versus education ODA" answers as two compared parts. Each part's sets of places are read as
    open sides (`_with_open_sides`), and a side the query asks for by giver is open where the
    parser left it out (`_with_giving_side`). A part with an open giving side states it by
    the query's word for it (`_with_side_word`), and one asked for recipient by recipient states
    that side as "recipient" (`_with_receiving_side`). `unclaimed` are the stretches of
    the query with a word no part's field claims, less the comparison connectives that
    marked a part (`source_spans.unclaimed_stretches`). `every_place` are the positions in
    `parts` of those that named every place as an entity, which reading the open sides left out.
    `unapplied` are the words each part that lost a purpose code says it did not apply
    (`sector_words.with_sector_words`), and `unread_sectors` the sectors' names each part
    leaves unread on a measure that does not ask for aid."""

    parts: list[ParsedPart]
    unclaimed: tuple[str, ...]
    every_place: frozenset[int]
    unapplied: tuple[tuple[str, ...], ...]
    unread_sectors: tuple[tuple[str, ...], ...]


def read_parser_query(parts: Sequence[ParsedPart], *, query: str) -> ParserQueryReading:
    """`parts`, which the parser service read from `query`, read against its words
    (`ParserQueryReading`). A part posted `separate` stays so. A sector the reader left out
    or wrote as a number is first put in words, in the measure or as a qualifier
    (`sector_words.with_sector_words`). The parts are placed in the query by the measures
    posted, and compared by those and by their sectors (`sector_words.compared_sectors`)."""
    measures, posted = [part.variable_text for part in parts], claimed_words(parts)
    index = get_index()
    reading = read_sources(query, measures)
    sectors = compared_sectors(parts, query=query, index=index)
    in_comparison = [not sectors.codes.isdisjoint(part.purpose_codes) for part in parts]
    parts, unapplied, unread_sectors = with_sector_words(
        parts,
        query=query,
        claimed=[claimed_words([part], entities=False) for part in parts],
        index=index,
    )
    role = giver_word(query) if len(parts) == 1 else _shared_giving_role(query)
    read = [
        part.model_copy(
            update={
                "separate": True,
                "qualifiers": [
                    text
                    for text in part.qualifiers
                    if text.casefold() not in COMPARISON_CONNECTIVES
                ],
            }
        )
        if marked or compared
        else part
        for part, marked, compared in zip(parts, reading.separate, in_comparison, strict=True)
    ]
    unclaimed = unclaimed_stretches(
        query,
        claimed=[*posted, *claimed_words(parts)],
        read_connectives=reading.read_connectives | sectors.connectives,
    )
    opened = [_with_open_sides(part) for part in read]
    read = [part for part, _ in opened]
    every_place = frozenset(i for i, (_, named) in enumerate(opened) if named)
    if role is not None:
        read = [_with_side_word(part, axis="origin", word=role) for part in read]
    word = role if len(read) == 1 else None
    places = measure_places(query, measures)
    read = [
        _with_giving_side(part, query=query, place=place, lone_role=word)
        for part, place in zip(read, places, strict=True)
    ]
    read = [
        _with_receiving_side(part, query=query, place=place, lone=len(read) == 1)
        for part, place in zip(read, places, strict=True)
    ]
    return ParserQueryReading(
        parts=read,
        unclaimed=unclaimed,
        every_place=every_place,
        unapplied=tuple(map(tuple, unapplied)),
        unread_sectors=tuple(map(tuple, unread_sectors)),
    )


def _shared_giving_role(query: str) -> GivingRole | None:
    """The role word every part of `query` that opens its giving side asks for it by: "donor" in
    "GDP and aid of every donor". None where the query has another noun for that side
    ("refugees by country of origin and GDP by donor"), which may be the part's own."""
    nouns = {
        token.text.casefold().removesuffix("s")
        for token in word_tokens(query)
        if class_noun_axis(token.text) == "origin"
    }
    return giver_word(query) if len(nouns) <= 1 else None


def _with_giving_side(
    part: ParsedPart, *, query: str, place: MeasurePlace | None, lone_role: GivingRole | None
) -> ParsedPart:
    """`part` with its giving side open where the query asks for it giver by giver
    (`role_sets.lists_givers`) and the parser posted neither the side nor a giver, as for "aid by
    donor". Its answer would else be one total. A lone part opens it by `lone_role`, its query's
    word for givers. A part of several opens it only for the words beside its own measure, at `place`, by
    "origin", which never refuses (`role_sets.REFUSING_ROLES`), since the words may ask for
    another part ("GDP and population by donor")."""
    sides = [
        *(part.open_roles or ()),
        *(entity.role_text for entity in part.entities or () if not entity.excluded),
    ]
    if "origin" in map(role_axis_for_text, sides) or not lists_givers(
        query, place=place, lone=lone_role is not None
    ):
        return part
    return part.model_copy(update={"open_roles": [*(part.open_roles or ()), lone_role or "origin"]})


def _with_receiving_side(
    part: ParsedPart, *, query: str, place: MeasurePlace | None, lone: bool
) -> ParsedPart:
    """`part` with the receiving side it opens stated as "recipient" where `query` asks for its
    answer receiver by receiver (`role_sets.listed_receiver`). "By recipient" opens the side where
    the parser posted neither it nor a receiver, as for "total aid by recipient". "By country"
    does not, since it names no side."""
    sides = [
        *(part.open_roles or ()),
        *(entity.role_text for entity in part.entities or () if not entity.excluded),
    ]
    if "destination" in map(role_axis_for_text, sides):
        listed = listed_receiver(query, place=place, lone=lone)
        return (
            part if listed is None else _with_side_word(part, axis="destination", word="recipient")
        )
    if listed_receiver(query, place=place, lone=lone, by_only=True) != "recipient":
        return part
    return part.model_copy(update={"open_roles": [*(part.open_roles or ()), "recipient"]})


def _with_side_word(part: ParsedPart, *, axis: RoleAxis, word: str) -> ParsedPart:
    """`part` with the side it opens on `axis` stated by `word`, which its query asks for it by
    (`role_sets.giver_word`): "donor" for "GDP by donor", which the parser posts as "origin".
    Both words open the same axis, so the part reads the same data, and its restatement keeps
    what the question asked for."""
    if part.open_roles is None:
        return part
    stated = [word if role_axis_for_text(posted) == axis else posted for posted in part.open_roles]
    return part.model_copy(update={"open_roles": stated})


def claimed_words(parts: Sequence[ParsedPart], *, entities: bool = True) -> list[str]:
    """The query words the parts' fields claim: each measure, entity (with `entities`), source
    mention, code, qualifier, breakdown, purpose code, operation phrase, time and unit text, and each year a date
    gives, as the raw-text door lists its extraction's."""
    return [
        text
        for part in parts
        for text in (
            part.variable_text,
            *(entity.text for entity in part.entities or () if entities),
            *(mention.text or "" for mention in part.sources),
            part.source_code or "",
            *part.qualifiers,
            *part.breakdowns,
            *part.purpose_codes,
            *(operation.phrase for operation in part.operations),
            part.time_text or "",
            part.unit_text or "",
            *(str(year) for date in part.dates or () for year in (date.start, date.end) if year),
        )
    ]


async def with_sectors_read_as_places(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, with each entity that is no place or organisation, and whose whole text is a
    sector's name, read as that sector (`sector_words.with_sector_for_place`): "Communications" of
    "Aid to Ghana for Communications". So is one that names only places that no dataset
    lists as a party (`_names_a_party`), in a part that asks for aid and has another
    recipient: "Industry", a town, of "Aid to Ghana for Industry". Only such texts are resolved
    here, in one call bounded by `deadline`. When that call is lost the parts stay as they are, and
    their resolution meets the same fault."""
    index = get_index()
    named = {
        entity.text: sectors
        for part in parts
        for entity in part.entities or ()
        if entity.dcid is None
        and not entity.excluded
        and (sectors := sectors_named(entity.text, index))
    }
    if not named:
        return list(parts)
    try:
        answers = await await_bounded(
            resolver.resolve(list(named), kinds=DEFAULT_KINDS), deadline=deadline
        )
    except LOST_READ_ERRORS as exc:
        logger.warning("parser parts: sectors read as places not resolved", exc_info=True)
        note_lost_read("sectors_read_as_places", exc, cut=True)
        return list(parts)
    found = dict(zip(named, answers, strict=True))
    unlisted = {
        text: sectors for text, sectors in named.items() if not _names_a_party(found[text], index)
    }
    places = {text: own for text, own in unlisted.items() if isinstance(found[text], NotFound)}
    return with_sector_for_place(parts, places, unlisted=unlisted, query=query, index=index)


def _names_a_party(answer: Resolution, index: CodeIndex) -> bool:
    """Whether `answer` may give or receive aid: anything but a place, such as a town, that is no
    country or region and that no dataset of `index` lists as a provider or recipient."""
    match answer:
        case NotFound():
            return False
        case Resolved(entity=entity):
            entities = (entity,)
        case Ambiguous(candidates=candidates):
            entities = candidates
        case _:
            return True
    return any(entity.kind != "place_other" or entity.dcid in index.parties for entity in entities)


async def parser_name_corrections(
    parts: Sequence[ParsedPart],
    *,
    query: str,
    unclaimed: Sequence[str],
    resolver: EntityResolver,
    deadline: float,
) -> tuple[NameCorrection, ...]:
    """The names the parser wrote in place of the query's words for them, in first-seen
    order. A name the query does not write as whole words (`word_runs.writes_words`)
    corrects the one stretch of words no
    part claims (`unclaimed`, `ParserQueryReading.unclaimed`) that resolves to nothing but
    offers the name's entity as a near match: "Germany" corrects "Germny". A translated or
    national name ("Deutschland", "Italian") that the resolver lists as the entity's
    name, and a name two stretches could stand for, correct nothing. Every text resolves in
    one resolver call bounded by `deadline`. When that call is lost to a read failure or its
    deadline (`degraded_reads.LOST_READ_ERRORS`) nothing is corrected, and the lost read is
    noted (`note_lost_read`), so no cache stores the answer; any other error raises."""
    names = list(
        dict.fromkeys(
            entity.identity
            for part in parts
            for entity in part.entities or ()
            if entity.dcid is None and not writes_words(query, entity.text)
        )
    )
    stretches = list(unclaimed)
    if not names or not stretches:
        return ()
    texts = list(dict.fromkeys([*names, *stretches]))
    try:
        answers = dict(
            zip(
                texts,
                await await_bounded(resolver.resolve(texts, near_matches=True), deadline=deadline),
                strict=True,
            )
        )
    except LOST_READ_ERRORS as exc:
        logger.warning("parser parts: name corrections not read", exc_info=True)
        note_lost_read("parser_name_corrections", exc, cut=True)
        return ()
    corrections: list[NameCorrection] = []
    for name in names:
        named = answers[name]
        if not isinstance(named, Resolved):
            continue
        asked = [
            stretch
            for stretch in stretches
            if isinstance(found := answers[stretch], NotFound)
            and named.entity.dcid in {near.dcid for near in found.near_matches}
        ]
        if len(asked) == 1:
            corrections.append(NameCorrection(asked=asked[0], ref=named.entity.dcid))
    return tuple(corrections)


def parser_source_requests(parts: Sequence[ParsedPart]) -> list[SourceRequest]:
    """A source request (`exclusion_admission.SourceRequest`) for each source a part posts
    as included with its words, the words naming the source as the publisher of the
    numbers: what the raw-text door's read gives the scan (`source_scan.find_source_hits`)."""
    return [
        SourceRequest(
            phrase=mention.text,
            items=[
                ExcludedItem(span=mention.text, text=mention.text, kind="source", publisher=True)
            ],
        )
        for part in parts
        for mention in part.sources
        if mention.polarity == "include" and mention.text is not None
    ]


def entity_source_requests(texts: Sequence[str]) -> list[SourceRequest]:
    """A source request for each entity text in `texts`, not marked as the publisher, so
    the scan's contested-organisation and party rules decide whether its words name a
    source (`source_scan.find_source_hits`): "OECD" in "Which OECD datasets do you hold?"
    names one, and "Kenya" names none."""
    return [
        SourceRequest(
            phrase=text,
            items=[ExcludedItem(span=text, text=text, kind="source", publisher=False)],
        )
        for text in dict.fromkeys(texts)
    ]


def parsed_sources_alone(parts: Sequence[ParsedPart], *, query: str) -> SourcesAlone | None:
    """The sources `query` names when it names them and nothing else, read against the parts
    the parser read from it (`source_scan.sources_alone`), as the raw-text door reads them
    against its extraction: the parts' posted sources are the read's requests
    (`parser_source_requests`), and their entities, measures and qualifiers what else the
    text may ask for. A part with a date or an operation asks for more. `None` for any other
    text."""
    return sources_alone(
        query,
        dictionary=source_dictionary(current_catalogue()),
        entity_spans=[entity.text for part in parts for entity in part.entities or ()],
        index=get_index(),
        measures=[part.variable_text for part in parts],
        requests=parser_source_requests(parts),
        dropped_qualifiers=[phrase for part in parts for phrase in qualifier_phrases(part)],
        dated_or_operated=any(part.dates or part.time_text or part.operations for part in parts),
    )


def with_sources_alone(parts: Sequence[ParsedPart], alone: SourcesAlone) -> list[ParsedPart]:
    """`parts`, whose query names sources alone (`parsed_sources_alone`), with each included
    mention whose words name several of `alone`'s references posted as one mention per
    reference, as the raw-text door's scan reads them: "ONE conversion tables" names both
    ONE Conversion Tables provenances, which a catalogue answer lists, where the words
    alone would refuse `source_ambiguous`. A part with no such mention is returned as
    posted."""
    dictionary = source_dictionary(current_catalogue())
    named = {reference.ref for reference in alone.references}
    read: list[ParsedPart] = []
    for part in parts:
        mentions: list[SourceMention] = []
        for mention in part.sources:
            matches = (
                match_source_words(dictionary, mention.text)
                if mention.polarity == "include" and mention.ref is None and mention.text
                else ()
            )
            if (
                isinstance(matches, tuple)
                and len(matches) > 1
                and all(match.ref in named for match in matches)
            ):
                mentions.extend(
                    SourceMention(text=mention.text, ref=match.ref, polarity="include")
                    for match in matches
                )
            else:
                mentions.append(mention)
        read.append(
            part if mentions == part.sources else part.model_copy(update={"sources": mentions})
        )
    return read
