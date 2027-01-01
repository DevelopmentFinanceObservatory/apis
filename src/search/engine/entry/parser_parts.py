"""Read a parser service reply's parts as the raw-text door's extraction reads the query: unplaced
party classes, sets posted as entities and corrected place names.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from itertools import pairwise

from dfo_apis.search.models.request import ParsedEntity, ParsedPart, SourceMention
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedItem, SourceRequest
from dfo_apis.search.reading.matches.source_scan import SourcesAlone, sources_alone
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
    Group,
    NotFound,
    Resolution,
    Resolved,
)
from dfo_data_tools.platform.vocabulary.roles import (
    COUNTRY_NOUN,
    RoleAxis,
    role_axis_for_text,
)
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis, whole_set
from search.engine.entry.correction_tally import note_corrected
from search.engine.entry.entity_guard import written_places
from search.engine.entry.parsed_fields import qualifier_phrases
from search.engine.entry.question_words import QuestionWords, question_words
from search.engine.entry.sector_words import sectors_named, with_sector_for_place
from search.engine.fanout import _resolve_entities_bounded
from search.engine.region.whole_totals import named_whole

logger = logging.getLogger(__name__)

_WORLD_WORD = "world"


async def read_parser_parts(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """Move each unplaced party class into its part's measure and read a region's or group's parties
    as its countries. A lost resolver read leaves the parts as they are and is noted, so no cache
    stores the answer.
    """
    directed = [entity for part in parts for entity in _directed(part)]
    names = list(
        dict.fromkeys(
            [
                *(entity.identity for entity in directed),
                *(name for entity in directed if (name := _as_countries(entity)) is not None),
            ]
        )
    )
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


def with_open_sides(part: ParsedPart) -> tuple[ParsedPart, bool]:
    """`part` without the entities that name a set in place of a place, and whether one named every
    place in the query's words.

    Beside a named place a set is dropped only where dropping it cannot answer for that place alone:
    "GDP of Kenya and all countries" keeps it, and the part refuses.
    """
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
    return role_axis_for_text(entity.role_text) or (
        role_axis_for_text(entity.text) if entity.text in MEMBER_AXES else None
    )


def _asks_open_axis(entity: ParsedEntity, part: ParsedPart) -> bool:
    if entity.dcid is not None or entity.excluded or entity.text not in MEMBER_AXES:
        return False
    axis = role_axis_for_text(entity.text)
    if axis is None:
        return False
    if entity.role_text is None:
        return axis in map(role_axis_for_text, part.open_roles or ())
    return entity.members is True and role_axis_for_text(entity.role_text) == axis


def _asks_every_place(entity: ParsedEntity, part: ParsedPart) -> bool:
    """The World of a part asking for one figure ("world population") is the place itself. A set
    named by a role word ("all donors") has that role alone, so it stays an entity.
    """
    if entity.dcid is not None or entity.excluded:
        return False
    named = whole_set(entity.text)
    if named is not None:
        return named.role is None and not named.narrowed
    if entity.text.casefold() != _WORLD_WORD:
        return False
    return bool(entity.members) or (entity.role_text is None and bool(part.open_roles))


def axis_entity_words(part: ParsedPart, *, query: str) -> dict[str, str]:
    """An axis no noun of the query names, or several do, has none."""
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
    """Excluded entities are out, since as measure words they would ask for the exclusion. So are
    axis words, which the parser wrote, not the query.
    """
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
    texts = {entity.identity: entity.text for entity in part.entities or ()}
    for entity in part.entities or ():
        resolution = resolutions.get(entity.identity)
        if id(entity) not in directed or resolution is None:
            kept.append(entity)
        elif (
            isinstance(resolution, NotFound)
            and (name := _as_countries(entity)) is not None
            and _names_a_set(resolutions.get(name))
        ):
            note_corrected("party_as_countries")
            text = texts.setdefault(name, entity.text)
            kept.append(
                entity.model_copy(update={"text": text, "name": None if text == name else name})
            )
        elif _unplaced(entity, resolution):
            note_corrected("party_in_measure")
            measure = _with_words(measure, entity.text, query=query)
        else:
            kept.append(entity)
    if measure == part.variable_text and kept == list(part.entities or ()):
        return part
    return part.model_copy(update={"variable_text": measure, "entities": kept or None})


def _as_countries(entity: ParsedEntity) -> str | None:
    """`entity`'s words with "countries" for the noun of its side. Every other word stays, so the
    resolver finds members only where the words name that set unnarrowed. None where the words
    name every party or one by number, or their nouns are missing, apart or of another side.
    """
    whole = whole_set(entity.identity)
    if (whole is not None and not whole.narrowed) or _numbers_a_party(entity.identity):
        return None
    axis = role_axis_for_text(entity.role_text)
    tokens = word_tokens(entity.identity)
    nouns = {
        i: noun
        for i, token in enumerate(tokens)
        if (noun := class_noun_axis(token.text)) is not None
    }
    if (
        axis not in nouns.values()
        or not set(nouns.values()) <= {axis, "place"}
        or max(nouns) - min(nouns) >= len(nouns)
    ):
        return None
    first, last = tokens[min(nouns)], tokens[max(nouns)]
    if nouns[max(nouns)] == "place":
        countries = last.text
    elif role_axis_for_text(last.text) is not None:
        countries = COUNTRY_NOUN.singular
    else:
        countries = COUNTRY_NOUN.plural
    return entity.identity[: first.start] + countries + entity.identity[last.end :]


def _numbers_a_party(text: str) -> bool:
    return any(
        number.isdigit() and (word in {"code", "codes"} or class_noun_axis(word) is not None)
        for word, number in pairwise(folded_words(text))
    )


def _names_a_set(resolution: Resolution | None) -> bool:
    return isinstance(resolution, Group) or (
        isinstance(resolution, Resolved) and resolution.reading == "members"
    )


def _unplaced(entity: ParsedEntity, resolution: Resolution) -> bool:
    return (
        isinstance(resolution, NotFound)
        and not _numbers_a_party(entity.identity)
        and not resolution.near_matches
        and not resolution.removed
        and named_whole(entity.identity, None) is None
        and not written_places(entity.identity)
    )


def _with_words(measure: str, words: str, *, query: str) -> str:
    tokens = word_tokens(query)
    folded = [token.text.casefold() for token in tokens]
    measure_run, words_run = folded_words(measure), folded_words(words)
    for start in run_starts(folded, measure_run):
        end = start + len(measure_run)
        for at in run_starts(folded, words_run):
            if at >= end and all(word in FUNCTION_WORDS for word in folded[end:at]):
                return query[tokens[start].start : tokens[at + len(words_run) - 1].end]
    return f"{measure} {words}"


def with_sides_asked(
    words: QuestionWords, parts: Sequence[ParsedPart], *, posted: Sequence[ParsedPart]
) -> list[ParsedPart]:
    """`parts` with the sides the question asks for member by member, which the reader left out.
    `posted` measures place each part in the question.
    """
    query, lone = words.query, len(parts) == 1
    role = giver_word(query) if lone else _shared_giving_role(query)
    if role is not None:
        parts = [_with_side_word(part, axis="origin", word=role) for part in parts]
    places = measure_places(query, [part.variable_text for part in posted])
    return [
        _with_receiving_side(
            _with_giving_side(part, query=query, place=place, lone_role=role if lone else None),
            query=query,
            place=place,
            lone=lone,
        )
        for part, place in zip(parts, places, strict=True)
    ]


def _shared_giving_role(query: str) -> GivingRole | None:
    """None where the query has another noun for that side, which may be the part's."""
    nouns = {
        token.text.casefold().removesuffix("s")
        for token in word_tokens(query)
        if class_noun_axis(token.text) == "origin"
    }
    return giver_word(query) if len(nouns) <= 1 else None


def _with_giving_side(
    part: ParsedPart, *, query: str, place: MeasurePlace | None, lone_role: GivingRole | None
) -> ParsedPart:
    """A giving side asked by donor that the parser did not post, since the answer would else be one
    total. A part of several uses "origin", which never refuses, as the words may ask for
    another.
    """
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
    """ "By country" names no side, so it opens none."""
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
    if part.open_roles is None:
        return part
    stated = [word if role_axis_for_text(posted) == axis else posted for posted in part.open_roles]
    return part.model_copy(update={"open_roles": stated})


async def with_sectors_read_as_places(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """Read as a sector each entity whose whole text is a sector's name and is no place or party:
    "Industry", a town, of "Aid to Ghana for Industry". A lost resolver call leaves the parts,
    whose resolution meets the same fault.
    """
    named = {
        entity.text: sectors
        for part in parts
        for entity in part.entities or ()
        if entity.dcid is None and not entity.excluded and (sectors := sectors_named(entity.text))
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
        text: sectors
        for text, sectors in named.items()
        if not _names_a_party(found[text], get_index())
    }
    places = {text: own for text, own in unlisted.items() if isinstance(found[text], NotFound)}
    return with_sector_for_place(question_words(query), parts, places, unlisted=unlisted)


def _names_a_party(answer: Resolution, index: CodeIndex) -> bool:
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
    """The names the parser wrote in place of the query's words: "Germany" for "Germny". Translated
    names, and names two stretches could stand for, correct nothing. A lost read corrects nothing
    and is noted, so no cache stores the answer.
    """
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
    """Not marked as publisher, so the scan's contested-organisation and party rules decide whether
    the words name a source: "OECD" does and "Kenya" does not.
    """
    return [
        SourceRequest(
            phrase=text,
            items=[ExcludedItem(span=text, text=text, kind="source", publisher=False)],
        )
        for text in dict.fromkeys(texts)
    ]


def parsed_sources_alone(parts: Sequence[ParsedPart], *, query: str) -> SourcesAlone | None:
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
    """ "ONE conversion tables" names two provenances, which the words alone would refuse as
    `source_ambiguous`, so post one mention per reference.
    """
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
                note_corrected("one_source_each")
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
