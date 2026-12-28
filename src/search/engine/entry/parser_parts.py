"""Read a parser service reply's parts as the raw-text door's extraction reads the query.

The parser posts every place, group and party it finds as an entity, with the side of the
flow it stands on. A party class with no place behind it reads differently on the raw-text
door, where the extraction keeps its words in the measure, and `read_parser_parts` gives the
parsed door the same reading from the request's one batch of entity resolutions (`fanout`
`_resolve_entities_bounded`, which the legs read again from the resolver's cache):
"multilateral creditors" in "Ghana debt service to multilateral creditors" resolves to
nothing, so it is a word of the measure ("debt service to multilateral creditors"), whose
bind reads the creditor class, and no entity of the part (`_unplaced`). A group a plural
member noun names ("DAC donors", "EU members") lists its members as posted. A class with a
place in its words stays an entity, so the place is never a word of the measure, and the part
refuses it where the resolver does not know it. The parties of a region or group on their own
side ("Asian borrowers", "LDC debtors" on the receiving side) read as its countries
(`_as_countries`).

The parser fixes a place's spelling and posts no words of the query for it, so
`parser_name_corrections` finds the words a corrected name stands for, which the answer
states as the raw-text door states its extraction's corrections (`NameCorrection`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart, SourceMention
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedItem, SourceRequest
from dfo_apis.search.reading.matches.source_scan import SourcesAlone, sources_alone
from dfo_apis.search.reading.matches.source_spans import read_sources, unclaimed_stretches
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import party_nouns_axis
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.degraded_reads import LOST_READ_ERRORS, note_lost_read
from dfo_apis.search.scope.sources import match_source_words, source_dictionary
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    Group,
    NotFound,
    Resolution,
    Resolved,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.entity_guard import writes_place
from search.engine.entry.parsed_fields import qualifier_phrases
from search.engine.fanout import _resolve_entities_bounded
from search.engine.region.whole_totals import named_whole

logger = logging.getLogger(__name__)

# The nouns that name places as a class and no side of a flow.
_COUNTRY_NOUNS = frozenset(
    {"country", "countries", "nation", "nations", "economy", "economies", "place", "places"}
)


async def read_parser_parts(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """`parts`, which the parser service read from `query`, each with its unplaced party
    classes moved into its measure (`_unplaced`) and the parties of a region or group on their
    own side read as its countries (`_as_countries`). Only entities on a flow side (`role_text`)
    without a pin are read, in one resolver call bounded by `deadline`; a part with none is
    returned as posted. When the call is lost to a read failure or its deadline
    (`degraded_reads.LOST_READ_ERRORS`) every part is, and the lost read is noted
    (`note_lost_read`), so no cache stores the answer; any other error raises."""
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


def _directed(part: ParsedPart) -> list[ParsedEntity]:
    """The part's entities on a flow side with no pin. An entity the part leaves out
    (`ParsedEntity.excluded`) is none of them: its words are an exclusion's stretch
    (`parsed_fields.parsed_exclusions`), which as a measure word would ask for it."""
    return [
        entity
        for entity in part.entities or ()
        if entity.dcid is None
        and not entity.excluded
        and role_axis_for_text(entity.role_text) is not None
    ]


def _read_part(
    part: ParsedPart, *, query: str, resolutions: Mapping[str, Resolution]
) -> ParsedPart:
    directed = {id(entity) for entity in _directed(part)}
    kept: list[ParsedEntity] = []
    measure = part.variable_text
    # One identity has one text in a part, the first row's (`ParsedEntity.name`).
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
            text = texts.setdefault(name, entity.text)
            kept.append(
                entity.model_copy(update={"text": text, "name": None if text == name else name})
            )
        elif _unplaced(entity, resolution):
            measure = _with_words(measure, entity.text, query=query)
        else:
            kept.append(entity)
    if measure == part.variable_text and kept == list(part.entities or ()):
        return part
    return part.model_copy(update={"variable_text": measure, "entities": kept or None})


def _as_countries(entity: ParsedEntity) -> str | None:
    """`entity`'s words with the noun of its own side as the noun for countries: "Asian
    countries" for "Asian borrowers" on the receiving side, "countries in Africa" for "debtors in
    Africa". Every other word stays, so the resolver finds a set's members only where the words
    name that set and nothing narrows it: it knows "LDC countries", and no "multilateral
    countries". A noun that stands before one for countries leaves it alone ("African debtor
    countries"). None where the words hold no noun of the side or one of the other side, or
    hold nouns that stand apart ("debtors among poor countries in Africa")."""
    axis = role_axis_for_text(entity.role_text)
    tokens = word_tokens(entity.identity)
    nouns = {
        i: noun for i, token in enumerate(tokens) if (noun := _class_noun(token.text)) is not None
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
        countries = "country"
    else:
        countries = "countries"
    return entity.identity[: first.start] + countries + entity.identity[last.end :]


def _class_noun(word: str) -> RoleAxis | Literal["place"] | None:
    """The side whose parties the noun `word` names ("borrowers" the destination), "place" for
    one of `_COUNTRY_NOUNS`, or None for any other word."""
    folded = word.casefold()
    return "place" if folded in _COUNTRY_NOUNS else party_nouns_axis([folded])


def _names_a_set(resolution: Resolution | None) -> bool:
    """Whether `resolution` is a set of countries: a group, whichever way its wording reads, or
    a region whose wording names its members."""
    return isinstance(resolution, Group) or (
        isinstance(resolution, Resolved) and resolution.reading == "members"
    )


def _unplaced(entity: ParsedEntity, resolution: Resolution) -> bool:
    """Whether `entity` names a class of parties and no place: the resolver finds nothing
    for its words, lacks the near match a misspelt place would have, and the words write no
    place (`entity_guard.writes_place`, "Kenyan borrowers") and name no whole population of a
    side (`whole_totals.named_whole`, "official donors")."""
    return (
        isinstance(resolution, NotFound)
        and not resolution.near_matches
        and not resolution.removed
        and named_whole(entity.identity, None) is None
        and not writes_place(entity.identity)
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
    versus education ODA" answers as two compared parts. `unclaimed` are the stretches of
    the query with a word no part's field claims, less the comparison connectives that
    marked a part (`source_spans.unclaimed_stretches`)."""

    parts: list[ParsedPart]
    unclaimed: tuple[str, ...]


def read_parser_query(parts: Sequence[ParsedPart], *, query: str) -> ParserQueryReading:
    """`parts`, which the parser service read from `query`, read against its words
    (`ParserQueryReading`). A part posted `separate` stays so."""
    reading = read_sources(query, [part.variable_text for part in parts])
    compared = [
        part.model_copy(update={"separate": True}) if marked and not part.separate else part
        for part, marked in zip(parts, reading.separate, strict=True)
    ]
    unclaimed = unclaimed_stretches(
        query, claimed=_claimed(parts), read_connectives=reading.read_connectives
    )
    return ParserQueryReading(parts=compared, unclaimed=unclaimed)


def _claimed(parts: Sequence[ParsedPart]) -> list[str]:
    """The query words the parts' fields claim: each measure, entity, source mention,
    code, qualifier, breakdown, purpose code, operation phrase, time and unit text, and each year a date
    gives, as the raw-text door lists its extraction's."""
    return [
        text
        for part in parts
        for text in (
            part.variable_text,
            *(entity.text for entity in part.entities or ()),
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
