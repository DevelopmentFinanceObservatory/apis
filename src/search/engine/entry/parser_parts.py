"""Read a parser service reply's parts as the raw-text door's extraction reads the query.

The parser posts every place, group and party it finds as an entity, with the side of the
flow it stands on and whether a plural noun names the group's members. Two of those postings
read differently on the raw-text door, where the extraction keeps the words in the measure
or names the group as one party, and `read_parser_parts` gives the parsed door the same
reading. Both rules read the request's one batch of entity resolutions (`fanout`
`_resolve_entities_bounded`, which the legs read again from the resolver's cache) and the code
index:

- A party class with no place behind it stays in the measure's words. "multilateral
  creditors" in "Ghana debt service to multilateral creditors" resolves to nothing, so it is
  a word of the measure ("debt service to multilateral creditors"), whose bind reads the
  creditor class, and no entity of the part (`_unplaced`).
- A group named as a party of its side reads as the total the source publishes for it. "DAC
  donors" names the DAC on the origin side, and DAC2a publishes the DAC countries' total
  there (`CodeIndex.totals_by_group`), so the part asks for the DAC whole, which binds
  `DACCountriesTotal`, and not for its 32 members (`_reads_whole`). "EU members" and "DAC
  countries" name the members, and the group's members answer as before.

The parser fixes a place's spelling and posts no words of the query for it, so
`parser_name_corrections` finds the words a corrected name stands for, which the answer
states as the raw-text door states its extraction's corrections (`NameCorrection`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedItem, SourceRequest
from dfo_apis.search.reading.matches.source_scan import SourcesAlone, sources_alone
from dfo_apis.search.reading.matches.source_spans import unclaimed_stretches
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import breakdown_axis, party_noun_after
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.scope.sources import source_dictionary
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Group, NotFound, Resolution, Resolved
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.parsed_fields import qualifier_phrases, rank_axis
from search.engine.fanout import _resolve_entities_bounded
from search.engine.region.whole_totals import named_whole

logger = logging.getLogger(__name__)


async def read_parser_parts(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> list[ParsedPart]:
    """`parts`, which the parser service read from `query`, each with its unplaced party
    classes moved into its measure (`_unplaced`) and its groups named as a party of their
    side read whole (`_reads_whole`). Only entities on a flow side (`role_text`) without a
    pin are read, in one resolver call bounded by `deadline`; a part with none is returned as
    posted, and when the call fails every part is."""
    names = list(dict.fromkeys(entity.identity for part in parts for entity in _directed(part)))
    if not names:
        return list(parts)
    try:
        resolutions = await _resolve_entities_bounded(names, resolver=resolver, deadline=deadline)
    except Exception:
        logger.warning(
            "parser parts: entity resolution failed; parts read as posted", exc_info=True
        )
        return list(parts)
    index = get_index()
    return [_read_part(part, query=query, resolutions=resolutions, index=index) for part in parts]


def _directed(part: ParsedPart) -> list[ParsedEntity]:
    """The part's entities on a flow side with no pin."""
    return [
        entity
        for entity in part.entities or ()
        if entity.dcid is None and role_axis_for_text(entity.role_text) is not None
    ]


def _read_part(
    part: ParsedPart, *, query: str, resolutions: Mapping[str, Resolution], index: CodeIndex
) -> ParsedPart:
    directed = {id(entity) for entity in _directed(part)}
    listed = _listed_axes(part, query=query)
    kept: list[ParsedEntity] = []
    measure = part.variable_text
    for entity in part.entities or ():
        resolution = resolutions.get(entity.identity)
        if id(entity) not in directed or resolution is None:
            kept.append(entity)
        elif _unplaced(entity, resolution):
            measure = _with_words(measure, entity.text, query=query)
        elif _reads_whole(entity, resolution, query=query, listed=listed, index=index):
            kept.append(entity.model_copy(update={"members": None}))
        else:
            kept.append(entity)
    if measure == part.variable_text and kept == list(part.entities or ()):
        return part
    return part.model_copy(update={"variable_text": measure, "entities": kept or None})


def _unplaced(entity: ParsedEntity, resolution: Resolution) -> bool:
    """Whether `entity` names a class of parties and no place: the resolver finds nothing
    for its words, offers no near match a misspelt place would have, and the words name no
    whole population of a side (`whole_totals.named_whole`, "official donors")."""
    return (
        isinstance(resolution, NotFound)
        and not resolution.near_matches
        and not resolution.removed
        and named_whole(entity.identity, None) is None
    )


def _reads_whole(
    entity: ParsedEntity,
    resolution: Resolution,
    *,
    query: str,
    listed: frozenset[RoleAxis],
    index: CodeIndex,
) -> bool:
    """Whether a group `entity` asked for as its members reads as the one party the source
    publishes for it: the query names it with a role noun of its side straight after its
    words (`role_text.party_noun_after`, "DAC donors"), the part lists no member of that
    side (`_listed_axes`), and the code index has a total for the group
    (`CodeIndex.totals_by_group`) published on that side."""
    axis = role_axis_for_text(entity.role_text)
    if not entity.members or axis is None or axis in listed:
        return False
    if not party_noun_after(query, span=entity.text, axis=axis):
        return False
    match resolution:
        case Group(dcid=dcid, entity=node):
            group = dcid or (None if node is None else node.dcid)
        case Resolved(entity=node):
            group = node.dcid
        case _:
            return False
    total = None if group is None else index.totals_by_group.get(group)
    return total is not None and total.publishes(axis, ANY_DATASET)


def _listed_axes(part: ParsedPart, *, query: str) -> frozenset[RoleAxis]:
    """The sides `part` asks one value per member of: its open roles, its operations' sides,
    and the side each of its qualifier or breakdown phrases ranks (`parsed_fields.rank_axis`,
    "top 5 donors") or breaks down (`role_text.breakdown_axis`, "by donor"), whether or not
    an entity of the part binds that side."""
    sides: set[str | None] = {role_axis_for_text(word) for word in part.open_roles or ()}
    sides |= {operation.over for operation in part.operations}
    for phrase in qualifier_phrases(part):
        sides |= {rank_axis(phrase), breakdown_axis(phrase, query=query)}
    return frozenset(axis for axis in sides if axis == "origin" or axis == "destination")


def _with_words(measure: str, words: str, *, query: str) -> str:
    """`measure` with `words` joined after it as the query writes them: the stretch of
    `query` from the measure to the words where only function words ("to", "from the")
    stand between them, else the two joined by a space."""
    tokens = word_tokens(query)
    folded = [token.text.casefold() for token in tokens]
    measure_run = [token.text.casefold() for token in word_tokens(measure)]
    words_run = [token.text.casefold() for token in word_tokens(words)]
    for start in _runs(folded, measure_run):
        end = start + len(measure_run)
        for at in _runs(folded, words_run):
            if at >= end and all(word in FUNCTION_WORDS for word in folded[end:at]):
                return query[tokens[start].start : tokens[at + len(words_run) - 1].end]
    return f"{measure} {words}"


def _runs(words: Sequence[str], run: Sequence[str]) -> list[int]:
    """The start of each occurrence of `run` in `words`."""
    if not run:
        return []
    width = len(run)
    return [i for i in range(len(words) - width + 1) if list(words[i : i + width]) == list(run)]


async def parser_name_corrections(
    parts: Sequence[ParsedPart], *, query: str, resolver: EntityResolver, deadline: float
) -> tuple[NameCorrection, ...]:
    """The names the parser wrote in place of the query's words for them, in first-seen
    order. A name the query does not write (`_written`) corrects the one stretch of words no
    part claims (`source_spans.unclaimed_stretches`) that resolves to nothing but offers the
    name's entity as a near match: "Germany" corrects "Germny". A translated or national
    name ("Deutschland", "Italian") that the resolver lists as the entity's own name, and a
    name two stretches could stand for, correct nothing. Every text resolves in one resolver
    call bounded by `deadline`; when it fails, nothing is corrected."""
    names = list(
        dict.fromkeys(
            entity.identity
            for part in parts
            for entity in part.entities or ()
            if entity.dcid is None and not _written(entity.text, query)
        )
    )
    if not names:
        return ()
    claimed = [
        text
        for part in parts
        for text in (
            part.variable_text,
            *(entity.text for entity in part.entities or ()),
            *(mention.text or "" for mention in part.sources),
            *part.qualifiers,
            *part.breakdowns,
            *(str(year) for date in part.dates or () for year in (date.start, date.end) if year),
        )
    ]
    stretches = list(unclaimed_stretches(query, claimed=claimed))
    if not stretches:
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
    except Exception:
        logger.warning("parser parts: name corrections not read", exc_info=True)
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


def _written(words: str, query: str) -> bool:
    """Whether `query` writes `words`, casefolded, as whole words."""
    folded = [token.text.casefold() for token in word_tokens(query)]
    return bool(_runs(folded, [token.text.casefold() for token in word_tokens(words)]))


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
