"""Keep a sector in the query's own words where a reader wrote a number for it or left it out.

The parser contract's `purpose` holds the CRS purpose codes the query writes as numbers
(`parser_contract.TargetPart.purpose`). A reader can fill it from a name instead, "Aid to Kenya
for Conflict, Peace & Security" as the measure "aid" with code 152, or read the measure alone
and post the name in no field. `with_sector_words` keeps a code that the query writes, or whose
whole name it writes, and drops the others. The words a dropped code stood for, or a name in no
field, go back into the part they are sure to belong to, or else the part says it did not apply
them. `with_written_codes` does the same for a code the query writes that the reader left out.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import groupby, pairwise
from typing import NamedTuple

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_OPERATION_PHRASE_CHARS,
    PARSED_MAX_PART_PURPOSE_CODES,
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    ParsedEntity,
    ParsedPart,
)
from dfo_apis.search.reading.matches.qualifier_lookup import (
    COMPARISON_CONNECTIVES,
    names_plain_name,
)
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    ASKING_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_apis.search.scope.axes.sector import concept_grouping
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import tokenize, word_tokens
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.parsed_fields import (
    PURPOSE_PHRASE,
    PURPOSE_SYSTEM,
    SCALE,
    code_numbers,
    writes_code,
)
from search.engine.purpose_words import purpose_only_words
from search.engine.sector_choices import CHOICE_WORDS, name_words

# The official flows CRS records by sector: ODA, and other official flows.
_AID_FLOWS = ("CRSTypeOfFlow10", "CRSTypeOfFlow21")

# The prepositions a sector follows: "aid to Kenya for energy", "ODA in health".
_SECTOR_PREPOSITIONS = frozenset({"for", "in", "on"})

# Separators written inside one name: "Water Supply & Sanitation", "Policies/Programmes",
# "Non-communicable diseases (NCDs)".
_NAME_SEPARATORS = frozenset({"&", "/", ",", "("})

# The digits of a CRS sector's code. A purpose within one has five.
_SECTOR_DIGITS = 3
_CODE_DIGITS = frozenset({_SECTOR_DIGITS, 5})

# The prepositions after which a number is a sector's code. "in 120" can count.
_CODE_PREPOSITIONS = frozenset({"for", "on"})

# Words before a number that counts, or is an amount: "top 110", "aid of 120".
_COUNT_WORDS = frozenset(
    {
        "of", "top", "bottom", "first", "over", "under", "above", "below", "than", "least", "most",
        "about", "around", "between",
    }
)  # fmt: skip

# Flows that a number before them counts: "the 120 ODA grants".
_COUNTED_FLOWS = frozenset({"grants", "loans", "credits", "commitments", "disbursements"})

_MONEY = frozenset("$€£")

# Words that say a number is a code: "aid to Kenya, purpose code 12220".
_CODE_WORDS = frozenset({"code", "codes", "purpose", "sector", "sectors", "crs"})

# Words that may stand before "code" for a purpose's: "OECD code 120", "project code 12220".
_PURPOSE_CODE_NOUNS = frozenset({"dac", "oecd", "aid", "oda"})

# A word for a party on either side of a flow, which `class_noun_axis` does not read.
_PARTNERS = frozenset({"partner", "partners"})

# Words that say what kind of thing a sector's name is of, beside the index's own noun
# ("the education sector"): "education projects".
_KIND_WORDS = frozenset(
    {
        "project", "projects", "programme", "programmes", "program", "programs", "activity",
        "activities",
    }
)  # fmt: skip

# The names of a purpose that are also those of a group of countries, an organisation or a class
# of creditors: "SADC" is a name of regional trade agreements, "HIPC" of relief of multilateral
# debt. "Aid to SADC" asks for no sector.
_PARTY_NAMES = frozenset(
    tuple(name.split())
    for name in (
        "acp eu", "asean", "ftaa", "sadc", "hipc", "hipc trust fund",
        "heavily indebted poor countries", "undpa", "undpko", "wfp", "world food programme", "wto",
        "world trade organisation", "central bank", "central banks", "commercial bank",
        "commercial banks",
    )
)  # fmt: skip

# Words that join the two sides of a comparison: "compare GDP with aid".
_SIDE_WORDS = frozenset({"with", "against", "versus", "vs", "compared"})

# Words after a purpose code that count nothing, as "projects" does after "in 140": "aid for 120
# to Kenya", "for 120 last year".
_AFTER_CODE_WORDS = (
    FUNCTION_WORDS | _SIDE_WORDS | {"during", "last", "latest", "today", "now"}
) - {"of", "or", "per", "than", "a", "an"}

# What joins the codes of one list: "120, 130 and 140".
_LIST_JOINS = re.compile(r"\s*(?:[,;/&]|\band\b|\bor\b|\s)*\s*", re.IGNORECASE)

_YEAR = re.compile(r"(?:19|20)\d\d")

# Words that name nothing a sector could be.
PLAIN_WORDS = FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | ASKING_WORDS | TIME_WORDS


class _Name(NamedTuple):
    """A whole purpose name among the query's words, `end` the first after it. It is `placed`
    where a sector stands, and `leads` directly before the measure."""

    start: int
    end: int
    placed: bool
    leads: bool
    codes: frozenset[str]

    @property
    def sector(self) -> bool:
        return any(len(code) == _SECTOR_DIGITS for code in self.codes)


def with_sector_words(
    parts: Sequence[ParsedPart], *, query: str, claimed: Sequence[Sequence[str]], index: CodeIndex
) -> tuple[list[ParsedPart], list[list[str]], list[list[str]]]:
    """`parts`, a reader's of `query`, each with the purpose codes `query` states and the sector
    its fields leave out, then the words each part does not apply, then the names it does not
    apply where it answers with a flow (`_QueryWords.left_after`). `claimed` are the words each
    part's fields hold, less its entities', which claim no sector's name outside their own place
    (`_QueryWords.entities`).

    A code stays where `query` writes its number, or a whole name of it that the part's fields do
    not hold (`_QueryWords.naming`). The words beside that name are the part's qualifiers.
    `_lone` puts a lost sector back into the only part. Of several parts only one that lost a
    code has other words of the query (`_several`). A code the query writes and no part reads is
    not applied (`_with_unread_codes`)."""
    words = _QueryWords(query, claimed, parts, index)
    read = [words.read_codes(part, own) for part, own in zip(parts, claimed, strict=True)]
    gone = [row for _, _, rows in read for row in rows]
    kept = [words.with_names(part, names, lost=gone) for part, names, _ in read]
    lost = [
        [] if words.names_each(rows, part) else rows
        for (_, _, rows), part in zip(read, parts, strict=True)
    ]
    if len(parts) > 1:
        kept, unapplied = _several(kept, lost, words)
        left = [[] for _ in parts] if any(lost) else words.left_after(parts)
        coded = _with_unread_codes(kept, unapplied, left, words)
        return [_with_sector_noun(part, words) for part in kept], *coded
    unread = not parts[0].purpose_codes
    named = bool(read[0][1])
    lone = _lone(kept[0], lost=bool(lost[0]), named=named, unread=unread, words=words)
    left = words.left_after(parts) if lone == parts[0] else [[]]
    coded = _with_unread_codes([lone], [[]], left, words)
    return [_with_sector_noun(lone, words)], *coded


def with_written_codes(
    parts: Sequence[ParsedPart], *, query: str, claimed: Sequence[Sequence[str]], index: CodeIndex
) -> list[ParsedPart]:
    """`parts` with each purpose code that `query` states (`_QueryWords.stated_codes`) and none of
    them reads on the part it stands with, one that asks for aid and names no sector. `claimed`
    are the words each part's fields hold. A number that may be no code, one that could be
    another part's, or one past the door's cap is left to `with_sector_words`, which says so.

    Such a part's qualifier that is a code, or a sector's whole name in the query, is posted as
    the code (`_QueryWords.stated_code`). A code that the reader posts for a number of another
    system leaves its part (`_QueryWords.of_another_system`). A part of another kind with the same
    qualifier loses it where the query writes it once and not for both ("exports and aid for
    agriculture").

    Each code of a party that `query` writes (`_QueryWords.party_codes`) is an entity of the parts it
    stands with, unless one there is the party (`_QueryWords.has_party`). Nothing resolves it, so
    they are refused by its words and do not answer for every party."""
    words = _QueryWords(query, claimed, parts, index)
    parts = [
        part.model_copy(
            update={
                "purpose_codes": [c for c in part.purpose_codes if not words.of_another_system(c)]
            }
        )
        for part in parts
    ]
    read = list(parts)
    takes = [words.bare(part, coded=True) for part in parts]

    def post(i: int, code: str, *, held: str | None = None) -> bool:
        codes = [*dict.fromkeys([*read[i].purpose_codes, code])]
        if not takes[i] or len(codes) > PARSED_MAX_PART_PURPOSE_CODES:
            return False
        qualifiers = [text for text in read[i].qualifiers if text != held]
        read[i] = read[i].model_copy(update={"purpose_codes": codes, "qualifiers": qualifiers})
        return True

    posted = {
        text
        for i, part in enumerate(parts)
        for text in part.qualifiers
        if (code := words.stated_code(text)) and post(i, code, held=text)
    }
    if posted:
        read = [
            part
            if takes[i] or words.beside_aid(part, parts)
            else part.model_copy(
                update={
                    "qualifiers": [
                        text
                        for text in part.qualifiers
                        if text not in posted
                        or len([*run_starts(words.folded, folded_words(text))]) > 1
                    ]
                }
            )
            for i, part in enumerate(read)
        ]
    for code, place in words.unread_codes(parts).items():
        if code in words.stated_codes and len(owners := words.owners(place, parts)) == 1:
            post(owners[0], code)
    for place, side in words.party_codes():
        entity = ParsedEntity(text=query[place.start : place.end], role_text=side)
        for i in words.owners(place, parts):
            if words.has_party(parts, i, place, side):
                continue
            still_open = [axis for axis in read[i].open_roles or () if axis != side] or None
            entities = [*(read[i].entities or ()), entity]
            read[i] = read[i].model_copy(update={"entities": entities, "open_roles": still_open})
    return read


def sectors_named(text: str, index: CodeIndex) -> dict[str, str]:
    """The purpose code of each name that `text` is made of, by the name as written:
    "Communications", or "Communications and Transport". Empty where `text` has another word, or
    a name that is a party's too (`_PARTY_NAMES`). Of a sector and a purpose within it that share a
    name, the sector's."""
    words = _QueryWords(text, (), (), index)
    names = words.names(unread=[True] * len(words.tokens))
    if any(tuple(words.folded[name.start : name.end]) in _PARTY_NAMES for name in names):
        return {}
    named = {at for name in names for at in range(name.start, name.end)}
    if any(at not in named and word != "and" for at, word in enumerate(words.folded)):
        return {}
    return {
        words.text(name.start, name.end): min(name.codes, key=lambda code: (len(code), code))
        for name in names
    }


def with_sector_for_place(
    parts: Sequence[ParsedPart],
    places: Mapping[str, Mapping[str, str]],
    *,
    unlisted: Mapping[str, Mapping[str, str]],
    query: str,
    index: CodeIndex,
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, without their entities whose text is in `places`, or in `unlisted` where the part
    asks for aid and has another recipient, each with the sectors it names (`sectors_named`). A
    sector is a purpose code of each such part that asks for aid and names no sector. Where none
    does, it is a qualifier of each, which applies it or says it does not, as it is of a part
    whose measure is in one list with the aid (`_QueryWords.beside_aid`). A part whose measure
    names the sector already has it."""
    words = _QueryWords(query, (), parts, index)
    aid = [words.bare(part, coded=True) for part in parts]

    def named(entity: ParsedEntity, texts: Mapping[str, Mapping[str, str]]) -> Mapping[str, str]:
        free = entity.dcid is None and not entity.excluded
        return texts.get(entity.text, {}) if free else {}

    def sectors_of(part: ParsedPart, asks: bool) -> list[Mapping[str, str]]:
        """The sectors that each entity of `part` stands for, none for a place."""
        entities = part.entities or ()
        received = any(
            not entity.excluded
            and not named(entity, unlisted)
            and role_axis_for_text(entity.role_text) != "origin"
            for entity in entities
        )
        return [named(entity, unlisted if asks and received else places) for entity in entities]

    held = [sectors_of(part, asks) for part, asks in zip(parts, aid, strict=True)]
    coded = {
        code
        for own, asks in zip(held, aid, strict=True)
        for sectors in own
        for code in sectors.values()
        if asks
    }
    read = []
    for part, own, asks in zip(parts, held, aid, strict=True):
        if not any(own):
            read.append(part)
            continue
        sectors = {name: code for each in own for name, code in each.items()}
        kept = [entity for entity, each in zip(part.entities or (), own, strict=True) if not each]
        update: dict[str, object] = {"entities": kept or None}
        if asks:
            update["purpose_codes"] = [*dict.fromkeys([*part.purpose_codes, *sectors.values()])]
        else:
            said = " ".join((part.variable_text, *part.qualifiers))
            beside = words.beside_aid(part, parts)
            left = [
                name
                for name, code in sectors.items()
                if (code not in coded or beside) and not writes_words(said, name)
            ]
            update["qualifiers"] = [*part.qualifiers, *left]
        read.append(part.model_copy(update=update))
    return read


def _with_unread_codes(
    parts: Sequence[ParsedPart],
    unapplied: Sequence[Sequence[str]],
    left: Sequence[Sequence[str]],
    words: _QueryWords,
) -> tuple[list[list[str]], list[list[str]]]:
    """`unapplied` and `left`, the words each of `parts` does not apply and those it does not
    where it answers with a flow, with the purpose codes `words` writes that no part reads. The
    parts that ask for aid do not apply such a code, those with no code of their own where there
    are any. Where no part asks for aid, it is left to the parts it may stand with."""
    unapplied, left = [[*own] for own in unapplied], [[*own] for own in left]
    aid = [i for i, part in enumerate(parts) if words.bare(part, coded=True)]
    aid = [i for i in aid if not parts[i].purpose_codes] or aid
    said = {word for own in unapplied for text in own for word in folded_words(text)}
    for code, place in words.unread_codes(parts).items():
        if code not in said:
            for i in aid or words.owners(place, parts):
                (unapplied if aid else left)[i].append(
                    words.of_another_system(code) or f"{PURPOSE_PHRASE} {code}"
                )
    return unapplied, left


class _Place(NamedTuple):
    """Where a text writes a sector, as a number or by a whole name, and its codes."""

    start: int
    end: int
    codes: frozenset[str]


def _sector_places(words: _QueryWords, codes: Iterable[str], index: CodeIndex) -> list[_Place]:
    """Each place where the query of `words` writes one of `codes`, in its order."""
    codes = frozenset(codes)
    named = {
        _Place(words.tokens[name.start].start, words.tokens[name.end - 1].end, name.codes & codes)
        for name in words.names()
        if name.codes & codes
    }
    numbers = {
        _Place(*span, frozenset({code}))
        for code in codes
        for span in code_numbers(words.query, code, index)
    }
    return sorted(named | numbers, key=lambda place: place[:2])


def sector_spans(
    parts: Sequence[ParsedPart], *, query: str, index: CodeIndex
) -> list[tuple[int, int, frozenset[str]]]:
    """The characters each name of a sector in `query` spans, "conflict, peace & security", with
    its codes."""
    words = _QueryWords(query, (), parts, index)
    return [
        (words.tokens[name.start].start, words.tokens[name.end - 1].end, name.codes)
        for name in words.names()
        if name.sector
    ]


class SectorComparison(NamedTuple):
    """The sectors a question compares with each other: their `codes`, and the offsets of the
    `connectives` that compare them. Both are empty for a question that compares none."""

    codes: frozenset[str] = frozenset()
    connectives: frozenset[int] = frozenset()


def compared_sectors(
    parts: Sequence[ParsedPart], *, query: str, index: CodeIndex
) -> SectorComparison:
    """The sectors of `parts`, codes they post or names their measures hold, that `query` compares
    with each other.

    A different sector stands on each side of the word ("120 versus 110", "health aid compared
    with education aid"), or the sectors are what "compare" lists ("compare aid to Kenya for 120
    and 110"). Between the two stand only words that join, say an amount, or are the measure's.
    A list that is itself one side ("compare GDP with aid for 120 and 110", "compare aid for 120
    and 110 with 2015") compares no sectors."""
    words = _QueryWords(query, (), parts, index)
    if not COMPARISON_CONNECTIVES & {*words.folded}:
        return SectorComparison()
    codes = {code for part in parts for code in part.purpose_codes}
    if not codes:
        return SectorComparison()
    measures = {word for part in parts for word in folded_words(part.variable_text)}
    entities = {
        word
        for part in parts
        for entity in part.entities or ()
        for word in folded_words(entity.text)
    }
    for part in parts:
        named = _QueryWords(part.variable_text, (), (), index).names()
        codes |= {code for name in named for code in name.codes}
    places = _sector_places(words, codes, index)

    def between(start: int, end: int) -> list[int]:
        return [i for i, token in enumerate(words.tokens) if start <= token.start < end]

    def joined(start: int, end: int) -> bool:
        return all(
            words.folded[i] in PLAIN_WORDS | measures or words.kind(i) for i in between(start, end)
        )

    compared: set[str] = set()
    connectives: set[int] = set()
    for at, token in enumerate(words.tokens):
        if words.folded[at] not in COMPARISON_CONNECTIVES:
            continue
        before = [place for place in places if place.end <= token.start]
        after = [place for place in places if place.start >= token.end]
        if not after:
            continue
        run = after[:1]
        if before and joined(before[-1].end, token.start) and joined(token.end, run[0].start):
            run = [before[-1], *run]
        elif words.folded[at] == "compare" and not _joins_sides(query[token.end : run[0].start]):
            for place in after[1:]:
                if not joined(run[-1].end, place.start):
                    break
                run.append(place)
            rest = [words.folded[i] for i in between(run[-1].end, len(query))]
            sides = [i for i, word in enumerate(rest) if word == "to"]
            if _SIDE_WORDS & {*rest} or any(
                (named := next((w for w in rest[i + 1 :] if w not in FUNCTION_WORDS), None))
                and named not in entities
                for i in sides
            ):
                continue
        else:
            continue
        if any(first.codes.isdisjoint(second.codes) for first, second in pairwise(run)):
            compared.update(code for place in run for code in place.codes)
            connectives.add(token.start)
    return SectorComparison(frozenset(compared), frozenset(connectives))


def _joins_sides(text: str) -> bool:
    """Whether `text`, between "compare" and a sector, already has a side of the comparison:
    "Kenya and Ghana: aid for", "GDP with aid for"."""
    return bool({"and", *_SIDE_WORDS} & {*folded_words(text)}) or bool({*",:;&"} & {*text})


def with_compared_apart(
    parts: Sequence[ParsedPart], *, query: str, most: int, index: CodeIndex
) -> list[ParsedPart]:
    """`parts` with one whose codes `query` compares (`compared_sectors`) as a separate part for
    each sector `query` writes, so each has its own answer. Codes of one name stay together, and
    a code `query` does not write stays on the first. A part whose measure names a sector of its
    own stays whole, as all do where the parts would be more than `most`."""
    words = _QueryWords(query, (), parts, index)
    apart: list[ParsedPart] = []
    for part in parts:
        if (
            len(part.purpose_codes) < 2
            or _QueryWords(part.variable_text, (), (), index).names()
            or not compared_sectors([part], query=query, index=index).codes
        ):
            apart.append(part)
            continue
        places = _sector_places(words, part.purpose_codes, index)
        groups: dict[_Place, list[str]] = {}
        unwritten: list[str] = []
        for code in dict.fromkeys(part.purpose_codes):
            place = next((place for place in places if code in place.codes), None)
            (unwritten if place is None else groups.setdefault(place, [])).append(code)
        first, *others = groups.values()
        apart += [
            part.model_copy(update={"purpose_codes": codes, "separate": True})
            for codes in ([*first, *unwritten], *others)
        ]
    return apart if len(apart) <= most else list(parts)


def _lone(
    part: ParsedPart, *, lost: bool, named: bool, unread: bool, words: _QueryWords
) -> ParsedPart:
    """The only part, with the sector its fields leave out.

    A sector is a whole purpose name no field claims, after "for", "in" or "on", or, for a
    three-digit code, directly before the measure. A purpose within a sector counts only where
    a code was lost. The name joins a measure that asks for aid and names no sector, and the
    unclaimed words beside it are qualifiers. Words of a sector that hold no whole name join
    such a measure too ("aid for vaccination campaign"), so the search applies them or refuses
    them by the closest sectors. A part that lost a code posts every other unclaimed word. One
    with a code that the query names (`named`) posts the other sectors the query names, and one
    with no code (`unread`) that asks for aid posts the names left over.
    A part whose codes add nothing to its measure is as posted."""
    names = words.names(lambda name: name.sector or (name.placed and lost))
    if (lost or unread) and words.bare(part) and any(name.placed for name in names):
        return _restored(part, names, words)
    bare = (lost or unread) and words.bare(part)
    held = words.unread_names() if bare else []
    parts_of_names = [t for t in held if not _QueryWords(t, (), (), words.index).names()]
    measure = f"{part.variable_text} for {' and '.join(parts_of_names)}"
    if parts_of_names and len(measure) <= PARSED_MAX_VARIABLE_TEXT_CHARS:
        part = part.model_copy(update={"variable_text": measure})
    else:
        parts_of_names = []
    if lost:
        held = [words.text(*span) for span in words.stretches()]
    elif named:
        held = [words.text(name.start, name.end) for name in names]
    return _with_qualifiers(part, [text for text in held if text not in parts_of_names])


def _several(
    parts: list[ParsedPart], lost: Sequence[Sequence[CodeRow | None]], words: _QueryWords
) -> tuple[list[ParsedPart], list[list[str]]]:
    """`parts` with the unclaimed words that are sure to be a part's own, and the words each does
    not apply. `lost` are the codes each part lost.

    A stretch of words is a part's where the name of a code it lost has one of them, which
    holds for no other part and no other stretch. The one name the query leaves over joins the
    measure of the one part that lost a code, and other words are qualifiers. A part that lost a
    code and has no stretch does not apply those that are no part's, or any where there are
    none. A sector's name that is still no part's is not applied by each part that asks for aid
    and names no sector, or where there is none, by each that asks for aid. Words that are the
    qualifier of a part are applied there."""
    unapplied: list[list[str]] = [[] for _ in parts]
    losing = [i for i, gone in enumerate(lost) if gone]
    stretches = words.stretches() if losing else []
    pairs = [(i, span) for i in losing for span in stretches if words.shares(lost[i], span)]
    owned = {
        i: span
        for i, span in pairs
        if [i for i, _ in pairs].count(i) == [span for _, span in pairs].count(span) == 1
    }
    free = [span for span in stretches if span not in owned.values()] or stretches
    names = words.names()
    bare = {i for i, part in enumerate(parts) if words.bare(part)}
    for i in losing:
        if i not in owned:
            unapplied[i] = [words.text(*span) for span in free]
            continue
        start, end = owned[i]
        held = [name for name in names if start <= name.start < end]
        if len(losing) == len(names) == len(held) == 1 and held[0].placed and i in bare:
            parts[i] = _restored(parts[i], held, words)
        else:
            parts[i] = _with_qualifiers(parts[i], [words.text(start, end)])
        words.unread[start:end] = [False] * (end - start)
    aid = bare or {i for i, part in enumerate(parts) if words.bare(part, coded=True)}
    posted = {tuple(folded_words(text)) for part in parts for text in part.qualifiers}
    left = [text for text in words.unread_names() if tuple(folded_words(text)) not in posted]
    for i in aid.difference(losing):
        unapplied[i] = [*left]
    return parts, [[text[:PARSED_MAX_OPERATION_PHRASE_CHARS] for text in own] for own in unapplied]


def _restored(part: ParsedPart, names: Sequence[_Name], words: _QueryWords) -> ParsedPart:
    """`part` with the placed ones of `names` in its measure, where the query writes them:
    "energy aid", "aid for energy". A measure the name holds is written once ("food aid"). Names
    a measure has no room for are its qualifiers."""
    measure, rest = part.variable_text, []
    for name in names:
        text = words.text(name.start, name.end)
        if not name.placed:
            rest.append(text)
            continue
        rest += words.beside(name)
        if writes_words(text, measure):
            measure = text
        elif name.leads:
            measure = f"{text} {measure}"
        else:
            measure = f"{measure} {'for' if measure == part.variable_text else 'and'} {text}"
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        texts = [words.text(name.start, name.end) for name in names if name.placed]
        return _with_qualifiers(part, [*texts, *rest])
    return _with_qualifiers(part.model_copy(update={"variable_text": measure}), rest)


def _with_sector_noun(part: ParsedPart, words: _QueryWords) -> ParsedPart:
    """`part`, where it asks for aid, with "sector" after each word of its measure and of its
    qualifiers that names one only with that noun (`_QueryWords.short_name`): "agricultural
    aid" is "agricultural sector aid", whose first two words are a name of 311. The word stands
    alone in the query too: "rural" of "rural water supply" is no sector."""
    if not words.asks_for_aid(part):
        return part

    def whole(text: str) -> str:
        own = _QueryWords(text, (), (), words.index)
        for name in reversed(own.names()):
            short = own.short_name(name.start, name.end)
            if short and words.shortens(own.folded[name.start : name.end]):
                end = own.tokens[name.end - 1].end
                text = f"{text[:end]} sector{text[end:]}"
        return text

    measure = whole(part.variable_text)
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        measure = part.variable_text
    qualifiers = [
        text if len(named := whole(text)) > PARSED_MAX_OPERATION_PHRASE_CHARS else named
        for text in part.qualifiers
    ]
    return part.model_copy(update={"variable_text": measure, "qualifiers": qualifiers})


def _with_qualifiers(part: ParsedPart, phrases: Sequence[str]) -> ParsedPart:
    """`part` with `phrases` before its own qualifiers. `part_caps.within_caps` cuts the list to
    the door's cap and says so."""
    added = dict.fromkeys(phrase[:PARSED_MAX_OPERATION_PHRASE_CHARS] for phrase in phrases)
    qualifiers = [*dict.fromkeys([*added, *part.qualifiers])]
    return part.model_copy(update={"qualifiers": qualifiers}) if added else part


@functools.lru_cache(maxsize=4)
def _longest_name(index: CodeIndex) -> int:
    """The words of the longest name of a purpose, past which no run of a query is one."""
    return max(
        (
            len(word_tokens(text))
            for row in index.codes
            if row.code_system == PURPOSE_SYSTEM
            for text in (row.label, *row.synonyms)
        ),
        default=0,
    )


class _QueryWords:
    """The words of a query, and which of them no field of its parts claims (`unread`)."""

    def __init__(
        self,
        query: str,
        claimed: Sequence[Sequence[str]],
        parts: Sequence[ParsedPart],
        index: CodeIndex,
    ) -> None:
        self.query = query
        self.index = index
        self.tokens = word_tokens(query)
        self.folded = [token.text.casefold().removesuffix("'s") for token in self.tokens]
        self.entities = [
            folded_words(entity.text) for part in parts for entity in part.entities or ()
        ]
        self.claimed = {word for own in claimed for text in own for word in folded_words(text)}
        self.unread = self._unclaimed([text for own in claimed for text in own])
        self._claim_entities()
        self.measures = [
            span for part in parts for span in self._runs(folded_words(part.variable_text))
        ]
        # An unread word may stand for a place posted under another name, "Canadian" for Canada.
        self.places_written = all(run_starts(self.folded, entity) for entity in self.entities)

    def text(self, start: int, end: int) -> str:
        """The words as the query writes them, "&" as "and", which the code names write."""
        written = self.query[self.tokens[start].start : self.tokens[end - 1].end]
        closed = f"{written})" if written.count("(") > written.count(")") else written
        return " ".join(closed.replace("&", " and ").split())

    def unread_names(self) -> list[str]:
        """The unclaimed stretches of words with a sector's name, or a purpose's after a
        preposition, those with a word of such names alone that stand where a sector does ("water
        supply" before "aid"), and those with a name of `SECTOR_CHOICES`: "vaccination
        campaign"."""
        left = self.names(lambda name: name.sector or name.placed)
        held = [
            (start, end)
            for start, end in self.stretches()
            if any(start <= name.start < end for name in left)
            or self._part_of_name(start, end)
            or bool(name_words(self.text(start, end)) & CHOICE_WORDS)
        ]
        return [*dict.fromkeys(self.text(*span) for span in held)]

    def _part_of_name(self, start: int, end: int) -> bool:
        """Whether a word from `start` to `end` is one of purpose names alone
        (`purpose_only_words`), after a preposition or directly before the measure. A number is
        none, though "330" is a synonym of 331."""
        stands = self._introduced(start) or any(
            first == end and not self._between(end) for first, _ in self.measures
        )
        return stands and any(
            fold_word(word) in purpose_only_words(self.index) and not word.isdigit()
            for word in self.folded[start:end]
        )

    def left_after(self, parts: Sequence[ParsedPart]) -> list[list[str]]:
        """The unclaimed names that stand where a sector does, each with the part of `parts`
        whose measure is the last before it, the first where none is. None where a part asks for
        aid, which says or posts them itself."""
        left: list[list[str]] = [[] for _ in parts]
        if any(self.bare(part, coded=True) for part in parts):
            return left
        measures = sorted(
            (end, i)
            for i, part in enumerate(parts)
            for _, end in self._runs(folded_words(part.variable_text))
        )
        for name in self.names(lambda name: name.placed):
            owner = next((i for end, i in reversed(measures) if end <= name.start), 0)
            left[owner].append(self.text(name.start, name.end))
        return left

    @functools.cached_property
    def written_codes(self) -> dict[str, tuple[_Place, bool]]:
        """Each purpose code the query writes as a number that does not count (`_states_codes`),
        with the first such place, and whether it is sure to be a code. A sure one comes first."""
        numbers = {n for n in re.findall(r"\d+", self.query) if len(n) in _CODE_DIGITS}
        places = sorted(
            _Place(*span, frozenset({code}))
            for code in numbers
            if self.index.code_by_code(PURPOSE_SYSTEM, code)
            for span in code_numbers(self.query, code, self.index)
        )
        lists: list[list[_Place]] = []
        for place in places:
            if lists and _LIST_JOINS.fullmatch(self.query, lists[-1][-1].end, place.start):
                lists[-1].append(place)
            else:
                lists.append([place])
        written: dict[str, tuple[_Place, bool]] = {}
        for listed in lists:
            sure = self._states_codes(listed[0].start, listed[-1].end)
            for place in listed if sure is not None else ():
                code = self.query[place.start : place.end]
                if code not in written or (sure and not written[code][1]):
                    written[code] = (place, bool(sure))
        return written

    @functools.cached_property
    def stated_codes(self) -> dict[str, _Place]:
        """The `written_codes` that are sure to be codes, with their places."""
        return {code: place for code, (place, sure) in self.written_codes.items() if sure}

    def stated_code(self, text: str) -> str | None:
        """The purpose code `text` is, as a number the query states (`stated_codes`) or a whole
        name of it that the query writes before the measure, or after one of
        `_SECTOR_PREPOSITIONS`, alone or in a list ("for energy and tourism"). Of a sector and a
        purpose within it, the sector's."""
        if text in self.stated_codes:
            return text
        folded = folded_words(text)
        named = (
            codes
            for start, end, codes in self._written
            if self.folded[start:end] == folded
            and (self._listed(start) or any(self.leads(start, end, at) for at in self.measures))
        )
        return min(next(named, ()), key=lambda code: (len(code), code), default=None)

    def beside_aid(self, part: ParsedPart, parts: Sequence[ParsedPart]) -> bool:
        """Whether the measure of `part` is in one list with that of a part that asks for aid, so
        a sector after them is both's."""
        flows = [other for other in parts if self.bare(other, coded=True)]
        return any(
            _LIST_JOINS.fullmatch(self.query, self.tokens[end - 1].end, self.tokens[start].start)
            for flow in flows
            for one, two in ((part, flow), (flow, part))
            for _, end in self._runs(folded_words(one.variable_text))
            for start, _ in self._runs(folded_words(two.variable_text))
            if end <= start
        )

    def _listed(self, start: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands before the word at `start`, across
        purposes' names and what joins them."""
        named = {at for first, end, _ in self._written for at in range(first, end)}
        before = (at for at in range(start - 1, -1, -1) if at not in named)
        at = next((at for at in before if self.folded[at] not in {"and", "the"}), None)
        return at is not None and self.folded[at] in _SECTOR_PREPOSITIONS

    def unread_codes(self, parts: Sequence[ParsedPart]) -> dict[str, _Place]:
        """The `written_codes` in no field of `parts`, nor the code of a sector's name in one's
        measure."""
        if not self.written_codes:
            return {}
        read = self.claimed | {word for entity in self.entities for word in entity}
        for part in parts:
            read.update(part.purpose_codes)
            read.update(word for text in part.qualifiers for word in folded_words(text))
            named = _QueryWords(part.variable_text, (), (), self.index).names()
            read.update(code for name in named for code in name.codes)
        return {code: at for code, (at, _) in self.written_codes.items() if code not in read}

    def _states_codes(self, start: int, end: int) -> bool | None:
        """Whether the numbers from character `start` to `end` are sure to be purpose codes, or None
        where they count or are a sum.

        They are sure directly after "for", "on" or a word for a sector's code (`_names_a_code`),
        with nothing, punctuation or a new phrase after them. "aid to 151 in Ethiopia", "recipient
        code 236" and "Algeria (130)" may be codes. "in 120 countries", "the 120 ODA grants" and
        "top 110" count, and "USD 120" is a sum."""
        before = [at for at, token in enumerate(self.tokens) if token.end <= start]
        next_at = sum(token.start < end for token in self.tokens)
        last = before[-1] if before else None
        if last is not None and self.query[self.tokens[last].end : start].strip():
            last = None
        if last is not None and (
            self.folded[last] in _COUNT_WORDS
            or self.query[self.tokens[last].start : self.tokens[last].end] in ISO_4217_CODES
        ):
            return None
        if self.query[:start].rstrip()[-1:] in _MONEY or re.match(r"\s*[%$€£]", self.query[end:]):
            return None
        introduced = last is not None and (
            self.folded[last] in _CODE_PREPOSITIONS or self._names_a_code(last)
        )
        if next_at == len(self.tokens):
            return introduced
        following = [at for at in (next_at, next_at + 1) if at < len(self.tokens)]
        if any(
            self.folded[at].isdigit() and not _YEAR.fullmatch(self.folded[at])
            for at in (following if self.folded[next_at] in {"and", "to"} else following[:1])
        ):
            return None
        if self._ends_phrase(next_at):
            return introduced
        if not self.query[end].isspace():
            return None
        if self.folded[next_at] in _CODE_WORDS or _YEAR.fullmatch(self.folded[next_at]):
            return False
        # "120 ODA grants" and "110 World Bank projects" count the last word. "120 Kenya 2020" does
        # not.
        stops = [
            stop
            for first, stop in (*self.measures, *self._entity_places)
            if first == next_at and (self._ends_phrase(stop) or _YEAR.fullmatch(self.folded[stop]))
        ]
        return None if not stops or self.folded[max(stops) - 1] in _COUNTED_FLOWS else False

    def _ends_phrase(self, at: int) -> bool:
        """Whether a new phrase, punctuation or nothing is at the word `at`."""
        if at == len(self.tokens) or self.folded[at] in _AFTER_CODE_WORDS:
            return True
        between = self.query[self.tokens[at - 1].end : self.tokens[at].start].strip()
        return between[:1] in {*",.;:?!)"}

    def of_another_system(self, code: str) -> str | None:
        """The words with which the query writes `code` as another system's: "recipient code 236",
        "donor 110", or the number in brackets behind a place, "Algeria (130)". None where it
        writes the number elsewhere too, or a name of the purpose."""
        if any(code in codes for *_, codes in self._written):
            return None
        said = [self._system_words(*span) for span in code_numbers(self.query, code, self.index)]
        return said[0] if said and all(said) else None

    def _system_words(self, start: int, end: int) -> str | None:
        """The words that make the number from character `start` to `end` another system's."""
        last = sum(token.end <= start for token in self.tokens) - 1
        if last < 0:
            return None
        between = self.query[self.tokens[last].end : start].strip()
        if between == "(":
            placed = any(stop == last + 1 for _, stop in self._entity_places)
            return f"{PURPOSE_PHRASE} {self.query[start:end]}" if placed else None
        noun = last
        if between not in {"", ":"}:
            return None
        if self._noun_with_code(last) is not None:
            noun -= 2
        elif self.folded[last] in {"code", "codes"}:
            noun -= 1
            if noun < 0 or self._names_a_code(last) or self._between(last):
                return None
            own = _PURPOSE_CODE_NOUNS | _KIND_WORDS | PLAIN_WORDS
            # An entity with the number in it, "recipient code 236", is what the number names.
            entities = [(a, b) for a, b in self._entity_places if b <= last + 1]
            held = [*entities, *self.measures, *((a, b) for a, b, _ in self._written)]
            if self.folded[noun] in own or any(a <= noun < b for a, b in held):
                return None
        elif class_noun_axis(self.folded[noun]) is None:
            return None
        return self.query[self.tokens[noun].start : end]

    def party_codes(self) -> Iterator[tuple[_Place, str | None]]:
        """Each place where the query writes the code of a party, "recipient code 236" or "donor
        with code 5", and the side of a flow that the party's word is. The number need be no
        purpose code. A year is none, and neither is a count."""
        for run in re.finditer(r"(?<![\d.,])\d+(?![.,]?\d)", self.query):
            last = sum(token.end <= run.start() for token in self.tokens) - 1
            if last < 1 or self.folded[last] not in {"code", "codes"}:
                continue
            words = self._system_words(*run.span())
            if words is None or _YEAR.fullmatch(run[0]) or SCALE.match(self.query, run.end()):
                continue
            noun = self.folded[last - (2 if self._noun_with_code(last) else 1)]
            axis = class_noun_axis(noun)
            if axis is None and noun not in _PARTNERS:
                continue
            place = _Place(run.end() - len(words), run.end(), frozenset())
            yield place, None if axis == "place" else axis

    def has_party(
        self, parts: Sequence[ParsedPart], i: int, place: _Place, side: str | None
    ) -> bool:
        """Whether an entity is the party whose code stands at `place`: one of any part with its
        words, or one of part `i` that may be on its `side`, or else the one the
        word before the code names, which the code explains ("Kenya, recipient code 248"). After
        "and" or "or" the code is another party's."""
        code = folded_words(self.query[place.start : place.end])
        if any(run_starts(folded_words(e.text), code) for p in parts for e in p.entities or ()):
            return True
        before = [self.folded[at] for at, t in enumerate(self.tokens) if t.end <= place.start]
        side = side or role_axis_for_text(before[-1] if before else None)
        while before and before[-1] in {"to", "from", "the"}:
            before.pop()
        if side is not None and before and before[-1] in {"and", "or"}:
            return False
        axes = {role_axis_for_text(entity.role_text) for entity in parts[i].entities or ()}
        return bool(axes) and (side is None or not axes.isdisjoint({side, None}))

    def _names_a_code(self, at: int) -> bool:
        """Whether the word at `at` says that a purpose code follows: "purpose", "CRS", or "code"
        with no word of another system before it ("recipient code", "recipient with code")."""
        if self.folded[at] not in {"code", "codes"}:
            return self.folded[at] in _CODE_WORDS
        if self._noun_with_code(at) is not None:
            return False
        return (
            at == 0
            or self.folded[at - 1] in _CODE_WORDS | FUNCTION_WORDS
            or bool(self.query[self.tokens[at - 1].end : self.tokens[at].start].strip())
        )

    def _noun_with_code(self, at: int) -> str | None:
        """The word for a party in "recipient with code", whose "code" is at `at`."""
        if at < 2 or self.folded[at] not in {"code", "codes"} or self.folded[at - 1] != "with":
            return None
        noun = self.folded[at - 2]
        return noun if class_noun_axis(noun) is not None else None

    def owners(self, place: _Place, parts: Sequence[ParsedPart]) -> list[int]:
        """The positions of the `parts` that the words at `place` may stand with: those with the
        measure directly after it, else the last before it, and every part where the query does
        not write each measure or writes none before."""
        if len(parts) == 1:
            return [0]
        measures = [
            (self.tokens[start].start, self.tokens[end - 1].end, i)
            for i, part in enumerate(parts)
            for start, end in self._runs(folded_words(part.variable_text))
        ]
        everyone = [*range(len(parts))]
        if len({i for *_, i in measures}) < len(parts):
            return everyone
        if after := [i for start, _, i in measures if self.query[place.end : start].isspace()]:
            return after
        last = max((end for _, end, _ in measures if end <= place.start), default=None)
        return everyone if last is None else [i for _, end, i in measures if end == last]

    def _unclaimed(self, claimed: Iterable[str]) -> list[bool]:
        """Whether each word is none of `claimed` and could name a sector."""
        held = {fold_word(word) for text in claimed for word in folded_words(text)}
        return [word not in PLAIN_WORDS and fold_word(word) not in held for word in self.folded]

    def _claim_entities(self) -> None:
        """Claim the words of each entity, wherever they stand, but for a sector's name outside
        the entity's own place: "health" of "World Health Organization aid for health"."""
        held = {fold_word(word) for entity in self.entities for word in entity}
        named = {at for start, end, _ in self._written for at in range(start, end)}
        for at, word in enumerate(self.folded):
            self.unread[at] &= at in named or fold_word(word) not in held

    @functools.cached_property
    def _entity_places(self) -> list[tuple[int, int]]:
        """The start and end of each place where the query writes an entity: its whole text, or
        where it is nowhere whole, a run of two or more of its words, "World Health" of "World
        Health Organisation" for "World Health Organization"."""
        places: list[tuple[int, int]] = []
        for entity in self.entities:
            if whole := self._runs(entity):
                places += whole
                continue
            own = {fold_word(word) for word in entity}
            telling = own - FUNCTION_WORDS
            held = [fold_word(word) in {*own, "and"} for word in self.folded]
            for its, run in groupby(range(len(held)), held.__getitem__):
                found = [*run]
                if its and len(telling & {fold_word(self.folded[at]) for at in found}) > 1:
                    places.append((found[0], found[-1] + 1))
        return places

    def with_names(
        self, part: ParsedPart, names: Sequence[_Name], *, lost: Sequence[CodeRow | None]
    ) -> ParsedPart:
        """`part`, whose kept codes the query writes as `names`, with the words beside each name
        as its qualifiers. A name that stands for a group of codes, as "health" does, is posted
        too, so the group is read: in a measure that asks for aid in place of the code, else as
        a qualifier. Each part takes the next place of its name, so a sector named for two
        parts is read twice, and one beside a word of a code in `lost` last: of "secondary
        education" and "education", 110 is the second where a part lost 113."""
        for named in names:
            places = (_Name(*place, True, False, codes) for *place, codes in self._written)
            free = sorted(
                place
                for place in places
                if place.codes & named.codes and any(self.unread[place.start : place.end])
            )
            same = [at for at in free if at.end - at.start == named.end - named.start]
            place = min(same, key=lambda at: (self._beside_lost(at, lost), at), default=named)
            name = named._replace(start=place.start, end=place.end)
            beside = self.beside(name)
            text = self.text(name.start, name.end)
            stated = any(code in name.codes and self.writes(code) for code in part.purpose_codes)
            if stated or not self.groups(name):
                part = _with_qualifiers(part, beside)
            elif self.bare(part, coded=True):
                codes = [code for code in part.purpose_codes if code not in name.codes]
                part = part.model_copy(update={"purpose_codes": codes})
                part = _with_qualifiers(_restored(part, [name], self), beside)
            else:
                part = _with_qualifiers(part, [text, *beside])
            self.unread[name.start : name.end] = [False] * (name.end - name.start)
        return part

    def read_codes(
        self, part: ParsedPart, own: Sequence[str]
    ) -> tuple[ParsedPart, list[_Name], list[CodeRow | None]]:
        """`part`, whose fields hold `own`, with the codes the query states, the names the query
        writes for them, and the rows of the codes it does not state.

        A name that a sector and a purpose within it have is the sector's, unless the query writes
        the number: 23110 beside "energy policy" is 231."""
        kept, names, lost = [], [], []
        for code in dict.fromkeys(part.purpose_codes):
            name, written = self.naming(code, own), self.writes(code)
            names += [name] if name else []
            if written:
                kept.append(code)
            elif name is None:
                lost.append(self.index.code_by_code(PURPOSE_SYSTEM, code))
            else:
                sector = code[:_SECTOR_DIGITS]
                kept.append(sector if sector in name.codes else code)
        codes = [*dict.fromkeys(kept)]
        return part.model_copy(update={"purpose_codes": codes}), names, lost

    def writes(self, code: str) -> bool:
        """Whether the query writes `code` as a number."""
        return writes_code(self.query, code, self.index)

    def groups(self, name: _Name) -> bool:
        """Whether `name` stands for a group of codes."""
        return concept_grouping(PURPOSE_SYSTEM, self.text(name.start, name.end)) is not None

    def naming(self, code: str, own: Sequence[str]) -> _Name | None:
        """The whole name of `code` that the query writes, with a word that is not in `own`, the
        words of a part's fields. A name another part's fields hold counts only where no
        unclaimed name has a word of it: "education" does not beside "education, level
        unspecified". It joins the measure wherever it stands."""
        row = self.index.code_by_code(PURPOSE_SYSTEM, code)
        rival = row and any(
            self.index.words_shared(row.dcid, self.folded[name.start : name.end])
            for name in self.names()
        )
        for name in self.names(unread=self._unclaimed(own)):
            free = any(self.unread[name.start : name.end])
            if code in name.codes and (free or not rival):
                return name._replace(placed=True)
        return None

    def bare(self, part: ParsedPart, *, coded: bool = False) -> bool:
        """Whether the part's measure asks for an official flow, by "aid" or a name of its code,
        and the part names no sector, `coded` where its codes do not count."""
        return (
            (coded or not part.purpose_codes)
            and self.asks_for_aid(part)
            and not _QueryWords(part.variable_text, (), (), self.index).names()
        )

    def asks_for_aid(self, part: ParsedPart) -> bool:
        """Whether the part's measure asks for an official flow, by "aid" or a name of its
        code."""
        return any(writes_words(part.variable_text, flow) for flow in self._flows)

    @functools.cached_property
    def _flows(self) -> list[str]:
        rows = [row for code in _AID_FLOWS if (row := self.index.code_by_dcid(code)) is not None]
        return ["aid", "aids", *(text for row in rows for text in (row.label, *row.synonyms))]

    def shares(self, rows: Sequence[CodeRow | None], span: tuple[int, int]) -> bool:
        """Whether the name of one of `rows` has an unclaimed word of `span`."""
        unread = [self.folded[at] for at in range(*span) if self.unread[at]]
        return any(row and self.index.words_shared(row.dcid, unread) for row in rows)

    def names_each(self, rows: Sequence[CodeRow | None], part: ParsedPart) -> bool:
        """Whether the part's own words name each of `rows`, "health aid" with 120, and the query
        has no other word of that name: "secondary" beside "education aid" with 113."""
        words = set(folded_words(" ".join((part.variable_text, *part.qualifiers))))
        flow = {"aid"}.union(*(self.index.words_shared(code, words) for code in _AID_FLOWS))
        own = {word for word in words - PLAIN_WORDS if fold_word(word) not in flow}
        return not self.shares(rows, (0, len(self.tokens))) and all(
            row is not None and self.index.words_shared(row.dcid, own) for row in rows
        )

    def names(
        self,
        counts: Callable[[_Name], bool] = lambda name: True,
        *,
        unread: Sequence[bool] | None = None,
    ) -> list[_Name]:
        """The whole purpose names with an unclaimed word, or one of `unread`, that `counts`
        admits, in query order. Of names that share a word the longest stands: "water supply and
        sanitation" over "rural water supply"."""
        chosen: list[_Name] = []
        for start, end, codes in self._written:
            if any((unread or self.unread)[start:end]) and all(
                end <= name.start or name.end <= start for name in chosen
            ):
                leads = any(self.leads(start, end, measure) for measure in self.measures)
                name = _Name(start, end, self._introduced(start), leads, codes)
                # A purpose within a sector stands after a preposition alone.
                leads = leads and name.sector
                name = name._replace(placed=name.placed or leads, leads=leads)
                if counts(name):
                    chosen.append(name)
        return sorted(chosen)

    @functools.cached_property
    def _written(self) -> list[tuple[int, int, frozenset[str]]]:
        """The start, end and codes of every whole purpose name in the query, the longest first.
        One within an entity's place is the entity's, and is none."""
        longest = _longest_name(self.index)
        spans = ((at, end) for at in range(len(self.tokens)) for end in self._ends(at, longest))
        found = [
            (*span, codes)
            for span in spans
            if not any(start <= span[0] and span[1] <= end for start, end in self._entity_places)
            and (codes := self._codes(*span))
        ]
        return sorted(found, key=lambda name: name[0] - name[1])

    def beside(self, name: _Name) -> list[str]:
        """The unclaimed words directly before and after `name`: "rural" of "rural water supply
        and sanitation". None for a name before its measure where one of them may be a place."""
        if name.leads and not self.places_written:
            return []
        first, last = self._around(name)
        start, end = name.start, name.end
        while first < start and self.kind(start - 1):
            start -= 1
        while end < last and self.kind(end):
            end += 1
        self.unread[start:end] = [False] * (end - start)
        return [self.text(*run) for run in ((first, start), (end, last)) if run[0] < run[1]]

    def _beside_lost(self, name: _Name, lost: Sequence[CodeRow | None]) -> bool:
        """Whether an unclaimed word beside `name` is one of a code's in `lost`."""
        first, last = self._around(name)
        return self.shares(lost, (first, name.start)) or self.shares(lost, (name.end, last))

    def _around(self, name: _Name) -> tuple[int, int]:
        """`name` with the unclaimed words directly before and after it."""
        first, last = name.start, name.end
        while first and self.unread[first - 1] and not self._between(first):
            first -= 1
        while last < len(self.tokens) and self.unread[last] and not self._between(last):
            last += 1
        return first, last

    def kind(self, at: int) -> bool:
        """Whether the word at `at` says only what kind of thing a name is of: "sector"."""
        noun = self.index.declarations[PURPOSE_SYSTEM].plain_name
        return self.folded[at] in _KIND_WORDS or names_plain_name(self.folded[at], noun)

    def stretches(self) -> list[tuple[int, int]]:
        """The start and end of each stretch of unclaimed words, across "and" and "of". Those
        after one of `_SECTOR_PREPOSITIONS` alone where another may be a place. A number is one
        where it is a purpose's code."""
        found: list[tuple[int, int]] = []
        ats = range(len(self.tokens))
        for _, run in groupby(ats, lambda at: self.unread[at] or self.folded[at] in {"and", "of"}):
            if not (free := [at for at in run if self.unread[at]]):
                continue
            start, end = free[0], free[-1] + 1
            text = self.text(start, end)
            says = any(map(str.isalpha, text)) or self.index.code_by_code(PURPOSE_SYSTEM, text)
            if says and (self.places_written or self._introduced(start)):
                found.append((start, end))
        return found

    def _codes(self, start: int, end: int) -> frozenset[str]:
        """The purpose codes the words from `start` to `end` are a whole name of, or a short one
        (`short_name`). A number is no name, though "330" is a synonym of 331."""
        text = self.text(start, end)
        named = self._named(text) if re.search(r"[^\W\d]", text) else frozenset()
        return named or self.short_name(start, end)

    def _named(self, text: str) -> frozenset[str]:
        rows = self.index.codes_by_tokens(tokenize(text))
        return frozenset(row.code for row in rows if row.code_system == PURPOSE_SYSTEM and row.code)

    def short_name(self, start: int, end: int) -> frozenset[str]:
        """The one purpose code the word from `start` to `end` is a name of once "sector" follows
        it: 311 for "agricultural", 210 for "transport". Empty for a word that names a code
        alone, one that names of other code systems hold ("financial"), and one beside another
        word that could be part of its name ("capacity building", "trade balance")."""
        if end - start != 1 or fold_word(self.folded[start]) not in purpose_only_words(self.index):
            return frozenset()
        if not (self._parted(start - 1, start) and self._parted(end, end)):
            return frozenset()
        text = self.text(start, end)
        codes = self._named(f"{text} {self.index.declarations[PURPOSE_SYSTEM].plain_name}")
        return codes if len(codes) == 1 and not self._named(text) else frozenset()

    def shortens(self, words: Sequence[str]) -> bool:
        """Whether the query writes `words`, and as a short name (`short_name`) wherever it does."""
        places = self._runs(words)
        return bool(places) and all(self.short_name(*place) for place in places)

    def _parted(self, at: int, between: int) -> bool:
        """Whether the word at `at`, across `between` from a name, is no word of that name: there
        is none, a sign parts them, or it is a plain word, a flow's, or a place's."""
        if not 0 <= at < len(self.tokens) or self._between(between):
            return True
        word = self.folded[at]
        return (
            word in PLAIN_WORDS
            or any(word in folded_words(flow) for flow in self._flows)
            or any(start <= at < end for start, end in self._entity_places)
        )

    def _ends(self, start: int, longest: int) -> Iterator[int]:
        """The ends of the runs from `start` that one name could cover, the longest first."""
        stop = min(len(self.tokens), start + longest)
        cut = (end for end in range(start + 1, stop) if not self._between(end) <= _NAME_SEPARATORS)
        return iter(range(next(cut, stop), start, -1))

    def _introduced(self, start: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands before the word at `start`, across the
        unclaimed words directly before it ("for rural tourism") and "the"."""
        for at in range(start - 1, -1, -1):
            if self._between(at + 1) or self.folded[at] in _SECTOR_PREPOSITIONS:
                return not self._between(at + 1)
            if not (self.unread[at] or self.folded[at] == "the"):
                return False
        return False

    def leads(self, start: int, end: int, measure: tuple[int, int]) -> bool:
        """Whether `measure` stands directly after the words, or ends them ("food aid")."""
        first, last = measure
        return (first == end and not self._between(end)) or (start < first and last == end)

    def _runs(self, words: Sequence[str]) -> list[tuple[int, int]]:
        return [(at, at + len(words)) for at in run_starts(self.folded, words)]

    def _between(self, position: int) -> frozenset[str]:
        """The signs between the word before `position` and the word at it."""
        between = self.query[self.tokens[position - 1].end : self.tokens[position].start]
        return frozenset(between) - {" ", "\t", "\n"}
