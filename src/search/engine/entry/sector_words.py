"""Keep a sector in the query's own words where a reader wrote a number for it or left it out.

The parser contract's `purpose` holds the CRS purpose codes the query writes as numbers
(`parser_contract.TargetPart.purpose`). A reader can fill it from a name instead, "Aid to Kenya
for Conflict, Peace & Security" as the measure "aid" with code 152, or read the measure alone
and post the name in no field. A question that lists several purposes is split into them by its
words alone (`_PartWords.lists`), whatever codes the reader posts, and each is asked for or said to
be left out. Of any other, `with_sector_words` keeps a code that the query writes, or whose
whole name it writes, and drops the others. The words a dropped code stood for, or a name in no
field, go back into the part they are sure to belong to, or else the part says it did not apply
them. `with_written_codes` does the same for a code the query writes that the reader left out.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from itertools import groupby, pairwise
from typing import NamedTuple

from dfo_apis.search.models.request import (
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
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_apis.search.scope.axes.sector import concept_grouping
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.parsed_fields import PURPOSE_PHRASE, PURPOSE_SYSTEM, SCALE
from search.engine.entry.question_words import (
    AID_FLOWS,
    PLAIN_WORDS,
    SECTOR_DIGITS,
    QuestionWords,
    Run,
    SectorName,
    question_words,
    widest,
)
from search.engine.purpose_words import purpose_only_words
from search.engine.sector_choices import CHOICE_WORDS, name_words

# The prepositions a sector follows: "aid to Kenya for energy", "ODA in health".
_SECTOR_PREPOSITIONS = frozenset({"for", "in", "on"})

# The digits of a purpose code, a sector's and one within it.
_CODE_DIGITS = frozenset({SECTOR_DIGITS, 5})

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

# The signs that stand between a sector's name and its number: "health (120)", "health, code 120".
_NUMBER_SIGNS = frozenset("(,:- ")

# Words that make what follows them another party, beside those of a side of a flow: "Kenya and
# recipient code 236", "GDP of country code 404".
_NEXT_PARTY_WORDS = frozenset({"and", "or", "plus", "of", "for", "in", "by"})

# What joins the codes of one list: "120, 130 and 140".
_JOIN = r"[,;/&]|\band\b|\bor\b|\bas\s+well\s+as\b"
_LIST_JOINS = re.compile(rf"(?:{_JOIN}|\s)*", re.IGNORECASE)

# What stands between two purposes of one list, the word that compares them too.
_ITEM_JOINS = re.compile(
    rf"{_JOIN}|\b(?:{'|'.join(sorted(COMPARISON_CONNECTIVES))})\b(?:\s+(?:with|to)\b)?",
    re.IGNORECASE,
)

# The signs that end a list.
_LIST_ENDS = frozenset(".:?!()")

_YEAR = re.compile(r"(?:19|20)\d\d")


def with_sector_words(
    words: QuestionWords, parts: Sequence[ParsedPart]
) -> tuple[list[ParsedPart], list[list[str]], list[list[str]]]:
    """`parts`, each with the purpose codes the question states and the sector its fields leave
    out, then the words each part does not apply, then the names it does not apply where it
    answers with a flow (`_PartWords.left_after`).

    A list of purposes is read from the question's words alone, whatever codes the parts post
    (`_with_lists`). Of what it leaves, a code stays where the question writes its number, or a
    whole name of it that the part's fields do not hold (`_PartWords.naming`). The words beside
    that name are the part's qualifiers. `_lone` puts a lost sector back into the only part. Of
    several parts only one that lost a code has other words of the question (`_several`). A code
    the question writes and no part reads is not applied (`_with_unread_codes`)."""
    held = _PartWords(words, parts)
    posted, listed = parts, {}
    if (dealt := _dealt(parts, held)) is not None:
        parts, listed = _with_lists(parts, dealt, held)
    read = [held.read_codes(part) for part in parts]
    gone = [row for _, _, rows in read for row in rows]
    kept = [held.with_names(part, names, lost=gone) for part, names, _ in read]
    lost = [
        [] if held.names_each(rows, part) else rows
        for (_, _, rows), part in zip(read, parts, strict=True)
    ]
    if len(parts) > 1:
        kept, unapplied = _several(kept, lost, held)
        left = [[] for _ in parts] if listed or any(lost) else held.left_after(parts)
    else:
        if not listed:
            unread = not parts[0].purpose_codes
            named = bool(read[0][1])
            kept = [_lone(kept[0], lost=bool(lost[0]), named=named, unread=unread, words=held)]
        unapplied, left = [[]], held.left_after(parts) if kept[0] == posted[0] else [[]]
    unapplied = [
        [*dict.fromkeys(t[:PARSED_MAX_OPERATION_PHRASE_CHARS] for t in (*listed.get(i, ()), *own))]
        for i, own in enumerate(unapplied)
    ]
    _state_unsaid(kept, unapplied, held)
    coded = _with_unread_codes(kept, unapplied, left, held)
    return [_with_sector_noun(part, held) for part in kept], *coded


def with_written_codes(words: QuestionWords, parts: Sequence[ParsedPart]) -> list[ParsedPart]:
    """`parts` with each purpose code that the question states (`_PartWords.stated_codes`) and none
    of them reads on the part it stands with, one that asks for aid and names no sector. A number
    that may be no code, one that could be another part's, or one past the door's cap is left to
    `with_sector_words`, which says so.

    Such a part's qualifier that is a code, or a sector's whole name in the query, is posted as
    the code (`_PartWords.stated_code`). A code that the reader posts for a number of another
    system leaves its part (`_PartWords.of_another_system`). A sector's name that the query writes
    with its number leaves the part for the number (`_with_numbers`). A part of another kind with
    the same qualifier loses it where the query writes it once and not for both ("exports and aid
    for agriculture").

    Each code of a party that `query` writes (`_PartWords.party_codes`) is an entity of the parts it
    stands with, unless one there is the party (`_PartWords.has_party`). Nothing resolves it, so
    they are refused by its words and do not answer for every party."""
    held = _PartWords(words, parts)
    parts = [
        part.model_copy(
            update={
                "purpose_codes": [c for c in part.purpose_codes if not held.of_another_system(c)]
            }
        )
        for part in parts
    ]
    parts = _with_numbers(parts, held)
    read = list(parts)
    takes = [held.bare(part, coded=True) for part in parts]

    def post(i: int, code: str, *, qualifier: str | None = None) -> bool:
        codes = [*dict.fromkeys([*read[i].purpose_codes, code])]
        if not takes[i] or len(codes) > PARSED_MAX_PART_PURPOSE_CODES:
            return False
        qualifiers = [text for text in read[i].qualifiers if text != qualifier]
        read[i] = read[i].model_copy(update={"purpose_codes": codes, "qualifiers": qualifiers})
        return True

    posted = {
        text
        for i, part in enumerate(parts)
        for text in part.qualifiers
        if (code := held.stated_code(text)) and post(i, code, qualifier=text)
    }
    if posted:
        read = [
            part
            if takes[i] or held.beside_aid(part, parts)
            else part.model_copy(
                update={
                    "qualifiers": [
                        text
                        for text in part.qualifiers
                        if text not in posted or len(words.runs(folded_words(text))) > 1
                    ]
                }
            )
            for i, part in enumerate(read)
        ]
    for code, place in held.unread_codes(parts).items():
        if code in held.stated_codes and len(owners := held.owners(place, parts)) == 1:
            post(owners[0], code)
    for place, side in held.party_codes():
        entity = ParsedEntity(text=words.query[place.start : place.end], role_text=side)
        for i in held.owners(place, parts):
            if held.has_party(parts, i, place, side):
                continue
            still_open = [axis for axis in read[i].open_roles or () if axis != side] or None
            entities = [*(read[i].entities or ()), entity]
            read[i] = read[i].model_copy(update={"entities": entities, "open_roles": still_open})
    return read


def _with_numbers(parts: Sequence[ParsedPart], words: _PartWords) -> list[ParsedPart]:
    """`parts` with a purpose code in place of its name where the query writes both ("health
    (120)", `_PartWords.numbered`), in a part that asks for aid. By its name alone "health" stands
    for a group of codes, and the number says which is asked.

    Of several parts with the name, each takes the number of its own place, in the order of the
    query. Where the query writes the name more or fewer times, all take a number that stands at
    each, and else none does."""
    read = list(parts)
    for (start, end), codes in words.numbered.items():
        without = {
            i: stripped
            for i, part in enumerate(read)
            if _asks_for_aid(part) and (stripped := _without_name(part, codes)) is not None
        }
        places = words.words.runs(words.folded[start:end])
        if len(without) > 1 and len(places) == len(without):
            own = [*without][places.index((start, end))]
            without = {own: without[own]}
        elif len(without) > 1 and any(place not in words.numbered for place in places):
            continue
        for i, part in without.items():
            posted = [*dict.fromkeys([*part.purpose_codes, *codes])]
            if len(posted) <= PARSED_MAX_PART_PURPOSE_CODES:
                read[i] = part.model_copy(update={"purpose_codes": posted})
    return read


def _without_name(part: ParsedPart, codes: Sequence[str]) -> ParsedPart | None:
    """`part` without the sector's name that `codes` are the numbers of, in its measure and its
    qualifiers. None where neither has it, where the measure's name has the one code ("energy
    aid (230)"), or where the measure would ask for no aid ("food aid")."""
    if any(
        name.codes == {*codes} and concept_grouping(PURPOSE_SYSTEM, own.text(*name[:2])) is None
        for own in (question_words(part.variable_text),)
        for name in own.sector_names()
    ):
        return None
    measure = _cut_name(part.variable_text, codes)
    qualifiers = [_cut_name(text, codes) for text in part.qualifiers]
    if measure == part.variable_text and qualifiers == part.qualifiers:
        return None
    left = part.model_copy(
        update={"variable_text": measure, "qualifiers": [text for text in qualifiers if text]}
    )
    return left if measure and _asks_for_aid(left) else None


def _cut_name(text: str, codes: Sequence[str]) -> str:
    """`text` without the name of the sector that `codes` are the numbers of, the numbers, and the
    words that say what they are: "aid" of "aid for health (code 120)", and "aid for education" of
    "aid for health and education"."""
    words = question_words(text)
    name = next((name for name in words.sector_names() if _numbers_name(words, name, codes)), None)
    if name is None:
        return text
    start, end = name.start, name.end
    beside = [
        words.folded[at] in {*_CODE_WORDS, *codes} or _is_kind(words, at)
        for at in range(len(words.tokens))
    ]
    while start and beside[start - 1]:
        start -= 1
    while end < len(beside) and beside[end]:
        end += 1
    before, after = [*words.folded[:start]], [*words.folded[end:]]
    if after[:1] in (["and"], ["or"]):
        end += 1
    elif before[-1:] in (["and"], ["or"]):
        start -= 1
    elif not after or after[0] in FUNCTION_WORDS:
        while start and words.folded[start - 1] in FUNCTION_WORDS:
            start -= 1
    left = text[: words.tokens[start - 1].end] if start else ""
    right = text[words.tokens[end].start :] if end < len(words.tokens) else ""
    return f"{left} {right}".strip()


def _numbers_name(words: QuestionWords, name: SectorName, codes: Iterable[str]) -> bool:
    """Whether each of `codes` is one `name` has, one of the group it stands for, or a purpose
    within one of these: 120, 130 and 12220 for "health"."""
    index = words.index
    rows = (index.code_by_code(PURPOSE_SYSTEM, code) for code in name.codes)
    grouping = concept_grouping(PURPOSE_SYSTEM, words.text(name.start, name.end))
    named = {row.dcid for row in rows if row}.union(grouping.codes if grouping else ())
    asked = [index.code_by_code(PURPOSE_SYSTEM, code) for code in codes]
    return all(
        row is not None
        and (row.dcid in named or any(index.code_within(row.dcid, dcid) for dcid in named))
        for row in asked
    )


def sectors_named(text: str) -> dict[str, str]:
    """The purpose code of each name that `text` is made of, by the name as written:
    "Communications", or "Communications and Transport". Empty where `text` has another word, or
    a name that is a party's too (`_PARTY_NAMES`). Of a sector and a purpose within it that share a
    name, the sector's."""
    words = question_words(text)
    names = widest(words.names_outside(()), lambda name: True)
    if any(tuple(words.folded[name.start : name.end]) in _PARTY_NAMES for name in names):
        return {}
    named = {at for name in names for at in range(name.start, name.end)}
    if any(at not in named and word != "and" for at, word in enumerate(words.folded)):
        return {}
    return {words.text(name.start, name.end): min(name.codes, key=_width) for name in names}


def _width(code: str) -> tuple[int, str]:
    """The order in which a sector's code comes before those of the purposes within it."""
    return len(code), code


def with_sector_for_place(
    words: QuestionWords,
    parts: Sequence[ParsedPart],
    places: Mapping[str, Mapping[str, str]],
    *,
    unlisted: Mapping[str, Mapping[str, str]],
) -> list[ParsedPart]:
    """`parts` without their entities whose text is in `places`, or in `unlisted` where the part
    asks for aid and has another recipient, each with the sectors it names (`sectors_named`). A
    sector is a purpose code of each such part that asks for aid and names no sector. Where none
    does, it is a qualifier of each, which applies it or says it does not, as it is of a part
    whose measure is in one list with the aid (`_PartWords.beside_aid`). A part whose measure
    names the sector already has it."""
    held = _PartWords(words, parts)
    aid = [held.bare(part, coded=True) for part in parts]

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

    meant = [sectors_of(part, asks) for part, asks in zip(parts, aid, strict=True)]
    coded = {
        code
        for own, asks in zip(meant, aid, strict=True)
        for sectors in own
        for code in sectors.values()
        if asks
    }
    read = []
    for part, own, asks in zip(parts, meant, aid, strict=True):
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
            beside = held.beside_aid(part, parts)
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
    words: _PartWords,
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


class _Item(NamedTuple):
    """One item of a list of purposes, from its first word to its last: its `name` where it is one
    whole name and says no more, and the `names` in it."""

    start: int
    end: int
    name: SectorName | None
    names: tuple[SectorName, ...]


class _Numbers(NamedTuple):
    """The numbers of one list, with the sector's name beside them (`_PartWords._name_beside`),
    and whether they are sure to be codes, None where they count or are a sum."""

    places: list[_Place]
    name: SectorName | None
    sure: bool | None


def _sector_places(
    words: QuestionWords, parts: Sequence[ParsedPart], codes: Iterable[str]
) -> list[_Place]:
    """Each place where the question writes one of `codes`, in its order."""
    codes = frozenset(codes)
    named = {
        _Place(words.tokens[name.start].start, words.tokens[name.end - 1].end, name.codes & codes)
        for name in (*words.sector_names(parts), *words.choices)
        if name.codes & codes
    }
    numbers = {
        _Place(*span, frozenset({code})) for code in codes for span in words.code_spans(code)
    }
    return sorted(named | numbers, key=lambda place: place[:2])


class SectorComparison(NamedTuple):
    """The sectors a question compares with each other: their `codes`, and the offsets of the
    `connectives` that compare them. Both are empty for a question that compares none."""

    codes: frozenset[str] = frozenset()
    connectives: frozenset[int] = frozenset()


def compared_sectors(words: QuestionWords, parts: Sequence[ParsedPart]) -> SectorComparison:
    """The sectors of `parts`, codes they post or names their measures hold, that the question
    compares with each other.

    A different sector stands on each side of the word ("120 versus 110", "health aid compared
    with education aid"), or the sectors are what "compare" lists ("compare aid to Kenya for 120
    and 110"). Between the two stand only words that join, say an amount, or are the measure's.
    A list that is itself one side ("compare GDP with aid for 120 and 110", "compare aid for 120
    and 110 with 2015") compares no sectors."""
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
    codes = codes.union(*(question_words(part.variable_text).codes for part in parts))
    places = _sector_places(words, parts, codes)

    def between(start: int, end: int) -> list[int]:
        return [i for i, token in enumerate(words.tokens) if start <= token.start < end]

    def joined(start: int, end: int) -> bool:
        return all(
            words.folded[i] in PLAIN_WORDS | measures or _is_kind(words, i)
            for i in between(start, end)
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
        elif words.folded[at] == "compare" and not _joins_sides(
            words.query[token.end : run[0].start]
        ):
            for place in after[1:]:
                if not joined(run[-1].end, place.start):
                    break
                run.append(place)
            rest = [words.folded[i] for i in between(run[-1].end, len(words.query))]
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
    words: QuestionWords, parts: Sequence[ParsedPart], *, most: int
) -> list[ParsedPart]:
    """`parts` with one whose codes the question compares (`compared_sectors`) as a separate part
    for each sector it writes, so each has its own answer. Codes of one name stay together, and
    a code the question does not write stays on the first. Of a list the codes do not match
    (`_dealt`), each purpose has the codes of its own name. A part whose measure names
    a sector of its own stays whole, as all do where the parts would be more than `most`."""
    if not COMPARISON_CONNECTIVES & {*words.folded}:
        return list(parts)
    dealt = _dealt(parts, _PartWords(words, parts)) or {}
    apart: list[ParsedPart] = []
    for i, part in enumerate(parts):
        codes = [
            code
            for item in dealt.get(i, ())
            if item.name is not None
            for code in _codes_of(item.name)
        ] or part.purpose_codes
        if (
            len(codes) < 2
            or question_words(part.variable_text).codes
            or not compared_sectors(words, [part.model_copy(update={"purpose_codes": codes})]).codes
        ):
            apart.append(part)
            continue
        places = _sector_places(words, parts, codes)
        groups: dict[_Place, list[str]] = {}
        unwritten: list[str] = []
        for code in dict.fromkeys(codes):
            place = next((place for place in places if code in place.codes), None)
            (unwritten if place is None else groups.setdefault(place, [])).append(code)
        first, *others = groups.values()
        apart += [
            part.model_copy(update={"purpose_codes": codes, "separate": True})
            for codes in ([*first, *unwritten], *others)
        ]
    return apart if len(apart) <= most else list(parts)


def _lone(
    part: ParsedPart, *, lost: bool, named: bool, unread: bool, words: _PartWords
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
    names = [name for name in words.standing_names() if name.codes and (name.sector or lost)]
    if (lost or unread) and words.bare(part) and any(name.placed for name in names):
        return _restored(part, names, words)
    bare = (lost or unread) and words.bare(part)
    held = words.unread_names() if bare else []
    parts_of_names = [
        text
        for text in held
        if not question_words(text).codes or any(not n.codes for n in question_words(text).choices)
    ]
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
    parts: list[ParsedPart], lost: Sequence[Sequence[CodeRow | None]], words: _PartWords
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
    names = [name for name in words.names() if name.codes]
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


def _codes_of(name: SectorName) -> list[str]:
    """The codes that ask for what `name` does: each of a name of `SECTOR_CHOICES`, and of a
    sector and a purpose within it, the sector's."""
    return sorted(name.codes, key=_width) if name.choice else [min(name.codes, key=_width)]


def _dealt(parts: Sequence[ParsedPart], words: _PartWords) -> dict[int, list[_Item]] | None:
    """The items of the question's list of purposes that each of `parts` asks for, by its
    position. None where there is no such list, or where the codes posted are its purposes'.

    One part that asks for aid has the whole list. Of several alike but for their codes, one
    whose codes are an item's has that item and is as posted, and the others have one item each
    in the order of the query, those that are one name alone where the others are too many.
    Where neither count fits, nothing says whose an item is."""
    if not words.several:
        return None
    aid = [i for i, part in enumerate(parts) if words.bare(part, coded=True)]
    if not aid or not (items := words.list_of(aid[0], parts)):
        return None
    if len(aid) == 1:
        return {aid[0]: items}
    like = [parts[i].model_copy(update={"purpose_codes": []}) for i in aid]
    if any(
        part != like[0] or words.list_of(i, parts) != items
        for i, part in zip(aid, like, strict=True)
    ):
        return None
    free, open_items = [], [*items]
    for i in aid:
        codes = {*parts[i].purpose_codes}
        own = next(
            (item for item in open_items if codes and item.name and codes <= item.name.codes), None
        )
        if own is None:
            free.append(i)
        else:
            open_items.remove(own)
    if len(open_items) != len(free):
        open_items = [item for item in open_items if item.name and item.name.codes]
    if not free or len(open_items) != len(free):
        return None
    return {i: [item] for i, item in zip(free, open_items, strict=True)}


def _with_lists(
    parts: Sequence[ParsedPart], dealt: Mapping[int, Sequence[_Item]], words: _PartWords
) -> tuple[list[ParsedPart], dict[int, list[str]]]:
    """`parts` with the items each is `dealt`, and the words that each part that asks for aid
    does not apply.

    An item that is one whole name is asked for (`_asking_for`). One that says more than a name,
    or can mean several sectors, is not applied, since beside another purpose its words would
    widen what is asked: "education" for "primery education". Where no item is sure, or each is a
    name of `SECTOR_CHOICES`, all are asked for, and the search reads them, asks which sector is
    meant or refuses them. The items that no part is dealt or has the code of, and the other
    unclaimed words, are not applied by each of the parts."""
    every = [item for items in words.several for item in items]
    sure = [item for item in every if item.name and item.name.codes]
    alike = not sure or all(item.name and item.name.choice for item in every)
    whole = {tuple(words.folded[item.start : item.end]) for item in every}
    aid = [i for i, part in enumerate(parts) if words.bare(part, coded=True)]
    kept = {code for i in aid if i not in dealt for code in parts[i].purpose_codes}
    given = [item for items in dealt.values() for item in items]
    own = [item for item in every if item.name and item.name.codes & kept]
    rest = words.claim_lists(
        [item for item in own if item not in given],
        coded=any(parts[i].purpose_codes for i in dealt),
    )
    shared = [words.said(item) for item in every if item not in given and item not in own]

    read, unapplied = [*parts], {i: [*shared, *rest] for i in aid}
    for i, items in dealt.items():
        taken = [
            item
            for item in items
            if alike or item in sure or (len(items) == 1 and item.name is not None)
        ]
        part = parts[i]
        codes = [code for code in part.purpose_codes if words.writes(code)]
        others = [text for text in part.qualifiers if tuple(folded_words(text)) not in whole]
        asked = _asking_for(
            part.model_copy(update={"purpose_codes": codes, "qualifiers": others}), taken, words
        )
        if asked is None:
            taken = []
        else:
            read[i] = asked
        unapplied[i][:0] = [words.said(item) for item in items if item not in taken]
    return read, unapplied


def _asking_for(part: ParsedPart, items: Sequence[_Item], words: _PartWords) -> ParsedPart | None:
    """`part` with each of `items` in its measure, "aid for primary education and basic
    nutrition". A name of `SECTOR_CHOICES` beside a purpose's is posted as its codes, since the
    search reads the names of that table alone. None where a field has no room for them."""
    named = [item for item in items if not (item.name and item.name.choice and item.name.codes)]
    named = named or items
    codes = [
        *part.purpose_codes,
        *(
            code
            for item in items
            if item not in named and item.name
            for code in _codes_of(item.name)
        ),
    ]
    texts = [words.said(item) for item in named]
    measure = part.variable_text
    if len(texts) == 1 and writes_words(texts[0], measure):
        measure = texts[0]
    elif texts:
        measure = f"{measure} for {' and '.join(texts)}"
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS or len(codes) > PARSED_MAX_PART_PURPOSE_CODES:
        return None
    return part.model_copy(
        update={"variable_text": measure, "purpose_codes": [*dict.fromkeys(codes)]}
    )


def _state_unsaid(
    parts: Sequence[ParsedPart], unapplied: Sequence[list[str]], words: _PartWords
) -> None:
    """Add to `unapplied` each purpose of the list that no part has and none says it does not apply,
    on the parts that ask for aid and stand with the list."""
    for items in words.several:
        for item in items:
            own = {*folded_words(words.said(item))}
            said = (
                text
                for part, texts in zip(parts, unapplied, strict=True)
                for text in (part.variable_text, *part.qualifiers, *texts)
            )
            if not item.names or any(own <= {*folded_words(text)} for text in said):
                continue
            if item.name and any(item.name.codes & {*part.purpose_codes} for part in parts):
                continue
            for i in words.owners(words.place(items), parts):
                if _asks_for_aid(parts[i]):
                    unapplied[i].append(words.said(item)[:PARSED_MAX_OPERATION_PHRASE_CHARS])


def _restored(part: ParsedPart, names: Sequence[SectorName], words: _PartWords) -> ParsedPart:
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


def _with_sector_noun(part: ParsedPart, words: _PartWords) -> ParsedPart:
    """`part`, where it asks for aid, with "sector" after each word of its measure and of its
    qualifiers that names one only with that noun (`QuestionWords.short_name`): "agricultural
    aid" is "agricultural sector aid", whose first two words are a name of 311. The word stands
    alone in the question too: "rural" of "rural water supply" is no sector."""
    if not _asks_for_aid(part):
        return part

    def whole(text: str, most: int) -> str:
        own, named = question_words(text), text
        for name in reversed(own.sector_names()):
            alone = name.end == name.start + 1 and own.short_name(name.start)
            if alone and words.shortens(own.folded[name.start : name.end]):
                end = own.tokens[name.end - 1].end
                named = f"{named[:end]} sector{named[end:]}"
        return named if len(named) <= most else text

    measure = whole(part.variable_text, PARSED_MAX_VARIABLE_TEXT_CHARS)
    qualifiers = [whole(text, PARSED_MAX_OPERATION_PHRASE_CHARS) for text in part.qualifiers]
    return part.model_copy(update={"variable_text": measure, "qualifiers": qualifiers})


def _with_qualifiers(part: ParsedPart, phrases: Sequence[str]) -> ParsedPart:
    """`part` with `phrases` before its own qualifiers. `part_caps.within_caps` cuts the list to
    the door's cap and says so."""
    added = dict.fromkeys(phrase[:PARSED_MAX_OPERATION_PHRASE_CHARS] for phrase in phrases)
    qualifiers = [*dict.fromkeys([*added, *part.qualifiers])]
    return part.model_copy(update={"qualifiers": qualifiers}) if added else part


def _is_kind(words: QuestionWords, at: int) -> bool:
    """Whether the word at `at` says only what kind of thing a name is of: "sector"."""
    noun = words.index.declarations[PURPOSE_SYSTEM].plain_name
    return words.folded[at] in _KIND_WORDS or names_plain_name(words.folded[at], noun)


def _asks_for_aid(part: ParsedPart) -> bool:
    """Whether the part's measure asks for an official flow, by "aid" or a name of its code."""
    measure = part.variable_text
    return any(writes_words(measure, flow) for flow in question_words(measure).flows)


class _PartWords:
    """The words of a question beside `parts`, and which of them no field claims (`unread`). A
    correction that gives a word to a part claims it."""

    def __init__(self, words: QuestionWords, parts: Sequence[ParsedPart]) -> None:
        self.words, self.index = words, words.index
        self.query, self.tokens, self.folded = words.query, words.tokens, words.folded
        self.text = words.text
        self.entities = [folded_words(e.text) for part in parts for e in part.entities or ()]
        self.places = words.entity_places(parts)
        placed = {at for place in self.places for at in range(*place)}
        self.written = sorted(
            [
                *words.names_outside(self.places),
                *(n for n in words.choices if n.start not in placed),
            ],
            key=lambda name: name.start - name.end,
        )
        self.claimed = {word for text in words.claimed(parts) for word in folded_words(text)}
        self.unread = self._unclaimed(parts)
        said = {fold_word(w) for p in parts for text in p.qualifiers for w in folded_words(text)}
        self.qualified = [fold_word(w) in said and w not in PLAIN_WORDS for w in self.folded]
        # An entity claims its words wherever they stand, but for a sector's name outside its own
        # place: "health" of "World Health Organization aid for health".
        held = {fold_word(word) for entity in self.entities for word in entity}
        named = {at for name in self.written for at in range(name.start, name.end)}
        for at, word in enumerate(self.folded):
            self.unread[at] &= at in named or fold_word(word) not in held
        self.measures = [run for part in parts for run in self._measure_runs(part)]
        # A part's code holds the name that the query writes with it, and the words between.
        posted = {code for part in parts for code in part.purpose_codes}
        for (start, end), codes in self.numbered.items():
            if posted.issuperset(codes):
                number = next(
                    (n for n in range(end, len(words.tokens)) if self.folded[n] in codes), end
                )
                self.unread[start:number] = [False] * (number - start)
        # An unread word may stand for a place posted under another name, "Canadian" for Canada.
        self.places_written = all(words.runs(entity) for entity in self.entities)

    @functools.cached_property
    def lists(self) -> list[list[_Item]]:
        """The lists of purposes that the question asks for, as its words alone say: each run of
        items after one of `_SECTOR_PREPOSITIONS` or directly before a measure, with a purpose's
        name in one. A preposition, a place, a measure or another claimed word ends a list, so
        "primary education" is no item of the list that "basic nutrition in primary education"
        opens with, but opens its own.

        A name is the longest at its place, as in `QuestionWords.sector_names`, or one of
        `SECTOR_CHOICES`: "basic drinking water supply" and "sanitation"."""
        after = widest(map(self._standing, self.written), lambda name: True)
        found = [
            items
            for items in self._runs_of_items(after, self._introduces)
            if any(item.names for item in items)
        ]
        held = {at for items in found for item in items for at in range(item.start, item.end)}
        before = widest(map(self._standing, self.written), self._before_measure)
        for items in self._runs_of_items(before, self._precedes_measure):
            names = [name for item in items for name in item.names]
            # One purpose before a measure can be a verb: "which donors lead aid", 32264.
            if items[0].start not in held and (
                len(names) > 1 or any(name.sector for name in names)
            ):
                found.append(items)
        return sorted(found)

    @functools.cached_property
    def several(self) -> list[list[_Item]]:
        """The first of `lists` that names several purposes, and those that say where or on what,
        a preposition alone between them: "basic nutrition in primary education". Empty where the
        question has no such list."""
        if len(self.names(unread=[True] * len(self.tokens))) < 2:
            return []
        for at, items in enumerate(self.lists):
            chain = [items]
            for after in self.lists[at + 1 :]:
                between = self.folded[chain[-1][-1].end : after[0].start]
                if not {*between} <= _SECTOR_PREPOSITIONS | {"the"}:
                    break
                chain.append(after)
            if sum(bool(item.names) for own in chain for item in own) > 1:
                return chain
        return []

    def said(self, item: _Item) -> str:
        """The words of `item`: its name alone, without "sector" or "projects" beside it."""
        return self.text(*(item.name[:2] if item.name else item[:2]))

    def claim_lists(self, kept: Sequence[_Item], *, coded: bool) -> list[str]:
        """Claim the words of `several`, but for the names of `kept`, whose parts claim them
        (`with_names`), and return the unclaimed words beside them. Where no part had a code
        (`coded`) these may be of anything ("for my report"), so only those after one of
        `_SECTOR_PREPOSITIONS` count."""
        before = [*self.unread]
        for items in self.several:
            start, end = items[0].start, items[-1].end
            self.unread[start:end] = [False] * (end - start)
        beside = [self.text(*run) for run in self.stretches() if coded or self._introduced(run[0])]
        for item in kept:
            self.unread[item.start : item.end] = before[item.start : item.end]
        return beside

    def place(self, items: Sequence[_Item]) -> _Place:
        """The characters of `items`."""
        first, last = self.tokens[items[0].start], self.tokens[items[-1].end - 1]
        return _Place(first.start, last.end, frozenset())

    def list_of(self, i: int, parts: Sequence[ParsedPart]) -> list[_Item]:
        """The items of the question's first list where it names several purposes and part `i`
        asks for aid beside them. Empty where the part has a code of each item, which its name
        keeps (`naming`)."""
        part = parts[i]
        if not self.bare(part, coded=True) or i not in self.owners(
            self.place(self.several[0]), parts
        ):
            return []
        codes = {*part.purpose_codes}
        named = [item.name.codes if item.name else frozenset() for item in self.several[0]]
        if len(self.several) == 1 and all(own & codes for own in named):
            return []
        return self.several[0]

    def _runs_of_items(
        self, names: Sequence[SectorName], wanted: Callable[[int, int], bool]
    ) -> Iterator[list[_Item]]:
        """Each run of items, split at `_ITEM_JOINS`, whose first word and end are `wanted`."""
        inside = {at for name in names for at in range(name.start, name.end)}
        joining = {
            at
            for join in _ITEM_JOINS.finditer(self.query)
            for at, token in enumerate(self.tokens)
            if token.start < join.end() and join.start() < token.end
        } - inside
        placed = {at for place in self.places for at in range(*place)}
        kind = {at for at in range(len(self.tokens)) if _is_kind(self.words, at)} - inside
        filler = {at for at, word in enumerate(self.folded) if word in {"the", "of"}} - inside
        ends = [
            at not in inside
            and at not in joining | kind | filler
            and (at in placed or not (self.unread[at] or self.qualified[at]))
            for at in range(len(self.tokens))
        ]
        # A sign between two words that no name spans.
        within = {at for name in names for at in range(name.start + 1, name.end)}
        run: list[int] = []
        for at in range(len(self.tokens) + 1):
            stop = at == len(self.tokens) or ends[at]
            if run and (stop or (at not in within and self.words.between(at) & _LIST_ENDS)):
                yield from self._items(run, names, joining, kind | filler, wanted)
                run = []
            if not stop:
                run.append(at)

    def _items(
        self,
        run: Sequence[int],
        names: Sequence[SectorName],
        joining: Set[int],
        plain: Set[int],
        wanted: Callable[[int, int], bool],
    ) -> Iterator[list[_Item]]:
        """The items of the words of `run`, where it is `wanted`. `plain` words say nothing of an
        item at its edges."""
        within = {at for name in names for at in range(name.start + 1, name.end)}
        stretches: list[list[int]] = [[]]
        for at in run:
            signs = frozenset() if at in within or at == run[0] else self.words.between(at)
            if at in joining or signs & {*",;/&"}:
                stretches.append([])
            if at not in joining:
                stretches[-1].append(at)
        items = []
        for ats in stretches:
            while ats and ats[0] in plain:
                ats = ats[1:]
            while ats and ats[-1] in plain:
                ats = ats[:-1]
            if not ats:
                continue
            own = [name for name in names if ats[0] <= name.start < ats[-1] + 1]
            covered = {at for name in own for at in range(name.start, name.end)}
            more = [at for at in ats if at not in covered | plain and self.unread[at]]
            if not self.places_written and not self._introduces(run[0], 0):
                # Words before the first name may be a place under another name.
                more = [at for at in more if own and at > own[0].start]
            sole = own[0] if len(own) == 1 and not more else None
            items.append(_Item(ats[0], ats[-1] + 1, sole, tuple(own)))
        if items and wanted(run[0], run[-1] + 1):
            yield items

    def _introduces(self, start: int, end: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands directly before the word at `start`."""
        return (
            start > 0
            and self.folded[start - 1] in _SECTOR_PREPOSITIONS
            and not self.words.between(start)
        )

    def _precedes_measure(self, start: int, end: int) -> bool:
        """Whether a measure stands directly after the words that end before `end`, or ends
        them ("food aid")."""
        return any(
            (first == end and not self.words.between(first)) or start < first < last == end
            for first, last in self.measures
        )

    def _before_measure(self, name: SectorName) -> bool:
        """Whether `name` can be an item of a list before a measure: a sector's, or a purpose's
        that neither holds the measure ("emergency food aid") nor ends within a sector's name
        ("basic drinking water supply" of "basic drinking water supply and sanitation aid")."""
        return name.sector or not (
            any(name.start < first and last == name.end for first, last in self.measures)
            or any(o.sector and name.start < o.start < name.end < o.end for o in self.written)
        )

    def standing_names(self) -> list[SectorName]:
        """The `names` that stand where a sector does: a sector's, and a purpose's after a
        preposition, or directly before the measure where a sector's name is in it, which it
        hides: "education" in "primary education aid"."""

        def stands(name: SectorName) -> bool:
            return (
                name.sector
                or name.placed
                or (
                    self._precedes_measure(name.start, name.end)
                    and self._before_measure(name)
                    and any(
                        o.sector and name.start <= o.start and o.end <= name.end
                        for o in self.written
                    )
                )
            )

        return self.names(stands)

    def _measure_runs(self, part: ParsedPart) -> list[Run]:
        return self.words.runs(folded_words(part.variable_text))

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
            first == end and not self.words.between(end) for first, _ in self.measures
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
            (end, i) for i, part in enumerate(parts) for _, end in self._measure_runs(part)
        )
        for name in self.names(lambda name: name.placed and bool(name.codes)):
            owner = next((i for end, i in reversed(measures) if end <= name.start), 0)
            left[owner].append(self.text(name.start, name.end))
        return left

    @functools.cached_property
    def _number_lists(self) -> list[_Numbers]:
        """The numbers of purposes' codes that the query writes, those of one list together."""
        numbers = {n for n in re.findall(r"\d+", self.query) if len(n) in _CODE_DIGITS}
        places = sorted(
            _Place(*span, frozenset({code}))
            for code in numbers
            if self.index.code_by_code(PURPOSE_SYSTEM, code)
            for span in self.words.code_spans(code)
        )
        lists: list[list[_Place]] = []
        for place in places:
            if lists and _LIST_JOINS.fullmatch(self.query, lists[-1][-1].end, place.start):
                lists[-1].append(place)
            else:
                lists.append([place])
        found = []
        for listed in lists:
            sure = self._states_codes(listed[0].start, listed[-1].end)
            name = self._name_beside(listed, counts=sure is None)
            found.append(_Numbers(listed, name, sure if name is None else True))
        return found

    @functools.cached_property
    def written_codes(self) -> dict[str, tuple[_Place, bool]]:
        """Each purpose code the query writes as a number that does not count (`_states_codes`),
        with the first such place, and whether it is sure to be a code, as one beside its name is
        (`_name_beside`). A sure one comes first."""
        written: dict[str, tuple[_Place, bool]] = {}
        for listed, _, sure in self._number_lists:
            for place in listed if sure is not None else ():
                code = self.query[place.start : place.end]
                if code not in written or (sure and not written[code][1]):
                    written[code] = (place, bool(sure))
        return written

    @functools.cached_property
    def stated_codes(self) -> dict[str, _Place]:
        """The `written_codes` that are sure to be codes, with their places."""
        return {code: place for code, (place, sure) in self.written_codes.items() if sure}

    @functools.cached_property
    def numbered(self) -> dict[Run, list[str]]:
        """Each sector's name that the query writes with its number (`_name_beside`), and the codes
        that the number or the list of them states."""
        return {
            (name.start, name.end): [self.query[place.start : place.end] for place in listed]
            for listed, name, _ in self._number_lists
            if name is not None
        }

    def _name_beside(self, listed: Sequence[_Place], *, counts: bool) -> SectorName | None:
        """The name of the sector whose numbers are `listed`, directly before them ("health (120)",
        "health aid, code 120") or in brackets after them ("120 (health)"). Where the numbers may be
        a count (`counts`), "health 120 projects", brackets alone tell."""
        start, end = listed[0].start, listed[-1].end
        codes = [self.query[place.start : place.end] for place in listed]
        own = _CODE_WORDS | _PURPOSE_CODE_NOUNS

        def beside(name: SectorName) -> bool:
            first, last = self.tokens[name.start].start, self.tokens[name.end - 1].end
            if last > start:
                return first >= end and self.query[end:first].strip() == "("
            gap = self.query[last:start]
            at = sum(token.end <= start for token in self.tokens)
            signs = re.sub(r"\w+", "", gap)
            return (
                _NUMBER_SIGNS.issuperset(signs)
                and (not counts or "(" in signs)
                and all(
                    self.folded[i] in own or _is_kind(self.words, i) for i in range(name.end, at)
                )
            )

        names = widest(self.written, lambda name: True)
        return next(
            (n for n in names if beside(n) and _numbers_name(self.words, n, codes)),
            None,
        )

    def stated_code(self, text: str) -> str | None:
        """The purpose code `text` is, as a number the query states (`stated_codes`) or a whole
        name of it that the query writes before the measure, or after one of
        `_SECTOR_PREPOSITIONS`, alone or in a list ("for energy and tourism"). Of a sector and a
        purpose within it, the sector's."""
        if text in self.stated_codes:
            return text
        folded = folded_words(text)
        named = (
            item.name.codes
            for items in self.lists
            for item in items
            if item.name and self.folded[item.name.start : item.name.end] == folded
        )
        return min(next(named, ()), key=_width, default=None)

    def beside_aid(self, part: ParsedPart, parts: Sequence[ParsedPart]) -> bool:
        """Whether the measure of `part` is in one list with that of a part that asks for aid, so
        a sector after them is both's."""
        flows = [other for other in parts if self.bare(other, coded=True)]
        return any(
            _LIST_JOINS.fullmatch(self.query, self.tokens[end - 1].end, self.tokens[start].start)
            for flow in flows
            for one, two in ((part, flow), (flow, part))
            for _, end in self._measure_runs(one)
            for start, _ in self._measure_runs(two)
            if end <= start
        )

    def unread_codes(self, parts: Sequence[ParsedPart]) -> dict[str, _Place]:
        """The `written_codes` in no field of `parts`, nor the code of a sector's name in one's
        measure."""
        if not self.written_codes:
            return {}
        read = {*self.claimed}
        for part in parts:
            read.update(part.purpose_codes, question_words(part.variable_text).codes)
            read.update(word for text in part.qualifiers for word in folded_words(text))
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
            for first, stop in (*self.measures, *self.places)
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
        if any(code in name.codes for name in self.written):
            return None
        said = [self._system_words(*span) for span in self.words.code_spans(code)]
        return said[0] if said and all(said) else None

    def _system_words(self, start: int, end: int) -> str | None:
        """The words that make the number from character `start` to `end` another system's."""
        last = sum(token.end <= start for token in self.tokens) - 1
        if last < 0:
            return None
        between = self.query[self.tokens[last].end : start].strip()
        if between == "(":
            placed = any(stop == last + 1 for _, stop in self.places)
            return f"{PURPOSE_PHRASE} {self.query[start:end]}" if placed else None
        noun = last
        if between not in {"", ":"}:
            return None
        if self._noun_with_code(last) is not None:
            noun -= 2
        elif self.folded[last] in {"code", "codes"}:
            noun -= 1
            if noun < 0 or self._names_a_code(last) or self.words.between(last):
                return None
            own = _PURPOSE_CODE_NOUNS | _KIND_WORDS | PLAIN_WORDS
            # An entity with the number in it, "recipient code 236", is what the number names.
            entities = [(a, b) for a, b in self.places if b <= last + 1]
            held = [*entities, *self.measures, *(name[:2] for name in self.written)]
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
        """Whether an entity is the party whose code stands at `place`: one of any part that has the
        code, or one of part `i` that the code explains ("Kenya, recipient code 248").

        A code explains the party in brackets after it. It explains one before it unless a word
        makes it a party of its own ("US aid to recipient code 248"). That party is on the code's
        `side`, by its role or the preposition the query writes before it. Where either has no side,
        only a time or plain words stand between the two ("Kenya in 2020, country code 404")."""
        code = folded_words(self.query[place.start : place.end])
        entities = [folded_words(e.text) for part in parts for e in part.entities or ()]
        if any(run_starts(entity, code) or code[-len(entity) :] == entity for entity in entities):
            return True
        at = sum(token.end <= place.start for token in self.tokens)
        after = sum(token.start < place.end for token in self.tokens)
        lead = self._word_before(at)
        own = lead in _NEXT_PARTY_WORDS or role_axis_for_text(lead) is not None
        side = side or role_axis_for_text(lead)

        def explained(last: int) -> bool:
            return last <= at and all(
                word in PLAIN_WORDS or _YEAR.fullmatch(word) for word in self.folded[last:at]
            )

        for entity in parts[i].entities or ():
            role = role_axis_for_text(entity.role_text)
            runs = self.words.entity_places([parts[i].model_copy(update={"entities": [entity]})])
            if any(first == after and "(" in self.words.between(first) for first, _ in runs):
                return True
            if own:
                continue
            sides = {role, *(role_axis_for_text(self._word_before(first)) for first, _ in runs)}
            sides.discard(None)
            if sides <= {side} if sides and side else any(explained(last) for _, last in runs):
                return True
        return False

    def _word_before(self, at: int) -> str | None:
        """The word before the one at `at`, across "the"."""
        while at and self.folded[at - 1] == "the":
            at -= 1
        return self.folded[at - 1] if at else None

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
            for start, end in self._measure_runs(part)
        ]
        everyone = [*range(len(parts))]
        if len({i for *_, i in measures}) < len(parts):
            return everyone
        if after := [i for start, _, i in measures if self.query[place.end : start].isspace()]:
            return after
        last = max((end for _, end, _ in measures if end <= place.start), default=None)
        return everyone if last is None else [i for _, end, i in measures if end == last]

    def _unclaimed(self, parts: Sequence[ParsedPart]) -> list[bool]:
        """Whether each word is in no field of `parts` but an entity, and could name a sector."""
        claimed = self.words.claimed(parts, entities=False)
        held = {fold_word(word) for text in claimed for word in folded_words(text)}
        return [word not in PLAIN_WORDS and fold_word(word) not in held for word in self.folded]

    def with_names(
        self, part: ParsedPart, names: Sequence[SectorName], *, lost: Sequence[CodeRow | None]
    ) -> ParsedPart:
        """`part`, whose kept codes the query writes as `names`, with the words beside each name
        as its qualifiers. A name that stands for a group of codes, as "health" does, is posted
        too, so the group is read: in a measure that asks for aid in place of the code, else as
        a qualifier. Each part takes the next place of its name, so a sector named for two
        parts is read twice, and one beside a word of a code in `lost` last: of "secondary
        education" and "education", 110 is the second where a part lost 113."""
        for named in names:
            free = sorted(
                place._replace(placed=True)
                for place in self.written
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
        self, part: ParsedPart
    ) -> tuple[ParsedPart, list[SectorName], list[CodeRow | None]]:
        """`part` with the codes the query states, the names the query
        writes for them, and the rows of the codes it does not state.

        A name that a sector and a purpose within it have is the sector's, unless the query writes
        the number: 23110 beside "energy policy" is 231."""
        kept, names, lost = [], [], []
        for code in dict.fromkeys(part.purpose_codes):
            name, written = self.naming(code, part), self.writes(code)
            names += [name] if name else []
            if written:
                kept.append(code)
            elif name is None:
                lost.append(self.index.code_by_code(PURPOSE_SYSTEM, code))
            elif name.choice:
                kept += _codes_of(name)
            else:
                sector = code[:SECTOR_DIGITS]
                kept.append(sector if sector in name.codes else code)
        codes = [*dict.fromkeys(kept)]
        return part.model_copy(update={"purpose_codes": codes}), names, lost

    def writes(self, code: str) -> bool:
        """Whether the query writes `code` as a number."""
        return bool(self.words.code_spans(code))

    def groups(self, name: SectorName) -> bool:
        """Whether `name` stands for a group of codes."""
        return concept_grouping(PURPOSE_SYSTEM, self.text(name.start, name.end)) is not None

    def naming(self, code: str, part: ParsedPart) -> SectorName | None:
        """The whole name of `code` that the query writes, with a word that is not in the
        fields of `part`. A name another part's fields hold counts only where no
        unclaimed name has a word of it: "education" does not beside "education, level
        unspecified". It joins the measure wherever it stands."""
        row = self.index.code_by_code(PURPOSE_SYSTEM, code)
        rival = row and any(
            self.index.words_shared(row.dcid, self.folded[name.start : name.end])
            for name in self.names()
        )
        for name in self.names(unread=self._unclaimed([part])):
            free = any(self.unread[name.start : name.end])
            if code in name.codes and (free or not rival):
                return name._replace(placed=True)
        return None

    def bare(self, part: ParsedPart, *, coded: bool = False) -> bool:
        """Whether the part's measure asks for an official flow, by "aid" or a name of its code,
        and the part names no sector, `coded` where its codes do not count."""
        return (
            (coded or not part.purpose_codes)
            and _asks_for_aid(part)
            and not question_words(part.variable_text).codes
        )

    def shares(self, rows: Sequence[CodeRow | None], span: tuple[int, int]) -> bool:
        """Whether the name of one of `rows` has an unclaimed word of `span`."""
        unread = [self.folded[at] for at in range(*span) if self.unread[at]]
        return any(row and self.index.words_shared(row.dcid, unread) for row in rows)

    def names_each(self, rows: Sequence[CodeRow | None], part: ParsedPart) -> bool:
        """Whether the part's own words name each of `rows`, "health aid" with 120, and the query
        has no other word of that name: "secondary" beside "education aid" with 113."""
        words = set(folded_words(" ".join((part.variable_text, *part.qualifiers))))
        flow = {"aid"}.union(*(self.index.words_shared(code, words) for code in AID_FLOWS))
        own = {word for word in words - PLAIN_WORDS if fold_word(word) not in flow}
        return not self.shares(rows, (0, len(self.tokens))) and all(
            row is not None and self.index.words_shared(row.dcid, own) for row in rows
        )

    def names(
        self,
        counts: Callable[[SectorName], bool] = lambda name: True,
        *,
        unread: Sequence[bool] | None = None,
    ) -> list[SectorName]:
        """The whole purpose names with an unclaimed word, or one of `unread`, that `counts`
        admits, in query order. Of names that share a word the longest stands: "water supply and
        sanitation" over "rural water supply"."""
        free = unread or self.unread
        return widest(
            map(self._standing, self.written),
            lambda name: any(free[name.start : name.end]) and counts(name),
        )

    def _standing(self, name: SectorName) -> SectorName:
        """`name` with how it stands. A purpose within a sector stands after a preposition alone."""
        leads = name.sector and self._leads(name)
        return name._replace(placed=leads or self._introduced(name.start), leads=leads)

    def beside(self, name: SectorName) -> list[str]:
        """The unclaimed words directly before and after `name`: "rural" of "rural water supply
        and sanitation". None for a name before its measure where one of them may be a place."""
        if name.leads and not self.places_written:
            return []
        first, last = self._around(name)
        start, end = name.start, name.end
        while first < start and _is_kind(self.words, start - 1):
            start -= 1
        while end < last and _is_kind(self.words, end):
            end += 1
        self.unread[start:end] = [False] * (end - start)
        return [self.text(*run) for run in ((first, start), (end, last)) if run[0] < run[1]]

    def _beside_lost(self, name: SectorName, lost: Sequence[CodeRow | None]) -> bool:
        """Whether an unclaimed word beside `name` is one of a code's in `lost`."""
        first, last = self._around(name)
        return self.shares(lost, (first, name.start)) or self.shares(lost, (name.end, last))

    def _around(self, name: SectorName) -> tuple[int, int]:
        """`name` with the unclaimed words directly before and after it."""
        first, last = name.start, name.end
        while first and self.unread[first - 1] and not self.words.between(first):
            first -= 1
        while last < len(self.tokens) and self.unread[last] and not self.words.between(last):
            last += 1
        return first, last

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

    def shortens(self, words: Sequence[str]) -> bool:
        """Whether the question writes the one word of `words`, and as a short name
        (`QuestionWords.short_name`) wherever it does."""
        placed = {at for place in self.places for at in range(*place)}
        runs = self.words.runs(words)
        return bool(runs) and all(self.words.short_name(at, placed) for at, _ in runs)

    def _introduced(self, start: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands before the word at `start`, across the
        unclaimed words directly before it ("for rural tourism") and "the"."""
        for at in range(start - 1, -1, -1):
            if self.words.between(at + 1) or self.folded[at] in _SECTOR_PREPOSITIONS:
                return not self.words.between(at + 1)
            if not (self.unread[at] or self.folded[at] == "the"):
                return False
        return False

    def _leads(self, name: SectorName) -> bool:
        """Whether a measure stands directly after `name`, or ends it ("food aid")."""
        return any(
            (first == name.end and not self.words.between(first))
            or (name.start < first and last == name.end)
            for first, last in self.measures
        )
