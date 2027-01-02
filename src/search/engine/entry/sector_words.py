"""Keep a sector in the query's words where a reader wrote a number for it or left it out.

A reader can fill a part's `purpose` from a sector's name, or post the name in no field. A code the
query neither writes nor names in full is dropped. Words left over go back into the part they are
sure to belong to, or else the part says it did not apply them.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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

SECTOR_PREPOSITIONS = frozenset({"for", "in", "on"})

_CODE_DIGITS = frozenset({SECTOR_DIGITS, 5})

# "in 120" can count, so "in" is left out.
_CODE_PREPOSITIONS = frozenset({"for", "on"})

_COUNT_WORDS = frozenset(
    {
        "of", "top", "bottom", "first", "over", "under", "above", "below", "than", "least", "most",
        "about", "around", "between",
    }
)  # fmt: skip

_COUNTED_FLOWS = frozenset({"grants", "loans", "credits", "commitments", "disbursements"})

_MONEY = frozenset("$€£")

_CODE_WORDS = frozenset({"code", "codes", "purpose", "sector", "sectors", "crs"})

_PURPOSE_CODE_NOUNS = frozenset({"dac", "oecd", "aid", "oda"})

# `class_noun_axis` does not read "partner".
_PARTNERS = frozenset({"partner", "partners"})

_KIND_WORDS = frozenset(
    {
        "project", "projects", "programme", "programmes", "program", "programs", "activity",
        "activities",
    }
)  # fmt: skip

# Purpose names that also name a party ("SADC", "HIPC"), so "aid to SADC" asks for no sector.
_PARTY_NAMES = frozenset(
    tuple(name.split())
    for name in (
        "acp eu", "asean", "ftaa", "sadc", "hipc", "hipc trust fund",
        "heavily indebted poor countries", "undpa", "undpko", "wfp", "world food programme", "wto",
        "world trade organisation", "central bank", "central banks", "commercial bank",
        "commercial banks",
    )
)  # fmt: skip

_SIDE_WORDS = frozenset({"with", "against", "versus", "vs", "compared"})

# Words after a purpose code that count nothing, as "projects" does after "in 140".
_AFTER_CODE_WORDS = (
    FUNCTION_WORDS | _SIDE_WORDS | {"during", "last", "latest", "today", "now"}
) - {"of", "or", "per", "than", "a", "an"}

_NUMBER_SIGNS = frozenset("(,:- ")

_NEXT_PARTY_WORDS = frozenset({"and", "or", "plus", "of", "for", "in", "by"})

_LIST_JOINS = re.compile(r"\s*(?:[,;/&]|\band\b|\bor\b|\s)*\s*", re.IGNORECASE)

_YEAR = re.compile(r"(?:19|20)\d\d")


def with_sector_words(
    words: QuestionWords, parts: Sequence[ParsedPart]
) -> tuple[list[ParsedPart], list[list[str]], list[list[str]]]:
    """`parts` with the purpose codes the question states and the sector their fields leave out,
    then the words each part does not apply, then the names it does not apply where it answers
    with a flow.
    """
    held = _PartWords(words, parts)
    read = [held.read_codes(part) for part in parts]
    gone = [row for _, _, rows in read for row in rows]
    kept = [held.with_names(part, names, lost=gone) for part, names, _ in read]
    lost = [
        [] if held.names_each(rows, part) else rows
        for (_, _, rows), part in zip(read, parts, strict=True)
    ]
    if len(parts) > 1:
        kept, unapplied = _several(kept, lost, held)
        left = [[] for _ in parts] if any(lost) else held.left_after(parts)
    else:
        unread = not parts[0].purpose_codes
        named = bool(read[0][1])
        kept = [_lone(kept[0], lost=bool(lost[0]), named=named, unread=unread, words=held)]
        unapplied, left = [[]], held.left_after(parts) if kept[0] == parts[0] else [[]]
    coded = _with_unread_codes(kept, unapplied, left, held)
    return [_with_sector_noun(part, held) for part in kept], *coded


def with_written_codes(words: QuestionWords, parts: Sequence[ParsedPart]) -> list[ParsedPart]:
    """`parts` with each purpose code the question states and no part reads, on the aid part it
    stands with that names no sector.

    A number that may be no code, one that could be another part's, or one past the door's cap is
    left to `with_sector_words`, which reports it. A code the query writes for a party becomes an
    entity of its parts. Nothing resolves it, so they are refused by its words and do not answer for
    every party.
    """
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
    (120)"). By name alone "health" stands for a group of codes, and the number says which is
    asked.
    """
    read = list(parts)
    for (start, end), codes in words.numbered.items():
        without = {
            i: stripped
            for i, part in enumerate(read)
            if asks_for_aid(part) and (stripped := _without_name(part, codes)) is not None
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
    """`part` without the sector's name that `codes` number. None where it has no such name, where
    the name already means the one code, or where the measure would ask for no aid ("food aid").
    """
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
    return left if measure and asks_for_aid(left) else None


def _cut_name(text: str, codes: Sequence[str]) -> str:
    words = question_words(text)
    name = next((name for name in words.sector_names() if _numbers_name(words, name, codes)), None)
    if name is None:
        return text
    start, end = name.start, name.end
    beside = [
        words.folded[at] in {*_CODE_WORDS, *codes} or is_kind(words, at)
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
    """The purpose code of each name `text` is made of, by the name as written. Empty where `text`
    has another word or a name that is also a party's. A sector wins over a purpose within it.
    """
    words = question_words(text)
    names = widest(words.names_outside(()), lambda name: True)
    if any(tuple(words.folded[name.start : name.end]) in _PARTY_NAMES for name in names):
        return {}
    named = {at for name in names for at in range(name.start, name.end)}
    if any(at not in named and word != "and" for at, word in enumerate(words.folded)):
        return {}
    return {words.text(name.start, name.end): min(name.codes, key=_width) for name in names}


def _width(code: str) -> tuple[int, str]:
    return len(code), code


def with_sector_for_place(
    words: QuestionWords,
    parts: Sequence[ParsedPart],
    places: Mapping[str, Mapping[str, str]],
    *,
    unlisted: Mapping[str, Mapping[str, str]],
) -> list[ParsedPart]:
    """`parts` without the entities that are really sectors (their text is in `places`, or in
    `unlisted` for an aid part with another recipient), each sector kept as a purpose code or a
    qualifier.
    """
    held = _PartWords(words, parts)
    aid = [held.bare(part, coded=True) for part in parts]

    def named(entity: ParsedEntity, texts: Mapping[str, Mapping[str, str]]) -> Mapping[str, str]:
        free = entity.dcid is None and not entity.excluded
        return texts.get(entity.text, {}) if free else {}

    def sectors_of(part: ParsedPart, asks: bool) -> list[Mapping[str, str]]:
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
    """`unapplied` and `left` with the purpose codes the question writes that no part reads, given
    to the aid parts where there are any.
    """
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
    start: int
    end: int
    codes: frozenset[str]


class _Numbers(NamedTuple):
    """The numbers of one list with the sector's name beside them. `sure` is None where they count
    or are a sum.
    """

    places: list[_Place]
    name: SectorName | None
    sure: bool | None


def _sector_places(
    words: QuestionWords, parts: Sequence[ParsedPart], codes: Iterable[str]
) -> list[_Place]:
    codes = frozenset(codes)
    named = {
        _Place(words.tokens[name.start].start, words.tokens[name.end - 1].end, name.codes & codes)
        for name in words.sector_names(parts)
        if name.codes & codes
    }
    numbers = {
        _Place(*span, frozenset({code})) for code in codes for span in words.code_spans(code)
    }
    return sorted(named | numbers, key=lambda place: place[:2])


class SectorComparison(NamedTuple):
    """The sectors a question compares with each other. Both fields are empty where it compares
    none.
    """

    codes: frozenset[str] = frozenset()
    connectives: frozenset[int] = frozenset()


def compared_sectors(words: QuestionWords, parts: Sequence[ParsedPart]) -> SectorComparison:
    """The sectors of `parts` that the question compares with each other.

    A different sector stands on each side of the word, or the sectors are what "compare" lists. A
    list that is itself one side ("compare GDP with aid for 120 and 110") compares no sectors.
    """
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
            words.folded[i] in PLAIN_WORDS | measures or is_kind(words, i)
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
    return bool({"and", *_SIDE_WORDS} & {*folded_words(text)}) or bool({*",:;&"} & {*text})


def with_compared_apart(
    words: QuestionWords, parts: Sequence[ParsedPart], *, most: int
) -> list[ParsedPart]:
    """`parts` with compared sectors split into one part each, so each has its own answer. A part
    whose measure names a sector stays whole, as all do where the parts would be more than
    `most`.
    """
    apart: list[ParsedPart] = []
    for part in parts:
        if (
            len(part.purpose_codes) < 2
            or question_words(part.variable_text).codes
            or not compared_sectors(words, [part]).codes
        ):
            apart.append(part)
            continue
        places = _sector_places(words, parts, part.purpose_codes)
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
    part: ParsedPart, *, lost: bool, named: bool, unread: bool, words: _PartWords
) -> ParsedPart:
    """The only part, with the sector its fields leave out.

    A sector is a whole purpose name no field claims, after "for", "in" or "on", or, for a
    three-digit code, directly before the measure. A purpose within a sector counts only where a
    code was lost. A part whose codes add nothing to its measure is as posted.
    """
    names = words.names(lambda name: name.sector or (name.placed and lost))
    if (lost or unread) and words.bare(part) and any(name.placed for name in names):
        return _restored(part, names, words)
    bare = (lost or unread) and words.bare(part)
    held = words.unread_names() if bare else []
    parts_of_names = [text for text in held if not question_words(text).codes]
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
    """`parts` with the unclaimed words that are sure to be each part's, and the words each does not
    apply. `lost` are the codes each part lost.

    A stretch of words is a part's where the name of a code it lost has one of them and no other
    part's or stretch's does.
    """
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


def _restored(part: ParsedPart, names: Sequence[SectorName], words: _PartWords) -> ParsedPart:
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
    """`part`, where it asks for aid, with "sector" after each word that names one only with that
    noun: "agricultural aid" becomes "agricultural sector aid".
    """
    if not asks_for_aid(part):
        return part

    def whole(text: str, most: int) -> str:
        own, named = question_words(text), text
        for name in reversed(own.sector_names()):
            alone = name.end == name.start + 1 and own.short_name(name.start)
            if alone and words.shortens(own.folded[name.start : name.end]):
                end = own.tokens[name.end - 1].end
                named = f"{named[:end]} {_shared_noun(own, name) or 'sector'}{named[end:]}"
        return named if len(named) <= most else text

    measure = whole(part.variable_text, PARSED_MAX_VARIABLE_TEXT_CHARS)
    qualifiers = [whole(text, PARSED_MAX_OPERATION_PHRASE_CHARS) for text in part.qualifiers]
    return part.model_copy(update={"variable_text": measure, "qualifiers": qualifiers})


def _shared_noun(words: QuestionWords, name: SectorName) -> str | None:
    """The noun a one-word `name` shares with the next in its list: "development" for "rural" of
    "rural and urban development".
    """
    after = next((other for other in words.sector_names() if other.start == name.end + 1), None)
    if after is None or words.folded[name.end] not in {"and", "or"}:
        return None
    noun = words.folded[after.end - 1]
    whole = f"{words.folded[name.start]} {noun}"
    rows = (
        words.index.code_by_code(PURPOSE_SYSTEM, code)
        for own in question_words(whole).sector_names()
        for code in own.codes
    )
    return noun if any(row is not None and row.label.casefold() == whole for row in rows) else None


def _with_qualifiers(part: ParsedPart, phrases: Sequence[str]) -> ParsedPart:
    """`part` with `phrases` before its qualifiers. `part_caps.within_caps` cuts to the door's cap
    and says so.
    """
    added = dict.fromkeys(phrase[:PARSED_MAX_OPERATION_PHRASE_CHARS] for phrase in phrases)
    qualifiers = [*dict.fromkeys([*added, *part.qualifiers])]
    return part.model_copy(update={"qualifiers": qualifiers}) if added else part


def is_kind(words: QuestionWords, at: int) -> bool:
    noun = words.index.declarations[PURPOSE_SYSTEM].plain_name
    return words.folded[at] in _KIND_WORDS or names_plain_name(words.folded[at], noun)


def asks_for_aid(part: ParsedPart) -> bool:
    measure = part.variable_text
    return any(writes_words(measure, flow) for flow in question_words(measure).flows)


class _PartWords:
    """The words of a question beside `parts`, and which no field claims (`unread`). A correction
    that gives a word to a part claims it.
    """

    def __init__(self, words: QuestionWords, parts: Sequence[ParsedPart]) -> None:
        self.words, self.index = words, words.index
        self.query, self.tokens, self.folded = words.query, words.tokens, words.folded
        self.text = words.text
        self.entities = [folded_words(e.text) for part in parts for e in part.entities or ()]
        self.places = words.entity_places(parts)
        self.written = words.names_outside(self.places)
        self.claimed = {word for text in words.claimed(parts) for word in folded_words(text)}
        self.unread = self._unclaimed(parts)
        # An entity claims its words wherever they stand, but a sector's name only at its place:
        # "health" of "World Health Organization aid for health".
        held = {fold_word(word) for entity in self.entities for word in entity}
        named = {at for name in self.written for at in range(name.start, name.end)}
        for at, word in enumerate(self.folded):
            self.unread[at] &= at in named or fold_word(word) not in held
        self.measures = [run for part in parts for run in self._measure_runs(part)]
        posted = {code for part in parts for code in part.purpose_codes}
        for (start, end), codes in self.numbered.items():
            if posted.issuperset(codes):
                number = next(
                    (n for n in range(end, len(words.tokens)) if self.folded[n] in codes), end
                )
                self.unread[start:number] = [False] * (number - start)
        # An unread word may stand for a place posted under another name, "Canadian" for Canada.
        self.places_written = all(words.runs(entity) for entity in self.entities)

    def _measure_runs(self, part: ParsedPart) -> list[Run]:
        return self.words.runs(folded_words(part.variable_text))

    def unread_names(self) -> list[str]:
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
        """Whether a word of the run is one of purpose names alone, where a sector stands. A number
        is none, though "330" is a synonym of 331.
        """
        stands = self._introduced(start) or any(
            first == end and not self.words.between(end) for first, _ in self.measures
        )
        return stands and any(
            fold_word(word) in purpose_only_words(self.index) and not word.isdigit()
            for word in self.folded[start:end]
        )

    def left_after(self, parts: Sequence[ParsedPart]) -> list[list[str]]:
        """The unclaimed sector names, each given to the part whose measure is last before it.
        Empty lists where any part asks for aid, since such a part says or posts them itself.
        """
        left: list[list[str]] = [[] for _ in parts]
        if any(self.bare(part, coded=True) for part in parts):
            return left
        measures = sorted(
            (end, i) for i, part in enumerate(parts) for _, end in self._measure_runs(part)
        )
        for name in self.names(lambda name: name.placed):
            owner = next((i for end, i in reversed(measures) if end <= name.start), 0)
            left[owner].append(self.text(name.start, name.end))
        return left

    @functools.cached_property
    def _number_lists(self) -> list[_Numbers]:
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
        """Each purpose code written as a number that does not count, with its first place and
        whether it is sure to be a code. Sure ones come first.
        """
        written: dict[str, tuple[_Place, bool]] = {}
        for listed, _, sure in self._number_lists:
            for place in listed if sure is not None else ():
                code = self.query[place.start : place.end]
                if code not in written or (sure and not written[code][1]):
                    written[code] = (place, bool(sure))
        return written

    @functools.cached_property
    def stated_codes(self) -> dict[str, _Place]:
        return {code: place for code, (place, sure) in self.written_codes.items() if sure}

    @functools.cached_property
    def numbered(self) -> dict[Run, list[str]]:
        return {
            (name.start, name.end): [self.query[place.start : place.end] for place in listed]
            for listed, name, _ in self._number_lists
            if name is not None
        }

    def _name_beside(self, listed: Sequence[_Place], *, counts: bool) -> SectorName | None:
        """The sector's name directly before the numbers `listed`, or in brackets after them. Where
        the numbers may be a count ("health 120 projects"), only brackets tell.
        """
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
                    self.folded[i] in own or is_kind(self.words, i) for i in range(name.end, at)
                )
            )

        names = widest(self.written, lambda name: True)
        return next(
            (n for n in names if beside(n) and _numbers_name(self.words, n, codes)),
            None,
        )

    def stated_code(self, text: str) -> str | None:
        """The purpose code `text` is, as a number the query states or a whole name of it written
        where a sector stands. A sector wins over a purpose within it.
        """
        if text in self.stated_codes:
            return text
        folded = folded_words(text)
        named = (
            name.codes
            for name in self.written
            if self.folded[name.start : name.end] == folded
            and (self._listed(name.start) or self._leads(name))
        )
        return min(next(named, ()), key=_width, default=None)

    def beside_aid(self, part: ParsedPart, parts: Sequence[ParsedPart]) -> bool:
        """Whether the measure of `part` is in one list with an aid part's, so a sector after them
        is both's.
        """
        flows = [other for other in parts if self.bare(other, coded=True)]
        return any(
            _LIST_JOINS.fullmatch(self.query, self.tokens[end - 1].end, self.tokens[start].start)
            for flow in flows
            for one, two in ((part, flow), (flow, part))
            for _, end in self._measure_runs(one)
            for start, _ in self._measure_runs(two)
            if end <= start
        )

    def _listed(self, start: int) -> bool:
        named = {at for name in self.written for at in range(name.start, name.end)}
        before = (at for at in range(start - 1, -1, -1) if at not in named)
        at = next((at for at in before if self.folded[at] not in {"and", "the"}), None)
        return at is not None and self.folded[at] in SECTOR_PREPOSITIONS

    def unread_codes(self, parts: Sequence[ParsedPart]) -> dict[str, _Place]:
        if not self.written_codes:
            return {}
        read = {*self.claimed}
        for part in parts:
            read.update(part.purpose_codes, question_words(part.variable_text).codes)
            read.update(word for text in part.qualifiers for word in folded_words(text))
        return {code: at for code, (at, _) in self.written_codes.items() if code not in read}

    def _states_codes(self, start: int, end: int) -> bool | None:
        """Whether the numbers in this span are sure to be purpose codes, or None where they count
        or are a sum.

        Sure directly after "for", "on" or a code word, with nothing, punctuation or a new phrase
        after. "in 120 countries", "the 120 ODA grants" and "top 110" count, and "USD 120" is a sum.
        """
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
        if at == len(self.tokens) or self.folded[at] in _AFTER_CODE_WORDS:
            return True
        between = self.query[self.tokens[at - 1].end : self.tokens[at].start].strip()
        return between[:1] in {*",.;:?!)"}

    def of_another_system(self, code: str) -> str | None:
        """The words with which the query writes `code` as another system's ("recipient code 236").
        None where it also writes the number elsewhere, or a name of the purpose.
        """
        if any(code in name.codes for name in self.written):
            return None
        said = [self._system_words(*span) for span in self.words.code_spans(code)]
        return said[0] if said and all(said) else None

    def _system_words(self, start: int, end: int) -> str | None:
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
            entities = [(a, b) for a, b in self.places if b <= last + 1]
            held = [*entities, *self.measures, *(name[:2] for name in self.written)]
            if self.folded[noun] in own or any(a <= noun < b for a, b in held):
                return None
        elif class_noun_axis(self.folded[noun]) is None:
            return None
        return self.query[self.tokens[noun].start : end]

    def party_codes(self) -> Iterator[tuple[_Place, str | None]]:
        """Each place where the query writes a party's code ("donor with code 5"), with the side of
        a flow the party word is. Years and counts are excluded.
        """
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
        code, or one of part `i` that the code explains.

        A code explains the party in brackets after it, or one before it unless a word makes it a
        separate party ("US aid to recipient code 248").
        """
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
        while at and self.folded[at - 1] == "the":
            at -= 1
        return self.folded[at - 1] if at else None

    def _names_a_code(self, at: int) -> bool:
        """Whether the word at `at` says a purpose code follows. "recipient code" does not."""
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
        if at < 2 or self.folded[at] not in {"code", "codes"} or self.folded[at - 1] != "with":
            return None
        noun = self.folded[at - 2]
        return noun if class_noun_axis(noun) is not None else None

    def owners(self, place: _Place, parts: Sequence[ParsedPart]) -> list[int]:
        """The positions of the parts the words at `place` may stand with: those with the measure
        directly after, else the last before, and every part where the query does not place the
        measures.
        """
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
        claimed = self.words.claimed(parts, entities=False)
        held = {fold_word(word) for text in claimed for word in folded_words(text)}
        return [
            at not in self.words.as_well_as
            and word not in PLAIN_WORDS
            and fold_word(word) not in held
            for at, word in enumerate(self.folded)
        ]

    def with_names(
        self, part: ParsedPart, names: Sequence[SectorName], *, lost: Sequence[CodeRow | None]
    ) -> ParsedPart:
        """`part`, whose kept codes the query writes as `names`, with the words beside each name as
        qualifiers. A name for a group of codes is posted too, so the group is read.

        Each part takes the next place of its name, and a place beside a word of a `lost` code last.
        """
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
        """`part` with the codes the query states, the names it writes for them, and the rows of the
        codes it does not state.

        A name shared by a sector and a purpose within it is the sector's unless the query writes
        the number.
        """
        kept, names, lost = [], [], []
        for code in dict.fromkeys(part.purpose_codes):
            name, written = self.naming(code, part), self.writes(code)
            names += [name] if name else []
            if written:
                kept.append(code)
            elif name is None:
                lost.append(self.index.code_by_code(PURPOSE_SYSTEM, code))
            else:
                sector = code[:SECTOR_DIGITS]
                kept.append(sector if sector in name.codes else code)
        codes = [*dict.fromkeys(kept)]
        return part.model_copy(update={"purpose_codes": codes}), names, lost

    def writes(self, code: str) -> bool:
        return bool(self.words.code_spans(code))

    def groups(self, name: SectorName) -> bool:
        return concept_grouping(PURPOSE_SYSTEM, self.text(name.start, name.end)) is not None

    def naming(self, code: str, part: ParsedPart) -> SectorName | None:
        """The whole name of `code` in the query with a word not in the fields of `part`. A name
        another part's fields hold counts only where no unclaimed name shares a word with it.
        """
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
        return (
            (coded or not part.purpose_codes)
            and asks_for_aid(part)
            and not question_words(part.variable_text).codes
        )

    def shares(self, rows: Sequence[CodeRow | None], span: tuple[int, int]) -> bool:
        unread = [self.folded[at] for at in range(*span) if self.unread[at]]
        return any(row and self.index.words_shared(row.dcid, unread) for row in rows)

    def names_each(self, rows: Sequence[CodeRow | None], part: ParsedPart) -> bool:
        """Whether the part's words name each of `rows` and the query has no other word of that
        name.
        """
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
        free = unread or self.unread
        return widest(
            map(self._standing, self.written),
            lambda name: any(free[name.start : name.end]) and counts(name),
        )

    def _standing(self, name: SectorName) -> SectorName:
        """`name` with how it stands. A purpose within a sector stands only after a preposition."""
        leads = name.sector and self._leads(name)
        return name._replace(placed=leads or self._introduced(name.start), leads=leads)

    def beside(self, name: SectorName) -> list[str]:
        """The unclaimed words directly before and after `name`. None for a name before its measure
        where one may be a place.
        """
        if name.leads and not self.places_written:
            return []
        first, last = self._around(name)
        start, end = name.start, name.end
        while first < start and is_kind(self.words, start - 1):
            start -= 1
        while end < last and is_kind(self.words, end):
            end += 1
        self.unread[start:end] = [False] * (end - start)
        return [self.text(*run) for run in ((first, start), (end, last)) if run[0] < run[1]]

    def _beside_lost(self, name: SectorName, lost: Sequence[CodeRow | None]) -> bool:
        first, last = self._around(name)
        return self.shares(lost, (first, name.start)) or self.shares(lost, (name.end, last))

    def _around(self, name: SectorName) -> tuple[int, int]:
        first, last = name.start, name.end
        while first and self.unread[first - 1] and not self.words.between(first):
            first -= 1
        while last < len(self.tokens) and self.unread[last] and not self.words.between(last):
            last += 1
        return first, last

    def stretches(self) -> list[tuple[int, int]]:
        """Each stretch of unclaimed words, across "and" and "of". Where a word may be a place, only
        those after a sector preposition.
        """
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
        placed = {at for place in self.places for at in range(*place)}
        runs = self.words.runs(words)
        return bool(runs) and all(self.words.short_name(at, placed) for at, _ in runs)

    def _introduced(self, start: int) -> bool:
        for at in range(start - 1, -1, -1):
            if self.words.between(at + 1) or self.folded[at] in SECTOR_PREPOSITIONS:
                return not self.words.between(at + 1)
            if not (self.unread[at] or self.folded[at] == "the"):
                return False
        return False

    def _leads(self, name: SectorName) -> bool:
        return any(
            (first == name.end and not self.words.between(first))
            or (name.start < first and last == name.end)
            for first, last in self.measures
        )
