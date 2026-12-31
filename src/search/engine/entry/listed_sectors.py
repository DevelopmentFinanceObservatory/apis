"""Keep every sector of a list that the question asks aid for.

A reader can cut a list, "aid for basic health care" for "aid for basic health care and primary
education", or widen an item of it, "aid for education". `with_listed_sectors` writes the list back
as the question has it, where the rest of the question has no word that could ask for something
else of its sectors. Otherwise the reading stays, and it says which sectors it leaves out. So
neither a comparison, an exclusion nor an organisation's name has a rule of its own here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from dfo_apis.search.models.request import (
    PARSED_MAX_OPERATION_PHRASE_CHARS,
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    ParsedPart,
)
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, NEGATION_CUE
from dfo_apis.search.reading.words.word_runs import folded_words, writes_words
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from search.engine.entry.parsed_fields import PURPOSE_SYSTEM
from search.engine.entry.question_words import (
    CONJUNCTIONS,
    PLAIN_WORDS,
    QuestionWords,
    Run,
    SectorName,
    question_words,
    widest,
)
from search.engine.entry.sector_words import (
    SECTOR_PREPOSITIONS,
    asks_for_aid,
    is_kind,
    sectors_named,
)
from search.engine.purpose_words import purpose_only_words
from search.engine.sector_choices import CHOICE_WORDS, name_words

# What joins the sectors of one list: "health, education as well as for the energy sector".
_JOIN = re.compile(
    r"(?=\s*[,;/&]|\s+(?:and|or|plus|as\s+well)\b)"
    r"\s*[,;/]?\s*(?:(?:and|or|plus|as\s+well\s+as)\s+|&\s*)?(?:(?:for|the|both|also)\s+)*",
    re.IGNORECASE,
)

# Everyday words that can ask for the sectors apart: "compare", "more aid for energy or tourism".
_WEIGHING_WORDS = COMPARISON_CONNECTIVES | {
    "more", "less", "most", "least", "higher", "highest", "than", "with", "against", "but",
}  # fmt: skip

# The words of a question that ask for nothing else of its sectors.
_CLEAR_WORDS = (PLAIN_WORDS | CONJUNCTIONS | {"both", "also", "net", "gross"}) - _WEIGHING_WORDS

_LEAVING_OUT = re.compile(rf"{NEGATION_CUE.pattern}|\binstead\s+of\b", re.IGNORECASE)

# Words that introduce an item and are part of none: "education, especially primary education".
_LEADING_WORDS = frozenset(
    {"both", "also", "including", "especially", "particularly", "specifically", "namely", "mainly"}
)

# The signs between the words of one item: "girls' education", "oil-fired power".
_WITHIN_ITEM = frozenset("-'\u2019")


class _Item(NamedTuple):
    """A sector of a list: its words up to the end of its last name, "energy" of "energy grown",
    the sectors' names in them, whether they have a name of `SECTOR_CHOICES`, and whether no other
    word follows them."""

    start: int
    end: int
    names: tuple[SectorName, ...]
    chosen: bool
    whole: bool


def with_listed_sectors(words: QuestionWords, parts: Sequence[ParsedPart]) -> list[ParsedPart]:
    """`parts` with the sectors of the question's list that they lack, where the question has one
    list and is clear (`_is_clear`).

    The one part for a flow, or the last of several that differ in their sectors alone, takes
    them (`_restored`). A part that is only a sector of the list by its label takes the flow of the
    others: "basic nutrition" beside "aid for primary education"."""
    read = [*parts]
    lists = _lists(words, parts)
    listed = {words.text(item.start, item.end).lower() for items in lists for item in items}
    aid = next((part.variable_text for part in parts if asks_for_aid(part)), None)
    for i, part in enumerate(parts):
        text = part.variable_text
        if aid and not asks_for_aid(part) and text.lower() in listed and _is_label(text):
            read[i] = part.model_copy(update={"variable_text": f"{_flow(aid)} for {text}"})
    asking = [i for i, part in enumerate(read) if asks_for_aid(part)]
    if len(lists) != 1 or not asking or _other_measure(words, read):
        return read
    (items,) = lists
    # `with_sector_words` puts the one sector of a question back.
    several = len(items) > 1 or any(_sectors(read[i].variable_text) for i in asking)
    held = _Fields(words, read)
    if several and any(map(held.lacks, items)) and _is_clear(words, items, read):
        restored = _restored(words, items, [read[i] for i in asking])
        for i, part in zip(asking, restored or (), strict=False):
            read[i] = part
    return read


def sectors_left_out(
    words: QuestionWords, parts: Sequence[ParsedPart], said: Sequence[str]
) -> list[str]:
    """The sectors that the question asks aid for and that no field of `parts` holds, but for
    those in `said`, which are its warnings."""
    if not any(map(asks_for_aid, parts)) or _other_measure(words, parts):
        return []
    held = _Fields(words, parts, said)
    cue = _LEAVING_OUT.search(words.query)
    return [
        words.text(item.start, item.end)[:PARSED_MAX_OPERATION_PHRASE_CHARS]
        for items in _lists(words, parts)
        for item in items
        # "Lead" of "which donors lead health aid" is no sector asked for.
        if (len(items) > 1 or _word_before(words, item) in {*SECTOR_PREPOSITIONS, "and", "or"})
        and held.lacks(item)
        and not _narrows(words, item, [other for other in items if not held.lacks(other)])
        and not (cue and _is_left_out(words, items, item, cue=cue.start()))
    ]


def _other_measure(words: QuestionWords, parts: Sequence[ParsedPart]) -> bool:
    """Whether one of `parts` has a measure under a name that the question does not write, which
    can stand for an item: "GDP growth" for "economic growth"."""
    return any(
        not asks_for_aid(part) and not words.runs(folded_words(part.variable_text))
        for part in parts
    )


def _is_left_out(words: QuestionWords, items: Sequence[_Item], item: _Item, *, cue: int) -> bool:
    """Whether the question leaves out `item`, one of `items`, with the word at the character
    `cue`. The list of "excluding debt relief, aid for health and education" starts after another
    flow."""
    start = items[0].start
    flows = [run for run in _flow_runs(words) if cue < words.tokens[run[0]].start]
    asked = any(end <= start for _, end in flows) and (
        words.folded[start - 1] in SECTOR_PREPOSITIONS or any(end == start for _, end in flows)
    )
    # "Instead of GDP, health and education aid" leaves out what stands before the comma.
    asked |= cue == 0 and any("," in words.between(at) for at in range(1, start + 1))
    return words.tokens[item.end - 1].end > cue and not asked


def _lists(words: QuestionWords, parts: Sequence[ParsedPart]) -> list[list[_Item]]:
    """The lists of sectors in `words`.

    An item is a stretch of words with a sector's name, across "of" and a hyphen, outside the
    flows and the places. One with none of its own shares that of the next: "primary" of "primary
    and secondary education"."""
    places = words.entity_places(parts)
    names = [
        name
        for name in widest(words.names_outside(places), lambda name: True)
        if not PLAIN_WORDS.issuperset(words.folded[name.start : name.end])
    ]
    starts = {name.start for name in names}
    inside = {at for name in names for at in range(name.start + 1, name.end)}
    out = {at for run in (*places, *_flow_runs(words)) for at in range(*run)} | words.as_well_as
    out |= {at for at in range(len(words.tokens)) if _is_place(words, at)}
    runs: list[Run] = []
    for at, word in enumerate(words.folded):
        end = runs[-1][1] if runs else -1
        plain = word in PLAIN_WORDS | CONJUNCTIONS | _LEADING_WORDS or word.isdigit()
        if at in out or (plain and at not in starts | inside):
            continue
        near = 0 <= end <= at and words.folded[end:at] in ([], ["of"])
        if (
            near and all(words.between(i) <= _WITHIN_ITEM for i in range(end, at + 1))
        ) or at in inside:
            runs[-1] = (runs[-1][0], at + 1)
        else:
            runs.append((at, at + 1))
    chains: list[list[Run]] = []
    for run in runs:
        if chains and _joined(words, chains[-1][-1][1], run[0]):
            chains[-1].append(run)
        else:
            chains.append([run])
    lists = [_items(words, chain, names) for chain in chains]
    return [
        items
        for items in lists
        if any(item.names or item.chosen for item in items) and not _gives(words, items[0])
    ]


def _items(words: QuestionWords, runs: Sequence[Run], names: Sequence[SectorName]) -> list[_Item]:
    """The items that `runs`, joined in one list, make up."""
    known = purpose_only_words(words.index)
    items: list[_Item] = []
    shared: int | None = None
    for at, (start, end) in enumerate(runs):
        item = _item(words, start if shared is None else shared, end, names)
        last = at + 1 == len(runs)
        own = item.names or name_words(words.text(start, end)) & CHOICE_WORDS
        if not own and not last and any(fold_word(w) in known for w in words.folded[start:end]):
            shared = item.start
            continue
        # Words that name no sector are an item after "for" or in a list ("tourizm"), and none
        # where a comma alone sets them apart: "for my thesis, health aid", "health, bar chart".
        opens = start == 0 and not last and words.folded[end] == "and"
        if own or (
            (opens or _follows(words, start))
            and not any(map(str.isdigit, words.folded[end : end + 1]))
            and not (last and "," in words.between(start) and words.folded[start - 1] != "and")
        ):
            items.append(item)
        shared = None
    return items


def _gives(words: QuestionWords, item: _Item) -> bool:
    """Whether `item` is who gives: "aid from WFP and WTO", which are sectors' names too."""
    return role_axis_for_text(_word_before(words, item)) == "origin"


def _word_before(words: QuestionWords, item: _Item) -> str:
    """The word before `item` and its "the"."""
    return next((word for word in reversed(words.folded[: item.start]) if word != "the"), "")


def _joined(words: QuestionWords, end: int, start: int) -> bool:
    """Whether what stands between the words before `end` and those from `start` joins a list."""
    query, tokens = words.query, words.tokens
    return _JOIN.fullmatch(query, tokens[end - 1].end, tokens[start].start) is not None


def _follows(words: QuestionWords, start: int) -> bool:
    """Whether the word at `start` stands after "for" or what joins a list."""
    return start > 0 and (
        words.folded[start - 1] in SECTOR_PREPOSITIONS | {"the", "and", "or"}
        or not words.between(start).isdisjoint(",;/&")
    )


def _item(words: QuestionWords, start: int, end: int, names: Sequence[SectorName]) -> _Item:
    own = tuple(name for name in names if start <= name.start < end)
    chosen = name_words(words.text(start, end)) & CHOICE_WORDS
    ends = [name.end for name in own]
    ends += [at + 1 for at in range(start, end) if fold_word(words.folded[at]) in chosen]
    last = max(ends, default=end)
    first = min((name.start for name in own), default=start)
    # A word before the name narrows it after "for" or another item ("rural energy"), and may say
    # anything else elsewhere: "rank health", "the Ministry of Health".
    before = words.folded[start:first]
    if "of" in before or not (_follows(words, start) or (start == 0 and "and" in before)):
        start = first
    return _Item(start, last, own, bool(chosen), all(is_kind(words, at) for at in range(last, end)))


def _flow_runs(words: QuestionWords) -> list[Run]:
    """The places of the official flows that `words` name. "Aids" is a word for aid, and a
    sector's name after another flow."""
    runs = sorted(run for flow in words.flows for run in words.runs(folded_words(flow)))
    return [run for run in runs if run[0] == runs[0][0] or words.folded[run[0]] != "aids"]


def _is_place(words: QuestionWords, at: int) -> bool:
    """Whether the word at `at` is of a country or region, under any name of it: "French"."""
    start = words.tokens[at].start
    return any(place.start <= start < place.end for place in words.places)


def _is_label(text: str) -> bool:
    """Whether `text` is one sector's name, the label of its code. "Remittances", a synonym of
    24050, is a measure of its own."""
    rows = (
        (name, question_words(text).index.code_by_code(PURPOSE_SYSTEM, code))
        for name, code in sectors_named(text).items()
    )
    found = [row is not None and folded_words(row.label) == folded_words(n) for n, row in rows]
    return bool(found) and all(found)


class _Fields:
    """What the fields of `parts` hold of a question's sectors: their words and codes."""

    def __init__(
        self, words: QuestionWords, parts: Sequence[ParsedPart], said: Sequence[str] = ()
    ) -> None:
        self.words, self.said = words, bool(said)
        fields = [*words.claimed(parts, entities=False), *said]
        self.held = {fold_word(word) for text in fields for word in folded_words(text)}
        posted = {code for part in parts for code in part.purpose_codes}
        self.items = {
            tuple(own.folded[item.start : item.end])
            for own in map(question_words, (part.variable_text for part in parts))
            for items in _lists(own, ())
            for item in items
        }
        self.codes = posted.union(*(question_words(text).codes for text in fields))

    def lacks(self, item: _Item) -> bool:
        """Whether no field has `item`: a word of it, or the code of a name in it. "Education" of
        "education, level unspecified" is held where a warning has the other words."""
        words = self.words
        if tuple(words.folded[item.start : item.end]) in self.items:
            return False
        free = {
            at
            for at in range(item.start, item.end)
            if fold_word(words.folded[at]) not in self.held
            and words.folded[at] not in _CLEAR_WORDS
            and not is_kind(words, at)
        }
        named = {at for name in item.names for at in range(name.start, name.end)}
        if not free.issubset(named):
            return True
        if self.said and not free:
            return False
        return any(name.codes.isdisjoint(self.codes) for name in item.names)


def _narrows(words: QuestionWords, item: _Item, items: Sequence[_Item]) -> bool:
    """Whether `item` says which purpose of another of `items` is asked for, within it and with no
    "and" before: "education, especially primary education"."""
    index = words.index
    at = item.start - 1
    if at >= 0 and (words.folded[at] in CONJUNCTIONS or "&" in words.between(item.start)):
        return False

    def rows(names: Iterable[SectorName]) -> list[CodeRow]:
        codes = {code for name in names for code in name.codes}
        found = (index.code_by_code(PURPOSE_SYSTEM, code) for code in codes)
        return [row for row in found if row is not None]

    wider = [
        row.dcid
        for other in items
        if other != item and [name[:2] for name in other.names] == [(other.start, other.end)]
        for row in rows(other.names)
    ]
    own = rows(item.names)
    return bool(own) and all(any(index.code_within(r.dcid, dcid) for dcid in wider) for r in own)


def _is_clear(words: QuestionWords, items: Sequence[_Item], parts: Sequence[ParsedPart]) -> bool:
    """Whether each word of the question is in one of `items`, or is an everyday one, a place, a
    flow, a number, or one that a field other than a qualifier or an operation of `parts` holds."""
    plain = [part.model_copy(update={"qualifiers": [], "operations": []}) for part in parts]
    held = {fold_word(word) for text in words.claimed(plain) for word in folded_words(text)}
    listed = {at for item in items for at in range(item.start, item.end)}
    listed |= {at for run in _flow_runs(words) for at in range(*run)} | words.as_well_as
    known = all(
        (item.whole and (item.names or item.chosen))
        or held.issuperset(map(fold_word, words.folded[item.start : item.end]))
        for item in items
    )
    if (
        not known
        or _LEAVING_OUT.search(words.query)
        or any(_narrows(words, item, items) for item in items)
    ):
        return False
    return all(
        at in listed
        or word in _CLEAR_WORDS
        or word.isdigit()
        or is_kind(words, at)
        or _is_place(words, at)
        or (fold_word(word) in held and word not in _WEIGHING_WORDS)
        for at, word in enumerate(words.folded)
    )


def _restored(
    words: QuestionWords, items: Sequence[_Item], parts: Sequence[ParsedPart]
) -> list[ParsedPart] | None:
    """`parts` with the sectors of `items` that they lack. None where one has a sector that the
    question does not write, where those that differ in more than their sectors ask for different
    ones ("rural health, and education"), or where a measure has no room."""
    items = [item for item in items if item.names or item.chosen]
    texts = [words.text(item.start, item.end) for item in items]
    groups: dict[str, list[int]] = {}
    for i, part in enumerate(parts):
        rest = part.model_copy(update={"variable_text": _flow(part.variable_text)})
        rest = rest.model_copy(update={"purpose_codes": []})
        if not _own_words(part).issubset(map(fold_word, words.folded)) or (
            part.purpose_codes and len(parts) > 1
        ):
            return None
        groups.setdefault(rest.model_dump_json(), []).append(i)
    own = [frozenset().union(*(_own_words(parts[i]) for i in group)) for group in groups.values()]
    if any(asked != own[0] for asked in own):
        return None
    read = [*parts]
    for group in groups.values():
        held = _Fields(words, [parts[i] for i in group])
        last = parts[group[-1]]
        flow = _flow(last.variable_text)
        asked = texts
        if len(group) > 1:
            lacking = [t for t, item in zip(texts, items, strict=True) if held.lacks(item)]
            wide = [*map(_sectors, (parts[i].variable_text for i in group))]
            if not all(any(writes_words(own, text) for text in texts) for own in wide):
                return None
            asked = [_sectors(last.variable_text), *lacking]
        measure = f"{flow} for {' and '.join(asked)}"
        if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
            return None
        codes = [code for code in last.purpose_codes if words.code_spans(code)]
        read[group[-1]] = last.model_copy(update={"variable_text": measure, "purpose_codes": codes})
    return read


def _span(measure: str) -> Run:
    """The characters of the sectors in `measure`, with the "for" before them."""
    words = question_words(measure)
    items = [item for listed in _lists(words, ()) for item in listed]
    if not items:
        return len(measure), len(measure)
    start = items[0].start
    while start and words.folded[start - 1] in SECTOR_PREPOSITIONS | {"the"}:
        start -= 1
    return words.tokens[start].start, words.tokens[items[-1].end - 1].end


def _flow(measure: str) -> str:
    """`measure` without its sectors: "ODA grants" of "ODA grants for health". The flow of
    "humanitarian aid" is in the sector's name."""
    start, end = _span(measure)
    flow = " ".join(f"{measure[:start]} {measure[end:]}".split())
    return flow if any(writes_words(flow, name) for name in question_words(flow).flows) else "aid"


def _sectors(measure: str) -> str:
    """The sectors in `measure`, as it writes them."""
    start, end = _span(measure)
    return measure[start:end].removeprefix("for ")


def _own_words(part: ParsedPart) -> set[str]:
    """The folded words of the sectors in the measure of `part`."""
    words = folded_words(_sectors(part.variable_text))
    return {fold_word(word) for word in words if word not in FUNCTION_WORDS and word != "and"}
