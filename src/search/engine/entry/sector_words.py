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
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from itertools import chain, groupby, pairwise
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
from dfo_apis.search.reading.words.function_words import (
    COUNT_WORDS,
    FUNCTION_WORDS,
    RATIO_WORDS,
)
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_apis.search.scope.axes.sector import concept_grouping
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import Token
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.parsed_fields import PURPOSE_PHRASE, PURPOSE_SYSTEM, SCALE
from search.engine.entry.question_words import (
    AID_FLOWS,
    CONJUNCTIONS,
    PLAIN_WORDS,
    SECTOR_DIGITS,
    QuestionWords,
    Run,
    SectorName,
    question_words,
    widest,
)
from search.engine.purpose_words import other_name_words, purpose_only_words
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
_LIST_JOINS = re.compile(r"\s*(?:[,;/&]|\band\b|\bor\b|\s)*\s*", re.IGNORECASE)

# Words that introduce the items of a list and are part of none: "both health and education",
# "education, especially primary education".
_LIST_WORDS = frozenset(
    {
        "both", "either", "also", "including", "especially", "particularly", "specifically",
        "namely", "notably", "mainly", "mostly", "primarily", "largely", "chiefly", "only",
        "just", "even", "then", "maybe", "perhaps", "possibly", "overall", "generally",
    }
)  # fmt: skip

# What joins the sectors of one list: "health, education as well as for the energy sector". The
# group is the word that says another item follows, which a comma alone does not.
_SECTOR_JOINS = re.compile(
    r"(?=\s*[,;/&]|\s+(?:and|or|plus|as\s+well)\b)"
    r"\s*[,;/]?\s*((?:and|or|plus|as\s+well\s+as)\s+|&\s*)?(?:(?:for|the|both|also)\s+)*",
    re.IGNORECASE,
)

# The signs between the words of one item: "girls' education", "oil-fired power".
_WITHIN_ITEMS = frozenset("-'\u2019")

# The words between an item and the sector's name whose last words it shares, at most.
_SHARED_REACH = 5

# Words that ask for a figure of what follows them and are part of no sector's name: "the share
# of health".
_FIGURE_WORDS = RATIO_WORDS | COUNT_WORDS

# Words that ask for sectors apart: always, after a sector too, directly before a list ("which of
# health and education"), and of a list that "or" joins ("more aid for energy or tourism").
_APART_WORDS = COMPARISON_CONNECTIVES | {"comparison", "difference", "differences", "gap"}
_EACH_WORDS = frozenset({"separately", "individually", "respectively"})
_CHOOSING_WORDS = frozenset({"which", "rank", "each"})
_WEIGHING_WORDS = frozenset(
    {
        "more", "less", "higher", "lower", "larger", "bigger", "greater", "most", "least",
        "highest", "lowest", "largest", "biggest", "greatest", "smallest",
    }
)  # fmt: skip

# Words of an office that handles aid, and those that say what aid goes through.
_OFFICE_WORDS = frozenset({"ministry", "ministries", "department", "departments"})
_VIA_WORDS = frozenset({"by", "through", "via"})

# The verbs that open a question and put its main verb after the sector.
_AUXILIARIES = frozenset({"did", "does", "do", "is", "are", "was", "were", "has", "have", "had"})

_YEAR = re.compile(r"(?:19|20)\d\d")


def with_sector_words(
    words: QuestionWords, parts: Sequence[ParsedPart]
) -> tuple[list[ParsedPart], list[list[str]], list[list[str]]]:
    """`parts`, each with the purpose codes the question states and the sector its fields leave
    out, then the words each part does not apply, then the names it does not apply where it
    answers with a flow (`_PartWords.left_after`, `_with_listed`).

    The sectors of a list that the reader split or cut are back in the measures first
    (`_with_listed`). A code stays where the question writes its number, or a whole name of it
    that the part's fields do not hold (`_PartWords.naming`). The words beside that name are the
    part's qualifiers. `_lone` puts a lost sector back into the only part. Of several parts only
    one that lost a code has other words of the question (`_several`). A code the question writes
    and no part reads is not applied (`_with_unread_codes`)."""
    parts, missing = _with_listed(words, parts)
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
    # The search reads the question too, and may apply a sector that a part leaves out.
    named = [[*filter(_is_sector, own)] for own in missing]
    beside = [[text for text in own if not _is_sector(text)] for own in missing]
    unapplied = [[*dict.fromkeys(own)] for own in map(chain, unapplied, beside)]
    left = [
        [text for text in dict.fromkeys(chain(own, sectors)) if text not in said]
        for own, sectors, said in zip(left, named, unapplied, strict=True)
    ]
    # A name that no rule above places, "Health" of "the Ministry of Health", is said all the same.
    asks = [i for i, part in enumerate(kept) if _asks_for_aid(part)]
    if asks:
        texts = [*chain(*unapplied, *left)]
        left[asks[-1]] = [*left[asks[-1]], *held.unsaid(kept, texts)]
    coded = _with_unread_codes(kept, unapplied, left, held)
    return [_with_sector_noun(part, held) for part in kept], *coded


def _with_listed(
    words: QuestionWords, parts: Sequence[ParsedPart]
) -> tuple[list[ParsedPart], list[list[str]]]:
    """`parts` with the sectors that `words` list for aid and the reader split off or left out, and
    the items of such a list that each part does not apply.

    A part whose measure is only sectors of the list by their labels takes the flow of one that
    asks for aid for another: "basic nutrition" beside "aid for primary education" is "aid for
    basic nutrition". "Remittances", a synonym of 24050, is a measure of its own. An item in no
    field with a sector's name joins the measure of the last of the parts that are counted
    together, so the search applies it or refuses it by its other words ("primery education").
    A part says that it does not apply any other item, one of a question that compares, one its
    measure has no room for, and the words that it leaves out beside a sector's name ("rural" of
    "rural energy")."""
    read: list[ParsedPart] = [*parts]
    missing: list[list[str]] = [[] for _ in parts]
    if not any(map(_asks_for_aid, parts)):
        return read, missing
    held = _PartWords(words, parts)
    lists = _sector_lists(words, held.places)
    compares = _compares(words, lists)
    if len(parts) == 1 and not compares and held.bare(parts[0], coded=True):
        # One sector beside a code that the question writes is of a list with it: "health and 110".
        coded = any(map(held.writes, parts[0].purpose_codes))
        listed = [items for items in lists if coded or len(items) > 1]
        part = _with_items(parts[0], listed, held)
        if listed:
            alone = held.lacking([*chain(*(run for run in lists if run not in listed))], [part])
            part = _with_qualifiers(part, [*map(held.asked, alone)])
        return [part], missing
    measures = [_measure_sectors(part.variable_text) for part in parts]
    names = widest(held.written, lambda name: True)
    fits = _lists_of_parts(held, lists, measures, names)
    for items, listed in zip(lists, fits, strict=True):
        aid = [i for i in listed if _asks_for_aid(parts[i])]
        if not aid:
            continue
        lacks = held.lacking(items, parts) if len(items) > 1 else []
        for i in aid:
            beside = (held.beside_read(item, parts[i]) for item in items if item not in lacks)
            missing[i] += chain(*beside)
        flow, (start, end) = _flow_of([(parts[i].variable_text, measures[i].span) for i in aid])
        spans = {i: measures[i].span for i in aid}
        for i in listed:
            text = parts[i].variable_text
            measure = f"{flow[:start]}{text}{flow[end:]}"
            if i not in aid and _is_labels(text) and len(measure) <= PARSED_MAX_VARIABLE_TEXT_CHARS:
                read[i] = parts[i].model_copy(update={"variable_text": measure})
                spans[i] = (start, start + len(text))
        # A measure under a name that the question does not write can stand for an item: "GDP
        # growth" for "economic growth", "personal transfers received" for "remittances".
        others = [
            part
            for part in read
            if not _asks_for_aid(part) and not words.runs(folded_words(part.variable_text))
        ]
        # A part that two lists fit may be of either: "to Kenya for health and education and to
        # Uganda for health and energy".
        sure = not compares and not any(
            i in other for i in aid for other in fits if other is not listed
        )
        # And of parts that are not counted together, each has the same sectors, or one alone is
        # asked for the item: "rural health, education and energy".
        groups = _counted_together(read, spans)
        asks = [
            {name for i in group for name in _measure_sectors(read[i].variable_text).items}
            for group in groups
        ]
        sure = sure and all(own == asks[0] for own in asks)
        left = [item for item in lacks if not held.narrowed(item, items, lacks)]
        named, unnamed = [], []
        for item in left:
            text, asked = words.text(*item), held.asked(item)
            after = held.after_said(item)
            if _names_sector(asked) and not others:
                named.append(asked)
                unnamed += [*held.before_said(item), *after]
            elif not others or _names_sector(text):
                unnamed.append(text)
        for group in groups if named else ():
            last, added, end = group[-1], [*named], spans[group[-1]][1]
            for i in group if sure else ():
                own = read[i].variable_text
                exact = held.with_exact(own, items, added)
                if exact is not None and len(exact[0]) <= PARSED_MAX_VARIABLE_TEXT_CHARS:
                    read[i] = read[i].model_copy(update={"variable_text": exact[0]})
                    added = [text for text in added if text not in exact[1]]
                    end += len(exact[0]) - len(own) if i == last else 0
            if not added:
                continue
            measure = _with_sectors(read[last].variable_text, end, added)
            if sure and len(measure) <= PARSED_MAX_VARIABLE_TEXT_CHARS:
                read[last] = read[last].model_copy(update={"variable_text": measure})
            else:
                unnamed += [text for text in added if text not in unnamed]
        for i in aid:
            missing[i] += unnamed
    return read, [[text[:PARSED_MAX_OPERATION_PHRASE_CHARS] for text in own] for own in missing]


def _flow_of(measures: Iterable[tuple[str, Run]]) -> tuple[str, Run]:
    """The first of `measures` that asks for aid outside its list of sectors, whose characters it
    comes with, else "aid for": the flow of "humanitarian aid" is in the sector's name."""
    for measure, (start, end) in measures:
        own = f"{measure[:start]} {measure[end:]}"
        if any(writes_words(own, flow) for flow in question_words(own).flows):
            return measure, (start, end)
    return "aid for ", (len("aid for "), len("aid for "))


def _with_sectors(measure: str, end: int, sectors: Iterable[str]) -> str:
    """`measure` with `sectors` after the character `end` of its own list. "Aid" at the end of a
    sector's name, as in "humanitarian aid", is that of the measure where it follows."""
    listed, rest = " and ".join([measure[:end], *sectors]), measure[end:]
    flow, after = listed.rsplit(" ", 1)[-1], rest.split()[:1]
    return listed + (rest.lstrip()[len(flow) :] if after == [flow.lower()] else rest)


def _compares(words: QuestionWords, lists: Sequence[Sequence[Run]]) -> bool:
    """Whether the question asks for the sectors of `lists` apart: "compare health and education",
    "more aid for energy or tourism". A word of an item is no such word: "higher education"."""
    items = {at for item in chain(*lists) for at in range(*item)}
    # "Most recent", "least developed countries" and "at least" weigh no sector.
    beside = {
        word
        for at, word in enumerate(words.folded)
        if at not in items
        and words.folded[at + 1 : at + 2] not in (["recent"], ["recently"], ["developed"])
        and words.folded[max(at - 1, 0) : at] != ["at"]
    }
    opening = {
        next((w for w in reversed(words.folded[: run[0][0]]) if w not in {"of", "the"}), "")
        for run in lists
        if len(run) > 1
    }
    # "Rank" can stand in the first item, whose words are those before the sector's name.
    opening |= {words.folded[run[0][0]] for run in lists if len(run) > 1}
    if not _CHOOSING_WORDS.isdisjoint(opening) or any(_asks_each(words, run) for run in lists):
        return True
    return not _APART_WORDS.isdisjoint(beside) or (
        not _WEIGHING_WORDS.isdisjoint(beside)
        and any("or" in words.folded[run[0][1] : run[-1][0]] for run in lists)
    )


def _asks_each(words: QuestionWords, items: Sequence[Run]) -> bool:
    """Whether the words after the sectors of `items` ask for each, with no other list, clause or
    comma between: "health and education aid to Kenya separately"."""
    if len(items) < 2:
        return False
    start, end = items[-1]
    at = next((i for i in range(start, len(words.folded)) if words.folded[i] in _EACH_WORDS), None)
    return at is not None and all(
        i < end or (words.folded[i] not in {"and", "or"} and "," not in words.between(i))
        for i in range(start + 1, at + 1)
    )


def _lists_of_parts(
    held: _PartWords,
    lists: Sequence[Sequence[Run]],
    measures: Sequence[_Listed],
    names: Sequence[SectorName],
) -> list[list[int]]:
    """For each of `lists` the positions of the `measures` (`_measure_sectors`) whose sectors are
    all in it. One with just the sectors of another list is of that one alone, where a measure is
    left for this one."""
    words = held.words
    folded = [{tuple(words.folded[slice(*item)]) for item in items} for items in lists]
    found = []
    for items, own in zip(lists, folded, strict=True):
        texts = [*(words.text(*item) for item in items), *map(held.asked, items)]
        apart = _elsewhere(words, items, names)
        written = {fold_word(word) for text in texts for word in folded_words(text)}
        fits = [
            i
            for i, measure in enumerate(measures)
            if measure.names
            and apart.isdisjoint(measure.items)
            and measure.chosen <= written
            and all(any(writes_words(t, name) for t in texts) for name in measure.names)
        ]
        whole = [i for i in fits if measures[i].items == own or measures[i].items not in folded]
        found.append(whole or fits)
    return found


def _elsewhere(
    words: QuestionWords, items: Sequence[Run], names: Iterable[SectorName]
) -> set[tuple[str, ...]]:
    """The folded words of those of `names` that stand outside the list of `items` and are no item
    of it: "education" of "the share of education aid for primary education". A measure with that
    name alone is not of the list."""
    outside = {
        tuple(words.folded[name.start : name.end])
        for name in names
        if not any(start <= name.start < end for start, end in items)
    }
    return outside - {tuple(words.folded[slice(*item)]) for item in items}


def _with_items(part: ParsedPart, lists: Sequence[Sequence[Run]], words: _PartWords) -> ParsedPart:
    """The only `part`, "aid" with no sector, asking for the items of `lists` in place of the codes
    that a reader gave for their names, with those that name no sector as its qualifiers. A code
    that the question writes as a number, or names outside `lists`, stays. So do all of them where
    they are those of every sector's name in `lists`: `with_sector_words` says what stands beside a
    name."""
    items = [*chain(*lists)]
    apart = [
        name
        for name in widest(words.written, lambda name: True)
        if not any(start <= name.start < end for start, end in items)
    ]
    codes = [
        code
        for code in part.purpose_codes
        if words.writes(code) or any(code in name.codes for name in apart)
    ]
    own = part.model_copy(update={"purpose_codes": codes})
    left = words.lacking(items, [part])
    unnamed = [words.text(*item) for item in left if not _names_sector(words.asked(item))]
    if all(words.posted(item, part) for item in items):
        return _with_qualifiers(part, unnamed)
    asked = [item for item in words.lacking(items, [own]) if _names_sector(words.asked(item))]
    # "Aid for sanitation" asks for a sector already, one with two readings.
    chosen = name_words(part.variable_text.partition(" for ")[2]) & CHOICE_WORDS
    join = "and" if chosen else "for"
    measure = f"{part.variable_text} {join} {' and '.join(map(words.asked, asked))}"
    if not asked or len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        return part
    own = own.model_copy(update={"variable_text": measure})
    beside = chain(
        *((*words.before_said(item, whose=True), *words.after_said(item)) for item in asked)
    )
    return _with_qualifiers(own, [*beside, *unnamed])


def _without_joins(text: str) -> list[str]:
    """The folded words of `text` but those that join a list: a measure can write "primary and
    secondary education" for "primary, secondary education"."""
    return [word for word in folded_words(text) if word not in {"and", "or"}]


def _names_sector(text: str) -> bool:
    """Whether `text` has a sector's name, or a name of `SECTOR_CHOICES`, beside any other word:
    "primery education", "hospitals"."""
    return bool(question_words(text).sector_names() or name_words(text) & CHOICE_WORDS)


def _is_sector(text: str) -> bool:
    """Whether `text` is a sector's name, or one of `SECTOR_CHOICES`, and has no other word."""
    words = question_words(text)
    named = {at for name in words.sector_names() for at in range(name.start, name.end)}
    chosen = name_words(text) & CHOICE_WORDS
    return all(at in named or fold_word(word) in chosen for at, word in enumerate(words.folded))


def _counted_together(parts: Sequence[ParsedPart], among: Mapping[int, Run]) -> list[list[int]]:
    """The positions of `among`, each with the characters of the sectors in its measure, in sets
    that the search counts together: the parts that differ in their sectors alone. "Aid to Kenya
    and to Uganda for health" has a set for each country, and "commitments and disbursements for
    health" one for each flow."""
    sets: dict[tuple[str, frozenset[str]], list[int]] = {}
    for i, (start, end) in among.items():
        measure = parts[i].variable_text
        flow = {*folded_words(f"{measure[:start]} {measure[end:]}")} - FUNCTION_WORDS or {"aid"}
        rest = parts[i].model_copy(update={"variable_text": "-"}).model_dump_json()
        sets.setdefault((rest, frozenset(flow)), []).append(i)
    return [*sets.values()]


def _is_labels(text: str) -> bool:
    """Whether `text` is made of sectors' names (`sectors_named`), each the label of its code."""
    named, index = sectors_named(text), get_index()
    rows = {name: index.code_by_code(PURPOSE_SYSTEM, code) for name, code in named.items()}
    return bool(rows) and all(
        row is not None and folded_words(row.label) == folded_words(name)
        for name, row in rows.items()
    )


class _Listed(NamedTuple):
    """The list of sectors in a measure: its characters, the sectors' names in it, the folded
    words of each item, and those of the names of `SECTOR_CHOICES`."""

    span: Run
    names: Sequence[str]
    items: Collection[tuple[str, ...]]
    chosen: frozenset[str]


def _measure_sectors(measure: str) -> _Listed:
    """The list of sectors in `measure`: "primary education" in "aid for primary education"."""
    words = question_words(measure)
    items = next(iter(_sector_lists(words, ())), None)
    if items is None:
        return _Listed((0, 0), [], [], frozenset())
    first, last = items[0][0], items[-1][1]
    span = (words.tokens[first].start, words.tokens[last - 1].end)
    names = [words.text(n.start, n.end) for n in words.sector_names() if first <= n.start < last]
    return _Listed(
        span, names, {tuple(words.folded[slice(*item)]) for item in items}, name_words(measure)
    )


def _of_an_office(words: QuestionWords, item: Run) -> bool:
    """Whether `item` is of an office that handles aid: "the Ministry of Health"."""
    before = next((w for w in reversed(words.folded[: item[0]]) if w not in {"the", "of"}), "")
    return not _OFFICE_WORDS.isdisjoint({before, *words.folded[slice(*item)]})


def _in_giver(words: QuestionWords, item: Run, names: Collection[int]) -> bool:
    """Whether `item` goes on the name of a giver after its "to": "from the Global Fund to Fight
    AIDS". `names` are where a sector's name starts, so "from the World Bank to Energy" has none."""
    start, tokens = item[0], words.tokens
    if start < 2 or start in names or not tokens[start].text[:1].isupper():
        return False
    giver = tokens[start - 2]
    return (
        tokens[start - 1].text == "to"
        and giver.text[:1].isupper()
        and not _is_place(words, giver)
        and any(role_axis_for_text(word) == "origin" for word in words.folded[: start - 2])
    )


def _is_place(words: QuestionWords, token: Token) -> bool:
    """Whether `token` is of a country or region, under any name of it: "French"."""
    return any(place.start <= token.start < place.end for place in words.places)


def _left_out(words: QuestionWords, names: Sequence[SectorName]) -> set[int]:
    """The words from each cue that leaves out one of `names` to the end of the question, or to the
    comma that closes what it leaves out: "excluding energy and tourism", "excluding energy, aid
    for health", "instead of GDP, health aid". A cue within a name is none: "sectors not
    specified"."""
    tokens, folded = words.tokens, words.folded
    named = {at for name in names for at in range(name.start, name.end)}
    flows = {at for run in _flow_runs(words) for at in range(*run)}
    starts = {token.start: at for at, token in enumerate(tokens)}
    found = (words.left_out_by(tokens[name.start].start) for name in names)
    cues = {starts[cue.start()] for cue in found if cue and cue.start() in starts}
    cues |= {start for start, _ in words.runs(["instead", "of"])}

    def asks(at: int, *, opened: bool) -> bool:
        """Whether the words at `at` go on with what the question asks for."""
        if at in flows or not opened or folded[at] not in {*_SECTOR_PREPOSITIONS, "to"}:
            return at in flows
        return at + 1 in named or (at + 1 < len(tokens) and _is_place(words, tokens[at + 1]))

    left = set[int]()
    for cue in cues - named:
        opened = cue == 0 or "," in words.between(cue)
        commas = [at for at in range(cue + 1, len(tokens)) if "," in words.between(at)]
        end = next(
            (
                at
                for at in commas
                if asks(at, opened=opened) or (named | flows).isdisjoint(range(cue, at))
            ),
            len(tokens),
        )
        left.update(range(cue, end))
    return left


def _sector_lists(words: QuestionWords, places: Sequence[Run]) -> list[list[Run]]:
    """The lists of `words` with a sector's name in them, each as the runs of its items.

    An item is a sector's whole name, "agriculture, forestry and fishing", or other words that
    stand together, across "of". A flow, a number, one of `places` and a word that names nothing
    end it. A comma alone does not make other words an item at the end of a list, nor at the start
    of one before the flow: "bar chart" is none in "aid for health, bar chart". A list of givers
    is none: "aid from energy companies and education charities"."""
    names = [
        name
        for name in widest(words.names_outside(places), lambda name: True)
        if tuple(words.folded[name.start : name.end]) not in _PARTY_NAMES
    ]
    starts = {name.start for name in names}
    inside = {at for name in names for at in range(name.start + 1, name.end)}
    plain = PLAIN_WORDS | CONJUNCTIONS | _LIST_WORDS | _FIGURE_WORDS | _VIA_WORDS
    # "Aids" is a word for aid and a sector's name, which it is after another word for aid.
    flows = _flow_runs(words)
    first = min((run[0] for run in flows), default=0)
    flows = [run for run in flows if run[0] == first or not starts.issuperset(range(*run))]
    out = words.as_well_as.union(at for run in (*places, *flows) for at in range(*run))
    out |= {at for at, token in enumerate(words.tokens) if _is_place(words, token)}
    out |= _left_out(words, names) | _before_codes(words, starts | inside)
    items: list[Run] = []
    for at, word in enumerate(words.folded):
        end = items[-1][1] if items else -1
        if end == at and at in inside and at - 1 not in out:
            items[-1] = (items[-1][0], at + 1)
        elif at in out or word.isdigit() or (word in plain and at not in starts):
            continue
        elif (
            end >= 0
            and words.folded[end:at] in ([], ["of"])
            and all(words.between(near) <= _WITHIN_ITEMS for near in range(end, at + 1))
        ):
            items[-1] = (items[-1][0], at + 1)
        else:
            items.append((at, at + 1))
    lists: list[list[tuple[Run, bool]]] = []
    # "Through the Ministry of Health and Education" asks for no sector.
    offices: list[bool] = []
    for item in items:
        end = words.tokens[lists[-1][-1][0][1] - 1].end if lists else len(words.query)
        join = _SECTOR_JOINS.fullmatch(words.query, end, words.tokens[item[0]].start)
        office = _of_an_office(words, item)
        # "The Ministry of Health and for education" asks for one after the office.
        again = join is not None and offices[-1:] == [True] and "for" in folded_words(join[0])
        if office or again or not (lists and join):
            lists.append([])
            offices.append(office)
        lists[-1].append((item, bool(lists[-1] and join and join[1])))
    found = []
    for run, office in zip(lists, offices, strict=True):
        named = [any(a <= name.start < b for name in names) for (a, b), _ in run]
        after_flow = any(end <= run[0][0][0] for _, end in flows)
        follows = [*(linked for _, linked in run[1:]), False]
        sure = [
            at
            for at, (_, linked) in enumerate(run)
            if named[at] or linked or follows[at] or (at == 0 and after_flow)
        ]
        before = (
            w for w in reversed(words.folded[: run[0][0][0]]) if w not in {"the", *_LIST_WORDS}
        )
        giver = role_axis_for_text(next(before, None)) == "origin"
        giver = giver or _in_giver(words, run[0][0], starts)
        if any(named) and not (giver or office):
            listed = (item for item, _ in run[sure[0] : sure[-1] + 1])
            found.append(
                [own for item in listed if (own := _without_kinds(words, item, starts | inside))]
            )
    return found


def _flow_runs(words: QuestionWords) -> list[Run]:
    """The places of the official flows that `words` name."""
    return [run for flow in words.flows for run in words.runs(folded_words(flow))]


def _before_codes(words: QuestionWords, named: Collection[int]) -> set[int]:
    """The words directly before a number that say it is a code, but for those of a sector's name
    (`named`): "purpose code" of "health and purpose code 110"."""
    found = set[int]()
    for at, word in enumerate(words.folded):
        while word.isdigit() and at and at - 1 not in named:
            at -= 1
            if words.folded[at] not in _CODE_WORDS | _PURPOSE_CODE_NOUNS:
                break
            found.add(at)
    return found


def _without_kinds(words: QuestionWords, item: Run, named: Collection[int]) -> Run | None:
    """`item` without the words after it, and before it, that say what kind of thing its name is of
    (`_KIND_WORDS`), but for those of a sector's name (`named`): "health" of "health projects"."""
    start, end = item

    def kind(at: int) -> bool:
        return start < end and words.folded[at] in _KIND_WORDS and at not in named

    while kind(end - 1):
        end -= 1
    while kind(start):
        start += 1
    return (start, end) if start < end else None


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
        for name in words.sector_names(parts)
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
    a code the question does not write stays on the first. A part whose measure names a sector of its
    own stays whole, as all do where the parts would be more than `most`."""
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
        self.qualified = {w for part in parts for q in part.qualifiers for w in folded_words(q)}
        self.written = words.names_outside(self.places)
        self.claimed = {word for text in words.claimed(parts) for word in folded_words(text)}
        self.unread = self._unclaimed(parts)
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

    def lacking(self, items: Sequence[Run], parts: Sequence[ParsedPart]) -> list[Run]:
        """The `items` of a list that no field of `parts` has: none writes the item, and it has a
        sector's name whose code none names or posts, or else an unclaimed word. A name in an item
        that a field writes is that item's: "aid for secondary education" has no "primery
        education"."""
        texts = [self.text(*i) if self._names_in(i) else self.asked(i) for i in items]
        posted = {code for part in parts for code in part.purpose_codes}
        # The name of an entity asks for no sector: "World Health Organization".
        fields = self.words.claimed(parts, entities=False)
        # "&" as "and", as `texts` have it.
        rest = [" ".join(t.replace("&", " and ").split()) for t in fields]
        whole = set[str]()
        # The longest first, so that "multisector education and training" is not "education" too.
        for text in sorted(texts, key=len, reverse=True):
            if any(writes_words(field, text) for field in rest):
                whole.add(text)
                rest = [re.sub(re.escape(text), ";", field, flags=re.IGNORECASE) for field in rest]
        read = posted.union(*(question_words(field).codes for field in rest))

        joined = [_without_joins(field) for field in fields]

        def lacks(start: int, end: int) -> bool:
            names = self._names_in((start, end))
            if not names:
                shared = _without_joins(self.text(start, self._shared_end(end)))
                if len(shared) > end - start and any(run_starts(f, shared) for f in joined):
                    return False
                own = question_words(self.asked((start, end))).codes
                return read.isdisjoint(own) if own else any(self.unread[start:end])
            # "Secondary" of "secondary education", which has no name of its own.
            chosen = name_words(self.text(start, end)) & CHOICE_WORDS
            if any(
                self.unread[at] and fold_word(self.folded[at]) in chosen for at in range(start, end)
            ):
                return True
            return any(read.isdisjoint(name.codes) for name in names)

        return [
            item
            for item, text in zip(items, texts, strict=True)
            if text not in whole and lacks(*item)
        ]

    def with_exact(
        self, measure: str, items: Sequence[Run], asked: Sequence[str]
    ) -> tuple[str, list[str]] | None:
        """`measure` with those of `items` that name a sector within one of its own in place of
        it, and them: "basic health care" for "health", where the question has no such item. One of
        them is in `asked`, which the measure lacks."""
        words = question_words(measure)
        listed = {tuple(self.folded[slice(*item)]) for item in items}
        texts = [self.asked(item) for item in items]
        for start, end in next(iter(_sector_lists(words, ())), []):
            name = words.text(start, end)
            exact = [
                text
                for text in texts
                if writes_words(text, name) and not writes_words(measure, text)
            ]
            if tuple(words.folded[start:end]) not in listed and not {*exact}.isdisjoint(asked):
                before = measure[: words.tokens[start].start]
                after = measure[words.tokens[end - 1].end :]
                return f"{before}{' and '.join(exact)}{after}", exact
        return None

    def _names_in(self, item: Run) -> list[SectorName]:
        """The sectors' names in `item`, the longest of those that share a word."""
        return widest(self.written, lambda name: item[0] <= name.start and name.end <= item[1])

    def _said(self, item: Run) -> Run:
        """The words of `item` that ask for its sector, "rural energy": none after its last name,
        nor those before its first that a reader has as a qualifier, that may say whose aid is
        asked (`_of_the_aid`), or that open the question: "summarise energy and tourism aid"."""
        start, end = item
        chosen = name_words(self.text(*item)) & CHOICE_WORDS
        names = self._names_in(item)
        if not (names or chosen):
            return item
        last = names[-1].end if names else start + 1
        while end > last and fold_word(self.folded[end - 1]) not in chosen:
            end -= 1
        if not names:
            return start, end
        opens = self._leads_aid(item) and PLAIN_WORDS.issuperset(self.folded[:start])
        while start < names[0].start and (
            opens or self.folded[start] in self.qualified or self._of_the_aid(start, item)
        ):
            start += 1
        return start, end

    def asked(self, item: Run) -> str:
        """The words that ask for the sector of `item` (`_said`), with those that it shares with
        the next ones: "primary education" for "primary" of "primary, secondary and higher
        education"."""
        start, end = self._said(item)
        text, at = self.text(start, end), item[1]
        # "Rural" names a sector only before "sector", so "rural and urban development" asks for
        # the purpose with the label "rural development".
        short = end - start == 1 and bool(self.words.short_name(start))
        if _names_sector(text) and not short:
            return text
        end = self._shared_end(at)
        for start in range(at, end):
            whole = f"{text} {self.text(start, end)}"
            if _is_labels(whole) if short else _is_sector(whole):
                return whole
        return text

    def _shared_end(self, at: int) -> int:
        """The end of the first sector's name after `at`, where an item ends, that the item may
        share its last words with: one in reach across "and", "or" or a sign of a list. `at`
        itself where none is."""
        after = next(
            (name for name in widest(self.written, lambda name: True) if name.start >= at), None
        )
        if after is None or after.start > at + _SHARED_REACH:
            return at
        joined = self.folded[at] in {"and", "or"} or not self.words.between(at).isdisjoint(",/&")
        return after.end if joined else at

    def posted(self, item: Run, part: ParsedPart) -> bool:
        """Whether `part` has the code of each sector that `item` names whole. An item without one
        has none to post."""
        if not _names_sector(self.asked(item)):
            return True
        names, chosen = self._names_in(item), name_words(self.text(*item)) & CHOICE_WORDS
        return (
            bool(names)
            and not chosen
            and all(not name.codes.isdisjoint(part.purpose_codes) for name in names)
        )

    def before_said(self, item: Run, *, whose: bool = False) -> list[str]:
        """The words of `item` before those that ask for its sector (`_said`) that no field has,
        unless one may be a place. Those that may say whose aid is asked
        (`_of_the_aid`) count where `whose`."""
        start, end = item[0], self._said(item)[0]
        while start < end and not (
            self.unread[start] and (whose or not self._of_the_aid(start, item))
        ):
            start += 1
        return [self.text(start, end)] if start < end and self.places_written else []

    def after_said(self, item: Run) -> list[str]:
        """The words of `item` after those that ask for its sector (`_said`) that no field has:
        "combined" of "health and education combined"."""
        start, end = self._said(item)[1], item[1]
        while start < end and (_is_kind(self.words, start) or not self.unread[start]):
            start += 1
        return [self.text(start, end)] if start < end else []

    def narrowed(self, item: Run, items: Sequence[Run], lacks: Collection[Run]) -> bool:
        """Whether `items` are this `item` and one within its sector that a field has, not in
        `lacks`, with a comma alone between: "the education sector, primary education only"."""
        if len(items) != 2 or "," not in self.words.between(items[1][0]):
            return False
        beside = [near for near in items if near not in lacks and items[0][1] == items[1][0]]
        within = self.index.code_within

        def rows(run: Run) -> list[CodeRow]:
            codes = {code for name in self._names_in(run) for code in name.codes}
            found = (self.index.code_by_code(PURPOSE_SYSTEM, code) for code in codes)
            return [row for row in found if row is not None]

        return any(
            within(inner.dcid, outer.dcid)
            for near in beside
            for inner in rows(near)
            for outer in rows(item)
        )

    def _leads_aid(self, item: Run) -> bool:
        """Whether no flow stands before `item`: "foreign health" of "foreign health aid"."""
        return all(end > item[0] for _, end in _flow_runs(self.words))

    def _of_the_aid(self, at: int, item: Run) -> bool:
        """Whether the word at `at`, of an `item` before its flow, may say which aid is asked: a
        word of another system's names ("bilateral health aid"), or any where an entity is posted
        under a name that the query does not write ("USAID health aid")."""
        return self._leads_aid(item) and (
            not self.places_written or fold_word(self.folded[at]) in other_name_words(self.index)
        )

    def beside_read(self, item: Run, part: ParsedPart) -> list[str]:
        """The unclaimed words of `item` directly beside a sector's name that the measure of `part`
        has: "rural" of "rural energy" for "aid for energy". None where the part posts a code,
        which `with_sector_words` reads with them. The first word of the question
        says what to do: "summarise health aid"."""
        names = [n for n in self.written if item[0] <= n.start and n.end <= item[1]]
        if part.purpose_codes or not any(
            writes_words(part.variable_text, self.text(name.start, name.end)) for name in names
        ):
            return []
        named = {at for name in names for at in range(name.start, name.end)}
        # A verb after the name narrows nothing: "when did aid for health peak".
        verb = not _AUXILIARIES.isdisjoint(self.folded[: item[0]])
        beside = groupby(
            range(*item),
            lambda at: (
                self.unread[at]
                and at not in named
                and (0 < at < min(named) or (at > min(named) and not verb))
                and self.folded[at] != "please"
                and self.folded[at : at + 2] != ["rather", "than"]
                and not _is_kind(self.words, at)
                and not self._of_the_aid(at, item)
            ),
        )
        runs = [(ats[0], ats[-1] + 1) for free, run in beside if free and (ats := [*run])]
        return [self.text(*run) for run in runs if not named.isdisjoint((run[0] - 1, run[1]))]

    def unsaid(self, parts: Sequence[ParsedPart], said: Sequence[str]) -> list[str]:
        """The sectors' names that the question writes and does not leave out, and that neither a
        field of `parts` nor `said` has, by its words or its code."""
        fields = [*self.words.claimed(parts), *said]
        held = {fold_word(word) for text in fields for word in folded_words(text)}
        read = {code for part in parts for code in part.purpose_codes}
        read = read.union(*(question_words(text).codes for text in fields))
        names = widest(self.written, lambda name: True)
        out = _left_out(self.words, names)
        return [
            self.text(name.start, name.end)
            for name in names
            if name.start not in out
            and tuple(self.folded[name.start : name.end]) not in _PARTY_NAMES
            and name.codes.isdisjoint(read)
            and not held.issuperset(map(fold_word, self.folded[name.start : name.end]))
        ]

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
        for name in self.names(lambda name: name.placed):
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
            name.codes
            for name in self.written
            if self.folded[name.start : name.end] == folded
            and (self._listed(name.start) or self._leads(name))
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

    def _listed(self, start: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands before the word at `start`, across
        purposes' names and what joins them."""
        named = {at for name in self.written for at in range(name.start, name.end)}
        before = (at for at in range(start - 1, -1, -1) if at not in named)
        at = next((at for at in before if self.folded[at] not in {"and", "the"}), None)
        return at is not None and self.folded[at] in _SECTOR_PREPOSITIONS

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
        held = {
            fold_word(own)
            for text in claimed
            for word in folded_words(text)
            for own in (word, re.sub(r"['\u2019]s\Z", "", word))
        }
        return [
            at not in self.words.as_well_as
            and word not in PLAIN_WORDS
            and fold_word(word) not in held
            for at, word in enumerate(self.folded)
        ]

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
