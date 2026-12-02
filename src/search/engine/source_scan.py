"""Find the sources a raw-text query names by scanning it against the source dictionary.

The scan reads the query's words as `normalise_source_text` does: casefolded, with
punctuation read as spaces. At each word it takes the longest dictionary key that starts
there and runs over whole words, then moves past it. A one-word key of at most five
characters is an abbreviation (IDS, CRS, WHO, UN) and matches only where the query writes
it in capitals, so "who" and "un" in running text name nothing.

The extraction's entities and measures decide which hits are sources:

- A hit inside a longer entity name belongs to that name: "CRS" in "Catholic Relief
  Services (CRS)", "World Bank" in "World Bank IDA".
- A hit whose words are a whole measure is that measure: "adolescent birth rate", also a
  dataset's label.
- A hit inside a longer code label the query writes is that code's words: "UN" in "UN
  peacekeeping", a CRS channel.
- A hit that names an organisation (a Source, or a collection such as the DAC) that the
  entity pack does not name, and is an entity or lies inside a measure's words, is a party
  to the flow: "OECD core contributions". A data word just after it ("OECD data on aid") or
  "according to" just before it makes it the source of the numbers.
- A hit the entity pack also names as an organisation (`entity_resolution.pack`) that no
  data word or source cue marks is contested (`SourceHit.contested`), whether or not the
  extraction returned it as an entity: "Ghana debt service to the World Bank", "World Bank
  GNI of Denmark", "World Bank core contributions". The scan reads it as a source, and the
  raw-text door also builds the part's reading with the organisation as an entity, which
  scans the query with the organisation among `parties`. Before the part's pass the data
  decide which readings of each organisation are possible, and where both are, the
  extraction decides: an organisation whose role it states reads as a party, any other
  hit as the source (`region.source_choice.read_organisations`).
- A hit that names a table (a provenance or Dataset: CRS, WEO, IDS, DAC2a, imputed
  multilateral sectors) is a source wherever it stands. A table gives and receives nothing.

A hit read as a source is no entity: an entity every occurrence of whose words a source
covers ("OECD" in "OECD data on education aid") leaves the part's entities
(`SourceScan.source_entities`), so one span gets one reading. An entity whose words also
stand elsewhere as a party stays ("World Bank data on aid from the World Bank").

The scan reads the text with each stretch that asks to leave something out blanked
(`exclusion_read.admit_exclusions`), so every source it finds there is asked for. The
sources a stretch names were read before the blank, by the read that also decides where the
blank ends (`read_source_exclusion`, `LeftOut.sources`): each item of its list whose
left-out words a source covers, so "excluding the CRS, Norway and DAC2a" leaves out the CRS
and DAC2a, "without IMF credit", whose "credit" no source covers, leaves out no IMF, and
"excluding data from the CRS and DAC2a" leaves out both under one cue.

An occurrence of an entity's words inside an occurrence of a longer entity's words belongs
to the longer entity: in "World Bank data on World Bank IDA disbursements" the entity
"World Bank" occurs once, as the source.

Each source qualifies the measures whose words hold its words ("CRS education aid"), else
the measure whose words it directly precedes, else the nearest measure before it ("GDP
from the WEO"), else the nearest after it. A question with one measure gives it every
source, and a source no rule places qualifies every measure.

An organisation the entity pack names and the source dictionary does not ("Global Fund")
is no source. Where no entity covers it, `find_organisations` finds it for the raw-text
door to add as an entity, attached to measures by the same rule.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from code_index.query import CodeIndex
from entity_resolution.pack import is_organisation_name, longest_name_words, written_as_stored
from search.engine.function_words import (
    FUNCTION_WORDS,
    NEGATION_CUE,
    RESTRICTING_PREPOSITIONS,
)
from search.engine.qualifier_match import read_by_vocabulary
from search.engine.source_scope import (
    SourceCollection,
    SourceDictionary,
    match_source_words,
    normalise_source_text,
)
from search.models import _PARSED_MAX_PART_SOURCES, _PARSED_MAX_SOURCE_MENTION_CHARS, SourceMention

if TYPE_CHECKING:
    from search.engine.exclusion_read import LeftOut

_ABBREVIATION_MAX_CHARS = 5
"""The longest one-word key read as an abbreviation, which only capitals match."""

_INCLUSION_CUES: tuple[tuple[str, ...], ...] = (("including",), ("include",), ("includes",))
"""The word runs that, just before a source, ask for it."""

_INCLUSION_WORDS = frozenset(word for cue in _INCLUSION_CUES for word in cue)

_COORDINATORS = frozenset({"and", "or", "nor"})
"""Words that end one item of a stretch's list and start the next."""

_ARTICLES = frozenset({"the", "a", "an", "le", "la", "el"})

_QUANTIFIERS = frozenset({"all", "any"})
"""Words that may stand before a data word and add nothing to what it names: "excluding all
data"."""

_NEGATION_LEADS = frozenset({"neither"})
"""Words that open a negated list and that `function_words.NEGATION_CUE` does not match."""

_FILLER_BEFORE_SOURCE = _ARTICLES | {"from"}
"""Words that may stand between a cue and the source it introduces."""

_SOURCE_CUES: tuple[tuple[str, ...], ...] = (
    ("according", "to"),
    ("as", "reported", "to"),
    ("reported", "to"),
    ("as", "published", "by"),
    ("selon",),
    ("según",),
)
"""The word runs that, just before an organisation, make it the source of the numbers."""

_DATA_WORDS = frozenset(
    {"data", "dataset", "database", "estimates", "figures", "numbers", "series", "statistics"}
)
"""Words that, just after an organisation, make it the source of the numbers."""


_SOURCE_PHRASE_WORDS = frozenset(
    {word for cue in _SOURCE_CUES for word in cue}
    | _FILLER_BEFORE_SOURCE
    | _DATA_WORDS
    | _QUANTIFIERS
    | _INCLUSION_WORDS
)
"""The words a phrase may carry beside a source's own and still only name that source."""


@dataclass(frozen=True, slots=True)
class _Word:
    start: int
    end: int
    text: str
    folded: str


@dataclass(frozen=True, slots=True)
class SourceHit:
    """A source the query names: the text's characters `start` to `end`, its own words for
    the source, whether it asks for the source's numbers or leaves them out, and the
    positions of the measures it qualifies (`targets`). A source a stretch leaves out sits at
    the stretch's blank. `contested` marks an included organisation the entity pack names
    that no data word or source cue marks, which may be a party instead, whether or not an
    entity of the same words covers it."""

    start: int
    end: int
    text: str
    polarity: Literal["include", "exclude"]
    targets: tuple[int, ...]
    contested: bool = False


@dataclass(frozen=True, slots=True)
class OrganisationMention:
    """An organisation the query names that no entity covers and no source key holds: the
    text's characters `start` to `end`, its words, and the positions of the measures it
    qualifies (`targets`)."""

    start: int
    end: int
    text: str
    targets: tuple[int, ...]


def _words(text: str) -> list[_Word]:
    """The words of `text` with their offsets, punctuation read as a space."""
    words: list[_Word] = []
    start: int | None = None
    for index, char in enumerate(f"{text} "):
        separator = char.isspace() or unicodedata.category(char).startswith("P")
        if separator and start is not None:
            piece = text[start:index]
            words.append(_Word(start, index, piece, piece.casefold()))
            start = None
        elif not separator and start is None:
            start = index
    return words


def _folded(text: str) -> tuple[str, ...]:
    return tuple(word.folded for word in _words(text))


def _written_in_capitals(word: str) -> bool:
    """Whether `word`'s letters before any digit are capitals, at least two of them, as in
    "IDS", "UN" and "DAC2a"."""
    head = word
    for index, char in enumerate(word):
        if char.isdigit():
            head = word[:index]
            break
    letters = [char for char in head if char.isalpha()]
    return len(letters) >= 2 and all(char.isupper() for char in letters)


def _key_matches(key: tuple[str, ...], words: Sequence[_Word]) -> bool:
    if tuple(word.folded for word in words) != key:
        return False
    if len(key) == 1 and len(key[0]) <= _ABBREVIATION_MAX_CHARS:
        return _written_in_capitals(words[0].text)
    return True


def _holds(container: Sequence[str], run: Sequence[str]) -> bool:
    """Whether the word run `run` occurs in `container` as whole words."""
    width = len(run)
    return any(
        tuple(container[i : i + width]) == tuple(run) for i in range(len(container) - width + 1)
    )


def _occurrences(phrase: str, words: Sequence[_Word]) -> list[tuple[int, int]]:
    """The character spans where `phrase`'s words occur as whole words in `words`."""
    target = _folded(phrase)
    if not target:
        return []
    width = len(target)
    return [
        (words[i].start, words[i + width - 1].end)
        for i in range(len(words) - width + 1)
        if tuple(word.folded for word in words[i : i + width]) == target
    ]


def _entity_occurrences(
    entity_spans: Sequence[str], words: Sequence[_Word]
) -> dict[str, list[tuple[int, int]]]:
    """Each of `entity_spans`' own occurrences in `words`: those not lying inside an
    occurrence of a longer one, which belong to the longer entity."""
    found = {phrase: _occurrences(phrase, words) for phrase in entity_spans}
    every = [span for spans in found.values() for span in spans]
    return {
        phrase: [
            (s, e)
            for s, e in spans
            if not any(os <= s and e <= oe and oe - os > e - s for os, oe in every)
        ]
        for phrase, spans in found.items()
    }


def _cued(words: Sequence[_Word], index: int, cues: Sequence[tuple[str, ...]]) -> bool:
    """Whether one of `cues` ends just before `words[index]`, or before a run of filler
    words that reaches it. A cue may end in a filler word itself ("apart from")."""
    before = [word.folded for word in words[:index]]
    end = len(before)
    while True:
        if any(len(cue) <= end and tuple(before[end - len(cue) : end]) == cue for cue in cues):
            return True
        if not end or before[end - 1] not in _FILLER_BEFORE_SOURCE:
            return False
        end -= 1


def _names_a_table(dictionary: SourceDictionary, text: str) -> bool:
    """Whether `text` names only provenances and Datasets, which publish numbers and are
    never a party to a flow."""
    named = match_source_words(dictionary, text)
    if isinstance(named, SourceCollection):
        return False
    return bool(named) and all(reference.kind != "source" for reference in named)


def _keys_by_first_word(dictionary: SourceDictionary) -> dict[str, list[tuple[str, ...]]]:
    keys: dict[str, list[tuple[str, ...]]] = {}
    for key in dictionary.keys:
        words = tuple(key.split())
        keys.setdefault(words[0], []).append(words)
    for candidates in keys.values():
        candidates.sort(key=len, reverse=True)
    return keys


def _key_runs(
    words: Sequence[_Word], dictionary: SourceDictionary
) -> list[tuple[int, tuple[str, ...]]]:
    """Each dictionary key `words` write, as the position of its first word and the key: at
    each word the longest key that starts there and runs over whole words, then past it."""
    keys = _keys_by_first_word(dictionary)
    runs: list[tuple[int, tuple[str, ...]]] = []
    cursor = 0
    while cursor < len(words):
        key = next(
            (
                key
                for key in keys.get(words[cursor].folded, ())
                if _key_matches(key, words[cursor : cursor + len(key)])
            ),
            None,
        )
        if key is None:
            cursor += 1
            continue
        runs.append((cursor, key))
        cursor += len(key)
    return runs


def find_source_hits(
    query: str,
    *,
    dictionary: SourceDictionary,
    entity_spans: Sequence[str],
    measures: Sequence[str],
    index: CodeIndex,
    codes: Sequence[tuple[int, int]] | None = None,
    parties: AbstractSet[str] = frozenset(),
) -> list[SourceHit]:
    """The sources `query` names, in query order, read against the extraction's entities
    (`entity_spans`, the query's words for each), its `measures` and the code labels
    `index` reads in it, each with the measures it qualifies, as the module describes. Each
    asks for its source. A hit that would be contested and whose words, normalised
    (`normalise_source_text`), are among `parties` is read as a party and is no source: the
    raw-text door's reading of a contested organisation as a party."""
    words = _words(query)
    codes = code_spans(query, index) if codes is None else codes
    entities = [
        (span, normalise_source_text(phrase))
        for phrase, spans in _entity_occurrences(entity_spans, words).items()
        for span in spans
    ]
    measure_words = [_folded(measure) for measure in measures]
    measure_spans = [next(iter(_occurrences(measure, words)), None) for measure in measures]

    hits: list[SourceHit] = []
    for first, key in _key_runs(words, dictionary):
        after = first + len(key)
        start, end = words[first].start, words[after - 1].end
        text = query[start:end]

        overlapping = [name for (s, e), name in entities if s < end and start < e]
        if any(name != normalise_source_text(text) for name in overlapping):
            continue
        if key in measure_words:
            continue
        if _inside_longer(start, end, codes):
            continue
        contested = False
        if not _names_a_table(dictionary, text):
            data_word = after < len(words) and words[after].folded in _DATA_WORDS
            cued = data_word or _cued(words, first, _SOURCE_CUES)
            contested = not cued and is_organisation_name(text)
            if contested and normalise_source_text(text) in parties:
                continue
            in_measure = any(_holds(held, key) for held in measure_words)
            if (overlapping or in_measure) and not cued and not contested:
                continue
        targets = _attach(key, start, end, measure_words, measure_spans)
        hits.append(SourceHit(start, end, text, "include", targets, contested=contested))
    return hits


def code_spans(query: str, index: CodeIndex) -> list[tuple[int, int]]:
    """The character spans of the code labels `index` reads in `query`. A caller scanning one
    query twice reads them once and passes them on as `codes`."""
    (reading,) = read_by_vocabulary([query], index, vocabularies=())
    return [(span.start, span.end) for span in reading.everywhere.spans]


def _inside_longer(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether the characters `start` to `end` lie inside one of `spans` longer than they are."""
    return any(s <= start and end <= e and e - s > end - start for s, e in spans)


def find_organisations(
    query: str,
    *,
    dictionary: SourceDictionary,
    entity_spans: Sequence[str],
    measures: Sequence[str],
    index: CodeIndex,
    codes: Sequence[tuple[int, int]] | None = None,
) -> list[OrganisationMention]:
    """The organisations `query` names that are no source and no entity, in query order,
    each with the measures it qualifies (`_attach`).

    At each word the longest run of whole words the entity pack stores as an
    organisation's name or alias (`entity_resolution.pack.organisations_named`) is one,
    then the scan moves past it, where the query writes it as a name
    (`_names_an_organisation`). A run is passed over where it overlaps a source key the
    query writes (`_key_runs`) or an entity's words, lies inside a longer code label, or is a
    whole measure: "Global Fund" in "Global Fund disbursements to Kenya" is one, "World
    Bank" is a source key and "IDA" in the entity "World Bank IDA" is that entity's."""
    words = _words(query)
    taken = [
        (words[first].start, words[first + len(key) - 1].end)
        for first, key in _key_runs(words, dictionary)
    ]
    taken += [span for spans in _entity_occurrences(entity_spans, words).values() for span in spans]
    codes = code_spans(query, index) if codes is None else codes
    measure_words = [_folded(measure) for measure in measures]
    measure_spans = [next(iter(_occurrences(measure, words)), None) for measure in measures]
    longest = longest_name_words()

    found: list[OrganisationMention] = []
    cursor = 0
    while cursor < len(words):
        width = next(
            (
                width
                for width in range(min(longest, len(words) - cursor), 0, -1)
                if _names_an_organisation(query, words[cursor : cursor + width])
            ),
            0,
        )
        if not width:
            cursor += 1
            continue
        run = words[cursor : cursor + width]
        cursor += width
        start, end = run[0].start, run[-1].end
        key = tuple(word.folded for word in run)
        if (
            any(s < end and start < e for s, e in taken)
            or _inside_longer(start, end, codes)
            or key in measure_words
        ):
            continue
        targets = _attach(key, start, end, measure_words, measure_spans)
        found.append(OrganisationMention(start, end, query[start:end], targets))
    return found


def _names_an_organisation(query: str, run: Sequence[_Word]) -> bool:
    """Whether the words `run` of `query` are an organisation's name in the entity pack,
    written as a name. A one-word name of at most five characters is an acronym and must be
    written in capitals ("WHO", "IFC") or, capital first, as a word of a name the pack
    stores for it ("Gavi", "AfDB", "IsDB"; `entity_resolution.pack.written_as_stored`).
    Any other run must start and end with a capital ("Global Fund", "International Finance
    Corporation"), so a generic phrase the pack holds as an alias, as "international
    finance" or "multilateral fund", names nothing. A name written in lower case reaches
    the part only as an entity the extraction returns. The scan adds what no entity
    covers."""
    first, last = run[0].text, run[-1].text
    if len(run) == 1 and len(first) <= _ABBREVIATION_MAX_CHARS:
        stored = first[:1].isupper() and written_as_stored(first)
        if not (stored or _written_in_capitals(first)):
            return False
    elif not (first[:1].isupper() and last[:1].isupper()):
        return False
    return is_organisation_name(query[run[0].start : run[-1].end])


def _attach(
    key: tuple[str, ...],
    start: int,
    end: int,
    measure_words: Sequence[tuple[str, ...]],
    spans: Sequence[tuple[int, int] | None],
) -> tuple[int, ...]:
    """The positions of the measures a source written as `key` at the query's characters
    `start` to `end` qualifies, given each measure's words and its span in the query
    (`None` where the query does not write it)."""
    holding = tuple(position for position, held in enumerate(measure_words) if _holds(held, key))
    if holding:
        return holding
    located = [(position, span) for position, span in enumerate(spans) if span is not None]
    after = sorted((s, position) for position, (s, _) in located if s >= end)
    before = sorted((e, position) for position, (_, e) in located if e <= start)
    if after and after[0][0] - end <= 1:
        return (after[0][1],)
    if before:
        return (before[-1][1],)
    if after:
        return (after[0][1],)
    return tuple(range(len(spans)))


def _measure_positions(
    measures: Sequence[str], words: Sequence[_Word]
) -> list[tuple[int, int] | None]:
    """Each measure's span in the query, `None` where the query does not write it. Spans do
    not overlap: a longer measure takes its first occurrence first, and each shorter one the
    first occurrence left to right that no taken span covers, so in "health ODA to Kenya and
    ODA to Uganda" "health ODA" takes the first and "ODA" the second."""
    spans: list[tuple[int, int] | None] = [None] * len(measures)
    for position in sorted(range(len(measures)), key=lambda p: -len(_folded(measures[p]))):
        spans[position] = next(
            (
                (start, end)
                for start, end in _occurrences(measures[position], words)
                if not any(s < end and start < e for s, e in filter(None, spans))
            ),
            None,
        )
    return spans


def _stretch_attach(
    key: tuple[str, ...],
    at: int,
    query: str,
    measures: Sequence[str],
) -> tuple[int, ...]:
    """The positions of the measures a stretch written as `key`, blanked at `query`'s
    character `at`, qualifies: those whose words hold it, else every measure but where the
    blank lies in one clause of the query's measures (`_measure_positions`). Measures the
    query writes joined only by commas and coordinators ("ODA and OOF") share a clause, which
    runs from the first of them to the next clause's first measure; a ";" between two
    measures parts them, a blank or one the query wrote: "aid to Kenya and education aid to Kenya, not from the OECD" leaves
    the OECD out of education aid alone, "ODA and OOF to Kenya excluding debt relief" judges
    both, and "ODA excluding debt relief and OOF to Kenya" judges ODA alone. A stretch before
    every measure, or in a query with one clause or a measure it does not write, qualifies
    every measure."""
    words = _words(query)
    measure_words = [_folded(measure) for measure in measures]
    holding = tuple(position for position, held in enumerate(measure_words) if _holds(held, key))
    if holding:
        return holding
    every = tuple(range(len(measures)))
    spans = _measure_positions(measures, words)
    located = sorted((span, position) for position, span in enumerate(spans) if span is not None)
    if len(located) < len(measures):
        return every
    clauses: list[tuple[int, list[int]]] = []
    previous_end: int | None = None
    for (start, end), position in located:
        joined = previous_end is not None and ";" not in query[previous_end:start]
        if joined and all(
            word.folded in _COORDINATORS for word in words if previous_end <= word.start < start
        ):
            clauses[-1][1].append(position)
        else:
            clauses.append((start, [position]))
        previous_end = end if previous_end is None else max(end, previous_end)
    if len(clauses) < 2:
        return every
    held = [positions for start, positions in clauses if start <= at]
    return tuple(sorted(held[-1])) if held else every


@dataclass(frozen=True, slots=True)
class SourceScan:
    """What `scan_sources` reads in a query: each measure's source mentions
    (`per_measure`, parallel to the measures), the entity spans a source took
    (`source_entities`, a subset of the spans passed in), which are no entity, the
    stretches that leave out sources and nothing else (`source_stretches`), which their
    mentions apply, and every hit it read (`hits`), in query order. A span is taken when it
    occurs in the query and a source covers every occurrence of it that lies inside no longer
    entity span's. `stretch_targets` runs parallel to the stretches: the positions of the
    measures each qualifies, read from the clause its blank lies in (`_stretch_attach`),
    every measure for a stretch with no blank. `hit_mentions` runs parallel to `hits`: for
    each measure a hit's mention qualifies, by its position, the position of that mention in
    the measure's `per_measure`, which hits of one wording and polarity share. A measure
    whose mentions were full when the hit came holds none of it."""

    per_measure: list[tuple[SourceMention, ...]]
    source_entities: frozenset[str]
    source_stretches: frozenset[str] = frozenset()
    stretch_targets: tuple[tuple[int, ...], ...] = ()
    hits: tuple[SourceHit, ...] = ()
    hit_mentions: tuple[Mapping[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class StretchSource:
    """A source a stretch names (`read_source_exclusion`): its words, whether the stretch
    leaves out its numbers or asks for them (`polarity`), and whether the wording names it
    as the publisher of the numbers (`publisher`). A data word before it, "from" closing them ("data from the World Bank",
    "figures from the IMF"), or a data word just after it ("World Bank data") names a
    publisher, and so do the data words before the first source of a list, which every later
    item writing no cue or data word of its own shares ("data from the CRS and DAC2a").
    Other wording ("excluding the World Bank") may name the organisation as a party to the
    flow."""

    text: str
    polarity: Literal["include", "exclude"]
    publisher: bool


@dataclass(frozen=True, slots=True)
class SourceExclusion:
    """What `read_source_exclusion` reads at one occurrence of a stretch: the offset where the
    stretch ends (`end`), past the read's phrase where the list it opens runs on through
    sources, the sources its items name (`sources`) with the span of each (`spans`, parallel),
    and the spans of the items that name more than a source (`others`), all as offsets in
    the text read."""

    end: int
    sources: tuple[StretchSource, ...] = ()
    spans: tuple[tuple[int, int], ...] = ()
    others: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _SourceItem:
    """One item of a list the grammar reads (`_source_item`): its source, the offset its
    words for the source end at, its data words after the source included, whether
    the noun phrase ends before the item does, whether the item writes a cue of its own and
    the polarity that cue gives, and whether it names a publisher in its own words, before the
    source (`publisher_before`) or after it (`publisher_after`)."""

    hit: SourceHit
    end: int
    closes: bool
    cue: Literal["include", "exclude"] | None
    publisher_before: bool
    publisher_after: bool


def read_source_exclusion(
    text: str,
    span: tuple[int, int],
    *,
    things: Sequence[str],
    dictionary: SourceDictionary,
    index: CodeIndex,
) -> SourceExclusion:
    """The sources the stretch the read found at `span` of `text` names, and where it ends.

    From the stretch's start the text splits into the items of a list, at commas and at
    "and", "or" and "nor" (`_list_items`). Each item the read's phrase holds whole names its
    sources when each of its left-out words (`things`), less the words a phrase may carry
    beside a source's own (`_SOURCE_PHRASE_WORDS`: articles, "from", data words such as
    "data", "figures" and "database"), lies in a source it names: "excluding the CRS
    database" leaves out the CRS, and in "excluding the CRS, Norway and DAC2a" "Norway" is
    one of `others`.

    The phrase may end before its list does, and the stretch then runs on through each item
    that names a source. An item the phrase cuts names one when its words are cues,
    articles, "all", "any", data words and "from", then a source that ends its noun phrase,
    then any data words (`_source_item`); an item after the phrase, when it writes articles
    alone before such a source. "excluding data" in "ODA excluding data from the CRS and
    DAC2a" leaves out both, under one cue. The list ends at any other item after the phrase,
    which the scan reads in the text ("and including DAC2a" and ", from DAC2a" ask for
    DAC2a), and after an item whose noun phrase ends before it does ("from the CRS in
    2022"). An item the phrase cuts that the grammar does not read ends the stretch at the
    phrase: "excluding debt data" in "excluding debt data from the CRS", which may leave out
    debt data within the CRS, and "excluding data" in "excluding data from the IMF programme
    countries" name no source.

    A source takes its item's cue, else the polarity of the item before: "not including"
    leaves out, and "including" inside a stretch asks for what follows it."""
    start, end = span
    words = [word for word in _words(text) if word.start >= start]
    hits = [
        replace(hit, start=start + hit.start, end=start + hit.end)
        for hit in find_source_hits(
            text[start:], dictionary=dictionary, entity_spans=(), measures=(), index=index
        )
    ]
    asked = {word for thing in things for word in _folded(thing)} - _SOURCE_PHRASE_WORDS
    negated = [match.span() for match in NEGATION_CUE.finditer(text)]
    sources: list[StretchSource] = []
    spans: list[tuple[int, int]] = []
    others: list[tuple[int, int]] = []
    reach = end
    polarity: Literal["include", "exclude"] = "exclude"
    shared = False
    for item in _list_items(text, words, end):
        if item[-1].end <= end:
            held = [hit for hit in hits if any(hit.start <= w.start < hit.end for w in item)]
            if any(
                word.folded in asked and not any(h.start <= word.start < h.end for h in held)
                for word in item
            ):
                others.append((item[0].start, item[-1].end))
                continue
            if not asked or not held:
                continue
            polarity = _item_cue(item, held[0], negated) or polarity
            shared = shared or (not sources and _data_from(_before(item, held[0])))
            for hit in held:
                publisher = _names_publisher(text, item, hit, shared=shared)
                sources.append(StretchSource(hit.text, polarity, publisher))
                spans.append((hit.start, hit.end))
            continue
        hit = next((h for h in hits if item[0].start <= h.start < item[-1].end), None)
        read = None if hit is None else _source_item(text, item, hit, negated)
        before = [] if hit is None else _before(item, hit)
        cut = item[0].start < end
        # An item after the phrase joins its list with articles alone before its source: "and
        # including DAC2a" and ", from DAC2a" ask for DAC2a, and "and excluding data from
        # DAC2a" opens a stretch of its own.
        if read is None or (not cut and any(w.folded not in _ARTICLES for w in before)):
            inside = [word for word in item if word.end <= end]
            if (hit is not None and hit.start < end) or any(w.folded in asked for w in inside):
                others.append((item[0].start, end))
            break
        polarity = read.cue or polarity
        shared = shared or (not sources and read.publisher_before)
        own = read.publisher_before or read.publisher_after
        sources.append(StretchSource(read.hit.text, polarity, own or (shared and not cut)))
        spans.append((read.hit.start, read.hit.end))
        reach = max(reach, read.end)
        if read.closes:
            break
    return SourceExclusion(
        end=reach, sources=tuple(sources), spans=tuple(spans), others=tuple(others)
    )


def _list_items(text: str, words: Sequence[_Word], end: int) -> list[list[_Word]]:
    """`words` split into the items of a list, at commas and at "and", "or" and "nor", which
    no item holds. Past the offset `end`, where the read's phrase ends, the list ends at any
    other punctuation between two words but an apostrophe or hyphen."""
    items: list[list[_Word]] = [[]]
    previous: _Word | None = None
    for word in words:
        gap = "" if previous is None else text[previous.end : word.start]
        if word.start >= end and _closes(gap.replace(",", "")):
            break
        if word.folded in _COORDINATORS or "," in gap:
            items.append([])
        if word.folded not in _COORDINATORS:
            items[-1].append(word)
        previous = word
    return [item for item in items if item]


def _closes(gap: str) -> bool:
    """Whether the characters `gap` between two words end a noun phrase: punctuation other
    than an apostrophe or hyphen."""
    return bool(gap.strip(" \t\n'\u2019-"))


def _source_item(
    text: str, item: Sequence[_Word], hit: SourceHit, negated: Sequence[tuple[int, int]]
) -> _SourceItem | None:
    """`item` read as cues, articles, "all", "any", data words and "from", then `hit`, a
    source that ends its noun phrase, then any data words, else `None`. The noun phrase ends
    at the item's end, at punctuation (`_closes`), or before a function word, a restricting
    preposition or a number; any other word continues the source's name into a longer thing
    ("the IMF programme countries")."""
    before = _before(item, hit)
    if any(
        word.folded not in _SOURCE_PHRASE_WORDS and not _negates(word, negated) for word in before
    ):
        return None
    after = next((i for i, word in enumerate(item) if word.start >= hit.end), len(item))
    last = after
    while (
        last < len(item)
        and item[last].folded in _DATA_WORDS
        and not _closes(text[item[last - 1].end : item[last].start])
    ):
        last += 1
    closes = last < len(item)
    if closes and not (
        _closes(text[item[last - 1].end : item[last].start]) or _ends_noun_phrase(item[last].folded)
    ):
        return None
    return _SourceItem(
        hit=hit,
        end=item[last - 1].end,
        closes=closes,
        cue=_item_cue(item, hit, negated),
        publisher_before=_data_from(before),
        publisher_after=last > after,
    )


def _before(item: Sequence[_Word], hit: SourceHit) -> list[_Word]:
    """The words of `item` before `hit`."""
    return [word for word in item if word.end <= hit.start]


def _negates(word: _Word, negated: Sequence[tuple[int, int]]) -> bool:
    """Whether `word` lies in one of the `negated` spans (`function_words.NEGATION_CUE`) or
    opens a negated list (`_NEGATION_LEADS`)."""
    return word.folded in _NEGATION_LEADS or any(s <= word.start < e for s, e in negated)


def _item_cue(
    item: Sequence[_Word], hit: SourceHit, negated: Sequence[tuple[int, int]]
) -> Literal["include", "exclude"] | None:
    """The polarity the cue `item` writes before `hit` gives it: a negation leaves out, even
    beside an inclusion cue ("not including"), an inclusion cue alone asks for it, and
    `None` where it writes neither."""
    before = _before(item, hit)
    if any(_negates(word, negated) for word in before):
        return "exclude"
    if any(word.folded in _INCLUSION_WORDS for word in before):
        return "include"
    return None


def _data_from(before: Sequence[_Word]) -> bool:
    """Whether `before`, the words of an item before its source, name the numbers and then
    their publisher: a data word, then "from" and any articles last."""
    folded = [word.folded for word in before]
    while folded and folded[-1] in _ARTICLES:
        folded.pop()
    return bool(folded) and folded[-1] == "from" and any(w in _DATA_WORDS for w in folded)


def _names_publisher(text: str, item: Sequence[_Word], hit: SourceHit, *, shared: bool) -> bool:
    """Whether `item`, an item the read's phrase holds whole, names `hit` as the publisher of
    the numbers: a data word just after it, data words and "from" before it, or, under the
    list's `shared` data words, nothing before it but "from" and articles."""
    before = _before(item, hit)
    following = next((word for word in item if word.start >= hit.end), None)
    if following is not None and following.folded in _DATA_WORDS:
        return not _closes(text[hit.end : following.start])
    if _data_from(before):
        return True
    return shared and all(word.folded in _FILLER_BEFORE_SOURCE for word in before)


_CONTRASTS = frozenset({"but", "versus", "vs"})
"""Words that set one noun phrase against the next: "not from the OECD but from the CRS"."""


def _ends_noun_phrase(word: str) -> bool:
    """Whether `word` stands after a noun phrase rather than in it: a function word but the
    possessive "s", a contrast (`_CONTRASTS`), a restricting preposition or a number."""
    return (
        (word in FUNCTION_WORDS and word != "s")
        or word in _CONTRASTS
        or word in RESTRICTING_PREPOSITIONS
        or word.isdigit()
    )


def scan_sources(
    query: str,
    *,
    dictionary: SourceDictionary,
    measures: Sequence[str],
    entity_spans: Sequence[str],
    index: CodeIndex,
    left_out: Sequence[LeftOut] = (),
    codes: Sequence[tuple[int, int]] | None = None,
    parties: AbstractSet[str] = frozenset(),
) -> SourceScan:
    """The sources `find_source_hits` finds in `query`, the text with each of the `left_out`
    stretches blanked, and those each stretch names (`LeftOut.sources`), attached to the
    measures they qualify, and the entity spans they cover. A stretch and its sources attach
    to the measures of the clause its blank lies in (`_stretch_attach`). A measure keeps one
    mention per wording and polarity, at most `_PARSED_MAX_PART_SOURCES`, and an entity span
    leaves the entities only when every occurrence of it that lies inside no longer entity
    span's lies under a source. `parties` are organisation words read as parties
    (`find_source_hits`)."""
    hits = find_source_hits(
        query,
        dictionary=dictionary,
        entity_spans=entity_spans,
        measures=measures,
        index=index,
        codes=codes,
        parties=parties,
    )
    source_stretches: set[str] = set()
    stretch_targets: list[tuple[int, ...]] = []
    for stretch in left_out:
        if (at := stretch.at) is None:
            stretch_targets.append(tuple(range(len(measures))))
            continue
        targets = _stretch_attach(_folded(stretch.shown), at, query, measures)
        stretch_targets.append(targets)
        hits += [
            SourceHit(at, at + 1, source.text, source.polarity, targets)
            for source in stretch.sources
        ]
        if stretch.sources_alone:
            source_stretches.add(stretch.phrase)
    hits.sort(key=lambda hit: hit.start)
    attached: list[dict[tuple[str, str], SourceMention]] = [{} for _ in measures]
    read: list[SourceHit] = []
    hit_mentions: list[dict[int, int]] = []
    for hit in hits:
        if len(hit.text) > _PARSED_MAX_SOURCE_MENTION_CHARS:
            continue
        read.append(hit)
        key = (normalise_source_text(hit.text), hit.polarity)
        mentions: dict[int, int] = {}
        for position in hit.targets:
            bucket = attached[position]
            if key not in bucket and len(bucket) < _PARSED_MAX_PART_SOURCES:
                bucket[key] = SourceMention(text=hit.text, polarity=hit.polarity)
            if key in bucket:
                mentions[position] = list(bucket).index(key)
        hit_mentions.append(mentions)
    occurrences = _entity_occurrences(entity_spans, _words(query))
    source_entities = frozenset(
        phrase
        for phrase, spans in occurrences.items()
        if spans and all(any(s < hit.end and hit.start < e for hit in read) for s, e in spans)
    )
    return SourceScan(
        per_measure=[tuple(bucket.values()) for bucket in attached],
        source_entities=source_entities,
        source_stretches=frozenset(source_stretches),
        stretch_targets=tuple(stretch_targets),
        hits=tuple(read),
        hit_mentions=tuple(hit_mentions),
    )


def source_phrases(phrases: Sequence[str], *, query: str, hits: Sequence[SourceHit]) -> set[str]:
    """The `phrases` a source the query asks for applies, so they are no qualifier left
    unapplied: an occurrence of the phrase in `query` holds one of the included `hits` with
    nothing before it but one cue that makes it the source (`_SOURCE_CUES`, `_INCLUSION_CUES`)
    and the fillers a cue may take ("from", articles), and nothing after it but data words:
    "IMF", "from the CRS", "selon le SNPC", "as reported to the DAC", "the DAC2a figures".
    Any other word asks for more than the source, as "April 2025" names one edition in
    "from the April 2025 World Economic Outlook" and "commitments" a measure in "commitments
    from the CRS", and the source applies none of it. A hit lies in the phrase the part it
    qualifies dropped, so a source another part names applies nothing here, and a source the
    query leaves out applies nothing."""
    words = _words(query)
    included = [hit for hit in hits if hit.polarity == "include"]
    return {
        phrase
        for phrase in phrases
        for start, end in _occurrences(phrase, words)
        for hit in included
        if start <= hit.start
        and hit.end <= end
        and _introduces([w.folded for w in words if start <= w.start and w.end <= hit.start])
        and all(w.folded in _DATA_WORDS for w in words if hit.end <= w.start and w.end <= end)
    }


def _introduces(before: Sequence[str]) -> bool:
    """Whether the words `before` a source introduce it and say nothing else: at most one
    cue (`_SOURCE_CUES`, `_INCLUSION_CUES`) at their start, then fillers alone
    (`_FILLER_BEFORE_SOURCE`)."""
    for cue in ((), *_SOURCE_CUES, *_INCLUSION_CUES):
        if tuple(before[: len(cue)]) == cue and all(
            word in _FILLER_BEFORE_SOURCE for word in before[len(cue) :]
        ):
            return True
    return False
