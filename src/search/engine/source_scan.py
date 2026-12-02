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
blank ends (`read_source_exclusion`, `LeftOut.sources`): each item of its list that reads as
cue words then a source, so "excluding the CRS, Norway and DAC2a" leaves out the CRS and
DAC2a, "without IMF credit", where "credit" makes the IMF's name a longer thing, leaves out
no IMF, and "excluding data from the CRS and DAC2a" leaves out both under one cue.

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
from collections.abc import Callable, Mapping, Sequence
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
    ("published", "by"),
    ("reported", "by"),
    ("provided", "by"),
    ("produced", "by"),
    ("compiled", "by"),
    ("sourced", "from"),
    ("that", "comes", "from"),
    ("that", "come", "from"),
    ("coming", "from"),
    ("selon",),
    ("según",),
)
"""The word runs that, just before an organisation, make it the source of the numbers."""

_DATA_WORDS = frozenset(
    {"data", "dataset", "database", "estimates", "figures", "numbers", "series", "statistics"}
)
"""Words that, just after an organisation, make it the source of the numbers."""

_LINKS = frozenset({"from", "of", "by"})
"""Words that join data words to the source that publishes them: "data of the World Bank"."""

_FILLERS = _ARTICLES | _QUANTIFIERS | {"also"}
"""Words a list may carry between its cue and a source that add nothing to either."""

_CONTRASTS = frozenset({"but", "versus", "vs"})
"""Words that set one noun phrase against the next: "not from the OECD but from the CRS"."""

_SOURCE_PHRASE_WORDS = frozenset(
    {word for cue in _SOURCE_CUES for word in cue}
    | _FILLER_BEFORE_SOURCE
    | _DATA_WORDS
    | _LINKS
    | _FILLERS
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
    as the publisher of the numbers (`publisher`). A publisher cue before it ("published by",
    "according to", `_SOURCE_CUES`), data words joined to it by "from", "of" or "by" ("data
    from the World Bank", "the figures of the IMF") or data words just after it, possessive
    or not ("World Bank data", "the World Bank's figures"), name a publisher. A source whose
    item writes no data word or publisher cue of its own takes the flag of the source before
    it in its list ("data from the CRS and DAC2a"). Other wording ("excluding the World
    Bank") may name the organisation as a party to the flow."""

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


type _TokenKind = Literal[
    "source",
    "connector",
    "stop",
    "possessive",
    "negation",
    "inclusion",
    "publisher",
    "data",
    "link",
    "filler",
    "other",
]

_LEXICON: frozenset[_TokenKind] = frozenset(
    {"negation", "inclusion", "publisher", "data", "link", "filler"}
)
"""The kinds of token a list may carry before each of its sources."""

_GAP_CONNECTORS = frozenset(",()&/")
"""Punctuation between two words that joins two items of a list."""

_APOSTROPHES = frozenset({"'", "\N{RIGHT SINGLE QUOTATION MARK}"})

_GAP_JOINERS = _APOSTROPHES | {"-"}
"""Punctuation between two words that neither joins nor ends a list."""


@dataclass(frozen=True, slots=True)
class _Token:
    """One token of the text a stretch reads (`_tokens`): its kind, its characters `start`
    to `end`, its words casefolded, and for a source the hit it is."""

    kind: _TokenKind
    start: int
    end: int
    folded: str
    hit: SourceHit | None = None


@dataclass(frozen=True, slots=True)
class _ItemRead:
    """One item of a list read by the grammar (`_read_item`): the tokens before its first
    source (`lead`), each source with whether data words follow it, the offset its read
    words end at (`end`), the span of the words a possessive source owns that name no source
    (`owned`, "IDA" in "the World Bank's IDA"), and whether its noun phrase ends before the
    item does (`closes`, "the CRS in 2022")."""

    lead: tuple[_Token, ...]
    sources: tuple[tuple[SourceHit, bool], ...]
    end: int
    owned: tuple[int, int] | None
    closes: bool


def read_source_exclusion(
    text: str,
    span: tuple[int, int],
    *,
    things: Sequence[str],
    dictionary: SourceDictionary,
    index: CodeIndex,
) -> SourceExclusion:
    """The sources the stretch the read found at `span` of `text` names, and where it ends.

    The text from the stretch's start is read as tokens (`_tokens`): each source name whole,
    by the longest key the dictionary holds, so "Food and Agriculture Organization of the
    United Nations" is one token, then one cue lexicon of negation, inclusion and publisher
    cues, data words, links ("from", "of", "by"), fillers, connectors and the possessive. The
    tokens split into the items of a list at connectors ("and", "or", "nor", commas,
    parentheses), and each item reads as lexicon tokens, then a source whose noun phrase
    ends there, by data words, a possessive or the item's end (`_read_item`). A source a
    word outside the lexicon continues names a longer thing ("the IMF programme countries",
    "IMF credit") and is no source.

    Inside the read's phrase, a word it leaves out (`things`) that is no lexicon word and
    lies in no source makes its item one of `others` ("Norway" in "excluding the CRS, Norway
    and DAC2a"); any other word of the phrase may stand before a source as its cue ("sin el
    CRS"). Every source an item of the phrase reads is read, whatever `things` holds.

    The list a negation opens runs past the phrase when the phrase named a source or holds
    lexicon words alone ("excluding data" in "excluding data from the CRS and DAC2a"), through
    each item that reads as lexicon words then a source: "and DAC2a", "nor from DAC2a",
    "and not from DAC2a", "and excluding DAC2a", ", DAC2a" and "(and DAC2a)" each leave out
    DAC2a. It ends before an item with an inclusion cue ("and including DAC2a", "but"), one
    holding a word outside the lexicon ("and debt relief", "and the IMF programme
    countries"), and past punctuation that closes the clause, and after an item whose noun
    phrase ends before it does ("the CRS in 2022"). The item the phrase cuts reads the same
    way, so "excluding debt relief" names no source and opens no list. Where that item reads
    not, but a source past the phrase stands after lexicon words alone, the stretch runs
    through it as one of `others`, disclosed and asked for by no one: "excluding debt data"
    in "excluding debt data from the CRS", which may mean the CRS's debt data.

    A source takes the polarity of the cue before it, a negation leaving out even beside an
    inclusion cue ("not including"), else that of the source before; its publisher flag
    follows `StretchSource`."""
    start, end = span
    hits = [
        replace(hit, start=start + hit.start, end=start + hit.end)
        for hit in find_source_hits(
            text[start:], dictionary=dictionary, entity_spans=(), measures=(), index=index
        )
    ]
    asked = {word for thing in things for word in _folded(thing)} - _SOURCE_PHRASE_WORDS

    def asks(token: _Token) -> bool:
        return token.kind == "other" and token.end <= end and token.folded in asked

    def cue_word(token: _Token) -> bool:
        # A word of the phrase that names nothing it leaves out may be its cue.
        if token.end <= end and token.kind in {"other", "possessive"}:
            return not asks(token)
        return token.kind in _LEXICON

    sources: list[StretchSource] = []
    spans: list[tuple[int, int]] = []
    others: list[tuple[int, int]] = []
    reach = end
    polarity: Literal["include", "exclude"] = "exclude"
    publisher = False
    pending: list[_Token] = []
    heads_only = True
    closed = False

    def record(read: _ItemRead) -> None:
        nonlocal polarity, publisher, pending, closed
        lead = [*pending, *read.lead]
        pending = []
        if any(token.kind == "negation" for token in lead):
            polarity = "exclude"
        elif any(token.kind == "inclusion" for token in lead):
            polarity = "include"
        if any(token.kind in {"publisher", "data"} for token in lead):
            publisher = _names_publisher(lead)
        for hit, data_after in read.sources:
            publisher = publisher or data_after
            sources.append(StretchSource(hit.text, polarity, publisher))
            spans.append((hit.start, hit.end))
        if read.owned is not None:
            others.append(read.owned)
        closed = read.closes

    for item, stopped in _items(_tokens(text, start, hits)):
        first, last = item[0], item[-1]
        if last.end <= end:
            read = _read_item(item, lead_ok=cue_word)
            if read is None or any(asks(token) for token in item):
                others.append((first.start, last.end))
                heads_only = False
            elif read.sources:
                record(read)
            else:
                pending += read.lead
            continue
        if first.start < end:
            read = _read_item(item, lead_ok=cue_word)
            if read is not None and not any(asks(token) for token in item):
                if not read.sources:
                    pending += read.lead
                    continue
                record(read)
                reach = max(reach, read.end)
                if read.closes:
                    break
                continue
            through = _source_past(item, end)
            if through is not None:
                others.append((first.start, through))
                reach = max(reach, through)
            elif any(t.kind == "source" and t.start < end for t in item) or any(map(asks, item)):
                others.append((first.start, end))
            break
        if stopped or closed or polarity != "exclude" or not (sources or heads_only):
            break
        read = _read_item(item, lead_ok=lambda token: token.kind in _LEXICON)
        if read is None or not read.sources or any(t.kind == "inclusion" for t in read.lead):
            break
        record(read)
        reach = max(reach, read.end)
        if read.closes:
            break
    return SourceExclusion(
        end=reach,
        sources=tuple(sources),
        spans=tuple(spans),
        others=tuple(others),
    )


def _tokens(text: str, start: int, hits: Sequence[SourceHit]) -> list[_Token]:
    """The tokens of `text` from offset `start`. Each source hit is one token, its words
    whole. A publisher cue run (`_SOURCE_CUES`) is one token. Between two words a comma,
    parenthesis, "&" or "/" is a connector, an apostrophe before "s" makes it the possessive,
    and any other punctuation but an apostrophe or hyphen is a stop. Each other word takes
    its kind from the lexicon (`_word_kind`)."""
    words = [word for word in _words(text) if word.start >= start]
    starting = {hit.start: hit for hit in hits}
    negated = [match.span() for match in NEGATION_CUE.finditer(text)]
    cues = sorted(_SOURCE_CUES, key=len, reverse=True)
    tokens: list[_Token] = []
    position = 0
    while position < len(words):
        word = words[position]
        if tokens:
            gap = text[tokens[-1].end : word.start]
            marks = {char for char in gap if unicodedata.category(char).startswith("P")}
            if marks - _GAP_CONNECTORS - _GAP_JOINERS:
                tokens.append(_Token("stop", tokens[-1].end, word.start, gap))
            elif word.folded == "s" and marks & _APOSTROPHES:
                tokens.append(_Token("possessive", word.start, word.end, word.folded))
                position += 1
                continue
            elif marks & _GAP_CONNECTORS:
                tokens.append(_Token("connector", tokens[-1].end, word.start, gap))
        if (hit := starting.get(word.start)) is not None:
            tokens.append(_Token("source", hit.start, hit.end, hit.text.casefold(), hit))
            while position < len(words) and words[position].start < hit.end:
                position += 1
            continue
        ahead = tuple(w.folded for w in words[position : position + len(cues[0])])
        cue = next((cue for cue in cues if ahead[: len(cue)] == cue), None)
        if cue is not None:
            last = words[position + len(cue) - 1]
            tokens.append(_Token("publisher", word.start, last.end, " ".join(cue)))
            position += len(cue)
            continue
        tokens.append(_Token(_word_kind(word, negated), word.start, word.end, word.folded))
        position += 1
    return tokens


def _word_kind(word: _Word, negated: Sequence[tuple[int, int]]) -> _TokenKind:
    """The lexicon kind of `word`, one no source or cue run holds, given the `negated` spans
    `function_words.NEGATION_CUE` finds."""
    folded = word.folded
    if folded in _COORDINATORS:
        return "connector"
    if folded in _NEGATION_LEADS or any(s <= word.start < e for s, e in negated):
        return "negation"
    if folded in _INCLUSION_WORDS or folded in _CONTRASTS:
        return "inclusion"
    if folded in _DATA_WORDS:
        return "data"
    if folded in _LINKS:
        return "link"
    if folded in _FILLERS:
        return "filler"
    return "other"


def _items(tokens: Sequence[_Token]) -> list[tuple[list[_Token], bool]]:
    """`tokens` split at connectors and stops into the items of a list, each with whether a
    stop stands before it."""
    items: list[tuple[list[_Token], bool]] = []
    current: list[_Token] = []
    stopped = False
    for token in tokens:
        if token.kind in {"connector", "stop"}:
            if current:
                items.append((current, stopped))
                current, stopped = [], False
            stopped = stopped or token.kind == "stop"
            continue
        current.append(token)
    if current:
        items.append((current, stopped))
    return items


def _read_item(item: Sequence[_Token], *, lead_ok: Callable[[_Token], bool]) -> _ItemRead | None:
    """`item` read as tokens `lead_ok` admits, then a source, any data words, and a
    possessive that owns a further source, data words or a noun; else `None`. A source
    with no lexicon word after it ends its noun phrase at the item's end or before a
    function word, a restricting preposition, a contrast or a number (`_ends_noun_phrase`);
    another word or a second source continues it into a longer thing. An item of lead
    tokens alone reads with no source."""
    position = 0
    while position < len(item) and item[position].kind != "source":
        if not lead_ok(item[position]):
            return None
        position += 1
    lead = tuple(item[:position])
    if position == len(item):
        return _ItemRead(lead, (), item[-1].end, None, closes=False)
    sources: list[tuple[SourceHit, bool]] = []
    owned: tuple[int, int] | None = None
    while True:
        hit = item[position].hit
        assert hit is not None
        position += 1
        reached, data_after = hit.end, False
        while position < len(item) and item[position].kind == "data":
            reached, data_after = item[position].end, True
            position += 1
        if position < len(item) and item[position].kind == "possessive":
            position += 1
            if position < len(item) and item[position].kind == "source":
                sources.append((hit, data_after))
                continue
            while position < len(item) and item[position].kind == "data":
                reached, data_after = item[position].end, True
                position += 1
            noun = position
            while noun < len(item) and _continues(item[noun]):
                noun += 1
            if noun > position:
                owned = (item[position].start, item[noun - 1].end)
                reached, position = item[noun - 1].end, noun
        sources.append((hit, data_after))
        break
    if position < len(item) and (item[position].kind == "source" or _continues(item[position])):
        return None
    return _ItemRead(lead, tuple(sources), reached, owned, closes=position < len(item))


def _continues(token: _Token) -> bool:
    """Whether `token`, just after a source, continues its noun phrase: a word outside the
    lexicon that ends no noun phrase (`_ends_noun_phrase`)."""
    return token.kind == "other" and not _ends_noun_phrase(token.folded)


def _source_past(item: Sequence[_Token], end: int) -> int | None:
    """Where the source of `item` past the offset `end` ends its read words, when the item's
    tokens past `end` are lexicon tokens and then that source (`_read_item`), else `None`."""
    past = [token for token in item if token.start >= end]
    read = _read_item(past, lead_ok=lambda token: token.kind in _LEXICON) if past else None
    return read.end if read is not None and read.sources else None


def _names_publisher(lead: Sequence[_Token]) -> bool:
    """Whether the tokens `lead`, before a source, name it as the publisher of the numbers:
    a publisher cue, or data words then a link ("from", "of", "by") and any fillers last."""
    if any(token.kind == "publisher" for token in lead):
        return True
    kinds = [token.kind for token in lead]
    while kinds and kinds[-1] == "filler":
        kinds.pop()
    return bool(kinds) and kinds[-1] == "link" and "data" in kinds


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
