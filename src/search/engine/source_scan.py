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
sources a stretch leaves out are the items the exclusion read returned for it that the
dictionary resolves (`LeftOut.sources`): "excluding the CRS, Norway and DAC2a" leaves out
the CRS and DAC2a, and "without IMF credit", whose one item is IMF credit, leaves out no IMF.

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

_COORDINATORS = frozenset({"and", "or", "nor"})
"""Words that join the measures of one clause."""

_ARTICLES = frozenset({"the", "a", "an", "le", "la", "el"})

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


def written_as_source(words: str) -> bool:
    """Whether `words`, a query's words for a source, are written as the scan matches its
    key: a name of one word of at most five characters, after any leading "the", only in
    capitals ("CRS", "UN"), so the French article "un" names no source."""
    names = _words(words)
    if len(names) > 1 and names[0].folded == "the":
        names = names[1:]
    if len(names) == 1 and len(names[0].folded) <= _ABBREVIATION_MAX_CHARS:
        return _written_in_capitals(names[0].text)
    return True


_ENGLISH_LEADS = frozenset({"the", "a", "an", "from"})


def english_source_name(name: str) -> str:
    """`name`, a source's English name, less the English articles and "from" before it and
    the data words after it (`_DATA_WORDS`): "the World Bank data" is "World Bank"."""
    words = _words(name)
    while words and words[0].folded in _ENGLISH_LEADS:
        words = words[1:]
    while words and words[-1].folded in _DATA_WORDS:
        words = words[:-1]
    return name[words[0].start : words[-1].end] if words else ""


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


def refs_named(dictionary: SourceDictionary, words: str) -> frozenset[str]:
    """The references `words` resolve to in `dictionary`, a collection's members for one."""
    named = match_source_words(dictionary, words)
    members = named.members if isinstance(named, SourceCollection) else named
    return frozenset(reference.ref for reference in members)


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
    measures each qualifies, read from the clause each of its blanks lies in
    (`_stretch_attach`), every measure for a stretch with no blank. `dropped_sources` holds
    each source a stretch leaves out that a measure's full mentions could not hold, as a
    stretch of the words the query writes for it (`ExcludedSource.span`), with the
    positions of the measures that dropped it, so the answer discloses that source and not
    the stretch's other sources, which apply. `hit_mentions` runs parallel to `hits`: for
    each measure a hit's mention qualifies, by its position, the position of that mention in
    the measure's `per_measure`, which hits of one wording and polarity share. A measure
    whose mentions were full when the hit came holds none of it."""

    per_measure: list[tuple[SourceMention, ...]]
    source_entities: frozenset[str]
    source_stretches: frozenset[LeftOut] = frozenset()
    stretch_targets: tuple[tuple[int, ...], ...] = ()
    dropped_sources: tuple[tuple[LeftOut, tuple[int, ...]], ...] = ()
    hits: tuple[SourceHit, ...] = ()
    hit_mentions: tuple[Mapping[int, int], ...] = ()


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
    stretches blanked, and those each stretch leaves out (`LeftOut.sources`), attached to the
    measures they qualify, and the entity spans they cover. Each blank of a stretch attaches
    it and its sources to the measures of the clause it lies in (`_stretch_attach`), so a
    stretch written after two measures qualifies both. A stretch with no blank, one the query
    does not write as read, leaves each source out of the measures of the clause where the
    query first writes the source's words, else of every measure, and when it leaves out
    sources alone they apply it as for a blanked one, so it is not disclosed. A measure keeps one mention per
    wording and polarity, at most `_PARSED_MAX_PART_SOURCES`, and an entity span leaves the
    entities only when every occurrence of it that lies inside no longer entity span's lies
    under a source. A stretch that leaves out sources alone is applied by them
    (`SourceScan.source_stretches`), and a source a full measure dropped from it is
    disclosed on its own (`SourceScan.dropped_sources`); a stretch leaving out more is
    disclosed whole. A source whose every reference a stretch leaves out of a measure is
    never included for that measure, wherever else the query writes it: "World Bank data on
    debt to Kenya excluding IDS" keeps the World Bank and leaves IDS out. `parties` are
    organisation words read as parties (`find_source_hits`)."""
    hits = find_source_hits(
        query,
        dictionary=dictionary,
        entity_spans=entity_spans,
        measures=measures,
        index=index,
        codes=codes,
        parties=parties,
    )
    owners: dict[int, int] = {}
    # The words the query writes for each excluded source's hit, which a disclosure quotes.
    written: dict[int, str] = {}
    # The references each measure's stretches leave out, which no hit of the scan includes.
    left_out_refs: list[set[str]] = [set() for _ in measures]
    stretch_targets: list[tuple[int, ...]] = []
    query_words = _words(query)
    for position, stretch in enumerate(left_out):
        if not stretch.at:
            # Unblanked: each source leaves out where the query writes it.
            every = tuple(range(len(measures)))
            unplaced: set[int] = set()
            for source in stretch.sources:
                spans = _occurrences(source.span, query_words)
                at = spans[0][0] if spans else None
                attached_to = (
                    every
                    if at is None
                    else _stretch_attach(_folded(source.span), at, query, measures)
                )
                unplaced.update(attached_to)
                owners[len(hits)] = position
                written[len(hits)] = source.span
                hits.append(SourceHit(at or 0, (at or 0) + 1, source.text, "exclude", attached_to))
                for target in attached_to:
                    left_out_refs[target].update(source.refs)
            stretch_targets.append(tuple(sorted(unplaced)) if unplaced else every)
            continue
        targets: set[int] = set()
        for at in stretch.at:
            attached_to = _stretch_attach(_folded(stretch.shown), at, query, measures)
            targets.update(attached_to)
            for source in stretch.sources:
                owners[len(hits)] = position
                written[len(hits)] = source.span
                hits.append(SourceHit(at, at + 1, source.text, "exclude", attached_to))
                for target in attached_to:
                    left_out_refs[target].update(source.refs)
        stretch_targets.append(tuple(sorted(targets)))
    order = sorted(range(len(hits)), key=lambda i: hits[i].start)
    attached: list[dict[tuple[str, str], SourceMention]] = [{} for _ in measures]
    read: list[SourceHit] = []
    # The spans of the includes the exclusions dropped whole, which no measure reads.
    covered: list[SourceHit] = []
    hit_mentions: list[dict[int, int]] = []
    # Each source of a stretch that a measure's mentions could not hold, by the stretch it
    # came from and the words the query writes for it, with the measures that dropped it.
    dropped: dict[tuple[int, str], set[int]] = {}
    for i in order:
        hit = hits[i]
        if hit.polarity == "include" and any(left_out_refs):
            # A source whose every reference a stretch leaves out of a measure is never
            # included for it; a collection with one member left out stays, narrowed by it.
            refs = refs_named(dictionary, hit.text)
            kept = tuple(
                target for target in hit.targets if not (refs and refs <= left_out_refs[target])
            )
            if not kept:
                # Its words still name a source, so they cover the entity spans they lie on.
                covered.append(hit)
                continue
            hit = replace(hit, targets=kept)
        disclosed = i in owners and left_out[owners[i]].sources_alone
        if len(hit.text) > _PARSED_MAX_SOURCE_MENTION_CHARS:
            if disclosed:
                dropped.setdefault((owners[i], written[i]), set()).update(hit.targets)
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
            elif disclosed:
                dropped.setdefault((owners[i], written[i]), set()).add(position)
        hit_mentions.append(mentions)
    occurrences = _entity_occurrences(entity_spans, _words(query))
    source_entities = frozenset(
        phrase
        for phrase, spans in occurrences.items()
        if spans
        and all(any(s < hit.end and hit.start < e for hit in (*read, *covered)) for s, e in spans)
    )
    return SourceScan(
        per_measure=[tuple(bucket.values()) for bucket in attached],
        source_entities=source_entities,
        source_stretches=frozenset(stretch for stretch in left_out if stretch.sources_alone),
        dropped_sources=tuple(
            (
                replace(
                    left_out[owner],
                    phrase=words,
                    things=(words,),
                    shown=words,
                    sources=(),
                    sources_alone=False,
                ),
                tuple(sorted(measures_dropping)),
            )
            for (owner, words), measures_dropping in dropped.items()
        ),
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
