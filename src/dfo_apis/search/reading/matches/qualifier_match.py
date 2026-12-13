"""Match code and measure text without deciding whether a query uses that vocabulary.

`match_qualifiers` returns only spans naming one row. Callers need independent
reason to admit the matched code system. `match_qualifier_ties` exposes
ambiguous all-code spans for a later election. Both read every code system;
`read_by_vocabulary` reads each text once per shape vocabulary, the code systems one
shape declares. `QualifierMatch.code_dcid` and `label` are graph text safe for
prompts. `matched_text` is raw query text and stays out of prompts. The normalised
form of `matched_text` is the phrase a match reads, which the five-tuple family
election compares across tables (`walked_members.query_phrases_read`).

Matching reads token sequences (`dfo_data_tools.indexes.code_index.tokens`): a span is a run of query words,
and a separator between two of them must match the label's separator. Only an
exact miss may try one trailing `s`. An exact ambiguous match stays ambiguous. Bare
codes require an earlier word unique to the code system, derived from its camelCase
name; a word that also names the measure, such as "aid", counts only beside another
word of that name. The matcher does not stem or otherwise rewrite query text.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Literal

from dfo_apis.search.reading.matches.qualifier_lookup import (
    _CAMEL_WORD_RE,
    _COMPARING_VERBS,
    _NAMED_TEXTS,
    _PHRASE_FILLER_WORDS,
    _POSSESSIVE_RE,
    BREAKDOWN_CONNECTIVES,
    BREAKDOWN_FILLER_NOUNS,
    COMPARISON_CONNECTIVES,
    EXCLUSION_CONNECTIVES,
    BreakdownSpan,
    GoverningConnective,
    Located,
    MatchSource,
    NamedMeasure,
    QualifierSpan,
    _all_normalized_text_ranges,
    _all_system_markers,
    _code_phrase_words_cache,
    _holds_run,
    _is_measure_span,
    _Lexicon,
    _measure_lookup,
    _measure_name_readers,
    _normalize,
    _party_lookup,
    _preceding_marker_systems,
    _ranges_overlap,
    _RawSpan,
    _recognise_raw,
    _row_key,
    _row_system,
    _scan_everywhere,
    _with_parenthesised_name,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, NEGATION_CUE
from dfo_data_tools.indexes.code_index.model.declared_words import (
    MEASURE_VALUE_TEXT,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    MeasureIndex,
    MeasurePartitionLabel,
)
from dfo_data_tools.indexes.code_index.tokens import (
    Token,
    singular,
    text_matches,
    tokenize,
    word_tokens,
)
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS


@dataclass(frozen=True, slots=True)
class QualifierMatch:
    """One unambiguous code or measure-text match.

    `code_system` is the row's constraint property. `source` identifies its
    label or synonym. `code_dcid` and `label` are graph text safe for prompts.
    `matched_text` is raw query text and stays out of prompts. Normalised, it is
    the phrase the match reads (`phrase`).

    `start` and `end` are the match's character offsets in the variable it was read
    from (`read_by_vocabulary`), and `None` for a match read from other text: the
    query text, a dropped phrase, a sidecar. They locate a match and do not take any part in
    its equality, so one code read from the variable and from the query text is one
    match.
    """

    code_system: str
    code_dcid: str
    label: str
    source: MatchSource
    matched_text: str
    start: int | None = field(default=None, compare=False)
    end: int | None = field(default=None, compare=False)

    @property
    def phrase(self) -> str:
        """`matched_text` normalised: two tables whose codes match one span read the
        same phrase, which `walked_members.query_phrases_read` compares across tables."""
        return _normalize(self.matched_text)


@dataclass(frozen=True, slots=True)
class QualifierTie:
    """An ambiguous span whose rows are all `CodeRow` values.

    Callers with independent grounds to use the vocabulary can present
    `rows` as closed alternatives. Spans containing measure rows are excluded.
    `_measure_query_matches` handles those conflicts. Each row is a
    `QualifierMatch` with the same `matched_text`.
    """

    matched_text: str
    rows: tuple[QualifierMatch, ...]

    @property
    def phrase(self) -> str:
        """`matched_text` normalised, as `QualifierMatch.phrase`."""
        return _normalize(self.matched_text)


@dataclass(frozen=True, slots=True)
class QualifierReadings:
    """A span naming exactly one `CodeRow` and one `MeasureValueRow`, one match with two readings.

    Text alone cannot choose, so `match_qualifiers` refuses the span. A caller with a
    shape keeps the reading that shape includes and refuses the span when the shape includes
    both or neither. "PPP" reads `PurchasingPowerParity` on a GDP variable and CRS purpose
    25010 (public-private partnership) on an aid flow. `code` and `measure` are each a
    `QualifierMatch` with the span's `matched_text`, which is trace-only.
    """

    matched_text: str
    code: QualifierMatch
    measure: QualifierMatch


@dataclass(frozen=True, slots=True)
class CodedQualifier:
    """Resolved qualifier text and matches included between fan-out stages.

    Span offsets refer to `phrase`, not the consumer's variable text. The
    extraction stage builds this sidecar once so later stages need not rescan.
    """

    phrase: str
    spans: tuple[QualifierSpan, ...]
    matches: tuple[QualifierMatch, ...]


def recall_text(variable: str, qualifiers: tuple[CodedQualifier, ...] | None) -> str:
    """Append qualifier phrases not already present, preserving their order.

    The composed text serves free-text retrieval and restatement. Structured
    consumers use `variable` unchanged. Each phrase is checked against the
    running text, so duplicates within the variable or sidecar are skipped.
    Order affects the result and its response-cache key. Empty input returns
    `variable` unchanged.
    """
    if not qualifiers:
        return variable
    composed = variable
    for qualifier in qualifiers:
        if _normalize(qualifier.phrase) in _normalize(composed):
            continue
        composed = f"{composed} {qualifier.phrase}"
    return composed


def governing_connectives(
    variable: str, matches: Iterable[Located], *, transparent: frozenset[str] = frozenset()
) -> tuple[GoverningConnective, ...]:
    """Each exclusion or comparison connective of `variable` followed by a located match of
    `matches`, with the first such match after it, in variable order.

    Only function words (`FUNCTION_WORDS`) and `transparent` words, casefolded, may stand
    between a connective and its match, so "Kenya versus Uganda health ODA" governs
    nothing. A comparing verb (`_COMPARING_VERBS`) names its first object at any distance,
    so "compare aid to health" governs health. A connective no match follows governs
    nothing ("ODA compared to 2010").
    """
    spans = sorted({(m.start, m.end) for m in matches if m.start is not None and m.end is not None})
    governing: list[GoverningConnective] = []
    for token in tokenize(variable):
        folded = token.text.casefold()
        if folded in EXCLUSION_CONNECTIVES:
            kind: Literal["exclusion", "comparison"] = "exclusion"
        elif folded in COMPARISON_CONNECTIVES:
            kind = "comparison"
        else:
            continue
        span = next((span for span in spans if span[0] >= token.end), None)
        if span is None:
            continue
        if folded in _COMPARING_VERBS or all(
            word.text.casefold() in FUNCTION_WORDS | transparent
            for word in word_tokens(variable[token.end : span[0]])
        ):
            governing.append(
                GoverningConnective(kind=kind, start=token.start, end=span[1], governed=span)
            )
    return tuple(governing)


def token_occurrences(tokens: Sequence[Token], text: str) -> list[tuple[int, int]]:
    """The character range of each span of `tokens` that `text` matches as a code label
    matches a query span (`dfo_data_tools.indexes.code_index.tokens.text_matches`): the same words, casefolded,
    and matching separators where `text` specifies them, so "Hong Kong SAR, China"
    has the entity "Hong Kong SAR, China". The span's last word may add a possessive
    ending: "France's" has the entity "France"."""
    count = len(word_tokens(text))
    if not count:
        return []
    word_at = [position for position, token in enumerate(tokens) if token.kind == "word"]
    occurrences: list[tuple[int, int]] = []
    for first in range(len(word_at) - count + 1):
        span = tokens[word_at[first] : word_at[first + count - 1] + 1]
        last = span[-1]
        bare = Token(
            text=_POSSESSIVE_RE.sub("", last.text), kind="word", start=last.start, end=last.end
        )
        if text_matches(text, span) or text_matches(text, (*span[:-1], bare)):
            occurrences.append((span[0].start, last.end))
    return occurrences


def declared_measures_named(text: str) -> list[NamedMeasure]:
    """The declared measures `text` names in the bound release, one entry per span, in text
    order.

    A measure noun's or partition label's names are its label and `also_called` entries,
    and each declared acronym (`CodeIndex.variable_aliases`) whose expansion is one of
    them (`_measure_names`): "GNI" names the noun "gross national income". An acronym whose
    expansion names no declared measure ("PPG") names none. A name occurs where its words
    stand whole in `text`, hyphens read as spaces and a last word's possessive allowed
    (`token_occurrences`). The longest declared name wins its words: an occurrence inside
    a longer occurrence names nothing, so "GDP growth" names "GDP growth" and not "GDP".
    A declaration one of whose names states a price basis ("GNI, PPP", "GDP, PPP") is named
    by its other names only in a text that names that basis (`_price_bases_in`): "GNI" alone
    names the WEO noun, and "GNI per capita PPP" names it and "GNI, PPP" together.
    A declared name in parentheses straight after an occurrence, as an acronym restating it,
    joins that occurrence (`_with_parenthesised_name`): "Potential gross domestic product
    (GDP)" names potential GDP alone. Occurrences that name the same declarations form one
    entry.

    The answer depends on `text` and the two indexes alone, so it is memoised by text for
    each pair of indexes (`_measures_named_in`)."""
    return list(_measures_named_in(get_index(), get_measure_index())(text))


def _measures_named_in(
    index: CodeIndex, measures: MeasureIndex
) -> Callable[[str], tuple[NamedMeasure, ...]]:
    """`declared_measures_named` over `index` and `measures`, memoised by text and built once
    per pair of indexes (`_measure_name_readers`). Neither index changes once loaded, so a
    memoised answer is the one a fresh read gives."""
    readers = _measure_name_readers(index)
    held = readers.get(id(measures))
    if held is not None and held[0] is measures:
        return held[1]
    reader = lru_cache(maxsize=_NAMED_TEXTS)(
        partial(_named_in, names=_measure_names(index, measures), index=index, measures=measures)
    )
    readers[id(measures)] = (measures, reader)
    return reader


def _named_in(
    text: str,
    *,
    names: Sequence[tuple[MeasurePartitionLabel, str, frozenset[str]]],
    index: CodeIndex,
    measures: MeasureIndex,
) -> tuple[NamedMeasure, ...]:
    """The measures of `names`, a name table (`_measure_names`), that `text` names, as
    `declared_measures_named` states. A name that requires a price basis names its entry
    only where `text` names one of those bases."""
    tokens = tokenize(text.replace("-", " "))
    named_bases = (
        _price_bases_in(text, index, measures) if any(basis for *_, basis in names) else frozenset()
    )
    found = [
        (entry, span)
        for entry, name, basis in names
        if not basis or basis & named_bases
        for span in token_occurrences(tokens, name)
    ]
    spans = {span for _entry, span in found}
    found = [(entry, _with_parenthesised_name(text, span, spans)) for entry, span in found]
    by_span: dict[tuple[int, int], dict[MeasurePartitionLabel, None]] = {}
    for entry, span in found:
        if not any(
            wider[0] <= span[0] and span[1] <= wider[1] and wider != span for _other, wider in found
        ):
            by_span.setdefault(span, {})[entry] = None
    by_alternatives: dict[tuple[MeasurePartitionLabel, ...], list[tuple[int, int]]] = {}
    for span, alternatives in sorted(by_span.items()):
        by_alternatives.setdefault(tuple(alternatives), []).append(span)
    return tuple(
        NamedMeasure(alternatives, tuple(spans)) for alternatives, spans in by_alternatives.items()
    )


def _measure_names(
    index: CodeIndex, measures: MeasureIndex
) -> tuple[tuple[MeasurePartitionLabel, str, frozenset[str]], ...]:
    """Each name of each partition label and measure noun of `measures`, with the entry it
    names, hyphens read as spaces, and the price bases it requires: its label, its
    `also_called` entries, and each of `index`'s declared acronyms
    (`CodeIndex.variable_aliases`) whose expansion is one of them. An entry one of whose
    names states a price basis (`_price_bases_in`) is keyed on it, and each of its names
    that states none requires it, so that name stands for the entry only beside its basis."""
    names: list[tuple[MeasurePartitionLabel, str, frozenset[str]]] = []
    for entry in (*measures.partition_labels, *measures.nouns):
        own = [entry.label, *entry.also_called]
        folded = {name.casefold() for name in own}
        own += [
            acronym
            for acronym, expansion in index.variable_aliases.items()
            if expansion.casefold() in folded
        ]
        bases = {name: _price_bases_in(name, index, measures) for name in own}
        basis = frozenset().union(*bases.values())
        names += [
            (
                entry,
                name.replace("-", " "),
                frozenset() if bases[name] else basis,
            )
            for name in own
        ]
    return tuple(names)


def _price_bases_in(text: str, index: CodeIndex, measures: MeasureIndex) -> frozenset[str]:
    """The price bases `text` names: each `measurementQualifier` value a one-row match reads
    (`match_qualifiers`) or a span naming a code and a measure value reads as its measure
    (`match_qualifier_readings`, "PPP"), with every value spelling its reading
    (`MeasureIndex.reading_set`)."""
    read = (
        *match_qualifiers(text, index, measures),
        *(reading.measure for reading in match_qualifier_readings(text, index, measures)),
    )
    return frozenset(
        value
        for match in read
        if match.code_system == PRICE_BASIS_AXIS
        for value in measures.reading_set(match.code_dcid)
    )


def holds_words(text: str, phrase: str) -> bool:
    """Whether `text` has `phrase`'s words as a run, read as a code label reads a query
    span (`token_occurrences`): "imputed multilateral aid" matches "multilateral", and
    "non-concessional flows" has no "concessional", since a hyphenated word is one
    token."""
    return bool(token_occurrences(tokenize(text), phrase))


def breakdown_spans(
    text: str,
    *,
    stops: Iterable[str] = (),
    connectives: Sequence[tuple[str, ...]] = BREAKDOWN_CONNECTIVES,
) -> tuple[BreakdownSpan, ...]:
    """Each breakdown span of `text`, in text order.

    A span starts after one of `connectives` (`BREAKDOWN_CONNECTIVES`) and runs to the
    next connective, a number (a year or a date), an occurrence of one of `stops` (the
    request's entity names) or the end. Its content words are its words less function
    words (`FUNCTION_WORDS`) and filler nouns (`BREAKDOWN_FILLER_NOUNS`). "under-five
    mortality by wealth quintile in Kenya" has one span, "wealth quintile", when `stops`
    includes "Kenya". A connective with no content word after it has no span ("by 2020").
    """
    tokens = word_tokens(text)
    folded = [token.text.casefold() for token in tokens]
    stopped = [span for stop in stops for span in _all_normalized_text_ranges(stop, text)]

    def connective_at(i: int) -> int:
        """The length in words of the connective at token `i`, or 0."""
        for connective in connectives:
            if tuple(folded[i : i + len(connective)]) == connective:
                return len(connective)
        return 0

    def ends_span(i: int) -> bool:
        token = tokens[i]
        return (
            connective_at(i) > 0
            or any(char.isdigit() for char in token.text)
            or any(_ranges_overlap((token.start, token.end), span) for span in stopped)
        )

    spans: list[BreakdownSpan] = []
    i = 0
    while i < len(tokens):
        width = connective_at(i)
        if not width:
            i += 1
            continue
        first = i + width
        end = first
        while end < len(tokens) and not ends_span(end):
            end += 1
        content = [
            j
            for j in range(first, end)
            if folded[j] not in FUNCTION_WORDS and folded[j] not in BREAKDOWN_FILLER_NOUNS
        ]
        if content:
            spans.append(
                BreakdownSpan(
                    phrase=text[tokens[i].start : tokens[content[-1]].end],
                    words=tuple(folded[j] for j in content),
                )
            )
        i = end
    return tuple(spans)


def match_unsupported_qualifier_phrases(
    text: str, *, terms: Collection[str], read: Collection[tuple[int, int]] = ()
) -> tuple[str, ...]:
    """Return each word of ``text`` that is one of ``terms``, the words a code system declares
    it has no vocabulary for (`CodeSystemDeclaration.no_vocabulary_terms`), in text order.

    Each term is compared with whole word tokens, so ``non-concessionality`` and
    ``non-concessional-like`` do not match the term ``non-concessional``. A word inside one
    of the character ranges ``read`` (a span read as a code) is skipped, as "climate" in
    "investment climate" is part of a code's name.
    """
    return tuple(
        token.text
        for token in word_tokens(text)
        if _normalize(token.text) in terms
        and not any(_ranges_overlap((token.start, token.end), span) for span in read)
    )


def measure_value_names(measure_index: MeasureIndex, dcid: str) -> list[tuple[str, ...]]:
    """The folded words (`fold_word`) of each name of `dcid`'s reading, in order: the label
    and each synonym of every value on its axis that spells the reading
    (`MeasureIndex.reading_set`)."""
    reading = measure_index.reading_set(dcid)
    axes = {row.axis for row in measure_index.values if row.dcid == dcid}
    return [
        tuple(fold_word(word.text) for word in word_tokens(text))
        for row in measure_index.values
        if row.axis in axes and row.dcid in reading
        for text in (row.label, *row.synonyms)
    ]


def measure_values_named(text: str, measure_index: MeasureIndex) -> frozenset[str]:
    """The canonical matchable measure values `text` names: a value `text` has a whole
    name of (`measure_value_names`) or a declared `MeasureValueText.named_by` text of as a
    run of its words. "attributed climate finance" and "imputed multilateral climate
    finance" name `attributedAmount`, whose `named_by` are "attributed" and "imputed
    multilateral". "climate finance" names none.

    `text` is one stretch, a part's variable or a stretch no reader claims
    (`source_spans.unclaimed_stretches`), and a name after a negation cue in it
    (`function_words.NEGATION_CUE`) names nothing: "climate finance commitments excluding
    attributed amounts" names `Commitment` alone."""
    cue = NEGATION_CUE.search(text)
    read = text if cue is None else text[: cue.start()]
    words = [fold_word(token.text) for token in word_tokens(read)]
    named: set[str] = set()
    for value in measure_index.values:
        if value.same_reading_as is not None or not value.matchable:
            continue
        declared = MEASURE_VALUE_TEXT.get(value.dcid)
        names = [
            *measure_value_names(measure_index, value.dcid),
            *(
                tuple(fold_word(word.text) for word in word_tokens(named_by))
                for named_by in (declared.named_by if declared is not None else ())
            ),
        ]
        if any(_holds_run(words, name) for name in names):
            named.add(value.dcid)
    return frozenset(named)


def _code_phrase_words(index: CodeIndex) -> int:
    """The longest label or synonym of a code row of `index`, in words, or 1 for an index
    with no codes. Built once per index: every matching call reads it (`_lexicon`), and
    tokenising every code text takes milliseconds a call."""
    key = id(index)
    cached = _code_phrase_words_cache.get(key)
    if cached is not None:
        return cached
    cached = max(
        (len(word_tokens(text)) for row in index.codes for text in (row.label, *row.synonyms)),
        default=1,
    )
    _code_phrase_words_cache[key] = cached
    weakref.finalize(index, _code_phrase_words_cache.pop, key, None)
    return cached


def _max_phrase_words(index: CodeIndex, measure_index: MeasureIndex | None) -> int:
    """The longest label or synonym `index` or `measure_index` includes, in
    words -- bounds the span width the matcher ever tries, without
    hardcoding a width tuned to any one code system's or measure family's
    vocabulary. A measure value with `matchable=False` is excluded: its
    label is never a span the matcher looks for, so it must not widen the
    span width tried on account of a text no lookup will ever resolve to
    it."""
    longest = _code_phrase_words(index)
    if measure_index is not None:
        for row in measure_index.values:
            if not row.matchable:
                continue
            for text in (row.label, *row.synonyms):
                longest = max(longest, len(word_tokens(text)))
    return longest


def _lexicon(index: CodeIndex, measure_index: MeasureIndex | None) -> _Lexicon:
    return _Lexicon(
        index=index,
        measure_index=measure_index,
        measure_lookup=_measure_lookup(measure_index),
        system_markers=_all_system_markers(index),
        max_width=_max_phrase_words(index, measure_index),
    )


@dataclass(frozen=True, slots=True)
class VocabularyReading:
    """How one vocabulary reads a query: every claimed span, the one-row matches among
    them, and the all-code ties, each in query order.

    A vocabulary is the set of constraint properties one shape declares. Read alone, it
    gives a shape the codes its systems name: "bilateral ODA grants" reads ODA
    (`CRSTypeOfFlow10`) and a "grants" tie of two finance types on a CRS shape, and the
    DAC1 aid type 11016 on a DAC1 shape. A tie remains only where the shape's systems
    share a text. A measure value keeps its reading in every code system together, so a
    word another system's longer label covers names no measure value in any vocabulary:
    "gross" in "gross national income", a CRS type of finance, is not the netting basis.
    """

    spans: tuple[QualifierSpan, ...]
    matches: tuple[QualifierMatch, ...]
    ties: tuple[QualifierTie, ...]


def _read(
    query: str,
    lexicon: _Lexicon,
    vocabulary: AbstractSet[str] | None,
    measure_spans: tuple[_RawSpan, ...] | None = None,
    *,
    located: bool = False,
    datasets: Collection[str] = (),
) -> VocabularyReading:
    """`_recognise_raw`'s scan of `query` in `vocabulary`, binding codes within the rows of
    `datasets`, projected to spans, one-row matches and ties (`_project`).

    `measure_spans`, the one-measure-value spans of the scan in every code system, replace
    the vocabulary scan's measure spans. A vocabulary drops a foreign code row, but the measure reading of the
    words that row's label covers stays that of every system together. One overlapping a
    span the vocabulary reads is left out.
    """
    raw = (
        _scan_everywhere(query, lexicon)
        if vocabulary is None
        else _recognise_raw(query, lexicon, vocabulary, datasets)
    )
    if measure_spans is not None:
        kept = [r for r in raw if not _is_measure_span(r)]
        kept += [
            m
            for m in measure_spans
            if not any(_ranges_overlap((m.start, m.end), (r.start, r.end)) for r in kept)
        ]
        raw = tuple(sorted(kept, key=lambda item: item.start))
    return _project(raw, located=located)


def _row_match(raw: _RawSpan, position: int, *, located: bool) -> QualifierMatch:
    """The `QualifierMatch` of `raw`'s row at `position`, with `raw`'s offsets when
    `located`."""
    row = raw.rows[position]
    return QualifierMatch(
        code_system=_row_system(row),
        code_dcid=row.dcid,
        label=row.label,
        source=raw.sources[position],
        matched_text=raw.matched_text,
        start=raw.start if located else None,
        end=raw.end if located else None,
    )


def _project(raw: tuple[_RawSpan, ...], *, located: bool) -> VocabularyReading:
    """A scan's spans, projected to spans, one-row matches and ties: the spans naming two
    or more rows, every one a `CodeRow`. Matches include their offsets when `located`."""
    return VocabularyReading(
        spans=tuple(
            QualifierSpan(matched_text=r.matched_text, start=r.start, end=r.end, rows=r.rows)
            for r in raw
        ),
        matches=tuple(_row_match(r, 0, located=located) for r in raw if len(r.rows) == 1),
        ties=tuple(
            QualifierTie(
                matched_text=r.matched_text,
                rows=tuple(
                    _row_match(r, position, located=located) for position in range(len(r.rows))
                ),
            )
            for r in raw
            if len(r.rows) > 1 and all(isinstance(row, CodeRow) for row in r.rows)
        ),
    )


@dataclass(frozen=True, slots=True)
class TextReading:
    """One text read in every code system together (`everywhere`) and in each vocabulary
    (`by_vocabulary`)."""

    everywhere: VocabularyReading
    by_vocabulary: dict[frozenset[str], VocabularyReading]


def read_by_vocabulary(
    texts: Iterable[str],
    index: CodeIndex,
    measure_index: MeasureIndex | None = None,
    *,
    vocabularies: Iterable[frozenset[str]],
    datasets: Mapping[frozenset[str], Collection[str]] | None = None,
) -> tuple[TextReading, ...]:
    """Each of `texts` read in every code system and in each of `vocabularies`, one scan per
    text and distinct vocabulary, with the lookup tables built once for the call.

    Each vocabulary's reading sees only its code systems (`VocabularyReading`), so a
    shape reads a text in its systems' labels and never receives two readings of one
    token from two parses. It reads only the codes a shape built from the rows of its
    `datasets` entry can bind (`bindable_codes`), every row for a vocabulary `datasets`
    does not map (`retrieval.bound_values.vocabulary_datasets`). Measure values take the
    reading in every code system, shared by every vocabulary. Each match and tie row includes its offsets in its text. The scan
    in every code system is kept per text (`_scan_everywhere`), so recall's reading of a
    variable (`interpret._detect`) and the bind phase's share one scan.
    """
    lexicon = _lexicon(index, measure_index)
    vocabularies = tuple(dict.fromkeys(vocabularies))
    readings: list[TextReading] = []
    for text in texts:
        everywhere = _scan_everywhere(text, lexicon)
        measure_spans = tuple(span for span in everywhere if _is_measure_span(span))
        readings.append(
            TextReading(
                everywhere=_project(everywhere, located=True),
                by_vocabulary={
                    vocabulary: _read(
                        text,
                        lexicon,
                        vocabulary,
                        measure_spans,
                        located=True,
                        datasets=(datasets or {}).get(vocabulary, ()),
                    )
                    for vocabulary in vocabularies
                },
            )
        )
    return tuple(readings)


def match_qualifiers(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[QualifierMatch, ...]:
    """Every unambiguous code-row or measure-value recognition in `query`, in every code
    system, in the order the query text names them -- sorted by each match's start
    position, independent of the order either internal pass discovers them in. This is the
    one-row projection of the spans `read_by_vocabulary` reads in every system: ambiguous
    candidates (a text or code string resolving to more than one row) are skipped, not
    guessed. A text two systems share
    ("ODA") is a tie here. `read_by_vocabulary` reads it once per shape vocabulary.
    """
    return _read(query, _lexicon(index, measure_index), None).matches


def read_qualifiers(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...]]:
    """`match_qualifiers` and `match_qualifier_ties` of `query`, from one scan."""
    reading = _read(query, _lexicon(index, measure_index), None)
    return reading.matches, reading.ties


def _token_at(phrase: str, offset: int) -> int:
    """The index, in `word_tokens(phrase)`, of the word containing character `offset`.
    The offsets a `QualifierSpan` includes always start and end inside one of the
    phrase's words."""
    for position, token in enumerate(word_tokens(phrase)):
        if token.start <= offset < token.end:
            return position
    return -1


def _marker_tokens_before(phrase: str, code_start: int, code_system: str) -> set[int]:
    """The positions before `code_start` occupied by some word of
    `code_system`'s name, split on camelCase boundaries
    ("crsTypeOfFinance" yields "crs", "type", "of", "finance"), casefolded --
    the words the phrase spends on naming the code system the bare token
    after them resolves under. Computed from the token positions rather than
    from raw character offsets, so a word of that name written after the
    code is never read as one.
    """
    words = {word.casefold() for word in _CAMEL_WORD_RE.findall(code_system)}
    return {
        position
        for position, token in enumerate(word_tokens(phrase)[:code_start])
        if token.text.casefold() in words
    }


def is_coded_only_phrase(
    phrase: str, index: CodeIndex, measure_index: MeasureIndex | None
) -> tuple[tuple[QualifierSpan, ...], tuple[QualifierMatch, ...]] | None:
    """Return the phrase's spans and matches if it contains only codes, system names, and fillers.

    Bare codes require an earlier system-name word. The whole phrase must be
    accounted for. Ranking text around a code causes rejection. Label and
    synonym matches, including measure values, cannot pass this test. On
    success, return the recognitions so callers can build a sidecar without a
    second scan.
    """
    reading = _read(phrase, _lexicon(index, measure_index), None)
    spans, matches = reading.spans, reading.matches
    code_pairs = {(m.matched_text, m.code_dcid) for m in matches if m.source == "code"}
    resolved: list[tuple[QualifierSpan, CodeRow]] = []
    for span in spans:
        row = span.rows[0] if len(span.rows) == 1 else None
        if isinstance(row, CodeRow) and (span.matched_text, row.dcid) in code_pairs:
            resolved.append((span, row))
    if not resolved:
        return None
    tokens = [token.text for token in word_tokens(phrase)]
    accounted: set[int] = set()
    for span, row in resolved:
        code_start = _token_at(phrase, span.start)
        accounted.update(range(code_start, _token_at(phrase, span.end - 1) + 1))
        accounted.update(_marker_tokens_before(phrase, code_start, row.code_system))
    if not all(
        position in accounted or token.casefold() in _PHRASE_FILLER_WORDS
        for position, token in enumerate(tokens)
    ):
        return None
    return spans, matches


def label_runs(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[tuple[int, int], ...]:
    """The character ranges of `query` a code or measure row names, as the scan in every
    system claims them (`_recognise_raw`), and those a run of its words names a party of
    `index` (`_party_lookup`): "official development assistance excluding debt relief" (DAC2a
    aid type 250) and "non-DAC countries" are each one run. A party run is at most
    the longest party label."""
    runs = [
        (span.start, span.end) for span in _scan_everywhere(query, _lexicon(index, measure_index))
    ]
    parties, longest = _party_lookup(index)
    tokens = tokenize(query)
    words = [position for position, token in enumerate(tokens) if token.kind == "word"]
    runs.extend(
        (tokens[start].start, tokens[stop].end)
        for first, start in enumerate(words)
        for stop in words[first : first + longest]
        if parties.get(tokens[start : stop + 1])
    )
    return tuple(runs)


def match_qualifier_ties(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[QualifierTie, ...]:
    """Every ambiguous, all-`CodeRow` span in `query`'s text -- the
    ambiguous counterpart to `match_qualifiers`' unambiguous one-row
    projection, sorted the same way, by each tie's start position.

    A caller with independent grounds to believe the vocabulary is in play
    (the same grounds `match_qualifiers`' module docstring
    requires before admitting an ordinary match) may surface a `QualifierTie`
    to the bind model as a closed set of alternatives instead of leaving the
    span refused. "budget support" (`CRSCooperationModalityA` and
    `CRSPurposeCode510`) yields one tie of two rows. "debt relief" (three
    code systems) yields a tie of four. A span touching a `MeasureValueRow`
    -- a same-axis measure conflict -- is never a tie: `_measure_query_matches`
    (region/pipeline.py) owns that case instead. See `_recognise_raw` for
    the shared two-pass algorithm both projections read from. This reads every code
    system. `read_by_vocabulary` reads one shape vocabulary at a time.
    """
    return _read(query, _lexicon(index, measure_index), None).ties


def qualifier_occurrences(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[dict[str, object], ...]:
    """Every place in `query` where a row of any code system or measure names a word, with
    nothing claimed, as JSON-safe records in query order.

    A label or synonym record has a run of words, as its tokens joined by single spaces
    with the separators between them, the rows its exact text names and the rows its text
    less one trailing "s" names. A bare-code record has a word and every row whose code
    it is in a system an earlier word marks. Records whose word ranges overlap, directly
    or through others, form a group. Each record identifies its group's ordinal, its word
    offset from the group's first word and its width in words, and no position in
    `query`: a word outside every record moves no record.

    Each vocabulary's reading of `query` (`read_by_vocabulary`), and the reading in every
    system together, is a function of these records, whatever systems a shape declares.
    A scan claims and ties only within a group, and a bare code's marker is already in its
    rows. A key on them separates any two texts some vocabulary reads apart and stays equal
    for texts every vocabulary reads alike: "ODA to Kenya" and "show me ODA to Kenya".
    """
    lexicon = _lexicon(index, measure_index)
    tokens = tokenize(query)
    word_at = tuple(position for position, token in enumerate(tokens) if token.kind == "word")
    words = tuple(tokens[position].text for position in word_at)

    def rows(span: Sequence[Token] | None) -> list[list[str]]:
        if span is None:
            return []
        found = index.codes_by_tokens(span) + lexicon.measure_lookup.get(span)
        return [_row_key(row) for row in found]

    # (word start, width in words, record) for every place a row identifies a word.
    found: list[tuple[int, int, dict[str, object]]] = []
    for start in range(len(words)):
        for width in range(1, min(lexicon.max_width, len(words) - start) + 1):
            span = tokens[word_at[start] : word_at[start + width - 1] + 1]
            exact = rows(span)
            singular_rows = rows(singular(span))
            if exact or singular_rows:
                found.append(
                    (
                        start,
                        width,
                        {
                            "text": " ".join(token.text for token in span),
                            "rows": exact,
                            "singular_rows": singular_rows,
                        },
                    )
                )
    for i, word in enumerate(words):
        systems = _preceding_marker_systems(words, i, lexicon.system_markers)
        if not systems:
            continue
        folded = word.casefold()
        codes = [
            _row_key(row)
            for row in index.codes
            if row.code_system in systems and row.code is not None and row.code.casefold() == folded
        ]
        if codes:
            found.append((i, 1, {"text": word, "code_rows": codes}))
    found.sort(key=lambda item: (item[0], item[1]))
    records: list[dict[str, object]] = []
    group, group_start, group_end = -1, 0, 0
    for start, width, record in found:
        if start >= group_end:
            group, group_start = group + 1, start
        group_end = max(group_end, start + width)
        records.append({"group": group, "offset": start - group_start, "width": width, **record})
    return tuple(records)


def match_qualifier_readings(
    query: str,
    index: CodeIndex,
    measure_index: MeasureIndex | None = None,
    *,
    located: bool = False,
) -> tuple[QualifierReadings, ...]:
    """Every span of `query` naming one code row and one measure value, in query order,
    each reading including its offsets in `query` when `located`.

    A span naming any other mix of rows stays refused. See `QualifierReadings` for how a
    caller chooses between the two readings.
    """
    raw = _scan_everywhere(query, _lexicon(index, measure_index))
    readings: list[QualifierReadings] = []
    for r in raw:
        if len(r.rows) != 2:
            continue
        matches = {
            isinstance(row, CodeRow): _row_match(r, position, located=located)
            for position, row in enumerate(r.rows)
        }
        if len(matches) == 2:
            readings.append(
                QualifierReadings(
                    matched_text=r.matched_text, code=matches[True], measure=matches[False]
                )
            )
    return tuple(readings)
