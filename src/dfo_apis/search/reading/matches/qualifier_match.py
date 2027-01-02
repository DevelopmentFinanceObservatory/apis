"""Match code and measure text without deciding whether a query uses that vocabulary.

Callers need independent reason to admit a matched code system. Matching reads token sequences
without stemming; only an exact miss may try one trailing `s`, and an exact ambiguous match stays
ambiguous. Bare codes need an earlier word that marks their system.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Literal

from dfo_apis.search.reading.matches.qualifier_lookup import (
    BREAKDOWN_CONNECTIVES,
    BREAKDOWN_FILLER_NOUNS,
    CAMEL_WORD_RE,
    COMPARING_VERBS,
    COMPARISON_CONNECTIVES,
    EXCLUSION_CONNECTIVES,
    NAMED_TEXTS,
    PHRASE_FILLER_WORDS,
    POSSESSIVE_RE,
    BreakdownSpan,
    GoverningConnective,
    Lexicon,
    Located,
    MatchSource,
    NamedMeasure,
    QualifierSpan,
    RawSpan,
    all_normalized_text_ranges,
    all_system_markers,
    code_phrase_words_cache,
    holds_run,
    is_measure_span,
    measure_lookup,
    measure_name_readers,
    normalize,
    party_lookup,
    ranges_overlap,
    recognise_raw,
    row_system,
    scan_everywhere,
    with_parenthesised_name,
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
    text_matches,
    tokenize,
    word_tokens,
)
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS


@dataclass(frozen=True, slots=True)
class QualifierMatch:
    """One unambiguous code or measure-text match.

    `code_dcid` and `label` are graph text safe for prompts; `matched_text` is raw query text and
    stays out. Offsets do not take part in equality. `posted` marks a code posted by number, and
    `compared` one compared with another sector, which no set joins.
    """

    code_system: str
    code_dcid: str
    label: str
    source: MatchSource
    matched_text: str
    start: int | None = field(default=None, compare=False)
    end: int | None = field(default=None, compare=False)
    posted: bool = field(default=False, compare=False)
    shown: str | None = field(default=None, compare=False)
    compared: bool = field(default=False, compare=False)

    @property
    def phrase(self) -> str:
        return normalize(self.matched_text)


@dataclass(frozen=True, slots=True)
class QualifierTie:
    """An ambiguous span of code rows only, offered as closed alternatives."""

    matched_text: str
    rows: tuple[QualifierMatch, ...]

    @property
    def phrase(self) -> str:
        return normalize(self.matched_text)


@dataclass(frozen=True, slots=True)
class QualifierReadings:
    """A span naming one code and one measure value, such as "PPP". Only a shape can choose."""

    matched_text: str
    code: QualifierMatch
    measure: QualifierMatch


@dataclass(frozen=True, slots=True)
class CodedQualifier:
    """Offsets refer to `phrase`, not the consumer's variable text."""

    phrase: str
    spans: tuple[QualifierSpan, ...]
    matches: tuple[QualifierMatch, ...]

    @property
    def posted(self) -> QualifierMatch | None:
        return next((match for match in self.matches if match.posted), None)

    @property
    def shown(self) -> str:
        return (self.posted.shown if self.posted else None) or self.phrase


def recall_text(variable: str, qualifiers: tuple[CodedQualifier, ...] | None) -> str:
    """The variable with missing qualifier phrases appended, for free-text retrieval only."""
    if not qualifiers:
        return variable
    composed = variable
    for qualifier in qualifiers:
        phrase = qualifier.shown
        if normalize(phrase) in normalize(composed):
            continue
        composed = f"{composed} {phrase}"
    return composed


def governing_connectives(
    variable: str, matches: Iterable[Located], *, transparent: frozenset[str] = frozenset()
) -> tuple[GoverningConnective, ...]:
    """Exclusion and comparison connectives followed by a located match, in variable order.

    Only function and `transparent` words may stand between, except that a comparing verb names its
    first object at any distance.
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
        if folded in COMPARING_VERBS or all(
            word.text.casefold() in FUNCTION_WORDS | transparent
            for word in word_tokens(variable[token.end : span[0]])
        ):
            governing.append(
                GoverningConnective(kind=kind, start=token.start, end=span[1], governed=span)
            )
    return tuple(governing)


def token_occurrences(tokens: Sequence[Token], text: str) -> list[tuple[int, int]]:
    """Ranges matching `text` as a code label matches, with a possessive allowed on the last word."""
    count = len(word_tokens(text))
    if not count:
        return []
    word_at = [position for position, token in enumerate(tokens) if token.kind == "word"]
    occurrences: list[tuple[int, int]] = []
    for first in range(len(word_at) - count + 1):
        span = tokens[word_at[first] : word_at[first + count - 1] + 1]
        last = span[-1]
        bare = Token(
            text=POSSESSIVE_RE.sub("", last.text), kind="word", start=last.start, end=last.end
        )
        if text_matches(text, span) or text_matches(text, (*span[:-1], bare)):
            occurrences.append((span[0].start, last.end))
    return occurrences


def declared_measures_named(text: str) -> list[NamedMeasure]:
    """The declared measures `text` names, one entry per span, in text order.

    The longest declared name wins its words, so "GDP growth" is not "GDP". A declaration with a
    price basis in a name is named by its other names only when the text names that basis.
    """
    return list(_measures_named_in(get_index(), get_measure_index())(text))


def _measures_named_in(
    index: CodeIndex, measures: MeasureIndex
) -> Callable[[str], tuple[NamedMeasure, ...]]:
    """Memoising is safe because neither index changes once loaded."""
    readers = measure_name_readers(index)
    held = readers.get(id(measures))
    if held is not None and held[0] is measures:
        return held[1]
    reader = lru_cache(maxsize=NAMED_TEXTS)(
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
    tokens = tokenize(text.replace("-", " "))
    named_bases = (
        price_bases_in(text, index, measures) if any(basis for *_, basis in names) else frozenset()
    )
    found = [
        (entry, span)
        for entry, name, basis in names
        if not basis or basis & named_bases
        for span in token_occurrences(tokens, name)
    ]
    spans = {span for _entry, span in found}
    found = [(entry, with_parenthesised_name(text, span, spans)) for entry, span in found]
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
    """Names with the price bases they require: an entry with a basis in one name requires it for
    all the others.
    """
    names: list[tuple[MeasurePartitionLabel, str, frozenset[str]]] = []
    for entry in (*measures.partition_labels, *measures.nouns):
        own = [entry.label, *entry.also_called]
        folded = {name.casefold() for name in own}
        own += [
            acronym
            for acronym, expansion in index.variable_aliases.items()
            if expansion.casefold() in folded
        ]
        bases = {name: price_bases_in(name, index, measures) for name in own}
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


def price_bases_in(text: str, index: CodeIndex, measures: MeasureIndex) -> frozenset[str]:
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
    """A hyphenated word is one token: "non-concessional" has no "concessional"."""
    return bool(token_occurrences(tokenize(text), phrase))


def breakdown_spans(
    text: str,
    *,
    stops: Iterable[str] = (),
    connectives: Sequence[tuple[str, ...]] = BREAKDOWN_CONNECTIVES,
) -> tuple[BreakdownSpan, ...]:
    """The spans a breakdown connective governs, in text order.

    A span runs to the next connective, a number, one of `stops` or the end. A connective with no
    content word after it has none.
    """
    tokens = word_tokens(text)
    folded = [token.text.casefold() for token in tokens]
    stopped = [span for stop in stops for span in all_normalized_text_ranges(stop, text)]

    def connective_at(i: int) -> int:
        for connective in connectives:
            if tuple(folded[i : i + len(connective)]) == connective:
                return len(connective)
        return 0

    def ends_span(i: int) -> bool:
        token = tokens[i]
        return (
            connective_at(i) > 0
            or any(char.isdigit() for char in token.text)
            or any(ranges_overlap((token.start, token.end), span) for span in stopped)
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
    """Words a code system declares it has no vocabulary for, as whole tokens.

    Words inside `read` ranges are part of a code's name.
    """
    return tuple(
        token.text
        for token in word_tokens(text)
        if normalize(token.text) in terms
        and not any(ranges_overlap((token.start, token.end), span) for span in read)
    )


def measure_value_names(measure_index: MeasureIndex, dcid: str) -> list[tuple[str, ...]]:
    reading = measure_index.reading_set(dcid)
    axes = {row.axis for row in measure_index.values if row.dcid == dcid}
    return [
        tuple(fold_word(word.text) for word in word_tokens(text))
        for row in measure_index.values
        if row.axis in axes and row.dcid in reading
        for text in (row.label, *row.synonyms)
    ]


def measure_values_named(text: str, measure_index: MeasureIndex) -> frozenset[str]:
    """The matchable measure values `text` names.

    `text` is one stretch, and a name after a negation cue in it names nothing.
    """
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
        if any(holds_run(words, name) for name in names):
            named.add(value.dcid)
    return frozenset(named)


def _code_phrase_words(index: CodeIndex) -> int:
    """Cached because every matching call reads it and tokenising every code text is slow."""
    key = id(index)
    cached = code_phrase_words_cache.get(key)
    if cached is not None:
        return cached
    cached = max(
        (len(word_tokens(text)) for row in index.codes for text in (row.label, *row.synonyms)),
        default=1,
    )
    code_phrase_words_cache[key] = cached
    weakref.finalize(index, code_phrase_words_cache.pop, key, None)
    return cached


def max_phrase_words(index: CodeIndex, measure_index: MeasureIndex | None) -> int:
    """Unmatchable measure values must not widen the span."""
    longest = _code_phrase_words(index)
    if measure_index is not None:
        for row in measure_index.values:
            if not row.matchable:
                continue
            for text in (row.label, *row.synonyms):
                longest = max(longest, len(word_tokens(text)))
    return longest


def _lexicon(index: CodeIndex, measure_index: MeasureIndex | None) -> Lexicon:
    return Lexicon(
        index=index,
        measure_index=measure_index,
        measure_lookup=measure_lookup(measure_index),
        system_markers=all_system_markers(index),
        max_width=max_phrase_words(index, measure_index),
    )


@dataclass(frozen=True, slots=True)
class VocabularyReading:
    """How one vocabulary, the properties one shape declares, reads a query.

    Measure values keep their reading across all systems, so "gross" in "gross national income" is
    not the netting basis.
    """

    spans: tuple[QualifierSpan, ...]
    matches: tuple[QualifierMatch, ...]
    ties: tuple[QualifierTie, ...]


def _read(
    query: str,
    lexicon: Lexicon,
    vocabulary: AbstractSet[str] | None,
    measure_spans: tuple[RawSpan, ...] | None = None,
    *,
    located: bool = False,
    datasets: Collection[str] = (),
) -> VocabularyReading:
    """`measure_spans`, from the scan over every system, replace the vocabulary scan's."""
    raw = (
        scan_everywhere(query, lexicon)
        if vocabulary is None
        else recognise_raw(query, lexicon, vocabulary, datasets)
    )
    if measure_spans is not None:
        kept = [r for r in raw if not is_measure_span(r)]
        kept += [
            m
            for m in measure_spans
            if not any(ranges_overlap((m.start, m.end), (r.start, r.end)) for r in kept)
        ]
        raw = tuple(sorted(kept, key=lambda item: item.start))
    return _project(raw, located=located)


def _row_match(raw: RawSpan, position: int, *, located: bool) -> QualifierMatch:
    row = raw.rows[position]
    return QualifierMatch(
        code_system=row_system(row),
        code_dcid=row.dcid,
        label=row.label,
        source=raw.sources[position],
        matched_text=raw.matched_text,
        start=raw.start if located else None,
        end=raw.end if located else None,
    )


def _project(raw: tuple[RawSpan, ...], *, located: bool) -> VocabularyReading:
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
    """Each text read in every system and in each of `vocabularies`.

    A vocabulary's reading sees only its systems and the codes its `datasets` can bind, so a shape
    never receives two readings of one token. Recall and bind share the cached everywhere scan.
    """
    lexicon = _lexicon(index, measure_index)
    vocabularies = tuple(dict.fromkeys(vocabularies))
    readings: list[TextReading] = []
    for text in texts:
        everywhere = scan_everywhere(text, lexicon)
        measure_spans = tuple(span for span in everywhere if is_measure_span(span))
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
    """Every unambiguous code or measure recognition in `query`, over every system, in text order."""
    return _read(query, _lexicon(index, measure_index), None).matches


def read_qualifiers(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...]]:
    reading = _read(query, _lexicon(index, measure_index), None)
    return reading.matches, reading.ties


def _token_at(phrase: str, offset: int) -> int:
    for position, token in enumerate(word_tokens(phrase)):
        if token.start <= offset < token.end:
            return position
    return -1


def _marker_tokens_before(phrase: str, code_start: int, code_system: str) -> set[int]:
    """Positions are computed from tokens, so a name word written after the code is never counted."""
    words = {word.casefold() for word in CAMEL_WORD_RE.findall(code_system)}
    return {
        position
        for position, token in enumerate(word_tokens(phrase)[:code_start])
        if token.text.casefold() in words
    }


def is_coded_only_phrase(
    phrase: str, index: CodeIndex, measure_index: MeasureIndex | None
) -> tuple[tuple[QualifierSpan, ...], tuple[QualifierMatch, ...]] | None:
    """The phrase's spans and matches if it contains only codes, system names and fillers.

    Label, synonym and measure matches cannot pass.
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
        position in accounted or token.casefold() in PHRASE_FILLER_WORDS
        for position, token in enumerate(tokens)
    ):
        return None
    return spans, matches


def label_runs(
    query: str, index: CodeIndex, measure_index: MeasureIndex | None = None
) -> tuple[tuple[int, int], ...]:
    """Ranges that a code, measure or party label claims, each one run."""
    runs = [
        (span.start, span.end) for span in scan_everywhere(query, _lexicon(index, measure_index))
    ]
    parties, longest = party_lookup(index)
    tokens = tokenize(query)
    words = [position for position, token in enumerate(tokens) if token.kind == "word"]
    runs.extend(
        (tokens[start].start, tokens[stop].end)
        for first, start in enumerate(words)
        for stop in words[first : first + longest]
        if parties.get(tokens[start : stop + 1])
    )
    return tuple(runs)


def match_qualifier_readings(
    query: str,
    index: CodeIndex,
    measure_index: MeasureIndex | None = None,
    *,
    located: bool = False,
) -> tuple[QualifierReadings, ...]:
    raw = scan_everywhere(query, _lexicon(index, measure_index))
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
