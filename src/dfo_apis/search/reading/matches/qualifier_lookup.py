from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, Protocol

from dfo_apis.search.reading.words.normalise import casefolded_words
from dfo_data_tools.indexes.code_index.model.declared_words import CODE_SYNONYMS_WITHIN_VOCABULARY
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    MeasureIndex,
    MeasurePartitionLabel,
    MeasureValueRow,
    StatVarRow,
)
from dfo_data_tools.indexes.code_index.tokens import (
    Token,
    TokenLookup,
    singular,
    text_matches,
    tokenize,
)
from dfo_data_tools.platform.runtime.lru_memo import LruMemo

MatchSource = Literal["code", "label", "synonym"]


MatchableRow = CodeRow | MeasureValueRow


@dataclass(frozen=True, slots=True)
class QualifierSpan:
    """Every row named by one span. The offsets keep repeated phrases distinct."""

    matched_text: str
    start: int
    end: int
    rows: tuple[MatchableRow, ...]


@dataclass(frozen=True, slots=True)
class RawSpan:
    start: int
    end: int
    matched_text: str
    rows: tuple[MatchableRow, ...]
    sources: tuple[MatchSource, ...]


CAMEL_WORD_RE = re.compile(r"[A-Z][a-z0-9]*|[a-z0-9]+")


_LABEL_WORD_RE = re.compile(r"[a-z0-9]+")


# Connectives joining two code spans: union reads both, exclusion removes the second, comparison
# sets them side by side. The coverage rule counts one between code spans as read.
UNION_CONNECTIVES = frozenset({"and", "or", "/", ",", "&", "plus", "including"})


EXCLUSION_CONNECTIVES = frozenset({"excluding", "except", "without"})


COMPARISON_CONNECTIVES = frozenset({"compare", "compared", "versus", "vs"})


CONNECTIVES = UNION_CONNECTIVES | EXCLUSION_CONNECTIVES | COMPARISON_CONNECTIVES


# The comparison connectives that name what they compare at any distance after them.
COMPARING_VERBS = frozenset({"compare", "compared"})


JoinKind = Literal["union", "exclusion", "comparison", "other"]


class Located(Protocol):
    @property
    def start(self) -> int | None: ...

    @property
    def end(self) -> int | None: ...


@dataclass(frozen=True, slots=True)
class GoverningConnective:
    """An exclusion or comparison connective and the first match after it; `variable[start:end]` is
    the phrase no binding expresses.
    """

    kind: Literal["exclusion", "comparison"]
    start: int
    end: int
    governed: tuple[int, int]


def joins(
    variable: str,
    matches: Sequence[Located],
    governing: Sequence[GoverningConnective],
    *,
    transparent: frozenset[str] = frozenset(),
) -> tuple[JoinKind, ...]:
    """How each adjacent pair of `matches` is joined.

    A union only when every word between them is a union connective or `transparent`; a governing
    connective passes its kind along the unions after it.
    """
    kinds: list[JoinKind] = []
    for first, second in pairwise(matches):
        assert first.end is not None and second.start is not None
        between = next(
            (
                connective
                for connective in governing
                if connective.governed == (second.start, second.end)
                and first.end <= connective.start
            ),
            None,
        )
        if between is not None:
            kinds.append(between.kind)
            continue
        tokens = [
            token
            for token in tokenize(variable[first.end : second.start])
            if token.text.casefold() not in transparent
        ]
        if not tokens or not all(t.text.casefold() in UNION_CONNECTIVES for t in tokens):
            kinds.append("other")
            continue
        leading = next((c.kind for c in governing if c.governed == (first.start, first.end)), None)
        if leading is None and kinds and kinds[-1] in ("exclusion", "comparison"):
            leading = kinds[-1]
        kinds.append(leading or "union")
    return tuple(kinds)


def normalize(text: str) -> str:
    return text.strip().casefold()


def all_normalized_text_ranges(needle: str, haystack: str) -> list[tuple[int, int]]:
    """Every occurrence of `needle` in `haystack`, casefolded, as ranges of `haystack` itself.

    Casefolding can lengthen text ("ß" folds to "ss"), so ranges are mapped back. Substring
    matching, so callers check word boundaries.
    """
    normalized_needle = normalize(needle)
    if not normalized_needle:
        return []
    folded: list[str] = []
    origin: list[int] = []
    for position, char in enumerate(haystack):
        for folded_char in char.casefold():
            folded.append(folded_char)
            origin.append(position)
    normalized_haystack = "".join(folded)
    ranges: list[tuple[int, int]] = []
    search_from = 0
    while True:
        start = normalized_haystack.find(normalized_needle, search_from)
        if start < 0:
            break
        end = start + len(normalized_needle)
        ranges.append((origin[start], origin[end - 1] + 1))
        search_from = start + 1
    return ranges


def ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def plural_forms(noun: str) -> frozenset[str]:
    forms = {noun, f"{noun}s", f"{noun}es"}
    if noun.endswith("y"):
        forms.add(f"{noun[:-1]}ies")
    return frozenset(forms)


POSSESSIVE_RE = re.compile(r"['\u2019]s$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class NamedMeasure:
    """A name every declaration sharing it stands for, with its occurrences outside longer names."""

    alternatives: tuple[MeasurePartitionLabel, ...]
    occurrences: tuple[tuple[int, int], ...]


NAMED_TEXTS = 4096


@per_index
def measure_name_readers(
    _index: CodeIndex,
) -> dict[int, tuple[MeasureIndex, Callable[[str], tuple[NamedMeasure, ...]]]]:
    """Each entry keeps its measure index alive so Python cannot reuse the identity."""
    return {}


_PARENTHESISED_RE = re.compile(r"\s*\(\s*([^()]*?)\s*\)")


def with_parenthesised_name(
    text: str, span: tuple[int, int], spans: Collection[tuple[int, int]]
) -> tuple[int, int]:
    """ "gross domestic product (GDP)" is one occurrence."""
    match = _PARENTHESISED_RE.match(text, span[1])
    if match is None or (match.start(1), match.end(1)) not in spans:
        return span
    return (span[0], match.end())


def names_plain_name(text: str, plain_name: str) -> bool:
    """A name "X of Y" pluralises its head."""
    head, of, rest = plain_name.partition(" of ")
    forms = {f"{form}{of}{rest}" for form in plural_forms(head)}
    return any(
        re.search(rf"\b{re.escape(form)}\b", text, re.IGNORECASE) is not None for form in forms
    )


def slot_noun_named(phrase: str, plain_names: Iterable[str]) -> str | None:
    """The one plain name `phrase` names, or None for none or several.

    Slot opening and the qualifier trim must both use this, so the trim credits an operation only
    where it opens the slot.
    """
    named = {name for name in plain_names if names_plain_name(phrase, name)}
    return named.pop() if len(named) == 1 else None


# "per" is left out: "per capita" divides by a base.
BREAKDOWN_CONNECTIVES = (("for", "each"), ("by",), ("across",))


# Nouns that say a breakdown is by a classification without saying which.
BREAKDOWN_FILLER_NOUNS = frozenset(
    {
        "group", "groups", "level", "levels", "category", "categories", "type", "types",
        "kind", "kinds",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class BreakdownSpan:
    phrase: str
    words: tuple[str, ...]


def row_system(row: MatchableRow) -> str:
    return row.code_system if isinstance(row, CodeRow) else row.axis


def match_source(row: MatchableRow, candidate: str) -> MatchSource:
    return "label" if text_matches(row.label, tokenize(candidate)) else "synonym"


def measure_lookup(measure_index: MeasureIndex | None) -> TokenLookup[MeasureValueRow]:
    """Every matchable `MeasureValueRow` by label and synonyms.

    An alias row is filed under its canonical row, so either spelling stays unambiguous.
    """
    if measure_index is None:
        return TokenLookup(())
    canonical_rows = {
        (row.axis, row.dcid): row for row in measure_index.values if row.same_reading_as is None
    }
    return TokenLookup(
        (
            text,
            row if row.same_reading_as is None else canonical_rows[(row.axis, row.same_reading_as)],
        )
        for row in measure_index.values
        if row.matchable
        for text in (row.label, *row.synonyms)
    )


def holds_run(words: Sequence[str], run: Sequence[str]) -> bool:
    n = len(run)
    return n > 0 and any(tuple(words[i : i + n]) == tuple(run) for i in range(len(words) - n + 1))


# A weakref finaliser removes the entry before Python can reuse the id.
code_phrase_words_cache: dict[int, int] = {}


@dataclass(frozen=True, slots=True)
class _Scope:
    vocabulary: AbstractSet[str]
    bindable: frozenset[str]


def _rows_for(
    span: Sequence[Token], lexicon: Lexicon, scope: _Scope | None
) -> tuple[MatchableRow, ...]:
    codes = lexicon.index.codes_by_tokens(span)
    if scope is not None:
        codes = tuple(
            row
            for row in codes
            if row.code_system in scope.vocabulary and row.dcid in scope.bindable
        )
    return codes + lexicon.measure_lookup.get(span)


def _candidate_rows(
    span: Sequence[Token], lexicon: Lexicon, scope: _Scope | None
) -> tuple[bool, tuple[MatchableRow, ...]] | None:
    """Rows the span resolves to, and whether only less a trailing "s"; None if neither.

    Codes and measure values are equal, so a span both register stays ambiguous. The plural is tried
    only when the exact form is registered nowhere.
    """
    exact_rows = _rows_for(span, lexicon, scope)
    if exact_rows:
        return False, exact_rows
    less_s = singular(span)
    if less_s is not None:
        singular_rows = _rows_for(less_s, lexicon, scope)
        if singular_rows:
            return True, singular_rows
    return None


@dataclass(frozen=True, slots=True)
class _SystemMarkers:
    """The words of one code system's name that make a bare number a code of it.

    `words` mark it alone, `measure_words` not alone since they also name the measure, and `tail`
    (the last two words in order) marks it even when shared.
    """

    words: frozenset[str]
    measure_words: frozenset[str]
    tail: tuple[str, ...]


@per_index
def all_system_markers(index: CodeIndex) -> dict[str, _SystemMarkers]:
    """Each system's markers, read from its camelCase name, so new systems need no list."""
    names = {
        system: tuple(word.casefold() for word in CAMEL_WORD_RE.findall(system))
        for system in index.declarations
    }
    raw = {system: frozenset(words) for system, words in names.items()}
    word_counts: dict[str, int] = {}
    for words in raw.values():
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
    measure_words = frozenset(
        word.casefold()
        for declaration in index.declarations.values()
        for default in declaration.defaults
        for word in default.when_named
    )
    dataset_words = _dataset_name_words(index)
    markers: dict[str, _SystemMarkers] = {}
    for system, words in raw.items():
        prefix = names[system][0]
        unique = frozenset(
            word
            for word in words
            if word_counts[word] == 1
            and (word != prefix or dataset_words.get(word, {system}) <= {system})
        )
        markers[system] = _SystemMarkers(
            words=unique - measure_words,
            measure_words=unique & measure_words,
            tail=names[system][-2:],
        )
    return markers


def _dataset_name_words(index: CodeIndex) -> dict[str, frozenset[str]]:
    carried: dict[str, set[str]] = {}
    for row in (*index.statvars, *index.listed_statvars):
        systems = row.constraint_properties.keys() & index.declarations.keys()
        for dataset in row.datasets:
            carried.setdefault(dataset, set()).update(systems)
    words: dict[str, set[str]] = {}
    for dataset in index.datasets.values():
        for word in _LABEL_WORD_RE.findall(dataset.label.casefold()):
            words.setdefault(word, set()).update(carried.get(dataset.id, ()))
    return {word: frozenset(systems) for word, systems in words.items()}


def preceding_marker_systems(
    tokens: tuple[str, ...], index_in_query: int, system_markers: Mapping[str, _SystemMarkers]
) -> frozenset[str]:
    """Every system marked by any earlier token, not just the previous one: "purpose code 120"."""
    preceding = [tokens[i].casefold() for i in range(index_in_query)]
    pairs = frozenset(pairwise(preceding))
    return frozenset(
        system
        for system, markers in system_markers.items()
        if markers.words.intersection(preceding) or markers.tail in pairs
    )


def _lookup_code_in_systems(
    token: str, systems: frozenset[str], index: CodeIndex
) -> CodeRow | None:
    """Only a unique row, since systems can share a code string."""
    folded = token.casefold()
    matches = [
        row
        for row in index.codes
        if row.code_system in systems and row.code is not None and row.code.casefold() == folded
    ]
    if len(matches) == 1:
        return matches[0]
    return None


@dataclass(frozen=True, slots=True)
class Lexicon:
    index: CodeIndex
    measure_index: MeasureIndex | None
    measure_lookup: TokenLookup[MeasureValueRow]
    system_markers: Mapping[str, _SystemMarkers]
    max_width: int


@per_index
def _bindable_by_datasets(_index: CodeIndex) -> dict[frozenset[str], frozenset[str]]:
    return {}


def bindable_codes(index: CodeIndex, *, datasets: Collection[str] = ()) -> frozenset[str]:
    """The codes a shape built from the rows of `datasets` can bind; no datasets reads every row.

    Includes ancestors of row codes and every code of a system no row includes, which the index
    cannot rule out. Comparing two shapes, scope both by the union of their datasets.
    """
    scope = frozenset(datasets)
    by_datasets = _bindable_by_datasets(index)
    cached = by_datasets.get(scope)
    if cached is not None:
        return cached
    if scope:
        rows: Iterable[StatVarRow] = (
            *(
                row
                for families in index.families_by_five_tuple.values()
                for family in families
                if not scope.isdisjoint(family.datasets)
                for row in family.rows
            ),
            *(row for row in index.listed_statvars if not scope.isdisjoint(row.datasets)),
        )
    else:
        rows = (*index.statvars, *index.listed_statvars)
    bindable: set[str] = set()
    for row in rows:
        for value in row.constraint_properties.values():
            code = index.code_by_dcid(value)
            while code is not None and code.dcid not in bindable:
                bindable.add(code.dcid)
                code = index.code_by_dcid(code.parent) if code.parent is not None else None
    carried = _carried_systems(index)
    bindable.update(code.dcid for code in index.codes if code.code_system not in carried)
    cached = by_datasets[scope] = frozenset(bindable)
    return cached


@per_index
def _carried_systems(index: CodeIndex) -> frozenset[str]:
    return frozenset(
        system
        for row in (*index.statvars, *index.listed_statvars)
        for system in row.constraint_properties
    )


def recognise_raw(
    query: str,
    lexicon: Lexicon,
    vocabulary: AbstractSet[str] | None,
    datasets: Collection[str] = (),
) -> tuple[RawSpan, ...]:
    """The spans one scan claims, sorted by start.

    A code outside `vocabulary` or unbindable for `datasets` does not claim words, so it cannot hide
    a shorter label. The widest label match claims its words even if ambiguous; leftover words may
    then resolve as bare codes where an earlier word marks the system.
    """
    tokens = tokenize(query)
    word_at = tuple(position for position, token in enumerate(tokens) if token.kind == "word")
    words = tuple(tokens[position] for position in word_at)
    n = len(words)
    if not n:
        return ()

    claimed = [False] * n
    found: list[RawSpan] = []
    scope = (
        None
        if vocabulary is None
        else _Scope(
            vocabulary=vocabulary, bindable=bindable_codes(lexicon.index, datasets=datasets)
        )
    )

    for width in range(min(lexicon.max_width, n), 0, -1):
        for start in range(0, n - width + 1):
            last = start + width - 1
            if any(claimed[start : last + 1]):
                continue
            candidate = _candidate_rows(tokens[word_at[start] : word_at[last] + 1], lexicon, scope)
            if candidate is None:
                continue
            # A rejected candidate still consumes the span, so no shorter one starting here is
            # tried.
            for i in range(start, last + 1):
                claimed[i] = True
            plural_stripped, rows = candidate
            matched_text = query[words[start].start : words[last].end]
            source_text = matched_text[:-1] if plural_stripped else matched_text
            found.append(
                RawSpan(
                    start=words[start].start,
                    end=words[last].end,
                    matched_text=matched_text,
                    rows=rows,
                    sources=tuple(match_source(row, source_text) for row in rows),
                )
            )

    texts = tuple(word.text for word in words)
    for i, word in enumerate(words):
        if claimed[i]:
            continue
        systems = preceding_marker_systems(texts, i, lexicon.system_markers)
        if vocabulary is not None:
            systems = systems.intersection(vocabulary)
        if not systems:
            continue
        row = _lookup_code_in_systems(word.text, systems, lexicon.index)
        if row is None or (scope is not None and row.dcid not in scope.bindable):
            continue
        found.append(
            RawSpan(
                start=word.start,
                end=word.end,
                matched_text=word.text,
                rows=(row,),
                sources=("code",),
            )
        )
        claimed[i] = True

    found.sort(key=lambda item: item.start)
    return tuple(found)


def is_measure_span(span: RawSpan) -> bool:
    return len(span.rows) == 1 and isinstance(span.rows[0], MeasureValueRow)


_EVERYWHERE_SCANS = 512


@per_index
def _everywhere_scans(
    _index: CodeIndex,
) -> LruMemo[tuple[str, int], tuple[MeasureIndex | None, tuple[RawSpan, ...]]]:
    """Each entry keeps its measure index object alive with the scan."""
    return LruMemo(_EVERYWHERE_SCANS)


def scan_everywhere(text: str, lexicon: Lexicon) -> tuple[RawSpan, ...]:
    """`recognise_raw` over every system, cached; every such reader must use this."""
    memo = _everywhere_scans(lexicon.index)
    key = (text, id(lexicon.measure_index))
    kept = memo.get(key)
    if kept is not None and kept[0] is lexicon.measure_index:
        return kept[1]
    raw = recognise_raw(text, lexicon, None)
    memo.put(key, (lexicon.measure_index, raw))
    return raw


def cross_vocabulary_codes(span: QualifierSpan) -> list[CodeRow]:
    """Leaves out synonyms that name a code only within its system, so bare "mitigation" names no
    climate objective beside a CRS question.
    """
    words = tokenize(span.matched_text)
    forms = (words,) if (less_s := singular(words)) is None else (words, less_s)
    codes: list[CodeRow] = []
    for row in span.rows:
        if not isinstance(row, CodeRow):
            continue
        within = CODE_SYNONYMS_WITHIN_VOCABULARY.get(row.dcid, frozenset())
        names = (row.label, *(s for s in row.synonyms if s not in within))
        if within and not _names_span(names, forms) and _names_span(within, forms):
            continue
        codes.append(row)
    return codes


def _names_span(names: Iterable[str], forms: Sequence[Sequence[Token]]) -> bool:
    return any(text_matches(name, form) for name in names for form in forms)


PHRASE_FILLER_WORDS = frozenset({"and", "or", "code"})


# Graph party names end in the publishing list's name, which code labels omit.
_PARENTHETICAL_SUFFIX_RE = re.compile(r"\s*\([^()]*\)\s*$")


# A weakref finaliser removes the entry before Python can reuse the id.
_party_lookup_cache: dict[int, tuple[TokenLookup[str], int]] = {}


def party_lookup(index: CodeIndex) -> tuple[TokenLookup[str], int]:
    key = id(index)
    cached = _party_lookup_cache.get(key)
    if cached is not None:
        return cached
    labels = [
        (_PARENTHETICAL_SUFFIX_RE.sub("", party.label), party.dcid)
        for party in index.parties.values()
        if party.label
    ]
    cached = (
        TokenLookup(labels),
        max(
            (sum(token.kind != "sep" for token in tokenize(label)) for label, _ in labels),
            default=0,
        ),
    )
    _party_lookup_cache[key] = cached
    weakref.finalize(index, _party_lookup_cache.pop, key, None)
    return cached


_SLOT_NOUN_FILLER_WORDS = frozenset({"a", "an", "the", "of"})


def slot_default_answers(qualifier: str, *, plain_name: str, variable: str) -> bool:
    """Whether the default on slot `plain_name` answers all of `qualifier`.

    Any word beyond the slot's name, articles, "of" and the variable's words asks for more.
    """
    variable_words = set(casefolded_words(variable))
    words = [word for word in casefolded_words(qualifier) if word not in _SLOT_NOUN_FILLER_WORDS]
    named = [word for word in words if names_plain_name(word, plain_name)]
    return bool(named) and all(word in variable_words or word in named for word in words)
