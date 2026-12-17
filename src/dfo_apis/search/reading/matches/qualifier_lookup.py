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
from dfo_data_tools.platform.vocabulary.roles import ROLE_PREPOSITIONS

MatchSource = Literal["code", "label", "synonym"]


# A `CodeRow` and a `MeasureValueRow` are both reachable by label/synonym
# text (see `_candidate_rows`). `row_system` is the one place this module
# reaches past that shared shape to translate each into the axis identity
# `QualifierMatch.code_system` includes -- `CodeRow.code_system` for one,
# `MeasureValueRow.axis` for the other (see that field's docstring in
# `dfo_data_tools.indexes.code_index.model.types`).
MatchableRow = CodeRow | MeasureValueRow


@dataclass(frozen=True, slots=True)
class QualifierSpan:
    """Every indexed row named by one query span, ambiguous or not.

    `start` and `end` are character offsets in the matched query. They keep
    repeated identical phrases distinct. `matched_text` is raw query text
    for tracing only. `rows` contains all matching code or measure rows.
    `match_qualifiers` keeps only spans with one row.
    """

    matched_text: str
    start: int
    end: int
    rows: tuple[MatchableRow, ...]


@dataclass(frozen=True, slots=True)
class RawSpan:
    """Internal: one claimed span plus the `MatchSource` of each of its rows,
    in `rows` order. `start`/`end` are character offsets in the query text
    passed to `recognise_raw`, from its first and last word token; `matched_text`
    is the query text between them."""

    start: int
    end: int
    matched_text: str
    rows: tuple[MatchableRow, ...]
    sources: tuple[MatchSource, ...]


# Splits a `code_system` string into its camelCase words, each an uppercase letter with the
# lowercase or digit characters after it, or a run of lowercase or digit characters.
# "crsCooperationModality" yields ["crs", "Cooperation", "Modality"].
CAMEL_WORD_RE = re.compile(r"[A-Z][a-z0-9]*|[a-z0-9]+")


_LABEL_WORD_RE = re.compile(r"[a-z0-9]+")


# Tokens that join two code spans of one variable, casefolded. A union connective reads
# the two codes together ("health and education", "health & education", and "health
# including malaria control", whose union is 120), an exclusion connective removes the
# second from the first ("health excluding malaria control"), and a comparison connective
# sets them side by side ("health versus education"). The qualifier coverage rule
# (`phase_rank_bind._coverage_records`) counts a connective between two code spans as read.
UNION_CONNECTIVES = frozenset({"and", "or", "/", ",", "&", "plus", "including"})


EXCLUSION_CONNECTIVES = frozenset({"excluding", "except", "without"})


COMPARISON_CONNECTIVES = frozenset({"compare", "compared", "versus", "vs"})


CONNECTIVES = UNION_CONNECTIVES | EXCLUSION_CONNECTIVES | COMPARISON_CONNECTIVES


# The comparison connectives that name what they compare at any distance after them.
COMPARING_VERBS = frozenset({"compare", "compared"})


# How the words between two located matches on one code system join them (`joins`).
JoinKind = Literal["union", "exclusion", "comparison", "other"]


class Located(Protocol):
    """A span of a text by its character offsets, such as a `QualifierMatch` in its
    variable or an extracted variable in the raw query (`source_spans.VariableSpan`).
    `None` offsets locate nothing."""

    @property
    def start(self) -> int | None: ...

    @property
    def end(self) -> int | None: ...


@dataclass(frozen=True, slots=True)
class GoverningConnective:
    """An exclusion or comparison connective of a variable and the first match after it.

    `start` is the connective's offset and `end` the end of the governed match, so
    `variable[start:end]` is the phrase no binding expresses: "excluding malaria control",
    "versus education", "compare aid to health". `governed` is the match's offsets.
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
    """How each adjacent pair of `matches` (located matches on one code system, in variable
    order) is joined, one kind per pair.

    The pair is a union when every token between the two, less the `transparent` words
    (casefolded), is a union connective ("health and education", "HIV/AIDS"). A
    connective of `governing` between the two, or one governing a union's first match
    ("compare aid to health and education"), gives the pair its kind, which includes
    along the unions after it. Any other words between the two, or none, join them as
    "other".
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
    """`text` stripped and casefolded, with no other normalisation."""
    return text.strip().casefold()


def all_normalized_text_ranges(needle: str, haystack: str) -> list[tuple[int, int]]:
    """Return every occurrence of `needle` in `haystack`, both casefolded, as a character
    range of `haystack` itself.

    Report all occurrences so repeated LLM-supplied phrases retain the right
    offsets. Casefolding can lengthen a text ("ß" folds to "ss"), so each range is
    mapped back to the characters of `haystack` it covers, and agrees with the token
    offsets of a span read from the same text. This shared helper avoids an import
    cycle between extraction and region binding. It uses plain substring matching.
    callers decide whether a range is a genuine word occurrence.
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
    """Whether character ranges `a` and `b` share any position."""
    return a[0] < b[1] and b[0] < a[1]


def plural_forms(noun: str) -> frozenset[str]:
    """`noun` as written and in the plurals a name is read in: with "s" or "es", and with
    "ies" for a final "y"."""
    forms = {noun, f"{noun}s", f"{noun}es"}
    if noun.endswith("y"):
        forms.add(f"{noun[:-1]}ies")
    return frozenset(forms)


# A possessive ending stays within a word token ("France's").
POSSESSIVE_RE = re.compile(r"['\u2019]s$", re.IGNORECASE)


# The articles that may stand between a role preposition and its place ("to the
# United States").
_ARTICLES = frozenset({"the", "a", "an"})


_APOSTROPHES = frozenset({"'", "\u2019"})


def with_role_preposition(
    spans: Sequence[tuple[int, int]], tokens: Sequence[Token]
) -> list[tuple[int, int]]:
    """Each of `spans` widened to the start of the role preposition
    (`role_text.ROLE_PREPOSITIONS`) before it, read as `tokens`, with any article between
    them, when only spaces separate those words: "debt service to the United States"
    reads as "debt service". A span in the possessive keeps its preposition, since the
    place owns the noun after it and is not the preposition's object. The span takes the
    article before it and a trailing apostrophe with it (`_past_apostrophe`), so "debt
    relative to Ghana's GDP" and "debt relative to the United States' GDP" both read as
    "debt relative to GDP"."""
    words = [token for token in tokens if token.kind == "word"]
    widened: list[tuple[int, int]] = []
    for start, end in spans:
        before = [token for token in words if token.end <= start]
        article = None
        while before and before[-1].text.casefold() in _ARTICLES:
            article = before.pop()
        if _possessive_at(end, tokens):
            if article is not None:
                start = article.start
            widened.append((start, _past_apostrophe(end, tokens)))
            continue
        if (
            before
            and before[-1].text.casefold() in ROLE_PREPOSITIONS
            and not any(
                t.kind == "sep" and t.text.strip()
                for t in tokens
                if before[-1].end <= t.start < start
            )
        ):
            start = before[-1].start
        widened.append((start, end))
    return widened


def _past_apostrophe(end: int, tokens: Sequence[Token]) -> int:
    """`end`, moved past an apostrophe that follows it straight after, so a possessive
    place takes its marker with it: "United States'" in "the United States' GDP"."""
    return next(
        (
            token.end
            for token in tokens
            if token.start == end and token.kind == "sep" and token.text in _APOSTROPHES
        ),
        end,
    )


def _possessive_at(end: int, tokens: Sequence[Token]) -> bool:
    """Whether the span of `tokens` ending at character `end` is in the possessive: its
    last word ends in "'s" ("Ghana's"), or an apostrophe follows it straight after
    ("United States'")."""
    for token in tokens:
        if token.end == end and token.kind == "word" and POSSESSIVE_RE.search(token.text):
            return True
        if token.start == end and token.kind == "sep" and token.text in _APOSTROPHES:
            return True
    return False


@dataclass(frozen=True, slots=True)
class NamedMeasure:
    """A name of declared measures found in the text (`declared_measures_named`):
    `alternatives` are the measure nouns and partition labels the name stands for, every
    declaration that shares it ("GDP" names WEO's nominal GDP, WEO's GDP at purchasing
    power parity and WDI's GDP). `occurrences` are the character ranges where it stands
    in the text outside every longer declared name."""

    alternatives: tuple[MeasurePartitionLabel, ...]
    occurrences: tuple[tuple[int, int], ...]


# The texts whose named measures each pair of indexes keeps, most recent first, across the
# requests of one release: its variables, measure nouns and member labels.
NAMED_TEXTS = 4096


@per_index
def measure_name_readers(
    _index: CodeIndex,
) -> dict[int, tuple[MeasureIndex, Callable[[str], tuple[NamedMeasure, ...]]]]:
    """Readers `_measures_named_in` built for `_index`, keyed by measure index identity.
    Each entry keeps the measure index alive so Python cannot reuse its identity."""
    return {}


# A parenthesised run straight after a name, its inner words in group 1.
_PARENTHESISED_RE = re.compile(r"\s*\(\s*([^()]*?)\s*\)")


def with_parenthesised_name(
    text: str, span: tuple[int, int], spans: Collection[tuple[int, int]]
) -> tuple[int, int]:
    """`span` widened over the parentheses straight after it in `text` when their words are
    one of `spans`, a declared name's occurrence: "gross domestic product (GDP)" is one
    occurrence."""
    match = _PARENTHESISED_RE.match(text, span[1])
    if match is None or (match.start(1), match.end(1)) not in spans:
        return span
    return (span[0], match.end())


def names_plain_name(text: str, plain_name: str) -> bool:
    """Whether `text` names a code system by its declared plain name ("flow", "sector"),
    singular or plural (`plural_forms`), as a whole word, case-insensitively. A name of the
    form "X of Y" pluralises its head: "types of finance" names "type of finance"."""
    head, of, rest = plain_name.partition(" of ")
    forms = {f"{form}{of}{rest}" for form in plural_forms(head)}
    return any(
        re.search(rf"\b{re.escape(form)}\b", text, re.IGNORECASE) is not None for form in forms
    )


def slot_noun_named(phrase: str, plain_names: Iterable[str]) -> str | None:
    """The one plain name in `plain_names` that `phrase` names (`names_plain_name`), or
    `None` when it names none or more than one.

    An operation over a category runs over the slot its phrase names. A phrase naming two
    ("top 5 sectors by aid flows") leaves the slot unsaid, so it runs over neither. Slot
    opening and the qualifier trim both read this, so the trim credits an operation with
    a noun only where the operation opens its slot. A noun can still leave a qualifier
    as one of a variable's words ("top 5 aid flows" beside "aid flows"). When a
    declared default then fixes its slot, the part warns `slot_defaulted`.
    """
    named = {name for name in plain_names if names_plain_name(phrase, name)}
    return named.pop() if len(named) == 1 else None


# The connectives that ask for a slot's values side by side ("by wealth quintile", "across
# sectors", `"for each donor"`), casefolded, each a word sequence. "per" stays out: "per
# capita" and "per 1,000 live births" divide by a base.
BREAKDOWN_CONNECTIVES = (("for", "each"), ("by",), ("across",))


# Nouns that say a breakdown is by a classification and nothing about which one: "by age
# group", "by income level", "across flow types".
BREAKDOWN_FILLER_NOUNS = frozenset(
    {
        "group", "groups", "level", "levels", "category", "categories", "type", "types",
        "kind", "kinds",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class BreakdownSpan:
    """The words a breakdown connective governs (`breakdown_spans`). `phrase` is the text
    from the connective to the span's last content word ("by wealth quintile") and `words`
    its content words, casefolded, in text order ("wealth", "quintile")."""

    phrase: str
    words: tuple[str, ...]


def row_system(row: MatchableRow) -> str:
    """`row`'s axis identity: `CodeRow.code_system` for a code row,
    `MeasureValueRow.axis` for a measure value -- the field either type
    plays `QualifierMatch.code_system` with."""
    return row.code_system if isinstance(row, CodeRow) else row.axis


def match_source(row: MatchableRow, candidate: str) -> MatchSource:
    """Whether `row`'s label matches the query text `candidate` ("label") or only a
    synonym of it does ("synonym"). `recognise_raw` records this source on an
    unambiguous span's `QualifierMatch` and on every row of a `QualifierTie`."""
    return "label" if text_matches(row.label, tokenize(candidate)) else "synonym"


def measure_lookup(measure_index: MeasureIndex | None) -> TokenLookup[MeasureValueRow]:
    """Every matchable `MeasureValueRow` in `measure_index`, found by its label and
    synonyms as `CodeIndex.codes_by_tokens` finds a `CodeRow`. A row with
    `matchable=False` is omitted, so its label and synonyms resolve to nothing here even
    when they collide with another row's text. Build once per matching call (`_lexicon`).
    A caller with no measure family to
    offer passes `measure_index=None` and gets an empty lookup.

    An alias row (`same_reading_as` set) is filed under its canonical row,
    so text naming either spelling of one reading resolves to one row and
    stays an unambiguous span.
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
    """Whether `run` occurs in `words` as consecutive words."""
    n = len(run)
    return n > 0 and any(tuple(words[i : i + n]) == tuple(run) for i in range(len(words) - n + 1))


# Each index's longest code label or synonym in words, by index object id. A weakref
# finaliser removes the entry before Python can reuse the id.
code_phrase_words_cache: dict[int, int] = {}


@dataclass(frozen=True, slots=True)
class _Scope:
    """A vocabulary one scan reads and the codes its shapes can bind (`bindable_codes`),
    read once a scan."""

    vocabulary: AbstractSet[str]
    bindable: frozenset[str]


def _rows_for(
    span: Sequence[Token], lexicon: Lexicon, scope: _Scope | None
) -> tuple[MatchableRow, ...]:
    """Every code row of a system in `scope`'s vocabulary that a shape of it can bind
    (`bindable_codes`), every code row when `scope` is `None`, and every measure value
    whose text matches `span`."""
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
    """Whether the query span `span` resolves only less its trailing "s", and every
    row it resolves to (a code row `scope` reads, every code row when `None`,
    or a measure value), or `None` if it resolves to nothing at all.
    A measure value is reachable the same way a code row is: neither source
    is preferred over the other, so a span both register returns both rows
    and the caller's ambiguity check refuses it exactly as it would two
    colliding `CodeRow`s.

    Exact match is tried first. Only when the span is registered nowhere in
    the vocabulary under that exact form does the bounded plural limit
    apply: strip one trailing "s" and look that up instead. The caller
    decides ambiguity -- a returned result may still include more than one row.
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
    """The words of one code system's name that make a bare token a code of it.

    `words` mark the system wherever they stand before the code. `measure_words` name the
    measure as well, so they mark nothing alone. `tail` is the name's last two words, its
    head noun and the word before it: written in that order, they mark the system whether
    or not another system's name shares them. "aid type 106" marks `dac1AidType` and
    `dac2aAidType`, and the code binds the one system containing it
    (`_lookup_code_in_systems`). "aid to 106 countries" names aid, and "type of support"
    is no system's tail, so neither marks a system.
    """

    words: frozenset[str]
    measure_words: frozenset[str]
    tail: tuple[str, ...]


@per_index
def all_system_markers(index: CodeIndex) -> dict[str, _SystemMarkers]:
    """Return each system's bare-code markers, read from its camelCase name.

    A word shared by several indexed systems, such as `crs` or `of`, cannot distinguish a
    system and marks none alone. A word named in a default's `when_named` can identify the
    requested measure and cannot mark a system alone either
    (`_SystemMarkers.measure_words`). A name's first word naming a dataset whose rows include
    another code system as well (`_dataset_name_words`) names the dataset, which says
    nothing of the axis a number after it codes, so it marks nothing alone: "IATI top 3
    recipients" identifies IATI without naming a transaction type, while "dac2a 106" reads DAC2a's one system. The name's last two
    words, in its order, mark the system (`_SystemMarkers.tail`). New system names do not need any
    manual marker list. Built once per index.
    """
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
    """Each word of a declared dataset's label, casefolded, with the code systems the rows
    of the datasets it names include. Skip datasets absent from `index`'s rows."""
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
    """Every code system some token before position `index_in_query` marks -- the
    vocabulary signal that makes the bare token at that position worth looking up as a
    code at all.

    Checks every earlier token, not only the immediate predecessor: "purpose" two words
    before "120" in "...purpose code 120" makes that bare number eligible, and the word
    "code" between them has no meaning. Two adjacent tokens mark every system whose
    name ends in them (`_SystemMarkers.tail`).
    """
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
    """The code row whose `code` string casefolds to `token`, among rows
    belonging to `systems` only -- never the whole index. Returns the row
    only when there is exactly one across those systems: a code string can
    still collide between two systems the query's vocabulary reaches
    at once (`code_system` marker words are not required to be disjoint).
    """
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
    """The lookup tables every scan of one call reads, built once per call so a query
    read in several vocabularies builds them once."""

    index: CodeIndex
    measure_index: MeasureIndex | None
    measure_lookup: TokenLookup[MeasureValueRow]
    system_markers: Mapping[str, _SystemMarkers]
    max_width: int


@per_index
def _bindable_by_datasets(_index: CodeIndex) -> dict[frozenset[str], frozenset[str]]:
    """Each index's bindable codes (`bindable_codes`), by the datasets they are scoped to,
    the empty set for every row."""
    return {}


def bindable_codes(index: CodeIndex, *, datasets: Collection[str] = ()) -> frozenset[str]:
    """The dcids of the codes a shape built from the rows of `datasets` can bind: each code
    one of those rows includes, itself or through a descendant, and every code of a system no
    row of `index` includes, whose statistical variables the index does not list and so cannot rule out.
    No datasets, a shape the index does not include (`shape_datasets`), reads every row.

    A reader with one shape scopes by that shape's datasets. A reader comparing two shapes
    scopes both sides by the union of the two shapes' datasets
    (`measure_election.pair_datasets`). The reading in every code system stays unscoped.

    If rows cover a code system but none includes a code, no shape binds that code. "population"
    (`CRSTypeOfFinance4`) is a type of finance no CRS row includes. "police",
    `CRSPurposeCode15132`, appears only in IATI rows, so no CRS shape binds it. An IATI
    shape similarly cannot bind a CRS purpose code absent from IATI rows.

    The rows of `datasets` are the rows of every family one of them publishes
    (`IndexFamily.rows`) and each listed row (`CodeIndex.listed_statvars`) they publish.
    A family can also include rows with empty `StatVarRow.datasets`. The index assigns
    them to a family whose properties include theirs. A shape of the
    family reads them as its members, so it binds their codes. Built once per index and
    datasets.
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
    """The constraint properties some row of `index` includes."""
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
    """Return the spans one scan claims, sorted by start offset.

    `vocabulary` has the code systems the scan reads. `None` reads every system. A code
    row of another system neither matches nor claims a token, so a longer label only a
    foreign system includes cannot hide a shorter one this vocabulary reads. A code a shape
    built from the rows of `datasets` cannot bind (`bindable_codes`) is foreign in the same
    way: on a CRS shape "population" names no type of finance and stays free for a purpose
    reading. The scan in every system keeps such codes, so its reading states what the
    words name, and the measure values every vocabulary shares stay those of that reading
    ("gross" in "gross national income" is no netting basis). Measure values are read in
    every vocabulary.

    First, try the widest run of words matching a label or synonym at each position
    (`dfo_data_tools.indexes.code_index.tokens`). Any match claims the words, even when ambiguous; a span of
    several code rows is a tie (`_project`). Measure-row conflicts are left to
    `_measure_query_matches`. Then resolve unclaimed single words as bare codes,
    restricted to systems named by earlier query words. Bare-code ambiguity leaves the
    word unclaimed.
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
            # Claim these positions regardless of the ambiguity verdict --
            # a rejected candidate still consumes the span, so a shorter
            # alternative starting here is never subsequently tried.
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
    """Whether `span` names one measure value and nothing else."""
    return len(span.rows) == 1 and isinstance(span.rows[0], MeasureValueRow)


# The texts each index's scans in every code system are kept for (`scan_everywhere`): a
# request reads a few texts per part, and one part reads its variable twice.
_EVERYWHERE_SCANS = 512


@per_index
def _everywhere_scans(
    _index: CodeIndex,
) -> LruMemo[tuple[str, int], tuple[MeasureIndex | None, tuple[RawSpan, ...]]]:
    """The scans in every code system of texts read on one index, by text and measure
    index object, each with that measure index."""
    return LruMemo(_EVERYWHERE_SCANS)


def scan_everywhere(text: str, lexicon: Lexicon) -> tuple[RawSpan, ...]:
    """`recognise_raw`'s scan of `text` in every code system with `lexicon`, kept per
    index, text and measure index (`_everywhere_scans`). Every reader of a text in every
    system reads this scan."""
    memo = _everywhere_scans(lexicon.index)
    key = (text, id(lexicon.measure_index))
    kept = memo.get(key)
    if kept is not None and kept[0] is lexicon.measure_index:
        return kept[1]
    raw = recognise_raw(text, lexicon, None)
    memo.put(key, (lexicon.measure_index, raw))
    return raw


def cross_vocabulary_codes(span: QualifierSpan) -> list[CodeRow]:
    """The code rows of `span` it names in every code system together: each it reads through
    its label, a code or a synonym that names it outside its code system. A row the span
    reads only through a synonym naming it within that system
    (`declarations.CODE_SYNONYMS_WITHIN_VOCABULARY`) is left out, so bare "mitigation" names
    no climate objective beside a CRS question while "climate mitigation" does."""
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
    """Whether one of `names` matches one of the token sequences `forms`."""
    return any(text_matches(name, form) for name in names for form in forms)


# The words a phrase may include beyond its code tokens and the words of the
# code systems those tokens resolved under: "and" and "or" join two codes in
# one phrase, and "code" is the bare filler the marker rule above already
# ignores ("purpose code 31120").
PHRASE_FILLER_WORDS = frozenset({"and", "or", "code"})


# A party's graph name ends in the name of the list that publishes it: "non-DAC countries
# (DAC)". Code labels come without it (`CodeRow.label`).
_PARENTHETICAL_SUFFIX_RE = re.compile(r"\s*\([^()]*\)\s*$")


# Each index's party lookup and the longest party label in tokens, by index object id. A
# weakref finaliser removes the entry before Python can reuse the id.
_party_lookup_cache: dict[int, tuple[TokenLookup[str], int]] = {}


def party_lookup(index: CodeIndex) -> tuple[TokenLookup[str], int]:
    """Every party of `index` with a label, found by its label less a trailing
    parenthetical, plus the longest label length in non-separator tokens. Build once per index."""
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


def row_key(row: MatchableRow) -> list[str]:
    return [row_system(row), row.dcid]


# Words that leave a slot noun meaning the slot itself: "the flows", "flows of aid".
_SLOT_NOUN_FILLER_WORDS = frozenset({"a", "an", "the", "of"})


def slot_default_answers(qualifier: str, *, plain_name: str, variable: str) -> bool:
    """Whether a declared default on the slot named `plain_name` answers all of
    `qualifier`.

    It does when the qualifier names the slot, singular or plural (`names_plain_name`),
    and each other word is an article, "of", or a word of `variable`: "flows", "the
    flows", or "flows of aid" beside the variable "aid". A qualifier containing any other
    word asked for more than the default gives: a breakdown ("by flow", "across flows")
    or a narrower question ("flows got the most aid").
    """
    variable_words = set(casefolded_words(variable))
    words = [word for word in casefolded_words(qualifier) if word not in _SLOT_NOUN_FILLER_WORDS]
    named = [word for word in words if names_plain_name(word, plain_name)]
    return bool(named) and all(word in variable_words or word in named for word in words)
