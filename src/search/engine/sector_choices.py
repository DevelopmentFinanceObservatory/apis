"""The names of `SECTOR_CHOICES` a part asks for aid by.

A part names one where its words name an official flow ("aid", "ODA") and nothing else is left
of them but names of the table (`named_choices`): "democracy aid", "aid to schools and
hospitals". A name of one reading is replaced by its codes (`with_added_codes`). A name of several
refuses the part with the sectors it can mean (`choice_terms`), and `/v2` asks each reading as
its own question (`sector_readings`). A posted code, a purpose's full name and a longer phrase
("community justice aid") are no name of the table.
"""

import functools
import itertools
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import UNION_CONNECTIVES
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.word_runs import run_starts
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    SECTOR_CHOICES,
    SectorChoice,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import Token, word_tokens

_PURPOSE_SYSTEM = "crsPurpose"
_OFFICIAL_FLOWS = ("CRSTypeOfFlow10", "CRSTypeOfFlow21")
_JOINING = FUNCTION_WORDS | UNION_CONNECTIVES
_PLAIN = _JOINING | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | TIME_WORDS


@dataclass(frozen=True)
class NamedChoice:
    """A row of the table and the words that name it."""

    text: str
    choice: SectorChoice


def _folded(text: str) -> tuple[str, ...]:
    return tuple(fold_word(token.text) for token in word_tokens(text))


_NAMES = sorted(
    ((_folded(words), choice) for choice in SECTOR_CHOICES for words in choice.words),
    key=lambda name: -len(name[0]),
)
CHOICE_WORDS = frozenset(word for name, choice in _NAMES if not choice.beyond for word in name)
"""The folded words of the table's names that mean sectors alone."""


def _named(words: Sequence[str]) -> list[tuple[int, int, SectorChoice]]:
    """The names among the folded `words`, in order. "Food security" is not "security"."""
    found: list[tuple[int, int, SectorChoice]] = []
    for name, choice in _NAMES:
        for at in run_starts(words, name):
            end = at + len(name)
            if all(end <= start or stop <= at for start, stop, _ in found):
                found.append((at, end, choice))
    return sorted(found, key=lambda name: name[0])


@functools.lru_cache(maxsize=4)
def _flow_names(index: CodeIndex) -> tuple[tuple[str, ...], ...]:
    rows = [row for dcid in _OFFICIAL_FLOWS if (row := index.code_by_dcid(dcid))]
    return tuple(map(_folded, ["aid", *(t for row in rows for t in (row.label, *row.synonyms))]))


@dataclass(frozen=True)
class _Read:
    """A text's words, the names among them, and whether it names an official flow and says
    nothing else."""

    tokens: Sequence[Token]
    names: Sequence[tuple[int, int, SectorChoice]]
    flow: bool
    alone: bool


def _read(text: str) -> _Read:
    index = get_index()
    tokens, words = word_tokens(text), _folded(text)
    (vocabulary,) = read_by_vocabulary((text,), index, get_measure_index(), vocabularies=())
    purposes, read = [], {i for i, token in enumerate(tokens) if token.text.casefold() in _PLAIN}
    for span in vocabulary.everywhere.spans:
        own = [i for i, t in enumerate(tokens) if span.start <= t.start < span.end]
        if any(
            isinstance(row, CodeRow) and row.code_system == _PURPOSE_SYSTEM for row in span.rows
        ):
            purposes.append(set(own))
        else:
            read.update(own)
    flows = [
        range(at, at + len(flow)) for flow in _flow_names(index) for at in run_starts(words, flow)
    ]
    # A name inside a longer purpose name is that purpose's: "water supply and sanitation".
    names = [
        name for name in _named(words) if not any({*range(*name[:2])} < held for held in purposes)
    ]
    read.update(itertools.chain(*flows, *(range(start, end) for start, end, _ in names)))
    return _Read(tokens, names, bool(flows), len(read) == len(tokens))


def named_choices(text: str, qualifiers: Iterable[str] = ()) -> tuple[NamedChoice, ...]:
    """The names a measure's `text` and its `qualifiers` ask for aid by, once each. Empty where
    the text names no official flow or says more."""
    if not _named(_folded(" ".join([text, *(qualifiers := [*qualifiers])]))):
        return ()
    measure = _read(text)
    if not (measure.flow and measure.alone):
        return ()
    found: dict[SectorChoice, NamedChoice] = {}
    for own, read in [(text, measure), *((q, _read(q)) for q in qualifiers)]:
        for start, end, choice in read.names if read.alone else ():
            words = own[read.tokens[start].start : read.tokens[end - 1].end]
            found.setdefault(choice, NamedChoice(words, choice))
    return tuple(found.values())


def choice_runs(text: str) -> list[tuple[int, int, SectorChoice]]:
    """The first word of each name of the table in `text` that means sectors alone, the one after
    its last, and its row."""
    return [name for name in _named(_folded(text)) if not name[2].beyond]


def name_words(text: str) -> frozenset[str]:
    """The folded words of the table's names in `text`."""
    words = _folded(text)
    return frozenset(word for start, end, _ in _named(words) for word in words[start:end])


def _asked(part: ParsedPart) -> tuple[NamedChoice, ...]:
    return () if part.purpose_codes else named_choices(part.variable_text, part.qualifiers)


def _with_codes(part: ParsedPart, codes: Iterable[str]) -> ParsedPart:
    """`part` asking for `codes` in place of its names."""
    read = _read(part.variable_text)
    named = {i for start, end, _ in read.names for i in range(start, end)}
    rest = [
        token.text
        for i, token in enumerate(read.tokens)
        if i not in named and token.text.casefold() not in _JOINING
    ]
    qualifiers = [q for q in part.qualifiers if not ((own := _read(q)).alone and own.names)]
    update = {"variable_text": " ".join(rest), "qualifiers": qualifiers}
    return part.model_copy(update={**update, "purpose_codes": [*dict.fromkeys(codes)]})


def with_added_codes(part: ParsedPart) -> ParsedPart:
    """`part` with the names it asks by read as their codes, where each has one reading."""
    named = _asked(part)
    if not named or any(len(name.choice.readings) > 1 for name in named):
        return part
    return _with_codes(part, (code for name in named for code in name.choice.readings[0]))


def _refs(codes: Iterable[str]) -> list[GraphRef]:
    rows = [get_index().code_by_code(_PURPOSE_SYSTEM, code) for code in dict.fromkeys(codes)]
    return [GraphRef(ref=row.dcid, label=row.label) for row in rows if row is not None]


def _sectors(choices: Iterable[SectorChoice]) -> list[GraphRef]:
    return _refs(code for choice in choices for reading in choice.readings for code in reading)


def choice_terms(named: Iterable[NamedChoice]) -> tuple[ResolvedQualifier, ...]:
    """The terms a refusal states for `named`, each with the sectors its name can mean."""
    return tuple(
        ResolvedQualifier(
            text=name.text, named=_sectors([name.choice]), slot=None, disposition="unbound"
        )
        for name in named
    )


def choice_sectors(words: Collection[str]) -> list[GraphRef]:
    """The sectors the table gives the names among `words`, in query order: those of "democracy"
    for "democracy promotion"."""
    return _sectors(choice for *_, choice in _named(_folded(" ".join(words))))


def _widest(picked: Sequence[Sequence[str]]) -> list[list[str]]:
    """The codes `picked` for each name, once each and without those that lie inside another."""
    index = get_index()
    dcids = {
        code: row.dcid
        for code in itertools.chain.from_iterable(picked)
        if (row := index.code_by_code(_PURPOSE_SYSTEM, code)) is not None
    }
    left = [c for c in dcids if not any(index.code_within(dcids[c], o) for o in dcids.values())]
    return [[left.pop(left.index(code)) for code in codes if code in left] for codes in picked]


def sector_readings(
    part: ParsedPart,
) -> tuple[tuple[NamedChoice, ...], list[tuple[str, ParsedPart]]]:
    """The names `part` asks by, and each combination of their meanings: its sectors, in quotes,
    and the part that asks for them. A sector inside another of its combination is left out of it
    (`_widest`), and combinations left with the same sectors are one. Empty where a name also
    means what is no sector."""
    named = _asked(part)
    if any(name.choice.beyond for name in named):
        return (), []
    readings: dict[frozenset[str], tuple[str, ParsedPart]] = {}
    for picked in itertools.product(*(name.choice.readings for name in named)) if named else ():
        kept = [codes for codes in _widest(picked) if codes]
        sectors = [" plus ".join(ref.label or "" for ref in _refs(codes)) for codes in kept]
        label = " and ".join(f'"{sector}"' for sector in sectors)
        codes = [*itertools.chain.from_iterable(kept)]
        readings.setdefault(frozenset(codes), (label, _with_codes(part, codes)))
    return named, [*readings.values()]
