"""The names of `SECTOR_CHOICES` a part asks for aid by.

A part names one where its words name an official flow ("aid", "ODA") and nothing else is left
of them but names of the table (`named_choices`): "democracy aid", "aid to schools and
hospitals". Purposes' own names may stand in one list with them: "aid for basic nutrition and
hospitals". Names of one reading are replaced by its codes (`with_added_codes`), and a purpose's
name stays in the words, which the bind reads. A name of several refuses the part with the sectors
it can mean (`choice_terms`), and `/v2` asks each reading as its own question (`sector_readings`).
A posted code, a purpose's full name and a longer phrase ("community justice aid") are no name of
the table.
"""

import functools
import itertools
import math
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import (
    UNION_CONNECTIVES,
    QualifierSpan,
    joins,
)
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.word_runs import run_starts
from dfo_apis.search.scope.axes.sector import concept_grouping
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
_THE = frozenset({"the"})
_JOINING = FUNCTION_WORDS | UNION_CONNECTIVES
_PLAIN = _JOINING | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | TIME_WORDS

# The combinations of meanings a part is read in, past which it refuses by its names.
_MOST_COMBINATIONS = 64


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
    """A text's words, the table's names and the `official` names of purposes among them, and
    whether it names an official flow and says nothing else."""

    text: str
    tokens: Sequence[Token]
    names: Sequence[tuple[int, int, SectorChoice]]
    official: Sequence[QualifierSpan]
    flow: bool
    alone: bool

    def span(self, start: int, end: int) -> QualifierSpan:
        """The words from `start` up to `end`."""
        first, last = self.tokens[start].start, self.tokens[end - 1].end
        return QualifierSpan(self.text[first:last], first, last, ())

    @property
    def listed(self) -> list[QualifierSpan]:
        """The table's names and the official ones, in order."""
        spans = [*(self.span(*name[:2]) for name in self.names), *self.official]
        return sorted(spans, key=lambda span: span.start)


def _purpose_dcids(span: QualifierSpan) -> list[str]:
    return [
        row.dcid
        for row in span.rows
        if isinstance(row, CodeRow) and row.code_system == _PURPOSE_SYSTEM
    ]


def _meant(span: QualifierSpan) -> frozenset[str]:
    """The purposes the bind reads an official name as: 120 and 130 for "health"."""
    grouping = concept_grouping(_PURPOSE_SYSTEM, span.matched_text)
    return frozenset(grouping.codes if grouping else _purpose_dcids(span))


def _read(text: str) -> _Read:
    index = get_index()
    tokens, words = word_tokens(text), _folded(text)
    (vocabulary,) = read_by_vocabulary((text,), index, get_measure_index(), vocabularies=())
    purposes, read = [], {i for i, token in enumerate(tokens) if token.text.casefold() in _PLAIN}
    for span in vocabulary.everywhere.spans:
        own = {i for i, t in enumerate(tokens) if span.start <= t.start < span.end}
        if _purpose_dcids(span):
            purposes.append((own, span))
        else:
            read |= own
    flows = [
        range(at, at + len(flow)) for flow in _flow_names(index) for at in run_starts(words, flow)
    ]
    # A name inside a longer purpose name is that purpose's: "water supply and sanitation".
    names = [
        name
        for name in _named(words)
        if not any({*range(*name[:2])} < held for held, _ in purposes)
    ]
    read.update(itertools.chain(*flows, *(range(start, end) for start, end, _ in names)))
    # And a purpose name inside a name is the name's: "education" of "secondary education".
    beside = [
        (own, span) for own, span in purposes if not any(own <= {*range(*n[:2])} for n in names)
    ]
    found = _Read(text, tokens, names, [span for _, span in beside], bool(flows), False)
    if names and all(kind == "union" for kind in joins(text, found.listed, (), transparent=_THE)):
        read.update(*(own for own, _ in beside))
    return replace(found, alone=len(read) == len(tokens))


def _asking(text: str, qualifiers: Iterable[str]) -> list[_Read]:
    """A measure's `text` and those of its `qualifiers` that ask for aid by names of the table.
    Empty where the text names no official flow or says more."""
    if not _named(_folded(" ".join([text, *(qualifiers := [*qualifiers])]))):
        return []
    measure = _read(text)
    if not (measure.flow and measure.alone):
        return []
    return [read for read in (measure, *map(_read, qualifiers)) if read.alone and read.names]


def _choices(asking: Iterable[_Read]) -> tuple[NamedChoice, ...]:
    found: dict[SectorChoice, NamedChoice] = {}
    for read in asking:
        for start, end, choice in read.names:
            found.setdefault(choice, NamedChoice(read.span(start, end).matched_text, choice))
    return tuple(found.values())


def named_choices(text: str, qualifiers: Iterable[str] = ()) -> tuple[NamedChoice, ...]:
    """The names a measure's `text` and its `qualifiers` ask for aid by, once each. Empty where
    the text names no official flow or says more."""
    return _choices(_asking(text, qualifiers))


def name_words(text: str) -> frozenset[str]:
    """The folded words of the table's names in `text`."""
    words = _folded(text)
    return frozenset(word for start, end, _ in _named(words) for word in words[start:end])


def _without_names(read: _Read, kept: Collection[QualifierSpan]) -> str:
    """The text of `read` with the official names in `kept` alone in place of its list of names,
    else the words that are left without the list."""
    listed = read.listed
    if official := " and ".join(span.matched_text for span in read.official if span in kept):
        return read.text[: listed[0].start] + official + read.text[listed[-1].end :]
    left = " ".join(
        token.text
        for token in read.tokens
        if not any(span.start <= token.start < span.end for span in listed)
        and token.text.casefold() not in _JOINING
    )
    # The flow can stand in a name alone: "emergency food aid".
    return left or "aid"


def _with_codes(
    part: ParsedPart, codes: Iterable[str], asking: Iterable[_Read], kept: Collection[QualifierSpan]
) -> ParsedPart:
    """`part` asking for `codes`, and the official names in `kept`, in place of the names of
    `asking`."""
    reads = {read.text: read for read in asking}
    measure = reads.get(part.variable_text)
    qualifiers = [
        _without_names(reads[q], kept) if q in reads else q
        for q in part.qualifiers
        if q not in reads or any(span in kept for span in reads[q].official)
    ]
    text = part.variable_text if measure is None else _without_names(measure, kept)
    update = {"variable_text": text, "qualifiers": qualifiers}
    return part.model_copy(update={**update, "purpose_codes": [*dict.fromkeys(codes)]})


def with_added_codes(part: ParsedPart) -> ParsedPart:
    """`part` with the names it asks by read as their codes, where they have one reading."""
    _, readings = sector_readings(part)
    return readings[0][1] if len(readings) == 1 else part


def names_read(text: str, codes: Collection[str]) -> list[tuple[int, int]]:
    """The characters of each name of the table in `text` that has one of `codes`, purposes'
    dcids, among its meanings: "secondary education" for 113."""
    tokens = word_tokens(text)
    return [
        (tokens[start].start, tokens[end - 1].end)
        for start, end, choice in (_named(_folded(text)) if codes else ())
        if any(sector.ref in codes for sector in _sectors([choice]))
    ]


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


def _widest(
    picked: Sequence[Sequence[str]], official: Sequence[QualifierSpan]
) -> tuple[list[list[str]], list[QualifierSpan]]:
    """The codes `picked` for each name, once each, and the `official` names beside them, without
    those that lie inside another. An official name stands for a picked code that is its own."""
    index = get_index()
    dcids = {
        code: row.dcid
        for code in itertools.chain.from_iterable(picked)
        if (row := index.code_by_code(_PURPOSE_SYSTEM, code)) is not None
    }

    def inside(own: Iterable[str], wider: Iterable[str]) -> bool:
        return all(any(index.code_within(code, other) for other in wider) for code in own)

    kept = [span for span in official if not inside(_meant(span), dcids.values())]
    # A name that several purposes have and no grouping declares may be read as any of them.
    named = {
        dcid
        for span in kept
        if len(_purpose_dcids(span)) == 1 or concept_grouping(_PURPOSE_SYSTEM, span.matched_text)
        for dcid in _meant(span)
    }
    left = [
        code
        for code, dcid in dcids.items()
        if dcid not in named and not inside([dcid], [*dcids.values(), *named])
    ]
    return [
        [left.pop(left.index(code)) for code in codes if code in left] for codes in picked
    ], kept


def sector_readings(
    part: ParsedPart,
) -> tuple[tuple[NamedChoice, ...], list[tuple[str, ParsedPart]]]:
    """The names `part` asks by, and each combination of their meanings: its sectors, in quotes,
    and the part that asks for them. A sector inside another of its combination is left out of it
    (`_widest`), and combinations left with the same sectors, or the same names of them, are one.
    Empty where a name also
    means what is no sector, where the part posts a code, and past `_MOST_COMBINATIONS`."""
    asking = [] if part.purpose_codes else _asking(part.variable_text, part.qualifiers)
    named = _choices(asking)
    if any(name.choice.beyond for name in named):
        return (), []
    if math.prod(len(name.choice.readings) for name in named) > _MOST_COMBINATIONS:
        return (), []
    readings: dict[frozenset[str], tuple[str, ParsedPart]] = {}
    for picked in itertools.product(*(name.choice.readings for name in named)) if named else ():
        widest, kept = _widest(picked, [span for read in asking for span in read.official])
        sectors = [" plus ".join(r.label or "" for r in _refs(codes)) for codes in widest if codes]
        label = " and ".join(f'"{sector}"' for sector in sectors or [s.matched_text for s in kept])
        codes = [*itertools.chain.from_iterable(widest)]
        meant = frozenset([*codes, *(dcid for span in kept for dcid in _meant(span))])
        if all(label != own for own, _ in readings.values()):
            readings.setdefault(meant, (label, _with_codes(part, codes, asking, kept)))
    return named, [*readings.values()]
