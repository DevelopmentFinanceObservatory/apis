"""The currencies a question about an exchange rate names, read against the ones the source
publishes.

A family of exchange rates has one member per currency, each converting one fixed currency
(`fromCurrency`, the US dollar in FAO's families) into another (`toCurrency`). A question
names the pair in either order, under any name for either currency, and the source publishes
one direction. `read_currencies` asks a decision model whether the question names each
currency whose name in the family shares a word with it, and asks about the rest when a word
of the question is a currency's and none of those answers it. That reading decides both slots
(`CurrencyReading.bind`), so the order of the words decides nothing, and a question it finds
no currency in keeps the binder's draft. An answer states one unit and each currency's rate
has its own, so a question naming several, or a word several share ("rupee"), offers one
candidate per currency (`CurrencyReading.rivals`). A pair or a currency no member holds is refused
by name (`CurrencyReading.missing`). No inverse or cross rate is computed.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from typesafe_sdk import NoulCriteria, NoulModel

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevFailure
from dfo_apis.search.families.series.facts import read_constraints, read_five_tuple, read_name
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import held_members
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    EXCHANGE_RATE_CURRENCY_UNSETTLED,
    EXCHANGE_RATE_DIRECTION,
)
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import plural_forms
from dfo_apis.search.retrieval.clients.graph import DetectedSV
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import LLMInfraError, may_answer_later
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import mirrored_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey

logger = logging.getLogger(__name__)

FROM_CURRENCY: Final = "fromCurrency"
TO_CURRENCY: Final = "toCurrency"
_EXCHANGE_RATE: Final = "exchangeRate"

NAMED_BAR: Final = 0.5
"""The least yes probability at which the question names a currency, names the fixed currency
on both sides, uses a text for a currency alone, or says which of the currencies sharing a
word it means. On 44 questions Jev rates the currencies named at 0.51 or more and every other
at 0.41 or less. On 30 it rates a shared word at 0.10 or less when the question leaves it
open ("rupee") and at 0.64 or more when a country, nationality or code settles it."""
REFUSING_BAR: Final = 0.7
"""The least yes probability at which the question names a currency no member holds. Jev rates
"bitcoin to dollar" 0.78 and "German mark" 0.94, and "peso" 0.5, a name several held
currencies share."""
CROSS_BAR: Final = 0.85
"""The least yes probability at which the question sets two currencies against each other with
the fixed one on neither side. Jev rates "euro to the yen" 0.98 and "euro and yen exchange
rates", which lists two, 0.75."""


@dataclass(frozen=True, slots=True)
class CurrencyFamilies:
    """The recalled families that convert `fixed` into other currencies: `names` maps each
    currency code to its name, `fixed` included, and `members` each to a member converting
    into it, the best recalled family's first."""

    fixed: str
    names: Mapping[str, str]
    members: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class NamedCurrency:
    """One currency a question names beside the fixed one: `text`, its words, and `codes`, the
    currencies those words fit, several where the question does not say which, the likeliest
    first."""

    text: str
    codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CurrencyReading:
    """The currencies a question names among `families`: `named`, the ones other than the
    fixed currency; `names_fixed`, whether it names the fixed one; `both_sides`, whether it
    names the fixed one as both currencies; `crossed`, whether it sets two of `named` against
    each other; `unheld`, its words for a currency no member holds, None when it names none;
    `places`, the entities asked about that only name a currency; `phrases`, the dropped
    phrases asked about that only name the pair; `words`, the question's words, casefolded,
    that `named`, the fixed currency or `unheld` answers; and `unread`, whether no model
    answered, so that the reading states nothing, and `may_answer_later`, whether one then
    may when asked again (`errors.may_answer_later`)."""

    families: CurrencyFamilies
    named: tuple[NamedCurrency, ...] = ()
    names_fixed: bool = False
    both_sides: bool = False
    crossed: bool = False
    unheld: str | None = None
    places: frozenset[str] = frozenset()
    phrases: frozenset[str] = frozenset()
    words: frozenset[str] = frozenset()
    unread: bool = False
    may_answer_later: bool = False

    @property
    def names_any(self) -> bool:
        """Whether the question names some currency the families hold."""
        return self.names_fixed or bool(self.named)

    @property
    def targets(self) -> tuple[str, ...]:
        """Every currency `named` fits, once each. The first is the one the elected reading
        binds, and the others are its rivals (`rivals`)."""
        return tuple(dict.fromkeys(code for named in self.named for code in named.codes))

    def states(self, phrase: str) -> bool:
        """Whether `phrase` is words of the currencies read alone, which the currency slots
        or the refusal answer, as "real" is in "Brazilian real to US dollar"."""
        return phrase in self.phrases or set(_words(phrase.casefold())) <= self.words

    def missing(self) -> tuple[ResolvedQualifier, ...]:
        """The terms no member answers, empty when one may: a currency no member holds, which
        no code names, or each currency of a crossed pair."""
        if self.unheld is not None:
            return (
                ResolvedQualifier(
                    text=self.unheld, named=[], slot=TO_CURRENCY, disposition="no_vocabulary"
                ),
            )
        if not self.crossed:
            return ()
        return tuple(
            self._record(
                named,
                text=self.families.names[named.codes[0]] if len(named.codes) == 1 else named.text,
                bound=False,
            )
            for named in self.named
        )

    def records(self) -> tuple[ResolvedQualifier, ...]:
        """What each currency's words in the question bind, one record for each of `named`."""
        return tuple(self._record(named, text=named.text, bound=True) for named in self.named)

    def _record(self, named: NamedCurrency, *, text: str, bound: bool) -> ResolvedQualifier:
        return ResolvedQualifier(
            text=text,
            named=[GraphRef(ref=code, label=self.families.names[code]) for code in named.codes],
            slot=TO_CURRENCY,
            disposition="bound" if bound else "unbound",
        )

    def bind(
        self, bindings: Sequence[SlotBindingDraft], *, one_place: bool
    ) -> list[SlotBindingDraft]:
        """`bindings` with both slots on the currencies the question names: `toCurrency` on
        the first target, or on the fixed currency when it is named on both sides, and
        `fromCurrency` on the fixed one. A question naming no currency beside the fixed one
        keeps its drafts, less the rate of a currency to itself (`without_unread_identity`).
        Where it leaves `toCurrency` open and asks about one place (`one_place`),
        `fromCurrency` takes the fixed currency, so the answer is the place's own rate:
        the family's total, which both slots open elect, has no data."""
        kept = without_unread_identity(bindings)
        targets = [self.families.fixed] if self.both_sides else list(self.targets[:1])
        values: dict[str | None, list[str]] = {}
        if targets:
            values[TO_CURRENCY] = targets
        drafted = any(d.property_dcid == TO_CURRENCY and d.value_dcids for d in kept)
        if targets or (one_place and not drafted):
            values[FROM_CURRENCY] = [self.families.fixed]
        return [
            _draft(draft, values[draft.property_dcid]) if draft.property_dcid in values else draft
            for draft in kept
        ]

    def rivals(self, bindings: Sequence[SlotBindingDraft]) -> list[list[SlotBindingDraft]]:
        """`bindings`, the elected reading's, with `toCurrency` on each target after the
        first, one copy per target."""
        return [
            [_draft(d, [code]) if d.property_dcid == TO_CURRENCY else d for d in bindings]
            for code in self.targets[1:]
        ]

    def warnings(self, bindings: Sequence[SlotBindingDraft]) -> tuple[Warning, ...]:
        """What an answer binding `bindings` states of the reading: that no model checked the
        currencies, each word that fits several of them, and the direction the source
        publishes when the question names two or more. Empty on an answer with no currency
        slot."""
        if not any(draft.property_dcid == TO_CURRENCY for draft in bindings):
            return ()
        if self.unread:
            return (
                Warning(
                    code=EXCHANGE_RATE_CURRENCY_UNSETTLED,
                    severity="warn",
                    message=(
                        "The currencies your question names were not checked against the ones "
                        "the source publishes. Read the answer's name for the direction of the "
                        "rate."
                    ),
                    params={"cause": "unread"},
                ),
            )
        names = self.families.names
        stated = [
            Warning(
                code=EXCHANGE_RATE_CURRENCY_UNSETTLED,
                severity="warn",
                message=(
                    f'"{named.text}" names several currencies the source publishes: '
                    f"{_listed(names, named.codes)}. The question does not say which it means, "
                    "so check the one the answer gives."
                ),
                params={
                    "cause": "several_fit",
                    "words": named.text,
                    "currencies": list(named.codes),
                    "currency_labels": [names[code] for code in named.codes],
                },
            )
            for named in self.named
            if len(named.codes) > 1
        ]
        if self.named and len(self.named) + self.names_fixed > 1:
            stated.append(self._direction(self.targets))
        return tuple(stated)

    def _direction(self, codes: Sequence[str]) -> Warning:
        """The warning stating that the source converts the fixed currency into `codes`."""
        names = self.families.names
        fixed = names[self.families.fixed]
        return Warning(
            code=EXCHANGE_RATE_DIRECTION,
            severity="info",
            message=(
                f"The source publishes this exchange rate from {fixed} to {_listed(names, codes)}: "
                f"each value is the amount of that currency one unit of {fixed} buys."
            ),
            params={
                "from_currency": self.families.fixed,
                "from_label": fixed,
                "to_currencies": list(codes),
                "to_labels": [names[code] for code in codes],
            },
        )


def _listed(names: Mapping[str, str], codes: Iterable[str]) -> str:
    return ", ".join(names[code] for code in codes)


def _draft(slot: SlotBindingDraft, values: list[str]) -> SlotBindingDraft:
    """The binding of `slot`'s property to `values`, open when there are none."""
    kind = "unbound" if not values else "value" if len(values) == 1 else "set"
    return SlotBindingDraft(
        axis=slot.axis, property_dcid=slot.property_dcid, kind=kind, value_dcids=values
    )


def keys_by_currency_pair(shape: ShapeDraft) -> bool:
    """Whether `shape` has a slot for each currency of an exchange rate."""
    slots = {key.property_dcid for key in shape.slot_keys}
    return shape.meas_prop_dcid == _EXCHANGE_RATE and {FROM_CURRENCY, TO_CURRENCY} <= slots


def without_unread_identity(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """`bindings` with `toCurrency` opened where it binds only the currency `fromCurrency`
    does, since that rate is 1 everywhere and answers only a question naming the currency on
    both sides."""
    fixed = next((d.value_dcids for d in bindings if d.property_dcid == FROM_CURRENCY), [])
    return [
        _draft(draft, [])
        if draft.property_dcid == TO_CURRENCY and draft.value_dcids and draft.value_dcids == fixed
        else draft
        for draft in bindings
    ]


def recalled_families(hits: Sequence[DetectedSV]) -> CurrencyFamilies | None:
    """The currency families among `hits`, recall's candidates in descending score. None when
    the best hit does not measure an exchange rate, when no hit's family keys by a pair of
    currencies, and when those families convert from more than one currency."""
    catalogue = current_catalogue()
    keys: dict[FamilyKey, None] = {}
    for position, hit in enumerate(hits):
        arcs = mirrored_arcs(hit.dcid, catalogue=catalogue)
        rate = arcs is not None and read_five_tuple(arcs).measured_property == _EXCHANGE_RATE
        if position == 0 and not rate:
            return None
        if arcs is not None and rate:
            keys.setdefault(FamilyKey.from_shape(read_five_tuple(arcs), False))
    return currency_families([held_members(key).arcs for key in keys])


def currency_families(families: Sequence[Mapping[str, dict]]) -> CurrencyFamilies | None:
    """The currencies `families`, each a map from member to arcs, convert between. A
    currency's name is what its member's name adds to the words every member of its family
    begins with ("Standardized currency exchange rate from US Dollar (USD) to "), or its code
    where that name gives another member's code, as FAO names the leone "Ethiopian Birr
    (ETB)"."""
    names: dict[str, str] = {}
    members: dict[str, str] = {}
    sources: set[str] = set()
    for arcs_by_member in families:
        rates: dict[str, tuple[str, str]] = {}
        for member, arcs in arcs_by_member.items():
            pair = read_constraints(arcs)
            if pair.keys() == {FROM_CURRENCY, TO_CURRENCY}:
                sources.add(pair[FROM_CURRENCY])
                rates[pair[TO_CURRENCY]] = (member, read_name(arcs, member) or member)
        start = _shared_words([name for _member, name in rates.values()])
        for code, (member, name) in rates.items():
            others = rates.keys() - {code}
            misnamed = any(word in others for word in _words(name[start:]))
            names.setdefault(code, code if misnamed else name[start:])
            members.setdefault(code, member)
    if len(sources) != 1:
        return None
    (fixed,) = sources
    names.setdefault(fixed, fixed)
    return CurrencyFamilies(fixed=fixed, names=names, members=members)


def _shared_words(names: Iterable[str]) -> int:
    """Where the first word `names` do not all share starts in each of them."""
    start = 0
    for letters in zip(*names, strict=False):
        if len(set(letters)) > 1:
            break
        start += 1
    return next(iter(names), "").rfind(" ", 0, start) + 1


def _words(text: str) -> list[str]:
    """The words and symbols of `text`, in order: "EUR/USD" is three."""
    return re.findall(r"\w+|[^\w\s]", text)


def joined_texts(texts: Iterable[str]) -> str:
    """`texts` as one, without each whose words the ones before it hold."""
    kept: list[str] = []
    seen: set[str] = set()
    for text in texts:
        words = set(_words(text.casefold()))
        if not words <= seen:
            kept.append(text)
            seen |= words
    return ", ".join(kept)


@dataclass(frozen=True, slots=True)
class _Question:
    """The words of a question, once each; `tokens`, all of them in order, casefolded; `fits`,
    which maps each word to the currencies whose names hold it, singular or plural,
    casefolded, in the families' order; `pairs`, the neighbouring words of which one is in
    some currency's name and the other in none, casefolded; and `places`, the words,
    casefolded, of each entity read from it."""

    words: tuple[str, ...]
    tokens: tuple[str, ...]
    fits: Mapping[str, tuple[str, ...]]
    pairs: tuple[tuple[str, str], ...]
    places: tuple[frozenset[str], ...]


def _question(query: str, families: CurrencyFamilies, places: Sequence[str]) -> _Question:
    words = tuple(dict.fromkeys(_words(query)))
    held = {
        code: {form for word in _words(name.casefold()) for form in plural_forms(word)}
        for code, name in families.names.items()
    }
    fits = {
        word.casefold(): tuple(code for code, forms in held.items() if word.casefold() in forms)
        for word in words
        if word.isalnum()
    }
    entities = tuple(frozenset(_words(place.casefold())) for place in places)
    tokens = tuple(_words(query.casefold()))
    pairs = dict.fromkeys(
        (left, right)
        for left, right in pairwise(tokens)
        if left in fits and right in fits and bool(fits[left]) != bool(fits[right])
    )
    return _Question(words=words, tokens=tokens, fits=fits, pairs=tuple(pairs), places=entities)


def currency_questions(
    query: str, families: CurrencyFamilies, *, places: Sequence[str], phrases: Sequence[str]
) -> dict[str, NoulModel]:
    """The nouls `read_currencies` asks first, by id: ``currency|CODE`` for each currency whose
    name shares a word with `query`, ``which|WORD`` for each word several of them share and the
    fixed currency does not, ``both`` and ``cross``, ``word|N`` for each word of `query`,
    ``joined|N`` for each of its `_Question.pairs`, ``place|N`` for each of `places`, and ``phrase|N`` for each of `phrases`."""
    question = _question(query, families, places)
    fixed = families.names[families.fixed]
    sharing = {code for codes in question.fits.values() for code in codes}
    questions = _named_questions(families, sharing)
    for word, codes in question.fits.items():
        if len(codes) > 1 and families.fixed not in codes:
            questions[f"which|{word}"] = _noul(
                f"Several currencies share the word '{word}': {_listed(families.names, codes)}. "
                "Does `query` say which of them it means?",
                true="It gives a country, a nationality or a code that tells which one it means.",
                false=f"It says '{word}' alone, so any of them could be meant.",
            )
    questions["both"] = _noul(
        f"Does `query` ask for the exchange rate of the {fixed} to itself?",
        true=f"It names the {fixed} as both currencies of the rate.",
        false=f"It names the {fixed} once or not at all, or names another currency.",
    )
    questions["cross"] = _noul(
        "Does `query` ask for the exchange rate of one currency against another, with neither "
        f"of the two being the {fixed}?",
        true="It sets one currency against another, as 'X to Y', 'X per Y' or 'X/Y' do, and "
        f"neither is the {fixed}.",
        false=f"One side is the {fixed} or is left unsaid, as when it names one currency or "
        "lists several without setting one against another.",
    )
    for position, word in enumerate(question.words):
        questions[f"word|{position}"] = _noul(
            f"In `query`, is '{word}' part of a currency's name?",
            true="It is a word of a currency's name, or a currency's symbol or code.",
            false="It says something else, such as the measure, a place or a period, or it "
            "joins two names.",
        )
    for position, (left, right) in enumerate(question.pairs):
        questions[f"joined|{position}"] = _noul(
            f"In `query`, are '{left}' and '{right}' parts of the name of one currency?",
            true="Together they name one currency, as 'Swiss' and 'franc' do.",
            false="They name two currencies, or one of them is no part of a currency's name.",
        )
    for position, place in enumerate(places):
        questions[f"place|{position}"] = _noul(
            f"In `query`, is '{place}' only a currency or part of a currency's name?",
            true=f"The words that '{place}' was read from name a currency, as 'Swiss' does in "
            "'Swiss franc'.",
            false=f"The query names '{place}' as a place it asks about, beside any currency.",
        )
    for position, phrase in enumerate(phrases):
        questions[f"phrase|{position}"] = _noul(
            f"In `query`, does '{phrase}' only say which currencies the exchange rate is between?",
            true="Every word of it names a currency or joins two currencies.",
            false="It says something else of the rate, such as its kind, its period or its place.",
        )
    return questions


def _named_questions(families: CurrencyFamilies, codes: Collection[str]) -> dict[str, NoulModel]:
    """Whether the question names each of `codes`, quoting it by its name in the family."""
    return {
        f"currency|{code}": _noul(
            f"Does `query` name the currency '{name}'?",
            true="The query names this currency by its name, a common or short name for it, "
            "its symbol or its code.",
            false="The query names no currency, or names another currency, such as one that "
            "shares a word with it.",
        )
        for code, name in families.names.items()
        if code in codes
    }


def remaining_questions(
    query: str, families: CurrencyFamilies, nouls: Mapping[str, float], *, places: Sequence[str]
) -> dict[str, NoulModel]:
    """The nouls asked second, empty when the answers `nouls` to `currency_questions` account
    for every word of `query` that is a currency's: each currency not asked about yet, since
    a currency can go by a word its name lacks ("shekel" for "New Israeli Sheqel"), and
    ``unheld``, whether `query` names one the families lack."""
    if not _unanswered(_question(query, families, places), families, nouls):
        return {}
    rest = [code for code in families.names if f"currency|{code}" not in nouls]
    return _named_questions(families, rest) | {
        "unheld": _noul(
            "Does `query` name a currency that is missing from `currencies`?",
            true="It names a currency, by any name, symbol or code, and no entry of "
            "`currencies` is that currency.",
            false="Every currency it names is an entry of `currencies`, or it names no currency.",
        )
    }


def _noul(instructions: str, *, true: str, false: str) -> NoulModel:
    return NoulModel(
        type="noul", instructions=instructions, criteria=NoulCriteria(true=true, false=false)
    )


def _currency_words(question: _Question, nouls: Mapping[str, float]) -> list[str]:
    """The words of `question` that are a currency's, in order, without those of an entity it
    asks about as a place."""
    asked = {
        word
        for n, words in enumerate(question.places)
        if nouls[f"place|{n}"] < NAMED_BAR
        for word in words
    }
    return [
        word
        for n, word in enumerate(question.words)
        if nouls[f"word|{n}"] >= NAMED_BAR and word.casefold() not in asked
    ]


def _phrases(question: _Question, nouls: Mapping[str, float]) -> list[list[str]]:
    """The currency words of `question`, casefolded, in runs of neighbours that name one
    currency: "Japanese yen", and "shekel" and "dollar" apart in "shekel dollar". Two words
    in some currency's name belong together where one name holds both, and the ``joined``
    answers tell for any other pair."""
    rated = {word.casefold() for word in _currency_words(question, nouls)}
    joined = {pair for n, pair in enumerate(question.pairs) if nouls[f"joined|{n}"] >= NAMED_BAR}
    phrases: list[list[str]] = []
    last = ""
    for token in question.tokens:
        if token in rated:
            one_name = set(question.fits.get(last, ())) & set(question.fits.get(token, ()))
            if last in rated and (one_name or (last, token) in joined):
                phrases[-1].append(token)
            else:
                phrases.append([token])
        last = token
    return phrases


def _codes_named(families: CurrencyFamilies, nouls: Mapping[str, float]) -> list[str]:
    return [code for code in families.names if nouls.get(f"currency|{code}", 0) >= NAMED_BAR]


def _shared_names(
    question: _Question, families: CurrencyFamilies, nouls: Mapping[str, float]
) -> list[NamedCurrency]:
    """The currencies named by words that fit several and that the question does not settle.
    The other words beside a shared one narrow it: "CFA franc" fits two of the ten francs. A
    shared word in the name of a currency the question does name is no name of its own, as
    "South" is in "South African rand"."""
    rated = _currency_words(question, nouls)
    certain = set(_codes_named(families, nouls))
    spoken_for = {
        word
        for phrase in _phrases(question, nouls)
        if any(certain.intersection(question.fits.get(word, ())) for word in phrase)
        for word in phrase
        if certain.isdisjoint(question.fits.get(word, ()))
    }
    shared: dict[tuple[str, ...], NamedCurrency] = {}
    for word in (word.casefold() for word in rated):
        if nouls.get(f"which|{word}", 1) >= NAMED_BAR or word in spoken_for:
            continue
        held = {
            code: [w for w in rated if code in question.fits.get(w.casefold(), ())]
            for code in question.fits[word]
        }
        most = max(len(words) for words in held.values())
        codes = tuple(
            sorted(
                (code for code, words in held.items() if len(words) == most),
                key=lambda code: -nouls[f"currency|{code}"],
            )
        )
        if len(codes) > 1:
            shared.setdefault(codes, NamedCurrency(text=" ".join(held[codes[0]]), codes=codes))
    return list(shared.values())


def _unanswered(
    question: _Question, families: CurrencyFamilies, nouls: Mapping[str, float]
) -> list[str]:
    """The currency words of `question` that stand in a phrase (`_phrases`) of which no
    currency it names holds a word. "Japanese" is answered in "Japanese yen", by the yen."""
    shared = _shared_names(question, families, nouls)
    named = {*_codes_named(families, nouls), *(code for name in shared for code in name.codes)}
    unanswered = {
        word
        for phrase in _phrases(question, nouls)
        if all(named.isdisjoint(question.fits.get(word, ())) for word in phrase)
        for word in phrase
    }
    return [word for word in _currency_words(question, nouls) if word.casefold() in unanswered]


def currency_reading(
    query: str,
    families: CurrencyFamilies,
    nouls: Mapping[str, float],
    *,
    places: Sequence[str],
    phrases: Sequence[str],
) -> CurrencyReading:
    """The reading `nouls`, the answers to `currency_questions` and `remaining_questions`,
    give. A word no named currency's name holds belongs to the currencies named by no word of
    their own, as "shekel" does, or to the one no member holds."""
    question = _question(query, families, places)
    rated = _currency_words(question, nouls)
    unanswered = _unanswered(question, families, nouls)
    shared = _shared_names(question, families, nouls)
    grouped = {code for name in shared for code in name.codes}
    own = {
        code: [word for word in rated if code in question.fits.get(word.casefold(), ())]
        for code in _codes_named(families, nouls)
    }
    named = [
        *(
            NamedCurrency(text=" ".join(words or unanswered or rated), codes=(code,))
            for code, words in own.items()
            if code != families.fixed and code not in grouped
        ),
        *shared,
    ]
    names_fixed = families.fixed in own
    unheld = nouls.get("unheld", 0) >= REFUSING_BAR
    known = bool(named or names_fixed)
    # A currency named by no word of its own name is named by the words left over.
    spoken_for = unheld or not all(own.values())
    answered = rated if spoken_for else [word for word in rated if word not in unanswered]
    words = frozenset(word.casefold() for word in answered)
    left = {word.casefold() for word in question.words} - words
    phrases_read = [set(phrase) for phrase in _phrases(question, nouls)]

    def stands_alone(place: set[str]) -> bool:
        """Whether the question gives `place` by itself as well as in a currency's name, as
        in "US dollar to euro exchange rate in the US"."""
        return any(phrase <= place for phrase in phrases_read) and any(
            phrase > place for phrase in phrases_read
        )

    def only_names(kind: str, texts: Sequence[str]) -> list[str]:
        return [text for n, text in enumerate(texts) if nouls[f"{kind}|{n}"] >= NAMED_BAR]

    return CurrencyReading(
        families=families,
        named=tuple(named),
        names_fixed=names_fixed,
        both_sides=names_fixed and not named and nouls["both"] >= NAMED_BAR,
        crossed=len(named) > 1 and not names_fixed and nouls["cross"] >= CROSS_BAR,
        unheld=(" ".join(unanswered) or query) if unheld else None,
        places=frozenset(
            place
            for place in only_names("place", places)
            if known
            and left.isdisjoint(_words(place.casefold()))
            and not stands_alone(set(_words(place.casefold())))
        ),
        phrases=frozenset(
            phrase
            for phrase in only_names("phrase", phrases)
            if not {w.casefold() for w in rated} & left & set(_words(phrase.casefold()))
        ),
        words=words,
    )


async def read_currencies(
    query: str,
    families: CurrencyFamilies,
    *,
    places: Sequence[str],
    phrases: Sequence[str],
    binder: Binder,
    deadline: float | None,
) -> tuple[CurrencyReading, dict[str, int]]:
    """The currencies `query` names among `families`, which of the entities `places` and the
    dropped `phrases` read from it only name them, and the calls' token usage. Jev answers on
    a part it binds, and the decision model (`SearchSettings.move_decision_model`) on any
    other part and when Jev fails. When neither answers, the reading is `unread`."""
    usage: dict[str, int] = {}
    try:
        questions = currency_questions(query, families, places=places, phrases=phrases)
        nouls = await _answers({"query": query}, questions, binder, usage, deadline=deadline)
        if rest := remaining_questions(query, families, nouls, places=places):
            held = {"query": query, "currencies": "; ".join(families.names.values())}
            nouls |= await _answers(held, rest, binder, usage, deadline=deadline)
    except LLMInfraError as exc:
        logger.warning("the currencies the question names went unread (%s)", exc)
        later = may_answer_later(exc)
        return CurrencyReading(families=families, unread=True, may_answer_later=later), usage
    return currency_reading(query, families, nouls, places=places, phrases=phrases), usage


async def _answers(
    state: dict[str, str],
    questions: dict[str, NoulModel],
    binder: Binder,
    usage: dict[str, int],
    *,
    deadline: float | None,
) -> dict[str, float]:
    """The answers to `questions` about `state`, adding the calls' tokens to `usage`.

    Raises:
        LLMInfraError: No model answered.
    """

    def spend(name: str, tokens: int) -> None:
        usage[name] = usage.get(name, 0) + tokens

    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    if isinstance(jev, JevBinder):
        try:
            nouls, call = await jev.judge(state, questions, deadline=deadline)
        except JevFailure as exc:
            logger.warning("the currency questions failed on Jev (%s)", exc.kind)
        else:
            spend("jev_input_tokens", call.input_tokens or 0)
            spend("jev_output_tokens", call.output_tokens or 0)
            return dict(nouls)
    if not settings().move_decision_model:
        raise LLMInfraError("no decision model is set to read the currencies a question names")
    try:
        answers = await decide(state, questions, settings=settings(), deadline=deadline)
    except DecisionFailure as exc:
        raise LLMInfraError(f"the decision model failed: {exc.error}") from exc
    if answers.input_tokens is None:
        spend(UNCOUNTED_CALLS, 1)
    else:
        spend("decision_input_tokens", answers.input_tokens)
        spend("decision_output_tokens", 0)
    return dict(answers.nouls)


async def read_recalled_families(hits: Sequence[DetectedSV]) -> CurrencyFamilies | None:
    """`recalled_families`, read off the event loop, since the first read of a family decodes
    every member."""
    return await asyncio.to_thread(recalled_families, hits)
