"""The currencies an exchange-rate question names, read against the ones the source publishes.

A question names the pair in either order, under any name, and the source publishes one direction. A
decision model says which currencies are named, so word order decides nothing. A word several share
("rupee") offers one candidate per currency, and a pair or currency no member has is refused by
name. No inverse or cross rate is computed.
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
"""The least yes probability at which the question names a currency, or says which of those sharing
a word it means. Measured Jev ratings leave a gap around it (named 0.51 and up, others 0.41 and
down).
"""
REFUSING_BAR: Final = 0.7
"""The bar for a currency no member has. Higher, since "peso", shared by several held currencies,
rates 0.5.
"""
CROSS_BAR: Final = 0.85
"""The bar for two currencies set against each other. "euro and yen exchange rates", which lists
two, rates 0.75.
"""


@dataclass(frozen=True, slots=True)
class CurrencyFamilies:
    """The families converting `fixed`: `names` by currency code, and `members`, the best recalled
    family's member for each.
    """

    fixed: str
    names: Mapping[str, str]
    members: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class NamedCurrency:
    """A named currency's words, and the codes they fit, the likeliest first."""

    text: str
    codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CurrencyReading:
    """The currencies a question names among `families`.

    `unread` means no model answered, so the reading states nothing.
    """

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
        return self.names_fixed or bool(self.named)

    @property
    def targets(self) -> tuple[str, ...]:
        """Every currency `named` fits, once each. The first is elected and the rest are its rivals."""
        return tuple(dict.fromkeys(code for named in self.named for code in named.codes))

    def states(self, phrase: str) -> bool:
        """Whether `phrase` is only words of the currencies read, as "real" is in "Brazilian real"."""
        return phrase in self.phrases or set(_words(phrase.casefold())) <= self.words

    def missing(self) -> tuple[ResolvedQualifier, ...]:
        """The terms no member answers, empty when one may."""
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
        """`bindings` with both slots on the currencies the question names.

        Naming only the fixed one drops a currency's rate to itself. With `toCurrency` open about
        one place, `fromCurrency` takes the fixed currency, since the family's total has no data.
        """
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
        """One copy of `bindings` per target after the first."""
        return [
            [_draft(d, [code]) if d.property_dcid == TO_CURRENCY else d for d in bindings]
            for code in self.targets[1:]
        ]

    def warnings(self, bindings: Sequence[SlotBindingDraft]) -> tuple[Warning, ...]:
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
    kind = "unbound" if not values else "value" if len(values) == 1 else "set"
    return SlotBindingDraft(
        axis=slot.axis, property_dcid=slot.property_dcid, kind=kind, value_dcids=values
    )


def keys_by_currency_pair(shape: ShapeDraft) -> bool:
    slots = {key.property_dcid for key in shape.slot_keys}
    return shape.meas_prop_dcid == _EXCHANGE_RATE and {FROM_CURRENCY, TO_CURRENCY} <= slots


def without_unread_identity(bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
    """`toCurrency` opened where it equals `fromCurrency`, since that rate is 1 everywhere."""
    fixed = next((d.value_dcids for d in bindings if d.property_dcid == FROM_CURRENCY), [])
    return [
        _draft(draft, [])
        if draft.property_dcid == TO_CURRENCY and draft.value_dcids and draft.value_dcids == fixed
        else draft
        for draft in bindings
    ]


def recalled_families(hits: Sequence[DetectedSV]) -> CurrencyFamilies | None:
    """The currency families among recall's hits. None unless the best hit measures an exchange rate
    and the families convert from one currency.
    """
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
    """The currencies `families` convert between, each named by what its member's name adds to the
    family's common prefix, or by its code where that gives another's, as FAO names the leone
    "Ethiopian Birr (ETB)".
    """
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
    start = 0
    for letters in zip(*names, strict=False):
        if len(set(letters)) > 1:
            break
        start += 1
    return next(iter(names), "").rfind(" ", 0, start) + 1


def _words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def joined_texts(texts: Iterable[str]) -> str:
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
    """The nouls `read_currencies` asks first, by id."""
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
    """The nouls asked second, empty when the first answers cover every currency word. A currency
    can go by a word its name lacks ("shekel" for "New Israeli Sheqel").
    """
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
    """The currency words in runs of neighbours that name one currency."""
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
    """The currencies named by a shared word that the question does not settle."""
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
    """The currency words that no named currency covers."""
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
    """The reading the answers give. A word no named currency's name has belongs to one named by
    other words, or to the unheld one.
    """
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
    spoken_for = unheld or not all(own.values())
    answered = rated if spoken_for else [word for word in rated if word not in unanswered]
    words = frozenset(word.casefold() for word in answered)
    left = {word.casefold() for word in question.words} - words
    phrases_read = [set(phrase) for phrase in _phrases(question, nouls)]

    def stands_alone(place: set[str]) -> bool:
        """Whether `place` also stands alone, not only inside a currency's name."""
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
    """The currencies `query` names, which places and phrases only name them, and token usage.

    Jev answers on a part it binds, else the decision model. When neither does, the reading is
    `unread`.
    """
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
        LLMInfraError: no model answered.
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
    """Off the event loop, since the first read of a family decodes every member."""
    return await asyncio.to_thread(recalled_families, hits)
