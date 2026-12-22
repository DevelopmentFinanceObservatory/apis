"""The currencies a question about an exchange rate names, read against the ones the source
publishes.

A family of exchange rates has one member per currency, each converting one fixed currency
(`fromCurrency`, the US dollar in FAO's families) into another (`toCurrency`). A question
names the pair in either order, under any name for either currency, and the source publishes
one direction. `read_currencies` asks a decision model whether the question names each
currency, quoting it as the members' own names give it. That reading decides both slots
(`CurrencyReading.bind`), so the order of the words decides nothing. A pair or a currency no
member holds is refused by name (`CurrencyReading.missing`). No inverse or cross rate is
computed.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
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
from dfo_apis.search.models.parts.warning_codes import EXCHANGE_RATE_DIRECTION
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.clients.graph import DetectedSV
from dfo_apis.search.runtime.clients.llm_clients import UNCOUNTED_CALLS
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import mirrored_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey

logger = logging.getLogger(__name__)

FROM_CURRENCY: Final = "fromCurrency"
TO_CURRENCY: Final = "toCurrency"
_EXCHANGE_RATE: Final = "exchangeRate"

NAMED_BAR: Final = 0.5
"""The least yes probability at which the question names a currency, names the fixed currency
on both sides, or uses a text for a currency alone. On 44 questions Jev rates the
currencies named at 0.51 or more and every other at 0.41 or less."""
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
class CurrencyReading:
    """The currencies a question names among `families`: `targets`, the ones other than the
    fixed currency, in the families' order; `names_fixed`, whether it names the fixed one;
    `both_sides`, whether it names the fixed one as both currencies; `crossed`, whether it
    sets two targets against each other; `unheld`, its words for a currency no member holds,
    None when it names none; `places`, the entities asked about that only name a currency;
    `phrases`, the dropped phrases asked about that only name the pair; and `words`, the
    question's words that belong to a currency's name, casefolded."""

    families: CurrencyFamilies
    targets: tuple[str, ...]
    names_fixed: bool
    both_sides: bool = False
    crossed: bool = False
    unheld: str | None = None
    places: frozenset[str] = frozenset()
    phrases: frozenset[str] = frozenset()
    words: frozenset[str] = frozenset()

    @property
    def names_any(self) -> bool:
        """Whether the question names some currency the families hold."""
        return self.names_fixed or bool(self.targets)

    def states(self, phrase: str) -> bool:
        """Whether `phrase` is words of the currencies' names alone, which the currency slots
        answer, as "real" is in "Brazilian real to US dollar"."""
        return phrase in self.phrases or set(phrase.casefold().split()) <= self.words

    def missing(self) -> tuple[ResolvedQualifier, ...]:
        """The terms no member answers, empty when one may: a currency no member holds, which
        no code names, or each target of a crossed pair."""
        if self.unheld is not None:
            return (
                ResolvedQualifier(
                    text=self.unheld, named=[], slot=TO_CURRENCY, disposition="no_vocabulary"
                ),
            )
        if not self.crossed:
            return ()
        return tuple(
            ResolvedQualifier(
                text=self.families.names[code],
                named=[GraphRef(ref=code, label=self.families.names[code])],
                slot=TO_CURRENCY,
                disposition="unbound",
            )
            for code in self.targets
        )

    def bind(self, bindings: Sequence[SlotBindingDraft]) -> list[SlotBindingDraft]:
        """`bindings` with `toCurrency` on the currencies the question names: each target, the
        fixed currency when it is named on both sides, or nothing. Beside a bound
        `toCurrency`, `fromCurrency` takes the fixed currency, and it keeps its draft beside
        an open one."""
        targets = [self.families.fixed] if self.both_sides else list(self.targets)
        values = {TO_CURRENCY: targets}
        if targets:
            values[FROM_CURRENCY] = [self.families.fixed]
        return [
            _draft(draft, values[prop]) if (prop := draft.property_dcid) in values else draft
            for draft in bindings
        ]

    def direction_warning(self, bindings: Sequence[SlotBindingDraft]) -> Warning | None:
        """The warning stating the direction the source publishes, on an answer binding
        `bindings` to a question that names the fixed currency and another. None on a
        question naming one currency, or an answer that binds none of the targets."""
        bound = next(
            (draft.value_dcids for draft in bindings if draft.property_dcid == TO_CURRENCY), []
        )
        shown = [code for code in self.targets if code in bound]
        if not self.names_fixed or not shown:
            return None
        names = self.families.names
        fixed, labels = names[self.families.fixed], [names[code] for code in shown]
        return Warning(
            code=EXCHANGE_RATE_DIRECTION,
            severity="info",
            message=(
                f"The source publishes this exchange rate from {fixed} to {', '.join(labels)}: "
                f"each value is the amount of that currency one unit of {fixed} buys."
            ),
            params={
                "from_currency": self.families.fixed,
                "from_label": fixed,
                "to_currencies": shown,
                "to_labels": labels,
            },
        )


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
    does, on a part whose currencies went unread, since no words back that reading."""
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
    begins with ("Standardized currency exchange rate from US Dollar (USD) to ")."""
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
            names.setdefault(code, name[start:])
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


def currency_questions(
    query: str, families: CurrencyFamilies, *, places: Sequence[str], phrases: Sequence[str]
) -> dict[str, NoulModel]:
    """The nouls `read_currencies` asks, by id: ``currency|CODE`` for each currency,
    ``both``, ``cross`` and ``unheld``, ``word|N`` and ``missing|N`` for each word of `query`,
    ``place|N`` for each of `places`, and ``phrase|N`` for each of `phrases`."""
    fixed = families.names[families.fixed]
    questions = {
        f"currency|{code}": _noul(
            f"Does `query` name the currency '{name}'?",
            true="The query names this currency by its name, a common or short name for it, "
            "its symbol or its code.",
            false="The query names no currency, or names another currency, such as one that "
            "shares a word with it.",
        )
        for code, name in families.names.items()
    }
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
    questions["unheld"] = _noul(
        "Does `query` name a currency that is missing from `currencies`?",
        true="It names a currency, by any name, symbol or code, and no entry of `currencies` "
        "is that currency.",
        false="Every currency it names is an entry of `currencies`, or it names no currency.",
    )
    for position, word in enumerate(query.split()):
        questions[f"word|{position}"] = _noul(
            f"In `query`, is '{word}' part of a currency's name?",
            true="It is a word of a currency's name, or a currency's symbol or code.",
            false="It says something else, such as the measure, a place or a period, or it "
            "joins two names.",
        )
        questions[f"missing|{position}"] = _noul(
            f"In `query`, is '{word}' part of the name of a currency that is missing from "
            "`currencies`?",
            true="It is a word of such a currency's name, or its symbol or code.",
            false="It belongs to the name of a currency in `currencies`, or to no currency's.",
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


def _noul(instructions: str, *, true: str, false: str) -> NoulModel:
    return NoulModel(
        type="noul", instructions=instructions, criteria=NoulCriteria(true=true, false=false)
    )


def currency_reading(
    query: str,
    families: CurrencyFamilies,
    nouls: Mapping[str, float],
    *,
    places: Sequence[str],
    phrases: Sequence[str],
) -> CurrencyReading:
    """The reading `nouls`, the answers to `currency_questions`, give. A currency no member
    holds is quoted by the words of `query` that name it, or by the whole query when none is
    told apart."""

    def rated(kind: str, texts: Sequence[str]) -> list[str]:
        return [text for n, text in enumerate(texts) if nouls[f"{kind}|{n}"] >= NAMED_BAR]

    named = [code for code in families.names if nouls[f"currency|{code}"] >= NAMED_BAR]
    targets = tuple(code for code in named if code != families.fixed)
    names_fixed = families.fixed in named
    words = query.split()
    missing = " ".join(rated("missing", words)) or query
    return CurrencyReading(
        families=families,
        targets=targets,
        names_fixed=names_fixed,
        both_sides=names_fixed and not targets and nouls["both"] >= NAMED_BAR,
        crossed=len(targets) > 1 and not names_fixed and nouls["cross"] >= CROSS_BAR,
        unheld=missing if nouls["unheld"] >= REFUSING_BAR else None,
        places=frozenset(rated("place", places)),
        phrases=frozenset(rated("phrase", phrases)),
        words=frozenset(word.casefold() for word in rated("word", words)),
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
    dropped `phrases` read from it only name them, and the calls' token usage. Jev answers on a part it binds, and the decision
    model (`SearchSettings.move_decision_model`) on any other part and when Jev fails.

    Raises:
        LLMInfraError: No model answered. A part that guessed its currencies could state a
            rate the question did not ask for.
    """
    state = {"query": query, "currencies": "; ".join(families.names.values())}
    questions = currency_questions(query, families, places=places, phrases=phrases)
    usage: dict[str, int] = {}
    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    if isinstance(jev, JevBinder):
        try:
            nouls, call = await jev.judge(state, questions, deadline=deadline)
        except JevFailure as exc:
            logger.warning("the currency questions failed on Jev (%s)", exc.kind)
        else:
            usage["jev_input_tokens"] = call.input_tokens or 0
            usage["jev_output_tokens"] = call.output_tokens or 0
            return currency_reading(query, families, nouls, places=places, phrases=phrases), usage
    if not settings().move_decision_model:
        raise LLMInfraError("no decision model is set to read the currencies a question names")
    try:
        answers = await decide(state, questions, settings=settings(), deadline=deadline)
    except DecisionFailure as exc:
        raise LLMInfraError(f"the currencies the question names went unread: {exc.error}") from exc
    if answers.input_tokens is None:
        usage[UNCOUNTED_CALLS] = 1
    else:
        usage |= {"decision_input_tokens": answers.input_tokens, "decision_output_tokens": 0}
    return currency_reading(query, families, answers.nouls, places=places, phrases=phrases), usage


async def read_recalled_families(hits: Sequence[DetectedSV]) -> CurrencyFamilies | None:
    """`recalled_families`, read off the event loop, since the first read of a family decodes
    every member."""
    return await asyncio.to_thread(recalled_families, hits)
