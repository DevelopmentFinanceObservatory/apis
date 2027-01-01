"""The last read of an answer: whether it shows what the question asks for.

Every step before this one reads a part of the question, so a fault in one of them can reach
the answer with nothing to say so. `unconfirmed_facts` gives Jev the question and the sentence
the answer is served with, and states a departure for each way the two differ."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Final

from typesafe_sdk import NoulCriteria, NoulModel

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevFailure
from dfo_apis.search.models.parts.departure import UNIT_REF
from dfo_apis.search.models.response import DefinitePart, Resolution, ResolveResponse
from dfo_apis.search.models.terms.vocab import DepartureCode
from dfo_apis.search.render.facts.departure_fact import DepartureFact, Unconfirmed
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.degraded_reads import note_cut_read, note_words_read

logger = logging.getLogger(__name__)

UNCONFIRMED_BAR: Final = 0.85
"""The least yes probability at which an answer states a difference. Of 296 recorded answers
judged right, 5 reach it, and of 20 judged wrong with nothing said, 9."""

CHECK_S: Final = 1.0
"""The seconds the check may take, and the seconds it leaves the steps after it. Of 120 checks
the slowest twentieth took over 0.2 s."""

_READ: Final = "answer_check"


def _noul(instructions: str, *, true: str, false: str) -> NoulModel:
    return NoulModel(
        type="noul", instructions=instructions, criteria=NoulCriteria(true=true, false=false)
    )


_QUESTIONS: Final[dict[str, NoulModel]] = {
    "quantity": _noul(
        "Does the table measure another quantity than the one the person asks for in `question`?",
        true="It counts something else: another subject, the opposite side of a movement, a "
        "total in place of the part asked for, or a stock in place of a change.",
        false="It measures what the person asks for, in any wording, unit, rate, share, price "
        "basis or source.",
    ),
    "form": _noul(
        "Does the person ask for a number or an amount where `table` gives only a share, a rate "
        "or an average, or the reverse?",
        true="The person asks how many or how much in all and the table gives only a percentage, "
        "a rate or a per-person figure, or the person asks for a percentage or a rate and the "
        "table gives only a total.",
        false="The table gives the form the person asks for, or the question names a measure and "
        "no form.",
    ),
    "place": _noul(
        "Is a country, region, city, territory or group that `question` names missing from "
        "`table`, or replaced by another?",
        true="Something the question names as a place, a giver or a receiver does not appear in "
        "the table under any name, and the table covers others or everyone instead.",
        false="Every place, giver and receiver of the question is in the table under some name, "
        "or is covered by a group it names.",
    ),
    "year": _noul(
        "Does `question` name a year or period that `table` leaves out?",
        true="A year or period the question names is outside the years of the table.",
        false="The question names no time, or the table covers it.",
    ),
    "condition": _noul(
        "Does `question` set a condition or split that `table` neither applies nor mentions?",
        true="The question narrows, excludes, or splits what is counted, by a topic, a kind, an "
        "age, a sex or a channel, and the table neither does so nor says that it does not.",
        false="Nothing of that kind is asked for, or the table applies it or says that it does "
        "not.",
    ),
}

_KINDS: Final[dict[str, Unconfirmed]] = {
    "quantity": "measure",
    "form": "measure",
    "place": "place",
    "year": "year",
    "condition": "condition",
}

_STATED: Final[dict[str, frozenset[DepartureCode]]] = {
    "quantity": frozenset({"closest_match", "measure_not_applied"}),
    "form": frozenset({"closest_match", "measure_not_applied", "operation_not_applied"}),
    "place": frozenset({"entity_unavailable", "direction_discarded", "official_donors_read"}),
    "year": frozenset({"year_unavailable"}),
    "condition": frozenset(
        {"measure_not_applied", "breakdown_not_applied", "operation_not_applied"}
    ),
}
"""The departures that already tell the reader of each difference."""


def _stated(question: str, part: DefinitePart) -> bool:
    return any(
        departure.code in _STATED[question]
        and departure.binding_ref != UNIT_REF
        # Without the request's words it states a convention, on most aid answers.
        and (departure.code != "official_donors_read" or departure.asked is not None)
        for departure in part.departures
    )


def _table(sentence: str, parts: Sequence[DefinitePart]) -> str:
    """`sentence` and the places the parts show, which a heading counts past a few
    ("4 recipients")."""
    places = dict.fromkeys(
        entity.label for part in parts for entity in part.spec.resolved.entities if entity.label
    )
    return f"{sentence} Places shown: {', '.join(places)}." if len(places) > 3 else sentence


async def unconfirmed_facts(
    query: str, response: ResolveResponse, *, binder: Binder | None, deadline: float | None
) -> tuple[DepartureFact, ...]:
    """What the definite parts of `response` leave unconfirmed of `query`, less what they state
    already: one fact, which names the difference where there is one part and one difference.
    Empty under a profile that checks nothing (`AnswerProfile.checks_answer`), where a part is
    not definite, since it says what it lacks, and where no Jev binds. An
    answer that went unchecked stands as it is, and no cache stores it (`note_cut_read`)."""
    if not answer_profile.current().checks_answer:
        return ()
    jev = binder.primary if isinstance(binder, FallbackBinder) else binder
    if not isinstance(jev, JevBinder) or not isinstance(response, Resolution):
        return ()
    parts = [part for part in response.parts if isinstance(part, DefinitePart)]
    if len(parts) < len(response.parts) or response.rendered_sentence is None:
        return ()
    if isinstance(binder, FallbackBinder) and binder.fell_back:
        note_cut_read(_READ)
        return ()
    note_words_read(query)
    budget = time.monotonic() + CHECK_S
    try:
        nouls, _call = await jev.judge(
            {"question": query, "table": _table(response.rendered_sentence, parts)},
            _QUESTIONS,
            deadline=budget if deadline is None else min(budget, deadline - CHECK_S),
        )
    except JevFailure as exc:
        logger.warning("the answer went unchecked against its question (%s)", exc.kind)
        note_cut_read(_READ)
        return ()
    except Exception:
        logger.exception("the check of the answer against its question raised")
        note_cut_read(_READ)
        return ()
    kinds = {
        _KINDS[question]
        for question in _QUESTIONS
        if nouls.get(question, 0.0) >= UNCONFIRMED_BAR
        and not any(_stated(question, part) for part in parts)
    }
    if not kinds:
        return ()
    (kind, *others) = kinds
    return (
        DepartureFact(
            code="answer_unconfirmed",
            binding_ref=None,
            unconfirmed="part" if others or len(parts) > 1 else kind,
        ),
    )
