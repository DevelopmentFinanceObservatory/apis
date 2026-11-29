"""Gemini Decision 1 asked the house move's questions on the Gemini route.

On the Gemini route the engine asks the house move's ``split|P`` and ``narrow|P`` nouls
(`jev_request.move_questions`) of the decision model `SearchSettings.move_decision_model`
on the Gemini Decisions API (`decide`), as it asks Jev them on the Jev route
(`phase_rank_bind._judge_move`).

The API takes question ids of letters, digits, ``_`` and ``-`` only, so ``split|P`` goes out
as ``split-P`` and comes back under its own id.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from search.engine.binders.jev_client import JevQuestion
from search.engine.clients.loop_local import LoopLocal
from search.engine.config import SearchSettings

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

# Seconds one call may take. Google states 150 to 250 ms end to end; the bind's own Jev
# call has 2.5 s (`SearchSettings.jev_ceiling_s`).
CEILING_S = 2.5

# US dollars per input token, the Decisions API's list price of $0.10 per million input
# tokens. Output tokens are free and always zero.
USD_PER_INPUT_TOKEN = 0.10 / 1_000_000

_CLIENTS: LoopLocal[httpx.AsyncClient] = LoopLocal()


@dataclass(frozen=True, slots=True)
class DecisionAnswers:
    """The decision model's yes probabilities by question id (``split|P``, ``narrow|P``),
    the input tokens it billed, the call's wall time in milliseconds and its list cost."""

    nouls: dict[str, float]
    input_tokens: int
    ms: int

    @property
    def cost_usd(self) -> float:
        return self.input_tokens * USD_PER_INPUT_TOKEN


def _wire_id(qid: str) -> str:
    return qid.replace("|", "-", 1)


def decision_body(
    state: Mapping[str, str], questions: Mapping[str, JevQuestion], *, model: str
) -> dict:
    """The Decisions API request asking `questions` of `model`: `state` as JSON in one
    shared input, and each noul's instructions and criteria as the Jev bind words them, so
    the two vendors answer the same text."""
    return {
        "model": f"models/{model}",
        "input": json.dumps(state),
        "questions": {
            _wire_id(qid): {
                "type": "noul",
                "instructions": question["instructions"],
                "criteria": {
                    "true_description": (question.get("criteria") or {}).get("true", ""),
                    "false_description": (question.get("criteria") or {}).get("false", ""),
                },
            }
            for qid, question in questions.items()
            if question["type"] == "noul"
        },
    }


def _noul_ids(questions: Mapping[str, JevQuestion]) -> list[str]:
    return [qid for qid, question in questions.items() if question["type"] == "noul"]


async def decide(
    state: Mapping[str, str],
    questions: Mapping[str, JevQuestion],
    *,
    settings: SearchSettings,
) -> DecisionAnswers:
    """The decision model `SearchSettings.move_decision_model`'s answers to the nouls of
    `questions` over `state`, keyed by `questions`' own ids.

    Raises:
        httpx.HTTPError: The call failed, overran `CEILING_S` or answered an error status.
        KeyError: A question came back unanswered.
    """
    body = decision_body(state, questions, model=settings.move_decision_model)
    client = _CLIENTS.get(
        lambda: httpx.AsyncClient(
            headers={"x-goog-api-key": settings.gemini_api_key}, timeout=CEILING_S
        )
    )
    started = time.perf_counter()
    response = await client.post(DECISIONS_URL, json=body)
    response.raise_for_status()
    reply = response.json()
    answers = reply["answers"]
    return DecisionAnswers(
        nouls={qid: float(answers[_wire_id(qid)]["noul"]) for qid in _noul_ids(questions)},
        input_tokens=int(reply.get("usage", {}).get("total_input_tokens", 0)),
        ms=round((time.perf_counter() - started) * 1000),
    )
