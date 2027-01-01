"""Gemini Decision 1 asked the house move's questions on the Gemini route.

On the Gemini route the engine asks the house move's ``split|P`` and ``narrow|P`` nouls
(`jev_request.move_questions`) of the decision model `SearchSettings.move_decision_model`
on the Gemini Decisions API (`decide`), as it asks Jev them on the Jev route
(`phase_rank_bind._judge_move`).

The API takes question ids of letters, digits, ``_`` and ``-`` only, so ``split|P`` goes out
as ``split-P`` and comes back under its id.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from dfo_apis.search.runtime.budgets.deadline import call_ceiling
from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.jev_client import JevQuestion
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.config import SearchSettings
from dfo_data_tools.platform.telemetry.request_metrics import timed_read
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

# Seconds one call may take. Google states 150 to 250 ms end to end. The bind's Jev
# call has 2.5 s (`SearchSettings.jev_ceiling_s`).
CEILING_S = 2.5

# US dollars per input token, the Decisions API's list price of $0.10 per million input
# tokens. Output tokens are free and always zero.
USD_PER_INPUT_TOKEN = 0.10 / 1_000_000

_CLIENTS: LoopLocal[httpx.AsyncClient] = LoopLocal()


@dataclass(frozen=True, slots=True)
class DecisionAnswers:
    """The decision model's yes probabilities by question id (``split|P``, ``narrow|P``),
    the input tokens it billed, the call's wall time in milliseconds and its list cost.
    The tokens and cost are None when the reply states no ``total_input_tokens``."""

    nouls: dict[str, float]
    input_tokens: int | None
    ms: int

    @property
    def cost_usd(self) -> float | None:
        return None if self.input_tokens is None else self.input_tokens * USD_PER_INPUT_TOKEN


class DecisionFailure(Exception):
    """A decision call that did not give any answer (`decide`): `error` names the failure, the class
    of the error behind it (``HTTPStatusError``, ``ConnectError``, ``TimeoutError``,
    ``ValueError``), and `sent` says whether the request's headers began to go out, so a
    call that never reached the API bills and counts nothing
    (`phase_rank_bind._MoveJudgement.usage`)."""

    def __init__(self, error: str, *, sent: bool) -> None:
        super().__init__(f"decision call failed: {error}")
        self.error = error
        self.sent = sent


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


def _provider_failed(failure: Exception, ceiling: float) -> bool:
    """Whether the API failed a sent call (`spend.is_provider_fault`), or gave no answer in the
    whole `CEILING_S`. The model writes no output, so no question makes it take that long. A
    shorter `ceiling` is what the answer had left."""
    if isinstance(failure, TimeoutError | httpx.TimeoutException):
        return ceiling >= CEILING_S
    status = failure.response.status_code if isinstance(failure, httpx.HTTPStatusError) else None
    return spend.is_provider_fault(failure, status=status, writes_output=False)


async def decide(
    state: Mapping[str, str],
    questions: Mapping[str, JevQuestion],
    *,
    settings: SearchSettings,
    deadline: float | None = None,
) -> DecisionAnswers:
    """The decision model `SearchSettings.move_decision_model`'s answers to the nouls of
    `questions` over `state`, keyed by the ids in `questions`. One `asyncio.timeout` bounds
    the whole call, connection, upload, wait and read together: `CEILING_S`, or the time
    left before `deadline` (`time.monotonic`, the part's `ResolveState.deadline`) where
    that is less (`deadline.call_ceiling`). With less than `deadline.MIN_CALL_S` remaining, the request is skipped. The key goes with each request, so the loop's one client serves
    whatever key the settings contain when it is called. The request is sent once its headers
    begin to go out, as the transport reports through httpx's ``trace`` extension
    (``send_request_headers.started``), so a stall while the connection opens leaves it
    unsent.

    The call runs under the request's spend scope (`spend.active_scope`), and raises
    `NoSpendScope` unsent outside one. Under a metered scope a call with time to be sent first
    reserves the most it can cost, priced from the request body's length, which bounds its
    input tokens. It settles to the input tokens the reply bills. The API does not bill
    output, so the call does not send an output-token cap. A call never sent releases its
    reservation, by any failure or by cancellation. One sent that fails, or whose reply states
    no input tokens, keeps it.

    Raises:
        DecisionFailure: Too little time was left to send the call (``deadline``), the
            call failed, answered an error status or overran its ceiling
            (`httpx.HTTPError`, `TimeoutError`), or the reply is not the shape
            the API states, or a question came back unanswered (`ValueError`, `_answers`).
        ProblemError, SpendExhausted, CountExhausted, LedgerUnavailable: the spend scope
            refused the reservation, and nothing was sent.
    """
    ceiling = call_ceiling(CEILING_S, deadline)
    if ceiling is None:
        raise DecisionFailure("deadline", sent=False) from TimeoutError()
    body = decision_body(state, questions, model=settings.move_decision_model)
    scope = spend.active_scope()
    hold = None
    if scope is not None:
        hold = await scope.reserve(
            model=settings.move_decision_model,
            input_tokens=len(json.dumps(body).encode()),
            capped=False,
        )
    client = _CLIENTS.get(lambda: httpx.AsyncClient(timeout=CEILING_S))
    sent = False

    async def trace(event: str, _info: Mapping[str, Any]) -> None:
        nonlocal sent
        if event.endswith("send_request_headers.started"):
            sent = True

    started = time.perf_counter()
    try:
        with timed_read("model"):
            async with asyncio.timeout(ceiling):
                response = await client.post(
                    DECISIONS_URL,
                    json=body,
                    headers={
                        "x-goog-api-key": settings.gemini_api_key,
                        **outbound_trace_headers(),
                    },
                    extensions={"trace": trace},
                )
                response.raise_for_status()
                reply = response.json()
        nouls, input_tokens = _answers(reply, _noul_ids(questions))
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        if scope is not None and hold is not None and sent and _provider_failed(exc, ceiling):
            scope.provider_failed(hold)
        raise DecisionFailure(type(exc).__name__, sent=sent) from exc
    finally:
        if scope is not None and hold is not None and not sent:
            # Shielded, so the release runs even when a cancellation ended the call.
            await asyncio.shield(spend.release(scope, hold))
    if scope is not None and hold is not None and input_tokens is not None:
        await scope.settle(hold, input_tokens=input_tokens, output_tokens=0, calls=1)
    return DecisionAnswers(
        nouls=nouls,
        input_tokens=input_tokens,
        ms=round((time.perf_counter() - started) * 1000),
    )


def _answers(reply: object, ids: Sequence[str]) -> tuple[dict[str, float], int | None]:
    """The yes probability of each question in `ids` and the billed input tokens in
    `reply`, a Decisions API reply: an object whose ``answers`` maps each wire id to an
    object with ``noul``, a number from 0 to 1, and whose optional ``usage`` contains
    ``total_input_tokens``, a whole number. The tokens are None when the reply states
    none, so the part counts the call under `clients.llm.UNCOUNTED_CALLS`.

    Raises:
        ValueError: `reply` is any other shape, or lacks an answer to one of `ids`.
    """
    if not isinstance(reply, dict) or not isinstance(answers := reply.get("answers"), dict):
        raise ValueError("decision reply holds no answers object")
    nouls: dict[str, float] = {}
    for qid in ids:
        answer = answers.get(_wire_id(qid))
        noul = answer.get("noul") if isinstance(answer, dict) else None
        if isinstance(noul, bool) or not isinstance(noul, int | float) or not 0 <= noul <= 1:
            raise ValueError(f"decision reply answers {qid!r} with no probability")
        nouls[qid] = float(noul)
    usage = reply.get("usage")
    if usage is None:
        return nouls, None
    if not isinstance(usage, dict):
        raise ValueError("decision reply holds a usage that is no object")
    tokens = usage.get("total_input_tokens")
    if tokens is not None and (
        isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
    ):
        raise ValueError("decision reply bills no whole number of input tokens")
    return nouls, tokens
