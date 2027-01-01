"""The house move's questions asked of the Gemini Decisions API.

The API takes only letters, digits, `_` and `-` in question ids, so `split|P` is sent as `split-P`.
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

# Seconds per call. Google states 150 to 250 ms end to end.
CEILING_S = 2.5

# List price per input token. Output tokens are free.
USD_PER_INPUT_TOKEN = 0.10 / 1_000_000

_CLIENTS: LoopLocal[httpx.AsyncClient] = LoopLocal()


# This docstring is part of the schema digest the recorded eval bank is checked against
# (`search.eval.bank_model`), so a change to it needs a new recording.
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
    """A call with no answer. `sent` says whether headers went out, since an unsent call bills
    nothing.
    """

    def __init__(self, error: str, *, sent: bool) -> None:
        super().__init__(f"decision call failed: {error}")
        self.error = error
        self.sent = sent


def _wire_id(qid: str) -> str:
    return qid.replace("|", "-", 1)


def decision_body(
    state: Mapping[str, str], questions: Mapping[str, JevQuestion], *, model: str
) -> dict:
    """Worded as the Jev bind words them, so both vendors answer the same text."""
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
    """A full `CEILING_S` without answer is the API's fault, since the model writes no output. A
    shorter ceiling is what the deadline had left.
    """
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
    """The decision model's answers, bounded by `CEILING_S` or the time left before `deadline`.

    A metered scope reserves the maximum cost first. A call never sent releases it, and one sent
    that fails or states no tokens keeps it.

    Raises:
        DecisionFailure: Too little time, a failed or late call, or a bad or incomplete reply.
        NoSpendScope: Outside a spend scope.
        ProblemError, SpendExhausted, CountExhausted, LedgerUnavailable: Reservation refused.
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
            # Shielded, so the release runs even when cancellation ended the call.
            await asyncio.shield(spend.release(scope, hold))
    if scope is not None and hold is not None and input_tokens is not None:
        await scope.settle(hold, input_tokens=input_tokens, output_tokens=0, calls=1)
    return DecisionAnswers(
        nouls=nouls,
        input_tokens=input_tokens,
        ms=round((time.perf_counter() - started) * 1000),
    )


def _answers(reply: object, ids: Sequence[str]) -> tuple[dict[str, float], int | None]:
    """Raises `ValueError` for any other reply shape or a missing answer. Tokens may be `None`."""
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
