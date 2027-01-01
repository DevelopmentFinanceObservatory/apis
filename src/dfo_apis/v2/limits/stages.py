"""The model calls a route 4 answer runs, by stage, under the search settings, and what
each costs at most: the reservation an answer is admitted with, and the calls that reserve
their shortfall on top of it (`spend.RequestSpend`).

No model call is sent without a reservation that covers its most cost. Admission reserves
the primary route for the parts the body asks (`answer_stages`):

| Stage          | Runs when                          | Model                        | Calls          |
| :------------- | :--------------------------------- | :--------------------------- | :------------- |
| `query_read`   | no parser service is configured    | `parser_fallback_model`      | 1 an answer    |
| `bind`, Jev    | `binder` is `jev`                  | `jev_model`                  | 3 a part       |
| `answer_check` | `binder` is `jev`                  | `jev_model`                  | 1 an answer    |
| `bind`, Gemini | `binder` is `gemini` or `shadow`   | `engine_model`               | 1 a part       |
| `move`, Gemini | `binder` is `gemini` or `shadow`   | `move_decision_model`        | 1 a part       |
| `stated_words` | `binder` is `gemini` or `shadow`   | `engine_model`               | 1 a part       |

The parser service reads the query without a model call, so only its Gemini fallback
(`clients.parser_fallback.read_with_gemini`) is a stage. On the Jev route a part sends Jev
three requests (`binders.jev.binder.JevBinder`): it binds (`elect`), rates the words stated
(`restated`) and judges the house move (`judge`), and the answer sends one more
(`search.engine.answer_check`). On the Gemini route it binds with
`binding.bind`, rates the words stated with `stated_words_read.read_stated_words` and asks
the decision model the move (`binders.gemini.decision.decide`). Under `binder = "jev"` with
`jev_traffic_pct` below 100 a query may take either route, so the answer reserves for the
costlier. A shadow binder's Jev call reserves in the service's scope, so it is not the
answer's.

Every other call on the answer path reserves its shortfall before it is sent: the parts
the question read finds past those the body asked, topped up once after the read; the query read's second sample; a party reading's second attempt; the UN gap-fill
pass; the default-after-others pass; the readings of an ambiguous entity's candidates; the
parser service's Gemini fallback; and the Jev binder's Gemini fallback for a part. Each logs
the top-up at warning, so frequent top-ups show an outage of the parser or of Jev. A top-up
the ceiling refuses stops its call before it is sent. The ledger's refusal is kept on the
scope (`RequestSpend.refusal`), every later call of the answer raises it before it is sent,
and the route ends the answer with it: `503
model_unavailable`, cause `spend_in_flight` or `spend_share_spent`, or `429
allowance_exhausted` for a caller at its own cap. Every reservation already
written settles at the answer's close, so nothing charged is lost from the ledger.

Each Gemini stage is priced at its stage's output-token cap (`clients.llm_clients.
STAGE_OUTPUT_TOKENS`), the cap its call is sent with, and every stage on its model's price
row. A prompt past the input its stage reserves tops up too.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from google.genai.types import GenerateContentConfig

from dfo_apis.search.runtime.clients.jev_split import JEV_REQUEST_TOKENS
from dfo_apis.search.runtime.clients.llm import _input_bound
from dfo_apis.search.runtime.clients.llm_clients import STAGE_OUTPUT_TOKENS
from dfo_apis.search.runtime.clients.parser_contract import Target, fallback_message
from dfo_apis.search.runtime.clients.parser_fallback import SYSTEM_PROMPT
from dfo_apis.search.runtime.config import SearchSettings
from dfo_apis.v2.limits.prices import cost_micros, price_of

QUERY_BYTES = 4_096
"""The query bytes the query read reserves input for."""
BIND_INPUT_TOKENS = 65_536
"""The input a Gemini bind call reserves: the bank's largest bind prompt bound is 51,702
bytes."""
STATED_WORDS_INPUT_TOKENS = 4_096
"""The input a stated-words call reserves: the bank's largest is 3,420 bytes."""
MOVE_INPUT_TOKENS = 16_384
"""The input a decision call reserves, in its JSON body's bytes. The bank records no decision
body, so a larger one reserves its shortfall."""
JEV_REQUESTS_PER_PART = 3
"""A part's Jev requests on the Jev route: its bind, its words stated and its move."""


@functools.cache
def query_read_input_tokens() -> int:
    """The input the query read reserves: the bound of the fallback's system prompt, schema
    and message around an empty query, plus `QUERY_BYTES`."""
    config = GenerateContentConfig(system_instruction=SYSTEM_PROMPT, response_schema=Target)
    return _input_bound(fallback_message("", year=2026), config) + QUERY_BYTES


@dataclass(frozen=True, slots=True, kw_only=True)
class StageCalls:
    """`calls` calls of one stage on `model`, each with at most `input_tokens` of input and
    `output_tokens` of output."""

    stage: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int = 0

    @property
    def micros(self) -> int:
        """The most the calls can cost on `model`'s price row."""
        return cost_micros(
            price_of(self.model),
            input_tokens=self.calls * self.input_tokens,
            output_tokens=self.calls * self.output_tokens,
            calls=self.calls,
        )


def _query_read(settings: SearchSettings) -> StageCalls:
    return StageCalls(
        stage="query_read",
        model=settings.parser_fallback_model,
        calls=1,
        input_tokens=query_read_input_tokens(),
        output_tokens=STAGE_OUTPUT_TOKENS["query_read"],
    )


def _jev_part(settings: SearchSettings, *, parts: int) -> tuple[StageCalls, ...]:
    return (
        StageCalls(
            stage="bind",
            model=settings.jev_model,
            calls=JEV_REQUESTS_PER_PART * parts,
            input_tokens=JEV_REQUEST_TOKENS,
        ),
    )


def _gemini_part(settings: SearchSettings, *, parts: int) -> tuple[StageCalls, ...]:
    return (
        StageCalls(
            stage="bind",
            model=settings.engine_model,
            calls=parts,
            input_tokens=BIND_INPUT_TOKENS,
            output_tokens=STAGE_OUTPUT_TOKENS["bind"],
        ),
        StageCalls(
            stage="move",
            model=settings.move_decision_model,
            calls=parts,
            input_tokens=MOVE_INPUT_TOKENS,
        ),
        StageCalls(
            stage="stated_words",
            model=settings.engine_model,
            calls=parts,
            input_tokens=STATED_WORDS_INPUT_TOKENS,
            output_tokens=STAGE_OUTPUT_TOKENS["stated_words"],
        ),
    )


def _micros(stages: tuple[StageCalls, ...]) -> int:
    return sum(stage.micros for stage in stages)


def _answer_check(
    settings: SearchSettings, *, bound: tuple[StageCalls, ...]
) -> tuple[StageCalls, ...]:
    """The check of an answer whose parts take the stages `bound`, which only Jev's route runs."""
    if all(stage.model != settings.jev_model for stage in bound):
        return ()
    return (
        StageCalls(
            stage="answer_check",
            model=settings.jev_model,
            calls=1,
            input_tokens=JEV_REQUEST_TOKENS,
        ),
    )


def part_stages(settings: SearchSettings, *, parts: int = 1) -> tuple[StageCalls, ...]:
    """The primary route's calls for `parts` parts under `settings` (module docstring)."""
    jev, gemini = _jev_part(settings, parts=parts), _gemini_part(settings, parts=parts)
    if settings.binder != "jev" or settings.jev_traffic_pct <= 0:
        return gemini
    if settings.jev_traffic_pct >= 100:
        return jev
    return max(jev, gemini, key=_micros)


def answer_stages(settings: SearchSettings, *, parts: int) -> tuple[StageCalls, ...]:
    """The stage calls admission reserves for an answer of `parts` parts under `settings`, one
    part at the least: the query read when no parser service is configured, the primary
    route for every part, and the check of the answer."""
    read = () if settings.parser_service_url else (_query_read(settings),)
    bound = part_stages(settings, parts=max(1, parts))
    return (*read, *bound, *_answer_check(settings, bound=bound))


def answer_reserve_micros(settings: SearchSettings, *, parts: int) -> int:
    """The most the stages admission reserves for one answer of `parts` parts can cost."""
    return _micros(answer_stages(settings, parts=parts))


__all__ = [
    "BIND_INPUT_TOKENS",
    "JEV_REQUESTS_PER_PART",
    "MOVE_INPUT_TOKENS",
    "QUERY_BYTES",
    "STATED_WORDS_INPUT_TOKENS",
    "StageCalls",
    "answer_reserve_micros",
    "answer_stages",
    "part_stages",
    "query_read_input_tokens",
]
