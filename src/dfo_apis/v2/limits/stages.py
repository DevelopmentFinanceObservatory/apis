"""The model calls a route 4 answer runs, by stage, and what each costs at most.

Admission reserves the primary route for the parts the body asks, the costlier one where a query may
take either. Every other call on the answer path reserves its shortfall before it is sent, and
frequent top-ups show an outage of the parser or of Jev.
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
BIND_INPUT_TOKENS = 65_536
"""The largest bind prompt seen is 51,702 bytes."""
STATED_WORDS_INPUT_TOKENS = 4_096
"""The largest stated-words input seen is 3,420 bytes."""
MOVE_INPUT_TOKENS = 16_384
"""In JSON body bytes. A larger body reserves its shortfall."""
JEV_REQUESTS_PER_PART = 3
"""A part's Jev requests: its bind, its words stated and its move."""


@functools.cache
def query_read_input_tokens() -> int:
    config = GenerateContentConfig(system_instruction=SYSTEM_PROMPT, response_schema=Target)
    return _input_bound(fallback_message("", year=2026), config) + QUERY_BYTES


@dataclass(frozen=True, slots=True, kw_only=True)
class StageCalls:
    stage: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int = 0

    @property
    def micros(self) -> int:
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
    """Only Jev's route runs it."""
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
    jev, gemini = _jev_part(settings, parts=parts), _gemini_part(settings, parts=parts)
    if settings.binder != "jev" or settings.jev_traffic_pct <= 0:
        return gemini
    if settings.jev_traffic_pct >= 100:
        return jev
    return max(jev, gemini, key=_micros)


def answer_stages(settings: SearchSettings, *, parts: int) -> tuple[StageCalls, ...]:
    """At least one part is reserved."""
    read = () if settings.parser_service_url else (_query_read(settings),)
    bound = part_stages(settings, parts=max(1, parts))
    return (*read, *bound, *_answer_check(settings, bound=bound))


def answer_reserve_micros(settings: SearchSettings, *, parts: int) -> int:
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
