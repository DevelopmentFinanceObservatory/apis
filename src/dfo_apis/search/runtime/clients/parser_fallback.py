"""Read a raw query with Gemini when the parser service cannot: `read_with_gemini`.

The fallback reads the query as the parser does. Its system prompt (`SYSTEM_PROMPT`) is the
contract's `PROMPT`, the prompt the parser's teacher labelled the training data with, and one
rule of its own (`PEOPLE_RULE`). Its structured output is the contract's `Target`, so
`parser_contract.to_parsed` maps its reading onto the parsed door as it maps the parser's. The
model is `Settings.parser_fallback_model`.
The call is the `query_read` stage (`clients.llm.for_stage`), which sets its output-token cap.
It goes through `generate_structured_async`, so the LLM memo coalesces repeats and the
enclosing `recording_llm_usage` record counts its tokens.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from dfo_apis.search.runtime.clients.llm import for_stage, generate_structured_async, with_model
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.clients.parser_contract import (
    MESSAGE_TEMPLATE,
    PROMPT,
    Target,
    fallback_message,
)
from dfo_apis.search.runtime.config import settings

PEOPLE_RULE = (
    "- A side word sets a side only where it joins the place to the money. In a money flow, "
    '"from" after a group of people ("refugees from Syria", "migrants from Mali") says where '
    'the people come from. The words stay in the measure ("aid for refugees from Syria"), '
    'and the place is no entity. "aid for refugees from Germany", with no other giver or '
    "receiver, keeps Germany as origin.\n"
)
"""The rule for a place that people come from, "refugees from Syria", which is no donor of the
aid they get. It goes once search-ft's export of `PROMPT` has it."""
_RULE_BEFORE = "- With no side word, the usual side:"
"""The rule of `PROMPT` that `PEOPLE_RULE` stands before: the next of "P2 Roles" after the one
on side words."""


def _with_people_rule(prompt: str) -> str:
    """`prompt` with `PEOPLE_RULE` in its place.

    Raises:
        ValueError: `prompt` does not have `_RULE_BEFORE` exactly once.
    """
    if prompt.count(_RULE_BEFORE) != 1:
        raise ValueError(f"the exported prompt must have {_RULE_BEFORE!r} once")
    return prompt.replace(_RULE_BEFORE, PEOPLE_RULE + _RULE_BEFORE)


SYSTEM_PROMPT = _with_people_rule(PROMPT)
"""The fallback's system prompt."""

FALLBACK_DIGEST = hashlib.sha256((SYSTEM_PROMPT + MESSAGE_TEMPLATE).encode()).hexdigest()[:12]
"""A short hash of `SYSTEM_PROMPT` and `MESSAGE_TEMPLATE`, which names the fallback's reading."""


@dataclass(frozen=True, slots=True)
class FallbackRead:
    """Gemini's reading of one query (`target`), the reader that made it (`reader`, see
    `fallback_reader`) and the call's token usage (`usage`), None when Gemini sent none."""

    target: Target
    reader: str
    usage: dict | None


def fallback_reader(model: str) -> str:
    """The reader id of the fallback on `model`: the model and `FALLBACK_DIGEST`, so a new
    prompt or model names a new reader and keys separate cache entries."""
    return f"{model}@{FALLBACK_DIGEST}"


async def read_with_gemini(query: str, *, year: int, llm: SupportsLLM) -> FallbackRead:
    """Read `query`, asked in `year`, with Gemini on `Settings.parser_fallback_model`.

    Args:
        query: The query as the user wrote it.
        year: The current year, which the message states and relative dates are read
            against.
        llm: The client to call through. An `LLM` on another model is copied onto the
            fallback model (`with_model`).

    Returns:
        The reading and its reader.

    Raises:
        LLMInfraError: The call failed, or its answer is not a valid `Target`.
    """
    model = settings().parser_fallback_model
    sampled = await generate_structured_async(
        for_stage(with_model(llm, model), "query_read"),
        prompt=fallback_message(query, year=year),
        system=SYSTEM_PROMPT,
        schema=Target,
    )
    return FallbackRead(target=sampled.answer, reader=fallback_reader(model), usage=sampled.usage)
