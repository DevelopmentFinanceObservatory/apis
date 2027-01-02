"""Read a raw query with Gemini when the parser service cannot.

It uses the parser's training prompt plus `PEOPLE_RULE`, and the same `Target` schema, so both
readings take one path.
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
"""A place people come from is no donor of their aid. Remove once search-ft's exported `PROMPT` has
this rule.
"""
_RULE_BEFORE = "- With no side word, the usual side:"
"""The rule of `PROMPT` that `PEOPLE_RULE` goes before."""


def _with_people_rule(prompt: str) -> str:
    """Raises:
    ValueError: `prompt` does not have `_RULE_BEFORE` exactly once.
    """
    if prompt.count(_RULE_BEFORE) != 1:
        raise ValueError(f"the exported prompt must have {_RULE_BEFORE!r} once")
    return prompt.replace(_RULE_BEFORE, PEOPLE_RULE + _RULE_BEFORE)


SYSTEM_PROMPT = _with_people_rule(PROMPT)
FALLBACK_DIGEST = hashlib.sha256((SYSTEM_PROMPT + MESSAGE_TEMPLATE).encode()).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class FallbackRead:
    target: Target
    reader: str
    usage: dict | None


def fallback_reader(model: str) -> str:
    """A new prompt or model names a new reader and so keys new cache entries."""
    return f"{model}@{FALLBACK_DIGEST}"


async def read_with_gemini(query: str, *, year: int, llm: SupportsLLM) -> FallbackRead:
    """Read `query`, asked in `year`, on `Settings.parser_fallback_model`.

    Raises:
        LLMInfraError: the call failed, or its answer is not a valid `Target`.
    """
    model = settings().parser_fallback_model
    sampled = await generate_structured_async(
        for_stage(with_model(llm, model), "query_read"),
        prompt=fallback_message(query, year=year),
        system=SYSTEM_PROMPT,
        schema=Target,
    )
    return FallbackRead(target=sampled.answer, reader=fallback_reader(model), usage=sampled.usage)
