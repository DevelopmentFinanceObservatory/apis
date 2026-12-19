"""Read a raw query with Gemini when the parser service cannot: `read_with_gemini`.

The fallback reads the query as the parser does. Its system prompt is the contract's
`PROMPT`, the prompt the parser's teacher labelled the training data with, and its
structured output is the contract's `Target`, so `parser_contract.to_parsed` maps its reading
onto the parsed door as it maps the parser's. The model is `Settings.parser_fallback_model`.
The call is the `query_read` stage (`clients.llm.for_stage`), which sets its output-token cap.
It goes through `generate_structured_async`, so the LLM memo coalesces repeats and the
enclosing `recording_llm_usage` record counts its tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from dfo_apis.search.runtime.clients.llm import for_stage, generate_structured_async, with_model
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.clients.parser_contract import (
    PROMPT,
    PROMPT_DIGEST,
    Target,
    fallback_message,
)
from dfo_apis.search.runtime.config import settings


@dataclass(frozen=True, slots=True)
class FallbackRead:
    """Gemini's reading of one query (`target`), the reader that made it (`reader`, see
    `fallback_reader`) and the call's token usage (`usage`), None when Gemini sent none."""

    target: Target
    reader: str
    usage: dict | None


def fallback_reader(model: str) -> str:
    """The reader id of the fallback on `model`: the model and `PROMPT_DIGEST`, so a new
    prompt or model names a new reader and keys separate cache entries."""
    return f"{model}@{PROMPT_DIGEST}"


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
        system=PROMPT,
        schema=Target,
    )
    return FallbackRead(target=sampled.answer, reader=fallback_reader(model), usage=sampled.usage)
