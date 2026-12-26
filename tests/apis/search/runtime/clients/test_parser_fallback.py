"""`parser_fallback.read_with_gemini` over `FakeLLM`: the prompt and message it sends, the
reading it returns, its reader id and the usage it records. No call leaves the process."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients.llm import LLM, with_model
from dfo_apis.search.runtime.clients.llm_clients import recording_llm_usage
from dfo_apis.search.runtime.clients.parser_contract import (
    PROMPT,
    Target,
    fallback_message,
)
from dfo_apis.search.runtime.clients.parser_fallback import (
    FALLBACK_DIGEST,
    PEOPLE_RULE,
    SYSTEM_PROMPT,
    FallbackRead,
    read_with_gemini,
)
from tests.fixtures import FakeLLM
from tests.fixtures.keys import fixture_key

QUERY = "aid to Chad in 2020"
ANSWER = {
    "kind": "resolution",
    "parts": [{"measure": "aid"}],
    "entities": [{"text": "Chad", "role": "destination"}],
    "dates": [{"kind": "point", "start": "2020", "end": "2020"}],
}


@pytest.fixture(autouse=True)
def _fallback_model(monkeypatch: pytest.MonkeyPatch) -> None:
    update = {"parser_fallback_model": "gemini-fallback-test"}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))


def test_the_people_rule_follows_the_rule_on_side_words():
    """The prompt is the export with one line more, under the rule it is an exception to."""
    lines = SYSTEM_PROMPT.splitlines()
    at = lines.index(PEOPLE_RULE.rstrip("\n"))
    assert lines[at - 1].startswith("- A side word in the query wins:")
    assert lines[:at] + lines[at + 1 :] == PROMPT.splitlines()


def test_reads_the_query_with_the_fallback_prompt_and_target():
    key = fixture_key(Target, SYSTEM_PROMPT, fallback_message(QUERY, year=2026))
    llm = FakeLLM({key: ANSWER})

    async def read() -> tuple[FallbackRead, list[dict]]:
        with recording_llm_usage() as spent:
            read = await read_with_gemini(QUERY, year=2026, llm=llm)
        return read, spent.calls

    read, calls = asyncio.run(read())
    assert read.target == Target.model_validate(ANSWER)
    assert read.reader == f"gemini-fallback-test@{FALLBACK_DIGEST}"
    assert calls == [read.usage] == [{"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}]


def test_with_model_moves_an_llm_onto_the_fallback_model():
    engine = LLM(model="gemini-engine-test", api_key="test-key")
    fallback = with_model(engine, "gemini-fallback-test")
    assert isinstance(fallback, LLM)
    assert fallback.sampling_identity() == {
        **engine.sampling_identity(),
        "model": "gemini-fallback-test",
    }
    assert with_model(fallback, "gemini-fallback-test") is fallback
    fake = FakeLLM({})
    assert with_model(fake, "gemini-fallback-test") is fake
