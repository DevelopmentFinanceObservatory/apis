"""Composed sentence fields across entry paths and transports, for parts unresolved or disagreeing."""

from __future__ import annotations

import json

import pytest

from dfo_apis.search.models.parts.envelope import QueryEcho
from search.engine.assemble import build_no_data_part
from search.engine.core import _quick_no_data
from search.engine.envelope import make_diagnostics, make_response, now_ms
from tests.apis.search.support._binders import BIRTH_RATE_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._harness import (
    make_request,
    offline_resolve,
)
from tests.apis.search.support._reading import script_readings, target
from tests.apis.search.test_parts_shape import (
    MIDDLE_FAILS_QUERY,
    MIDDLE_FAILS_VARIABLES,
    llm_with_reading,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_scripted_readings",
)

_READINGS = {
    "total population India": target(measures=["total population"], entities=["India"]),
    "population and GDP in Brazil": target(measures=["population", "GDP"], entities=["Brazil"]),
    "population and birth rate in Ethiopia": target(
        measures=["population", "birth rate"], entities=["Ethiopia"]
    ),
    "population and fertility rate in Brazil": target(
        measures=["population", "fertility rate"], entities=["Brazil"]
    ),
}


@pytest.fixture
def _scripted_readings(monkeypatch):
    """Answers the fallback read."""
    script_readings(monkeypatch, _READINGS)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


# One test per construction site that funnels through `make_response`.


def test_quick_no_data_shortcut_envelope_sentence():
    response = _quick_no_data(
        reason="variable_not_resolved", query="", engine_build="test", start_ms=now_ms()
    )
    assert response.rendered_sentence
    assert response.sentence_plan


def test_single_part_no_data_still_names_variable_in_full_standalone_sentence():
    part = build_no_data_part(
        "variable_not_resolved",
        variable_text="unemployment rate",
        warnings=[],
    )
    assert part.rendered_sentence == (
        'Could not match "unemployment rate" to a supported indicator. Try a different wording '
        "or a related indicator."
    )
    response = make_response(
        QueryEcho(
            entry_path="raw_text",
            raw_query="unemployment rate",
            normalized_query=None,
            extract_skipped=False,
        ),
        make_diagnostics("test", [], {}, 0),
        [part],
    )
    assert response.rendered_sentence == part.rendered_sentence
    assert response.rendered_sentence.lower().count("unemployment rate") == 1


def test_raw_text_three_variable_composed_sentence_names_middle_variable_once():
    fake_llm = llm_with_reading(MIDDLE_FAILS_VARIABLES, ["Ethiopia"])
    result = offline_resolve(
        make_request(MIDDLE_FAILS_QUERY),
        llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES, delegate=fake_llm),
    )
    assert result.rendered_sentence is not None
    assert result.rendered_sentence.lower().count("left-handedness") == 1
    assert "Birth rate has 2 readings." in result.rendered_sentence


_ETHIOPIA_REQUEST = {
    "input": {"kind": "raw_text", "query": "population and birth rate in Ethiopia"},
    "response_options": {},
}

_ETHIOPIA_RENDERED_SENTENCE = (
    "Answered 1 of 2 parts. "
    "Ethiopia's total population, 1960 to 2024. World Development Indicators. "
    "Birth rate has 2 readings. Ethiopia's crude birth rate per 1,000 people. 1960 to 2023. "
    "Ethiopia's female fertility rate. World Development Indicators \u00b7 1960 to 2023."
)


# Both definite; "where" agrees, "when" and "source" do not.

_FERTILITY_BRAZIL_REQUEST = {
    "input": {"kind": "raw_text", "query": "population and fertility rate in Brazil"},
    "response_options": {},
}

_FERTILITY_BRAZIL_RENDERED_SENTENCE = (
    "Brazil's total population, 1960 to 2024. Brazil's female fertility rate, "
    "1960 to 2023. World Development Indicators."
)
