"""Pins composed sentence fields and text across entry paths and HTTP transports.

Issue #598 covers unresolved or disagreeing parts. Issue #593 covers two definite parts with
matching qualifiers, exercised through dataset resubmit because no raw-text fixture reaches that case.
"""

from __future__ import annotations

import json

import pytest

from dfo_apis.search.models.parts.envelope import QueryEcho
from dfo_apis.search.models.request import ResubmitIdentityEntry
from dfo_apis.search.models.terms.grammar import Slot
from search.engine.assemble import build_no_data_part
from search.engine.core import _quick_no_data
from search.engine.envelope import make_diagnostics, make_response, now_ms
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    make_identity,
    subject_entity,
)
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

# The reading of each raw-text query the tests post; bind answers from the recorded bank.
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
    """Answer the fallback read of each query in `_READINGS` with its reading."""
    script_readings(monkeypatch, _READINGS)


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Return SSE event names and decoded data, skipping ping comments."""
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


# One test per ResolveResponse construction site funnelling through
# make_response: raw_text N=1, raw_text N>=2, resubmit, and the three
# single-part no-data shortcuts.


def _gdp_resubmit_request() -> dict:
    """Build a definite GDP resubmit request."""
    entities = [subject_entity("country/IND")]
    return {
        "input": {
            "kind": "dataset_resubmit",
            "entries": [
                {
                    "entry_kind": "identity",
                    "variable_text": "a resubmitted identity",
                    "identity": make_identity(
                        GDP_SHAPE,
                        [
                            Slot.model_validate(
                                {
                                    "key": {
                                        "axis": "how",
                                        "property": {
                                            "ref": "activitySource",
                                            "label": "activity source",
                                        },
                                        "label": "activity source",
                                    },
                                    "binding": {"kind": "unbound"},
                                }
                            )
                        ],
                        entities=entities,
                    ).model_dump(mode="json"),
                }
            ],
        },
        "response_options": {},
    }


def test_quick_no_data_shortcut_envelope_sentence():
    """The unreachable `_quick_no_data` fallback carries the envelope sentence."""
    response = _quick_no_data(
        reason="variable_not_resolved", query="", engine_build="test", start_ms=now_ms()
    )
    assert response.rendered_sentence
    assert response.sentence_plan


def test_single_part_no_data_still_names_variable_in_full_standalone_sentence():
    """A single no-data part mirrors its own sentence, retaining the full variable name."""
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
    """Reuses test_parts_shape.py's own "population and left-handedness and
    birth rate in Ethiopia" fixture (test_three_variable_query_middle_fails):
    population (index 0) resolves definite, left-handedness (index 1) is
    genuinely unresolved (variable_not_resolved, one of
    composed_variable_outcome's five reasons), and birth rate (index 2) lands on
    candidates. The composed sentence names an unresolved variable exactly
    once: its own slot token carries the bare variable_text, framed by the
    reason's own (prefix, suffix) pair, which states the outcome without
    repeating the term. The variable appears once.
    The sibling CandidatesPart names its variable once too, as the slot before its
    count of readings."""
    fake_llm = llm_with_reading(MIDDLE_FAILS_VARIABLES, ["Ethiopia"])
    result = offline_resolve(
        make_request(MIDDLE_FAILS_QUERY),
        llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES, delegate=fake_llm),
    )
    assert result.rendered_sentence is not None
    assert result.rendered_sentence.lower().count("left-handedness") == 1
    assert "Birth rate has 2 readings." in result.rendered_sentence


# Goldens: "population and birth rate in Ethiopia", the disagree/unresolved case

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


# Golden: "population and fertility rate in Brazil" -- both parts definite,
# "where" happens to agree while "when"/"source" do not

_FERTILITY_BRAZIL_REQUEST = {
    "input": {"kind": "raw_text", "query": "population and fertility rate in Brazil"},
    "response_options": {},
}

_FERTILITY_BRAZIL_RENDERED_SENTENCE = (
    "Brazil's total population, 1960 to 2024. Brazil's female fertility rate, "
    "1960 to 2023. World Development Indicators."
)


# Golden: two definite parts whose qualifier axes fully agree -- the
# hoisting branch of the binary rule, reached through dataset_resubmit since
# no raw_text fixture in this bank produces two AGREEING definite parts (see
# this module's own docstring on why).


def _india_gdp_identity_entry() -> ResubmitIdentityEntry:
    """Build a definite India GDP identity with an unbound `activitySource` slot."""
    entities = [subject_entity("country/IND")]
    identity = make_identity(
        GDP_SHAPE,
        [
            Slot.model_validate(
                {
                    "key": {
                        "axis": "how",
                        "property": {"ref": "activitySource", "label": "activity source"},
                        "label": "activity source",
                    },
                    "binding": {"kind": "unbound"},
                }
            )
        ],
        entities=entities,
    )
    return ResubmitIdentityEntry(
        variable_text="GDP",
        identity=identity,
    )
