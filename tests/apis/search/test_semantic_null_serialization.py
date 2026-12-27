"""Serialization tests distinguish meaningful nulls from absent optional fields.

Blank observations are dropped. Unconfirmed option coverage stays null on SSE and is omitted
from buffered output when unrequested; assertions inspect the serialized payloads.
"""

from __future__ import annotations

import json

import pytest

from dfo_apis.search.models.spec.options import (
    EntityOptions,
    SlotOption,
)
from dfo_apis.search.models.terms.grammar import (
    SlotKey,
    SlotValue,
)
from search.engine.events import EntityOptionsEvent, SlotOptionsEvent, serialize_sse
from tests.apis.search.support._harness import materialise_double_from_obs
from tests.fixtures import _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# A single missing-value point ("2022" has no "value" key) alongside two real
# ones -- reused from test_observations_e2e_buffered_sse.py's _IND_OBS fixture.
_IND_OBS = {
    "Count_Person|country/IND": [
        {
            "earliestDate": "2020",
            "latestDate": "2022",
            "obsCount": 3,
            "provenanceId": "dc/base/WorldPopulationProspects",
            "observations": [
                {"date": "2020", "value": 100.0},
                {"date": "2021", "value": 101.0},
                {"date": "2022"},
            ],
        }
    ],
}


_IND_REQUEST = {
    "input": {"kind": "raw_text", "query": "total population India"},
    "response_options": {"include_observations": True},
}

# FertilityRate_Person_Female's gender slot names one value (Female): the
# taxonomy this shape's own confirmed member group carries. include_option_
# coverage still probes it, so this is the case that distinguishes "never
# probed" (buffered, omitted) from "probed, unconfirmed" (SSE, honest null).
_FERTILITY_REQUEST = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}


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


def _gender_options(spec_dict: dict) -> list[dict]:
    return next(
        so
        for so in spec_dict["resolved"]["slot_options"]
        if (so["key"].get("property") or {}).get("ref") == "gender"
    )["options"]


# ---------------------------------------------------------------------------
# ObservationPoint.value -- unconditional (buffered and SSE alike)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SlotOption.coverage -- context-gated: null survives on SSE, omitted on
# buffered when never probed
# ---------------------------------------------------------------------------


_FERTILITY_KEN_OBS_KEY = "FertilityRate_Person_Female|country/KEN"
"""The one fixture-backed (stat_var, entity) pair the option-coverage probe has
to answer over for the fertility query below: its gender taxonomy names
FertilityRate_Person_Female, so the probe's sibling-member set is that one
StatVar over the resolved place -- the same graph_obs.json facts
test_option_coverage.py's own materialise-backed probe reads."""


def _fertility_probe_double(*, fail_probe: bool):
    """Build the fertility probe fixture, optionally failing its batched read."""
    return materialise_double_from_obs(
        {_FERTILITY_KEN_OBS_KEY: _load_json("graph_obs.json")[_FERTILITY_KEN_OBS_KEY]},
        fail_option_coverage_probe=fail_probe,
    )


def _gender_slot_options_event(frames: list[tuple[str, dict]]) -> dict:
    return next(
        d
        for ev, d in frames
        if ev == "slot_options" and (d["key"].get("property") or {}).get("ref") == "gender"
    )


def _done_frame(frames: list[tuple[str, dict]]) -> dict:
    return next(d for ev, d in frames if ev == "done")


def _probe_failure_warning(frames: list[tuple[str, dict]]) -> dict:
    """Find the probe-failure warning on the terminal `done` event."""
    return next(
        w for w in _done_frame(frames)["warnings"] if w["code"] == "option_coverage_probe_failed"
    )


def test_entity_options_coverage_null_survives_sse_trailing_event():
    """Entity options reuse `SlotOption`; direct serialization covers an unconfirmed donor value."""
    unconfirmed = SlotOption(value=SlotValue(value_kind="entity"), coverage=None)
    confirmed = SlotOption(value=SlotValue(value_kind="entity"))
    ev = EntityOptionsEvent(
        spec_id="s1",
        entity_ref="country/FRA",
        role="origin",
        options=[unconfirmed, confirmed],
        truncated=False,
    )
    frame = serialize_sse(ev)
    payload = json.loads(frame.split("data: ", 1)[1])
    assert payload["options"][0]["coverage"] is None
    assert "coverage" in payload["options"][0]


def test_entity_options_coverage_omitted_on_buffered_when_never_probed():
    """Direct serialization covers omission because the fixture has no unconfirmed donor option."""
    eo = EntityOptions(
        entity_ref="country/FRA",
        role="origin",
        options=[SlotOption(value=SlotValue(value_kind="entity"))],
        truncated=False,
        source="observed",
    )
    dumped = eo.model_dump(mode="json", exclude_none=True)
    assert dumped["options"]  # sanity: candidates exist
    assert not any("coverage" in o for o in dumped["options"])


def test_slot_options_event_coverage_null_survives_direct_serialization():
    """Direct, minimal check of the model/event boundary (no pipeline
    involved): a SlotOptionsEvent carrying an unconfirmed option must keep
    coverage: null through serialize_sse's exclude_none."""
    opt = SlotOption(value=SlotValue(value_kind="literal", literal="foo"), coverage=None)
    key = SlotKey(axis="what", label="purpose")
    ev = SlotOptionsEvent(spec_id="s1", key=key, options=[opt], truncated=False)
    frame = serialize_sse(ev)
    payload = json.loads(frame.split("data: ", 1)[1])
    assert payload["options"][0]["coverage"] is None


def test_slot_option_coverage_omitted_without_sse_context():
    opt = SlotOption(value=SlotValue(value_kind="literal", literal="foo"), coverage=None)
    assert (
        opt.model_dump_json(exclude_none=True)
        == '{"value":{"value_kind":"literal","literal":"foo"}}'
    )


# ---------------------------------------------------------------------------
# Regression guard: a genuinely absent optional member (no meaning in null)
# stays omitted on both boundaries, independent of the semantic-null handling
# for the two fields above.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SentenceToken.kind=="note" -- a required field, never null-omitted, but
# the trailing window-note token render_sentence_plan appends after the
# plan's own terminal "." token is worth pinning independently on both
# transports.
# ---------------------------------------------------------------------------

_FERTILITY_KENYA_1950_TO_1965_REQUEST = {
    "input": {
        "kind": "parsed",
        "parts": [
            {
                "variable_text": "fertility rate",
                "entities": [{"text": "Kenya"}],
                "time_text": "1950 to 1965",
            }
        ],
    },
    "response_options": {},
}
