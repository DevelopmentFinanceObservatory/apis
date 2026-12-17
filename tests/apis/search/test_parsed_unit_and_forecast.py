"""Pins what the parsed door hands the fan-out for a unit the grammar cannot state and for a
future year, each as the raw-text door hands it for the same query. The bodies are the
parser service's posts for corpus cases."""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from dfo_apis.search.models.doors.request import (
    ParsedInput,
    ParsedPart,
    ParsedUnit,
    ResolveRequest,
)
from search.engine.core import resolve_async
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parsed_fields import unit_text
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _body(query: str, part: dict) -> dict:
    return {"kind": "parsed", "raw_query": query, "user_message": query, "parts": [part]}


# The parser's posts for the corpus cases (pinned year 2026).
_PPP = {
    "dq-weo-018": _body(
        "what will GDP per capita PPP in Japan be in 2029",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "Japan"}],
            "dates": [{"kind": "point", "start": 2029}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
    "dq-weo-020": _body(
        "GDP per capita PPP Japan 1975",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "Japan"}],
            "dates": [{"kind": "point", "start": 1975}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
    "dq-weo-027": _body(
        "GDP per captia of Kenya in PPP dolars",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "Kenya"}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
    "dq-weo-034": _body(
        "GDP per capita PPP for African Union members",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "African Union", "members": True}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
    "dq-weo-035": _body(
        "latest GDP per capita PPP for Nigeria, Egypt and South Africa",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "Nigeria"}, {"text": "Egypt"}, {"text": "South Africa"}],
            "dates": [{"kind": "latest"}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
    "dq-weo-036": _body(
        "GDP per capita PPP for countries in Western Africa",
        {
            "variable_text": "GDP per capita",
            "entities": [{"text": "Western Africa", "members": True}],
            "unit": {"currency": "PPP"},
            "quantity": {"form": "per_person"},
        },
    ),
}


class _Captured(Exception):
    """Stops a request once the parsed door has handed the fan-out its inputs."""


def _fan_out_inputs(monkeypatch: pytest.MonkeyPatch, body: dict) -> dict:
    """The keyword inputs the parsed door hands the fan-out for `body`, with the measures
    as `variables`. The fan-out does not run."""
    seen: list[dict] = []

    def spy(variables, *args, **kwargs):
        seen.append({"variables": list(variables), **kwargs})
        raise _Captured

    monkeypatch.setattr(parsed_entry, "_run_variables_streaming", spy)
    request = ResolveRequest(input=ParsedInput.model_validate(body))
    with contextlib.suppress(_Captured):
        asyncio.run(resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient()))
    (inputs,) = seen
    return inputs


@pytest.mark.parametrize("body", _PPP.values(), ids=_PPP.keys())
def test_ppp_reaches_the_measure_words(monkeypatch, body) -> None:
    """A PPP unit joins the measure, where the raw-text door's variable keeps it ("GDP per
    capita PPP"), with no unit request and no dropped-qualifier warning; the restatement
    keeps the posted measure and unit."""
    inputs = _fan_out_inputs(monkeypatch, body)
    assert inputs["variables"] == ["GDP per capita PPP"]
    assert inputs["per_variable_unit_texts"] == [None]

    (part,) = ParsedInput.model_validate(body).parts
    reading = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    assert not any(w.code == "query_qualifier_dropped" for w in reading.warnings[0])
    restated = reading.restatements[0]
    assert restated is not None
    assert (restated.variable_text, restated.unit) == ("GDP per capita", part.unit)


@pytest.mark.parametrize(
    ("unit", "read"),
    [
        (ParsedUnit(currency="EUR", base_year=2015), ("EUR constant 2015 prices", [])),
        (ParsedUnit(currency="PPP", prices="current"), ("current prices", ["PPP"])),
        (ParsedUnit(currency="XQZ", base_year=2015), ("constant 2015 prices", ["XQZ"])),
        (ParsedUnit(currency="local"), ("local currency", [])),
    ],
    ids=["bound", "ppp-beside-prices", "unregistered", "local"],
)
def test_a_unit_member_the_grammar_cannot_state_is_left_for_the_measure(unit, read) -> None:
    assert unit_text(unit) == read
    part = ParsedPart(variable_text="GDP", unit=unit)
    reading = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    assert reading.variable_texts == [" ".join(["GDP", *read[1]])]
    assert reading.unit_texts == [read[0]]
