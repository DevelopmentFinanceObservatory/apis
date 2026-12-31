"""Pins what the parsed door hands the fan-out for a unit the grammar cannot state and for a
future year, each as the raw-text door hands it for the same query. The bodies are the
parser service's posts for corpus cases."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Literal

import pytest

from dfo_apis.search.models.request import (
    Operation,
    ParsedInput,
    ParsedPart,
    ParsedUnit,
    RawTextInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.reading.words.posted_unit import unit_text
from search.engine import fanout
from search.engine.core import resolve_async
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.interpreted import InterpretedRequest
from search.engine.entry.operations import with_forecast
from search.engine.entry.parsed import interpret_parts
from search.engine.region.result import RegionResult
from tests.apis.search.support._assemble_fixtures import make_spec
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._reading import reader_of
from tests.apis.search.test_raw_text_parser_service import _ok, _ReadingLLM, _serve
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# The query a reader read the parts of `interpret_parts` from (`ReaderContext.query`).
_READER_QUERY = "aid in the years posted"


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

_FORECASTS = {
    "dq-weo-018": (_PPP["dq-weo-018"], 2029),
    "dq-weo-019": (
        _body(
            "gross capital formation Zambia in 2035",
            {
                "variable_text": "gross capital formation",
                "entities": [{"text": "Zambia"}],
                "dates": [{"kind": "point", "start": 2035}],
            },
        ),
        2035,
    ),
    "op-aid-ethiopia-2030": (
        _body(
            "aid to Ethiopia in 2030",
            {
                "variable_text": "aid",
                "entities": [{"text": "Ethiopia", "role_text": "destination"}],
                "dates": [{"kind": "point", "start": 2030}],
            },
        ),
        2030,
    ),
    "op-forecast-kenya-population-2050": (
        _body(
            "Forecast Kenya's population in 2050",
            {
                "variable_text": "population",
                "entities": [{"text": "Kenya"}],
                "dates": [{"kind": "point", "start": 2050}],
                "qualifiers": ["forecast"],
            },
        ),
        2050,
    ),
}


def _target_of(body: dict) -> dict:
    """The parser contract's reading of `body`'s one part, which `to_parsed` maps back to it."""
    (part,) = body["parts"]
    read = {"measure": part["variable_text"]}
    read |= {key: part[key] for key in ("unit", "quantity", "qualifiers") if key in part}
    entities = [{"text": e["text"], "role": e.get("role_text")} for e in part.get("entities", [])]
    dates = [
        {"kind": "point", "start": str(d["start"]), "end": str(d["start"])}
        for d in part.get("dates", [])
    ]
    return {"kind": "resolution", "parts": [read], "entities": entities, "dates": dates}


class _Captured(Exception):
    """Stops a request once the parsed door has handed the fan-out its inputs."""


def _fan_out_inputs(
    monkeypatch: pytest.MonkeyPatch,
    body: dict,
    *,
    reader: Literal["parser", "fallback"] | None = None,
) -> InterpretedRequest:
    """The request the parsed door hands the fan-out for `body`: posted by a client, or
    read from a raw_text query on the parser contract by `reader`, the parser service or
    the Gemini fallback. The fan-out does not run."""
    seen: list[InterpretedRequest] = []

    def spy(request, **kwargs):
        seen.append(request)
        raise _Captured

    monkeypatch.setattr(parsed_entry, "run_parts", spy)
    llm = FakeLLM()
    if reader == "parser":
        _serve(monkeypatch, _ok(_target_of(body)))
    elif reader == "fallback":
        _serve(monkeypatch, url="")
        llm = _ReadingLLM(_target_of(body))
    if reader is None:
        request = ResolveRequest(input=ParsedInput.model_validate(body))
    else:
        request = ResolveRequest(input=RawTextInput(query=body["raw_query"]))
    with contextlib.suppress(_Captured):
        asyncio.run(
            resolve_async(
                request, identity_version="spec1", graph=FakeGraph(), llm=llm, sdmx=FakeSdmxClient()
            )
        )
    (inputs,) = seen
    return inputs


@pytest.mark.parametrize("body", _PPP.values(), ids=_PPP.keys())
def test_ppp_reaches_the_measure_words(monkeypatch, body) -> None:
    """A PPP unit joins the measure, where the raw-text door's variable keeps it ("GDP per
    capita PPP"), with no unit request and no dropped-qualifier warning; the restatement
    keeps the posted measure and unit."""
    inputs = _fan_out_inputs(monkeypatch, body)
    assert [part.variable_text for part in inputs.parts] == ["GDP per capita PPP"]
    assert [part.unit_text for part in inputs.parts] == [None]

    (part,) = ParsedInput.model_validate(body).parts
    (reading,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"]).parts
    assert not any(w.code == "query_qualifier_dropped" for w in reading.warnings)
    restated = reading.restatement
    assert restated is not None
    assert (restated.variable_text, restated.unit) == ("GDP per capita", part.unit)


@pytest.mark.parametrize(
    ("unit", "read", "measure", "dropped"),
    [
        (ParsedUnit(currency="EUR", base_year=2015), "EUR constant 2015 prices", "GDP", []),
        (ParsedUnit(currency="PPP", prices="current"), "current prices", "GDP PPP", []),
        (ParsedUnit(currency="XQZ", base_year=2015), "constant 2015 prices", "GDP", ["XQZ"]),
        (ParsedUnit(currency="local"), "local currency", "GDP", []),
    ],
    ids=["bound", "ppp-beside-prices", "unregistered", "local"],
)
def test_a_unit_member_the_grammar_cannot_state_joins_the_measure_or_warns(
    unit, read, measure, dropped
) -> None:
    """PPP joins the measure's words; a currency the registry lacks is no measure word, so
    the part drops it and warns that it was not applied."""
    assert unit_text(unit).text == read
    part = ParsedPart(variable_text="GDP", unit=unit)
    (reading,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"]).parts
    assert reading.variable_text == measure
    assert reading.unit_text == read
    warned = [w.message for w in reading.warnings if w.code == "query_qualifier_dropped"]
    assert warned == [f'The requested qualifier "{member}" was not applied.' for member in dropped]


@pytest.mark.parametrize(
    ("query", "unit_texts", "dropped"),
    [
        (
            "share of Kenya's public debt denominated in US dollars",
            [None],
            [["denominated in US dollars"]],
        ),
        ("share of Kenya's public debt in US dollars", ["USD"], [[]]),
    ],
    ids=["dq-ids-048", "unit-phrase"],
)
def test_a_read_currency_the_query_writes_as_a_qualifier_reaches_the_bind(
    monkeypatch, query, unit_texts, dropped
) -> None:
    """The parser posts "denominated in US dollars" as the unit currency USD. The query
    writes it as a qualifier of the measure, which the raw-text door's bind reads as the
    currency of denomination, so it reaches the bind among the dropped phrases with no
    unit request. A currency the query writes as a unit phrase stays the unit."""
    body = _body(
        query,
        {
            "variable_text": "share of public debt",
            "entities": [{"text": "Kenya", "role_text": "destination"}],
            "unit": {"currency": "USD"},
        },
    )
    inputs = _fan_out_inputs(monkeypatch, body, reader="parser")
    assert [part.unit_text for part in inputs.parts] == unit_texts
    assert [list(part.bind_phrases) for part in inputs.parts] == dropped


@pytest.mark.parametrize("reader", ["parser", "fallback"])
@pytest.mark.parametrize(("body", "target"), _FORECASTS.values(), ids=_FORECASTS.keys())
def test_a_future_year_is_read_before_the_forecast_to_it(monkeypatch, body, target, reader) -> None:
    """Read on the parser contract, by the parser service or its Gemini fallback, a future
    year is the window the part fetches first, and the forecast to it is kept for where no
    source projects it, over the years with data. Posted by a client, the year is the window
    alone."""
    (read,) = _fan_out_inputs(monkeypatch, body, reader=reader).parts
    (posted,) = _fan_out_inputs(monkeypatch, body).parts
    for part in (read, posted):
        assert part.date_request is not None
        window = part.date_request.window
        assert (window.start_year, window.end_year) == (target, target)
        assert not any(op.verb == "forecast" for op in part.operations)
    assert posted.unprojected is None

    fallback = with_forecast(read)
    assert fallback.date_request is None
    forecasts = [op for op in fallback.operations if op.verb == "forecast"]
    assert [(op.target_year, op.over) for op in forecasts] == [(target, None)]


@pytest.mark.parametrize("refused", [None, "no_observations", "variable_not_resolved"])
def test_a_future_year_falls_back_to_the_years_with_data_where_none_projects_it(
    monkeypatch, refused
) -> None:
    """ "gross capital formation Zambia in 2035": the answer from the first attempt stands where a
    source projects 2035. Where none does, the part is read again over every year, and the answer
    and its restatement state the forecast. A refusal that other years would not lift stands."""
    body, target = _FORECASTS["dq-weo-019"]
    windows: list[tuple[int | None, int | None] | None] = []

    async def resolve_variable(variable_text, *, date_request, **kwargs):
        window = date_request and date_request.window
        windows.append(window and (window.start_year, window.end_year))
        found = window is None or refused is None
        return RegionResult(
            variable_text=variable_text,
            status="definite" if found else "no_data",
            specs=(make_spec(sv_dcid="Count_Person", purpose_dcid="p", place_dcid="country/ZMB"),)
            if found
            else (),
            no_data_reason=None if found else refused,
            warnings=(),
            timing_by_step={},
        )

    monkeypatch.setattr(fanout, "resolve_variable", resolve_variable)
    _serve(monkeypatch, _ok(_target_of(body)))
    response = asyncio.run(
        resolve_async(
            ResolveRequest(input=RawTextInput(query=body["raw_query"])),
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert part.restatement is not None
    years = [date.start for date in part.restatement.dates or ()]
    targets = [op.target_year for op in part.operations]
    if refused != "no_observations":
        assert (windows, years, targets) == ([(target, target)], [target], [])
    else:
        assert (windows, years, targets) == ([(target, target), None], [], [target])
    assert part.restatement.operations == part.operations


@pytest.mark.parametrize(
    ("part", "window", "operations", "unprojected"),
    [
        (
            {"dates": [{"kind": "point", "start": 2020}, {"kind": "point", "start": 2030}]},
            (2020, 2030),
            [],
            None,
        ),
        ({"dates": [{"kind": "range", "start": 2020, "end": 2030}]}, (2020, 2030), [], None),
        ({"dates": [{"kind": "point", "start": 2026}]}, (2026, 2026), [], None),
        (
            {
                "dates": [{"kind": "point", "start": 2030}],
                "operations": [{"verb": "forecast", "phrase": "projected", "target_year": 2040}],
            },
            (2030, 2030),
            [Operation(verb="forecast", phrase="projected", target_year=2040)],
            None,
        ),
        (
            {
                "dates": [{"kind": "point", "start": 2040}],
                "operations": [{"verb": "forecast", "phrase": "projected", "target_year": 2040}],
            },
            None,
            [Operation(verb="forecast", phrase="projected", target_year=2040)],
            None,
        ),
        ({"time_text": "2035"}, (2035, 2035), [], 2035),
    ],
    ids=[
        "past-beside-future",
        "range-reaching-back",
        "current-year",
        "posted-forecast",
        "posted-forecast-target",
        "text",
    ],
)
def test_only_a_wholly_future_date_asks_for_a_forecast(
    part, window, operations, unprojected
) -> None:
    """A date reaching back to the current year keeps the window, and a posted forecast is
    taken as given with its dates, less a date naming its own target year, which the
    forecast projects to (`InterpretedPart`'s dates invariant)."""
    posted = ParsedPart.model_validate({"variable_text": "aid", **part})
    (reading,) = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of(_READER_QUERY)
    ).parts
    request = reading.date_request
    got = None if request is None or request.window is None else request.window
    assert (None if got is None else (got.start_year, got.end_year)) == window
    assert list(reading.operations) == operations
    asked = reading.unprojected
    assert (None if asked is None else asked.target_year) == unprojected


@pytest.mark.parametrize(
    ("parser_query", "warned"), [(None, True), (_READER_QUERY, False)], ids=["client", "reader"]
)
def test_only_a_clients_dateless_part_warns_its_window_defaulted(parser_query, warned) -> None:
    """A client's part posting no time warns that its window defaulted. A part a reader
    read from a query asking for no years does not, as the raw-text door does not."""
    (reading,) = interpret_parts(
        [ParsedPart(variable_text="aid")],
        pointer_prefixes=["/input/parts/0"],
        reader=reader_of(parser_query),
    ).parts
    codes = {warning.code for warning in reading.warnings}
    assert ("time_window_defaulted" in codes) is warned


@pytest.mark.parametrize(
    ("parser_query", "measure", "unit"),
    [
        (None, "GDP", "constant prices"),
        ("GDP in constant prices", "GDP", "constant prices"),
        ("real GDP", "real GDP", None),
        ("inflation-adjusted GDP", "inflation-adjusted GDP", None),
    ],
    ids=["client", "reader", "reader-real-in-measure", "reader-adjusted-in-measure"],
)
def test_constant_prices_alone_are_a_readers_price_basis(parser_query, measure, unit) -> None:
    """Constant prices alone are a unit request, which completes to the tables' base year,
    unless a reader's measure says so already ("real"): that names the published constant series."""
    posted = ParsedPart(
        variable_text=measure,
        unit=ParsedUnit(prices="constant"),
    )
    (reading,) = interpret_parts(
        [posted], pointer_prefixes=["/input/parts/0"], reader=reader_of(parser_query)
    ).parts
    assert (reading.variable_text, reading.unit_text) == (measure, unit)
    restatement = reading.restatement
    assert restatement is not None
    assert (restatement.variable_text, restatement.unit is None) == (measure, unit is None)


@pytest.mark.parametrize(
    ("phrase", "posted", "unit", "kept"),
    [
        ("latest year, in euros", None, "EUR", []),
        ("in euros", None, "EUR", []),
        (
            "latest year, in constant 2020 US dollars",
            ParsedUnit(prices="constant", base_year=2020),
            "USD constant 2020 prices",
            [],
        ),
        ("2015, in euros", None, None, ["2015, in euros"]),
        ("tied, in euros", None, None, ["tied, in euros"]),
        ("latest year, in euros", ParsedUnit(currency="JPY"), "JPY", ["latest year, in euros"]),
        ("latest year", None, None, ["latest year"]),
        ("current", None, None, ["current"]),
        ("current prices", None, "current prices", []),
    ],
    ids=[
        "unit-and-time",
        "unit",
        "joins",
        "other-time",
        "other-words",
        "at-odds",
        "no-unit",
        "current-says-when",
        "current-prices",
    ],
)
def test_a_readers_qualifier_that_states_the_unit_is_the_unit(phrase, posted, unit, kept) -> None:
    """A phrase that says more than the unit and the part's own time stays a phrase."""
    part = ParsedPart(
        variable_text="ODA", time_text="latest", unit=posted, qualifiers=[phrase, "untied"]
    )
    (reading,) = interpret_parts(
        [part], pointer_prefixes=["/input/parts/0"], reader=reader_of("ODA, latest year")
    ).parts
    assert reading.unit_text == unit
    assert list(reading.bind_phrases) == [*kept, "untied"]
