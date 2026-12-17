"""Pins the raw_text door's read through the parser service (`entry.parser_read`): a
configured service's request answers through the parsed door, and the Gemini extraction
reads the query when the service is unset, fails, times out, answers 422 or posts a request
the parsed door refuses."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from dfo_apis.search.models.doors.request import ParsedInput, RawTextInput, ResolveRequest
from dfo_apis.search.models.doors.response import ResolveResponse
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError, IdTokenMinter
from search.engine.core import resolve_async
from search.engine.entry import parsed as parsed_entry
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_QUERY = "fertility rate in Kenya"


def _parsed(**top: object) -> dict:
    return {
        "kind": "parsed",
        "raw_query": _QUERY,
        "user_message": _QUERY,
        "parts": [{"variable_text": "fertility rate", "entities": [{"text": "Kenya"}]}],
        **top,
    }


def _ok(parsed: dict) -> httpx.Response:
    body = {"parsed": parsed, "target": {}, "route": "fast", "ms": {"total": 40, "generate": 30}}
    return httpx.Response(200, json=body)


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    *replies: httpx.Response | None,
    url: str = "http://parser.test",
):
    """Configure the service at `url` to answer `replies` in turn, None hanging past the
    ceiling, and return the list of requests it received. No ID token can be minted, so an
    https `url` fails as auth."""
    update = {"parser_service_url": url, "parser_service_timeout_s": 0.3}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))
    queue = list(replies)
    sent: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        reply = queue.pop(0)
        if reply is None:
            await asyncio.sleep(5)
            raise AssertionError("the ceiling cuts a hanging call")
        return reply

    monkeypatch.setattr(
        parser_service,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    minter = IdTokenMinter(fetch_token=_no_token)
    monkeypatch.setattr(parser_service, "id_token_minter", lambda: minter)
    return sent


def _no_token(audience: str) -> str:
    raise CloudRunAuthError(f"no service account for {audience}")


def _resolve(*, studio_routing: bool = False):
    request = ResolveRequest(input=RawTextInput(query=_QUERY, studio_routing=studio_routing))
    return asyncio.run(
        resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient())
    )


def test_the_service_reading_answers_through_the_parsed_door(monkeypatch, caplog) -> None:
    """The parsed door answers the service's request as the raw_text door would echo it,
    booking the read as the extract step and naming the parser as its reader."""
    sent = _serve(monkeypatch, _ok(_parsed()))
    with caplog.at_level(logging.INFO, logger="search.engine.entry.parser_read"):
        response = _resolve()
    assert len(sent) == 1
    assert response.query_echo.entry_path == "raw_text"
    assert response.query_echo.raw_query == _QUERY
    assert response.query_echo.extract_skipped is False
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None
    assert {"extract", "parser_read"} <= set(timing.by_step)
    part = response.parts[0]
    assert part.status == "definite"
    assert [e.ref for e in part.spec.resolved.entities] == ["country/KEN"]
    assert any("read by parser" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("url", "replies", "calls", "reason"),
    [
        ("", [], 0, None),
        (
            "http://parser.test",
            [httpx.Response(422, json={"error": "unparsable"})],
            1,
            "unparsable",
        ),
        ("http://parser.test", [httpx.Response(503), httpx.Response(503)], 2, "server"),
        ("http://parser.test", [None], 1, "timeout"),
        ("http://parser.test", [_ok(_parsed(parts=[]))], 1, "refused by the parsed door"),
        ("https://parser-abc.run.app", [], 0, "auth"),
        (
            "http://parser.test",
            [
                _ok(
                    _parsed(
                        parts=[
                            {
                                "variable_text": "ODA",
                                "entities": [
                                    {"text": "EU", "role_text": "donor"},
                                    {"text": "EU", "role_text": "donor", "members": True},
                                ],
                            }
                        ]
                    )
                )
            ],
            1,
            "parser refused",
        ),
    ],
    ids=[
        "unset",
        "422",
        "5xx-after-retry",
        "timeout",
        "request-the-door-refuses",
        "auth",
        "members-both-ways",
    ],
)
def test_the_gemini_extraction_reads_what_the_service_does_not(
    monkeypatch, caplog, url, replies, calls, reason
) -> None:
    sent = _serve(monkeypatch, *replies, url=url)
    with caplog.at_level(logging.INFO, logger="search.engine.entry.parser_read"):
        response = _resolve()
    assert len(sent) == calls
    assert response.query_echo.entry_path == "raw_text"
    assert response.parts[0].status == "definite"
    logged = [r.getMessage() for r in caplog.records]
    gemini = [m for m in logged if "read by gemini" in m]
    assert len(gemini) == (1 if reason else 0)
    assert all(reason in m for m in gemini)
    assert not any("read by parser" in m for m in logged)


@pytest.mark.parametrize(
    ("studio_routing", "route"), [(True, "offer"), (False, None)], ids=["routed", "unrouted"]
)
def test_a_reading_needing_analysis_still_answers_its_data(
    monkeypatch, studio_routing, route
) -> None:
    """A resolution the parser reads as needing analysis resolves its parts, and offers
    Studio only on a request that asks for routing."""
    _serve(monkeypatch, _ok(_parsed(analysis="auto")))
    response = _resolve(studio_routing=studio_routing)
    assert response.parts[0].status == "definite"
    assert (response.route.mode if response.route is not None else None) == route


def test_only_the_parser_path_reads_a_missing_quantity_as_plain(monkeypatch) -> None:
    """The parser path answers a part posting no quantity without the model's quantity read;
    a parsed client's same post still asks the model."""
    seen: list[bool] = []
    original = parsed_entry.with_posted_quantities

    def spy(binder, quantities, *, aliases, plain_when_none=False):
        seen.append(plain_when_none)
        return original(binder, quantities, aliases=aliases, plain_when_none=plain_when_none)

    monkeypatch.setattr(parsed_entry, "with_posted_quantities", spy)
    _serve(monkeypatch, _ok(_parsed()))
    _resolve()
    request = ResolveRequest(input=ParsedInput.model_validate(_parsed()))
    asyncio.run(resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient()))
    assert seen == [True, False]


def test_the_parser_path_runs_the_fan_out_as_raw_text(monkeypatch) -> None:
    """The fan-out of a parser-read query gets the query, its text for a one-part request,
    and door "raw_text", so the binder frames fields as extraction's and qualifiers read
    the query."""
    seen: list[dict] = []
    original = parsed_entry._run_variables_streaming

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(parsed_entry, "_run_variables_streaming", spy)
    _serve(monkeypatch, _ok(_parsed()))
    _resolve()
    assert [(k["door"], k["query"], k.get("query_text")) for k in seen] == [
        ("raw_text", _QUERY, _QUERY)
    ]


def _reply(query: str, variable: str, entity: dict, qualifier: str) -> dict:
    return {
        "kind": "parsed",
        "raw_query": query,
        "user_message": query,
        "parts": [
            {
                "variable_text": variable,
                "entities": [entity],
                "qualifiers": [qualifier],
            }
        ],
    }


def _resolve_query(monkeypatch, query: str, reply: dict) -> tuple[ResolveResponse, list[dict]]:
    """Resolve `query` with the service answering `reply`, and the fan-out's keywords."""
    seen: list[dict] = []
    original = parsed_entry._run_variables_streaming

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(parsed_entry, "_run_variables_streaming", spy)
    _serve(monkeypatch, _ok(reply))
    request = ResolveRequest(input=RawTextInput(query=query))
    response = asyncio.run(
        resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient())
    )
    return response, seen


def test_the_parser_path_blanks_what_the_query_leaves_out(monkeypatch) -> None:
    """The service's reply to "education aid to Kenya excluding multilateral donors" leaves
    the stretch out as the raw-text door does: the fan-out reads the query with it blanked,
    its stated scope reads no bilateral provider from it, the part is judged on it, and the
    bind never reads it as a term."""
    query = "education aid to Kenya excluding multilateral donors"
    _, seen = _resolve_query(
        monkeypatch,
        query,
        _reply(
            query,
            "education aid",
            {"text": "Kenya", "role_text": "destination"},
            "excluding multilateral donors",
        ),
    )
    (kwargs,) = seen
    assert (kwargs["query"], kwargs["query_text"]) == ("education aid to Kenya ;",) * 2
    assert kwargs["per_variable_dropped_qualifier_phrases"] == [[]]
    (exclusions,) = kwargs["per_variable_exclusions"]
    assert [s.phrase for s in exclusions.stretches] == ["excluding multilateral donors"]
    (intake,) = kwargs["per_variable_scope_intakes"]
    assert intake.entries == ()


def test_an_answer_that_keeps_what_the_query_leaves_out_discloses_it(monkeypatch) -> None:
    """A definite answer that does not leave the stretch out warns once and departs
    `measure_not_applied` quoting it, as on the raw-text door."""
    query = "fertility rate in Kenya excluding urban areas"
    response, _ = _resolve_query(
        monkeypatch,
        query,
        _reply(query, "fertility rate", {"text": "Kenya"}, "excluding urban areas"),
    )
    (part,) = response.parts
    assert part.status == "definite"
    warned = [w.message for w in part.warnings or () if w.code == "query_qualifier_dropped"]
    assert warned == ['The requested qualifier "excluding urban areas" was not applied.']
    departures = [d.asked for d in part.departures or () if d.code == "measure_not_applied"]
    assert departures == ["excluding urban areas"]


@pytest.mark.parametrize(
    ("query", "separate"),
    [
        ("health ODA versus education ODA to Kenya", [True, True]),
        ("health ODA and education ODA to Kenya", [False, False]),
    ],
    ids=["compared", "joined"],
)
def test_the_parser_path_keeps_compared_measures_apart(monkeypatch, query, separate) -> None:
    """Measures the query compares reach the fan-out as separate parts, as the raw-text
    door reads them (`source_spans.read_sources`); joined ones may fold into one answer."""
    reply = {
        "kind": "parsed",
        "raw_query": query,
        "user_message": query,
        "parts": [
            {"variable_text": text, "entities": [{"text": "Kenya", "role_text": "destination"}]}
            for text in ("health ODA", "education ODA")
        ],
    }
    _, seen = _resolve_query(monkeypatch, query, reply)
    assert [kwargs["per_variable_separate"] for kwargs in seen] == [separate]


def test_a_code_pinned_parser_part_hands_the_bind_its_unclaimed_words(monkeypatch) -> None:
    """A one-part parser read hands the fan-out the query's stretches no field claims, as
    the raw-text door does, so a code-pinned part with such words keeps the bind read
    (`phase_rank_bind._pins_on_code`)."""
    query = "DT.TDS.DEGG.CD for Kenya excluding arrears"
    reply = {
        "kind": "parsed",
        "raw_query": query,
        "user_message": query,
        "parts": [
            {
                "variable_text": "DT.TDS.DEGG.CD",
                "source_code": "DT.TDS.DEGG.CD",
                "entities": [{"text": "Kenya"}],
            }
        ],
    }
    _, seen = _resolve_query(monkeypatch, query, reply)
    assert [kwargs.get("unclaimed") for kwargs in seen] == [("excluding arrears",)]


def test_only_the_parser_path_reads_its_parts_against_the_query(monkeypatch) -> None:
    """The parser path reads its parts against the query it read them from
    (`parser_parts.read_parser_parts`, `role_text.states_direction`); a parsed client's same
    post is read as posted."""
    read: list[str] = []
    interpreted: list[str | None] = []
    original_read, original_interpret = parsed_entry.read_parser_parts, parsed_entry.interpret_parts

    async def read_spy(parts, *, query, resolver, deadline):
        read.append(query)
        return await original_read(parts, query=query, resolver=resolver, deadline=deadline)

    def interpret_spy(posted, *, parser_query=None, **kwargs):
        interpreted.append(parser_query)
        return original_interpret(posted, parser_query=parser_query, **kwargs)

    monkeypatch.setattr(parsed_entry, "read_parser_parts", read_spy)
    monkeypatch.setattr(parsed_entry, "interpret_parts", interpret_spy)
    _serve(monkeypatch, _ok(_parsed()))
    _resolve()
    request = ResolveRequest(input=ParsedInput.model_validate(_parsed()))
    asyncio.run(resolve_async(request, graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient()))
    assert read == [_QUERY]
    assert interpreted == [_QUERY, None]


@pytest.mark.parametrize(
    ("parts", "code"),
    [
        (
            [{"variable_text": f"measure {i}", "entities": [{"text": "Kenya"}]} for i in range(7)],
            "variables_clamped",
        ),
        (
            [
                {
                    "variable_text": "measure 0",
                    "entities": [{"text": "Kenya"}],
                    "qualifiers": [f"qualifier {i}" for i in range(9)],
                }
            ],
            "query_qualifier_dropped",
        ),
        *(
            (
                [
                    {
                        "variable_text": "measure 0",
                        "entities": [{"text": "Kenya"}],
                        field: entries,
                    }
                ],
                "query_qualifier_dropped",
            )
            for field, entries in (
                ("breakdowns", [f"by axis {i}" for i in range(9)]),
                ("sources", [{"text": f"source {i}", "polarity": "include"} for i in range(9)]),
                ("operations", [{"verb": "report", "phrase": f"report {i}"} for i in range(9)]),
            )
        ),
        (
            [
                {
                    "variable_text": "measure 0",
                    "entities": [{"text": f"place {i}"} for i in range(17)],
                }
            ],
            "query_qualifier_dropped",
        ),
    ],
    ids=["parts", "qualifiers", "breakdowns", "sources", "operations", "entities"],
)
def test_a_reading_past_the_caps_degrades_with_a_warning(monkeypatch, caplog, parts, code) -> None:
    """The parsed door answers the first parts and qualifiers a request admits and warns
    for the rest; the reading does not fall back as refused."""
    _serve(monkeypatch, _ok(_parsed(parts=parts)))
    with caplog.at_level(logging.INFO, logger="search.engine.entry.parser_read"):
        response = _resolve()
    assert any("read by parser" in r.getMessage() for r in caplog.records)
    assert code in {warning.code for warning in response.diagnostics.warnings}
