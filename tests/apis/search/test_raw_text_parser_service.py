"""Pins the raw_text door's one read path (`entry.parser_read`): the parser service's
reading answers through the parsed door, and the Gemini fallback on the parser's contract
reads every query the service does not answer, through the same door."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

import httpx
import pytest

from dfo_apis.search.models.request import ParsedInput, RawTextInput, ResolveRequest
from dfo_apis.search.models.response import CatalogueAnswer, ResolveResponse
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.llm_clients import parse
from dfo_apis.search.runtime.clients.parser_contract import Target, to_parsed
from dfo_apis.search.runtime.clients.parser_fallback import FALLBACK_DIGEST
from dfo_apis.search.runtime.errors import (
    ENGINE_INFRA_ERROR_EVENT,
    EngineInputError,
    LLMInfraError,
    LLMOutputInvalid,
    QuestionUnread,
    classify_refusal,
)
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.v2.answer.route import problem_of
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError, IdTokenMinter
from search.engine.core import ResolveRecord, resolve_async, resolve_events
from search.engine.entry import parsed as parsed_entry
from search.engine.entry.interpreted import InterpretedRequest
from search.engine.entry.parser_read import read_query
from tests.apis.search.scope.test_source_scope import OECD, WORLD_BANK, catalogue  # noqa: F401  # the fixture
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_QUERY = "fertility rate in Kenya"
_MODEL = "exp8-test"
_FALLBACK_MODEL = "gemini-fallback-test"
_PARSER_READER = f"parser:{_MODEL}"
_FALLBACK_READER = f"fallback:{_FALLBACK_MODEL}@{FALLBACK_DIGEST}"
_LOGGER = "search.engine.entry.parser_read"
_REPLIES = Path(__file__).parents[2] / "fixtures" / "parser_replies"


def _target(**top: object) -> dict:
    return {
        "kind": "resolution",
        "parts": [{"measure": "fertility rate"}],
        "entities": [{"text": "Kenya"}],
        **top,
    }


def _parsed_post() -> ParsedInput:
    """The parsed door's request the reading of `_QUERY` maps to, as a client would post it."""
    return to_parsed(Target.model_validate(_target()), query=_QUERY)


def _ok(target: dict, *, model: str = _MODEL) -> httpx.Response:
    body = {
        "parsed": {},
        "target": target,
        "route": "fast",
        "model": model,
        "ms": {"total": 40, "generate": 30},
    }
    return httpx.Response(200, json=body)


class _ReadingLLM(FakeLLM):
    """The recorded bank, with the contract prompt answered by `target` for every query,
    parsed as a live client parses its reply (`llm_clients.parse`). `reads` lists the
    fallback's user messages."""

    def __init__(self, target: dict | None = None) -> None:
        super().__init__()
        self.target = target if target is not None else _target()
        self.reads: list[str] = []

    async def generate_structured(self, *, prompt: str, system: str, schema):
        if schema is Target:
            self.reads.append(prompt)
            usage = {"input_tokens": 7, "output_tokens": 3, "cached_tokens": 0}
            return parse(json.dumps(self.target), Target, model=_FALLBACK_MODEL, usage=usage), usage
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


class _ElectingLLM(_ReadingLLM):
    """Elects the first shape, for a question whose election is not what the test reads."""

    async def generate_structured(self, *, prompt: str, system: str, schema):
        if schema is Target:
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


class _ReadAlone(Exception):
    """Ends a request once its question is read."""


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    *replies: httpx.Response | type[httpx.TransportError] | None,
    url: str = "http://parser.test",
):
    """Configure the service at `url` to answer `replies` in turn, None hanging past the
    ceiling and a transport error class raised, and return the list of requests it
    received. No ID token can be minted, so an https `url` fails as auth."""
    update = {
        "parser_service_url": url,
        "parser_service_timeout_s": 0.3,
        "parser_service_model": _MODEL,
        "parser_fallback_model": _FALLBACK_MODEL,
    }
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))
    queue = list(replies)
    sent: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        reply = queue.pop(0)
        if reply is None:
            await asyncio.sleep(5)
            raise AssertionError("the ceiling cuts a hanging call")
        if isinstance(reply, httpx.Response):
            return reply
        raise reply("refused", request=request)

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


def _resolve(
    *,
    studio_routing: bool = False,
    llm: FakeLLM | None = None,
    cache: ResponseCache | None = None,
    record: ResolveRecord | None = None,
) -> ResolveResponse:
    request = ResolveRequest(input=RawTextInput(query=_QUERY, studio_routing=studio_routing))
    graph = FakeGraph()
    return asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=graph,
            llm=llm if llm is not None else _ReadingLLM(),
            sdmx=FakeSdmxClient(),
            response_cache=cache,
            record=record,
            # The member walk settles the answer's members, so a cached answer is storable.
            materialise_graph=member_walk_reader(graph),
        )
    )


def test_the_service_reading_answers_through_the_parsed_door(monkeypatch, caplog) -> None:
    """The parsed door answers the service's reading as the raw_text door would echo it,
    booking the read as the extract step and as parser_read, and naming the parser as its
    reader; the fallback is not asked."""
    sent = _serve(monkeypatch, _ok(_target()))
    llm = _ReadingLLM()
    record = ResolveRecord()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        response = _resolve(llm=llm, record=record)
    assert len(sent) == 1
    assert llm.reads == []
    assert response.query_echo.entry_path == "raw_text"
    assert response.query_echo.raw_query == _QUERY
    assert response.query_echo.extract_skipped is False
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None
    assert {"extract", "parser_read"} <= set(timing.by_step)
    assert "fallback_read" not in timing.by_step
    part = response.parts[0]
    assert part.status == "definite"
    assert [e.ref for e in part.spec.resolved.entities] == ["country/KEN"]
    assert record.reader is not None
    assert (record.reader.reader, record.reader.fallback_reason) == (_PARSER_READER, None)
    assert any(f"read by {_PARSER_READER}" in r.getMessage() for r in caplog.records)


def test_the_log_names_the_corrections_of_the_reading_that_is_used(monkeypatch) -> None:
    """The parser's second reading has a place that the question does not name, so the fallback
    reads the question, and what the parser's took is not logged."""
    target = _target()
    target["parts"][0]["sources"] = [{"name": "Ministry of Magic"}]
    invented = {"kind": "point", "start": "1963", "end": "1963"}
    _serve(monkeypatch, _ok(target), _ok(_target(dates=[invented], entities=[{"text": "Peru"}])))
    used, replaced = ResolveRecord(), ResolveRecord()
    _resolve(llm=_ElectingLLM(), record=used)
    _resolve(record=replaced)
    assert used.reading_fields() == {
        "reader": _PARSER_READER,
        "fallback_reason": None,
        "corrections": ["unlisted_sources"],
    }
    assert replaced.reading_fields() == {
        "reader": _FALLBACK_READER,
        "fallback_reason": "entity_unsupported",
        "corrections": [],
    }


def test_the_english_names_sent_to_the_parser_are_no_correction_of_the_fallback(
    monkeypatch,
) -> None:
    _serve(monkeypatch, httpx.Response(503), _ok(_target(entities=[{"text": "Chad"}])))
    llm = _ReadingLLM(_target(entities=[{"text": "Chad"}]))

    async def read() -> frozenset[str]:
        deadline = time.monotonic() + 5
        question = await read_query("fertilité du Tchad", llm=llm, deadline=deadline, routing=False)
        return question.corrections

    assert asyncio.run(read()) == frozenset()
    assert asyncio.run(read()) == {"english_names"}


def _open_breaker() -> None:
    for _ in range(config.settings().parser_breaker_failures):
        parser_service.BREAKER.leave(False, probe=parser_service.BREAKER.enter())


@pytest.mark.parametrize(
    ("url", "replies", "calls", "reason"),
    [
        ("", [], 0, "no_url"),
        (
            "http://parser.test",
            [httpx.Response(422, json={"error": "unparsable"})],
            1,
            "unparsable",
        ),
        (
            "http://parser.test",
            [httpx.Response(422, json={"error": "too_long", "tokens": 900, "limit": 512})],
            1,
            "too_long",
        ),
        ("http://parser.test", [httpx.Response(503)], 1, "server"),
        ("http://parser.test", [httpx.Response(429)], 1, "overloaded"),
        ("http://parser.test", [httpx.Response(200, content=b"\x80\x81")], 1, "invalid_response"),
        ("http://parser.test", [httpx.ConnectError], 1, "connection"),
        ("http://parser.test", [None], 1, "timeout"),
        ("http://parser.test", [_ok(_target(), model="another-model")], 1, "model_mismatch"),
        ("http://parser.test", [_ok({"kind": "resolution"})], 1, "invalid_response"),
        ("https://parser-abc.run.app", [], 0, "auth"),
        ("http://parser.test", [], 0, "breaker_open"),
        (
            "http://parser.test",
            [
                _ok(
                    {
                        "kind": "resolution",
                        "parts": [{"measure": "ODA"}],
                        "entities": [
                            # Past the door's 128-character cap on an entity's text.
                            {"text": "European Union " * 10, "role": "origin"},
                        ],
                    }
                )
            ],
            1,
            "refused",
        ),
        # A place the query does not name (`entity_guard`): the misread that turned
        # "bangladseh" into Canada.
        (
            "http://parser.test",
            [_ok(_target(entities=[{"text": "Canada"}]))],
            1,
            "entity_unsupported",
        ),
        # A country the query names that the reading has as a source.
        (
            "http://parser.test",
            [_ok(_target(entities=[], parts=[{"measure": "ODA", "sources": [{"name": "Kenya"}]}]))],
            1,
            "entity_dropped",
        ),
    ],
    ids=[
        "unset",
        "422",
        "422-too-long",
        "5xx-no-retry",
        "429",
        "not-utf8",
        "connection",
        "timeout",
        "model-mismatch",
        "invalid-target",
        "auth",
        "breaker-open",
        "reading-the-door-refuses",
        "reading-names-another-place",
        "reading-without-the-place",
    ],
)
def test_the_fallback_reads_what_the_service_does_not(
    monkeypatch, caplog, url, replies, calls, reason
) -> None:
    """Gemini reads the query on the contract prompt, and the parsed door answers its
    reading; the step, the log line and the request's record name the fallback reader and
    the reason, and its tokens reach the answer's usage."""
    sent = _serve(monkeypatch, *replies, url=url)
    if reason == "breaker_open":
        _open_breaker()
    llm = _ReadingLLM()
    record = ResolveRecord()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        response = _resolve(llm=llm, record=record)
    assert len(sent) == calls
    assert llm.reads == [f'The current year is 2026.\n\n"{_QUERY}"']
    assert response.query_echo.entry_path == "raw_text"
    assert response.parts[0].status == "definite"
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None
    assert {"extract", "fallback_read"} <= set(timing.by_step)
    assert "parser_read" not in timing.by_step
    assert (response.diagnostics.llm_usage or {}).get("input_tokens", 0) >= 7
    assert record.reader is not None
    assert (record.reader.reader, record.reader.fallback_reason) == (_FALLBACK_READER, reason)
    logged = [r.getMessage() for r in caplog.records]
    assert any(f"read by {_FALLBACK_READER} (parser {reason})" in m for m in logged)
    assert not any(f"read by {_PARSER_READER}" in m for m in logged)
    # A refusal logs where the reading failed and how, never the user's words in it.
    assert not any("European Union" in m or "Canada" in m for m in logged)


def test_a_fallback_reading_the_door_refuses_answers_as_naming_no_measure(
    monkeypatch, caplog
) -> None:
    """The log names the reader and where the reading failed, never the user's words in it, and
    the refused call's tokens reach the answer's usage."""
    sent = _serve(monkeypatch, url="")
    # Past the door's 128-character cap on an entity's text.
    long_place = {"text": "European Union " * 10, "role": "origin"}
    llm = _ReadingLLM(_target(parts=[{"measure": "ODA"}], entities=[long_place]))
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        response = _resolve(llm=llm)
    assert sent == []
    logged = [r.getMessage() for r in caplog.records]
    assert any(
        "fallback reading refused by the parsed door" in m and _FALLBACK_READER in m for m in logged
    )
    assert not any("European Union" in m for m in logged)
    assert (response.diagnostics.llm_usage or {}).get("input_tokens", 0) >= 7
    (part,) = response.parts
    assert part.status == "no_data"
    assert part.no_data.reason == "variable_not_resolved"
    timing = response.diagnostics.timing_ms
    assert timing is not None and timing.by_step is not None
    assert "fallback_read" in timing.by_step


class _SamplingLLM(_ReadingLLM):
    """Answers the contract prompt with each of `samples` in turn, raising one that is an
    exception."""

    def __init__(self, *samples: dict | Exception) -> None:
        super().__init__()
        self.samples = list(samples)

    async def generate_structured(self, *, prompt: str, system: str, schema):
        if schema is Target:
            sample = self.samples.pop(0)
            if isinstance(sample, Exception):
                self.reads.append(prompt)
                raise sample
            self.target = sample
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


# A resolution with no part breaks a rule on the whole reading.
_BROKEN = {"kind": "resolution", "entities": [{"text": "Kenya"}]}


# A reply with no text, which says nothing of the question.
_EMPTY = LLMOutputInvalid("no text")


def test_a_reading_broken_as_a_whole_is_asked_for_once_more(monkeypatch) -> None:
    _serve(monkeypatch, url="")
    llm = _SamplingLLM(_BROKEN, _target())
    response = _resolve(llm=llm)
    assert len(llm.reads) == 2
    assert response.parts[0].status == "definite"
    assert (response.diagnostics.llm_usage or {}).get("input_tokens", 0) >= 14


@pytest.mark.parametrize(
    ("samples", "raised", "reads"),
    [
        ([_BROKEN, _BROKEN], EngineInputError, 2),
        ([_BROKEN, TimeoutError()], QuestionUnread, 2),
        ([_BROKEN, _EMPTY], QuestionUnread, 2),
        ([_EMPTY, _BROKEN], QuestionUnread, 2),
        # A call that failed or ran out of time is not made again.
        ([LLMInfraError("Gemini API error")], LLMInfraError, 1),
        ([TimeoutError()], TimeoutError, 1),
    ],
)
def test_a_question_no_sample_reads_is_refused(monkeypatch, samples, raised, reads) -> None:
    _serve(monkeypatch, url="")
    llm = _SamplingLLM(*samples)
    with pytest.raises(raised) as caught:
        _resolve(llm=llm)
    assert type(caught.value) is raised
    assert len(llm.reads) == reads


def test_an_unread_question_says_so_and_when_to_ask_again() -> None:
    spec = classify_refusal(QuestionUnread())
    assert spec is not None
    assert (spec.status, spec.code, spec.retryable) == (503, "service_unavailable", True)
    assert spec.detail == QuestionUnread.detail
    assert spec.headers == {"Retry-After": "1"}
    problem = problem_of(QuestionUnread())
    assert (problem.code, problem.detail) == ("service_unavailable", QuestionUnread.detail)


def test_a_parser_that_is_down_may_read_the_question_later(monkeypatch) -> None:
    _serve(monkeypatch, httpx.Response(503))
    with pytest.raises(QuestionUnread):
        _resolve(llm=_SamplingLLM(_BROKEN, _BROKEN))


def test_a_question_whose_readings_never_fit_is_not_worth_asking_again(monkeypatch, caplog) -> None:
    _serve(monkeypatch, url="")
    with pytest.raises(EngineInputError) as caught:
        _resolve(llm=_SamplingLLM(_BROKEN, _BROKEN))
    assert any(ENGINE_INFRA_ERROR_EVENT in str(vars(record)) for record in caplog.records)
    spec = classify_refusal(caught.value)
    assert spec is not None
    assert (spec.status, spec.code, spec.retryable) == (400, "request_invalid", False)
    problem = problem_of(caught.value)
    assert (problem.code, problem.detail) == ("request_invalid", str(caught.value))


_EXCEPT = "everything but fertility rate in Kenya"


@pytest.mark.parametrize("service", [True, False])
def test_a_reading_of_what_the_question_leaves_out_is_refused(monkeypatch, service) -> None:
    """The service's reading goes to the fallback, and the fallback's to the asker."""
    _serve(monkeypatch, *([_ok(_target())] if service else []), url="http://p.test" * service)
    llm = _ReadingLLM()
    with pytest.raises(EngineInputError) as caught:
        asyncio.run(read_query(_EXCEPT, llm=llm, deadline=time.monotonic() + 5, routing=False))
    assert len(llm.reads) == 1
    spec, problem = classify_refusal(caught.value), problem_of(caught.value)
    assert spec is not None
    assert (spec.status, spec.code) == (400, problem.code) == (400, "request_invalid")
    assert spec.detail == problem.detail == str(caught.value)
    # The two doors name the question's field differently.
    assert spec.pointer is problem.pointer is None
    assert "leaves out fertility rate" in str(caught.value)


def test_the_fallback_mends_a_reading_of_what_the_question_leaves_out(monkeypatch) -> None:
    _serve(monkeypatch, _ok(_target()))
    llm = _ReadingLLM(_target(parts=[{"measure": "population"}]))
    read = asyncio.run(read_query(_EXCEPT, llm=llm, deadline=time.monotonic() + 5, routing=False))
    assert read.fallback_reason == "refused"
    assert read.request is not None
    assert read.request.parts[0].variable_text == "population"


_BAD_YEAR = {"kind": "point", "start": "120", "end": "120"}


@pytest.mark.parametrize("service", [True, False])
def test_a_malformed_field_does_not_lose_the_reading(monkeypatch, service) -> None:
    """The service's reading and the fallback's go through the same rule."""
    reading = _target(dates=[_BAD_YEAR])
    _serve(monkeypatch, *([_ok(reading)] if service else []), url="http://p.test" * service)
    llm = _ReadingLLM(reading)
    read = asyncio.run(read_query(_QUERY, llm=llm, deadline=time.monotonic() + 5, routing=False))
    assert len(llm.reads) == (0 if service else 1)
    assert read.request is not None
    (part,) = read.request.parts
    assert (part.variable_text, part.dates, part.qualifiers) == ("fertility rate", None, ["120"])


def test_each_reader_keeps_its_own_cache_entries(monkeypatch) -> None:
    """A fallback reading made while the parser failed is stored under no parser key: the
    next request, which the parser reads, misses, and its repeat hits layer 1.
    With no service configured, the fallback misses the parser's layer-1 entry, and its
    repeat is served its own."""
    sent = _serve(monkeypatch, httpx.Response(503), _ok(_target()))
    cache = ResponseCache()
    outcomes = []
    for _ in range(3):
        record = ResolveRecord()
        _resolve(cache=cache, record=record)
        assert record.reader is not None
        outcomes.append((record.cache, record.reader.reader))
    _serve(monkeypatch, url="")
    for _ in range(2):
        record = ResolveRecord()
        _resolve(cache=cache, record=record)
        assert record.reader is not None
        outcomes.append((record.cache, record.reader.reader))
    assert len(sent) == 2
    assert outcomes == [
        ("miss", _FALLBACK_READER),
        ("miss", _PARSER_READER),
        ("hit layer1", _PARSER_READER),
        ("miss", _FALLBACK_READER),
        ("hit layer1", _FALLBACK_READER),
    ]


@pytest.mark.parametrize(
    ("studio_routing", "route"), [(True, "offer"), (False, None)], ids=["routed", "unrouted"]
)
def test_a_reading_analysis_helps_still_answers_its_data(
    monkeypatch, studio_routing, route
) -> None:
    """A resolution the parser reads as helped by analysis resolves its parts, and offers
    Studio only on a request that asks for routing."""
    _serve(monkeypatch, _ok(_target(analysis="helpful")))
    response = _resolve(studio_routing=studio_routing)
    assert response.parts[0].status == "definite"
    assert (response.route.mode if response.route is not None else None) == route


# The parser's recorded readings (corpus/readers.jsonl) of two questions for Studio.
_WHY_AID_FELL = (
    "Why did aid to Ethiopia fall in 2023?",
    {
        "analysis": "needed",
        "dates": [{"end": "2023", "kind": "point", "start": "2023"}],
        "entities": [{"excluded": False, "role": "destination", "text": "Ethiopia"}],
        "kind": "resolution",
        "parts": [{"measure": "aid", "qualifiers": ["fall"]}],
    },
)
_OVERVIEW = (
    "Give me a comprehensive overview of health spending in Kenya",
    {
        "analysis": "none",
        "entities": [{"excluded": False, "role": None, "text": "Kenya"}],
        "kind": "resolution",
        "parts": [{"measure": "health spending"}],
    },
)


@pytest.mark.parametrize(
    ("reading", "studio_routing", "expected"),
    [
        (_WHY_AID_FELL, True, ("declined", "requires_analysis", "auto")),
        (_WHY_AID_FELL, False, ("resolution", None, None)),
        (_OVERVIEW, True, ("resolution", None, None)),
    ],
    ids=["why-routed", "why-unrouted", "overview-read-as-data"],
)
def test_a_reading_needing_analysis_moves_to_studio_on_a_routed_request(
    monkeypatch, reading, studio_routing, expected
) -> None:
    """A resolution the parser reads as needing analysis moves to Studio on a request that
    asks for routing: it declines as requiring analysis with route mode auto, as a
    requires-analysis reading does. Unrouted, it answers its data with no route. The parser
    reads "a comprehensive overview" as data, so that question routes nothing."""
    query, target = reading
    _serve(monkeypatch, _ok(target))
    request = ResolveRequest(input=RawTextInput(query=query, studio_routing=studio_routing))
    response = asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=_ReadingLLM(target),
            sdmx=FakeSdmxClient(),
        )
    )
    route = response.route.mode if response.route is not None else None
    assert (response.kind, getattr(response, "reason", None), route) == expected


def test_the_parser_path_runs_the_fan_out_as_raw_text(monkeypatch) -> None:
    """The fan-out of a parser-read query gets the query, its text for a one-part request,
    and door "raw_text", so the binder frames fields as extraction's and qualifiers read
    the query."""
    seen: list[InterpretedRequest] = []
    original = parsed_entry.run_parts

    def spy(request, **kwargs):
        seen.append(request)
        return original(request, **kwargs)

    monkeypatch.setattr(parsed_entry, "run_parts", spy)
    _serve(monkeypatch, _ok(_target()))
    _resolve()
    assert [(r.door, r.query_text) for r in seen] == [("raw_text", _QUERY)]


def _reply(variable: str, entity: dict, qualifier: str) -> dict:
    return {
        "kind": "resolution",
        "parts": [{"measure": variable, "qualifiers": [qualifier]}],
        "entities": [entity],
    }


def _resolve_query(
    monkeypatch, query: str, reply: dict, *, llm: FakeLLM | None = None
) -> tuple[ResolveResponse, list[InterpretedRequest]]:
    """Resolve `query` with the service answering `reply`, and the requests the fan-out
    ran."""
    seen: list[InterpretedRequest] = []
    original = parsed_entry.run_parts

    def spy(request, **kwargs):
        seen.append(request)
        return original(request, **kwargs)

    monkeypatch.setattr(parsed_entry, "run_parts", spy)
    _serve(monkeypatch, _ok(reply))
    request = ResolveRequest(input=RawTextInput(query=query))
    response = asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=llm or _ReadingLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    return response, seen


@pytest.mark.parametrize(
    "words",
    [["all regions"], ["Kenya", "all countries"], ["all donor countries"]],
    ids=["narrowed", "beside-a-place", "a-role-word"],
)
def test_a_typed_whole_set_refuses_without_naming_request_fields(monkeypatch, words) -> None:
    """The same unread set refuses on both doors, and only the caller who posts the parsed
    part is pointed at its `open_roles` field."""
    entities = [{"text": text} for text in words]
    typed, _ = _resolve_query(
        monkeypatch,
        f"fertility rate in {' and '.join(words)}",
        {"kind": "resolution", "parts": [{"measure": "fertility rate"}], "entities": entities},
    )
    post = {
        "kind": "parsed",
        "parts": [{"variable_text": "fertility rate", "entities": entities}],
    }
    request = ResolveRequest(input=ParsedInput.model_validate(post))
    posted = asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=_ReadingLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    for response, names_field in ((typed, False), (posted, True)):
        (part,) = response.parts
        assert part.status == "no_data"
        assert part.no_data.reason == "entity_not_resolved"
        assert part.no_data.entity_terms == words[-1:]
        assert ("open_roles" in part.no_data.message) is names_field
        assert ("open_roles" in (part.rendered_sentence or "")) is names_field


@pytest.mark.parametrize(
    ("entity", "group"),
    [
        ({"text": "all donor countries"}, "DAC countries"),
        ({"text": "all recipient countries"}, "low income countries"),
        ({"text": "donor countries"}, "DAC countries"),
        ({"text": "all donors", "role": "origin"}, "DAC countries"),
    ],
    ids=["donor-countries", "recipient-countries", "no-quantifier", "donors-on-a-side"],
)
def test_a_typed_set_named_by_a_role_word_refuses_with_a_group_to_name(
    monkeypatch, entity, group
) -> None:
    """A measure that lists no donors or recipients refuses the set rather than answer for
    every place, whatever the reason, and names a group the asker can type."""
    axis = entity.get("role", "place")
    response, _ = _resolve_query(
        monkeypatch,
        f"fertility rate of {entity['text']}",
        {
            "kind": "resolution",
            "parts": [{"measure": "fertility rate", "members": [axis]}],
            "entities": [entity],
        },
    )
    (part,) = response.parts
    assert part.status == "no_data"
    for said in (part.no_data.message, part.rendered_sentence or ""):
        assert f'"{entity["text"]}"' in said
        assert f'"{group}"' in said
        assert "open_roles" not in said


@pytest.mark.usefixtures("subjects_declared")
def test_every_donors_measure_refuses_and_streams_no_sentence(monkeypatch) -> None:
    """ "Every donor's fertility rate" matches a series that marks no donor. The part refuses,
    names a group to ask for, and sends no sentence of the answer it withdrew."""
    target = {"kind": "resolution", "parts": [{"measure": "fertility rate"}]}
    _serve(monkeypatch, _ok(target))

    async def events() -> list:
        request = ResolveRequest(input=RawTextInput(query="every donor's fertility rate"))
        stream = resolve_events(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=_ElectingLLM(),
            sdmx=FakeSdmxClient(),
        )
        return [event async for event in stream]

    sent = asyncio.run(events())
    (response,) = [event.response for event in sent if event.kind == "response"]
    (part,) = response.parts
    assert (part.status, part.no_data.reason) == ("no_data", "entity_role_not_admitted")
    assert part.no_data.entity_terms == ["donors"]
    assert part.rendered_sentence == (
        'The "fertility rate" data found does not mark which places are donors. '
        'Name the countries in place of "donors", or a group such as "DAC countries".'
    )
    assert part.no_data.message == part.rendered_sentence
    assert "sentence" not in [event.kind for event in sent]


def test_a_part_whose_places_are_the_word_donor_refuses_alone(monkeypatch) -> None:
    """The parser service's recorded reply to "population by country and GDP of every donor"
    names "donor" as the place of the GDP. That part refuses, and the other answers with the
    note. The fixture graph has neither measure, so both ask for its fertility rate."""
    recorded = json.loads((_REPLIES / "population_and_gdp_donor.json").read_text())
    reply = recorded["target"]
    for part in reply["parts"]:
        part["measure"] = "fertility rate"
    query = "fertility rate by country and fertility rate of every donor"
    response, _ = _resolve_query(monkeypatch, query, reply, llm=_ElectingLLM())
    by_country, donors = response.parts
    assert by_country.status == "definite"
    assert "query_qualifier_dropped" in [warning.code for warning in by_country.warnings]
    assert (donors.status, donors.no_data.reason) == ("no_data", "entity_not_resolved")
    assert donors.no_data.entity_terms == ["donor"]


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
            "education aid",
            {"text": "Kenya", "role": "destination"},
            "excluding multilateral donors",
        ),
    )
    (request,) = seen
    assert request.query_text == "education aid to Kenya ;"
    (part,) = request.parts
    assert part.bind_phrases == ()
    assert [s.phrase for s in part.exclusions.stretches] == ["excluding multilateral donors"]
    assert part.scope_intake.entries == ()


def test_an_answer_that_keeps_what_the_query_leaves_out_discloses_it(monkeypatch) -> None:
    """A definite answer that does not leave the stretch out warns once and departs
    `measure_not_applied` quoting it, as on the raw-text door."""
    query = "fertility rate in Kenya excluding urban areas"
    response, _ = _resolve_query(
        monkeypatch,
        query,
        _reply("fertility rate", {"text": "Kenya"}, "excluding urban areas"),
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
        "kind": "resolution",
        "parts": [{"measure": "health ODA"}, {"measure": "education ODA"}],
        "entities": [{"text": "Kenya", "role": "destination"}],
    }
    _, seen = _resolve_query(monkeypatch, query, reply)
    assert [[part.separate for part in request.parts] for request in seen] == [separate]


@pytest.mark.parametrize(
    ("query", "members", "entities", "named"),
    [
        ("fertility rate in Kenya and every recipient", [], ["Kenya", "destination"], "recipient"),
        (
            "fertility rate in Kenya and each recipient",
            ["destination"],
            ["Kenya", "destination"],
            "recipient",
        ),
        ("fertility rate in Kenya and elsewhere", [], ["Kenya", "destination"], "destination"),
        (
            "SDG target 3 fertility rate in Kenya and elsewhere",
            [],
            ["Kenya", "destination"],
            "destination",
        ),
        ("fertility rate in Kenya and other countries", [], ["Kenya", "place"], "countries"),
    ],
    ids=[
        "typed-role-noun",
        "side-the-part-opens",
        "no-word-typed",
        "word-with-another-sense",
        "typed-place-noun",
    ],
)
def test_an_axis_word_beside_a_place_refuses_in_the_querys_word(
    monkeypatch, query, members, entities, named
) -> None:
    reply = {
        "kind": "resolution",
        "parts": [{"measure": "fertility rate", "members": members}],
        "entities": [{"text": text} for text in entities],
    }
    response, _ = _resolve_query(monkeypatch, query, reply)
    (part,) = response.parts
    assert part.status == "no_data"
    assert part.no_data.reason == "entity_not_resolved"
    assert part.no_data.entity_terms == [named]
    assert (f'"{entities[-1]}"' in part.no_data.message) is (named == entities[-1])


@pytest.mark.parametrize("stated", [True, False], ids=["read-as-a-place", "left-out"])
@pytest.mark.parametrize("members", [[], ["destination"]], ids=["one", "each"])
@pytest.mark.parametrize(
    ("query", "words"),
    [
        ("Aid to recipient code 236", "recipient code 236"),
        ("Aid to the recipient with code 236", "recipient with code 236"),
    ],
)
def test_a_recipient_s_code_is_refused_by_its_words(
    monkeypatch, query, words, members, stated
) -> None:
    """No place has the name, and the number is no purpose code."""
    reply = {
        "kind": "resolution",
        "parts": [{"measure": "aid", "purpose": ["236"], "members": members}],
        "entities": [{"text": words, "role": "destination"}] if stated else [],
    }
    response, _ = _resolve_query(monkeypatch, query, reply)
    (part,) = response.parts
    assert part.status == "no_data"
    assert part.no_data.reason == "entity_not_resolved"
    assert part.no_data.entity_terms == [words]
    assert f'"{words}"' in part.no_data.message
    assert "query_qualifier_dropped" not in {warning.code for warning in part.warnings}


@pytest.mark.parametrize("role", ["origin", None, "destination"])
@pytest.mark.parametrize(
    ("query", "place", "words"),
    [
        ("US aid to recipient code 248", "US", "recipient code 248"),
        ("Aid from Norway to recipient code 625", "Norway", "recipient code 625"),
    ],
)
def test_a_recipient_s_code_is_refused_beside_another_party(
    monkeypatch, query, place, words, role
) -> None:
    """The reader leaves the code out, whichever side it reads the other party on."""
    entity = {"text": place} if role is None else {"text": place, "role": role}
    reply = {"kind": "resolution", "parts": [{"measure": "aid"}], "entities": [entity]}
    response, _ = _resolve_query(monkeypatch, query, reply)
    (part,) = response.parts
    assert part.status == "no_data"
    assert part.no_data.reason == "entity_not_resolved"
    assert part.no_data.entity_terms == [words]


@pytest.mark.parametrize(
    ("measure", "words", "read"),
    [
        ("aid for education", "54 countries in Africa", True),
        ("aid for health", "every country in Africa", True),
        # Not the members of Africa, so the part refuses the words.
        ("aid for health", "10 countries in Africa", False),
        ("aid for health", "every landlocked country in Africa", False),
    ],
)
def test_words_that_ask_for_each_member_are_no_words_of_the_measure(
    monkeypatch, measure, words, read
) -> None:
    reply = {
        "kind": "resolution",
        "parts": [{"measure": measure, "members": ["destination"]}],
        "entities": [
            {"text": "Germany", "role": "origin"},
            {"text": words, "role": "destination"},
        ],
    }
    response, _ = _resolve_query(monkeypatch, f"{measure} from Germany to {words}", reply)
    (part,) = response.parts
    assert part.variable_text == measure
    refused = part.no_data.entity_terms if part.status == "no_data" else []
    assert refused == ([] if read else [words])


def test_a_place_that_counts_its_members_resolves_without_a_side(monkeypatch) -> None:
    """A recorded reading, with the sector and the place in no field of their own."""
    query = "Aid from Germany for education to each of the 54 countries in Africa"
    reply = {
        "kind": "resolution",
        "parts": [{"measure": "aid", "members": ["destination"]}],
        "entities": [
            {"text": "Germany", "role": "origin"},
            {"text": "education"},
            {"text": "54 countries in Africa"},
        ],
    }
    response, _ = _resolve_query(monkeypatch, query, reply)
    (part,) = response.parts
    refs = {row.text: row.refs for row in part.entity_refs}
    assert refs == {"Germany": ["country/DEU"], "54 countries in Africa": ["africa"]}


@pytest.mark.parametrize(
    ("query", "units", "read"),
    [
        ("GDP of Kenya in current local currency", [None], ["local currency current prices"]),
        (
            "GDP of Kenya in current local currency",
            [{"prices": "current"}],
            ["local currency current prices"],
        ),
        (
            "GDP of Kenya in constant national currency",
            [None],
            ["local currency constant prices"],
        ),
        ("Kenya GDP (current LCU)", [None], ["local currency current prices"]),
        ("GDP and debt of Kenya in local currency", [None, None], ["local currency"] * 2),
        # Of two currencies, the one the reading leaves out is that of the part at its place.
        (
            "GDP in US dollars and debt in local currency, Kenya",
            [{"currency": "USD"}, None],
            ["USD", "local currency"],
        ),
        (
            "GDP in local currency and debt in US dollars, Kenya",
            [None, {"currency": "USD"}],
            ["local currency", "USD"],
        ),
        # The currency that the debt is held in converts nothing.
        ("Kenya's debt denominated in local currency", [None], [None]),
        (
            "Debt denominated in local currency, Kenya, in national currency",
            [None],
            ["local currency"],
        ),
        ("GDP of Kenya in current prices", [{"prices": "current"}], ["current prices"]),
        ("GDP of Kenya in Saudi riyals", [{"currency": "SRD"}], ["SAR"]),
    ],
    ids=[
        "left-out",
        "prices-alone",
        "constant",
        "lcu",
        "two-parts",
        "one-named",
        "one-named-last",
        "held-in",
        "held-in-and-shown-in",
        "none",
        "wrong-code",
    ],
)
def test_a_local_currency_that_the_reading_leaves_out_is_read_from_the_question(
    monkeypatch, query, units, read
) -> None:
    """A part with no currency answers in US dollars, so words that no reader took would give
    dollars in silence."""
    reply = {
        "kind": "resolution",
        "parts": [
            {"measure": measure, **({} if unit is None else {"unit": unit})}
            for measure, unit in zip(("GDP", "debt"), units, strict=False)
        ],
        "entities": [{"text": "Kenya"}],
    }
    seen: list[InterpretedRequest] = []

    def read_alone(request, **_kwargs):
        seen.append(request)
        raise _ReadAlone

    monkeypatch.setattr(parsed_entry, "run_parts", read_alone)
    _serve(monkeypatch, _ok(reply))
    asked = ResolveRequest(input=RawTextInput(query=query))
    with pytest.raises(_ReadAlone):
        asyncio.run(
            resolve_async(
                asked,
                identity_version="spec1",
                graph=FakeGraph(),
                llm=_ReadingLLM(),
                sdmx=FakeSdmxClient(),
            )
        )
    [request] = seen
    assert [part.unit_text for part in request.parts] == read


def test_a_code_pinned_parser_part_hands_the_bind_its_unclaimed_words(monkeypatch) -> None:
    """A one-part parser read hands the fan-out the query's stretches no field claims, as
    the raw-text door does, so a code-pinned part with such words keeps the bind read
    (`phase_rank_bind._pins_on_code`)."""
    query = "DT.TDS.DEGG.CD for Kenya excluding arrears"
    reply = {
        "kind": "resolution",
        "parts": [{"code": "DT.TDS.DEGG.CD"}],
        "entities": [{"text": "Kenya"}],
    }
    _, seen = _resolve_query(monkeypatch, query, reply)
    assert [request.unclaimed for request in seen] == [("excluding arrears",)]


@pytest.mark.usefixtures("subjects_declared")
def test_the_world_for_each_donor_answers_for_every_place(monkeypatch) -> None:
    """The World leaves the part as every place. A series that marks no donor answers for the
    places the query named, where "every donor's fertility rate" alone refuses."""
    reply = {
        "kind": "resolution",
        "parts": [{"measure": "fertility rate", "members": ["place"]}],
        "entities": [{"text": "World"}],
    }
    query = "fertility rate of the world for each donor"
    response, _ = _resolve_query(monkeypatch, query, reply, llm=_ElectingLLM())
    assert [part.status for part in response.parts] == ["definite"]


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

    def interpret_spy(posted, *, reader=None, **kwargs):
        interpreted.append(reader.query if reader is not None else None)
        return original_interpret(posted, reader=reader, **kwargs)

    monkeypatch.setattr(parsed_entry, "read_parser_parts", read_spy)
    monkeypatch.setattr(parsed_entry, "interpret_parts", interpret_spy)
    _serve(monkeypatch, _ok(_target()))
    _resolve()
    request = ResolveRequest(input=_parsed_post())
    asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    assert read == [_QUERY]
    assert interpreted == [_QUERY, None]


@pytest.mark.parametrize(
    ("parts", "code"),
    [
        ([{"measure": f"measure {i}"} for i in range(7)], "variables_clamped"),
        (
            [{"measure": "measure 0", "qualifiers": [f"qualifier {i}" for i in range(9)]}],
            "query_qualifier_dropped",
        ),
        *(
            ([{"measure": "measure 0", field: entries}], "query_qualifier_dropped")
            for field, entries in (
                ("breakdowns", [f"by axis {i}" for i in range(9)]),
                ("sources", [{"name": f"source {i}"} for i in range(9)]),
                ("purpose", [f"{110 + i}" for i in range(9)]),
            )
        ),
        (
            [{"measure": "measure 0", "entities": [{"text": f"place {i}"} for i in range(17)]}],
            "query_qualifier_dropped",
        ),
    ],
    ids=["parts", "qualifiers", "breakdowns", "sources", "purpose", "entities"],
)
def test_a_reading_past_the_caps_degrades_with_a_warning(monkeypatch, caplog, parts, code) -> None:
    """The parsed door answers the first parts and qualifiers a request admits and warns
    for the rest; the reading does not fall back as refused."""
    # A part posting its own places leaves none at the top, which would apply to no part.
    entities = [] if any("entities" in part for part in parts) else [{"text": "Kenya"}]
    _serve(monkeypatch, _ok(_target(parts=parts, entities=entities)))
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        response = _resolve()
    assert any(f"read by {_PARSER_READER}" in r.getMessage() for r in caplog.records)
    assert code in {warning.code for warning in response.diagnostics.warnings}


_WORLD_BANK_POPULATION = {
    "kind": "catalogue",
    "parts": [{"measure": "population", "sources": [{"name": "World Bank"}]}],
    "entities": [{"text": "Kenya"}],
}


@pytest.mark.parametrize(
    ("query", "target", "expected"),
    [
        (
            "Which World Bank data do you have on population in Kenya?",
            _WORLD_BANK_POPULATION,
            [WORLD_BANK],
        ),
        (
            "¿Qué datos del Banco Mundial tienen sobre población en Kenia?",
            _WORLD_BANK_POPULATION,
            [WORLD_BANK],
        ),
        (
            "Which OECD datasets do you hold?",
            {"kind": "catalogue", "entities": [{"text": "OECD"}]},
            [OECD],
        ),
        (
            "Which datasets cover IMF lending to Kenya?",
            {
                "kind": "catalogue",
                "parts": [
                    {
                        "measure": "lending",
                        "entities": [
                            {"text": "IMF", "role": "origin"},
                            {"text": "Kenya", "role": "destination"},
                        ],
                    }
                ],
            },
            [],
        ),
    ],
    ids=["posted-english", "posted-spanish", "scanned", "party"],
)
def test_a_catalogue_reading_scopes_to_its_posted_and_scanned_sources(
    monkeypatch,
    bind_catalogue,
    catalogue: CatalogueSnapshot,  # noqa: F811  # the imported fixture
    query,
    target,
    expected,
) -> None:
    """A catalogue reading's scope keeps every source its parts post, in whatever language
    the query writes it, and adds the sources the query names that no part posts: an
    organisation the reading posts as an entity names its source, and one it posts as a party
    to a topic's flow, as the IMF lending to Kenya, names none."""
    bind_catalogue(catalogue)
    _serve(monkeypatch, _ok(target))
    request = ResolveRequest(input=RawTextInput(query=query))
    response = asyncio.run(
        resolve_async(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=_ReadingLLM(target),
            sdmx=FakeSdmxClient(),
        )
    )
    assert isinstance(response, CatalogueAnswer)
    assert response.scope is not None
    assert [source.ref for source in response.scope.sources] == expected


def test_a_reader_route_yields_its_offer_fresh_and_on_a_layer1_hit(monkeypatch) -> None:
    """A reader's Studio offer yields the `route` event before `interpretation` on a fresh
    run, and before `response` on a layer-1 hit, each with its own request's trace id. The
    reader states no probability, so the event and the response carry none."""
    _serve(monkeypatch, _ok(_target(analysis="helpful")), _ok(_target(analysis="helpful")))
    cache = ResponseCache()

    async def run(record: ResolveRecord) -> list:
        request = ResolveRequest(input=RawTextInput(query=_QUERY, studio_routing=True))
        graph = FakeGraph()
        events = resolve_events(
            request,
            identity_version="spec1",
            graph=graph,
            llm=_ReadingLLM(),
            sdmx=FakeSdmxClient(),
            response_cache=cache,
            materialise_graph=member_walk_reader(graph),
            record=record,
        )
        return [event async for event in events]

    records = [ResolveRecord(), ResolveRecord()]
    fresh, hit = [asyncio.run(run(record)) for record in records]
    assert [record.cache for record in records] == ["miss", "hit layer1"]
    kinds = [event.kind for event in fresh]
    at = kinds.index("route")
    assert at == 0
    assert kinds[at + 1] == "interpretation"
    assert [event.kind for event in hit][:2] == ["route", "response"]
    for events in (fresh, hit):
        (frame,) = [event for event in events if event.kind == "route"]
        (response,) = [event.response for event in events if event.kind == "response"]
        assert response.route is not None
        assert (response.route.mode, response.route.probability) == ("offer", None)
        assert (frame.mode, frame.probability) == ("offer", None)
        assert frame.trace_id == response.diagnostics.trace_id
        assert frame.model_dump(mode="json", exclude_none=True) == {
            "kind": "route",
            "target": "studio",
            "mode": "offer",
            "trace_id": frame.trace_id,
        }
    assert fresh[at].trace_id != hit[0].trace_id
