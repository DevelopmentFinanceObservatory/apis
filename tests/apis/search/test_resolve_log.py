"""Pins the outcome fields of the one `resolve` log line `_log_resolve` writes per request."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import unicodedata
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from dataclasses import replace

import httpx
import pytest
from pydantic import SecretStr

from dfo_apis.search.models.outcomes import (
    CandidateSet,
    NoData,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.response import (
    RESOLVE_RESPONSE_ADAPTER,
    CandidatesPart,
    CatalogueAnswer,
    DeclinedAnswer,
    NoDataPart,
    Resolution,
    Scope,
    Unsupported,
    UnsupportedPart,
)
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.datacommons.graph.request_facets import RequestFacets, request_facets
from dfo_data_tools.platform.telemetry.request_metrics import INSTANCE_ID
from dfo_data_tools.platform.telemetry.trace import (
    reset_trace_id,
    set_trace_id,
)
from dfo_data_tools.platform.wire.caller import (
    UNRESOLVED_IDENTITY,
    DeliverySurface,
)
from search.engine.core import ResolveRecord, _log_resolve, resolve_events
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.events import (
    DoneEvent,
    DoneTelemetry,
    Event,
)
from search.engine.resolve_trace import TraceOutcome
from search.engine.response_cache_flow import CacheScope
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    materialise_double_from_obs,
    offline_resolve,
    resolve_log_lines,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_bound_trace_id",
)


_RAW_BODY = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}
_KEY = "query-key"
_TRACE_ID = "abc123"
_USAGE = {"input_tokens": 120, "output_tokens": 30, "cached_tokens": 0, "uncounted_calls": 1}
# The response echoes this word on every row, and the line must not.
_ECHOED_WORD = "fertility"
_MCP = DeliverySurface.mcp
_CALLER_KEY = "ip:" + "0" * 32
_TURN_ID = "tr_" + "0" * 16
_IDENTITY = replace(UNRESOLVED_IDENTITY, surface=_MCP, caller=_CALLER_KEY, mcp_client="claude-code")


@pytest.fixture
def _bound_trace_id() -> Iterator[None]:
    """Bind the id these tests read, so none stays bound for later tests in the worker."""
    token = set_trace_id(_TRACE_ID)
    yield
    reset_trace_id(token)


def _done(*, timed_out: bool = False, degraded_leg: bool = False) -> DoneEvent:
    return DoneEvent(
        elapsed_ms=5,
        timed_out=timed_out,
        degraded_leg=degraded_leg,
        trace_id="abc123",
        telemetry=DoneTelemetry(),
    )


def _logged(request: ResolveRequest, record: ResolveRecord) -> dict:
    """The JSON object of the one line `_log_resolve` writes for `record`."""
    with resolve_log_lines() as lines:
        _log_resolve(
            request,
            record,
            caller=None,
            transport="buffered",
            identity=_IDENTITY,
            trace=TraceOutcome.off,
        )
    [line] = lines
    return line


def _definite_part(worked_example: dict):
    response = RESOLVE_RESPONSE_ADAPTER.validate_python(worked_example)
    assert isinstance(response, Resolution)
    return response.parts[0]


_NO_DATA = NoDataPart(status="no_data", no_data=NoData(reason="entity_not_resolved"))
_UNSUPPORTED = UnsupportedPart(
    status="unsupported",
    unsupported=Unsupported(
        code="unit_request_unsupported", pointer="/identity", detail="per capita", definition={}
    ),
)


def _diagnostics():
    return make_diagnostics("test-build", [], {}, 5, llm_usage=_USAGE)


def _echo():
    return make_query_echo(f"{_ECHOED_WORD} rate in Kenya", extract_skipped=False)


def _candidates_part(specs: list) -> CandidatesPart:
    return CandidatesPart(
        status="candidates",
        candidates=CandidateSet(
            ordering="intent_rank", max_candidates=len(specs), specs=specs, truncated=False
        ),
    )


def _resolution(parts: list) -> Resolution:
    return Resolution(query_echo=_echo(), diagnostics=_diagnostics(), parts=parts)


def _hmac(text: str, *, key: str = _KEY) -> str:
    return hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()


_RAW = make_request(f"  {_ECHOED_WORD.title()} Rate in KENYA ")
_RAW_HMAC = _hmac(f"{_ECHOED_WORD} rate in kenya")
_PARSED = ResolveRequest(input=ParsedInput(parts=[ParsedPart(variable_text=_ECHOED_WORD)]))
_RESUBMIT = ResolveRequest(
    input=DatasetResubmitInput(
        entries=[
            ResubmitPlaceholderEntry(
                variable_text=_ECHOED_WORD, status="no_data", reason="variable_not_resolved"
            )
        ]
    )
)


def _row(
    id: str,
    family: str,
    outcome: str | None,
    *,
    part_statuses: tuple[str, ...] = (),
    no_data_reasons: tuple[str, ...] = (),
    unsupported_codes: tuple[str, ...] = (),
    done: DoneEvent | None = None,
    request: ResolveRequest = _RAW,
    key: str = _KEY,
    query_hmac: str | None = _RAW_HMAC,
):
    return pytest.param(
        family,
        outcome,
        list(part_statuses),
        list(no_data_reasons),
        list(unsupported_codes),
        done,
        request,
        key,
        query_hmac,
        id=id,
    )


@pytest.mark.parametrize(
    (
        "family",
        "outcome",
        "part_statuses",
        "no_data_reasons",
        "unsupported_codes",
        "done",
        "request_",
        "key",
        "query_hmac",
    ),
    [
        _row("definite", "definite", "definite", part_statuses=("definite",), done=_done()),
        _row("candidates", "candidates", "candidates", part_statuses=("candidates",)),
        _row(
            "mixed",
            "mixed",
            "mixed",
            part_statuses=("definite", "no_data", "unsupported"),
            no_data_reasons=("entity_not_resolved",),
            unsupported_codes=("unit_request_unsupported",),
        ),
        _row(
            "no_data",
            "no_data",
            "no_data",
            part_statuses=("no_data",),
            no_data_reasons=("entity_not_resolved",),
        ),
        _row(
            "degraded",
            "no_data",
            "no_data",
            part_statuses=("no_data",),
            no_data_reasons=("entity_not_resolved",),
            done=_done(degraded_leg=True),
        ),
        _row(
            "soft_timeout",
            "no_data",
            "no_data",
            part_statuses=("no_data",),
            no_data_reasons=("entity_not_resolved",),
            done=_done(timed_out=True),
        ),
        _row("declined", "declined", "declined"),
        _row("catalogue", "catalogue", "catalogue"),
        _row("no_response", "no_response", None),
        _row(
            "another_key",
            "no_response",
            None,
            key="another-key",
            query_hmac=_hmac(f"{_ECHOED_WORD} rate in kenya", key="another-key"),
        ),
        _row("no_key", "no_response", None, key="", query_hmac=None),
        _row("parsed_door", "no_response", None, request=_PARSED, query_hmac=None),
        _row("resubmit_door", "no_response", None, request=_RESUBMIT, query_hmac=None),
        _row(
            "inner_whitespace",
            "no_response",
            None,
            request=make_request("aid  to\tKenya"),
            query_hmac=_hmac("aid to kenya"),
        ),
        _row(
            "nbsp",
            "no_response",
            None,
            request=make_request("aid\u00a0to Kenya"),
            query_hmac=_hmac("aid to kenya"),
        ),
        _row(
            "nfd",
            "no_response",
            None,
            request=make_request(unicodedata.normalize("NFD", "Côte d'Ivoire")),
            query_hmac=_hmac("côte d'ivoire"),
        ),
    ],
)
def test_the_resolve_line_reports_the_outcome_of_each_answer_family(
    worked_example_response,
    family,
    outcome,
    part_statuses,
    no_data_reasons,
    unsupported_codes,
    done,
    request_,
    key,
    query_hmac,
    search_settings,
):
    search_settings(query_hmac_key=SecretStr(key))
    definite = _definite_part(worked_example_response)
    ranked = [definite.spec.model_copy(update={"spec_id": f"spec-{n}"}) for n in range(12)]
    response = {
        "definite": _resolution([definite]),
        "candidates": _resolution([_candidates_part(ranked)]),
        "mixed": _resolution([definite, _NO_DATA, _UNSUPPORTED]),
        "no_data": _resolution([_NO_DATA]),
        "declined": DeclinedAnswer(
            query_echo=_echo(),
            diagnostics=_diagnostics(),
            reason="out_of_scope",
            scope=Scope(),
        ),
        "catalogue": CatalogueAnswer(query_echo=_echo(), diagnostics=_diagnostics(), scope=Scope()),
        "no_response": None,
    }[family]
    record = ResolveRecord(response=response, done=done)

    logged = _logged(request_, record)

    assert logged["trace_id"] == _TRACE_ID
    assert logged["outcome"] == outcome
    assert logged["part_statuses"] == part_statuses
    assert logged["no_data_reasons"] == no_data_reasons
    assert logged["unsupported_codes"] == unsupported_codes
    assert logged["llm_usage"] == (_USAGE if response is not None else None)
    assert logged["error_code"] is None
    assert logged["timed_out"] == (done.timed_out if done is not None else None)
    assert logged["degraded_leg"] == (done.degraded_leg if done is not None else None)
    assert logged["query_hmac"] == query_hmac
    spec_ids = {
        "definite": [[definite.spec.spec_id]],
        "candidates": [[f"spec-{n}" for n in range(10)]],
        "mixed": [[definite.spec.spec_id], [], []],
        "no_data": [[]],
    }.get(family, [])
    assert logged["parts"] == [
        {"status": status, "spec_ids": ids}
        for status, ids in zip(part_statuses, spec_ids, strict=True)
    ]
    assert logged["surface"] == "mcp"
    assert logged["caller_key"] == _CALLER_KEY
    assert logged["mcp_client"] == "claude-code"
    assert logged["turn_id"] is None
    assert _ECHOED_WORD not in json.dumps(logged).casefold()
    bare_text = normalise_query(getattr(request_.input, "query", "")).casefold()
    assert hashlib.sha256(bare_text.encode()).hexdigest() not in json.dumps(logged)


_BOOM = RuntimeError("boom")
_NOT_RAN = EngineInputError("no such door", code="door_not_implemented", status=501)


def test_the_resolve_line_reports_the_sdmx_requests_and_processor_time_of_a_search():
    """A search whose preview reads SDMX logs every request its transport saw, the process's
    processor time, the searches beside it and the instance's id."""
    graph = FakeGraph()
    reader, sdmx = materialise_double_from_obs(
        {key: facets for key, facets in graph._obs.items() if key.endswith("|country/KEN")}
    )
    sent: list[httpx.Request] = []
    sdmx._client.event_hooks["request"].append(sent.append)
    record = ResolveRecord()
    request = ResolveRequest(
        input=RawTextInput(query="fertility rate in Kenya"),
        response_options=ResolveOptions(include_observations=True),
    )

    offline_resolve(
        request, graph=graph, materialise_graph=reader, materialise_sdmx=sdmx, record=record
    )
    logged = _logged(request, record)

    assert sent
    assert logged["sdmx_requests"] == len(sent)
    assert logged["sdmx_request_ms"] >= 0
    assert logged["process_cpu_ms"] > 0
    assert logged["other_searches"] == 0
    assert logged["instance_id"] == INSTANCE_ID


def _raising(exc: Exception) -> AsyncGenerator[Event]:
    async def stream():
        raise exc
        yield

    return stream()


def _empty() -> AsyncGenerator[Event]:
    async def stream():
        return
        yield

    return stream()


def _child_cancelled() -> AsyncGenerator[Event]:
    async def stream():
        raise asyncio.CancelledError
        yield

    return stream()


async def _collect(body: AsyncIterator[str]) -> list[str]:
    return [frame async for frame in body]


def test_a_stream_closed_at_a_yield_closes_the_pipeline_first(monkeypatch):
    """A consumer's close runs the pipeline's `finally` before the stream's own cleanup, and
    is no ending of the request."""
    closed: list[str] = []

    async def _pipeline(*_args, record, **_kwargs):
        try:
            yield _done()
        finally:
            record.cache = "miss"
            closed.append("pipeline")

    class _ClosingGraph(FakeGraph):
        def close(self):
            closed.append("graph")

    class _OwnGraph:
        @staticmethod
        def from_search_settings(*_args, **_kwargs):
            return _ClosingGraph()

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    monkeypatch.setattr("search.engine.core.LiveGraphClient", _OwnGraph)
    record = ResolveRecord()

    async def _run() -> None:
        stream = resolve_events(
            make_request("q"),
            identity_version="spec1",
            resolver=make_resolver(FakeGraph()),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            record=record,
        )
        await anext(stream)
        await stream.aclose()

    asyncio.run(_run())

    assert closed == ["pipeline", "graph"]
    assert (record.cache, record.error_code) == ("miss", None)


@pytest.mark.parametrize("ending", ["drained", "closed", "cancelled", "raised"])
def test_each_request_keeps_its_own_facets_until_it_ends(monkeypatch, ending):
    """Two requests open at once each find their own record in their worker threads. A record
    holds nothing once its request has ended and takes nothing from a read that outlives it."""
    pair = ("sv/A", "country/KEN")
    opened: list[RequestFacets] = []
    found: list[bool] = []

    async def _pipeline(*_args, **_kwargs):
        kept = await asyncio.to_thread(request_facets)
        assert kept is not None
        facets: list = []
        kept.keep("scope", {pair: facets})
        opened.append(kept)
        while len(opened) < 2:
            await asyncio.sleep(0)
        same = await asyncio.to_thread(request_facets) is kept
        found.append(same and kept.get("scope", pair) is facets)
        yield _done()
        if ending == "cancelled":
            await asyncio.Event().wait()
        if ending == "raised":
            raise RuntimeError("the pipeline failed")

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    graph = FakeGraph()

    async def _request() -> None:
        stream = resolve_events(
            make_request("q"),
            identity_version="spec1",
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
        await anext(stream)
        if ending == "closed":
            await stream.aclose()
            return
        async for _event in stream:
            pass

    async def _run() -> list[BaseException | None]:
        requests = [asyncio.create_task(_request()) for _ in range(2)]
        if ending == "cancelled":
            while len(found) < 2 and not any(request.done() for request in requests):
                await asyncio.sleep(0)
            for request in requests:
                request.cancel()
        async with asyncio.timeout(10):
            return await asyncio.gather(*requests, return_exceptions=True)

    outcomes = asyncio.run(_run())

    raised = {"cancelled": asyncio.CancelledError, "raised": RuntimeError}.get(ending, type(None))
    assert [type(outcome) for outcome in outcomes] == [raised, raised]
    assert found == [True, True]
    for kept in opened:
        assert kept.held_bytes == 0
        kept.keep("scope", {pair: []})
        assert kept.get("scope", pair) is None


def test_a_request_cancelled_in_the_cache_lookup_reports_its_cache(monkeypatch, search_settings):
    search_settings(response_cache_enabled=True)
    in_lookup = asyncio.Event()

    async def _stalled_lookup(self, query, *, reader):
        in_lookup.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(CacheScope, "lookup_raw", _stalled_lookup)
    graph = FakeGraph()
    record = ResolveRecord()

    async def _drain() -> None:
        async for _event in resolve_events(
            make_request("q"),
            identity_version="spec1",
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            response_cache=ResponseCache(),
            record=record,
        ):
            pass

    async def _run() -> None:
        request = asyncio.create_task(_drain())
        await in_lookup.wait()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)

    asyncio.run(_run())

    assert record.cache == "miss"
