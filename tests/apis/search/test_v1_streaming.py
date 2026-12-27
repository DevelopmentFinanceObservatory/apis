"""Tests SSE deadlines, branch failures, terminal errors, cancellation, and trailing tasks.

Generator tests patch extraction and variable resolution; route tests use FastAPI's test client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

import search.engine.v1.routes as v1_routes
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    Shape,
    SlotKey,
)
from dfo_apis.search.runtime.errors import (
    ENGINE_INFRA_ERROR_EVENT,
    EngineInputError,
    GraphInfraError,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec
from search.engine.region.state import EngineOptions
from search.engine.v1.routes import _ENVELOPE, classify_search_exception
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    DEADLINE_TIMEOUT_S,
    frozen_monotonic_clock,
)
from tests.apis.search.support._reading import HEALTH_ODA, ReadingLLM, patch_reading, target
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_streaming import (
    _no_data_region,
    _parse_sse,
    _reading_with_entities,
    _slow_resolver_resolve,
)
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# Soft-deadline partials
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-branch failure isolation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Sanitized terminal error (route layer)
# ---------------------------------------------------------------------------


def test_sse_terminal_error_is_sanitized(monkeypatch):
    """The route emits one sanitized error event for a pipeline failure."""
    raw_message = "INTERNAL_HOST_1.2.3.4 connection refused"

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise RuntimeError(raw_message)
        yield  # pragma: no cover — makes this a generator function

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["error"], f"Expected only an error event, got {event_types}"

    detail = frames[0][1]["detail"]
    assert detail == "Internal error"
    assert frames[0][1]["code"] == "internal_error"
    assert raw_message not in detail, "Raw exception text must NOT appear in the SSE error"


def test_sse_terminal_error_carries_engine_input_error_code(monkeypatch):
    """The SSE error event preserves an `EngineInputError` code."""

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise EngineInputError("posted shape does not match its members", code="shape_mismatch")
        yield  # pragma: no cover — makes this a generator function

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "a resubmitted identity",
                        "identity": {
                            "shape": {"kind": "statvar_schema", "population_type": "some_shape"},
                            "slots": [],
                            "entities": {},
                            "requested_window": {"kind": "all"},
                        },
                    }
                ],
            }
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["error"]

    payload = frames[0][1]
    # A coded refusal serves the message its raise site wrote. The generic "Bad request"
    # is reserved for a code-less (routing-failure) raise.
    assert payload["detail"] == "posted shape does not match its members"
    assert payload["code"] == "shape_mismatch"


def test_sse_terminal_error_survives_a_classify_that_itself_raises(monkeypatch, caplog):
    """A classification failure still produces a terminal error event."""

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise RuntimeError("pipeline failure")
        yield  # pragma: no cover — makes this a generator function

    def _broken_classify(exc: BaseException) -> ProblemSpec | None:
        raise ValueError("classify itself is broken")

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)
    monkeypatch.setattr("search.engine.v1.routes.classify_search_exception", _broken_classify)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    with caplog.at_level(logging.ERROR, logger="search.engine.app"):
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "test"}},
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    assert [ev for ev, _ in frames] == ["error"], frames

    payload = frames[0][1]
    assert payload["status"] == 500
    assert payload["code"] == "internal_error"
    assert "classify itself is broken" not in resp.text
    assert "classifying" in caplog.text
    assert "RuntimeError" in caplog.text


def test_sse_terminal_error_survives_a_classify_returning_an_unregistered_code(monkeypatch, caplog):
    """When classify_search_exception returns a code absent from the search
    surface's own catalogue, the terminal event must fall back to the
    platform's own internal_error rather than writing the bogus code onto
    the wire.
    """

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise RuntimeError("pipeline failure")
        yield  # pragma: no cover — makes this a generator function

    def _bogus_classify(exc: BaseException) -> ProblemSpec | None:
        return ProblemSpec(status=409, code="not_a_real_code", retryable=False)

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)
    monkeypatch.setattr("search.engine.v1.routes.classify_search_exception", _bogus_classify)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    with caplog.at_level(logging.ERROR, logger="search.engine.app"):
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "test"}},
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    assert [ev for ev, _ in frames] == ["error"], frames

    payload = frames[0][1]
    assert payload["status"] == 500
    assert payload["code"] == "internal_error"
    assert "not_a_real_code" not in resp.text
    assert "classifying" in caplog.text


@pytest.mark.parametrize(
    "exc",
    [
        EngineInputError("posted shape does not match its members", code="shape_mismatch"),
        EngineInputError("unknown shape_id"),
        EngineInputError(
            "the posted unit has no declared recipe",
            code="recipe_not_declared",
            status=422,
            pointer="/input/facets/unit",
            cause=Cause(code="nominal_undeclared", entities=["StatVarX"], truncated=False),
        ),
        GraphInfraError("simulated upstream failure", upstream_status=404),
        GraphInfraError("simulated transient failure"),
        TimeoutError(),
        RuntimeError("simulated unclassified failure"),
        RequestValidationError(
            errors=[
                {
                    "type": "literal_error",
                    "loc": ("body", "schema_version"),
                    "msg": "Input should be 'spec1'",
                    "input": "spec2",
                }
            ],
            body={"schema_version": "spec2"},
        ),
    ],
    ids=[
        "engine_input_error_with_code",
        "engine_input_error_without_code",
        "dataset_resubmit_unit_refusal",
        "engine_infra_error_upstream_4xx",
        "engine_infra_error_no_upstream_status",
        "timeout",
        "unclassified",
        "request_validation_error_schema_version",
    ],
)
def test_sse_terminal_error_matches_the_json_paths_envelope_render(monkeypatch, exc):
    """The SSE terminal error event's own problem fields must equal what
    `Envelope.render` produces for the identical classification -- the
    structural counterpart to the identity test above, which only proves the
    two paths call the same function object, not that they agree on the
    wire body it produces.
    """

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise exc
        yield  # pragma: no cover — makes this a generator function

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    assert [ev for ev, _ in frames] == ["error"]
    sse_payload = frames[0][1]

    spec = classify_search_exception(exc) or refusal.classify_default(exc)
    expected = json.loads(bytes(_ENVELOPE.render(spec).body))

    for field in (
        "status",
        "code",
        "detail",
        "pointer",
        "alternatives",
        "truncated",
        "retryable",
        "issues",
        "cause",
        "constraint_id",
        "ceiling_kind",
        "count",
        "cap",
    ):
        assert sse_payload.get(field) == expected.get(field), field
    if getattr(exc, "cause", None) is not None:
        assert sse_payload["cause"]["code"] == exc.cause.code


@pytest.mark.parametrize(
    "headers", [{}, {"Accept": "text/event-stream"}], ids=["json", "event_stream"]
)
def test_engine_infra_error_line_carries_its_event_on_both_paths(monkeypatch, caplog, headers):
    """The JSON route and the stream log an `EngineInfraError` on different loggers, the
    JSON one prefixed with the surface name, and both lines carry the `event` field the apis
    stack's `search_engine_infra_error` log metric matches."""

    async def _raising_stream(request, *, graph=None, llm=None, **_kwargs):
        raise GraphInfraError("simulated transient failure")
        yield  # pragma: no cover — makes this a generator function

    async def _raising_resolve(*_args, **_kwargs):
        raise GraphInfraError("simulated transient failure")

    monkeypatch.setattr("search.engine.v1.routes.resolve_events", _raising_stream)
    monkeypatch.setattr("search.engine.v1.routes.resolve_async", _raising_resolve)

    client = TestClient(_fake_app(), raise_server_exceptions=False)
    with caplog.at_level(logging.ERROR):
        client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "test"}},
            headers=headers,
        )
    events = [
        getattr(r, JSON_FIELDS_ATTR, {}).get("event")
        for r in caplog.records
        if r.levelno == logging.ERROR
    ]
    assert events.count(ENGINE_INFRA_ERROR_EVENT) == 1, events


def test_sse_exactly_one_terminal_event_on_success():
    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "health ODA grants from USA to Ethiopia"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    terminals = [ev for ev, _ in frames if ev in ("done", "error")]
    assert terminals == ["done"]


# ---------------------------------------------------------------------------
# Disconnect cancels fan-out; no orphaned tasks
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Same-shape collapse: reconciled observations tasks, no orphaned probe
# ---------------------------------------------------------------------------

_WHERE_PROP = "whereProp"
_WHERE_KEY = SlotKey(
    axis="where",
    property=GraphRef(ref=_WHERE_PROP, label=_WHERE_PROP),
    label=_WHERE_PROP,
)

_SAME_SHAPE = Shape(
    shape_id="Person/count/",
    label="Test",
    population_type=GraphRef(ref="Person", label="Person"),
    measured_property=GraphRef(ref="count", label="count"),
    stat_type=GraphRef(ref="measuredValue", label="measuredValue"),
    measurement_qualifier=None,
    measurement_denominator=None,
    slot_keys=[_WHERE_KEY],
    member_count=1,
)


# ---------------------------------------------------------------------------
# Same-shape collapse: place_options relaunched under the merged spec_id only
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Trailing enrichment awaits observations and slot-option tasks. Graph errors degrade one task;
# other exceptions fail the stream.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Extract and resubmit stages enforce the shared deadline before fan-out.
# ---------------------------------------------------------------------------


def test_extract_deadline_exceeded_yields_sse_terminal_error(monkeypatch, search_settings):
    """A slow extract call ends the SSE request with a classified timeout."""
    search_settings(request_timeout_s=0.02)

    async def _slow_reading(query: str) -> dict:
        await asyncio.sleep(10)
        return target(measures=["x"])  # pragma: no cover

    patch_reading(monkeypatch, _slow_reading)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test extract deadline"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["error"], f"Expected only an error event, got {event_types}"
    assert frames[0][1]["detail"] == "Request timed out"


def test_resubmit_deadline_exceeded_yields_sse_terminal_error(monkeypatch, search_settings):
    """A resubmit call slower than both its deadlines ends the SSE request with a classified
    timeout."""
    search_settings(request_timeout_s=0.02, resubmit_full_read_timeout_s=0.02)

    def _slow_resolve_spec_resubmit(
        *,
        identity_version,
        inp,
        graph,
        sdmx,
        coverage=None,
        options: EngineOptions | None = None,
        full_read_deadline: float | None = None,
        frame=None,
    ):
        time.sleep(0.3)
        return _no_data_region("test var")  # pragma: no cover -- deadline fires first

    monkeypatch.setattr(
        "search.engine.entry.dataset_resubmit.resolve_spec_resubmit", _slow_resolve_spec_resubmit
    )

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "a resubmitted identity",
                        "identity": {
                            "shape": {"kind": "statvar_schema", "population_type": "test_shape"},
                            "slots": [],
                            "entities": {},
                            "requested_window": {"kind": "all"},
                        },
                    }
                ],
            }
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["error"], f"Expected only an error event, got {event_types}"
    assert frames[0][1]["detail"] == "Request timed out"


def test_extract_deadline_exceeded_returns_504_on_buffered_path(monkeypatch, search_settings):
    """A slow extract call returns HTTP 504 on the buffered path."""
    search_settings(request_timeout_s=0.02)

    async def _slow_reading(query: str) -> dict:
        await asyncio.sleep(10)
        return target(measures=["x"])  # pragma: no cover

    patch_reading(monkeypatch, _slow_reading)

    app = _fake_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test extract deadline buffered"}},
    )
    assert resp.status_code == 504
    body = resp.json()
    assert body["detail"] == "Request timed out"
    assert body["code"] == "timeout"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"kind": "raw_text", "query": "a slow question"}, 504),
        (
            {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "placeholder",
                        "variable_text": "a slow part",
                        "status": "no_data",
                        "reason": "no_observations",
                    }
                ],
            },
            200,
        ),
    ],
    ids=["raw_text", "dataset_resubmit"],
)
def test_the_buffered_hard_bound_allows_a_resubmit_its_full_read(
    monkeypatch, search_settings, body, status
):
    """The buffered path's hard cap is `request_timeout_s` plus `finalise_grace_s`, and at least
    `resubmit_full_read_timeout_s` for a dataset_resubmit, whose member walk may run its full
    read past the first."""
    search_settings(request_timeout_s=0.05, finalise_grace_s=0.05, resubmit_full_read_timeout_s=5)
    real = v1_routes.resolve_async

    async def _slow_resolve_async(*args, **kwargs):
        await asyncio.sleep(0.2)
        return await real(*args, **kwargs)

    monkeypatch.setattr(v1_routes, "resolve_async", _slow_resolve_async)
    client = TestClient(_fake_app(), raise_server_exceptions=False)

    resp = client.post("/api/search/resolve", json={"input": body})

    assert resp.status_code == status, resp.text


def test_parsed_door_entity_pre_resolution_deadline_exceeded_yields_sse_terminal_error(
    monkeypatch, search_settings
):
    """A parsed-door pre-resolution timeout follows its `interpretation` event. The frozen clock
    keeps the request from reaching the deadline before the stand-in resolver starts."""
    frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=0.02, finalise_grace_s=DEADLINE_TIMEOUT_S)

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    app = _fake_app(graph=fake_graph)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [
                    {"variable_text": "v0", "entities": [{"text": "E0"}]},
                    {"variable_text": "v1", "entities": [{"text": "E1"}]},
                ],
            }
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["interpretation", "error"], event_types
    assert frames[-1][1]["detail"] == "Request timed out"


def test_parsed_door_entity_pre_resolution_deadline_exceeded_returns_504_on_buffered_path(
    monkeypatch, search_settings
):
    """A parsed-door pre-resolution timeout returns HTTP 504 when buffered."""
    search_settings(request_timeout_s=0.02)

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    app = _fake_app(graph=fake_graph)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [
                    {"variable_text": "v0", "entities": [{"text": "E0"}]},
                    {"variable_text": "v1", "entities": [{"text": "E1"}]},
                ],
            }
        },
    )
    assert resp.status_code == 504
    body = resp.json()
    assert body["detail"] == "Request timed out"
    assert body["code"] == "timeout"


def test_raw_text_entity_pre_resolution_deadline_exceeded_yields_sse_terminal_error(
    monkeypatch, search_settings
):
    """A raw-text pre-resolution timeout follows its extract and interpretation events. The
    frozen clock keeps the request from reaching the deadline before the stand-in resolver
    starts."""
    frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=0.02, finalise_grace_s=DEADLINE_TIMEOUT_S)
    patch_reading(
        monkeypatch,
        _reading_with_entities(["v0", "v1"], ["E0", "E1"]),
    )

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    app = _fake_app(graph=fake_graph)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test raw_text entity deadline"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["step", "interpretation", "error"], event_types
    assert frames[-1][1]["detail"] == "Request timed out"


def test_raw_text_entity_pre_resolution_deadline_exceeded_returns_504_on_buffered_path(
    monkeypatch, search_settings
):
    """A raw-text pre-resolution timeout returns HTTP 504 when buffered."""
    search_settings(request_timeout_s=0.02)
    patch_reading(
        monkeypatch,
        _reading_with_entities(["v0", "v1"], ["E0", "E1"]),
    )

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    app = _fake_app(graph=fake_graph)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "test raw_text entity deadline buffered"}},
    )
    assert resp.status_code == 504
    body = resp.json()
    assert body["detail"] == "Request timed out"
    assert body["code"] == "timeout"


# ---------------------------------------------------------------------------
# Request-level step events (extract, ahead of the per-variable fan-out)
# ---------------------------------------------------------------------------


def test_the_interpretation_event_restates_a_trailing_span_as_its_calendar_years(
    monkeypatch, search_settings
):
    """ "The last five years" in a parsed part reaches the `interpretation` event as the
    calendar years its words cover, with no count of newest years, the event's wire shape."""
    frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=0.02, finalise_grace_s=DEADLINE_TIMEOUT_S)
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )
    monkeypatch.setattr("search.engine.entry.parsed.current_year", lambda: 2026)
    client = TestClient(_fake_app(graph=FakeGraph()), raise_server_exceptions=False)

    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [
                    {
                        "variable_text": "v0",
                        "entities": [{"text": "E0"}],
                        "time_text": "the last five years",
                    }
                ],
            }
        },
        headers={"Accept": "text/event-stream"},
    )

    (interpretation,) = [data for ev, data in _parse_sse(resp.text) if ev == "interpretation"]
    assert interpretation["dates"] == [{"kind": "range", "start": "2022", "end": "2026"}]


def _fake_app(*, graph=None, llm=None, sdmx=None, resolver=None):
    """Build an offline app; defaults support the data-bearing health ODA query."""
    _graph = graph if graph is not None else FakeGraph()
    return search_app(
        graph=_graph,
        resolver=resolver if resolver is not None else make_resolver(_graph),
        llm=llm if llm is not None else ReadingLLM(HEALTH_ODA),
        sdmx=sdmx if sdmx is not None else FakeSdmxClient(),
    )
