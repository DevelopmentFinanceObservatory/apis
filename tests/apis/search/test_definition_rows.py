"""Search stores a definition row for every dataset an answer names before it sends the answer
(`search.engine.definition_rows`)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER, Resolution
from dfo_apis.stores.database import definition_rows as definition_rows_store
from dfo_apis.stores.database.definition_rows import DefinitionRow, DefinitionRows
from search.engine.app import _definition_rows
from search.engine.definition_rows import definitions_first
from search.engine.deps import SEARCH_DEPS_SLOT
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.events import DoneEvent, DoneTelemetry, ResponseEvent, SentenceEvent
from tests.apis.search.support._harness import EMPTY_SDMX, parse_sse
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

_BODY = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}


class _Writer:
    def __init__(self, log: list[tuple[str, object]], *, fails: bool = False) -> None:
        self.log = log
        self.fails = fails

    async def write(self, rows: Mapping[str, DefinitionRow]) -> None:
        self.log.append(("write", dict(rows)))
        if self.fails:
            raise ConnectionError("store down")


_SPEC_ID = "spec_" + "1" * 32


def _resolution(worked_example: dict) -> Resolution:
    """The worked example, its Spec under a `spec_` id."""
    named = json.dumps(worked_example).replace(
        "df-flow:ODAGrants:DAC/Health:country/ETH:2015:", _SPEC_ID
    )
    response = RESOLVE_RESPONSE_ADAPTER.validate_json(named)
    assert isinstance(response, Resolution)
    return Resolution(
        query_echo=make_query_echo("fertility rate in Kenya", extract_skipped=False),
        diagnostics=make_diagnostics("test-build", [], {}, 5),
        parts=response.parts,
    )


def _answer(response: Resolution) -> list[SentenceEvent | ResponseEvent]:
    """The part's sentence, which names the Spec without its definition, then the response."""
    sentence = SentenceEvent(variable_index=0, spec_id=_SPEC_ID, sentence_plan=[], slots=[])
    return [sentence, ResponseEvent(response=response)]


def _done() -> DoneEvent:
    return DoneEvent(
        elapsed_ms=5, timed_out=False, degraded_leg=False, trace_id="t", telemetry=DoneTelemetry()
    )


def _client(monkeypatch, response: Resolution, writer: _Writer | None) -> TestClient:
    async def _pipeline(*_args, **_kwargs):
        for event in _answer(response):
            yield event
        yield _done()

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    graph = FakeGraph()
    app = search_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=EMPTY_SDMX)
    deps = getattr(app.state, SEARCH_DEPS_SLOT.name)
    SEARCH_DEPS_SLOT.set(app, replace(deps, definition_rows=writer))
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("transport", ["buffered", "sse"])
def test_each_named_dataset_is_stored_once_before_any_event_names_it(
    monkeypatch, worked_example_response, transport
):
    response = _resolution(worked_example_response)
    spec = response.parts[0].spec  # ty: ignore[unresolved-attribute]
    log: list[tuple[str, object]] = []
    writer = _Writer(log)

    async def _pipeline(*_args, **_kwargs):
        for event in _answer(response):
            log.append(("emitted", event.kind))
            yield event
        yield _done()

    client = _client(monkeypatch, response, writer)
    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    served = client.post("/api/search/resolve", json=_BODY, headers=headers)

    assert served.status_code == 200
    writes = [entry for entry in log if entry[0] == "write"]
    assert writes == [
        (
            "write",
            {
                spec.spec_id: DefinitionRow(
                    identity_version=spec.definition.identity.identity_version,
                    definition=spec.definition.identity.model_dump(mode="json", exclude_none=True),
                )
            },
        )
    ]
    # Both answer events were produced before the write, and none was sent before it.
    assert [entry[0] for entry in log] == ["emitted", "emitted", "write"]
    if transport == "sse":
        kinds = [kind for kind, _ in parse_sse(served.text)]
        assert kinds.index("sentence") < kinds.index("response")


@pytest.mark.parametrize("transport", ["buffered", "sse"])
def test_a_failed_write_withholds_the_answer_as_a_retryable_503(
    monkeypatch, worked_example_response, transport
):
    response = _resolution(worked_example_response)
    client = _client(monkeypatch, response, _Writer([], fails=True))
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    served = client.post("/api/search/resolve", json=_BODY, headers=headers)

    if transport == "buffered":
        assert served.status_code == 503
        problem = served.json()
    else:
        events = parse_sse(served.text)
        assert [kind for kind, _ in events if kind in {"sentence", "response"}] == []
        problem = events[-1][1]
    assert (problem["code"], problem["retryable"]) == ("service_unavailable", True)


def test_without_a_writer_the_answer_is_unchanged(monkeypatch, worked_example_response):
    response = _resolution(worked_example_response)
    served = _client(monkeypatch, response, None).post("/api/search/resolve", json=_BODY)
    assert served.status_code == 200
    assert served.json()["parts"][0]["spec"]["spec_id"] == response.parts[0].spec.spec_id  # ty: ignore[unresolved-attribute]


def test_the_writer_exists_only_while_the_setting_is_on(monkeypatch):
    async def built() -> DefinitionRows | None:
        async with AsyncExitStack() as owned:
            return _definition_rows(owned)

    monkeypatch.delenv("DFO_V2_DEFINITION_ROWS", raising=False)
    assert asyncio.run(built()) is None
    monkeypatch.setenv("DFO_V2_DEFINITION_ROWS", "true")
    assert isinstance(asyncio.run(built()), DefinitionRows)


class _Named:
    """An event whose dump is `body`."""

    def __init__(self, body: dict) -> None:
        self.body = body

    def model_dump(self, **_kwargs) -> dict:
        return self.body


def test_an_id_named_before_its_definition_is_stored_when_the_definition_arrives():
    identity = {"identity_version": 2, "shape": {"variable": "X"}}
    log: list[tuple[str, object]] = []

    async def events():
        yield _Named({"part": _SPEC_ID})
        yield _Named({"spec": {"spec_id": _SPEC_ID, "identity": identity}})

    async def drain() -> None:
        async for _ in definitions_first(events(), _Writer(log)):
            pass

    asyncio.run(drain())

    assert log == [("write", {_SPEC_ID: DefinitionRow(identity_version=2, definition=identity)})]


def test_concurrent_first_writes_borrow_the_shared_pool_once(monkeypatch):
    borrows: list[object] = []

    def borrow() -> object:
        time.sleep(0.05)
        borrows.append(object())
        return borrows[-1]

    class _Store:
        def __init__(self, connections: object) -> None:
            self.connections = connections

        def transaction(self):
            return nullcontext(None)

    monkeypatch.setattr(definition_rows_store, "shared_pool", borrow)
    monkeypatch.setattr(definition_rows_store, "LiveDatasetStore", _Store)
    monkeypatch.setattr(definition_rows_store, "write_definition_rows", lambda tx, rows: None)
    writer = DefinitionRows()

    async def write_twice() -> None:
        await asyncio.gather(writer.write({}), writer.write({}))

    asyncio.run(write_twice())

    assert len(borrows) == 1
