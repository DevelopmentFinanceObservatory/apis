"""Search stores a definition row for every dataset an answer names before it sends the answer
(`search.engine.definition_rows`)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Collection, Mapping
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
    WholeRequest,
)
from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER, Resolution
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database import definition_rows as definition_rows_store
from dfo_apis.stores.database.definition_rows import DefinitionRow, DefinitionRows
from search.engine.app import _definition_rows
from search.engine.definition_rows import named_ids
from search.engine.deps import SEARCH_DEPS_SLOT
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.events import DoneEvent, DoneTelemetry, ResponseEvent, SentenceEvent
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.support._harness import EMPTY_SDMX, offline_resolve, parse_sse
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

_BODY = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}


class _Writer:
    """A store holding the definitions of `known`; `fails` names the call that raises."""

    def __init__(
        self,
        log: list[tuple[str, object]],
        *,
        fails: str | None = None,
        known: frozenset[str] = frozenset(),
    ) -> None:
        self.log = log
        self.fails = fails
        self.known = known

    async def write(self, rows: Mapping[str, DefinitionRow]) -> None:
        self.log.append(("write", dict(rows)))
        if self.fails == "write":
            raise ConnectionError("store down")

    async def confirm(self, dataset_ids: Collection[str]) -> set[str]:
        self.log.append(("confirm", set(dataset_ids)))
        if self.fails == "confirm":
            raise ConnectionError("store down")
        return set(dataset_ids) & self.known


_SPEC_ID = "spec_" + "1" * 32


def _identity(worked_example: dict) -> BaseIdentity:
    return _resolution(worked_example).parts[0].spec.definition.identity  # ty: ignore[unresolved-attribute]


def _resolution(worked_example: dict, spec_id: str = _SPEC_ID) -> Resolution:
    """The worked example, its Spec under `spec_id`."""
    named = json.dumps(worked_example).replace(
        "df-flow:ODAGrants:DAC/Health:country/ETH:2015:", spec_id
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
    spec_id = response.parts[0].spec.spec_id  # ty: ignore[unresolved-attribute]
    sentence = SentenceEvent(variable_index=0, spec_id=spec_id, sentence_plan=[], slots=[])
    return [sentence, ResponseEvent(response=response)]


def _done() -> DoneEvent:
    return DoneEvent(
        elapsed_ms=5, timed_out=False, degraded_leg=False, trace_id="t", telemetry=DoneTelemetry()
    )


def _client(
    monkeypatch, response: Resolution, writer: _Writer | None, *, mints: BaseIdentity | None = None
) -> TestClient:
    """The app answering `response`, its pipeline minting the id of `mints` first."""

    async def _pipeline(*_args, **_kwargs):
        if mints is not None:
            identity_spec_id(mints)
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
    identity = _identity(worked_example_response)
    response = _resolution(worked_example_response, identity_spec_id(identity))
    spec = response.parts[0].spec  # ty: ignore[unresolved-attribute]
    log: list[tuple[str, object]] = []
    writer = _Writer(log)

    async def _pipeline(*_args, **_kwargs):
        identity_spec_id(identity)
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
@pytest.mark.parametrize(
    ("minted", "fails"),
    [(True, "write"), (False, "confirm"), (False, None)],
    ids=["failed_write", "failed_confirm", "unknown_id"],
)
def test_an_unstored_definition_withholds_the_answer_as_a_retryable_503(
    monkeypatch, worked_example_response, transport, minted, fails
):
    """A failed write of a minted id, a failed read of an id the run did not mint, and an id
    the run did not mint that the store does not know each end the request before any event
    naming the id is sent."""
    identity = _identity(worked_example_response)
    spec_id = identity_spec_id(identity) if minted else _SPEC_ID
    response = _resolution(worked_example_response, spec_id)
    client = _client(
        monkeypatch, response, _Writer([], fails=fails), mints=identity if minted else None
    )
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


def test_an_id_the_run_did_not_mint_is_sent_once_the_store_confirms_it(
    monkeypatch, worked_example_response
):
    """An answer replayed from a cache mints nothing; a stored id passes one read and no
    write."""
    log: list[tuple[str, object]] = []
    response = _resolution(worked_example_response)
    writer = _Writer(log, known=frozenset({_SPEC_ID}))

    served = _client(monkeypatch, response, writer).post("/api/search/resolve", json=_BODY)

    assert served.status_code == 200
    assert log == [("confirm", {_SPEC_ID})]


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


def test_the_part_of_a_derived_whole_is_stored_from_its_mint(monkeypatch):
    """France's provider whole names its part in `PartScope.derived.part`, an id no event
    gives a definition for. The compile that mints it hands its definition to the run, so
    every id the answer names is written, each under the definition that hashes to it, and
    none needs the store's read."""
    dac2a.patched_coverage(monkeypatch, dac2a._AT_DEVELOPING)
    part = dac2a._france_answer(None)
    held = {**dac2a._AT_DEVELOPING, (dac2a.DAC2A_MEMBER, dac2a.FRA, dac2a.ALL_RECIPIENTS): 500}
    dac2a.patched_coverage(monkeypatch, held)
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    log: list[tuple[str, object]] = []

    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(
                entries=[
                    ResubmitIdentityEntry(
                        variable_text=dac2a.VARIABLE,
                        identity=choices.base.identity,
                        scope_entries=choices.entries,
                        whole=WholeRequest(axis="provider"),
                    )
                ]
            )
        ),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(held),
        definition_rows=_Writer(log),
    )

    scope = dac2a.definite_part(response).spec.resolved.scope_choices
    assert scope is not None and scope.derived is not None
    written: dict[str, DefinitionRow] = {}
    for kind, rows in log:
        assert kind == "write"
        written |= rows  # ty: ignore[unsupported-operator]
    assert scope.derived.part.spec_id in written
    assert named_ids(response.model_dump(mode="json")) <= written.keys()
    for spec_id, row in written.items():
        assert identity_spec_id(BaseIdentity.model_validate(row.definition)) == spec_id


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
