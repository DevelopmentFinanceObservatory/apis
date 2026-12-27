"""Legacy HTTP assertions retained for rollback."""

from dataclasses import replace

import pytest
from dfo_spec_kit import identity as identity_kit
from fastapi.testclient import TestClient

from dfo_apis.search.models.response import DeclinedAnswer, Resolution, Scope
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from search.engine.deps import SEARCH_DEPS_SLOT
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.events import ResponseEvent
from tests.apis.search.support._harness import EMPTY_SDMX, parse_sse
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_definition_rows import (
    _BODY,
    _SPEC_ID,
    _answer,
    _done,
    _identity,
    _resolution,
    _Writer,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver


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
    assert len(writes) == 1
    (row,) = writes[0][1].values()  # ty: ignore[unresolved-attribute]
    assert writes[0][1].keys() == {spec.spec_id}  # ty: ignore[unresolved-attribute]
    assert row.identity_version == spec.definition.identity.identity_version
    assert identity_kit.spec_id_from_value(row.definition) == spec.spec_id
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


@pytest.mark.parametrize("transport", ["buffered", "sse"])
def test_a_question_with_the_form_of_an_id_names_no_dataset(monkeypatch, transport):
    """A declined answer echoes its question. A question that is an unregistered `spec_` id is
    free text, so the answer is sent with no write and no read."""
    log: list[tuple[str, object]] = []
    declined = DeclinedAnswer(
        query_echo=make_query_echo(_SPEC_ID, extract_skipped=False),
        diagnostics=make_diagnostics("test-build", [], {}, 5),
        reason="out_of_scope",
        scope=Scope(),
    )

    async def _pipeline(*_args, **_kwargs):
        yield ResponseEvent(response=declined)
        yield _done()

    client = _client(monkeypatch, declined, _Writer(log))  # ty: ignore[invalid-argument-type]
    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    served = client.post("/api/search/resolve", json=_BODY, headers=headers)

    assert served.status_code == 200
    if transport == "buffered":
        assert served.json()["kind"] == "declined"
    else:
        assert [kind for kind, _ in parse_sse(served.text)].count("response") == 1
    assert log == []


def test_without_a_writer_the_answer_is_unchanged(monkeypatch, worked_example_response):
    response = _resolution(worked_example_response)
    served = _client(monkeypatch, response, None).post("/api/search/resolve", json=_BODY)
    assert served.status_code == 200
    assert served.json()["parts"][0]["spec"]["spec_id"] == response.parts[0].spec.spec_id  # ty: ignore[unresolved-attribute]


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
