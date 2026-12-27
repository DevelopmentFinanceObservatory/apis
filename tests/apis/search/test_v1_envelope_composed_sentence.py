"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.test_envelope_composed_sentence as shared
from dfo_apis.search.models.request import ResubmitIdentityEntry
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from tests.apis.search.support._axis_doubles import (
    TOTAL_POPULATION_INDIA_FAMILY,
    axis_confirming_reader,
)
from tests.apis.search.support._binders import BIRTH_RATE_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    member_walk_reader,
    offline_resolve,
    with_member_arcs,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_envelope_composed_sentence import (
    _ETHIOPIA_RENDERED_SENTENCE,
    _ETHIOPIA_REQUEST,
    _FERTILITY_BRAZIL_RENDERED_SENTENCE,
    _FERTILITY_BRAZIL_REQUEST,
    _gdp_resubmit_request,
    _india_gdp_identity_entry,
    _parse_sse,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark
_scripted_readings = shared._scripted_readings


def test_resubmit_envelope_sentence():
    """Checks the resubmit sentence path."""
    client = _client(walk=True)
    resp = client.post("/api/search/resolve", json=_gdp_resubmit_request())
    assert resp.status_code == 200
    assert resp.json()["status"] == "definite"
    _assert_envelope_sentence(client, _gdp_resubmit_request())


def test_a_query_asking_no_statistic_is_declined_on_both_transports():
    """The recorded reading of "asdf qwerty" asks no statistic (out_of_scope), so the
    buffered and SSE responses both decline it as out of scope."""
    client = _client()
    request = {"input": {"kind": "raw_text", "query": "asdf qwerty"}}
    buffered = client.post("/api/search/resolve", json=request)
    sse = client.post("/api/search/resolve", json=request, headers={"Accept": "text/event-stream"})
    assert (buffered.status_code, sse.status_code) == (200, 200)
    sse_response = next(d for ev, d in _parse_sse(sse.text) if ev == "response")["response"]
    for body in (buffered.json(), sse_response):
        assert (body["kind"], body["reason"]) == ("declined", "out_of_scope")


def test_ethiopia_population_and_birth_rate_composed_sentence_buffered():
    """Issue #598: an unresolved sibling keeps both parts' sentences separate and unhoisted."""
    client = _client(llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES))
    resp = client.post("/api/search/resolve", json=_ETHIOPIA_REQUEST)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "mixed"
    assert [p["status"] for p in body["parts"]] == ["definite", "candidates"]
    assert body["rendered_sentence"] == _ETHIOPIA_RENDERED_SENTENCE
    assert "(" not in body["rendered_sentence"] and ")" not in body["rendered_sentence"]

    plan = body["sentence_plan"]
    population_head = next(
        t for t in plan if t["kind"] == "slot" and t["text"] == "total population"
    )
    assert population_head["part_index"] == 0
    birth_rate_slot = next(t for t in plan if t["kind"] == "slot" and t["text"] == "Birth rate")
    assert birth_rate_slot["part_index"] == 1
    where_slot = next(t for t in plan if t.get("axis") == "where")
    assert where_slot["text"] == "Ethiopia"
    assert where_slot["part_index"] == 0  # per-part: no hoisting across an unresolved sibling
    when_slot = next(t for t in plan if t.get("axis") == "when")
    assert when_slot["text"] == "1960 to 2024"
    assert when_slot["part_index"] == 0

    # The mixed answer opens with two unindexed tokens, the opener and its space. After
    # them every token belongs to exactly one sentence (connectives and the terminal "."
    # included), joined by exactly one shared, unindexed " ".
    opener, body_plan = plan[:2], plan[2:]
    assert [(t["text"], t.get("part_index")) for t in opener] == [
        ("Answered 1 of 2 parts.", None),
        (" ", None),
    ]
    separators = [
        t
        for t in body_plan
        if t["kind"] == "text" and t["text"] == " " and t.get("part_index") is None
    ]
    assert len(separators) == 1
    assert {t.get("part_index") for t in body_plan if t is not separators[0]} == {0, 1}


def test_ethiopia_population_and_birth_rate_composed_sentence_sse():
    """The SSE response event carries the same composed sentence as the buffered body."""
    client = _client(llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES))
    resp = client.post(
        "/api/search/resolve",
        json=_ETHIOPIA_REQUEST,
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    response = next(d for ev, d in _parse_sse(resp.text) if ev == "response")["response"]
    assert response["rendered_sentence"] == _ETHIOPIA_RENDERED_SENTENCE


def test_brazil_population_and_fertility_rate_composed_sentence_disagree():
    """Issue #598: a disagreement on `when` or `source` prevents hoisting even the shared `where`."""
    client = _client()
    resp = client.post("/api/search/resolve", json=_FERTILITY_BRAZIL_REQUEST)
    assert resp.status_code == 200
    body = resp.json()
    assert [p["status"] for p in body["parts"]] == ["definite", "definite"]
    assert body["rendered_sentence"] == _FERTILITY_BRAZIL_RENDERED_SENTENCE
    assert "(" not in body["rendered_sentence"] and ")" not in body["rendered_sentence"]

    plan = body["sentence_plan"]
    where_tokens = [t for t in plan if t.get("axis") == "where"]
    assert len(where_tokens) == 2  # each part keeps its own, despite agreeing on text
    assert {t["text"] for t in where_tokens} == {"Brazil"}
    assert {t["part_index"] for t in where_tokens} == {0, 1}

    periods = [
        t for t in plan if t["kind"] == "text" and t["text"] == "." and t["segment"] == "heading"
    ]
    assert len(periods) == 2  # each heading grows its own terminal period
    assert {t["part_index"] for t in periods} == {0, 1}

    separators = [
        t for t in plan if t["kind"] == "text" and t["text"] == " " and t.get("part_index") is None
    ]
    assert len(separators) == 1
    assert {t.get("part_index") for t in plan if t is not separators[0]} == {0, 1}


def test_two_agreeing_definite_parts_hoist_via_dataset_resubmit():
    """Issue #593: two definite parts with matching qualifiers hoist once through dataset resubmit."""
    population = offline_resolve(make_request("total population India")).parts[0]
    assert population.status == "definite"

    entries = [
        ResubmitIdentityEntry(
            variable_text="population",
            identity=population.spec.definition.identity,
        ),
        _india_gdp_identity_entry(),
    ]
    request = {
        "input": {
            "kind": "dataset_resubmit",
            "entries": [e.model_dump(mode="json") for e in entries],
        },
        "response_options": {},
    }
    graph = FakeGraph()
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=with_member_arcs(
                axis_confirming_reader(*TOTAL_POPULATION_INDIA_FAMILY), graph
            ),
        ),
        raise_server_exceptions=True,
    )
    buffered = client.post("/api/search/resolve", json=request)
    assert buffered.status_code == 200
    sse = client.post("/api/search/resolve", json=request, headers={"Accept": "text/event-stream"})
    assert sse.status_code == 200
    sse_response = next(d for ev, d in _parse_sse(sse.text) if ev == "response")["response"]

    for body in (buffered.json(), sse_response):
        assert body["status"] == "definite"
        assert [p["status"] for p in body["parts"]] == ["definite", "definite"]
        rendered = body["rendered_sentence"]
        assert "India" in rendered
        # The unit phrase's price basis is the only parenthetical. A part never attaches one.
        unattached = rendered.replace(" (current prices)", "")
        assert "(" not in unattached and ")" not in unattached
        plan = body["sentence_plan"]
        where_tokens = [t for t in plan if t.get("axis") == "where"]
        when_tokens = [t for t in plan if t.get("axis") == "when"]
        source_tokens = [t for t in plan if t.get("axis") == "source"]
        # The shared possessive place lead opens the sentence once; when and source
        # hoist too.
        assert [t["text"] for t in where_tokens] == ["India"]
        assert len(when_tokens) == 1
        assert len(source_tokens) == 1
        # Hoisted: the wire omits a None part_index entirely (see the
        # sibling goldens above, which pin the disagreeing/unresolved
        # branches' explicit part_index instead).
        for token in (*where_tokens, *when_tokens, *source_tokens):
            assert "part_index" not in token


def test_empty_query_no_data_envelope_sentence():
    """Whitespace queries carry the envelope sentence."""
    client = _client()
    request = {"input": {"kind": "raw_text", "query": "   "}}
    _assert_envelope_sentence(client, request)


def test_raw_text_n1_envelope_sentence():
    """conjoin.py's assemble_region, reached by the raw_text N=1 path."""
    client = _client()
    request = {"input": {"kind": "raw_text", "query": "total population India"}}
    _assert_envelope_sentence(client, request)


def test_raw_text_n_ge_2_envelope_sentence():
    """conjoin.py's combine_regions, reached by the raw_text N>=2 path."""
    client = _client()
    request = {"input": {"kind": "raw_text", "query": "population and GDP in Brazil"}}
    _assert_envelope_sentence(client, request)


def _assert_envelope_sentence(client: TestClient, request: dict) -> None:
    """Assert the sentence fields are present in buffered and SSE responses."""
    buffered = client.post("/api/search/resolve", json=request)
    assert buffered.status_code == 200
    sse = client.post("/api/search/resolve", json=request, headers={"Accept": "text/event-stream"})
    assert sse.status_code == 200
    buffered_body = buffered.json()
    sse_response = next(d for ev, d in _parse_sse(sse.text) if ev == "response")["response"]
    for body in (buffered_body, sse_response):
        assert body.get("rendered_sentence")
        assert body.get("sentence_plan")


def _client(*, walk: bool = False, llm: SupportsLLM | None = None) -> TestClient:
    """A Search app over the shared fixture graph; with `walk`, a resubmit walks the mint's
    member enumeration over its nodes."""
    graph = FakeGraph()
    return TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm if llm is not None else FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=member_walk_reader(graph) if walk else None,
        ),
        raise_server_exceptions=True,
    )
