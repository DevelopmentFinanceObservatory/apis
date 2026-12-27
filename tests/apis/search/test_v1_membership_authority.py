"""Legacy HTTP assertions retained for rollback."""

import pytest
from fastapi.testclient import TestClient

import tests.apis.search.test_membership_authority as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_membership_authority import (
    UNSETTLED_WALKS,
    run,
)
from tests.apis.search.test_role_class_shapes import DEBT_NODES, PLACES, TOTAL, walk_reader
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


@pytest.mark.parametrize(
    ("walk", "status", "code"),
    [
        ("timeout", 504, "timeout"),
        ("graph_failure", 503, "service_unavailable"),
        ("rereadable_undismissed", 503, "service_unavailable"),
    ],
)
def test_a_resubmit_whose_walk_fails_answers_a_retryable_problem(walk, status, code):
    """Over HTTP, the walk's failure reaches the client as a retryable problem, never as a
    no-data part a cache could keep."""
    identity = run([TOTAL], member_graph=walk_reader(DEBT_NODES)).specs[0].definition.identity
    graph = FakeGraph(nodes={**PLACES, **DEBT_NODES}, detect={}, resolve={})
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=UNSETTLED_WALKS[walk](),
        ),
        raise_server_exceptions=False,
    )

    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "external debt stocks",
                        "identity": identity.model_dump(mode="json"),
                    }
                ],
            }
        },
    )

    body = resp.json()
    assert (resp.status_code, body["code"], body["retryable"]) == (status, code, True)
