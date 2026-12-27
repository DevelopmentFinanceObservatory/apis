"""Legacy HTTP assertions retained for rollback."""

import hashlib

import pytest
import rfc8785
from fastapi.testclient import TestClient

import tests.apis.search.test_definition_hash_property as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_definition_hash_property import (
    _G7_DCIDS,
    _G7_NODE,
    _group_graph,
    _related_measures_graph,
    _served_definitions,
)
from tests.fixtures import FakeLLM, make_resolver

pytestmark = shared.pytestmark


@pytest.mark.parametrize(
    ("build_graph", "variable_text", "entity_text", "served_group", "derived"),
    [
        (_group_graph, "gdp", "Canada", None, False),
        (
            _group_graph,
            "gdp",
            "European Union",
            {"ref": "EuropeanUnion", "label": "European Union", "entity_type": "Place"},
            False,
        ),
        (_group_graph, "gdp", "G7", {"label": "Group of Seven", "group_id": "GroupOfSeven"}, False),
        (
            _related_measures_graph,
            "population",
            "G7",
            {"label": "Group of Seven", "group_id": "GroupOfSeven"},
            True,
        ),
    ],
    ids=[
        "no_group",
        "group_with_graph_node",
        "group_without_graph_node",
        "group_with_related_measures",
    ],
)
def test_served_identity_hashes_whole_to_its_spec_id(
    build_graph, variable_text, entity_text, served_group, derived
):
    """A served ``identity`` is the JCS document its ``spec_id`` hashes.

    The check uses ``rfc8785`` and ``hashlib`` on the response bytes alone. A group the request
    names is served at ``resolved.entity_groups``. A ``derived`` row also serves definitions
    Search derives from the answer's own, here its related measures."""
    graph = build_graph()
    app = search_app(
        graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=FakeSdmxClient()
    )
    response = TestClient(app).post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [{"variable_text": variable_text, "entities": [{"text": entity_text}]}],
            }
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    part = body["parts"][0]
    assert part["status"] == "definite", part
    served = part["spec"]["resolved"].get("entity_groups")
    assert served == (served_group and {"observationAbout": served_group})

    definitions = _served_definitions(body)
    assert definitions
    if derived:
        assert len(definitions) >= 2
        assert {d["spec_id"] for d in definitions} - {part["spec"]["spec_id"]}
    for definition in definitions:
        computed_from_the_whole_identity = (
            "spec_" + hashlib.sha256(rfc8785.dumps(definition["identity"])).hexdigest()[:32]
        )
        assert computed_from_the_whole_identity == definition["spec_id"]


def test_resubmit_refuses_an_identity_that_carries_entity_groups():
    """``entity_groups`` belongs beside ``identity``. Posted inside ``identity`` it is refused as
    ``request_invalid``, and the same group posted beside the identity is accepted."""
    client, first = _g7_first_answer_and_client()
    identity_document = first["definition"]["identity"]
    groups = {"observationAbout": {"label": "G7"}}

    accepted = _resubmit(client, {"identity": identity_document, "entity_groups": groups})
    refused = _resubmit(client, {"identity": {**identity_document, "entity_groups": groups}})

    assert accepted.status_code == 200, accepted.text
    assert refused.status_code == 400
    problem = refused.json()
    assert problem["code"] == "request_invalid"
    assert problem["pointer"] == "/input/entries/0/identity/entity_groups"


def test_resubmitted_identity_with_a_group_beside_it_hashes_whole_to_its_spec_id():
    """A served identity posted back with a graph-confirmed group beside it serves the same
    ``spec_id``, every served ``identity`` is the JCS document its id hashes, and the group
    is served at ``resolved.entity_groups`` under the graph's label."""
    client, first = _g7_first_answer_and_client()

    response = _resubmit(
        client,
        {
            "identity": first["definition"]["identity"],
            "entity_groups": {"observationAbout": {"ref": _G7_NODE, "label": "G7"}},
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    part = body["parts"][0]
    assert part["status"] == "definite", part
    assert part["spec"]["spec_id"] == first["spec_id"]
    assert part["spec"]["resolved"]["entity_groups"] == {
        "observationAbout": {"ref": _G7_NODE, "label": "Group of Seven"}
    }
    definitions = _served_definitions(body)
    assert definitions
    for definition in definitions:
        assert set(definition["identity"]["entities"]["observationAbout"]) == set(_G7_DCIDS)
        whole = "spec_" + hashlib.sha256(rfc8785.dumps(definition["identity"])).hexdigest()[:32]
        assert whole == definition["spec_id"]


def _g7_first_answer_and_client() -> tuple[TestClient, dict]:
    """A client over a graph that holds a G7 node, and the Spec it serves for G7 GDP."""
    graph = _group_graph(g7_node=True)
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=member_walk_reader(graph),
    )
    client = TestClient(app)
    response = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "parsed",
                "parts": [{"variable_text": "gdp", "entities": [{"text": "G7"}]}],
            }
        },
    )
    assert response.status_code == 200, response.text
    return client, response.json()["parts"][0]["spec"]


def _resubmit(client: TestClient, entry: dict):
    return client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [{"entry_kind": "identity", "variable_text": "gdp", **entry}],
            }
        },
    )
