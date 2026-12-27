"""Legacy HTTP assertions retained for rollback."""

from typing import Any

from fastapi.testclient import TestClient

import tests.apis.search.test_candidate_place_roles as shared
from dfo_apis.search.models.options import OptionsFor, OptionsRequest
from dfo_apis.search.models.request import DatasetResubmitInput, ResolveRequest
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_candidate_place_roles import (
    _COVERAGE_ROWS,
    _GHA,
    _GNI_IDS,
    _ROLE_NAMES,
    GNI_PPP,
    _graph,
    _ids_options_graph,
    _ppp_options_graph,
    _resolve,
    _spec_serving,
)
from tests.apis.search.test_dataset_resubmit import identity_entry_from_spec
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark
_regions = shared._regions


def test_role_bearing_alternate_beside_a_subject_only_election_binds_its_required_role(
    monkeypatch,
) -> None:
    """The IDS series, offered beside GNI PPP, binds Ghana on its one required role and
    serves Ghana's own series, and the minted identity resubmits to the same spec and opens
    its recipient options."""
    # The resubmit door reads the process coverage service.
    patch_coverage(monkeypatch, _COVERAGE_ROWS, role_names=_ROLE_NAMES)
    query = "gross national income of Ghana"
    result = _resolve(query, [GNI_PPP, _GNI_IDS], [0.75, 0.74], ["Ghana"])

    assert result.status == "candidates", result
    ppp_spec = _spec_serving(result, GNI_PPP)
    ids_spec = _spec_serving(result, _GNI_IDS)
    assert ppp_spec.definition.identity.entities == {"observationAbout": [_GHA]}
    assert ids_spec.definition.identity.entities == {"destination": [_GHA]}
    assert ids_spec.resolved.scope is None

    graph = _graph(query, [GNI_PPP, _GNI_IDS], [0.75, 0.74])
    replay = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=[identity_entry_from_spec(ids_spec, query)])
        ),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, scope_availability=graph.scope_availability),
    )
    assert replay.parts[0].status == "definite", replay.parts[0]
    assert replay.parts[0].spec.spec_id == ids_spec.spec_id

    request = OptionsRequest(
        identity=ids_spec.definition.identity, **{"for": OptionsFor(role="destination")}
    )
    response = _options_status(graph, _ids_options_graph(), request)
    assert response.status_code == 200, response.json()
    assert [item["value"]["ref"]["ref"] for item in response.json()["options"]["items"]] == [_GHA]


def test_subject_only_alternate_beside_a_role_bearing_election_binds_observation_about() -> None:
    """GNI PPP, offered beside the IDS series, mints with Ghana as its subject, and the
    minted identity resubmits and opens its place options."""
    query = "gross national income of Ghana"
    result = _resolve(query, [_GNI_IDS, GNI_PPP], [0.75, 0.74], ["Ghana"])

    assert result.status == "candidates", result
    ids_spec = _spec_serving(result, _GNI_IDS)
    ppp_spec = _spec_serving(result, GNI_PPP)
    assert ids_spec.definition.identity.entities == {"destination": [_GHA]}
    assert ppp_spec.definition.identity.entities == {"observationAbout": [_GHA]}
    assert [entity.role for entity in ppp_spec.resolved.entities] == ["observationAbout"]

    graph = _graph(query, [_GNI_IDS, GNI_PPP], [0.75, 0.74])
    replay = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=[identity_entry_from_spec(ppp_spec, query)])
        ),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, scope_availability=graph.scope_availability),
    )
    assert replay.parts[0].status == "definite", replay.parts[0]
    assert replay.parts[0].spec.spec_id == ppp_spec.spec_id

    request = OptionsRequest(
        identity=ppp_spec.definition.identity, **{"for": OptionsFor(role="observationAbout")}
    )
    response = _options_status(graph, _ppp_options_graph(), request)
    assert response.status_code == 200, response.json()


def _options_status(graph: FakeGraph, materialise_graph: FakeGraphReader, request) -> Any:
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, scope_availability=graph.scope_availability),
            materialise_graph=materialise_graph,
        ),
        raise_server_exceptions=False,
    )
    return client.post("/api/search/options", json=request.model_dump(by_alias=True, mode="json"))
