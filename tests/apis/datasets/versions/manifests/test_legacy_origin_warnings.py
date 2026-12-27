"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import json

import httpx
import pytest

from dfo_data_tools.indexes.binding.catalogue import (
    bound_catalogue,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
    UN_SYSTEM,
)
from tests.apis.datasets.versions.manifests.test_origin_warnings import (
    _BASE_SDG_VARIABLE,
    _CRS,
    _KEN,
    _UN_EXCLUDED_VARIABLE,
    _UN_VARIABLE,
    _UN_WHO,
    _WDI,
    _WORLD_BANK,
    _facets_by_provenance,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
    un_mirror,
    un_variable,
)

_EXCLUDED_SERIES = "worldBank/GE_EST"


_KEPT_SERIES = "worldBank/NY_GDP_MKTP_CD"


_STAT_VAR_ARCS = {"typeOf": ["StatisticalVariable"], "measuredProperty": ["value"]}


def _both_deployments(request: httpx.Request) -> httpx.Response:
    """Each deployment answers a node read with a StatisticalVariable's arcs for the
    variables these mints name, and an observation read as `_facets_by_provenance` does."""
    if request.url.path.endswith("/v2/node"):
        nodes = json.loads(request.content)["nodes"]
        named = {_BASE_SDG_VARIABLE, _UN_EXCLUDED_VARIABLE, _EXCLUDED_SERIES}
        arcs = {
            arc: {"nodes": [{"dcid": v} for v in values]} for arc, values in _STAT_VAR_ARCS.items()
        }
        return httpx.Response(
            200, json={"data": {node: {"arcs": arcs} if node in named else {} for node in nodes}}
        )
    return _facets_by_provenance(request)


@pytest.mark.parametrize(
    ("variable", "code"),
    [
        # Our mixer holds it only under the base provenance the UN System supersedes.
        (_BASE_SDG_VARIABLE, "excluded_by_registry"),
        # The registry excludes this one series of an admitted provenance.
        (_EXCLUDED_SERIES, "excluded_by_registry"),
        # A definition of a variable of an excluded series, minted before the exclusion: the
        # loaded build holds no node for it, so the door cannot resolve the member.
        (_UN_EXCLUDED_VARIABLE, "member_not_resolvable"),
    ],
)
def test_the_mint_door_refuses_a_superseded_or_excluded_variable(variable: str, code: str):
    from dfo_apis.stores.specs.reader import LiveSpecReader
    from dfo_apis.stores.specs.registry import LiveSpecRegistry
    from tests.apis.datasets import test_un_doors as doors
    from tests.apis.datasets._app_factories import make_client
    from tests.apis.datasets.support.fixtures import FakeDatasetStore
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service

    snapshot = restrictive_catalogue(
        provenances=[
            provenance_row(_CRS, DFO),
            provenance_row(_WDI, BASE),
            provenance_row(_WORLD_BANK, BASE),
            provenance_row(_UN_WHO, UN_SYSTEM, segment="who"),
        ],
        withheld_variables=[_BASE_SDG_VARIABLE],
        base_variables={_EXCLUDED_SERIES: ([_WORLD_BANK], []), _KEPT_SERIES: ([_WORLD_BANK], [])},
        un_mirror=un_mirror(
            {_UN_VARIABLE: un_variable("undata/who/SERIES-MORT_U5_RATE", name="Mortality")},
            excluded={_UN_EXCLUDED_VARIABLE: "undata/who/SERIES-ODA_1_3"},
            superseded_by=_CRS,
        ),
    )
    graph = build_graph_client(
        base_url="https://ours.example.org/core/api",
        token=None,
        un_base_url="https://un.example.org/core/api",
        transport=httpx.MockTransport(_both_deployments),
        max_attempts=1,
    )
    store = FakeDatasetStore()
    with graph:
        # The control: the same provenance serves the series the registry does not exclude.
        with bound_catalogue(snapshot):
            facets = graph.observation_facets_batch([_KEPT_SERIES, _EXCLUDED_SERIES], [_KEN])
        assert [facet.provenance_id for facet in facets[_KEPT_SERIES][_KEN]] == [_WORLD_BANK]
        assert facets[_EXCLUDED_SERIES][_KEN] == []
        # The definition is built under the default catalogue, which admits everything.
        sidecar = doors._sidecar(graph, variable, (_KEN,))
        client = make_client(
            registry=LiveSpecRegistry(store=store),
            spec_reader=LiveSpecReader(store=store),
            graph=graph,
            sdmx=doors.sdmx_never_called(),
            artifact_store=doors.FakeArtifactStore(),
            snapshot_reader=doors.FakeSnapshotReader(),
            reference_writer=doors.FakeArtifactReferenceWriter(),
            coverage=doors._coverage(),
            catalogue=fake_catalogue_service(snapshot),
        )
        resp = client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {"kind": "spec_id", "spec_id": sidecar["spec_id"], "definition": sidecar},
                "options": {"bundle": False},
            },
        )

    assert resp.status_code == 422, resp.text
    assert (resp.json()["code"], resp.json()["retryable"]) == (code, False)
