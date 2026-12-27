"""Legacy mint door agreement with a Search-resolved UN identity."""

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._un_sidecar import _sidecar
from tests.apis.datasets.doors.minting.test_mint_unbound_entities import _coverage
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.test_recall_transfer import KEN
from tests.apis.search.test_un_origin_invariants import (
    _search,
    _served,
    _who_catalogue,
)
from tests.apis.search.test_un_origin_invariants import (
    live as un_live,
)
from tests.apis.search.test_un_origin_invariants import (
    origin as un_origin,
)
from tests.apis.search.test_un_origin_invariants import (
    wire as un_wire,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service
from tests.data_tools.materialise.frames.test_observation_rows import sdmx_never_called

live = un_live
origin = un_origin
wire = un_wire

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _datasets(graph: OriginGraphClient, catalogue: CatalogueSnapshot) -> TestClient:
    store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx_never_called(),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage(),
        catalogue=fake_catalogue_service(catalogue),
    )


def _mint(client: TestClient, sidecar: dict) -> httpx.Response:
    body = {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": sidecar["spec_id"], "definition": sidecar},
        "options": {"bundle": False},
    }
    return client.post("/api/datasets", json=body)


def test_every_stat_var_a_transferred_un_answer_serves_can_be_minted(
    live: LiveGraphClient, origin: OriginGraphClient, bind_catalogue
) -> None:
    catalogue = _who_catalogue()
    bind_catalogue(catalogue)
    spec = _search(live)
    served = _served(spec)
    assert served
    datasets = _datasets(origin, catalogue)

    answer = _mint(
        datasets,
        {
            "schema_version": 1,
            "spec_id": spec.spec_id,
            "identity": spec.definition.identity.model_dump(mode="json", exclude_none=True),
        },
    )
    pinned = {stat_var: _mint(datasets, _sidecar(origin, stat_var, (KEN,))) for stat_var in served}

    assert answer.status_code == 200, answer.text
    minted = {entry["ref"] for entry in answer.json()["trace"]["resolved_stat_vars"]}
    assert {f"dcid:{stat_var}" for stat_var in served} <= minted
    assert {stat_var: response.status_code for stat_var, response in pinned.items()} == (
        dict.fromkeys(served, 200)
    )
