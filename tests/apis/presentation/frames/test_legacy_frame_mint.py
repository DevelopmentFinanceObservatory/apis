"""A frame written through the mint endpoint opens in Presentation."""

from fastapi.testclient import TestClient

from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.presentation.frames.test_frame_store_composition import (
    _BASE_URL,
    _NOW,
    _STAT_VAR_REF,
    _ArtifactStore,
    _coverage,
    _graph,
    _sdmx_transport,
    check_minted_frame,
)

_BODY = {
    "schema_version": 1,
    "input": {
        "kind": "statvar_set",
        "statvars": [_STAT_VAR_REF],
        "scope": {
            "entities": {"recipient": ["country/KEN"]},
            "facets": {
                "provenance": {"ref": "OECD_DAC2A"},
                "measurementMethod": {"ref": "GrantEquivalent"},
                "unit": {"ref": "USD"},
            },
        },
    },
    "options": {"bundle": False},
}


def _mint_client(
    *, version_store: FakeVersionRecordDatasetStore, artifact_store: _ArtifactStore
) -> TestClient:
    spec_store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=spec_store),
        spec_reader=LiveSpecReader(store=spec_store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=artifact_store,
        version_writer=LiveVersionRecordWriter(store=version_store, now=lambda: _NOW),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage(),
    )


def _mint_http(*, version_store, artifact_store):
    client = _mint_client(version_store=version_store, artifact_store=artifact_store)
    resp = client.post("/api/datasets", json=_BODY)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_mint_response_opens_in_the_frame_store():
    check_minted_frame(_mint_http)
