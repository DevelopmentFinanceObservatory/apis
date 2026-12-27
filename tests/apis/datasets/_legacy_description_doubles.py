"""HTTP mint fixtures for the rollback Dataset surface."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from tests.apis.datasets import _definition_feed as definition_fixture
from tests.apis.datasets import _groupby_doubles as family_fixture_fixtures
from tests.apis.datasets._app_factories import RunningClient, make_client
from tests.apis.datasets._description_doubles import PRINCIPAL
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore, _RenderableArtifactStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as family_fixture
from tests.apis.datasets.support.fixtures import FakeDatasetStore


def datasets_client(
    store: FakeVersionRecordDatasetStore,
    *,
    fixture: str = "definition",
    with_description_store: bool = False,
    artifact_store: _RenderableArtifactStore | None = None,
    head_store: _FakeHeadStore | None = None,
    graph_reader: FakeMintGraphReader | None = None,
    catalogue: CatalogueService | None = None,
) -> RunningClient:
    """The Datasets surface over `store`, minting `fixture`'s variables and publishing frames.

    `with_description_store` passes a description store over `store` to `make_client`, which
    the description route reads through. `head_store` lets a test age the subject head the
    client advances. `graph_reader` replaces the fixture's graph, and `catalogue` the
    process-wide catalogue service each request binds."""
    graph, sdmx_transport, coverage, code_index = {
        "definition": (
            definition_fixture._graph,
            definition_fixture._sdmx_transport,
            definition_fixture._coverage_service,
            lambda: None,
        ),
        "family": (
            family_fixture_fixtures._graph,
            family_fixture_fixtures._sdmx_transport,
            family_fixture_fixtures._coverage_service,
            family_fixture_fixtures._code_index,
        ),
    }[fixture]
    registry_store = FakeDatasetStore()
    kwargs: dict[str, Any] = {}
    if with_description_store:
        kwargs["description_store"] = LiveDescriptionStore(store=store)
    index = code_index()
    if index is not None:
        kwargs["code_index"] = index
    return make_client(
        registry=LiveSpecRegistry(store=registry_store),
        spec_reader=LiveSpecReader(store=registry_store),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        graph=graph_reader if graph_reader is not None else graph(),
        sdmx=SdmxClient(base_url=definition_fixture._BASE_URL, transport=sdmx_transport()),
        artifact_store=artifact_store
        if artifact_store is not None
        else _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store)),
        version_writer=LiveVersionRecordWriter(store=store),
        head_writer=head_store if head_store is not None else _FakeHeadStore(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=coverage(),
        publish_allowed_principals=frozenset({PRINCIPAL}),
        catalogue=catalogue,
        **kwargs,
    )


def definition_mint(client: httpx.Client | RunningClient) -> httpx.Response:
    """Mint the `definition` fixture's one variable at its one recipient."""
    return client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {
                "kind": "statvar_set",
                "statvars": [definition_fixture._STAT_VAR_REF],
                "scope": definition_fixture._SCOPE,
            },
            "options": {"bundle": False},
        },
    )


def mint_definition(client: httpx.Client | RunningClient) -> dict[str, Any]:
    """`definition_mint`'s manifest, after checking it succeeded."""
    response = definition_mint(client)
    assert response.status_code == 200, response.text
    return response.json()


def mint_family(
    client: httpx.Client | RunningClient,
    *,
    options: Mapping[str, object],
    window: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Mint the `family` fixture's two members under `options`, its window `window` when
    given."""
    spec_id, sidecar = family_fixture_fixtures._spec_id_and_sidecar(window=window)
    return family_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=dict(options))
