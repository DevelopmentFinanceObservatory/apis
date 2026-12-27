"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import httpx
import pytest

from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.support.fixtures import FakeDatasetStore


def _refusing_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"SDMX must not be called for this request: {request.url}")

    return httpx.MockTransport(handler)


def _client(*, graph_arcs: dict | None = None) -> object:
    from dfo_data_tools.datacommons.sdmx.client import SdmxClient

    store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=FakeMintGraphReader(arcs=graph_arcs or {}),
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api", transport=_refusing_transport()
        ),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
    )


@pytest.mark.parametrize(
    "mint_input",
    [
        {"kind": "statvar_set", "statvars": ["dcid:StatVarA", "dcid:StatVarB"]},
        {"kind": "source_codes", "codes": ["CODE1"]},
        {"kind": "collection_id", "collection_id": "col_" + "0" * 32},
    ],
    ids=["several-statvars", "source-codes", "collection-id"],
)
def test_a_multi_statvar_or_retired_kind_refuses_request_invalid(mint_input):
    resp = _client().post("/api/datasets", json={"schema_version": 1, "input": mint_input})

    assert resp.status_code == 400, resp.text
    assert resp.json()["code"] == "request_invalid"
