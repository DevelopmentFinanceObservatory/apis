"""Tests the raw-fetch guard for one member.

The composed mint path uses real registry and materialisation code with fake graph and SDMX
responses. Tests lower `MATERIALISE_RAW_FETCH_GUARD_ROWS` to exercise early refusal.
"""

from __future__ import annotations

import httpx
import pytest

import dfo_apis.datasets.doors.minting.mint as mint_module
import dfo_apis.datasets.execution.definition as definition_module
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._bounds_doubles import (
    _BASE_URL,
    _RECIPIENT,
    _SCOPE,
    _coverage_service,
    _csv_body,
    _csv_row,
    _graph_for,
    _mint_body,
    _sdmx_transport,
)
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService


def _client(
    *,
    monkeypatch: pytest.MonkeyPatch,
    ceiling: int,
    graph,
    sdmx,
    coverage: FakeCoverageService,
    member_concurrency: int | None = None,
):
    for door_module in (definition_module, mint_module):
        monkeypatch.setattr(door_module, "MATERIALISE_RAW_FETCH_GUARD_ROWS", ceiling)
    store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        settings=(
            DatasetsBuildSettings(mint_member_max_concurrency=member_concurrency)
            if member_concurrency is not None
            else None
        ),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=coverage,
    )


def test_single_member_far_over_raw_guard_refuses_over_ceiling_without_reading_the_full_response(
    monkeypatch: pytest.MonkeyPatch,
):
    """With a ceiling of 5, the raw-fetch guard is 100 rows. A 2025 window keeps one row from
    the response, so the raw guard stops the multi-block read before it reaches the body end.
    """
    stat_var = "dcid:BoundsTestFarOverCeiling"
    ceiling = 5
    raw_guard = 20 * ceiling
    from dfo_data_tools.datacommons.sdmx.response import STREAM_BATCH_BLOCK_SIZE

    one_row = _csv_row(stat_var=stat_var, year="2000")
    num_rows = -(-10 * STREAM_BATCH_BLOCK_SIZE // len(one_row))
    requests: list[httpx.Request] = []

    sdmx = SdmxClient(
        base_url=_BASE_URL,
        transport=_sdmx_transport(
            {stat_var.removeprefix("dcid:"): _csv_body(stat_var=stat_var, num_rows=num_rows)},
            requests,
        ),
    )
    client = _client(
        monkeypatch=monkeypatch,
        ceiling=ceiling,
        graph=_graph_for([stat_var]),
        sdmx=sdmx,
        coverage=_coverage_service([(stat_var, _RECIPIENT)]),
    )
    scope = {**_SCOPE, "window": {"kind": "range", "start_year": 2025, "end_year": 2025}}
    body = _mint_body(statvars=[stat_var])
    body["input"]["scope"] = scope

    resp = client.post("/api/datasets", json=body)

    assert resp.status_code == 422, resp.text
    problem = resp.json()
    assert problem["code"] == "over_ceiling"
    # `stream_data_batches` checks `max_rows` on each batch's cumulative
    # row count, so the cap trips once `raw_guard + 1` rows have been
    # parsed, plus up to one batch's worth of overshoot, well short of the
    # upstream body's own full row count. This proves the read stopped
    # early.
    assert str(num_rows) not in problem["detail"]
    # The detail identifies the raw-fetch guard as the limit that tripped.
    assert f"raw fetch guard of {raw_guard} rows" in problem["detail"]
    # Coverage supplies the facet candidate, so the transport sees one fetch.
    # The cap aborts that fetch without a retry.
    assert len(requests) == 1


def test_counted_early_refusal_wire_shape_matches_the_raw_guard_refusal(
    monkeypatch: pytest.MonkeyPatch,
):
    """All rows match the bound facet, so the survivor count crosses 5 before the 100-row raw
    guard. The 80-block body exceeds pyarrow's read-ahead window and lets the test verify an
    early stop. Coverage supplies the facet, so SDMX handles one fetch.
    """
    from dfo_data_tools.datacommons.sdmx.response import STREAM_BATCH_BLOCK_SIZE
    from tests.data_tools.datacommons.sdmx.conftest import StreamingTransport

    stat_var = "dcid:BoundsTestCountedEarlyRefusal"
    ceiling = 5
    one_row = _csv_row(stat_var=stat_var, year="2000")
    num_rows = -(-80 * STREAM_BATCH_BLOCK_SIZE // len(one_row))  # well over the read-ahead window
    csv_body = _csv_body(stat_var=stat_var, num_rows=num_rows).encode()
    transport = StreamingTransport(body=csv_body, chunk_size=4096)
    sdmx = SdmxClient(base_url=_BASE_URL, transport=transport)
    client = _client(
        monkeypatch=monkeypatch,
        ceiling=ceiling,
        graph=_graph_for([stat_var]),
        sdmx=sdmx,
        coverage=_coverage_service([(stat_var, _RECIPIENT)]),
    )

    resp = client.post("/api/datasets", json=_mint_body(statvars=[stat_var]))

    assert resp.status_code == 422, resp.text
    problem = resp.json()
    assert problem["code"] == "over_ceiling"
    assert problem["detail"] is not None
    assert "was not measured" in problem["detail"]
    # The read stopped well short of every chunk of the body.
    assert transport.chunks_yielded < transport.total_chunks
