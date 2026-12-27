"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import io

import httpx
import pyarrow.parquet as pq

from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_manifest_assembly import (
    _REF_A,
    _STAT_VAR_A,
    _STAT_VAR_B,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_BASE_URL = "https://datacommons.one.org/core/api"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _csv_row(*, stat_var_ref: str, year: str, value: str) -> str:
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var_ref},country/KEN,USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,{year},{value},,facet1\r\n"
    )


_CSV_BY_STAT_VAR = {
    _STAT_VAR_A: _CSV_HEADER
    + _csv_row(stat_var_ref=_STAT_VAR_A, year="2015", value="1000")
    + _csv_row(stat_var_ref=_STAT_VAR_A, year="2016", value="1500"),
    _STAT_VAR_B: _CSV_HEADER
    + _csv_row(stat_var_ref=_STAT_VAR_B, year="2017", value="2000")
    + _csv_row(stat_var_ref=_STAT_VAR_B, year="2018", value="2500"),
}


_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=2,
    earliest_date="2015",
    latest_date="2018",
)


def _sdmx_transport(*, csv_by_stat_var=None):
    csv_by_stat_var = _CSV_BY_STAT_VAR if csv_by_stat_var is None else csv_by_stat_var

    def handler(request: httpx.Request) -> httpx.Response:
        # Group requests list each same-scope member. Return all rows under one header.
        requested_vars = str(request.url.params.get("c[variableMeasured]", "")).split(",")
        rows = "".join(
            csv_by_stat_var[var].removeprefix(_CSV_HEADER)
            for var in requested_vars
            if var in csv_by_stat_var
        )
        return httpx.Response(
            200,
            text=_CSV_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


def _coverage_service() -> FakeCoverageService:
    """Coverage for both StatVars, matching `_FACET` and spanning the CSV fixtures' 2015-2018 years."""
    index = build_coverage_index(
        [
            (_STAT_VAR_A, "facet1", ABSENT_ENTITY, "country/KEN", [2015, 2016, 2017, 2018]),
            (_STAT_VAR_B, "facet1", ABSENT_ENTITY, "country/KEN", [2015, 2016, 2017, 2018]),
        ],
        role_names={
            _STAT_VAR_A: RoleNames(donor=None, recipient="recipient"),
            _STAT_VAR_B: RoleNames(donor=None, recipient="recipient"),
        },
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


def _client(*, artifact_store=None, csv_by_stat_var=None):
    from dfo_data_tools.datacommons.sdmx.client import SdmxClient

    store = FakeDatasetStore()
    graph = FakeMintGraphReader(
        arcs={
            _STAT_VAR_A: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            _STAT_VAR_B: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
        },
        facets={
            (_STAT_VAR_A, "country/KEN"): [_FACET],
            (_STAT_VAR_B, "country/KEN"): [_FACET],
        },
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )
    sdmx = SdmxClient(
        base_url=_BASE_URL, transport=_sdmx_transport(csv_by_stat_var=csv_by_stat_var)
    )
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store if artifact_store is not None else FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )


_BODY = {
    "schema_version": 1,
    "input": {
        "kind": "statvar_set",
        "statvars": [_REF_A],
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


def _statistics_artifacts(manifest: dict) -> list[dict]:
    return [a for a in manifest["artifacts"] if a["rendering"].get("statistics") == "series"]


def _statistics_rows_by_var(manifest: dict, artifact_store: FakeArtifactStore) -> dict[str, dict]:
    """Reads the statistics artifact and returns its row keyed by `stat_var`."""
    rows: dict[str, dict] = {}
    for artifact in _statistics_artifacts(manifest):
        table = pq.read_table(io.BytesIO(artifact_store.fetch(artifact["url"])))
        assert table.num_rows == 1
        row = table.to_pylist()[0]
        rows[row["stat_var"]] = row
    return rows


def test_single_observation_series_carries_a_null_change_in_its_statistics_artifact():
    """A's CSV carries one row, so `change_absolute`/`change_percent` are
    genuinely null in the single-observation series' own stored row.
    """
    csv_by_stat_var = {
        _STAT_VAR_A: _CSV_HEADER + _csv_row(stat_var_ref=_STAT_VAR_A, year="2015", value="1000"),
        _STAT_VAR_B: _CSV_BY_STAT_VAR[_STAT_VAR_B],
    }
    artifact_store = FakeArtifactStore()
    client = _client(artifact_store=artifact_store, csv_by_stat_var=csv_by_stat_var)

    resp = client.post("/api/datasets", json=_BODY)

    assert resp.status_code == 200, resp.text
    stats_by_var = _statistics_rows_by_var(resp.json(), artifact_store)
    assert stats_by_var[_REF_A]["observations"] == 1
    assert stats_by_var[_REF_A]["change_absolute"] is None
    assert stats_by_var[_REF_A]["change_percent"] is None


def test_zero_baseline_series_carries_a_null_change_percent_but_keeps_absolute():
    """A's baseline (first) observation is zero, so `change_percent` is
    undefined and genuinely null, while `change_absolute` still carries the
    signal.
    """
    csv_by_stat_var = {
        _STAT_VAR_A: _CSV_HEADER
        + _csv_row(stat_var_ref=_STAT_VAR_A, year="2015", value="0")
        + _csv_row(stat_var_ref=_STAT_VAR_A, year="2016", value="500"),
        _STAT_VAR_B: _CSV_BY_STAT_VAR[_STAT_VAR_B],
    }
    artifact_store = FakeArtifactStore()
    client = _client(artifact_store=artifact_store, csv_by_stat_var=csv_by_stat_var)

    resp = client.post("/api/datasets", json=_BODY)

    assert resp.status_code == 200, resp.text
    stats_by_var = _statistics_rows_by_var(resp.json(), artifact_store)
    assert stats_by_var[_REF_A]["change_absolute"] == 500.0
    assert stats_by_var[_REF_A]["change_percent"] is None


def test_change_absolute_overflow_serves_200_with_a_null_change_in_the_statistics_artifact():
    """A's two observations are both finite frame values, but their
    decimal-clean difference overflows past a finite `float`. The door
    still returns 200 with a serialisable body, and `change_absolute`/
    `change_percent` are genuinely null in A's own stored row, not an
    infinite value.
    """
    csv_by_stat_var = {
        _STAT_VAR_A: _CSV_HEADER
        + _csv_row(stat_var_ref=_STAT_VAR_A, year="2015", value="-1e308")
        + _csv_row(stat_var_ref=_STAT_VAR_A, year="2016", value="1e308"),
        _STAT_VAR_B: _CSV_BY_STAT_VAR[_STAT_VAR_B],
    }
    artifact_store = FakeArtifactStore()
    client = _client(artifact_store=artifact_store, csv_by_stat_var=csv_by_stat_var)

    resp = client.post("/api/datasets", json=_BODY)

    assert resp.status_code == 200, resp.text
    stats_by_var = _statistics_rows_by_var(resp.json(), artifact_store)
    assert stats_by_var[_REF_A]["observations"] == 2
    assert stats_by_var[_REF_A]["change_absolute"] is None
    assert stats_by_var[_REF_A]["change_percent"] is None
