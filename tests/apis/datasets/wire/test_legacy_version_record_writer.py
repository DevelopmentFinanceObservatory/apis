"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import httpx

from dfo_apis.datasets.models.manifest import CoverageModel
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    NullVersionRecordWriter,
    VersionRecord,
    VersionWrite,
    WrittenVersion,
)
from dfo_apis.stores.dataset_records.snapshot import (
    ManifestFacts,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._version_writer_doubles import (
    RecordingVersionRecordWriter,
)
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.wire.test_version_record_writer import (
    version_store as _fixture_version_store,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

version_store = _fixture_version_store


_STAT_VAR_A = "GrantA"


_STAT_VAR_B = "GrantB"


_REF_A = f"dcid:{_STAT_VAR_A}"


_REF_B = f"dcid:{_STAT_VAR_B}"


_BASE_URL = "https://datacommons.one.org/core/api"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _csv_row(*, stat_var_ref: str, year: str, value: str) -> str:
    """`stat_var_ref` is written to the `variableMeasured` column bare. An
    SDMX response never carries the `dcid:` scheme prefix.
    """
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var_ref.removeprefix('dcid:')},country/KEN,USD,"
        f"GrantEquivalent,NotApplicable,OECD_DAC2A,{year},{value},,facet1\r\n"
    )


_CSV_BY_STAT_VAR = {
    _STAT_VAR_A: _CSV_HEADER + _csv_row(stat_var_ref=_REF_A, year="2015", value="1000"),
    _STAT_VAR_B: _CSV_HEADER + _csv_row(stat_var_ref=_REF_B, year="2017", value="2000"),
}


_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2017",
)


class RaisingVersionRecordWriter:
    """Raise `DatasetsStoreUnavailable` to test mint-door error mapping."""

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> None:
        raise DatasetsStoreUnavailable("exemplar diagnostics")

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> None:
        raise DatasetsStoreUnavailable("exemplar diagnostics")

    def write_inventory(self, entries, *, subject_id: str, content_version: str) -> None:
        raise DatasetsStoreUnavailable("exemplar diagnostics")

    def refuse_blocked(self, subject_id: str) -> datetime:
        return NullVersionRecordWriter().refuse_blocked(subject_id)

    def withheld_rows(self, *, read_at: datetime):
        return {}

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        raise DatasetsStoreUnavailable("exemplar diagnostics")

    def record_rendering_names(self, names) -> None:
        raise DatasetsStoreUnavailable("exemplar diagnostics")


def _sdmx_transport():
    """Combine rows for every bare StatVar in the request under one CSV header."""

    def handler(request: httpx.Request) -> httpx.Response:
        requested_vars = str(request.url.params.get("c[variableMeasured]", "")).split(",")
        rows = "".join(
            _CSV_BY_STAT_VAR[stat_var].removeprefix(_CSV_HEADER)
            for stat_var in requested_vars
            if stat_var in _CSV_BY_STAT_VAR
        )
        return httpx.Response(
            200,
            text=_CSV_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


def _coverage_service() -> FakeCoverageService:
    """Build coverage for both fixture StatVars with `_FACET` metadata and their CSV years."""
    index = build_coverage_index(
        [
            (_STAT_VAR_A, "facet1", ABSENT_ENTITY, "country/KEN", [2015]),
            (_STAT_VAR_B, "facet1", ABSENT_ENTITY, "country/KEN", [2017]),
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


def _client(*, version_writer):
    from dfo_data_tools.datacommons.sdmx.client import SdmxClient

    store = FakeDatasetStore()
    graph = FakeMintGraphReader(
        arcs={
            _STAT_VAR_A: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
                "name": ("Statistical variable A",),
            },
            _STAT_VAR_B: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
                "name": ("Statistical variable B",),
            },
            # Named so a download's default name columns fill and the render adds no
            # `enrichment_unavailable` warning beyond the version record's own.
            "country/KEN": {"name": ("Kenya",)},
            "GrantEquivalent": {"name": ("Grant equivalent",)},
        },
        facets={
            (_STAT_VAR_A, "country/KEN"): [_FACET],
            (_STAT_VAR_B, "country/KEN"): [_FACET],
        },
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )
    sdmx = SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport())
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=FakeArtifactStore(),
        version_writer=version_writer,
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )


def _scope(*, statvars: list[str]) -> dict:
    return {
        "schema_version": 1,
        "input": {
            "kind": "statvar_set",
            "statvars": statvars,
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


def _wire_coverage(coverage: Mapping[str, object]) -> dict:
    """A stored coverage fact as a wire response serialises it."""
    return CoverageModel.model_validate(coverage).model_dump(mode="json", exclude_none=True)


def test_definition_mint_records_version_exactly_once_with_no_live_artifacts_in_its_facts():
    writer = RecordingVersionRecordWriter()
    client = _client(version_writer=writer)

    resp = client.post("/api/datasets", json=_scope(statvars=[_REF_A]))

    assert resp.status_code == 200, resp.text
    manifest = resp.json()
    assert len(writer.records) == 1
    record = writer.records[0]

    assert record.subject_kind == "spec"
    assert record.subject_id == manifest["definition"]["spec_id"]
    assert record.content_version == manifest["content_version"]
    facts = record.facts
    assert isinstance(facts, ManifestFacts)

    # Compare fields carried on the wire.
    assert facts.definition == manifest["definition"]
    # A stored dimension retains `axis: None`, while the wire response omits it.
    assert _wire_coverage(facts.coverage) == manifest["coverage"]
    assert facts.citation["text"] == manifest["citation"]["text"]
    # The response stamps how this call was served onto the stored trace.
    served = {"served_from": "materialise", "confirmed_at": manifest["trace"]["confirmed_at"]}
    assert {**facts.trace, **served} == manifest["trace"]
    assert facts.warnings == manifest["warnings"]


def test_mint_door_wire_maps_a_version_writer_store_failure_to_retryable_503():
    client = _client(version_writer=RaisingVersionRecordWriter())

    resp = client.post("/api/datasets", json=_scope(statvars=[_REF_A]))

    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["code"] == "service_unavailable"
    assert body["retryable"] is True


def test_a_repeat_definition_mint_still_records_version_exactly_once_per_call():
    """A mint writes its version record exactly once (`write_version`). A repeat mint of the
    same definition is a separate call, with its own single record.
    """
    writer = RecordingVersionRecordWriter()
    client = _client(version_writer=writer)
    body = _scope(statvars=[_REF_A])

    first = client.post("/api/datasets", json=body)
    second = client.post("/api/datasets", json=body)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert len(writer.records) == 2
    assert writer.records[0].content_version == writer.records[1].content_version


def test_live_writer_persists_a_definition_mint_end_to_end_through_the_real_door(version_store):
    """The mint door records both response artifacts and its internal canonical frame."""
    writer = LiveVersionRecordWriter(store=version_store)
    client = _client(version_writer=writer)

    resp = client.post("/api/datasets", json=_scope(statvars=[_REF_A]))

    assert resp.status_code == 200, resp.text
    manifest = resp.json()
    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT * FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            (manifest["definition"]["spec_id"], manifest["content_version"]),
        )
        artifact_rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (manifest["definition"]["spec_id"], manifest["content_version"]),
        )
    assert record_row is not None
    response_digests = {artifact["artifact_digest"] for artifact in manifest["artifacts"]}
    recorded_digests = {row["artifact_digest"] for row in artifact_rows}
    assert response_digests <= recorded_digests
    assert recorded_digests - response_digests
    assert any(row["rendering"] == {"format": "frame"} for row in artifact_rows)
