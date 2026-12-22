"""Each mint kind primes `datasets.subject_head`, so its first GET serves the stored
`bundle=false` rendering without graph or SDMX reads. Stores and materialisation are real;
graph, SDMX, and artifact storage are faked.
"""

from __future__ import annotations

import httpx

from dfo_apis.datasets.identities.adapter import build_identity_document
from dfo_apis.datasets.identities.shape import resolve_shape
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.models.mint import Scope
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_snapshot_lifecycle import _InventoryRecordingArtifactStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_STAT_VAR = "MalariaGrantDisbursements"
_STAT_VAR_REF = f"dcid:{_STAT_VAR}"
_STAT_VAR2 = "AnotherFlowIndicator"
_BASE_URL = "https://datacommons.one.org/core/api"
_RECIPIENT = "country/KEN"

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)

_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2020",
    latest_date="2020",
)

_SCOPE_DICT = {
    "entities": {"recipient": [_RECIPIENT]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}


def _row(*, stat_var: str) -> str:
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    )


def _graph() -> FakeMintGraphReader:
    arcs = {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    }
    return FakeMintGraphReader(
        arcs={_STAT_VAR: arcs, _STAT_VAR2: arcs},
        facets={
            (_STAT_VAR, _RECIPIENT): [_FACET],
            (_STAT_VAR2, _RECIPIENT): [_FACET],
        },
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
    )


class _CountingTransport:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.n += 1
        variable_param = request.url.params.get("c[variableMeasured]", "")
        rows = "".join(
            _row(stat_var=stat_var)
            for stat_var in (_STAT_VAR, _STAT_VAR2)
            if stat_var in variable_param
        )
        return httpx.Response(
            200,
            text=_CSV_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )


def _coverage_service() -> FakeCoverageService:
    """Builds one coverage facet per StatVar, matching `_FACET` and its 2020 row."""
    index = build_coverage_index(
        [
            (_STAT_VAR, "facet1", ABSENT_ENTITY, _RECIPIENT, [2020]),
            (_STAT_VAR2, "facet1", ABSENT_ENTITY, _RECIPIENT, [2020]),
        ],
        role_names={
            _STAT_VAR: RoleNames(donor=None, recipient="recipient"),
            _STAT_VAR2: RoleNames(donor=None, recipient="recipient"),
        },
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


def _client(
    *,
    graph: FakeMintGraphReader,
    transport: _CountingTransport,
    version_store: FakeVersionRecordDatasetStore | None = None,
):
    """Use real head, version, and snapshot stores over one shared SQL-backed fake store."""
    store = FakeDatasetStore()
    version_store = version_store or FakeVersionRecordDatasetStore()
    head_store = LiveHeadStore(store=version_store)
    sdmx = SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(transport))
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=_InventoryRecordingArtifactStore(
            inventory=LiveArtifactInventory(store=version_store)
        ),
        version_writer=LiveVersionRecordWriter(store=version_store),
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        head_writer=head_store,
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )


def _spec_sidecar(*, graph: FakeMintGraphReader) -> tuple[str, dict]:
    shape = resolve_shape(_STAT_VAR_REF, graph=graph)
    document = build_identity_document(shape, scope=Scope.model_validate(_SCOPE_DICT))
    recomputed = recompute_identity(document)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": document,
    }


def test_spec_id_mint_primes_the_head_so_the_first_get_serves_from_it():
    graph = _graph()
    transport = _CountingTransport()
    client = _client(graph=graph, transport=transport)
    spec_id, sidecar = _spec_sidecar(graph=graph)

    minted = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False},
        },
    )
    assert minted.status_code == 200, minted.text
    sdmx_calls_after_mint = transport.n
    graph_calls_after_mint = dict(graph.calls)

    got = client.get(f"/api/datasets/{spec_id}?bundle=false")

    body = got.json()
    assert got.status_code == 200, got.text
    assert body["trace"]["served_from"] == "head"
    # Definition mints also store the `series-statistics/1` artifact.
    assert len(body["artifacts"]) == 2
    requested = next(a for a in body["artifacts"] if a["rendering"] != {"statistics": "series"})
    assert requested["media_type"] == "text/csv"
    assert transport.n == sdmx_calls_after_mint
    assert (
        graph.calls["observation_facets_batch_many"]
        == (graph_calls_after_mint["observation_facets_batch_many"])
    )


def test_a_mint_of_a_blocked_dataset_answers_the_takedown_before_it_reads_a_source():
    graph = _graph()
    transport = _CountingTransport()
    version_store = FakeVersionRecordDatasetStore()
    client = _client(graph=graph, transport=transport, version_store=version_store)
    spec_id, sidecar = _spec_sidecar(graph=graph)
    taken_down = "cv_" + "a" * 32
    with version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by, "
            "set_at) VALUES (%s, %s, 'version_withdrawn', 'ops', '2026-01-01')",
            (spec_id, taken_down),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) "
            "VALUES (%s, %s, 'licence', '2026-01-01')",
            (spec_id, taken_down),
        )

    minted = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False},
        },
    )

    assert minted.status_code == 410, minted.text
    problem = minted.json()
    assert (problem["code"], problem["retryable"]) == ("snapshot_revoked", False)
    assert taken_down in problem["detail"]
    assert transport.n == 0
    with version_store.transaction() as tx:
        assert tx.fetch_all("SELECT * FROM datasets.version_record") == []
        assert tx.fetch_all("SELECT * FROM datasets.subject_head") == []


def test_statvar_set_single_member_mint_primes_the_head_so_the_first_get_serves_from_it():
    """A one-member `statvar_set` mint primes the definition head on initial creation."""
    graph = _graph()
    transport = _CountingTransport()
    client = _client(graph=graph, transport=transport)

    minted = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "statvar_set", "statvars": [_STAT_VAR_REF], "scope": _SCOPE_DICT},
            "options": {"bundle": False},
        },
    )
    assert minted.status_code == 200, minted.text
    spec_id = minted.json()["definition"]["spec_id"]
    sdmx_calls_after_mint = transport.n
    graph_calls_after_mint = dict(graph.calls)

    got = client.get(f"/api/datasets/{spec_id}?bundle=false")

    body = got.json()
    assert got.status_code == 200, got.text
    assert body["trace"]["served_from"] == "head"
    # Definition mints also store the `series-statistics/1` artifact.
    assert len(body["artifacts"]) == 2
    requested = next(a for a in body["artifacts"] if a["rendering"] != {"statistics": "series"})
    assert requested["media_type"] == "text/csv"
    assert transport.n == sdmx_calls_after_mint
    assert (
        graph.calls["observation_facets_batch_many"]
        == graph_calls_after_mint["observation_facets_batch_many"]
    )
