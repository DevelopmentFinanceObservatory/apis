"""A full groupby collapse records raw and collapsed versions under one spec id through
`POST /api/datasets`.

The test uses real registry, materialisation, and SQLite-backed version storage. Its two
members differ on the synthetic summable `testAxis`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from typing import cast

import httpx
import pytest
from dfo_frame_grammar import Frame

import datasets_api.current as current_module
import datasets_api.kinds as kinds
import datasets_api.serve as serve_module
import dc_sdmx.client as dc_sdmx_client
import materialise.generation as generation_module
from artifact_store import LiveArtifactInventory
from code_index import CodeIndex, CodeRow, CodeSystemDeclaration, IndexStamp
from code_index.types import StatVarRow
from dataset_store.snapshot import LiveSnapshotReader
from datasets_api.config import DatasetsBuildSettings
from datasets_api.doors.definition import DefinitionDeps
from datasets_api.operation_store import LiveOperationStore
from datasets_api.operations import worker as worker_module
from datasets_api.operations.task_client import FakeTaskClient
from datasets_api.operations.worker import run_operation
from datasets_api.version_store import LiveVersionRecordWriter
from dc_sdmx import SdmxClient
from materialise import EnrichmentLookup
from materialise.rate_tables import RateTableCache
from origin_catalogue import Catalogue
from series_coverage.index import Estimate
from series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from spec_registry import LiveSpecRegistry
from spec_registry.identity import recompute_identity
from spec_registry.reader import LiveSpecReader
from statvar_members import MemberEnumerator
from tests.engine._fake_coverage import FakeCoverageService, build_coverage_index
from tests.origin_catalogue.fake_catalogue import dev_provenance_nodes, documenting

from ._deps_doubles import settings_with
from ._frame_doubles import _canonical_frame_row, _version_artifact_rows
from ._graph_doubles import FakeMintGraphReader
from ._operation_store import FakeOperationDatasetStore
from ._version_record_store import FakeVersionRecordDatasetStore
from .conftest import FakeDatasetStore
from .test_definition_door import _BASE_URL, _client
from .test_snapshot_lifecycle import _InventoryRecordingArtifactStore

_MEMBER_A = "FamilyMemberA"
_MEMBER_B = "FamilyMemberB"
_RECIPIENT = "country/KEN"
_FACET_ID = "facet1"
_PROVENANCE = "OECD_DAC2A"
_MEASUREMENT_METHOD = "GrantEquivalent"
_UNIT = "USD"

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)
_CSV_BODY = (
    _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_A},{_RECIPIENT},USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_B},{_RECIPIENT},USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,500,,facet1\r\n"
)

_MEMBER_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "populationType": ("DevelopmentFinance",),
    "measuredProperty": ("amount",),
    "observationProperties": ("recipient",),
    "constraintProperties": ("testAxis",),
}

_IDENTITY = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "DevelopmentFinance",
        "measured_property": "amount",
    },
    "slots": [
        {
            "property": "testAxis",
            "binding": {"state": "set", "refs": ["TestAxisA", "TestAxisB"]},
        }
    ],
    "entities": {"recipient": [_RECIPIENT]},
    "requested_window": {"kind": "all"},
}


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _MEMBER_A: {**_MEMBER_ARCS, "testAxis": ("TestAxisA",)},
            _MEMBER_B: {**_MEMBER_ARCS, "testAxis": ("TestAxisB",)},
        },
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
    )


def _sdmx_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def _coverage_service(
    *, stat_vars: tuple[str, ...] = (_MEMBER_A, _MEMBER_B), unit: str = _UNIT
) -> FakeCoverageService:
    """Builds a one-facet index matching `_CSV_BODY` for 2020.

    `unit` overrides the observed unit for converted-base fixtures.
    """
    index = build_coverage_index(
        [(stat_var, _FACET_ID, ABSENT_ENTITY, _RECIPIENT, [2020]) for stat_var in stat_vars],
        role_names={
            stat_var: RoleNames(donor=None, recipient="recipient") for stat_var in stat_vars
        },
        facet_metadata={
            _FACET_ID: FacetMetadata(
                provenance_id=_PROVENANCE, measurement_method=_MEASUREMENT_METHOD, unit=unit
            )
        },
    )
    return FakeCoverageService(index)


def _code_index() -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fixture.example.org",
            exported_at="2026-09-15T00:00:00Z",
            code_counts={"testAxis": 2},
            statvar_shape_counts={},
            content_hash="sha256:fixture",
        ),
        declarations=(
            CodeSystemDeclaration(
                code_system="testAxis",
                hierarchical=False,
                disjoint_from_children=False,
                summable=True,
                absent_reading="not_declared",
                plain_name="test axis",
            ),
        ),
        # `code_index.members`'s index-backed described-arm enumeration
        # (`datasets_api.adapter._resolve_index_members`) matches a posted
        # identity's own slot refs -- always bare dcids, `dfo_spec_kit`'s
        # own identity grammar refuses a `dcid:`-prefixed one outright --
        # directly against `StatVarRow.constraint_properties` values, with
        # no prefix translation in between (mirrors
        # `tests.datasets_api.test_resolve_definition_members_index`'s own
        # fixtures). `CodeRow.dcid` matches that same bare form so decode
        # can look up each value's own label.
        codes=(
            CodeRow(
                dcid="TestAxisA",
                code_system="testAxis",
                code="A",
                label="Axis value A",
                synonyms=(),
                parent=None,
            ),
            CodeRow(
                dcid="TestAxisB",
                code_system="testAxis",
                code="B",
                label="Axis value B",
                synonyms=(),
                parent=None,
            ),
        ),
        statvars=(
            StatVarRow(
                dcid=_MEMBER_A,
                population_type="DevelopmentFinance",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("recipient",),
                constraint_properties={"testAxis": "TestAxisA"},
                provenances=("OECD_DAC2A",),
            ),
            StatVarRow(
                dcid=_MEMBER_B,
                population_type="DevelopmentFinance",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("recipient",),
                constraint_properties={"testAxis": "TestAxisB"},
                provenances=("OECD_DAC2A",),
            ),
        ),
    )


def _code_index_no_summable_axis() -> CodeIndex:
    """Copies `_code_index`'s members with zero summable declarations, so groupby has an empty
    collapse set.
    """
    base = _code_index()
    return CodeIndex(
        stamp=base.stamp,
        declarations=(),
        codes=base.codes,
        statvars=base.statvars,
    )


def _spec_id_and_sidecar(*, window: dict | None = None) -> tuple[str, dict]:
    """`_IDENTITY`'s spec id and sidecar, its `requested_window` replaced by `window`."""
    identity = _IDENTITY if window is None else {**_IDENTITY, "requested_window": window}
    recomputed = recompute_identity(identity)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": identity,
    }


_ALL_WITH_PARTIAL = {"kind": "all", "include": ["partial"]}
"""A window serving the partial periods a test's catalogue marks."""


def _mint(client, *, spec_id: str, sidecar: dict, options: dict) -> dict:
    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": options,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_full_collapse_mints_its_own_content_version_and_records_both():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert collapsed["content_version"] != base["content_version"]
    assert collapsed["definition"]["spec_id"] == spec_id == base["definition"]["spec_id"]

    # The sum is a step of the collapsed version's description record, not a warning.
    assert "stat_vars_summed" not in {w["code"] for w in collapsed["warnings"]}

    # The collapse changes output identity. Materialisation resolves the same two members.
    assert len(collapsed["trace"]["resolved_stat_vars"]) == 2
    assert len(base["trace"]["resolved_stat_vars"]) == 2

    # Two distinct rows under this same identity's single `spec_id`: the raw
    # materialisation and the collapsed rendering both stay independently
    # resolvable.
    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s "
            "ORDER BY content_version",
            (spec_id,),
        )
    recorded_versions = {row["content_version"] for row in rows}
    assert recorded_versions == {base["content_version"], collapsed["content_version"]}


def test_a_repeat_collapsed_mint_answers_from_the_recorded_version(
    monkeypatch: pytest.MonkeyPatch,
):
    """The second mint finds the collapsed version on record and answers from its stored facts,
    with the warnings the first mint returned."""
    persisted_versions: list[str] = []
    persisted_response = current_module.persisted_response

    def _recording_persisted_response(**kwargs):
        persisted_versions.append(kwargs["persisted"].content_version)
        return persisted_response(**kwargs)

    monkeypatch.setattr(current_module, "persisted_response", _recording_persisted_response)
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    options = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}

    first = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    second = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)

    assert persisted_versions == [first["content_version"]]
    assert second["warnings"] == first["warnings"]


_STORED_SUMMED = {
    "code": "stat_vars_summed",
    "severity": "info",
    "message": "The series sums observations from more than one StatVar.",
}


@pytest.mark.parametrize(
    "stored",
    [
        _STORED_SUMMED,
        {
            **_STORED_SUMMED,
            "contributing_member_count": 2,
            "stat_var_ref": "dcid:spec_recorded",
            "stat_var_label": "Label recorded before a code-index re-export",
        },
    ],
    ids=["without_structured_fields", "structured"],
)
def test_a_repeat_collapsed_mint_keeps_a_stored_summed_warning(stored: dict):
    """A collapsed version minted while collapses reported their sum as a warning stores a
    `stat_vars_summed` entry, with or without the structured fields. The re-mint returns it
    unchanged, once, and equals a snapshot read of the same version."""
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    options = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}

    first = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    content_version = first["content_version"]
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps([stored, *cast(list, row["warnings"])]), spec_id, content_version),
        )

    second = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    snapshot = client.get(f"/api/datasets/{spec_id}/{content_version}")
    assert snapshot.status_code == 200, snapshot.text

    assert second["content_version"] == content_version
    assert [w for w in second["warnings"] if w["code"] == "stat_vars_summed"] == [stored]
    assert second["warnings"] == snapshot.json()["warnings"]


def test_a_multi_chunk_group_mint_streams_the_canonical_frame_of_its_single_chunk_run(
    monkeypatch: pytest.MonkeyPatch,
):
    """One member per chunk gives the canonical frame writer two chunks; its stored frame has the
    digest the default single-chunk run stores."""
    chunk_counts: list[int] = []
    render_and_store_canonical_frame = serve_module.render_and_store_canonical_frame

    def _counting_render_and_store_canonical_frame(*, frame_chunks, **kwargs):
        chunks: list[Frame] = list(frame_chunks)
        chunk_counts.append(len(chunks))
        return render_and_store_canonical_frame(frame_chunks=chunks, **kwargs)

    monkeypatch.setattr(
        serve_module,
        "render_and_store_canonical_frame",
        _counting_render_and_store_canonical_frame,
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    frame_digests: list[str] = []
    for target_rows in (100_000, 1):
        monkeypatch.setattr(generation_module, "_FRAME_CHUNK_TARGET_ROWS", target_rows)
        version_store = FakeVersionRecordDatasetStore()
        client = _client(
            graph=_graph(),
            sdmx_transport=_sdmx_transport(),
            version_store=version_store,
            code_index=_code_index(),
            coverage=_coverage_service(),
        )
        manifest = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
        rows = _version_artifact_rows(
            version_store, subject_id=spec_id, content_version=manifest["content_version"]
        )
        frame_digests.append(cast(str, _canonical_frame_row(rows)["artifact_digest"]))

    assert chunk_counts == [1, 2]
    assert frame_digests[0] == frame_digests[1]


def test_a_collapse_writes_the_canonical_frame_of_the_base_and_the_collapsed_version():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    with version_store.transaction() as tx:
        versions = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
    (base_version,) = {row["content_version"] for row in versions} - {collapsed["content_version"]}
    for content_version in (base_version, collapsed["content_version"]):
        _canonical_frame_row(
            _version_artifact_rows(
                version_store, subject_id=spec_id, content_version=content_version
            )
        )


def test_a_full_collapse_reports_the_collapsed_coverage_not_the_raw_one():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    # Two members, same recipient/period, sum to one row.
    assert base["coverage"]["rows"] == 2
    assert collapsed["coverage"]["rows"] == 1
    assert collapsed["series_count"] == 1


_SOLE_IDENTITY = {
    **_IDENTITY,
    "slots": [{"property": "testAxis", "binding": {"state": "set", "refs": ["TestAxisA"]}}],
}


def _spec_id_and_sidecar_sole_member() -> tuple[str, dict]:
    recomputed = recompute_identity(_SOLE_IDENTITY)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": _SOLE_IDENTITY,
    }


def _sole_member_sdmx_transport() -> httpx.MockTransport:
    body = (
        _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_A},{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    )
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )


def test_a_sole_contributor_full_collapse_mints_the_identical_raw_content_version():
    """The single-contributor no-op case: a described-arm spec resolving exactly one member's own
    full collapse produces a frame byte-identical to the raw one, so the
    collapsed `content_version` equals the raw one and only one version
    record is written under this `spec_id` -- exercised end to end through
    `datasets_api.serve` (`POST /api/datasets`), not a synthetic `_reshape`
    fixture.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sole_member_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(stat_vars=(_MEMBER_A,)),
    )
    spec_id, sidecar = _spec_id_and_sidecar_sole_member()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert collapsed["content_version"] == base["content_version"]
    assert "stat_vars_summed" not in {w["code"] for w in collapsed["warnings"]}

    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
    assert {row["content_version"] for row in rows} == {base["content_version"]}


def test_a_by_omitting_stat_var_refuses_when_this_deployment_declares_no_summable_axis():
    """Two described members have no summable axis in this index. Omitting `stat_var` raises
    `rollup_not_summable` because the request asks for one series.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index_no_summable_axis(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    assert base["coverage"]["rows"] == 2

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        },
    )

    assert resp.status_code == 422, resp.text
    problem = resp.json()
    assert problem["code"] == "rollup_not_summable"
    assert problem["pointer"] == "/options/groupby"
    assert "no summable axis" in problem["detail"]


def test_a_sole_contributor_with_no_summable_axis_still_serves_unchanged():
    """With one resolved member, grouping preserves the row even when the index has no
    summable axes.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sole_member_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index_no_summable_axis(),
        coverage=_coverage_service(stat_vars=(_MEMBER_A,)),
    )
    spec_id, sidecar = _spec_id_and_sidecar_sole_member()

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        },
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["coverage"]["rows"] == 1


def _marking(serve_catalogue: Callable[[Catalogue], None], mark: str) -> None:
    """Serve a catalogue documenting `_PROVENANCE` with `mark` partial."""
    arcs = {**dev_provenance_nodes()["provenance/OECDDAC2A"], "partialObservationDate": (mark,)}
    serve_catalogue(documenting({_PROVENANCE: arcs}))


def _records(version_store: FakeVersionRecordDatasetStore) -> dict[str, dict[str, object]]:
    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version, incomplete_after, frame_summed FROM datasets.version_record"
        )
    return {row["content_version"]: row for row in rows}


def _partial(stat_vars: list[str], mark: str) -> list[dict[str, object]]:
    return [
        {
            "provenance": _PROVENANCE,
            "stat_vars": stat_vars,
            "source": _PROVENANCE,
            "status": "partial",
            "partial_period": mark,
        }
    ]


def test_a_summed_version_stores_the_raw_judgement_of_its_rows(
    serve_catalogue: Callable[[Catalogue], None],
) -> None:
    """The source marks 2020 partial and the window opts in to it. The sum of both members
    names its row by the spec id under the members' provenance, so it is partial from the
    members' mark."""
    _marking(serve_catalogue, "2020")
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar(window=_ALL_WITH_PARTIAL)

    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    recorded = _records(version_store)
    summed = recorded.pop(collapsed["content_version"])
    (raw,) = recorded.values()
    assert summed["frame_summed"]
    assert raw["incomplete_after"] == _partial([f"dcid:{_MEMBER_A}", f"dcid:{_MEMBER_B}"], "2020")
    assert summed["incomplete_after"] == _partial([f"dcid:{spec_id}"], "2020")


_PADDING_ROWS = 20_000
_PADDED_CSV_BODY = (
    _CSV_BODY
    + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,UnrequestedVar,{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,{1000 + row % 2000},1,,facet1\r\n"
        for row in range(_PADDING_ROWS)
    )
).encode()
"""`_CSV_BODY` and rows of a StatVar no member names, which the fetch reads and drops."""

_PIECE_BYTES = 16_384


def _piecewise_sdmx_transport(pieces_read: list[int]) -> httpx.MockTransport:
    """Serves `_PADDED_CSV_BODY` as a stream of `_PIECE_BYTES` pieces, noting each piece in
    `pieces_read` as the reader asks for it."""

    def pieces():
        for start in range(0, len(_PADDED_CSV_BODY), _PIECE_BYTES):
            pieces_read.append(start)
            yield _PADDED_CSV_BODY[start : start + _PIECE_BYTES]

    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=pieces(),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


@pytest.mark.parametrize(
    ("by", "folds"),
    [
        pytest.param(["recipient"], True, id="folds"),
        pytest.param(["recipient", "testAxis", "stat_var"], False, id="keeps-every-stat-var"),
    ],
)
def test_an_async_groupby_past_the_worker_fold_ceiling_stops_its_fetch_only_where_it_folds(
    monkeypatch: pytest.MonkeyPatch, by: list[str], folds: bool
):
    """An async groupby estimated past the worker's fold ceiling and within `async_max_rows`
    is queued. Its run caps the build's raw-fetch guard at the fold ceiling where the render
    folds (`current._build_fold_ceiling`), so a groupby that sums its StatVars stops reading
    the SDMX body a few pieces in and refuses `over_ceiling` (`rows`, cap the fold ceiling)
    before the frame is built. A groupby that keeps every StatVar reads the whole body and
    completes. The run's settings hold the worker's ceiling as the operations worker gives it
    (`worker_app._live_deps_factory`), at one row, under a 2-row frame."""
    # A small block keeps pyarrow's read-ahead to a few pieces of the body.
    monkeypatch.setattr(dc_sdmx_client, "_STREAM_BATCH_BLOCK_SIZE", 4_096)
    settings = settings_with(DatasetsBuildSettings(), {"groupby_fold_max_rows": 1})
    estimate = Estimate(rows=settings.worker_groupby_fold_max_rows + 200_000, requests=1)
    assert estimate.rows <= settings.async_max_rows
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
    monkeypatch.setattr(kinds.spec_id, "sync_estimate", lambda *_, **__: estimate)
    monkeypatch.setattr(worker_module, "sync_estimate", lambda *_, **__: estimate)
    spec_store = FakeDatasetStore()
    version_store = FakeVersionRecordDatasetStore()
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore())
    client = _client(
        graph=_graph(),
        store=spec_store,
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
        settings=settings,
        operation_store=operation_store,
        task_client=FakeTaskClient(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    queued = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": by, "op": "sum"}},
        },
    )
    assert queued.status_code == 202, queued.text
    operation_id = queued.json()["operation"]["operation_id"]
    claimed = operation_store.claim(
        operation_id, submission_count=0, lease_seconds=60, final_delivery=False
    )
    assert claimed is not None
    pieces_read: list[int] = []
    graph = _graph()
    deps = DefinitionDeps(
        registry=LiveSpecRegistry(store=spec_store),
        spec_reader=LiveSpecReader(store=spec_store),
        graph=graph,
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_piecewise_sdmx_transport(pieces_read)),
        artifact_store=_InventoryRecordingArtifactStore(
            inventory=LiveArtifactInventory(store=version_store)
        ),
        materialiser_build="test-build",
        capability_version="dset_test",
        ceiling=1_000_000,
        member_concurrency=1,
        enumerator=MemberEnumerator(),
        enrichment=EnrichmentLookup(graph),
        code_index=_code_index(),
        rate_cache=RateTableCache(),
        coverage=_coverage_service(),
        version_writer=LiveVersionRecordWriter(store=version_store),
        snapshot_reader=LiveSnapshotReader(store=version_store),
        head_recheck_interval=timedelta(seconds=settings.head_recheck_seconds),
        head_max_age=timedelta(seconds=settings.head_max_age_seconds),
        settings=settings,
    )

    run_operation(operation=claimed, deps=deps, operation_store=operation_store)

    ran = operation_store.get(operation_id)
    assert ran is not None
    body_pieces = -(-len(_PADDED_CSV_BODY) // _PIECE_BYTES)
    if folds:
        assert ran.state == "failed"
        assert ran.refusal is not None
        assert (ran.refusal.code, ran.refusal.ceiling_kind, ran.refusal.cap) == (
            "over_ceiling",
            "rows",
            1,
        )
        assert len(pieces_read) < body_pieces / 4
        assert _records(version_store) == {}
    else:
        assert ran.state == "done"
        assert len(pieces_read) == body_pieces
