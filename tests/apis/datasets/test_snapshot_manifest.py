"""Tests snapshot refusals, manifest fields and download links, output options, route grammar,
and cache headers through `read_snapshot_manifest` and the HTTP door, and the file names a
download link signs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.stored.files import resolve_link
from dfo_apis.datasets.doors.stored.snapshot import (
    build_snapshot_door,
)
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp, stored_judged
from dfo_apis.datasets.render.renditions import (
    DATA_LAYOUT_VERSION,
    FRAME_LAYOUT,
    LAYOUT_KEY,
    RENDITION_KEY,
    rendition_token,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.snapshots import (
    read_snapshot_currency,
    read_snapshot_manifest,
)
from dfo_apis.datasets.versions.manifests.manifest import manifest_facts
from dfo_apis.datasets.versions.storage.version_store import enriched_rendering_key, rendering_key
from dfo_apis.datasets.wire.codes.snapshot import (
    ArtifactExpired,
    SpecNotFound,
)
from dfo_apis.datasets.wire.models.manifest import (
    CitationModel,
    CoverageModel,
    DefinitionModel,
    FactsKey,
    Manifest,
    facts_row,
)
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    NullVersionRecordWriter,
    RenderingName,
    VersionRecord,
    VersionWrite,
    WrittenVersion,
)
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.inventory import InventoryEntry
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    Revocation,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.output.profile import compute_output_profile
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import fake_deps, fake_deps_cell
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._snapshot_doubles import (
    _NOW,
    FakeSnapshotReader,
    FakeSpecReader,
    _location,
    _store_and_locate,
    _version,
    make_client_for_door,
    version_body,
)
from tests.apis.datasets._version_facts import facts_from_body

_STAT_VAR_A = "dcid:GrantA"
# A bundle rendered under the current settings carries this rendition.
_RENDITION = rendition_token(DatasetsBuildSettings().site)
# The digest the serving code index carries. A file linked before it existed sits under the
# unsalted key (`_before_the_digest`), one rendered since under the salted one.
_DIGEST = get_index().enrichment_digest


def _before_the_digest(rendering: Mapping[str, object]) -> str:
    """The key a file of `rendering` was linked under before links carried the code index's
    digest."""
    return rendering_key(rendering)


def _output_options_fixture_frame(*, stat_var: str = _STAT_VAR_A):
    return build_frame(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": stat_var,
                "recipient": "country/KEN",
                "unit": "USD",
                "measurementMethod": "GrantEquivalent",
                "provenance": "OECD_DAC2A",
                "time_period": "2015",
                "value": 1000.0,
            },
            {
                "stat_var": stat_var,
                "recipient": "country/KEN",
                "unit": "USD",
                "measurementMethod": "GrantEquivalent",
                "provenance": "OECD_DAC2A",
                "time_period": "2016",
                "value": 1500.0,
            },
        ],
    )


def _output_options_fixture_profile(*, stat_var: str = _STAT_VAR_A):
    return compute_output_profile(
        _output_options_fixture_frame(stat_var=stat_var),
        role_columns=("recipient",),
        enrichment=EnrichmentLookup(FakeMintGraphReader()),
        parties={},
    )


def _minimal_manifest_kwargs() -> dict[str, object]:
    return {
        "content_version": "cv1",
        "prepared_at": "2026-01-01T00:00:00Z",
        "coverage": CoverageModel(rows=2, dimensions=[]),
        "citation": CitationModel(text="", sources=[]),
        "trace": {},
        "artifacts": [],
    }


def test_unregistered_id_refuses_spec_not_found():
    with pytest.raises(SpecNotFound):
        read_snapshot_manifest(
            id="spec_unknown",
            content_version="cv1",
            spec_reader=FakeSpecReader(),
            snapshot_reader=FakeSnapshotReader(),
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_registered_id_with_no_version_at_that_content_version_refuses_snapshot_not_found():
    with pytest.raises(SnapshotNotFound):
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv_unknown",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=FakeSnapshotReader(versions={("spec_a", "cv1"): _version()}),
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_a_revoked_version_refuses_snapshot_revoked_even_with_servable_artifacts():
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [_location(stored_at=_NOW)]},
        revocations={("spec_a", "cv1"): Revocation(reason="takedown", revoked_at=_NOW)},
    )
    with pytest.raises(SnapshotRevoked):
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv1",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_a_collapsed_versions_row_names_its_base_content_version():
    """Sets `base_content_version` directly on a `StoredVersion` for a collapsed version."""
    body = {
        **_minimal_manifest_kwargs(),
        "definition": {
            "schema_version": 1,
            "spec_id": "spec_a",
            "identity": {"identity_version": "spec1"},
        },
        "content_version": "cv_collapsed",
        "prepared_at": "2026-01-01T00:00:00Z",
    }
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"collapsed-bytes")
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv_collapsed"): _version(
                facts=facts_from_body(body),
                content_version="cv_collapsed",
                base_content_version="cv1",
            )
        },
        locations={("spec_a", "cv_collapsed"): [location]},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv_collapsed",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert manifest.content_version == "cv_collapsed"


def test_a_collapsed_version_refuses_snapshot_revoked_when_its_base_version_is_revoked():
    """Revoking the base version also revokes its collapsed version, since revocations are
    keyed by subject and content version.
    """
    body = {
        **_minimal_manifest_kwargs(),
        "definition": {
            "schema_version": 1,
            "spec_id": "spec_a",
            "identity": {"identity_version": "spec1"},
        },
        "content_version": "cv_collapsed",
        "prepared_at": "2026-01-01T00:00:00Z",
    }
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv_collapsed"): _version(
                facts=facts_from_body(body),
                content_version="cv_collapsed",
                base_content_version="cv1",
            )
        },
        locations={("spec_a", "cv_collapsed"): [_location(stored_at=_NOW)]},
        revocations={("spec_a", "cv1"): Revocation(reason="base-takedown", revoked_at=_NOW)},
    )

    with pytest.raises(SnapshotRevoked) as exc_info:
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv_collapsed",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )
    # The error names the requested collapsed version and the base version's reason.
    assert exc_info.value.content_version == "cv_collapsed"
    assert exc_info.value.reason == "base-takedown"


def test_a_collapsed_version_serves_fine_when_only_an_unrelated_version_is_revoked():
    """A revocation for an unrelated version leaves the collapsed version servable."""
    body = {
        **_minimal_manifest_kwargs(),
        "definition": {
            "schema_version": 1,
            "spec_id": "spec_a",
            "identity": {"identity_version": "spec1"},
        },
        "content_version": "cv_collapsed",
        "prepared_at": "2026-01-01T00:00:00Z",
    }
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"collapsed-bytes")
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv_collapsed"): _version(
                facts=facts_from_body(body),
                content_version="cv_collapsed",
                base_content_version="cv1",
            )
        },
        locations={("spec_a", "cv_collapsed"): [location]},
        revocations={("spec_a", "cv_other"): Revocation(reason="unrelated", revoked_at=_NOW)},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv_collapsed",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )
    assert manifest.content_version == "cv_collapsed"


def test_read_snapshot_currency_also_refuses_when_the_base_version_is_revoked():
    body = {
        **_minimal_manifest_kwargs(),
        "definition": {
            "schema_version": 1,
            "spec_id": "spec_a",
            "identity": {"identity_version": "spec1"},
        },
        "content_version": "cv_collapsed",
        "prepared_at": "2026-01-01T00:00:00Z",
    }
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv_collapsed"): _version(
                facts=facts_from_body(body),
                content_version="cv_collapsed",
                base_content_version="cv1",
            )
        },
        revocations={("spec_a", "cv1"): Revocation(reason="base-takedown", revoked_at=_NOW)},
    )

    with pytest.raises(SnapshotRevoked) as exc_info:
        read_snapshot_currency(
            id="spec_a",
            content_version="cv_collapsed",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            code_index=get_index(),
        )
    assert exc_info.value.content_version == "cv_collapsed"
    assert exc_info.value.reason == "base-takedown"


def test_every_working_artifact_expired_and_none_pinned_refuses_artifact_expired():
    from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION

    long_ago = _NOW - WORKING_TIER_RETENTION - WORKING_TIER_RETENTION
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [_location(stored_at=long_ago)]},
    )
    with pytest.raises(ArtifactExpired):
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv1",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_a_version_with_zero_artifacts_ever_linked_also_refuses_artifact_expired():
    reader = FakeSnapshotReader(versions={("spec_a", "cv1"): _version()})
    with pytest.raises(ArtifactExpired):
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv1",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_an_expired_listable_rendering_refuses_artifact_expired_despite_an_unexpired_frame1_row():
    """Expiry checks listable locations. The frame1 row is filtered before
    `select_servable_locations`, leaving the expired CSV as the only candidate.
    """
    from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION

    long_ago = _NOW - WORKING_TIER_RETENTION - WORKING_TIER_RETENTION
    csv_location = _location(stored_at=long_ago, media_type="text/csv")
    frame1_location = _location(
        digest="sha256:frame1",
        rendering_key="rk-frame1",
        rendering={"format": "frame1"},
        media_type=FRAME1_MEDIA_TYPE,
        stored_at=_NOW,
    )
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [csv_location, frame1_location]},
    )
    with pytest.raises(ArtifactExpired):
        read_snapshot_manifest(
            id="spec_a",
            content_version="cv1",
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            now=lambda: _NOW,
            settings=DatasetsBuildSettings(),
            enrichment_digest=None,
            code_index=get_index(),
        )


def test_a_pinned_artifact_is_always_servable_regardless_of_age():
    from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION

    long_ago = _NOW - WORKING_TIER_RETENTION - WORKING_TIER_RETENTION
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"data", tier=Tier.pinned, stored_at=long_ago)
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert len(manifest.artifacts) == 1
    assert manifest.artifacts[0].tier == "pinned"
    assert manifest.artifacts[0].artifact_digest == location.artifact_digest


def test_two_renderings_sharing_one_digest_both_survive_on_the_wire_manifest():
    """Two renderings can share a digest while remaining distinct manifest entries.

    The HTTP response verifies that the read path preserves both options.
    """
    store = FakeArtifactStore()
    stored = store.put(b"identical-bytes-two-renderings", tier=Tier.working)
    csv_location = _location(
        digest=stored.digest,
        rendering={"format": "csv"},
    )
    parquet_location = _location(
        digest=stored.digest,
        rendering={"format": "parquet", "bundle": True, RENDITION_KEY: _RENDITION},
    )
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [csv_location, parquet_location]},
    )
    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 200, resp.text
    artifacts = resp.json()["artifacts"]
    assert len(artifacts) == 2
    assert {artifact["artifact_digest"] for artifact in artifacts} == {stored.digest}
    assert {artifact["rendering"]["format"] for artifact in artifacts} == {"csv", "parquet"}


@pytest.mark.parametrize(
    ("rendering", "media_type", "listed"),
    [
        ({"format": "frame1"}, FRAME1_MEDIA_TYPE, ["text/csv"]),
        (
            {"format": "frame"},
            "application/vnd.apache.parquet",
            ["text/csv", "application/vnd.apache.parquet"],
        ),
    ],
    ids=["frame1", "canonical-frame"],
)
def test_a_snapshot_lists_the_canonical_frame_after_the_csv_and_never_frame1(
    rendering: dict[str, object], media_type: str, listed: list[str]
):
    """frame1 is internal by its media type. The canonical frame is listed under its own
    rendering and stable download link, after the requested files."""
    store = FakeArtifactStore()
    frame_location = _store_and_locate(
        store,
        b"frame-bytes",
        rendering_key="rk-frame",
        rendering=rendering,
        media_type=media_type,
    )
    csv_location = _store_and_locate(store, b"csv-bytes", media_type="text/csv")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [frame_location, csv_location]},
    )
    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 200, resp.text
    artifacts = resp.json()["artifacts"]
    assert [artifact["media_type"] for artifact in artifacts] == listed
    assert artifacts[0]["artifact_digest"] == csv_location.artifact_digest
    if len(artifacts) == 2:
        assert artifacts[1]["rendering"] == {"format": "frame"}
        assert artifacts[1]["url"] == (
            f"/api/datasets/spec_a/cv1/files/{frame_location.artifact_digest}"
        )


def test_servable_artifacts_carry_their_download_links_and_the_stored_body_round_trips():
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"csv-bytes")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert manifest.content_version == "cv1"
    assert manifest.definition is not None
    assert manifest.definition.spec_id == "spec_a"
    assert len(manifest.artifacts) == 1
    artifact = manifest.artifacts[0]
    assert artifact.artifact_digest == location.artifact_digest
    assert artifact.tier == "working"
    assert artifact.url == f"/api/datasets/spec_a/cv1/files/{location.artifact_digest}"
    assert store.signings == []


def _cited(*sources: tuple[str, str]) -> dict[str, object]:
    return {"text": "", "sources": [{"ref": ref, "label": label} for ref, label in sources]}


def _download_file_names(
    *, id: str, version: StoredVersion, locations: list[StoredArtifactLocation]
) -> dict[str, str]:
    """Each artifact's `Content-Disposition`, as its download link signs it, keyed by its
    rendering's repr."""
    store = FakeArtifactStore()
    stored = [
        _store_and_locate(
            store,
            repr(location.rendering).encode(),
            rendering_key=location.rendering_key,
            rendering=location.rendering,
            media_type=location.media_type,
        )
        for location in locations
    ]
    deps = fake_deps(
        spec_reader=FakeSpecReader(spec_ids=[id]),
        snapshot_reader=FakeSnapshotReader(
            versions={(id, version.content_version): version},
            locations={(id, version.content_version): stored},
        ),
        artifact_store=store,
        now=lambda: _NOW,
    )
    for location in stored:
        resolve_link(
            id=id,
            content_version=version.content_version,
            digest=location.artifact_digest,
            deps=deps,
        )
    return {
        repr(location.rendering): store.signed_headers[(Tier.working, location.artifact_digest)][1]
        for location in stored
    }


_CRS_CV = "cv_5c9dfd37e657d3a3c7000cc6acf49c43"


_LONG_CSV = {"bundle": False, "format": "csv", LAYOUT_KEY: DATA_LAYOUT_VERSION}
_PIVOT = {"index": "time_period", "columns": "stat_var"}


def test_a_standalone_version_names_its_artifacts_by_source_first_mint_date_and_version():
    """Each rendering that reshapes the default table names its shape before the version tag,
    so no two artifacts of one version share a download name. The long table keeps its name."""
    bundle = {"bundle": True, "format": "csv", RENDITION_KEY: _RENDITION}
    shaped = {
        "pivot": {**_LONG_CSV, "pivot": _PIVOT},
        "transposed pivot": {**_LONG_CSV, "pivot": {"index": "stat_var", "columns": "time_period"}},
        "frame layout": {"bundle": False, "format": "parquet", LAYOUT_KEY: FRAME_LAYOUT},
        "columns": {**_LONG_CSV, "columns": ["time_period", "value"]},
        "groupby": {**_LONG_CSV, "groupby": {"by": ["stat_var"], "op": "sum"}},
        "incomplete": {**_LONG_CSV, "metadata": "incomplete"},
        "pivoted bundle": {**bundle, "pivot": _PIVOT},
    }
    media_types = {
        "frame layout": "application/vnd.apache.parquet",
        "pivoted bundle": "application/zip",
    }
    body = {
        **version_body(),
        "content_version": _CRS_CV,
        "prepared_at": "2026-10-04T09:00:00Z",
        "citation": _cited(
            ("provenance/OECDCreditorReportingSystem", "OECD Creditor Reporting System (CRS)")
        ),
    }
    version = StoredVersion(
        subject_id="spec_a",
        subject_kind="spec",
        content_version=_CRS_CV,
        schema_version=1,
        facts=facts_from_body(body),
    )

    names = _download_file_names(
        id="spec_a",
        version=version,
        locations=[
            _location(rendering=bundle, media_type="application/zip"),
            _location(rendering={"bundle": False, "format": "csv"}, media_type="text/csv"),
            _location(
                rendering={"statistics": "series"}, media_type="application/vnd.apache.parquet"
            ),
            _location(rendering={"format": "frame"}, media_type="application/vnd.apache.parquet"),
            _location(rendering=_LONG_CSV, media_type="text/csv"),
            *(
                _location(rendering=rendering, media_type=media_types.get(label, "text/csv"))
                for label, rendering in shaped.items()
            ),
        ],
    )

    prefix = 'attachment; filename="dfo_oecd-creditor-reporting-system_2026-10-04'
    assert names == {
        repr(bundle): f'{prefix}_csv_5c9dfd.zip"',
        repr({"bundle": False, "format": "csv"}): f'{prefix}_5c9dfd.csv"',
        repr({"statistics": "series"}): f'{prefix}_series-statistics_5c9dfd.parquet"',
        repr({"format": "frame"}): f'{prefix}_frame_5c9dfd.parquet"',
        repr(_LONG_CSV): f'{prefix}_5c9dfd.csv"',
        repr(shaped["pivot"]): f'{prefix}_pivot-9c1fe3_5c9dfd.csv"',
        repr(shaped["transposed pivot"]): f'{prefix}_pivot-eaf356_5c9dfd.csv"',
        repr(shaped["frame layout"]): f'{prefix}_frame-621641_5c9dfd.parquet"',
        repr(shaped["columns"]): f'{prefix}_columns-0311dc_5c9dfd.csv"',
        repr(shaped["groupby"]): f'{prefix}_groupby-0a5418_5c9dfd.csv"',
        repr(shaped["incomplete"]): f'{prefix}_incomplete-b40b02_5c9dfd.csv"',
        repr(shaped["pivoted bundle"]): f'{prefix}_csv_pivot-9c1fe3_5c9dfd.zip"',
    }


def test_a_version_citing_no_source_names_its_artifacts_dataset():
    bundle = {"bundle": True, "format": "xlsx", RENDITION_KEY: _RENDITION}
    names = _download_file_names(
        id="spec_a",
        version=_version(),
        locations=[_location(rendering=bundle, media_type="application/zip")],
    )

    assert names == {repr(bundle): ('attachment; filename="dfo_dataset_2026-01-01_xlsx_cv1.zip"')}


# --- `output_options`: derived fresh from the stored `output_profile`
# at every read ---


def test_a_stored_profile_derives_output_options_from_the_current_capability_document():
    profile = _output_options_fixture_profile()
    manifest = Manifest(
        definition=DefinitionModel(schema_version=1, spec_id="spec_a", identity={}),
        **_minimal_manifest_kwargs(),
    )
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"csv-bytes")
    reader = FakeSnapshotReader(
        versions={
            ("spec_a", "cv1"): _version(facts=manifest_facts(manifest, output_profile=profile))
        },
        locations={("spec_a", "cv1"): [location]},
    )

    read_manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert read_manifest.output_options is not None
    assert read_manifest.output_options.capability_version == DATASETS_CAPABILITY_VERSION
    assert [c.name for c in read_manifest.output_options.columns] == [
        c.name for c in profile.columns
    ]


def test_a_legacy_stored_body_without_an_output_profile_serves_with_output_options_absent():
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"csv-bytes")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},  # no "output_profile" key at all
        locations={("spec_a", "cv1"): [location]},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert manifest.output_options is None

    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 200, resp.text
    assert "output_options" not in resp.json()


# --- Route grammar: the {id:dfo_spec_id} convertor ---


@pytest.mark.parametrize("subject_id", ["not-a-valid-id", "col_a"])
def test_an_id_outside_the_grammar_refuses_the_platforms_own_not_found_before_the_handler(
    subject_id: str,
):
    """`SpecIdConvertor` sends any id outside the `spec_` namespace, a retired collection's
    `col_` id included, to the platform's generic `not_found` response."""
    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=FakeSnapshotReader(),
            artifact_store=FakeArtifactStore(),
        )
    )
    client = make_client_for_door(door)

    resp = client.get(f"/api/datasets/{subject_id}/cv1")

    assert resp.status_code == 404, resp.text
    assert resp.json()["code"] == "not_found"


def test_a_well_formed_but_unregistered_id_still_refuses_spec_not_found():
    """A `spec_`-prefixed id passes the convertor but names nothing durable.
    This door's own `spec_not_found` refusal fires, unchanged by the
    grammar constraint.
    """
    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=FakeSnapshotReader(),
            artifact_store=FakeArtifactStore(),
        )
    )
    client = make_client_for_door(door)

    resp = client.get("/api/datasets/spec_totally_unregistered/cv1")

    assert resp.status_code == 404, resp.text
    assert resp.json()["code"] == "spec_not_found"


# --- Cache-Control: every response is read fresh, so a cache never hands back a listing of an
# artifact revoked or expired since.


# --- `rendering_key`: narrows to one stored rendering, for the definition door's own head-hit
# path. Listing signs nothing.


def _three_renderings_reader() -> tuple[
    FakeArtifactStore, FakeSnapshotReader, list[StoredArtifactLocation]
]:
    store = FakeArtifactStore()
    locations = [
        _store_and_locate(store, b"csv-bytes", rendering_key="rk-csv", media_type="text/csv"),
        _store_and_locate(
            store,
            b"parquet-bytes",
            rendering_key="rk-parquet",
            media_type="application/vnd.apache.parquet",
        ),
        _store_and_locate(
            store,
            b"zip-bytes",
            rendering_key="rk-zip",
            rendering={"format": "csv", "bundle": True, RENDITION_KEY: _RENDITION},
            media_type="application/zip",
        ),
    ]
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): locations},
    )
    return store, reader, locations


def test_rendering_key_left_none_lists_every_rendering():
    store, reader, locations = _three_renderings_reader()

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert {a.artifact_digest for a in manifest.artifacts} == {
        loc.artifact_digest for loc in locations
    }
    assert store.signings == []


def test_rendering_key_narrows_to_the_one_matching_rendering():
    store, reader, locations = _three_renderings_reader()
    target = locations[1]

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        rendering_keys=lambda _: (target.rendering_key,),
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert len(manifest.artifacts) == 1
    assert manifest.artifacts[0].artifact_digest == target.artifact_digest
    assert store.signings == []


def test_rendering_key_matching_nothing_returns_empty_artifacts_with_no_error():
    store, reader, _locations = _three_renderings_reader()

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        rendering_keys=lambda _: ("rk-does-not-exist",),
        settings=DatasetsBuildSettings(),
        enrichment_digest=None,
        code_index=get_index(),
    )

    assert manifest.artifacts == []
    assert store.signings == []


def test_a_successful_snapshot_response_carries_cache_control_no_store():
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"cache-control-data")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )
    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("tier", "listed"),
    [(Tier.working, ["current", "statistics"]), (Tier.pinned, ["current", "old", "statistics"])],
    ids=["unpinned-is-left-out", "pinned-follows-the-current-bundle"],
)
def test_a_bundle_from_before_renditions_is_listed_only_when_pinned_after_the_current_one(
    tier: Tier, listed: list[str]
):
    """The reader lists the old bundle first; the snapshot puts the current layout first and
    keeps the statistics artifact last."""
    store = FakeArtifactStore()
    zip_type = "application/zip"
    locations = {
        "old": _store_and_locate(
            store,
            b"old-zip",
            tier=tier,
            rendering={"format": "csv", "bundle": True},
            rendering_key=_before_the_digest({"format": "csv", "bundle": True}),
            media_type=zip_type,
        ),
        "current": _store_and_locate(
            store,
            b"current-zip",
            rendering={"format": "csv", "bundle": True, RENDITION_KEY: _RENDITION},
            media_type=zip_type,
        ),
        "statistics": _store_and_locate(
            store,
            b"statistics",
            rendering={"statistics": "series"},
            media_type="application/vnd.apache.parquet",
        ),
    }
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): list(locations.values())},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=_DIGEST,
        code_index=get_index(),
    )

    assert [a.artifact_digest for a in manifest.artifacts] == [
        locations[name].artifact_digest for name in listed
    ]


def test_a_bare_file_in_an_old_layout_stays_listed_after_the_current_one():
    """The reader lists the canonical frame and the old-layout file first. The snapshot puts
    the current long layout first, then the frame-layout file, keeps the old file listed
    unpinned, lists the canonical frame after every requested file, and keeps the statistics
    artifact last."""
    store = FakeArtifactStore()
    locations = {
        "canonical": _store_and_locate(
            store,
            b"canonical-frame",
            rendering={"format": "frame"},
            media_type="application/vnd.apache.parquet",
        ),
        "old": _store_and_locate(
            store,
            b"old-csv",
            rendering={"format": "csv", "bundle": False},
            rendering_key=_before_the_digest({"format": "csv", "bundle": False}),
            media_type="text/csv",
        ),
        "frame": _store_and_locate(
            store,
            b"frame-parquet",
            rendering={"format": "parquet", "bundle": False, LAYOUT_KEY: FRAME_LAYOUT},
            media_type="application/vnd.apache.parquet",
        ),
        "current": _store_and_locate(
            store,
            b"current-csv",
            rendering={"format": "csv", "bundle": False, LAYOUT_KEY: DATA_LAYOUT_VERSION},
            media_type="text/csv",
        ),
        "statistics": _store_and_locate(
            store,
            b"statistics",
            rendering={"statistics": "series"},
            media_type="application/vnd.apache.parquet",
        ),
    }
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): list(locations.values())},
    )

    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=_DIGEST,
        code_index=get_index(),
    )

    assert [a.artifact_digest for a in manifest.artifacts] == [
        locations[name].artifact_digest
        for name in ("current", "frame", "old", "canonical", "statistics")
    ]


def _listing(locations: list[StoredArtifactLocation]) -> list[str]:
    """The digests a snapshot read lists for a version holding `locations`, under the packaged
    digest."""
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): locations}
    )
    manifest = read_snapshot_manifest(
        id="spec_a",
        content_version="cv1",
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        now=lambda: _NOW,
        settings=DatasetsBuildSettings(),
        enrichment_digest=_DIGEST,
        code_index=get_index(),
    )
    return [a.artifact_digest for a in manifest.artifacts]


def test_a_version_holding_only_a_pinned_file_linked_before_the_digest_lists_it():
    """A pinned citation whose working copies have aged out answers from its pinned file, which
    was linked under the unsalted key. It lists, and does not answer `artifact_expired`."""
    store = FakeArtifactStore()
    rendering = {"format": "csv", "bundle": False, LAYOUT_KEY: DATA_LAYOUT_VERSION}
    pinned = _store_and_locate(
        store,
        b"pinned-csv",
        tier=Tier.pinned,
        rendering=rendering,
        rendering_key=_before_the_digest(rendering),
    )

    assert _listing([pinned]) == [pinned.artifact_digest]


def test_a_file_linked_before_the_digest_is_hidden_only_by_a_twin_linked_under_it():
    store = FakeArtifactStore()
    rendering = {"format": "csv", "bundle": False, LAYOUT_KEY: DATA_LAYOUT_VERSION}
    before = _store_and_locate(
        store, b"before", rendering=rendering, rendering_key=_before_the_digest(rendering)
    )
    twin = _store_and_locate(
        store,
        b"after",
        rendering=rendering,
        rendering_key=enriched_rendering_key(rendering, _DIGEST),
    )

    assert _listing([before]) == [before.artifact_digest]
    assert _listing([before, twin]) == [twin.artifact_digest]


def _file_facts(rows: int) -> dict[str, object]:
    """Move facts of a frame of `rows` rows, nulls kept, as a row stores them."""
    return {
        "version": 2,
        "rows": rows,
        "periods": {"count": 1, "first": "2021", "last": "2021", "complete_through": "2021"},
        "units": 1,
        "stat_vars": 1,
        "facets_uniform": True,
        "additive_across_entities": None,
        "dimensionless": None,
        "ordinal": False,
        "composed_unit": False,
        "summed_read": None,
        "sum_all": None,
        "roles": [],
        "calls": [],
    }


@pytest.mark.parametrize(
    ("cut", "shared"),
    [("different", False), ("none", False), ("truncated", False), ("same", True)],
)
def test_a_version_whose_files_state_different_facts_lists_each_files_own(
    cut: str, shared: bool
) -> None:
    """The manifest's shared `move_facts` holds only when every listed bare frame-layout
    Parquet file states the same facts. When a second one states different facts, or none
    under the serving index, it is absent and each entry states its own file's, nulls kept.
    Stored facts lacking a member (`sum_all` here) are unreadable, so that file states none
    rather than a null that reads as a passing check. A CSV file, which never states facts,
    leaves the shared facts as they are."""
    store = FakeArtifactStore()
    frame = {"format": "parquet", "bundle": False, LAYOUT_KEY: FRAME_LAYOUT}
    stamp = serving_facts_stamp(get_index())
    judged = stored_judged(_version())
    assert judged is not None
    renderings = {
        "whole": frame,
        "cut": {**frame, "columns": ["recipient"]},
        "csv": {"format": "csv", "bundle": False, LAYOUT_KEY: DATA_LAYOUT_VERSION},
    }
    facts = {
        "whole": _file_facts(6),
        "cut": {
            "different": _file_facts(2),
            "none": None,
            "truncated": {k: v for k, v in _file_facts(2).items() if k != "sum_all"},
            "same": _file_facts(6),
        }[cut],
    }
    locations: dict[str, StoredArtifactLocation] = {}
    for name, rendering in renderings.items():
        stored = store.put(name.encode(), tier=Tier.working)
        locations[name] = _location(
            digest=stored.digest,
            rendering=rendering,
            media_type="text/csv" if name == "csv" else "application/vnd.apache.parquet",
            move_facts=()
            if name not in facts
            else (
                facts_row(
                    artifact_digest=stored.digest,
                    key=FactsKey(stamp=stamp, judged=judged),
                    facts=facts[name],
                ),
            ),
        )
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): list(locations.values())},
    )
    client = make_client_for_door(
        build_snapshot_door(
            deps=fake_deps_cell(
                spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
                snapshot_reader=reader,
                artifact_store=store,
                now=lambda: _NOW,
            )
        )
    )

    resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body.get("move_facts") == (facts["whole"] if shared else None)
    stated = {
        artifact["artifact_digest"]: artifact.get("move_facts") for artifact in body["artifacts"]
    }
    assert stated == {
        locations[name].artifact_digest: None
        if (name, cut) == ("cut", "truncated")
        else facts.get(name)
        for name in ("whole", "cut", "csv")
    }


# --- `GET /api/datasets/{id}/{content_version}/definition`: the stored version's definition,
# read as the snapshot route reads the version, with no artifact listed.


class _QuarantiningSpecReader(FakeSpecReader):
    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")


class _WriteRecordingWriter(NullVersionRecordWriter):
    """Names each version-store write it is sent, in order."""

    def __init__(self) -> None:
        self.writes: list[str] = []

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> bool:
        self.writes.append("record_version")
        return super().record_version(record, trace_id=trace_id)

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> str:
        self.writes.append("record_artifact")
        return super().record_artifact(
            subject_id=subject_id,
            content_version=content_version,
            artifact=artifact,
            trace_id=trace_id,
        )

    def record_move_facts(
        self, *, subject_id: str, content_version: str, move_facts: Mapping[str, object]
    ) -> None:
        self.writes.append("record_move_facts")

    def write_inventory(
        self, entries: Sequence[InventoryEntry], *, subject_id: str, content_version: str
    ) -> None:
        self.writes.append("write_inventory")

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        self.writes.append("write_version")
        return super().write_version(write, trace_id=trace_id)

    def record_rendering_names(self, names: Sequence[RenderingName]) -> None:
        self.writes.append("record_rendering_names")


@dataclass
class _DefinitionRig:
    client: TestClient
    task_client: FakeTaskClient
    version_writer: _WriteRecordingWriter


def _definition_rig(
    reader: FakeSnapshotReader, *, spec_reader: FakeSpecReader | None = None
) -> _DefinitionRig:
    task_client = FakeTaskClient()
    version_writer = _WriteRecordingWriter()
    client = make_client_for_door(
        build_snapshot_door(
            deps=fake_deps_cell(
                spec_reader=spec_reader or FakeSpecReader(spec_ids=["spec_a"]),
                snapshot_reader=reader,
                artifact_store=FakeArtifactStore(),
                task_client=task_client,
                version_writer=version_writer,
                now=lambda: _NOW,
            )
        )
    )
    return _DefinitionRig(client=client, task_client=task_client, version_writer=version_writer)


@pytest.mark.parametrize(
    ("locations", "snapshot_status"),
    [
        pytest.param([_location(stored_at=_NOW)], 200, id="servable-file"),
        pytest.param(
            [_location(stored_at=_NOW - 3 * WORKING_TIER_RETENTION)], 410, id="expired-file"
        ),
        pytest.param([], 410, id="no-file-linked"),
    ],
)
def test_a_stored_version_answers_its_definition_whether_or_not_its_files_expired(
    locations: list[StoredArtifactLocation], snapshot_status: int
):
    """The definition route answers while the version is stored, where the snapshot route
    refuses `artifact_expired` once no file is servable."""
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): locations}
    )
    client = _definition_rig(reader).client

    resp = client.get("/api/datasets/spec_a/cv1/definition")

    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "no-store"
    assert resp.json() == {
        "schema_version": 1,
        "spec_id": "spec_a",
        "content_version": "cv1",
        "definition": version_body()["definition"],
    }
    assert client.get("/api/datasets/spec_a/cv1").status_code == snapshot_status


@pytest.mark.parametrize(
    ("path", "revocations", "spec_reader", "status", "code"),
    [
        pytest.param(
            "/api/datasets/spec_a/cv1/definition",
            {("spec_a", "cv1"): Revocation(reason="takedown", revoked_at=_NOW)},
            None,
            410,
            "snapshot_revoked",
            id="revoked",
        ),
        pytest.param(
            "/api/datasets/spec_a/cv_unknown/definition",
            {},
            None,
            404,
            "snapshot_not_found",
            id="unknown-version",
        ),
        pytest.param(
            "/api/datasets/spec_unknown/cv1/definition",
            {},
            None,
            404,
            "spec_not_found",
            id="unregistered-id",
        ),
        pytest.param(
            "/api/datasets/spec_a/cv1/definition",
            {},
            _QuarantiningSpecReader(spec_ids=["spec_a"]),
            None,
            "identity_quarantined",
            id="quarantined-id",
        ),
    ],
)
def test_the_definition_route_refuses_as_the_snapshot_route_does(
    path: str,
    revocations: dict[tuple[str, str], Revocation],
    spec_reader: FakeSpecReader | None,
    status: int | None,
    code: str,
):
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [_location(stored_at=_NOW)]},
        revocations=revocations,
    )
    client = _definition_rig(reader, spec_reader=spec_reader).client

    resp = client.get(path)
    snapshot = client.get(path.removesuffix("/definition"))

    assert resp.json()["code"] == code, resp.text
    assert resp.status_code == snapshot.status_code
    if status is not None:
        assert resp.status_code == status
    assert snapshot.json()["code"] == code


def test_a_definition_read_logs_no_delivery_and_submits_no_build(
    caplog: pytest.LogCaptureFixture,
):
    """The route is a lookup: a version whose files expired answers with no `datasets.delivery`
    line, no enqueued build and no version written, while a snapshot read logs one."""
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={
            ("spec_a", "cv1"): [_location(stored_at=_NOW - 3 * WORKING_TIER_RETENTION)],
            ("spec_a", "cv2"): [_location(stored_at=_NOW)],
        },
    )
    reader.versions[("spec_a", "cv2")] = _version(content_version="cv2")
    rig = _definition_rig(reader)

    with caplog.at_level(logging.INFO):
        assert rig.client.get("/api/datasets/spec_a/cv1/definition").status_code == 200
    assert not [r for r in caplog.records if r.getMessage().startswith("datasets.delivery")]
    assert rig.task_client.enqueued == []
    assert rig.version_writer.writes == []

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert rig.client.get("/api/datasets/spec_a/cv2").status_code == 200
    assert [r for r in caplog.records if r.getMessage().startswith("datasets.delivery")]
