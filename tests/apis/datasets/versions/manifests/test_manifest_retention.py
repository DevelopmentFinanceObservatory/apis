"""`Manifest.retention`: every Manifest door reports how long the version it serves can still be
fetched, from the frames that serve it (`dfo_apis.datasets.render.retention`), and no stored body holds it.
The pin door promotes the first of those frames whose bytes survive."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from dfo_apis.datasets.models.manifest import RetentionModel
from dfo_apis.datasets.render.retention import RetentionUnreadable, version_retention
from dfo_apis.datasets.versions.manifests import manifest as manifest_module
from dfo_apis.datasets.versions.manifests.manifest import version_document
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    StoredVersion,
)
from tests.apis.datasets._snapshot_doubles import (
    _NOW,
    FakeSnapshotReader,
    _location,
    _version,
)

_FRAME = {"format": "frame"}
_PARQUET = "application/vnd.apache.parquet"
_LONG_AGO = _NOW - WORKING_TIER_RETENTION - timedelta(days=5)


def _frame(*, digest: str, tier: str = "working", stored_at: datetime = _NOW):
    return _location(
        digest=digest, tier=tier, stored_at=stored_at, rendering=_FRAME, media_type=_PARQUET
    )


def _held_wire(stored_at: datetime) -> dict:
    """The `retention` of a working frame stored at `stored_at`, with the instant as the wire
    writes it (`Z` for UTC)."""
    held = stored_at + WORKING_TIER_RETENTION
    return {"pinned": False, "held_until": held.isoformat().replace("+00:00", "Z")}


# --- The frame rule ---


@pytest.mark.parametrize(
    ("own", "expected"),
    [
        pytest.param(
            [_frame(digest="sha256:frame"), _location(digest="sha256:csv", stored_at=_LONG_AGO)],
            {"pinned": False, "held_until": "2026-07-01T00:00:00Z"},
            id="working-frame-held-30-days-from-stored-at",
        ),
        pytest.param(
            [
                _frame(digest="sha256:frame", tier="working", stored_at=_LONG_AGO),
                _frame(digest="sha256:frame", tier="pinned", stored_at=_LONG_AGO),
            ],
            {"pinned": True},
            id="a-pinned-copy-wins-and-omits-held-until",
        ),
        pytest.param(
            [_frame(digest="sha256:frame", stored_at=_LONG_AGO)],
            {"pinned": False, "held_until": "2026-05-27T00:00:00Z"},
            id="an-aged-frame-reports-a-past-instant",
        ),
        pytest.param(
            [
                _location(digest="sha256:old", stored_at=_LONG_AGO),
                _location(digest="sha256:new", stored_at=_NOW),
                _location(
                    digest="sha256:stats",
                    stored_at=_NOW + timedelta(days=9),
                    rendering={"statistics": "series"},
                    media_type=_PARQUET,
                ),
            ],
            {"pinned": False, "held_until": "2026-07-01T00:00:00Z"},
            id="no-frame-reports-the-latest-data-artifact",
        ),
        pytest.param(
            [
                _location(digest="sha256:working", stored_at=_NOW),
                _location(digest="sha256:pinned", tier="pinned", stored_at=_LONG_AGO),
            ],
            {"pinned": True},
            id="no-frame-and-a-pinned-data-artifact",
        ),
    ],
)
def test_a_version_reports_the_retention_of_the_frame_its_files_render_from(own, expected):
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()}, locations={("spec_a", "cv1"): own}
    )

    retention = version_retention(reader, subject_id="spec_a", content_version="cv1", now=_NOW)

    assert retention.model_dump(mode="json", exclude_none=True) == expected


_LEFT_OUT = {"party_totals_left_out": [{"role": "recipient", "entities": ["X"]}]}
# A party-totals cut whose file records a groupby, minted before `frame_summed`: the record
# cannot say what its own frame holds, so its base frame alone serves it.
_CUT_AND_SUMMED = {
    "format": "parquet",
    "bundle": False,
    "groupby": {"by": ["recipient"], "op": "sum"},
    "without_party_totals": True,
}


def _derived(*, trace: dict | None = None) -> StoredVersion:
    version = _version(content_version="cv2", base_content_version="cv1")
    if trace is None:
        return version
    return replace(version, facts=replace(version.facts, trace=trace))


@pytest.mark.parametrize(
    ("derived", "own", "base", "expected"),
    [
        pytest.param(
            _derived(),
            [_frame(digest="sha256:own", tier="pinned", stored_at=_NOW)],
            [_frame(digest="sha256:base", stored_at=_LONG_AGO)],
            {"pinned": True},
            id="own-frame-pinned-base-aged",
        ),
        pytest.param(
            _derived(),
            [_frame(digest="sha256:own", stored_at=_NOW)],
            [_frame(digest="sha256:base", tier="pinned", stored_at=_LONG_AGO)],
            {"pinned": True},
            id="base-frame-pinned-own-working",
        ),
        pytest.param(
            _derived(),
            [_frame(digest="sha256:own", stored_at=_NOW)],
            [_frame(digest="sha256:base", stored_at=_LONG_AGO)],
            _held_wire(_NOW),
            id="the-latest-held-until-among-serving-frames",
        ),
        pytest.param(
            _derived(),
            [_frame(digest="sha256:own", stored_at=_NOW)],
            [],
            _held_wire(_NOW),
            id="own-frame-alone",
        ),
        pytest.param(
            _derived(trace=_LEFT_OUT),
            [
                _frame(digest="sha256:own", tier="pinned", stored_at=_NOW),
                _location(digest="sha256:file", rendering=_CUT_AND_SUMMED, media_type=_PARQUET),
            ],
            [_frame(digest="sha256:base", stored_at=_LONG_AGO)],
            _held_wire(_LONG_AGO),
            id="base-only-version-ignores-its-own-frame",
        ),
    ],
)
def test_a_derived_version_reports_the_frames_that_serve_it(derived, own, base, expected):
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version(), ("spec_a", "cv2"): derived},
        locations={("spec_a", "cv1"): base, ("spec_a", "cv2"): own},
    )

    retention = version_retention(reader, subject_id="spec_a", content_version="cv2", now=_NOW)

    assert retention.model_dump(mode="json", exclude_none=True) == expected


@pytest.mark.parametrize(
    "locations",
    [
        {},
        {
            ("spec_a", "cv1"): [
                _location(
                    digest="sha256:stats", media_type=_PARQUET, rendering={"statistics": "series"}
                )
            ]
        },
    ],
    ids=["no-version-record", "only-statistics"],
)
def test_a_version_with_no_record_or_nothing_to_fetch_refuses_loudly(locations):
    versions = {("spec_a", "cv1"): _version()} if locations else {}
    reader = FakeSnapshotReader(versions=versions, locations=locations)

    with pytest.raises(RetentionUnreadable):
        version_retention(reader, subject_id="spec_a", content_version="cv1", now=_NOW)


# --- The four doors ---


# --- Pinning a derived version ---


def test_the_version_document_leaves_out_a_retention_its_manifest_holds(
    monkeypatch: pytest.MonkeyPatch,
):
    """Stored-body readers are `extra="forbid"`, so the document drops the key even from a
    manifest that holds it."""
    stored = _version()
    assembled = manifest_module.stored_manifest(stored)
    monkeypatch.setattr(
        manifest_module,
        "stored_manifest",
        lambda version: assembled.model_copy(
            update={"retention": RetentionModel(pinned=False, held_until=_NOW)}
        ),
    )

    assert "retention" not in version_document(stored)
