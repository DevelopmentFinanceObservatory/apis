"""Keeping a v2 version (`keeping.keep`, `release`, `recover_keeps`) and Presentation's pin of
a v2 version under `DFO_V2_KEEPING`, against a migrated Postgres clone. Buckets are
directories (`DirectoryObjects`, `DirectoryCopies`), so a child killed mid-keep
(`_keep_crash_child`) leaves the objects it copied."""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps, VersionExpired
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    NoV1Artifacts,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    database_name,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_REPO = Path(__file__).resolve().parents[5]
_DATASET = "spec_" + "d" * 32
_VERSION = "cv_" + "a" * 32
_FILES = {"parquet": b"PAR1 rows PAR1", "csv": b"recipient,value\ncountry/KEN,1\n"}
_HOLDER = Holder(kind="component", id="cmp_a")


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def working(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "working")


@pytest.fixture
def copies(working: DirectoryObjects, tmp_path: Path) -> DirectoryCopies:
    return DirectoryCopies(working, tmp_path / "pinned")


def _publish(
    store: LiveDatasetStore, working: DirectoryObjects, *, expires_at: datetime | None = None
) -> v2.Version:
    """Write the version's two files to the working bucket and its dataset and version rows."""
    files: dict[v2.FileFormat, v2.RecordedFile] = {}
    for format_, data in _FILES.items():
        name = f"{_VERSION}/job_1.1/{format_}"
        with working.create(name, content_type="") as sink:
            sink.write(data)
        files[format_] = v2.RecordedFile(
            object_name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
    now = datetime.now(UTC)
    version = v2.Version(
        version_id=_VERSION,
        dataset_id=_DATASET,
        built_at=now,
        read_at=now,
        release="0" * 64,
        facts={},
        files=files,
        expires_at=expires_at if expires_at is not None else now + timedelta(days=30),
    )
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '')",
            (_DATASET, b"{}"),
        )
        assert v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec2")
        assert v2.insert_version(tx, version)
    return version


def _read(store: LiveDatasetStore) -> tuple[v2.Version, list[v2.Hold]]:
    with store.transaction() as tx:
        version = v2.get_version(tx, _VERSION)
        holds = v2.live_holds(tx, _VERSION)
    assert version is not None
    return version, holds


def _pinned_bytes(copies: DirectoryCopies, version: v2.Version) -> dict[str, bytes]:
    """Each file of the version read where `file_location` resolves it."""
    roots = {Tier.pinned: copies.target.root, Tier.working: copies.source.root}
    found = {}
    for format_ in version.files:
        tier, name = keeping.file_location(version, format_)
        assert tier == Tier.pinned
        found[format_] = (roots[tier] / name).read_bytes()
    return found


def test_a_keep_copies_every_file_to_pinned_and_reads_resolve_there(store, working, copies):
    _publish(store, working)

    kept = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert (kept.placed, kept.copied) == (True, 2)
    assert version.kept_at is not None
    assert (version.expires_at, version.released_at) == (None, None)
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", "cmp_a")]
    assert _pinned_bytes(copies, version) == _FILES
    # The working bucket's lifecycle rule no longer matters to a kept version.
    for path in copies.source.root.rglob("*"):
        if path.is_file():
            path.unlink()
    assert _pinned_bytes(copies, version) == _FILES


def test_a_repeat_keep_is_free_and_idempotent(store, working, copies):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    first, _ = _read(store)

    again = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    other = keeping.keep(
        store, copies, version_id=_VERSION, holder=Holder(kind="component", id="cmp_b")
    )

    version, holds = _read(store)
    assert (again.placed, again.copied) == (False, 0)
    assert (other.placed, other.copied) == (True, 0)
    assert version.kept_at == first.kept_at
    assert len(copies.copied) == 2
    assert sorted(h.holder_id for h in holds) == ["cmp_a", "cmp_b"]


@pytest.mark.parametrize("gone", ["expired", "object_missing"])
def test_a_keep_of_a_gone_version_answers_version_expired_and_acknowledges_no_hold(
    store, working, copies, gone
):
    if gone == "expired":
        _publish(store, working, expires_at=datetime.now(UTC) - timedelta(minutes=1))
    else:
        published = _publish(store, working)
        (working.root / published.files["csv"].object_name).unlink()

    with pytest.raises(VersionExpired) as raised:
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert (raised.value.code, raised.value.status) == ("version_expired", 410)
    assert version.kept_at is None
    assert version.expires_at is not None
    assert holds == []
    # Nothing is left for the `recover` task to retry.
    assert keeping.recover_keeps(store, copies, older_than=timedelta(0)) == (
        keeping.RecoveredKeeps(finished=0, expired=0, failed=0)
    )


def test_a_keep_whose_copy_fails_leaves_its_hold_for_recover(store, working, copies):
    published = _publish(store, working)
    pinned = copies.target.root / published.files["parquet"].object_name
    pinned.parent.mkdir(parents=True)
    pinned.write_bytes(b"other bytes")

    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    version, holds = _read(store)
    assert version.kept_at is None
    assert len(holds) == 1

    pinned.unlink()
    recovered = keeping.recover_keeps(store, copies, older_than=timedelta(0))

    version, _ = _read(store)
    assert recovered == keeping.RecoveredKeeps(finished=1, expired=0, failed=0)
    assert version.kept_at is not None
    assert _pinned_bytes(copies, version) == _FILES


def test_an_interrupted_copy_is_finished_by_recover(store, working, copies):
    published = _publish(store, working)
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.apis.datasets.serving.builds._keep_crash_child",
            database_name(),
            str(working.root),
            str(copies.target.root),
            _VERSION,
        ],
        cwd=_REPO,
        env={"SEARCH_GRAPH_BASE": "https://graph.offline.invalid", **os.environ},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr[-4_000:]

    version, holds = _read(store)
    landed = copies.target.names()
    assert version.kept_at is None
    assert [h.holder_id for h in holds] == ["cmp_crashed"]
    assert len(landed) == 1

    # A hold younger than `KEEP_RETRY_AFTER` waits for its keep.
    assert keeping.recover_keeps(store, copies).finished == 0
    recovered = keeping.recover_keeps(store, copies, older_than=timedelta(0))

    version, _ = _read(store)
    assert recovered == keeping.RecoveredKeeps(finished=1, expired=0, failed=0)
    assert version.kept_at is not None
    assert version.expires_at is None
    # The object that landed before the crash is found, not copied again.
    assert copies.copied == [
        f.object_name for f in published.files.values() if f.object_name not in landed
    ]
    assert _pinned_bytes(copies, version) == _FILES


def test_the_last_release_starts_the_expiry_and_a_new_keep_stops_it(store, working, copies):
    _publish(store, working)
    other = Holder(kind="component", id="cmp_b")
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.keep(store, copies, version_id=_VERSION, holder=other)

    assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    held, _ = _read(store)
    assert keeping.release(store, version_id=_VERSION, holder=other)
    released, holds = _read(store)
    assert not keeping.release(store, version_id=_VERSION, holder=other)

    assert (held.expires_at, held.released_at) == (None, None)
    assert holds == []
    assert released.released_at is not None and released.expires_at is not None
    assert released.expires_at - released.released_at == timedelta(days=30)
    with store.transaction() as tx:
        dataset = v2.get_dataset(tx, _DATASET)
    assert dataset is not None and dataset.last_used_at == released.released_at

    again = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    rekept, _ = _read(store)
    assert (again.placed, again.copied) == (True, 0)
    assert (rekept.expires_at, rekept.released_at) == (None, None)


def _frame_store(store: LiveDatasetStore, copies: DirectoryCopies) -> LiveFrameStore:
    """A frame store whose v1 readers and writers fail any call, so a pin that reached the v1
    path fails."""
    no_v1 = NoV1Artifacts()
    return LiveFrameStore(
        snapshots=no_v1,  # ty: ignore[invalid-argument-type]
        artifacts=no_v1,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=no_v1,  # ty: ignore[invalid-argument-type]
        allowances=None,
        keeping=KeepingDeps(store=store, copies=copies),
    )


def test_a_v1_pin_of_a_v2_version_keeps_it_while_the_setting_is_on(
    store, working, copies, monkeypatch
):
    _publish(store, working)
    frames = _frame_store(store, copies)
    frame_ref = FrameRef(spec_id=_DATASET, content_version=_VERSION)

    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    with pytest.raises(AssertionError, match="v1 artefact store"):
        frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    assert _read(store)[1] == []

    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    assert frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    assert not frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    version, holds = _read(store)
    assert version.kept_at is not None
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", "cmp_a")]

    frames.release_pin(frame_ref=frame_ref, component_id="cmp_a")
    assert _read(store)[1] == []


def test_a_v1_pin_of_an_expired_v2_version_refuses_expired(store, working, copies, monkeypatch):
    _publish(store, working, expires_at=datetime.now(UTC) - timedelta(minutes=1))
    monkeypatch.setenv("DFO_V2_KEEPING", "true")

    with pytest.raises(FrameUnavailable) as raised:
        _frame_store(store, copies).pin(
            frame_ref=FrameRef(spec_id=_DATASET, content_version=_VERSION),
            component_id="cmp_a",
        )

    assert raised.value.reason == "expired"
    assert _read(store)[1] == []
