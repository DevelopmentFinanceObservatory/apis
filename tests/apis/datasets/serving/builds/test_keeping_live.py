"""Keeping a v2 version (`keeping.keep`, `release`, `recover_keeps`), and Presentation's pin and
the datasets pin door's pin of a v2 version under `DFO_V2_KEEPING`, against a migrated Postgres clone. Buckets are
directories (`DirectoryObjects`, `DirectoryCopies`), so a child killed mid-keep
(`_keep_crash_child`) leaves the objects it copied."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from httpx import Response

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
)
from dfo_apis.datasets.admission.principals import Principal
from dfo_apis.datasets.admission.retention_admission import spend_keep_units
from dfo_apis.datasets.doors.stored import pin
from dfo_apis.datasets.doors.stored.files import build_files_door
from dfo_apis.datasets.doors.stored.observations import build_observations_door
from dfo_apis.datasets.doors.stored.pin import build_pin_door
from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.doors.worker.v2_jobs import run_build_job
from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps, VersionExpired
from dfo_apis.datasets.serving.builds.stored_v2 import V2Files, v1_or_v2
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.maintenance import references
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.store.card_pins import pin_card_frames
from dfo_apis.stores.artifacts.named import ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotNotFound,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
    manifest_facts_from_document,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.v2.versions import retention
from dfo_data_tools.assembler.catalogue import load_release
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry, FakeRevisionStore
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.wire.caller import Caller, address_key
from tests.apis.datasets._deps_doubles import fake_deps_cell
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    make_client_for_door,
)
from tests.apis.datasets.doors.minting.test_mint_statvar_set import _STAT_VAR_REF
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    NoV1Artifacts,
    build_deps,
    grant_for,
    graph,
    register_definition,
)
from tests.apis.presentation.frames.test_frame_store import FakeReferenceWriter
from tests.apis.retention.stepping import RecordedTransaction, TransactionRecord
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    database_name,
    live_database,  # noqa: F401 (fixture)
)
from tests.spec_kit_bundle import require_catalogue_dir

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
_REPLACEMENT = "cv_" + "b" * 32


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
        with working.create(name, grant=grant_for(working, name), content_type="") as sink:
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
        release_read_at=now,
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
    return _read_version(store, _VERSION)


def _read_version(store: LiveDatasetStore, version_id: str) -> tuple[v2.Version, list[v2.Hold]]:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
        holds = v2.live_holds(tx, version_id)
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


@pytest.mark.parametrize("gone", ["expired", "object_missing", "pinned_bytes_differ"])
def test_a_keep_of_a_gone_version_answers_version_expired_and_acknowledges_no_hold(
    store, working, copies, gone, caplog
):
    if gone == "expired":
        _publish(store, working, expires_at=datetime.now(UTC) - timedelta(minutes=1))
    elif gone == "object_missing":
        published = _publish(store, working)
        (working.root / published.files["csv"].object_name).unlink()
    else:
        published = _publish(store, working)
        pinned = copies.target.root / published.files["parquet"].object_name
        pinned.parent.mkdir(parents=True)
        pinned.write_bytes(b"other bytes")

    with pytest.raises(VersionExpired) as raised:
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert raised.value.version_id == _VERSION
    errors = [r for r in caplog.records if r.levelname == "ERROR" and r.name == keeping.__name__]
    assert len(errors) == (1 if gone == "pinned_bytes_differ" else 0)
    assert version.kept_at is None
    assert version.expires_at is not None
    assert holds == []
    # Nothing is left for the `recover` task to retry.
    assert keeping.recover_keeps(store, copies, older_than=timedelta(0)) == (
        keeping.RecoveredKeeps(finished=0, expired=0, failed=0)
    )


@pytest.mark.parametrize("withdrawn", ["version", "lineage"])
def test_a_keep_of_a_withdrawn_version_raises_version_withdrawn_and_leaves_no_hold(
    store, working, copies, withdrawn: str
):
    _publish(store, working)
    root = "cv_" + "3" * 32
    with store.transaction() as tx:
        if withdrawn == "version":
            v2.insert_withdrawal(
                tx,
                version_id=_VERSION,
                withdrawn_by="operator",
                reason="bad",
                replaced_by=_REPLACEMENT,
            )
        else:
            # The version reads `middle`, which reads `root`. `root` is withdrawn, and both
            # others inherit its withdrawal, as the takedown of `root` writes it.
            middle = "cv_" + "4" * 32
            tx.execute(
                "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
                "release_read_at, facts, files, inputs, expires_at) SELECT %s, dataset_id, "
                "built_at, read_at, release, release_read_at, facts, '{}', %s::jsonb, "
                "expires_at FROM datasets.v2_version WHERE id = %s",
                (middle, f'{{"y": "{root}"}}', _VERSION),
            )
            tx.execute(
                "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
                (f'{{"x": "{middle}"}}', _VERSION),
            )
            v2.insert_withdrawal(tx, version_id=root, withdrawn_by="operator", reason="bad")
            for inherits in (middle, _VERSION):
                v2.insert_withdrawal(
                    tx, version_id=inherits, withdrawn_by=f"lineage:{root}", reason="bad"
                )

    with pytest.raises(keeping.VersionWithdrawn) as raised:
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert raised.value.replaced_by == (_REPLACEMENT if withdrawn == "version" else None)
    assert (version.kept_at, holds, copies.copied) == (None, [], [])


class _HookedCopies:
    """`DirectoryCopies` that runs `before` once, ahead of the first copy."""

    def __init__(self, copies: DirectoryCopies, before: Callable[[], None]) -> None:
        self._copies = copies
        self._before: Callable[[], None] | None = before

    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        if self._before is not None:
            before, self._before = self._before, None
            before()
        return self._copies.copy(object_name, grant=grant, size=size, sha256=sha256)


def _fail() -> None:
    raise OSError("the pinned bucket did not answer")


@pytest.mark.parametrize("row", ["unexpired", "expired-before-recover", "unbuilt-marked"])
def test_a_keep_whose_copy_fails_leaves_its_hold_for_recover(store, working, copies, row):
    """`recover` finishes the keep, also when the row's `expires_at` passed after the keep
    placed its `hold`, and also on an expired row no release built that carries a mark, as a
    v1 pin's version stored over a kept, expired row is: every pending keep is `recover`'s."""
    _publish(store, working)

    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(store, _HookedCopies(copies, _fail), version_id=_VERSION, holder=_HOLDER)
    version, holds = _read(store)
    assert version.kept_at is None
    assert len(holds) == 1
    if row != "unexpired":
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' "
                "WHERE id = %s",
                (_VERSION,),
            )
    if row == "unbuilt-marked":
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_version SET release = NULL, delete_marked_at = now() "
                "WHERE id = %s",
                (_VERSION,),
            )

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
    assert retention(held) == {"retention": "kept"}
    assert holds == []
    assert released.expires_at is not None
    assert retention(released) == {
        "retention": "temporary",
        "expires_at": released.expires_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    assert released.released_at is not None and released.expires_at is not None
    assert released.expires_at - released.released_at == timedelta(days=30)
    with store.transaction() as tx:
        dataset = v2.get_dataset(tx, _DATASET)
    assert dataset is not None and dataset.last_used_at == released.released_at

    again = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    rekept, _ = _read(store)
    assert (again.placed, again.copied) == (True, 0)
    assert (rekept.expires_at, rekept.released_at) == (None, None)


def test_a_release_during_the_copy_leaves_the_version_kept_and_expiring(store, working, copies):
    _publish(store, working)

    def release() -> None:
        # A first keep's hold is placed, so the release ends it before the mark.
        assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    keeping.keep(store, _HookedCopies(copies, release), version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert holds == []
    assert version.kept_at is not None and version.released_at is not None
    assert version.expires_at == version.released_at + timedelta(days=30)
    assert retention(version)["retention"] == "temporary"


def test_a_version_holding_a_pin_gets_no_expiry_when_its_last_component_leaves(
    store, working, copies
):
    _publish(store, working)
    pin = Holder(kind="pin", id="principal_a")
    keeping.keep(store, copies, version_id=_VERSION, holder=pin)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", "principal_a")]
    assert (version.expires_at, version.released_at) == (None, None)
    assert version.kept_at is not None


def _rebuild(store: LiveDatasetStore, working: DirectoryObjects) -> dict[str, v2.RecordedFile]:
    """Expire the version, then refresh it with files a second build wrote, as publication
    does for a rebuild that returns the same `cv_`."""
    files: dict[v2.FileFormat, v2.RecordedFile] = {}
    for format_, data in _FILES.items():
        name = f"{_VERSION}/job_2.1/{format_}"
        with working.create(name, grant=grant_for(working, name), content_type="") as sink:
            sink.write(data)
        files[format_] = v2.RecordedFile(
            object_name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
            (_VERSION,),
        )
        now = v2.database_now(tx)
        expired = v2.lock_version(tx, _VERSION).row
        assert expired is not None
        assert v2.refresh_expired_version(
            tx,
            replace(
                expired,
                files=files,
                manifest=None,
                built_at=now,
                read_at=now,
                release_read_at=now,
                expires_at=now + timedelta(days=30),
            ),
        )
    return files


def test_a_rebuild_of_an_expired_once_kept_version_reads_and_keeps_its_new_files(
    store, working, copies
):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    files = _rebuild(store, working)

    rebuilt, _ = _read(store)
    assert (rebuilt.kept_at, rebuilt.released_at) == (None, None)
    # The first build's pinned copies are named by no row now, so the rebuild marks them.
    assert rebuilt.delete_marked_at is not None
    assert {f: keeping.file_location(rebuilt, f) for f in files} == {
        f: (Tier.working, recorded.object_name) for f, recorded in files.items()
    }

    again = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    kept, _ = _read(store)
    assert kept.delete_marked_at is None
    assert again.copied == 2
    assert sorted(copies.copied[-2:]) == sorted(f.object_name for f in files.values())
    assert _pinned_bytes(copies, kept) == _FILES


@pytest.mark.parametrize(
    "old_objects",
    [
        pytest.param("kept", id="the-copy-finishes"),
        # The copy then finds its source gone, which ends no hold of the rebuilt row.
        pytest.param("deleted", id="the-old-source-is-gone"),
    ],
)
def test_a_rebuild_during_the_copy_leaves_the_keep_to_recover_the_new_files(
    store, working, copies, old_objects
):
    old = _publish(store, working)
    rebuilt: dict[str, v2.RecordedFile] = {}

    def rebuild() -> None:
        rebuilt.update(_rebuild(store, working))
        if old_objects == "deleted":
            for recorded in old.files.values():
                assert working.delete(recorded.object_name)

    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(store, _HookedCopies(copies, rebuild), version_id=_VERSION, holder=_HOLDER)
    unkept, holds = _read(store)
    assert unkept.kept_at is None and len(holds) == 1

    recovered = keeping.recover_keeps(store, copies, older_than=timedelta(0))

    version, _ = _read(store)
    assert recovered == keeping.RecoveredKeeps(finished=1, expired=0, failed=0)
    assert version.kept_at is not None
    assert sorted(copies.copied[-2:]) == sorted(f.object_name for f in rebuilt.values())
    assert _pinned_bytes(copies, version) == _FILES


def _withdraw(store: LiveDatasetStore) -> None:
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=_VERSION, withdrawn_by="ops", reason="takedown")


def test_a_withdrawal_during_the_copy_leaves_the_keep_unrecorded(
    store, working, copies, monkeypatch
):
    _publish(store, working)
    copy = copies.copy

    def withdrawn_first(object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        with store.transaction() as tx:
            withdrawn = v2.get_withdrawal(tx, _VERSION) is not None
        if not withdrawn:
            _withdraw(store)
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", withdrawn_first)

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    version, holds = _read(store)
    assert (version.kept_at, holds) == (None, [])
    assert version.expires_at is not None
    assert keeping.recover_keeps(store, copies, older_than=timedelta(0)) == (
        keeping.RecoveredKeeps(finished=0, expired=0, failed=0)
    )


class _RecordingStore:
    """`store`, recording the locks each of its transactions takes."""

    def __init__(self, store: LiveDatasetStore) -> None:
        self._store = store
        self.records: list[TransactionRecord] = []

    @contextmanager
    def transaction(self, **kwargs: object) -> Iterator[RecordedTransaction]:
        record = TransactionRecord()
        self.records.append(record)
        with self._store.transaction(**kwargs) as tx:
            yield RecordedTransaction(tx, record)

    def __getattr__(self, name: str) -> object:
        return getattr(self._store, name)


@pytest.mark.parametrize("found_at", ["register", "copy"])
def test_a_keep_that_meets_a_withdrawal_ends_its_holds_under_the_version_lock(
    found_at: str, store, working, copies, monkeypatch
):
    """The keep's copy finds the withdrawal in its write registration, or as a name a tombstone
    took, and ends the version's unkept `hold` rows in a transaction that locks the version row
    first, so no transaction of the keep locks a `hold` row out of order."""
    _publish(store, working)
    if found_at == "register":
        register = write_grants.register

        def withdrawn_first(tx: Transaction, *args: object, **kwargs: object) -> object:
            # A store runs one transaction per thread, and this one is open.
            withdrawing = threading.Thread(target=_withdraw, args=(store,))
            withdrawing.start()
            withdrawing.join()
            return register(tx, *args, **kwargs)

        monkeypatch.setattr(write_grants, "register", withdrawn_first)
    else:

        def name_taken(object_name: str, **_copy: object) -> bool:
            _withdraw(store)
            raise ObjectNameTaken(bucket="pinned", object_name=object_name)

        monkeypatch.setattr(copies, "copy", name_taken)
    recording = _RecordingStore(store)

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(recording, copies, version_id=_VERSION, holder=_HOLDER)

    assert _read(store)[1] == []
    assert [record.out_of_order() for record in recording.records] == [None] * len(
        recording.records
    ), [record.locks for record in recording.records]


def test_recover_copies_nothing_of_a_withdrawn_version_and_a_release_starts_no_expiry(
    store, working, copies
):
    _publish(store, working)
    with store.transaction() as tx:
        v2.insert_hold(tx, version_id=_VERSION, holder_kind="component", holder_id="cmp_crashed")
    _withdraw(store)

    recovered = keeping.recover_keeps(store, copies, older_than=timedelta(0))

    assert recovered == keeping.RecoveredKeeps(finished=0, expired=0, failed=0)
    assert (copies.copied, copies.target.names()) == ([], [])

    other = "cv_" + "c" * 32
    for path in (working.root / _VERSION).rglob("*"):
        if path.is_file():
            moved = working.root / other / path.relative_to(working.root / _VERSION)
            moved.parent.mkdir(parents=True, exist_ok=True)
            moved.write_bytes(path.read_bytes())
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files) SELECT %s, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, replace(files::text, %s, %s)::jsonb "
            "FROM datasets.v2_version WHERE id = %s",
            (other, _VERSION, other, _VERSION),
        )
    keeping.keep(store, copies, version_id=other, holder=_HOLDER)
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=other, withdrawn_by="ops", reason="takedown")

    assert keeping.release(store, version_id=other, holder=_HOLDER)
    released, holds = _read_version(store, other)
    assert holds == []
    assert (released.released_at, released.expires_at) == (None, None)


def _keeping(store: LiveDatasetStore, copies: DirectoryCopies) -> KeepingDeps:
    return KeepingDeps(
        store=store,
        copies=copies,
        objects={Tier.working: copies.source, Tier.pinned: copies.target},
    )


def _frame_store(store: LiveDatasetStore, copies: DirectoryCopies) -> LiveFrameStore:
    """A frame store whose v1 records hold no version and whose v1 artefact store and reference
    writer fail any call, so a pin that reached the v1 copy fails."""
    no_v1 = NoV1Artifacts()
    return LiveFrameStore(
        snapshots=FakeSnapshotReader(),
        artifacts=no_v1,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=no_v1,  # ty: ignore[invalid-argument-type]
        allowances=None,
        keeping=_keeping(store, copies),
    )


@pytest.mark.parametrize("on_at_release", [True, False])
def test_a_v1_pin_of_a_v2_version_keeps_it_while_the_setting_is_on(
    store, working, copies, monkeypatch, on_at_release
):
    _publish(store, working)
    frames = _frame_store(store, copies)
    frame_ref = FrameRef(spec_id=_DATASET, content_version=_VERSION)

    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    with pytest.raises(FrameUnavailable) as refused:
        frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    assert refused.value.reason == "unknown"
    assert _read(store)[1] == []

    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    assert frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    assert not frames.pin(frame_ref=frame_ref, component_id="cmp_a")
    version, holds = _read(store)
    assert version.kept_at is not None
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", "cmp_a")]

    # A hold placed while the setting was on is released after it is turned off.
    if not on_at_release:
        monkeypatch.delenv("DFO_V2_KEEPING")
    frames.release_pin(frame_ref=frame_ref, component_id="cmp_a")
    assert _read(store)[1] == []


def test_a_presentation_keep_spends_for_its_caller_once_and_refuses_past_its_limit(
    store, working, copies, monkeypatch
):
    _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    caller = Caller(kind="address", key="ip:abc")
    frame_ref = FrameRef(spec_id=_DATASET, content_version=_VERSION)
    no_v1 = NoV1Artifacts()

    def frame_store(ledger: LiveAllowanceLedger) -> LiveFrameStore:
        return LiveFrameStore(
            snapshots=FakeSnapshotReader(),
            artifacts=no_v1,  # ty: ignore[invalid-argument-type]
            graph=None,
            reference_writer=no_v1,  # ty: ignore[invalid-argument-type]
            allowances=ledger,
            keeping=_keeping(store, copies),
        )

    with pytest.raises(AllowanceExhausted):
        frame_store(_ledger(store, pin=0)).pin(
            frame_ref=frame_ref, component_id="cmp_a", caller=caller
        )
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied, _spent(store)) == (None, [], [], {})

    frames = frame_store(_ledger(store))
    assert frames.pin(frame_ref=frame_ref, component_id="cmp_a", caller=caller)
    assert not frames.pin(frame_ref=frame_ref, component_id="cmp_a", caller=caller)
    assert _spent(store) == {
        ("all", "pin_budget"): 1,
        ("all", "open_pin_budget"): 1,
        ("ip:abc", "pin"): 1,
    }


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


# -- Presentation's v1 doors over a v2 version under `DFO_V2_KEEPING` -------------------------


def _built(store: LiveDatasetStore, working: DirectoryObjects) -> v2.Version:
    """A v2 version a worker build published from the fake feed, its files in `working`."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    jobs = LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
    )
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    run_build_job(
        job=claimed,
        job_store=jobs,
        deps=deps,
        services=BuildServices(store=store, objects=working),
    )
    final = jobs.get(job.id)
    assert final is not None and final.result_version is not None, final
    with store.transaction() as tx:
        version = v2.get_version(tx, final.result_version)
    assert version is not None
    return version


def _ref(version: v2.Version) -> FrameRef:
    return FrameRef(spec_id=version.dataset_id, content_version=version.version_id)


def _stored(version: v2.Version) -> StoredVersion:
    assert version.manifest is not None
    return StoredVersion(
        subject_id=version.dataset_id,
        subject_kind="spec",
        content_version=version.version_id,
        schema_version=1,
        facts=manifest_facts_from_document(
            version.manifest, subject_id=version.dataset_id, content_version=version.version_id
        ),
    )


class _V1Snapshot:
    """The v1 record of the same build: its version record holding the manifest facts the
    build stored, and its canonical Parquet linked under it by digest."""

    def __init__(self, version: v2.Version, data: bytes) -> None:
        self.version = _stored(version)
        self.data = data
        self.digest = "sha256:" + hashlib.sha256(data).hexdigest()

    def read_version_state(self, subject_id, content_version, *, revoked_under=()):
        location = StoredArtifactLocation(
            artifact_digest=self.digest,
            rendering_key="frame",
            rendering=dict(CANONICAL_FRAME_RENDERING),
            media_type=CANONICAL_FRAME_MEDIA_TYPE,
            size_bytes=len(self.data),
            created_at=datetime.now(UTC),
            stored_at=datetime.now(UTC),
            # Pinned already, so a v1 pin of it copies nothing.
            tier=Tier.pinned.value,
            bucket="pinned",
            object_name=self.digest,
        )
        return VersionState(version=self.version, revocation=None, locations=[location])

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        assert artifact_digest == self.digest
        return self.data


def _cells(rows: list[dict]) -> list[tuple[str, str, str, float]]:
    return sorted(
        (row["stat_var"], row["recipient"], row["time_period"], float(row["value"])) for row in rows
    )


def _presentation(frames: LiveFrameStore, revisions: FakeRevisionStore | None = None) -> TestClient:
    surface = presentation_surface(
        frame_store=frames,
        revision_store=revisions if revisions is not None else FakeRevisionStore(),
        release_registry=FakeReleaseRegistry(
            release=load_release(catalogue_dir=require_catalogue_dir())
        ),
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


def _create_card(client: TestClient, frame_ref: FrameRef, component: str = "cmp") -> Response:
    return client.post(
        "/api/presentation/components",
        json={
            "intent": {
                "type": "stat_card",
                "frame_ref": {
                    "spec_id": frame_ref.spec_id,
                    "content_version": frame_ref.content_version,
                },
                "select": {"stat_var": _STAT_VAR_REF, "recipient": "country/KEN"},
            }
        },
    )


def test_the_stored_manifest_validates_as_v1_s_manifest(store, working):
    version = _built(store, working)

    manifest = stored_manifest(_stored(version))

    assert manifest.content_version == version.version_id
    assert manifest.coverage.rows == 2
    assert [source.ref for source in manifest.citation.sources] == ["OECD_DAC2A"]
    # The manifest sits outside the facts route 10 serves.
    assert "manifest" not in version.facts


def _without_generated_at(payload: dict) -> dict:
    provenance = {k: v for k, v in payload["provenance"].items() if k != "generated_at"}
    return {"provenance": provenance, "component": payload["component"]}


def test_a_card_on_a_v2_version_loads_through_the_v1_door_as_v1_loads_it(
    store, working, copies, monkeypatch
):
    version = _built(store, working)
    frame_ref = _ref(version)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    v1_frames = LiveFrameStore(
        snapshots=v1,  # ty: ignore[invalid-argument-type]
        artifacts=v1,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=FakeReferenceWriter(),
        allowances=None,
    )
    frames = _frame_store(store, copies)

    # The setting gates new holds alone: once a v2 version exists a load reads it, on or off.
    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    loaded = frames.load(frame_ref=frame_ref)
    expected = v1_frames.load(frame_ref=frame_ref)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")

    columns = cast("list[str]", loaded.frame["columns"])
    loaded_rows = [dict(zip(columns, row, strict=True)) for row in loaded.frame["rows"]]
    assert _cells(loaded_rows) == _cells(pq.read_table(io.BytesIO(parquet)).to_pylist())
    assert loaded.frame == expected.frame
    assert loaded.manifest == expected.manifest
    assert loaded.manifest["citation"] == stored_manifest(_stored(version)).citation.model_dump(
        mode="json"
    )

    revisions = FakeRevisionStore()
    created = _create_card(_presentation(frames, revisions), frame_ref)
    created_v1 = _create_card(_presentation(v1_frames), frame_ref)
    assert created.status_code == created_v1.status_code == 201, created.text
    card = created.json()["resolved_payload"]
    assert _without_generated_at(card) == _without_generated_at(
        created_v1.json()["resolved_payload"]
    )
    assert [source["ref"] for source in card["provenance"]["sources"]] == ["OECD_DAC2A"]

    # A share including the card pins its frame, which keeps the version for the card, so it
    # loads once the working object has gone.
    component_id = created.json()["component_id"]
    assert pin_card_frames(
        component_id=component_id, revision=1, revision_store=revisions, frame_store=frames
    )
    kept, holds = _read_version(store, version.version_id)
    assert kept.kept_at is not None
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", component_id)]
    (working.root / version.files["parquet"].object_name).unlink()
    reloaded = _frame_store(store, copies).load(frame_ref=frame_ref)
    assert reloaded.frame == loaded.frame

    # With the setting switched off the kept version still loads, and its hold still ends.
    monkeypatch.delenv("DFO_V2_KEEPING")
    switched_off = _frame_store(store, copies)
    assert switched_off.load(frame_ref=frame_ref).frame == loaded.frame
    switched_off.release_pin(frame_ref=frame_ref, component_id=component_id)
    released, holds = _read_version(store, version.version_id)
    assert holds == []
    assert released.released_at is not None and released.expires_at is not None


@pytest.mark.parametrize("replaced", [False, True])
def test_a_load_of_a_withdrawn_v2_version_refuses_revoked(
    store, working, copies, monkeypatch, replaced
):
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    version = _built(store, working)
    with store.transaction() as tx:
        v2.insert_withdrawal(
            tx,
            version_id=version.version_id,
            withdrawn_by="operator",
            reason="bad rows",
            replaced_by="cv_" + "f" * 32 if replaced else None,
        )

    with pytest.raises(FrameUnavailable) as raised:
        _frame_store(store, copies).load(frame_ref=_ref(version))

    assert raised.value.reason == "revoked"


def test_a_load_of_an_expired_unkept_v2_version_refuses_expired(
    store, working, copies, monkeypatch
):
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    version = _built(store, working)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
            (version.version_id,),
        )

    with pytest.raises(FrameUnavailable) as raised:
        _frame_store(store, copies).load(frame_ref=_ref(version))

    assert raised.value.reason == "expired"


# -- `list-frame-references` over a v2 version, with `DFO_V2_KEEPING` unset ----------------------


def _disposition(store, working, copies, version) -> references.FrameReferenceDisposition:
    """The pair's disposition, with each bucket's objects the directories under its name."""
    roots = {"working-bucket": working.root, "pinned-bucket": copies.target.root}
    return references.frame_disposition(
        store,
        spec_id=version.dataset_id,
        content_version=version.version_id,
        now=datetime.now(UTC),
        object_held=lambda bucket, name: (roots[bucket] / name).is_file(),
    )


@pytest.fixture
def buckets(monkeypatch):
    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_WORKING", "working-bucket")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_PINNED", "pinned-bucket")


def test_a_card_on_a_kept_v2_version_is_served_once_its_working_object_has_gone(
    store, working, copies, buckets
):
    version = _built(store, working)
    assert (
        _disposition(store, working, copies, version) is references.FrameReferenceDisposition.SERVED
    )
    keeping.keep(store, copies, version_id=version.version_id, holder=_HOLDER)
    (working.root / version.files["parquet"].object_name).unlink()

    assert (
        _disposition(store, working, copies, version) is references.FrameReferenceDisposition.SERVED
    )


def test_a_card_on_an_unkept_v2_version_whose_object_has_gone_is_expired(
    store, working, copies, buckets
):
    version = _built(store, working)
    (working.root / version.files["parquet"].object_name).unlink()

    assert (
        _disposition(store, working, copies, version)
        is references.FrameReferenceDisposition.ARTIFACT_EXPIRED
    )


def test_a_card_on_a_withdrawn_v2_version_is_listed_as_a_v1_revoked_pair_is(
    store, working, copies, buckets
):
    version = _built(store, working)
    with store.transaction() as tx:
        v2.insert_withdrawal(
            tx,
            version_id=version.version_id,
            withdrawn_by="operator",
            reason="bad",
            replaced_by=None,
        )

    assert (
        _disposition(store, working, copies, version)
        is references.FrameReferenceDisposition.ARTIFACT_MISSING
    )


def test_a_card_on_an_expired_unkept_v2_version_is_expired(store, working, copies, buckets):
    version = _built(store, working)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
            (version.version_id,),
        )

    assert (
        _disposition(store, working, copies, version)
        is references.FrameReferenceDisposition.ARTIFACT_EXPIRED
    )


# -- The datasets pin door over a v2 version under `DFO_V2_KEEPING` ----------------------------

_PIN_SECRET = "first-party-pin-key"


def _ledger(store: LiveDatasetStore, *, pin_budget: int = 10, pin: int = 10) -> LiveAllowanceLedger:
    return LiveAllowanceLedger(
        store=store,
        limits={
            AllowanceKind.pin_budget: pin_budget,
            AllowanceKind.open_pin_budget: 10,
            AllowanceKind.pin: pin,
        },
    )


def _spent(store: LiveDatasetStore) -> dict[tuple[str, str], int]:
    """Each `(key, kind)` the allowance ledger holds a count for, with the count."""
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT caller_key, kind, count FROM datasets.caller_allowance")
    return {(row["caller_key"], row["kind"]): row["count"] for row in rows}


def _pin_client(
    store: LiveDatasetStore,
    copies: DirectoryCopies,
    ledger: LiveAllowanceLedger | None = None,
    *,
    spec_reader: FakeSpecReader | None = None,
) -> TestClient:
    """The pin door over the version's keeping deps and a limit ledger over `store`. Its v1
    snapshot reader holds no version, and its artefact store and reference writer fail any
    call, so a pin that reached the v1 copy fails. Its registry knows `_DATASET` alone unless
    `spec_reader` says otherwise."""
    no_v1 = NoV1Artifacts()
    door = build_pin_door(
        deps=fake_deps_cell(
            spec_reader=spec_reader or FakeSpecReader(spec_ids=[_DATASET]),
            snapshot_reader=FakeSnapshotReader(),
            artifact_store=no_v1,
            reference_writer=no_v1,
            allowances=ledger if ledger is not None else _ledger(store),
            keeping=_keeping(store, copies),
        ),
        settings=DatasetsBuildSettings.from_env(),
        allowed_principals=frozenset({_PIN_SECRET}),
    )
    return make_client_for_door(door)


_HMAC_KEY = "test-caller-key"
_CLIENT_ADDRESS = "203.0.113.7"


def _post_pin(
    client: TestClient, digest: str, *, granted: bool = True, id: str = _DATASET
) -> Response:
    """A pin of `_VERSION` under `id` by the pin principal, or by an open caller at
    `_CLIENT_ADDRESS` as the load balancer forwards it."""
    return client.post(
        f"/api/datasets/{id}/{_VERSION}/pin",
        json={"schema_version": 1, "artifact_digest": digest},
        headers=(
            {"x-dfo-principal": _PIN_SECRET}
            if granted
            else {"x-forwarded-for": f"198.51.100.1, {_CLIENT_ADDRESS}"}
        ),
    )


def _digest(version: v2.Version, format_: v2.FileFormat) -> str:
    return f"sha256:{version.files[format_].sha256}"


@pytest.mark.parametrize(("granted", "format_"), [(True, "parquet"), (False, "csv")])
def test_a_pin_door_pin_of_a_v2_version_keeps_it_for_its_caller_and_spends_once(
    store, working, copies, monkeypatch, granted, format_
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    client = _pin_client(store, copies)

    first = _post_pin(client, _digest(published, format_), granted=granted)
    again = _post_pin(client, _digest(published, format_), granted=granted)

    version, holds = _read(store)
    assert first.status_code == again.status_code == 200, first.text
    holder_id = (
        Principal(presented=_PIN_SECRET, grants=frozenset()).label
        if granted
        else address_key(_CLIENT_ADDRESS, hmac_key=_HMAC_KEY)
    )
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", holder_id)]
    assert first.json() == {
        "schema_version": 1,
        "pinned": {
            "id": _DATASET,
            "content_version": _VERSION,
            "artifact_digest": _digest(published, format_),
            "pinned_at": holds[0].created_at.isoformat(),
        },
    }
    # The repeat finds the keep: the same hold, no copy and no spend.
    assert again.json() == first.json()
    assert len(copies.copied) == 2
    assert version.kept_at is not None
    assert _pinned_bytes(copies, version) == _FILES
    # The keep that copied spends what a new v1 pinned copy spends for its caller.
    expected = {("all", "pin_budget"): 1}
    if not granted:
        expected |= {("all", "open_pin_budget"): 1, (holder_id, "pin"): 1}
    assert _spent(store) == expected


_POSTED = "spec_" + "e" * 32


class _Registry(FakeSpecReader):
    """A registry that binds `_DATASET` as the served id of `_POSTED`, and quarantines the ids
    in `quarantined`."""

    def __init__(self, *, quarantined: frozenset[str] = frozenset()) -> None:
        super().__init__(spec_ids=[_DATASET, _POSTED])
        self._quarantined = quarantined

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        if spec_id in self._quarantined:
            raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")
        return (_DATASET,) if spec_id == _POSTED else super().read_served_spec_ids(spec_id)


@pytest.mark.parametrize(
    ("registry", "status", "code"),
    [
        (FakeSpecReader(), 404, "spec_not_found"),
        (_Registry(quarantined=frozenset({_DATASET})), 500, "identity_quarantined"),
    ],
    ids=["unregistered", "quarantined"],
)
def test_a_pin_door_pin_of_a_v2_version_answers_the_registry_s_refusal_first(
    store, working, copies, monkeypatch, registry, status, code
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies, spec_reader=registry)

    response = _post_pin(client, _digest(published, "parquet"))

    assert response.json()["code"] == code, response.text
    assert response.status_code == status
    assert (_read(store)[1], copies.copied) == ([], [])


def test_a_pin_door_pin_under_a_posted_id_keeps_the_v2_version_of_its_served_id(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies, spec_reader=_Registry())

    response = _post_pin(client, _digest(published, "parquet"), id=_POSTED)

    assert response.status_code == 200, response.text
    assert [h.holder_kind for h in _read(store)[1]] == ["pin"]


def _rewrite_csv(store: LiveDatasetStore, working: DirectoryObjects, *, csv: bytes) -> None:
    """Rewrite `_VERSION`'s files as a same-id rebuild under a new attempt prefix does: the
    same Parquet bytes, and `csv` as its CSV."""
    files = {}
    for format_, data in {"parquet": _FILES["parquet"], "csv": csv}.items():
        name = f"{_VERSION}/job_1.2/{format_}"
        with working.create(name, grant=grant_for(working, name), content_type="") as sink:
            sink.write(data)
        files[format_] = {
            "object": name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET files = %s::jsonb WHERE id = %s",
            (json.dumps(files), _VERSION),
        )


@pytest.mark.parametrize(
    ("named", "status"), [("csv", 404), ("parquet", 200)], ids=["changed", "unchanged"]
)
def test_a_pin_door_keep_checks_the_digest_against_a_rebuild_between_lookup_and_hold(
    store, working, copies, monkeypatch, named, status
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies)
    real_keep = keeping.keep
    rebuilt = b"recipient,value,label\ncountry/KEN,1,Kenya\n"

    calls = []

    def rebuilding_keep(*args, **kwargs):
        if not calls:
            _rewrite_csv(store, working, csv=rebuilt)
        calls.append(kwargs["version_id"])
        return real_keep(*args, **kwargs)

    monkeypatch.setattr(keeping, "keep", rebuilding_keep)

    response = _post_pin(client, _digest(published, named))

    assert response.status_code == status, response.text
    version, holds = _read(store)
    if status == 404:
        assert response.json()["code"] == "artifact_not_found"
        assert (holds, copies.copied) == ([], [])
    else:
        # The hold and the copies are of the rebuilt files.
        assert [h.holder_kind for h in holds] == ["pin"]
        assert _pinned_bytes(copies, version) == {"parquet": _FILES["parquet"], "csv": rebuilt}


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (DatasetStoreConnectionError("connection lost"), SpecRegistryStoreError),
        (PoolTimeoutError("no connection free"), SpecRegistryUnavailable),
    ],
)
def test_a_pin_door_keep_whose_reread_after_a_rebuild_fails_raises_the_first_read_s_error(
    store, working, copies, monkeypatch, error, raised
):
    """The read of a rewritten row raises what the pin door's first keyed read raises for the
    same store failure, which every door answers as retryable 503."""
    _publish(store, working)
    frame = frame_record.read_v2_frame(store, version_id=_VERSION, dataset_ids=(_DATASET,))
    assert frame is not None

    def rebuilt_keep(*args, **kwargs):
        raise keeping.VersionRebuilt(kwargs["version_id"])

    def failing_read(*args, **kwargs):
        raise error

    monkeypatch.setattr(keeping, "keep", rebuilt_keep)
    monkeypatch.setattr(frame_record, "read_v2_frame", failing_read)

    with pytest.raises(raised):
        pin.keep_v2_version(
            _keeping(store, copies),
            frame,
            dataset_ids=(_DATASET,),
            artifact_digest=_digest(frame.version, "parquet"),
            principal=_PIN_SECRET,
            allowances=_ledger(store),
            caller=None,
            now=lambda: datetime.now(UTC),
        )


@pytest.mark.parametrize("granted", [True, False])
def test_a_pin_door_keep_past_a_spent_budget_refuses_with_no_hold_and_no_copy(
    store, working, copies, monkeypatch, granted
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    ledger = _ledger(store, pin_budget=10 if not granted else 0, pin=0 if not granted else 10)

    response = _post_pin(
        _pin_client(store, copies, ledger), _digest(published, "parquet"), granted=granted
    )

    expected = (503, "service_unavailable") if granted else (429, "allowance_exhausted")
    assert (response.status_code, response.json()["code"]) == expected
    assert "Retry-After" in response.headers
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied, _spent(store)) == (None, [], [], {})


def test_a_new_holder_of_a_kept_version_spends_nothing_and_a_refused_keep_gives_units_back(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    assert response.status_code == 200, response.text
    assert _spent(store) == {}

    # A keep that refuses before its copy gives its units back.
    gone = _VERSION
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.v2_version SET kept_at = NULL WHERE id = %s", (gone,))
        v2.insert_withdrawal(
            tx, version_id=gone, withdrawn_by="operator", reason="bad", replaced_by=None
        )
    spent: list[str] = []

    def spend(tx: Transaction) -> None:
        spent.append("unit")

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(
            store, copies, version_id=gone, holder=Holder(kind="pin", id="someone"), spend=spend
        )
    assert spent == []


def _keep_spend(store: LiveDatasetStore) -> Callable[[Transaction], v2.HoldCharge | None]:
    """The pin door's `spend` for a granted caller, over a limit ledger on `store`."""
    return functools.partial(
        spend_keep_units, _ledger(store), caller=None, clock=lambda: datetime.now(UTC)
    )


def test_a_keep_retried_during_its_copy_pays_once(store, working, copies, monkeypatch):
    _publish(store, working)
    paid: list[int] = []

    def spend(tx: Transaction) -> None:
        paid.append(1)

    copy = copies.copy

    def retry_then_copy(object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        monkeypatch.setattr(copies, "copy", copy)
        retry = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend)
        assert (retry.placed, retry.copied) == (False, 2)
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", retry_then_copy)
    first = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend)

    # The first call placed the hold and paid; the retry copied every file.
    assert (first.placed, first.copied) == (True, 0)
    assert paid == [1]
    assert _read(store)[0].kept_at is not None


def _caller_spend(
    store: LiveDatasetStore, key: str, *, pin: int = 10
) -> Callable[[Transaction], v2.HoldCharge | None]:
    """The pin door's `spend` for the address caller `key`, over a limit ledger on `store`
    that admits `pin` pins per caller."""
    return functools.partial(
        spend_keep_units,
        _ledger(store, pin=pin),
        caller=Caller(kind="address", key=key),
        clock=lambda: datetime.now(UTC),
    )


def _charge(key: str) -> dict[str, str]:
    return {"pin_budget": "all", "open_pin_budget": "all", "pin": key}


def test_two_holders_keeping_during_one_copy_each_pay_through_their_own_allowance(
    store, working, copies, monkeypatch
):
    """Two holders keep one unkept version at once, as two creates with one write token do,
    the second's copy failing: each is charged once through its own caller's allowance, a third whose caller has no pin
    left is refused and places no `hold` row, and a release after the version is kept gives
    nothing back."""
    _publish(store, working)
    second = Holder(kind="share", id="Second01:1")
    copy = copies.copy

    def keep_others_then_copy(
        object_name: str, *, grant: WriteGrant, size: int, sha256: str
    ) -> bool:
        monkeypatch.setattr(copies, "copy", copy)
        with pytest.raises(keeping.KeepUnfinished):
            keeping.keep(
                store,
                _HookedCopies(copies, _fail),
                version_id=_VERSION,
                holder=second,
                spend=_caller_spend(store, "ip:b"),
            )
        with pytest.raises(AllowanceExhausted):
            keeping.keep(
                store,
                copies,
                version_id=_VERSION,
                holder=Holder(kind="share", id="Refused1:1"),
                spend=_caller_spend(store, "ip:c", pin=0),
            )
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", keep_others_then_copy)
    keeping.keep(
        store, copies, version_id=_VERSION, holder=_HOLDER, spend=_caller_spend(store, "ip:a")
    )
    assert _read(store)[0].kept_at is not None
    assert keeping.release(store, version_id=_VERSION, holder=second)

    assert _charges(store) == [("live", _charge("ip:a")), ("ended", _charge("ip:b"))]
    assert _spent(store) == {
        ("all", "pin_budget"): 2,
        ("all", "open_pin_budget"): 2,
        ("ip:a", "pin"): 1,
        ("ip:b", "pin"): 1,
    }


def test_a_holder_releasing_during_anothers_copy_gets_its_own_units_back(
    store, working, copies, monkeypatch
):
    """A second holder keeps, its copy fails, and it releases while the first holder's copy runs: the second
    caller's units come back and the first caller's charge stands once the version is kept."""
    _publish(store, working)
    second = Holder(kind="share", id="Second01:1")
    copy = copies.copy

    def keep_release_then_copy(
        object_name: str, *, grant: WriteGrant, size: int, sha256: str
    ) -> bool:
        monkeypatch.setattr(copies, "copy", copy)
        with pytest.raises(keeping.KeepUnfinished):
            keeping.keep(
                store,
                _HookedCopies(copies, _fail),
                version_id=_VERSION,
                holder=second,
                spend=_caller_spend(store, "ip:b"),
            )
        assert keeping.release(store, version_id=_VERSION, holder=second)
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", keep_release_then_copy)
    keeping.keep(
        store, copies, version_id=_VERSION, holder=_HOLDER, spend=_caller_spend(store, "ip:a")
    )

    assert _read(store)[0].kept_at is not None
    assert _charges(store) == [("live", _charge("ip:a")), ("ended", None)]
    assert _spent(store) == {
        ("all", "pin_budget"): 1,
        ("all", "open_pin_budget"): 1,
        ("ip:a", "pin"): 1,
    }


def test_a_payer_releasing_during_the_copy_beside_a_free_hold_gets_its_units_back(
    store, working, copies, monkeypatch
):
    """A slot's free keep, which pays nothing, holds the version unkept; a user then pays for
    a keep and releases during its copy: the user's units come back and the free hold stays
    uncharged."""
    _publish(store, working)
    slot = Holder(kind="share", id="FreeSlot:1")
    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(store, _HookedCopies(copies, _fail), version_id=_VERSION, holder=slot)
    copy = copies.copy

    def release_then_copy(object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        monkeypatch.setattr(copies, "copy", copy)
        assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", release_then_copy)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=_keep_spend(store))

    assert _charges(store) == [("live", None), ("ended", None)]
    assert _spent(store) == {}


def _slot_keep_fails(store: LiveDatasetStore, copies: DirectoryCopies) -> None:
    """The slot pass's keep, which is given no `spend`, whose copy fails."""
    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(
            store,
            _HookedCopies(copies, _fail),
            version_id=_VERSION,
            holder=Holder(kind="share", id="FreeSlot:1"),
        )


def _component_pin_fails(store: LiveDatasetStore, copies: DirectoryCopies) -> None:
    """A component pin through a frame store with no allowances, as `reconcile-slot-holds`
    builds one, whose copy fails."""
    frames = LiveFrameStore(
        snapshots=FakeSnapshotReader(),
        artifacts=NoV1Artifacts(),  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=NoV1Artifacts(),  # ty: ignore[invalid-argument-type]
        allowances=None,
        keeping=KeepingDeps(
            store=store,
            copies=_HookedCopies(copies, _fail),  # ty: ignore[invalid-argument-type]
            objects=_keeping(store, copies).objects,
        ),
    )
    with pytest.raises(FrameUnavailable):
        frames.pin(
            frame_ref=FrameRef(spec_id=_DATASET, content_version=_VERSION),
            component_id="cmp_free",
            holder=Holder(kind="component", id="cmp_free"),
        )


@pytest.mark.parametrize("free_keep", [_slot_keep_fails, _component_pin_fails])
def test_a_free_keep_during_a_paid_copy_takes_no_charge(
    store, working, copies, monkeypatch, free_keep
):
    """A keep that pays nothing, placed while a paid copy runs, records no charge, and when
    the payer releases before the copy finishes the payer's units come back."""
    _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    copy = copies.copy

    def free_keep_release_then_copy(
        object_name: str, *, grant: WriteGrant, size: int, sha256: str
    ) -> bool:
        monkeypatch.setattr(copies, "copy", copy)
        free_keep(store, copies)
        assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)
        return copy(object_name, grant=grant, size=size, sha256=sha256)

    monkeypatch.setattr(copies, "copy", free_keep_release_then_copy)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=_keep_spend(store))

    assert _charges(store) == [("ended", None), ("live", None)]
    assert _spent(store) == {}


def test_a_keep_whose_copy_finds_its_version_gone_gives_its_units_back(store, working, copies):
    published = _publish(store, working)
    (working.root / published.files["csv"].object_name).unlink()

    with pytest.raises(VersionExpired):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=_keep_spend(store))

    assert (_read(store)[1], _spent(store)) == ([], {})


def test_a_keep_s_units_roll_back_with_its_hold_and_a_retry_spends_once(store, working, copies):
    _publish(store, working)
    spend = _keep_spend(store)

    def spend_then_fail(tx: Transaction) -> v2.HoldCharge | None:
        spend(tx)
        raise OSError("connection lost")

    with pytest.raises(OSError, match="connection lost"):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend_then_fail)
    assert (_read(store)[1], _spent(store)) == ([], {})

    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend)
    assert _spent(store) == {("all", "pin_budget"): 1}


def _charges(store: LiveDatasetStore) -> list[tuple[str | None, dict[str, str] | None]]:
    """Each `hold` row of the version, oldest first: when it was released, as text, and its
    charge."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT released_at IS NULL AS live, charge FROM datasets.hold "
            "WHERE version_id = %s ORDER BY id",
            (_VERSION,),
        )
    return [("live" if row["live"] else "ended", row["charge"]) for row in rows]


_CHARGE = {"pin_budget": "all"}


def _unfinished_keep(store: LiveDatasetStore, copies: DirectoryCopies) -> None:
    """A paid keep whose copy failed transiently: the hold and its charge stay."""
    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(
            store,
            _HookedCopies(copies, _fail),
            version_id=_VERSION,
            holder=_HOLDER,
            spend=_keep_spend(store),
        )
    assert _charges(store) == [("live", _CHARGE)]
    assert _spent(store) == {("all", "pin_budget"): 1}


def _retry_finds_the_version_gone(store, copies):
    with pytest.raises(VersionExpired):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=_keep_spend(store))


def _recover_finds_the_version_gone(store, copies):
    recovered = keeping.recover_keeps(store, copies, older_than=timedelta(0))
    assert recovered == keeping.RecoveredKeeps(finished=0, expired=1, failed=0)


def _holder_releases(store, copies):
    assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)


@pytest.mark.parametrize(
    "end", [_retry_finds_the_version_gone, _recover_finds_the_version_gone, _holder_releases]
)
def test_an_unfinished_keep_s_charge_comes_back_once_whatever_ends_its_hold(
    store, working, copies, end
):
    published = _publish(store, working)
    _unfinished_keep(store, copies)
    (working.root / published.files["csv"].object_name).unlink()

    end(store, copies)

    # The hold ended with its charge given back, in the transaction that ended it.
    assert (_charges(store), _spent(store)) == ([("ended", None)], {})
    # Nothing ends it again, so nothing comes back twice.
    assert keeping.recover_keeps(store, copies, older_than=timedelta(0)).expired == 0
    assert not keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    assert _spent(store) == {}


def test_a_withdrawal_ends_an_unfinished_keep_s_hold_and_refunds_its_charge(store, working, copies):
    _publish(store, working)
    _unfinished_keep(store, copies)

    with store.transaction() as tx:
        v2.lock_version(tx, _VERSION)
        v2.insert_withdrawal(
            tx, version_id=_VERSION, withdrawn_by="operator", reason="bad", replaced_by=None
        )
        assert v2.release_unkept_holds(tx, _VERSION) == 1

    assert (_charges(store), _spent(store)) == ([("ended", None)], {})


def test_a_finished_keep_s_charge_stands_through_the_release_of_its_hold(store, working, copies):
    _publish(store, working)
    _unfinished_keep(store, copies)

    assert keeping.recover_keeps(store, copies, older_than=timedelta(0)).finished == 1
    assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    assert (_charges(store), _spent(store)) == (
        [("ended", _CHARGE)],
        {("all", "pin_budget"): 1},
    )


def test_a_pin_door_pin_of_an_expired_v2_version_refuses_artifact_expired(
    store, working, copies, monkeypatch
):
    published = _publish(store, working, expires_at=datetime.now(UTC) - timedelta(minutes=1))
    monkeypatch.setenv("DFO_V2_KEEPING", "true")

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    assert (response.status_code, response.json()["code"]) == (410, "artifact_expired")
    assert _read(store)[1] == []


@pytest.mark.parametrize("refusal", ["digest", "withdrawn"])
def test_a_pin_door_pin_of_a_v2_version_refuses_a_digest_it_has_no_file_for_or_a_withdrawal(
    store, working, copies, monkeypatch, refusal
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    digest = _digest(published, "parquet")
    if refusal == "digest":
        digest = "sha256:" + "0" * 64
    else:
        with store.transaction() as tx:
            v2.insert_withdrawal(
                tx, version_id=_VERSION, withdrawn_by="operator", reason="bad", replaced_by=None
            )

    response = _post_pin(_pin_client(store, copies), digest)

    expected = (404, "artifact_not_found") if refusal == "digest" else (410, "snapshot_revoked")
    assert (response.status_code, response.json()["code"]) == expected
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied) == (None, [], [])


def test_a_pin_door_pin_of_a_v2_version_takes_the_v1_path_while_the_setting_is_off(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    # The v1 records hold no such version, as for any pin of a v2 version today.
    assert (response.status_code, response.json()["code"]) == (404, "snapshot_not_found")
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied) == (None, [], [])


# -- The v1 version, observations and download doors over a v2 version -----------------------


class _Signer:
    """An artefact store whose signed URL names the bucket and object it signs."""

    def signed_location_url(
        self, digest, *, tier, bucket, object_name, ttl, response_type, response_disposition
    ) -> str:
        return f"https://storage.test/{bucket}/{object_name}?type={response_type}"


class _NoV2Store:
    """A dataset store every transaction of which fails the test."""

    def transaction(self, *, deadline: float | None = None):
        raise AssertionError("the door read datasets.v2_version for a v1 version")


def _v1_snapshot_reader(v1: _V1Snapshot) -> FakeSnapshotReader:
    state = v1.read_version_state(v1.version.subject_id, v1.version.content_version)
    key = (v1.version.subject_id, v1.version.content_version)
    return FakeSnapshotReader(versions={key: v1.version}, locations={key: state.locations})


def _door_clients(deps: dict[str, object]) -> dict[str, TestClient]:
    cell = fake_deps_cell(graph=graph(), **deps)
    return {
        "version": make_client_for_door(build_snapshot_door(deps=cell)),
        "observations": make_client_for_door(build_observations_door(deps=cell)),
        "files": make_client_for_door(build_files_door(deps=cell)),
    }


def _v2_doors(store: LiveDatasetStore, copies: DirectoryCopies) -> dict[str, TestClient]:
    """The three doors with v1 records that have no version, over the v2 rows and buckets."""
    return _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(
                store=store, objects={Tier.working: copies.source, Tier.pinned: copies.target}
            ),
        }
    )


def _get(clients: dict[str, TestClient], door: str, version: v2.Version) -> Response:
    path = f"/api/datasets/{version.dataset_id}/{version.version_id}"
    if door == "observations":
        path += "/observations"
    elif door == "files":
        path += f"/files/{_digest(version, 'csv')}"
    return clients[door].get(path, follow_redirects=False)


def _without(body: dict, *keys: str) -> dict:
    return {key: value for key, value in body.items() if key not in keys}


def test_the_v1_version_door_lists_a_v2_version_s_files_under_their_digests(store, working, copies):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    clients = _v2_doors(store, copies)
    v1_clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": v1,
        }
    )

    response = _get(clients, "version", version)
    expected = _get(v1_clients, "version", version)

    assert response.status_code == expected.status_code == 200, response.text
    body = response.json()
    base = f"/api/datasets/{version.dataset_id}/{version.version_id}/files"
    assert [
        (artifact["rendering"], artifact["artifact_digest"], artifact["url"], artifact["bytes"])
        for artifact in body["artifacts"]
    ] == [
        (
            {"format": "csv", "bundle": False, "layout": "frame"},
            _digest(version, "csv"),
            f"{base}/{_digest(version, 'csv')}",
            version.files["csv"].bytes,
        ),
        (
            {"format": "parquet", "bundle": False, "layout": "named"},
            _digest(version, "data"),
            f"{base}/{_digest(version, 'data')}",
            version.files["data"].bytes,
        ),
        (
            {"format": "frame"},
            _digest(version, "parquet"),
            f"{base}/{_digest(version, 'parquet')}",
            version.files["parquet"].bytes,
        ),
    ]
    assert body["retention"] == {
        "pinned": False,
        "held_until": cast("datetime", version.expires_at).isoformat().replace("+00:00", "Z"),
    }
    # Every fact the v1 record of the same build states, the v2 version states too.
    assert _without(body, "artifacts", "retention") == _without(
        expected.json(), "artifacts", "retention"
    )

    # Each listed link redirects to its object, whose bytes hash to the listed digest.
    for artifact in body["artifacts"]:
        followed = clients["files"].get(artifact["url"], follow_redirects=False)
        assert followed.status_code == 302, followed.text
        location = followed.headers["location"]
        assert location.startswith("https://storage.test/working/")
        object_name = location.removeprefix("https://storage.test/working/").split("?")[0]
        data = (working.root / object_name).read_bytes()
        assert f"sha256:{hashlib.sha256(data).hexdigest()}" == artifact["artifact_digest"]
    other = clients["files"].get(f"{base}/sha256:{'0' * 64}", follow_redirects=False)
    assert (other.status_code, other.json()["code"]) == (404, "artifact_not_found")


def test_the_v1_observations_door_reads_a_v2_version_s_rows_as_v1_reads_its_frame(
    store, working, copies
):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    v1_clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": v1,
        }
    )

    response = _get(_v2_doors(store, copies), "observations", version)
    expected = _get(v1_clients, "observations", version)

    assert response.status_code == expected.status_code == 200, response.text
    assert response.json() == expected.json()
    assert response.json()["total_obs"] == 2


def test_a_kept_v2_version_is_read_from_the_pinned_bucket_once_its_working_object_has_gone(
    store, working, copies
):
    version = _built(store, working)
    keeping.keep(store, copies, version_id=version.version_id, holder=_HOLDER)
    for format_ in version.files:
        (working.root / version.files[format_].object_name).unlink()
    clients = _v2_doors(store, copies)

    listed = _get(clients, "version", version)
    observations = _get(clients, "observations", version)

    assert listed.status_code == observations.status_code == 200, listed.text
    assert listed.json()["retention"] == {"pinned": True}
    assert {artifact["tier"] for artifact in listed.json()["artifacts"]} == {"pinned"}
    assert observations.json()["total_obs"] == 2


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize(
    ("state", "refusal"),
    [("withdrawn", (410, "snapshot_revoked")), ("expired", (410, "artifact_expired"))],
)
def test_a_v1_door_refuses_a_withdrawn_v2_version_revoked_and_an_expired_one_expired(
    store, working, copies, door, state, refusal
):
    version = _built(store, working)
    with store.transaction() as tx:
        if state == "withdrawn":
            v2.insert_withdrawal(
                tx,
                version_id=version.version_id,
                withdrawn_by="operator",
                reason="bad rows",
                replaced_by=None,
            )
        else:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' "
                "WHERE id = %s",
                (version.version_id,),
            )

    response = _get(_v2_doors(store, copies), door, version)

    assert (response.status_code, response.json()["code"]) == refusal


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_door_reads_a_v1_version_from_the_v1_records_alone(store, working, door):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": _V1Store(v1),
            "v2_files": V2Files(store=_NoV2Store(), objects={}),  # ty: ignore[invalid-argument-type]
        }
    )
    if door == "files":
        path = f"/api/datasets/{version.dataset_id}/{version.version_id}/files/{v1.digest}"
        response = clients["files"].get(path, follow_redirects=False)
    else:
        response = _get(clients, door, version)

    assert response.status_code == (302 if door == "files" else 200), response.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize("case", ["unknown_version", "another_dataset"])
def test_a_v1_door_refuses_a_version_neither_record_has_as_before(
    store, working, copies, door, case
):
    version = _built(store, working)
    if case == "unknown_version":
        asked = dataclasses.replace(version, version_id="cv_" + "e" * 32)
    else:
        # The version exists, under a different registered dataset than the path names.
        other = register_definition(build_deps(store), window={"kind": "latest"})
        asked = dataclasses.replace(version, dataset_id=other)

    response = _get(_v2_doors(store, copies), door, asked)

    assert (response.status_code, response.json()["code"]) == (404, "snapshot_not_found")


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_miss_stays_404_with_the_v2_store_down_and_a_stored_v2_version_still_opens(
    store, working, copies, monkeypatch, door
):
    for setting in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS", "DFO_V2_MOUNT_JOBS"):
        monkeypatch.delenv(setting, raising=False)
    version = _built(store, working)
    # With every v2 setting off, the keyed read after the v1 miss fails.
    down = _FailingStore(DatasetStoreConnectionError("connection lost"))
    before = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(store=down, objects={}),  # ty: ignore[invalid-argument-type]
        }
    )

    missed = _get(before, door, version)
    opened = _get(_v2_doors(store, copies), door, version)

    assert (missed.status_code, missed.json()["code"]) == (404, "snapshot_not_found")
    assert opened.status_code == (302 if door == "files" else 200), opened.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize("setting", ["DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"])
def test_a_v1_miss_answers_retryable_503_with_the_v2_read_failing_while_a_setting_is_on(
    store, working, monkeypatch, door, setting
):
    for name in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(setting, "1")
    version = _built(store, working)
    down = _FailingStore(PoolTimeoutError("no connection free"))
    clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(store=down, objects={}),  # ty: ignore[invalid-argument-type]
        }
    )

    response = _get(clients, door, version)

    assert (response.status_code, response.json()["retryable"]) == (503, True), response.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_door_that_missed_finds_a_version_another_store_publishes_next_with_no_wait(
    store, working, copies, door
):
    clients = _v2_doors(store, copies)
    unknown = v2.Version(
        version_id="cv_" + "f" * 32,
        dataset_id=_DATASET,
        built_at=datetime.now(UTC),
        read_at=datetime.now(UTC),
        release=None,
        release_read_at=datetime.now(UTC),
        facts={},
        files={"csv": v2.RecordedFile(object_name="x", bytes=1, sha256="0" * 64)},
    )
    missed = _get(clients, door, unknown)
    publisher = ConnectionPool(connect=connect_live, size=2)
    try:
        version = _built(LiveDatasetStore(connections=publisher), working)
    finally:
        publisher.close_all()

    opened = _get(clients, door, version)

    # No definition is registered before the build, so v1 answers the miss `spec_not_found`.
    assert (missed.status_code, missed.json()["code"]) == (404, "spec_not_found")
    assert opened.status_code == (302 if door == "files" else 200), opened.text


def test_the_observations_door_refuses_a_v2_file_whose_bytes_do_not_hash_to_the_record(
    store, working, copies
):
    version = _built(store, working)
    (working.root / version.files["parquet"].object_name).write_bytes(b"not the recorded bytes")

    response = _get(_v2_doors(store, copies), "observations", version)

    assert response.status_code >= 500, response.text


class _FailingStore:
    """A dataset store whose every transaction raises `error`."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def transaction(self, *, deadline: float | None = None):
        raise self._error


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (DatasetStoreConnectionError("connection lost"), SpecRegistryStoreError),
        (PoolTimeoutError("no connection free"), SpecRegistryUnavailable),
    ],
)
@pytest.mark.parametrize("setting", ["DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"])
def test_a_failed_v2_lookup_after_a_v1_miss_raises_the_error_a_failed_spec_read_does_when_on(
    copies, monkeypatch, error, raised, setting
):
    monkeypatch.setenv(setting, "1")
    files = V2Files(
        store=_FailingStore(error),  # ty: ignore[invalid-argument-type]
        objects={Tier.working: copies.source, Tier.pinned: copies.target},
    )

    def missed():
        raise SnapshotNotFound(id=_DATASET, content_version=_VERSION)

    with pytest.raises(raised):
        v1_or_v2(
            missed,
            lambda stored: stored,
            files=files,
            id=_DATASET,
            content_version=_VERSION,
            now=lambda: datetime.now(UTC),
        )


def test_a_kept_then_released_v2_version_is_reported_unpinned_with_its_expiry(
    store, working, copies
):
    version = _built(store, working)
    keeping.keep(store, copies, version_id=version.version_id, holder=_HOLDER)
    pinned = _get(_v2_doors(store, copies), "version", version)
    keeping.release(store, version_id=version.version_id, holder=_HOLDER)
    released, _ = _read_version(store, version.version_id)

    response = _get(_v2_doors(store, copies), "version", version)

    assert pinned.json()["retention"] == {"pinned": True}
    assert response.status_code == 200, response.text
    assert response.json()["retention"] == {
        "pinned": False,
        "held_until": cast("datetime", released.expires_at).isoformat().replace("+00:00", "Z"),
    }


class _V1Store(_Signer):
    """The v1 record's artefact store: its bytes by digest, and signed URLs."""

    def __init__(self, v1: _V1Snapshot) -> None:
        self._v1 = v1

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        return self._v1.get(artifact_digest=artifact_digest, tier=tier)


def _two_paid_keeps_unfinished(store: LiveDatasetStore, copies: DirectoryCopies) -> None:
    """Two holders' paid keeps, each with a failed copy: two live rows on the unkept version,
    each charged."""
    _unfinished_keep(store, copies)
    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(
            store,
            _HookedCopies(copies, _fail),
            version_id=_VERSION,
            holder=Holder(kind="share", id="Second01:1"),
            spend=_keep_spend(store),
        )
    assert _charges(store) == [("live", _CHARGE), ("live", _CHARGE)]
    assert _spent(store) == {("all", "pin_budget"): 2}


def _takedown_ends_unkept_holds(store: LiveDatasetStore, copies: DirectoryCopies) -> None:
    """Takedown's statements for an unkept version."""
    with store.transaction() as tx:
        v2.lock_version(tx, _VERSION)
        v2.insert_withdrawal(
            tx, version_id=_VERSION, withdrawn_by="operator", reason="bad", replaced_by=None
        )
        assert v2.release_unkept_holds(tx, _VERSION) == 2


@pytest.mark.parametrize("end", [_recover_finds_the_version_gone, _takedown_ends_unkept_holds])
def test_ending_two_paid_holds_together_gives_each_charge_back(store, working, copies, end):
    published = _publish(store, working)
    _two_paid_keeps_unfinished(store, copies)
    (working.root / published.files["csv"].object_name).unlink()

    end(store, copies)

    assert (_charges(store), _spent(store)) == ([("ended", None), ("ended", None)], {})


def test_migration_holds_and_a_later_payer_keep_the_same_version_for_free(store, working, copies):
    """Migrated pins and cited frames use keep without a spend callback. A paying
    holder arriving after that first copy must never be charged either."""
    _publish(store, working)
    pin = Holder(kind="pin", id="migrated")
    cited = Holder(kind="component", id="cmp_cited")
    migrated = keeping.keep(store, copies, version_id=_VERSION, holder=pin)
    frame = keeping.keep(store, copies, version_id=_VERSION, holder=cited)
    payer = keeping.keep(
        store, copies, version_id=_VERSION, holder=_HOLDER, spend=_keep_spend(store)
    )

    assert migrated.placed and frame.placed and payer.placed
    assert (migrated.copied, frame.copied, payer.copied) == (len(_FILES), 0, 0)
    with store.transaction() as tx:
        charges = [hold.charge for hold in v2.live_holds(tx, _VERSION)]
    assert charges == [None, None, None]
    assert _spent(store) == {}


def test_a_snapshot_answer_share_s_v1_part_reopens_the_kept_version_through_the_v1_doors(
    store, working, copies, monkeypatch
):
    from pydantic import SecretStr

    from dfo_apis.presentation.shares.door import SHARES_DEPS_SLOT, answer_holder
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_data_tools.platform.runtime.config import CallerSettings
    from tests.apis.presentation.shares.test_shares_door import Allowances
    from tests.apis.presentation.store.conftest import FakePresentationStore

    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_V2_ANSWER_SHARES", "true")
    version = _built(store, working)
    frames = _frame_store(store, copies)
    surface = presentation_surface(
        frame_store=frames,
        revision_store=FakeRevisionStore(),
        release_registry=FakeReleaseRegistry(
            release=load_release(catalogue_dir=require_catalogue_dir())
        ),
        share_store=LiveShareStore(store=FakePresentationStore()),
        allowances=Allowances(limit=5),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("share-test-key")),
        dataset_store=store,
    )
    drawn = {"part_index": 0, "dataset": version.dataset_id, "version": version.version_id}
    answer = {"query": "aid to Kenya", "parts": [drawn]}
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        getattr(client.app.state, SHARES_DEPS_SLOT.name).slot_pins = frames
        created = client.post(
            "/api/presentation/shares",
            json={"kind": "search", "latest": False, "answer": answer},
            headers={"x-forwarded-for": "203.0.113.7"},
        )
        assert created.status_code == 201, created.text
        share_id = created.json()["id"]
        (part,) = client.get(f"/api/presentation/shares/{share_id}").json()["payload"]["parts"]

    assert (part["spec_id"], part["content_version"], part["artifact_digest"]) == (
        version.dataset_id,
        version.version_id,
        _digest(version, "csv"),
    )
    _, holds = _read_version(store, version.version_id)
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", answer_holder(share_id).id)]

    # A reader of v1 shares opens the part's version, rows and CSV through the v1 doors, from
    # the pinned bucket once the working objects have gone.
    for format_ in version.files:
        (working.root / version.files[format_].object_name).unlink()
    clients = _v2_doors(store, copies)
    opened = clients["version"].get(f"/api/datasets/{part['spec_id']}/{part['content_version']}")
    assert opened.status_code == 200, opened.text
    assert part["artifact_digest"] in [a["artifact_digest"] for a in opened.json()["artifacts"]]
    rows = _get(clients, "observations", version)
    assert rows.status_code == 200, rows.text
    assert rows.json()["total_obs"] == 2
    csv = clients["files"].get(
        f"/api/datasets/{part['spec_id']}/{part['content_version']}/files/{part['artifact_digest']}",
        follow_redirects=False,
    )
    assert csv.status_code == 302, csv.text
    assert csv.headers["location"].startswith("https://storage.test/pinned/")
