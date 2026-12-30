"""Keeping a v2 version (`keeping.keep`, `release`, `recover_keeps`), and Presentation's pin and
the datasets pin door's pin of a v2 version under `DFO_V2_KEEPING`, against a migrated Postgres clone. Buckets are
directories (`DirectoryObjects`, `DirectoryCopies`), so a child killed mid-keep
(`_keep_crash_child`) leaves the objects it copied."""

from __future__ import annotations

import functools
import hashlib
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

import pytest

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
)
from dfo_apis.datasets.admission.retention_admission import spend_keep_units
from dfo_apis.datasets.execution.v2_jobs import run_build_job
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps, VersionExpired
from dfo_apis.datasets.serving.builds.stored_v2 import V2Files, v1_or_v2
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.maintenance import references
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.named import CopyDiffers, ObjectNameTaken, SourceObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotNotFound,
    StoredVersion,
    manifest_facts_from_document,
)
from dfo_apis.stores.specs.errors import (
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.v2.versions import retention
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.wire.caller import Caller
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
)
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    NoV1Artifacts,
    build_deps,
    grant_for,
    register_definition,
)
from tests.apis.retention.stepping import RecordedTransaction, TransactionRecord
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    database_name,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of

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
        facts=facts_of(),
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
    """`DirectoryCopies` that runs `before` once, ahead of the first copy. The other copies wait for
    it to end, and a `before` that raises fails every copy, so none lands beside the failure."""

    def __init__(self, copies: DirectoryCopies, before: Callable[[], None]) -> None:
        self._copies = copies
        self._before: Callable[[], None] | None = before
        self._running_before = threading.Lock()
        self._failure: Exception | None = None

    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        with self._running_before:
            before, self._before = self._before, None
            if before is not None:
                try:
                    before()
                except Exception as exc:
                    self._failure = exc
            if self._failure is not None:
                raise self._failure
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


def _read_by_the_version(store: LiveDatasetStore, input_id: str) -> None:
    """Add the version `input_id`, and make it the one input of the version under test."""
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files, expires_at) SELECT %s, dataset_id, built_at, "
            "read_at, release, release_read_at, facts, '{}', expires_at "
            "FROM datasets.v2_version WHERE id = %s",
            (input_id, _VERSION),
        )
        tx.execute(
            "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
            (f'{{"x": "{input_id}"}}', _VERSION),
        )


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
        # A takedown of an input the first build read tombstones the first build's objects. The
        # rebuilt version reads another input, and stands.
        pytest.param("tombstoned", id="the-old-input-is-withdrawn"),
    ],
)
def test_a_rebuild_during_the_copy_leaves_the_keep_to_recover_the_new_files(
    store, working, copies, old_objects
):
    old = _publish(store, working)
    old_input = _INPUT
    if old_objects == "tombstoned":
        _read_by_the_version(store, old_input)
    rebuilt: dict[str, v2.RecordedFile] = {}

    def rebuild() -> None:
        rebuilt.update(_rebuild(store, working))
        if old_objects == "tombstoned":
            with store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.v2_version SET inputs = '{}' WHERE id = %s", (_VERSION,)
                )
                v2.insert_withdrawal(tx, version_id=old_input, withdrawn_by="ops", reason="bad")
            raise CopyDiffers(bucket="working", object_name="tombstoned")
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


def _withdraw(store: LiveDatasetStore, version_id: str = _VERSION) -> None:
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=version_id, withdrawn_by="ops", reason="takedown")


def test_a_withdrawal_during_the_copy_leaves_the_keep_unrecorded(store, working, copies):
    _publish(store, working)
    withdrawing = _HookedCopies(copies, lambda: _withdraw(store))

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(store, withdrawing, version_id=_VERSION, holder=_HOLDER)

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


_INPUT = "cv_" + "4" * 32


@pytest.mark.parametrize(
    ("found_at", "withdrawn"),
    [
        pytest.param("register", _VERSION, id="register"),
        pytest.param(ObjectNameTaken(bucket="pinned", object_name="taken"), _VERSION, id="copy"),
        pytest.param(
            CopyDiffers(bucket="working", object_name="tombstoned"), _VERSION, id="source"
        ),
        pytest.param(
            SourceObjectMissing(bucket="working", object_name="deleted"),
            _VERSION,
            id="deleted-source",
        ),
        pytest.param(
            CopyDiffers(bucket="working", object_name="tombstoned"),
            _INPUT,
            id="input-of-the-source",
        ),
    ],
)
def test_a_keep_that_meets_a_withdrawal_ends_its_holds_under_the_version_lock(
    found_at: str | Exception, withdrawn: str, store, working, copies, monkeypatch
):
    """The keep's copy finds the withdrawal, of the version or of an input, in its write
    registration, or as a tombstone under the name of a copy or of its source, or as a deleted
    source. It ends the version's unkept `hold` rows in a transaction that locks the version row
    first, so no transaction of the keep locks a `hold` row out of order."""
    _publish(store, working)
    _read_by_the_version(store, _INPUT)
    copying = copies
    if isinstance(found_at, str):
        register = write_grants.register

        def withdrawn_first(tx: Transaction, *args: object, **kwargs: object) -> object:
            # A store runs one transaction per thread, and this one is open.
            withdrawing = threading.Thread(target=_withdraw, args=(store,))
            withdrawing.start()
            withdrawing.join()
            return register(tx, *args, **kwargs)

        monkeypatch.setattr(write_grants, "register", withdrawn_first)
    else:

        def meet_tombstone() -> None:
            _withdraw(store, withdrawn)
            raise found_at

        copying = _HookedCopies(copies, meet_tombstone)
    recording = _RecordingStore(store)

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(recording, copying, version_id=_VERSION, holder=_HOLDER)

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
    keeping.release(store, version_id=_VERSION, holder=keeping.Holder(kind="component", id="cmp_a"))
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


# -- Stored v2 frames -------------------------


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


def test_the_stored_manifest_validates_as_v1_s_manifest(store, working):
    version = _built(store, working)

    manifest = stored_manifest(_stored(version))

    assert manifest.content_version == version.version_id
    assert manifest.coverage.rows == 2
    assert [source.ref for source in manifest.citation.sources] == ["OECD_DAC2A"]
    # The manifest sits outside the facts route 10 serves.
    assert "manifest" not in version.facts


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


# -- Pin budgets -------------------------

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


def _digest(version: v2.Version, format_: v2.FileFormat) -> str:
    return f"sha256:{version.files[format_].sha256}"


def _keep_spend(store: LiveDatasetStore) -> Callable[[Transaction], v2.HoldCharge | None]:
    """The pin door's `spend` for a granted caller, over a limit ledger on `store`."""
    return functools.partial(
        spend_keep_units, _ledger(store), caller=None, clock=lambda: datetime.now(UTC)
    )


def test_a_keep_retried_during_its_copy_pays_once(store, working, copies):
    _publish(store, working)
    paid: list[int] = []

    def spend(tx: Transaction) -> None:
        paid.append(1)

    def retry() -> None:
        retried = keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER, spend=spend)
        assert (retried.placed, retried.copied) == (False, 2)

    first = keeping.keep(
        store, _HookedCopies(copies, retry), version_id=_VERSION, holder=_HOLDER, spend=spend
    )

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
    store, working, copies
):
    """Two holders keep one unkept version at once, as two creates with one write token do,
    the second's copy failing: each is charged once through its own caller's allowance, a third whose caller has no pin
    left is refused and places no `hold` row, and a release after the version is kept gives
    nothing back."""
    _publish(store, working)
    second = Holder(kind="share", id="Second01:1")

    def keep_others() -> None:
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

    keeping.keep(
        store,
        _HookedCopies(copies, keep_others),
        version_id=_VERSION,
        holder=_HOLDER,
        spend=_caller_spend(store, "ip:a"),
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


def test_a_holder_releasing_during_anothers_copy_gets_its_own_units_back(store, working, copies):
    """A second holder keeps, its copy fails, and it releases while the first holder's copy runs: the second
    caller's units come back and the first caller's charge stands once the version is kept."""
    _publish(store, working)
    second = Holder(kind="share", id="Second01:1")

    def keep_and_release() -> None:
        with pytest.raises(keeping.KeepUnfinished):
            keeping.keep(
                store,
                _HookedCopies(copies, _fail),
                version_id=_VERSION,
                holder=second,
                spend=_caller_spend(store, "ip:b"),
            )
        assert keeping.release(store, version_id=_VERSION, holder=second)

    keeping.keep(
        store,
        _HookedCopies(copies, keep_and_release),
        version_id=_VERSION,
        holder=_HOLDER,
        spend=_caller_spend(store, "ip:a"),
    )

    assert _read(store)[0].kept_at is not None
    assert _charges(store) == [("live", _charge("ip:a")), ("ended", None)]
    assert _spent(store) == {
        ("all", "pin_budget"): 1,
        ("all", "open_pin_budget"): 1,
        ("ip:a", "pin"): 1,
    }


def test_a_payer_releasing_during_the_copy_beside_a_free_hold_gets_its_units_back(
    store, working, copies
):
    """A slot's free keep, which pays nothing, holds the version unkept; a user then pays for
    a keep and releases during its copy: the user's units come back and the free hold stays
    uncharged."""
    _publish(store, working)
    slot = Holder(kind="share", id="FreeSlot:1")
    with pytest.raises(keeping.KeepUnfinished):
        keeping.keep(store, _HookedCopies(copies, _fail), version_id=_VERSION, holder=slot)

    def release() -> None:
        assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    keeping.keep(
        store,
        _HookedCopies(copies, release),
        version_id=_VERSION,
        holder=_HOLDER,
        spend=_keep_spend(store),
    )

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

    def free_keep_and_release() -> None:
        free_keep(store, copies)
        assert keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    keeping.keep(
        store,
        _HookedCopies(copies, free_keep_and_release),
        version_id=_VERSION,
        holder=_HOLDER,
        spend=_keep_spend(store),
    )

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


def _copy_of(store: LiveDatasetStore, version_id: str, *, expires: str = "NULL") -> str:
    """A second version of the dataset, kept as `_VERSION` is."""
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files, kept_at, expires_at, released_at) "
            "SELECT %s, dataset_id, built_at, read_at, release, release_read_at, facts, files, "
            f"kept_at, {expires}, released_at FROM datasets.v2_version WHERE id = %s",
            (version_id, _VERSION),
        )
    return version_id


def _held_by(store: LiveDatasetStore, *holders: Holder) -> set[tuple[str, str]]:
    with store.transaction() as tx:
        return {(row.holder.id, row.version_id) for row in keeping.held_versions(tx, set(holders))}


_OTHER = Holder(kind="component", id="cmp_b")


def test_settling_places_what_is_missing_ends_what_is_not_needed_and_finds_nothing_twice(
    store, working, copies
):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.keep(store, copies, version_id=_VERSION, holder=_OTHER)
    second = _copy_of(store, "cv_" + "5" * 32)
    third = _copy_of(store, "cv_" + "6" * 32)

    with store.transaction() as tx:
        moved = keeping.settle_holds(tx, {_HOLDER: [second, third]})
    held = _held_by(store, _HOLDER, _OTHER)
    first, _ = _read(store)
    with store.transaction() as tx:
        again = keeping.settle_holds(tx, {_HOLDER: [second, third]})
        last = keeping.settle_holds(tx, {_OTHER: ()})

    assert moved == keeping.SettledHolds(placed=2, ended=1)
    assert held == {("cmp_a", second), ("cmp_a", third), ("cmp_b", _VERSION)}
    # The other holder still keeps the first version, so it did not start to expire.
    assert (first.expires_at, first.released_at) == (None, None)
    assert again == keeping.SettledHolds()
    assert last == keeping.SettledHolds(ended=1)
    version, _ = _read(store)
    assert version.expires_at is not None and version.released_at is not None


def test_settling_stops_the_expiry_of_a_version_it_places_a_row_on(store, working, copies):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    assert _read(store)[0].expires_at is not None

    with store.transaction() as tx:
        settled = keeping.settle_holds(tx, {_OTHER: [_VERSION]})

    version, _ = _read(store)
    assert settled == keeping.SettledHolds(placed=1)
    assert (version.expires_at, version.released_at) == (None, None)


def test_settling_refunds_each_row_it_ends_on_a_version_not_yet_kept(store, working, copies):
    _publish(store, working)
    _two_paid_keeps_unfinished(store, copies)

    with store.transaction() as tx:
        settled = keeping.settle_holds(tx, {_HOLDER: (), Holder("share", "Second01:1"): ()})

    assert settled == keeping.SettledHolds(ended=2)
    assert (_charges(store), _spent(store)) == ([("ended", None), ("ended", None)], {})


@pytest.mark.parametrize("state", ["unkept", "expired", "gone", "withdrawn"])
def test_settling_places_no_row_on_a_version_that_cannot_be_kept(store, working, copies, state):
    """Each is `refused` but a withdrawn one, which no holder can need."""
    _publish(store, working)
    needed = _VERSION
    if state != "unkept":
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    if state == "expired":
        needed = _copy_of(store, "cv_" + "5" * 32, expires="now() - interval '1 minute'")
    elif state == "gone":
        needed = "cv_" + "7" * 32
    elif state == "withdrawn":
        _withdraw(store)

    with store.transaction() as tx:
        settled = keeping.settle_holds(tx, {_OTHER: [needed]})

    refused = () if state == "withdrawn" else (needed,)
    assert settled == keeping.SettledHolds(refused=refused)
    assert _held_by(store, _OTHER) == set()


def test_settling_leaves_a_row_placed_after_the_rows_were_read(store, working, copies):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    second = _copy_of(store, "cv_" + "5" * 32)
    with store.transaction() as tx:
        read = keeping.held_versions(tx, {_HOLDER})
    keeping.keep(store, copies, version_id=second, holder=_HOLDER)

    with store.transaction() as tx:
        settled = keeping.settle_holds(tx, {_HOLDER: ()}, held=read)

    assert settled == keeping.SettledHolds(ended=1)
    assert _held_by(store, _HOLDER) == {("cmp_a", second)}


@pytest.mark.parametrize("first_ends", [True, False])
def test_two_settles_of_one_version_wait_for_each_other_and_leave_it_kept(
    store, working, copies, first_ends
):
    """One ends the version's last row while another places one. Whichever is first, the version
    has a live row and no expiry after both."""
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    needs = [{_HOLDER: ()}, {_OTHER: [_VERSION]}]
    if not first_ends:
        needs.reverse()
    started = threading.Event()

    def settle() -> None:
        with store.transaction() as tx:
            started.set()
            keeping.settle_holds(tx, needs[1])

    later = threading.Thread(target=settle)
    with store.transaction() as tx:
        keeping.settle_holds(tx, needs[0])
        later.start()
        assert started.wait(timeout=10)
    later.join(timeout=10)

    version, holds = _read(store)
    assert not later.is_alive()
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", "cmp_b")]
    assert (version.expires_at, version.released_at) == (None, None)
