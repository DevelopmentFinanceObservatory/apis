"""The operations the retention harness interleaves, each run by one `Actor` over its own
stepped store and buckets.

Each operation catches the refusals its caller would treat as an answer (a withdrawn or
expired version, a refused takedown) and returns what it did; anything else it raises is
reported by the schedule as the operation failing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dfo_apis.datasets.serving.builds import expiry, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.publication import Refused
from dfo_apis.datasets.serving.builds.takedown import (
    TakedownRefused,
    complete_withdrawals,
    reconcile_withdrawn,
    take_down,
)
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.maintenance.cited_frames import backfill_cited_frames
from dfo_apis.maintenance.pin_migration import migrate_pins
from dfo_apis.stores.artifacts.named import ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    grant_for,
    publish_registered,
)
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed
from tests.apis.retention.stepping import Actor, SteppedBucket, SteppedCopies, SteppedStore
from tests.apis.retention.worlds import PUBLISHED, World
from tests.apis.stores.database import live_database as live
from tests.apis.v2.test_versions_live import _sql

KEEP_HOLDER = Holder(kind="component", id="cmp_harness")

_REFUSALS = (
    keeping.VersionWithdrawn,
    keeping.VersionExpired,
    keeping.VersionUnknown,
    keeping.VersionStoredOtherwise,
    keeping.DatasetUnregistered,
    keeping.KeepUnfinished,
    TakedownRefused,
)


@dataclass(frozen=True)
class Refusal:
    """A refusal the operation's caller answers with, which is not a failure."""

    error: Exception


@dataclass
class Env:
    """What one actor runs over: the world, its stepped store, buckets and copies."""

    world: World
    root: Path
    actor: Actor
    store: SteppedStore
    working: SteppedBucket
    pinned: SteppedBucket
    copies: SteppedCopies

    @property
    def buckets(self) -> dict[Tier, SteppedBucket]:
        return {Tier.working: self.working, Tier.pinned: self.pinned}


@contextmanager
def env_for(world: World, root: Path, actor: Actor) -> Generator[Env]:
    """An `Env` over the schedule's database and bucket copy at `root`."""
    pool = ConnectionPool(connect=live.connect_live, size=4)
    try:
        working = DirectoryObjects(root / "bucket")
        pinned = DirectoryObjects(root / "pinned", tier="pinned")
        yield Env(
            world=world,
            root=root,
            actor=actor,
            store=SteppedStore(LiveDatasetStore(connections=pool), actor),
            working=SteppedBucket(working, actor),
            pinned=SteppedBucket(pinned, actor),
            copies=SteppedCopies(DirectoryCopies(working, pinned.root), actor),
        )
    finally:
        pool.close_all()


def _takedown(env: Env) -> object:
    try:
        return take_down(
            env.store,
            env.buckets,
            version_id=env.world.target,
            reason="licence withdrawn",
            withdrawn_by="harness",
        )
    except TakedownRefused as refused:
        return Refusal(refused)


def _definition_expiry(env: Env) -> object:
    return expiry.delete_unused_definitions(env.store)


def _pinned_expiry(env: Env) -> object:
    marked = expiry.mark_expired(env.store)
    return marked, expiry.delete_marked(env.store, env.pinned, marked_before=timedelta(0))


def _keep_release(env: Env) -> object:
    try:
        kept = keeping.keep(env.store, env.copies, version_id=env.world.target, holder=KEEP_HOLDER)
    except _REFUSALS as refused:
        return Refusal(refused)
    return kept, keeping.release(env.store, version_id=env.world.target, holder=KEEP_HOLDER)


def _snapshots(env: Env) -> LiveSnapshotReader:
    return LiveSnapshotReader(store=env.store, facts_stamp=NO_FACTS)


def _migrate(env: Env) -> object:
    return migrate_pins(
        env.store,
        snapshots=_snapshots(env),
        pinned=env.pinned,
        pinned_writes=env.pinned,
        copies=env.copies,
        missing_components=lambda ids: [],
        dry_run=False,
    )


def _backfill(env: Env) -> object:
    return backfill_cited_frames(
        env.store,
        snapshots=_snapshots(env),
        pinned=env.pinned,
        pinned_writes=env.pinned,
        ai_frames=DirectoryObjects(env.root / "ai"),
        copies=env.copies,
        missing_components=lambda ids: [],
        inventory=(),
        working=env.working,
        working_writes=env.working,
        export=env.world.export,
        dry_run=False,
        dispatch=None,
    )


def _publication(env: Env) -> object:
    """Publish `PUBLISHED`, derived from the target, as the head of the world's empty
    dataset."""
    data = PUBLISHED.encode()
    name = f"{PUBLISHED}/job.1/data.csv"
    try:
        with env.working.create(
            name, grant=grant_for(env.working, name), content_type="text/csv"
        ) as sink:
            sink.write(data)
    except ObjectNameTaken:
        # An earlier attempt's object, or a takedown's tombstone: the build's upload fails.
        if env.working.is_tombstone(name):
            return Refusal(RuntimeError(f"{name} is a tombstone"))
    jobs = LiveJobStore(store=env.store, backlog_max=20, deadline_seconds=3_600)
    try:
        job = _claimed(jobs, env.world.other_dataset)
    except AssertionError:
        # Another attempt holds the build job's claim; its lease decides, as for a worker.
        return Refusal(RuntimeError("the build job is claimed by another attempt"))
    return publish_registered(
        env.store,
        job=job,
        built=_built(
            env.world.other_dataset,
            version_id=PUBLISHED,
            read_at=datetime.now(UTC),
            files={
                "csv": RecordedFile(
                    object_name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
                )
            },
            inputs={"x": env.world.target},
        ),
        serving=None,
    )


@dataclass(frozen=True)
class HeadMoved:
    """A `latest` rebuild of the derived version, refused for a withdrawal it inherits from
    its input and does not have a row of, moved its dataset's head (invariant 13)."""

    before: tuple
    after: tuple


def _head(dataset: str) -> tuple:
    return tuple(
        _sql(
            "SELECT latest_version, stale_at FROM datasets.v2_dataset WHERE dataset_id = %s",
            dataset,
        )[0]
    )


def _republication(env: Env) -> object:
    """Rebuild the derived version as its dataset's `latest`, as route 8 does for a stale
    head, and report a refusal for an inherited withdrawal that moved the head."""
    derived, dataset = env.world.derived, env.world.derived_dataset
    assert derived is not None and dataset is not None
    jobs = LiveJobStore(store=env.store, backlog_max=20, deadline_seconds=3_600)
    try:
        job = _claimed(jobs, dataset)
    except AssertionError:
        return Refusal(RuntimeError("the build job is claimed by another attempt"))
    before = _head(dataset)
    inherited = not _sql("SELECT 1 FROM datasets.withdrawal WHERE version_id = %s", derived)
    outcome = publish_registered(
        env.store,
        job=job,
        built=_built(
            dataset,
            version_id=derived,
            read_at=datetime.now(UTC),
            files={},
            inputs={"x": env.world.target},
        ),
        serving=None,
    )
    after = _head(dataset)
    if isinstance(outcome, Refused) and inherited and after != before:
        return HeadMoved(before, after)
    return outcome


def _recover(env: Env) -> object:
    completed = complete_withdrawals(env.store)
    reconciled = reconcile_withdrawn(env.store, env.buckets, tombstone=False, verified_by="recover")
    return (
        completed,
        reconciled,
        keeping.recover_keeps(env.store, env.copies, older_than=timedelta(0)),
    )


@dataclass(frozen=True)
class Operation:
    """A registry entry: the operation and the fixture states it applies to."""

    name: str
    run: Callable[[Env], object]
    states: frozenset[str]


_ALL = frozenset(
    {
        "unkept",
        "kept_held",
        "kept_expired_marked",
        "derived",
        "mapped_expired",
        "cited_kept_expired",
    }
)

OPERATIONS: dict[str, Operation] = {
    op.name: op
    for op in (
        Operation("takedown", _takedown, _ALL),
        Operation("definition_expiry", _definition_expiry, _ALL),
        Operation("pinned_expiry", _pinned_expiry, _ALL),
        Operation("keep_release", _keep_release, _ALL),
        Operation("migrate", _migrate, frozenset({"mapped_expired"})),
        Operation("backfill", _backfill, frozenset({"cited_kept_expired"})),
        Operation("publication", _publication, _ALL),
        Operation("recover", _recover, _ALL),
    )
}
