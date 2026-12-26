"""The operations the retention harness interleaves, each run by one `Actor` over its own
stepped store and buckets.

Each operation catches the refusals its caller would treat as an answer (a withdrawn or
expired version, a refused takedown) and returns what it did; anything else it raises is
reported by the schedule as the operation failing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dfo_apis.datasets.serving.builds import expiry, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.serving.builds.publication import Refused, refuse_withdrawn
from dfo_apis.datasets.serving.builds.takedown import (
    TakedownRefused,
    reconcile_withdrawn,
    take_down,
)
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.maintenance.cited_frames import backfill_cited_frames
from dfo_apis.maintenance.pin_migration import migrate_pins
from dfo_apis.presentation.shares import operations as share_operations
from dfo_apis.presentation.shares.slot_pass import PassDeps, settle_slot, switch_slot
from dfo_apis.presentation.store.shares import SlotCheck
from dfo_apis.stores.artifacts.named import ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    grant_for,
    publish_registered,
)
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed
from tests.apis.presentation.shares.test_slot_pass_live import _B as SLOT_B
from tests.apis.presentation.shares.test_slot_pass_live import _C as SLOT_C
from tests.apis.presentation.shares.test_slot_pass_live import _DATASET as SLOT_DATASET
from tests.apis.presentation.shares.test_slot_pass_live import World as SlotWorld
from tests.apis.retention.stepping import (
    Actor,
    Step,
    SteppedBucket,
    SteppedCopies,
    SteppedStore,
)
from tests.apis.retention.worlds import PUBLISHED, World
from tests.apis.stores.database import live_database as live
from tests.apis.v2.test_versions_live import _sql

KEEP_HOLDER = Holder(kind="component", id="cmp_harness")

_REFUSALS = (
    keeping.VersionWithdrawn,
    keeping.VersionExpired,
    keeping.VersionUnknown,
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
        working=env.working,
        working_writes=env.working,
        copies=env.copies,
        missing_components=lambda ids: [],
        dry_run=False,
    )


def _backfill(env: Env, *, copies: Any = None) -> object:
    return backfill_cited_frames(
        env.store,
        snapshots=_snapshots(env),
        pinned=env.pinned,
        ai_frames=DirectoryObjects(env.root / "ai"),
        copies=env.copies if copies is None else copies,
        missing_components=lambda ids: [],
        inventory=(),
        working=env.working,
        working_writes=env.working,
        export=env.world.export,
        dry_run=False,
        dispatch=None,
    )


class _FailingOnce:
    """Copies whose first copy fails as a bucket that did not answer, then copy as `inner`."""

    def __init__(self, inner: SteppedCopies) -> None:
        self._inner = inner
        self._failed = False

    def copy(self, object_name: str, *, grant: Any, size: int, sha256: str) -> bool:
        if not self._failed:
            self._failed = True
            raise OSError("the pinned bucket did not answer")
        return self._inner.copy(object_name, grant=grant, size=size, sha256=sha256)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _backfill_keep_fails_once(env: Env) -> object:
    """The backfill, with the first copy of its keep failing, so the keep's `hold` stays."""
    return _backfill(env, copies=_FailingOnce(env.copies))


def _remove_references(env: Env) -> object:
    """Remove every live v1 reference of the world's pair, as an unpin of each does."""
    with env.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_reference SET removed_at = now() "
            "WHERE subject_id = %s AND content_version = %s AND removed_at IS NULL",
            env.world.pair,
        )
    return None


def _plant_differing_pinned(env: Env) -> object:
    """Put other bytes under the name a migration keeps the target's CSV under in the pinned
    bucket, as a stray object an operator has yet to delete."""
    assert env.world.staged_csv is not None, env.world.state
    planted = env.pinned.root / env.world.staged_csv
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_bytes(b"other bytes")
    return None


# `v2_versions._DELETABLE` with its live-hold term removed: the target's pinned objects may be
# deleted but for a live `hold` row. Its one parameter is the mark's age.
_DELETABLE_BUT_FOR_HOLDS = v2_versions._DELETABLE.replace(f"AND NOT {v2_versions._LIVE_HOLD} ", "")
assert v2_versions._LIVE_HOLD not in _DELETABLE_BUT_FOR_HOLDS


@dataclass(frozen=True)
class TargetRetention:
    """What keeps the target's pinned objects from the delete of marked versions, read in
    one transaction: whether the delete rule (`v2_versions._DELETABLE`) holds of it once live
    `hold` rows are left out, its live `hold` rows by holder, and whether it is kept."""

    deletable_but_for_holds: bool
    holds: tuple[str, ...]
    kept: bool

    @property
    def held_alone(self) -> bool:
        """Whether a live `hold` row is all that keeps the target from the delete."""
        return self.deletable_but_for_holds and bool(self.holds)


def _target_retention(env: Env) -> object:
    with env.store.transaction() as tx:
        row = tx.fetch_one(
            f"SELECT {_DELETABLE_BUT_FOR_HOLDS} AS deletable, v.kept_at IS NOT NULL AS kept "
            "FROM datasets.v2_version v WHERE v.id = %s",
            (timedelta(0), env.world.target),
        )
        holds = tx.fetch_all(
            "SELECT holder_kind || ':' || holder_id AS holder FROM datasets.hold "
            "WHERE version_id = %s AND released_at IS NULL ORDER BY 1",
            (env.world.target,),
        )
    assert row is not None, env.world.target
    return TargetRetention(
        deletable_but_for_holds=bool(row["deletable"]),
        holds=tuple(hold["holder"] for hold in holds),
        kept=row["kept"],
    )


def _expire_target(env: Env) -> object:
    """Bring the target's `expires_at` to a minute ago, as time passing does."""
    with env.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
            (env.world.target,),
        )
    return None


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


def _refusal(env: Env) -> object:
    """A `latest` build of the target's dataset that computed the target, refused before it
    uploads when the target has a withdrawal row (`publication.refuse_withdrawn`), the head
    move of a refusal included: the build read under the head's release pointer, after the
    head's build. With no withdrawal row the build publishes, which `publication` covers, so
    it stops after reading the row."""
    target, dataset = env.world.target, env.world.dataset
    with env.store.transaction() as tx:
        withdrawn = v2_versions.get_withdrawal(tx, target) is not None
        head = v2_versions.get_dataset(tx, dataset)
    if not withdrawn or head is None:
        return None
    jobs = LiveJobStore(store=env.store, backlog_max=20, deadline_seconds=3_600)
    try:
        job = _claimed(jobs, dataset)
    except AssertionError:
        return Refusal(RuntimeError("the build job is claimed by another attempt"))
    now = datetime.now(UTC)
    return refuse_withdrawn(
        env.store,
        job=job,
        dataset_id=dataset,
        version_id=target,
        observation=v2_versions.Observation(
            activation=head.observed_activation, read_at=now, release_read_at=now
        ),
        sources=(),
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
    reconciled = reconcile_withdrawn(env.store, env.buckets, tombstone=False, verified_by="recover")
    return (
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
        "pin_kept_expired_marked",
    }
)

OPERATIONS: dict[str, Operation] = {
    op.name: op
    for op in (
        Operation("takedown", _takedown, _ALL),
        Operation("definition_expiry", _definition_expiry, _ALL),
        Operation("pinned_expiry", _pinned_expiry, _ALL),
        Operation("keep_release", _keep_release, _ALL),
        Operation("migrate", _migrate, frozenset({"mapped_expired", "pin_kept_expired_marked"})),
        Operation("backfill", _backfill, frozenset({"cited_kept_expired"})),
        Operation("publication", _publication, _ALL),
        Operation("recover", _recover, _ALL),
        # Steps of the named schedules alone.
        Operation("remove_references", _remove_references, frozenset()),
        Operation("plant_differing_pinned", _plant_differing_pinned, frozenset()),
        Operation("expire_target", _expire_target, frozenset()),
        Operation("target_retention", _target_retention, frozenset()),
        Operation("backfill_keep_fails_once", _backfill_keep_fails_once, frozenset()),
        Operation("refusal", _refusal, frozenset()),
    )
}


# The slot operations: a slot switch and a share replace, run over the slot pass world of
# `test_slot_pass_live` (one dataset with versions O, A and B, a live one-card share whose
# slot the pass keeps), with the dataset store each one keeps and fences through stepped.
# A settle, a takedown of the head or of the version the slot serves, and a publication of
# C run beside them. A switch whose draw on B fails and a replace with a new card are two
# more slot operations.


class _SlotLocks:
    """The slot pass's lock store, noting while the actor holds a slot's lock, so a schedule
    never parks it there before an operation that takes the same lock."""

    def __init__(self, inner: Any, env: SlotEnv) -> None:
        self._inner = inner
        self._env = env

    @contextmanager
    def transaction(self, **kwargs: Any) -> Generator[Any]:
        with self._inner.transaction(**kwargs) as tx:
            self._env.slot_locked += 1
            try:
                yield tx
            finally:
                self._env.slot_locked -= 1

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _SlotPins:
    """The door's slot pins over a keeping store: keeps the frame's version for the slot's
    holder, refusing as `presentation.frames.pins` does."""

    def __init__(self, keeping_deps: KeepingDeps) -> None:
        self._keeping = keeping_deps

    def pin(
        self,
        *,
        frame_ref: FrameRef,
        component_id: str,
        caller: object = None,
        holder: Holder | None = None,
    ) -> bool:
        assert holder is not None
        try:
            kept = keeping.keep(
                self._keeping.store,
                self._keeping.copies,
                version_id=frame_ref.content_version,
                holder=holder,
            )
        except keeping.VersionWithdrawn as exc:
            raise FrameUnavailable(reason="revoked", detail=str(exc)) from exc
        except (keeping.VersionExpired, keeping.VersionUnknown) as exc:
            raise FrameUnavailable(reason="expired", detail=str(exc)) from exc
        return kept.placed


class _RecordedShares:
    """The world's share store, appending a `check` step to the actor's log each time a slot
    pass write stores a check, after it commits, with the version it names. It is no step of
    the actor's count, so park points stay where they were. Invariant 10 orders these against
    the takedown's commit by their place in the one log, on no clock."""

    def __init__(self, inner: Any, actor: Actor) -> None:
        self._inner = inner
        self._actor = actor

    def _note(self, frame: FrameRef) -> None:
        actor = self._actor
        actor.log.append(Step(actor.name, actor.count, "check", frame.content_version, False))

    def set_slot_check(self, *, check: SlotCheck, **kwargs: Any) -> bool:
        written = self._inner.set_slot_check(check=check, **kwargs)
        if written:
            self._note(check.frame)
        return written

    def switch_slot_check(self, *, check: SlotCheck, **kwargs: Any) -> bool:
        written = self._inner.switch_slot_check(check=check, **kwargs)
        if written:
            self._note(check.frame)
        return written

    def replace_share(self, *, held: Mapping[int, SlotCheck] | None = None, **kwargs: Any) -> Any:
        replaced = self._inner.replace_share(held=held, **kwargs)
        for check in (held or {}).values():
            self._note(check.frame)
        return replaced

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass
class SlotEnv:
    """What one actor runs a slot operation over: the slot world, the slot's share id, and
    pass deps whose keeping store is stepped by `actor`."""

    world: SlotWorld
    share_id: str
    actor: Actor
    deps: PassDeps = field(init=False)
    slot_locked: int = 0

    def __post_init__(self) -> None:
        base = self.world.deps
        stepped = SteppedStore(base.slots.keeping.store, self.actor)
        keeping_deps = replace(base.slots.keeping, store=stepped)
        slots = replace(
            base.slots,
            keeping=keeping_deps,
            locks=_SlotLocks(base.slots.locks, self),
            share_store=_RecordedShares(base.slots.share_store, self.actor),
        )
        self.deps = replace(base, slots=slots)

    @property
    def shares_deps(self) -> Any:
        """The fields of `SharesDeps` the door's kept write and settle read."""
        return SimpleNamespace(
            slot_pass=self.deps.slots,
            slot_pins=_SlotPins(self.deps.slots.keeping),
            share_store=self.deps.slots.share_store,
            dispatch_pass=None,
        )


def _slot_switch(env: SlotEnv) -> object:
    return switch_slot(env.share_id, 1, SLOT_B, env.deps)


def _replace(env: SlotEnv, *, new_card: bool) -> object:
    """Replace the share, as the shares door's `replace_share` does while the slot pass keeps
    the slot: keep under the slot's lock, write, then settle. The share keeps the card it
    shows, or with `new_card` shows a new card on O in its place."""
    shares, deps = env.deps.slots.share_store, env.shares_deps
    current = shares.read_share(share_id=env.share_id)
    card = env.world.card("Malaria grants, replaced") if new_card else current.slots[0].card
    assert card is not None

    def write(held: Mapping[int, FrameRef]) -> object:
        now = datetime.now(UTC)
        return shares.replace_share(
            share_id=env.share_id,
            revision=current.revision,
            cards=[card],
            renderings={},
            held={
                slot: SlotCheck(frame=frame, freshness="stale", checked_at=now, next_check_at=now)
                for slot, frame in held.items()
            },
        )

    try:
        replaced = share_operations._kept_write(
            env.share_id, {1: card}, write, current=current, caller=None, deps=deps
        )
    except FrameUnavailable as refused:
        share_operations._settle_slots(env.share_id, 1, deps=deps)
        return Refusal(refused)
    share_operations._settle_slots(env.share_id, 1, deps=deps)
    return replaced


def _share_replace(env: SlotEnv) -> object:
    return _replace(env, new_card=False)


def _share_replace_new_card(env: SlotEnv) -> object:
    return _replace(env, new_card=True)


class _RefusingFrames:
    """The world's frame store, failing every load of B, so a draw of a card on B fails."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def load(self, *, frame_ref: FrameRef) -> Any:
        if frame_ref.content_version == SLOT_B:
            raise ValueError("the card's intent does not bind B")
        return self._inner.load(frame_ref=frame_ref)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _slot_switch_failing_draw(env: SlotEnv) -> object:
    deps = replace(env.deps, frame_store=_RefusingFrames(env.deps.frame_store))
    return switch_slot(env.share_id, 1, SLOT_B, deps)


def _slot_settle(env: SlotEnv) -> object:
    return settle_slot(env.share_id, 1, env.deps.slots)


def _slot_takedown(env: SlotEnv) -> object:
    """Take down the dataset's head: B in the switched states, O for a slot not yet
    settled."""
    store = env.deps.slots.keeping.store
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s",
            (SLOT_DATASET,),
        )
    assert row is not None
    pinned = DirectoryObjects(env.world.copies.target.root, tier="pinned")
    return take_down(
        store,
        {Tier.working: env.world.working, Tier.pinned: pinned},
        version_id=row["latest_version"],
        reason="licence withdrawn",
        withdrawn_by="harness",
    )


def _slot_takedown_served(env: SlotEnv) -> object:
    """Take down the version the slot serves: its check's, else its card's."""
    shares = env.world.shares
    card = shares.read_share(share_id=env.share_id).slots[0].card
    assert card is not None and card.frame is not None
    check = shares.slot_check(share_id=env.share_id, slot=1, card=card)
    served = check.frame if check is not None else card.frame
    pinned = DirectoryObjects(env.world.copies.target.root, tier="pinned")
    try:
        return take_down(
            env.deps.slots.keeping.store,
            {Tier.working: env.world.working, Tier.pinned: pinned},
            version_id=served.content_version,
            reason="licence withdrawn",
            withdrawn_by="harness",
        )
    except TakedownRefused as refused:
        return Refusal(refused)


def _slot_publication(env: SlotEnv) -> object:
    return env.world.publish(SLOT_C, minutes=3)


@dataclass(frozen=True)
class SlotOperation:
    """A slot registry entry: the operation, and whether it takes the slot's lock."""

    name: str
    run: Callable[[SlotEnv], object]
    locks_slot: bool


SLOT_OPERATIONS: dict[str, SlotOperation] = {
    op.name: op
    for op in (
        SlotOperation("switch", _slot_switch, locks_slot=True),
        SlotOperation("switch_failing_draw", _slot_switch_failing_draw, locks_slot=True),
        SlotOperation("replace", _share_replace, locks_slot=True),
        SlotOperation("replace_new_card", _share_replace_new_card, locks_slot=True),
        SlotOperation("settle", _slot_settle, locks_slot=True),
        SlotOperation("takedown", _slot_takedown, locks_slot=False),
        SlotOperation("takedown_served", _slot_takedown_served, locks_slot=False),
        SlotOperation("publication", _slot_publication, locks_slot=False),
    )
}
