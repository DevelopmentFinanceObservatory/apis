"""The live slot pass (`slot_pass`) against a migrated dataset store clone and Presentation's
database, with directory buckets, a fake frame store and a draw that fails on request; and the
reads of a live slot under `DFO_V2_LIVE_SLOT_PASS`."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from urllib.parse import urlsplit

import pytest

import dfo_apis.presentation.shares.door as door_module
import dfo_apis.presentation.shares.slot_pass as slot_pass
from dfo_apis.app import DatasetsLink
from dfo_apis.datasets.doors.computed.analysis import RunningAnalyses
from dfo_apis.datasets.doors.deps import Deps, DepsCell
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.facts import FACTS_FORMAT
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.serving.builds.publication import Published
from dfo_apis.datasets.serving.builds.share_holds import answer_holder, slot_holder
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch_job
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore, insert_pass_job
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.maintenance import slot_holds, upkeep
from dfo_apis.maintenance.slot_holds import Reconciled, run_reconcile_slot_holds
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.shares.door import SHARES_DEPS_SLOT
from dfo_apis.presentation.shares.slot_pass import (
    PassDeps,
    PassRun,
    SlotDeps,
    Switch,
    run_pass_job,
    settle_slot,
    switch_slot,
)
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard, SlotCheck
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.connection import connect
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    _ROLLBACK_SAFE,
    MIGRATIONS_DIR,
    RollbackApproval,
    migration_content_hash,
    migration_manifest,
    verify_compatible,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JsonFormatter
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    NoV1Artifacts,
    grant_for,
    publish_registered,
)
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed
from tests.apis.presentation.shares.test_share_data_door import (
    MOVED,
    STORED,
    Door,
    _frame,
    serve_door,
    stated,
)
from tests.apis.presentation.store.conftest import SqlstateExplodingFakePresentationStore
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)

_PRESENTATION_DSN = os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN")

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not _PRESENTATION_DSN,
        reason="set DFO_DATASET_STORE_LIVE_DSN and DFO_PRESENTATION_STORE_LIVE_DSN to run",
    ),
]

_DATASET = STORED.spec_id
_O = STORED.content_version
_A = "cv_" + "a" * 32
_B = "cv_" + "b" * 32
_C = "cv_" + "c" * 32
_T0 = datetime.now(UTC) - timedelta(hours=1)

# The read a rollback past 1008 requires to return no rows.
_PASS_PRECONDITION = (
    "SELECT id FROM datasets.operation WHERE kind = 'pass' AND state IN ('pending', 'running')"
)


class _Killed(BaseException):
    """The process running a pass or a switch died here."""


def _connect_presentation():
    assert _PRESENTATION_DSN
    parts = urlsplit(_PRESENTATION_DSN)
    return connect(
        connector=None,
        instance_connection_name=None,
        host=parts.hostname,
        port=parts.port or 5432,
        database=parts.path.lstrip("/"),
        user=parts.username,
        password=parts.password,
    )


@pytest.fixture
def setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")


@dataclass
class World:
    """One dataset, `_DATASET`, with versions published through `publish_version`, and live
    shares over it in Presentation's database."""

    store: LiveDatasetStore
    jobs: LiveJobStore
    working: DirectoryObjects
    copies: DirectoryCopies
    shares: LiveShareStore
    presentation: LiveDatasetStore
    revisions: FakeRevisionStore
    frames: FakeFrameStore
    deps: PassDeps
    holders: list[str] = field(default_factory=list)

    def publish(self, version_id: str, *, minutes: float) -> Published:
        data = version_id.encode()
        name = f"{version_id}/job.1/data.csv"
        if not (self.working.root / name).exists():
            with self.working.create(
                name, grant=grant_for(self.working, name), content_type="text/csv"
            ) as sink:
                sink.write(data)
        read_at = _T0 + timedelta(minutes=minutes)
        outcome = publish_registered(
            self.store,
            job=_claimed(self.jobs, _DATASET),
            built=_built(
                _DATASET,
                version_id=version_id,
                read_at=read_at,
                files={
                    "csv": RecordedFile(
                        object_name=name,
                        bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                },
            ),
            serving=None,
        )
        assert isinstance(outcome, Published)
        return outcome

    def card(self, title: str) -> ShareCard:
        reply = write_component(
            intent={
                "type": "line_chart",
                "frame_ref": {"spec_id": _DATASET, "content_version": _O},
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": "country/ETH",
                },
                "title": title,
            },
            frame_store=self.frames,
            revision_store=self.revisions,
            release_registry=self.deps.release_registry,
        )
        return ShareCard(component_id=reply.component_id, revision=1, frame=STORED)

    def live_slots(self, count: int) -> list[str]:
        """`count` live one-card shares on `_O`, each settled, and their holders."""
        for index in range(count):
            card = self.card(f"Malaria grants {index}")
            share = self.shares.create_share(
                kind="card",
                mode="live",
                title=None,
                write_token_sha256=None,
                cards=[card],
                renderings={(card.component_id, 1): _frame(STORED).rendering},
            )
            assert settle_slot(share.id, 1, self.deps.slots) is None
            self.holders.append(slot_holder(share.id, 1).id)
        return list(self.holders)

    def holds(self) -> dict[str, list[str]]:
        """The versions each of this world's holders has a live `hold` row on, in `hold` id
        order. Presentation's database outlives the test, so other tests' shares may hold
        versions in this clone too."""
        with self.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT holder_id, version_id FROM datasets.hold WHERE holder_kind = 'share' "
                "AND released_at IS NULL ORDER BY id"
            )
        found: dict[str, list[str]] = {holder: [] for holder in self.holders}
        for row in rows:
            if (holder := cast(str, row["holder_id"])) in found:
                found[holder].append(cast(str, row["version_id"]))
        return found

    def component(self, holder: str) -> str:
        """The component of the card the slot `holder` shows."""
        share_id, _, slot = holder.rpartition(":")
        card = self.shares.read_share(share_id=share_id).slots[int(slot) - 1].card
        assert card is not None
        return card.component_id

    def check(self, holder: str) -> SlotCheck | None:
        share_id, _, slot = holder.rpartition(":")
        card = self.shares.read_share(share_id=share_id).slots[int(slot) - 1].card
        assert card is not None
        return self.shares.slot_check(share_id=share_id, slot=int(slot), card=card)

    def checks(self) -> dict[str, tuple[str, str] | None]:
        return {
            holder: (check.frame.content_version, check.freshness)
            if (check := self.check(holder))
            else None
            for holder in self.holders
        }

    def cursor(self, job: Job) -> int | None:
        with self.store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT pass_cursor FROM datasets.operation WHERE id = %s", (job.id,)
            )
        assert row is not None
        return cast("int | None", row["pass_cursor"])

    def run(self, job: Job) -> PassRun:
        """Claim `job`, after recovering it when an attempt died running it, and run it."""
        current = self.jobs.get(job.id)
        assert current is not None
        if current.state == "running":
            with self.store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.operation SET claimed_at = claimed_at - interval '1 hour' "
                    "WHERE id = %s",
                    (job.id,),
                )
            current = claim_and_dispatch_job(
                current, job_store=self.jobs, task_client=FakeTaskClient()
            )
        claimed = self.jobs.claim(job.id, submission_count=current.submission_count)
        assert claimed is not None
        return run_pass_job(job=claimed, job_store=self.jobs, deps=self.deps)

    def run_killed_after_one_batch(self, job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
        """Run `job` until the attempt has finished its first batch, then kill it."""
        reads = 0
        real = slot_pass.pass_batch

        def killing(*args, **kwargs):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise _Killed
            return real(*args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(slot_pass, "pass_batch", killing)
            with pytest.raises(_Killed):
                self.run(job)


@pytest.fixture
def world(tmp_path: Path, setting, release_registry: FakeReleaseRegistry) -> Iterator[World]:
    datasets = ConnectionPool(connect=connect_live, size=4)
    presentation = ConnectionPool(connect=_connect_presentation, size=2)
    try:
        store = LiveDatasetStore(connections=datasets)
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.spec_registry "
                "(spec_id, identity_version, identity_bytes, identity_digest) "
                "VALUES (%s, 'spec2', %s, '')",
                (_DATASET, b"{}"),
            )
        working = DirectoryObjects(tmp_path / "working")
        copies = DirectoryCopies(working, tmp_path / "pinned")
        frames = FakeFrameStore()
        for index, version in enumerate((_O, _A, _B, _C)):
            ref = FrameRef(spec_id=_DATASET, content_version=version)
            frames.put(resolved_frame=_frame(ref, moved_by=float(index)))
        presentation_store = LiveDatasetStore(connections=presentation)
        shares = LiveShareStore(store=presentation_store)
        revisions = FakeRevisionStore()
        world = World(
            store=store,
            jobs=LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600),
            working=working,
            copies=copies,
            shares=shares,
            presentation=presentation_store,
            revisions=revisions,
            frames=frames,
            deps=PassDeps(
                slots=SlotDeps(
                    keeping=KeepingDeps(store=store, copies=copies, objects={}),
                    locks=LiveDatasetStore(connections=datasets),
                    share_store=shares,
                ),
                revision_store=revisions,
                frame_store=frames,
                release_registry=release_registry,
                batch=1,
            ),
        )
        world.publish(_O, minutes=0)
        yield world
    finally:
        presentation.close_all()
        datasets.close_all()


def _all_on(world: World, version: str) -> None:
    """Every slot's check is `current` on `version`, the one version it has a live `hold`
    row on."""
    assert world.holds() == {holder: [version] for holder in world.holders}
    assert world.checks() == dict.fromkeys(world.holders, (version, "current"))


def test_a_settled_slot_keeps_its_cards_version_and_checks_it_current(world):
    world.live_slots(2)

    _all_on(world, _O)


@pytest.mark.parametrize("b_first", [True, False], ids=["pass-b-first", "pass-a-first"])
def test_b_then_a_again_ends_every_slot_on_a_with_one_hold(world, monkeypatch, b_first):
    world.live_slots(3)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None
    world.run_killed_after_one_batch(pass_a, monkeypatch)
    pass_b = world.publish(_B, minutes=2).pass_job
    assert pass_b is not None
    world.run_killed_after_one_batch(pass_b, monkeypatch)
    # Each killed attempt left its cursor past the first `hold` row it visited.
    assert world.cursor(pass_a) and world.cursor(pass_b)
    assert [versions[-1] for versions in world.holds().values()] == [_A, _B, _O]

    again = world.publish(_A, minutes=3).pass_job

    assert again is not None and again.id == pass_a.id
    assert world.cursor(pass_a) == 0
    for job in (pass_b, pass_a) if b_first else (pass_a, pass_b):
        assert world.run(job).completed
    _all_on(world, _A)


def test_a_late_b_writes_no_pass_and_a_pass_to_it_by_hand_moves_no_slot(world):
    world.live_slots(2)
    pass_a = world.publish(_A, minutes=2).pass_job
    assert pass_a is not None
    world.run(pass_a)

    late = world.publish(_B, minutes=1)

    assert late.pass_job is None
    with world.store.transaction() as tx:
        rows = tx.fetch_all("SELECT id FROM datasets.operation WHERE kind = 'pass'")
        by_hand = insert_pass_job(tx, dataset=_DATASET, version_id=_B)
    assert [row["id"] for row in rows] == [pass_a.id]
    for holder in world.holders:
        share_id, _, slot = holder.rpartition(":")
        assert switch_slot(share_id, int(slot), _B, world.deps) is Switch.MOVED
    assert world.run(by_hand).completed
    _all_on(world, _A)


@pytest.mark.parametrize("pause", ["after-head-read", "after-keep"])
def test_a_b_switch_paused_while_the_head_returns_to_a_leaves_the_slot_on_a(
    world, monkeypatch, pause
):
    """A switch to B paused while the head returns to A ends with the slot on A and one hold:
    paused after its head read, A's pass finds no slot off A and completes first; paused after
    its keep, A's pass waits on the slot's lock."""
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    pass_b = world.publish(_B, minutes=2).pass_job
    assert pass_b is not None
    paused, go = threading.Event(), threading.Event()
    runs: list[PassRun] = []
    switching = threading.Thread(target=lambda: runs.append(world.run(pass_b)))

    def pause_here() -> None:
        if threading.current_thread() is switching:
            paused.set()
            assert go.wait(timeout=10)

    if pause == "after-head-read":
        real_read = slot_pass._read_slot
        reads = 0

        def read_slot(*args, **kwargs):
            nonlocal reads
            if threading.current_thread() is switching:
                # The switch's second read follows its head read under the slot's lock.
                reads += 1
                if reads == 2:
                    pause_here()
            return real_read(*args, **kwargs)

        monkeypatch.setattr(slot_pass, "_read_slot", read_slot)
    else:
        real_keep = slot_pass.keeping.keep

        def keep(*args, **kwargs):
            kept = real_keep(*args, **kwargs)
            pause_here()
            return kept

        monkeypatch.setattr(slot_pass.keeping, "keep", keep)

    switching.start()
    assert paused.wait(timeout=10)
    pass_a_again = world.publish(_A, minutes=3).pass_job
    assert pass_a_again is not None
    if pause == "after-head-read":
        assert world.run(pass_a_again).completed
        go.set()
    else:
        passing = threading.Thread(target=lambda: runs.append(world.run(pass_a_again)))
        passing.start()
        _waits_on_a_row_lock(passing)
        go.set()
        passing.join(timeout=10)
    switching.join(timeout=10)

    assert not switching.is_alive()
    assert runs[0].completed and runs[0].outcomes[Switch.MOVED] == 1
    assert world.holds() == {holder: [_A]}
    assert world.checks() == {holder: (_A, "current")}


def test_a_publication_after_the_keep_and_before_the_write_leaves_the_slot_on_its_hold(
    world, monkeypatch
):
    """C published after the switch to B kept B and read the head, and before its
    Presentation write: the switch returns `MOVED`, and the slot stays on A, held, with no
    hold on B."""
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    assert world.publish(_B, minutes=2).pass_job is not None
    real = slot_pass.read_stored_revision
    published: list[Published] = []

    def publish_first(**kwargs):
        # The switch reads the card's stored revision for its write once B is kept.
        if not published:
            published.append(world.publish(_C, minutes=3))
        return real(**kwargs)

    monkeypatch.setattr(slot_pass, "read_stored_revision", publish_first)
    share_id, _, slot = holder.rpartition(":")

    assert switch_slot(share_id, int(slot), _B, world.deps) is Switch.MOVED
    assert len(published) == 1
    assert world.holds() == {holder: [_A]}
    assert world.checks() == {holder: (_A, "current")}


def test_a_publication_racing_the_switchs_write_waits_for_it_and_its_pass_moves_the_slot(
    world, monkeypatch
):
    """C published while the switch to B writes the slot's check waits until the write
    commits, so C's pass, inserted after it, moves the slot on to C."""
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    assert world.publish(_B, minutes=2).pass_job is not None
    real = world.shares.switch_slot_check
    published: list[Published] = []
    publishing = threading.Thread(target=lambda: published.append(world.publish(_C, minutes=3)))
    waited: list[bool] = []

    def write_while_publishing(**kwargs):
        if not waited:
            publishing.start()
            _waits_on_a_row_lock(publishing)
            waited.append(publishing.is_alive())
        return real(**kwargs)

    monkeypatch.setattr(world.shares, "switch_slot_check", write_while_publishing)
    share_id, _, slot = holder.rpartition(":")

    assert switch_slot(share_id, int(slot), _B, world.deps) is Switch.SWITCHED
    publishing.join(timeout=10)

    assert waited == [True]
    [outcome] = published
    assert outcome.pass_job is not None
    assert world.run(outcome.pass_job).completed
    _all_on(world, _C)


def _waits_on_a_row_lock(settling: threading.Thread) -> None:
    """Returns once `settling` has ended or a session of the test's database waits on a lock,
    and fails the test when neither happens within ten seconds."""
    connection = connect_live()
    # A transaction reads one snapshot of `pg_stat_activity`, so each read takes its own.
    connection.autocommit = True
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not settling.is_alive():
                return
            cursor = connection.cursor()
            cursor.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            )
            (waiting,) = cursor.fetchone()
            if waiting:
                return
            time.sleep(0.02)
    finally:
        connection.close()
    pytest.fail("the settle neither ended nor waited on a lock")


def test_a_slot_settled_as_the_pass_finishes_reaches_the_target(world, monkeypatch):
    """A slot settled after the pass read its last, empty batch and before the job completed is
    not left behind: its settle waits for the completion and inserts a new pass job."""
    world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None
    card = world.card("Malaria grants, settled late")
    late = world.shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={(card.component_id, 1): _frame(STORED).rendering},
    )
    world.holders.append(slot_holder(late.id, 1).id)
    settled: list[Job | None] = []
    settling = threading.Thread(
        target=lambda: settled.append(settle_slot(late.id, 1, world.deps.slots))
    )
    real = slot_pass.pass_batch

    def pausing(*args, **kwargs):
        batch = real(*args, **kwargs)
        if not batch and settling.ident is None:
            settling.start()
            _waits_on_a_row_lock(settling)
        return batch

    monkeypatch.setattr(slot_pass, "pass_batch", pausing)

    assert world.run(pass_a).completed
    settling.join(timeout=10)

    [new_pass] = settled
    assert new_pass is not None and new_pass.id != pass_a.id
    assert world.jobs.get(pass_a.id).status == "succeeded"
    assert world.run(new_pass).completed
    _all_on(world, _A)


def test_a_card_that_cannot_draw_on_c_stays_stale_on_its_frame_and_the_job_succeeds(
    world, monkeypatch
):
    world.live_slots(3)
    failing = world.holders[1]
    failing_card = world.shares.read_share(share_id=failing.rpartition(":")[0]).slots[0].card
    assert failing_card is not None
    real = slot_pass.render_component

    def render(**kwargs):
        if (
            kwargs["component_id"] == failing_card.component_id
            and kwargs["target_frame"].content_version == _C
        ):
            raise ValueError("the card's intent does not bind C")
        return real(**kwargs)

    monkeypatch.setattr(slot_pass, "render_component", render)
    pass_c = world.publish(_C, minutes=1).pass_job
    assert pass_c is not None

    run = world.run(pass_c)

    assert run.completed and run.outcomes[Switch.FAILED] == 1
    assert world.jobs.get(pass_c.id).status == "succeeded"
    assert world.holds() == {
        holder: [_O] if holder == failing else [_C] for holder in world.holders
    }
    assert world.checks() == {
        holder: (_O, "stale") if holder == failing else (_C, "current") for holder in world.holders
    }


def _refusals_without_1008() -> list[tuple[str, str, int | None]]:
    # The image before 1008 has none of the migrations after it either.
    other = {
        name: digest
        for name, digest in migration_manifest(MIGRATIONS_DIR).items()
        if name < "1008_v2_pass_jobs.sql"
    }
    return [
        (r.code, r.subject, r.count) for r in verify_compatible(connect=connect_live, other=other)
    ]


def test_a_rollback_past_1008_waits_for_every_live_pass_job(world, monkeypatch):
    name = "1008_v2_pass_jobs.sql"
    monkeypatch.setitem(
        _ROLLBACK_SAFE,
        (_BOOKKEEPING_TABLE, name),
        RollbackApproval(
            migration_content_hash(MIGRATIONS_DIR / name), precondition=_PASS_PRECONDITION
        ),
    )
    world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None

    assert _refusals_without_1008() == [("precondition_rows", name, 1)]
    world.run(pass_a)
    assert _refusals_without_1008() == []


# Reads of a live slot, through the shares door over a fake share store, with the slot pass's
# deps over the dataset store clone.


@dataclass
class _Calls:
    """The share store and newest-data calls one read made, in order."""

    names: list[str] = field(default_factory=list)

    def wrap(self, monkeypatch: pytest.MonkeyPatch, target: object, name: str) -> None:
        real = getattr(target, name)

        def recorded(*args, **kwargs):
            self.names.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(target, name, recorded)


_RECORDED = ("claim_slot_check", "record_slot_check", "record_served", "slot_check")


@pytest.fixture
def reads(release_registry: FakeReleaseRegistry, monkeypatch) -> Iterator[Door]:
    """The shares door with the slot pass's deps over the dataset store clone, and a v2
    version of another dataset in it. The pool has room for a write's slot locks, its keep or
    its fence, a read beside the fence and a racing settle."""
    datasets = ConnectionPool(connect=connect_live, size=4)
    try:
        store = LiveDatasetStore(connections=datasets)
        _insert_version(store, dataset_id="spec_" + "e" * 32, version_id="cv_" + "e" * 32)
        for door in serve_door(release_registry, cors_origins=()):
            deps = getattr(door.client.app.state, SHARES_DEPS_SLOT.name)
            deps.slot_pass = SlotDeps(
                keeping=KeepingDeps(store=store, copies=cast("NamedCopies", None), objects={}),
                locks=LiveDatasetStore(connections=datasets),
                share_store=deps.share_store,
            )
            yield door
    finally:
        datasets.close_all()


def test_a_block_ends_the_pass_and_leaves_each_slot_on_its_version(world: World):
    """The head is taken down with a pass to it queued, which blocks the dataset. The pass ends
    with every slot still on the version it showed, and that version still held."""
    holders = world.live_slots(2)
    published = world.publish(_A, minutes=1)
    assert published.pass_job is not None
    _take_down_head(world.store, _A)

    world.run(published.pass_job)

    job = world.jobs.get(published.pass_job.id)
    assert job is not None and job.status == "succeeded"
    assert world.holds() == {holder: [_O] for holder in holders}
    assert {check[0] for check in world.checks().values() if check} == {_O}


def test_a_blocked_dataset_leaves_a_share_s_card_slot_and_rows_as_they_were(reads):
    store = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name).slot_pass.keeping.store
    _insert_version(store, dataset_id=_DATASET, version_id=_O)
    share_id = reads.share(reads.card(), latest=True)["id"]

    def answers() -> list[tuple[int, dict]]:
        shown = (
            reads.client.get(f"/api/presentation/shares/{share_id}"),
            reads.slot_card(share_id),
            reads.data(share_id),
        )
        return [(answer.status_code, answer.json()) for answer in shown]

    before = answers()
    assert [status for status, _ in before] == [200] * 3
    _take_down_head(store, _A)

    assert answers() == before


def _take_down_head(store: LiveDatasetStore, version_id: str) -> None:
    """What a takedown of `version_id` writes in its transaction: the withdrawal, the block and
    the stale mark."""
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=version_id, reason="licence", withdrawn_by="ops")
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            (_DATASET, version_id),
        )
        v2.mark_stale(tx, _DATASET)


def _insert_version(store: LiveDatasetStore, *, dataset_id: str, version_id: str) -> None:
    now = datetime.now(UTC)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '') ON CONFLICT DO NOTHING",
            (dataset_id, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=dataset_id, identity_version="spec2")
        assert v2.insert_version(
            tx,
            v2.Version(
                version_id=version_id,
                dataset_id=dataset_id,
                built_at=now,
                read_at=now,
                release="0" * 64,
                release_read_at=now,
                facts={"facts_format": FACTS_FORMAT},
                files={},
                expires_at=now + timedelta(days=30),
            ),
        )


def _read_calls(door: Door, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], tuple]:
    """A live share's slot data read twice and its card read once, with the calls they made,
    and what the last data read stated."""
    deps = getattr(door.client.app.state, SHARES_DEPS_SLOT.name)
    door.newest.asked.clear()
    calls = _Calls()
    for name in _RECORDED:
        calls.wrap(monkeypatch, deps.share_store, name)
    share = door.share(door.card(), latest=True)
    door.newest.answer = MOVED
    door.data(share["id"])
    door.later(minutes=20)
    assert door.slot_card(share["id"]).status_code == 200
    last = door.data(share["id"])
    assert last.status_code == 200
    calls.names.extend(["newest"] * len(door.newest.asked))
    return calls.names, stated(last)


def test_a_v2_slot_with_the_setting_on_serves_its_stored_check_and_writes_nothing(
    reads, setting, monkeypatch
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    _insert_version(deps.slot_pass.keeping.store, dataset_id=_DATASET, version_id=_O)
    share = reads.share(reads.card(), latest=True)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    calls = _Calls()
    for name in ("claim_slot_check", "record_slot_check", "record_served"):
        calls.wrap(monkeypatch, deps.share_store, name)
    reads.newest.answer = MOVED

    pending = reads.data(share["id"])
    deps.share_store.set_slot_check(
        share_id=share["id"],
        slot=1,
        card=card,
        check=SlotCheck(
            frame=MOVED, freshness="current", checked_at=reads.clock(), next_check_at=reads.clock()
        ),
        read=None,
    )
    reads.later(minutes=20)
    moved = reads.data(share["id"])
    moved_card = reads.slot_card(share["id"])

    assert stated(pending) == ("pending", _O, "live")
    assert "x-dfo-checked-at" not in pending.headers
    assert stated(moved) == ("current", MOVED.content_version, "live")
    assert moved_card.json()["frame"]["content_version"] == MOVED.content_version
    assert calls.names == []
    assert reads.newest.asked == []


@pytest.mark.parametrize(
    ("v2_frame", "on"),
    [(False, True), (True, False)],
    ids=["v1-frame-setting-on", "v2-frame-setting-off"],
)
def test_a_live_slot_the_pass_does_not_keep_reads_as_it_does_with_the_setting_off(
    reads, monkeypatch, v2_frame, on
):
    monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS", raising=False)
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    baseline = _read_calls(reads, monkeypatch)
    monkeypatch.undo()
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    if v2_frame:
        _insert_version(deps.slot_pass.keeping.store, dataset_id=_DATASET, version_id=_O)
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    if on:
        monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")

    assert _read_calls(reads, monkeypatch) == baseline


def _age_holds(world: World) -> None:
    """Date every `hold` row an hour back, past `KEEP_RETRY_AFTER`."""
    with world.store.transaction() as tx:
        tx.execute("UPDATE datasets.hold SET created_at = created_at - interval '1 hour'")


@pytest.mark.parametrize(
    ("kill", "check_on"), [("after-keep", _O), ("after-switch", _A)], ids=lambda value: value
)
def test_a_switch_killed_part_way_keeps_its_checks_version_and_recover_repairs_it(
    world, monkeypatch, kill, check_on
):
    world.live_slots(2)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None
    killed = world.holders[0]
    share_id = killed.rpartition(":")[0]
    if kill == "after-keep":
        real_keep = slot_pass.keeping.keep

        def keep_then_die(*args, **kwargs):
            real_keep(*args, **kwargs)
            raise _Killed

        monkeypatch.setattr(slot_pass.keeping, "keep", keep_then_die)
    else:
        real_switch = world.shares.switch_slot_check

        def switch_then_die(**kwargs):
            assert real_switch(**kwargs)
            raise _Killed

        monkeypatch.setattr(world.shares, "switch_slot_check", switch_then_die)

    with pytest.raises(_Killed):
        switch_slot(share_id, 1, _A, world.deps)
    monkeypatch.undo()

    # The version the check names keeps a live `hold` row from the slot.
    assert world.check(killed).frame.content_version == check_on
    assert world.holds()[killed] == [_O, _A]
    # A live pass job keeps the repair away. With it gone, the repair ends the other row.
    with world.store.transaction() as tx:
        tx.execute("UPDATE datasets.operation SET state = 'failed' WHERE id = %s", (pass_a.id,))
    _age_holds(world)
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: world.presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)

    repaired = upkeep.repair_slots(world.store, world.copies)

    assert repaired == upkeep.SlotRepairs(repaired=1, ended=1, failed=0)
    assert world.holds() == {killed: [check_on], world.holders[1]: [_O]}


def test_reconcile_settles_every_slot_and_builds_a_stale_dataset_only_shares_read(
    world, monkeypatch
):
    settled, taken_down = world.live_slots(2)
    # A share taken down with no settle after it keeps its `hold` row until the task runs.
    world.shares.delete_share(share_id=taken_down.rpartition(":")[0])
    card = world.card("Unsettled")
    unsettled = world.shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={},
    )
    unsettled_holder = slot_holder(unsettled.id, 1).id
    world.holders.append(unsettled_holder)
    with world.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", (_DATASET,)
        )
    tasks = FakeTaskClient()

    pins = _KeepingPins(world)

    def reconcile() -> Reconciled:
        return run_reconcile_slot_holds(
            store=world.store,
            copies=world.copies,
            task_client=tasks,
            presentation=world.presentation,
            pins=lambda: pins,
            job_store=world.jobs,
        )

    done = reconcile()

    assert (done.builds, done.passes, done.failed) == (1, 0, 0)
    world.holders.remove(taken_down)
    _all_on(world, _O)
    world.holders.append(taken_down)
    assert world.holds()[taken_down] == []
    assert settled in world.holders
    with world.store.transaction() as tx:
        builds = tx.fetch_all(
            "SELECT request_identity->>'mode' AS mode, priority, "
            "dispatched_at IS NOT NULL AS dispatched "
            "FROM datasets.operation WHERE kind = 'build' AND state = 'pending'"
        )
    assert [tuple(row.values()) for row in builds] == [("latest", "background", True)]

    monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS")
    off = reconcile()

    assert (off.builds, off.failed) == (0, 0)
    assert world.holds() == {holder: [] for holder in world.holders}
    # Each live slot's frame stays held by its card's component.
    # Presentation's database outlives the test, so other tests' shares are left out.
    live = sorted((world.component(holder), _O) for holder in (settled, unsettled_holder))
    mine = {component for component, _ in live}
    assert sorted(pin for pin in pins.pinned if pin[0] in mine) == live
    assert [hold for hold in _component_holds(world) if hold[0] in mine] == live


def test_reconcile_with_the_setting_off_leaves_a_slots_holds_whose_pin_fails(world, monkeypatch):
    [holder] = world.live_slots(1)
    pins = _KeepingPins(world, fails=True)
    monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS")

    done = run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(),
        presentation=world.presentation,
        pins=lambda: pins,
        job_store=world.jobs,
    )

    assert done.failed == 1
    assert world.holds() == {holder: [_O]}


def test_a_failed_share_read_logs_the_shares_digest_and_not_its_id(
    world, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    """The answer-keep release and the slot pass, each over a share whose read Postgres
    refuses."""
    [holder] = world.live_slots(1)
    slot_share = holder.partition(":")[0]
    answer_share = "MADEUPshareid0000"
    with world.store.transaction() as tx:
        v2.insert_hold(
            tx, version_id=_O, holder_kind="pin", holder_id=answer_holder(answer_share).id
        )
        tx.execute("UPDATE datasets.hold SET created_at = now() - interval '1 day'")
    job = world.publish(_A, minutes=1).pass_job
    assert job is not None
    refused = cast("LiveDatasetStore", SqlstateExplodingFakePresentationStore(sqlstate="57014"))
    slots = replace(world.deps.slots, share_store=LiveShareStore(store=refused))
    world.deps = replace(world.deps, slots=slots)
    caplog.handler.setFormatter(JsonFormatter(project=None))

    assert slot_holds._release_orphaned_answer_keeps(world.store, refused) == (0, 1)
    assert world.run(job).outcomes[Switch.FAILED] == 1

    released, passed = capsys.readouterr().out, caplog.text
    for output, share_id in ((released, answer_share), (passed, slot_share)):
        assert key_digest("share", share_id) in output
        assert "sqlstate=57014" in output
        assert share_id not in output


def test_reconcile_ends_the_answer_keeps_of_a_share_that_is_gone_and_past_the_grace(world):
    """A snapshot answer share's keep (`answer_holder`) outlives no share: a run ends the keeps
    whose share was never stored or was taken down, and leaves a standing share's and one
    placed within `ANSWER_HOLD_GRACE`."""
    card = world.card("Answer")
    standing = world.shares.create_share(
        kind="card",
        mode="snapshot",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={},
    )
    taken_down = world.shares.create_share(
        kind="card",
        mode="snapshot",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={},
    )
    world.shares.delete_share(share_id=taken_down.id)
    never_stored = world.shares.mint_share_id()
    holders = {
        name: answer_holder(share_id).id
        for name, share_id in (
            ("standing", standing.id),
            ("taken-down", taken_down.id),
            ("never-stored", never_stored),
        )
    }
    with world.store.transaction() as tx:
        for holder in holders.values():
            v2.insert_hold(tx, version_id=_O, holder_kind="pin", holder_id=holder)
        tx.execute(
            "UPDATE datasets.hold SET created_at = now() - make_interval(secs => %s) "
            "WHERE holder_kind = 'pin'",
            ((slot_holds.ANSWER_HOLD_GRACE + timedelta(minutes=1)).total_seconds(),),
        )
        # A create still keeping its versions placed this one a moment ago.
        recent = answer_holder(world.shares.mint_share_id()).id
        v2.insert_hold(tx, version_id=_O, holder_kind="pin", holder_id=recent)
    holders["recent"] = recent

    done = run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(),
        presentation=world.presentation,
        pins=None,
        job_store=world.jobs,
    )

    with world.store.transaction() as tx:
        held = {
            row["holder_id"]
            for row in tx.fetch_all(
                "SELECT holder_id FROM datasets.hold WHERE holder_kind = 'pin' "
                "AND released_at IS NULL"
            )
        }
    assert {name for name, holder in holders.items() if holder in held} == {"standing", "recent"}
    assert (done.released, done.failed) == (2, 0)


def test_the_reconcile_command_builds_the_frame_store_only_for_a_slot_with_a_version_to_pin(
    world, monkeypatch
):
    [holder] = world.live_slots(1)
    monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS")
    built: list[_KeepingPins] = []
    emitted: list[tuple[str, dict]] = []

    def build_live_frame_store(*, settings, allowances):
        built.append(_KeepingPins(world))
        return SimpleNamespace(
            unmetered_frame_store=built[-1], graph=SimpleNamespace(close=lambda: None)
        )

    class _Artifacts:
        def named_copies(self, *, source, target):
            return world.copies

    def run_over_artifacts(task, run):
        return run(store=world.store, artifact_store=_Artifacts())

    settings = SimpleNamespace(
        tasks_queue="q",
        tasks_background_queue="b",
        worker_url="u",
        worker_invoker_service_account="a",
    )
    monkeypatch.setattr(slot_holds.TaskClientSettings, "from_env", staticmethod(lambda: settings))
    tasks = FakeTaskClient()
    monkeypatch.setattr(tasks, "close", lambda: None, raising=False)
    monkeypatch.setattr(slot_holds, "build_live_task_client", lambda **_: tasks)
    monkeypatch.setattr(slot_holds, "presentation_shared_pool", lambda: None)
    monkeypatch.setattr(slot_holds, "LiveDatasetStore", lambda connections: world.presentation)
    monkeypatch.setattr(slot_holds, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(slot_holds, "close_dataset_pool", lambda: None)
    monkeypatch.setattr(slot_holds, "LiveArtifactStore", _Artifacts)
    monkeypatch.setattr(slot_holds, "run_over_artifacts", run_over_artifacts)
    monkeypatch.setattr(slot_holds, "build_live_frame_store", build_live_frame_store)
    monkeypatch.setattr(slot_holds.PresentationSettings, "from_env", staticmethod(object))
    monkeypatch.setattr(slot_holds, "emit", lambda event, **fields: emitted.append((event, fields)))
    # Presentation's database outlives the test, so other tests' slots are left out.
    slots = slot_holds._slots
    monkeypatch.setattr(
        slot_holds,
        "_slots",
        lambda store, presentation: [
            slot for slot in slots(store, presentation) if slot_holder(*slot).id == holder
        ],
    )

    first = slot_holds.reconcile_slot_holds_command()
    # The first run pinned the held frame and ended the slot's holds, so the next finds none.
    pinned_by_first = [pin for pins in built for pin in pins.pinned]
    second = slot_holds.reconcile_slot_holds_command()

    assert (first, second) == (0, 0)
    assert pinned_by_first == [(world.component(holder), _O)]
    assert len(built) == 1
    assert world.holds() == {holder: []}


class _KeepingPins:
    """A frame store's pin of a v2 version (`pins.pin_frame` with `DFO_V2_KEEPING` on): a keep
    for the holder it is given."""

    def __init__(self, world: World, *, fails: bool = False) -> None:
        self.world = world
        self.fails = fails
        self.pinned: list[tuple[str, str]] = []

    def pin(self, *, frame_ref, component_id, holder=None) -> bool:
        if self.fails:
            raise RuntimeError("the keep failed")
        assert holder == Holder(kind="component", id=component_id)
        keeping.keep(
            self.world.store,
            self.world.copies,
            version_id=frame_ref.content_version,
            holder=holder,
        )
        self.pinned.append((component_id, frame_ref.content_version))
        return True


def _component_holds(world: World) -> list[tuple[str, str]]:
    with world.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT holder_id, version_id FROM datasets.hold WHERE holder_kind = 'component' "
            "AND released_at IS NULL ORDER BY holder_id"
        )
    return [(row["holder_id"], row["version_id"]) for row in rows]


def _stale_share_only_datasets(world: World, heads: dict[str, int]) -> None:
    """A stale dataset per id in `heads`, whose head a live `share` hold keeps, observed the
    given number of minutes after `_T0`."""
    for index, (dataset_id, minutes) in enumerate(heads.items()):
        version_id = f"cv_{index:032x}"
        _insert_version(world.store, dataset_id=dataset_id, version_id=version_id)
        with world.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_dataset SET latest_version = %s, head_read_at = %s, "
                "head_release_read_at = %s, stale_at = now() WHERE dataset_id = %s",
                (version_id, _T0 + timedelta(minutes=minutes), _T0, dataset_id),
            )
            tx.execute(
                "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
                "VALUES (%s, 'share', %s)",
                (version_id, f"shr_{index}:1"),
            )


@pytest.mark.parametrize("capacity", [3, 1], ids=["room-for-all", "room-for-one"])
def test_reconcile_builds_the_oldest_stale_heads_first_and_dispatches_each_as_it_inserts_it(
    world, monkeypatch, capacity
):
    # Datasets in id order have the newest heads, so an id-order visit starves the oldest.
    heads = {"spec_a": 30, "spec_b": 20, "spec_c": 10}
    _stale_share_only_datasets(world, heads)
    # The slots settle elsewhere; these holds have no share behind them.
    monkeypatch.setattr(slot_holds, "_slots", lambda store, presentation: [])
    with world.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT count(*) AS n FROM datasets.operation "
            "WHERE state IN ('pending', 'running') AND (kind IS NULL OR kind = 'build')"
        )
    assert row is not None
    jobs = LiveJobStore(store=world.store, backlog_max=row["n"] + capacity, deadline_seconds=3_600)
    built_at_dispatch: list[list[str]] = []

    def on_enqueue(operation_id: str, submission_count: int) -> None:
        with world.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT dataset FROM datasets.operation WHERE kind = 'build' AND dataset <> %s "
                "ORDER BY created_at, id",
                (_DATASET,),
            )
        built_at_dispatch.append([row["dataset"] for row in rows])

    done = run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(on_enqueue=on_enqueue),
        presentation=world.presentation,
        pins=None,
        job_store=jobs,
    )

    oldest_first = ["spec_c", "spec_b", "spec_a"][:capacity]
    assert built_at_dispatch == [oldest_first[: index + 1] for index in range(capacity)]
    assert (done.builds, done.failed) == (capacity, 0 if capacity == len(heads) else 1)


def test_a_share_write_settles_its_slots_holds_while_the_setting_is_on(reads, monkeypatch):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    _insert_version(store, dataset_id=_DATASET, version_id=_O)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_O, _DATASET),
        )

    def holds() -> list[tuple[str, str]]:
        with store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT holder_id, version_id FROM datasets.hold WHERE holder_kind = 'share' "
                "AND released_at IS NULL ORDER BY id"
            )
        return [(row["holder_id"], row["version_id"]) for row in rows]

    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    unset = reads.share(reads.card(), latest=True)
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    kept = reads.share(reads.card(), latest=True)
    card = deps.share_store.read_share(share_id=kept["id"]).slots[0].card
    check = deps.share_store.slot_check(share_id=kept["id"], slot=1, card=card)
    after_create = holds()
    deleted = reads.client.delete(
        f"/api/presentation/shares/{kept['id']}",
        headers={"x-dfo-write-token": kept["write_token"]},
    )

    assert unset["id"] != kept["id"]
    assert after_create == [(f"{kept['id']}:1", _O)]
    assert check is not None and (check.frame, check.freshness) == (STORED, "current")
    assert deleted.status_code == 204
    assert holds() == []


@pytest.mark.parametrize("dispatch_fails", [False, True], ids=["dispatched", "dispatch-fails"])
def test_a_share_on_a_card_older_than_the_head_has_its_pass_job_dispatched_by_the_door(
    reads, monkeypatch, dispatch_fails
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    for version_id in (_O, _A):
        _insert_version(store, dataset_id=_DATASET, version_id=version_id)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_A, _DATASET),
        )
    tasks = FakeTaskClient()
    datasets = SimpleNamespace(
        keeping=deps.slot_pass.keeping,
        settings=SimpleNamespace(
            operation_backlog_max=10,
            operation_deadline_seconds=600,
            tasks_background_queue=None,
        ),
        task_client=tasks,
    )
    link = DatasetsLink(cell=DepsCell(cast("Deps", datasets)), running_analyses=RunningAnalyses())

    def refused(job: Job) -> object:
        raise RuntimeError("no task client")

    deps.dispatch_pass = refused if dispatch_fails else link.dispatch_pass
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")

    share = reads.share(reads.card(), latest=True)
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT id, state, submission_count, dispatched_at FROM datasets.operation "
            "WHERE kind = 'pass' AND dataset = %s",
            (_DATASET,),
        )

    (row,) = rows
    assert share["id"]
    assert row["state"] == "pending"
    if dispatch_fails:
        assert tasks.enqueued == []
        assert row["dispatched_at"] is None
    else:
        assert tasks.enqueued == [(row["id"], row["submission_count"])]
        assert tasks.queues == ["default"]
        assert row["dispatched_at"] is not None


def _all_holds(store: LiveDatasetStore) -> list[tuple[str, str, str]]:
    """Every live `hold` row: its holder kind, holder id and version, in id order."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT holder_kind, holder_id, version_id FROM datasets.hold "
            "WHERE released_at IS NULL ORDER BY id"
        )
    return [(row["holder_kind"], row["holder_id"], row["version_id"]) for row in rows]


@pytest.fixture
def slot_pins(reads: Door, monkeypatch) -> LiveFrameStore:
    """`reads` with `STORED` the head v2 version of its dataset, `DFO_V2_KEEPING` on, and the
    door's slot pins a live frame store over the clone that records no v1 version, so a slot
    the pass keeps is kept for its holder there."""
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    _insert_version(store, dataset_id=_DATASET, version_id=_O)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_O, _DATASET),
        )
    no_v1 = NoV1Artifacts()
    deps.slot_pins = LiveFrameStore(
        snapshots=FakeSnapshotReader(),
        artifacts=no_v1,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=no_v1,  # ty: ignore[invalid-argument-type]
        allowances=None,
        keeping=deps.slot_pass.keeping,
    )
    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    return deps.slot_pins


def test_a_live_share_keeps_its_slot_for_the_slot_alone_so_a_component_release_leaves_it_held(
    reads, slot_pins, monkeypatch
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    card = reads.card()

    share = reads.share(card, latest=True)
    created = _all_holds(store)
    slot_pins.release_pin(frame_ref=STORED, component_id=card)
    after_release = _all_holds(store)
    deleted = reads.client.delete(
        f"/api/presentation/shares/{share['id']}",
        headers={"x-dfo-write-token": share["write_token"]},
    )

    assert created == after_release == [("share", f"{share['id']}:1", _O)]
    assert reads.frame_store.pins == ()
    assert deleted.status_code == 204
    assert _all_holds(store) == []


@pytest.mark.parametrize(
    ("slot_pass_on", "latest"), [(False, True), (True, False)], ids=["setting-off", "snapshot"]
)
def test_a_share_the_pass_does_not_keep_pins_each_card_for_its_component(
    reads, slot_pins, monkeypatch, slot_pass_on, latest
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    if slot_pass_on:
        monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    else:
        monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS", raising=False)
    card = reads.card()

    reads.share(card, latest=latest)

    assert reads.frame_store.pins == ((STORED, card),)
    assert _all_holds(deps.slot_pass.keeping.store) == []


def test_a_create_that_does_not_commit_ends_the_holds_it_kept(reads, slot_pins, monkeypatch):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    card = reads.card()

    def fails(**kwargs):
        raise RuntimeError("the share write failed")

    monkeypatch.setattr(deps.share_store, "create_share", fails)
    resp = reads.client.post(
        "/api/presentation/shares",
        json={"cards": [{"component_id": card, "revision": 1}], "latest": True, "kind": "card"},
    )

    assert resp.status_code == 500
    assert _all_holds(deps.slot_pass.keeping.store) == []


def test_a_minted_id_already_taken_is_minted_again_and_the_taken_share_keeps_its_hold(
    reads, slot_pins, monkeypatch
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    card = reads.card()
    taken = reads.share(card, latest=True)["id"]
    minted = iter([taken, "Fresh123"])
    monkeypatch.setattr(deps.share_store, "mint_share_id", lambda: next(minted))

    share = reads.share(card, latest=True)

    assert share["id"] == "Fresh123"
    assert _all_holds(deps.slot_pass.keeping.store) == [
        ("share", f"{taken}:1", _O),
        ("share", "Fresh123:1", _O),
    ]


def test_a_replace_keeps_a_new_slot_for_the_slot_alone(reads, slot_pins, monkeypatch):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    first, second = reads.card(), reads.card()
    share = reads.share(first, latest=True)

    resp = reads.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": c, "revision": 1} for c in (first, second)]},
        headers={"x-dfo-write-token": share["write_token"]},
    )

    assert resp.status_code == 200, resp.json()
    assert reads.frame_store.pins == ()
    assert _all_holds(deps.slot_pass.keeping.store) == [
        ("share", f"{share['id']}:1", _O),
        ("share", f"{share['id']}:2", _O),
    ]


def test_a_replace_keeps_an_unchanged_slot_on_the_frame_it_serves_after_its_card_expired(
    reads, slot_pins, monkeypatch
):
    """A live slot moved from its card's version O to A, and O then expired: a replace that
    keeps the card in that slot and adds a card on a frame the pass does not keep answers 200,
    and the slot keeps A."""
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    first = reads.card()
    second = reads.card(
        {
            "type": "line_chart",
            "frame_ref": {"spec_id": MOVED.spec_id, "content_version": MOVED.content_version},
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "title": "Malaria grants to Ethiopia, moved",
        }
    )
    share = reads.share(first, latest=True)
    _insert_version(store, dataset_id=_DATASET, version_id=_A)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_A, _DATASET),
        )
    holder = slot_holder(share["id"], 1)
    keeping.keep(store, deps.slot_pass.keeping.copies, version_id=_A, holder=holder)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    now = datetime.now(UTC)
    deps.share_store.set_slot_check(
        share_id=share["id"],
        slot=1,
        card=card,
        read=STORED,
        check=SlotCheck(
            frame=FrameRef(spec_id=_DATASET, content_version=_A),
            freshness="current",
            checked_at=now,
            next_check_at=now,
        ),
    )
    keeping.release(store, version_id=_O, holder=holder)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET kept_at = NULL, expires_at = now() - interval '1 s' "
            "WHERE id = %s",
            (_O,),
        )

    resp = reads.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": c, "revision": 1} for c in (first, second)]},
        headers={"x-dfo-write-token": share["write_token"]},
    )

    assert resp.status_code == 200, resp.json()
    assert _all_holds(store) == [("share", f"{share['id']}:1", _A)]


def test_a_settle_racing_a_create_leaves_the_new_share_its_hold(reads, slot_pins, monkeypatch):
    """A settle of a slot whose share the create has kept for and not yet written, as
    `reconcile-slot-holds` runs it, waits for the write and leaves the slot its hold."""
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    card = reads.card()
    real = deps.share_store.create_share
    settling: list[threading.Thread] = []

    def create_after_a_settle(**kwargs):
        share_id = kwargs["share_id"]
        thread = threading.Thread(target=lambda: settle_slot(share_id, 1, deps.slot_pass))
        settling.append(thread)
        thread.start()
        _waits_on_a_row_lock(thread)
        written = real(**kwargs)
        # The kept write runs this inside its fence transaction on the keeping store.
        beside = LiveDatasetStore(connections=deps.slot_pass.keeping.store.connections)
        at_commit.extend(_all_holds(beside))
        return written

    at_commit: list[tuple[str, str, str]] = []
    monkeypatch.setattr(deps.share_store, "create_share", create_after_a_settle)

    share = reads.share(card, latest=True)
    [thread] = settling
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert at_commit == [("share", f"{share['id']}:1", _O)]
    assert _all_holds(deps.slot_pass.keeping.store) == at_commit


def test_a_switch_racing_a_rollback_reconcile_leaves_the_slots_version_held(world, monkeypatch):
    """With the setting off, a reconcile pins the slot's frame for its component and settles
    the slot, while a worker still running the pass switches the slot from A to B: the
    version the slot's check names ends held, by the slot or by the card's component."""
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    assert world.publish(_B, minutes=2).pass_job is not None
    share_id, _, slot = holder.rpartition(":")
    monkeypatch.delenv("DFO_V2_LIVE_SLOT_PASS")
    switching = threading.Thread(target=lambda: switch_slot(share_id, int(slot), _B, world.deps))

    class _PinThenSwitch(_KeepingPins):
        def pin(self, **kwargs) -> bool:
            pinned = super().pin(**kwargs)
            if switching.ident is None:
                switching.start()
                _waits_on_a_row_lock(switching)
            return pinned

    # A reconcile that releases the slot's lock between the pin and the settle settles through
    # `settle_slot`, after the switch has run.
    real_settle = slot_pass.settle_slot

    def settle_after_the_switch(*args, **kwargs):
        switching.join(timeout=10)
        return real_settle(*args, **kwargs)

    monkeypatch.setattr(slot_holds, "settle_slot", settle_after_the_switch, raising=False)
    pins = _PinThenSwitch(world)

    done = run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(),
        presentation=world.presentation,
        pins=lambda: pins,
        job_store=world.jobs,
    )
    switching.join(timeout=10)

    assert done.failed == 0 and not switching.is_alive()
    check = world.check(holder)
    assert check is not None
    held = set(world.holds()[holder]) | {
        version
        for component, version in _component_holds(world)
        if component == world.component(holder)
    }
    assert check.frame.content_version in held


def test_a_hold_committed_below_the_batch_after_its_read_is_still_switched(world, monkeypatch):
    """A slot's `hold` row whose id is below the batch's last but that commits after the pass
    read the batch, so the settle's rewind leaves the cursor where it was, is switched before
    the pass completes."""
    world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None
    card = world.card("Malaria grants, committed late")
    late = world.shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={(card.component_id, 1): _frame(STORED).rendering},
    )
    late_holder = slot_holder(late.id, 1).id
    pending = connect_live()
    cursor = pending.cursor()
    cursor.execute(
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
        "VALUES (%s, 'share', %s) RETURNING id",
        (_O, late_holder),
    )
    ((late_hold,),) = cursor.fetchall()
    above = world.card("Malaria grants, settled after")
    after = world.shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[above],
        renderings={(above.component_id, 1): _frame(STORED).rendering},
    )
    joined = settle_slot(after.id, 1, world.deps.slots)
    assert joined is not None and joined.id == pass_a.id
    world.holders.extend([slot_holder(after.id, 1).id, late_holder])
    real = slot_pass.switch_slot
    switched: list[str] = []

    def commit_at_the_first_switch(share_id, slot, target, deps):
        # The first switch runs once the pass has read its first batch.
        if not switched:
            pending.commit()
            with world.store.transaction() as tx:
                insert_pass_job(tx, dataset=_DATASET, version_id=_A, rewind_to=late_hold - 1)
        switched.append(share_id)
        return real(share_id, slot, target, deps)

    monkeypatch.setattr(slot_pass, "switch_slot", commit_at_the_first_switch)
    try:
        assert run_pass_job(
            job=world.jobs.claim(pass_a.id, submission_count=pass_a.submission_count),
            job_store=world.jobs,
            deps=PassDeps(**{**world.deps.__dict__, "batch": 10}),
        ).completed
    finally:
        pending.close()

    _all_on(world, _A)


def _slot_moved_to_a(reads: Door) -> tuple[dict, str, str]:
    """A live share on a card over O whose slot the pass moved to A, the dataset's head: the
    slot's check names A and its one hold is on A. Returns the share and its two cards'
    component ids, the second on a frame the pass does not keep."""
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    first = reads.card()
    second = reads.card(
        {
            "type": "line_chart",
            "frame_ref": {"spec_id": MOVED.spec_id, "content_version": MOVED.content_version},
            "select": {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            "title": "Malaria grants to Ethiopia, moved",
        }
    )
    share = reads.share(first, latest=True)
    _insert_version(store, dataset_id=_DATASET, version_id=_A)
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_A, _DATASET),
        )
    holder = slot_holder(share["id"], 1)
    keeping.keep(store, deps.slot_pass.keeping.copies, version_id=_A, holder=holder)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    now = datetime.now(UTC)
    deps.share_store.set_slot_check(
        share_id=share["id"],
        slot=1,
        card=card,
        read=STORED,
        check=SlotCheck(
            frame=FrameRef(spec_id=_DATASET, content_version=_A),
            freshness="current",
            checked_at=now,
            next_check_at=now,
        ),
    )
    keeping.release(store, version_id=_O, holder=holder)
    return share, first, second


def test_a_replace_keeps_the_cards_frame_when_the_frame_the_slot_serves_has_expired(
    reads, slot_pins, monkeypatch
):
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    share, first, second = _slot_moved_to_a(reads)
    keeping.release(store, version_id=_A, holder=slot_holder(share["id"], 1))
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET kept_at = NULL, expires_at = now() - interval '1 s' "
            "WHERE id = %s",
            (_A,),
        )

    resp = reads.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": c, "revision": 1} for c in (first, second)]},
        headers={"x-dfo-write-token": share["write_token"]},
    )

    assert resp.status_code == 200, resp.json()
    held = [hold for hold in _all_holds(store) if hold[1] == f"{share['id']}:1"]
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    check = deps.share_store.slot_check(share_id=share["id"], slot=1, card=card)
    assert held == [("share", f"{share['id']}:1", _O)]
    assert check is not None and (check.frame, check.freshness) == (STORED, "stale")


def test_a_replace_keeps_the_frame_a_switch_moved_the_slot_to_before_it_took_the_lock(
    reads, slot_pins, monkeypatch
):
    """The slot pass moves the slot from O to A after the replace read the share and before
    it takes the slot's lock: the replace keeps A, the frame the slot then serves."""
    deps = getattr(reads.client.app.state, SHARES_DEPS_SLOT.name)
    store = deps.slot_pass.keeping.store
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
    first, second = (
        reads.card(),
        reads.card(
            {
                "type": "line_chart",
                "frame_ref": {"spec_id": MOVED.spec_id, "content_version": MOVED.content_version},
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": "country/ETH",
                },
                "title": "Malaria grants to Ethiopia, moved",
            }
        ),
    )
    share = reads.share(first, latest=True)
    holder = slot_holder(share["id"], 1)
    _insert_version(store, dataset_id=_DATASET, version_id=_A)
    card = deps.share_store.read_share(share_id=share["id"]).slots[0].card
    pinned: list[str] = []
    real_pin = slot_pins.pin

    def recording_pin(**kwargs):
        if kwargs.get("holder") == holder:
            pinned.append(kwargs["frame_ref"].content_version)
        return real_pin(**kwargs)

    monkeypatch.setattr(slot_pins, "pin", recording_pin)
    real_lock = door_module.lock_slot

    def switch_then_lock(tx, holder_id):
        if not pinned and holder_id == holder.id:
            keeping.keep(store, deps.slot_pass.keeping.copies, version_id=_A, holder=holder)
            now = datetime.now(UTC)
            deps.share_store.set_slot_check(
                share_id=share["id"],
                slot=1,
                card=card,
                read=STORED,
                check=SlotCheck(
                    frame=FrameRef(spec_id=_DATASET, content_version=_A),
                    freshness="current",
                    checked_at=now,
                    next_check_at=now,
                ),
            )
            keeping.release(store, version_id=_O, holder=holder)
        return real_lock(tx, holder_id)

    monkeypatch.setattr(door_module, "lock_slot", switch_then_lock)

    resp = reads.client.put(
        f"/api/presentation/shares/{share['id']}",
        json={"cards": [{"component_id": c, "revision": 1} for c in (first, second)]},
        headers={"x-dfo-write-token": share["write_token"]},
    )

    assert resp.status_code == 200, resp.json()
    assert pinned == [_A]
