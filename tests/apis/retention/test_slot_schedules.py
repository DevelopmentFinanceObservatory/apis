"""The named slot schedules: a slot switch (`slot_pass.switch_slot`) over a stepped store,
parked before its final fence while a takedown or a publication runs, against the dataset
store and Presentation's database. Finding 7 of the fourth external review fails at this tip
and is a strict expected failure. Invariant 10 is read here: the slot's check names the
version its one live hold is on, and that version was not withdrawn before the switch
committed. Invariant 12 is read after each schedule over the world's live references
(`invariants.gate_sound`). The cited-frames schedules backfill a switched slot: with the slot
pass on, a switch, the share's delete, the card's release and both expiry passes then end
every `hold` row; with it off, `reconcile-slot-holds` ends the slot's holds and the gate still
passes every pair."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import timedelta

import pytest

from dfo_apis.datasets.serving.builds import expiry, keeping, share_holds
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import holder_slot
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.maintenance.cited_frames import CitedFrameBackfill, backfill_cited_frames
from dfo_apis.maintenance.cited_gate import CitingReference
from dfo_apis.maintenance.references import reference_citers
from dfo_apis.maintenance.slot_holds import run_reconcile_slot_holds
from dfo_apis.presentation.shares.slot_pass import Switch, settle_slot, switch_slot
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.shares.test_slot_pass_live import (
    _A,
    _B,
    _C,
    _DATASET,
    _O,
    World,
    _KeepingPins,
)
from tests.apis.retention.invariants import gate_sound
from tests.apis.retention.stepping import Actor, Step, SteppedStore, run_on_thread
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set DFO_DATASET_STORE_LIVE_DSN and DFO_PRESENTATION_STORE_LIVE_DSN to run",
    ),
]


def before_the_fence(steps: list[Step]) -> bool:
    """The open of the switch's fence transaction: the keep has registered its names (the
    commit that takes the version write lock) and committed once more (`mark_kept`), and the
    next transaction is the fence."""
    registered = [s.index for s in steps if s.kind == "commit" and "write" in s.detail]
    if not registered or steps[-1].kind != "open":
        return False
    return sum(1 for s in steps if s.kind == "commit" and s.index > registered[0]) == 1


def _takedown(world: World) -> None:
    pinned = DirectoryObjects(world.copies.target.root, tier="pinned")
    take_down(
        world.store,
        {Tier.working: world.working, Tier.pinned: pinned},
        version_id=_B,
        reason="licence withdrawn",
        withdrawn_by="harness",
    )


def _publish_c(world: World) -> None:
    world.publish(_C, minutes=3)


@pytest.mark.parametrize(
    ("b", "expected"),
    [
        pytest.param(
            _takedown,
            Switch.MOVED,
            id="f7-switch-paused-before-the-fence-then-takedown",
            marks=pytest.mark.xfail(
                strict=True,
                reason="finding 7: the fence reads the head and not the withdrawal, so the "
                "slot moves to withdrawn B and A's hold ends (inv10)",
            ),
        ),
        pytest.param(
            _publish_c,
            Switch.MOVED,
            id="r3f7-switch-paused-before-the-fence-then-publication",
        ),
    ],
)
def test_slot_schedule(world: World, b, expected: Switch):
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    assert world.publish(_B, minutes=2).pass_job is not None
    log: list[Step] = []
    actor = Actor("switch", log, park_when=before_the_fence)
    keeping = replace(world.deps.slots.keeping, store=SteppedStore(world.store, actor))
    deps = replace(world.deps, slots=replace(world.deps.slots, keeping=keeping))
    share_id, _, slot = holder.rpartition(":")

    thread, result = run_on_thread("switch", lambda: switch_slot(share_id, int(slot), _B, deps))
    assert actor.parked.wait(30) or not thread.is_alive(), "the switch never reached its fence"
    b(world)
    actor.resume.set()
    thread.join(30)

    trace = "\n".join(f"{s.actor}#{s.index} {s.kind} {s.detail}" for s in log)
    assert result == [expected], trace
    with world.store.transaction() as tx:
        withdrawn = {
            row["version_id"] for row in tx.fetch_all("SELECT version_id FROM datasets.withdrawal")
        }
    check, held = world.checks()[holder], world.holds()[holder]
    assert check is not None, trace
    on = check[0]
    # Invariant 10: the check and the one live hold name one version, not withdrawn first.
    assert (held, on in withdrawn) == ([on], False), trace
    assert on == _A, trace
    violations, _ = _gate_sound(world)
    assert violations == [], trace


def _citers(world: World) -> list[CitingReference]:
    """The live references of this world's shares and their cards, read from Presentation's
    database as the commands read them. Other tests' shares in that database are left out."""
    components = {world.component(holder) for holder in world.holders}
    served = {(_DATASET, _O)} | {
        (check.frame.spec_id, check.frame.content_version)
        for holder in world.holders
        if (check := world.check(holder)) is not None
    }
    citers = [
        c
        for c in reference_citers(world.presentation, world.store)
        if (c.holder is None and c.pair in served)
        or (c.holder is not None and c.holder.id in {*world.holders, *components})
    ]
    assert citers, "the world's slots cite no frame"
    return citers


def _gate_sound(world: World) -> tuple[list[str], int]:
    return gate_sound(
        root=world.copies.target.root.parent,
        working=world.working,
        pinned=DirectoryObjects(world.copies.target.root, tier="pinned"),
        references=_citers(world),
    )


def _backfill(world: World) -> CitedFrameBackfill:
    """Backfill the cited frames of this world's live slots, settling a slot's holder as the
    command does (`slot_pass.settle_slot`)."""
    pinned = DirectoryObjects(world.copies.target.root, tier="pinned")

    def settle(holder: Holder):
        named = holder_slot(holder.id)
        assert named is not None
        return settle_slot(*named, world.deps.slots)

    backfill = backfill_cited_frames(
        world.store,
        snapshots=LiveSnapshotReader(store=world.store, facts_stamp=NO_FACTS),
        pinned=pinned,
        pinned_writes=pinned,
        ai_frames=DirectoryObjects(world.copies.target.root.parent / "ai"),
        copies=world.copies,
        working=world.working,
        working_writes=world.working,
        missing_components=lambda ids: [],
        inventory=_citers(world),
        settle=settle,
    )
    assert backfill.failed == 0, backfill
    return backfill


def _live_holds(world: World) -> list[tuple[str, str, str]]:
    with world.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT h.holder_kind, h.holder_id, h.version_id FROM datasets.hold h "
            "JOIN datasets.v2_version v ON v.id = h.version_id "
            "WHERE v.dataset_id = %s AND h.released_at IS NULL ORDER BY h.id",
            (_DATASET,),
        )
    return [(r["holder_kind"], r["holder_id"], r["version_id"]) for r in rows]


def test_f5_backfill_then_switch_then_share_delete_then_both_expiry_passes_ends_every_hold(
    world: World,
):
    """A slot switched from its card's frame to A cites A under its holder, which already
    keeps it, and its card's frame, which a read draws `stale`, under the card's component. The
    backfill keeps the card's frame for the component, and the gate passes both. Every `hold`
    row it placed has an owner that ends it: after a switch to B, the share's delete, the
    card's release of its frame and both expiry passes, no version of the dataset has a live
    `hold` row, and each kept one is marked for delete."""
    [holder] = world.live_slots(1)
    component = Holder(kind="component", id=world.component(holder))
    job = world.publish(_A, minutes=1).pass_job
    assert job is not None and world.run(job).completed
    assert world.holds()[holder] == [_A]

    backfill = _backfill(world)

    assert backfill.holds_placed > 0
    assert ("component", component.id, _O) in _live_holds(world)
    violations, reads = _gate_sound(world)
    assert (violations, reads) == ([], 2)
    job = world.publish(_B, minutes=2).pass_job
    assert job is not None and world.run(job).completed
    assert world.holds()[holder] == [_B]
    share_id, _, slot = holder.rpartition(":")
    world.shares.delete_share(share_id=share_id)
    assert settle_slot(share_id, int(slot), world.deps.slots) is None
    # The card's delete releases its pin of its frame (`pins.release_pin`).
    keeping.release(world.store, version_id=_O, holder=component)
    with world.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' "
            "WHERE dataset_id = %s AND expires_at IS NOT NULL",
            (_DATASET,),
        )

    expiry.mark_expired(world.store)
    expiry.delete_marked(
        world.store,
        DirectoryObjects(world.copies.target.root, tier="pinned"),
        marked_before=timedelta(0),
    )

    with world.store.transaction() as tx:
        kept = tx.fetch_all(
            "SELECT id FROM datasets.v2_version WHERE dataset_id = %s "
            "AND kept_at IS NOT NULL AND delete_marked_at IS NULL",
            (_DATASET,),
        )
    assert _live_holds(world) == []
    assert kept == []


@pytest.mark.parametrize("unkept", ["setting-off", "v1-card-frame"])
def test_a_slot_the_slot_pass_does_not_keep_stays_passed_after_reconcile_slot_holds(
    world: World, monkeypatch: pytest.MonkeyPatch, unkept: str
):
    """A settle ends every hold of a slot's holder when the slot pass does not keep the slot:
    with the setting off, or a card frame the slot pass reads as no v2 version. The slot's
    served frame is then cited under no holder of its own and kept for `cited-frames`. After
    `reconcile-slot-holds` ends the slot's holds, the gate still passes every pair."""
    [holder] = world.live_slots(1)
    job = world.publish(_A, minutes=1).pass_job
    assert job is not None and world.run(job).completed
    if unkept == "setting-off":
        monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "0")
    else:
        monkeypatch.setattr(share_holds, "is_v2_version", lambda store, **frame: False)

    backfill = _backfill(world)

    assert backfill.holds_placed > 0
    assert ("pin", "cited-frames", _A) in _live_holds(world)
    run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(),
        presentation=world.presentation,
        pins=lambda: _KeepingPins(world),
        job_store=world.jobs,
    )
    assert world.holds()[holder] == []
    violations, reads = _gate_sound(world)
    assert (violations, reads) == ([], 2)
