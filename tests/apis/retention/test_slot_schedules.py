"""The named slot schedules: a slot switch (`slot_pass.switch_slot`) over a stepped store,
parked before its final fence while a takedown or a publication runs, against the dataset
store and Presentation's database. Finding 7 of the fourth external review fails at this tip
and is a strict expected failure. Invariant 10 is read here: the slot's check names the
version its one live hold is on, and that version was not withdrawn before the switch
committed. The cited-frames schedule backfills while a switched slot serves its second
frame, then switches it again and deletes the share, and every `hold` row ends."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds import expiry
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.maintenance.cited_frames import backfill_cited_frames
from dfo_apis.maintenance.references import reference_citers
from dfo_apis.presentation.shares.slot_pass import Switch, settle_slot, switch_slot
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.shares.test_slot_pass_live import _A, _B, _C, _DATASET, World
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


def _backfill(world: World, tmp_path: Path) -> None:
    """Backfill the cited frames of this world's live slots, read from Presentation's
    database as the command reads them. Other tests' shares in that database are left out."""
    pinned = DirectoryObjects(world.copies.target.root, tier="pinned")
    citers = [c for c in reference_citers(world.presentation) if c.holder.id in world.holders]
    assert citers, "the world's slot cites no frame"
    backfill = backfill_cited_frames(
        world.store,
        snapshots=LiveSnapshotReader(store=world.store, facts_stamp=NO_FACTS),
        pinned=pinned,
        pinned_writes=pinned,
        ai_frames=DirectoryObjects(tmp_path / "ai"),
        copies=world.copies,
        working=world.working,
        working_writes=world.working,
        missing_components=lambda ids: [],
        inventory=citers,
    )
    assert backfill.failed == 0, backfill


def test_f5_backfill_then_switch_then_share_delete_then_both_expiry_passes_ends_every_hold(
    world: World, tmp_path: Path
):
    """A slot switched from its card's frame to A cites A, which its holder keeps. The backfill
    places no `hold` row that its owners do not release: after a switch to B, the share's
    delete and both expiry passes, no version of the dataset has a live `hold` row, and each
    kept one is marked for delete."""
    [holder] = world.live_slots(1)
    for version, minutes in ((_A, 1), (_B, 2)):
        job = world.publish(version, minutes=minutes).pass_job
        assert job is not None
        if version == _A:
            assert world.run(job).completed
            assert world.holds()[holder] == [_A]
            _backfill(world, tmp_path)
        else:
            assert world.run(job).completed
    assert world.holds()[holder] == [_B]
    share_id, _, slot = holder.rpartition(":")
    world.shares.delete_share(share_id=share_id)
    assert settle_slot(share_id, int(slot), world.deps.slots) is None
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
        held = tx.fetch_all(
            "SELECT h.holder_kind, h.holder_id, h.version_id FROM datasets.hold h "
            "JOIN datasets.v2_version v ON v.id = h.version_id "
            "WHERE v.dataset_id = %s AND h.released_at IS NULL",
            (_DATASET,),
        )
        kept = tx.fetch_all(
            "SELECT id FROM datasets.v2_version WHERE dataset_id = %s "
            "AND kept_at IS NOT NULL AND delete_marked_at IS NULL",
            (_DATASET,),
        )
    assert held == []
    assert kept == []
