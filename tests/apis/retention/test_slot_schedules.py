"""The named slot schedules: a slot switch (`slot_pass.switch_slot`) over a stepped store,
parked before its final fence while a takedown or a publication runs, against the dataset
store and Presentation's database. Finding 7 of the fourth external review fails at this tip
and is a strict expected failure. Invariant 10 is read here: the slot's check names the
version its one live hold is on, and that version was not withdrawn before the switch
committed."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.presentation.shares.slot_pass import Switch, switch_slot
from dfo_apis.stores.artifacts.store import Tier
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.shares.test_slot_pass_live import _A, _B, _C, World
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
