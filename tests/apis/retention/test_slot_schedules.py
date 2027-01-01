"""Slot switches (`slot_pass.switch_slot`) beside a settle, a takedown of B and a publication of C,
and cited-frames backfills of switched slots. A is never parked under the slot's lock before a B
that takes it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial

import pytest

from dfo_apis.datasets.serving.builds import expiry, keeping, share_holds
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.maintenance.cited_frames import (
    CitedFrameBackfill,
    backfill_cited_frames,
    settle_share_holder,
)
from dfo_apis.maintenance.cited_gate import CitingReference
from dfo_apis.maintenance.references import reference_citers
from dfo_apis.maintenance.slot_holds import run_reconcile_slot_holds
from dfo_apis.presentation.shares.slot_pass import Switch, settle_slot
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.shares.test_slot_pass_live import (
    _A,
    _B,
    _DATASET,
    _O,
    World,
)
from tests.apis.retention.invariants import gate_sound, slot_violations
from tests.apis.retention.operations import SLOT_OPERATIONS, SlotEnv
from tests.apis.retention.stepping import PARK_TIMEOUT_SECONDS, Actor, Step, run_on_thread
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


def _slot_on_a(world: World) -> tuple[str, Job]:
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    pass_b = world.publish(_B, minutes=2).pass_job
    assert pass_b is not None
    return holder, pass_b


def _on_a_head_b(world: World) -> str:
    return _slot_on_a(world)[0]


def _on_b(world: World) -> str:
    holder, pass_b = _slot_on_a(world)
    assert world.run(pass_b).completed
    assert world.checks()[holder] == (_B, "current")
    return holder


def _unsettled(world: World) -> str:
    card = world.card("Malaria grants, unsettled")
    share = world.shares.create_share(
        kind="card",
        mode="live",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={},
    )
    holder = slot_holder(share.id, 1)
    keeping.keep(world.store, world.copies, version_id=_O, holder=holder)
    world.holders.append(holder.id)
    return holder.id


STATES: dict[str, Callable[[World], str]] = {
    "on_a_head_b": _on_a_head_b,
    "on_b": _on_b,
    "unsettled": _unsettled,
}


@dataclass
class SlotOutcome:
    schedule: str
    steps: list[Step] = field(default_factory=list)
    results: dict[str, object] = field(default_factory=dict)
    parked: int | None = None
    violations: list[str] = field(default_factory=list)
    gate_reads: int = 0

    def trace(self) -> str:
        lines = [f"schedule {self.schedule}"]
        lines += [f"  {s.actor}#{s.index} {s.kind} {s.detail}" for s in self.steps]
        lines += [f"  {name} -> {result!r}"[:300] for name, result in self.results.items()]
        lines += [f"  VIOLATION {violation}" for violation in self.violations]
        return "\n".join(lines)


def _run(env: SlotEnv, name: str, outcome: SlotOutcome) -> None:
    thread, result = run_on_thread(name, lambda: SLOT_OPERATIONS[name].run(env))
    thread.join(PARK_TIMEOUT_SECONDS)
    if thread.is_alive():
        outcome.violations.append(f"blocked: {name} did not finish")
    outcome.results[env.actor.name] = result[0] if result else None


def run_slot_schedule(
    world: World,
    holder: str,
    a: str,
    b: str | None,
    *,
    park_when: Callable[[SlotEnv, list[Step]], bool] | None = None,
    schedule: str = "",
    before: SlotOutcome | None = None,
) -> SlotOutcome:
    outcome = SlotOutcome(schedule, steps=list(before.steps) if before is not None else [])
    log = outcome.steps
    share_id = holder.rpartition(":")[0]
    envs: list[SlotEnv] = []

    def due(steps: list[Step]) -> bool:
        return park_when is not None and park_when(envs[0], steps)

    actor_a = Actor(a, log, park_when=due)
    envs.append(SlotEnv(world=world, share_id=share_id, actor=actor_a))
    thread, result_a = run_on_thread(a, lambda: SLOT_OPERATIONS[a].run(envs[0]))
    while not actor_a.parked.wait(0.01):
        if not thread.is_alive():
            break
    if actor_a.parked.is_set():
        outcome.parked = actor_a.count
    if b is not None:
        _run(SlotEnv(world=world, share_id=share_id, actor=Actor(b, log)), b, outcome)
    actor_a.resume.set()
    thread.join(PARK_TIMEOUT_SECONDS)
    if thread.is_alive():
        outcome.violations.append(f"blocked: {a} did not finish")
    outcome.results[a] = result_a[0] if result_a else None
    for name, result in outcome.results.items():
        if isinstance(result, BaseException):
            outcome.violations.append(f"raised: {name} raised {result!r}"[:300])
    for record in actor_a.transactions:
        if (wrong := record.out_of_order()) is not None:
            outcome.violations.append(f"lock-order: {a} took {wrong}")
    outcome.violations += slot_violations(world, holder, log)
    gate_violations, outcome.gate_reads = _gate_sound(world)
    outcome.violations += gate_violations
    return outcome


def before_the_fence(env: SlotEnv, steps: list[Step]) -> bool:
    """The keep has taken the version write lock and marked the version kept; the next transaction
    is the fence.
    """
    registered = [s.index for s in steps if s.kind == "commit" and "write" in s.detail]
    if not registered or steps[-1].kind != "open":
        return False
    return sum(1 for s in steps if s.kind == "commit" and s.index > registered[0]) == 1


@pytest.mark.parametrize(
    ("b", "expected"),
    [
        pytest.param(
            "takedown", Switch.FAILED, id="f7-switch-paused-before-the-fence-then-takedown"
        ),
        pytest.param(
            "publication", Switch.MOVED, id="r3f7-switch-paused-before-the-fence-then-publication"
        ),
    ],
)
def test_slot_schedule(world: World, b: str, expected: Switch):
    holder = _on_a_head_b(world)

    outcome = run_slot_schedule(
        world, holder, "switch", b, park_when=before_the_fence, schedule=f"switch/{b}"
    )

    assert outcome.parked is not None, outcome.trace()
    assert outcome.results["switch"] == expected, outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.checks()[holder] == (_A, "current"), outcome.trace()
    assert outcome.gate_reads > 0, outcome.trace()


def before_the_settle_fence(env: SlotEnv, steps: list[Step]) -> bool:
    commits = [s for s in steps if s.kind == "commit"]
    return steps[-1].kind == "open" and len(commits) == 4


def test_settle_paused_before_its_check_write_then_takedown(world: World):
    holder = _unsettled(world)

    outcome = run_slot_schedule(
        world,
        holder,
        "settle",
        "takedown",
        park_when=before_the_settle_fence,
        schedule="settle/takedown",
    )

    assert outcome.parked is not None, outcome.trace()
    commits = [s for s in outcome.steps if s.actor == "settle" and s.kind == "commit"]
    assert "retention" in commits[4].detail, outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.checks()[holder] is None, outcome.trace()
    assert world.holds()[holder] == [_O], outcome.trace()


def test_a_switch_whose_draw_fails_writes_no_check_on_a_withdrawn_frame(world: World):
    holder = _on_a_head_b(world)
    before = world.check(holder)

    takedown = run_slot_schedule(world, holder, "takedown_served", None, schedule="takedown")
    outcome = run_slot_schedule(
        world, holder, "switch_failing_draw", None, schedule="switch_failing_draw", before=takedown
    )

    assert not takedown.violations, takedown.trace()
    assert outcome.results["switch_failing_draw"] == Switch.FAILED, outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.check(holder) == before, outcome.trace()


# Past every transaction a slot operation opens in these states, which `a-first` checks.
_MAX_POINT = 16
_POINTS = ["b-first", "a-first", *range(1, _MAX_POINT + 1)]


_TAKEDOWN_ONLY = {"switch_failing_draw", "takedown_served"}


def _pairs(state: str) -> list[tuple[str, str]]:
    pairs = []
    for a, op in SLOT_OPERATIONS.items():
        if not op.locks_slot or (state == "unsettled" and a != "settle"):
            continue
        for b in SLOT_OPERATIONS:
            if a in _TAKEDOWN_ONLY and not b.startswith("takedown"):
                continue
            if b in _TAKEDOWN_ONLY and b != "takedown_served":
                continue
            pairs.append((a, b))
    return pairs


def _family() -> list:
    return [
        pytest.param(state, a, b, point, id=f"{state}/{a}/{b}@{point}")
        for state in STATES
        for a, b in _pairs(state)
        for point in _POINTS
    ]


@pytest.mark.parametrize(("state", "a", "b", "point"), _family())
def test_slot_family(world: World, state: str, a: str, b: str, point: str | int):
    holder = STATES[state](world)
    schedule = f"{state}/{a}/{b}@{point}"
    if point == "b-first":
        first = run_slot_schedule(world, holder, b, None, schedule=schedule)
        outcome = run_slot_schedule(world, holder, a, None, schedule=schedule, before=first)
        outcome.violations += first.violations
    elif point == "a-first":
        outcome = run_slot_schedule(world, holder, a, b, schedule=schedule)
        opens = [s.index for s in outcome.steps if s.actor == a and s.kind == "open"]
        last = max(opens, default=0)
        assert last <= _MAX_POINT, f"{a} opens a transaction at {last}; raise _MAX_POINT"
    else:
        locks_slot = SLOT_OPERATIONS[b].locks_slot

        def at_point(env: SlotEnv, steps: list[Step]) -> bool:
            return (
                len(steps) == point
                and steps[-1].kind == "open"
                and not (locks_slot and env.slot_locked)
            )

        outcome = run_slot_schedule(world, holder, a, b, park_when=at_point, schedule=schedule)
        if outcome.parked is None:
            pytest.skip(f"{a} opens no transaction at step {point} it can park at before {b}")

    assert not outcome.violations, outcome.trace()


def _citers(world: World) -> list[CitingReference]:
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
    pinned = DirectoryObjects(world.copies.target.root, tier="pinned")
    backfill = backfill_cited_frames(
        world.store,
        snapshots=LiveSnapshotReader(store=world.store, facts_stamp=NO_FACTS),
        pinned=pinned,
        ai_frames=DirectoryObjects(world.copies.target.root.parent / "ai"),
        copies=world.copies,
        working=world.working,
        working_writes=world.working,
        missing_components=lambda ids: [],
        inventory=_citers(world),
        settle=partial(settle_share_holder, slots=world.deps.slots),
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


def test_a_backfilled_slot_ends_every_hold_after_a_switch_a_share_delete_and_both_expiry_passes(
    world: World,
):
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
    assert settle_slot(share_id, int(slot), world.deps.slots).job is None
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


def test_a_slot_the_slot_pass_does_not_keep_stays_passed_after_reconcile_slot_holds(
    world: World, monkeypatch: pytest.MonkeyPatch
):
    """A settle ends every hold of a slot the pass does not keep, so its served frame is cited under
    no holder and kept for `cited-frames`.
    """
    [holder] = world.live_slots(1)
    job = world.publish(_A, minutes=1).pass_job
    assert job is not None and world.run(job).completed
    monkeypatch.setattr(share_holds, "is_v2_version", lambda store, **frame: False)

    backfill = _backfill(world)

    assert backfill.holds_placed > 0
    assert ("pin", "cited-frames", _A) in _live_holds(world)
    run_reconcile_slot_holds(
        store=world.store,
        copies=world.copies,
        task_client=FakeTaskClient(),
        presentation=world.presentation,
        job_store=world.jobs,
    )
    assert world.holds()[holder] == []
    violations, reads = _gate_sound(world)
    assert (violations, reads) == ([], 2)


def test_the_backfill_settles_a_slot_that_lacks_its_hold_and_the_hold_arrives(world: World):
    [holder] = world.live_slots(1)
    job = world.publish(_A, minutes=1).pass_job
    assert job is not None and world.run(job).completed
    keeping.release(world.store, version_id=_A, holder=Holder(kind="share", id=holder))
    assert world.holds()[holder] == []

    backfill = _backfill(world)

    assert world.holds()[holder] == [_A]
    assert backfill.holds_placed > 0
    violations, reads = _gate_sound(world)
    assert (violations, reads) == ([], 2)
