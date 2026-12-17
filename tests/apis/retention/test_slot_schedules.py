"""The slot schedules: a slot switch (`slot_pass.switch_slot`) and a share replace (the shares
door's kept write and settle) over a stepped dataset store, against the dataset store and
Presentation's database, beside a settle, a takedown of B and a publication of C.

The named schedules park a switch before its final fence while a takedown or a publication
runs (finding 7 of the fourth external review), and replace a share whose slot serves a
withdrawn frame (finding 6). The generated family runs, for each slot state and ordered pair
(A, B) with A an operation that takes the slot's lock, A parked before each transaction it
opens with B run to completion there, and both orders one after the other. A is never parked
under the slot's lock before a B that takes it. Every schedule reads invariant 10
(`invariants.slot_violations`) and the lock order of A's transactions.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.presentation.shares.slot_pass import Switch
from tests.apis.presentation.shares.test_slot_pass_live import _A, _B, _O, World
from tests.apis.retention.invariants import slot_violations
from tests.apis.retention.operations import SLOT_OPERATIONS, Refusal, SlotEnv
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
    """One live slot switched from O to A, with B published as the head and its pass not run.
    Returns the slot's holder and B's pass job."""
    [holder] = world.live_slots(1)
    pass_a = world.publish(_A, minutes=1).pass_job
    assert pass_a is not None and world.run(pass_a).completed
    pass_b = world.publish(_B, minutes=2).pass_job
    assert pass_b is not None
    return holder, pass_b


def _on_a_head_b(world: World) -> str:
    return _slot_on_a(world)[0]


def _on_b(world: World) -> str:
    """One live slot switched from O to A and then to B, the head."""
    holder, pass_b = _slot_on_a(world)
    assert world.run(pass_b).completed
    assert world.checks()[holder] == (_B, "current")
    return holder


def _unsettled(world: World) -> str:
    """One live share created on O, the head, with its slot's `hold` row on O and no check,
    as the shares door's create leaves it before it settles the slot."""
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
    """What one slot schedule did: each step, what each operation returned, the step A parked
    at, and the invariants it broke."""

    schedule: str
    steps: list[Step] = field(default_factory=list)
    results: dict[str, object] = field(default_factory=dict)
    parked: int | None = None
    violations: list[str] = field(default_factory=list)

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
    """Run slot operation `a` on a thread, parked at the first step `park_when` admits, with
    `b` run to completion there, or after `a` when it never parks; then read invariant 10."""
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
    return outcome


def before_the_fence(env: SlotEnv, steps: list[Step]) -> bool:
    """The open of the switch's fence transaction: the keep has registered its names (the
    commit that takes the version write lock) and committed once more (`mark_kept`), and the
    next transaction is the fence."""
    registered = [s.index for s in steps if s.kind == "commit" and "write" in s.detail]
    if not registered or steps[-1].kind != "open":
        return False
    return sum(1 for s in steps if s.kind == "commit" and s.index > registered[0]) == 1


def before_the_replace_fence(env: SlotEnv, steps: list[Step]) -> bool:
    """The open of the replace's fence transaction: its keep has committed under the version
    row lock (`keeping.keep`), and no transaction has taken the retention lock yet."""
    commits = [s.detail for s in steps if s.kind == "commit"]
    return (
        steps[-1].kind == "open"
        and any("version" in locks for locks in commits)
        and not any("retention" in locks for locks in commits)
    )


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


@pytest.mark.parametrize(
    "paused",
    [
        pytest.param(False, id="f6-replace-after-takedown-of-the-served-frame-then-settle"),
        pytest.param(True, id="f6-replace-paused-before-its-fence-then-takedown"),
    ],
)
def test_a_replace_whose_served_frame_is_withdrawn_moves_the_slot_to_its_cards_frame(
    world: World, paused: bool
):
    """Finding 6: the slot serves B, B is withdrawn (before the replace, or between its keep of
    B and its write), and the replace keeps the card's frame O. The write puts the check on O,
    the history shows O, and the settle leaves the slot's one hold on O."""
    holder = _on_b(world)
    before = None
    if not paused:
        before = run_slot_schedule(world, holder, "takedown", None, schedule="takedown")

    outcome = run_slot_schedule(
        world,
        holder,
        "replace",
        "takedown" if paused else None,
        park_when=before_the_replace_fence if paused else None,
        schedule="replace",
        before=before,
    )

    assert (outcome.parked is not None) == paused, outcome.trace()
    assert not isinstance(outcome.results["replace"], Refusal), outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.checks()[holder] == (_O, "stale"), outcome.trace()
    assert world.holds()[holder] == [_O], outcome.trace()


def before_the_settle_fence(env: SlotEnv, steps: list[Step]) -> bool:
    """The open of the settle's fenced transaction: its keep and the transaction that reads
    the slot's other holds (`_end_other_holds`) have committed. In the unsettled state the
    keep finds the slot's hold and commits twice, and the holds read once."""
    commits = [s for s in steps if s.kind == "commit"]
    return steps[-1].kind == "open" and len(commits) == 3


def test_settle_paused_before_its_check_write_then_takedown(world: World):
    """The settle of a new slot keeps O, the head, and a takedown of O commits before the
    settle writes the slot's first check: the slot is left with no check, on O, held."""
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
    assert "retention" in commits[3].detail, outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.checks()[holder] is None, outcome.trace()
    assert world.holds()[holder] == [_O], outcome.trace()


def after_the_replace_write(env: SlotEnv, steps: list[Step]) -> bool:
    """The open of the first transaction after the replace's fenced write committed: the
    settle that follows it has not yet kept anything."""
    commits = [s for s in steps if s.kind == "commit"]
    return steps[-1].kind == "open" and any("retention" in s.detail for s in commits)


def test_replace_with_a_new_card_whose_frame_is_taken_down_before_its_settle(world: World):
    """Finding M1: the slot holds A; a replace puts a new card on O there and commits, and O
    is taken down before the replace's settle. The settle's keep of O is refused, and it still
    ends the slot's hold on A: the slot holds O alone, the frame its card names."""
    holder = _on_a_head_b(world)

    outcome = run_slot_schedule(
        world,
        holder,
        "replace_new_card",
        "takedown_served",
        park_when=after_the_replace_write,
        schedule="replace_new_card/takedown_served",
    )

    assert outcome.parked is not None, outcome.trace()
    assert not outcome.violations, outcome.trace()
    assert world.holds()[holder] == [_O], outcome.trace()


def test_a_switch_whose_draw_fails_writes_no_check_on_a_withdrawn_frame(world: World):
    """Finding M2: the slot serves A, A is taken down, and a switch to B whose draw fails
    writes no stale check on A: the slot keeps the check it had, from before the takedown."""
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


# Past every transaction a slot operation opens in these states, which `a-first` checks. A
# point where A opens none skips.
_MAX_POINT = 16
_POINTS = ["b-first", "a-first", *range(1, _MAX_POINT + 1)]


# The operations that meet a takedown only: each pairs with the two takedowns alone.
_TAKEDOWN_ONLY = {"switch_failing_draw", "replace_new_card", "takedown_served"}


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
