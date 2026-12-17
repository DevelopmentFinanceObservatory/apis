"""Running one schedule: operation A on a thread, parked or crashed at one step, operation B
run to completion meanwhile, then `recover`, then the invariant checks.

Because A is parked only between its transactions, B never waits on A's locks, so each
schedule is deterministic. A crashed A is followed by B, `recover`, and a rerun of A.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tests.apis.retention.invariants import Checker
from tests.apis.retention.operations import OPERATIONS, HeadMoved, env_for
from tests.apis.retention.stepping import (
    PARK_TIMEOUT_SECONDS,
    Actor,
    Crash,
    Step,
    run_on_thread,
)
from tests.apis.retention.worlds import World, schedule_copy


@dataclass
class Outcome:
    """What one schedule did: its id, every step in order, what each actor returned or
    raised, the invariants it broke, and how many pairs the gate passed that invariant 12
    read."""

    schedule: str
    steps: list[Step] = field(default_factory=list)
    results: dict[str, object] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    # The passed pairs invariant 12 read through the routes.
    gate_reads: int = 0

    def codes(self) -> list[str]:
        return sorted({violation.split(":", 1)[0] for violation in self.violations})

    def trace(self) -> str:
        lines = [f"schedule {self.schedule}"]
        lines += [
            f"  {s.actor}#{s.index} {s.kind} {s.detail}{'' if s.parkable else ' (in tx)'}"
            for s in self.steps
        ]
        lines += [f"  {name} -> {result!r}"[:300] for name, result in self.results.items()]
        lines += [f"  VIOLATION {violation}" for violation in self.violations]
        return "\n".join(lines)


def _run(world: World, root: Path, name: str, actor: Actor, outcome: Outcome) -> object:
    with env_for(world, root, actor) as env:
        thread, result = run_on_thread(name, lambda: OPERATIONS[name].run(env))
        thread.join(PARK_TIMEOUT_SECONDS)
        if thread.is_alive():
            outcome.violations.append(f"blocked: {actor.name} did not finish")
            return None
    outcome.results[actor.name] = result[0] if result else None
    return outcome.results[actor.name]


def step_count(world: World, tmp_path: Path, a: str) -> list[Step]:
    """The steps operation `a` takes when it runs alone over the world."""
    with schedule_copy(world, tmp_path) as root:
        log: list[Step] = []
        _run(world, root, a, Actor(a, log), Outcome("count"))
    return log


def run_schedule(
    world: World,
    tmp_path: Path,
    a: str,
    b: str | None,
    *,
    park_at: int | None = None,
    crash_at: int | None = None,
    schedule: str = "",
) -> Outcome:
    """Run `a`, parked at step `park_at` or crashed at `crash_at`, with `b` run to completion
    at that point, then `recover`, and check every invariant."""
    outcome = Outcome(schedule)
    with schedule_copy(world, tmp_path) as root:
        checker = Checker(world, root)
        log = outcome.steps
        actor_a = Actor(a, log, park_at=park_at, crash_at=crash_at, on_step=checker.on_step)
        with env_for(world, root, actor_a) as env_a:
            thread, result_a = run_on_thread(a, lambda: OPERATIONS[a].run(env_a))
            if park_at is not None:
                while not actor_a.parked.wait(0.01):
                    if not thread.is_alive():
                        break
            elif crash_at is not None:
                thread.join(PARK_TIMEOUT_SECONDS)
            actors = [actor_a]
            if b is not None:
                actors.append(Actor(b, log, on_step=checker.on_step))
                _run(world, root, b, actors[-1], outcome)
            actor_a.resume.set()
            thread.join(PARK_TIMEOUT_SECONDS)
            if thread.is_alive():
                outcome.violations.append(f"blocked: {a} did not finish")
        outcome.results[a] = result_a[0] if result_a else None
        if isinstance(outcome.results[a], Crash):
            recover = Actor("recover#crash", log, on_step=checker.on_step)
            _run(world, root, "recover", recover, outcome)
            rerun = Actor(f"{a}#rerun", log, on_step=checker.on_step)
            _run(world, root, a, rerun, outcome)
            actors += [recover, rerun]
        final = Actor("recover#final", log, on_step=checker.on_step)
        _run(world, root, "recover", final, outcome)
        for name, result in outcome.results.items():
            if isinstance(result, HeadMoved):
                outcome.violations.append(
                    f"inv13: {name} refused for an inherited withdrawal moved the head "
                    f"{result.before} -> {result.after}"
                )
            if isinstance(result, BaseException) and not isinstance(result, Crash):
                outcome.violations.append(f"raised: {name} raised {result!r}"[:300])
        migrated = "migrate" in (a, b) or "backfill" in (a, b)
        checker.final(migrated=migrated)
        for actor in actors:
            for record in actor.transactions:
                if (wrong := record.out_of_order()) is not None:
                    outcome.violations.append(f"lock-order: {actor.name} took {wrong}")
        outcome.violations += checker.violations
        outcome.gate_reads = checker.gate_reads
        checker.close()
    return outcome
