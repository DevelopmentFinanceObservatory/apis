"""The generated schedule families: for each fixture state and ordered pair of operations
(A, B) the state admits, A parked at each of its parkable steps with B run to completion there
(one preemption), and A crashed at each of its steps followed by B, `recover` and a rerun of A
(crash at step). Each test runs one family for one pair over every step of A, and fails naming
each step whose schedule broke an invariant.

A pair whose schedules break an invariant at this tip is a strict expected failure in
`EXPECTED`, naming the invariants and the rule of the retention design that removes them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.apis.retention.operations import OPERATIONS
from tests.apis.retention.schedules import run_schedule, step_count
from tests.apis.retention.worlds import STATES, build_world
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

FAMILIES = ("preempt", "crash")

# Why each expected failure fails at this tip.
_A = "rule A not built: takedown withdraws one version per transaction, so between its commits a derived version has a withdrawn input and no withdrawal row (inv1-transient)"
_F2 = "finding 2: definition expiry deletes the lineage-withdrawn descendant, so no withdrawal row is ever written for it (inv1-lost)"
_BC = "rules B and C not built: migrate-pins places pinned files before the hold and the map row of its pair exist (inv4, inv6-write)"
_F1 = "finding 1: the migration skips the pair with no map row after the takedown, so v1 serves the withdrawn version's pair (inv3-read, inv4, inv6-write)"
_F4 = "finding 4: pinned expiry deletes the backfill's placed files before its hold commits, and the version is kept over missing objects (inv5, inv6-write)"
_NEW = "new: a pinned expiry that dies after deleting objects and before end_pinned commits leaves kept_at over missing objects; rule B's E2a clears kept_at first (inv5)"

# Schedule ids (`family/state/A/B`) that fail at this tip, with the reason.
EXPECTED: dict[str, str] = {
    "crash/cited_kept_expired/pinned_expiry/backfill": _F4,
    "crash/cited_kept_expired/pinned_expiry/definition_expiry": _NEW,
    "crash/cited_kept_expired/pinned_expiry/keep_release": _NEW,
    "crash/cited_kept_expired/pinned_expiry/pinned_expiry": _NEW,
    "crash/cited_kept_expired/pinned_expiry/publication": _NEW,
    "crash/cited_kept_expired/pinned_expiry/recover": _NEW,
    "crash/cited_kept_expired/publication/takedown": _A,
    "crash/derived/definition_expiry/takedown": _A,
    "crash/derived/keep_release/takedown": _A,
    "crash/derived/pinned_expiry/takedown": _A,
    "crash/derived/publication/takedown": _A,
    "crash/derived/recover/takedown": _A,
    "crash/derived/takedown/definition_expiry": _F2,
    "crash/derived/takedown/keep_release": _A,
    "crash/derived/takedown/pinned_expiry": _A,
    "crash/derived/takedown/publication": _A,
    "crash/derived/takedown/recover": _A,
    "crash/derived/takedown/takedown": _A,
    "crash/kept_expired_marked/pinned_expiry/definition_expiry": _NEW,
    "crash/kept_expired_marked/pinned_expiry/keep_release": _NEW,
    "crash/kept_expired_marked/pinned_expiry/pinned_expiry": _NEW,
    "crash/kept_expired_marked/pinned_expiry/publication": _NEW,
    "crash/kept_expired_marked/pinned_expiry/recover": _NEW,
    "crash/kept_expired_marked/publication/takedown": _A,
    "crash/kept_held/publication/takedown": _A,
    "crash/mapped_expired/definition_expiry/migrate": _BC,
    "crash/mapped_expired/migrate/definition_expiry": _BC,
    "crash/mapped_expired/migrate/keep_release": _BC,
    "crash/mapped_expired/migrate/migrate": _BC,
    "crash/mapped_expired/migrate/pinned_expiry": _BC,
    "crash/mapped_expired/migrate/publication": _BC,
    "crash/mapped_expired/migrate/recover": _BC,
    "crash/mapped_expired/migrate/takedown": _BC,
    "crash/mapped_expired/pinned_expiry/migrate": _BC,
    "crash/mapped_expired/publication/migrate": _BC,
    "crash/mapped_expired/publication/takedown": _A,
    "crash/mapped_expired/recover/migrate": _BC,
    "crash/unkept/publication/takedown": _A,
    "preempt/cited_kept_expired/backfill/pinned_expiry": _F4,
    "preempt/cited_kept_expired/publication/takedown": _A,
    "preempt/cited_kept_expired/takedown/publication": _A,
    "preempt/derived/definition_expiry/takedown": _A,
    "preempt/derived/keep_release/takedown": _A,
    "preempt/derived/pinned_expiry/takedown": _A,
    "preempt/derived/publication/takedown": _A,
    "preempt/derived/recover/takedown": _A,
    "preempt/derived/takedown/definition_expiry": _A,
    "preempt/derived/takedown/keep_release": _A,
    "preempt/derived/takedown/pinned_expiry": _A,
    "preempt/derived/takedown/publication": _A,
    "preempt/derived/takedown/recover": _A,
    "preempt/derived/takedown/takedown": _A,
    "preempt/kept_expired_marked/publication/takedown": _A,
    "preempt/kept_expired_marked/takedown/publication": _A,
    "preempt/kept_held/publication/takedown": _A,
    "preempt/kept_held/takedown/publication": _A,
    "preempt/mapped_expired/definition_expiry/migrate": _BC,
    "preempt/mapped_expired/keep_release/migrate": _BC,
    "preempt/mapped_expired/migrate/definition_expiry": _BC,
    "preempt/mapped_expired/migrate/keep_release": _BC,
    "preempt/mapped_expired/migrate/migrate": _BC,
    "preempt/mapped_expired/migrate/pinned_expiry": _BC,
    "preempt/mapped_expired/migrate/publication": _BC,
    "preempt/mapped_expired/migrate/recover": _BC,
    "preempt/mapped_expired/migrate/takedown": _F1,
    "preempt/mapped_expired/pinned_expiry/migrate": _BC,
    "preempt/mapped_expired/publication/migrate": _BC,
    "preempt/mapped_expired/publication/takedown": _A,
    "preempt/mapped_expired/recover/migrate": _BC,
    "preempt/mapped_expired/takedown/migrate": _BC,
    "preempt/mapped_expired/takedown/publication": _A,
    "preempt/unkept/publication/takedown": _A,
    "preempt/unkept/takedown/publication": _A,
}


def _pairs() -> list:
    params = []
    for family in FAMILIES:
        for state in STATES:
            names = [name for name, op in OPERATIONS.items() if state in op.states]
            for a in names:
                for b in names:
                    schedule = f"{family}/{state}/{a}/{b}"
                    marks = (
                        [pytest.mark.xfail(strict=True, reason=EXPECTED[schedule])]
                        if schedule in EXPECTED
                        else []
                    )
                    params.append(pytest.param(family, state, a, b, id=schedule, marks=marks))
    return params


# The default run: the one-preemption family over the states the review's findings live in.
# `DFO_RETENTION_EXHAUSTIVE=1` runs both families over every state, about 12 minutes at -n 4.
_DEFAULT = {
    ("preempt", "derived"),
    ("preempt", "mapped_expired"),
    ("preempt", "cited_kept_expired"),
}
_EXHAUSTIVE = os.environ.get("DFO_RETENTION_EXHAUSTIVE") == "1"


@pytest.mark.parametrize(("family", "state", "a", "b"), _pairs())
def test_schedule_family(family: str, state: str, a: str, b: str, tmp_path: Path):
    if not _EXHAUSTIVE and (family, state) not in _DEFAULT:
        pytest.skip("outside the default run; set DFO_RETENTION_EXHAUSTIVE=1")
    world = build_world(state, tmp_path / "world")
    steps = step_count(world, tmp_path, a)
    # A park at a commit equals a park at the next transaction's open, and a crash at an open
    # equals a crash at the commit before it, so each family skips the duplicate.
    if family == "preempt":
        points = [s.index for s in steps if s.parkable and s.kind != "commit"]
        points.append(steps[-1].index)
    else:
        points = [s.index for s in steps if s.kind != "open"]
    failures = []
    for point in points:
        outcome = run_schedule(
            world,
            tmp_path,
            a,
            b,
            park_at=point if family == "preempt" else None,
            crash_at=point if family == "crash" else None,
            schedule=f"{family}/{state}/{a}/{b}@{point}",
        )
        if outcome.violations:
            failures.append(outcome)

    summary = [f"{outcome.schedule}: {', '.join(outcome.codes())}" for outcome in failures]
    assert not failures, (
        "\n".join(summary) + "\n\n" + "\n\n".join(outcome.trace() for outcome in failures)
    )
