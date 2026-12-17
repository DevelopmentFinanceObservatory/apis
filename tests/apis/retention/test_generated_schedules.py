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


# Schedule ids (`family/state/A/B`) that fail at this tip, with the reason.
EXPECTED: dict[str, str] = {}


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


# The default run: the one-preemption family over a version with a derived version, a v1 pin
# mapped to an expired version, and a cited kept version past its expiry.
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
