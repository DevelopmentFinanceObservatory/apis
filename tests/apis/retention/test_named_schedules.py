"""The named regression schedules of the retention design, each by a stable id, over the
dataset-side operations. Findings 1, 2 and 4 of the fourth external review fail at this tip
and are strict expected failures; finding 7 is in `test_slot_schedules`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.apis.retention.schedules import run_schedule, step_count
from tests.apis.retention.stepping import Step
from tests.apis.retention.worlds import build_world
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]


def after_last_commit_before_first_pinned_write(steps: list[Step]) -> int:
    """The parkable step after A's last commit before its first pinned write."""
    first = next(s.index for s in steps if s.kind in ("create", "copy") and "pinned:" in s.detail)
    return max(s.index for s in steps if s.kind == "commit" and s.index < first and s.parkable)


def first_parkable_after_last_pinned_write(steps: list[Step]) -> int:
    """The first parkable step after A's last pinned write: placement done, claim not yet."""
    last = max(s.index for s in steps if s.kind in ("create", "copy") and "pinned:" in s.detail)
    return min(s.index for s in steps if s.index > last and s.parkable)


def first_commit(steps: list[Step]) -> int:
    return min(s.index for s in steps if s.kind == "commit")


@dataclass(frozen=True)
class Named:
    """A named schedule: the fixture state, A, B, and where A parks or crashes, as a
    function of A's steps when it runs alone."""

    id: str
    state: str
    a: str
    b: str
    park: Callable[[list[Step]], int] | None = None
    crash: Callable[[list[Step]], int] | None = None


NAMED = [
    pytest.param(
        Named(
            "f1-migrate-paused-after-registration-then-takedown",
            "mapped_expired",
            "migrate",
            "takedown",
            park=after_last_commit_before_first_pinned_write,
        ),
        id="f1-migrate-paused-after-registration-then-takedown",
        marks=pytest.mark.xfail(
            strict=True,
            reason="finding 1: the migration skips the pair with no map row, so v1 still "
            "serves the withdrawn version's pair (inv3-read, inv4)",
        ),
    ),
    pytest.param(
        Named(
            "f2-takedown-crashed-after-first-commit-then-definition-expiry",
            "derived",
            "takedown",
            "definition_expiry",
            crash=first_commit,
        ),
        id="f2-takedown-crashed-after-first-commit-then-definition-expiry",
        marks=pytest.mark.xfail(
            strict=True,
            reason="finding 2: definition expiry deletes the lineage-withdrawn descendant, "
            "so recover never writes its withdrawal (inv1-lost)",
        ),
    ),
    pytest.param(
        Named(
            "f4-backfill-paused-after-placement-then-pinned-expiry",
            "cited_kept_expired",
            "backfill",
            "pinned_expiry",
            park=first_parkable_after_last_pinned_write,
        ),
        id="f4-backfill-paused-after-placement-then-pinned-expiry",
        marks=pytest.mark.xfail(
            strict=True,
            reason="finding 4: pinned expiry deletes the placed files before the hold "
            "commits, and the backfill marks the version kept over missing objects (inv5)",
        ),
    ),
    pytest.param(
        Named(
            "keep-paused-during-copy-then-takedown",
            "unkept",
            "keep_release",
            "takedown",
            park=after_last_commit_before_first_pinned_write,
        ),
        id="keep-paused-during-copy-then-takedown",
    ),
]


@pytest.mark.parametrize("named", NAMED)
def test_named_schedule(named: Named, tmp_path: Path):
    world = build_world(named.state, tmp_path / "world")
    steps = step_count(world, tmp_path, named.a)
    park = named.park(steps) if named.park else None
    crash = named.crash(steps) if named.crash else None

    outcome = run_schedule(
        world, tmp_path, named.a, named.b, park_at=park, crash_at=crash, schedule=named.id
    )

    assert outcome.violations == [], outcome.trace()
