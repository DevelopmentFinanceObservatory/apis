"""Invariant 12 reads what it claims to read: in each world kind whose inventory a schedule
brings to `kept`, the gate passes a pair and the check reads it through the routes, and a route
that refuses a passed pair's file is reported."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_apis.stores.artifacts.named import ObjectMissing
from tests.apis.retention.schedules import run_schedule
from tests.apis.retention.worlds import build_world
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _Files

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# The world kinds a schedule ends with a passing pair in, and the operations that keep it: a
# live-holder pin the conversation export also cites, which the migration keeps for the pin and
# the backfill for `cited-frames`, and a conversation pair the backfill keeps.
_PASSING = [("mapped_expired", "migrate", ("backfill",)), ("cited_kept_expired", "backfill", ())]
_IDS = [state for state, _, _ in _PASSING]


@pytest.mark.parametrize(("state", "a", "after"), _PASSING, ids=_IDS)
def test_the_check_reads_each_pair_the_gate_passes(
    state: str, a: str, after: tuple[str, ...], tmp_path: Path
):
    world = build_world(state, tmp_path / "world")

    outcome = run_schedule(world, tmp_path, a, None, after=after, schedule=f"inv12/{state}/{a}")

    assert outcome.violations == [], outcome.trace()
    assert outcome.gate_reads > 0, outcome.trace()


@pytest.mark.parametrize(("state", "a", "after"), _PASSING, ids=_IDS)
def test_a_passed_pair_a_route_refuses_is_reported(
    state: str,
    a: str,
    after: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every object the routes sign reads as gone, as a pinned object deleted after the gate
    listed it would: route 10 answers `410` for a pair the gate passed."""

    def gone(self, tier, object_name, **_signing):
        raise ObjectMissing(bucket=tier.value, object_name=object_name)

    world = build_world(state, tmp_path / "world")
    monkeypatch.setattr(_Files, "signed_url", gone)

    outcome = run_schedule(
        world, tmp_path, a, None, after=after, schedule=f"inv12-refused/{state}/{a}"
    )

    assert outcome.gate_reads > 0, outcome.trace()
    assert any(v.startswith("inv12: ") for v in outcome.violations), outcome.trace()
