"""The named regression schedules of the retention design, each by a stable id, over the
dataset-side operations. The schedules of a slot switch and a share replace are in
`test_slot_schedules`.

The schedules from `s1` to `s7` cover a pin migration that stages its files in the working
bucket, stores the version unkept with its map row (`keeping.store_in_place`), then keeps it
(`keeping.keep`): each pending state it can stop in has an owner, and the end state each
names holds beside every invariant."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds.publication import Refused
from dfo_apis.maintenance.pin_migration import PinMigration
from tests.apis.retention.invariants import Checker
from tests.apis.retention.operations import TargetRetention
from tests.apis.retention.schedules import (
    Outcome,
    first_commit_where,
    run_schedule,
    run_sequence,
    step_count,
)
from tests.apis.retention.stepping import Step
from tests.apis.retention.worlds import World, build_world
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


def first_pinned_write(steps: list[Step]) -> int:
    """A's first pinned write, a copy or a create: the copy of a keep under way."""
    return min(s.index for s in steps if s.kind in ("create", "copy") and "pinned:" in s.detail)


def after_staging(steps: list[Step]) -> int:
    """The first parkable step after A's last working write: its files are staged, and the
    version row is not yet stored."""
    last = max(s.index for s in steps if s.kind == "create" and "working:" in s.detail)
    return min(s.index for s in steps if s.index > last and s.parkable)


@dataclass(frozen=True)
class Probe:
    """What a park or crash point is chosen from: A's steps when it runs alone, and a run of A
    alone that stops at the first commit after which a query returns a row."""

    world: World
    tmp_path: Path
    a: str
    steps: list[Step]

    def commit_where(self, query: str, *params: object) -> int:
        return first_commit_where(self.world, self.tmp_path, self.a, query, *params)


def stored_and_mapped(probe: Probe) -> int:
    """A's commit that writes the pair's map row, which stores the version with it."""
    return probe.commit_where(
        "SELECT 1 FROM datasets.pinned_version_map WHERE old_dataset = %s AND old_version = %s",
        *probe.world.pair,
    )


def first_hold(probe: Probe) -> int:
    """A's first commit after which the target has a live `hold` row."""
    return probe.commit_where(
        "SELECT 1 FROM datasets.hold WHERE version_id = %s AND released_at IS NULL "
        "AND holder_id <> 'cmp_fixture'",
        probe.world.target,
    )


def _steps(point: Callable[[list[Step]], int]) -> Callable[[Probe], int]:
    return lambda probe: point(probe.steps)


def _live_holds(checker: Checker, version_id: str) -> int:
    return checker.rows(
        "SELECT count(*) FROM datasets.hold WHERE version_id = %s AND released_at IS NULL",
        version_id,
    )[0][0]


def _kept(checker: Checker, version_id: str) -> bool:
    return bool(
        checker.rows(
            "SELECT 1 FROM datasets.v2_version WHERE id = %s AND kept_at IS NOT NULL", version_id
        )
    )


def no_hold_and_no_pinned_object(checker: Checker, outcome: Outcome) -> list[str]:
    target = checker.world.target
    found = []
    if held := _live_holds(checker, target):
        found.append(f"end: {target} keeps {held} live holds")
    if names := checker.pinned.live_names(f"{target}/"):
        found.append(f"end: {target} keeps pinned objects {names}")
    return found


def kept_or_released(checker: Checker, outcome: Outcome) -> list[str]:
    target = checker.world.target
    if _kept(checker, target) or not _live_holds(checker, target):
        return []
    return [f"end: {target} is unkept with {_live_holds(checker, target)} live holds"]


def _deletes(outcome: Outcome) -> list[Step]:
    return [s for s in outcome.steps if s.actor.startswith("pinned_expiry") and s.kind == "delete"]


def _retention(outcome: Outcome, actor: str) -> TargetRetention:
    retention = outcome.results.get(actor)
    assert isinstance(retention, TargetRetention), (actor, retention)
    return retention


def delete_skipped_for_the_hold(checker: Checker, outcome: Outcome) -> list[str]:
    """The delete of marked versions ran while a live `hold` row was all that kept the target
    from it, and deleted nothing."""
    found = []
    if not (retention := _retention(outcome, "target_retention")).held_alone:
        found.append(f"control: the hold is not all that keeps the target: {retention}")
    if deletes := _deletes(outcome):
        found.append(f"end: the pinned delete ran during the keep: {deletes}")
    return found


def held_by_the_backfill_then_kept_or_released(checker: Checker, outcome: Outcome) -> list[str]:
    """The migration's keep failed, the backfill's failed keep left its live `hold` row, and
    the end state is kept or holds nothing (`kept_or_released`)."""
    found = []
    migration = outcome.results.get("migrate#1")
    if not isinstance(migration, PinMigration) or {
        o.value: n for o, n in migration.outcomes.items() if n
    } != {"keep_failed": 1}:
        found.append(f"control: the migration did not fail one keep: {migration!r}"[:300])
    retention = _retention(outcome, "target_retention#4")
    if "pin:cited-frames" not in retention.holds:
        found.append(f"control: {retention}")
    return found + kept_or_released(checker, outcome)


def mapped_and_revoked(checker: Checker, outcome: Outcome) -> list[str]:
    pair = checker.world.pair
    found = []
    if not checker.rows(
        "SELECT 1 FROM datasets.pinned_version_map WHERE old_dataset = %s AND old_version = %s",
        *pair,
    ):
        found.append(f"end: {pair} has no map row")
    if not checker.rows(
        "SELECT 1 FROM datasets.version_revocation WHERE subject_id = %s AND content_version = %s",
        *pair,
    ):
        found.append(f"end: {pair} has no v1 revocation")
    return found


def no_hold_ended(checker: Checker, outcome: Outcome) -> list[str]:
    """Neither command ended a `hold` row: every one on the target is live, and it is kept."""
    target = checker.world.target
    ended = checker.rows(
        "SELECT holder_kind, holder_id FROM datasets.hold WHERE version_id = %s "
        "AND released_at IS NOT NULL ORDER BY 1, 2",
        target,
    )
    found = [f"end: {target} had holds ended {ended}"] if ended else []
    if not _kept(checker, target):
        found.append(f"end: {target} is not kept")
    return found


def deleted_then_kept_with_every_file(checker: Checker, outcome: Outcome) -> list[str]:
    """The delete of marked versions removed the target's old pinned objects before the keep's
    `hold`, and the keep then left the target kept with every file it records."""
    target = checker.world.target
    found = [] if _deletes(outcome) else ["control: the pinned delete deleted nothing"]
    if not _kept(checker, target):
        return [*found, f"end: {target} is not kept"]
    (files,) = checker.rows("SELECT files FROM datasets.v2_version WHERE id = %s", target)[0]
    return found + [
        f"end: kept {target} lacks pinned {recorded['object']}"
        for recorded in files.values()
        if not checker.pinned.exists(recorded["object"])
    ]


def refused_with_the_head_moved(checker: Checker, outcome: Outcome) -> list[str]:
    """The refusal after the takedown refused the target and moved its dataset's head to it,
    so its transaction wrote `latest_version`: the move clears the takedown's `stale_at`."""
    if not isinstance(outcome.results.get("refusal#after"), Refused):
        return [f"control: the refusal returned {outcome.results.get('refusal#after')!r}"]
    world = checker.world
    head = checker.rows(
        "SELECT latest_version, stale_at FROM datasets.v2_dataset WHERE dataset_id = %s",
        world.dataset,
    )
    return [] if head == [(world.target, None)] else [f"control: the head is {head}"]


@dataclass(frozen=True)
class Named:
    """A named schedule: the fixture state, A, what runs while A is parked or after it
    crashed, and where A parks or crashes, as a function of A's steps when it runs alone. A
    crashed A runs again unless `rerun` is false; `after` runs once A is done, and `expect`
    names the end state the schedule must reach."""

    id: str
    state: str
    a: str
    b: str | tuple[str, ...]
    park: Callable[[Probe], int] | None = None
    crash: Callable[[Probe], int] | None = None
    rerun: bool = True
    after: tuple[str, ...] = ()
    expect: Callable[[Checker, Outcome], list[str]] | None = None


def _named(named: Named) -> object:
    return pytest.param(named, id=named.id)


NAMED = [
    pytest.param(
        Named(
            "f1-migrate-paused-after-registration-then-takedown",
            "mapped_expired",
            "migrate",
            "takedown",
            park=_steps(after_last_commit_before_first_pinned_write),
        ),
        id="f1-migrate-paused-after-registration-then-takedown",
    ),
    pytest.param(
        Named(
            "f2-takedown-crashed-after-first-commit-then-definition-expiry",
            "derived",
            "takedown",
            "definition_expiry",
            crash=_steps(first_commit),
        ),
        id="f2-takedown-crashed-after-first-commit-then-definition-expiry",
    ),
    pytest.param(
        Named(
            "f4-backfill-paused-after-placement-then-pinned-expiry",
            "cited_kept_expired",
            "backfill",
            "pinned_expiry",
            park=_steps(first_parkable_after_last_pinned_write),
        ),
        id="f4-backfill-paused-after-placement-then-pinned-expiry",
    ),
    pytest.param(
        Named(
            "keep-paused-during-copy-then-takedown",
            "unkept",
            "keep_release",
            "takedown",
            park=_steps(after_last_commit_before_first_pinned_write),
        ),
        id="keep-paused-during-copy-then-takedown",
    ),
    _named(
        Named(
            "s1-migrate-crashed-after-store-then-references-removed",
            "mapped_expired",
            "migrate",
            "remove_references",
            crash=stored_and_mapped,
            rerun=False,
            after=("pinned_expiry", "definition_expiry"),
            expect=no_hold_and_no_pinned_object,
        )
    ),
    _named(
        Named(
            "s2-migrate-crashed-after-first-hold-then-references-removed",
            "mapped_expired",
            "migrate",
            "remove_references",
            crash=first_hold,
            rerun=False,
            expect=kept_or_released,
        )
    ),
    _named(
        Named(
            "s3-migrate-paused-during-copy-then-references-removed-and-pinned-delete",
            "pin_kept_expired_marked",
            "migrate",
            ("remove_references", "target_retention", "pinned_expiry"),
            park=_steps(first_pinned_write),
            expect=delete_skipped_for_the_hold,
        )
    ),
    _named(
        Named(
            "s4-migrate-paused-after-staging-then-takedown",
            "mapped_expired",
            "migrate",
            "takedown",
            park=_steps(after_staging),
            expect=mapped_and_revoked,
        )
    ),
    _named(
        Named(
            "s5-migrate-paused-during-copy-then-backfill",
            "mapped_expired",
            "migrate",
            "backfill",
            park=_steps(first_pinned_write),
            expect=no_hold_ended,
        )
    ),
    _named(
        Named(
            "s7-kept-expired-marked-migrate-paused-after-store-then-references-removed-and-pinned-delete",
            "pin_kept_expired_marked",
            "migrate",
            ("remove_references", "pinned_expiry"),
            park=stored_and_mapped,
            expect=deleted_then_kept_with_every_file,
        )
    ),
    # A build that computed the target after its takedown is refused, and the refusal moves
    # the head (`publication.refuse_withdrawn`); the daily delete then runs on the dataset.
    _named(
        Named(
            "takedown-then-refusal-then-definition-expiry",
            "unkept",
            "takedown",
            (),
            after=("refusal", "definition_expiry"),
            expect=refused_with_the_head_moved,
        )
    ),
]


@pytest.mark.parametrize("named", NAMED)
def test_named_schedule(named: Named, tmp_path: Path):
    world = build_world(named.state, tmp_path / "world")
    probe = Probe(world, tmp_path, named.a, step_count(world, tmp_path, named.a))
    park = named.park(probe) if named.park else None
    crash = named.crash(probe) if named.crash else None

    outcome = run_schedule(
        world,
        tmp_path,
        named.a,
        named.b,
        park_at=park,
        crash_at=crash,
        schedule=named.id,
        rerun=named.rerun,
        after=named.after,
        expect=named.expect,
    )

    assert outcome.violations == [], outcome.trace()


def test_s6_a_keep_failed_for_differing_bytes_then_a_backfill_keep_failed_once_then_expiry(
    tmp_path: Path,
):
    """A migration's keep fails for other bytes under a kept name in the pinned bucket. The
    pin's references go, the backfill keeps the pair for the conversation that cites it, and
    that keep's first copy fails, so its `hold` stays. The row expires, and `recover` either
    finishes the keep or ends its `hold` with a refund: no command but `recover` owns it."""
    world = build_world("mapped_expired", tmp_path / "world")

    outcome = run_sequence(
        world,
        tmp_path,
        (
            "plant_differing_pinned",
            "migrate",
            "remove_references",
            "backfill_keep_fails_once",
            "target_retention",
            "expire_target",
        ),
        schedule="s6-keep-failed-differing-then-backfill-keep-failed-once-then-expired-recover",
        expect=held_by_the_backfill_then_kept_or_released,
    )

    assert outcome.violations == [], outcome.trace()
