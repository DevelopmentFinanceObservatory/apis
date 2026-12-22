# ruff: noqa: F811 (tests take the imported fixtures by name)
"""The block a takedown puts on the dataset of each version it withdraws
(`stores.database.dataset_blocks`), what publication does under it, and `admin lift-block`,
against a migrated Postgres clone. Two transactions that race are ordered by events and by the
lock waits Postgres reports."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.serving.builds import publication, takedown
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.maintenance import cli, upkeep
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.database.v2_versions import VersionSource
from tests.apis.datasets.serving.builds._support import (
    build_deps,
    publish_registered,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed, _dataset, _sql
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _BASE,
    _DERIVED,
    _publish,
    _take_down,
    buckets,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# The version the same figures make once the source has changed.
_NEXT = "cv_" + "9" * 32


def _publish_next(store, jobs, dataset: str, *, read_at: datetime | None = None, job=None):
    return publish_registered(
        store,
        job=job or _claimed(jobs, dataset),
        built=_built(dataset, version_id=_NEXT, read_at=read_at or datetime.now(UTC)),
        serving=None,
    )


def _versions(dataset: str) -> list[str]:
    rows = _sql("SELECT id FROM datasets.v2_version WHERE dataset_id = %s ORDER BY id", dataset)
    return [row[0] for row in rows]


def _await_lock_wait(thread: threading.Thread) -> None:
    """Return once a session of this test's database waits for an advisory lock."""
    deadline = time.monotonic() + 20
    while not _sql(
        "SELECT 1 FROM pg_locks WHERE NOT granted AND locktype = 'advisory' AND database = "
        "(SELECT oid FROM pg_database WHERE datname = current_database())"
    ):
        assert thread.is_alive(), "the second transaction never waited for the first"
        assert time.monotonic() < deadline, "no session waited for the retention lock"
        time.sleep(0.01)


@pytest.mark.parametrize("first", ["takedown", "publication"])
def test_a_build_that_began_before_the_takedown_publishes_before_it_or_not_at_all(
    store, jobs, buckets, monkeypatch, first
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    job = _claimed(jobs, dataset)
    read_at = datetime.now(UTC)
    holds_lock, go_on = threading.Event(), threading.Event()

    def pausing(function):
        def paused(*args, **kwargs):
            done = function(*args, **kwargs)
            holds_lock.set()
            assert go_on.wait(30)
            return done

        return paused

    if first == "takedown":
        monkeypatch.setattr(
            takedown.dataset_blocks, "set_blocks", pausing(dataset_blocks.set_blocks)
        )
    else:
        monkeypatch.setattr(publication, "insert_file_jobs", pausing(publication.insert_file_jobs))
    outcomes: dict[str, object] = {}

    def publishing():
        outcomes["publication"] = _publish_next(store, jobs, dataset, read_at=read_at, job=job)

    def taking_down():
        outcomes["takedown"] = _take_down(store, buckets)

    threads = [
        threading.Thread(target=target, daemon=True)
        for target in (
            (taking_down, publishing) if first == "takedown" else (publishing, taking_down)
        )
    ]
    threads[0].start()
    assert holds_lock.wait(30)
    threads[1].start()
    try:
        _await_lock_wait(threads[1])
    finally:
        go_on.set()
    for thread in threads:
        thread.join(30)

    assert outcomes["takedown"].withdrawn == [_BASE]
    if first == "takedown":
        refused = outcomes["publication"]
        assert isinstance(refused, Refused)
        assert (refused.problem["code"], refused.problem["status"]) == ("version_withdrawn", 410)
        assert _versions(dataset) == [_BASE]
        head = _dataset(store, dataset)
        assert head.latest_version == _BASE and head.stale_at is not None
    else:
        assert isinstance(outcomes["publication"], Published)
        assert _versions(dataset) == [_NEXT, _BASE]
    # Whichever came first, the dataset takes no version from here on.
    later = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id="cv_" + "8" * 32, read_at=datetime.now(UTC)),
        serving=None,
    )
    assert isinstance(later, Refused)


@pytest.mark.parametrize("ended_by", ["source-corrected", "lift"])
def test_a_block_that_ended_refuses_only_a_build_that_began_before(store, jobs, buckets, ended_by):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    outcome = _take_down(store, buckets, source_corrected=ended_by == "source-corrected")
    if ended_by == "lift":
        with store.transaction() as tx:
            dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")
    else:
        assert [block.lift_reason for block in outcome.blocks] == [dataset_blocks.SOURCE_CORRECTED]
    with store.transaction() as tx:
        (block,) = dataset_blocks.blocks_of(tx, dataset)
        assert dataset_blocks.blocked_datasets(tx, [dataset]) == frozenset()
    assert block.lifted_at is not None

    early = _publish_next(store, jobs, dataset, read_at=block.lifted_at)
    late = _publish_next(store, jobs, dataset, read_at=block.lifted_at + timedelta(microseconds=1))

    assert isinstance(early, Refused)
    assert isinstance(late, Published)
    # A rerun of the takedown leaves the ended block as it is.
    assert _take_down(store, buckets).blocks == [block]


def test_a_lift_that_commits_while_a_publication_waits_does_not_admit_it(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _take_down(store, buckets)
    job, read_at = _claimed(jobs, dataset), datetime.now(UTC)
    outcomes: list[object] = []

    def lift_now():
        with store.transaction() as tx:
            dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")

    waiting = threading.Thread(
        target=lambda: outcomes.append(
            _publish_next(store, jobs, dataset, read_at=read_at, job=job)
        ),
        daemon=True,
    )
    with store.transaction() as other:
        v2_versions.lock_retention(other, exclusive=True)
        waiting.start()
        _await_lock_wait(waiting)
        # Another session's lift, which takes no retention lock.
        lifting = threading.Thread(target=lift_now, daemon=True)
        lifting.start()
        lifting.join(30)
        assert not lifting.is_alive()
    waiting.join(30)

    (outcome,) = outcomes
    assert isinstance(outcome, Refused)
    assert isinstance(_publish_next(store, jobs, dataset), Published)


@pytest.mark.parametrize("blocked", ["old", "new"])
@pytest.mark.parametrize("binding", ["id_map", "spec_alias"])
def test_a_block_covers_the_dataset_under_its_other_id(store, jobs, buckets, binding, blocked):
    """Two ids of one dataset, bound by the id map or by an alias. A takedown under either refuses
    a build under the other and of a dataset derived from the other, a later takedown under the
    other whose source is corrected does not call it open, and a lift under the other opens
    both."""
    deps = build_deps(store)
    ids = {
        "old": register_definition(deps),
        "new": register_definition(deps, window={"kind": "latest"}),
    }
    other = ids["new" if blocked == "old" else "old"]
    derived = register_definition(deps, window={"kind": "range", "start_year": 2020})
    _sql(
        "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) VALUES "
        "(%s, 2, jsonb_build_object('identity', jsonb_build_object('inputs', "
        "jsonb_build_object('x', %s::text))))",
        derived,
        other,
    )
    if binding == "id_map":
        _sql(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'spec_v1', 'single')",
            ids["old"],
            ids["new"],
        )
    else:
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            ids["old"],
            ids["new"],
        )
    _publish(store, jobs, buckets, ids[blocked], _BASE)
    _publish(store, jobs, buckets, other, _DERIVED)
    _take_down(store, buckets)

    refused = _publish_next(store, jobs, other)
    corrected = _take_down(store, buckets, version_id=_DERIVED, source_corrected=True)
    fields = upkeep._block_fields(corrected)
    assert (fields["blocked_datasets"], fields["open_datasets"]) == ([other], [])

    assert isinstance(refused, Refused)
    assert refused.problem["code"] == "version_withdrawn"
    with store.transaction() as tx:
        assert dataset_blocks.blocked_datasets(tx, list(ids.values())) == set(ids.values())
        through = dataset_blocks.refusing_block(tx, derived)
        assert through is not None and through.dataset_id == ids[blocked]
        own, _ = dataset_blocks.lift(tx, other, lifted_by="ops", reason="corrected")
        assert [block.version_id for block in own] == [_BASE]
        assert dataset_blocks.blocked_datasets(tx, list(ids.values())) == frozenset()
    assert isinstance(_publish_next(store, jobs, other), Published)


@pytest.fixture
def lift(monkeypatch, store):
    """`admin lift-block` through the CLI, over `store`: its exit status and its line."""
    lines: list[dict[str, object]] = []
    monkeypatch.setattr(upkeep, "shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(
        upkeep, "emit", lambda event, **fields: lines.append(fields | {"event": event})
    )

    def run(dataset: str, *flags: str) -> tuple[int, dict[str, object]]:
        lines.clear()
        status = cli.main(
            ["admin", "lift-block", dataset, "--reason", "corrected", "--by", "ops", *flags]
        )
        (line,) = lines
        return status, line

    return run


def test_a_lift_opens_the_dataset_and_those_blocked_through_it(store, jobs, buckets, lift):
    deps = build_deps(store)
    dataset = register_definition(deps)
    derived = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, dataset, _BASE)
    _publish(store, jobs, buckets, derived, _DERIVED, inputs={"x": _BASE})
    old_id = "spec_" + "7" * 32
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        old_id,
        dataset,
    )
    assert lift(dataset, "--apply")[0] == 1
    _take_down(store, buckets)
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL")

    def blocked() -> frozenset[str]:
        with store.transaction() as tx:
            return dataset_blocks.blocked_datasets(tx, [dataset, derived, old_id])

    status, planned = lift(dataset)

    assert (status, planned["event"]) == (0, "datasets_block_lift_planned")
    assert [block["version"] for block in planned["blocks"]] == [_BASE]
    assert [block["dataset"] for block in planned["derived_blocks"]] == [derived]
    assert blocked() == {dataset, derived, old_id}
    assert _dataset(store, dataset).stale_at is None
    assert isinstance(_publish_next(store, jobs, dataset), Refused)

    status, lifted = lift(dataset, "--apply")

    assert (status, lifted["event"]) == (0, "datasets_block_lifted")
    assert lifted["still_refused_by"] is None
    assert blocked() == frozenset()
    assert None not in {_dataset(store, each).stale_at for each in (dataset, derived)}
    assert _sql("SELECT count(*) FROM datasets.withdrawal") == [(2,)]
    # The version taken down stays refused, and another one is published.
    again = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC)),
        serving=None,
    )
    assert isinstance(again, Refused)
    assert isinstance(_publish_next(store, jobs, dataset), Published)
    assert lift(dataset, "--apply")[0] == 1


@pytest.mark.parametrize(
    ("known_by", "served", "expected"),
    [
        ("release", "r1", "same_withdrawn_version"),
        ("release", "r2", "source_changed"),
        ("age", "r1", "not_known"),
        ("release", None, "not_known"),
    ],
)
def test_a_lift_says_whether_a_build_would_make_the_withdrawn_version(
    store, jobs, buckets, lift, monkeypatch, known_by, served, expected
):
    dataset = register_definition(build_deps(store))
    source = VersionSource(source="OECD_DAC2A", revision="r1", known_by=known_by)
    _publish(store, jobs, buckets, dataset, _BASE, sources=(source,))
    _take_down(store, buckets)

    def snapshot():
        if served is None:
            raise RuntimeError("no release")
        return None

    monkeypatch.setattr(upkeep, "get_release_service", lambda: SimpleNamespace(snapshot=snapshot))
    monkeypatch.setattr(
        ServingRelease,
        "of",
        classmethod(lambda cls, release: cls(activation=1, revision=lambda source: served)),
    )

    _, line = lift(dataset)

    assert [block["next_build"] for block in line["blocks"]] == [expected]
    assert ("release_unread" in line) == (served is None)


def test_the_live_refresh_builds_no_blocked_dataset(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    assert upkeep.stale_live_datasets(store, lambda tx: [dataset]) == [dataset]
    _take_down(store, buckets)

    assert upkeep.stale_live_datasets(store, lambda tx: [dataset]) == []
