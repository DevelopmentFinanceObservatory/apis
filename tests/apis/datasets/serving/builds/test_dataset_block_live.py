# ruff: noqa: F811 (tests take the imported fixtures by name)
"""The block a takedown puts on the dataset of each version it withdraws
(`stores.database.dataset_blocks`), what publication does under it, and `admin lift-block`,
against a migrated Postgres clone. Two transactions that race are ordered by events and by the
lock waits Postgres reports. The v1 writes behind `/api` are here too: they obey the same block."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.execution.build_rule import V2_BUILD_RULE
from dfo_apis.datasets.identities.dataset_ids import dataset_ids
from dfo_apis.datasets.serving.builds import publication, takedown
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.operations.jobs import (
    GUEST_QUEUE_FULL,
    OOM_ATTEMPTS_TO_FAIL,
    LiveJobStore,
    guest_options,
)
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage import version_store
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionRecord, VersionWrite
from dfo_apis.maintenance import cli, upkeep
from dfo_apis.stores.database import (
    dataset_blocks,
    ops_proofs,
    takedown_closure,
    v2_versions,
    withdrawals,
)
from dfo_apis.stores.database.v2_versions import VersionSource
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    SnapshotRevoked,
)
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from dfo_data_tools.platform.wire.store_errors import store_failure_is_permanent
from tests.apis.datasets._version_record_store import TEST_BASIS, materialisation_record
from tests.apis.datasets.serving.builds._support import (
    BoundThread,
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
    command,  # noqa: F401 (fixture)
    imports_to_no_other_id,  # noqa: F401 (fixture)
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


def test_two_rebuilds_that_each_give_the_version_of_the_other_both_end(
    store, jobs, buckets, monkeypatch
):
    """Each publishes one of the two versions and ends the check of the other, so each locks both."""
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _publish_next(store, jobs, dataset)
    lock_versions = v2_versions.lock_versions
    holds_lock, go_on = threading.Event(), threading.Event()
    outcomes: dict[str, object] = {}

    def pausing(*args, **kwargs):
        done = lock_versions(*args, **kwargs)
        if threading.current_thread() is threads[0]:
            holds_lock.set()
            assert go_on.wait(30)
        return done

    def rebuilding(job, gives: str) -> None:
        outcomes[gives] = publish_registered(
            store,
            job=job,
            built=_built(dataset, version_id=gives, read_at=datetime.now(UTC)),
            serving=None,
        )

    threads = [
        BoundThread(
            target=rebuilding,
            args=(_claimed(jobs, dataset, mode=f"rebuild:{named}"), gives),
            daemon=True,
        )
        for named, gives in ((_BASE, _NEXT), (_NEXT, _BASE))
    ]
    monkeypatch.setattr(v2_versions, "lock_versions", pausing)
    threads[0].start()
    assert holds_lock.wait(30)
    threads[1].start()
    try:
        deadline = time.monotonic() + 20
        while not _sql(
            "SELECT 1 FROM pg_stat_activity "
            "WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ):
            assert threads[1].is_alive() and time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        go_on.set()
    for thread in threads:
        thread.join(30)

    assert {gives: type(outcome) for gives, outcome in outcomes.items()} == {
        _NEXT: Published,
        _BASE: Published,
    }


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
        BoundThread(target=target, daemon=True)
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

    waiting = BoundThread(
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
        lifting = BoundThread(target=lift_now, daemon=True)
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

    def run(dataset: str, *flags: str) -> tuple[int, dict[str, object]]:
        lines.clear()
        # Set on each call, since the `command` fixture sets it too.
        monkeypatch.setattr(
            upkeep, "emit", lambda event, **fields: lines.append(fields | {"event": event})
        )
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


def _full(*_, **__):
    raise OperationBacklogFull(in_flight=20, limit=20)


def test_no_build_is_queued_for_a_blocked_dataset(store, jobs, buckets, monkeypatch):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    assert upkeep.stale_live_datasets(store, lambda tx: [dataset], serving=None) == [
        (dataset, "latest")
    ]
    # So is one that a live card's calculation waits for, but not soon after the build failed.
    queued = FakeTaskClient()
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    _sql("UPDATE datasets.operation SET state = 'failed' WHERE state = 'pending'")
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (0, 0)
    _sql("UPDATE datasets.operation SET updated_at = now() - interval '61 minutes'")
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    # Each failure in a row doubles the wait, up to a day.
    _sql(
        "UPDATE datasets.operation SET state = 'failed', updated_at = now() - interval '61 minutes'"
    )
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (0, 0)
    for _ in range(6):
        _sql(
            "UPDATE datasets.operation SET state = 'failed', updated_at = now() - interval '25 hours'"
        )
        assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    _sql("UPDATE datasets.operation SET state = 'failed', updated_at = now() - interval '25 hours'")
    # A build that succeeded ends the row, so the next failure waits an hour alone.
    _sql(
        "UPDATE datasets.operation SET state = 'done' "
        "WHERE created_at = (SELECT max(created_at) FROM datasets.operation)"
    )
    failed_since = (
        "UPDATE datasets.operation SET state = 'failed', "
        "updated_at = now() - interval '61 minutes' WHERE state = 'pending'"
    )
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    _sql(failed_since)
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    _sql("UPDATE datasets.operation SET state = 'failed', updated_at = now() - interval '25 hours'")
    # Failed builds that callers asked for do not hold it back.
    _sql("UPDATE datasets.operation SET caller = 'visitor', updated_at = now()")
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    # One that ran out of memory answers for the next build, so none is queued.
    _sql(
        "UPDATE datasets.operation SET caller = 'visitor', state = 'failed', updated_at = now(), "
        "oom_attempts = %s",
        OOM_ATTEMPTS_TO_FAIL,
    )
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (0, 0)
    _sql(
        "UPDATE datasets.operation SET caller = NULL, oom_attempts = 0, "
        "updated_at = now() - interval '25 hours'"
    )
    # Builds that a queue cap stopped are no failures of the build.
    caps = "UPDATE datasets.operation SET problem = %s"
    _sql(caps + ", updated_at = now()", json.dumps(dict(GUEST_QUEUE_FULL)))
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (1, 0)
    # A full queue leaves the build to a later run, and the run reports no failure.
    with monkeypatch.context() as patched:
        patched.setattr(LiveJobStore, "create_or_join", _full)
        assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (0, 0)
    _take_down(store, buckets)

    assert upkeep.stale_live_datasets(store, lambda tx: [dataset], serving=None) == []
    assert upkeep.build_calculations(store, {dataset}, task_client=queued) == (0, 0)


def test_a_release_has_every_live_dataset_it_moved_built_through_a_full_queue(
    store, jobs, buckets, monkeypatch
):
    """The queue has one place. The daily task takes it for the oldest dataset, and `recover` goes
    on with the other, with a build that failed once its wait is over, and with nothing that the
    served release makes fresh. A release that moved nothing is opened once, and a dataset that has
    no build to wait for opens none."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    deps = build_deps(store)
    first = register_definition(deps)
    second = register_definition(deps, window={"kind": "latest"})
    source = VersionSource(source="OECD_DAC2A", revision="r1", known_by="release")
    for dataset, version in ((first, _BASE), (second, _NEXT)):
        _publish(store, jobs, buckets, dataset, version, sources=(source,), activation=1)
        _sql("INSERT INTO datasets.component_hold (component_id) VALUES (%s)", version)
        _sql(
            "INSERT INTO datasets.component_live_subscription (component_id, dataset_id) "
            "VALUES (%s, %s)",
            version,
            dataset,
        )
    client = FakeTaskClient()
    monkeypatch.setattr(client, "close", lambda: None, raising=False)
    monkeypatch.setattr(upkeep, "TaskClientSettings", MagicMock())
    monkeypatch.setattr(upkeep, "build_live_task_client", lambda **_: client)
    monkeypatch.setattr(upkeep, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveJobStore", partial(LiveJobStore, backlog_max=1))
    release = MagicMock()
    monkeypatch.setattr(upkeep, "get_release_service", release)
    pointer = 2
    monkeypatch.setattr(upkeep, "read_activated_pointer", lambda _uri: (None, pointer))
    served = "r1"
    monkeypatch.setattr(
        ServingRelease,
        "of",
        classmethod(lambda cls, release: cls(activation=pointer, revision=lambda source: served)),
    )

    def queued() -> list[str]:
        rows = _sql("SELECT dataset FROM datasets.operation WHERE state = 'pending'")
        return [dataset for (dataset,) in rows]

    def recovered(*, opens: bool = True) -> list[str]:
        release.reset_mock()
        assert upkeep.queue_live_builds(store, task_client=client)[1] == 0
        assert release.called is opens
        return queued()

    def ended(state: str, *, minutes: int) -> None:
        _sql(
            "UPDATE datasets.operation SET state = %s, "
            f"updated_at = now() - interval '{minutes} minutes' WHERE state = 'pending'",
            state,
        )

    assert recovered() == []
    assert recovered(opens=False) == []
    pointer = 3
    assert upkeep.refresh_live_components_command() == 0
    assert recovered(opens=False) == []
    served, pointer = "r2", 4
    assert upkeep.refresh_live_components_command() == 0
    assert recovered(opens=False) == [first]

    ended("failed", minutes=30)
    assert recovered() == [second]
    ended("done", minutes=0)
    assert recovered(opens=False) == []
    _sql("UPDATE datasets.operation SET updated_at = now() - interval '61 minutes'")
    assert recovered() == [first]
    ended("failed", minutes=61)
    assert recovered(opens=False) == []
    _sql("UPDATE datasets.operation SET updated_at = now() - interval '121 minutes'")
    keep_head = "UPDATE datasets.v2_dataset SET head_kept_at = now() - interval '%s minutes'"
    _sql(keep_head % 0)
    assert recovered() == []
    _sql(keep_head % 16)
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'test')",
        first,
        _BASE,
    )
    assert recovered(opens=False) == []
    _sql("DELETE FROM datasets.dataset_block")
    assert recovered() == [first]


@pytest.mark.parametrize(
    ("backlog_max", "options"), [(2, None), (4, guest_options(None))], ids=["caller", "guest"]
)
def test_the_refresh_of_live_datasets_leaves_a_place_for_the_build_of_a_reader(
    store, jobs, buckets, monkeypatch, backlog_max, options
):
    """Five live datasets are due. Each time a build ends, `recover` fills the place again, and a
    reader's build is queued beside it."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    deps = build_deps(store)
    for number in range(5):
        dataset = register_definition(
            deps, window={"kind": "range", "start_year": 2000 + number, "end_year": 2020}
        )
        version = f"cv_{number}" + "a" * 31
        _publish(store, jobs, buckets, dataset, version)
        _sql("INSERT INTO datasets.component_hold (component_id) VALUES (%s)", version)
        _sql(
            "INSERT INTO datasets.component_live_subscription (component_id, dataset_id) "
            "VALUES (%s, %s)",
            version,
            dataset,
        )
    _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    queue = LiveJobStore(store=store, backlog_max=backlog_max)
    monkeypatch.setattr(upkeep, "LiveJobStore", lambda *, store: queue)
    monkeypatch.setattr(upkeep, "served_release", lambda: None)

    refreshed = set()
    for number in range(4):
        assert upkeep.queue_live_builds(store, task_client=FakeTaskClient()) == (1, 0)
        [(queued,)] = _sql("SELECT dataset FROM datasets.operation WHERE state = 'pending'")
        refreshed.add(queued)
        _, inserted = queue.create_or_join(
            kind="build",
            dataset=f"spec_{number:032x}",
            mode="latest",
            build_rule=V2_BUILD_RULE,
            estimate=Estimate(rows=0, requests=0),
            inline=False,
            caller=f"reader {number}",
            options=options,
        )
        assert inserted
        assert upkeep.queue_live_builds(store, task_client=FakeTaskClient()) == (0, 0)
        _sql("UPDATE datasets.operation SET state = 'done' WHERE state = 'pending'")
    assert len(refreshed) == 4


# v1 versions, whose ids are digests of their rows alone.
_V1, _V1_NEXT, _V1_GROUPED, _V1_BUILT = ("cv_" + digit * 32 for digit in "4567")


def _v1_record(dataset: str, version: str, *, base: str | None = None) -> VersionRecord:
    return VersionRecord(
        subject_id=dataset,
        subject_kind="spec",
        content_version=version,
        schema_version=1,
        facts=FrameLineage(input_content_versions=[]),
        artifacts=(),
        base_content_version=base,
        frame_summed=None if base is None else False,
    )


_TRACE = {"facets": [{"axis": "provenance", "ref": "dc/base/OECD_DAC2A"}]}


def _describe(version: str) -> None:
    """Give the v2 `version` the manifest a build stores, which names the provenance of its rows."""
    _sql(
        "UPDATE datasets.v2_version SET manifest = %s::jsonb WHERE id = %s",
        json.dumps({"trace": _TRACE}),
        version,
    )


def _count_rows(rows: int = 1) -> None:
    """Give each recorded v1 version of a dataset its number of rows and their provenance, as a
    production record has."""
    _sql(
        "UPDATE datasets.version_record SET coverage = %s::jsonb, trace = %s::jsonb "
        "WHERE subject_id LIKE 'spec_%%'",
        json.dumps({"rows": rows}),
        json.dumps(_TRACE),
    )


def _write_version(store, dataset: str, *, read_at: datetime | None = None) -> None:
    LiveVersionRecordWriter(store=store).write_version(
        VersionWrite(record=_v1_record(dataset, _V1_NEXT), read_at=read_at)
    )


def _advance_head(store, dataset: str, *, read_at: datetime | None = None) -> None:
    run = materialisation_record(subject_id=dataset, content_version=_V1)
    LiveHeadStore(store=store).advance_head(
        materialisation=replace(run, read_at=read_at),
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
        expected_materialisation_id=None,
    )


def _v1_written(dataset: str) -> tuple[list[str], list[str]]:
    """The dataset's v1 versions, and the version its head names."""
    versions = _sql(
        "SELECT content_version FROM datasets.version_record WHERE subject_id = %s "
        "ORDER BY content_version",
        dataset,
    )
    head = _sql("SELECT content_version FROM datasets.subject_head WHERE subject_id = %s", dataset)
    return [row[0] for row in versions], [row[0] for row in head]


@pytest.mark.parametrize(
    ("write", "written"),
    [(_write_version, ([_V1, _V1_NEXT], [])), (_advance_head, ([_V1], [_V1]))],
    ids=["write-version", "advance-head"],
)
def test_a_v1_write_waits_for_a_takedown_that_began_first_and_is_refused(
    store, jobs, buckets, monkeypatch, write, written
):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(dataset, _V1))
    set_blocks = dataset_blocks.set_blocks
    holds_lock, go_on = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        done = set_blocks(*args, **kwargs)
        holds_lock.set()
        assert go_on.wait(20)
        return done

    monkeypatch.setattr(takedown.dataset_blocks, "set_blocks", paused)
    refusals: list[SnapshotRevoked] = []

    def writing():
        try:
            write(store, dataset)
        except SnapshotRevoked as exc:
            refusals.append(exc)

    taking_down = BoundThread(target=_take_down, args=(store, buckets), daemon=True)
    writer = BoundThread(target=writing, daemon=True)
    taking_down.start()
    assert holds_lock.wait(20)
    writer.start()
    try:
        _await_lock_wait(writer)
    finally:
        go_on.set()
    for thread in (taking_down, writer):
        thread.join(30)

    # The refusal names the version taken down and quotes the reason, as a read of it does.
    (refused,) = refusals
    assert (refused.id, refused.content_version, refused.reason) == (
        dataset,
        _BASE,
        "licence withdrawn",
    )
    assert _v1_written(dataset) == ([_V1], [])

    with store.transaction() as tx:
        dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")
        (block,) = dataset_blocks.blocks_of(tx, dataset)
    with pytest.raises(SnapshotRevoked):
        write(store, dataset, read_at=block.lifted_at)
    start = LiveVersionRecordWriter(store=store).refuse_blocked(dataset)
    write(store, dataset, read_at=start.read_at)
    assert _v1_written(dataset) == written


@pytest.mark.parametrize("write", [_write_version, _advance_head])
def test_a_v1_write_gives_its_connection_back_when_a_takedown_is_long(store, monkeypatch, write):
    dataset = register_definition(build_deps(store))
    LiveVersionRecordWriter(store=store).record_version(_v1_record(dataset, _V1))
    monkeypatch.setattr(version_store, "WRITE_LOCK_WAIT", timedelta(milliseconds=200))
    with store.transaction() as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        with pytest.raises(DatasetsStoreUnavailable) as failed:
            write(store, dataset)
    assert not store_failure_is_permanent(failed.value.sqlstate)
    assert _v1_written(dataset) == ([_V1], [])

    write(store, dataset)


def test_a_blocked_dataset_keeps_the_v1_versions_that_stand(store, jobs, buckets):
    """A read can record a version again, or a new grouping of one that stands. Neither adds
    figures, so the block refuses only a new version and a grouping of a revoked one."""
    dataset = register_definition(build_deps(store))
    writer = LiveVersionRecordWriter(store=store)
    _publish(store, jobs, buckets, dataset, _BASE)
    writer.record_version(_v1_record(dataset, _V1))
    _take_down(store, buckets)

    assert writer.record_version(_v1_record(dataset, _V1)) is False
    assert writer.record_version(_v1_record(dataset, _V1_GROUPED, base=_V1)) is True
    with pytest.raises(SnapshotRevoked):
        writer.record_version(_v1_record(dataset, _V1_NEXT))
    _revoke(dataset, _V1)
    with pytest.raises(SnapshotRevoked) as refused:
        writer.record_version(_v1_record(dataset, _V1_NEXT, base=_V1))

    assert refused.value.content_version == _V1
    # A build of a blocked dataset is refused for the block. Once it is lifted, for the base.
    with store.transaction() as tx:
        dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")
    with pytest.raises(SnapshotRevoked) as refused:
        writer.write_version(VersionWrite(record=_v1_record(dataset, _V1_NEXT, base=_V1)))
    assert refused.value.content_version == _V1
    assert _v1_written(dataset) == ([_V1, _V1_GROUPED], [])


@pytest.mark.parametrize("binding", ["same", "alias", "posted", "map"])
def test_rows_of_a_withdrawn_version_are_refused_or_stored_revoked_with_no_block(store, binding):
    """The withdrawal names the v2 dataset's version by its id alone, as after a lift and the
    daily delete. Under each id of the dataset, a build of its rows is stored revoked, and any
    other write of them or of a new grouping of them is refused. Other rows, and equal rows of
    another dataset, are written as usual."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    subject = dataset if binding == "same" else register_definition(deps, window={"kind": "latest"})
    other = register_definition(deps, window={"kind": "range", "start_year": 2001})
    if binding in ("alias", "posted"):
        posted, served = (subject, dataset) if binding == "alias" else (dataset, subject)
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            posted,
            served,
        )
    elif binding == "map":
        _sql(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'spec_v1', 'single')",
            subject,
            dataset,
        )
    writer = LiveVersionRecordWriter(store=store)
    withdrawn = replace(_v1_record(subject, _V1), frame_sha256="a" * 64)
    writer.record_version(withdrawn)
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence')",
        base_version_id(dataset_id=dataset, rows_sha256="a" * 64),
    )

    grouping = _v1_record(subject, _V1_GROUPED, base=_V1)
    for write in (
        lambda: writer.record_version(replace(withdrawn, content_version=_V1_NEXT)),
        lambda: writer.record_version(grouping),
        lambda: writer.write_version(VersionWrite(record=grouping)),
    ):
        with pytest.raises(SnapshotRevoked) as error:
            write()
        assert error.value.reason == "licence"
    assert _v1_written(subject) == ([_V1], [])

    # A build stores such rows with their revocation, for the head to move to.
    built = writer.write_version(VersionWrite(record=replace(withdrawn, content_version=_V1_BUILT)))
    assert built.created
    assert built.state.revocation is not None
    assert built.state.revocation.reason == "licence"

    assert writer.record_version(
        replace(withdrawn, content_version=_V1_NEXT, frame_sha256="b" * 64)
    )
    assert writer.record_version(replace(withdrawn, subject_id=other))


@pytest.mark.parametrize("by", ["revocation", "alias", "map"])
def test_a_new_grouping_and_an_analysis_over_one_are_judged_by_the_same_base(store, by):
    """Revoking a grouping alone stops neither another grouping of its base nor an analysis over
    it. Withdrawing the base stops both, however the store knows that it is withdrawn."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    served = register_definition(deps, window={"kind": "latest"})
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(_v1_record(dataset, _V1))
    writer.record_version(_v1_record(dataset, _V1_GROUPED, base=_V1))

    def record_both(digit: str) -> list[str]:
        """Record a new grouping and a new analysis, and name those refused."""
        analysis = replace(
            _v1_record("ops_" + digit * 32, "ocv_" + digit * 32),
            facts=FrameLineage(input_content_versions=[_V1_GROUPED]),
        )
        refused = []
        for record in (_v1_record(dataset, "cv_" + digit * 32, base=_V1), analysis):
            try:
                writer.record_version(record)
            except SnapshotRevoked:
                refused.append(record.content_version[:3])
        return refused

    _revoke(dataset, _V1_GROUPED)
    assert record_both("a") == []
    if by == "revocation":
        _revoke(dataset, _V1)
    elif by == "alias":
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            dataset,
            served,
        )
        writer.record_version(_v1_record(served, _V1))
        _revoke(served, _V1)
    else:
        _sql(
            "INSERT INTO datasets.pinned_version_map "
            "(old_dataset, old_version, dataset_id, new_version, support) "
            "VALUES (%s, %s, %s, %s, 'single')",
            dataset,
            _V1,
            served,
            _BASE,
        )
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'ops', 'licence')",
            _BASE,
        )
    assert record_both("b") == ["cv_", "ocv"]


@pytest.mark.parametrize("row", ["stands", "gone"])
def test_a_takedown_revokes_the_api_versions_that_hold_its_rows(store, jobs, buckets, command, row):
    """No map row names them. The takedown finds them under each id of the dataset by their rows,
    with their groupings, and leaves other rows and equal rows of another dataset. With the
    version's row deleted before the run, a record's digest still makes the version's id."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    old = register_definition(deps, window={"kind": "latest"})
    posted = register_definition(deps, window={"kind": "range", "start_year": 2001})
    other = register_definition(deps, window={"kind": "range", "start_year": 2002})
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        old,
        dataset,
    )
    _sql(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        posted,
        old,
    )
    # The digest every version `_built` makes has.
    rows = "0" * 64
    minted = mint_content_version(frame_sha256=rows)
    version = base_version_id(dataset_id=dataset, rows_sha256=rows)
    writer = LiveVersionRecordWriter(store=store)
    twice = "cv_" + "7" * 32
    for record in (
        replace(_v1_record(old, minted), frame_sha256=rows),
        _v1_record(old, _V1_GROUPED, base=minted),
        _v1_record(old, twice, base=_V1_GROUPED),
        replace(_v1_record(posted, minted), frame_sha256=rows),
        replace(_v1_record(old, _V1_NEXT), frame_sha256="b" * 64),
        replace(_v1_record(other, minted), frame_sha256=rows),
    ):
        writer.record_version(record)
    # Records made before records had a digest. The id of the first settles it. Nothing settles the
    # second or what groups it.
    writer.record_version(_v1_record(dataset, minted))
    no_digest, its_grouping = "cv_" + "a" * 32, "cv_" + "b" * 32
    writer.record_version(_v1_record(old, no_digest))
    writer.record_version(_v1_record(old, its_grouping, base=no_digest))
    _count_rows()
    standing = {
        f"{old}@{min(_V1_GROUPED, twice)}": "not_searched:digest",
        f"{old}@{no_digest}": "not_compared:digest",
        f"{old}@{its_grouping}": "not_compared:base",
        f"{other}@{minted}": "same_rows",
    }
    held = {(old, minted), (old, _V1_GROUPED), (old, twice), (posted, minted), (dataset, minted)}
    _publish(store, jobs, buckets, dataset, version)
    if row == "gone":
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'ops', 'licence')",
            version,
        )
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            dataset,
            version,
        )
        _sql("UPDATE datasets.v2_dataset SET latest_version = NULL")
        _sql("DELETE FROM datasets.operation WHERE result_version = %s", version)
        _sql("DELETE FROM datasets.v2_version WHERE id = %s", version)
    named = sorted(f"{subject}@{each}" for subject, each in held)

    assert command(buckets, version, dry_run=True)[0] == 4
    status, lines = command(buckets, version, dry_run=True, accept_standing=list(standing))
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    assert (status, planned["would_revoke"]) == (4, named)
    assert planned["standing_versions"] == standing
    assert planned["versions_not_searched"] == {f"{old}@{min(_V1_GROUPED, twice)}": 2}
    assert (planned["versions_not_compared"], set(planned["standing_accepted"])) == (
        2,
        standing.keys() - {f"{other}@{minted}"},
    )
    assert planned["refused_in_v2"] == sorted(
        base_version_id(dataset_id=each, rows_sha256=rows) for each in (old, posted)
    )
    assert _sql("SELECT 1 FROM datasets.version_revocation") == []

    outcome = _take_down(store, buckets, version)

    assert sorted(f"{pair.subject_id}@{pair.content_version}" for pair in outcome.revoked) == named
    assert set(_sql("SELECT subject_id, content_version FROM datasets.version_revocation")) == held
    assert {each: how.relation for each, how in outcome.standing.items()} == standing

    # A version recorded since, as by an earlier image, is all that a repeated run revokes.
    late = "cv_" + "c" * 32
    _sql(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at, frame_sha256) "
        "VALUES (%s, 'spec', %s, 1, '{}', now(), %s)",
        old,
        late,
        rows,
    )
    status, lines = command(buckets, version, dry_run=True, accept_standing=list(standing))
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    assert (status, planned["would_revoke"], planned["would_block"]) == (4, [f"{old}@{late}"], [])
    for revoked in ([f"{old}@{late}"], []):
        status, lines = command(buckets, version, accept_standing=list(standing))
        taken = next(line for line in lines if line["event"] == "datasets_version_taken_down")
        assert (status, taken["revoked_pairs"], taken["withdrawn"]) == (4, revoked, [])
    # A run purges the edge copies of every version with the rows, one revoked before it included.
    with store.transaction() as tx:
        named = takedown_closure.version_references(tx, [version], linked=dataset_ids)
    assert {each[1] for each in named - {version}} == {each for _, each in held} | {late}


@pytest.mark.parametrize("source_corrected", [False, True], ids=["blocked", "source-corrected"])
def test_a_takedown_between_the_two_writes_of_an_api_build_revokes_its_version(
    store, jobs, buckets, source_corrected
):
    """The build has recorded its version and not yet moved the head. The takedown finds the version
    by its rows and revokes it, and the head write is refused."""
    dataset = register_definition(build_deps(store))
    # The digest every version `_built` makes has.
    rows = "0" * 64
    version = base_version_id(dataset_id=dataset, rows_sha256=rows)
    _publish(store, jobs, buckets, dataset, version)
    began = datetime.now(UTC)
    record = replace(_v1_record(dataset, _V1), frame_sha256=rows)
    written = LiveVersionRecordWriter(store=store).write_version(
        VersionWrite(record=record, read_at=began)
    )
    assert written.state.revocation is None

    outcome = _take_down(store, buckets, version, source_corrected=source_corrected)

    assert [pair[:2] for pair in outcome.revoked] == [(dataset, _V1)]
    assert _sql("SELECT subject_id, content_version FROM datasets.version_revocation") == [
        (dataset, _V1)
    ]
    with pytest.raises(SnapshotRevoked):
        _advance_head(store, dataset, read_at=began)
    assert _v1_written(dataset) == ([_V1], [])


@pytest.mark.parametrize("named", ["base", "grouping", "alias", "mapped"])
def test_a_takedown_of_an_api_version_closes_the_rows_of_its_dataset(
    store, buckets, command, named
):
    """No v2 version has the rows. Naming the version, a grouping of it, or the version under
    another id of the dataset revokes every version of the dataset with those rows and their
    groupings, and blocks the dataset. Other rows, and equal rows of another dataset, stay, each
    with the command that takes it down."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    posted = register_definition(deps, window={"kind": "latest"})
    other = register_definition(deps, window={"kind": "range", "start_year": 2001})
    if named == "mapped":
        _sql(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'spec_v1', 'single')",
            dataset,
            posted,
        )
    else:
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            posted,
            dataset,
        )
    rows = "a" * 64
    minted = mint_content_version(frame_sha256=rows)
    writer = LiveVersionRecordWriter(store=store)
    for record in (
        replace(_v1_record(dataset, minted), frame_sha256=rows),
        _v1_record(dataset, _V1_GROUPED, base=minted),
        replace(_v1_record(dataset, _V1_NEXT), frame_sha256="b" * 64),
        replace(_v1_record(other, minted), frame_sha256=rows),
    ):
        writer.record_version(record)
    _count_rows()
    # One object is this dataset's alone, another dataset's version links the second too, and an
    # export of that version, which has no link, needs the third. No version links the last.
    for digest, linked in (("c", [dataset]), ("d", [dataset, other]), ("e", [dataset]), ("f", [])):
        digest = "sha256:" + digest * 64
        _sql(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 1)",
            digest,
        )
        _sql(
            "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
            "VALUES (%s, 'pinned', 'p', %s)",
            digest,
            digest,
        )
        for subject in linked:
            _sql(
                "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                "artifact_digest, rendering_key, rendering, media_type) "
                "VALUES (%s, %s, %s, %s, '{}', 'application/json')",
                subject,
                minted,
                digest,
                digest,
            )
    for digest, removed in (("c", "now()"), ("e", "NULL")):
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at, removed_at) "
            f"VALUES ('export', %s, %s, %s, 'export', now(), {removed})",
            "sha256:" + digest * 64,
            other,
            minted,
        )
    with store.transaction() as tx:
        written = withdrawals.api_objects(
            tx, [(dataset, _V1_GROUPED)], digests=["sha256:" + "f" * 64]
        )
    assert written == {"gs://p/sha256:" + "f" * 64: False}
    argument = {
        "base": f"{dataset}@{minted}",
        "grouping": f"{dataset}@{_V1_GROUPED}",
        "alias": f"{posted}@{minted}",
        "mapped": f"{dataset}@{minted}",
    }[named]
    pairs = sorted([f"{dataset}@{minted}", f"{dataset}@{_V1_GROUPED}"])

    status, lines = command(buckets, argument, dry_run=True)

    planned = lines[-1]
    assert planned["standing_versions"] == {
        f"{other}@{minted}": "same_rows",
        f"{dataset}@{_V1_GROUPED}": "not_searched:digest",
    }
    assert (status, planned["would_revoke"], planned["would_block"]) == (4, pairs, [dataset])
    assert planned["base_version"] == f"{dataset}@{minted}"
    assert _sql("SELECT 1 FROM datasets.version_revocation") == []
    others = {
        (line["dataset"], line["other_version"]): line["command"].split()[3]
        for line in lines
        if line["event"] == "datasets_takedown_other_version"
    }
    assert others == {pair: "@".join(pair) for pair in [(dataset, _V1_NEXT), (other, minted)]}
    left = {
        line["linked_elsewhere"]: line["objects"]
        for line in lines
        if line["event"] == "datasets_takedown_files_left"
    }
    assert left == {
        False: ["gs://p/sha256:" + "c" * 64],
        True: ["gs://p/sha256:" + "d" * 64, "gs://p/sha256:" + "e" * 64],
    }

    status, lines = command(buckets, argument)

    taken = next(line for line in lines if line["event"] == "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"], taken["blocked_datasets"]) == (4, pairs, [dataset])
    assert _sql("SELECT dataset_id, version_id, set_by FROM datasets.dataset_block") == [
        (dataset, minted, "ops")
    ]
    v2_ids = sorted(
        base_version_id(dataset_id=each, rows_sha256=rows) for each in (dataset, posted)
    )
    assert planned["refused_in_v2"] == taken["withdrawn"] == v2_ids
    assert (taken["withdrawing"], taken["versions_not_compared"]) == ([], 0)
    # An answer computed from the grouping before the takedown is published after it.
    late = replace(
        _v1_record("ops_" + "e" * 32, "ocv_" + "e" * 32),
        facts=FrameLineage(input_content_versions=[_V1_GROUPED]),
    )
    with pytest.raises(SnapshotRevoked):
        writer.record_version(late)
    again = next(
        line
        for line in command(buckets, argument)[1]
        if line["event"] == "datasets_version_taken_down"
    )
    assert (again["revoked_pairs"], again["already_revoked"]) == ([], pairs)
    assert again["withdrawn"] == []


@pytest.mark.parametrize("digest", ["recorded", "none"])
def test_rows_taken_down_behind_api_are_refused_in_v2_after_the_lift(
    store, jobs, buckets, command, digest
):
    """The withdrawal names a v2 version that has no row. A record without a digest gives none, so
    the run names it and v2 builds the rows after the lift."""
    dataset = register_definition(build_deps(store))
    # The digest every version `_built` makes has.
    rows = "0" * 64
    old = mint_content_version(frame_sha256=rows)
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, old), frame_sha256=rows if digest == "recorded" else None)
    )
    status, lines = command(buckets, f"{dataset}@{old}")
    taken = next(line for line in lines if line["event"] == "datasets_version_taken_down")
    assert status == (0 if digest == "recorded" else 4)
    assert taken["base_rows_sha256"] == (rows if digest == "recorded" else None)
    with store.transaction() as tx:
        dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")

    version = base_version_id(dataset_id=dataset, rows_sha256=rows)
    built = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=version, read_at=datetime.now(UTC)),
        serving=None,
    )

    if digest == "none":
        assert isinstance(built, Published)
        return
    assert isinstance(built, Refused)
    assert (built.problem["status"], built.problem["code"]) == (410, "version_withdrawn")
    assert _sql("SELECT 1 FROM datasets.v2_version") == []


@pytest.mark.parametrize("alias", ["unbuilt", "stands"])
def test_rows_taken_down_in_v2_are_refused_under_each_id_of_the_dataset(
    store, jobs, buckets, command, alias
):
    """The run withdraws the id the rows would get under the dataset's other id, so v2 refuses them
    there after the lift. A version that stands under that id has files of its own, so it stays,
    named with the command that takes it down, and every run exits 4 until it is down."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    posted = register_definition(deps, window={"kind": "latest"})
    _sql(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        posted,
        dataset,
    )
    # The digest every version `_built` makes has.
    version, other = (
        base_version_id(dataset_id=each, rows_sha256="0" * 64) for each in (dataset, posted)
    )
    _publish(store, jobs, buckets, dataset, version)
    if alias == "stands":
        _publish(store, jobs, buckets, posted, other)
    refused, standing, left = (
        ([other], {}, 0) if alias == "unbuilt" else ([], {other: "same_rows"}, 4)
    )

    status, lines = command(buckets, version, dry_run=True)
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    assert (status, planned["refused_in_v2"]) == (left, refused)
    assert planned["standing_versions"] == standing
    assert _sql("SELECT 1 FROM datasets.withdrawal") == []
    status, lines = command(buckets, version)
    taken = next(line for line in lines if line["event"] == "datasets_version_taken_down")
    state = "unfinished" if left else "purged"
    assert (status, taken["state"], taken["standing_versions"]) == (left, state, standing)
    assert (taken["refused_in_v2"], taken["withdrawn"]) == (refused, [version])
    named = {
        line["other_version"]: line["command"].split()[3]
        for line in lines
        if line["event"] == "datasets_takedown_other_version"
    }
    assert named == ({other: other} if alias == "stands" else {})
    withdrawn = _sql("SELECT version_id FROM datasets.withdrawal ORDER BY version_id")
    assert withdrawn == [(each,) for each in sorted([version, *refused])]
    if alias == "stands":
        assert command(buckets, version)[0] == 4
        command(buckets, other)
        assert command(buckets, version)[0] == 0
        return

    with store.transaction() as tx:
        dataset_blocks.lift(tx, dataset, lifted_by="ops", reason="corrected")
    built = publish_registered(
        store,
        job=_claimed(jobs, posted),
        built=_built(posted, version_id=other, read_at=datetime.now(UTC)),
        serving=None,
    )
    assert isinstance(built, Refused)
    assert (built.problem["status"], built.problem["code"]) == (410, "version_withdrawn")


def test_a_takedown_of_an_api_version_that_v2_holds_names_the_v2_command(
    store, jobs, buckets, command
):
    """Its takedown closes the version derived from it too, and the `/api` run writes nothing."""
    deps = build_deps(store)
    dataset = register_definition(deps)
    derived = register_definition(deps, window={"kind": "latest"})
    # The digest every version `_built` makes has.
    rows = "0" * 64
    old = mint_content_version(frame_sha256=rows)
    held = base_version_id(dataset_id=dataset, rows_sha256=rows)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(dataset, old))
    _publish(store, jobs, buckets, dataset, held)
    _publish(store, jobs, buckets, derived, _DERIVED, inputs={"x": held})
    for dry_run in (True, False):
        status, lines = command(buckets, f"{dataset}@{old}", dry_run=dry_run)
        assert (status, [line["event"] for line in lines]) == (1, ["datasets_maintenance_failed"])
        assert [each.split()[3] for each in lines[0]["next"]] == [held]
    status, _ = command(buckets, f"{dataset}@{old}", replaced_by=held)
    assert status == 1
    for table in ("version_revocation", "dataset_block", "withdrawal"):
        assert _sql(f"SELECT 1 FROM datasets.{table}") == []

    command(buckets, held)
    withdrawn = {version for (version,) in _sql("SELECT version_id FROM datasets.withdrawal")}
    assert {held, _DERIVED} <= withdrawn
    assert _sql("SELECT subject_id, content_version FROM datasets.version_revocation") == [
        (dataset, old)
    ]


def test_an_analysis_closes_with_the_datasets_its_recipe_names(store, buckets, command):
    """Two datasets have equal rows, so one version id, and an analysis records its inputs by that
    id alone. After a takedown of one dataset, an analysis of the other stays and a new one is
    recorded. Any doubt about the dataset closes an analysis."""
    deps = build_deps(store)
    dataset, posted, mapped, other = (
        register_definition(deps, window=window)
        for window in (
            None,
            {"kind": "latest"},
            {"kind": "range", "start_year": 2001},
            {"kind": "range", "start_year": 2002},
        )
    )
    _sql(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        posted,
        dataset,
    )
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        dataset,
        mapped,
    )
    rows = "a" * 64
    minted = mint_content_version(frame_sha256=rows)
    writer = LiveVersionRecordWriter(store=store)
    for each in (dataset, other):
        writer.record_version(replace(_v1_record(each, minted), frame_sha256=rows))
        writer.record_version(_v1_record(each, _V1_GROUPED, base=minted))
    roots: dict[str, list[tuple[str, str]] | None] = {
        "other": [(other, minted)],
        "sum-of-other": [(other, _V1_GROUPED)],
        "own": [(dataset, minted)],
        "by-alias": [(posted, minted)],
        "by-v2-id": [(mapped, minted)],
        "sum-of-own": [(dataset, _V1_GROUPED)],
        "both": [(other, minted), (dataset, minted)],
        "no-recipe": None,
        "root-without-version": [(other, minted), (dataset, "")],
    }
    stay = {"other", "sum-of-other", "over-other"}

    def frame(name: str, age: str) -> tuple[str, str]:
        digest = hashlib.sha256(f"{name} {age}".encode()).hexdigest()[:32]
        return f"ops_{digest}", f"ocv_{digest}"

    def record(name: str, age: str, named: list[tuple[str, str]] | None) -> None:
        inputs = [minted] if named is None else [version for _, version in named if version]
        subject, version = frame(name, age)
        writer.record_version(
            replace(
                _v1_record(subject, version),
                facts=FrameLineage(input_content_versions=inputs),
                recipe_roots=tuple(named or ()),
            )
        )
        if named is not None:
            recipe = {
                "roots": [
                    {"dataset": {"spec_id": each, "content_version": at or None}}
                    for each, at in named
                ]
            }
            _sql(
                "INSERT INTO datasets.frame_recipe (subject_id, content_version, "
                "normal_form_hash, replay_key, recipe, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s::jsonb, now())",
                subject,
                version,
                version,
                version,
                json.dumps(recipe),
            )

    for name, named in roots.items():
        record(name, "stored", named)
    roots |= {"over-other": [frame("other", "stored")], "over-own": [frame("own", "stored")]}
    for name in ("over-other", "over-own"):
        record(name, "stored", roots[name])
    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)

    def standing() -> set[str]:
        states = {name: reader.read_version_state(*frame(name, "stored")) for name in roots}
        assert None not in states.values()
        return {name for name, state in states.items() if state and state.revocation is None}

    assert standing() == set(roots)

    assert command(buckets, f"{dataset}@{minted}", accept_standing=[other])[0] == 4

    assert standing() == stay
    recorded = set()
    for name, named in roots.items():
        try:
            record(name, "new", named)
        except SnapshotRevoked:
            continue
        recorded.add(name)
    assert recorded == stay
    with store.transaction() as tx:
        family = takedown_closure.api_family(tx, dataset, minted, linked=dataset_ids)
        assert family is not None
        computed, _ = ops_proofs.trace_frames(
            tx, {frame(name, "stored") for name in roots}, family.reached.references()
        )
    assert {name for name in roots if frame(name, "stored") in computed} == set(roots) - stay


def _revoke(dataset: str, version: str) -> None:
    _sql(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, revoked_at) "
        "VALUES (%s, %s, 'licence', now())",
        dataset,
        version,
    )


def test_a_v1_takedown_blocks_its_own_dataset_and_a_lift_by_the_v2_id_ends_it(store, lift):
    """Two v1 datasets have the same `cv_`. The takedown of one pair and of the version that
    groups it blocks that dataset alone, under its v1 id and the v2 id the id map gives it."""
    dataset = register_definition(build_deps(store))
    old_id, other = "spec_" + "7" * 32, "spec_" + "8" * 32
    writer = LiveVersionRecordWriter(store=store)
    for subject in (old_id, other):
        writer.record_version(_v1_record(subject, _V1))
    writer.record_version(_v1_record(old_id, _V1_GROUPED, base=_V1))
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        old_id,
        dataset,
    )
    pairs = [(old_id, _V1), (old_id, _V1_GROUPED)]

    with store.transaction() as tx:
        assert dataset_blocks.set_blocks(tx, pairs, set_by="ops", names={}) == []
        assert dataset_blocks.would_block(tx, pairs) == [old_id]
    for pair in [*pairs, (other, _V1)]:
        _revoke(*pair)
    with store.transaction() as tx:
        dataset_blocks.set_blocks(tx, [(other, _V1)], set_by="ops", names={})
        dataset_blocks.lift(tx, other, lifted_by="ops", reason="corrected")
        blocks = dataset_blocks.set_blocks(tx, pairs, set_by="ops", names={})
    with store.transaction() as tx:
        assert dataset_blocks.would_block(tx, pairs) == []
        assert dataset_blocks.blocked_datasets(tx, [old_id, other, dataset]) == {old_id, dataset}

    assert [(b.dataset_id, b.version_id, b.reason_code) for b in blocks] == [
        (*pair, "version_withdrawn") for pair in pairs
    ]
    for blocked in (old_id, dataset):
        with pytest.raises(SnapshotRevoked):
            _write_version(store, blocked)
    _write_version(store, other)

    status, line = lift(dataset, "--apply")

    assert status == 0
    assert sorted((b["dataset"], b["version"], b["next_build"]) for b in line["blocks"]) == [
        (*pair, "not_known") for pair in pairs
    ]
    _write_version(store, dataset)


def test_one_limit_covers_every_statement_of_a_takedown(store, monkeypatch):
    """Three waits that each end inside the limit pass it together, so a takedown cannot hold
    the v1 writes back for as long as its locks add up to."""
    clock = [0.0]
    monkeypatch.setattr(v2_versions, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with store.transaction() as tx:
        limited = v2_versions.TimeLimited(tx, timedelta(seconds=25))
        for now, left in ((0.0, "25s"), (10.0, "15s"), (20.0, "5s")):
            clock[0] = now
            row = limited.fetch_one("SELECT current_setting('statement_timeout') AS timeout")
            assert row == {"timeout": left}
        clock[0] = 30.0
        with pytest.raises(v2_versions.TimeLimitPassed):
            limited.execute("SELECT 1")
