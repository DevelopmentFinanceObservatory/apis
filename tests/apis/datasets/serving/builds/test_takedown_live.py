"""Taking a v2 version down (`builds.takedown`) and what publication does with a withdrawn
`cv_` (`builds.publication`), against a migrated Postgres clone with both buckets in
directories."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds import publication
from dfo_apis.datasets.serving.builds.publication import Published, Refused, publish_version
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from tests.apis.datasets.serving.builds._support import (
    DirectoryObjects,
    build_deps,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import _built, _claimed, _dataset, _sql
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_BASE = "cv_" + "a" * 32
_DERIVED = "cv_" + "b" * 32
_TWICE_DERIVED = "cv_" + "c" * 32
_REPLACEMENT = "cv_" + "d" * 32
# How long a test lets a blocked transaction sit before it releases the one holding the lock.
_BLOCKED = 0.5


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def jobs(store) -> LiveJobStore:
    return LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)


@pytest.fixture
def buckets(tmp_path: Path) -> dict[Tier, DirectoryObjects]:
    return {tier: DirectoryObjects(tmp_path / tier.value) for tier in Tier}


def _publish(store, jobs, buckets, dataset: str, version_id: str, **fields) -> Published:
    """Publish `version_id` with one CSV in both buckets, plus a losing attempt's object in the
    working bucket."""
    name = f"{version_id}/job.1/data.csv"
    for bucket in buckets.values():
        with bucket.create(name, content_type="text/csv") as sink:
            sink.write(b"x")
    with buckets[Tier.working].create(f"{version_id}/job.0/data.csv", content_type="") as sink:
        sink.write(b"y")
    outcome = publish_version(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            version_id=version_id,
            read_at=datetime.now(UTC),
            files={"csv": RecordedFile(object_name=name, bytes=1, sha256="0")},
            **fields,
        ),
        release_revision=None,
    )
    assert isinstance(outcome, Published) and outcome.latest
    return outcome


def _withdrawals() -> list[tuple]:
    return _sql(
        "SELECT version_id, withdrawn_by, reason, replaced_by, withdrawn_at "
        "FROM datasets.withdrawal ORDER BY version_id"
    )


def _take_down(store, buckets, version_id: str = _BASE, **options):
    return take_down(
        store,
        buckets,
        version_id=version_id,
        reason="licence withdrawn",
        withdrawn_by="ops",
        **options,
    )


def test_a_takedown_withdraws_the_derived_chain_deletes_its_objects_and_marks_stale(
    store, jobs, buckets
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    _publish(store, jobs, buckets, derived_dataset, _DERIVED, inputs={"x": _BASE})
    # A version derived from the derived one, which is not its dataset's latest.
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs) SELECT %s, dataset_id, built_at, "
        "read_at - interval '1 hour', release, release_read_at - interval '1 hour', facts, "
        "'{}', %s::jsonb FROM datasets.v2_version WHERE id = %s",
        _TWICE_DERIVED,
        '{"y": "' + _DERIVED + '"}',
        _DERIVED,
    )
    unrelated = "cv_" + "e" * 32
    with buckets[Tier.working].create(f"{unrelated}/job.1/data.csv", content_type="") as sink:
        sink.write(b"z")

    outcome = _take_down(store, buckets, replaced_by=_REPLACEMENT)

    assert outcome.withdrawn == [_BASE, _DERIVED, _TWICE_DERIVED]
    assert sorted(outcome.stale) == sorted([base_dataset, derived_dataset])
    assert outcome.failed_deletes == []
    assert [row[:4] for row in _withdrawals()] == [
        (_BASE, "ops", "licence withdrawn", _REPLACEMENT),
        (_DERIVED, "ops", "licence withdrawn", None),
        (_TWICE_DERIVED, "ops", "licence withdrawn", None),
    ]
    assert buckets[Tier.working].names() == [f"{unrelated}/job.1/data.csv"]
    assert buckets[Tier.pinned].names() == []
    for dataset, latest in ((base_dataset, _BASE), (derived_dataset, _DERIVED)):
        head = _dataset(store, dataset)
        assert head.stale_at is not None
        assert head.latest_version == latest


def test_a_second_takedown_changes_nothing(store, jobs, buckets):
    deps = build_deps(store)
    dataset = register_definition(deps)
    _publish(store, jobs, buckets, dataset, _BASE)
    _take_down(store, buckets)
    withdrawals = _withdrawals()
    # The dataset's next build cleared the mark; a repeat must not set it again.
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL")

    again = _take_down(store, buckets, replaced_by=_REPLACEMENT)

    assert (again.withdrawn, again.already, again.stale) == ([], [_BASE], [])
    assert (again.deleted, again.failed_deletes) == ([], [])
    assert _withdrawals() == withdrawals
    assert _dataset(store, dataset).stale_at is None


def test_a_derived_publication_holding_the_input_lock_first_ends_withdrawn(
    store, jobs, buckets, monkeypatch
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    locked, release = threading.Event(), threading.Event()
    moved = publication._release_moved

    def paused(sources, release_revision):
        # Inside the publication transaction, after the input lock and the version row.
        locked.set()
        assert release.wait(10)
        return moved(sources, release_revision)

    monkeypatch.setattr(publication, "_release_moved", paused)
    published: list[object] = []
    publishing = threading.Thread(
        target=lambda: published.append(
            publish_version(
                store,
                job=_claimed(jobs, derived_dataset),
                built=_built(
                    derived_dataset,
                    version_id=_DERIVED,
                    read_at=datetime.now(UTC),
                    inputs={"x": _BASE},
                ),
                release_revision=None,
            )
        )
    )
    publishing.start()
    assert locked.wait(10)
    outcomes: list[object] = []
    taking_down = threading.Thread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    time.sleep(_BLOCKED)
    release.set()
    publishing.join(10)
    taking_down.join(10)

    assert isinstance(published[0], Published)
    assert [row[0] for row in _withdrawals()] == [_BASE, _DERIVED]


def test_a_derived_publication_after_the_takedown_locked_its_input_is_refused(
    store, jobs, buckets, monkeypatch
):
    deps = build_deps(store)
    base_dataset = register_definition(deps)
    derived_dataset = register_definition(deps, window={"kind": "latest"})
    _publish(store, jobs, buckets, base_dataset, _BASE)
    job = _claimed(jobs, derived_dataset)
    locked, release = threading.Event(), threading.Event()
    mark = v2.mark_stale_where_latest

    def paused(tx, version_id):
        # Inside the takedown's transaction, after the row lock and the withdrawal row.
        locked.set()
        assert release.wait(10)
        return mark(tx, version_id)

    monkeypatch.setattr(v2, "mark_stale_where_latest", paused)
    outcomes: list[object] = []
    taking_down = threading.Thread(target=lambda: outcomes.append(_take_down(store, buckets)))
    taking_down.start()
    assert locked.wait(10)
    published: list[object] = []
    publishing = threading.Thread(
        target=lambda: published.append(
            publish_version(
                store,
                job=job,
                built=_built(
                    derived_dataset,
                    version_id=_DERIVED,
                    read_at=datetime.now(UTC),
                    inputs={"x": _BASE},
                ),
                release_revision=None,
            )
        )
    )
    publishing.start()
    time.sleep(_BLOCKED)
    release.set()
    taking_down.join(10)
    publishing.join(10)

    assert isinstance(published[0], Refused)
    assert published[0].problem["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE id = %s", _DERIVED) == [(0,)]
    assert [row[0] for row in _withdrawals()] == [_BASE]


def test_a_refused_latest_build_of_a_withdrawn_cv_counts_as_the_check(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _sql("UPDATE datasets.v2_dataset SET checked_at = now() - interval '1 day'")
    before = _dataset(store, dataset)
    _take_down(store, buckets)

    outcome = publish_version(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC)),
        release_revision=None,
    )

    assert isinstance(outcome, Refused)
    after = _dataset(store, dataset)
    assert after.stale_at is None
    assert before.checked_at is not None and after.checked_at is not None
    assert after.checked_at > before.checked_at
    assert after.latest_version == _BASE


def test_a_replaced_cv_names_its_replacement_as_next(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    _publish(store, jobs, buckets, dataset, _BASE)
    _take_down(store, buckets, replaced_by=_REPLACEMENT)

    outcome = publish_version(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=datetime.now(UTC)),
        release_revision=None,
    )

    assert isinstance(outcome, Refused)
    assert outcome.problem["code"] == "version_replaced"
    assert outcome.problem["next"] == [
        {
            "tool": "get_data",
            "method": "GET",
            "href": f"/v2/datasets/{dataset}/versions/{_REPLACEMENT}",
        }
    ]


def test_a_rebuild_of_an_expired_version_records_the_new_release_and_reads(store, jobs, buckets):
    dataset = register_definition(build_deps(store))
    first_read = datetime.now(UTC) - timedelta(days=40)
    publish_version(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, version_id=_BASE, read_at=first_read),
        release_revision=None,
    )
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day'")
    second_read = datetime.now(UTC)

    outcome = publish_version(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            version_id=_BASE,
            read_at=second_read,
            release="e" * 64,
            release_read_at=second_read - timedelta(minutes=5),
        ),
        release_revision=None,
    )

    assert isinstance(outcome, Published) and outcome.refreshed
    with store.transaction() as tx:
        version = v2.get_version(tx, _BASE)
    assert version is not None
    assert (version.release, version.release_read_at, version.read_at) == (
        "e" * 64,
        second_read - timedelta(minutes=5),
        second_read,
    )
