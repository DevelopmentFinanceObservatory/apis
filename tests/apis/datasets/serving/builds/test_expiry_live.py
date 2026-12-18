"""The daily delete of v2 retention (`builds.expiry`): the two passes over expired pinned
objects, and the delete of unused definitions, against a migrated Postgres clone with both
buckets in directories."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from google.api_core.exceptions import ServiceUnavailable

from dfo_apis.datasets.serving.builds import expiry, keeping
from dfo_apis.datasets.serving.builds.files import attempt_names
from dfo_apis.datasets.serving.builds.keeping import Holder, VersionExpired
from dfo_apis.datasets.serving.builds.takedown import reconcile_withdrawn, take_down
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.maintenance import upkeep
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    confirm_definitions,
    write_definition_rows,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.registry import store_v2_definition
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.known import KnownDataset, known_definition
from dfo_apis.v2.problems import ProblemError
from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects
from tests.apis.datasets.serving.builds.test_build_live import _claimed
from tests.apis.datasets.serving.builds.test_keeping_live import (
    _DATASET,
    _HOLDER,
    _VERSION,
    _HookedCopies,
    _publish,
    _read,
    _rebuild,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _enable_v2_identity

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def working(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "working")


@pytest.fixture
def copies(working: DirectoryObjects, tmp_path: Path) -> DirectoryCopies:
    return DirectoryCopies(working, tmp_path / "pinned")


def _sql(statement: str, *params: object) -> list[tuple]:
    connection = connect_live()
    try:
        cursor = connection.cursor()
        cursor.execute(statement, params)
        rows = cursor.fetchall() if cursor.description else []
        connection.commit()
        return [tuple(row) for row in rows]
    finally:
        connection.close()


def _expire(version_id: str = _VERSION) -> None:
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
        version_id,
    )


def _age_mark(version_id: str = _VERSION) -> None:
    """Move the version's mark back past `DELETE_AFTER_MARK`, as a day passing does."""
    _sql(
        "UPDATE datasets.v2_version SET delete_marked_at = now() - interval '25 hours' "
        "WHERE id = %s",
        version_id,
    )


def _pinned(copies: DirectoryCopies) -> list[str]:
    return copies.target.names()


def _kept_and_released(store, working, copies) -> v2.Version:
    """Publish the version, keep it, release it and let it expire: its pinned copies are what
    nothing keeps."""
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    _expire()
    version, _ = _read(store)
    return version


def test_a_mark_then_a_delete_a_day_later_removes_the_pinned_objects(store, working, copies):
    version = _kept_and_released(store, working, copies)
    pinned = _pinned(copies)
    assert pinned == sorted(f.object_name for f in version.files.values())

    assert upkeep.run_v2_retention(store=store) == 0
    marked, _ = _read(store)
    early = expiry.delete_marked(store, copies.target)

    assert marked.delete_marked_at is not None
    assert early == expiry.PinnedDeletes()
    assert _pinned(copies) == pinned

    _age_mark()
    late = expiry.delete_marked(store, copies.target)

    deleted, _ = _read(store)
    assert late.versions == [_VERSION]
    assert late.objects == pinned
    assert late.failed == []
    assert _pinned(copies) == []
    assert working.names() == pinned
    assert (deleted.kept_at, deleted.delete_marked_at) == (None, None)
    assert deleted.released_at == version.released_at
    # A keep after the delete finds the version expired.
    with pytest.raises(VersionExpired):
        keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    assert expiry.delete_marked(store, copies.target) == expiry.PinnedDeletes()


class _FailingSecondDelete:
    """The pinned bucket, whose second object delete fails as a Cloud Storage error does."""

    def __init__(self, inner: DirectoryObjects) -> None:
        self._inner = inner
        self.deletes = 0

    def names(self, prefix: str = "") -> list[str]:
        return self._inner.names(prefix)

    def delete(self, object_name: str) -> bool:
        self.deletes += 1
        if self.deletes == 2:
            raise ServiceUnavailable("pinned delete failed")
        return self._inner.delete(object_name)


def test_a_delete_that_fails_part_way_leaves_an_unkept_marked_row_the_next_run_finishes(
    store, working, copies
):
    """The delete clears `kept_at` in a transaction that commits before its first object
    delete, so a run that stops part way never leaves a kept row over missing objects."""
    _kept_and_released(store, working, copies)
    assert expiry.mark_expired(store) == 1
    _age_mark()
    pinned = _pinned(copies)

    failed = expiry.delete_marked(store, _FailingSecondDelete(copies.target))

    stopped, _ = _read(store)
    assert failed.versions == [] and len(failed.failed) == 1
    assert (stopped.kept_at, stopped.delete_marked_at is not None) == (None, True)
    assert 0 < len(_pinned(copies)) < len(pinned)

    finished = expiry.delete_marked(store, copies.target)

    deleted, _ = _read(store)
    assert finished.versions == [_VERSION]
    assert _pinned(copies) == []
    assert (deleted.kept_at, deleted.delete_marked_at) == (None, None)


def test_a_takedown_after_the_mark_voids_it_and_the_delete_leaves_the_tombstones(
    store, working, copies
):
    _kept_and_released(store, working, copies)
    assert expiry.mark_expired(store) == 1
    pinned = _pinned(copies)
    buckets = {Tier.working: working, Tier.pinned: copies.target}
    take_down(store, buckets, version_id=_VERSION, reason="licence", withdrawn_by="ops")
    _age_mark()

    outcome = expiry.delete_marked(store, copies.target)
    recheck = reconcile_withdrawn(store, buckets, tombstone=False, verified_by="recover")

    assert outcome == expiry.PinnedDeletes()
    assert _pinned(copies) == pinned
    assert all(copies.target.is_tombstone(name) for name in pinned)
    assert (recheck.late, recheck.found, recheck.unpurged) == ([], [], [])


def test_a_keep_between_the_passes_clears_the_mark_and_the_delete_leaves_it(store, working, copies):
    _kept_and_released(store, working, copies)
    assert expiry.mark_expired(store) == 1
    _age_mark()
    # A rebuild returns the expired version with new working files and keeps the mark, then a
    # keep copies the new files while a delete runs.
    files = _rebuild(store, working)
    during: list[expiry.PinnedDeletes] = []

    def delete() -> None:
        during.append(expiry.delete_marked(store, copies.target))

    keeping.keep(store, _HookedCopies(copies, delete), version_id=_VERSION, holder=_HOLDER)
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)

    kept, _ = _read(store)
    after = expiry.delete_marked(store, copies.target, marked_before=timedelta(0))

    assert during == [expiry.PinnedDeletes()]
    assert kept.delete_marked_at is None
    assert kept.kept_at is not None and kept.expires_at is not None
    assert after == expiry.PinnedDeletes()
    assert {f.object_name for f in files.values()} <= set(_pinned(copies))


def test_a_rebuild_of_an_expired_kept_version_marks_the_old_copies_for_the_delete(
    store, working, copies
):
    old = _kept_and_released(store, working, copies)
    files = _rebuild(store, working)

    rebuilt, _ = _read(store)
    assert rebuilt.kept_at is None
    assert rebuilt.delete_marked_at is not None
    _age_mark()
    outcome = expiry.delete_marked(store, copies.target)

    assert outcome.objects == sorted(f.object_name for f in old.files.values())
    assert _pinned(copies) == []
    assert {f.object_name for f in files.values()} <= set(working.names())


def test_the_mark_skips_a_version_something_keeps(store, working, copies):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    keeping.keep(store, copies, version_id=_VERSION, holder=Holder(kind="component", id="b"))
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    # Still held by `b`, and given a past expiry so only the hold stops the mark.
    _expire()
    held = expiry.mark_expired(store)
    keeping.release(store, version_id=_VERSION, holder=Holder(kind="component", id="b"))
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence')",
        _VERSION,
    )
    withdrawn = expiry.mark_expired(store)

    assert (held, withdrawn) == (0, 0)
    assert _sql("SELECT delete_marked_at FROM datasets.v2_version") == [(None,)]


def test_the_mark_skips_a_version_whose_hold_is_being_inserted(store, working, copies):
    _kept_and_released(store, working, copies)
    inserting = connect_live()
    try:
        cursor = inserting.cursor()
        # An uncommitted hold, which this transaction's foreign key check holds `KEY SHARE` on
        # the version for, and which the mark's snapshot cannot see.
        cursor.execute(
            "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
            "VALUES (%s, 'component', 'cmp_new')",
            (_VERSION,),
        )
        with store.transaction() as tx:
            marked = v2.mark_expired_kept(tx, limit=10)
        inserting.commit()
    finally:
        inserting.close()

    assert marked == []
    assert _sql("SELECT delete_marked_at FROM datasets.v2_version") == [(None,)]


def test_the_mark_skips_an_unexpired_or_never_kept_version(store, working):
    _publish(store, working)
    unexpired = expiry.mark_expired(store)
    _expire()
    never_kept = expiry.mark_expired(store)

    assert (unexpired, never_kept) == (0, 0)


def test_the_retention_sweep_deletes_the_registrations_no_writer_needs(store, working, copies):
    _publish(store, working)
    jobs = LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)
    running = _claimed(jobs, _DATASET)
    ended = _claimed(jobs, _DATASET, build_rule="r2")
    jobs.fail(ended.id, attempt=ended.attempt_count, problem=_FAILED)
    orphan, writing, withdrawn, derived, young, aged, pinned = (_cv(9, n) for n in range(7))
    registered = [
        (orphan, ended, (f"{orphan}/kept/data.csv",), ()),
        (writing, running, (), ()),
        (withdrawn, ended, (), ()),
        (derived, ended, (), (withdrawn,)),
        (_VERSION, ended, (), ()),
        # Finished, unpublished derived attempts of the published version.
        (young, ended, (), (_VERSION,)),
        (aged, ended, (), (_VERSION,)),
    ]
    with store.transaction() as tx:
        for version_id, job, extra, inputs in registered:
            names = attempt_names(version_id=version_id, job_id=job.id, attempt=job.attempt_count)
            assert write_grants.register(tx, version_id, "working", [*names, *extra], inputs)
        # A kept file's name in the pinned bucket, which has no age rule.
        assert write_grants.register(tx, pinned, "pinned", [f"{pinned}/kept/data.csv"])
    young_names = attempt_names(version_id=young, job_id=ended.id, attempt=ended.attempt_count)
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence')",
        withdrawn,
    )
    # Every registration but the young attempt's is past the working bucket's lifecycle age.
    past = expiry.WORKING_LIFECYCLE_AGE + timedelta(hours=1)
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - %s::interval "
        "WHERE version_id <> %s",
        past,
        young,
    )
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - %s::interval "
        "WHERE version_id = %s",
        expiry.WORKING_LIFECYCLE_AGE - timedelta(days=1),
        young,
    )

    assert upkeep.run_v2_retention(store=store) == 0

    assert _sql("SELECT DISTINCT version_id FROM datasets.version_write ORDER BY 1") == [
        (version_id,)
        for version_id in sorted([writing, withdrawn, derived, young, pinned, _VERSION])
    ]

    buckets = {Tier.working: working, Tier.pinned: copies.target}
    take_down(store, buckets, version_id=_VERSION, reason="licence", withdrawn_by="ops")

    assert all(working.is_tombstone(name) for name in young_names)


# Definitions


_T_OLD = "13 months"


_FAILED = {"code": "internal_error", "action": "retry", "detail": "The build failed."}


def _cv(dataset: int, n: int) -> str:
    return f"cv_{dataset:016x}{n:016x}"


def _spec(n: int) -> str:
    return f"spec_{n:032x}"


def _define(
    store: LiveDatasetStore, n: int, *, last_used: str = _T_OLD, versions: int = 1, **fields
) -> str:
    """Register dataset `n` at identity version 2 with a dataset row last used `last_used` ago
    and `versions` expired, unkept versions, each with a source row and a released hold, the
    first carrying `fields`."""
    dataset_id = _spec(n)
    now = datetime.now(UTC)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, '2', %s, '')",
            (dataset_id, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=dataset_id, identity_version="2")
        for i in range(versions):
            built = now - timedelta(days=400)
            version = v2.Version(
                version_id=_cv(n, i),
                dataset_id=dataset_id,
                built_at=built,
                read_at=built,
                release="0" * 64,
                release_read_at=built,
                facts={},
                files={},
                **{"expires_at": now - timedelta(days=370), **(fields if i == 0 else {})},
            )
            v2.insert_version(tx, version)
            v2.record_version_sources(
                tx, version.version_id, [v2.VersionSource("OECD_DAC2A", "r1", "release")]
            )
            v2.insert_hold(
                tx, version_id=version.version_id, holder_kind="component", holder_id="cmp_x"
            )
            v2.release_hold(
                tx, version_id=version.version_id, holder_kind="component", holder_id="cmp_x"
            )
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s, "
            "last_used_at = now() - %s::interval WHERE dataset_id = %s",
            (_cv(n, 0), last_used, dataset_id),
        )
    return dataset_id


def _left() -> dict[str, int]:
    """Each dataset row left, with how many version rows it has."""
    return dict(
        _sql(
            "SELECT d.dataset_id, count(v.id)::int FROM datasets.v2_dataset d "
            "LEFT JOIN datasets.v2_version v ON v.dataset_id = d.dataset_id GROUP BY d.dataset_id"
        )
    )


def test_an_unused_definition_goes_with_its_versions_and_a_kept_one_stays(store):
    unused = _define(store, 1, versions=2)
    # A withdrawn version keeps nothing, kept and held as it was.
    withdrawn = _define(store, 2, kept_at=datetime.now(UTC))
    _sql(
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
        "VALUES (%s, 'component', 'cmp_live')",
        _cv(2, 0),
    )
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence')",
        _cv(2, 0),
    )
    cited = _define(store, 3, cited_at=datetime.now(UTC), expires_at=None)
    held = _define(store, 4)
    _sql(
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
        "VALUES (%s, 'component', 'cmp_live')",
        _cv(4, 0),
    )
    kept = _define(store, 5, kept_at=datetime.now(UTC))
    marked = _define(store, 6, delete_marked_at=datetime.now(UTC))
    # Used 12 months and 12 hours ago: inside the year and the day the throttle adds.
    recent = _define(store, 7, last_used="12 months 12 hours")
    answered = _define(store, 8)
    mapped = _define(store, 9)
    pinned_map = _define(store, 10)
    with store.transaction() as tx:
        write_definition_rows(
            tx, {answered: DefinitionRow(identity_version=2, definition={"a": 1})}
        )
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'spec_v1', 'single')",
            (_spec(99), mapped),
        )
        tx.execute(
            "INSERT INTO datasets.pinned_version_map "
            "(old_dataset, old_version, dataset_id, new_version, support) "
            "VALUES (%s, %s, %s, %s, 'rows_equal')",
            (_spec(98), "cv_" + "9" * 32, pinned_map, _cv(10, 0)),
        )
        tx.execute(
            "INSERT INTO datasets.memo (key_hash, kind, payload, datasets, versions_hash, "
            "expires_at) VALUES ('spec_gone', 'definition', '\\x7b7d', '{}', '', now())"
        )

    assert upkeep.run_v2_retention(store=store) == 0

    assert _left() == {
        cited: 1,
        held: 1,
        kept: 1,
        marked: 1,
        recent: 1,
        answered: 1,
        mapped: 1,
        pinned_map: 1,
    }
    gone = (_cv(1, 0), _cv(1, 1), _cv(2, 0))
    for table in ("hold", "version_source"):
        assert _sql(f"SELECT 1 FROM datasets.{table} WHERE version_id = ANY(%s)", list(gone)) == []
    # The registry rows and the withdrawal stay.
    assert _sql(
        "SELECT count(*) FROM datasets.spec_registry WHERE spec_id IN (%s, %s)", unused, withdrawn
    ) == [(2,)]
    assert _sql("SELECT version_id FROM datasets.withdrawal") == [(_cv(2, 0),)]
    assert _sql("SELECT key_hash FROM datasets.memo") == [(answered,)]
    assert expiry.delete_unused_definitions(store) == expiry.DefinitionsDeleted(0, 0, 0)


def test_an_input_of_a_live_derived_definition_stays_until_the_derived_one_goes(
    store, monkeypatch, request
):
    _enable_v2_identity(monkeypatch, request)
    named = _define(store, 1, last_used="14 months")
    fixed = _define(store, 2, last_used="14 months")
    derived, canonical = prepare_definition(
        {
            "identity_version": 2,
            "inputs": {"a": named, "b": {"dataset": fixed, "version": _cv(2, 0)}},
            "steps": [{"as": "top", "op": "rank", "input": "a", "by": "value"}],
        },
        rules=identity_runtime.enabled_rules(),
    )
    with store.transaction() as tx:
        store_v2_definition(tx, dataset_id=derived, canonical=canonical, schema_version=1)

    # Storing the derived definition is a use of its inputs.
    renewed = _sql(
        "SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id IN (%s, %s) "
        "AND last_used_at > now() - interval '1 minute'",
        named,
        fixed,
    )
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months' "
        "WHERE dataset_id IN (%s, %s)",
        named,
        fixed,
    )
    live = expiry.delete_unused_definitions(store)
    left_live = _left()
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '13 months' "
        "WHERE dataset_id = %s",
        derived,
    )
    # The derived definition goes first, and its inputs are listed again after it.
    unused = expiry.delete_unused_definitions(store)

    assert renewed == [(2,)]
    assert live.definitions == 0
    assert left_live == {named: 1, fixed: 1, derived: 0}
    assert unused == expiry.DefinitionsDeleted(definitions=3, versions=2, definition_rows=0)
    assert _left() == {}


def _derive_from(store: LiveDatasetStore, version_id: str, *, of: str) -> str:
    """Store a derived definition with the fixed input `version_id` of the dataset `of`, insert
    its version `cv_` derived from that input, and return the version's id."""
    dataset_id, canonical = prepare_definition(
        {
            "identity_version": 2,
            "inputs": {"a": {"dataset": of, "version": version_id}},
            "steps": [{"as": "top", "op": "rank", "input": "a", "by": "value"}],
        },
        rules=identity_runtime.enabled_rules(),
    )
    derived = "cv_" + dataset_id[-32:]
    now = datetime.now(UTC)
    with store.transaction() as tx:
        store_v2_definition(tx, dataset_id=dataset_id, canonical=canonical, schema_version=1)
        v2.insert_version(
            tx,
            v2.Version(
                version_id=derived,
                dataset_id=dataset_id,
                built_at=now,
                read_at=now,
                release="0" * 64,
                release_read_at=now,
                facts={},
                files={},
                inputs={"a": version_id},
                expires_at=now - timedelta(days=370),
            ),
        )
    return derived


def _withdraw_closure(root: str, *derived: str) -> None:
    """The withdrawal rows the takedown of `root` writes: its own, and an inherited one of each
    version derived from it."""
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence')",
        root,
    )
    for version_id in derived:
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, %s, 'licence')",
            version_id,
            f"lineage:{root}",
        )


def test_the_daily_delete_leaves_a_withdrawn_chain_read_as_withdrawn(store, monkeypatch, request):
    """Every version derived from a withdrawn one has its own withdrawal row, so the daily
    delete reads no lineage, and a live derived definition keeps the rows below it."""
    _enable_v2_identity(monkeypatch, request)
    root = _define(store, 1, last_used="14 months")
    middle = _derive_from(store, _cv(1, 0), of=root)
    with store.transaction() as tx:
        middle_dataset = v2.get_version(tx, middle)
    assert middle_dataset is not None
    top = _derive_from(store, middle, of=middle_dataset.dataset_id)
    _withdraw_closure(_cv(1, 0), middle, top)
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months' "
        "WHERE dataset_id IN (%s, %s)",
        root,
        middle_dataset.dataset_id,
    )

    deleted = expiry.delete_unused_definitions(store)

    assert deleted.definitions == 0
    with store.transaction() as tx:
        assert v2.get_version(tx, middle) is not None
        withdrawal = v2.get_withdrawal(tx, top)
    assert withdrawal is not None
    assert (withdrawal.version_id, withdrawal.inherited_from, withdrawal.replaced_by) == (
        top,
        _cv(1, 0),
        None,
    )


def test_the_daily_delete_of_a_withdrawn_kept_version_leaves_its_withdrawal(
    store, monkeypatch, request
):
    """A kept version that inherits its input's withdrawal is withdrawn by its own row, which
    outlives the version row the daily delete removes."""
    _enable_v2_identity(monkeypatch, request)
    root = _define(store, 1, last_used="14 months")
    derived = _derive_from(store, _cv(1, 0), of=root)
    _sql("UPDATE datasets.v2_version SET kept_at = now() WHERE id = %s", derived)
    _withdraw_closure(_cv(1, 0), derived)
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months' "
        "WHERE dataset_id <> %s",
        root,
    )

    expiry.delete_unused_definitions(store)

    with store.transaction() as tx:
        assert v2.get_version(tx, derived) is None
        withdrawal = v2.get_withdrawal(tx, derived)
    assert withdrawal is not None and withdrawal.inherited_from == _cv(1, 0)


def test_a_deleted_definition_answers_dataset_unknown(store):
    dataset_id = _define(store, 1)
    with store.transaction() as tx:
        before = known_definition(tx, dataset_id)

    deleted = expiry.delete_unused_definitions(store)

    assert before.dataset == KnownDataset(id=dataset_id, identity_version="2")
    assert before.registered
    assert deleted == expiry.DefinitionsDeleted(definitions=1, versions=1, definition_rows=0)
    with pytest.raises(ProblemError) as raised, store.transaction() as tx:
        known_definition(tx, dataset_id)
    assert raised.value.code == "dataset_unknown"


def test_a_version_request_moves_last_used_at_once_a_day(store):
    dataset_id = _define(store, 1, last_used="2 days")
    with store.transaction() as tx:
        first = v2.touch_dataset(tx, dataset_id, throttle=expiry.LAST_USED_THROTTLE)
        used = v2.get_dataset(tx, dataset_id)
    with store.transaction() as tx:
        second = v2.touch_dataset(tx, dataset_id, throttle=expiry.LAST_USED_THROTTLE)
        again = v2.get_dataset(tx, dataset_id)

    assert (first, second) == (True, False)
    assert used is not None and again is not None
    assert again.last_used_at == used.last_used_at
    assert datetime.now(UTC) - used.last_used_at < timedelta(minutes=1)


def test_an_answer_naming_an_aged_definition_keeps_it_another_year(store):
    """An answer naming a registered dataset it did not mint is a use: the confirm moves the
    dataset's `last_used_at` to now, so the daily delete leaves it and route 8 still knows it.
    A second answer within the day writes nothing."""
    named = _define(store, 1, last_used="14 months")
    unnamed = _define(store, 2, last_used="14 months")
    with store.transaction() as tx:
        assert confirm_definitions(tx, [named]) == {named}
        used = v2.get_dataset(tx, named)
    with store.transaction() as tx:
        confirm_definitions(tx, [named])
        again = v2.get_dataset(tx, named)

    deleted = expiry.delete_unused_definitions(store)

    assert used is not None and again is not None
    assert datetime.now(UTC) - used.last_used_at < timedelta(minutes=1)
    assert again.last_used_at == used.last_used_at
    assert deleted.definitions == 1
    assert set(_left()) == {named}
    with store.transaction() as tx:
        kept = known_definition(tx, named)
    assert kept.dataset == KnownDataset(id=named, identity_version="2")
    assert kept.registered
    with pytest.raises(ProblemError) as raised, store.transaction() as tx:
        known_definition(tx, unnamed)
    assert raised.value.code == "dataset_unknown"


def test_a_release_keeps_a_definition_another_year(store, working, copies):
    _publish(store, working)
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '13 months' "
        "WHERE dataset_id = %s",
        _DATASET,
    )
    keeping.release(store, version_id=_VERSION, holder=_HOLDER)
    # The released version expires and its pinned objects go, so only last_used_at keeps it.
    _expire()
    expiry.mark_expired(store)
    _age_mark()
    expiry.delete_marked(store, copies.target)

    assert expiry.delete_unused_definitions(store).definitions == 0
    assert _left() == {_DATASET: 1}
