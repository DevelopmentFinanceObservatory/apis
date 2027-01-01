"""The v2 version tables (`1002_v2_versions.sql`) and their store functions, against a
migrated Postgres clone."""

import os
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pg8000.exceptions
import pytest

from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    dataset_stale_reason,
)
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_DATASET = "spec_" + "d" * 32
_OTHER = "spec_" + "e" * 32


def _cv(n: int) -> str:
    return f"cv_{n:032x}"


def _pool(size: int = 1) -> ConnectionPool:
    """Connections that act as the runtime role when one is named, as the service does."""
    return ConnectionPool(
        connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=size
    )


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _dataset(tx: Transaction, dataset_id: str = _DATASET) -> None:
    tx.execute(
        "INSERT INTO datasets.spec_registry "
        "(spec_id, identity_version, identity_bytes, identity_digest) VALUES (%s, 'spec2', %s, '')",
        (dataset_id, b"{}"),
    )
    assert v2.insert_dataset(tx, dataset_id=dataset_id, identity_version="spec2")


def _version(n: int, *, read_at: datetime, dataset_id: str = _DATASET, **fields) -> v2.Version:
    return v2.Version(
        version_id=_cv(n),
        dataset_id=dataset_id,
        built_at=read_at + timedelta(minutes=1),
        read_at=read_at,
        release="rel-20261201-001",
        facts=facts_of(rows_sha256="5e0d", coverage={"rows": 34}),
        files={"csv": v2.RecordedFile(object_name=f"working/{n}.csv", bytes=1840, sha256="ab")},
        **{"expires_at": read_at + timedelta(days=30), "release_read_at": _T0, **fields},
    )


def test_versions_round_trip_once_and_list_newest_first(store):
    derived = _version(
        3,
        read_at=_T0 + timedelta(hours=3),
        window_end={"period": "2023", "origin": "latest"},
        resolved_periods={"period": "2022", "rule": "half1", "left_out": []},
        inputs={"u5": _cv(1)},
        manifest={"prepared_at": "2026-12-01T00:00:00+00:00", "warnings": []},
        cited_at=_T0,
        expires_at=None,
    )
    with store.transaction() as tx:
        _dataset(tx)
        assert not v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="other")
        for n in (1, 2):
            assert v2.insert_version(tx, _version(n, read_at=_T0 + timedelta(hours=n)))
        assert v2.insert_version(tx, derived)
        assert not v2.insert_version(tx, _version(3, read_at=_T0))
        dataset = v2.get_dataset(tx, _DATASET)
        first = v2.list_versions(tx, _DATASET, limit=2)
        rest = v2.list_versions(
            tx, _DATASET, limit=2, after=v2.VersionCursor(first[-1].built_at, first[-1].version_id)
        )
        stored = v2.get_version(tx, _cv(3))
        missing = v2.get_version(tx, _cv(9))

    assert dataset is not None
    assert (dataset.identity_version, dataset.latest_version) == ("spec2", None)
    assert stored == derived
    assert missing is None
    assert [v.version_id for v in first + rest] == [_cv(3), _cv(2), _cv(1)]


class _Selects:
    """A transaction that records the statements its reads send."""

    def __init__(self, tx: Transaction) -> None:
        self.tx = tx
        self.sent: list[str] = []

    def fetch_all(self, sql: str, params: object = ()) -> list:
        self.sent.append(sql)
        return self.tx.fetch_all(sql, params)


def test_a_lineage_read_selects_the_trace_and_inputs_alone(store):
    """The continuation lookup reads each version's lineage (`get_lineages`): the columns it
    asks for name no facts or files and only the manifest's trace, and the rows read back
    tell a base version with a trace, one whose manifest records none and a derived one."""
    trace = {"continuations": [{"method": "Estimated"}]}
    with store.transaction() as tx:
        _dataset(tx)
        for n, fields in [
            (1, {"manifest": {"trace": trace, "warnings": ["w"] * 50}}),
            (2, {"manifest": {"warnings": []}}),
            (3, {"inputs": {"a": _cv(1), "b": _cv(2)}}),
        ]:
            assert v2.insert_version(tx, _version(n, read_at=_T0 + timedelta(hours=n), **fields))
        selects = _Selects(tx)
        lineages = v2.get_lineages(selects, [_cv(1), _cv(2), _cv(3), _cv(9)])  # ty: ignore[invalid-argument-type]

    (sql,) = selects.sent
    columns = sql.split("SELECT ", 1)[1].split(" FROM ", 1)[0].split(", ")
    assert not any("facts" in column or "files" in column for column in columns)
    assert all(
        column in ("id", "inputs")
        or column.startswith(("manifest IS NOT NULL", "manifest -> 'trace'"))
        for column in columns
    )
    assert lineages == {
        _cv(1): v2.Lineage(version_id=_cv(1), has_manifest=True, trace=trace, inputs={}),
        _cv(2): v2.Lineage(version_id=_cv(2), has_manifest=True, trace=None, inputs={}),
        _cv(3): v2.Lineage(
            version_id=_cv(3), has_manifest=False, trace=None, inputs={"a": _cv(1), "b": _cv(2)}
        ),
    }


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"version_id": "cv_short"}, id="id-shape"),
        pytest.param({"cited_at": _T0}, id="cited-with-expiry"),
        pytest.param({"dataset_id": _OTHER}, id="unknown-dataset"),
    ],
)
def test_a_version_row_refuses_what_the_schema_rules_out(store, bad):
    version = _version(1, read_at=_T0)
    with pytest.raises(pg8000.exceptions.DatabaseError), store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, v2.Version(**{**version.__dict__, **bad}))


_ACTIVATION = 100


def _observed(
    hours: float, *, activation: int | None = _ACTIVATION, release_read_at: datetime = _T0
) -> v2.Observation:
    return v2.Observation(
        activation=activation, read_at=_T0 + timedelta(hours=hours), release_read_at=release_read_at
    )


def test_the_head_follows_the_latest_observation(store):
    newer_release = _T0 + timedelta(days=1)
    newest_release = _T0 + timedelta(days=2)
    # (version, observation, moves): A then B then A returns the head to A; an older read, an
    # equal read of another version and a later read under an earlier pointer activation leave
    # it; an equal read of the head's own version keeps it; the same version found under a
    # later activation moves the observation; a version of another dataset never takes it.
    steps = [
        (1, _observed(1), True),
        (2, _observed(2), True),
        (1, _observed(3), True),
        (2, _observed(2.5), False),
        (2, _observed(3), False),
        (1, _observed(3), True),
        (2, _observed(9, activation=_ACTIVATION - 1), False),
        (2, _observed(9, activation=None), False),
        (3, _observed(0, activation=_ACTIVATION + 1, release_read_at=newer_release), True),
        (3, _observed(-1, activation=_ACTIVATION + 2, release_read_at=newest_release), True),
        (2, _observed(5), False),
    ]
    with store.transaction() as tx:
        _dataset(tx)
        for n in (1, 2, 3):
            v2.insert_version(tx, _version(n, read_at=_T0))
        moves = [
            v2.observe_head(
                tx,
                dataset_id=_DATASET,
                version_id=_cv(n),
                observation=observation,
                sources=_sources(step),
            )
            for step, (n, observation, _) in enumerate(steps)
        ]
        recorded = v2.get_head(tx, _DATASET)
        assert recorded is not None
        head = recorded.dataset
        unknown = v2.observe_head(
            tx, dataset_id=_OTHER, version_id=_cv(1), observation=_observed(10), sources=()
        )

    assert moves == [expected for _, _, expected in steps]
    assert (head.latest_version, head.head_release_read_at, head.head_read_at) == (
        _cv(3),
        newest_release,
        _T0 - timedelta(hours=1),
    )
    # The sources of the last observation that moved the head, which a later older one leaves.
    assert head.head_sources_read_at == head.head_read_at
    assert (head.head_activation, head.observed_activation) == (_ACTIVATION + 2,) * 2
    assert recorded.sources == _sources(9)
    assert unknown is False


def _sources(step: int) -> tuple[v2.VersionSource, ...]:
    return (
        v2.VersionSource(source="dc/wdi", revision=f"date-{step}", known_by="refresh_date"),
        v2.VersionSource(source="dfo/crs", revision=f"rev-{step}", known_by="release"),
    )


def test_a_head_a_writer_moved_without_sources_has_none_recorded(store):
    """A writer that moves the head without recording its sources, such as an image without
    `head_source`, leaves the sources of an earlier observation, which read as none."""
    with store.transaction() as tx:
        _dataset(tx)
        for n in (1, 2):
            v2.insert_version(tx, _version(n, read_at=_T0))
        v2.observe_head(
            tx,
            dataset_id=_DATASET,
            version_id=_cv(1),
            observation=_observed(1),
            sources=_sources(1),
        )
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s, head_read_at = %s "
            "WHERE dataset_id = %s",
            (_cv(2), _T0 + timedelta(hours=2), _DATASET),
        )
        head = v2.get_head(tx, _DATASET)

    assert head is not None
    assert head.dataset.latest_version == _cv(2)
    assert head.sources is None


def test_a_version_of_another_dataset_never_becomes_the_head(store):
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        v2.insert_version(tx, _version(4, read_at=_T0, dataset_id=_OTHER))
    with pytest.raises(pg8000.exceptions.DatabaseError), store.transaction() as tx:
        v2.observe_head(
            tx, dataset_id=_DATASET, version_id=_cv(4), observation=_observed(1), sources=()
        )


def test_a_later_read_publishing_concurrently_becomes_latest(store):
    """Two publications of one dataset race. The later read waits on the earlier one's lock
    and becomes the head once the earlier one commits."""
    with store.transaction() as tx:
        _dataset(tx)
    pool = _pool(size=3)
    racing = LiveDatasetStore(connections=pool)
    moved: list[bool] = []

    def publish_later() -> None:
        with racing.transaction() as tx:
            v2.insert_version(tx, _version(2, read_at=_T0 + timedelta(hours=2)))
            moved.append(
                v2.observe_head(
                    tx, dataset_id=_DATASET, version_id=_cv(2), observation=_observed(2), sources=()
                )
            )

    try:
        with racing.transaction() as tx:
            v2.insert_version(tx, _version(1, read_at=_T0 + timedelta(hours=1)))
            assert v2.observe_head(
                tx, dataset_id=_DATASET, version_id=_cv(1), observation=_observed(1), sources=()
            )
            later = threading.Thread(target=publish_later)
            later.start()
            _wait_for_lock_wait()
        later.join(timeout=10)
    finally:
        pool.close_all()

    with store.transaction() as tx:
        dataset = v2.get_dataset(tx, _DATASET)
    assert moved == [True]
    assert dataset is not None
    assert dataset.latest_version == _cv(2)


def _wait_for_lock_wait() -> None:
    """Return once another session waits on a lock in this database. The DSN's role reads
    `pg_stat_activity`, since a session that only set the runtime role sees no wait events."""
    deadline = time.monotonic() + 10
    connection = connect_live()
    try:
        while time.monotonic() < deadline:
            [[waiting]] = connection.run(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE wait_event_type = 'Lock' AND datname = current_database()"
            )
            connection.rollback()
            if waiting:
                return
            time.sleep(0.05)
    finally:
        connection.close()
    raise AssertionError("the later publication never waited on the earlier one's lock")


def test_stale_marks(store):
    with store.transaction() as tx:
        _dataset(tx)
        tx.execute(
            "UPDATE datasets.v2_dataset SET stale_at = %s WHERE dataset_id = %s",
            (_T0 + timedelta(hours=2), _DATASET),
        )
        # A build that began reading before the mark leaves it.
        kept = v2.clear_stale(tx, dataset_id=_DATASET, read_at=_T0 + timedelta(hours=1))
        still = v2.get_dataset(tx, _DATASET)
        cleared = v2.clear_stale(tx, dataset_id=_DATASET, read_at=_T0 + timedelta(hours=2))
        after = v2.get_dataset(tx, _DATASET)

    assert still is not None
    assert after is not None
    assert (kept, still.stale_at) == (False, _T0 + timedelta(hours=2))
    assert (cleared, after.stale_at) == (True, None)


def test_one_live_hold_per_holder(store):
    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
        placed = [
            v2.insert_hold(tx, version_id=_cv(1), holder_kind=kind, holder_id=holder)
            for kind, holder in (
                ("component", "c1"),
                ("component", "c1"),
                ("page", "c1"),
                ("pin", "caller-1"),
            )
        ]
        released = v2.release_hold(tx, version_id=_cv(1), holder_kind="component", holder_id="c1")
        again = v2.release_hold(tx, version_id=_cv(1), holder_kind="component", holder_id="c1")
        live = v2.live_holds(tx, _cv(1))
        rehold = v2.insert_hold(tx, version_id=_cv(1), holder_kind="component", holder_id="c1")

    assert placed == [True, False, True, True]
    assert (released, again, rehold) == (True, False, True)
    assert [(h.holder_kind, h.holder_id) for h in live] == [("page", "c1"), ("pin", "caller-1")]


def test_a_withdrawal_is_recorded_once_and_kept(store):
    with store.transaction() as tx:
        first = v2.insert_withdrawal(
            tx, version_id=_cv(1), withdrawn_by="ops", reason="takedown", replaced_by=_cv(2)
        )
        second = v2.insert_withdrawal(tx, version_id=_cv(1), withdrawn_by="x", reason="y")
        withdrawal = v2.get_withdrawal(tx, _cv(1))

    assert (first, second) == (True, False)
    assert withdrawal is not None
    assert (withdrawal.withdrawn_by, withdrawal.replaced_by) == ("ops", _cv(2))
    if _RUNTIME:
        for statement in (
            "DELETE FROM datasets.withdrawal",
            "UPDATE datasets.withdrawal SET reason = 'edited'",
        ):
            with pytest.raises(pg8000.exceptions.DatabaseError), store.transaction() as tx:
                tx.execute(statement)


def test_the_withdrawn_datasets_are_those_whose_latest_version_is_withdrawn(store):
    """An earlier withdrawn version leaves its dataset out. Every other id of a withdrawn
    dataset is in, through the id map and the served ids, except one whose own latest version
    is clean."""
    old_id, posted_id = "spec_" + "f" * 32, "spec_" + "c" * 32
    with store.transaction() as tx:
        for dataset_id, versions in ((_DATASET, (1,)), (_OTHER, (2, 3))):
            _dataset(tx, dataset_id)
            for n in versions:
                v2.insert_version(tx, _version(n, read_at=_T0, dataset_id=dataset_id))
            tx.execute(
                "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
                (_cv(versions[-1]), dataset_id),
            )
        tx.execute(
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES (%s, %s, 'spec_v1', 'single')",
            (old_id, _DATASET),
        )
        _dataset(tx, posted_id)
        for served in (_DATASET, _OTHER):
            tx.execute(
                "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
                (posted_id, served),
            )
        before = _withdrawn_ids(tx)
        for n in (1, 2):
            v2.insert_withdrawal(tx, version_id=_cv(n), withdrawn_by="ops", reason="takedown")
        after = _withdrawn_ids(tx)

    assert (before, after) == (frozenset(), frozenset({_DATASET, old_id, posted_id}))


def _withdrawn_ids(tx: Transaction) -> frozenset[str]:
    return frozenset().union(*(each.ids for each in v2.read_withdrawn_datasets(tx)))


def _blocked(store: LiveDatasetStore, *blocks: tuple[int, str, bool]) -> frozenset[str]:
    """The withdrawn datasets once each block of `blocks`, a version's number, the dataset it is
    set on and whether it is lifted, is written, where there were none before."""
    with store.transaction() as tx:
        assert _withdrawn_ids(tx) == frozenset()
        for n, dataset_id, lifted in blocks:
            tx.execute(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
                "VALUES (%s, %s, 'version_withdrawn', 'ops')",
                (dataset_id, _cv(n)),
            )
            if lifted:
                tx.execute(
                    "UPDATE datasets.dataset_block "
                    "SET lifted_at = now(), lifted_by = 'ops', lift_reason = 'corrected' "
                    "WHERE dataset_id = %s AND version_id = %s",
                    (dataset_id, _cv(n)),
                )
        return _withdrawn_ids(tx)


def _alias(tx: Transaction, posted_id: str, served_id: str) -> None:
    tx.execute(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        (posted_id, served_id),
    )


def test_a_standing_block_keeps_a_dataset_whose_rows_are_deleted_in_the_withdrawn_ones(store):
    """The daily delete removes the version and the dataset's row and leaves the block. A lifted
    block names nothing, and neither does one on a dataset with a clean latest version. A
    dataset with one block lifted and another standing stays in."""
    gone, posted_id, lifted, twice = ("spec_" + digit * 32 for digit in "1c23")
    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_cv(1), _DATASET),
        )
        _dataset(tx, posted_id)
        # The registry keeps the deleted dataset's row.
        _dataset(tx, gone)
        tx.execute("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", (gone,))
        _alias(tx, posted_id, gone)

    found = _blocked(
        store,
        (1, gone, False),
        (2, lifted, True),
        (3, _DATASET, False),
        (4, twice, True),
        (5, twice, False),
    )

    assert found == frozenset({gone, posted_id, twice})


@pytest.mark.parametrize("pair", ["id_map", "spec_alias"])
@pytest.mark.parametrize("on", [0, 1], ids=["first-id", "second-id"])
def test_a_block_on_either_id_of_a_dataset_names_both(store, pair: str, on: int):
    """The old and the new id of a dataset, or its posted and its served one."""
    ids = ("spec_" + "1" * 32, _DATASET)
    with store.transaction() as tx:
        for dataset_id in ids:
            _dataset(tx, dataset_id)
        if pair == "id_map":
            mapping = v2.IdMapping(old_id=ids[0], new_id=ids[1], kind="spec_v1", support="single")
            assert v2.insert_id_mapping(tx, mapping)
        else:
            _alias(tx, *ids)

    assert _blocked(store, (1, ids[on], False)) == frozenset(ids)


@pytest.mark.parametrize("looped", [False, True], ids=["chain", "loop"])
def test_a_block_reaches_every_id_of_a_chain_of_aliases_and_ends_on_a_loop(store, looped: bool):
    ids = ["spec_" + digit * 32 for digit in "1234"]
    with store.transaction() as tx:
        for dataset_id in ids:
            _dataset(tx, dataset_id)
        for posted_id, served_id in pairwise(ids):
            _alias(tx, posted_id, served_id)
        if looped:
            _alias(tx, ids[-1], ids[0])

    assert _blocked(store, (1, ids[1], False)) == frozenset(ids)


def test_a_lock_waiting_on_a_withdrawal_returns_it(store):
    """A writer locks a version while a takedown holds the row lock and writes the withdrawal.
    The lock returns once the takedown commits, with the withdrawal it committed."""
    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
        unwithdrawn = v2.lock_version(tx, _cv(1))
    pool = _pool(size=2)
    racing = LiveDatasetStore(connections=pool)
    locked: list[v2.LockedVersion] = []

    def lock() -> None:
        with racing.transaction() as tx:
            locked.append(v2.lock_version(tx, _cv(1)))

    try:
        with racing.transaction() as tx:
            assert v2.lock_version(tx, _cv(1)).row is not None
            v2.insert_withdrawal(tx, version_id=_cv(1), withdrawn_by="ops", reason="takedown")
            waiting = threading.Thread(target=lock)
            waiting.start()
            _wait_for_lock_wait()
        waiting.join(timeout=10)
    finally:
        pool.close_all()

    assert unwithdrawn.row is not None and unwithdrawn.withdrawal is None
    [after] = locked
    assert after.row is not None and after.row.version_id == _cv(1)
    assert after.withdrawal is not None and after.withdrawal.reason == "takedown"
    with store.transaction() as tx:
        assert v2.lock_version(tx, _cv(2)) == (None, None)


def test_version_sources_and_id_map(store):
    mapping = v2.IdMapping(
        old_id="spec_" + "1" * 32, new_id=_DATASET, kind="spec_v1", support="single"
    )
    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
        sources = [
            v2.VersionSource(source="dfo/crs", revision="r7", known_by="release"),
            v2.VersionSource(source="dc/wdi", revision="2026-11-30", known_by="refresh_date"),
        ]
        v2.record_version_sources(tx, _cv(1), sources)
        v2.record_version_sources(
            tx, _cv(1), [v2.VersionSource(source="dfo/crs", revision="r8", known_by="release")]
        )
        recorded = v2.version_sources(tx, _cv(1))
        inserted = v2.insert_id_mapping(tx, mapping)
        repeated = v2.insert_id_mapping(tx, v2.IdMapping(**{**mapping.__dict__, "new_id": _OTHER}))
        found = v2.get_id_mapping(tx, mapping.old_id)

    # The second record replaces the first: a version's sources are one build's.
    assert recorded == [v2.VersionSource(source="dfo/crs", revision="r8", known_by="release")]
    assert (inserted, repeated, found) == (True, False, mapping)


def test_id_map_refuses_a_version_id(store):
    with pytest.raises(pg8000.exceptions.DatabaseError), store.transaction() as tx:
        v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=_cv(1), new_id=_cv(2), kind="spec_v1", support="single")
        )


def test_the_pinned_map_resolves_an_old_cv_only_with_its_dataset(store):
    """Two v1 datasets share an old `cv_` and map to two v2 datasets: each pair keeps its own
    row, a path under either old dataset or its v2 dataset finds its own, and another dataset
    finds none."""
    old_a, old_b, old_cv = "spec_" + "a" * 32, "spec_" + "b" * 32, "cv_old"
    to_a = pinned_map.PinnedMapping(old_a, old_cv, _DATASET, _cv(1), "rows_equal")
    to_b = pinned_map.PinnedMapping(old_b, old_cv, _OTHER, _cv(2), "rows_equal")
    with store.transaction() as tx:
        written = [pinned_map.insert_pinned_mapping(tx, m) for m in (to_a, to_b)]
        again = pinned_map.insert_pinned_mapping(tx, replace(to_a, new_version=_cv(3)))
        found = {
            path: pinned_map.pinned_version_under(tx, path, old_cv)
            for path in (old_a, old_b, _DATASET, _OTHER, "spec_" + "9" * 32)
        }
        pair = pinned_map.get_pinned_mapping(tx, old_b, old_cv)

    assert (written, again, pair) == ([True, True], False, to_b)
    assert found == {
        old_a: to_a,
        old_b: to_b,
        _DATASET: to_a,
        _OTHER: to_b,
        "spec_" + "9" * 32: None,
    }


@pytest.mark.parametrize(
    ("recorded", "makes", "writable"),
    [
        # A version kept from a pinned frame: no named Parquet, so its xlsx waits for one, and
        # no codebook, so no bundle.
        (("parquet", "csv"), ("parquet", "data", "csv", "xlsx"), ("parquet", "data", "csv")),
        (
            ("parquet", "data", "csv", "codes"),
            ("parquet", "data", "csv", "codes", "xlsx", "bundle"),
            ("parquet", "data", "csv", "codes", "xlsx", "bundle"),
        ),
        (("csv", "codes"), ("csv", "codes", "bundle"), ("csv", "codes", "bundle")),
    ],
    ids=["kept", "build", "no-parquet"],
)
def test_a_version_can_make_a_file_whose_sources_it_can_write_and_a_job_writes_from_recorded_ones(
    store,
    recorded: tuple[v2.FileFormat, ...],
    makes: tuple[v2.FileFormat, ...],
    writable: tuple[v2.FileFormat, ...],
):
    files = {kind: {"object": kind, "bytes": 1, "sha256": "0"} for kind in recorded}
    formats: tuple[v2.FileFormat, ...] = ("parquet", "data", "csv", "codes", "xlsx", "bundle")
    with store.transaction() as tx:
        made = {
            kind: tx.fetch_one(
                f"SELECT {v2.can_make_sql('t.files', 't.format')} AS made "
                "FROM (SELECT %s::jsonb AS files, %s::text AS format) AS t",
                (files, kind),
            )
            for kind in formats
        }
    assert tuple(kind for kind, row in made.items() if row and row["made"]) == writable
    assert tuple(kind for kind in formats if v2.can_make(files, kind)) == makes


@pytest.fixture
def other_store() -> Iterator[LiveDatasetStore]:
    """A second store on its own connection, for a transaction that runs while one on `store`
    is open in the same thread."""
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_a_head_is_judged_on_the_sources_read_with_it(store, other_store):
    """A request reads head A, built when a DFO source was at r1. A publication of B under r2
    commits before the request judges A. The request judges A on r1, read in the same statement
    as A, so A is stale under a release that serves r2."""
    dfo = (v2.VersionSource(source="dfo/crs", revision="r1", known_by="release"),)
    moved = (v2.VersionSource(source="dfo/crs", revision="r2", known_by="release"),)
    later_release = _T0 + timedelta(days=1)
    with store.transaction() as tx:
        _dataset(tx)
        for n in (1, 2):
            v2.insert_version(tx, _version(n, read_at=_T0))
        assert v2.observe_head(
            tx, dataset_id=_DATASET, version_id=_cv(1), observation=_observed(1), sources=dfo
        )
    serving = ServingRelease(activation=_ACTIVATION + 2, revision=lambda _: "r2")
    with store.transaction() as tx:
        head = v2.get_head(tx, _DATASET)
        with other_store.transaction() as publisher:
            assert v2.observe_head(
                publisher,
                dataset_id=_DATASET,
                version_id=_cv(2),
                observation=_observed(2, activation=_ACTIVATION + 1, release_read_at=later_release),
                sources=moved,
            )
        assert head is not None
        reason = dataset_stale_reason(tx, head, serving=serving, now=_T0 + timedelta(hours=3))

    assert head.dataset.latest_version == _cv(1)
    assert head.sources == dfo
    assert reason == StaleReason.RELEASE


def test_a_hold_to_an_older_release_moves_the_head_by_pointer_activation(store):
    """Releases A then B, then `hold set A`. The pointer named A at activation 1, B at 2 and A
    again at 3, while A read the graph before B. The head built on B turns stale on the first
    read after the hold and a rebuild under A moves it; an in-flight build on B and a replica
    that still served A from before the hold cannot retake it, before the hold or after."""
    a_read, b_read = _T0, _T0 + timedelta(days=1)
    on_a = (v2.VersionSource(source="dfo/crs", revision="a", known_by="release"),)
    on_b = (v2.VersionSource(source="dfo/crs", revision="b", known_by="release"),)
    revision_of = {1: "a", 2: "b", 3: "a"}

    def observed(hours: float, activation: int) -> v2.Observation:
        release_read_at = b_read if activation == 2 else a_read
        return _observed(hours, activation=activation, release_read_at=release_read_at)

    def reason(tx, activation: int) -> StaleReason | None:
        head = v2.get_head(tx, _DATASET)
        assert head is not None
        serving = ServingRelease(activation=activation, revision=lambda _: revision_of[activation])
        return dataset_stale_reason(tx, head, serving=serving, now=_T0 + timedelta(hours=30))

    def observe(tx, n: int, observation: v2.Observation, sources) -> bool:
        return v2.observe_head(
            tx, dataset_id=_DATASET, version_id=_cv(n), observation=observation, sources=sources
        )

    with store.transaction() as tx:
        _dataset(tx)
        for n in (1, 2, 3):
            v2.insert_version(tx, _version(n, read_at=_T0))
        assert observe(tx, 2, observed(26, 2), on_b)
        lagging_before_hold = observe(tx, 1, observed(27, 1), on_a)
        fresh_on_b = reason(tx, 2)
        after_hold = reason(tx, 3)
        rebuilt_under_a = observe(tx, 3, observed(28, 3), on_a)
        in_flight_on_b = observe(tx, 2, observed(29, 2), on_b)
        lagging_after_hold = observe(tx, 1, observed(29, 1), on_a)
        head = v2.get_head(tx, _DATASET)

    assert (lagging_before_hold, fresh_on_b, after_hold) == (False, None, StaleReason.RELEASE)
    assert (rebuilt_under_a, in_flight_on_b, lagging_after_hold) == (True, False, False)
    assert head is not None
    assert (head.dataset.latest_version, head.dataset.head_activation) == (_cv(3), 3)


def test_a_release_compared_with_a_head_is_recorded_unless_the_head_moved_meanwhile(store):
    sources = (v2.VersionSource(source="dfo/crs", revision="r1", known_by="release"),)

    def observe(n: int) -> v2.Dataset:
        observation = _observed(n)
        assert v2.observe_head(
            tx, dataset_id=_DATASET, version_id=_cv(1), observation=observation, sources=sources
        )
        return current()

    def current() -> v2.Dataset:
        dataset = v2.get_dataset(tx, _DATASET)
        assert dataset is not None
        return dataset

    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
        before = observe(1)
        moved = observe(2)
        v2.hold_heads(tx, [before], activation=_ACTIVATION + 2)
        left = current()
        v2.hold_heads(tx, [moved], activation=_ACTIVATION + 2)
        v2.hold_heads(tx, [moved], activation=_ACTIVATION + 1)
        held = current()

    assert left == moved
    assert held == replace(moved, head_activation=_ACTIVATION + 2)
    assert held.observed_activation == _ACTIVATION + 2


def test_a_head_moved_without_its_activation_is_unobserved_and_rebuilt_once(store):
    """A writer without the activation columns moves the head and leaves `head_activation`
    behind: the head reads as unobserved, and the next observation moves it whatever its
    activation, after which the ordering holds again."""
    sources = (v2.VersionSource(source="dfo/crs", revision="r1", known_by="release"),)
    with store.transaction() as tx:
        _dataset(tx)
        for n in (1, 2, 3):
            v2.insert_version(tx, _version(n, read_at=_T0))
        assert v2.observe_head(
            tx, dataset_id=_DATASET, version_id=_cv(1), observation=_observed(1), sources=sources
        )
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s, head_read_at = %s, "
            "head_sources_read_at = %s WHERE dataset_id = %s",
            (_cv(2), _T0 + timedelta(hours=2), _T0 + timedelta(hours=2), _DATASET),
        )
        unpaired = v2.get_head(tx, _DATASET)
        assert unpaired is not None
        unobserved = dataset_stale_reason(tx, unpaired, serving=None, now=_T0 + timedelta(hours=3))
        rebuilt = v2.observe_head(
            tx,
            dataset_id=_DATASET,
            version_id=_cv(3),
            observation=_observed(3, activation=_ACTIVATION - 1),
            sources=sources,
        )
        older = v2.observe_head(
            tx,
            dataset_id=_DATASET,
            version_id=_cv(1),
            observation=_observed(4, activation=_ACTIVATION - 2),
            sources=sources,
        )
        head = v2.get_head(tx, _DATASET)

    assert unpaired.dataset.observed_activation is None
    assert unobserved == StaleReason.UNOBSERVED
    assert (rebuilt, older) == (True, False)
    assert head is not None
    assert head.dataset.observed_activation == _ACTIVATION - 1


def test_a_locked_version_takes_new_holds_and_fences_input_readers(store, other_store):
    """`lock_version` leaves a `hold` insert, whose foreign key takes `KEY SHARE` on the
    version row, free to proceed, and still holds off a derived publication's `FOR SHARE` read
    of the version as an input."""
    with store.transaction() as tx:
        _dataset(tx)
        v2.insert_version(tx, _version(1, read_at=_T0))
    with store.transaction() as tx:
        assert v2.lock_version(tx, _cv(1)).row is not None
        with other_store.transaction() as other:
            other.execute("SET LOCAL lock_timeout = '2s'")
            assert v2.insert_hold(other, version_id=_cv(1), holder_kind="share", holder_id="sh_1")
        with (
            pytest.raises(pg8000.exceptions.DatabaseError) as fenced,
            other_store.transaction() as reader,
        ):
            reader.execute("SET LOCAL lock_timeout = '200ms'")
            v2.lock_input_versions(reader, [_cv(1)])

    assert fenced.value.args[0]["C"] == "55P03"


def test_the_sources_of_several_versions_are_read_at_once_each_as_the_first_recorded_it(store):
    of = {
        2: [
            v2.VersionSource(source="worldBank/WDI", revision="r2", known_by="release"),
            v2.VersionSource(source="OECD_DAC2A", revision="a", known_by="release"),
        ],
        1: [
            v2.VersionSource(source="worldBank/WDI", revision="r1", known_by="release"),
            v2.VersionSource(source="IMF_WEO", revision="w", known_by="release"),
        ],
    }
    with store.transaction() as tx:
        _dataset(tx)
        for n, sources in of.items():
            assert v2.insert_version(tx, _version(n, read_at=_T0 + timedelta(hours=n)))
            v2.record_version_sources(tx, _cv(n), sources)
        reads = _Selects(tx)
        found = v2.sources_of_versions(reads, [_cv(2), _cv(1)])
        other = v2.sources_of_versions(tx, [_cv(1), _cv(2)])
        none = v2.sources_of_versions(tx, [])

    assert [(each.source, each.revision) for each in found] == [
        ("IMF_WEO", "w"),
        ("OECD_DAC2A", "a"),
        ("worldBank/WDI", "r2"),
    ]
    assert [each.revision for each in other] == ["w", "a", "r1"]
    assert none == ()
    assert len(reads.sent) == 1
