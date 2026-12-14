"""`LiveSpecRegistry.name_definitions` against a migrated Postgres clone: one answer part's
definition rows land in one transaction, with `last_named_at`."""

from __future__ import annotations

import os
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import cast

import pytest

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryStoreError,
)
from dfo_apis.stores.specs.identity import RecomputedIdentity, recompute_identity
from dfo_apis.stores.specs.registry import LiveSpecRegistry, NamedDefinition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.stores.specs.conftest import minimal_identity, shape_for

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_SCHEMA_VERSION = 1


def _part() -> tuple[RecomputedIdentity, RecomputedIdentity]:
    """Two definitions, in the order the registry writes them (by id)."""
    first, second = sorted(
        (recompute_identity(minimal_identity(shape=shape_for(tag))) for tag in ("a", "b")),
        key=lambda recomputed: recomputed.spec_id,
    )
    return first, second


def _named(*recomputed: RecomputedIdentity) -> list[NamedDefinition]:
    return [NamedDefinition(spec_id=r.spec_id, identity_definition=r.identity) for r in recomputed]


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _last_named(store: LiveDatasetStore, spec_id: str) -> datetime | None:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT last_named_at FROM datasets.spec_registry WHERE spec_id = %s", (spec_id,)
        )
    assert row is not None
    return cast(datetime | None, row["last_named_at"])


def _registered(store: LiveDatasetStore, spec_id: str) -> bool:
    """Whether route 8's admission read finds the dataset."""
    with store.transaction() as tx:
        return v2_versions.registered_identity_version(tx, spec_id) is not None


def test_a_part_lands_in_one_transaction_that_route_8_reads(store):
    first, second = _part()
    LiveSpecRegistry(store=store).name_definitions(
        _named(second, first, second), schema_version=_SCHEMA_VERSION
    )

    assert _registered(store, first.spec_id)
    assert _registered(store, second.spec_id)
    named_at = {_last_named(store, r.spec_id) for r in (first, second)}
    assert len(named_at) == 1, "both rows carry the one transaction's now()"
    assert None not in named_at
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT spec_id FROM datasets.spec_definition WHERE schema_version = %s",
            (_SCHEMA_VERSION,),
        )
    assert sorted(row["spec_id"] for row in rows) == [first.spec_id, second.spec_id]


def test_naming_again_moves_last_named_at(store):
    first, _ = _part()
    registry = LiveSpecRegistry(store=store)
    registry.name_definitions(_named(first), schema_version=_SCHEMA_VERSION)
    earlier = _last_named(store, first.spec_id)
    registry.name_definitions(_named(first), schema_version=_SCHEMA_VERSION)
    later = _last_named(store, first.spec_id)
    assert earlier is not None
    assert later is not None
    assert later > earlier


def test_a_registered_row_is_unnamed_until_an_answer_names_it(store):
    first, _ = _part()
    registry = LiveSpecRegistry(store=store)
    registry.register_definition(
        identity_definition=first.identity,
        schema_version=_SCHEMA_VERSION,
        supplied_spec_id=first.spec_id,
    )
    assert _last_named(store, first.spec_id) is None
    registry.name_definitions(_named(first), schema_version=_SCHEMA_VERSION)
    assert _last_named(store, first.spec_id) is not None


def _collide(store: LiveDatasetStore, spec_id: str) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec1', %s, '')",
            (spec_id, b'{"other":true}'),
        )


def _quarantine(store: LiveDatasetStore, spec_id: str) -> None:
    second = next(r for r in _part() if r.spec_id == spec_id)
    LiveSpecRegistry(store=store).name_definitions(_named(second), schema_version=_SCHEMA_VERSION)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) "
            "VALUES ('spec', %s, %s)",
            (spec_id, b"{}"),
        )


@pytest.mark.parametrize(
    ("prepare", "raised"),
    [(_collide, IdentityCollision), (_quarantine, IdentityQuarantined)],
)
def test_a_refused_second_id_rolls_back_the_first(store, prepare, raised):
    first, second = _part()
    prepare(store, second.spec_id)
    before = None if raised is IdentityCollision else _last_named(store, second.spec_id)

    with pytest.raises(raised):
        LiveSpecRegistry(store=store).name_definitions(
            _named(first, second), schema_version=_SCHEMA_VERSION
        )

    assert not _registered(store, first.spec_id)
    assert _last_named(store, second.spec_id) == before
    with store.transaction() as tx:
        quarantined = tx.fetch_all(
            "SELECT subject_id FROM datasets.identity_quarantine WHERE id_kind = 'spec'"
        )
    assert [row["subject_id"] for row in quarantined] == [second.spec_id]


class _FailingTransaction:
    """Fails the registry insert of `spec_id` and passes every other statement through."""

    def __init__(self, tx: Transaction, spec_id: str) -> None:
        self._tx = tx
        self._spec_id = spec_id

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._tx.execute(sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        if sql.startswith("INSERT INTO datasets.spec_registry") and self._spec_id in params:
            self._tx.execute("SELECT 1 / 0")
        return self._tx.fetch_one(sql, params)

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        return self._tx.fetch_all(sql, params)


class _FailingStore:
    def __init__(self, store: LiveDatasetStore, spec_id: str) -> None:
        self._store = store
        self._spec_id = spec_id

    @property
    def bounds(self):
        return self._store.bounds

    @contextmanager
    def transaction(self) -> Generator[Transaction]:
        with self._store.transaction() as tx:
            yield _FailingTransaction(tx, self._spec_id)


def test_a_store_failure_on_the_second_id_rolls_back_the_first(store):
    first, second = _part()
    failing = LiveSpecRegistry(store=_FailingStore(store, second.spec_id))

    with pytest.raises(SpecRegistryStoreError):
        failing.name_definitions(_named(first, second), schema_version=_SCHEMA_VERSION)

    assert not _registered(store, first.spec_id)
    assert not _registered(store, second.spec_id)
