"""`write_grants`: a registration and a withdrawal of one version serialise on its advisory
lock, so the names a withdrawn version can have are closed when the withdrawal commits."""

import os
import threading
from collections.abc import Callable, Iterator
from datetime import timedelta

import pytest

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.database.write_grants import RegisteredWrite, WriteGrant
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
_BASE = "cv_" + "b" * 32
_DERIVED = "cv_" + "0" * 32
_NAME = f"{_BASE}/job_1.1/data.csv"
# A blocked statement is one still waiting after this long.
_BLOCKED_SECONDS = 0.5


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _withdraw(tx: Transaction, version_id: str = _BASE) -> None:
    """What takedown does for one version: the version's write lock, then the withdrawal."""
    write_grants.lock_version_writes(tx, [version_id])
    v2.insert_withdrawal(tx, version_id=version_id, withdrawn_by="ops", reason="takedown")


def _behind_open_transaction[T](
    store: LiveDatasetStore, first: Callable[[Transaction], object], second: Callable[[], T]
) -> T:
    """Run `first` in a transaction left open, start `second` in a thread, check that it
    waits, then commit `first` and return what `second` returned."""
    result: list[T] = []
    with store.transaction() as tx:
        first(tx)
        thread = threading.Thread(target=lambda: result.append(second()))
        thread.start()
        thread.join(_BLOCKED_SECONDS)
        assert thread.is_alive(), "the second transaction did not wait for the first"
    thread.join(10)
    return result[0]


def test_a_registration_that_commits_first_is_what_the_withdrawal_finds(store):
    def withdraw() -> list[RegisteredWrite]:
        with store.transaction() as tx:
            _withdraw(tx)
            return write_grants.registered_writes(tx, _BASE)

    found = _behind_open_transaction(
        store, lambda tx: write_grants.register(tx, _BASE, "working", [_NAME]), withdraw
    )

    assert found == [RegisteredWrite(_BASE, "working", _NAME, ())]


def test_a_registration_after_the_withdrawal_is_refused_and_registers_nothing(store):
    def register() -> WriteGrant | v2.Withdrawal:
        with store.transaction() as tx:
            return write_grants.register(tx, _BASE, "working", [_NAME])

    refused = _behind_open_transaction(store, _withdraw, register)

    assert isinstance(refused, v2.Withdrawal)
    assert refused.version_id == _BASE
    with store.transaction() as tx:
        assert write_grants.registered_writes(tx, _BASE) == []


def test_a_derived_registration_is_found_by_its_input_and_refused_once_it_is_withdrawn(store):
    derived_name = f"{_DERIVED}/job_2.1/data.csv"
    with store.transaction() as tx:
        grant = write_grants.register(tx, _DERIVED, "working", [derived_name], inputs=[_BASE])
    assert grant == WriteGrant(_DERIVED, "working", frozenset({derived_name}))

    with store.transaction() as tx:
        _withdraw(tx)
        found = write_grants.registered_writes(tx, _BASE)
    with store.transaction() as tx:
        refused = write_grants.register(tx, _DERIVED, "pinned", [derived_name], inputs=[_BASE])

    assert found == [RegisteredWrite(_DERIVED, "working", derived_name, (_BASE,))]
    assert isinstance(refused, v2.Withdrawal)
    assert refused.version_id == _BASE


def test_a_name_outside_the_version_is_not_registered(store):
    with pytest.raises(ValueError, match="outside"), store.transaction() as tx:
        write_grants.register(tx, _BASE, "working", [f"{_DERIVED}/job_1.1/data.csv"])


def test_renewing_a_stale_registration_as_the_runtime_role_registers_it_again(store):
    derived_name = f"{_DERIVED}/job_2.1/data.csv"
    with store.transaction() as tx:
        write_grants.register(tx, _DERIVED, "working", [derived_name], inputs=[_BASE])
        before = write_grants.earliest_registration(tx, _DERIVED, "working", [derived_name])
    with store.transaction() as tx:
        renewed = write_grants.renew_stale(
            tx, _DERIVED, "working", [derived_name], older_than=timedelta(0)
        )
        after = write_grants.earliest_registration(tx, _DERIVED, "working", [derived_name])

    assert renewed == [derived_name]
    assert before is not None and after is not None and after > before
    with store.transaction() as tx:
        assert write_grants.registered_writes(tx, _DERIVED) == [
            RegisteredWrite(_DERIVED, "working", derived_name, (_BASE,))
        ]
