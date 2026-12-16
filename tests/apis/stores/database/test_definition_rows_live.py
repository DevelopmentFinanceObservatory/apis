"""Definition rows in `datasets.memo` against a migrated Postgres clone: the write, its
renewal, and the memo cleanup that leaves them alone."""

import asyncio
import os
from contextlib import aclosing

import pytest

from dfo_apis.stores.database.answer_memo import AnswerMemo, delete_expired_memos, purge
from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    DefinitionRows,
    confirm_definitions,
    existing_definitions,
    read_definition_row,
    write_definition_rows,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import insert_dataset
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_FIRST = "spec_" + "a" * 32
_SECOND = "spec_" + "b" * 32
_DEFINITION = {"identity_version": 2, "shape": {"variable": "X"}, "window": {"kind": "all"}}


@pytest.fixture
def store(monkeypatch):
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    for key, value in live_params().items():
        monkeypatch.setenv(key.replace("MIGRATOR", "RUNTIME"), value)
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _rows(store: LiveDatasetStore) -> list[dict]:
    with store.transaction() as tx:
        return tx.fetch_all(
            "SELECT key_hash, kind, question_hash, datasets, "
            "expires_at = created_at + interval '12 months 1 day' AS renewed "
            "FROM datasets.memo WHERE kind = 'definition' ORDER BY key_hash"
        )


def _age(tx, dataset_id: str, by: str) -> None:
    """Move the row's expiry back by `by`, as if its last write were `by` ago."""
    tx.execute(
        "UPDATE datasets.memo SET expires_at = expires_at - %s::interval WHERE key_hash = %s",
        (by, dataset_id),
    )


def _lasts_a_year(tx, dataset_id: str) -> bool:
    """Whether the row expires no sooner than 12 months from now."""
    row = tx.fetch_one(
        "SELECT expires_at >= now() + interval '12 months' AS lasts FROM datasets.memo "
        "WHERE key_hash = %s",
        (dataset_id,),
    )
    assert row is not None
    return bool(row["lasts"])


def test_one_row_per_dataset_keeps_its_definition_and_renews_daily(store):
    rows = {
        _FIRST: DefinitionRow(identity_version=2, definition=_DEFINITION),
        _SECOND: DefinitionRow(identity_version="spec1", definition={"identity_version": "spec1"}),
    }

    async def write() -> None:
        async with aclosing(DefinitionRows()) as writer:
            await writer.write(rows)
            await writer.write(rows)

    asyncio.run(write())

    stored = _rows(store)
    assert [row["key_hash"] for row in stored] == [_FIRST, _SECOND]
    assert all(row["question_hash"] is None and row["datasets"] == [] for row in stored)
    assert all(row["renewed"] for row in stored)
    with store.transaction() as tx:
        assert read_definition_row(tx, _FIRST) == rows[_FIRST]
        assert read_definition_row(tx, "spec_" + "c" * 32) is None
        # A row a day or more from renewal moves to 12 months on.
        tx.execute(
            "UPDATE datasets.memo SET expires_at = now() + interval '30 days' WHERE key_hash = %s",
            (_FIRST,),
        )
        write_definition_rows(tx, {_FIRST: rows[_FIRST]})
        assert read_definition_row(tx, _FIRST) == rows[_FIRST]
        assert _lasts_a_year(tx, _FIRST)


def test_a_write_replaces_a_payload_in_another_form(store):
    """A row stored in another form, such as Search's engine form of the definition, takes the
    written payload on the next write, renewed or not."""
    engine_form = DefinitionRow(identity_version=2, definition={"shape": {"kind": "stat_var"}})
    public = DefinitionRow(identity_version=2, definition=_DEFINITION)
    with store.transaction() as tx:
        write_definition_rows(tx, {_FIRST: engine_form, _SECOND: engine_form})
        _age(tx, _SECOND, "2 days")
        write_definition_rows(tx, {_FIRST: public, _SECOND: public})

        assert read_definition_row(tx, _FIRST) == public
        assert read_definition_row(tx, _SECOND) == public
        assert _lasts_a_year(tx, _SECOND)


def test_two_answers_hours_apart_keep_the_row_12_months_past_the_second(store):
    """The second write, hours after the first, finds the row renewed within the day and
    leaves it; the row still lasts 12 months from the second answer. A row written just
    over a day ago is renewed."""
    row = DefinitionRow(identity_version=2, definition=_DEFINITION)
    with store.transaction() as tx:
        write_definition_rows(tx, {_FIRST: row})
        _age(tx, _FIRST, "23 hours 59 minutes")
        before = tx.fetch_one("SELECT expires_at FROM datasets.memo WHERE key_hash = %s", (_FIRST,))
        write_definition_rows(tx, {_FIRST: row})
        after = tx.fetch_one("SELECT expires_at FROM datasets.memo WHERE key_hash = %s", (_FIRST,))
        assert after == before
        assert _lasts_a_year(tx, _FIRST)
        _age(tx, _FIRST, "2 minutes")
        assert not _lasts_a_year(tx, _FIRST)
        write_definition_rows(tx, {_FIRST: row})
        assert _lasts_a_year(tx, _FIRST)


def test_a_row_is_served_until_its_expiry_and_not_after_before_cleanup(store):
    """On the database clock a row expiring this instant is not served, one expiring a
    microsecond later is, and an expired row left for cleanup is not served or confirmed."""
    row = DefinitionRow(identity_version=2, definition=_DEFINITION)
    with store.transaction() as tx:
        write_definition_rows(tx, {_FIRST: row})
        tx.execute(
            "UPDATE datasets.memo SET expires_at = now() + interval '1 microsecond' "
            "WHERE key_hash = %s",
            (_FIRST,),
        )
        assert read_definition_row(tx, _FIRST) == row
        tx.execute("UPDATE datasets.memo SET expires_at = now() WHERE key_hash = %s", (_FIRST,))
        assert read_definition_row(tx, _FIRST) is None
        assert confirm_definitions(tx, [_FIRST]) == set()
        _age(tx, _FIRST, "1 day")
        assert read_definition_row(tx, _FIRST) is None
        assert tx.fetch_one(
            "SELECT count(*) AS n FROM datasets.memo WHERE key_hash = %s", (_FIRST,)
        ) == {"n": 1}
        # An answer that mints the id again brings the row back for 12 months.
        write_definition_rows(tx, {_FIRST: row})
        assert read_definition_row(tx, _FIRST) == row
        assert _lasts_a_year(tx, _FIRST)


def test_confirm_names_registered_and_unexpired_ids_and_renews_rows(store):
    """`confirm_definitions` answers the ids with an unexpired row, renewing a row due for
    renewal, and those the registry holds with their dataset row. A registered one whose
    dataset row the daily delete removed gets its row from the registry's bytes and is
    answered too; an unknown id is left out."""
    row = DefinitionRow(identity_version=2, definition=_DEFINITION)
    registered = "spec_" + "e" * 32
    unknown = "spec_" + "f" * 32
    deleted = "spec_" + "c" * 32
    with store.transaction() as tx:
        write_definition_rows(tx, {_FIRST: row})
        _age(tx, _FIRST, "2 days")
        assert not _lasts_a_year(tx, _FIRST)
        for spec_id in (registered, deleted):
            tx.execute(
                "INSERT INTO datasets.spec_registry "
                "(spec_id, identity_version, identity_bytes, identity_digest) "
                "VALUES (%s, '2', %s, 'digest')",
                (spec_id, b'{"identity_version":2}'),
            )
        insert_dataset(tx, dataset_id=registered, identity_version="2")
        assert read_definition_row(tx, deleted) is None
        assert confirm_definitions(tx, [_FIRST, registered, unknown, deleted]) == {
            _FIRST,
            registered,
            deleted,
        }
        assert _lasts_a_year(tx, _FIRST)
        assert read_definition_row(tx, deleted) == DefinitionRow(
            identity_version=2, definition={"identity_version": 2}
        )
        assert _lasts_a_year(tx, deleted)
        assert read_definition_row(tx, registered) is None


def test_existing_definitions_names_the_ids_confirm_does_and_changes_nothing(store):
    """`existing_definitions` answers as `confirm_definitions` does but renews no row, writes no
    row back and moves no `last_used_at`, so naming an id in a request keeps nothing alive."""
    row = DefinitionRow(identity_version=2, definition=_DEFINITION)
    registered = "spec_" + "e" * 32
    deleted = "spec_" + "c" * 32
    unknown = "spec_" + "f" * 32
    with store.transaction() as tx:
        write_definition_rows(tx, {_FIRST: row})
        _age(tx, _FIRST, "2 days")
        for spec_id in (registered, deleted):
            tx.execute(
                "INSERT INTO datasets.spec_registry "
                "(spec_id, identity_version, identity_bytes, identity_digest) "
                "VALUES (%s, '2', %s, 'digest')",
                (spec_id, b'{"identity_version":2}'),
            )
        insert_dataset(tx, dataset_id=registered, identity_version="2")
        tx.execute(
            "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '30 days' "
            "WHERE dataset_id = %s",
            (registered,),
        )
        watched = (
            "SELECT (SELECT expires_at FROM datasets.memo WHERE key_hash = %s) AS expires, "
            "(SELECT last_used_at FROM datasets.v2_dataset WHERE dataset_id = %s) AS used, "
            "(SELECT count(*) FROM datasets.memo WHERE key_hash = %s) AS revived"
        )
        args = (_FIRST, registered, deleted)
        before = tx.fetch_one(watched, args)

        named = existing_definitions(tx, [_FIRST, registered, unknown, deleted])

        assert named == {_FIRST, registered}
        assert tx.fetch_one(watched, args) == before
        assert confirm_definitions(tx, [_FIRST, registered, unknown, deleted]) == named | {deleted}


def test_purge_and_ageing_leave_definition_rows(store):
    async def write() -> None:
        async with aclosing(AnswerMemo()) as memo:
            await memo.put("d" * 64, b"answer", question="aid to Kenya", datasets=(_FIRST,))
        async with aclosing(DefinitionRows()) as writer:
            await writer.write({_FIRST: DefinitionRow(identity_version=2, definition=_DEFINITION)})

    asyncio.run(write())
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.memo SET expires_at = now() - interval '1 second'")

    assert purge(store, question=None, dataset=_FIRST) == 1
    assert purge(store, question="aid to Kenya", dataset=None) == 0
    assert delete_expired_memos(store) == 0
    assert [row["key_hash"] for row in _rows(store)] == [_FIRST]
