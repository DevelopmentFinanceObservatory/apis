"""Round trips, contention and maintenance against a migrated Postgres clone."""

import asyncio
import os
from contextlib import aclosing
from datetime import timedelta

import pg8000
import pytest

from dfo_apis.maintenance.cli import main
from dfo_apis.stores.database import answer_memo
from dfo_apis.stores.database.answer_memo import (
    AnswerMemo,
    delete_expired_memos,
    purge,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.memo import MemoRow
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

UNDATED = "a" * 64
DATED = "b" * 64
EXTRACTION = "c" * 64


@pytest.fixture
def store(monkeypatch):
    """Each memo call has 1 s and each of its statements 0.5 s, where the service gives them
    0.1 s and 0.05 s: they cover the worker thread's start, a cold dial, a full garbage
    collection and a slow write on a loaded runner. The tests that refuse a call refuse it by a
    statement timeout or a purge lock, not the budget."""
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 1.0)
    monkeypatch.setattr(answer_memo, "_STATEMENT_TIMEOUT", "500ms")
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    params = live_params()
    for key, value in params.items():
        monkeypatch.setenv(key.replace("MIGRATOR", "RUNTIME"), value)
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_priority_retention_replacement_and_purge(store):
    async def run():
        async with aclosing(AnswerMemo()) as writer:
            await writer.put(DATED, b"dated", question="one", datasets=("spec_a",))
            await writer.put(UNDATED, b"\x00\xff", question="two", datasets=("spec_b", "spec_c"))
            await writer.put(EXTRACTION, b"reading", question="one", datasets=(), kind="extraction")

        async with aclosing(AnswerMemo()) as reader:
            assert await reader.get((UNDATED, DATED)) == b"\x00\xff"
            assert await reader.get((EXTRACTION,)) == b"reading"
            with store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT kind, expires_at - created_at AS ttl FROM datasets.memo"
                )
                assert sorted(row["kind"] for row in rows) == ["answer", "answer", "extraction"]
                assert all(row["ttl"] == timedelta(days=7) for row in rows)
                tx.execute(
                    "UPDATE datasets.memo SET expires_at = now() WHERE key_hash = %s", (UNDATED,)
                )
            assert await reader.get((UNDATED, DATED)) == b"dated"
            assert await reader.get((UNDATED,)) is None
            await reader.put(UNDATED, b"new", question="two", datasets=("spec_b", "spec_c"))
            assert await reader.get((UNDATED,)) == b"new"
            await reader.put(UNDATED, b"race", question="two", datasets=())
            assert await reader.get((UNDATED,)) == b"new"
            assert purge(store, question=None, dataset="spec_c") == 1
            assert purge(store, question="one", dataset=None) == 2
            assert await reader.get((UNDATED, DATED, EXTRACTION)) is None

    asyncio.run(run())


def test_candidate_order_and_metadata_survive_binary_and_empty_payloads(store):
    async def run():
        binary = bytes(range(256)) * 512
        async with aclosing(AnswerMemo()) as memo:
            await memo.put(UNDATED, binary, question="one", datasets=())
            await memo.put(DATED, b"", question="one", datasets=())
            assert await memo.candidates((DATED, EXTRACTION, UNDATED)) == (
                [b"", binary],
                0,
            )
            assert purge(store, question="one", dataset=None) == 2
            assert await memo.candidates((UNDATED, DATED)) == ([], 1)

    asyncio.run(run())


def test_cleanup_handles_batches(store):
    with store.transaction() as tx:
        tx.execute("""
            INSERT INTO datasets.memo (key_hash, kind, payload, question_hash, datasets, expires_at, versions_hash)
            SELECT n::text, 'answer', 'data', 'q', '{}', now(), 'v' FROM generate_series(1, 501) n
        """)
    assert delete_expired_memos(store) == 501
    assert delete_expired_memos(store) == 0


def test_statement_timeout_releases_connection_for_next_call(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            assert await memo.get((UNDATED,)) is None
            with store.transaction() as tx:
                tx.execute("LOCK TABLE datasets.memo IN ACCESS EXCLUSIVE MODE")
                with pytest.raises(pg8000.DatabaseError) as error:
                    await memo.get((UNDATED,))
                assert error.value.args[0]["C"] == "57014"
            await memo.put(UNDATED, b"ok", question="one", datasets=())
            assert await memo.get((UNDATED,)) == b"ok"

    asyncio.run(run())


def test_admin_purges_normalised_text_and_ageing_survives_backout(store, capsys):
    async def write():
        async with aclosing(AnswerMemo()) as memo:
            await memo.put(DATED, b"private", question="private wording", datasets=())

    asyncio.run(write())
    assert main(["admin", "purge", "--question", "   private    wording "]) == 0
    assert "private" not in capsys.readouterr().out
    with store.transaction() as tx:
        assert tx.fetch_one("SELECT 1 FROM datasets.memo") is None

    # Only the test's disposable clone loses its table.
    conn = connect_live()
    try:
        conn.run("DROP TABLE datasets.memo")
        conn.commit()
    finally:
        conn.close()
    assert delete_expired_memos(store) == 0


def test_purge_fences_in_flight_writes_even_when_only_local_entries_exist(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            value, initial = await memo.candidates((UNDATED,))
            assert value == []
            assert purge(store, question="one", dataset=None) == 0
            await memo.put(UNDATED, b"stale", question="one", datasets=(), generation=initial)
            value, current = await memo.candidates((UNDATED,))
            assert value == [] and current > initial
            await memo.put(
                UNDATED, b"fresh", question="one", datasets=("spec_a",), generation=current
            )
            assert await memo.candidates((UNDATED,)) == ([b"fresh"], current)
            assert purge(store, question=None, dataset="spec_a") == 1
            await memo.put(
                UNDATED, b"stale", question="one", datasets=("spec_a",), generation=current
            )
            value, newer = await memo.candidates((UNDATED,))
            assert value == [] and newer > current

    asyncio.run(run())


def test_lookup_during_purge_cannot_read_the_old_answer_with_a_new_generation(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            await memo.put(UNDATED, b"old", question="one", datasets=())
            _, initial = await memo.candidates((UNDATED,))
            with store.transaction() as tx:
                # The sequence change is already visible to other connections.
                # The delete stays invisible to those connections until commit.
                tx.execute("SELECT pg_advisory_xact_lock(%s)", (0x44464F4D454D4F,))
                tx.execute("DELETE FROM datasets.memo")
                tx.execute("SELECT nextval('datasets.memo_purges')")
                with pytest.raises(TimeoutError):
                    await memo.candidates((UNDATED,))
            value, current = await memo.candidates((UNDATED,))
            assert value == [] and current > initial

    asyncio.run(run())


def test_different_pins_publish_independently_and_purge_together(store):
    from dfo_apis.search.runtime.durable_memo import memo_key

    async def run():
        old_key = memo_key(scope={"engine_model": "v1"}, query="q", as_of=None)
        new_key = memo_key(scope={"engine_model": "v2"}, query="q", as_of=None)
        async with aclosing(AnswerMemo()) as app, aclosing(AnswerMemo()) as peer:
            await peer.put(new_key, b"new", question="q", datasets=())
            await app.put(old_key, b"late", question="q", datasets=())
            assert await app.get((new_key,)) == b"new"
            assert await peer.get((old_key,)) == b"late"
            with store.transaction() as tx:
                assert (
                    tx.fetch_one(
                        "SELECT 1 FROM datasets.memo WHERE kind = 'model' OR versions_hash <> key_hash"
                    )
                    is None
                )
            assert purge(store, question="q", dataset=None) == 2
            assert await app.candidates((old_key, new_key)) == ([], 1)

    asyncio.run(run())


def test_overlapping_publications_keep_the_first_complete_answer(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            await asyncio.gather(
                *(memo.put(UNDATED, payload, question="q", datasets=()) for payload in (b"a", b"b"))
            )
            winner = await memo.get((UNDATED,))
            assert winner in (b"a", b"b")
            await memo.put(UNDATED, b"late", question="q", datasets=())
            assert await memo.get((UNDATED,)) == winner

    asyncio.run(run())


def test_legacy_model_rows_never_block_or_supply_pinned_results(store):
    legacy = "model:" + "d" * 64
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.memo (key_hash, kind, payload, datasets, versions_hash) "
            "VALUES (%s, 'model', 'v1', '{}', '')",
            (legacy,),
        )

    async def run():
        async with aclosing(AnswerMemo()) as memo:
            with store.transaction() as tx:
                tx.execute("UPDATE datasets.memo SET payload = 'v2' WHERE kind = 'model'")
                await memo.put(UNDATED, b"answer", question="q", datasets=())
                await memo.put(EXTRACTION, b"reading", question="q", datasets=(), kind="extraction")
                assert await memo.candidates((legacy, UNDATED, EXTRACTION)) == (
                    [b"answer", b"reading"],
                    0,
                )
            with store.transaction() as tx:
                assert tx.fetch_one("SELECT payload FROM datasets.memo WHERE kind='model'") == {
                    "payload": b"v2"
                }
                tx.execute("UPDATE datasets.memo SET expires_at = now() WHERE kind='model'")
            assert delete_expired_memos(store) == 1
            assert await memo.candidates((UNDATED, EXTRACTION)) == ([b"answer", b"reading"], 0)

    asyncio.run(run())


def test_dataset_purge_removes_earlier_untagged_readings(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            await memo.put(EXTRACTION, b"reading", question="one", datasets=(), kind="extraction")
            await memo.put(DATED, b"answer", question="one", datasets=("spec_a",))
            await memo.put(UNDATED, b"other", question="two", datasets=(), kind="extraction")
            assert purge(store, question=None, dataset="spec_a") == 2
            assert await memo.get((DATED, EXTRACTION)) is None
            assert await memo.get((UNDATED,)) == b"other"

    asyncio.run(run())


def test_memo_commit_lost_reply_discards_connection_without_retry(store, monkeypatch):
    from dfo_apis.stores.database.errors import DatasetStoreConnectionError

    original = pg8000.legacy.Connection.commit
    commits = []

    def lost_reply(conn):
        result = original(conn)
        commits.append(conn)
        if len(commits) == 1:
            raise RuntimeError("lost commit reply")
        return result

    monkeypatch.setattr(pg8000.legacy.Connection, "commit", lost_reply)

    async def run():
        async with aclosing(AnswerMemo()) as memo:
            with pytest.raises(DatasetStoreConnectionError, match="commit outcome unknown"):
                await memo.put(DATED, b"saved", question="one", datasets=())
            assert len(commits) == 1
            assert await memo.get((DATED,)) == b"saved"
            assert len(commits) == 2
            assert commits[0] is not commits[1]

    asyncio.run(run())


def test_batch_uses_one_commit_preserves_metadata_and_fences_old_generation(store, monkeypatch):
    commits = []
    commit = pg8000.legacy.Connection.commit

    def count(conn):
        commits.append(conn)
        return commit(conn)

    answer = MemoRow(key="a", kind="answer", payload=b"\x00\xff", datasets=("spec_a", "spec_b"))
    reading = MemoRow(key="b", kind="extraction", payload=b"", datasets=())
    keys = (answer.key, reading.key)

    async def run():
        async with aclosing(AnswerMemo()) as memo:
            _, generation = await memo.candidates(keys)
            monkeypatch.setattr(pg8000.legacy.Connection, "commit", count)
            await memo.put_many((answer, reading), question="one", generation=generation)
            assert len(commits) == 1
            assert await memo.candidates(keys) == ([answer.payload, reading.payload], generation)
            with store.transaction() as tx:
                assert tx.fetch_all(
                    "SELECT kind, datasets FROM datasets.memo ORDER BY key_hash"
                ) == [
                    {"kind": "answer", "datasets": ["spec_a", "spec_b"]},
                    {"kind": "extraction", "datasets": []},
                ]
            assert purge(store, question=None, dataset="spec_b") == 2
            await memo.put_many((reading, answer), question="one", generation=generation)
            rows, current = await memo.candidates(keys)
            assert not rows and current > generation

    asyncio.run(run())


def test_overlapping_batches_keep_the_same_first_fill_for_both_rows(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:

            async def publish(value, keys):
                rows = tuple(
                    MemoRow(key=key, kind="extraction", payload=value, datasets=()) for key in keys
                )
                await memo.put_many(rows, question="one", generation=0)

            await asyncio.gather(publish(b"x", ("a", "b")), publish(b"y", ("b", "a")))
            rows, _ = await memo.candidates(("a", "b"))
            assert rows in ([b"x", b"x"], [b"y", b"y"])

    asyncio.run(run())
