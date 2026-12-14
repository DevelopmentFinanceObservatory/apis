"""Round trips, contention and maintenance against a migrated Postgres clone."""

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from datetime import timedelta

import pg8000
import pytest

from dfo_apis.maintenance.cli import main
from dfo_apis.stores.database.answer_memo import (
    AnswerMemo,
    _observe,
    _StaleObservation,
    delete_expired_memos,
    purge,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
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
            await reader.put(
                UNDATED, b"upgrade", question="two", datasets=("spec_c",), versions_hash="v2"
            )
            assert await reader.get((UNDATED,)) == b"upgrade"
            assert purge(store, question=None, dataset="spec_c") == 1
            assert purge(store, question="one", dataset=None) == 2
            assert await reader.get((UNDATED, DATED, EXTRACTION)) is None

    asyncio.run(run())


def test_candidate_order_and_metadata_survive_binary_and_empty_payloads(store):
    async def run():
        versions = {"engine": "v1"}
        binary = bytes(range(256)) * 512
        async with aclosing(AnswerMemo()) as memo:
            assert await memo.observe(versions, expected={})
            await memo.put(UNDATED, binary, question="one", datasets=())
            await memo.put(DATED, b"", question="one", datasets=())
            assert await memo.candidates((DATED, EXTRACTION, UNDATED), models=("engine",)) == (
                [b"", binary],
                0,
                versions,
            )
            assert purge(store, question="one", dataset=None) == 2
            assert await memo.candidates((UNDATED, DATED), models=("engine",)) == ([], 1, versions)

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
            value, initial, _ = await memo.lookup((UNDATED,))
            assert value is None
            assert purge(store, question="one", dataset=None) == 0
            await memo.put(UNDATED, b"stale", question="one", datasets=(), generation=initial)
            value, current, _ = await memo.lookup((UNDATED,))
            assert value is None and current > initial
            await memo.put(
                UNDATED, b"fresh", question="one", datasets=("spec_a",), generation=current
            )
            assert await memo.lookup((UNDATED,)) == (b"fresh", current, {})
            assert purge(store, question=None, dataset="spec_a") == 1
            await memo.put(
                UNDATED, b"stale", question="one", datasets=("spec_a",), generation=current
            )
            value, newer, _ = await memo.lookup((UNDATED,))
            assert value is None and newer > current

    asyncio.run(run())


def test_lookup_during_purge_cannot_read_the_old_answer_with_a_new_generation(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            await memo.put(UNDATED, b"old", question="one", datasets=())
            _, initial, _ = await memo.lookup((UNDATED,))
            with store.transaction() as tx:
                # The sequence change is already visible to other connections.
                # The delete stays invisible to those connections until commit.
                tx.execute("SELECT pg_advisory_xact_lock(%s)", (0x44464F4D454D4F,))
                tx.execute("DELETE FROM datasets.memo")
                tx.execute("SELECT nextval('datasets.memo_purges')")
                with pytest.raises(TimeoutError):
                    await memo.lookup((UNDATED,))
            value, current, _ = await memo.lookup((UNDATED,))
            assert value is None and current > initial

    asyncio.run(run())


def test_versions_shared_across_apps_fence_stale_writes_and_outlive_answers(store):
    async def run():
        versions = {"engine": "v1", "router": "v1"}
        async with aclosing(AnswerMemo()) as app, aclosing(AnswerMemo()) as peer:
            assert await app.observe(versions, expected={})
            assert await peer.lookup((UNDATED,), models=("engine", "unseen")) == (
                None,
                0,
                {"engine": "v1"},
            )
            with store.transaction() as tx:
                tx.execute("UPDATE datasets.memo SET expires_at = now() + interval '10 minutes'")
            await peer.put(UNDATED, b"v1", question="q", datasets=(), versions=versions)
            with store.transaction() as tx:
                assert (
                    tx.fetch_one("""
                    SELECT 1 FROM datasets.memo WHERE kind = 'model' AND
                        (question_hash IS NOT NULL OR expires_at < (
                            SELECT expires_at FROM datasets.memo WHERE kind = 'answer'
                        )) LIMIT 1
                """)
                    is None
                )
            assert await peer.observe({"engine": "v2"}, expected=versions)
            assert not await app.observe(
                {"engine": "v3", "router": "v3", "binder": "v1"}, expected=versions
            )
            assert await app.lookup((UNDATED,), models=("engine", "router", "binder")) == (
                b"v1",
                0,
                {"engine": "v2", "router": "v1"},
            )
            await app.put(DATED, b"late", question="q", datasets=(), versions=versions)
            assert await peer.get((DATED,)) is None
            assert purge(store, question="q", dataset=None) == 1
            assert await peer.lookup((UNDATED,), models=("engine",)) == (None, 1, {"engine": "v2"})

    asyncio.run(run())


def test_overlapping_observers_cannot_both_replace_the_same_revision(store):
    async def run():
        async with aclosing(AnswerMemo()) as memo:
            initial = {"engine": "v1"}
            assert await memo.observe(initial, expected={})
            revisions = [{"engine": "v2"}, {"engine": "v3"}]
            results = await asyncio.gather(
                *(memo.observe(revision, expected=initial) for revision in revisions)
            )
            assert sorted(results) == [False, True]
            winner = revisions[results.index(True)]
            assert await memo.observe(winner, expected=initial)
            assert await memo.lookup((), models=("engine",)) == (None, 0, winner)

    asyncio.run(run())


def test_same_revision_publications_share_model_locks(store):
    async def run():
        versions = {"engine": "v1", "router": "v2"}
        async with aclosing(AnswerMemo()) as memo:
            assert await memo.observe(versions, expected={})
            with store.transaction() as tx:
                # A different publisher has validated these revisions and
                # is still holding its shared locks until its answer commits.
                rows = tx.fetch_all(
                    "SELECT key_hash, expires_at FROM datasets.memo "
                    "WHERE kind = 'model' ORDER BY key_hash FOR SHARE"
                )
                assert len(rows) == 2
                assert await memo.observe(versions, expected={})
                await memo.put(UNDATED, b"answer", question="q", datasets=(), versions=versions)
                await memo.put(
                    EXTRACTION,
                    b"reading",
                    question="q",
                    datasets=(),
                    versions=versions,
                    kind="extraction",
                )
                assert await memo.get((UNDATED,)) == b"answer"
                assert await memo.get((EXTRACTION,)) == b"reading"
            with store.transaction() as tx:
                assert (
                    tx.fetch_all(
                        "SELECT key_hash, expires_at FROM datasets.memo "
                        "WHERE kind = 'model' ORDER BY key_hash"
                    )
                    == rows
                )
                assert (
                    tx.fetch_one("""
                    SELECT 1 FROM datasets.memo WHERE kind <> 'model' AND
                        expires_at - created_at <> interval '168 hours' LIMIT 1
                """)
                    is None
                )

    asyncio.run(run())


def test_revision_changes_while_publisher_waits_for_shared_lock(store):
    def validate():
        with store.transaction() as tx:
            _observe(tx, {"engine": "v1"}, {})

    validate()
    holder = connect_live()
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                holder.run("UPDATE datasets.memo SET payload = 'v2' WHERE kind = 'model'")
                pending = worker.submit(validate)
                deadline = time.monotonic() + 5
                while not holder.run("""
                    SELECT 1 FROM pg_locks
                     WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
                """):
                    assert time.monotonic() < deadline, "publisher never waited for the revision"
                    time.sleep(0.01)
            finally:
                holder.commit()
            with pytest.raises(_StaleObservation):
                pending.result()
    finally:
        holder.close()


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

    original = pg8000.legacy.Connection.execute_simple
    commits = []

    def lost_reply(conn, sql):
        result = original(conn, sql)
        if sql.lower() == "commit":
            commits.append(conn)
            if len(commits) == 1:
                raise RuntimeError("lost commit reply")
        return result

    monkeypatch.setattr(pg8000.legacy.Connection, "execute_simple", lost_reply)

    async def run():
        async with aclosing(AnswerMemo()) as memo:
            with pytest.raises(DatasetStoreConnectionError, match="commit outcome unknown"):
                await memo.put(DATED, b"saved", question="one", datasets=())
            assert len(commits) == 1
            assert await memo.get((DATED,)) == b"saved"
            assert len(commits) == 2
            assert commits[0] is not commits[1]

    asyncio.run(run())
