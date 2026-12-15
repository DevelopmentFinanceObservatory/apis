"""Destructive test only in the throwaway experiment DB."""

import asyncio
import sys
import uuid
from pathlib import Path
from time import monotonic

import pg8000.dbapi
import uvloop
from dfo_apis.search.runtime.durable_memo import Memo
from dfo_apis.stores.database.answer_memo import purge
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.memo import memo_deadline
from isolated import Remote


async def run():
    sock = Path(sys.argv[1])
    assert str(sock) == "/dbsock/.s.PGSQL.5432"
    pool = ConnectionPool(
        connect=lambda: pg8000.dbapi.connect(
            user="postgres", database="postgres", unix_sock=str(sock)
        ),
        size=2,
        max_idle_seconds=7200,
    )
    local = LiveDatasetStore(connections=pool)
    with local.transaction() as tx:
        assert tx.fetch_one("select current_database() as db")["db"] == "postgres"
    remote = await Remote.open(sock)
    memo = Memo(remote)
    q = "control " + uuid.uuid4().hex

    def req():
        return memo.start({"graph_generation": "offline"}, query=q, today="2026-12-15")

    async def blocked(tx, job):
        # Wait until this child is blocked inside SQL on our table lock.
        async with asyncio.timeout(0.04):
            while not tx.fetch_one(
                "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE relation='datasets.memo'::regclass AND NOT granted) AS waiting"
            )["waiting"]:
                assert not job.done()
                await asyncio.sleep(0.001)
        assert not job.done() and remote.pending

    try:
        seed = req()
        assert await seed.load() is None
        await seed.publish(b'"first"')
        assert await req().load() == b'"first"'
        read = remote.candidates
        captured = asyncio.Event()
        deliver = asyncio.Event()

        async def hold(keys):
            reply = await read(keys)
            captured.set()
            await deliver.wait()
            return reply

        remote.candidates = hold
        old = req()
        pending = asyncio.create_task(old.load())
        await asyncio.wait_for(captured.wait(), 2)
        remote.candidates = read
        assert purge(local, question=q, dataset=None) == 1
        fresh = req()
        assert await fresh.load() is None and fresh.generation > seed.generation
        deliver.set()
        assert await pending is None and old.failed
        key = seed._key(None, None)
        await remote.put(key, b"old", question=q, datasets=(), generation=seed.generation)
        assert await read((key,)) == ([], fresh.generation)
        print("purge, late reply, stale generation passed")
        for _ in range(2):
            await remote.limit.acquire()
        token = memo_deadline.set(monotonic() + 0.015)
        try:
            await remote.put(key, b"expired", question=q, datasets=(), generation=fresh.generation)
            raise AssertionError("expired write")
        except TimeoutError:
            pass
        finally:
            memo_deadline.reset(token)
            for _ in range(2):
                remote.limit.release()
        assert await read((key,)) == ([], fresh.generation)
        print("queued expiry passed")
        with local.transaction() as tx:
            tx.execute("LOCK TABLE datasets.memo IN ACCESS EXCLUSIVE MODE")
            job = asyncio.create_task(
                remote.put(key, b"cancelled", question=q, datasets=(), generation=fresh.generation)
            )
            await blocked(tx, job)
            job.cancel()
            try:
                await job
                raise AssertionError("lost cancellation")
            except asyncio.CancelledError:
                pass
            async with asyncio.timeout(0.02):
                while remote.pending:
                    await asyncio.sleep(0.001)
        assert remote.cancelled == 1
        await asyncio.sleep(0.12)
        assert await read((key,)) == ([], fresh.generation)
        await fresh.publish(b'"new"')
        assert await req().load() == b'"new"'
        print("cancel while blocked and recovery passed")
        with local.transaction() as tx:
            tx.execute("LOCK TABLE datasets.memo IN ACCESS EXCLUSIVE MODE")
            job = asyncio.create_task(req().load())
            await blocked(tx, job)
            remote.proc.kill()
            assert await job is None
        assert memo.failures == 1 and not remote.pending
        print("child loss failed open")
    finally:
        await remote.aclose()
        pool.close_all()


if __name__ == "__main__":
    uvloop.run(run())
