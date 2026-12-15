"""Compare same-interpreter and separate-process work on a disposable Unix socket."""

import asyncio
import math
import sys
import threading
import time
from pathlib import Path
from time import perf_counter as now

import pg8000.dbapi
import uvloop
from dfo_apis.stores.database.answer_memo import AnswerMemo
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore


def compute():
    while not stop.is_set():
        sum(i * i for i in range(3000))


def p95(x):
    return round(sorted(x)[math.ceil(0.95 * len(x)) - 1], 3)


async def run():
    socket = Path(sys.argv[1]).resolve(strict=True)
    if (
        not socket.is_socket()
        or socket.name != ".s.PGSQL.56493"
        or not (socket.parent / "db" / "PG_VERSION").exists()
    ):
        raise ValueError("use the disposable cluster from the reproduction instructions")
    pool = ConnectionPool(
        connect=lambda: pg8000.dbapi.connect(
            user="postgres", database="postgres", unix_sock=str(socket)
        ),
        size=2,
        max_idle_seconds=7200,
    )
    store = AnswerMemo()
    store._store = LiveDatasetStore(connections=pool, borrow_timeout=0.01)
    orig = store._transaction

    def measure(op, deadline):
        a = now()
        b = time.thread_time()
        try:
            return orig(op, deadline)
        finally:
            transaction.append((1000 * (now() - a), 1000 * (time.thread_time() - b)))

    store._transaction = measure
    keys = ("z" * 64, "y" * 64)
    transaction = []
    for _ in range(20):
        assert (await store.candidates(keys))[0] == []
    for mode in ("idle", "process", "thread", "thread", "process", "idle"):
        stop.clear()
        if mode == "process":
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "while True: sum(i*i for i in range(3000))"
            )
        if mode == "thread":
            thread = threading.Thread(target=compute, daemon=True)
            thread.start()
        try:
            await asyncio.sleep(0.15)
            transaction = []
            times = []
            faults = 0
            for _ in range(80):
                start = now()
                try:
                    assert (await store.candidates(keys))[0] == []
                except TimeoutError:
                    faults += 1
                times.append(1000 * (now() - start))
            await asyncio.sleep(0.2)
            print(
                mode,
                len(transaction),
                p95(times),
                p95([x[0] for x in transaction]),
                p95([x[1] for x in transaction]),
                sum(t >= 30 for t in times),
                faults,
                flush=True,
            )
        finally:
            stop.set()
            if mode == "thread":
                thread.join()
            if mode == "process":
                proc.terminate()
                await proc.wait()
    store._store = None
    await store.aclose()
    pool.close_all()


if __name__ == "__main__":
    stop = threading.Event()
    uvloop.run(run())
