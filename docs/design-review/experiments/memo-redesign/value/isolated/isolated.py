"""Offline-only database process for the Step 1 experiment."""

import asyncio
import itertools
import json
import socket
import struct
import sys
from pathlib import Path
from time import monotonic

from dfo_data_tools.platform.memo import memo_deadline

MAX = 16 * 1024 * 1024


def frame(meta, blobs=()):
    header = json.dumps(meta, separators=(",", ":")).encode()
    chunks = [header, *blobs]
    size = sum(len(x) + 4 for x in chunks)
    if size > MAX:
        raise ValueError("oversized frame")
    return struct.pack("!I", size) + b"".join(struct.pack("!I", len(x)) + x for x in chunks)


async def receive(reader):
    (size,) = struct.unpack("!I", await reader.readexactly(4))
    if not 4 <= size <= MAX:
        raise ValueError("invalid frame")
    data = await reader.readexactly(size)
    chunks = []
    pos = 0
    while pos < size:
        (n,) = struct.unpack_from("!I", data, pos)
        pos += 4
        if pos + n > size or len(chunks) >= 3:
            raise ValueError("invalid chunk")
        chunks.append(data[pos : pos + n])
        pos += n
    return json.loads(chunks[0]), chunks[1:]


def fixed_pool(sock):
    import pg8000.dbapi
    from dfo_apis.stores.database.pool import ConnectionPool

    ready = [
        pg8000.dbapi.connect(user="postgres", database="postgres", unix_sock=str(sock))
        for _ in range(2)
    ]

    def connect():
        if not ready:
            connect.exhausted = True
            raise RuntimeError("replacement connection required")
        return ready.pop()

    connect.exhausted = False
    pool = ConnectionPool(connect=connect, size=2, max_idle_seconds=7200)
    with pool.borrow(), pool.borrow():
        pass
    return pool, connect


class Remote:
    @classmethod
    async def open(cls, sock):
        self = cls()
        parent, child = socket.socketpair()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                sys.executable, __file__, str(child.fileno()), str(sock), pass_fds=(child.fileno(),)
            )
        finally:
            child.close()
        self.pending = {}
        self.cancelled = 0
        self.ids = itertools.count()
        self.limit = asyncio.Semaphore(2)
        reader, self.writer = await asyncio.open_connection(sock=parent)
        try:
            async with asyncio.timeout(90):
                if await receive(reader) != (["ready"], []):
                    raise ValueError()
        except BaseException:
            self.writer.close()
            if self.proc.returncode is None:
                self.proc.kill()
            await self.proc.wait()
            raise
        self.reader = asyncio.create_task(self.listen(reader))
        return self

    async def listen(self, reader):
        try:
            while True:
                (seq, ok, generation), rows = await receive(reader)
                if ok == "cancelled":
                    self.cancelled += 1
                    ok = False
                f = self.pending.pop(seq)
                self.limit.release()
                if not f.done():
                    f.set_result((ok, rows, generation))
        except (EOFError, OSError, ValueError, KeyError, struct.error):
            return
        finally:
            for f in self.pending.values():
                if not f.done():
                    f.set_result((False, [], None))
                self.limit.release()
            self.pending.clear()
            self.writer.close()

    async def call(self, op, args, blobs=()):
        deadline = min(monotonic() + 0.1, memo_deadline.get())
        async with asyncio.timeout(max(0, deadline - monotonic())):
            seq = next(self.ids)
            await self.limit.acquire()
            try:
                if self.reader.done() or monotonic() >= deadline:
                    raise TimeoutError
                data = frame([seq, deadline, op, args], blobs)
                f = asyncio.get_running_loop().create_future()
                self.writer.write(data)
                self.pending[seq] = f
            except BaseException:
                self.limit.release()
                raise
            try:
                ok, rows, generation = await f
            except asyncio.CancelledError:
                if seq in self.pending and not self.writer.is_closing():
                    self.writer.write(frame([seq, 0, "cancel", None]))
                raise
            if not ok or monotonic() >= deadline:
                raise TimeoutError
            return rows, generation

    async def candidates(self, keys):
        return await self.call("read", keys)

    async def put(self, key, payload, **kwargs):
        await self.call("write", [key, kwargs], [payload])

    async def aclose(self):
        self.writer.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 5)
        except TimeoutError:
            self.proc.kill()
            await self.proc.wait()
        await self.reader


async def serve(fd, sock):

    from dfo_apis.stores.database.answer_memo import AnswerMemo
    from dfo_apis.stores.database.store import LiveDatasetStore

    if not Path(sock).is_socket():
        raise ValueError()
    pool, connect = fixed_pool(sock)
    store = AnswerMemo()
    store._store = LiveDatasetStore(connections=pool, borrow_timeout=0.01)
    reader, writer = await asyncio.open_connection(sock=socket.socket(fileno=fd))
    pending = {}

    async def work(deadline, op, args, blobs):
        memo_deadline.set(deadline)
        if deadline <= monotonic():
            raise TimeoutError
        async with asyncio.timeout(deadline - monotonic()):
            if op == "read":
                return await store.candidates(tuple(args))
            if op != "write":
                raise ValueError()
            await store.put(args[0], blobs[0], **args[1])
            return [], None

    def complete(seq, task):
        del pending[seq]
        try:
            rows, gen = task.result()
            data = frame([seq, True, gen], rows)
        except asyncio.CancelledError:
            data = frame([seq, "cancelled", None])
        except Exception:
            data = frame([seq, False, None])
        if not writer.is_closing():
            writer.write(data)

    writer.write(frame(["ready"]))
    try:
        while True:
            (seq, deadline, op, args), blobs = await receive(reader)
            if op == "cancel":
                if seq in pending:
                    pending[seq].cancel()
                continue
            if len(pending) >= 2 or seq in pending:
                raise ValueError()
            t = pending[seq] = asyncio.create_task(work(deadline, op, args, blobs))
            t.add_done_callback(lambda task, i=seq: complete(i, task))
    except (EOFError, OSError):
        pass
    finally:
        writer.close()
        for task in pending.values():
            task.cancel()
        await asyncio.gather(*pending.values(), return_exceptions=True)
        store._store = None
        await store.aclose()
        pool.close_all()
        assert not connect.exhausted


if __name__ == "__main__":
    import uvloop

    uvloop.run(serve(int(sys.argv[1]), sys.argv[2]))
