"""One offline ingress process. Hits never call the engine."""

import asyncio
import contextvars
import hashlib
import itertools
import json
import os
import socket
import sys
from pathlib import Path
from time import monotonic as now

import uvloop
from dfo_apis.search.models.doors.request import ResolveRequest
from dfo_apis.search.runtime import durable_memo as dm
from dfo_apis.stores.database.answer_memo import AnswerMemo
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.telemetry.trace import new_trace_id, set_trace_id
from isolated import fixed_pool, frame, receive
from search.eval.bank import canonical, neutral

from search.engine.events import serialize_sse
from search.engine.response_cache_flow import CacheScope, now_ms


class Hit(CacheScope):
    def __init__(self, bundle, start):
        self._start_ms = start
        self._bundle = bundle
        self._replay = None
        self._served_timed_out = False
        self._served_degraded_leg = False

    async def render(self, data, query, stream):
        answer = self._hit(data, query=query)
        answer.diagnostics.engine_build = "unknown"
        if not stream:
            answer.diagnostics.timed_out = False
            return answer.model_dump_json(exclude_none=True).encode()
        return "".join(
            [
                serialize_sse(e)
                async for e in self.hit_events(answer, start_ms=self._start_ms, route_frame=True)
            ]
        ).encode()


def stream(i):
    return (i // 3 + i % 3) % 3 == 0


def check(body, sse, reference):
    if sse:
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: ")]
        assert events[-1]["kind"] == "done" and not events[-1]["timed_out"]
        assert sum(e["kind"] == "done" for e in events) == 1 and not any(
            e["kind"] == "error" for e in events
        )
        (answer,) = [e["response"] for e in events if e["kind"] == "response"]
        answer["diagnostics"]["timed_out"] = False
    else:
        answer = json.loads(body)
    value = neutral(answer)
    value.get("diagnostics", {}).pop("llm_usage", None)
    value.get("query_echo", {}).pop("extract_skipped", None)
    if sse:
        tail = neutral(
            events[next(j for j, e in enumerate(events) if e["kind"] == "response") + 1 :]
        )
        tail[-1].pop("elapsed_ms", None)
        tail[-1].pop("telemetry", None)
        value = [value, tail]
    assert hashlib.sha256(canonical(value).encode()).hexdigest() == reference


def identity(body, sse):
    shape = {**body, "input": {**body["input"], "query": ""}}
    return hashlib.sha256(canonical([shape, sse]).encode()).digest()


async def run(fd, sock, out):
    reader, writer = await asyncio.open_connection(sock=socket.socket(fileno=fd))
    (epoch, bodies, seeds, refs), _ = await receive(reader)
    print(
        "mode",
        os.environ["MODE"],
        "fixture",
        hashlib.sha256(canonical([bodies, refs]).encode()).hexdigest(),
        flush=True,
    )
    count = len(seeds)

    def stamp():
        return Path("/scratch/epoch").read_text()

    assert stamp() == epoch
    recipes = {identity(bodies[r["i"]], r["stream"]): r["recipe"] for r in seeds if "recipe" in r}
    for r in seeds:
        assert canonical(recipes[identity(bodies[r["i"]], r["stream"])]) == canonical(r["recipe"])
    print("recipes", len(recipes), flush=True)
    pool, connect = fixed_pool(sock)
    db = AnswerMemo()
    db._store = LiveDatasetStore(connections=pool, borrow_timeout=0.01)
    memo = dm.Memo(db)
    meter = contextvars.ContextVar("meter")
    dm._report = lambda **values: meter.get().update(values)
    ids = itertools.count()
    pending = {}

    async def replies():
        try:
            while True:
                (seq, meta), blobs = await receive(reader)
                pending.pop(seq).set_result((meta, blobs))
        finally:
            for future in pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("engine stopped"))

    pump = asyncio.create_task(replies())

    async def engine(cmd, i=0, miss=None):
        seq = next(ids)
        f = pending[seq] = asyncio.get_running_loop().create_future()
        writer.write(frame([seq, cmd, i, miss]))
        return await asyncio.wait_for(f, 120)

    async def serve(i, direct, phase):
        set_trace_id(new_trace_id())
        m = {}
        meter.set(m)
        sse = stream(i)
        start = now()
        start_ms = now_ms()
        body = bodies[i]
        req = ResolveRequest.model_validate(body)
        recipe = recipes.get(identity(body, sse)) if direct else None
        payload = None
        miss = None
        if (
            recipe
            and req.input.kind == "raw_text"
            and not req.input.studio_routing
            and not (sse and req.response_options and req.response_options.include_option_coverage)
        ):
            scope, today = recipe
            if scope["graph_generation"] == epoch and stamp() == epoch:
                request = memo.start(scope, query=req.input.query, today=today)
                assert request
                raw = await request.load()
                if (
                    raw is None
                    and m.get("memo_result") == "miss"
                    and not request.failed
                    and request.can_share
                    and request.generation is not None
                    and stamp() == epoch
                    and phase == "new"
                ):
                    miss = [[request._key(None, d) for d in (None, today)], request.generation]
                if phase == "rotate":
                    assert raw is not None
                    replacement, _ = await engine("change")
                    assert replacement != epoch and stamp() == replacement
                if (
                    raw is not None
                    and request.can_share
                    and epoch == scope["graph_generation"]
                    and stamp() == epoch
                ):
                    payload = await Hit(scope["bundle"], start_ms).render(raw, req.input.query, sse)
        hit = payload is not None
        work = {}
        if not hit:
            work, (payload,) = await engine("request", i, miss)
            assert work["calls"] == work["completed"]
        elapsed = (now() - start) * 1000
        check(payload, sse, refs[i])
        return {
            "i": i,
            "phase": phase,
            "stream": sse,
            "hit": hit,
            "ms": round(elapsed, 3),
            "front": m.get("memo_result"),
            "lookup": m.get("memo_lookup_ms"),
            "sent": miss is not None,
            "used": work.get("used", False),
            "worker": work.get("memo_result"),
            "worker_ms": work.get("memo_lookup_ms"),
            "write": work.get("memo_write"),
            "calls": work.get("calls", 0),
        }

    direct = os.environ["MODE"] == "direct"
    hot = []
    for i in range(count):
        r = await serve(i, True, "qualify")
        if r["hit"]:
            hot.append(i)
    print("eligible", hot, flush=True)
    chosen = [1, 3, 4, 7, 12, 14, 15, 17]
    assert set(chosen) <= set(hot), hot
    hot = chosen
    assert len(hot) >= 3 and any(map(stream, hot)) and not all(map(stream, hot))
    await engine("reset")
    results = [await serve(i, direct, "quiet") for i in hot * 3]
    await engine("reset")
    todo = iter(range(count, len(bodies)))

    async def load():
        for i in todo:
            # Keep each completed result visible before requesting more work.
            row = await serve(i, direct, "new")
            results.append(row)

    tasks = [asyncio.create_task(load()) for _ in range(5)]
    launch = now()
    for j, i in enumerate(itertools.islice(itertools.cycle(hot), 48)):
        due = launch + 0.125 * (j + 1)
        await asyncio.sleep(max(0, due - now()))
        busy = sum(not task.done() for task in tasks)
        started = now()
        row = await serve(i, direct, "repeat")
        row.update(scheduled_ms=round(1000 * (started - due) + row["ms"], 3), active=busy)
        results.append(row)
    await asyncio.gather(*tasks)
    print("workload complete", len(results), flush=True)
    assert (await serve(hot[0], True, "check"))["hit"]
    await engine("purge", hot[0])
    after = await serve(hot[0], True, "purged")
    assert after["front"] == "miss" and not after["hit"] and after["worker"] == "miss"
    after = await serve(hot[1], True, "rotate")
    assert after["front"] == "hit" and not after["hit"] and after["worker"] == "miss"
    after = await serve(hot[2], True, "changed")
    assert after["front"] is None and not after["hit"] and after["worker"] == "miss"
    print("purge and generation checks passed", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in results))
    db._store = None
    await db.aclose()
    pool.close_all()
    assert not connect.exhausted
    writer.write(frame([0, "end", 0, None]))
    await writer.drain()
    pump.cancel()
    await asyncio.gather(pump, return_exceptions=True)
    writer.close()


uvloop.run(run(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
