"""Run in a fresh process against a disposable, empty local memo database."""

import asyncio
import contextvars
import hashlib
import json
import os
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from time import perf_counter as now

import uvloop
from isolated import fixed_pool

from search.eval import bank_cli as b

root, sock, out = map(Path, sys.argv[1:4])
size = int(sys.argv[4])
assert size >= 6 and size % 6 == 0
pace = float(sys.argv[5])
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
os.environ["DFO_V2_ANSWER_MEMO"] = "false"
mode = os.environ["ADAPTER"]
assert mode == "thread"
if mode == "thread":
    pool, connect = fixed_pool(sock)


def cpu_seconds():
    return int(Path("/sys/fs/cgroup/cpu.stat").read_text().split("usage_usec ")[1].split()[0]) / 1e6


class Done(Exception):
    pass


orig = b.offline


def offline(bank):
    os.environ.update(
        SEARCH_RESPONSE_CACHE_ENABLED="true",
        SEARCH_LLM_MEMO_MAX_BYTES="16777216",
        SEARCH_EXTRACT_STORE="memory",
    )
    return orig(bank)


b.offline = offline


async def run(bank, client, requests, **kwargs):
    from dfo_apis.search.runtime import durable_memo as dm
    from dfo_apis.search.runtime.config import settings
    from dfo_apis.search.runtime.response_cache import ResponseCache
    from dfo_apis.stores.database.answer_memo import AnswerMemo
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
    from dfo_data_tools.platform.generation.stamp import GenerationStamp
    from fastapi import Request
    from search.eval.bank import canonical, neutral
    from search.eval.bank_model import BankModel

    from search.engine.app import build_extraction_store, build_memo
    from search.engine.deps import SEARCH_DEPS_SLOT
    from search.engine.response_cache_memo import PartMemo
    from search.eval.runner import DEGRADED_LEG_HEADER, RESOLVE_PATH

    assert settings().response_cache_enabled and settings().llm_memo_max_bytes > 0
    app = client._transport.app
    deps = SEARCH_DEPS_SLOT(Request({"type": "http", "app": app}))
    # Frozen graph replies do not carry a serving token. Give each cold arm its own.
    type(UNKNOWN_GENERATION).stamp = lambda self: GenerationStamp(token=generation)
    from search.engine.memo_keys import engine_digest

    assert await asyncio.to_thread(engine_digest)
    store = AnswerMemo()
    store._store = LiveDatasetStore(connections=pool, borrow_timeout=0.01)
    cv = contextvars.ContextVar("meter")
    import search.engine.app as engine_app

    serialize = engine_app.serialize_sse

    def capture(event):
        if event.kind == "done":
            cv.get()["degraded"] = event.degraded_leg
        return serialize(event)

    engine_app.serialize_sse = capture
    original = bank.sample

    async def sample(key, fetch):
        r = cv.get()
        r["calls"] += 1
        if pace:
            await asyncio.sleep(pace)
        result = await original(key, fetch)
        r["completed"] += 1
        u = result[1]
        if isinstance(u, dict) and "input_tokens" in u:
            r["tokens"] += u["input_tokens"] + (u.get("output_tokens") or 0)
        elif isinstance(u, int):
            r["tokens"] += u
        else:
            r["unknown"] += 1
        return result

    bank.sample = sample
    report = dm._report

    def trace(**kw):
        for key in ["memo_result", "memo_lookup_ms", "memo_write"]:
            if key in kw:
                cv.get()[key] = kw[key]
        if kw.get("memo_reading") == "hit":
            cv.get()["reading_hits"] += 1
        if kw.get("memo_reading") in ("fault", "backoff"):
            cv.get()["reading_errors"] += 1
        report(**kw)

    dm._report = trace
    exp = json.loads((root / "manifest.json").read_text())["answers"]

    def weight(k):
        u = exp[k]["answer"].get("diagnostics", {}).get("llm_usage") or {}
        return u.get("input_tokens", 0) + u.get("output_tokens", 0), k

    def rank(k):
        return hashlib.sha256(("2026-12-07:" + k).encode()).digest()

    keys = sorted((k for k, q in requests.items() if q["input"]["kind"] == "raw_text"), key=weight)
    groups = [
        sorted(keys[len(keys) * i // 3 : len(keys) * (i + 1) // 3], key=rank) for i in range(3)
    ]
    # Interleave equal-size low, middle and high token strata.
    cases = [g[i] for i in range(size // 3) for g in groups]
    assert len({" ".join(requests[k]["input"]["query"].casefold().split()) for k in cases}) == size

    def clean(a):
        a.get("diagnostics", {}).pop("llm_usage", None)
        a.get("query_echo", {}).pop("extract_skipped", None)
        return canonical(a)

    expected = {k: clean(exp[k]["answer"]) for k in cases}
    # A second decoded manifest keeps ~309,000 objects alive through every full GC.
    exp.clear()

    # HTTPX buffers streams. Time response delivery at ASGI send, before completion.
    async def timed(scope, receive, send):
        async def watch(message):
            if message["type"] == "http.response.body" and b'"kind":"response"' in message.get(
                "body", b""
            ):
                cv.get().setdefault("response_at", now())
            await send(message)

        await app(scope, receive, watch)

    client._transport.app = timed
    answers = {}

    async def one(i):
        k = cases[i]
        stream = (i // 3 + i % 3) % 3 == 0
        r = {
            "i": i,
            "stream": stream,
            "calls": 0,
            "tokens": 0,
            "unknown": 0,
            "reading_errors": 0,
            "reading_hits": 0,
            "completed": 0,
        }
        token = cv.set(r)
        begin = now()
        try:
            async with asyncio.timeout(90):
                res = await client.post(
                    RESOLVE_PATH,
                    json=requests[k],
                    headers={"Accept": "text/event-stream" if stream else "application/json"},
                )
            r["ms"] = round((now() - begin) * 1000, 3)
            bank.check()
            assert res.status_code == 200
            assert res.headers.get(DEGRADED_LEG_HEADER) != "1"
            if phase == "serve":
                if stream:
                    assert r["degraded"] is False and "response_at" in r
                r["wire"] = res.content
                return r
            if stream:
                events = [
                    json.loads(line[6:])
                    for line in res.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert (
                    events[-1]["kind"] == "done"
                    and not events[-1].get("timed_out")
                    and all(e["kind"] != "error" for e in events)
                )
                assert sum(e["kind"] == "done" for e in events) == 1
                (a,) = [e["response"] for e in events if e["kind"] == "response"]
                assert r["degraded"] is False
                assert "response_at" in r
                r["response_ms"] = round((r.pop("response_at") - begin) * 1000, 3)
                # Same terminal timeout propagation as the buffered consumer.
                a["diagnostics"]["timed_out"] = events[-1]["timed_out"]
            else:
                a = res.json()
            assert not a.get("diagnostics", {}).get("timed_out")
            value = neutral(a)
            payload = clean(value)
            if stream:
                tail = neutral(
                    events[next(j for j, e in enumerate(events) if e["kind"] == "response") + 1 :]
                )
                tail[-1].pop("elapsed_ms", None)
                tail[-1].pop("telemetry", None)
                payload = canonical([value, tail])
            else:
                assert payload == expected[k]
            r["signature"] = hashlib.sha256(
                payload if isinstance(payload, bytes) else payload.encode()
            ).hexdigest()
            if enabled:
                assert payload == answers[n, i, False, "reference"]
            answers[n, i, enabled, phase] = payload
            return r
        finally:
            cv.reset(token)

    import socket

    from dfo_apis.stores.database.answer_memo import purge
    from isolated import frame, receive

    original_load = dm.MemoRequest.load

    async def observe(self, reading=None):
        if reading is None:
            cv.get()["recipe"] = [self.scope, self.today]
        return await original_load(self, reading)

    dm.MemoRequest.load = observe

    def advance():
        token = uuid.uuid4().hex
        tmp = Path("/scratch/epoch.next")
        tmp.write_text(token)
        tmp.replace("/scratch/epoch")
        return token

    generation = advance()

    def reset(enabled):
        cache = ResponseCache()
        if enabled:
            cache.durable = dm.Memo(store)
        model = BankModel(bank)
        model._memo = build_memo()
        model.extraction_store = build_extraction_store("memory")
        SEARCH_DEPS_SLOT.set(
            app, replace(deps, llm=model, response_cache=cache, part_memo=PartMemo())
        )

    reset(False)
    n = 6
    enabled = False
    phase = "reference"
    for i in range(size):
        await one(i)
    print("reference complete", flush=True)
    enabled = True
    reset(True)
    phase = "seed"
    seed = [await one(i) for i in range(size // 2)]
    for i, r in enumerate(seed):
        if r.get("memo_write") == "fault" or r.get("memo_result") != "miss":
            reset(True)
            seed[i] = await one(i)
    print("seed complete", sum(r.get("memo_write") == "fault" for r in seed), flush=True)
    a, c = socket.socketpair()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "/trial/front.py",
        str(c.fileno()),
        str(sock),
        str(out),
        pass_fds=(c.fileno(),),
    )
    c.close()
    reader, writer = await asyncio.open_connection(sock=a)
    writer.write(
        frame(
            [
                generation,
                [requests[k] for k in cases],
                seed,
                [
                    hashlib.sha256(answers[n, i, False, "reference"].encode()).hexdigest()
                    for i in range(size)
                ],
            ]
        )
    )

    forwarded = contextvars.ContextVar("forwarded", default=None)
    read = store.candidates

    async def accept(keys):
        offer = forwarded.get()
        if offer is not None and not cv.get().get("checked"):
            cv.get()["checked"] = True
            if list(keys) == offer[0]:
                cv.get()["used"] = True
                return [], offer[1]
        return await read(keys)

    store.candidates = accept

    async def resolve(seq, i, miss):
        forwarded.set(miss)
        r = await one(i)
        r.pop("recipe", None)

        body = r.pop("wire")
        writer.write(frame([seq, r], [body]))
        await writer.drain()

    phase = "serve"
    async with asyncio.TaskGroup() as group:
        while True:
            (seq, cmd, i, miss), _ = await asyncio.wait_for(receive(reader), timeout=180)
            if cmd == "end":
                break
            if cmd == "reset":
                reset(True)
            elif cmd == "purge":
                assert (
                    purge(
                        store._store,
                        question=dm.normalise_query(requests[cases[i]]["input"]["query"]),
                        dataset=None,
                    )
                    > 0
                )
            elif cmd == "change":
                generation = advance()
                reset(True)
            else:
                assert cmd == "request"
                group.create_task(resolve(seq, i, miss))
                continue
            writer.write(frame([seq, generation]))
    writer.close()
    assert await proc.wait() == 0
    bank.check()
    store._store = None
    await store.aclose()
    pool.close_all()
    assert not connect.exhausted
    raise Done


b.post_cases = run
try:
    b.run(root, recording=False, concurrency=2)
except Done:
    print("COMPLETE")
