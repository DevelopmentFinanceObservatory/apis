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
assert mode in ("thread", "process")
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
    if mode == "process":
        from isolated import Remote

        store = await Remote.open(sock)
    else:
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
            answers[n, i, enabled, phase] = payload
            return r
        finally:
            cv.reset(token)

    print(dm.__file__, flush=True)
    # Reverse the order of the arms for the second half of each workload.
    with out.open("x") as f:
        for n in (int(os.environ["CLIENTS"]),):
            assert n in (1, 2, 6)
            for j in range(2):
                ids = range(j * size // 2, (j + 1) * size // 2)
                for enabled in [True, False] if j == 1 else [False, True]:
                    generation = uuid.uuid4().hex
                    phases = ("cold", "warm", "reset", "changed")
                    for phase in phases:
                        if phase == "changed":
                            generation = uuid.uuid4().hex
                        if phase != "warm":
                            cache = ResponseCache()
                            if enabled:
                                cache.durable = dm.Memo(store)
                            model = BankModel(bank)
                            model._memo = build_memo()
                            model.extraction_store = build_extraction_store("memory")
                            assert model._memo is not None
                            SEARCH_DEPS_SLOT.set(
                                app,
                                replace(
                                    deps,
                                    llm=model,
                                    response_cache=cache,
                                    part_memo=PartMemo(),
                                ),
                            )
                        todo = iter(ids)
                        rows = []

                        async def consumer(todo=todo, rows=rows):
                            for i in todo:
                                rows.append(await one(i))

                        start = now()
                        cpu = cpu_seconds()
                        if n == 2:
                            # One pair in each 18-case half, then fully drain between arrivals.
                            first = asyncio.create_task(one(next(todo)))
                            await asyncio.sleep(0.025)
                            rows.extend(await asyncio.gather(first, one(next(todo))))
                            await consumer()
                        else:
                            await asyncio.gather(*(consumer() for _ in range(n)))
                        elapsed = now() - start
                        if phase in ("cold", "changed"):
                            assert all(
                                r.get("memo_result") != "hit" and not r["reading_hits"]
                                for r in rows
                            )
                        assert all(r["completed"] == r["calls"] for r in rows)
                        cpu = cpu_seconds() - cpu
                        print(
                            n,
                            j,
                            enabled,
                            phase,
                            len(rows),
                            sum(x["unknown"] for x in rows),
                            sum(x["calls"] for x in rows),
                            sum(x.get("memo_result") == "hit" for x in rows),
                            round(now() - start, 2),
                            flush=True,
                        )
                        print(
                            json.dumps(
                                {
                                    "n": n,
                                    "adapter": mode,
                                    "j": j,
                                    "on": enabled,
                                    "phase": phase,
                                    "rows": rows,
                                    "elapsed": elapsed,
                                    "cpu": cpu,
                                }
                            ),
                            file=f,
                            flush=True,
                        )
    diffs = [k for k, v in answers.items() if v != answers[k[0], k[1], False, "cold"]]
    print("answer mismatches", len(diffs), diffs[:10], flush=True)
    if diffs:
        import difflib

        k = diffs[0]

        def lines(key):
            return json.dumps(json.loads(answers[key]), sort_keys=True, indent=2).splitlines()

        for line in list(difflib.unified_diff(lines((k[0], k[1], False, "cold")), lines(k), n=0))[
            :10
        ]:
            print(line[:120])
    assert not diffs
    assert len(answers) == size * 8
    bank.check()
    if mode == "thread":
        store._store = None
    else:
        assert not store.reader.done() and store.proc.returncode is None
    await store.aclose()
    if mode == "process":
        assert store.proc.returncode == 0
    if mode == "thread":
        pool.close_all()
        assert not connect.exhausted
    raise Done


b.post_cases = run
try:
    b.run(root, recording=False, concurrency=2)
except Done:
    print("COMPLETE")
