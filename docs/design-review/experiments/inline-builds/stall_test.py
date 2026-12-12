"""Stall test. For each scenario: start the stand-in `api` (stall_server.py), fire GET /ping at
20 requests a second (open loop, a new connection per request, latency counted from the
intended send time), and while that runs, POST /job to run builds or xlsx renders in worker
threads of the server process.

Run: /home/user/apis/.venv/bin/python stall_test.py SCENARIO [SCENARIO...]
Scenarios (suffix _quota1: server in a cgroup with a CPU quota of 1.0 across all cores (create
/sys/fs/cgroup/cpu/e3test with cfs_period_us=cfs_quota_us=100000 first). suffix _1cpu: server pinned to one CPU. suffix _si: switch interval 0.5 ms): idle, build1, build2, xlsx1, xlsx2, build_xlsx, rows1, bundle1 (all at 100,000 rows),
           xlsx_10k, xlsx_50k, xlsx_500k (xlsx at other sizes), build_500k
Output: results/stall_<scenario>.json
"""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PY = "/home/user/apis/.venv/bin/python"
RATE = 20.0
SCEN = {
    # name: (rows, kinds per lane, runs per lane, idle seconds before and after)
    "idle": (100_000, [], 0),
    "build1": (100_000, ["build"], 8),
    "build2": (100_000, ["build", "build"], 6),
    "xlsx1": (100_000, ["xlsx"], 3),
    "xlsx2": (100_000, ["xlsx", "xlsx"], 2),
    "build_xlsx": (100_000, ["build", "xlsx"], 2),
    "build1_si": (100_000, ["build"], 8),
    "build2_si": (100_000, ["build", "build"], 6),
    "xlsx1_si": (100_000, ["xlsx"], 3),
    "xlsx2_si": (100_000, ["xlsx", "xlsx"], 2),
    "spin1": (100_000, ["spin"], 3),
    "rows1": (100_000, ["rows_parse"], 6),
    "bundle1": (100_000, ["bundle_csv_deflated"], 6),
    "xlsx_10k": (10_000, ["xlsx"], 20),
    "xlsx_50k": (50_000, ["xlsx"], 5),
    "xlsx_500k": (500_000, ["xlsx"], 1),
    "build_500k": (500_000, ["build"], 2),
}


async def get(port: int, path: str, method: str = "GET", body: bytes = b"") -> bytes:
    r, w = await asyncio.open_connection("127.0.0.1", port)
    head = (f"{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n")
    w.write(head.encode() + body)
    await w.drain()
    data = await r.read()
    w.close()
    return data.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in data else b""


async def pinger(port: int, stop: asyncio.Event, samples: list) -> None:
    t0 = time.perf_counter()
    wall0 = time.time()
    i = 0
    tasks = []

    async def one(intended: float):
        try:
            await get(port, "/ping")
            samples.append((wall0 + (intended - t0), (time.perf_counter() - intended) * 1000))
        except Exception as exc:  # noqa: BLE001
            samples.append((wall0 + (intended - t0), float("inf")))
            print("ping error", exc, file=sys.stderr)

    while not stop.is_set():
        intended = t0 + i / RATE
        delay = intended - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(intended)))
        i += 1
    await asyncio.gather(*tasks)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summarise(x):
    x = np.array(x)
    return {"n": int(len(x)), "p50": pct(x, 50), "p95": pct(x, 95), "p99": pct(x, 99),
            "max": float(x.max()) if len(x) else float("nan")}


async def run_scenario(name: str) -> dict:
    base = name.replace("_1cpu", "").replace("_quota1", "")  # _1cpu: server pinned to one CPU (taskset -c 0), as `api` is 1 vCPU
    rows, kinds, runs = SCEN[base]
    port = 8700 + list(SCEN).index(base) + (100 if name != base else 0)
    extra = ["0.0005"] if base.endswith("_si") else []  # _si: sys.setswitchinterval(0.0005)
    pin = []
    if name.endswith("_1cpu"):
        pin = ["taskset", "-c", "0"]
    elif name.endswith("_quota1"):  # CFS quota of 1 CPU over all cores, as Cloud Run's 1 vCPU
        pin = ["sh", "-c", 'echo $$ > /sys/fs/cgroup/cpu/e3test/tasks; exec "$@"', "sh"]
    srv = subprocess.Popen([*pin, PY, str(HERE / "stall_server.py"), str(port), str(rows), *extra], cwd=HERE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(300):
            await asyncio.sleep(0.2)
            try:
                await get(port, "/ping")
                break
            except OSError:
                if srv.poll() is not None:
                    raise RuntimeError(srv.stderr.read().decode()[-2000:])
        await asyncio.sleep(1.0)
        # warm up
        for _ in range(20):
            await get(port, "/ping")
        await get(port, "/lag/reset", "POST")
        samples: list = []
        stop = asyncio.Event()
        ptask = asyncio.create_task(pinger(port, stop, samples))
        spans = []
        if not kinds:
            await asyncio.sleep(30)
        else:
            await asyncio.sleep(3)  # idle lead-in
            body = json.dumps({"kinds": kinds, "runs": runs}).encode()
            resp = await get(port, "/job", "POST", body)
            spans = json.loads(resp)["spans"]
            await asyncio.sleep(2)
        stop.set()
        await ptask
        lag = json.loads(await get(port, "/lag"))["lags"]
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    during = [lat for ts, lat in samples if any(s <= ts <= e for s, e in spans)] if spans else []
    outside = [lat for ts, lat in samples if not any(s <= ts <= e for s, e in spans)]
    lag_during = ([l for ts, l in lag if any(s <= ts <= e for s, e in spans)] if spans
                  else [l for _, l in lag])
    lag_outside = [l for ts, l in lag if not any(s <= ts <= e for s, e in spans)] if spans else []
    out = {
        "scenario": name, "rows": rows, "lanes": kinds, "runs_per_lane": runs,
        "job_spans_s": [round(e - s, 3) for s, e in spans],
        "ping_ms_during_jobs": summarise(during) if spans else summarise([l for _, l in samples]),
        "ping_ms_outside_jobs": summarise(outside) if spans else None,
        "loop_lag_ms_during_jobs": summarise(lag_during),
        "loop_lag_ms_outside_jobs": summarise(lag_outside) if spans else None,
    }
    (HERE / "results" / f"stall_{name}.json").write_text(json.dumps(out, indent=1))
    return out


async def main() -> None:
    for name in sys.argv[1:]:
        res = await run_scenario(name)
        print(name, json.dumps({k: res[k] for k in ("job_spans_s", "ping_ms_during_jobs",
              "loop_lag_ms_during_jobs")}), flush=True)


asyncio.run(main())
