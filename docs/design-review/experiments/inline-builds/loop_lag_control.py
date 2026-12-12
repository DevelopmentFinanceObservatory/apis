"""Control for xlsx_loop_phases.py: the same 10 ms loop sleeper, with a pure-Python spin, the
100,000-row build, and the 100,000-row xlsx in asyncio.to_thread, in turn, three rounds.
Prints lags over 50 ms per second of job, p99 and max.

Run: /home/user/apis/.venv/bin/python loop_lag_control.py > results/loop_lag_control.json
"""
import asyncio
import json
import time

import numpy as np

import common

frame = common.make_frame(100_000)
body = common.sdmx_csv_body(100_000)


def spin():
    end = time.perf_counter() + 8.0
    x = 0
    while time.perf_counter() < end:
        x += 1


def build():
    for _ in range(8):
        common.build_job(body)


JOBS = {"spin_8s": spin, "build_100k_x8": build, "xlsx_100k": lambda: common.xlsx_job(frame)}


async def one(name, fn):
    lags = []
    stop = False

    async def mon():
        while not stop:
            t = time.perf_counter()
            await asyncio.sleep(0.010)
            lags.append((time.perf_counter() - t - 0.010) * 1000)

    m = asyncio.create_task(mon())
    t0 = time.perf_counter()
    await asyncio.to_thread(fn)
    wall = time.perf_counter() - t0
    stop = True
    await m
    a = np.array(lags)
    return {"kind": name, "wall_s": round(wall, 2), "ticks": len(a),
            "over_50ms_per_s": round(float((a > 50).sum()) / wall, 2),
            "over_100ms_per_s": round(float((a > 100).sum()) / wall, 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 1), "max_ms": round(float(a.max()))}


async def main():
    out = []
    for rnd in range(3):
        for name, fn in JOBS.items():
            r = await one(name, fn)
            r["round"] = rnd
            out.append(r)
    print(json.dumps(out, indent=1))


asyncio.run(main())
