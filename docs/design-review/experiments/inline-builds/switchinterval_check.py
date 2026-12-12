"""Does a shorter GIL switch interval remove the xlsx stall? Interleaves default (5 ms) and 0.5 ms
runs of the 100,000-row xlsx in asyncio.to_thread beside a 10 ms loop sleeper.

Run: /home/user/apis/.venv/bin/python switchinterval_check.py
"""
import asyncio
import json
import sys
import time

import numpy as np

import common

frame = common.make_frame(100_000)


async def one(interval):
    sys.setswitchinterval(interval)
    lags = []
    stop = False

    async def mon():
        while not stop:
            t = time.perf_counter()
            await asyncio.sleep(0.010)
            lags.append((time.perf_counter() - t - 0.010) * 1000)

    m = asyncio.create_task(mon())
    t0 = time.perf_counter()
    await asyncio.to_thread(common.xlsx_job, frame)
    wall = time.perf_counter() - t0
    stop = True
    await m
    a = np.array(lags)
    return {"switch_interval_s": interval, "wall_s": round(wall, 2),
            "over_50ms_per_s": round(float((a > 50).sum()) / wall, 2),
            "p95_ms": round(float(np.percentile(a, 95)), 1), "max_ms": round(float(a.max()))}


async def main():
    out = []
    for _ in range(2):
        for iv in (0.005, 0.0005):
            out.append(await one(iv))
            print(out[-1], file=sys.stderr)
    print(json.dumps(out, indent=1))


asyncio.run(main())
