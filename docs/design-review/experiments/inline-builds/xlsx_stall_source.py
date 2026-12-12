"""Which call inside write_excel holds the GIL long enough to stall the event loop. Runs the
100,000-row xlsx in asyncio.to_thread beside a 10 ms loop sleeper, with per-call timers on
sheet.append, row-slice building, cell sanitising and the cell checks. Lists any single call
over 30 ms (wall time inside the worker) and the loop lags over 100 ms.

Run: /home/user/apis/.venv/bin/python xlsx_stall_source.py
"""
import asyncio
import gc
import json
import time

import common
import materialise.formats as F
from openpyxl.worksheet._write_only import WriteOnlyWorksheet

frame = common.make_frame(100_000)
T0 = 0.0
slow: list = []
counts: dict = {}


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            d = (time.perf_counter() - t) * 1000
            counts[name] = counts.get(name, 0) + 1
            if d > 30:
                slow.append((name, round(t - T0, 3), round(d)))

    return w


WriteOnlyWorksheet.append = timed("sheet.append", WriteOnlyWorksheet.append)
F._column_cells = timed("_column_cells", F._column_cells)
F._check_excel_cell = timed("_check_excel_cell", F._check_excel_cell)
F._sanitize_csv_cell = timed("_sanitize_csv_cell", F._sanitize_csv_cell)
F._normalize_excel_cell = timed("_normalize_excel_cell", F._normalize_excel_cell)
gcs = []
_g = {}


def cb(phase, info):
    if phase == "start":
        _g["t"] = time.perf_counter()
    else:
        d = (time.perf_counter() - _g["t"]) * 1000
        if d > 5:
            gcs.append(("gc gen%d" % info["generation"], round(_g["t"] - T0, 3), round(d)))


gc.callbacks.append(cb)


async def main():
    global T0
    lags = []
    stop = False

    async def mon():
        while not stop:
            t = time.perf_counter()
            await asyncio.sleep(0.010)
            lags.append((round(t - T0, 3), round((time.perf_counter() - t - 0.010) * 1000)))

    T0 = time.perf_counter()
    m = asyncio.create_task(mon())
    await asyncio.to_thread(common.xlsx_job, frame)
    stop = True
    await m
    print(json.dumps({
        "calls_timed": counts,
        "single_calls_over_30ms (name, t_s, ms)": slow,
        "gc_pauses_over_5ms": gcs,
        "loop_lags_over_100ms (t_s, ms)": [l for l in lags if l[1] > 100],
    }, indent=1))


asyncio.run(main())
