"""Where in write_excel the event loop stalls. A 1 ms sleeper thread records wake-up lateness
against time while write_excel runs 100,000 rows in another thread. `Workbook.save` and
`materialise.formats._finish_workbook` are wrapped to stamp phase boundaries.

Run: /home/user/apis/.venv/bin/python xlsx_phases.py [rows]
"""
import json
import sys
import threading
import time

import numpy as np
import openpyxl.workbook.workbook as wbmod

import common
import materialise.formats as F

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
frame = common.make_frame(N)
marks = []
t0 = time.perf_counter()
_orig_save = wbmod.Workbook.save
_orig_finish = F._finish_workbook


def save(self, *a, **k):
    marks.append(("save_start", time.perf_counter() - t0))
    r = _orig_save(self, *a, **k)
    marks.append(("save_end", time.perf_counter() - t0))
    return r


def finish(*a, **k):
    marks.append(("finish_start", time.perf_counter() - t0))
    r = _orig_finish(*a, **k)
    marks.append(("finish_end", time.perf_counter() - t0))
    return r


wbmod.Workbook.save = save
F._finish_workbook = finish
gcs = []
_g = {}


def _gc_cb(phase, info):
    if phase == "start":
        _g["t"] = time.perf_counter()
    else:
        gcs.append((info["generation"], round((time.perf_counter() - _g["t"]) * 1000, 1),
                    round(_g["t"] - t0, 3)))


import gc

gc.callbacks.append(_gc_cb)
lags = []
done = threading.Event()


def run():
    marks.append(("write_start", time.perf_counter() - t0))
    common.xlsx_job(frame)
    marks.append(("write_end", time.perf_counter() - t0))
    done.set()


th = threading.Thread(target=run)
th.start()
while not done.is_set():
    a = time.perf_counter()
    time.sleep(0.001)
    lags.append((a - t0, (time.perf_counter() - a - 0.001) * 1000))
th.join()
big = [(round(t, 3), round(l, 1)) for t, l in lags if l > 50]
arr = np.array([l for _, l in lags])
print(json.dumps({
    "rows": N, "marks": {k: round(v, 3) for k, v in marks},
    "lag_ms": {"p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
               "max": float(arr.max())},
    "wakeups_over_50ms_at_s": big,
    "gc_over_20ms_(generation,ms,at_s)": [g for g in gcs if g[1] > 20],
    "gc_total_ms": round(sum(g[1] for g in gcs), 1),
    "gc_count_by_generation": {str(k): sum(1 for g in gcs if g[0] == k) for k in (0, 1, 2)},
}, indent=1))
