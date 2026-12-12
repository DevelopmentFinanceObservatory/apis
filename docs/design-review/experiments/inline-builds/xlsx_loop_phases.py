"""Event-loop lag spikes against write_excel phases. An asyncio loop runs a 10 ms sleeper task
while write_excel (100,000 rows) runs in asyncio.to_thread. `Workbook.save` and
`_finish_workbook` are stamped. Prints each lag over 50 ms with its time and the phase it fell in.

Run: /home/user/apis/.venv/bin/python xlsx_loop_phases.py [rows] [repeats]
"""
import asyncio
import json
import sys
import time

import openpyxl.workbook.workbook as wbmod

import common
import materialise.formats as F

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
frame = common.make_frame(N)
marks: list = []
T0 = 0.0
_save, _finish = wbmod.Workbook.save, F._finish_workbook


def save(self, *a, **k):
    marks.append(("save", time.perf_counter() - T0))
    r = _save(self, *a, **k)
    marks.append(("after_save", time.perf_counter() - T0))
    return r


def finish(*a, **k):
    marks.append(("finish", time.perf_counter() - T0))
    r = _finish(*a, **k)
    marks.append(("after_finish", time.perf_counter() - T0))
    return r


wbmod.Workbook.save = save
F._finish_workbook = finish


def phase(t):
    cur = "rows"
    for name, at in marks:
        if t >= at:
            cur = {"save": "save", "after_save": "between", "finish": "finish", "after_finish": "tail"}[name]
    return cur


async def main():
    global T0, marks
    out = []
    for rep in range(REPS):
        marks = []
        lags = []
        stop = False

        async def mon():
            while not stop:
                t = time.perf_counter()
                await asyncio.sleep(0.010)
                lags.append((t - T0, (time.perf_counter() - t - 0.010) * 1000))

        T0 = time.perf_counter()
        m = asyncio.create_task(mon())
        await asyncio.to_thread(common.xlsx_job, frame)
        stop = True
        await m
        big = [(round(t, 3), round(l), phase(t)) for t, l in lags if l > 50]
        by_phase: dict = {}
        for t, l in lags:
            by_phase.setdefault(phase(t), []).append(l)
        out.append({
            "rep": rep,
            "marks": {k: round(v, 2) for k, v in marks},
            "lags_over_50ms (t_s, ms, phase)": big,
            "max_lag_ms_by_phase": {k: round(max(v)) for k, v in by_phase.items()},
        })
    print(json.dumps(out, indent=1))


asyncio.run(main())
