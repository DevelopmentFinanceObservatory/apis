"""Interleaved GIL probe: in one process, alternate a pure-Python spin control, the 100,000-row
xlsx render and the 100,000-row build in a worker thread, four rounds, so every kind sees the
same background load on the shared machine. A 1 ms sleeper in the main thread records wake-up
lateness. Prints one row per kind and round.

Run: /home/user/apis/.venv/bin/python interleaved_probe.py > results/interleaved_probe.json
"""
import json
import sys
import time

import common

N = 100_000
frame = common.make_frame(N)
body = common.sdmx_csv_body(N)


def spin():
    end = time.perf_counter() + 6.0
    x = 0
    while time.perf_counter() < end:
        x += 1


def build_x3():
    for _ in range(6):
        common.build_job(body)


jobs = {"spin_6s": spin, "xlsx_100k": lambda: common.xlsx_job(frame), "build_100k_x6": build_x3}
rows = []
for rnd in range(4):
    for name, fn in jobs.items():
        r = common.gil_probe(fn)
        r.pop("value")
        r.update(kind=name, round=rnd)
        rows.append(r)
        print(name, rnd, {k: round(v, 2) for k, v in r.items() if k not in ("kind", "round")}, file=sys.stderr)
print(json.dumps(rows, indent=1))
