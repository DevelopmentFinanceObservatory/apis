"""Longest single calls inside write_excel at 100,000 rows, single thread, no other load in this
process. A call that takes t ms without releasing the GIL stalls every other thread by t ms.

Run: /home/user/apis/.venv/bin/python xlsx_hotspots.py [rows]
"""
import json
import sys
import time

import common
import materialise.formats as F
from openpyxl.worksheet._write_only import WriteOnlyWorksheet

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
frame = common.make_frame(N)
stats: dict[str, list[float]] = {}


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            stats.setdefault(name, []).append((time.perf_counter() - t) * 1000)

    return w


F._column_cells = timed("_column_cells (one column of one 8192-row slice)", F._column_cells)
WriteOnlyWorksheet.append = timed("sheet.append (one row)", WriteOnlyWorksheet.append)
F._finish_workbook = timed("_finish_workbook (whole)", F._finish_workbook)
import openpyxl.workbook.workbook as wbmod

wbmod.Workbook.save = timed("Workbook.save (whole)", wbmod.Workbook.save)
# time to build each 8192-row slice of Python rows (the zip of column lists)
_orig = F.canonical_frame_rows


def slices(table):
    it = _orig(table)
    while True:
        t = time.perf_counter()
        try:
            row = next(it)
        except StopIteration:
            return
        stats.setdefault("canonical_frame_rows next()", []).append((time.perf_counter() - t) * 1000)
        yield row


F.canonical_frame_rows = slices
t = time.perf_counter()
common.xlsx_job(frame)
total = time.perf_counter() - t
out = {"rows": N, "total_s": round(total, 2)}
for k, v in stats.items():
    v.sort()
    out[k] = {"calls": len(v), "max_ms": round(v[-1], 2), "p99_ms": round(v[int(len(v) * 0.99)], 3),
              "total_s": round(sum(v) / 1000, 2)}
print(json.dumps(out, indent=1))
