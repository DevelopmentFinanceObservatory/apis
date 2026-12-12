"""One writer run in a fresh process. Prints one JSON line.

Usage: writer_one.py FORMAT ROWS
FORMAT: parquet (write_canonical_frame), csv (write_csv), xlsx (write_excel),
        bundle_csv_deflated (zip, ZIP_DEFLATED, as datasets_api/derived.py:798),
        bundle_csv_stored (zip, ZIP_STORED, as datasets_api/render.py:3935),
        bundle_xlsx_stored (xlsx inside a stored zip).
Peak RSS is the process VmHWM reset after the frame is built, minus the RSS at that moment,
so it is the extra memory the writer needs on top of the frame it reads.
"""
import io
import json
import sys
import time
import zipfile

import common
from materialise.formats import (
    EXCEL_MAX_ROWS,
    Rendering,
    write_canonical_frame,
    write_csv,
    write_excel,
)

fmt, n = sys.argv[1], int(sys.argv[2])
frame = common.make_frame(n)
if fmt.startswith("bundle") and "xlsx" in fmt or fmt == "xlsx":
    if n + 1 > EXCEL_MAX_ROWS:
        print(json.dumps({"fmt": fmt, "rows": n, "refused": "excel_limit (rows incl. header > 1,048,576)"}))
        sys.exit(0)

RENDER = Rendering()
FIXED = (1980, 1, 1, 0, 0, 0)


def run(sink):
    if fmt == "parquet":
        return write_canonical_frame([frame], sink=sink)
    if fmt == "csv":
        return write_csv([frame], rendering=RENDER, sink=sink)
    if fmt == "xlsx":
        return write_excel([frame], rendering=RENDER, sink=sink)
    comp = zipfile.ZIP_DEFLATED if fmt.endswith("deflated") else zipfile.ZIP_STORED
    writer = write_excel if "xlsx" in fmt else write_csv
    ext = "xlsx" if "xlsx" in fmt else "csv"
    with zipfile.ZipFile(sink, "w", compression=comp) as zf:
        with zf.open(zipfile.ZipInfo(f"data/x.{ext}", date_time=FIXED), mode="w", force_zip64=True) as entry:
            written = writer([frame], rendering=RENDER, sink=entry)
        # row-independent documents; see report for what is not reproduced
        zf.writestr(zipfile.ZipInfo("datapackage.json", date_time=FIXED), b"{}" * 2000)
        zf.writestr(zipfile.ZipInfo("README.md", date_time=FIXED), b"x" * 8000)
    return written


import gc

gc.collect()
before = common.rss_mb()
common.reset_hwm()
sink = io.BytesIO()
t = time.perf_counter()
cpu = time.process_time()
written = run(sink)
wall = time.perf_counter() - t
cpu = time.process_time() - cpu
peak = common.hwm_mb()
print(
    json.dumps(
        {
            "fmt": fmt,
            "rows": n,
            "wall_s": wall,
            "cpu_s": cpu,
            "peak_extra_mb": peak - before,
            "rss_before_mb": before,
            "out_bytes": len(sink.getvalue()),
        }
    )
)
