"""Three runs per (format, rows), each in a fresh subprocess. Writes results/writers.json.

Run: /home/user/apis/.venv/bin/python bench_writers.py [formats comma list] [sizes comma list]
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
PY = "/home/user/apis/.venv/bin/python"
FORMATS = (sys.argv[1].split(",") if len(sys.argv) > 1 else
           ["build", "parquet", "csv", "xlsx", "bundle_csv_deflated", "bundle_csv_stored", "bundle_xlsx_stored"])
SIZES = ([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2
         else [10_000, 100_000, 500_000, 1_000_000, 2_000_000])
out_path = HERE / "results" / "writers.json"
results = json.loads(out_path.read_text()) if out_path.exists() else {}
for fmt in FORMATS:
    for n in SIZES:
        if fmt == "build" and n > 1_000_000:
            continue
        if fmt == "bundle_xlsx_stored" and n > 100_000:
            continue  # same time as xlsx plus a stored zip entry; not repeated at the large sizes
        runs = []
        for _ in range(3):
            p = subprocess.run([PY, str(HERE / "writer_one.py"), fmt, str(n)], capture_output=True,
                               text=True, cwd=HERE)
            if p.returncode:
                runs.append({"error": p.stderr[-300:]})
                break
            runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
            if "refused" in runs[-1]:
                break
        key = f"{fmt}@{n}"
        if "refused" in runs[0] or "error" in runs[0]:
            results[key] = runs[0]
        else:
            results[key] = {
                "fmt": fmt, "rows": n, "runs": len(runs),
                "wall_s_median": statistics.median(r["wall_s"] for r in runs),
                "wall_s_all": [round(r["wall_s"], 3) for r in runs],
                "cpu_s_median": statistics.median(r["cpu_s"] for r in runs),
                "peak_extra_mb_median": statistics.median(r["peak_extra_mb"] for r in runs),
                "out_bytes": runs[0]["out_bytes"],
            }
        print(key, results[key], file=sys.stderr, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
