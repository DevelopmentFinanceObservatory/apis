"""Time today's SDMX-CSV parse paths against pyarrow.csv on a ~100,000-row body.

Run: /home/user/apis/.venv/bin/python bench_parse.py [rows] > results/parse.json
"""
import io
import json
import statistics
import sys
import time

import pyarrow as pa
import pyarrow.csv as pacsv

import common
from dc_sdmx.results import iter_data_csv_batches, iter_data_csv_rows, parse_data_csv

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
body = common.sdmx_csv_body(N)
text = body.decode()
header = text.split("\r\n", 1)[0].split(",")


def rows_iter():
    # `SdmxClient._stream_rows` (dc_sdmx/client.py:2331): TextIOWrapper over bytes, newline="".
    wrapper = io.TextIOWrapper(io.BytesIO(body), encoding="utf-8", newline="")
    _roles, rows = iter_data_csv_rows(wrapper)
    return sum(1 for _ in rows)  # row objects are built and dropped


def rows_list():
    # `parse_data_csv` (results.py:208): the eager path, all rows kept.
    return len(parse_data_csv(text).rows)


def batches_path():
    # `SdmxClient._stream_batches` -> iter_data_csv_batches (results.py:318), the build path.
    _roles, batches = iter_data_csv_batches(io.BytesIO(body), block_size=1 << 16)
    return sum(b.num_rows for b in batches)


def batches_path_1m():
    _roles, batches = iter_data_csv_batches(io.BytesIO(body), block_size=1 << 20)
    return sum(b.num_rows for b in batches)


def _read_csv(threads):
    def go():
        t = pacsv.read_csv(
            io.BytesIO(body),
            read_options=pacsv.ReadOptions(use_threads=threads),
            parse_options=pacsv.ParseOptions(newlines_in_values=True, ignore_empty_lines=False),
            convert_options=pacsv.ConvertOptions(
                column_types={n: pa.string() for n in header}, strings_can_be_null=False
            ),
        )
        return t.num_rows

    return go


paths = {
    "today_row_parser_iter_data_csv_rows": rows_iter,
    "today_row_parser_parse_data_csv_keep_rows": rows_list,
    "today_build_path_iter_data_csv_batches_64KiB": batches_path,
    "today_build_path_iter_data_csv_batches_1MiB": batches_path_1m,
    "pyarrow_read_csv_threads_off": _read_csv(False),
    "pyarrow_read_csv_threads_on": _read_csv(True),
}
base = common.spin_baseline(1.0)
out = {"rows": N, "body_bytes": len(body), "spin_idle_rate": base, "paths": {}}
paths = {"idle_control_sleep_1s": lambda: (time.sleep(1.0), N)[1], **paths}
for name, fn in paths.items():
    times = []
    for _ in range(3):
        t = time.perf_counter()
        n = fn()
        times.append(time.perf_counter() - t)
        assert n == N, (name, n)
    reps = max(1, round(1.0 / statistics.median(times)))  # probe for about 1 s of work
    probe = common.gil_probe(lambda: [fn() for _ in range(reps)])
    out["paths"][name] = {
        "median_s": statistics.median(times),
        "runs_s": times,
        "probe_lag_p95_ms": probe["lag_p95_ms"],
        "probe_lag_max_ms": probe["lag_max_ms"],
        "probe_reps": reps,
        "spin_retention": probe["spin_rate"] / base,
    }
    print(name, out["paths"][name], file=sys.stderr)
print(json.dumps(out, indent=1))
