"""Aggregate completed probe output. Retain faults in latency and workload totals."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def q(values, p=0.95):
    return round(sorted(values)[math.ceil(len(values) * p) - 1], 2) if values else None


blocks = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert len(blocks) == 32
header = [
    "workers",
    "phase",
    "enabled",
    "count",
    "samples",
    "tokens",
    "missing",
    "hits",
    "reading_hits",
    "lookup_fault",
    "backoff",
    "reading_errors",
    "write_fault",
    "timed",
    "lookup95",
    "over20",
    "over30",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "sse_response_p50_ms",
    "cpu_s",
    "wall_s",
]
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(header)
for n in (1, 6):
    for phase in ("cold", "warm", "reset", "changed", "all"):
        for on in (False, True):
            b = [
                x
                for x in blocks
                if (x["n"], x["on"]) == (n, on) and (phase == "all" or x["phase"] == phase)
            ]
            multiple = 4 if phase == "all" else 1
            assert sorted(x["j"] for x in b) == sorted([0, 1] * multiple)
            rows = [r for x in b for r in x["rows"]]
            assert sorted(r["i"] for r in rows) == sorted(
                list(range(len(rows) // multiple)) * multiple
            )
            lookup = [r["memo_lookup_ms"] for r in rows if "memo_lookup_ms" in r]
            times = [r["ms"] for r in rows]
            stream = [r["response_ms"] for r in rows if r["stream"]]

            def count(result, rows=rows):
                return sum(r.get("memo_result") == result for r in rows)

            assert len(lookup) + count("backoff") == len(rows) * on
            w.writerow(
                [
                    n,
                    phase,
                    int(on),
                    len(rows),
                    sum(r["calls"] for r in rows),
                    sum(r["tokens"] for r in rows),
                    sum(r["unknown"] for r in rows),
                    count("hit"),
                    sum(r["reading_hits"] for r in rows),
                    count("fault"),
                    count("backoff"),
                    sum(r["reading_errors"] for r in rows),
                    sum(r.get("memo_write") == "fault" for r in rows),
                    len(lookup),
                    q(lookup),
                    sum(v >= 20 for v in lookup),
                    sum(v >= 30 for v in lookup),
                    round(mean(times), 2),
                    q(times, 0.5),
                    q(times),
                    q(stream, 0.5),
                    round(sum(x["cpu"] for x in b), 3),
                    round(sum(x["elapsed"] for x in b), 3),
                ]
            )
