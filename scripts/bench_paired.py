"""Bench paired compare and sum_of (`engine.paired.run_paired_compare`,
`run_paired_sum_of`) on two frames of 300,000 rows a side.

The `data` side holds ODA by recipient (`destination`), the other side net ODA
by country (`observationAbout`), each one cell per (place, year) over 15,000
places and 20 years, every value a distinct lognormal float. Both sides hold
every place, so every cell pairs.

Each case runs in a process of its own, which reads its two frames from Arrow
IPC files the driver writes, so the Arrow pool holds only the frames before
the call. The report gives the call's seconds and the Arrow pool's peak
allocation (`pyarrow.default_memory_pool().max_memory()`) in MiB, the frames
included, and the frames' own MiB.

Usage:
    uv run python scripts/bench_paired.py
    uv run python scripts/bench_paired.py --rows 1000000 --verb sum_of --runs 3
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
from dfo_frame_grammar import Frame, canonical_frame_schema, derive_columns, unit_cell_array

from dfo_analysis_engine.paired_verbs.paired import run_paired_compare, run_paired_sum_of

_YEARS = 20
_VERBS = ("compare", "sum_of")
_STAT_VAR = "dcid:ops_" + "e" * 32
_MIB = 1024 * 1024


def _frame(role: str, stat_var: str, rows: int, *, seed: int) -> pa.Table:
    """`rows` cells of `stat_var` by `role` and year, in place-major order."""
    rng = random.Random(seed)
    columns = derive_columns((role,))
    return pa.table(
        {
            "stat_var": pa.array([stat_var] * rows, pa.string()),
            role: pa.array([f"country/P{i // _YEARS}" for i in range(rows)], pa.string()),
            "time_period": pa.array([str(2000 + i % _YEARS) for i in range(rows)], pa.string()),
            "value": pa.array(
                [round(rng.lognormvariate(10.0, 2.5), 4) for _ in range(rows)], pa.float64()
            ),
            "unit": unit_cell_array("dcid:USDollar", rows),
            "measurementMethod": pa.array(["OECD_DAC"] * rows, pa.string()),
            "provenance": pa.array(["provenance/OECDCreditorReportingSystem"] * rows),
            "status": pa.nulls(rows),
        },
        schema=canonical_frame_schema(columns),
    )


def _read(path: Path, role: str) -> Frame:
    with pa.OSFile(str(path)) as source:
        table = pa.ipc.open_file(source).read_all()
    return Frame.from_table(columns=derive_columns((role,)), table=table)


def _run_case(directory: Path, verb: str) -> dict[str, object]:
    data = _read(directory / "data.arrow", "destination")
    other = _read(directory / "other.arrow", "observationAbout")
    gc.collect()
    pool = pa.default_memory_pool()
    frames = pool.bytes_allocated()
    on = {"destination": "observationAbout"}
    started = time.perf_counter()
    if verb == "sum_of":
        result = run_paired_sum_of(
            data, other, stat_var=_STAT_VAR, on=on, left_entity={}, right_entity={}
        )
    else:
        result = run_paired_compare(
            other, data, stat_var=_STAT_VAR, on=on, left_entity={}, right_entity={}
        )
    seconds = time.perf_counter() - started
    return {
        "verb": verb,
        "rows_a_side": data.num_rows,
        "output_rows": result.frame.num_rows,
        "seconds": round(seconds, 3),
        "frames_mib": round(frames / _MIB, 1),
        "peak_arrow_mib": round(pool.max_memory() / _MIB, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=300_000)
    parser.add_argument("--verb", choices=_VERBS, action="append")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--case", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.case is not None:
        print(json.dumps(_run_case(arguments.case, arguments.verb[0])), flush=True)
        return
    results = []
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        for file, role, stat_var, seed in (
            ("data.arrow", "destination", "dcid:Amount_FinancialFlow_ODA_Disbursement", 7),
            (
                "other.arrow",
                "observationAbout",
                "dcid:Amount_FinancialFlow_ODA_NetDisbursement",
                11,
            ),
        ):
            table = _frame(role, stat_var, arguments.rows, seed=seed)
            path = directory / file
            with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
                w.write_table(table)
        for verb in arguments.verb or list(_VERBS):
            for _ in range(arguments.runs):
                command = [sys.executable, __file__, f"--case={directory}", f"--verb={verb}"]
                done = subprocess.run(command, capture_output=True, text=True, check=True)
                result = json.loads(done.stdout.strip().splitlines()[-1])
                results.append(result)
                print(json.dumps(result), flush=True)
    header = ("verb", "rows_a_side", "output_rows", "seconds", "frames_mib", "peak_arrow_mib")
    print("\n| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for result in results:
        print("| " + " | ".join(str(result[column]) for column in header) + " |")


if __name__ == "__main__":
    main()
