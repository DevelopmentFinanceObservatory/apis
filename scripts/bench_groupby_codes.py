"""Bench the integer-code groupby fold (`dfo_data_tools.materialise.output.groupby_codes.collapse_codes`) on frames of
118,000, 1,000,000 and 2,000,000 rows with distinct real values.

Shapes, each a CRS-like family of 40 StatVars, one per purpose, summed over time
(`groupby.by: ["time_period"]`): the `stat_var` stage, then the purpose stage.

- `crs`: cells spread evenly over the grid of 40 purposes, 150 recipients, 30 providers and
  20 years, so each recipient-provider-year cell holds every purpose or none. It passes.
- `crs_random`: cells drawn at random from the same grid, so most cells lack some purpose. It
  refuses `missing_members` at the purpose stage when an absent member reads unknown, and
  passes when it reads zero (`--absent zero`).
- `crs_estimated`: `crs` with 1% of rows under an estimated method beside the series' own,
  so their groups take an estimated total.
- `adversarial`: 2 StatVars, every row pair a new recipient-year, so the output holds half as
  many rows as the input.

Each case runs in a process of its own, which reads its frame from an Arrow IPC file the
driver writes, so the process's peak resident set before the fold is the frame's. The fold
(`collapse_codes`) and the output (`CodesCollapse.table`) are timed apart. The report gives
seconds, the outcome, the fold state's bytes a row (the coded rows `collapse_codes` holds from
its encoding to its last stage), and the peak resident set above the frame's, per input row,
after the fold and after the output.

Usage:
    uv run python scripts/bench_groupby_codes.py
    uv run python scripts/bench_groupby_codes.py --rows 2000000 --shape crs_random
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from dfo_frame_grammar import canonical_frame_schema, derive_columns, unit_cell_array

from dfo_data_tools.materialise.output import groupby_codes
from dfo_data_tools.materialise.output.groupby_codes import collapse_codes
from dfo_data_tools.materialise.output.pivot import (
    DecodePlan,
)
from dfo_data_tools.materialise.output.reshape import (
    ExpectedPopulation,
    RollupNotSummableError,
)

_ROLES = ("financingProvider", "financingRecipient")
_PURPOSES, _RECIPIENTS, _PROVIDERS, _YEARS = 40, 150, 30, 20
_GRID = _PURPOSES * _RECIPIENTS * _PROVIDERS * _YEARS
_SLICE_ROWS = 8_192
_SHAPES = ("crs", "crs_random", "crs_estimated", "adversarial")


@dataclass(frozen=True)
class _Slice:
    table: pa.Table


def _cells(shape: str, rows: int) -> list[tuple[int, int, int, int]]:
    """`rows` cells of `shape` as (purpose, recipient, provider, year), in frame order."""
    if shape == "adversarial":
        return [(i % 2, (i // 2) // 20, 0, (i // 2) % 20) for i in range(rows)]
    if shape == "crs_random":
        drawn = sorted(random.Random(11).sample(range(_GRID), rows))
    else:
        drawn = [i * _GRID // rows for i in range(rows)]
    cells = []
    for cell in drawn:
        cell, year = divmod(cell, _YEARS)
        cell, provider = divmod(cell, _PROVIDERS)
        purpose, recipient = divmod(cell, _RECIPIENTS)
        cells.append((purpose, recipient, provider, year))
    return cells


def _frame(shape: str, rows: int) -> pa.Table:
    """The canonical frame table of `shape`, every value a distinct lognormal float."""
    rng = random.Random(7)
    cells = _cells(shape, rows)
    columns = derive_columns(_ROLES)
    estimated = shape == "crs_estimated"
    return pa.table(
        {
            "stat_var": pa.array([f"dcid:SV_{c[0]}" for c in cells], pa.string()),
            "financingProvider": pa.array([f"country/D{c[2]}" for c in cells], pa.string()),
            "financingRecipient": pa.array([f"country/R{c[1]}" for c in cells], pa.string()),
            "time_period": pa.array([str(2000 + c[3]) for c in cells], pa.string()),
            "value": pa.array(
                [round(rng.lognormvariate(10.0, 2.5), 4) + rng.random() * 1e-3 for _ in cells],
                pa.float64(),
            ),
            "unit": unit_cell_array("dcid:USDollar", rows),
            "measurementMethod": pa.array(
                ["Estimated" if estimated and rng.random() < 0.01 else "OECD_DAC" for _ in cells],
                pa.string(),
            ),
            "provenance": pa.array(["provenance/OECDCreditorReportingSystem"] * rows),
            "status": pa.nulls(rows),
        },
        schema=canonical_frame_schema(columns),
    )


def _peak_rss_bytes() -> int:
    """The process's peak resident set: `ru_maxrss` is bytes on macOS and KiB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _run_case(path: Path, shape: str, rows: int, *, absent: str) -> dict[str, object]:
    stat_vars = 2 if shape == "adversarial" else _PURPOSES
    lookup = {
        f"dcid:SV_{p}": {"crsPurpose": f"dcid:CRSPurposeCode{100 + p}"} for p in range(stat_vars)
    }
    with pa.OSFile(str(path)) as source:
        table = pa.ipc.open_file(source).read_all()
    slices = [_Slice(table.slice(start, _SLICE_ROWS)) for start in range(0, rows, _SLICE_ROWS)]
    gc.collect()
    # Reading the file holds little beyond the frame, so the peak before the fold is the
    # frame's, and the peak after it is the frame's and the fold's.
    baseline = _peak_rss_bytes()
    held: dict[str, int] = {}
    finish = groupby_codes._Encoder.finish

    def measured_finish(encoder: groupby_codes._Encoder) -> groupby_codes._Codes:
        codes = finish(encoder)
        state = codes.rows
        arrays = [state.origin, state.stat_var, state.value, *state.grain, *state.facets]
        for column in codes.columns.values():
            arrays.extend((column.codes, column.cells))
        # A column's codes are often the rows' own grain or facet array: count each once.
        distinct = {id(array): array for array in arrays if array is not None}
        held["fold_state_bytes"] = sum(array.nbytes for array in distinct.values())
        return codes

    groupby_codes._Encoder.finish = measured_finish
    started = time.perf_counter()
    outcome = "passes"
    collapse = None
    try:
        collapse = collapse_codes(
            slices,
            axes=("stat_var", "stat_var_crsPurpose"),
            summable_axes=frozenset({"stat_var", "stat_var_crsPurpose"}),
            missing_declared_as_zero=absent == "zero",
            expected_population=ExpectedPopulation(
                columns=("stat_var", "stat_var_crsPurpose"),
                members=frozenset((ref, cells["crsPurpose"]) for ref, cells in lookup.items()),
            ),
            decode_plan=DecodePlan(requests=(("stat_var", "crsPurpose"),), lookup=lookup),
        )
    except RollupNotSummableError as refusal:
        outcome = f"refuses {refusal.precondition} at {refusal.axis}"
    fold = time.perf_counter() - started
    fold_peak = _peak_rss_bytes()
    output_seconds = None
    output_rows = None
    if collapse is not None:
        started = time.perf_counter()
        output_rows = collapse.table().num_rows
        output_seconds = time.perf_counter() - started
    return {
        "shape": shape,
        "rows": rows,
        "absent": absent,
        "outcome": outcome,
        "fold_s": round(fold, 3),
        "output_s": None if output_seconds is None else round(output_seconds, 3),
        "output_rows": output_rows,
        "fold_state_bytes_per_row": round(held["fold_state_bytes"] / rows, 1),
        "fold_peak_rss_bytes_per_row": round((fold_peak - baseline) / rows, 1),
        "output_peak_rss_bytes_per_row": round((_peak_rss_bytes() - baseline) / rows, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, action="append")
    parser.add_argument("--shape", choices=_SHAPES, action="append")
    parser.add_argument("--absent", choices=("unknown", "zero"), action="append")
    parser.add_argument("--frame", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.frame is not None:
        result = _run_case(
            arguments.frame, arguments.shape[0], arguments.rows[0], absent=arguments.absent[0]
        )
        print(json.dumps(result), flush=True)
        return
    sizes = arguments.rows or [118_000, 1_000_000, 2_000_000]
    shapes = arguments.shape or list(_SHAPES)
    absents = arguments.absent or ["unknown", "zero"]
    results = []
    with tempfile.TemporaryDirectory() as directory:
        for rows in sizes:
            for shape in shapes:
                path = Path(directory) / f"{shape}-{rows}.arrow"
                table = _frame(shape, rows)
                with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
                    w.write_table(table)
                del table
                for absent in absents if shape == "crs_random" else ["unknown"]:
                    command = [
                        sys.executable,
                        __file__,
                        f"--frame={path}",
                        f"--rows={rows}",
                        f"--shape={shape}",
                        f"--absent={absent}",
                    ]
                    done = subprocess.run(command, capture_output=True, text=True, check=True)
                    result = json.loads(done.stdout.strip().splitlines()[-1])
                    results.append(result)
                    print(json.dumps(result), flush=True)
                path.unlink()
    header = (
        "shape",
        "rows",
        "absent",
        "outcome",
        "fold_s",
        "output_s",
        "output_rows",
        "fold_state_bytes_per_row",
        "fold_peak_rss_bytes_per_row",
        "output_peak_rss_bytes_per_row",
    )
    print("\n| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for result in results:
        print("| " + " | ".join("" if result[n] is None else str(result[n]) for n in header) + " |")


if __name__ == "__main__":
    main()
