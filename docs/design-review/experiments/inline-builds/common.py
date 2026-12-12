"""Shared helpers for experiment E3 (inline builds). Run with /home/user/apis/.venv/bin/python.

Width: 10 columns, the widest canonical frame in the repository's fixtures
(tests/fixtures/analysis_golden/synthetic-filter-then-quotient/roots/0.parquet):
stat_var, financingRecipient, financingRecipient_party_kind, origin, time_period, value, unit
(struct), measurementMethod, provenance, status (null). Cell shapes follow that fixture:
dcid stat_var, country/XXX codes, year strings, float values, unit struct {ref: USDollar}.
Cardinalities are assumptions (stated in report.md).
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time

import numpy as np
import pyarrow as pa
from dfo_frame_grammar.arrow import build_frame_from_arrow

ROLE_KEYS = ("financingRecipient", "financingRecipient_party_kind", "origin")
SIZES = (10_000, 100_000, 500_000, 1_000_000, 2_000_000)

_S, _R, _O, _Y = 10, 200, 50, 25  # stat_vars, recipients, origins, years -> 2.5M distinct grains


def raw_table(n: int, seed: int = 7) -> pa.Table:
    """n unique-grain rows with the 10-column grammar's input columns (unit as text)."""
    rng = np.random.default_rng(seed)
    total = _S * _R * _O * _Y
    idx = rng.choice(total, size=n, replace=False)
    s, rem = np.divmod(idx, _R * _O * _Y)
    r, rem = np.divmod(rem, _O * _Y)
    o, y = np.divmod(rem, _Y)
    stat = np.array([f"dcid:Amount_ODA_{i:02d}" for i in range(_S)])[s]
    rec_names = np.array([f"country/R{i:03d}" for i in range(_R)])
    org_names = np.array([f"country/O{i:03d}" for i in range(_O)])
    kind = np.array(["party" if i % 7 else "region" for i in range(_R)])
    years = np.array([str(1998 + i) for i in range(_Y)])
    prov = np.array([f"dc/base/OECD_CRS_{i}" for i in range(6)])[rng.integers(0, 6, n)]
    method = np.array(["EstimatedByOECD", "Disbursed", "Committed"])[rng.integers(0, 3, n)]
    return pa.table(
        {
            "stat_var": pa.array(stat),
            "financingRecipient": pa.array(rec_names[r]),
            "financingRecipient_party_kind": pa.array(kind[r]),
            "origin": pa.array(org_names[o]),
            "time_period": pa.array(years[y]),
            "value": pa.array(np.round(rng.random(n) * 1e4, 3)),
            "unit": pa.array(["USDollar"] * n),
            "measurementMethod": pa.array(method),
            "provenance": pa.array(prov),
        }
    )


def make_frame(n: int):
    """A canonical grammar Frame of n rows, sorted and checked by the real validator."""
    return build_frame_from_arrow(raw_table(n), role_keys=ROLE_KEYS)


class NullSink:
    """Discards bytes, counts them. Has write, tell and flush, as the zip writer needs of a
    non-seekable sink (datasets_api/render.py:3935 passes the artifact store's sink the same way)."""

    def __init__(self):
        self.size = 0

    def write(self, data, /):
        n = len(data)
        self.size += n
        return n

    def tell(self):
        return self.size

    def flush(self):
        pass


CACHE = "/tmp/claude-0/s/798083557427/scratchpad/inline-builds"


def cached_frame(n: int):
    """make_frame(n), kept as canonical Parquet in the scratchpad so a writer process starts
    with only the frame in memory."""
    import os

    from materialise.formats import read_canonical_frame, write_canonical_frame

    path = f"{CACHE}/frame_{n}.parquet"
    if not os.path.exists(path):
        with open(path, "wb") as fh:
            write_canonical_frame([make_frame(n)], sink=fh)
    with open(path, "rb") as fh:
        return read_canonical_frame(fh.read())


def rss_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def hwm_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def reset_hwm() -> None:
    """Reset the kernel's peak-RSS mark to the current RSS (Linux)."""
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")


# ---- SDMX-CSV body like the upstream's -------------------------------------------------
SDMX_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,financingProvider,financingRecipient,unit,"
    "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def sdmx_csv_body(n: int, seed: int = 11) -> bytes:
    """Header as in tests/engine/test_unit_coverage.py:368; row shape as in
    tests/engine/clients/test_sdmx.py (_csv_row). CRLF line ends, like the mixer."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(_S * _R * _O * _Y, size=n, replace=False)  # unique grains
    s, rem = np.divmod(idx, _R * _O * _Y)
    r, rem = np.divmod(rem, _O * _Y)
    o, y = np.divmod(rem, _Y)
    var = np.array([f"Amount_ODA_{i:02d}" for i in range(_S)])[s]
    prov = np.array([f"provenance/OECDDACCreditorReportingSystem{i}" for i in range(6)])[
        rng.integers(0, 6, n)
    ]
    org = np.array([f"country/O{i:03d}" for i in range(_O)])[o]
    rec = np.array([f"country/R{i:03d}" for i in range(_R)])[r]
    yr = np.array([str(1998 + i) for i in range(_Y)])[y]
    val = np.round(rng.random(n) * 1e4, 3)
    parts = [SDMX_HEADER]
    for i in range(n):
        parts.append(
            f"dcid:DataFlow,DC/D1,I,{var[i]},{org[i]},{rec[i]},USDollar,EstimatedByOECD,P1Y,"
            f"{prov[i]},{yr[i]},{val[i]},,facet{i % 40}\r\n"
        )
    return "".join(parts).encode()


# ---- GIL probe -------------------------------------------------------------------------
def gil_probe(fn, *, sleep_s: float = 0.001, spin: bool = True):
    """Run fn() in a worker thread while this thread (a) sleeps 1 ms in a loop and records how
    late each wake-up is, and (b) a spinner thread counts loop iterations.

    Returns dict: wall_s, lag_p50/p95/max_ms (wake-up lateness of the 1 ms sleeper),
    spin_rate (iterations/s while fn ran). A step that releases the GIL leaves the spinner at
    its idle rate and wake-ups on time. A step that holds it in C for t ms shows a lag of about
    t ms. Pure Python shows lags of about 5 ms (the switch interval) and a spinner rate of
    roughly half.
    """
    stop = threading.Event()
    count = [0]

    def spin_loop():
        if not spin:
            return
        c = 0
        while not stop.is_set():
            c += 1
        count[0] = c

    result: dict = {}

    def run():
        t = time.perf_counter()
        try:
            result["value"] = fn()
        finally:
            result["wall"] = time.perf_counter() - t

    spinner = threading.Thread(target=spin_loop)
    worker = threading.Thread(target=run)
    lags = []
    spinner.start()
    t0 = time.perf_counter()
    worker.start()
    while worker.is_alive():
        a = time.perf_counter()
        time.sleep(sleep_s)
        lags.append((time.perf_counter() - a - sleep_s) * 1000)
    worker.join()
    elapsed = time.perf_counter() - t0
    stop.set()
    spinner.join()
    arr = np.array(lags) if lags else np.array([0.0])
    return {
        "wall_s": result["wall"],
        "lag_p50_ms": float(np.percentile(arr, 50)),
        "lag_p95_ms": float(np.percentile(arr, 95)),
        "lag_max_ms": float(arr.max()),
        "spin_rate": count[0] / elapsed,
        "value": result.get("value"),
    }


def spin_baseline(seconds: float = 1.0) -> float:
    stop = threading.Event()
    count = [0]

    def spin():
        c = 0
        while not stop.is_set():
            c += 1
        count[0] = c

    t = threading.Thread(target=spin)
    t0 = time.perf_counter()
    t.start()
    time.sleep(seconds)
    stop.set()
    t.join()
    return count[0] / (time.perf_counter() - t0)


# ---- the build subset we can measure locally ---------------------------------------------
def build_job(body: bytes, *, out_parquet=None, out_csv=None):
    """Parse (today's build-path parser) -> frame -> canonical Parquet + CSV.

    Parse: dc_sdmx.results.iter_data_csv_batches (pyarrow.csv.open_csv, the batch reader the
    build path reads through, `SdmxClient.stream_data_batches`). Then the batches become the
    grammar's input table and go through the real build_frame_from_arrow, then the real
    write_canonical_frame and write_csv. Graph reads, statistics, facts, enrichment and the
    network are not part of this and are not measured here.
    """
    import pyarrow.compute as pc

    from dc_sdmx.results import iter_data_csv_batches
    from materialise.formats import Rendering, write_canonical_frame, write_csv

    roles, batches = iter_data_csv_batches(io.BytesIO(body))
    table = pa.Table.from_batches(list(batches))
    t = pa.table(
        {
            "stat_var": pc.binary_join_element_wise(
                pa.scalar("dcid:"), table["variableMeasured"], ""
            ),
            "financingProvider": table["financingProvider"],
            "financingRecipient": table["financingRecipient"],
            "time_period": table["TIME_PERIOD"],
            "value": pc.cast(table["OBS_VALUE"], pa.float64()),
            "unit": table["unit"],
            "measurementMethod": table["measurementMethod"],
            "provenance": table["provenance"],
        }
    )
    frame = build_frame_from_arrow(t, role_keys=("financingProvider", "financingRecipient"))
    sink1 = out_parquet if out_parquet is not None else io.BytesIO()
    sink2 = out_csv if out_csv is not None else io.BytesIO()
    write_canonical_frame([frame], sink=sink1)
    write_csv([frame], rendering=Rendering(), sink=sink2)
    return frame.table.num_rows


def xlsx_job(frame):
    from materialise.formats import Rendering, write_excel

    sink = io.BytesIO()
    write_excel([frame], rendering=Rendering(), sink=sink)
    return len(sink.getvalue())


if __name__ == "__main__":
    f = make_frame(1000)
    print(f.columns, f.table.num_rows, file=sys.stderr)
