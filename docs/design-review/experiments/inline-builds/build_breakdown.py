"""Stage times of the 100,000-row build subset (median of 3), single thread, no other load in
this process. Run: /home/user/apis/.venv/bin/python build_breakdown.py > results/build_breakdown.json
"""
import io
import json
import statistics
import time

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar.arrow import build_frame_from_arrow

import common
from dc_sdmx.results import iter_data_csv_batches
from materialise.formats import Rendering, write_canonical_frame, write_csv

body = common.sdmx_csv_body(100_000)
stages: dict[str, list[float]] = {}


def lap(name, t):
    stages.setdefault(name, []).append(time.perf_counter() - t)
    return time.perf_counter()


for _ in range(3):
    t = time.perf_counter()
    roles, batches = iter_data_csv_batches(io.BytesIO(body))
    table = pa.Table.from_batches(list(batches))
    t = lap("1 parse (iter_data_csv_batches)", t)
    tt = pa.table({
        "stat_var": pc.binary_join_element_wise(pa.scalar("dcid:"), table["variableMeasured"], ""),
        "financingProvider": table["financingProvider"],
        "financingRecipient": table["financingRecipient"],
        "time_period": table["TIME_PERIOD"],
        "value": pc.cast(table["OBS_VALUE"], pa.float64()),
        "unit": table["unit"],
        "measurementMethod": table["measurementMethod"],
        "provenance": table["provenance"],
    })
    t = lap("2 arrange columns and cast value", t)
    frame = build_frame_from_arrow(tt, role_keys=("financingProvider", "financingRecipient"))
    t = lap("3 build_frame_from_arrow (validate, sort, check)", t)
    write_canonical_frame([frame], sink=common.NullSink())
    t = lap("4 write_canonical_frame (Parquet)", t)
    write_csv([frame], rendering=Rendering(), sink=common.NullSink())
    t = lap("5 write_csv", t)
out = {k: round(statistics.median(v), 3) for k, v in stages.items()}
out["total"] = round(sum(out.values()), 3)
print(json.dumps(out, indent=1))
