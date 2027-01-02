"""Write `frame.parquet` and `frame.json`, a frame with no recipe as `dfo_frame_grammar` stores it.

The committed files come from kit 959f8bc, before the `recipe` member. Regenerate them from a
checkout of it, under the `pyarrow` version `uv.lock` pins, since a Parquet file records the
writer's version:

    cd <checkout at 959f8bc>/python/frame-grammar
    uv run --frozen python <this file> <this directory>
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import dfo_frame_grammar
from dfo_frame_grammar import Frame
from dfo_frame_grammar.content_version import frame_sha256, mint_content_version

ROLE_KEYS = ("provider", "recipient")

# Every `unit` form a frame with no recipe allows, beside both facet-identity columns.
ROWS = (
    {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/FRA",
        "recipient": "country/TGO",
        "time_period": "2019",
        "value": 1000.0,
    },
    {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/FRA",
        "recipient": "country/TGO",
        "time_period": "2020",
        "value": 1250.5,
        "unit": "USDollar",
        "measurementMethod": "OECD_DAC_Disbursement",
        "provenance": "dc/base/OECD_CRS",
    },
    {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/FRA",
        "recipient": "country/TGO",
        "time_period": "2021",
        "value": 980.0,
        "unit": {"currency": "EUR", "prices": "current"},
    },
    {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/DEU",
        "recipient": "country/TGO",
        "time_period": "2021",
        "value": 2500.0,
        "unit": {"currency": "EUR", "prices": "constant", "base_year": 2023},
    },
    {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/DEU",
        "recipient": "country/TGO",
        "time_period": "2022",
        "value": 0.25,
        "unit": {
            "numerator": {"currency": "USD", "prices": "current"},
            "denominator": {"stat_var": "dcid:Count_Person"},
        },
    },
)


def build_frame() -> Frame:
    return Frame.build(role_keys=ROLE_KEYS, rows=ROWS)


def parquet_bytes(frame: Frame) -> bytes:
    """Streamed as a service writes a stored frame."""
    sink = io.BytesIO()
    with pq.ParquetWriter(sink, frame.table.schema) as writer:
        writer.write_table(frame.table)
    return sink.getvalue()


def main(out_dir: Path) -> None:
    frame = build_frame()
    package_dir = Path(dfo_frame_grammar.__file__).parent
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=package_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    digest = frame_sha256(frame)
    record = {
        "kit_revision": revision,
        "pyarrow_version": pa.__version__,
        "frame_sha256": digest,
        "content_version": mint_content_version(frame_sha256=digest),
    }
    (out_dir / "frame.parquet").write_bytes(parquet_bytes(frame))
    (out_dir / "frame.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
