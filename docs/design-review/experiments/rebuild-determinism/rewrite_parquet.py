"""Rewrite stored canonical frame Parquet files with a given pyarrow, as
`materialise.formats.write_canonical_frame` writes them (zstd, one row group per <=100,000
rows, every other option pyarrow's default), and report whether the bytes match.

Usage:
  python rewrite_parquet.py PYARROW_DIR_OR_- OBJECT_DIR
PYARROW_DIR is a `--target` install of another pyarrow, put first on sys.path ("-" for the
interpreter's own). Prints one JSON line per file and a summary line.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

if sys.argv[1] != "-":
    sys.path.insert(0, sys.argv[1])

import pyarrow as pa
import pyarrow.parquet as pq


def body(data: bytes) -> bytes:
    footer = int.from_bytes(data[-8:-4], "little")
    return data[: len(data) - 8 - footer]


def main() -> None:
    same = same_body = total = 0
    for path in sorted(Path(sys.argv[2]).iterdir()):
        data = path.read_bytes()
        if data[:4] != b"PAR1":
            continue
        meta = pq.ParquetFile(io.BytesIO(data)).metadata
        if set(meta.metadata or {}) != {b"ARROW:schema"}:
            continue  # not a canonical frame
        table = pq.read_table(io.BytesIO(data))
        sink = io.BytesIO()
        writer = pq.ParquetWriter(sink, table.schema, compression="zstd")
        for start in range(0, table.num_rows, 100_000):
            group = table.slice(start, 100_000)
            writer.write_table(group.combine_chunks(), row_group_size=group.num_rows)
        writer.close()
        out = sink.getvalue()
        new_meta = pq.ParquetFile(io.BytesIO(out)).metadata
        total += 1
        same += out == data
        same_body += body(out) == body(data)
        print(
            json.dumps(
                {
                    "file": path.name[:12],
                    "rows": table.num_rows,
                    "same_bytes": out == data,
                    "same_body": body(out) == body(data),
                    "created_by": new_meta.created_by,
                    "size": [len(data), len(out)],
                    "sha256": hashlib.sha256(out).hexdigest()[:16],
                }
            )
        )
    print(
        json.dumps(
            {"pyarrow": pa.__version__, "files": total, "same_bytes": same, "same_body": same_body}
        )
    )


if __name__ == "__main__":
    main()
