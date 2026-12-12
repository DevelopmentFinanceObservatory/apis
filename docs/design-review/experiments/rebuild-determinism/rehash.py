"""Recompute each stored canonical frame's content version under a given pyarrow, through
both hash paths: `materialise.content_version.mint_version_from_chunks` (the Arrow-kernel
path builds use) and `dfo_frame_grammar.frame_sha256` (the grammar's reference path).

Usage:
  .venv/bin/python -I rehash.py PYARROW_DIR_OR_- OBJECT_DIR RUN_JSONL
Compares with the content versions the run recorded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.argv[1] != "-":
    sys.path.insert(0, sys.argv[1])
sys.path.append("/home/user/apis/packages/dfo-data-tools/src")
sys.path.append("/home/user/apis/.venv/lib/python3.12/site-packages")

import pyarrow as pa
from dfo_frame_grammar import frame_sha256, mint_content_version

from materialise.content_version import mint_version_from_chunks
from materialise.formats import read_canonical_frame


def main() -> None:
    recorded: dict[str, str] = {}
    for line in Path(sys.argv[3]).read_text().splitlines():
        record = json.loads(line)
        for obj in record.get("objects", []):
            if obj["kind"] == "parquet" and obj["parquet"]["kv_keys"] == ["ARROW:schema"]:
                recorded[obj["digest"].split(":")[1]] = record["content_version"]
    match_fast = match_grammar = total = 0
    for name, cv in sorted(recorded.items()):
        frame = read_canonical_frame((Path(sys.argv[2]) / name).read_bytes())
        fast = mint_version_from_chunks([frame])
        grammar = mint_content_version(frame_sha256=frame_sha256(frame))
        total += 1
        match_fast += fast == cv
        match_grammar += grammar == cv
    print(
        json.dumps(
            {
                "pyarrow": pa.__version__,
                "frames": total,
                "fast_path_same": match_fast,
                "grammar_path_same": match_grammar,
            }
        )
    )


if __name__ == "__main__":
    main()
