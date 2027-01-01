from __future__ import annotations

import io
import json
from collections.abc import Iterable
from pathlib import Path
from typing import cast

from dfo_frame_grammar import Frame

from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import frame_entity_columns, write_canonical_frame

CANONICAL_FRAME_RENDERING: dict[str, object] = {"format": "frame"}
_STORED_959F8BC = Path(__file__).parent / "fixtures" / "stored-canonical-frame-959f8bc"


def stored_canonical_frame_959f8bc() -> tuple[bytes, str, dict[str, object]]:
    """A canonical frame as stored under frame grammar kit 959f8bc, whose `unit` struct's `request`
    has no `recipe`.
    """
    oracle = json.loads(_STORED_959F8BC.with_suffix(".json").read_text())
    return (
        _STORED_959F8BC.with_suffix(".parquet").read_bytes(),
        oracle["frame_sha256"],
        oracle["document"],
    )


def frame_of_document(document: dict[str, object]) -> Frame:
    columns = cast("list[str]", document["columns"])
    return build_frame(
        role_keys=frame_entity_columns(columns),
        rows=[
            {column: cell for column, cell in zip(columns, row, strict=True) if column != "status"}
            for row in cast("list[list[object]]", document["rows"])
        ],
    )


def canonical_frame_parquet(chunks: Iterable[Frame]) -> bytes:
    sink = io.BytesIO()
    write_canonical_frame(chunks, sink=sink)
    return sink.getvalue()


def canonical_frame_of_frame1(frame1: bytes) -> bytes:
    return canonical_frame_parquet((frame_of_document(json.loads(frame1)),))
