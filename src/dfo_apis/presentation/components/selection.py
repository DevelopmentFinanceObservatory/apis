"""Read selected component observations with the same bounds on routes and passes."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from itertools import islice
from typing import BinaryIO, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import STATUS_COLUMN, VALUE_COLUMN

type FallbackReason = Literal["value_unmatched", "limit_exceeded", "version_incompatible"]

ROW_LIMIT = 2_000
ROW_ENVELOPE_BYTES = 2 * 1024 * 1024
CHART_SERIES_LIMIT = 24
LINE_SELECT_LIMIT = 8
_ROWS_KINDS = frozenset({"line", "bar", "table", "key_number"})


class SelectionRejected(Exception):
    """The selected rows cannot be drawn on this frame."""

    def __init__(self, reason: FallbackReason, detail: str, *, pointer: str = "/select") -> None:
        self.reason = reason
        self.detail = detail
        self.pointer = pointer
        super().__init__(detail)


def encoded(body: object) -> bytes:
    """Encode rows using the same stable JSON representation as the component routes."""
    return json.dumps(
        body, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str
    ).encode()


def bounded_rows(
    rows: Iterable[dict[str, object]], *, limit: int | None = None
) -> list[dict[str, object]]:
    """Preserve selected frame order and enforce the rendered row and byte ceilings."""
    chosen: list[dict[str, object]] = []
    size = 2
    for row in rows if limit is None else islice(rows, limit):
        if len(chosen) == ROW_LIMIT:
            raise SelectionRejected(
                "limit_exceeded", f"A component can draw at most {ROW_LIMIT} rows."
            )
        size += len(encoded(row)) + 1
        if size > ROW_ENVELOPE_BYTES:
            raise SelectionRejected("limit_exceeded", "A component's rows must fit in 2 MiB.")
        chosen.append(row)
    return chosen


def parquet_rows(parquet: pq.ParquetFile) -> Iterable[dict[str, object]]:
    """Stream Arrow batches in stored frame order."""
    for batch in parquet.iter_batches(batch_size=256):
        yield from batch.to_pylist()


def _selected(
    rows: Iterable[dict[str, object]], *, kind: str, series: str | None
) -> Iterable[dict[str, object]]:
    series_values: set[str] = set()
    for row in rows:
        if row.get(STATUS_COLUMN) is not None or row.get(VALUE_COLUMN) is None:
            continue
        if series is not None:
            if series not in row:
                raise SelectionRejected(
                    "version_incompatible",
                    "The series column is absent from the source frame.",
                    pointer="/select/series",
                )
            series_values.add(str(row[series]))
            limit = LINE_SELECT_LIMIT if kind == "line" else CHART_SERIES_LIMIT
            if kind in {"line", "bar"} and len(series_values) > limit:
                raise SelectionRejected(
                    "limit_exceeded", f"The selected {kind} series can have at most {limit} values."
                )
        yield row


def read_rows(
    stream: BinaryIO, *, kind: str, select: Mapping[str, object]
) -> list[dict[str, object]]:
    """Read selected observations without loading a whole Parquet file into memory."""
    if kind not in _ROWS_KINDS:
        return []
    limit = select.get("limit", 1 if kind == "key_number" else None)
    if limit is not None and (type(limit) is not int or not 1 <= limit <= ROW_LIMIT):
        raise SelectionRejected("limit_exceeded", f"Select at most {ROW_LIMIT} rows.")
    series = select.get("series")
    if series is not None and not isinstance(series, str):
        raise SelectionRejected(
            "version_incompatible",
            "The series selector must name a column.",
            pointer="/select/series",
        )
    try:
        parquet = pq.ParquetFile(stream)
        if series is not None and series not in parquet.schema_arrow.names:
            raise SelectionRejected(
                "version_incompatible",
                "The series column is absent from the source frame.",
                pointer="/select/series",
            )
        return bounded_rows(_selected(parquet_rows(parquet), kind=kind, series=series), limit=limit)
    except MemoryError:
        raise SelectionRejected(
            "limit_exceeded", "The source frame is too large to read."
        ) from None
    except (pa.ArrowException, OSError, UnicodeDecodeError, ValueError):
        raise SelectionRejected(
            "version_incompatible", "The source frame could not be read."
        ) from None
