"""Read selected component observations with the same bounds on routes and passes."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from heapq import nlargest
from itertools import islice
from typing import BinaryIO, Literal, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import STATUS_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN, parse_time_period

from dfo_apis.presentation.store.v2_component_reads import ROWS_KINDS
from dfo_data_tools.assembler.core.frame_view import dimension_columns, series_keys
from dfo_data_tools.assembler.core.ports import Continuation

type FallbackReason = Literal[
    "value_unmatched", "limit_exceeded", "version_incompatible", "labels_unreadable"
]

ROW_LIMIT = 2_000
ROW_ENVELOPE_BYTES = 2 * 1024 * 1024
UNCOUNTED_COLUMNS = frozenset(
    {"stat_var_label", "unit_label", "measurementMethod_label", "provenance_label"}
)
"""Names read from the graph when rows are served, left out so that whether a stored component fits
does not turn on them.
"""
# Leave room for component attributes, the stored ID, and revision history.
CHART_PAYLOAD_BYTES = ROW_ENVELOPE_BYTES - 64 * 1024
CHART_SERIES_LIMIT = 24
LINE_SELECT_LIMIT = 8


class SelectionRejected(Exception):
    def __init__(self, reason: FallbackReason, detail: str, *, pointer: str = "/select") -> None:
        self.reason = reason
        self.detail = detail
        self.pointer = pointer
        super().__init__(detail)


class FrameUnread(Exception):
    """The drawing can be tried again."""


class FrameDiffers(Exception):
    """The bytes read are not those the version recorded for its frame."""


class _FrameStream:
    """A dropped read raises `FrameUnread`, to tell it from a damaged file: both are `OSError` from
    the Parquet reader.
    """

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def read(self, size: int = -1) -> bytes:
        try:
            return self._stream.read(size)
        except OSError as exc:
            raise FrameUnread("The file store did not answer a read of the frame.") from exc

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


def frame_stream(stream: BinaryIO) -> BinaryIO:
    return cast("BinaryIO", _FrameStream(stream))


def draw_selection[T](state: Mapping[str, object], draw: Callable[[Mapping[str, object]], T]) -> T:
    """A state with no selection shows a titled chart of the whole dataset, or plain rows where the
    version refuses that. A failed read decides nothing.
    """
    if "select" in state:
        return draw(state)
    try:
        return draw({**state, "select": {"intent": {}}})
    except SelectionRejected:
        return draw({**state, "select": {}})


def encoded(body: object) -> bytes:
    return json.dumps(
        body, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str
    ).encode()


_ENVELOPE_START = 2


def counted_row(row: Mapping[str, object]) -> Mapping[str, object]:
    if UNCOUNTED_COLUMNS.isdisjoint(row):
        return row
    return {column: cell for column, cell in row.items() if column not in UNCOUNTED_COLUMNS}


def _row_bytes(row: Mapping[str, object]) -> int:
    return len(encoded(counted_row(row))) + 1


def envelope_bytes(rows: Iterable[Mapping[str, object]]) -> int:
    return _ENVELOPE_START + sum(_row_bytes(row) for row in rows)


def bounded_rows(
    rows: Iterable[dict[str, object]], *, limit: int | None = None
) -> list[dict[str, object]]:
    chosen: list[dict[str, object]] = []
    size = _ENVELOPE_START
    for row in rows if limit is None else islice(rows, limit):
        if len(chosen) == ROW_LIMIT:
            raise SelectionRejected(
                "limit_exceeded", f"A component can draw at most {ROW_LIMIT} rows."
            )
        size += _row_bytes(row)
        if size > ROW_ENVELOPE_BYTES:
            raise SelectionRejected("limit_exceeded", "A component's rows must fit in 2 MiB.")
        chosen.append(row)
    return chosen


def parquet_rows(parquet: pq.ParquetFile) -> Iterable[dict[str, object]]:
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


def _one_series(
    rows: Iterable[dict[str, object]],
    *,
    columns: Sequence[str],
    continuation: Callable[[], Continuation | None],
) -> Iterator[dict[str, object]]:
    """The estimates that continue a series count as part of it, so `continuation` is read only for
    a second combination of cells.
    """
    dimensions = dimension_columns(columns=columns)
    found: dict[bytes, list[object]] = {}
    for row in rows:
        cells = [
            encoded(cell).decode() if isinstance(cell := row[column], Mapping) else cell
            for column in dimensions
        ]
        if (key := encoded(cells)) not in found:
            found[key] = cells
            if len(found) > 1:
                keys = series_keys(
                    columns=dimensions, rows=list(found.values()), continuation=continuation()
                )
                if len(set(keys)) > 1:
                    raise SelectionRejected(
                        "value_unmatched",
                        "A key number shows one series, and this selection has several. "
                        "Name one with select.intent.",
                    )
        yield row


def _end_period(row: Mapping[str, object]) -> tuple[str, str]:
    label = row.get(TIME_PERIOD_COLUMN)
    if not isinstance(label, str):
        return "", ""
    period = parse_time_period(label)
    return period.end, period.start


def drawn_order(
    rows: list[dict[str, object]], *, kind: str, ordinal: bool
) -> list[dict[str, object]]:
    """Bars of ranks at one period have rank 1 first."""
    if kind == "bar" and ordinal and len({row[TIME_PERIOD_COLUMN] for row in rows}) == 1:
        return sorted(rows, key=lambda row: cast("float", row[VALUE_COLUMN]))
    return rows


def read_rows(
    stream: BinaryIO,
    *,
    kind: str,
    select: Mapping[str, object],
    continuation: Callable[[], Continuation | None] = lambda: None,
) -> list[dict[str, object]]:
    if kind not in ROWS_KINDS:
        return []
    limit = select.get("limit", 1 if kind == "key_number" else None)
    if isinstance(limit, float) and limit.is_integer():
        limit = int(limit)
    if limit is not None and type(limit) is not int:
        raise SelectionRejected(
            "version_incompatible", "The row limit must be an integer.", pointer="/select/limit"
        )
    if limit is not None and not 1 <= limit <= ROW_LIMIT:
        raise SelectionRejected(
            "limit_exceeded", f"Select between 1 and {ROW_LIMIT} rows.", pointer="/select/limit"
        )
    series = select.get("series")
    if series is not None and not isinstance(series, str):
        raise SelectionRejected(
            "version_incompatible",
            "The series selector must name a column.",
            pointer="/select/series",
        )
    try:
        parquet = pq.ParquetFile(frame_stream(stream))
        if series is not None and series not in parquet.schema_arrow.names:
            raise SelectionRejected(
                "version_incompatible",
                "The series column is absent from the source frame.",
                pointer="/select/series",
            )
        rows = parquet_rows(parquet)
        if kind == "key_number":
            rows = _one_series(rows, columns=parquet.schema_arrow.names, continuation=continuation)
        rows = _selected(rows, kind=kind, series=series)
        if kind == "key_number":
            return bounded_rows(nlargest(limit or 1, rows, key=_end_period))
        return bounded_rows(rows, limit=limit)
    except MemoryError:
        raise
    except (pa.ArrowException, OSError, UnicodeDecodeError, ValueError):
        raise SelectionRejected(
            "version_incompatible", "The source frame could not be read."
        ) from None
