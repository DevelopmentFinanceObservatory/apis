"""The per-row serialisation of the canonical frame document, kept as the
oracle for `dfo_frame_grammar.frame.stream_canonical_frame_bytes`.

`reference_stream_bytes` builds each row as the list of Python cells
`to_pylist` reads, the `unit` cell in its JSON form, and serialises it with
one `rfc8785.dumps`, comparing each row's `collation_sort_keys` tuple with
the previous row's in Python. It slices and buffers chunks as the package
does, reading `frame.CANONICAL_SLICE_ROWS` at call time, so the two stream the
same rows before any refusal.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator

import pyarrow as pa
import rfc8785
from dfo_spec_kit.identity import canonicalize

from dfo_frame_grammar import frame as frame_module
from dfo_frame_grammar import grammar
from dfo_frame_grammar.columnar import (
    _grain_columns,
    collation_sort_keys,
    unit_column_cells,
)
from dfo_frame_grammar.frame import Frame, _concat_frame_tables
from dfo_frame_grammar.grammar import FrameError


def reference_stream_bytes(chunks: Iterable[Frame]) -> Iterator[bytes]:
    """The pieces of the canonical document of `chunks`, one row at a time."""
    columns: tuple[str, ...] | None = None
    last_key: tuple | None = None
    pending: list[pa.Table] = []
    pending_rows = 0
    slice_rows = frame_module.CANONICAL_SLICE_ROWS

    for frame in chunks:
        if columns is None:
            columns = frame.columns
            prefix = canonicalize(
                {
                    "frame_version": grammar.FRAME_VERSION,
                    "columns": list(columns),
                    "rows": [],
                }
            )
            yield prefix[:-2]
        elif frame.columns != columns:
            if pending_rows:
                yield from _rows(
                    Frame(columns=columns, table=_concat_frame_tables(pending)),
                    last_key,
                    slice_rows,
                )
            raise FrameError(
                "column_mismatch",
                f"chunk columns {list(frame.columns)!r} differ from the "
                f"stream's columns {list(columns)!r}",
            )
        pending.append(frame.table)
        pending_rows += frame.table.num_rows
        if pending_rows < slice_rows:
            continue
        table = _concat_frame_tables(pending)
        full_rows = pending_rows - pending_rows % slice_rows
        last_key = yield from _rows(
            Frame(columns=columns, table=table.slice(0, full_rows)),
            last_key,
            slice_rows,
        )
        pending = [table.slice(full_rows)]
        pending_rows -= full_rows

    if columns is None:
        raise FrameError(
            "schema_violation",
            "stream_canonical_frame_bytes requires at least one chunk to "
            "determine the frame's columns",
        )
    if pending_rows:
        yield from _rows(
            Frame(columns=columns, table=_concat_frame_tables(pending)),
            last_key,
            slice_rows,
        )
    yield b"]}"


def _rows(
    frame: Frame, last_key: tuple | None, slice_rows: int
) -> Generator[bytes, None, tuple | None]:
    grain = _grain_columns(frame.columns)
    table = frame.table
    for slice_start in range(0, table.num_rows, slice_rows):
        row_slice = table.slice(slice_start, slice_rows)
        keys = collation_sort_keys(row_slice, grain)
        row_keys = zip(*(column.to_pylist() for column in keys.columns), strict=True)
        cells = [
            unit_column_cells(row_slice.column(column), json_form=True)
            if column == grammar.UNIT_COLUMN
            else row_slice.column(column).to_pylist()
            for column in frame.columns
        ]
        for row, key in zip(zip(*cells, strict=True), row_keys, strict=True):
            if last_key is not None and key <= last_key:
                raise FrameError(
                    "row_key_not_increasing",
                    "a row's row_sort_key is not strictly greater than "
                    "the previous row's, within or across chunks",
                )
            if last_key is not None:
                yield b","
            yield rfc8785.dumps(list(row))
            last_key = key
    return last_key
