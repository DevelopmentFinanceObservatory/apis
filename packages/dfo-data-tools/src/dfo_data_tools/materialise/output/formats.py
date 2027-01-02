"""Writers for CSV, Excel, Parquet and the canonical frame, plus Table Schema derivation.

Writers take table chunks in canonical row order; the first fixes the columns and unpinned types.
The canonical frame's bytes depend on the rows alone. Older versions are stored as frame1 JSON.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import re
import shutil
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import cached_property
from typing import TYPE_CHECKING, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    Frame,
    canonical_frame_schema,
    stream_canonical_frame_bytes,
    unit_cell_array,
    unit_cells,
    unit_codes,
    unit_column_cells,
    widen_frame_table,
)
from dfo_frame_grammar.arrow import build_frame_from_arrow
from dfo_frame_grammar.grammar import (
    FRAME_VERSION,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    FrameError,
    UnitRequest,
    derive_columns,
    reject_lone_surrogates,
    unit_cell_from_json,
)
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.utils import get_column_letter

from dfo_data_tools.materialise.frames.frame_build import RECIPE_UNIT_TYPE
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.vocabulary.cell_safety import spreadsheet_safe
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationError,
    MaterialisationUsageError,
)
from dfo_data_tools.platform.wire.codes import CodeCatalogue

if TYPE_CHECKING:
    from typing import IO

    from _typeshed import ReadableBuffer
    from openpyxl.worksheet._write_only import WriteOnlyWorksheet


class Table(Protocol):
    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def rows(self) -> tuple[tuple[object, ...], ...]: ...


_ROWS_SLICE = 8192


@dataclass(frozen=True)
class ArrowRows:
    """An Arrow table read as a `Table`, column by column. `rows` is built on first read."""

    columns: tuple[str, ...]
    table: pa.Table

    def __post_init__(self) -> None:
        """The writers type a column by Arrow type alone, so all but `value` and `unit` must be
        text.
        """
        schema = self.table.schema
        if untyped := [
            f"{column} ({schema.field(column).type})"
            for column in self.columns
            if column not in (VALUE_COLUMN, UNIT_COLUMN)
            and not _is_text_column(schema.field(column).type)
        ]:
            raise MaterialisationUsageError(
                f"ArrowRows columns other than {VALUE_COLUMN!r} and {UNIT_COLUMN!r} must hold "
                f"text, got {', '.join(untyped)}"
            )

    @cached_property
    def rows(self) -> tuple[tuple[object, ...], ...]:
        return tuple(canonical_frame_rows(self.table))


def _arrow_backed(table: Table) -> Frame | ArrowRows | None:
    return table if isinstance(table, (Frame, ArrowRows)) else None


def iter_rows(table: Table) -> Iterator[tuple[object, ...]]:
    arrow = _arrow_backed(table)
    if arrow is None:
        yield from table.rows
        return
    yield from canonical_frame_rows(arrow.table.select(list(arrow.columns)))


def column_cells(table: Table, column: str) -> Iterable[object]:
    if (arrow := _arrow_backed(table)) is not None:
        return shared_column_cells(arrow.table, column, json_form=False)
    index = table.columns.index(column)
    return (row[index] for row in iter_rows(table))


@dataclass(frozen=True)
class Rendering:
    """Per-format options.

    `friendly_headers` renames headers in every tabular format and Table Schema alike.
    `column_types` fixes a column's type whatever its cells, so an empty table types it the same.
    """

    friendly_headers: Mapping[str, str] | None = None
    column_types: Mapping[str, str] | None = None


class Sink(Protocol):
    def write(self, data: bytes, /) -> int: ...


class _HashingWriteWrapper(io.RawIOBase):
    """Hashes and counts what is written. The no-op `flush` is needed as `BlobWriter.flush()`
    raises.
    """

    # Typeshed requires `.name` for these wrappers.
    name = "<materialise-formats-sink>"

    def __init__(self, target: Sink) -> None:
        super().__init__()
        self._target = target
        self._hasher = hashlib.sha256()
        self._size = 0

    def writable(self) -> bool:
        return True

    def write(self, data: ReadableBuffer, /) -> int:
        self._checkClosed()
        data = bytes(data)
        self._hasher.update(data)
        self._size += len(data)
        self._target.write(data)
        return len(data)

    def tell(self) -> int:
        return self._size

    def flush(self) -> None:
        pass

    def digest(self) -> str:
        return "sha256:" + self._hasher.hexdigest()

    @property
    def size(self) -> int:
        return self._size


@dataclass(frozen=True)
class WrittenArtifact:
    media_type: str
    digest: str
    size_bytes: int


FRAME1_MEDIA_TYPE = "application/vnd.dfo.frame1+json"
CANONICAL_FRAME_MEDIA_TYPE = "application/vnd.apache.parquet"
"""Series statistics share it, so a version's canonical frame is found by its rendering."""


EXCEL_MAX_ROWS = 1_048_576
"""A table with this many data rows already fills the sheet, as the header takes one."""

EXCEL_MAX_COLUMNS = 16_384
EXCEL_MAX_CELL_CHARS = 32_767
PARQUET_MAX_BYTES = 256 * 1024 * 1024
"""Bounds one Parquet artifact, held in memory until written. The figure is not measured."""

FORMAT_COLUMN_CAPS: Mapping[str, int | None] = {
    "excel": EXCEL_MAX_COLUMNS,
    "csv": None,
    "parquet": None,
}


class ExcelLimitError(MaterialisationError):
    """422 `excel_limit`. Raised before workbook creation when row count (including header),
    column count, or a string's character count exceeds Excel limits. Detail gives count and cap."""

    code = "excel_limit"
    status = 422

    def __init__(self, *args: object, detail: str | None = None) -> None:
        super().__init__(*args, detail=detail)


class ExcelIllegalCharacterError(MaterialisationError):
    """422 `excel_illegal_character`. Raised for XML-illegal string cells before they are
    appended. Tab, LF, and CR are allowed. `row` and `column` are zero-based in the sanitised
    header-and-row grid, with row 0 as the header. The offending character remains in the error."""

    code = "excel_illegal_character"
    status = 422

    def __init__(self, *args: object, row: int, column: int, detail: str | None = None) -> None:
        super().__init__(*args, detail=detail)
        self.row = row
        self.column = column


class ParquetSizeBoundError(MaterialisationError):
    """422 `too_many_rows`. Raised when encoded bytes exceed `size_bound`, checked after
    each row group and again after close to include footer and schema metadata."""

    code = "too_many_rows"
    status = 422

    def __init__(self, *args: object, detail: str | None = None) -> None:
        super().__init__(*args, detail=detail)


FORMATS_CODE_CATALOGUE: CodeCatalogue = {
    "excel_limit": (
        "Excel Limit Exceeded",
        "The table exceeds one of Excel's row, column, or cell-character limits.",
    ),
    "excel_illegal_character": (
        "Excel Illegal Character",
        "A cell contains a character that is illegal in Excel's XML file format.",
    ),
    "parquet_size_bound": (
        "Parquet Size Bound Exceeded",
        "The written Parquet artifact would exceed its configured size bound.",
    ),
}


def sanitize_csv_cell(value: object) -> object:
    """Reversible: removing one added apostrophe recovers the original value."""
    return spreadsheet_safe(value) if isinstance(value, str) else value


def _check_unique_headers(headers: Sequence[str]) -> None:
    """Duplicates merge columns in `rows_to_arrow_table` and break Table Schema's unique-field rule."""
    seen: dict[str, int] = {}
    for name in headers:
        seen[name] = seen.get(name, 0) + 1
    duplicates = sorted(name for name, count in seen.items() if count > 1)
    if duplicates:
        raise MaterialisationUsageError(
            f"rendering produced duplicate header name(s) {duplicates!r}; "
            "friendly_headers (or the table's own columns) must map to "
            "distinct names"
        )


def written_header(column: str, *, rendering: Rendering) -> str:
    labels = rendering.friendly_headers
    return spreadsheet_safe(labels.get(column, column) if labels is not None else column)


def _headers_for(table: Table, *, rendering: Rendering) -> tuple[str, ...]:
    headers = tuple(written_header(column, rendering=rendering) for column in table.columns)
    _check_unique_headers(headers)
    return headers


def _prepare_stream(chunks: Iterable[Table]) -> tuple[Table, Iterator[Table]]:
    """Later chunks must have the first chunk's columns, and at least one chunk is required."""
    iterator = iter(chunks)
    try:
        first = next(iterator)
    except StopIteration:
        raise MaterialisationUsageError(
            "a writer needs at least one chunk (even an empty one) to know its columns"
        ) from None

    def _validated() -> Iterator[Table]:
        yield first
        for index, chunk in enumerate(iterator, start=1):
            if chunk.columns != first.columns:
                raise MaterialisationUsageError(
                    f"chunk {index} has columns {chunk.columns!r}, but the first chunk "
                    f"has columns {first.columns!r}; every chunk in one write must share "
                    "the first chunk's columns"
                )
            yield chunk

    return first, _validated()


class _SafeTexts(dict[str, object]):
    def __missing__(self, text: str) -> object:
        self[text] = safe = sanitize_csv_cell(text)
        return safe


def write_csv(chunks: Iterable[Table], *, rendering: Rendering, sink: Sink) -> WrittenArtifact:
    """Default CSV dialect with CRLF, stable across platforms. `None` becomes an empty field."""
    first, stream = _prepare_stream(chunks)
    headers = _headers_for(first, rendering=rendering)
    field_types = _field_types(first, rendering=rendering)

    # `newline=""` keeps the CSV writer's CRLF untranslated.
    hashing = _HashingWriteWrapper(sink)
    text_wrapper = io.TextIOWrapper(hashing, encoding="utf-8", newline="")
    writer = csv.writer(text_wrapper)
    writer.writerow(headers)
    for chunk in stream:
        safe = _SafeTexts()
        for row in iter_rows(chunk):
            writer.writerow(
                [
                    safe[value]
                    if type(value) is str
                    else sanitize_csv_cell(_coerce_cell(value, kind))
                    for value, kind in zip(row, field_types, strict=True)
                ]
            )
    text_wrapper.flush()
    text_wrapper.detach()
    return WrittenArtifact(media_type="text/csv", digest=hashing.digest(), size_bytes=hashing.size)


def check_excel_rows(total_rows: int) -> None:
    if total_rows > EXCEL_MAX_ROWS:
        raise ExcelLimitError(
            f"{total_rows} rows (including the header) exceeds Excel's "
            f"{EXCEL_MAX_ROWS}-row limit; request csv or parquet instead"
        )


def _check_excel_cell(cell: object, *, row_index: int, column_index: int) -> None:
    """Lengths are checked after sanitisation, as openpyxl truncates an over-long value silently."""
    if not isinstance(cell, str):
        return
    if len(cell) > EXCEL_MAX_CELL_CHARS:
        raise ExcelLimitError(
            f"a cell of {len(cell)} characters exceeds Excel's "
            f"{EXCEL_MAX_CELL_CHARS}-character cell limit; request csv or "
            "parquet instead"
        )
    if ILLEGAL_CHARACTERS_RE.search(cell):
        raise ExcelIllegalCharacterError(
            f"the cell at row {row_index}, column {column_index} contains a "
            "character that is illegal in Excel's XML file format; request csv or "
            "parquet instead",
            row=row_index,
            column=column_index,
        )


_FIXED_DOCUMENT_TIMESTAMP = datetime(1980, 1, 1)
"""Fixed for deterministic output."""

_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

_MODIFIED_TIMESTAMP_PATTERN = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)")
_FIXED_MODIFIED_XML = rb"\g<1>1980-01-01T00:00:00Z\g<2>"


_CORE_XML_NAME = "docProps/core.xml"
_SHEET_PR_END = b"</sheetPr>"

DATA_SHEET_TITLE = "data"
TOTALS_SHEET_TITLE = "totals"
SOURCES_SHEET_TITLE = "sources"
_ZIP_STREAM_CHUNK_BYTES = 1 << 20


def _sheet_xml_name(position: int) -> str:
    return f"xl/worksheets/sheet{position}.xml"


def _finish_workbook(data: bytes, *, dimensions: Sequence[str]) -> bytes:
    """Fix the timestamps openpyxl stamps at save, and add the `<dimension>` write-only mode leaves
    out.

    Without the used range, a streaming reader such as frictionless reads a row ending in empty
    cells as short.
    """
    sheet_dimensions = {
        _sheet_xml_name(position): dimension
        for position, dimension in enumerate(dimensions, start=1)
    }
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            frozen = zipfile.ZipInfo(info.filename, date_time=_ZIP_FIXED_DATE_TIME)
            frozen.compress_type = info.compress_type
            frozen.external_attr = info.external_attr
            if info.filename == _CORE_XML_NAME:
                member_data = src.read(info.filename)
                member_data = _MODIFIED_TIMESTAMP_PATTERN.sub(_FIXED_MODIFIED_XML, member_data)
                dst.writestr(frozen, member_data)
                continue
            with src.open(info.filename) as member_in, dst.open(frozen, mode="w") as member_out:
                if (dimension := sheet_dimensions.get(info.filename)) is not None:
                    head = member_in.read(_ZIP_STREAM_CHUNK_BYTES)
                    member_out.write(_with_dimension(head, dimension, sheet=info.filename))
                shutil.copyfileobj(member_in, member_out, length=_ZIP_STREAM_CHUNK_BYTES)
    return out.getvalue()


def _with_dimension(head: bytes, dimension: str, *, sheet: str) -> bytes:
    """The schema's element order puts it after `</sheetPr>`."""
    end = head.find(_SHEET_PR_END)
    if end < 0:
        raise RuntimeError(f"{sheet} opens without a <sheetPr> to place its dimension")
    end += len(_SHEET_PR_END)
    return head[:end] + f'<dimension ref="{dimension}" />'.encode() + head[end:]


_EXCEL_NATIVE_CELL_TYPES = (str, int, float, bool)
"""`bool` is listed, though it subclasses `int`, as it must stay a boolean."""


def _cell_text(value: object) -> str:
    """A unit request or composed unit becomes its JCS JSON, as frame1 has it."""
    if isinstance(value, (UnitRequest, ComposedUnit)):
        return unit_cell_text(value)
    return str(value)


def _normalize_excel_cell(value: object) -> object:
    if value is None or isinstance(value, _EXCEL_NATIVE_CELL_TYPES):
        return value
    return _cell_text(value)


def write_excel(
    chunks: Iterable[Table],
    *,
    rendering: Rendering,
    sink: Sink,
    totals: Callable[[], Iterable[Table]] | None = None,
    sources: Iterable[Table] = (),
) -> WrittenArtifact:
    """Write the `data`, `totals` and `sources` sheets; `totals` is called after the data is
    written.

    Uses write-only mode, as a cell graph costs several times the data's size in memory. A refusal
    writes nothing to `sink`.
    """
    first, stream = _prepare_stream(chunks)
    headers = list(_headers_for(first, rendering=rendering))
    n_cols = len(headers)
    if n_cols > EXCEL_MAX_COLUMNS:
        raise ExcelLimitError(
            f"{n_cols} columns exceeds Excel's {EXCEL_MAX_COLUMNS}-column limit; "
            "request csv or parquet instead"
        )

    workbook = Workbook(write_only=True)
    workbook.properties.created = _FIXED_DOCUMENT_TIMESTAMP
    sheets = [workbook.create_sheet(DATA_SHEET_TITLE)]

    # `sheet.append` leaves an XML generator open until save. Close each on refusal, before GC
    # resumes it after the output file closes.
    try:
        dimensions = [_append_sheet(sheets[0], headers=headers, chunks=stream)]
        total_rows = totals() if totals is not None else ()
        for title, further in ((TOTALS_SHEET_TITLE, total_rows), (SOURCES_SHEET_TITLE, sources)):
            further_chunks = iter(further)
            if (first_further := next(further_chunks, None)) is not None:
                sheets.append(workbook.create_sheet(title))
                dimensions.append(
                    _append_sheet(
                        sheets[-1],
                        headers=list(_headers_for(first_further, rendering=rendering)),
                        chunks=itertools.chain((first_further,), further_chunks),
                    )
                )
        buf = io.BytesIO()
        workbook.save(buf)
    except BaseException:
        for sheet in sheets:
            if not sheet.closed:
                sheet.close()
        raise
    data = _finish_workbook(buf.getvalue(), dimensions=dimensions)
    sink.write(data)
    return WrittenArtifact(
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        digest=_digest(data),
        size_bytes=len(data),
    )


def _append_sheet(sheet: WriteOnlyWorksheet, *, headers: list[str], chunks: Iterable[Table]) -> str:
    for column_index, cell in enumerate(headers):
        _check_excel_cell(cell, row_index=0, column_index=column_index)
    sheet.append(headers)
    total_rows = 1  # the header row already written

    for chunk in chunks:
        for row in iter_rows(chunk):
            total_rows += 1
            check_excel_rows(total_rows)
            sanitized_row = [sanitize_csv_cell(_normalize_excel_cell(cell)) for cell in row]
            for column_index, cell in enumerate(sanitized_row):
                _check_excel_cell(cell, row_index=total_rows - 1, column_index=column_index)
            sheet.append(sanitized_row)
    n_cols = len(headers)
    return f"A1:{get_column_letter(n_cols)}{total_rows}" if n_cols else "A1"


def _cell_kind(value: object) -> str:
    """`bool` is separate from `int`, which it subclasses."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, (str, UnitRequest, ComposedUnit)):
        return "string"
    return "any"


def _widen_kind(a: str, b: str) -> str:
    if a == b:
        return a
    if {a, b} == {"integer", "number"}:
        return "number"
    return "any"


def _infer_column_type(values: Iterable[object]) -> str:
    """One cell of each Python type decides. An all-null column is `any`."""
    kind: str | None = None
    for value in {type(value): value for value in values}.values():
        if value is None:
            continue
        this_kind = _cell_kind(value)
        kind = this_kind if kind is None else _widen_kind(kind, this_kind)
    return kind or "any"


def _frame_field_type(frame: Frame | ArrowRows, column: str) -> str:
    """Known from the Arrow schema, so every chunk of a frame types a column alike."""
    cells = frame.table.column(column)
    if cells.null_count == len(cells):
        return "any"
    return "number" if column == VALUE_COLUMN else "string"


def _field_types(table: Table, *, rendering: Rendering) -> tuple[str, ...]:
    declared = rendering.column_types or {}
    if (arrow := _arrow_backed(table)) is not None:
        return tuple(
            declared.get(column) or _frame_field_type(arrow, column) for column in arrow.columns
        )
    # Read rows once, as a chunk's `rows` can rebuild the full tuple on each access.
    columns_values: list[list[object]] = [[] for _ in table.columns]
    for row in iter_rows(table):
        for column_values, cell in zip(columns_values, row, strict=True):
            column_values.append(cell)
    return tuple(
        declared.get(column) or _infer_column_type(values)
        for column, values in zip(table.columns, columns_values, strict=True)
    )


def table_schema_for(table: Table, *, rendering: Rendering) -> dict:
    headers = _headers_for(table, rendering=rendering)
    field_types = _field_types(table, rendering=rendering)
    return {
        "fields": [
            {"name": name, "type": field_type}
            for name, field_type in zip(headers, field_types, strict=True)
        ]
    }


_ARROW_TYPES: Mapping[str, pa.DataType] = {
    "boolean": pa.bool_(),
    "integer": pa.int64(),
    "number": pa.float64(),
    "string": pa.string(),
    "any": pa.string(),
}


def _coerce_cell(value: object, kind: str) -> object:
    """Must match Arrow's column coercion, so CSV and Parquet agree."""
    if value is None:
        return None
    if kind in ("string", "any") and not isinstance(value, str):
        return _cell_text(value)
    if kind == "number" and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _arrow_schema(headers: Sequence[str], field_types: Sequence[str]) -> pa.Schema:
    return pa.schema(
        [(name, _ARROW_TYPES[kind]) for name, kind in zip(headers, field_types, strict=True)]
    )


def rows_to_arrow_table(
    headers: Sequence[str],
    field_types: Sequence[str],
    rows: Sequence[Sequence[object]],
    schema: pa.Schema,
) -> pa.Table:
    columns: dict[str, list[object]] = {name: [] for name in headers}
    for row in rows:
        for name, kind, value in zip(headers, field_types, row, strict=True):
            columns[name].append(_coerce_cell(value, kind))
    return pa.Table.from_pydict(columns, schema=schema)


def _is_text_column(data_type: pa.DataType) -> bool:
    if pa.types.is_dictionary(data_type):
        data_type = cast(pa.DictionaryType, data_type).value_type
    return (
        pa.types.is_string(data_type)
        or pa.types.is_large_string(data_type)
        or pa.types.is_null(data_type)
    )


def _frame_arrow_column(
    table: pa.Table, name: str, kind: str, field: pa.Field
) -> pa.Array | pa.ChunkedArray:
    """Casts in Arrow only where `_coerce_cell` would pass the cells through."""
    column = table.column(name)
    if field.type == pa.string() and kind in ("string", "any") and _is_text_column(column.type):
        return column.cast(pa.string())
    if field.type == pa.float64() and kind == "number" and pa.types.is_float64(column.type):
        return column
    if name == UNIT_COLUMN:
        codes = unit_codes(column)
        distinct = [_coerce_cell(cell, kind) for cell in unit_cells(column, codes)]
        return pa.array(distinct, type=field.type).take(codes.codes)
    cells = shared_column_cells(table, name, json_form=False)
    return pa.array([_coerce_cell(cell, kind) for cell in cells], type=field.type)


def frame_to_arrow_table(
    table: pa.Table, *, field_types: Sequence[str], schema: pa.Schema
) -> pa.Table:
    """Must match what `rows_to_arrow_table` builds from `iter_rows`."""
    arrays = [
        _frame_arrow_column(table, name, kind, field)
        for name, kind, field in zip(table.column_names, field_types, schema, strict=True)
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


PARQUET_ROW_GROUP_ROWS = 100_000
"""Coalescing to this many rows bounds readback memory, as PyArrow prefetches row groups."""


def _row_groups(
    chunks: Iterable[Table],
    *,
    headers: Sequence[str],
    field_types: Sequence[str],
    schema: pa.Schema,
    row_group_rows: int,
) -> Iterator[pa.Table]:
    """Arrow tables of `row_group_rows` rows. Both conversion paths must give the same Parquet
    bytes.
    """
    pending: list[pa.Table] = []
    pending_rows = 0
    buffered_rows: list[Sequence[object]] = []

    def flush_rows() -> None:
        nonlocal buffered_rows
        if buffered_rows:
            pending.append(rows_to_arrow_table(headers, field_types, buffered_rows, schema))
            buffered_rows = []

    def group() -> pa.Table:
        nonlocal pending, pending_rows
        flush_rows()
        table = pa.concat_tables(pending).combine_chunks()
        pending, pending_rows = [], 0
        return table

    for chunk in chunks:
        if (arrow := _arrow_backed(chunk)) is not None:
            flush_rows()
            table = arrow.table.select(list(arrow.columns))
            start = 0
            while start < table.num_rows:
                take = min(table.num_rows - start, row_group_rows - pending_rows)
                pending.append(
                    frame_to_arrow_table(
                        table.slice(start, take), field_types=field_types, schema=schema
                    )
                )
                pending_rows += take
                start += take
                if pending_rows >= row_group_rows:
                    yield group()
            continue
        for row in iter_rows(chunk):
            buffered_rows.append(row)
            pending_rows += 1
            if pending_rows >= row_group_rows:
                yield group()
    if pending_rows:
        yield group()


def _write_parquet_stream(
    chunks: Iterable[Table],
    *,
    headers: Sequence[str],
    field_types: Sequence[str],
    schema: pa.Schema,
    size_bound: int | None,
    sink: _HashingWriteWrapper,
    row_group_rows: int,
    observe: Callable[[pa.Table], None] | None = None,
) -> None:
    """`size_bound` is checked after each group and again after close, to include the footer."""
    # Stubs require nominal `IO`. This `RawIOBase` is accepted at runtime.
    writer = pq.ParquetWriter(cast("IO[bytes]", sink), schema)
    for group in _row_groups(
        chunks,
        headers=headers,
        field_types=field_types,
        schema=schema,
        row_group_rows=row_group_rows,
    ):
        if observe is not None:
            observe(group)
        writer.write_table(group)
        if size_bound is not None and sink.size > size_bound:
            raise ParquetSizeBoundError(
                f"parquet output exceeds its {size_bound}-byte size bound "
                f"({sink.size} bytes written so far); request csv instead"
            )
    writer.close()

    if size_bound is not None and sink.size > size_bound:
        raise ParquetSizeBoundError(
            f"parquet output exceeds its {size_bound}-byte size bound "
            f"({sink.size} bytes total, including the footer); request csv instead"
        )


def write_parquet(
    chunks: Iterable[Table],
    *,
    rendering: Rendering,
    sink: Sink,
    size_bound: int | None = PARQUET_MAX_BYTES,
    row_group_rows: int | None = None,
    observe: Callable[[pa.Table], None] | None = None,
) -> WrittenArtifact:
    """Stream Parquet into `sink`; `size_bound=None` sets no bound.

    Deterministic for one input and PyArrow version. `observe` sees each row group before it is
    written.
    """
    first, stream = _prepare_stream(chunks)
    headers = _headers_for(first, rendering=rendering)
    field_types = _field_types(first, rendering=rendering)
    schema = _arrow_schema(headers, field_types)
    hashing = _HashingWriteWrapper(sink)
    _write_parquet_stream(
        stream,
        headers=headers,
        field_types=field_types,
        schema=schema,
        size_bound=size_bound,
        sink=hashing,
        row_group_rows=PARQUET_ROW_GROUP_ROWS if row_group_rows is None else row_group_rows,
        observe=observe,
    )
    return WrittenArtifact(
        media_type="application/vnd.apache.parquet",
        digest=hashing.digest(),
        size_bytes=hashing.size,
    )


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


FRAME1_WRITE_BYTES = 1 << 20
"""Gathers encoder pieces to cut the per-write cost of hashing and storage."""


def write_frame1(chunks: Iterable[Frame], *, sink: Sink) -> WrittenArtifact:
    """Stream the frame1 document of `chunks`, whose rows must be in increasing `row_sort_key`
    order.

    The bytes equal those of one frame with every row.
    """
    hashing = _HashingWriteWrapper(sink)
    pending = bytearray()
    for piece in stream_canonical_frame_bytes(chunks):
        pending += piece
        if len(pending) >= FRAME1_WRITE_BYTES:
            hashing.write(pending)
            pending.clear()
    if pending:
        hashing.write(pending)
    return WrittenArtifact(
        media_type=FRAME1_MEDIA_TYPE, digest=hashing.digest(), size_bytes=hashing.size
    )


def read_frame1(data: bytes) -> Frame:
    """The one way a stored frame1 document is read. The `status` cells are not read.

    Raises:
        FrameError: the document or a cell is outside the frame grammar.
    """
    document = read_frame1_document(data)
    columns = tuple(cast("list[str]", document["columns"]))
    rows = cast("list[list[object]]", document["rows"])
    cells = zip(*rows, strict=True) if rows else (() for _ in columns)
    table = pa.table(
        {
            column: _frame1_array(column, column_cells)
            for column, column_cells in zip(columns, cells, strict=True)
            if column != STATUS_COLUMN
        }
    )
    return build_frame_from_arrow(table, role_keys=frame_entity_columns(columns))


def _frame1_array(column: str, cells: Sequence[object]) -> pa.Array:
    """Raises:
    FrameError: a cell is not valid for the column.
    """
    if column == VALUE_COLUMN:
        return _frame1_values(cells)
    if column == UNIT_COLUMN:
        return _frame1_units(cells)
    return _arrow_cells(column, cells, pa.string())


def _arrow_cells(column: str, cells: Sequence[object], data_type: pa.DataType) -> pa.Array:
    """Raises:
    FrameError: `lone_surrogate`, or `schema_violation` for a cell of the wrong type.
    """
    try:
        return pa.array(cells, type=data_type)
    except UnicodeEncodeError as exc:
        raise FrameError("lone_surrogate", f"a {column} cell holds a lone surrogate") from exc
    except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        raise FrameError("schema_violation", f"a {column} cell is not a {data_type}") from exc


_JSON_NUMBER_TYPES = frozenset((int, float, type(None)))


def _frame1_values(cells: Sequence[object]) -> pa.Array:
    """`value` cells as doubles; an integer past 2^53 rounds, as `float` does.

    Raises:
        FrameError: `schema_violation` for a non-number, booleans included, or an overflow.
    """
    kinds = set(map(type, cells))
    if not kinds <= _JSON_NUMBER_TYPES:
        names = sorted(kind.__name__ for kind in kinds - _JSON_NUMBER_TYPES)
        raise FrameError("schema_violation", f"a value cell is not a number: {names}")
    if int in kinds:
        try:
            cells = [float(cell) if cell.__class__ is int else cell for cell in cells]
        except OverflowError as exc:
            raise FrameError("schema_violation", "a value cell is past the double range") from exc
    return _arrow_cells(VALUE_COLUMN, cells, pa.float64())


_PLAIN_UNIT_TYPE = canonical_frame_schema(derive_columns(())).field(UNIT_COLUMN).type


def _frame1_units(cells: Sequence[object]) -> pa.Array:
    """Each distinct cell is read once, keyed by `repr`.

    Raises:
        FrameError: a cell's JSON form is not a unit.
    """
    if set(map(type, cells)) <= {str, type(None)}:
        # The grammar reads a text `unit` column as refs.
        return _arrow_cells(UNIT_COLUMN, cells, pa.string())
    # `repr` escapes a lone surrogate, which `unit_cell_from_json` then refuses.
    keys = list(map(repr, cells))
    by_key = dict(zip(keys, cells, strict=True))
    encoded = _arrow_cells(UNIT_COLUMN, keys, pa.string()).dictionary_encode()
    arrays = [
        unit_cell_array(unit_cell_from_json(by_key[cast("str", key)]), 1)
        for key in encoded.dictionary.to_pylist()
    ]
    layouts = {array.type for array in arrays}
    if len(layouts) > 1:
        # A cell without a recipe takes the recipe layout's null `recipe` child.
        (layout,) = layouts - {_PLAIN_UNIT_TYPE}
        arrays = [pa.array(array.to_pylist(), type=layout) for array in arrays]
    distinct_cells = pa.concat_arrays(arrays) if arrays else pa.array([], type=_PLAIN_UNIT_TYPE)
    return distinct_cells.take(encoded.indices)


def read_frame1_document(data: bytes) -> dict[str, object]:
    """The one rule Datasets and Presentation read a frame1 document by. Cells are not read.

    Raises:
        FrameError: `schema_violation` for any other document, or `lone_surrogate` in a column name.
    """
    try:
        document = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise FrameError("schema_violation", f"frame1 document is not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise FrameError(
            "schema_violation",
            f"frame1 document must be a JSON object, got {type(document).__name__}",
        )
    missing = [key for key in ("frame_version", "columns", "rows") if key not in document]
    if missing:
        raise FrameError("schema_violation", f"frame1 document is missing key(s) {missing!r}")
    version = document["frame_version"]
    if version != FRAME_VERSION:
        raise FrameError(
            "schema_violation",
            f"frame1 document has frame_version {version!r}, expected {FRAME_VERSION!r}",
        )
    columns, rows = document["columns"], document["rows"]
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        raise FrameError("schema_violation", "frame1 columns must be a list of strings")
    for column in columns:
        reject_lone_surrogates(column)
    if len(set(columns)) != len(columns):
        raise FrameError("schema_violation", "frame1 columns repeat a name")
    roles = [column for column in columns if column not in RESERVED_FRAME_COLUMNS]
    missing = set(derive_columns(roles)) - _FRAME1_OPTIONAL_COLUMNS - set(columns)
    if missing:
        raise FrameError("schema_violation", f"frame1 columns lack {sorted(missing)!r}")
    if not isinstance(rows, list):
        raise FrameError("schema_violation", "frame1 rows must be a list")
    # Checked in C; a bad row is named only on refusal.
    width = len(columns)
    lists = cast("list[list[object]]", rows)
    if set(map(type, rows)) - {list} or set(map(len, lists)) - {width}:
        index = next(
            index
            for index, row in enumerate(rows)
            if not isinstance(row, list) or len(row) != width
        )
        raise FrameError(
            "schema_violation", f"row {index} is not a list of {width} cell(s), one per column"
        )
    return document


RESERVED_FRAME_COLUMNS = frozenset(derive_columns((), reporting_organisation=True))
"""A column outside this set is a role."""
# Reserved columns an older frame1 document may lack.
_FRAME1_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, "measurementMethod", STATUS_COLUMN})
if not _FRAME1_OPTIONAL_COLUMNS <= RESERVED_FRAME_COLUMNS:
    raise AssertionError("an optional frame1 column is no frame column")


def frame_entity_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """Raises `ValueError` if either marker column is missing."""
    columns = tuple(columns)
    if STAT_VAR_COLUMN not in columns:
        raise ValueError(f"table has no {STAT_VAR_COLUMN!r} column")
    if TIME_PERIOD_COLUMN not in columns:
        raise ValueError(f"table has no {TIME_PERIOD_COLUMN!r} column")
    start = columns.index(STAT_VAR_COLUMN) + 1
    end = columns.index(TIME_PERIOD_COLUMN)
    return columns[start:end]


CANONICAL_FRAME_ROW_GROUP_ROWS = 100_000
"""A fixed count keeps the bytes independent of how rows arrive."""

_CANONICAL_FRAME_COMPRESSION = "zstd"


def write_canonical_frame(
    chunks: Iterable[Frame], *, sink: Sink, row_group_rows: int | None = None
) -> WrittenArtifact:
    """Stream the canonical frame of `chunks`, which must share columns and be in canonical row
    order.

    `Frame.from_table` trusts that order on read. The file takes the first chunk's `unit` layout.

    Raises:
        MaterialisationUsageError: a later chunk has a recipe the first chunk's layout lacks.
    """
    if row_group_rows is None:
        row_group_rows = CANONICAL_FRAME_ROW_GROUP_ROWS
    first, stream = _prepare_stream(chunks)
    recipe = cast(Frame, first).table.schema.field(UNIT_COLUMN).type == RECIPE_UNIT_TYPE
    schema = canonical_frame_schema(first.columns, recipe=recipe)
    hashing = _HashingWriteWrapper(sink)
    # Stubs require nominal `IO`. This `RawIOBase` is accepted at runtime.
    writer = pq.ParquetWriter(
        cast("IO[bytes]", hashing), schema, compression=_CANONICAL_FRAME_COMPRESSION
    )
    pending: list[pa.Table] = []
    pending_rows = 0
    for index, chunk in enumerate(stream):
        table = widen_frame_table(cast(Frame, chunk).table, recipe=recipe)
        if table.schema.field(UNIT_COLUMN).type != schema.field(UNIT_COLUMN).type:
            raise MaterialisationUsageError(
                f"chunk {index} carries a unit recipe, but the first chunk holds none"
            )
        pending.append(table)
        pending_rows += table.num_rows
        while pending_rows >= row_group_rows:
            buffered = pa.concat_tables(pending)
            group = buffered.slice(0, row_group_rows)
            writer.write_table(group.combine_chunks(), row_group_size=group.num_rows)
            pending = [buffered.slice(row_group_rows)]
            pending_rows -= row_group_rows
    if pending_rows:
        group = pa.concat_tables(pending)
        writer.write_table(group.combine_chunks(), row_group_size=group.num_rows)
    writer.close()
    return WrittenArtifact(
        media_type=CANONICAL_FRAME_MEDIA_TYPE, digest=hashing.digest(), size_bytes=hashing.size
    )


def read_canonical_frame_table(data: bytes, *, columns: Sequence[str] | None = None) -> pa.Table:
    """String columns stay dictionary encoded, so each distinct string is decoded once.

    Raises:
        FrameError, pa.ArrowException, OSError: the bytes are no canonical frame.
    """
    return _checked_canonical_table(data, columns=columns, dictionary=True)


def read_canonical_frame(data: bytes) -> Frame:
    """Raises:
    FrameError, pa.ArrowException, OSError: the bytes are no canonical frame.
    """
    table = _checked_canonical_table(data, columns=None, dictionary=False)
    return Frame.from_table(columns=tuple(table.column_names), table=table)


_NON_STRING_FRAME_COLUMNS = frozenset((VALUE_COLUMN, UNIT_COLUMN, STATUS_COLUMN))


def _checked_canonical_table(
    data: bytes, *, columns: Sequence[str] | None, dictionary: bool
) -> pa.Table:
    """The one check of a stored canonical frame, which every reader takes.

    `Frame.from_table` trusts the cells, so schema, arrays and null grain cells are checked here.

    Raises:
        FrameError: `schema_violation` for a schema or null cell outside the grammar.
        pa.ArrowException, OSError: not Parquet, or buffers contradict an array.
    """
    file = pq.ParquetFile(pa.BufferReader(data))
    schema = file.schema_arrow
    Frame.from_table(columns=tuple(schema.names), table=schema.empty_table())
    names = list(columns) if columns is not None else schema.names
    table = pq.read_table(
        pa.BufferReader(data),
        columns=names,
        read_dictionary=(
            [name for name in names if name not in _NON_STRING_FRAME_COLUMNS]
            if dictionary
            else None
        ),
    )
    table.validate(full=True)
    required = {STAT_VAR_COLUMN, *frame_entity_columns(schema.names), TIME_PERIOD_COLUMN}
    for name in names:
        if (name in required or name == VALUE_COLUMN) and table.column(name).null_count:
            raise FrameError("schema_violation", f"a {name} cell is null")
    return table


STORED_FRAME_DECODE_ERRORS = (FrameError, pa.ArrowException, OSError, UnicodeDecodeError)
"""What bytes that do not decode as a frame raise. A bare `ValueError` is a defect, so it stays out.

`pa.ArrowMemoryError` is also a `MemoryError`, so catch `MemoryError` first.
"""


def read_stored_frame(data: bytes, *, media_type: str) -> Frame:
    """Raises:
    FrameError: as the reader for the media type raises.
    """
    if media_type == FRAME1_MEDIA_TYPE:
        return read_frame1(data)
    return read_canonical_frame(data)


def canonical_frame_rows(table: pa.Table) -> Iterator[tuple[object, ...]]:
    for start in range(0, table.num_rows, _ROWS_SLICE):
        row_slice = table.slice(start, _ROWS_SLICE)
        yield from zip(
            *(
                shared_column_cells(row_slice, name, json_form=False)
                for name in row_slice.column_names
            ),
            strict=True,
        )


def canonical_frame_document(table: pa.Table) -> dict[str, object]:
    """As `json.loads` parses the canonical bytes. Each distinct string and unit is one shared
    object.
    """
    columns = table.column_names
    cells = [shared_column_cells(table, name, json_form=True) for name in columns]
    return {
        "columns": list(columns),
        "frame_version": FRAME_VERSION,
        "rows": [list(row) for row in zip(*cells, strict=True)],
    }


def shared_column_cells(table: pa.Table, name: str, *, json_form: bool) -> list[object]:
    """With `json_form`, cells are as parsed JCS."""
    column = table.column(name)
    if name == UNIT_COLUMN:
        return unit_column_cells(column, json_form=json_form)
    if name == VALUE_COLUMN:
        values = column.to_pylist()
        return [_jcs_number(value) for value in values] if json_form else values
    if pa.types.is_dictionary(column.type) or pa.types.is_string(column.type):
        return _string_cells(column)
    return column.to_pylist()


def _string_cells(column: pa.ChunkedArray) -> list[object]:
    shared: dict[str, str] = {}
    cells: list[object] = []
    for chunk in column.chunks:
        encoded = cast(
            pa.DictionaryArray,
            chunk if pa.types.is_dictionary(chunk.type) else chunk.dictionary_encode(),
        )
        distinct = [
            None if value is None else shared.setdefault(value, value)
            for value in encoded.dictionary.to_pylist()
        ]
        cells.extend(
            None if index is None else distinct[index] for index in encoded.indices.to_pylist()
        )
    return cells


_JCS_EXPONENT_FROM = 1e21


def _jcs_number(value: float | None) -> float | int | None:
    """`value` as `json.loads` parses its JCS text, which from 2**53 can differ from `int(value)`."""
    if value is not None and value.is_integer() and abs(value) < _JCS_EXPONENT_FROM:
        return int(Decimal(repr(value)))
    return value
