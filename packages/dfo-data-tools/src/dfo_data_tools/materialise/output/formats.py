"""Writers for CSV, Excel, Parquet, and the canonical frame, plus Table Schema derivation.

CSV, Excel, and Parquet accept structural `Table` chunks. The first chunk sets column names
and the types of the columns `Rendering.column_types` leaves unset. Later chunks must have the
same columns and are trusted to be in canonical row order. Writers stream rows to a `Sink` and
return metadata whose digest and size cover the bytes they write. Parquet buffers at most one
100,000-row group. Excel uses write-only mode, but its final archive is stored in memory so
timestamps can be fixed for stable output.

Headers are sanitised and unique across all three tabular formats and Table Schema. CSV and
Excel escape formula-triggering strings. Excel refuses platform row, column, cell-length,
and XML-character limits. Parquet enforces a byte bound. Reshaped tables use these writers.

`write_canonical_frame` stores grammar `Frame` chunks as the canonical frame: their Arrow table
under `canonical_frame_schema`, in Parquet row groups of a fixed row count, so its bytes depend
on the rows alone. `read_canonical_frame` reads it back as a `Frame`, `read_canonical_frame_table`
reads chosen columns, and `canonical_frame_document` builds the parsed frame1 document from them.
`write_frame1` and `read_frame1` write and read the frame1 JSON document that versions
stored before canonical frames have. `read_stored_frame` reads either by its media type.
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
    """Structural contract for tabular writers: read-only `columns` and `rows` views."""

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def rows(self) -> tuple[tuple[object, ...], ...]: ...


_ROWS_SLICE = 8192
"""How many rows' worth of Python objects `iter_rows` builds at once for a
`Frame` chunk."""


@dataclass(frozen=True)
class ArrowRows:
    """An Arrow table whose rows are those `canonical_frame_rows` gives of `table`: the
    columns of a canonical frame, whole or projected, with any further string columns after
    them. `columns` names `table`'s columns in order, each once. `rows` is built on first read.
    The tabular writers read it column by column, as they read a `Frame`."""

    columns: tuple[str, ...]
    table: pa.Table

    def __post_init__(self) -> None:
        """Refuses a column other than `value` and `unit` that does not contain text, since the
        writers type it `string` from its Arrow type alone (`_frame_field_type`)."""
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
    """`table` when its cells are read from an Arrow table (`Frame`, `ArrowRows`), else `None`."""
    return table if isinstance(table, (Frame, ArrowRows)) else None


def iter_rows(table: Table) -> Iterator[tuple[object, ...]]:
    """Yields rows from any `Table`. For `Frame` and `ArrowRows` chunks, builds the rows `rows`
    gives column by column (`canonical_frame_rows`), `_ROWS_SLICE` at a time, in place of a
    dict per row. Other tables yield their stored rows directly."""
    arrow = _arrow_backed(table)
    if arrow is None:
        yield from table.rows
        return
    yield from canonical_frame_rows(arrow.table.select(list(arrow.columns)))


def column_cells(table: Table, column: str) -> Iterable[object]:
    """`column`'s cells in row order, as `iter_rows` gives them. A `Frame` or `ArrowRows` builds
    that one column's Python objects, each distinct string and unit once, and no row."""
    if (arrow := _arrow_backed(table)) is not None:
        return shared_column_cells(arrow.table, column, json_form=False)
    index = table.columns.index(column)
    return (row[index] for row in iter_rows(table))


@dataclass(frozen=True)
class Rendering:
    """Per-format options. `None` preserves column names. `friendly_headers` replaces mapped
    names and leaves others unchanged. The mapping applies to CSV, Excel, Parquet, and Table
    Schema, so artefact headers match their schema.

    `column_types` maps a column name to the Table Schema type (`integer`, `number`, `boolean`
    or `string`) the caller fixes for it. CSV, Parquet and Table Schema give that column its
    type whatever its cells have, so a table with no rows types it as a table with rows does.
    Every other column of a `Frame` or `ArrowRows` chunk is typed from the first chunk's Arrow
    schema (`_frame_field_type`), and of any other chunk from the first chunk's cells."""

    friendly_headers: Mapping[str, str] | None = None
    column_types: Mapping[str, str] | None = None


class Sink(Protocol):
    """Write target for CSV, Excel, and Parquet. Writers wrap it with `_HashingWriteWrapper`."""

    def write(self, data: bytes, /) -> int: ...


class _HashingWriteWrapper(io.RawIOBase):
    """Adds incremental hashing, byte counts, and a no-op `flush` for `TextIOWrapper` and
    `ParquetWriter`. `BlobWriter.flush()` otherwise raises `io.UnsupportedOperation`. Forwards
    only `write`. It exposes a write-only, non-seekable stream."""

    # Typeshed requires `.name` for these wrappers. Neither writer reads it.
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
    """Metadata for a completed tabular writer call. `digest` is `sha256:<hex>` over the
    exact written bytes, computed incrementally. `size_bytes` counts those bytes. Data stays
    in the supplied `sink`."""

    media_type: str
    digest: str
    size_bytes: int


FRAME1_MEDIA_TYPE = "application/vnd.dfo.frame1+json"
"""Vendor media type returned by `write_frame1`."""

CANONICAL_FRAME_MEDIA_TYPE = "application/vnd.apache.parquet"
"""Media type returned by `write_canonical_frame`. Requested Parquet and series statistics share
it, so a reader finds a version's canonical frame by its rendering."""


# Excel caps are spreadsheet limits. Parquet's byte cap is configurable. CSV and Parquet
# columns are uncapped. `FORMAT_COLUMN_CAPS` exposes column limits without importing writers.
EXCEL_MAX_ROWS = 1_048_576
"""Excel's row ceiling, header row included. A table with this many data
rows already fills the sheet, since the header spends the first row."""

EXCEL_MAX_COLUMNS = 16_384
"""Excel's column ceiling (spreadsheetml XFD, the last column letter)."""

EXCEL_MAX_CELL_CHARS = 32_767
"""Excel's per-cell character limit for string cells."""

PARQUET_MAX_BYTES = 256 * 1024 * 1024
"""Default 256 MiB bound for one Parquet artifact, which is held in memory until written.
This unmeasured fallback can be overridden through `size_bound` when deployment capacity is
known."""

FORMAT_COLUMN_CAPS: Mapping[str, int | None] = {
    "excel": EXCEL_MAX_COLUMNS,
    "csv": None,
    "parquet": None,
}
"""Format -> column cap, `None` meaning uncapped. A reshape engine's pivot
step takes its column cap as a plain argument. This mapping is
the literal data such a caller can mirror, not an import it should take."""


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
    """422 `parquet_size_bound`. Raised when encoded bytes exceed `size_bound`, checked after
    each row group and again after close to include footer and schema metadata."""

    code = "parquet_size_bound"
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
    """Adds one apostrophe when a string, after stripping leading apostrophes, starts with
    a formula trigger. The rule is reversible: remove one added apostrophe to recover the
    original value. Leading apostrophes without a following trigger stay unchanged."""
    return spreadsheet_safe(value) if isinstance(value, str) else value


def _check_unique_headers(headers: Sequence[str]) -> None:
    """Raises `MaterialisationUsageError` naming duplicate headers. Duplicates merge columns
    in `rows_to_arrow_table` and violate Table Schema's unique-field rule."""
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
    """The header CSV, Excel, Parquet and Table Schema write for `column`: its friendly name,
    if `rendering` maps one, sanitised like a cell value."""
    labels = rendering.friendly_headers
    return spreadsheet_safe(labels.get(column, column) if labels is not None else column)


def _headers_for(table: Table, *, rendering: Rendering) -> tuple[str, ...]:
    """Each column's `written_header`. CSV, Excel, Parquet, and Table Schema share these
    headers. Duplicate final names raise `MaterialisationUsageError`."""
    headers = tuple(written_header(column, rendering=rendering) for column in table.columns)
    _check_unique_headers(headers)
    return headers


def _prepare_stream(chunks: Iterable[Table]) -> tuple[Table, Iterator[Table]]:
    """Returns the first chunk and a replayable iterator in input order. Headers and types
    come from the first chunk. Later chunks must have identical columns or raise
    `MaterialisationUsageError` with their position. At least one chunk is required, though it
    may be empty. Canonical row order is validated upstream by `dfo_frame_grammar`."""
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
    """Each distinct text of a chunk as `sanitize_csv_cell` gives it. A text has one form in a column
    of any type, and the rows of a chunk repeat most of theirs."""

    def __missing__(self, text: str) -> object:
        self[text] = safe = sanitize_csv_cell(text)
        return safe


def write_csv(chunks: Iterable[Table], *, rendering: Rendering, sink: Sink) -> WrittenArtifact:
    """Streams headers and rows to `sink`, coercing fields from the first chunk and
    sanitising every cell. `None` becomes an empty field. Inline coercion matches Parquet's
    Arrow widening without an intermediate encode/decode pass.

    Uses the default CSV dialect: commas, minimal quoting, and CRLF line endings, stable
    across platforms for the same chunks and rendering."""
    first, stream = _prepare_stream(chunks)
    headers = _headers_for(first, rendering=rendering)
    field_types = _field_types(first, rendering=rendering)

    # `TextIOWrapper` streams UTF-8 without storing both text and bytes copies in memory.
    # `newline=""` preserves the CSV writer's CRLF terminators without platform translation.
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
    """Raise `ExcelLimitError` when `total_rows`, counting the header, exceeds
    `EXCEL_MAX_ROWS`. `write_excel` checks each row as it appends it, so its refusal identifies the
    first row past the limit."""
    if total_rows > EXCEL_MAX_ROWS:
        raise ExcelLimitError(
            f"{total_rows} rows (including the header) exceeds Excel's "
            f"{EXCEL_MAX_ROWS}-row limit; request csv or parquet instead"
        )


def _check_excel_cell(cell: object, *, row_index: int, column_index: int) -> None:
    """Checks a normalised, sanitised cell and reports zero-based row/column positions
    (header is row 0). Trigger quoting adds a character, so lengths must be checked after
    sanitisation to prevent openpyxl truncating a 32,768-character value. Only strings face
    Excel's character and XML limits."""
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
"""Fixed workbook creation timestamp for deterministic output."""

_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

_MODIFIED_TIMESTAMP_PATTERN = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)")
_FIXED_MODIFIED_XML = rb"\g<1>1980-01-01T00:00:00Z\g<2>"


_CORE_XML_NAME = "docProps/core.xml"
_SHEET_PR_END = b"</sheetPr>"

DATA_SHEET_TITLE = "data"
"""The title of an XLSX file's first sheet, which holds the data."""

TOTALS_SHEET_TITLE = "totals"
"""The title of the second sheet a long-layout XLSX file carries when some rows are totals."""

SOURCES_SHEET_TITLE = "sources"
"""The title of the sheet, after those with data, that says how to cite each source of the data."""

_ZIP_STREAM_CHUNK_BYTES = 1 << 20
"""1 MiB copy buffer for streaming large archive members without holding them in memory."""


def _sheet_xml_name(position: int) -> str:
    """The archive member of the workbook's `position`th sheet, counting from 1."""
    return f"xl/worksheets/sheet{position}.xml"


def _finish_workbook(data: bytes, *, dimensions: Sequence[str]) -> bytes:
    """Fixes ZIP member timestamps and `docProps/core.xml`'s `dcterms:modified`, which
    `openpyxl` stamps with the current time during save. It honours `properties.created`.
    Preserves member order, compression, and attributes.

    Also gives each sheet the `<dimension ref="...">` write-only mode leaves out, `dimensions`
    being each sheet's used range in sheet order, such as `A1:C3`. Write-only mode omits empty
    cells, and without the range a reader that streams rows, as frictionless does through
    openpyxl, reads a row ending in empty cells as short.

    Streams every member except `docProps/core.xml` in `_ZIP_STREAM_CHUNK_BYTES` chunks.
    The core file is a few hundred bytes and is read in full to replace `dcterms:modified`.
    A sheet's first chunk takes the dimension after its `<sheetPr>`, which `openpyxl` writes
    in its first few hundred bytes. Other contents stay bounded to one copy chunk."""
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
    """The XML of `sheet`'s first chunk with `<dimension ref="...">` after `</sheetPr>`, its
    place in the schema's element order."""
    end = head.find(_SHEET_PR_END)
    if end < 0:
        raise RuntimeError(f"{sheet} opens without a <sheetPr> to place its dimension")
    end += len(_SHEET_PR_END)
    return head[:end] + f'<dimension ref="{dimension}" />'.encode() + head[end:]


_EXCEL_NATIVE_CELL_TYPES = (str, int, float, bool)
"""Native types accepted by openpyxl. `bool` stays explicit because it subclasses `int` but
must remain a boolean."""


def _cell_text(value: object) -> str:
    """The text a tabular writer puts in a cell that has no native type. A `UnitRequest` or
    `ComposedUnit` cell becomes the JCS serialisation of its `as_json`, the same object frame1
    and the preview include, for example `{"base_year":2024,"currency":"EUR","prices":"constant"}`.
    Any other value uses `str`."""
    if isinstance(value, (UnitRequest, ComposedUnit)):
        return unit_cell_text(value)
    return str(value)


def _normalize_excel_cell(value: object) -> object:
    """Stringifies values outside `str`/`int`/`float`/`bool`/`None` with `_cell_text` before
    formula sanitisation. This matches CSV and Parquet output. Supported types pass through
    unchanged."""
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
    """Writes literal text and number cells, sanitising formula triggers before openpyxl
    receives strings. Unsupported cell types are stringified first.
    Cell contents are preserved without truncation.

    `chunks` fill the sheet `DATA_SHEET_TITLE`. `totals`, called once that sheet is written,
    and `sources` give the rows of the sheets `TOTALS_SHEET_TITLE` and `SOURCES_SHEET_TITLE`, with
    their headers. A sheet is left out when it has no chunk.

    Write-only mode avoids an in-memory cell graph that measured 2.29 GB at 462,720 rows
    (3.6 times the source data). Checks the column limit before writing, then each sheet's
    row count (including the header), cell length, and XML characters as each row is
    appended. A refusal writes no bytes to `sink`.

    The finished archive stays in memory for timestamp fixing, then goes to `sink` in one
    write. `openpyxl` timestamps ZIP entries and resets `properties.modified` at save time.
    `_finish_workbook` also fixes those fields, while `properties.created` is honoured."""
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

    # `sheet.append` leaves a write-only XML generator open until save.
    # Close each on refusal before GC can resume it after the output file closes.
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
    """Appends `headers` and every row of `chunks` to `sheet`, checking each row and cell
    against Excel's limits, and returns the sheet's used range, such as `A1:C3`."""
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
    """Classifies `bool` separately from `int`, which it subclasses. A `UnitRequest` or
    `ComposedUnit` cell is `string`, since every writer gives it as its `_cell_text`. Unknown
    types are `any`."""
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
    """Widens `integer`/`number` to `number`. Any other type mismatch becomes `any`."""
    if a == b:
        return a
    if {a, b} == {"integer", "number"}:
        return "number"
    return "any"


def _infer_column_type(values: Iterable[object]) -> str:
    """Infers a Frictionless type from non-null cells. An all-null column is `any`. One cell of
    each Python type decides, since `_cell_kind` reads nothing else of a cell."""
    kind: str | None = None
    for value in {type(value): value for value in values}.values():
        if value is None:
            continue
        this_kind = _cell_kind(value)
        kind = this_kind if kind is None else _widen_kind(kind, this_kind)
    return kind or "any"


def _frame_field_type(frame: Frame | ArrowRows, column: str) -> str:
    """`_infer_column_type` of a `Frame` or `ArrowRows` column, known from its Arrow type and
    null count with no cell built: `canonical_frame_schema` fixes `value` as a float, `unit` as
    a struct whose every cell, a ref or a structured unit, is `string` to `_cell_kind`, and every
    other column as strings or, for `status`, nulls, and `ArrowRows` has only text columns
    besides. So a chunk types `unit` as every chunk of its frame would, whatever units it contains."""
    cells = frame.table.column(column)
    if cells.null_count == len(cells):
        return "any"
    return "number" if column == VALUE_COLUMN else "string"


def _field_types(table: Table, *, rendering: Rendering) -> tuple[str, ...]:
    """Each column's type: the one `rendering.column_types` fixes, else `_infer_column_type`
    of its cells."""
    declared = rendering.column_types or {}
    if (arrow := _arrow_backed(table)) is not None:
        return tuple(
            declared.get(column) or _frame_field_type(arrow, column) for column in arrow.columns
        )
    # Read rows once because a chunk's `rows` access can rebuild the full row tuple.
    columns_values: list[list[object]] = [[] for _ in table.columns]
    for row in iter_rows(table):
        for column_values, cell in zip(columns_values, row, strict=True):
            column_values.append(cell)
    return tuple(
        declared.get(column) or _infer_column_type(values)
        for column, values in zip(table.columns, columns_values, strict=True)
    )


def table_schema_for(table: Table, *, rendering: Rendering) -> dict:
    """Returns Table Schema for this table and rendering. Field names match writer headers.
    Types are those `rendering.column_types` fixes, else come from cell values.
    """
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
    """Matches Arrow's column coercion without building an array in the CSV writer.
    Stringifies non-string values in `string` and `any` columns with `_cell_text` and casts
    integers to floats in `number` columns, excluding `bool`. Nulls and other values pass through
    unchanged."""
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
    """Whether a frame column of `data_type` contains text or only nulls, so `shared_column_cells`
    reads it as `str` and `None` cells."""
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
    """Frame column `name` as `rows_to_arrow_table` builds it from the column's cells, without
    building a cell per row. A text column typed `string` or `any` and a double column typed
    `number` cast in Arrow, since `_coerce_cell` passes their cells through. A `unit` column
    coerces each distinct cell once and takes the results back to the rows. Any other column
    coerces every cell, as the rows would. A double column comes back as the frame's
    buffers. `_row_groups` copies each group once."""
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
    """The rows of `table`, a window of a `Frame` or `ArrowRows` table with its columns in
    order, as `rows_to_arrow_table` builds them from `iter_rows`, under `schema`, built column
    by column."""
    arrays = [
        _frame_arrow_column(table, name, kind, field)
        for name, kind, field in zip(table.column_names, field_types, schema, strict=True)
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


PARQUET_ROW_GROUP_ROWS = 100_000
"""Sets a 100,000-row group target and flush threshold. A 2.5-million-row file with 7,936
groups of about 317 rows peaked at 1.36 GB on readback as PyArrow prefetched groups.
Coalescing bounds memory to one row group. Streams of 462,720 and 2,517,909 rows flushed
only a small number of times."""


def _row_groups(
    chunks: Iterable[Table],
    *,
    headers: Sequence[str],
    field_types: Sequence[str],
    schema: pa.Schema,
    row_group_rows: int,
) -> Iterator[pa.Table]:
    """The Arrow table of each `row_group_rows`-row group of `chunks`' rows, in
    order, with one group's rows at a time. All-empty chunks do not give any group.

    A `Frame` or `ArrowRows` chunk converts in Arrow (`frame_to_arrow_table`), one group's
    window of its rows at a time, so a chunk of any size has one group's converted rows. Any
    other chunk, a pivot or select table, converts its rows (`rows_to_arrow_table`). Each group is one contiguous
    Arrow chunk per column, with the cells the row conversion gives, so the Parquet bytes are
    the same either way."""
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
    """Coalesces validated rows into `row_group_rows` groups (`_row_groups`),
    bounding buffered memory to one group. Uses headers and types from the first chunk.
    Checks `size_bound` after each group and after `writer.close()` to include footer bytes.
    All-empty chunks produce zero row groups. `observe` is called with each group's Arrow
    table before it is written."""
    # Stubs require nominal `IO`. Runtime accepts this `RawIOBase` write/flush/tell/closed shape.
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
    """Streams Parquet rows into `sink` using first-chunk names and types, matching
    `table_schema_for`. `_write_parquet_stream` enforces row-group and size limits.
    `size_bound` defaults to `PARQUET_MAX_BYTES`, and `None` sets no bound. `row_group_rows` is
    the rows in each row group but the last (`PARQUET_ROW_GROUP_ROWS` when `None`). Output is
    deterministic for the same input and PyArrow version because Parquet embeds no wall-clock
    timestamp.
    `observe` is called with the Arrow table of each row group, as the file has it, before
    it is written."""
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
"""Frame1 bytes gathered before one `sink.write`. The encoder yields one piece per slice of at
most `dfo_frame_grammar.frame.CANONICAL_SLICE_ROWS` rows, so gathering pieces cuts the
per-write cost of hashing and storage while bounding the buffer."""


def write_frame1(chunks: Iterable[Frame], *, sink: Sink) -> WrittenArtifact:
    """Streams the canonical frame1 document of the rows of `chunks`, in order, into `sink`
    and returns `FRAME1_MEDIA_TYPE` metadata. Requires grammar `Frame` chunks in increasing
    `row_sort_key` order. The bytes, digest, and size equal those of one frame with every
    row. A write contains less than `FRAME1_WRITE_BYTES` of output plus one encoder piece: the
    document prefix or one slice of at most `CANONICAL_SLICE_ROWS` rows, whatever the chunk
    sizes. Select/pivot results use tabular writers."""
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
    """The frame1 document `data` as a grammar-valid frame in row order, the one way a stored
    frame1 document is read. `read_frame1_document` checks the document's shape, each column's
    cells convert to Arrow once (`_frame1_array`), and `build_frame_from_arrow` checks every
    column and sorts the rows. The `status` column is the grammar's to fill, so its cells are
    not read.

    Raises:
        FrameError: What `read_frame1_document`, `_frame1_array` and `build_frame_from_arrow`
            raise.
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
    """The Arrow array of a frame1 column's `cells`, for `build_frame_from_arrow` to check: a
    `value` column through `_frame1_values`, a `unit` column through `_frame1_units`, and any
    other column as strings.

    Raises:
        FrameError: What `_arrow_cells`, `_frame1_values` and `_frame1_units` raise.
    """
    if column == VALUE_COLUMN:
        return _frame1_values(cells)
    if column == UNIT_COLUMN:
        return _frame1_units(cells)
    return _arrow_cells(column, cells, pa.string())


def _arrow_cells(column: str, cells: Sequence[object], data_type: pa.DataType) -> pa.Array:
    """`cells` of frame1 column `column` as an Arrow array of `data_type`, the one conversion
    every frame1 column takes.

    Raises:
        FrameError: `lone_surrogate` for a string with one, and `schema_violation` for a cell
            `data_type` cannot represent.
    """
    try:
        return pa.array(cells, type=data_type)
    except UnicodeEncodeError as exc:
        raise FrameError("lone_surrogate", f"a {column} cell holds a lone surrogate") from exc
    except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        raise FrameError("schema_violation", f"a {column} cell is not a {data_type}") from exc


_JSON_NUMBER_TYPES = frozenset((int, float, type(None)))


def _frame1_values(cells: Sequence[object]) -> pa.Array:
    """The `value` cells, each a JSON number, as doubles: an integer past 2^53 rounds to the
    nearest one, as `float` rounds it. The cells' types are read once, so a column of doubles
    converts in Arrow alone. A null cell reaches `build_frame_from_arrow`, which refuses it.

    Raises:
        FrameError: `schema_violation` for a cell that is not a JSON number or null, a boolean
            or a string included, and an integer past the double range.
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
"""The `unit` column's type when no cell carries a recipe."""


def _frame1_units(cells: Sequence[object]) -> pa.Array:
    """The `unit` cells as an Arrow column `build_frame_from_arrow` reads: text when every cell
    is a ref or null, else the canonical `unit` column. Each distinct cell, keyed by its `repr`,
    reads once through `unit_cell_from_json`, which checks its JSON form, and converts once
    (`unit_cell_array`). The rows take their cell's array by its Arrow dictionary code.

    Raises:
        FrameError: What `unit_cell_from_json` raises.
    """
    if set(map(type, cells)) <= {str, type(None)}:
        # Refs alone: the grammar reads a text `unit` column as refs.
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
    """The frame1 document `data` has: a JSON object with `frame_version` at `FRAME_VERSION`,
    `columns` a list of distinct names, including every column `derive_columns`
    returns for the document's roles except those in `_FRAME1_OPTIONAL_COLUMNS`,
    and `rows` lists of one cell per column. The one rule both Datasets and Presentation read a stored
    frame1 document by. Cells are not read.

    Raises:
        FrameError: `schema_violation` for any other document, including bytes that do not
            parse (`ValueError` covers `JSONDecodeError` and an integer past Python's digit
            limit. `RecursionError` nesting past the parser). `lone_surrogate` for a column
            name with one.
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
    # The rows' types and lengths are read in C. A row outside them is named only on refusal.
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
"""Every column a frame can hold beside its role columns, the names the frame grammar reserves.
A column of a frame file outside this set is a role."""
# The reserved columns a frame1 document written before the grammar named them may lack.
_FRAME1_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, "measurementMethod", STATUS_COLUMN})
if not _FRAME1_OPTIONAL_COLUMNS <= RESERVED_FRAME_COLUMNS:
    raise AssertionError("an optional frame1 column is no frame column")


def frame_entity_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """Returns the frame columns between `STAT_VAR_COLUMN` and `TIME_PERIOD_COLUMN`, its
    entity roles. Raises `ValueError` if either marker is missing."""
    columns = tuple(columns)
    if STAT_VAR_COLUMN not in columns:
        raise ValueError(f"table has no {STAT_VAR_COLUMN!r} column")
    if TIME_PERIOD_COLUMN not in columns:
        raise ValueError(f"table has no {TIME_PERIOD_COLUMN!r} column")
    start = columns.index(STAT_VAR_COLUMN) + 1
    end = columns.index(TIME_PERIOD_COLUMN)
    return columns[start:end]


CANONICAL_FRAME_ROW_GROUP_ROWS = 100_000
"""Rows in each canonical frame row group but the last. A fixed count keeps the bytes independent
of how the rows arrive and bounds the writer's buffer to one group."""

_CANONICAL_FRAME_COMPRESSION = "zstd"


def write_canonical_frame(
    chunks: Iterable[Frame], *, sink: Sink, row_group_rows: int | None = None
) -> WrittenArtifact:
    """Streams the canonical frame of the rows of `chunks`, in order, into `sink` and returns
    `CANONICAL_FRAME_MEDIA_TYPE` metadata. Requires grammar `Frame` chunks sharing one column
    tuple, in canonical row order, which `Frame.from_table` trusts on read, each in the frame's
    `unit` layout: the recipe layout when a cell anywhere in the frame includes a recipe, as
    `frame_build.ParquetFrameChunks` yields a frame's chunks. The file takes the first chunk's
    layout. The bytes, digest and size equal those of one frame with every row, for one
    PyArrow version and `row_group_rows`, the rows in each row group but the last
    (`CANONICAL_FRAME_ROW_GROUP_ROWS` when `None`). At most one row group of rows is buffered.

    Raises:
        MaterialisationUsageError: A chunk includes a recipe where the first chunk's layout contains
            none.
    """
    if row_group_rows is None:
        row_group_rows = CANONICAL_FRAME_ROW_GROUP_ROWS
    first, stream = _prepare_stream(chunks)
    recipe = cast(Frame, first).table.schema.field(UNIT_COLUMN).type == RECIPE_UNIT_TYPE
    schema = canonical_frame_schema(first.columns, recipe=recipe)
    hashing = _HashingWriteWrapper(sink)
    # Stubs require nominal `IO`. Runtime accepts this `RawIOBase` write/flush/tell/closed shape.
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
    """The stored canonical frame's table, or only `columns` of it, read from `data` for
    `canonical_frame_rows` and `canonical_frame_document` and checked as `_checked_canonical_table`
    checks it. Its string columns stay dictionary encoded, so each distinct string is decoded
    once.

    Raises:
        FrameError, pa.ArrowException, OSError: As `_checked_canonical_table`.
    """
    return _checked_canonical_table(data, columns=columns, dictionary=True)


def read_canonical_frame(data: bytes) -> Frame:
    """The stored canonical frame `data` has, every column, as a `Frame`, checked as
    `_checked_canonical_table` checks it.

    Raises:
        FrameError, pa.ArrowException, OSError: As `_checked_canonical_table`.
    """
    table = _checked_canonical_table(data, columns=None, dictionary=False)
    return Frame.from_table(columns=tuple(table.column_names), table=table)


_NON_STRING_FRAME_COLUMNS = frozenset((VALUE_COLUMN, UNIT_COLUMN, STATUS_COLUMN))


def _checked_canonical_table(
    data: bytes, *, columns: Sequence[str] | None, dictionary: bool
) -> pa.Table:
    """The one check of a stored canonical frame, which every reader of one takes: the file's
    schema is a canonical frame's (`Frame.from_table`), `pa.Table.validate` checks each array,
    dictionary index and string before a reader takes them to Python, and no grain or `value`
    cell read is null. `Frame.from_table` trusts the cells, so a null grain cell would read
    through it and fail where its rows are built. With `dictionary`, string columns stay
    dictionary encoded.

    Raises:
        FrameError: `schema_violation` for a schema or a null cell outside the frame grammar.
        pa.ArrowException, OSError: `data` is no Parquet file, or has an array its
            buffers contradict. Arrow's `ArrowInvalid` is also a `ValueError`.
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
"""What reading a stored frame's bytes raises for bytes that do not decode as a frame: the
grammar's `FrameError`, which `read_frame1` raises for a document that is not JSON, the Parquet
and Arrow readers' own errors, and `UnicodeDecodeError` for a text cell that is not UTF-8. A bare
`ValueError` is a defect in the reading code, so it stays out. `pa.ArrowMemoryError` is an
`ArrowException` and a `MemoryError`, and says nothing about the bytes, so a reader that refuses
these catches `MemoryError` first. Datasets and Presentation refuse the same bytes by it."""


def read_stored_frame(data: bytes, *, media_type: str) -> Frame:
    """A version's stored frame as a `Frame`: the frame1 document (`read_frame1`) when
    `media_type` is `FRAME1_MEDIA_TYPE`, the canonical frame otherwise.

    Raises:
        FrameError: What `read_frame1` or `read_canonical_frame` raises.
    """
    if media_type == FRAME1_MEDIA_TYPE:
        return read_frame1(data)
    return read_canonical_frame(data)


def canonical_frame_rows(table: pa.Table) -> Iterator[tuple[object, ...]]:
    """The rows of a canonical frame table, whole or projected, as `Frame.rows` gives them, a
    `unit` cell as its grammar cell. Builds `_ROWS_SLICE` rows of Python objects at once."""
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
    """The frame1 document of a canonical frame table, as `json.loads` parses its canonical
    bytes: a whole-number value as an `int`, a unit as its JSON form. Each distinct string and
    unit is one shared object, so the rows have little beyond their lists."""
    columns = table.column_names
    cells = [shared_column_cells(table, name, json_form=True) for name in columns]
    return {
        "columns": list(columns),
        "frame_version": FRAME_VERSION,
        "rows": [list(row) for row in zip(*cells, strict=True)],
    }


def shared_column_cells(table: pa.Table, name: str, *, json_form: bool) -> list[object]:
    """One column's cells, each distinct value one shared object. A `unit` cell is its grammar
    cell, or with `json_form` its JSON form as parsed JCS. With `json_form` a value cell is
    parsed JCS too (`_jcs_number`)."""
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
    """A string column's cells, plain or dictionary encoded, each distinct string one object."""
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
"""JCS writes a number of this magnitude or more in exponent form, which parses as a float."""


def _jcs_number(value: float | None) -> float | int | None:
    """`value` as `json.loads` parses its JCS text: a whole number below `_JCS_EXPONENT_FROM` in
    magnitude as an `int`, any other number as the same float.

    JCS writes the shortest digits that round-trip to the double, as `repr` does, so the
    `int` is the one those digits spell. From 2**53 upward it can differ from `int(value)`,
    the double's exact value."""
    if value is not None and value.is_integer() and abs(value) < _JCS_EXPONENT_FROM:
        return int(Decimal(repr(value)))
    return value
