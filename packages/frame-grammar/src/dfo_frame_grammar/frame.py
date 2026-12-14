"""Canonical Arrow-backed frame materialisation and frame-byte serialisation."""

from __future__ import annotations

import math
import sys
import unicodedata
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pyarrow as pa
import rfc8785
from dfo_spec_kit.identity import canonicalize

from dfo_frame_grammar import grammar
from dfo_frame_grammar._unit_codec import (
    _STORED_UNIT_TYPES,
    _conform_unit,
    _holds_recipe,
    _unit_array,
    _unit_to_arrow,
    _unit_type,
)
from dfo_frame_grammar.columnar import (
    _grain_columns,
    _parsed_json_form,
    _sort_and_check,
    array_kernel,
    collation_sort_keys,
    scalar_kernel,
    unit_cells,
    unit_codes,
    unit_column_cells,
)
from dfo_frame_grammar.grammar import FrameError

__all__ = [
    "CANONICAL_SLICE_ROWS",
    "Frame",
    "canonical_frame_bytes",
    "canonical_frame_schema",
    "stream_canonical_frame_bytes",
    "unit_cell_array",
    "widen_frame_table",
]

# The most rows one piece of `stream_canonical_frame_bytes` contains.
#
# Rows are keyed and serialised this many at a time across chunk boundaries,
# whatever the chunk sizes, so one piece and the Python objects behind it never
# cover more rows than this. `stream_canonical_frame_bytes` reads it from this
# module when a stream starts. At this value, `frame_sha256` hashes a
# 1,000,000-row frame within 10% of the time one slice spanning the whole frame
# takes (0.52 s against 0.48 s), and the largest piece of that five-column frame
# is 1.9 MiB.
CANONICAL_SLICE_ROWS = 16_384

# Under the "short" repr style, `repr` of a finite double prints the
# shortest digits that round-trip, the digits ECMAScript's Number-to-String
# picks, and lays them out positionally exactly where the exponent is from
# -4 to 15. ECMAScript is positional from 1e-6 below 1e21, so inside
# 1e-4 <= |x| < 1e16 the two texts differ only in repr's trailing `.0` on an
# integral value. A build with the legacy repr style serialises every value
# through `rfc8785.dumps`.
_SHORT_FLOAT_REPR = sys.float_repr_style == "short"


def _normalize_ref(value: object, *, description: str) -> str:
    if not isinstance(value, str):
        raise FrameError(
            "schema_violation", f"{description} must be a string, got {type(value)!r}"
        )
    text = unicodedata.normalize("NFC", value)
    grammar.reject_lone_surrogates(text)
    if not text:
        raise FrameError(
            "schema_violation", f"{description} must be a non-empty string"
        )
    return text


def _normalize_stat_var(value: object) -> str:
    text = _normalize_ref(value, description="stat_var")
    grammar.validate_stat_var_ref(text)
    return text


def _normalize_optional_ref(value: object, *, description: str) -> str | None:
    return None if value is None else _normalize_ref(value, description=description)


def _normalize_time_period(value: object) -> str:
    if not isinstance(value, str):
        raise FrameError(
            "schema_violation", f"time_period must be a string, got {type(value)!r}"
        )
    text = unicodedata.normalize("NFC", value)
    grammar.reject_lone_surrogates(text)
    grammar.validate_time_period(text)
    return text


def _normalize_value(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrameError(
            "schema_violation", f"value must be an int or float, got {type(value)!r}"
        )
    try:
        result = float(value)
    except OverflowError as exc:
        raise FrameError(
            "non_finite_number", "value overflows the finite double domain"
        ) from exc
    if not math.isfinite(result):
        raise FrameError(
            "non_finite_number", f"value must be a finite number, got {value!r}"
        )
    return 0.0 if result == 0 else result


def canonical_frame_schema(
    columns: tuple[str, ...], *, recipe: bool = False
) -> pa.Schema:
    """Return the physical schema of a frame table with `columns`.

    The `unit` column's `request` struct contains the `recipe` and
    `deflation_basis` children only when `recipe` is true. A frame whose
    cells contain neither member has the default schema, the one frame grammar
    `1.0.0` reads, and a frame with either in some cell has the schema with
    `recipe=True`, the recipe layout. A writer that fixes its Parquet schema
    before it has seen every chunk passes `recipe=True` when its cells may
    contain either member, and puts each chunk's table in that layout with
    `widen_frame_table(table, recipe=True)`.
    """
    fields: list[pa.Field] = []
    for column in columns:
        if column == grammar.VALUE_COLUMN:
            field_type = pa.float64()
        elif column == grammar.UNIT_COLUMN:
            field_type = _unit_type(recipe=recipe)
        elif column == grammar.STATUS_COLUMN:
            field_type = pa.null()
        else:
            field_type = pa.string()
        fields.append(pa.field(column, field_type, nullable=True))
    return pa.schema(fields)


def unit_cell_array(cell: grammar.UnitCell | None, length: int) -> pa.Array:
    """`length` rows of `cell` in the canonical `unit` column type, the
    column type for a frame with `cell` in every row. Use the recipe layout
    when `cell` is a `grammar.UnitRequest` with a `recipe` or a
    `deflation_basis`, the layout without them otherwise.

    Raises:
        FrameError: `invalid_unit` when `cell` fails
            `grammar.validate_unit_cell`.
    """
    grammar.validate_unit_cell(cell)
    unit_type = _unit_type(
        recipe=isinstance(cell, grammar.UnitRequest)
        and (cell.recipe is not None or cell.deflation_basis is not None)
    )
    if cell is None:
        return pa.nulls(length, type=unit_type)
    return pa.repeat(pa.scalar(_unit_to_arrow(cell), type=unit_type), length)


def widen_frame_table(table: pa.Table, *, recipe: bool = False) -> pa.Table:
    """Return a canonical frame table, as built or as stored by any release,
    with its `unit` column in the current layout.

    The `unit` column may come in any layout a release stored: the
    two-member `struct<ref, request>`, which lacks a composed unit, or the
    three-member struct whose `request` lacks the conversion children, includes
    `recipe` alone (frame grammar `1.1.0`), or contains `recipe` and
    `deflation_basis`. The result has the recipe layout,
    `canonical_frame_schema(columns, recipe=True)`, when `recipe` is true or
    some cell contains a recipe or a deflation basis, and
    the default `canonical_frame_schema(columns)` otherwise. A table already
    under that schema is returned as it is; every cell is unchanged, so the
    canonical bytes are too. `Frame.from_table` applies this with `recipe`
    false, so a caller need not call it first. A writer whose Parquet schema
    is the recipe layout calls it with `recipe=True` on each chunk.

    Raises:
        FrameError: `schema_violation` for a table whose column names are
            not a derived frame column order, or whose schema differs from
            the canonical one in anything but the `unit` layout.
    """
    columns = tuple(table.schema.names)
    schema = canonical_frame_schema(columns)
    # A table without the derived columns may lack `unit` (position -1), so
    # no layout is placed for it.
    position = schema.get_field_index(grammar.UNIT_COLUMN)
    if not grammar._is_derived_columns(columns) or table.schema not in [
        schema.set(position, pa.field(grammar.UNIT_COLUMN, layout))
        for layout in _STORED_UNIT_TYPES
    ]:
        raise FrameError(
            "schema_violation",
            f"table schema {table.schema!r} is not a canonical frame schema "
            "under any unit layout",
        )
    unit = table.column(position)
    target = _unit_type(recipe=recipe or _holds_recipe(unit))
    if unit.type == target:
        return table
    conformed = pa.chunked_array(
        [_conform_unit(chunk, recipe=recipe) for chunk in unit.chunks],
        type=cast(Any, target),
    )
    return table.set_column(position, pa.field(grammar.UNIT_COLUMN, target), conformed)


def _concat_frame_tables(tables: Sequence[pa.Table]) -> pa.Table:
    """Concatenate frame tables of one column tuple, putting every `unit`
    column in the recipe layout when any of them has it."""
    recipe = any(
        table.schema.field(grammar.UNIT_COLUMN).type == _unit_type(recipe=True)
        for table in tables
    )
    return pa.concat_tables(
        [widen_frame_table(table, recipe=recipe) for table in tables]
    )


def _table_from_rows(
    *, columns: tuple[str, ...], rows: Sequence[tuple[object, ...]]
) -> pa.Table:
    schema = canonical_frame_schema(columns)
    arrays: list[pa.Array] = []
    for index, column in enumerate(columns):
        cells = [row[index] for row in rows]
        if column == grammar.UNIT_COLUMN:
            converted = {
                cell: _unit_to_arrow(cast("grammar.UnitCell | None", cell))
                for cell in set(cells)
            }
            unit = _unit_array([converted[cell] for cell in cells])
            arrays.append(unit)
            schema = canonical_frame_schema(
                columns, recipe=unit.type == _unit_type(recipe=True)
            )
            continue
        arrays.append(pa.array(cells, type=schema.field(column).type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _python_rows(
    columns: tuple[str, ...], table: pa.Table
) -> tuple[tuple[object, ...], ...]:
    """`table`'s rows as tuples of Python cells in `columns` order."""
    return tuple(
        zip(
            *(
                unit_column_cells(table.column(column))
                if column == grammar.UNIT_COLUMN
                else table.column(column).to_pylist()
                for column in columns
            ),
            strict=True,
        )
    )


@dataclass(frozen=True, eq=False)
class Frame:
    """A validated frame whose canonical representation is a PyArrow table."""

    columns: tuple[str, ...]
    table: pa.Table

    @property
    def rows(self) -> tuple[tuple[object, ...], ...]:
        """Every row as a tuple of Python cells in `columns` order.

        Materialises the whole table as Python objects on every access, at
        several times the table's memory. Columnar consumers read
        `table` instead.
        """
        return _python_rows(self.columns, self.table)

    @property
    def num_rows(self) -> int:
        """The number of rows, read from `table` without materialising them."""
        return self.table.num_rows

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Frame)
            and self.columns == other.columns
            and bool(self.table.equals(other.table))
        )

    def __hash__(self) -> int:
        """Hash `columns`, the row count, and the first, middle and last
        rows, read by position with `table.slice` and converted as `rows`
        converts them.

        Equal frames contain equal cells at every position whatever their
        chunking, so they hash equal. Frames of one shape that differ in
        a sampled row hash apart. Reads three rows, not the table.
        """
        count = self.table.num_rows
        positions = sorted({0, count // 2, count - 1}) if count else []
        sample = tuple(
            row
            for position in positions
            for row in _python_rows(self.columns, self.table.slice(position, 1))
        )
        return hash((self.columns, count, sample))

    @classmethod
    def from_table(cls, *, columns: tuple[str, ...], table: pa.Table) -> Frame:
        """Wrap a table that already contains a canonical frame.

        Only for a table this package built that the caller stored and has
        verified since, such as `frame.table` written to Parquet by the
        same service and read back after its object checksum matched. The
        table must contain `canonical_frame_schema(columns)` with its `unit`
        column in any layout a release stored, and `columns` must be a
        derived column tuple. Nothing else is checked. The frame stores the
        table as `widen_frame_table` gives it: the recipe layout exactly
        when some cell contains a recipe.
        Cell contents are trusted: a null grain cell, a non-NFC string, or
        a NaN or `-0.0` value passes here and serialises wrongly. A `unit`
        cell outside its forms, such as a struct with no variant or more
        than one, or a `composed` member that is not a composed unit's JSON
        text, passes here and raises `FrameError` where the cells are read
        (`unit_cells`, `Frame.rows`, `canonical_frame_bytes`). Rows out of
        the order
        `columnar.collation_sort_keys` gives, or with equal grains, make
        `canonical_frame_bytes` and `frame_sha256` raise
        `row_key_not_increasing`. Every other table, including any
        from outside the service, goes through `build_frame_from_arrow`.

        Raises:
            FrameError: `schema_violation` when `columns` is not what
                `grammar.derive_columns` gives for its role columns, with
                or without `reporting_organisation`, or
                the table's schema differs from `canonical_frame_schema` in
                anything but the `unit` layout.
        """
        if not grammar._is_derived_columns(columns):
            raise FrameError(
                "schema_violation",
                f"columns {list(columns)!r} are not a derived frame column order",
            )
        if tuple(table.schema.names) != columns:
            raise FrameError(
                "schema_violation",
                f"table columns {table.schema.names!r} are not {list(columns)!r}",
            )
        return cls(columns=columns, table=widen_frame_table(table))

    @classmethod
    def _from_validated(cls, *, columns: tuple[str, ...], table: pa.Table) -> Frame:
        """`from_table` for this package's builders, whose `columns` come
        from `grammar.derive_columns` already, and whose `unit` column has
        the recipe layout exactly when a cell contains a recipe."""
        recipe = _holds_recipe(table.column(grammar.UNIT_COLUMN))
        if table.schema != canonical_frame_schema(columns, recipe=recipe):
            raise ValueError("validated frame table does not have the canonical schema")
        return cls(columns=columns, table=table)

    @classmethod
    def build(
        cls,
        *,
        role_keys: Iterable[str],
        rows: Iterable[Mapping[str, object]],
    ) -> Frame:
        """Validate mapping rows and finish in the canonical Arrow schema.

        The frame includes the `reporting_organisation` column when any row
        includes the key, with `None` in the rows that lack it. Otherwise its
        columns are those `grammar.derive_columns(role_keys)` gives.

        The rows go into one table as given, which `columnar.collation_sort_keys`
        then sorts and checks for duplicate grains, as in
        `build_frame_from_arrow`.

        Raises:
            FrameError: `duplicate_row_key` when two rows share a grain, or
                the category of the first cell that fails validation.
        """
        role_keys = tuple(role_keys)
        role_columns = grammar.normalize_role_keys(role_keys)
        required = {
            grammar.STAT_VAR_COLUMN,
            grammar.TIME_PERIOD_COLUMN,
            grammar.VALUE_COLUMN,
            *role_columns,
        }
        allowed = required | {
            grammar.UNIT_COLUMN,
            *grammar.FACET_IDENTITY_COLUMNS,
            grammar.REPORTING_ORGANISATION_COLUMN,
        }

        built_cells: list[dict[str, object]] = []
        reporting_organisation = False
        for raw_row in rows:
            raw_key_by_norm: dict[str, str] = {}
            row: dict[str, object] = {}
            for raw_key, cell in raw_row.items():
                if not isinstance(raw_key, str):
                    raise FrameError(
                        "schema_violation",
                        f"row key must be a string, got {type(raw_key)!r}",
                    )
                key = unicodedata.normalize("NFC", raw_key)
                if key in raw_key_by_norm and raw_key_by_norm[key] != raw_key:
                    raise FrameError(
                        "schema_violation",
                        f"row keys {raw_key!r} and {raw_key_by_norm[key]!r} "
                        "collide after NFC normalisation",
                    )
                raw_key_by_norm[key] = raw_key
                row[key] = cell
            if grammar.STATUS_COLUMN in row:
                raise FrameError(
                    "schema_violation", "status is reserved and may not be supplied"
                )
            unknown = set(row) - allowed
            if unknown:
                raise FrameError(
                    "schema_violation",
                    f"row carries unknown column(s): {sorted(unknown)!r}",
                )
            missing = required - set(row)
            if missing:
                raise FrameError(
                    "schema_violation",
                    f"row is missing required column(s): {sorted(missing)!r}",
                )
            cells: dict[str, object] = {
                grammar.STAT_VAR_COLUMN: _normalize_stat_var(
                    row[grammar.STAT_VAR_COLUMN]
                ),
                grammar.TIME_PERIOD_COLUMN: _normalize_time_period(
                    row[grammar.TIME_PERIOD_COLUMN]
                ),
                grammar.VALUE_COLUMN: _normalize_value(row[grammar.VALUE_COLUMN]),
                grammar.UNIT_COLUMN: grammar.unit_cell_from_json(
                    row.get(grammar.UNIT_COLUMN)
                ),
                grammar.STATUS_COLUMN: None,
            }
            for role in role_columns:
                cells[role] = _normalize_ref(row[role], description=f"role {role!r}")
            for axis in grammar.FACET_IDENTITY_COLUMNS:
                cells[axis] = _normalize_optional_ref(
                    row.get(axis), description=f"facet {axis!r}"
                )
            if grammar.REPORTING_ORGANISATION_COLUMN in row:
                reporting_organisation = True
            cells[grammar.REPORTING_ORGANISATION_COLUMN] = _normalize_optional_ref(
                row.get(grammar.REPORTING_ORGANISATION_COLUMN),
                description="reporting_organisation",
            )
            built_cells.append(cells)

        columns = grammar.derive_columns(
            role_keys, reporting_organisation=reporting_organisation
        )
        built_rows = [
            tuple(cells[column] for column in columns) for cells in built_cells
        ]
        table = _table_from_rows(columns=columns, rows=built_rows)
        return cls._from_validated(
            columns=columns, table=_sort_and_check(table, columns=columns)
        )


def canonical_frame_bytes(frame: Frame) -> bytes:
    """Return the frame's canonical JCS document bytes.

    Built by `stream_canonical_frame_bytes` over the one frame, so no more
    than `CANONICAL_SLICE_ROWS` rows exist as Python objects at once and
    `Frame.rows` is never read.

    Raises:
        FrameError: `row_key_not_increasing` when the table's rows are not
            in strictly increasing `columnar.collation_sort_keys` order,
            which is `row_sort_key` order. `Frame.build` and
            `build_frame_from_arrow` sort by those keys. Only a table
            wrapped by `Frame.from_table` or the `Frame` constructor can
            break the order.
    """
    return b"".join(stream_canonical_frame_bytes([frame]))


def stream_canonical_frame_bytes(chunks: Iterable[Frame]) -> Iterator[bytes]:
    """Yield JCS byte pieces that, concatenated in order, are the canonical
    document ``{"columns": [...], "frame_version": ..., "rows": [...]}`` of
    the logical frame formed by concatenating ``chunks``' rows in order.
    `canonical_frame_bytes` is this function over a single chunk.

    Rows are keyed and serialised in slices of `CANONICAL_SLICE_ROWS`, read
    when the stream starts, that span chunk boundaries. The pieces are the
    document's prefix, one piece per slice containing that slice's rows, and
    the closing ``]}``, plus a lone ``,`` before a `value` refusal. No piece
    contains more than `CANONICAL_SLICE_ROWS` rows, whatever the chunk sizes: a
    chunk larger than a slice yields several pieces. Chunk tables are
    buffered until they contain a full slice or the input ends, so at most one
    slice of rows exists as Python objects at once, and the buffered Arrow
    tables contain fewer than `CANONICAL_SLICE_ROWS` rows plus one chunk. A
    chunk's rows can therefore be yielded after later chunks have been read.
    Every row before a refused one is still checked and yielded before the
    refusal.

    Each chunk is a fully validated `Frame`, never a raw PyArrow record
    batch or row dict: every cell this function serialises has already
    passed through `Frame.build`'s normalisers (NFC, `-0.0` collapse,
    int/float convergence) exactly once, rather than a second path that
    could drift from them.

    Chunks may contain the `unit` column in either layout. The buffered
    tables take the recipe layout together when one of them has it.

    A later chunk whose `columns` differs from the first chunk's raises
    `FrameError("column_mismatch", ...)` once the buffered rows before it
    have streamed. Each slice's grain is keyed with
    `columnar.collation_sort_keys`, the keys both builders sort by, which
    order rows as `row_sort_key` does. A row whose key is not strictly
    greater than the previous row's -- checked both within a chunk and
    across a chunk boundary, so a chunk assembled by some means other than
    the builders cannot silently produce out-of-order or duplicate-keyed
    streamed bytes -- raises `FrameError("row_key_not_increasing", ...)`.
    Equal keys fail the same check `Frame.build` applies to one frame's
    rows, extended across the whole stream. An empty ``chunks``
    iterable raises `FrameError("schema_violation", ...)`: with zero
    chunks there is no frame whose `columns` this function could emit.

    Relies on the canonical document's JCS shape: sorted
    top-level keys put `rows` last, so
    ``rfc8785.dumps({...,"rows":[]})`` minus its closing ``]}`` is exactly
    the prefix every row byte sequence is appended after, and JCS
    serialises each array element independently, so a row is ``[``, its
    cells' JCS texts joined by commas, and ``]``. Each slice is
    serialised a column at a time (`_cell_bytes`) and its rows joined with
    Arrow string kernels, so the bytes are those `rfc8785.dumps` gives for
    each row's list of cells as `to_pylist` reads them, the `unit` cell in
    its JSON form. A NaN or infinite `value`, which only a table wrapped by
    `Frame.from_table` or the `Frame` constructor can accept, raises
    `rfc8785.FloatDomainError` once the rows before it are yielded.
    """
    slice_rows = CANONICAL_SLICE_ROWS
    columns: tuple[str, ...] | None = None
    last_key: pa.Table | None = None
    pending: list[pa.Table] = []
    pending_rows = 0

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
            # Sorted top-level keys put "rows" last, so the empty-rows
            # document always ends in the two bytes `]}`. Stripping them
            # leaves the exact prefix every row byte sequence is appended
            # after (see this function's docstring).
            assert prefix.endswith(b"]}")
            yield prefix[:-2]
        elif frame.columns != columns:
            # Stream the buffered rows first, so a disorder among them
            # refuses as `row_key_not_increasing` before this chunk is.
            if pending_rows:
                yield from _stream_rows(
                    Frame(columns=columns, table=_concat_frame_tables(pending)),
                    last_key,
                    slice_rows=slice_rows,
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
        last_key = yield from _stream_rows(
            Frame(columns=columns, table=table.slice(0, full_rows)),
            last_key,
            slice_rows=slice_rows,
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
        yield from _stream_rows(
            Frame(columns=columns, table=_concat_frame_tables(pending)),
            last_key,
            slice_rows=slice_rows,
        )
    yield b"]}"


def _stream_rows(
    frame: Frame, last_key: pa.Table | None, *, slice_rows: int
) -> Generator[bytes, None, pa.Table | None]:
    """Yield the bytes of `frame`'s rows for `stream_canonical_frame_bytes`,
    one piece per slice of `slice_rows` rows, each row preceded by a comma
    unless it is the stream's first, and return the last row's key as a
    one-row table of `collation_sort_keys`.

    Raises:
        FrameError: `row_key_not_increasing` when a row's key is not
            strictly greater than the one before it, starting from
            `last_key`, after the rows before it are yielded.
        rfc8785.FloatDomainError: For the first NaN or infinite `value`,
            after the rows before it and its leading comma are yielded.
    """
    grain = _grain_columns(frame.columns)
    table = frame.table
    for slice_start in range(0, table.num_rows, slice_rows):
        row_slice = table.slice(slice_start, slice_rows)
        keys = collation_sort_keys(row_slice, grain)
        refusals = [_first_disorder(keys, last_key)]
        cells: list[pa.Array] = []
        for column in frame.columns:
            column_cells, refusal = _cell_bytes(
                row_slice.column(column), unit=column == grammar.UNIT_COLUMN
            )
            cells.append(column_cells)
            refusals.append(refusal)
        first = min(
            (refusal for refusal in refusals if refusal is not None),
            key=lambda refusal: (refusal.row, refusal.after_comma),
            default=None,
        )
        count = row_slice.num_rows if first is None else first.row
        if count:
            yield _row_bytes(cells, count, first_of_stream=last_key is None)
        if first is not None:
            if first.after_comma and (count or last_key is not None):
                yield b","
            raise first.error
        last_key = keys.slice(row_slice.num_rows - 1)
    return last_key


@dataclass(frozen=True, slots=True)
class _Refusal:
    """The first row of a slice that the per-row serialisation refuses at,
    and the error it raises there.

    `after_comma` is true for a `value` cell `rfc8785.dumps` refuses, whose
    row's leading comma the stream yields before it raises, and false for a
    key out of order, which refuses before the comma and first at a shared
    row.
    """

    row: int
    error: Exception
    after_comma: bool


def _first_disorder(keys: pa.Table, last_key: pa.Table | None) -> _Refusal | None:
    """`row_key_not_increasing` at the first row of `keys` whose key is not
    strictly greater than the row before it, the first row compared with
    `last_key`, or `None` when every row's is.

    Compares the key columns lexicographically, as Python compares the
    tuple of a row's cells: Arrow orders `int8` ranks numerically, and
    string and binary payloads by bytes, which for UTF-8 is code-point
    order.
    """
    compared = keys if last_key is None else pa.concat_tables([last_key, keys])
    pairs = compared.num_rows - 1
    if pairs < 1:
        return None
    # A row follows the one before it. Without `last_key` the first pair
    # ends at the slice's second row.
    offset = 0 if last_key is not None else 1
    increasing: pa.Array = pa.repeat(pa.scalar(False), pairs)
    for column in reversed(compared.columns):
        values = column.combine_chunks()
        after, before = values.slice(1), values.slice(0, pairs)
        increasing = array_kernel(
            "or",
            array_kernel("greater", after, before),
            array_kernel("and", array_kernel("equal", after, before), increasing),
        )
    if scalar_kernel("all", increasing).as_py():
        return None
    failed = array_kernel("indices_nonzero", array_kernel("invert", increasing))
    return _Refusal(
        row=cast(int, failed[0].as_py()) + offset,
        error=FrameError(
            "row_key_not_increasing",
            "a row's row_sort_key is not strictly greater than "
            "the previous row's, within or across chunks",
        ),
        after_comma=False,
    )


def _cell_bytes(
    values: pa.ChunkedArray, *, unit: bool
) -> tuple[pa.Array, _Refusal | None]:
    """Each row's cell of a canonical frame column as the JCS bytes
    `rfc8785.dumps` gives for the value `to_pylist` reads, the `unit` cell
    in its JSON form, and the first row whose cell `rfc8785.dumps` refuses.

    `value` takes `_float64_cells` and `status` is `null` on every row. The
    `unit` and string columns run `rfc8785.dumps` once per distinct value,
    by `unit_codes` and `dictionary_encode`. Only a non-finite `value`
    refuses. `_concat_frame_tables` has checked the column types.

    Raises:
        FrameError: For a `unit` value outside the cell's forms, as
            `unit_cells` raises it.
    """
    column = values.combine_chunks()
    if unit:
        codes = unit_codes(column)
        distinct = [_parsed_json_form(cell) for cell in unit_cells(column, codes)]
        return _distinct_cells(distinct, codes.codes), None
    if pa.types.is_float64(column.type):
        return _float64_cells(column)
    if pa.types.is_null(column.type):
        return pa.repeat(pa.scalar(b"null"), len(column)), None
    encoded = array_kernel("dictionary_encode", column, null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    return _distinct_cells(encoded.dictionary.to_pylist(), encoded.indices), None


def _distinct_cells(distinct: list[Any], codes: pa.Array) -> pa.Array:
    """`rfc8785.dumps` of each of `distinct`, taken to each row by `codes`."""
    encoded = pa.array([rfc8785.dumps(value) for value in distinct], pa.binary())
    return array_kernel("take", encoded, codes)


def _float64_cells(column: pa.Array) -> tuple[pa.Array, _Refusal | None]:
    """Each `float64` cell's JCS text through `_number_text`, `null` for a
    null cell, and the first non-finite row with the
    `rfc8785.FloatDomainError` `rfc8785.dumps` raises for NaN and the
    infinities."""
    finite = array_kernel("fill_null", array_kernel("is_finite", column), True)
    refusal = None
    if not scalar_kernel("all", finite).as_py():
        row = cast(
            int,
            array_kernel("indices_nonzero", array_kernel("invert", finite))[0].as_py(),
        )
        refusal = _Refusal(
            row=row,
            error=rfc8785.FloatDomainError(column[row].as_py()),
            after_comma=True,
        )
        column = array_kernel("if_else", finite, column, 0.0)
    text = [
        "null" if value is None else _number_text(value) for value in column.to_pylist()
    ]
    return pa.array(text, pa.string()).cast(pa.binary()), refusal


def _number_text(value: float) -> str:
    """`rfc8785.dumps(value)` as text for a finite `value`: `0` for either
    zero, `repr` less a trailing `.0` for 1e-4 <= |value| < 1e16 (see
    `_SHORT_FLOAT_REPR`), and `rfc8785.dumps` for the rest."""
    if value == 0:
        return "0"
    if _SHORT_FLOAT_REPR and 1e-4 <= abs(value) < 1e16:
        return repr(value).removesuffix(".0")
    return rfc8785.dumps(value).decode()


def _row_bytes(
    cells: Sequence[pa.Array], count: int, *, first_of_stream: bool
) -> bytes:
    """The first `count` rows of `cells` as `,[cell,...]` each, without the
    leading comma when they open the stream."""
    joined = array_kernel("binary_join_element_wise", *cells, b",")
    framed = array_kernel(
        "binary_join_element_wise", b",[", joined.slice(0, count), b"]", b""
    )
    _, offsets_buffer, data = framed.buffers()
    assert offsets_buffer is not None
    assert data is not None
    offsets = memoryview(offsets_buffer).cast("i")
    start = offsets[framed.offset] + (1 if first_of_stream else 0)
    end = offsets[framed.offset + count]
    return memoryview(data)[start:end].tobytes()
