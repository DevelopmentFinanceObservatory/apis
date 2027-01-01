"""Grammar-aware Arrow kernels. A consumer of `Frame.table` that uses them orders rows and
identifies units as frame construction does.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NoReturn, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_spec_kit.identity import canonicalize

from dfo_frame_grammar import grammar
from dfo_frame_grammar._unit_codec import (
    _canonical_unit_from_mapping,
    _unit_type,
    _without_nulls,
)
from dfo_frame_grammar.grammar import FrameError

__all__ = [
    "UnitCodes",
    "array_kernel",
    "call_kernel",
    "collation_keys",
    "collation_sort_keys",
    "map_units",
    "scalar_kernel",
    "unit_cells",
    "unit_codes",
    "unit_column_cells",
]

_UNIT_TYPES = (_unit_type(recipe=False), _unit_type(recipe=True))
_SAME_WIDTH_INT = {16: pa.int16(), 32: pa.int32(), 64: pa.int64()}


def call_kernel(name: str, *args: object, **kwargs: object) -> object:
    """Call a `pyarrow.compute` function, including those the type stubs omit."""
    return cast("Callable[..., object]", getattr(pc, name))(*args, **kwargs)


def array_kernel(name: str, *args: object, **kwargs: object) -> pa.Array:
    """Raises:
    AssertionError: the function did not return a `pa.Array`, as with a chunked argument.
    """
    result = call_kernel(name, *args, **kwargs)
    assert isinstance(result, pa.Array)
    return result


def scalar_kernel(name: str, *args: object, **kwargs: object) -> pa.Scalar:
    result = call_kernel(name, *args, **kwargs)
    assert isinstance(result, pa.Scalar)
    return result


def _combined(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


@dataclass(frozen=True, slots=True)
class UnitCodes:
    """One dense code per row, numbered by first occurrence. `first_rows` has each code's first row."""

    codes: pa.Array
    first_rows: pa.Array

    @property
    def count(self) -> int:
        return len(self.first_rows)


def _dense(key: pa.Array) -> pa.Array:
    encoded = array_kernel("dictionary_encode", key, null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    return array_kernel("cast", encoded.indices, pa.int64())


def _leaf_codes(values: pa.Array) -> pa.Array:
    """Floats are coded by bit pattern, so `-0.0` and `0.0` stay distinct. Other types get a code
    per row, which is exact but does not deduplicate.
    """
    data_type = values.type
    if not _is_hashed(data_type):
        return pa.array(range(len(values)), type=pa.int64())
    if pa.types.is_floating(data_type):
        return _dense(values.view(_SAME_WIDTH_INT[data_type.bit_width]))
    return _dense(values)


def _is_hashed(data_type: pa.DataType) -> bool:
    if isinstance(data_type, pa.StructType):
        return all(_is_hashed(field.type) for field in data_type)
    if isinstance(data_type, pa.DictionaryType):
        return _is_hashed(data_type.value_type)
    return (
        pa.types.is_null(data_type)
        or pa.types.is_boolean(data_type)
        or pa.types.is_integer(data_type)
        or pa.types.is_floating(data_type)
        or pa.types.is_string(data_type)
        or pa.types.is_large_string(data_type)
        or pa.types.is_binary(data_type)
        or pa.types.is_large_binary(data_type)
    )


def _combine_codes(left: pa.Array, right: pa.Array) -> pa.Array:
    """Re-encoding after each pair keeps intermediate keys below int64 overflow."""
    if not len(right):
        return right
    width = cast(int, scalar_kernel("max", right).as_py()) + 1
    key = array_kernel(
        "add", array_kernel("multiply", left, pa.scalar(width, pa.int64())), right
    )
    return _dense(key)


def _row_codes(values: pa.Array) -> pa.Array:
    if isinstance(values, pa.DictionaryArray):
        # Arrow has no cast from a dictionary of structs or lists to its value type.
        return _row_codes(array_kernel("take", values.dictionary, values.indices))
    if not pa.types.is_struct(values.type):
        return _leaf_codes(values)
    assert isinstance(values, pa.StructArray)
    # The validity code separates a null struct from one with all-null children.
    codes = _dense(array_kernel("is_valid", values))
    for child in values.flatten():
        # An all-null hashed child partitions nothing.
        if child.null_count == len(child) and _is_hashed(child.type):
            continue
        codes = _combine_codes(codes, _row_codes(child))
    return codes


def unit_codes(unit: pa.Array | pa.ChunkedArray) -> UnitCodes:
    """Code each row of `unit` by value from its leaf columns, since PyArrow cannot
    `dictionary_encode` or `group_by` a struct.

    Float leaves compare by bit pattern, and a leaf of an unhashed type gets a fresh code on every
    row.
    """
    values = _combined(unit)
    codes = _row_codes(values)
    grouped = (
        pa.table({"code": codes, "row": pa.array(range(len(codes)), pa.int64())})
        .group_by("code", use_threads=False)
        .aggregate([("row", "min")])
        .sort_by("code")
    )
    return UnitCodes(codes=codes, first_rows=grouped.column("row_min").combine_chunks())


def map_units(
    unit: pa.Array | pa.ChunkedArray,
    function: Callable[[object], object],
    *,
    result_type: pa.DataType,
) -> pa.Array:
    """`function` receives distinct values in order of first occurrence, so the first value it
    refuses belongs to the earliest refused row.
    """
    values = _combined(unit)
    codes = unit_codes(values)
    distinct = array_kernel("take", values, codes.first_rows).to_pylist()
    mapped = pa.array([function(value) for value in distinct], type=result_type)
    return array_kernel("take", mapped, codes.codes)


def unit_cells(
    unit: pa.Array | pa.ChunkedArray, codes: UnitCodes
) -> list[grammar.UnitCell | None]:
    """Cells in the form `Frame.rows` gives them."""
    distinct = array_kernel("take", _combined(unit), codes.first_rows).to_pylist()
    return [_canonical_unit_from_mapping(value) for value in distinct]


def unit_column_cells(
    unit: pa.Array | pa.ChunkedArray, *, json_form: bool = False
) -> list[object]:
    """Each row's cell, one object shared by equal rows. `json_form` gives the parsed JCS form.

    Raises:
        FrameError: For a stored value outside the `unit` cell's forms.
    """
    codes = unit_codes(unit)
    distinct: list[object] = list(unit_cells(unit, codes))
    if json_form:
        distinct = [
            _parsed_json_form(cast("grammar.UnitCell | None", cell))
            for cell in distinct
        ]
    return [distinct[code] for code in cast("list[int]", codes.codes.to_pylist())]


def _parsed_json_form(cell: grammar.UnitCell | None) -> object:
    if cell is None or isinstance(cell, str):
        return cell
    return json.loads(canonicalize(cell.as_json()))


def _request_payload_of(value: object) -> bytes | None:
    if value is None:
        return None
    request = cast("Mapping[str, object]", value)
    return canonicalize(
        grammar.unit_request_from_json(_without_nulls(request)).as_json()
    )


def _unit_payload(unit: pa.Array) -> pa.Array:
    """UTF-8 of a ref, JCS of a request or composed unit, empty for null. Byte order is then the
    grammar's code-point order.
    """
    refs, requests, composed = (
        array_kernel("struct_field", unit, member)
        for member in ("ref", "request", "composed")
    )
    payload = array_kernel(
        "cast", array_kernel("coalesce", refs, composed), pa.binary()
    )
    if scalar_kernel("any", array_kernel("is_valid", requests)).as_py():
        payload = array_kernel(
            "coalesce",
            payload,
            map_units(requests, _request_payload_of, result_type=pa.binary()),
        )
    return array_kernel("fill_null", payload, b"")


def _rank(*conditions: pa.Array) -> pa.Array:
    rank: pa.Array | pa.Scalar = pa.scalar(len(conditions), pa.int8())
    for position in reversed(range(len(conditions))):
        rank = array_kernel(
            "if_else", conditions[position], pa.scalar(position, pa.int8()), rank
        )
    assert isinstance(rank, pa.Array)
    return rank


def collation_keys(values: pa.Array | pa.ChunkedArray) -> tuple[pa.Array, pa.Array]:
    """Rank and payload arrays whose ascending order is `grammar.cell_sort_key`'s, equal exactly
    when the cells are.

    Raises:
        TypeError: `values` is neither a string column nor the canonical `unit` struct.
    """
    array = _combined(values)
    if pa.types.is_string(array.type):
        is_null = array_kernel("is_null", array)
        return _rank(is_null), array_kernel("fill_null", array, "")
    if array.type in _UNIT_TYPES:
        is_null = array_kernel("is_null", array)
        has_ref, has_request = (
            array_kernel("is_valid", array_kernel("struct_field", array, member))
            for member in ("ref", "request")
        )
        return _rank(is_null, has_ref, has_request), _unit_payload(array)
    raise TypeError(f"no grammar collation for arrow type {array.type!r}")


def collation_sort_keys(table: pa.Table, columns: Sequence[str]) -> pa.Table:
    """Sorting by every column gives `grammar.row_sort_key` order when `columns` is the grain."""
    keys = table.select([])
    for position, column in enumerate(columns):
        rank, payload = collation_keys(table.column(column))
        keys = keys.append_column(f"__collate_{position}_rank", rank)
        keys = keys.append_column(f"__collate_{position}_payload", payload)
    return keys


def _grain_columns(columns: Sequence[str]) -> list[str]:
    return [column for column in columns if column not in grammar._NON_GRAIN_COLUMNS]


def _is_constant(values: pa.Array) -> bool:
    """Key arrays are non-null."""
    if len(values) < 2:
        return True
    least, greatest = cast("pa.StructScalar", scalar_kernel("min_max", values)).values()
    return least == greatest


def _varying_keys(table: pa.Table, columns: Sequence[str]) -> list[pa.Array]:
    keys: list[pa.Array] = []
    for column in _grain_columns(columns):
        rank, payload = collation_keys(table.column(column))
        if not (_is_constant(rank) and _is_constant(payload)):
            keys += [rank, payload]
    return keys


def _sort_and_check(table: pa.Table, *, columns: Sequence[str]) -> pa.Table:
    """Sort by the grain columns that vary, in `grammar.row_sort_key` order.

    Each key array is freed before the next and rows are taken after the check, so two sorted copies
    never coexist.

    Raises:
        FrameError: `duplicate_row_key` when two rows share a grain.
    """
    if table.num_rows < 2:
        return table
    keys = _varying_keys(table, columns)
    if not keys:
        _refuse_duplicate()
    names = [f"__collate_{position}" for position in range(len(keys))]
    indices = array_kernel(
        "sort_indices",
        pa.Table.from_arrays(keys, names=names),
        sort_keys=[(name, "ascending") for name in names],
    )
    duplicate: pa.Array | None = None
    for key in keys:
        value = key.take(indices)
        equal = array_kernel("equal", value.slice(1), value.slice(0, len(value) - 1))
        del value
        duplicate = (
            equal if duplicate is None else array_kernel("and_kleene", duplicate, equal)
        )
        if not scalar_kernel("any", duplicate).as_py():
            break
    else:
        _refuse_duplicate()
    del keys, duplicate, key, equal
    return table.take(indices)


def _refuse_duplicate() -> NoReturn:
    raise FrameError(
        "duplicate_row_key",
        "two rows share the same grain (every cell except value, status and "
        "reporting_organisation)",
    )
