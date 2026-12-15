from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.series_coverage.coverage_types import Role
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    FACET_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)

__all__ = [
    "SeriesKey",
]


ROLE_COLUMNS: dict[Role, str] = {"donor": DONOR_COLUMN, "recipient": RECIPIENT_COLUMN}


type SeriesKey = Literal["variable", "facet_id", "donor", "recipient"]
"""A column of a series' key (`_SERIES_KEY_COLUMNS`)."""


# An observation group's key (`dfo_data_tools.indexes.series_coverage.schema`'s module docstring): the
# dictionary-encoded columns `CoverageIndex` stores, and the grain at which
# every row is unique.
SERIES_KEY_COLUMNS: tuple[str, ...] = (
    VARIABLE_COLUMN,
    FACET_COLUMN,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
)


_SERIES_KEY_ORDER = (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)


def row_series(rows: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """The distinct observation groups in `rows`, represented by one-chunk dictionary columns as
    `(series, 3)` codes of each `(variable, recipient, donor)` key in sorted order, plus each row's
    position among those groups."""
    codes = np.stack([dictionary_codes(rows[column]) for column in _SERIES_KEY_ORDER], axis=1)
    series, inverse = np.unique(codes, axis=0, return_inverse=True)
    return series, inverse.reshape(-1)


def dictionary_codes(column: pa.ChunkedArray) -> np.ndarray:
    """A one-chunk dictionary column's codes, as a numpy view over the
    chunk's index buffer (no copy)."""
    return cast("pa.DictionaryArray", column.chunk(0)).indices.to_numpy()


def decode_codes(dictionary: pa.Array, codes: np.ndarray) -> list[str]:
    """Returns the strings selected by `codes`, converting only `codes.size` values."""
    return cast("list[str]", dictionary.take(codes).to_pylist())


def _sort_dictionary(column: pa.ChunkedArray) -> pa.DictionaryArray:
    """Returns one array with a sorted dictionary of distinct values, so codes
    follow string order and each value has one code. A dictionary with repeated values maps every original code to the same code for that value."""
    encoded = cast("pa.DictionaryArray", column.combine_chunks())
    distinct = pc.unique(encoded.dictionary)
    ordered = distinct.take(pc.array_sort_indices(distinct))
    rank = pc.index_in(encoded.dictionary, value_set=ordered).to_numpy()
    return pa.DictionaryArray.from_arrays(pa.array(rank[encoded.indices.to_numpy()]), ordered)


def dictionary_encode_keys(table: pa.Table) -> pa.Table:
    """Dictionary-encodes key columns over sorted dictionaries of distinct
    values, unifying dictionaries first."""
    for name in SERIES_KEY_COLUMNS:
        column = table[name]
        if not pa.types.is_dictionary(column.type):
            column = pc.dictionary_encode(column)
        index = table.schema.get_field_index(name)
        field = pa.field(name, column.type, nullable=table.schema.field(index).nullable)
        table = table.set_column(index, field, column)
    table = table.unify_dictionaries()
    for name in SERIES_KEY_COLUMNS:
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.schema.field(index), _sort_dictionary(table[name]))
    return table


def group_rows(table: pa.Table) -> pa.Table:
    """Combines chunks and stably sorts by `(variable, facet_id)` when
    needed, keeping each variable and pair group contiguous for binary search.
    """
    if table.num_rows == 0:
        return table.combine_chunks()
    facet_count = len(cast("pa.DictionaryArray", table[FACET_COLUMN].chunk(0)).dictionary)
    keys = dictionary_codes(table[VARIABLE_COLUMN]).astype(
        np.int64
    ) * facet_count + dictionary_codes(table[FACET_COLUMN])
    if bool(np.all(keys[:-1] <= keys[1:])):
        return table.combine_chunks()
    return table.take(np.argsort(keys, kind="stable"))


def code_run(codes: np.ndarray, code: int) -> tuple[int, int]:
    """Find the `[start, stop)` positions for `code` in sorted `codes` by binary search.

    Cast the needle to `codes`' dtype. A Python `int` needle makes `np.searchsorted`
    copy an int32 array to int64 on every call.
    """
    needle = codes.dtype.type(code)
    return (
        int(np.searchsorted(codes, needle, side="left")),
        int(np.searchsorted(codes, needle, side="right")),
    )


def code_runs(codes: np.ndarray, wanted: Collection[int]) -> np.ndarray:
    """The positions every code of `wanted` occupies in `codes`, a non-decreasing code
    array, in code order: `code_run` of each code, found by one binary search for all of them."""
    needles = np.fromiter(sorted(wanted), dtype=codes.dtype, count=len(wanted))
    starts = np.searchsorted(codes, needles, side="left")
    lengths = np.searchsorted(codes, needles, side="right") - starts
    # Position `k` of the result lies in run `i` and is `starts[i]` plus its offset into
    # the run, `k` less the lengths of the runs before it.
    before = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - before, lengths)


def code_lookup(column: pa.ChunkedArray) -> dict[str, int]:
    """Each value of a one-chunk dictionary column's dictionary -> its
    code. O(distinct values)."""
    dictionary = cast("pa.DictionaryArray", column.chunk(0)).dictionary
    return {name: code for code, name in enumerate(cast("list[str]", dictionary.to_pylist()))}


def key_values(column: pa.ChunkedArray) -> list[str]:
    """Converts each dictionary value the rows use once per chunk, then
    indexes by row code.

    Over a 21,954-value dictionary, 1.6M rows take 0.02 s per key column
    versus 0.9 s for `to_pylist`, which creates a Python string per row, and
    10 rows take 0.03 ms.
    """
    values: list[str] = []
    for chunk in column.chunks:
        if not pa.types.is_dictionary(chunk.type):
            values.extend(cast("list[str]", chunk.to_pylist()))
            continue
        encoded = cast("pa.DictionaryArray", chunk)
        indices = encoded.indices.to_numpy(zero_copy_only=False)
        present = np.zeros(len(encoded.dictionary), dtype=bool)
        present[indices] = True
        used = np.flatnonzero(present)
        lookup = np.empty(len(encoded.dictionary), dtype=object)
        lookup[used] = decode_codes(encoded.dictionary, used)
        values.extend(lookup[indices].tolist())
    return values


def key_is_in(column: pa.ChunkedArray, values: Iterable[str] | pa.Array) -> pa.ChunkedArray:
    """Returns a row mask for `values`, testing dictionary entries once per code.

    On 1.78M rows, this takes 3 ms without allocation. `pc.is_in` on the
    dictionary column takes 20 ms and 135 MB because it decodes every row.
    """
    value_set = values if isinstance(values, pa.Array) else pa.array(list(values), pa.string())
    chunks = []
    for chunk in column.chunks:
        if pa.types.is_dictionary(chunk.type):
            encoded = cast("pa.DictionaryArray", chunk)
            chunks.append(
                pc.take(pc.is_in(encoded.dictionary, value_set=value_set), encoded.indices)
            )
        else:
            chunks.append(pc.is_in(chunk, value_set=value_set))
    return pa.chunked_array(chunks, type=pa.bool_())


def int_values(column: pa.ChunkedArray) -> list[int]:
    """`column`'s non-null integer values as `int`, one per row."""
    return cast("list[int]", column.to_numpy().tolist())


SERIES_COLUMNS = (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)


def keys_in(keys: pa.Table, among: pa.Table) -> np.ndarray:
    """Whether each row of `keys` is a row of `among`, both tables of the observation group key columns,
    each plain or dictionary-encoded. Each column's values are coded against `among`'s
    distinct values and the codes packed into one integer per row."""
    found = np.zeros(keys.num_rows, dtype=bool)
    if not keys.num_rows or not among.num_rows:
        return found
    key_codes: list[np.ndarray] = []
    among_codes: list[np.ndarray] = []
    widths: list[int] = []
    valid = np.ones(keys.num_rows, dtype=bool)
    for column in SERIES_COLUMNS:
        values = _column_values(among[column])
        codes = _codes_in(keys[column], values)
        valid &= codes >= 0
        key_codes.append(np.maximum(codes, 0))
        among_codes.append(np.maximum(_codes_in(among[column], values), 0))
        widths.append(len(values))
    if fits(widths):
        packed = _pack(key_codes, widths)
        found = np.isin(packed, _pack(among_codes, widths))
    else:
        stacked = np.ascontiguousarray(np.stack(key_codes, axis=1))
        rows = np.ascontiguousarray(np.stack(among_codes, axis=1))
        row_type = np.dtype((np.void, stacked.dtype.itemsize * stacked.shape[1]))
        found = np.isin(stacked.view(row_type).ravel(), rows.view(row_type).ravel())
    return found & valid


def _column_values(column: pa.ChunkedArray) -> pa.Array:
    """The distinct values of a key column, plain or dictionary-encoded, as strings: each
    dictionary chunk's dictionary, a superset of the values it uses."""
    chunks = [
        cast("pa.DictionaryArray", chunk).dictionary
        if pa.types.is_dictionary(chunk.type)
        else chunk
        for chunk in column.chunks
    ]
    if not chunks:
        return pa.array([], type=pa.string())
    return cast(
        "pa.Array", pc.unique(pa.chunked_array([chunk.cast(pa.string()) for chunk in chunks]))
    )


def _codes_in(column: pa.ChunkedArray, values: pa.Array) -> np.ndarray:
    """Each row's position in `values`, -1 where `values` lacks it or the row is null. A
    dictionary chunk is coded once per dictionary entry."""
    coded: list[np.ndarray] = []
    for chunk in column.chunks:
        if pa.types.is_dictionary(chunk.type) and chunk.null_count == 0:
            encoded = cast("pa.DictionaryArray", chunk)
            lookup = _positions(encoded.dictionary.cast(pa.string()), values)
            coded.append(lookup[encoded.indices.to_numpy(zero_copy_only=False)])
        else:
            coded.append(_positions(chunk.cast(pa.string()), values))
    if not coded:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(coded)


def _positions(array: pa.Array, values: pa.Array) -> np.ndarray:
    """Each entry's position in `values` as int64, -1 for an entry absent or null."""
    return (
        pc.index_in(array, value_set=values)
        .fill_null(-1)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )


def series_key_table(rows: pa.Table, series: np.ndarray) -> pa.Table:
    """The `(variable, recipient, donor)` keys of `series`, codes into `rows`' one-chunk
    dictionary columns (`row_series`), as a table of dictionary columns over `rows`'
    dictionaries, decoding no key."""
    return pa.table(
        {
            column: pa.DictionaryArray.from_arrays(
                series[:, position].astype(np.int32),
                cast("pa.DictionaryArray", rows[column].chunk(0)).dictionary,
            )
            for position, column in enumerate(_SERIES_KEY_ORDER)
        }
    )


def fits(widths: Sequence[int]) -> bool:
    """Whether codes below `widths` pack into one non-negative int64 (`_pack`)."""
    product = 1
    for width in widths:
        product *= max(width, 1)
    return product < 2**62


def _pack(columns: Sequence[np.ndarray], widths: Sequence[int]) -> np.ndarray:
    """One int64 per row of `columns`, codes each below its width, ordered as the rows sort
    lexicographically (`fits`)."""
    keys = np.zeros(columns[0].shape[0], dtype=np.int64)
    for column, width in zip(columns, widths, strict=True):
        keys *= np.int64(max(width, 1))
        keys += column
    return keys


def dense_keys(
    columns: Sequence[np.ndarray], widths: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """One dense code per row of `columns`, codes each below its width, equal exactly where
    the rows are and ordered as the rows sort, and the distinct rows by code as a
    `(codes, len(columns))` matrix. One int64 sort where the codes pack (`fits`), else a
    row-matrix sort."""
    if not fits(widths):
        rows, inverse = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)
        return inverse.reshape(-1), rows
    distinct, inverse = np.unique(_pack(columns, widths), return_inverse=True)
    rows = np.empty((distinct.shape[0], len(columns)), dtype=np.int64)
    rest = distinct
    for position in range(len(columns) - 1, -1, -1):
        width = max(widths[position], 1)
        rows[:, position] = rest % width
        rest = rest // width
    return inverse.reshape(-1), rows


def distinct_sorted(values: np.ndarray) -> np.ndarray:
    """The distinct values of `values`, a sorted array."""
    return values[np.r_[True, values[1:] != values[:-1]]] if values.size else values


def runs_of(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of `values`, a sorted array, and how many times each occurs.
    `np.unique` hashes before it sorts, several times slower on a million int64s."""
    if not values.size:
        return values, values.astype(np.int64)
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    return values[starts], np.diff(np.r_[starts, values.size])


def found_codes(values: pa.ChunkedArray, column: pa.ChunkedArray) -> np.ndarray:
    """The code for each value in the one-chunk dictionary column `column`. A null or absent value
    maps to -1."""
    dictionary = cast("pa.DictionaryArray", column.chunk(0)).dictionary
    found = pc.index_in(values.combine_chunks(), value_set=dictionary)
    return (
        cast("pa.Int32Array", pc.fill_null(found, pa.scalar(-1, pa.int32())))
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )
