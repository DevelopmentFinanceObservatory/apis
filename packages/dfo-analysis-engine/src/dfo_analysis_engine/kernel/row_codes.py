"""Rows as whole numbers: a code for the cells of some text columns, equal where the cells are.

A code takes eight bytes however long the text is, so comparing the rows of two tables, or
grouping those of one, copies no text.
"""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa
from dfo_frame_grammar import array_kernel

_MOST_CODES = 1 << 62


def plain(kind: pa.DataType) -> pa.DataType:
    """`kind`, or the type of its values where it is a dictionary."""
    return kind.value_type if pa.types.is_dictionary(kind) else kind


def row_numbers(count: int) -> pa.Array:
    """`0` to `count - 1`, as `int32`."""
    ones = pa.repeat(pa.scalar(1, pa.int32()), count)
    return array_kernel(
        "subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, pa.int32())
    ).cast(pa.int32())


def text_codes(columns: Sequence[pa.ChunkedArray]) -> tuple[list[pa.Array], pa.Array]:
    """The cells of each of `columns`, text columns that are compared, as `int32` codes, and the
    texts: a cell of code `n` has the text at `n - 1`, and a null cell the code 0."""
    encoded = [_encoded(column) for column in columns]
    texts = pa.concat_arrays([each.dictionary.cast(pa.string()) for each in encoded])
    texts = texts.unique().drop_null()
    one = pa.scalar(1, pa.int32())
    codes = []
    for each in encoded:
        at = array_kernel(
            "add", array_kernel("index_in", each.dictionary.cast(pa.string()), value_set=texts), one
        )
        codes.append(array_kernel("fill_null", at.take(each.indices), 0))
    return codes, texts


def row_codes(
    columns: Sequence[Sequence[pa.ChunkedArray]], *, counts: Sequence[int]
) -> list[pa.Array]:
    """A code for each row of some tables, of `counts` rows, equal where the rows agree on every
    one of `columns`, each a column of every table. A null agrees with a null."""
    parts = []
    for column in columns:
        codes, texts = text_codes(column)
        parts.append((codes, len(texts) + 1))
    return combined(parts, counts=counts)


def combined(
    parts: Sequence[tuple[Sequence[pa.Array], int]], *, counts: Sequence[int]
) -> list[pa.Array]:
    """One `int64` code for each row of some tables, of `counts` rows, from several: each of
    `parts` has a code column of every table, and a number above every code in them."""
    held: list[pa.Array] = [pa.repeat(pa.scalar(0, pa.int64()), count) for count in counts]
    size = 1
    for codes, above in parts:
        if size * above >= _MOST_CODES:
            together, size = dense(pa.concat_arrays(held))
            starts = [sum(counts[:index]) for index in range(len(counts))]
            held = [
                together.slice(start, count).cast(pa.int64())
                for start, count in zip(starts, counts, strict=True)
            ]
        held = [
            array_kernel(
                "add",
                array_kernel("multiply", one, pa.scalar(above, pa.int64())),
                code.cast(pa.int64()),
            )
            for one, code in zip(held, codes, strict=True)
        ]
        size *= above
    return held


def dense(codes: pa.Array) -> tuple[pa.Array, int]:
    """`codes` renumbered from 0 as `int32`, by first occurrence, and how many there are."""
    encoded = codes.dictionary_encode()
    return encoded.indices, len(encoded.dictionary)


def _encoded(column: pa.ChunkedArray) -> pa.DictionaryArray:
    if not pa.types.is_dictionary(column.type):
        column = column.dictionary_encode()
    held = column.unify_dictionaries().combine_chunks()
    assert isinstance(held, pa.DictionaryArray)
    return held
