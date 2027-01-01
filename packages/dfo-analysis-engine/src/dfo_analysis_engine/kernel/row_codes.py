"""Rows as integer codes, so that comparing or grouping text columns copies no text."""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa
from dfo_frame_grammar import array_kernel

_MOST_CODES = 1 << 62


def plain(kind: pa.DataType) -> pa.DataType:
    return kind.value_type if pa.types.is_dictionary(kind) else kind


def row_numbers(count: int) -> pa.Array:
    ones = pa.repeat(pa.scalar(1, pa.int32()), count)
    return array_kernel(
        "subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, pa.int32())
    ).cast(pa.int32())


def text_codes(columns: Sequence[pa.ChunkedArray]) -> tuple[list[pa.Array], pa.Array]:
    """A code `n` is the text at `n - 1`, and 0 is a null."""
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
    """A null agrees with a null."""
    parts = []
    for column in columns:
        codes, texts = text_codes(column)
        parts.append((codes, len(texts) + 1))
    return combined(parts, counts=counts)


def combined(
    parts: Sequence[tuple[Sequence[pa.Array], int]], *, counts: Sequence[int]
) -> list[pa.Array]:
    """Each part's number must be above every code in it."""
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
    encoded = codes.dictionary_encode()
    return encoded.indices, len(encoded.dictionary)


def _encoded(column: pa.ChunkedArray) -> pa.DictionaryArray:
    if not pa.types.is_dictionary(column.type):
        column = column.dictionary_encode()
    held = column.unify_dictionaries().combine_chunks()
    assert isinstance(held, pa.DictionaryArray)
    return held
