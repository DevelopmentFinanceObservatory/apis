"""Mints a materialisation's `content_version` from its canonical frame.

The token hashes the frame alone, so identical content is one version however it was produced.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import pyarrow as pa
import rfc8785
from dfo_frame_grammar import (
    FRAME_VERSION,
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    Frame,
    FrameError,
    array_kernel,
    collation_sort_keys,
    mint_content_version,
    recompute_content_version,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)

from dfo_data_tools.materialise.frames.columnar import strictly_increasing
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES, recipe_body_digest


def recipe_dependency_fingerprint(recipe_id: str) -> tuple[str, str] | None:
    """`None` without a current body. Materialisation and currency rechecks must use this same rule."""
    recipe = RECIPE_BODIES.get(recipe_id)
    if recipe is None:
        return None
    return recipe_id, recipe_body_digest(recipe)


def mint_version(frame: Frame) -> str:
    return mint_version_from_chunks((frame,))


def mint_version_from_chunks(chunks: Iterable[Frame]) -> str:
    """Chunks hash like their concatenated rows, holding one at a time."""
    return mint_version_from_digest(stream_frame_sha256(chunks))


# Outside a frame's grain, so left out of the row order key.
_NON_GRAIN_COLUMNS = frozenset((VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN))

HASH_SLICE_ROWS = 65_536


def stream_frame_sha256(chunks: Iterable[Frame]) -> str:
    """The grammar's `stream_frame_sha256`, computed per column because the per-row version is slow.

    The bytes hashed are the grammar's canonical document bytes, so every digest and
    `content_version` is the grammar's, and it refuses with the same codes.
    """
    hasher = hashlib.sha256()
    columns: tuple[str, ...] | None = None
    last_key: pa.Table | None = None
    for frame in chunks:
        if columns is None:
            columns = frame.columns
            prefix = rfc8785.dumps(
                {"frame_version": FRAME_VERSION, "columns": list(columns), "rows": []}
            )
            hasher.update(prefix[:-2])
        elif frame.columns != columns:
            raise FrameError(
                "column_mismatch",
                f"chunk columns {list(frame.columns)!r} differ from the stream's columns "
                f"{list(columns)!r}",
            )
        grain = [column for column in columns if column not in _NON_GRAIN_COLUMNS]
        table = frame.table
        for start in range(0, table.num_rows, HASH_SLICE_ROWS):
            rows = table.slice(start, HASH_SLICE_ROWS)
            first_of_stream = last_key is None
            last_key = _check_increasing(collation_sort_keys(rows, grain), last_key)
            _hash_rows(hasher, rows, columns, first_of_stream=first_of_stream)
    if columns is None:
        raise FrameError(
            "schema_violation",
            "stream_frame_sha256 requires at least one chunk to determine the frame's columns",
        )
    hasher.update(b"]}")
    return hasher.hexdigest()


def _check_increasing(keys: pa.Table, last_key: pa.Table | None) -> pa.Table:
    """Returns the last row, the next call's `last_key`."""
    if last_key is not None:
        keys = pa.concat_tables([last_key, keys])
    count = keys.num_rows
    if not strictly_increasing([column.combine_chunks() for column in keys.columns]):
        raise FrameError(
            "row_key_not_increasing",
            "a row's row_sort_key is not strictly greater than the previous row's, "
            "within or across chunks",
        )
    return keys.slice(count - 1)


def _hash_rows(
    hasher: hashlib._Hash, rows: pa.Table, columns: Sequence[str], *, first_of_stream: bool
) -> None:
    if not rows.num_rows:
        return
    cells = [cell_bytes(rows.column(column), unit=column == UNIT_COLUMN) for column in columns]
    joined = array_kernel("binary_join_element_wise", *cells, b",")
    framed = array_kernel("binary_join_element_wise", b",[", joined, b"]", b"")
    _, offsets_buffer, data = framed.buffers()
    assert offsets_buffer is not None and data is not None
    offsets = memoryview(offsets_buffer).cast("i")
    start = offsets[framed.offset] + (1 if first_of_stream else 0)
    end = offsets[framed.offset + len(framed)]
    hasher.update(memoryview(data)[start:end])


def cell_bytes(values: pa.ChunkedArray, *, unit: bool) -> pa.Array:
    """Each row's JCS cell bytes, as `rfc8785.dumps` gives for the value `to_pylist` reads."""
    if unit:
        codes = unit_codes(values)
        distinct = [unit_cell_to_json(cell) for cell in unit_cells(values, codes)]
        return pa.array(
            [rfc8785.dumps(cell) for cell in distinct],  # ty: ignore[invalid-argument-type]  # rfc8785 checks values
            pa.binary(),
        ).take(codes.codes)
    column = values.combine_chunks()
    if pa.types.is_float64(column.type):
        return _float64_cells(column)
    if _dictionary_encodable(column.type):
        encoded = column.dictionary_encode(null_encoding="encode")
        distinct = encoded.dictionary.to_pylist()
        return pa.array([rfc8785.dumps(cell) for cell in distinct], pa.binary()).take(
            encoded.indices
        )
    codes = unit_codes(column)
    distinct = column.take(codes.first_rows).to_pylist()
    return pa.array([rfc8785.dumps(cell) for cell in distinct], pa.binary()).take(codes.codes)


def _dictionary_encodable(type_: pa.DataType) -> bool:
    return (
        pa.types.is_string(type_)
        or pa.types.is_large_string(type_)
        or pa.types.is_integer(type_)
        or pa.types.is_boolean(type_)
    )


def _float64_cells(column: pa.Array) -> pa.Array:
    """Arrow's shortest digits match JCS except for exponent form from 1e10, `-0`, NaN and
    infinities, which are rewritten here.
    """
    text = array_kernel("cast", column, pa.string())
    rewrite = array_kernel(
        "or",
        array_kernel("match_substring", text, "e+"),
        array_kernel(
            "or",
            array_kernel("equal", column, 0.0),
            array_kernel("invert", array_kernel("is_finite", column)),
        ),
    )
    rewrite = array_kernel("fill_null", rewrite, False)
    rows = array_kernel("indices_nonzero", rewrite)
    if len(rows):
        memo: dict[float, str] = {}
        replacements = []
        for value in column.take(rows).to_pylist():
            assert value is not None  # `rewrite` is false on null rows
            if (cell := memo.get(value)) is None:
                cell = memo[value] = _float_text(value)
            replacements.append(cell)
        text = array_kernel(
            "replace_with_mask", text, rewrite, pa.array(replacements, type=pa.string())
        )
    return array_kernel("fill_null", text, "null").cast(pa.binary())


def _float_text(value: float) -> str:
    """For 1e-4 <= abs(value) < 1e16, `repr` matches JCS apart from a trailing `.0`."""
    if 1e-4 <= abs(value) < 1e16:
        return repr(value).removesuffix(".0")
    return rfc8785.dumps(value).decode()


def mint_version_from_digest(digest: str) -> str:
    return mint_content_version(frame_sha256=digest)


def recompute_version(canonical_bytes: bytes) -> str:
    return recompute_content_version(canonical_bytes)
