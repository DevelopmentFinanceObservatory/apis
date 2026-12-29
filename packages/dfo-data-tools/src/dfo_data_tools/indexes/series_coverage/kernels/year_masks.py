from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dfo_data_tools.indexes.series_coverage.kernels.bits import (
    bit_length64,
    lowest_set_bit_index64,
    popcount64,
)
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import dictionary_codes
from dfo_data_tools.indexes.series_coverage.schema import (
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
    MASK_WORD_BITS,
    N_OBS_COLUMN,
    VARIABLE_COLUMN,
    YearHorizon,
)


def year_counts_by_group(
    words: Sequence[np.ndarray], *, rows: np.ndarray, starts: np.ndarray, horizon: YearHorizon
) -> list[dict[int, int]]:
    """Each group's count of rows per represented year, in year order.

    `words` holds one array per mask word, with one mask pattern per position; `rows` is how
    many rows have that pattern, and `starts` the position where each group's run of patterns
    starts. No group is empty. Zero-count years are omitted.
    """
    counts: list[dict[int, int]] = [{} for _ in range(len(starts))]
    for word, masks in enumerate(words):
        used = int(np.bitwise_or.reduce(masks))
        for offset in range(MASK_WORD_BITS):
            if not used >> offset & 1:
                continue
            held = (masks >> np.uint64(offset) & np.uint64(1)).astype(np.int64)
            in_year = np.add.reduceat(held * rows, starts)
            groups = np.flatnonzero(in_year)
            year = horizon.epoch_year + MASK_WORD_BITS * word + offset
            for group, count in zip(groups.tolist(), in_year[groups].tolist(), strict=True):
                counts[group][year] = count
    return counts


def year_bits(masks: np.ndarray) -> list[int]:
    """Each row of `masks` as one integer, mask word `w` at bit `MASK_WORD_BITS * w`, in order."""
    bits = [0] * masks.shape[0]
    for word in range(masks.shape[1]):
        shift = MASK_WORD_BITS * word
        for i, value in enumerate(masks[:, word].tolist()):
            bits[i] |= value << shift
    return bits


def mask_matrix(table: pa.Table, horizon: YearHorizon) -> np.ndarray:
    """`table`'s year-mask words as an `(rows, mask_words)` uint64 array."""
    if table.num_rows == 0:
        return np.zeros((0, horizon.mask_words), dtype=np.uint64)
    return np.column_stack(
        [
            table[name].to_numpy(zero_copy_only=False).astype(np.uint64)
            for name in horizon.mask_columns
        ]
    )


@dataclass(frozen=True, slots=True)
class PairYears:
    """The years each `(variable, facet_id)` pair of an index has, in the index's row order:
    `masks` its `(pairs, mask_words)` uint64 year masks, `variable_codes` (non-decreasing) and
    `facet_codes` its codes in the index's key dictionaries (`CoverageIndex.years_held`)."""

    masks: np.ndarray
    variable_codes: np.ndarray
    facet_codes: np.ndarray


def pair_year_masks(table: pa.Table, horizon: YearHorizon) -> PairYears:
    """The years each `(variable, facet_id)` pair of one-chunk `table` has (`PairYears`),
    OR-ed over the pair's rows. `table`'s rows sort by `(variable, facet_id)` codes
    (`_group_rows`), so each pair's rows form one run, and one `bitwise_or.reduceat` per mask
    word reads every row once."""
    if table.num_rows == 0:
        empty = np.zeros(0, dtype=np.int64)
        return PairYears(np.zeros((0, horizon.mask_words), dtype=np.uint64), empty, empty)
    variables = dictionary_codes(table[VARIABLE_COLUMN])
    facets = dictionary_codes(table[FACET_COLUMN])
    starts = np.flatnonzero(
        np.r_[True, (variables[1:] != variables[:-1]) | (facets[1:] != facets[:-1])]
    )
    masks = np.column_stack(
        [
            np.bitwise_or.reduceat(
                table[name].to_numpy(zero_copy_only=False).astype(np.uint64, copy=False), starts
            )
            for name in horizon.mask_columns
        ]
    )
    return PairYears(masks, variables[starts], facets[starts])


def years_of(words: Sequence[int], horizon: YearHorizon) -> frozenset[int]:
    """The years whose bits `words`, one year mask on `horizon`, sets."""
    years: list[int] = []
    for word, value in enumerate(words):
        start = horizon.epoch_year + MASK_WORD_BITS * word
        while value:
            low = value & -value
            years.append(start + low.bit_length() - 1)
            value ^= low
    return frozenset(years)


def series_holding(masks: np.ndarray, year: int, horizon: YearHorizon) -> int:
    """How many rows of `(rows, mask_words)` year masks have `year`. Zero for a year outside
    `horizon`. Reads one word column, so no row copy is made."""
    if not horizon.epoch_year <= year <= horizon.max_year:
        return 0
    word, bit = divmod(year - horizon.epoch_year, MASK_WORD_BITS)
    return int(np.count_nonzero(masks[:, word] & (np.uint64(1) << np.uint64(bit))))


def holds_any(masks: np.ndarray) -> np.ndarray:
    """Whether each row of `(rows, mask_words)` year masks has a year, one word column at
    a time, which reads faster than a reduction across each row."""
    held = masks[:, 0] != 0
    for word in range(1, masks.shape[1]):
        held |= masks[:, word] != 0
    return held


def window_words(
    horizon: YearHorizon, *, first_year: int | None, last_year: int | None
) -> np.ndarray:
    """`horizon.window_masks` as a uint64 array, one element per word."""
    return np.array(
        horizon.window_masks(first_year=first_year, last_year=last_year), dtype=np.uint64
    )


def apply_window(
    table: pa.Table, *, horizon: YearHorizon, first_year: int | None, last_year: int | None
) -> pa.Table:
    """Recomputes masks and year counts within the window, dropping rows with
    no matching observations. Two open bounds return `table` unchanged.

    Bounds clamp to the horizon. A window with no overlap returns zero rows.
    """
    if first_year is None and last_year is None:
        return table
    if table.num_rows == 0:
        return table
    wmasks = window_words(horizon, first_year=first_year, last_year=last_year)
    if not wmasks.any():
        return table.filter(pa.array([False] * table.num_rows))
    windowed = mask_matrix(table, horizon) & wmasks
    nonzero = windowed != 0
    survives = nonzero.any(axis=1)
    windowed = windowed[survives]
    table = table.filter(pa.array(survives))
    if windowed.shape[0] == 0:
        return table
    return with_masks(table, windowed, horizon)


def with_masks(table: pa.Table, masks: np.ndarray, horizon: YearHorizon) -> pa.Table:
    """`table` with each row's year mask from `masks`, plus its observation count and first and last years read from those masks. Each row must have at least one set bit."""
    n_obs = popcount64(masks).sum(axis=1)
    first_years, last_years = year_bounds(masks, horizon)
    replacements = {
        N_OBS_COLUMN: pa.array(n_obs, type=pa.uint32()),
        FIRST_YEAR_COLUMN: pa.array(first_years, type=pa.uint16()),
        LAST_YEAR_COLUMN: pa.array(last_years, type=pa.uint16()),
        **{
            name: pa.array(masks[:, word], type=pa.uint64())
            for word, name in enumerate(horizon.mask_columns)
        },
    }
    for name, column in replacements.items():
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table


def year_bounds(masks: np.ndarray, horizon: YearHorizon) -> tuple[np.ndarray, np.ndarray]:
    """Each row's first and last year with data, from its year-mask bits. Each row must have at least one set bit."""
    nonzero = masks != 0
    rows = np.arange(masks.shape[0])
    first_word = nonzero.argmax(axis=1)
    last_word = masks.shape[1] - 1 - nonzero[:, ::-1].argmax(axis=1)
    first_offsets = lowest_set_bit_index64(masks[rows, first_word]).astype(np.int64)
    last_offsets = bit_length64(masks[rows, last_word]).astype(np.int64) - 1
    return (
        horizon.epoch_year + MASK_WORD_BITS * first_word + first_offsets,
        horizon.epoch_year + MASK_WORD_BITS * last_word + last_offsets,
    )


def latest_year_only(masks: np.ndarray) -> np.ndarray:
    """Each row's mask with only its latest year's bit set. Each input row must have a set bit."""
    rows = np.arange(masks.shape[0])
    last_word = masks.shape[1] - 1 - (masks != 0)[:, ::-1].argmax(axis=1)
    top = bit_length64(masks[rows, last_word]).astype(np.uint64) - np.uint64(1)
    latest = np.zeros_like(masks)
    latest[rows, last_word] = np.uint64(1) << top
    return latest


def year_only_words(masks: np.ndarray, year: int, horizon: YearHorizon) -> np.ndarray:
    """Each row of `(rows, mask_words)` year masks keeping only `year`'s bit: zero for a row
    with no observation in `year`, and for a year outside `horizon`."""
    only = np.zeros_like(masks)
    if horizon.epoch_year <= year <= horizon.max_year:
        word, bit = divmod(year - horizon.epoch_year, MASK_WORD_BITS)
        only[:, word] = masks[:, word] & (np.uint64(1) << np.uint64(bit))
    return only


def at_variable_latest(masks: np.ndarray, variable_codes: np.ndarray) -> np.ndarray:
    """Whether each observation group's latest-year-only mask (`latest_year_only`) has its
    variable's latest year across `masks`. `variable_codes` gives each observation group's variable,
    the observation group grouped by it."""
    words = masks.shape[1]
    last_word = words - 1 - (masks != 0)[:, ::-1].argmax(axis=1)
    rows = np.arange(masks.shape[0])
    bit = last_word.astype(np.int64) * MASK_WORD_BITS + bit_length64(masks[rows, last_word]).astype(
        np.int64
    )
    starts = np.flatnonzero(np.r_[True, variable_codes[1:] != variable_codes[:-1]])
    latest = np.maximum.reduceat(bit, starts)
    return bit == np.repeat(latest, np.diff(np.r_[starts, masks.shape[0]]))
