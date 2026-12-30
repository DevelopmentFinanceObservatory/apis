from __future__ import annotations

import numpy as np

from dfo_data_tools.indexes.series_coverage.kernels.year_masks import (
    year_bits,
    year_counts_by_group,
)
from dfo_data_tools.indexes.series_coverage.schema import YearHorizon

HORIZON = YearHorizon(epoch_year=1960, mask_words=2)


def test_year_counts_weigh_each_pattern_by_its_rows_within_its_group():
    words = [np.array([0b11, 0b10, 0b100], dtype=np.uint64), np.array([1, 0, 0], dtype=np.uint64)]

    counts = year_counts_by_group(
        words, rows=np.array([3, 4, 5]), starts=np.array([0, 2]), horizon=HORIZON
    )

    assert counts == [{1960: 3, 1961: 7, 2024: 3}, {1962: 5}]


def test_year_bits_keep_the_highest_year_of_every_word():
    masks = np.array([[1 << 63, 1], [0, 0]], dtype=np.uint64)

    assert year_bits(masks) == [(1 << 63) | (1 << 64), 0]
