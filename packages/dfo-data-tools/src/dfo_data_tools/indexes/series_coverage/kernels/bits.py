"""Vectorised uint64 popcount and set-bit positions, in integer arithmetic since float64 misplaces
bits beyond 2^53.
"""

from __future__ import annotations

import numpy as np

_ONE = np.uint64(1)


def popcount64(values: np.ndarray) -> np.ndarray:
    """As uint64, so a caller can add the counts of several words."""
    return np.bitwise_count(values.astype(np.uint64, copy=False)).astype(np.uint64)


def bit_length64(values: np.ndarray) -> np.ndarray:
    """Like `int.bit_length()`. Smearing right fills every bit below the highest, so a popcount
    answers.
    """
    x = values.astype(np.uint64, copy=True)
    for shift in (1, 2, 4, 8, 16, 32):
        x = x | (x >> np.uint64(shift))
    return popcount64(x)


def lowest_set_bit_index64(values: np.ndarray) -> np.ndarray:
    """Undefined for a zero element (returns 64)."""
    x = values.astype(np.uint64, copy=True)
    lsb = x & ((~x) + _ONE)
    return popcount64(lsb - _ONE)


__all__ = ["bit_length64", "lowest_set_bit_index64", "popcount64"]
