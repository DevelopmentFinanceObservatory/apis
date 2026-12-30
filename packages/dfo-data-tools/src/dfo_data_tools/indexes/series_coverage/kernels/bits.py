"""Vectorised uint64 popcount and set-bit positions.

Integer arithmetic avoids float64 rounding, which can misplace bit 63 beyond
float64's 53-bit exact-integer range. Results match Python's integer methods
across all 64 bits.
"""

from __future__ import annotations

import numpy as np

_ONE = np.uint64(1)


def popcount64(values: np.ndarray) -> np.ndarray:
    """Bits set in each uint64 element, as uint64, so that a caller can add the
    counts of several words. Matches `int.bit_count()` element-wise.
    """
    return np.bitwise_count(values.astype(np.uint64, copy=False)).astype(np.uint64)


def bit_length64(values: np.ndarray) -> np.ndarray:
    """Position of the highest set bit, plus one. Returns 0 for a zero element.
    Matches `int.bit_length()` element-wise. Vectorized "smear right"
    (OR each element with itself shifted right by 1, 2, 4, ... 32) fills
    every bit below the highest set one, turning the bit-length question
    into a popcount.
    """
    x = values.astype(np.uint64, copy=True)
    for shift in (1, 2, 4, 8, 16, 32):
        x = x | (x >> np.uint64(shift))
    return popcount64(x)


def lowest_set_bit_index64(values: np.ndarray) -> np.ndarray:
    """Position of the lowest set bit (0-indexed). Undefined for a zero
    element (returns 64, `popcount64` of an all-ones 64-bit value).
    Every caller in this package only calls this on values already
    filtered to nonzero.
    """
    x = values.astype(np.uint64, copy=True)
    lsb = x & ((~x) + _ONE)
    return popcount64(lsb - _ONE)


__all__ = ["bit_length64", "lowest_set_bit_index64", "popcount64"]
