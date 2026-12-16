"""The one sum rule: how every fold of cells, in the verbs and in `dfo_data_tools.materialise`, totals them.

`dfo_data_tools.materialise.output.reshape` imports `summed_total` from here, so a groupby collapse and a verb's sum
give the same double for the same addends. `ExactTotal` has a total whose addends arrive in
parts, as a mint's reported share folds them (`dfo_data_tools.materialise.frames.reported_share`), and rounds it to
the double `summed_total` gives for the same addends.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = ["SMALLEST_EXPONENT", "ExactTotal", "summed_total"]

SMALLEST_EXPONENT = -1074
"""The exponent of the smallest positive double, `2**-1074`: every finite double is an integer
times `2**SMALLEST_EXPONENT`."""


def summed_total(values: Sequence[float]) -> float:
    """The total of a summed cell's `values`, its addends: their correctly rounded sum
    (`math.fsum`), which no order of the addends changes, for three or more, and Python's
    `sum` from `0` for one or two, which is their correctly rounded sum already. `fsum` refuses
    a partial sum past the float range, which depends on the addends' order, so there the
    total is their exact sum, rounded once. A total past the float range is `inf` or `-inf`
    by its sign, one with `inf` or `-inf` is that value, and one containing NaN or `inf`
    beside `-inf` is NaN, so a caller refuses each by `math.isfinite`."""
    if len(values) < 3:
        return sum(values)
    try:
        return math.fsum(values)
    except ValueError:
        return math.nan
    except OverflowError:
        if any(math.isnan(value) for value in values):
            return math.nan
        infinite = {value for value in values if math.isinf(value)}
        if infinite:
            return infinite.pop() if len(infinite) == 1 else math.nan
        exact = sum(map(Fraction, values), Fraction())
        try:
            return float(exact)
        except OverflowError:
            return math.inf if exact > 0 else -math.inf


@dataclass
class ExactTotal:
    """The exact sum of the addends added so far, which may arrive one at a time (`add`), as
    an integer times a power of two (`add_scaled`), or as another total (`merge`). Its size is
    bounded whatever the count: an integer of a few thousand bits and two flags. `total` rounds
    it as `summed_total` totals the same addends."""

    scaled: int = 0
    """The sum of the finite addends, in units of `2**SMALLEST_EXPONENT`."""
    nan: bool = False
    """Whether an addend is NaN."""
    infinities: set[float] = field(default_factory=set)
    """The infinite addends' values, `inf` and `-inf` at most."""

    def add(self, value: float) -> None:
        """Adds `value`."""
        if math.isnan(value):
            self.nan = True
        elif math.isinf(value):
            self.infinities.add(value)
        else:
            numerator, denominator = value.as_integer_ratio()
            self.add_scaled(numerator, 1 - denominator.bit_length())

    def add_scaled(self, mantissa: int, exponent: int) -> None:
        """Adds `mantissa * 2**exponent`, a finite sum of doubles, `exponent` no smaller than
        `SMALLEST_EXPONENT`."""
        self.scaled += mantissa << (exponent - SMALLEST_EXPONENT)

    def merge(self, other: ExactTotal) -> None:
        """Adds every addend of `other`."""
        self.scaled += other.scaled
        self.nan = self.nan or other.nan
        self.infinities |= other.infinities

    def total(self) -> float:
        """The addends' total as `summed_total` gives it: the exact sum rounded once, `inf` or
        `-inf` past the float range by its sign, an infinite addend's value, and NaN for a NaN
        addend or `inf` beside `-inf`."""
        if self.nan or len(self.infinities) > 1:
            return math.nan
        if self.infinities:
            return next(iter(self.infinities))
        try:
            return self.scaled / (1 << -SMALLEST_EXPONENT)
        except OverflowError:
            return math.inf if self.scaled > 0 else -math.inf
