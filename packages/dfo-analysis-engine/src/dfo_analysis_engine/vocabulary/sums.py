"""The one sum rule, shared by the verbs and `dfo_data_tools.materialise` so that equal addends give
equal doubles.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = ["SMALLEST_EXPONENT", "ExactTotal", "summed_total"]

SMALLEST_EXPONENT = -1074
"""Every finite double is an integer times `2**SMALLEST_EXPONENT`."""


def summed_total(values: Sequence[float]) -> float:
    """The correctly rounded sum of `values`, whatever their order.

    `fsum` refuses a partial sum past the float range, which depends on order, so there the exact
    sum is rounded. A non-finite result is returned, so a caller checks `math.isfinite`.
    """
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
    """The exact sum of addends that arrive in parts. `total` rounds it as `summed_total` would."""

    scaled: int = 0
    """In units of `2**SMALLEST_EXPONENT`."""
    nan: bool = False
    infinities: set[float] = field(default_factory=set)

    def add(self, value: float) -> None:
        if math.isnan(value):
            self.nan = True
        elif math.isinf(value):
            self.infinities.add(value)
        else:
            numerator, denominator = value.as_integer_ratio()
            self.add_scaled(numerator, 1 - denominator.bit_length())

    def add_scaled(self, mantissa: int, exponent: int) -> None:
        """`exponent` must be at least `SMALLEST_EXPONENT`."""
        self.scaled += mantissa << (exponent - SMALLEST_EXPONENT)

    def merge(self, other: ExactTotal) -> None:
        self.scaled += other.scaled
        self.nan = self.nan or other.nan
        self.infinities |= other.infinities

    def total(self) -> float:
        if self.nan or len(self.infinities) > 1:
            return math.nan
        if self.infinities:
            return next(iter(self.infinities))
        try:
            return self.scaled / (1 << -SMALLEST_EXPONENT)
        except OverflowError:
            return math.inf if self.scaled > 0 else -math.inf
