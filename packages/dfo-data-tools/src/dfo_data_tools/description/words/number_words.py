"""How a description writes a number: `number_words` rounds it to a few digits with a magnitude word
("127 million"), `in_full` has thousands separators, and `exact_number` rounds nothing away."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

SIGNIFICANT_DIGITS: Final = 3
"""The significant digits a value in words keeps."""

_SCALES: Final = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))
"""Each magnitude word and the size from which a value takes it, largest first. A value
below a million is written in full."""


def number_words(value: float) -> str | None:
    """`value` in words. From a million, rounded to `SIGNIFICANT_DIGITS` and scaled by the
    largest magnitude word it reaches after rounding: 126,500,000 reads "127 million",
    999,999.7 "1 million". Below, in full with thousands separators (`in_full`): 999,960
    reads "999,960". `None` from a thousand trillion after rounding, whose figure in trillions
    would pass `SIGNIFICANT_DIGITS` digits.

    Only the scaled figure is quantised to its places, and the value itself only below a
    million, so no finite value passes the precision of the decimal context."""
    million = _SCALES[-1][0]
    if abs(value) < million and abs(_quantized(value, 0)) < million:
        return in_full(value)
    rounded = _rounded(value)
    size, word = next((size, word) for size, word in _SCALES if abs(rounded) >= size)
    scaled = rounded / size
    if abs(scaled) >= 10**SIGNIFICANT_DIGITS:
        return None
    return f"{_digits(scaled)} {word}"


def in_full(value: float) -> str:
    """`value` with thousands separators: a whole number as it is ("1,523"), one with decimals
    rounded to `SIGNIFICANT_DIGITS` and never past the units ("4.24", "0.000123", "1,235" for
    1,234.5)."""
    if value == int(value):
        return f"{int(value):,}"
    return _digits(value)


def _places(value: float) -> int:
    """The decimal places that keep `SIGNIFICANT_DIGITS` of `value`, negative past the units."""
    return SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(value)))


def _quantized(value: float, places: int) -> Decimal:
    """`value`, read from its shortest repr, rounded half up to `places` decimal places."""
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _rounded(value: float) -> float:
    if value == 0:
        return 0.0
    return float(_quantized(value, _places(value)))


def _digits(value: float) -> str:
    """A value rounded half up to `SIGNIFICANT_DIGITS`, and never past the units, with no
    trailing zeros and no exponent: 127, 4.2, 0.00123, 1,235."""
    if value == 0:
        return "0"
    places = max(0, _places(value))
    text = f"{_quantized(value, places):,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def exact_number(value: float) -> str:
    """`value` as `number_words` writes it where that rounds nothing away ("1 trillion"), else in
    full with thousands separators ("12,345,678"), so a threshold is stated as it was applied."""
    exact = abs(value) < 10**15 and _rounded(value) == value
    return (number_words(value) if exact else None) or f"{value:,}"
