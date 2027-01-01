"""How a description writes a number."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

SIGNIFICANT_DIGITS: Final = 3
_SCALES: Final = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))


def number_words(value: float) -> str | None:
    """`value` rounded and scaled from a million, else in full, `None` from a thousand trillion.

    Only the scaled figure is quantised, so no finite value exceeds the decimal context.
    """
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
    if value == int(value):
        return f"{int(value):,}"
    return _digits(value)


def _places(value: float) -> int:
    return SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(value)))


def _quantized(value: float, places: int) -> Decimal:
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _rounded(value: float) -> float:
    if value == 0:
        return 0.0
    return float(_quantized(value, _places(value)))


def _digits(value: float) -> str:
    if value == 0:
        return "0"
    places = max(0, _places(value))
    text = f"{_quantized(value, places):,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def exact_number(value: float) -> str:
    """Rounds nothing away, so a threshold is stated as it was applied."""
    exact = abs(value) < 10**15 and _rounded(value) == value
    return (number_words(value) if exact else None) or f"{value:,}"
