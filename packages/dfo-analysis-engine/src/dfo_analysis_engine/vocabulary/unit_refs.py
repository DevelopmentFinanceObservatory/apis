"""Unit refs the engine writes or checks by name. Units compare as exact strings, so each must match
the form apis mints.
"""

from __future__ import annotations

from typing import Final, Literal

# Bare, as apis writes it for a published share, so a computed share compares with a published one.
PERCENT_UNIT: Final = "Percent"

# A fraction of the start value (0.05 is 5 per cent), a unit apart so that a growth rate never pairs
# with a share.
RELATIVE_CHANGE_UNIT: Final = "RelativeChange"


def growth_unit[U](change: Literal["relative", "absolute"], unit: U) -> U | str:
    return RELATIVE_CHANGE_UNIT if change == "relative" else unit


def is_relative_change(unit: object) -> bool:
    return isinstance(unit, str) and unit.removeprefix("dcid:") == RELATIVE_CHANGE_UNIT
