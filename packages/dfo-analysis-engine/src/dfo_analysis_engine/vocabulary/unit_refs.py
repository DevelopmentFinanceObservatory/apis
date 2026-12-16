"""Unit refs the engine writes or checks by name.

A frame's `unit` cell has a unit ref as the graph names it, and verbs compare
units as exact strings, so a ref written here must match the form apis
puts in a frame it mints.
"""

from __future__ import annotations

from typing import Final, Literal

# The unit of a value stated in per cent (0-100). apis writes this bare
# ref, without a `dcid:` prefix, in the `unit` column of a published share
# such as World Development Indicators' "% of GDP" indicator. `share_of` writes
# it on every row it computes, so a computed share compares with a published
# one.
PERCENT_UNIT: Final = "Percent"

# The unit of a relative change: a fraction of the window's start value, so a stored 0.05 is
# a rise of 5 per cent. `growth` with `change="relative"` writes it on every row, so a growth
# rate and a share are told apart by unit and no two-sided verb pairs them.
RELATIVE_CHANGE_UNIT: Final = "RelativeChange"


def growth_unit[U](change: Literal["relative", "absolute"], unit: U) -> U | str:
    """The unit of a `growth` of an observation group in `unit`: `RELATIVE_CHANGE_UNIT` for a relative
    change, whatever the input's unit, and `unit` itself for an absolute one."""
    return RELATIVE_CHANGE_UNIT if change == "relative" else unit


def is_relative_change(unit: object) -> bool:
    """Whether `unit` is `RELATIVE_CHANGE_UNIT`, bare or written with a `dcid:` prefix."""
    return isinstance(unit, str) and unit.removeprefix("dcid:") == RELATIVE_CHANGE_UNIT
