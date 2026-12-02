"""Unit refs the engine writes or checks by name.

A frame's `unit` cell holds a unit ref as the graph names it, and verbs compare
units as exact strings, so a ref written here must match the form apis
puts in a frame it mints.
"""

from __future__ import annotations

from typing import Final, Literal

# The unit of a value stated in per cent (0-100). apis writes this bare
# ref, without a `dcid:` prefix, in the `unit` column of a published share
# such as World Development Indicators' "% of GDP" series. `share_of` writes
# it on every row it computes, so a computed share compares with a published
# one.
PERCENT_UNIT: Final = "Percent"

# The unit of a relative change stated in per cent of its start value: `growth` with
# `change="relative"` writes it, so a growth rate and a share, both in per cent, are told
# apart by unit and no two-sided verb pairs them.
PERCENT_CHANGE_UNIT: Final = "PercentChange"

# The unit of a difference between two per-cent values: an absolute `growth` or a `compare`
# of a `Percent` or `PercentChange` series writes it, so a difference never pairs with a
# level.
PERCENTAGE_POINTS_UNIT: Final = "PercentagePoints"

_IN_PER_CENT: Final = frozenset({PERCENT_UNIT, PERCENT_CHANGE_UNIT})


def difference_unit[U](unit: U) -> U | str:
    """The unit of a difference between two values in `unit`: `PERCENTAGE_POINTS_UNIT` for
    a value in per cent (`PERCENT_UNIT`, `PERCENT_CHANGE_UNIT`), else `unit` itself."""
    return PERCENTAGE_POINTS_UNIT if isinstance(unit, str) and unit in _IN_PER_CENT else unit


def growth_unit[U](change: Literal["relative", "absolute"], unit: U) -> U | str:
    """The unit of a `growth` of a series in `unit`: `PERCENT_CHANGE_UNIT` for a relative
    change, whatever the input's unit, and `difference_unit(unit)` for an absolute one."""
    return PERCENT_CHANGE_UNIT if change == "relative" else difference_unit(unit)
