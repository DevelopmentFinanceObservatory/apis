"""Unit refs the engine writes or checks by name.

A frame's `unit` cell holds a unit ref as the graph names it, and verbs compare
units as exact strings, so a ref written here must match the form apis
puts in a frame it mints.
"""

from __future__ import annotations

from typing import Final, Literal

from dfo_spec_kit.units import Percent, PercentagePoints, PercentChange, parse_unit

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


def _parsed(unit: object) -> object:
    """`unit` as the unit registry reads it (`dfo_spec_kit.units.parse_unit`), a bare ref or
    one written with a `dcid:` prefix; `None` for a converted or composed unit."""
    return parse_unit(unit.removeprefix("dcid:")) if isinstance(unit, str) else None


def in_per_cent(unit: object) -> bool:
    """Whether a value in `unit` is in per cent: a unit the registry reads as `Percent`
    (`Percent`, `SDG_PERCENT`, `dcid:Percent`) or as `PercentChange`."""
    return isinstance(_parsed(unit), Percent | PercentChange)


def computed_per_cent(unit: object) -> bool:
    """Whether `unit` is one a verb writes on a change of a value, `PercentChange` or
    `PercentagePoints`, read by kind: a rate or a difference, no amount to divide."""
    return isinstance(_parsed(unit), PercentChange | PercentagePoints)


def difference_unit[U](unit: U) -> U | str:
    """The unit of a difference between two values in `unit`: `PERCENTAGE_POINTS_UNIT` for
    a value in per cent (`in_per_cent`), else `unit` itself."""
    return PERCENTAGE_POINTS_UNIT if in_per_cent(unit) else unit


def growth_unit[U](change: Literal["relative", "absolute"], unit: U) -> U | str:
    """The unit of a `growth` of a series in `unit`: `PERCENT_CHANGE_UNIT` for a relative
    change, whatever the input's unit, and `difference_unit(unit)` for an absolute one."""
    return PERCENT_CHANGE_UNIT if change == "relative" else difference_unit(unit)
