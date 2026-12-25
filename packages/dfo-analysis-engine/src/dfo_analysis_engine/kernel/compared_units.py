"""How a call tells whether its two sides are in one unit.

The engine compares two `unit` cells as they are, and lets `quotient_of` divide any pair of
sides. A caller that knows more of a unit than its cell states, such as the prices a native
currency unit is in, gives a `ReadsUnit` (`run.evaluate.Policy.compared_unit`). Every two-sided
step then compares what it reads, and a quotient of two amounts of money in unlike units is
refused.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass

from dfo_frame_grammar.grammar import UnitCell


@dataclass(frozen=True, slots=True)
class ComparedUnit:
    """A `unit` cell as it is compared: two cells are one unit when their `key`s are equal.
    `money` marks an amount of money, `priced` is false for one at prices that are not known, and
    `convertible` is false for one in a unit that no conversion starts from."""

    key: Hashable
    money: bool = False
    priced: bool = True
    convertible: bool = True


type ReadsUnit = Callable[[UnitCell | None, str], ComparedUnit]
"""A `unit` cell of the rows the named frame slot of a call reads, as it is compared. `None` is of
rows that state no unit, which can be money all the same."""

type UnitsDiffer = Callable[[UnitCell | None, UnitCell | None], bool]
"""Whether the units of a call's first and second side are unlike, by its frame slots' order."""


@dataclass(frozen=True, slots=True)
class SideUnits:
    """The units of a call's two sides compared by `read`, `None` for the cells as they are. The
    first side reads the slot `frame_ref`, and the second the slot `second`."""

    read: ReadsUnit | None
    second: str

    def differ(self, first: UnitCell | None, second: UnitCell | None) -> bool:
        """Whether the sides are in two units."""
        if self.read is None:
            return first != second
        return self.read(first, "frame_ref").key != self.read(second, self.second).key

    def money_differs(self, first: UnitCell | None, second: UnitCell | None) -> bool:
        """Whether both sides are money, in two units. Never where the cells are as they are,
        since a cell alone does not state it."""
        if self.read is None:
            return False
        one, other = self.read(first, "frame_ref"), self.read(second, self.second)
        return one.money and other.money and one.key != other.key


__all__ = ["ComparedUnit", "ReadsUnit", "SideUnits", "UnitsDiffer"]
