"""How a call tells whether its two sides are in one unit.

The engine compares two `unit` cells as they are, and lets `quotient_of` divide any pair of
sides. A caller that knows more of a unit than its cell states, such as the prices a native
currency unit is in, gives a `ReadsUnit` (`run.evaluate.Policy.compared_unit`). Every two-sided
step then compares what it reads, and a quotient of two amounts of money in unlike units is
refused.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any

from dfo_frame_grammar.grammar import UnitCell


@dataclass(frozen=True, slots=True)
class PlaceCurrency:
    """The named `unit` of the amounts of a place that are served in its own currency, and the first
    year `since` which that has been the currency in use there. The amounts of an earlier year are
    of an older currency, converted at one fixed rate."""

    unit: str
    since: int


@dataclass(frozen=True, slots=True)
class ComparedUnit:
    """A `unit` cell as it is compared: two cells are one unit when their `key`s are equal.
    `money` marks an amount of money. `by_place` marks one in the currency of its own place, which
    is one unit with another only at one place: `place` is the place of all the rows, `None` where
    they are of several. `of_place` marks an exchange rate, which converts amounts of its own place
    alone, and `national` an amount in a named currency of the one country `place`. At the places
    `apart_at` it is one unit only with an amount of the same `series`, whatever their `key`s. At the
    places `unsure_at` it is not known whether it is one with an amount of any other. `currencies`
    has the currency of each place that shares one with another, for amounts `by_place` that are one
    unit wherever that currency is, or of each whose earlier years are in an older one, for amounts
    in that currency.
    `about` is what a caller tells a reader of the unit, which a refusal states in its `fix` for each
    side."""

    key: Hashable
    money: bool = False
    by_place: bool = False
    of_place: bool = False
    national: bool = False
    place: str | None = None
    apart_at: frozenset[str] = frozenset()
    unsure_at: frozenset[str] = frozenset()
    series: Hashable = None
    currencies: Mapping[str, PlaceCurrency] = field(default_factory=dict, hash=False, compare=False)
    about: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)


type ReadsUnit = Callable[[UnitCell | None, str], ComparedUnit]
"""A `unit` cell of the rows the named frame slot of a call reads, as it is compared. `None` is of
rows that state no unit, which can be money all the same."""

type UnitsDiffer = Callable[[UnitCell | None, UnitCell | None], bool]
"""Whether the units of a call's first and second side are unlike, by its frame slots' order."""

type AtOnePlace = Callable[[str | None, str | None], bool]
"""Whether a call takes its two sides together at one place, given each side's `ComparedUnit.place`."""

type SharedPlaces = Callable[[str | None, str | None], frozenset[str]]
"""The places at which a call takes its two sides together, given each side's `ComparedUnit.place`."""


def _never_at_one_place(_first: str | None, _second: str | None) -> bool:
    return False


def _no_places(_first: str | None, _second: str | None) -> frozenset[str]:
    return frozenset()


def places_unlike(one: ComparedUnit, other: ComparedUnit, shared: SharedPlaces) -> frozenset[str]:
    """The `shared` places at which two sides of one `key` are of two series that are no one unit
    there (`ComparedUnit.apart_at`)."""
    return _of_two_series(one, other, one.apart_at & other.apart_at, shared)


def places_unsure(one: ComparedUnit, other: ComparedUnit, shared: SharedPlaces) -> frozenset[str]:
    """The `shared` places at which two sides of one `key` are of two series that may be no one unit
    there (`ComparedUnit.unsure_at`)."""
    return _of_two_series(one, other, one.unsure_at | other.unsure_at, shared)


def _of_two_series(
    one: ComparedUnit, other: ComparedUnit, at: frozenset[str], shared: SharedPlaces
) -> frozenset[str]:
    if not at or one.key != other.key or one.series == other.series:
        return frozenset()
    return at & shared(one.place, other.place)


@dataclass(frozen=True, slots=True)
class SideUnits:
    """The units of a call's two sides compared by `read`, `None` for the cells as they are. The
    first side reads the slot `frame_ref`, and the second the slot `second`. `at_one_place` is asked
    of two amounts each in the currency of its own place, and `shared_places` of two that are not one
    unit at every place."""

    read: ReadsUnit | None
    second: str
    at_one_place: AtOnePlace = field(default=_never_at_one_place)
    shared_places: SharedPlaces = field(default=_no_places)

    def differ(self, first: UnitCell | None, second: UnitCell | None) -> bool:
        """Whether the sides are in two units."""
        if self.read is None:
            return first != second
        return self._unlike(self.read(first, "frame_ref"), self.read(second, self.second))

    def money_differs(self, first: UnitCell | None, second: UnitCell | None) -> bool:
        """Whether both sides are money, in two units, or the second is the exchange rate of another
        place than the first's. Never where the cells are as they are, since a cell alone does not
        state it."""
        if self.read is None:
            return False
        one, other = self.read(first, "frame_ref"), self.read(second, self.second)
        if (one.by_place or one.national) and other.of_place:
            return not self.at_one_place(one.place, other.place)
        return one.money and other.money and self._unlike(one, other)

    def _unlike(self, one: ComparedUnit, other: ComparedUnit) -> bool:
        if one.key != other.key:
            return True
        if (one.by_place or other.by_place) and not self.at_one_place(one.place, other.place):
            return True
        return bool(places_unlike(one, other, self.shared_places))


__all__ = [
    "AtOnePlace",
    "ComparedUnit",
    "PlaceCurrency",
    "ReadsUnit",
    "SharedPlaces",
    "SideUnits",
    "UnitsDiffer",
    "places_unlike",
    "places_unsure",
]
