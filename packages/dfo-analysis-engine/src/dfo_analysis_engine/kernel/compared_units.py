"""How a call tells whether its two sides are in one unit.

The engine compares two `unit` cells as they are, and lets `quotient_of` divide any pair of
sides. A caller that knows more of a unit than its cell states, such as the prices a native
currency unit is in, gives a `ReadsUnit` (`run.policy.Rules.compared_unit`). Every two-sided
step then compares what it reads, and a quotient of two amounts of money in unlike units is
refused. A comparison gives a `UnitVerdict`, which says why two sides are no one unit.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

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

type UnlikeReason = Literal["unit", "place", "series"]


@dataclass(frozen=True, slots=True)
class UnitVerdict:
    """What a comparison of a call's two sides finds. `reason` says why they are no one unit, `None`
    where they are one: they are in two units (`unit`), in one currency of each place but not at one
    place (`place`), or of two series that are no one unit at the places `unlike_at` (`series`), and
    `alike_elsewhere` says that they are taken together at other places too. `sides` has what was
    read of each, by slot, and none where the cells were compared as they are. At the places
    `unsure_at` it is not known whether they are one."""

    reason: UnlikeReason | None = None
    sides: Mapping[str, ComparedUnit] = field(default_factory=dict)
    unlike_at: frozenset[str] = frozenset()
    alike_elsewhere: bool = False
    unsure_at: frozenset[str] = frozenset()


type ComparesUnits = Callable[[UnitCell | None, UnitCell | None], UnitVerdict]
"""Compares the units of a call's first and second side, by its frame slots' order."""


def compare_cells(first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
    """Compares two cells as they are."""
    return UnitVerdict("unit" if first != second else None)


type AtOnePlace = Callable[[str | None, str | None], bool]
"""Whether a call takes its two sides together at one place, given each side's `ComparedUnit.place`."""

type SharedPlaces = Callable[[str | None, str | None], frozenset[str]]
"""The places at which a call takes its two sides together, given each side's `ComparedUnit.place`."""


@dataclass(kw_only=True, slots=True)
class SideUnits:
    """The units of a call's two sides compared by `read`, `None` for the cells as they are. The
    first side reads the slot `frame_ref`, and the second the slot `second`. `at_one_place` is asked
    of two amounts each in the currency of its own place, and `shared_places` of two that are not one
    unit at every place. `verdict` is that of the call's one comparison by `read`."""

    read: ReadsUnit | None
    second: str
    at_one_place: AtOnePlace
    shared_places: SharedPlaces
    verdict: UnitVerdict = field(default_factory=UnitVerdict, init=False)

    def compare(self, first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
        """Whether the sides are in one unit."""
        if self.read is None:
            return compare_cells(first, second)
        one, other = self.read(first, "frame_ref"), self.read(second, self.second)
        return self._found(one, other, self._unlike(one, other))

    def compare_money(self, first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
        """Whether both sides are money, in two units, or the second is the exchange rate of another
        place than the first's. Never where the cells are as they are, since a cell alone does not
        state it."""
        if self.read is None:
            return UnitVerdict()
        one, other = self.read(first, "frame_ref"), self.read(second, self.second)
        reason = None
        if (one.by_place or one.national) and other.of_place:
            reason = None if self.at_one_place(one.place, other.place) else "place"
        elif one.money and other.money:
            reason = self._unlike(one, other)
        return self._found(one, other, reason)

    def _unlike(self, one: ComparedUnit, other: ComparedUnit) -> UnlikeReason | None:
        if one.key != other.key:
            return "unit"
        if (one.by_place or other.by_place) and not self.at_one_place(one.place, other.place):
            return "place"
        return "series" if self._of_two_series(one, other, one.apart_at & other.apart_at) else None

    def _of_two_series(
        self, one: ComparedUnit, other: ComparedUnit, at: frozenset[str]
    ) -> frozenset[str]:
        """The places `at` which two sides of one `key` are of two series and taken together."""
        if not at or one.key != other.key or one.series == other.series:
            return frozenset()
        return at & self.shared_places(one.place, other.place)

    def _found(
        self,
        one: ComparedUnit,
        other: ComparedUnit,
        reason: UnlikeReason | None,
    ) -> UnitVerdict:
        unlike_at, elsewhere = frozenset[str](), False
        if reason == "series":
            unlike_at = self._of_two_series(one, other, one.apart_at & other.apart_at)
            elsewhere = bool(self.shared_places(one.place, other.place) - unlike_at)
        self.verdict = UnitVerdict(
            reason,
            {"frame_ref": one, self.second: other},
            unlike_at=unlike_at,
            alike_elsewhere=elsewhere,
            unsure_at=self._of_two_series(one, other, one.unsure_at | other.unsure_at),
        )
        return self.verdict


__all__ = [
    "AtOnePlace",
    "ComparedUnit",
    "ComparesUnits",
    "PlaceCurrency",
    "ReadsUnit",
    "SharedPlaces",
    "SideUnits",
    "UnitVerdict",
    "compare_cells",
]
