"""How a call tells whether its two sides are in one unit.

A caller that knows more of a unit than its cell states (such as a native currency's prices) gives a
`ReadsUnit`; without one, cells compare as they are and `quotient_of` divides any pair.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from dfo_frame_grammar.grammar import UnitCell


@dataclass(frozen=True, slots=True)
class PlaceCurrency:
    """`since` is the first year of the currency in use; earlier amounts are of an older currency,
    converted at one fixed rate.
    """

    unit: str
    since: int


@dataclass(frozen=True, slots=True)
class ComparedUnit:
    """A `unit` cell as it is compared: two cells are one unit when their `key`s are equal.

    `by_place` amounts are in their place's currency and one unit only at one place (`place`, None
    for several); `currencies` lists places that share it or have older years in an old one.
    `of_place` is an exchange rate, which converts its place's amounts alone. At `apart_at` only the
    same `series` is one unit; at `unsure_at` it is unknown.
    """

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
"""None is of rows with no unit, which can be money all the same."""

type UnlikeReason = Literal["unit", "place", "series"]


@dataclass(frozen=True, slots=True)
class UnitVerdict:
    """`reason` is None when the sides are one unit: otherwise `unit`, `place` or `series`. `sides`
    is empty where the cells were compared as they are.
    """

    reason: UnlikeReason | None = None
    sides: Mapping[str, ComparedUnit] = field(default_factory=dict)
    unlike_at: frozenset[str] = frozenset()
    alike_elsewhere: bool = False
    unsure_at: frozenset[str] = frozenset()


type ComparesUnits = Callable[[UnitCell | None, UnitCell | None], UnitVerdict]


def compare_cells(first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
    return UnitVerdict("unit" if first != second else None)


type AtOnePlace = Callable[[str | None, str | None], bool]
type SharedPlaces = Callable[[str | None, str | None], frozenset[str]]


@dataclass(kw_only=True, slots=True)
class SideUnits:
    """The units of a call's sides compared by `read`, None for the cells as they are."""

    read: ReadsUnit | None
    second: str
    at_one_place: AtOnePlace
    shared_places: SharedPlaces
    verdict: UnitVerdict = field(default_factory=UnitVerdict, init=False)

    def compare(self, first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
        if self.read is None:
            return compare_cells(first, second)
        one, other = self.read(first, "frame_ref"), self.read(second, self.second)
        return self._found(one, other, self._unlike(one, other))

    def compare_money(self, first: UnitCell | None, second: UnitCell | None) -> UnitVerdict:
        """Both are money in two units, or the second is another place's exchange rate. Never when
        cells compare as they are, since a cell alone does not state it.
        """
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
