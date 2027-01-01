"""What the values of a frame are, what a step may do with them and what it makes of them.

A kind of None means the definition does not say: no rule here bars a use, and the build checks the
units of the rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum, StrEnum, auto
from typing import Any

from dfo_analysis_engine.definition.periods import years_operation
from dfo_analysis_engine.spec.op_spec import Verb


class Values(StrEnum):
    """What values are, in the words of `as_input.values` of a dataset."""

    AMOUNTS = "figures"
    SHARES = "shares"
    RATES = "rates"
    RELATIVE_CHANGES = "relative_changes"
    POSITIONS = "positions"
    POSITION_CHANGES = "position_changes"

    def may(self, use: Use) -> bool:
        """A build can still refuse what this allows, for the units of the rows."""
        return use in _MAY[self]

    @property
    def ordinal(self) -> bool:
        return not _MAY[self]


class Use(Enum):
    """What a step does with the values it reads. Any step may filter, join, subtract, or take the
    mean, the highest or the lowest of values of every kind."""

    ADD_YEARS = auto()
    ADD_MEMBERS = auto()
    ADD_WHOLES = auto()
    """No kind may. `lines.barred` says which steps do."""
    DIVIDE = auto()
    RANK = auto()
    RELATIVE_CHANGE = auto()


_MAY: Mapping[Values, frozenset[Use]] = {
    Values.AMOUNTS: frozenset(Use) - {Use.ADD_WHOLES},
    Values.SHARES: frozenset(Use) - {Use.ADD_WHOLES, Use.ADD_YEARS},
    # A unit of one measure per another adds to nothing, and is no side of another such unit.
    Values.RATES: frozenset({Use.RANK, Use.RELATIVE_CHANGE}),
    Values.RELATIVE_CHANGES: frozenset({Use.ADD_MEMBERS, Use.RANK, Use.RELATIVE_CHANGE}),
    Values.POSITIONS: frozenset(),
    Values.POSITION_CHANGES: frozenset(),
}


class Makes(Enum):
    """What a step makes of the values it reads."""

    SAME = auto()
    RANKED = auto()
    SUM_OF_SIDES = auto()
    DIFFERENCE = auto()
    SHARE = auto()
    QUOTIENT = auto()
    RELATIVE_CHANGE = auto()
    POSITION = auto()


_GIVES: Mapping[Makes, Values] = {
    Makes.SHARE: Values.SHARES,
    Makes.QUOTIENT: Values.RATES,
    Makes.RELATIVE_CHANGE: Values.RELATIVE_CHANGES,
    Makes.POSITION: Values.POSITIONS,
}


def result(makes: Makes, values: Values | None) -> Values | None:
    """Places in a ranking have no sum and no rank, so the kind of either is None."""
    if (given := _GIVES.get(makes)) is not None:
        return given
    if values is None or not values.ordinal:
        return values
    match makes:
        case Makes.DIFFERENCE:
            return Values.POSITION_CHANGES
        case Makes.RANKED | Makes.SUM_OF_SIDES:
            return None
    return values


def of_two_sides(one: Values | None, other: Values | None) -> Values | None:
    """The two sides are in one unit, so where one is known to be no amount, both are."""
    for values in (
        Values.POSITION_CHANGES,
        Values.POSITIONS,
        Values.RATES,
        Values.RELATIVE_CHANGES,
        Values.SHARES,
        None,
    ):
        if values in (one, other):
            return values
    return Values.AMOUNTS


def of_joined(one: Values | None, other: Values | None) -> Values | None:
    """Where either side is ordinal so is the join; two other differing kinds give None."""
    if one == other:
        return one
    return next((each for each in (one, other) if each is not None and each.ordinal), None)


def makes(step: Mapping[str, Any]) -> Makes:
    match step["op"], step.get("operation"):
        case "share", "quotient":
            return Makes.QUOTIENT
        case "share", _:
            return Makes.SHARE
        case "growth", "relative":
            return Makes.RELATIVE_CHANGE
        case ("growth", _) | ("compare", "difference"):
            return Makes.DIFFERENCE
        case "compare", _:
            return Makes.SUM_OF_SIDES
        case "rank", _:
            return Makes.POSITION if step.get("output") == "position" else Makes.RANKED
    return Makes.SAME


def call_makes(op_spec: Any) -> Makes:
    match op_spec.verb:
        case Verb.SHARE_OF:
            return Makes.SHARE
        case Verb.QUOTIENT_OF:
            return Makes.QUOTIENT
        case Verb.GROWTH:
            return Makes.DIFFERENCE if op_spec.change == "absolute" else Makes.RELATIVE_CHANGE
        case Verb.COMPARE:
            return Makes.DIFFERENCE
        case Verb.SUM_OF:
            return Makes.SUM_OF_SIDES
        case Verb.RANK:
            every_place = op_spec.per_period and op_spec.limit is None
            return Makes.POSITION if every_place else Makes.RANKED
    return Makes.SAME


def uses(step: Mapping[str, Any]) -> frozenset[Use]:
    adds_years = {Use.ADD_YEARS} if years_operation(step) == "sum" else set[Use]()
    match step["op"], step.get("operation"):
        case "share", _:
            return frozenset({Use.DIVIDE})
        case "growth", "relative":
            return frozenset({Use.RELATIVE_CHANGE})
        case "aggregate" | "compare", "sum":
            return frozenset({Use.ADD_MEMBERS, *adds_years})
        case "rank", _:
            # The years a rank adds go through the engine's sum, which refuses what adds to nothing.
            return frozenset({Use.RANK, *adds_years, *({Use.ADD_MEMBERS} if adds_years else ())})
    return frozenset()


__all__ = [
    "Makes",
    "Use",
    "Values",
    "call_makes",
    "makes",
    "of_joined",
    "of_two_sides",
    "result",
    "uses",
]
