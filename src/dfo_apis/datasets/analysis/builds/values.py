"""What the values of a frame are, what a step may do with them, and what a step makes of them.

`Values` names the kinds, `_MAY` has what each may be used for, and `result` gives the kind that a
step's result has. Everything that asks what values are reads these three:

- Route 5 refuses a step that uses values as they may not be (`dfo_apis.v2.derive`), from the
  kinds that `lines.step_lines` carries through a definition (`makes`, `uses`).
- A build records what each variable it writes is (`frame_facts`), from the calls the engine ran
  (`call_makes`).

`None` in place of a kind is of values whose definition does not say what they are. No rule here
bars their use, and the build checks the units of their rows. The engine keeps a record of its own
of the frames of one run (`dfo_analysis_engine.run.calls.DerivedMarker`).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum, StrEnum, auto
from typing import Any

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.stores.database.stored_facts import Kind


class Values(StrEnum):
    """What values are, in the words of `as_input.values` of a dataset."""

    AMOUNTS = "figures"
    """Amounts and counts, and a percentage that a source publishes with no denominator."""
    SHARES = "shares"
    """Parts of a whole, in per cent of it (a `share`)."""
    RATES = "rates"
    """One measure per another (a `quotient`)."""
    RELATIVE_CHANGES = "relative_changes"
    """Changes in proportion to the first value (a relative `growth`)."""
    POSITIONS = "positions"
    """Places in a ranking, 1 being first (a `rank` with `output: "position"`)."""
    POSITION_CHANGES = "position_changes"
    """Differences of places in a ranking."""

    def may(self, use: Use) -> bool:
        """Whether a step may use these values so. A build can still refuse what this allows, for
        the units of the rows."""
        return use in _MAY[self]

    @property
    def ordinal(self) -> bool:
        """Whether the values are places in a ranking or changes of those, which are no amounts."""
        return not _MAY[self]


class Use(Enum):
    """What a step does with the values it reads. Any step may filter, join, subtract, or take the
    mean, the highest or the lowest of values of every kind."""

    ADD_YEARS = auto()
    ADD_MEMBERS = auto()
    DIVIDE = auto()
    RANK = auto()
    RELATIVE_CHANGE = auto()


_MAY: Mapping[Values, frozenset[Use]] = {
    Values.AMOUNTS: frozenset(Use),
    Values.SHARES: frozenset(Use) - {Use.ADD_YEARS},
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
    """What a step that `makes` this of `values` gives. Places in a ranking have no sum and no
    rank, so there is no saying what those are."""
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
    """What the values of two sides are that a step takes from each other or adds up. The two are in
    one unit, so where one side is known to be no amount, both are what it is."""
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
    """What the values of a join are, whose rows are those of both sides: places in a ranking where
    either side has them, and not known where the sides are of two other kinds."""
    if one == other:
        return one
    return next((each for each in (one, other) if each is not None and each.ordinal), None)


def makes(step: Mapping[str, Any]) -> Makes:
    """What the canonical `step` of a definition makes."""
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
    """What the engine's call `op_spec` makes."""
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


def uses(step: Mapping[str, Any], *, years_operation: str | None) -> frozenset[Use]:
    """What the canonical `step` does with the values it reads. `years_operation` is the operation
    by which it makes one value of several years (`lines.years_operation`)."""
    adds_years = {Use.ADD_YEARS} if years_operation == "sum" else set[Use]()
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


# What a build stores of each kind: the `Kind` of a variable (`stored_facts.VariableFacts`), and
# the word by which `price_basis.NativePrices.not_amounts` lists a step that gives it.
_KINDS: Mapping[Values, Kind | None] = {
    Values.AMOUNTS: "amount",
    Values.SHARES: "ratio",
    Values.RATES: "ratio",
    Values.RELATIVE_CHANGES: "ratio",
    Values.POSITIONS: "position",
    Values.POSITION_CHANGES: None,
}
_NOT_AMOUNTS: Mapping[Makes, str] = {
    Makes.SHARE: "share",
    Makes.QUOTIENT: "quotient",
    Makes.RELATIVE_CHANGE: "change",
    Makes.POSITION: "position",
}
_READ: Mapping[Kind, Values] = {"amount": Values.AMOUNTS, "position": Values.POSITIONS}


def stored_result(makes: Makes, kind: Kind | None) -> Kind | None:
    """`result` as a build stores it, for a variable stored as `kind`. A stored ratio does not say
    which of three it is, and is still a ratio after any step that keeps what values are."""
    values = result(makes, None if kind is None else _READ.get(kind))
    if values is None:
        return "ratio" if kind == "ratio" else None
    return _KINDS[values]


def not_amounts(makes: Makes) -> str | None:
    """The word for a step whose values are other than amounts of what its inputs are amounts of
    (`price_basis.NativePrices.not_amounts`), `None` for any other."""
    return _NOT_AMOUNTS.get(makes)


__all__ = [
    "Makes",
    "Use",
    "Values",
    "call_makes",
    "makes",
    "not_amounts",
    "of_joined",
    "of_two_sides",
    "result",
    "stored_result",
    "uses",
]
