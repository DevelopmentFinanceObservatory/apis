"""What a build stores of the values that a step makes."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_analysis_engine.definition.values import Makes, Values, result
from dfo_apis.stores.database.stored_facts import Kind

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
    """A stored ratio does not say which of three it is, and stays a ratio after a step that keeps
    what values are.
    """
    values = result(makes, None if kind is None else _READ.get(kind))
    if values is None:
        return "ratio" if kind == "ratio" else None
    return _KINDS[values]


def not_amounts(makes: Makes) -> str | None:
    """`None` for a step whose values are amounts of what its inputs are."""
    return _NOT_AMOUNTS.get(makes)


__all__ = ["not_amounts", "stored_result"]
