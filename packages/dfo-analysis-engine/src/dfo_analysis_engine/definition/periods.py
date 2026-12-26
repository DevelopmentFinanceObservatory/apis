"""The periods that a canonical step of a derived definition reads, and what it makes of them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PERIOD = "period"
"""The word a definition names the time column by."""


def bound_offset(bound: object) -> int | None:
    """A relative bound's offset from the latest period, `None` for a year."""
    if bound == "latest":
        return 0
    if isinstance(bound, Mapping) and "latest" in bound:
        return bound["latest"]
    return None


def several_periods(period: object) -> bool:
    """Whether a rank's canonical `period` holds more than one period."""
    return period == "all" or (isinstance(period, Mapping) and "latest" not in period)


def years_operation(step: Mapping[str, Any]) -> str | None:
    """The operation by which the canonical step `step` makes one value of several years of a
    line: `sum`, `mean`, `max` or `min`. `None` for a step that keeps each year apart, reads one,
    or takes one from another. No other step adds years, so a rule about adding them reads this."""
    if step["op"] == "aggregate" and step.get("period") == "all":
        return step["operation"]
    if (
        step["op"] == "rank"
        and several_periods(step.get("period", "latest"))
        and not step.get("per_period")
    ):
        return step.get("operation", "sum")
    return None


def relative_periods(step: Mapping[str, Any]) -> bool:
    """Whether the canonical step `step` states a period counted from the latest period."""
    match step["op"]:
        case "rank":
            period = step["period"]
            if isinstance(period, dict) and "from" in period:
                return any(bound_offset(bound) is not None for bound in period.values())
            return period == "latest" or isinstance(period, dict)
        case "filter":
            where = step["where"]
            return where["column"] == PERIOD and bound_offset(where.get("value")) is not None
        case "growth":
            period = step["period"]
            return "from" not in period or any(
                bound_offset(period.get(bound)) is not None for bound in ("from", "to")
            )
    return False


def stated_period(step: Mapping[str, Any]) -> object | None:
    """The period that the canonical `step` keeps of what it reads, `None` for one that keeps all."""
    match step["op"]:
        case "rank":
            return None if step["period"] == "all" else step["period"]
        case "growth":
            return step["period"]
        case "filter" if step["where"]["column"] == PERIOD:
            return step["where"]
    return None


__all__ = [
    "PERIOD",
    "bound_offset",
    "relative_periods",
    "several_periods",
    "stated_period",
    "years_operation",
]
