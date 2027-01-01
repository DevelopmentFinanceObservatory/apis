"""What one step of a stored definition does to its rows, and what the steps ask of the rows they
read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.definition.periods import years_operation
from dfo_apis.datasets.analysis.builds.tree import (
    attributes_read,
    compared_inputs,
    kept_by_filters,
    level_columns_read,
    one_variable_inputs,
    takes_from_a_difference,
    value_filtered_inputs,
)

RANK = "rank"


def reduces_years(step: Mapping[str, Any]) -> bool:
    return step["op"] == RANK and years_operation(step) is not None


def keeps_rows(step: Mapping[str, Any]) -> bool:
    """Each row kept still names the one amount it counts."""
    return step["op"] == "filter" or (
        step["op"] == RANK and not reduces_years(step) and step.get("output") != "position"
    )


def adds_years(step: Mapping[str, Any]) -> bool:
    return reduces_years(step) or (step["op"] == "aggregate" and step.get("period") == "all")


def chooses_by_value(step: Mapping[str, Any]) -> bool:
    """A value it leaves out can then change the result."""
    match step["op"]:
        case "rank":
            return step.get("limit") != "all"
        case "filter":
            return step["where"]["column"] == "value"
        case "aggregate":
            return step["operation"] in ("max", "min")
    return False


def adds(step: Mapping[str, Any]) -> bool:
    return (
        step["op"] in ("aggregate", "share")
        or (step["op"] == "compare" and step["operation"] == "sum")
        or reduces_years(step)
    )


def checks_amounts(steps: Sequence[Mapping[str, Any]]) -> bool:
    return any(map(adds, steps)) or takes_from_a_difference(steps)


@dataclass(frozen=True, kw_only=True)
class StepsAsked:
    """Each input is given by its dataset."""

    ops: frozenset[str] = frozenset()
    one_variable: frozenset[str] = frozenset()
    compared: frozenset[str] = frozenset()
    value_filtered: frozenset[str] = frozenset()
    level_columns: Mapping[str, frozenset[str]] = field(default_factory=dict)
    attributes: Mapping[str, frozenset[str]] = field(default_factory=dict)
    filtered: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]] = field(default_factory=dict)

    @classmethod
    def of(cls, definition: Mapping[str, Any], *, lines: Mapping[str, Lines] | None) -> StepsAsked:
        return cls(
            ops=frozenset(step["op"] for step in definition["steps"]),
            one_variable=one_variable_inputs(definition),
            compared=compared_inputs(definition),
            value_filtered=value_filtered_inputs(definition),
            level_columns=level_columns_read(definition, lines),
            attributes=attributes_read(definition, lines),
            filtered=kept_by_filters(definition),
        )


__all__ = [
    "RANK",
    "StepsAsked",
    "adds",
    "adds_years",
    "checks_amounts",
    "chooses_by_value",
    "keeps_rows",
    "reduces_years",
]
