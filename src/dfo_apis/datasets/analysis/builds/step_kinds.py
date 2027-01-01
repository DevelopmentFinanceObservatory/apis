"""What one step of a stored definition does to its rows, and what the steps of a definition ask
of the rows they read.

A step is the mapping that the definition stores. `StepsAsked` gives what the source of a run must
know of all of them (`stored_versions.StoredVersions`).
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
    """Whether `step` ranks each line by one value of several years."""
    return step["op"] == RANK and years_operation(step) is not None


def keeps_rows(step: Mapping[str, Any]) -> bool:
    """Whether `step` keeps rows of its input, each naming the one amount it counts."""
    return step["op"] == "filter" or (
        step["op"] == RANK and not reduces_years(step) and step.get("output") != "position"
    )


def adds_years(step: Mapping[str, Any]) -> bool:
    """Whether `step` may add up values of several years."""
    return reduces_years(step) or (step["op"] == "aggregate" and step.get("period") == "all")


def chooses_by_value(step: Mapping[str, Any]) -> bool:
    """Whether `step` keeps some rows, or one, for their values, so that a value it leaves out can
    change its result."""
    match step["op"]:
        case "rank":
            return step.get("limit") != "all"
        case "filter":
            return step["where"]["column"] == "value"
        case "aggregate":
            return step["operation"] in ("max", "min")
    return False


def adds(step: Mapping[str, Any]) -> bool:
    """Whether `step` adds values of its inputs."""
    return (
        step["op"] in ("aggregate", "share")
        or (step["op"] == "compare" and step["operation"] == "sum")
        or reduces_years(step)
    )


def checks_amounts(steps: Sequence[Mapping[str, Any]]) -> bool:
    """Whether one of `steps` checks what the values it combines add up (`run.amounts`)."""
    return any(map(adds, steps)) or takes_from_a_difference(steps)


@dataclass(frozen=True, kw_only=True)
class StepsAsked:
    """What the steps of a definition ask of the rows they read. Each input is given by its
    dataset."""

    # The names of the steps.
    ops: frozenset[str] = frozenset()
    # Each input a step that takes one statistical variable reads (`tree.one_variable_inputs`).
    one_variable: frozenset[str] = frozenset()
    # Each input a `compare` alone reads (`tree.compared_inputs`).
    compared: frozenset[str] = frozenset()
    # Each input a `filter` on `value` reads (`tree.value_filtered_inputs`).
    value_filtered: frozenset[str] = frozenset()
    # The columns of each input a `filter` keeps one level of place of (`tree.level_columns_read`).
    level_columns: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # The class and type columns of each input a step names (`tree.attributes_read`).
    attributes: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # What the `filter` steps leave of the rows of each input (`tree.kept_by_filters`).
    filtered: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]] = field(default_factory=dict)

    @classmethod
    def of(cls, definition: Mapping[str, Any], *, lines: Mapping[str, Lines] | None) -> StepsAsked:
        """What the steps of `definition` ask, whose inputs have `lines` where they are known."""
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
