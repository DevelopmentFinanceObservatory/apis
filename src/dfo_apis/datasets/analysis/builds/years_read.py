"""The years of its inputs that each step of an evaluated tree takes, as far as they reach the last
step.

A step that gives one value for each year passes on the years that the steps over it keep. One that
takes several years together, or chooses between them, takes every year it asks for, whatever is kept
of its result.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds.absent_years import passes

ALL_YEARS = frozenset(range(3000))
"""What a step that states no period takes."""


def years_read(tree: Mapping[str, Any]) -> tuple[list[frozenset[int]], dict[int, frozenset[int]]]:
    """The years that each derived node of the evaluated `tree` takes, by the node's index
    (`run.evaluate.EvaluatedStep.node`), and those read of each root, by the root's."""
    steps: list[frozenset[int]] = []
    roots: dict[int, frozenset[int]] = {}

    def read(node: Mapping[str, Any], kept: frozenset[int]) -> None:
        if "root" in node:
            roots[node["root"]] = roots.get(node["root"], frozenset()) | kept
            return
        taken = _taken(node["op_spec"], kept)
        steps.append(taken)
        for child in node["inputs"].values():
            read(child, taken)

    read(tree, ALL_YEARS)
    return steps, roots


def _taken(op_spec: Mapping[str, Any], kept: frozenset[int]) -> frozenset[int]:
    """The years a step takes, of whose result the steps over it read the years `kept`."""
    parameters = op_spec["parameters"]
    match op_spec["verb"]:
        case Verb.FILTER:
            for each in parameters.get("predicates", ()):
                # A span of years is one member of the column, which names no single year.
                if each["column"] == TIME_PERIOD_COLUMN and not any(
                    "/" in value for value in each.get("values", ())
                ):
                    kept = frozenset(year for year in kept if passes(year, each))
        case Verb.AGGREGATE if TIME_PERIOD_COLUMN not in parameters.get("group_by", ()):
            return ALL_YEARS
        case Verb.GROWTH:
            return frozenset(_year(parameters[bound]) for bound in ("window_start", "window_end"))
        case Verb.RANK:
            if not parameters.get("per_period"):
                kept = ALL_YEARS
            if (start := parameters.get("window_start")) is not None:
                kept &= frozenset(range(_year(start), _year(parameters["window_end"]) + 1))
    return kept


def _year(period: object) -> int:
    return int(str(period)[:4])


__all__ = ["ALL_YEARS", "years_read"]
