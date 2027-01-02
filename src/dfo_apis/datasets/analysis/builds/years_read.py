"""The years of its inputs that each step of an evaluated tree takes, as far as they reach the last
step. A step that takes several years together, or chooses between them, takes every year it asks
for. A two-sided step takes only years that both sides have.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds.absent_years import passes

ALL_YEARS = frozenset(range(3000))


def years_read(
    tree: Mapping[str, Any], *, held: Mapping[int, frozenset[int]]
) -> tuple[list[frozenset[int]], dict[int, frozenset[int]]]:
    """`held` are the years that the rows of each root name, by index. A root it lacks can have any."""
    steps: list[frozenset[int]] = []
    roots: dict[int, frozenset[int]] = {}

    def read(node: Mapping[str, Any], kept: frozenset[int]) -> None:
        if "root" in node:
            roots[node["root"]] = roots.get(node["root"], frozenset()) | kept
            return
        if len(node["inputs"]) > 1:
            kept &= _named(node, held)
        taken = _taken(node["op_spec"], kept)
        steps.append(taken)
        for child in node["inputs"].values():
            read(child, taken)

    read(tree, ALL_YEARS)
    return steps, roots


def _named(node: Mapping[str, Any], held: Mapping[int, frozenset[int]]) -> frozenset[int]:
    """Every year for rows that do not each name a year of their input."""
    if "root" in node:
        return held.get(node["root"], ALL_YEARS)
    if _joins_years(node["op_spec"]):
        return ALL_YEARS
    sides = [_named(child, held) for child in node["inputs"].values()]
    return _taken(node["op_spec"], frozenset.intersection(*sides))


def _joins_years(op_spec: Mapping[str, Any]) -> bool:
    parameters = op_spec["parameters"]
    match op_spec["verb"]:
        case Verb.AGGREGATE:
            return TIME_PERIOD_COLUMN not in parameters.get("group_by", ())
        case Verb.RANK:
            return not parameters.get("per_period")
    return op_spec["verb"] == Verb.GROWTH


def _taken(op_spec: Mapping[str, Any], kept: frozenset[int]) -> frozenset[int]:
    parameters = op_spec["parameters"]
    match op_spec["verb"]:
        case Verb.FILTER:
            for each in parameters.get("predicates", ()):
                # A span of years is one member of the column, which names no single year.
                if each["column"] == TIME_PERIOD_COLUMN and not any(
                    "/" in value for value in each.get("values", ())
                ):
                    kept = frozenset(year for year in kept if passes(year, each))
        case Verb.AGGREGATE if _joins_years(op_spec):
            return ALL_YEARS
        case Verb.GROWTH:
            return frozenset(_year(parameters[bound]) for bound in ("window_start", "window_end"))
        case Verb.RANK:
            if _joins_years(op_spec):
                kept = ALL_YEARS
            if (start := parameters.get("window_start")) is not None:
                kept &= frozenset(range(_year(start), _year(parameters["window_end"]) + 1))
    return kept


def _year(period: object) -> int:
    return int(str(period)[:4])


__all__ = ["ALL_YEARS", "years_read"]
