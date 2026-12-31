"""What the `sentence` of a calculation says beside its last step (`calculation_facts`).

The text that a card gives a step (`steps_text`) names what it does and to what. A definition states
more: which columns a sum keeps apart, the years a ranking reads, how the two sides of a share are
matched. `step_details` says each member that the text of the step does not, so that two calculations
over the same data that differ in one member read differently. `whole_sentence` puts these after the
text of each step, the steps before the last one after it, and at the end the sentence of each dataset
that the calculation reads, which says everything of that dataset in turn.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.definition.lines import by_items, by_words, is_level, pairs_of
from dfo_analysis_engine.definition.periods import (
    PERIOD,
    bound_offset,
    several_periods,
    years_operation,
)
from dfo_analysis_engine.definition.values import Values
from dfo_data_tools.description.text.citation import join_names
from dfo_data_tools.description.text.steps_text import NAMED_LEFT_OUT
from dfo_data_tools.platform.vocabulary.roles import RoleNoun, named

_NAMED_IN_TEXT = 3
"""The most members of a filter that the text of the step names (`steps_text`)."""

_MADE_OF_YEARS = {"sum": "total", "mean": "average", "max": "highest value", "min": "lowest value"}
"""What a ranking makes of several years, by its `operation`."""


def named_columns(step: Mapping[str, Any]) -> set[str]:
    """The columns that `step_details` can name."""
    found = {entry["column"] for entry in step.get("leave_out", ())}
    if step["op"] == "aggregate":
        found.update(by_words(step))
    elif "of" in step:
        pairs = pairs_of(step.get("by"))
        found.update(pairs, pairs.values())
    if "where" in step:
        found.add(step["where"]["column"])
    within = step.get("partition_by", ())
    return found | ({within} if isinstance(within, str) else set(within))


_LEVELS = {
    "Country": "countries",
    "Continent": "continents",
    "City": "cities",
    "AdministrativeArea1": "first-level administrative areas",
    "AdministrativeArea2": "second-level administrative areas",
    "EurostatNUTS1": "NUTS 1 regions",
    "EurostatNUTS2": "NUTS 2 regions",
    "EurostatNUTS3": "NUTS 3 regions",
}
"""The places of each level that a filter can keep."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StepNames:
    """What a sentence calls the things in a definition: a node by its `label`, and a member of a
    column by its noun in `nouns`, by the word that the definition names the column by."""

    label: Callable[[str], str | None]
    nouns: Mapping[str, RoleNoun | None]

    def one(self, column: str) -> str:
        """One member of `column`: "provider", "sector"."""
        noun = self.nouns.get(column)
        return noun.singular if noun else re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column).lower()

    def many(self, column: str) -> str:
        noun = self.nouns.get(column)
        return noun.plural if noun else f"values of {self.one(column)}"

    def listed(self, refs: Iterable[str]) -> str:
        return join_names(named(self.label, refs, noun=None))


def bound_words(bound: object) -> str:
    """A year of a definition: "2015", "the latest year", "2 years before the latest year"."""
    offset = bound_offset(bound)
    if offset is None:
        return str(bound)
    if offset == 0:
        return "the latest year"
    return f"{-offset} year{'' if offset == -1 else 's'} before the latest year"


def step_details(
    step: Mapping[str, Any], names: StepNames, *, values: Values | None, spans: bool = False
) -> list[str]:
    """What the canonical `step` states and its text leaves out, each as a sentence without its full
    stop. `values` is what its result holds (`lines.Lines.values`). `spans` says that each line it
    reads has one figure for a span of years, as a growth gives, so that it reads no year of them."""
    match step["op"]:
        case "aggregate":
            details = _aggregate(step, names)
        case "rank":
            details = _rank(step, names, spans=spans)
        case "share":
            details = _share(step, names)
        case "compare" | "join":
            details = _matched(step, names)
        case "filter":
            details = _filter(step, names)
        case _:
            details = []
    if values is Values.POSITION_CHANGES and step["op"] in ("growth", "compare"):
        details.append("A negative number is a move up the ranking, towards first place")
    return details


def _aggregate(step: Mapping[str, Any], names: StepNames) -> list[str]:
    groups = [
        f"{names.one(item['role'])} at level {item['level']} of its list"
        if is_level(item)
        else names.one(item)
        for item in by_items(step)
        if item != PERIOD
    ]
    if years_operation(step) is None:
        groups.append("year")
    details = [f"One figure for each {join_names(groups)}" if groups else "One figure in all"]
    left_out = step.get("leave_out", ())
    # The text of the step names as many as this and counts the others.
    if sum(len(entry["values"]) for entry in left_out) > NAMED_LEFT_OUT:
        details += [
            f"The {names.many(entry['column'])} left out are {names.listed(entry['values'])}"
            for entry in left_out
        ]
    return details


def _rank(step: Mapping[str, Any], names: StepNames, *, spans: bool) -> list[str]:
    period = step.get("period", "latest")
    if spans:
        details = []
    elif not several_periods(period):
        details = [f"The ranking is of {bound_words(period)}"]
    elif step.get("per_period"):
        details = [f"Each year is ranked apart, {_years(period)}"]
    else:
        made = _MADE_OF_YEARS[years_operation(step) or "sum"]
        details = [f"The ranking is by the {made} of the years, {_years(period)}"]
    if not isinstance(step.get("limit"), int):
        ascending = step.get("order") == "asc"
        details.append(f"The {'lowest' if ascending else 'highest'} is first")
    if step.get("output") == "position":
        details.append("The figures are places in the ranking, 1 for the first")
    if within := step.get("partition_by"):
        columns = [within] if isinstance(within, str) else within
        details.append(f"Each {join_names([*map(names.one, columns)])} has a ranking of its own")
    return details


def _years(period: object) -> str:
    if not isinstance(period, Mapping):
        return "over all years"
    if "last" in period:
        return (
            "over the latest year"
            if period["last"] == 1
            else f"over the last {period['last']} years"
        )
    return f"from {bound_words(period['from'])} to {bound_words(period['to'])}"


def _share(step: Mapping[str, Any], names: StepNames) -> list[str]:
    if step.get("match") == "pooled":
        apart = join_names([names.one(column) for column in pairs_of(step["by"])])
        return [
            f"The figure of each {apart} is divided by the sum of all lines of what it is a share of"
        ]
    return (
        _matched(step, names)
        if step.get("by")
        else ["All figures of a year are divided by one total"]
    )


def _matched(step: Mapping[str, Any], names: StepNames) -> list[str]:
    if not step.get("by"):
        return []
    pairs = [
        names.one(column) if column == other else f"{names.one(column)} (as {names.one(other)})"
        for column, other in pairs_of(step["by"]).items()
    ]
    return [f"The two sides are matched by {join_names([*pairs, 'year'])}"]


def _filter(step: Mapping[str, Any], names: StepNames) -> list[str]:
    where = step["where"]
    kept = where.get("in", ())
    if level := where.get("place_level"):
        return [f"Only {_LEVELS.get(level, f'places of the level {level}')} are kept"]
    if len(kept) > _NAMED_IN_TEXT:
        return [f"The {names.many(where['column'])} kept are {names.listed(kept)}"]
    return []


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadData:
    """A dataset that a calculation reads: the `sentence` of the version read, and whether the
    definition reads that one version at every build (`fixed`)."""

    sentence: str
    fixed: bool = False


def in_order_read(steps: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """The steps that the last of `steps` reads, and the inputs they read, by name, each side of a
    step in the order it states them: what is divided before what it is divided by."""
    by_name = {step["as"]: step for step in steps}
    earlier: list[str] = []
    inputs: list[str] = []

    def read(step: Mapping[str, Any]) -> None:
        for name in (step["input"], *([step["of"]] if "of" in step else ())):
            found = earlier if name in by_name else inputs
            if name in found:
                continue
            found.append(name)
            if name in by_name:
                read(by_name[name])

    read(steps[-1])
    return earlier, inputs


def whole_sentence(
    steps: Sequence[Mapping[str, Any]],
    *,
    texts: Mapping[str, str],
    details: Mapping[str, Sequence[str]],
    data: Mapping[str, ReadData],
    years: tuple[int, int] | None,
    unit: str | None,
) -> str:
    """The sentence of the calculation of `steps`. `texts` has the text of each step and `details`
    what it leaves out, by the name of the step, and `data` each input by its name. `years` are the
    first and last year of the rows and `unit` the label of their unit, `None` where they have none
    or several."""
    earlier, inputs = in_order_read(steps)

    def said(name: str) -> str:
        return " ".join([texts[name], *(f"{each}." for each in details[name])])

    parts = [said(steps[-1]["as"])]
    if years is not None:
        first, last = years
        parts.append(f"Years: {first}." if first == last else f"Years: {first} to {last}.")
    if unit:
        parts.append(f"Unit: {unit}.")
    if earlier:
        parts.append("Steps before that:")
        parts += [f"({number}) {said(name)}" for number, name in enumerate(reversed(earlier), 1)]
    for number, name in enumerate(inputs, 1):
        each = data[name]
        which = f"Dataset {number}" if len(inputs) > 1 else "Dataset"
        fixed = " (always this version)" if each.fixed else ""
        parts.append(f"{which}{fixed}: {each.sentence}")
    return " ".join(parts)


__all__ = [
    "ReadData",
    "StepNames",
    "bound_words",
    "in_order_read",
    "named_columns",
    "step_details",
    "whole_sentence",
]
