"""The sentences of a calculation's warnings, for a reader who has not seen its definition.

A warning's `params` name the step and the input it is about, for the author of the definition. Its
`detail` names neither. It gives the places and donors by name, at most `NAMED` of them and the
count of the rest, and an input by what it measures (`Sides`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

NAMED = 5
"""The most members a sentence names. The `params` beside it name more."""

DATA = "the data"
"""What a sentence calls an input whose measure has no name, or that needs none."""


@dataclass(frozen=True)
class Sides:
    """What a reader calls the inputs and steps of a calculation of `steps`: by what they measure,
    from `measures`, the name of each input's measure, `None` where it has none or several."""

    steps: Sequence[Mapping[str, Any]]
    measures: Mapping[str, str | None]

    def data(self, name: str) -> str:
        """The input or step `name`, by the one measure of the inputs it reads."""
        measures = {self.measures.get(read) for read in self._inputs(name)}
        [measure] = measures if len(measures) == 1 else [None]
        return DATA if measure is None else f'"{measure}"'

    def pair(self, step: str, name: str) -> tuple[str, str]:
        """The side `name` of the step `step`, and the other one. Two sides of one measure, or with
        one of no name, are told apart by their place in the step."""
        found = next(each for each in self.steps if each["as"] == step)
        if "of" not in found:
            return self.data(name), DATA
        first = name == found["input"]
        mine, other = self.data(name), self.data(found["of"] if first else found["input"])
        if mine != other and DATA not in (mine, other):
            return mine, other
        if found["op"] == "share":
            sides = ("the numerator", "the denominator")
            return sides if first else (sides[1], sides[0])
        return "one side", "the other side"

    def all_of(self, names: Collection[str]) -> tuple[str, bool]:
        """The inputs `names` in words, and whether the words are singular."""
        sides = list(dict.fromkeys(self.data(name) for name in names))
        if DATA in sides:
            return DATA, True
        return listed(sides), len(sides) == 1

    def _inputs(self, name: str) -> set[str]:
        step = next((each for each in self.steps if each["as"] == name), None)
        if step is None:
            return {name}
        return {
            read for side in ("input", "of") if side in step for read in self._inputs(step[side])
        }


def listed(names: Sequence[str], *, total: int | None = None) -> str:
    """The first `NAMED` of `names` as a list in words, with how many of `total` it leaves out."""
    shown = list(names[:NAMED])
    if more := (len(names) if total is None else total) - len(shown):
        shown.append(f"{more:,} more")
    if len(shown) < 3:
        return " and ".join(shown)
    return f"{', '.join(shown[:-1])}, and {shown[-1]}"


def sentence(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}"


def totals_cut_text(params: Mapping[str, Any], *, sides: Sides) -> str:
    """What the read of an input left out of its group totals. A code or a year that only a group
    reports is then in no amount, and neither is it in a growth or a share of their total."""
    text = (
        f"{sentence(sides.data(params['input']))} lists group totals, such as {_members(params)}. "
        "They are left out, because a group total can include amounts of the other parties. "
        f"That leaves out {_figures(params['rows'])} of all it holds. "
        "A total of the remaining figures can come to less than a published one."
    )
    if periods := params.get("periods_without_rows"):
        text += f" Where only group totals are given, as for some series in {_periods(periods)}, "
        text += "nothing remains."
    return text


def parties_text(params: Mapping[str, Any]) -> str:
    """The rows of party totals, or of amounts of no single party, that a step left out."""
    rows, names = params["rows"], _members(params)
    are = "is" if rows == 1 else "are"
    if params["kind"] == "total":
        return (
            f"{_figures(rows)} for group totals, such as {names}, {are} left out, because the "
            "figures beside them can include the same amounts."
        )
    return (
        f"{_figures(rows)} of unallocated amounts, such as {names}, {are} left out, because they "
        "belong to no single place or donor."
    )


def keys_text(params: Mapping[str, Any], *, sides: Sides) -> str:
    """The members, or some of their rows, that a step left out, and why."""
    mine, other = sides.pair(params["step"], params["input"])
    rows, count = params.get("rows"), params.get("count", 0)
    names = _members(params) if count else ""
    if rows is None:
        what, size = names or f"A figure of {mine}", max(count, 1)
    else:
        what, size = _figures(rows), rows
        if mine != DATA:
            what += f" of {mine}"
        if names:
            what += f" for {names}"
    are = "is" if size == 1 else "are"
    why = _why(params["kind"], mine=mine, other=other, one=size == 1)
    return f"{what} {are} left out, because {why}."


def _why(kind: str, *, mine: str, other: str, one: bool) -> str:
    them, they, have = ("it", "it", "has") if one else ("them", "they", "have")
    match kind:
        case "unmatched":
            return f"{other} has no figure for {them}"
        case "period_unmatched":
            both = f"{mine} and {other}" if mine[0] == other[0] == '"' else "the two sides"
            return f"{both} have no figures for {them} in the same year"
        case "zero_denominator":
            return f"{other} is zero for {them} in every year that both sides have"
        case "some_periods_unmatched":
            return f"{other} has no figure for the same years"
        case "some_zero_denominators":
            return f"{other} is zero in those years"
        case "first_year_missing":
            return f"{they} {have} no figure for the first year"
        case "last_year_missing":
            return f"{they} {have} no figure for the last year"
        case "no_rate":
            return (
                f"no change can be stated for {them}, as where a figure is zero or the figures "
                "change sign"
            )
        case "no_figure_in_period":
            return f"{they} {have} no figure for the years ranked"
        case "unit_missing":
            return f"{they} {'states' if one else 'state'} no unit, and other figures do"
    raise ValueError(f"no words for the kind {kind}")


def years_text(params: Mapping[str, Any], *, sides: Sides) -> str:
    """A value made of several years, some of which have no figure."""
    asked, present, side = params["years"], params["years_present"], sides.data(params["input"])
    of = "" if side == DATA else f" of {side}"
    text = f"One value{of} is made of {_counted(asked, 'year')}"
    if present < asked:
        text += f", and only {present:,} of them {'has' if present == 1 else 'have'} figures"
    text += "."
    if count := params.get("count"):
        have = "has" if count == 1 else "have"
        text += f" {_members(params)} {have} figures for only some of the years with data."
    return text


def _members(params: Mapping[str, Any]) -> str:
    """The members or combinations that `params` names, in words, and how many more it counts."""
    keys = params.get("combinations") or [[member] for member in params.get("members", ())]
    names = [" with ".join(member["label"] for member in key) for key in keys]
    return listed(names, total=params.get("count"))


def _periods(periods: Sequence[str]) -> str:
    return listed([str(period) for period in periods])


def _figures(count: int) -> str:
    return _counted(count, "figure")


def _counted(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


__all__ = [
    "DATA",
    "NAMED",
    "Sides",
    "keys_text",
    "listed",
    "parties_text",
    "sentence",
    "totals_cut_text",
    "years_text",
]
