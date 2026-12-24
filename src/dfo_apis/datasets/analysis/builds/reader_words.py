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

_NAMED_SPANS = 3
"""The most spans of years a sentence names."""

DATA = "the data"
"""What a sentence calls an input whose measure has no name, or that needs none."""


def kept_input(steps: Sequence[Mapping[str, Any]], name: str) -> str | None:
    """The input of `steps` whose measure the input or step `name` still has, for every member with
    data: `name` itself where it is an input, or the one an `aggregate` over it reads. `None` over
    any other step: a growth or a share is another measure, a rank and a filter can leave out a
    member that has data, and a step of two sides has neither's."""
    found = next((step for step in steps if step["as"] == name), None)
    if found is None:
        return name
    return kept_input(steps, found["input"]) if found["op"] == "aggregate" else None


@dataclass(frozen=True)
class Sides:
    """What a reader calls the inputs of a calculation of `steps`, each by one name in every
    sentence: its measure where no other input has that one, else its place in the last step of two
    sides. `measures` has the name of what each input measures, `None` where it has none or
    several."""

    steps: Sequence[Mapping[str, Any]]
    measures: Mapping[str, str | None]

    def called(self, name: str) -> str:
        """The input or step `name`. A step has the name of an input only where it keeps that
        input's measure (`kept_input`), and is called by its place otherwise."""
        return self._measure(name) or self._place(name)

    def pair(self, step: str, name: str) -> tuple[str, str]:
        """The side `name` of the step `step`, and the other one."""
        found = next(each for each in self.steps if each["as"] == step)
        if "of" not in found:
            return self.called(name), DATA
        places = _places(found)
        if step != self._two_sided()[-1]["as"]:
            earlier = "ratio" if found["op"] == "share" else "comparison"
            places = (
                f"{places[0]} of an earlier {earlier}",
                f"{places[1]} of an earlier {earlier}",
            )
        measures = self._measure(found["input"]), self._measure(found["of"])
        if measures[0] == measures[1]:
            measures = None, None
        named = measures[0] or places[0], measures[1] or places[1]
        return named if name == found["input"] else (named[1], named[0])

    def all_of(self, names: Collection[str]) -> tuple[str, bool]:
        """The inputs `names` in words, and whether the words are singular."""
        sides = list(dict.fromkeys(self.called(name) for name in names))
        if DATA in sides:
            return DATA, True
        return listed(sides), len(sides) == 1

    def has_measure(self, name: str) -> bool:
        """Whether the input `name` is called by its measure."""
        return self._measure(name) is not None

    def _measure(self, name: str) -> str | None:
        kept = kept_input(self.steps, name)
        measure = None if kept is None else self.measures.get(kept)
        if measure is None or list(self.measures.values()).count(measure) > 1:
            return None
        return f'"{measure}"'

    def _place(self, name: str) -> str:
        """The side of the last step of two sides that `name` is, or is a part of."""
        if not (paired := self._two_sided()):
            return DATA
        last = paired[-1]
        sides = [self._below(last[side]) for side in ("input", "of")]
        on = [place for place, below in zip(_places(last), sides, strict=True) if name in below]
        if len(on) != 1:
            # Read on both sides, or a step after them.
            return "part of the data" if on and len(self.measures) > 1 else DATA
        below = next(below for below in sides if name in below)
        return on[0] if len(below & self.measures.keys()) == 1 else f"part of {on[0]}"

    def _two_sided(self) -> list[Mapping[str, Any]]:
        return [step for step in self.steps if "of" in step]

    def _below(self, name: str) -> set[str]:
        """`name` and every step and input it reads."""
        found = next((step for step in self.steps if step["as"] == name), {})
        return {name}.union(
            *(self._below(found[side]) for side in ("input", "of") if side in found)
        )


def _places(step: Mapping[str, Any]) -> tuple[str, str]:
    """What the `input` and the `of` of the two-sided `step` are called."""
    if step["op"] == "share":
        return "the numerator", "the denominator"
    return "the first side", "the second side"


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
        f"{sentence(sides.called(params['input']))} lists group totals, such as {_members(params)}. "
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
            return f"{mine} and {other} have no figures for {them} in the same year"
        case "zero_denominator":
            return f"{other} is zero for {them} in every year that both have"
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
    asked, present, side = params["years"], params["years_present"], sides.called(params["input"])
    of = "" if side == DATA else f" of {side}"
    text = f"One value{of} is made of {_counted(asked, 'year')}"
    if present < asked:
        text += f", and only {present:,} of them {'has' if present == 1 else 'have'} figures"
    text += "."
    if count := params.get("count"):
        have = "has" if count == 1 else "have"
        text += f" {_members(params)} {have} figures for only some of the years with data."
    return text


def measures_text(params: Mapping[str, Any], *, data: str, changes: bool) -> str:
    """The figures that rest on two measures of `data`, each of which serves its own years.
    `changes` says that every one is a change from one year to another."""
    measures = params["measures"]
    of = "" if data == DATA else f" of {data}"
    both = "the two" if len({measure["label"] for measure in measures}) == 2 else "them"
    named = listed([" ".join(("on", each["label"], *_when(each))) for each in measures])
    text = f"The figures{of} rest {named}, which are different measures, so"
    if not (spans := params.get("spans", ())):
        return f"{text} a figure over years of each may mix {both}."
    shown = [f"{span['from']} to {span['to']}" for span in spans[:_NAMED_SPANS]]
    if more := params["count"] - len(shown):
        shown.append(f"{_counted(more, 'other span')} of years")
    noun, verb = ("change", "mix") if changes else ("figure", "mix")
    if len(shown) == 1:
        return f"{text} the {noun} from {shown[0]} {verb}es {both}."
    return f"{text} the {noun}s from {listed(shown)} {verb} {both}."


def _when(measure: Mapping[str, Any]) -> list[str]:
    """The years that `measure` serves, in words."""
    first, last = measure.get("from"), measure.get("to")
    if first is None:
        return [] if last is None else [f"up to {last}"]
    return [f"from {first}" if last is None else f"from {first} to {last}"]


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
    "kept_input",
    "keys_text",
    "listed",
    "measures_text",
    "parties_text",
    "sentence",
    "totals_cut_text",
    "years_text",
]
