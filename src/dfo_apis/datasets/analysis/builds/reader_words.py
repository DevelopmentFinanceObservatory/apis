"""The sentences of a calculation's warnings, for a reader who has not seen its definition.

A warning's `params` name the step and the input it is about, for the author of the definition. Its
`detail` names neither. It gives the places and donors by name, at most `NAMED` of them and the
count of the rest, and an input by what it measures (`Sides`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.run.one_year import OneYearGroup
from dfo_analysis_engine.vocabulary.time_grain import distinct_time_grains
from dfo_apis.datasets.shared_amounts import GROUP_TOTAL_REASON
from dfo_data_tools.description.text.steps_text import (
    core_contributions_text,
    without_figures_text,
)
from dfo_data_tools.materialise.vocabulary.named_members import (
    NAMED,
    UNNAMED,
    listed,
    members_text,
)

_NAMED_SPANS = 3
"""The most spans of years a sentence names."""

_NAMED_CHIEF = 3
"""The most members a sentence names of those that alter a change."""

DATA = "the data"
"""What a sentence calls an input whose measure has no name, or that needs none."""

_COLUMNS = {"provider": "donor"}
"""What a sentence calls a column whose word in a definition is not the reader's."""

_ORDINALS = ("first", "second", "third", "fourth", "fifth")


def period_word(periods: Iterable[str]) -> str:
    """What a sentence calls one of `periods`: a year, a month or a day, or a period where they are
    not all of one kind."""
    grains = distinct_time_grains(periods)
    return "period" if len(grains) > 1 else next(iter(grains), "year")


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
    several. `period` is what one period of the figures is called (`period_word`)."""

    steps: Sequence[Mapping[str, Any]]
    measures: Mapping[str, str | None]
    period: str = "year"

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
            earlier = self._earlier(found)
            places = f"{places[0]} of {earlier}", f"{places[1]} of {earlier}"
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

    def _earlier(self, step: Mapping[str, Any]) -> str:
        """The two-sided `step`, which is not the last: the first ratio where there are several."""
        ratio = step["op"] == "share"
        noun = "ratio" if ratio else "comparison"
        alike = [each["as"] for each in self._two_sided()[:-1] if (each["op"] == "share") is ratio]
        at = alike.index(step["as"])
        if len(alike) == 1 or at >= len(_ORDINALS):
            return f"an earlier {noun}"
        return f"the {_ORDINALS[at]} {noun}"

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
    if step["op"] == "compare" and step.get("operation") != "sum":
        # Which of the two the reader named first is not known here.
        return "the side subtracted from", "the side subtracted"
    return "the first side", "the second side"


def sentence(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}"


def totals_cut_text(params: Mapping[str, Any], *, sides: Sides) -> str:
    """What the read of an input left out of its group totals. A code or a year that only a group
    reports is then in no amount, and neither is it in a growth or a share of their total."""
    text = (
        f"{sentence(sides.called(params['input']))} lists group totals, such as {members_text(params)}. "
        f"They are left out, because {GROUP_TOTAL_REASON}. "
        f"That leaves out {_figures(params['rows'])} of all it holds. "
        "A total of the remaining figures can come to less than a published one."
    )
    if periods := params.get("periods_without_rows"):
        text += f" Where only group totals are given, as for some series in {_periods(periods)}, "
        text += "nothing remains."
    return text


def leave_out_text(params: Mapping[str, Any], *, period: str, before: bool = False) -> str:
    """Who a sum leaves out, or was left out `before` the step, and what of them its figures still
    hold or lack. `period` is what one of its periods is called."""
    left_out = "Left out before this step" if before else "Left out of this sum"
    text = f"{left_out}: {members_text(params)}."
    if contributors := params.get("core_contributors"):
        every = len(contributors) == len(params["members"])
        named = None if every else members_text({"members": contributors})
        text += f" {core_contributions_text(named)}"
    if absent := params.get("members_without_figures"):
        named = members_text({"members": absent})
        named_any = any(member["label"] != UNNAMED for member in absent[:NAMED])
        text += f" {without_figures_text(named, count=len(absent), named=named_any)}"
    if short := params.get("periods_without_figures"):
        text += (
            f" In {_counted(len(short), period)} {'this step' if before else 'the sum'} covers, a "
            "member left out has no figures."
        )
    return text


def parties_text(params: Mapping[str, Any]) -> str:
    """The rows of party totals, or of amounts of no single party, that a step left out."""
    rows, names = params["rows"], members_text(params)
    are = "is" if rows == 1 else "are"
    if params["kind"] == "total":
        return (
            f"{_figures(rows)} for group totals, such as {names}, {are} left out, because "
            f"{GROUP_TOTAL_REASON}."
        )
    return (
        f"{_figures(rows)} of unallocated amounts, such as {names}, {are} left out, because they "
        "belong to no single place or donor."
    )


def keys_text(
    params: Mapping[str, Any], *, sides: Sides, of_named: Sequence[tuple[str, int, int]] = ()
) -> str:
    """The members, or some of their rows, that a step left out, and why. `of_named` counts the
    series left out by the member a reader names, with how many each has. The text states it in
    place of the series where they are more than `NAMED`, or all that the members have. Where some
    member keeps a series, it counts those of each, and it is of them that it gives the reason."""
    mine, other = sides.pair(params["step"], params["input"])
    rows, count = params.get("rows"), params.get("count", 0)
    names, series = members_text(params) if count else "", 0
    whole = all(lost == held for _, lost, held in of_named)
    if of_named and (whole or count > NAMED):
        series = 0 if whole else count
        count = len(of_named)
        names = listed(
            [
                name if whole else f"{name}, for {_of_series(lost, held)},"
                for name, lost, held in of_named
            ]
        ).replace(",,", ",")
    if rows is None:
        what, size = names or f"A figure of {mine}", max(count, 1)
    else:
        what, size = _figures(rows), rows
        if mine != DATA:
            what += f" of {mine}"
        if names:
            what += f" for {names}"
    are = "is" if size == 1 else "are"
    ranked = any(step["as"] == params["step"] and step["op"] == "rank" for step in sides.steps)
    why = _why(
        params["kind"],
        mine=mine,
        other=other,
        one=size == 1,
        period=sides.period,
        ranked=ranked,
        series=series,
    )
    return f"{what} {are} left out, because {why}."


def _of_series(lost: int, held: int) -> str:
    """How many of the `held` series of a member are left out, in words."""
    if lost < held:
        return f"{lost:,} of {held:,} series"
    return "its only series" if held == 1 else f"all {held:,} series"


def _why(
    kind: str, *, mine: str, other: str, one: bool, period: str, ranked: bool, series: int
) -> str:
    them, they, have = ("it", "it", "has") if one else ("them", "they", "have")
    match kind:
        case "unmatched":
            return f"{other} has no figure for {them}"
        case "period_unmatched":
            return f"{mine} and {other} have no figures for {them} in the same {period}"
        case "zero_denominator":
            return f"{other} is zero for {them} in every {period} that both have"
        case "some_periods_unmatched":
            return f"{other} has no figure for the same {period}s"
        case "some_zero_denominators":
            return f"{other} is zero in those {period}s"
        case "first_year_missing":
            return f"{they} {have} no figure for the first {period}"
        case "last_year_missing":
            return f"{they} {have} no figure for the last {period}"
        case "no_rate":
            return (
                f"no change can be stated for {them}, as where a figure is zero or the figures "
                "change sign"
            )
        case "no_figure_in_period":
            read = f"{period}s ranked" if ranked else f"{period} kept"
            if series:
                they, have = "those series", "have"
            return f"{they} {have} no figure for the {read}"
        case "unit_missing":
            return f"{they} {'states' if one else 'state'} no unit, and other figures do"
        case "level_unknown":
            whose = "its" if one else "their"
            return f"{whose} level of place, such as country or state, is not known"
        case "class_unknown":
            whose, are = ("its", "is") if one else ("their", "are")
            return f"{whose} class or type {are} not known"
    raise ValueError(f"no words for the kind {kind}")


def made_of_years(steps: Sequence[Mapping[str, Any]], name: str) -> str:
    """What a sentence calls the figure that the step `name` of `steps` makes of several years."""
    operation = next((each.get("operation") for each in steps if each["as"] == name), None)
    return {"min": "lowest value", "sum": "total"}.get(operation or "", "average")


def years_text(params: Mapping[str, Any], *, sides: Sides, again: bool = False) -> str:
    """A value made of several years, some of which have no figure, or count as zero. Where an
    earlier sentence says that they count as zero (`again`), it names the members alone."""
    asked, present, side = params["years"], params["years_present"], sides.called(params["input"])
    of = "" if side == DATA else f" of {side}"
    if (year := params.get("zero_year")) is not None:
        text = f"The change{of} counts" if asked > 1 else f"The figures{of} count"
        text += f" {year} as zero"
        if not params.get("count"):
            return f"{text}, a year with no recorded aid."
        have = "has" if params["count"] == 1 else "have"
        return f"{text} for {members_text(params)}, which {have} no recorded aid in that year."
    if params.get("counted_as_zero"):
        made = made_of_years(sides.steps, params["step"])
        text = f"The {made}{of} counts a year with no recorded aid as zero."
        if not params.get("count"):
            return text
        have = "has" if params["count"] == 1 else "have"
        named = f"{members_text(params)} {have} no recorded aid in some of the years."
        return named if again else f"{text} {named}"
    text = f"One value{of} is made of {_counted(asked, 'year')}"
    if present < asked:
        text += f", and only {present:,} of them {'has' if present == 1 else 'have'} figures"
    text += "."
    if count := params.get("count"):
        have = "has" if count == 1 else "have"
        text += f" {members_text(params)} {have} figures for only some of the years with data."
    return text


def change_altered_text(
    params: Mapping[str, Any],
    *,
    role: str,
    group: OneYearGroup | None,
    entities: Sequence[str],
    compared: int,
    more: bool,
) -> str:
    """Changes of a total that members with a figure in one of its two years alone alter. `role` is
    the column of those members. A change stated alone is that of `group`, for `entities`, and the
    text then gives it without them. Otherwise the text counts the changes, of the `compared` ones,
    at least so many where there can be `more`."""
    noun = _COLUMNS.get(role, role)
    start, end = params["from"], params["to"]
    if group is None:
        count = params["changes"]
        names = listed([member["label"] for member in params["members"][:_NAMED_CHIEF]])
        return (
            f"{'At least ' if more else ''}{count:,} of {compared:,} changes from {start} to {end} "
            f"rest in part on {noun}s with a figure for only one of the two years, such as {names}."
        )
    lacking = [
        (lacked, only.count, [m["label"] for m in params["members"] if m["lacks"] == lacked])
        for lacked, only in ((end, group.start_only), (start, group.end_only))
        if only.count
    ]
    parts = []
    for year, count, names in lacking:
        who = listed(names[: _NAMED_CHIEF + 1 - len(lacking)], total=count)
        parts.append(f"{who} {'has' if count == 1 else 'have'} no figure for {year}")
    whole = f"The total for {listed(entities)}" if entities else "The total"
    text = f"{whole} does not cover the same {noun}s in {start} and {end}: {' and '.join(parts)}."
    totals = (group.value_start, group.value_end)
    kept = (totals[0] - group.start_only.amount, totals[1] - group.end_only.amount)
    if all(abs(left) <= 1e-9 * abs(total) for left, total in zip(kept, totals, strict=True)):
        return f"{text} No {noun} has a figure for both years."
    if min(*totals, *kept) <= 0:
        return text
    return (
        f"{text} It changes by {_rate(*totals)}, and by "
        f"{_rate(*kept)} over the {noun}s with a figure for both years."
    )


def _rate(start: float, end: float) -> str:
    return f"{(end - start) / start:+,.1%}"


def cells_text(
    params: Mapping[str, Any], *, sides: Sides, columns: Sequence[str], years: bool
) -> str:
    """A step whose rows have few of the combinations of `columns`, and of its years if `years`."""
    present, side = params["present"], sides.called(params["input"])
    words = [_COLUMNS.get(word, word.replace("_", " ")) for word in columns]
    text = (
        f"Only {present:,} of {params['expected']:,} combinations of "
        f"{listed([*words, *([sides.period] if years else [])])} "
        f"{'has' if present == 1 else 'have'} a figure"
    )
    return f"{text}." if side == DATA else f"{text} in {side}."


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
    "cells_text",
    "change_altered_text",
    "kept_input",
    "keys_text",
    "leave_out_text",
    "listed",
    "made_of_years",
    "measures_text",
    "parties_text",
    "period_word",
    "sentence",
    "totals_cut_text",
    "years_text",
]
