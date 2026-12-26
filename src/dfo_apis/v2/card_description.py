"""What `/v2` settles in the description of a card once its rows and its component's warnings are
known, so that the card says each thing once and in one wording."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, cast

from dfo_apis.datasets.serving.builds.native_units import PER, RATIO
from dfo_apis.datasets.versions.manifests.description_facts import (
    CONVERSION_GAP_CODES,
    CONVERT_OP,
    SUM_VARIABLES_OP,
    WARNING_DESTINATIONS,
)
from dfo_apis.datasets.wire.warnings import UNIT_NOT_AS_STATED_CODES
from dfo_apis.v2.contract import caveat_severity
from dfo_data_tools.description.text.blocks import CAVEATS_MAX
from dfo_data_tools.description.text.steps_text import BOTH_REPORT, SKIPS_ABSENT, singular_label

_UNIT = "about.unit"
_SIDES = ("numerator", "denominator")
_SELECT = "select"
_JOIN = "join"
_QUOTIENT = "quotient"
_RETRIEVE = "retrieve"
_AGGREGATE = "aggregate"
_SHARE = "share"
# The operations whose step states no `kept`, since they count nothing.
_COUNTS_NOTHING = frozenset({_RETRIEVE, SUM_VARIABLES_OP})
# What a step made from a definition alone does not know.
_COUNTED = ("kept", "left_out", "unit")
_CAVEATS = "caveats."


def beside_rows(
    description: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, calculation: bool
) -> dict[str, Any]:
    """`description` in the words of the `rows` the card draws, with what it lacks in `gaps`.

    Its unit is the one that the rows state (`_unit_of_rows`), and the steps of a
    `calculation` that its figures came through name it alike (`_step_units`). Rows in several units
    leave the card's unknown. Each caveat has the severity of its kind (`caveat_severity`). A step
    that nobody counted has gaps for its counts, and the dataset such a step reads has one for how
    many variables were summed."""
    about, gaps = dict(description["about"]), list(description["gaps"])
    steps = description["steps"]
    unit = about.get("unit")
    labels = {row.get("unit_label") for row in rows}
    if len(labels) > 1:
        about["unit"] = None
        gaps = [gap for gap in gaps if not gap.startswith(_UNIT)]
        gaps.append(_UNIT)
    elif unit is not None and (label := next(iter(labels), None)):
        about["unit"], named = _unit_of_rows(unit, label)
        gaps = [gap for gap in gaps if gap not in named]
        if calculation and named:
            units = _step_units(steps or (), unit, about["unit"])
            steps = [
                {**step, "unit": units[step["id"]]} if step["id"] in units else step
                for step in steps or ()
            ]
            filled = tuple(f"steps.{step_id}.unit." for step_id in units)
            gaps = [gap for gap in gaps if not gap.startswith(filled)]
    caveats = [
        {**caveat, "severity": caveat_severity(caveat["kind"])} for caveat in description["caveats"]
    ]
    if description["freshness"].get("partial_periods", ()) is None:
        gaps.append("freshness.partial_periods")
    if calculation:
        gaps += _uncounted(steps or ())
    return {
        **description,
        "about": about,
        "steps": steps,
        "caveats": caveats,
        "gaps": list(dict.fromkeys(gaps)),
    }


def _unit_of_rows(unit: Mapping[str, Any], label: str) -> tuple[Mapping[str, Any], set[str]]:
    """`unit` in the words of `label`, the one unit label of the rows, and the gaps that those words
    fill. A quotient has the words of each side, or, where its sides are in one unit (`RATIO`), that
    unit on both. One whose label does not tell its sides apart (`_sides_of`) keeps its own words."""
    if "numerator" not in unit:
        return _named(unit, label), {f"{_UNIT}.label"}
    if label == RATIO:
        same = dict.fromkeys(_SIDES, unit["numerator"])
        return same, {f"{_UNIT}.denominator.label"}
    if (words := _sides_of(label, unit)) is None:
        return unit, set()
    return (
        {side: _named(unit[side], said) for side, said in zip(_SIDES, words, strict=True)},
        {f"{_UNIT}.{side}.label" for side in _SIDES},
    )


def _named(unit: Mapping[str, Any], label: str) -> dict[str, Any]:
    """`unit` under `label`, which is today's name of it."""
    return {name: each for name, each in unit.items() if name != "at_mint"} | {"label": label}


def _sides_of(label: str, unit: Mapping[str, Any]) -> tuple[str, str] | None:
    """The words of the numerator and of the denominator in `label`, the label of the quotient
    `unit`. A side can have `PER` in its own name, so where `label` has several, the name that
    `unit` has for one of its sides tells which stands between them. `None` where neither does."""
    parts = label.split(PER)
    cuts = [(PER.join(parts[:at]), PER.join(parts[at:])) for at in range(1, len(parts))]
    if len(cuts) < 2:
        return next(iter(cuts), None)
    over, under = (unit[side].get("label") or "" for side in _SIDES)
    known = [cut for cut in cuts if cut[1] in (under, singular_label(under))]
    return next(iter(known or [cut for cut in cuts if cut[0] == over]), None)


def _step_units(
    steps: Sequence[Mapping[str, Any]], unit: Mapping[str, Any], stated: Mapping[str, Any]
) -> dict[str, Mapping[str, Any]]:
    """The unit, by the step's id, of each of `steps` that the card's figures in `unit` came
    through, in the words of `stated`, which is `unit` as the card names it.

    Two measures can be in one unit by its ref and in two by their names, such as aid in US dollars
    and an income in purchasing-power ones. So the words go back from the last step through steps
    of one input, and to each side of a quotient in the words of that side. They stop at a
    conversion and at any other step of several inputs. A join, and what reads it, can have both
    measures, so those keep their own words, and so does a step that two names reach."""
    by_id = {step["id"]: step for step in steps if step["op"] != _SELECT}
    if not by_id:
        return {}
    units: dict[str, Mapping[str, Any]] = {}
    apart: set[str] = set()
    ends: list[tuple[Any, Mapping[str, Any], Mapping[str, Any]]] = [
        (next(reversed(by_id)), unit, stated)
    ]
    while ends:
        at, own, said = ends.pop()
        chain: list[str] = []
        while (step := by_id.get(at)) and _wordless(step.get("unit")) == _wordless(own):
            if step["op"] == _JOIN:
                chain = []
                break
            chain.append(at)
            if step["op"] == _QUOTIENT and "numerator" in own:
                ends += [
                    (step["inputs"].get(side), own[side], said[side])
                    for side in _SIDES
                    if _wordless(own[side]) == _wordless(said[side])
                ]
                break
            at = None if step["op"] == CONVERT_OP else step.get("input")
            if not isinstance(at, str):
                break
        for each in chain:
            if units.setdefault(each, said) != said:
                apart.add(each)
    return {step_id: named for step_id, named in units.items() if step_id not in apart}


def _wordless(unit: Any) -> Any:
    if not isinstance(unit, Mapping):
        return unit
    return {
        name: _wordless(each) for name, each in unit.items() if name not in {"label", "at_mint"}
    }


def _uncounted(steps: Sequence[Mapping[str, Any]]) -> Iterator[str]:
    by_id = {step["id"]: step for step in steps}
    for step in steps:
        if step["op"] in _COUNTS_NOTHING or "kept" in step:
            continue
        yield from (f"steps.{step['id']}.{name}" for name in _COUNTED if name not in step)
        for read in (step.get("input"), *step.get("inputs", {}).values()):
            if isinstance(read, str) and by_id[read]["op"] == _RETRIEVE:
                yield f"steps.{read}.summed"


def beside_warnings(
    description: Mapping[str, Any],
    warnings: Sequence[Mapping[str, Any]],
    *,
    trace: Mapping[str, Any],
) -> Mapping[str, Any]:
    """`description` with each caveat that repeats one of the component's `warnings` as that
    warning states it: its `code` as the `kind`, its `detail` as the `text`, its `severity`, and
    once. A warning that the figures are not in the unit stated for them (`UNIT_NOT_AS_STATED_CODES`)
    is the first caveat, since the description names that unit and the version's record does not know the
    warning. Where a warning says that a year without a figure counts as zero, no step says that it
    skips absent values, and where that year counts in an average or a total, no share or quotient
    says that both of its sides report. `trace` is what the version's manifest records of its build."""
    details = {warning["code"]: warning["detail"] for warning in warnings}
    ops = {step["id"]: step["op"] for step in description["steps"] or ()}
    severities = {warning["code"]: warning["severity"] for warning in warnings}

    def stated(code: str, text: str) -> Mapping[str, Any]:
        return {"kind": code, "text": text, "severity": severities[code]}

    wrong_unit = {
        warning["detail"]: warning["code"]
        for warning in warnings
        if warning["code"] in UNIT_NOT_AS_STATED_CODES
    }
    caveats = [stated(code, text) for text, code in wrong_unit.items()]
    placed: dict[str, int] = {}
    for index, caveat in enumerate(description["caveats"]):
        if len(caveats) == CAVEATS_MAX:
            break
        code = _repeated(caveat, details, ops=ops, trace=trace)
        if code is None:
            placed[f"{_CAVEATS}{index}."] = len(caveats)
            caveats.append(caveat)
        elif not any(each["kind"] == code for each in caveats):
            caveats.append(stated(code, details[code]))
    gaps = [
        gap if held is None else f"{_CAVEATS}{placed[held]}.{gap.removeprefix(held)}"
        for gap in description["gaps"]
        for held in [next((at for at in placed if gap.startswith(at)), None)]
        if held is not None or not gap.startswith(_CAVEATS)
    ]
    steps = description["steps"]
    at_zero = [
        params
        for each in warnings
        if (params := each.get("params") or {}) and params.get("counted_as_zero")
    ]
    if steps and at_zero:
        untrue = {_AGGREGATE: SKIPS_ABSENT}
        if any("zero_year" not in params for params in at_zero):
            untrue |= {_SHARE: BOTH_REPORT, _QUOTIENT: BOTH_REPORT}
        steps = [
            {**step, "text": step["text"].replace(untrue[step["op"]], "", 1)}
            if step["op"] in untrue
            else step
            for step in steps
        ]
    return {**description, "steps": steps, "caveats": caveats, "gaps": gaps}


def _repeated(
    caveat: Mapping[str, Any],
    details: Mapping[str, str],
    *,
    ops: Mapping[str, str],
    trace: Mapping[str, Any],
) -> str | None:
    """The code of the warning that `caveat` repeats, `None` where there is none."""
    kind = caveat["kind"]
    if kind in details:
        return kind
    codes = [
        code
        for code in details
        if (route := WARNING_DESTINATIONS.get(code)) and route.member == f"{_CAVEATS}{kind}"
    ]
    if kind != "coverage_gap":
        return next(iter(codes), None)
    if (step := caveat.get("step")) is not None:
        if ops.get(step) != CONVERT_OP:
            return None
        return next((code for code in CONVERSION_GAP_CODES if code in details), None)
    places = {ref["ref"] for ref in caveat.get("entities", ())}
    for gap in _gaps(trace, "origin_gaps"):
        if gap.get("code") in codes and places <= _places(gap):
            return cast(str, gap["code"])
    if any(places <= _places(gap) for gap in _gaps(trace, "coverage_gaps")):
        return None
    return next(iter(codes), None)


def _gaps(trace: Mapping[str, Any], member: str) -> Sequence[Mapping[str, Any]]:
    return trace.get(member) or ()


def _places(gap: Mapping[str, Any]) -> set[str]:
    return {ref.removeprefix("dcid:") for ref in gap["entities"]}


__all__ = ["beside_rows", "beside_warnings"]
