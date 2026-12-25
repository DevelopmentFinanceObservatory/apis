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
from dfo_apis.datasets.wire.warnings import UNIT_CONVERSION_UNAVAILABLE
from dfo_data_tools.description.text.blocks import CAVEATS_MAX

_UNIT = "about.unit"
_SELECT = "select"
_RETRIEVE = "retrieve"
# The operations whose step states no `kept`, since they count nothing.
_COUNTS_NOTHING = frozenset({_RETRIEVE, SUM_VARIABLES_OP})
# What a step made from a definition alone does not know.
_COUNTED = ("kept", "left_out", "unit")
_CAVEATS = "caveats."


def beside_rows(
    description: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, calculation: bool
) -> dict[str, Any]:
    """`description` in the words of the `rows` the card draws, with what it lacks in `gaps`.

    Its unit is the one that the rows state (`_unit_of_rows`), and so is that of the last step of a
    `calculation`, which made them. Rows in several units leave it unknown. A step that nobody
    counted has gaps for its counts, and the dataset such a step reads has one for how many
    variables were summed."""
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
        if calculation and (last := _step_in(steps or (), unit)) is not None:
            steps = [
                {**step, "unit": about["unit"]} if step["id"] == last else step for step in steps
            ]
            gaps = [gap for gap in gaps if not gap.startswith(f"steps.{last}.unit.")]
    if description["freshness"].get("partial_periods", ()) is None:
        gaps.append("freshness.partial_periods")
    if calculation:
        gaps += _uncounted(steps or ())
    return {**description, "about": about, "steps": steps, "gaps": list(dict.fromkeys(gaps))}


def _unit_of_rows(unit: Mapping[str, Any], label: str) -> tuple[Mapping[str, Any], set[str]]:
    """`unit` in the words of `label`, the one unit label of the rows, and the gaps that those words
    fill. A quotient has the words of each side, or, where its sides are in one unit (`RATIO`), that
    unit on both. One whose label names no side keeps its own words."""
    if "numerator" not in unit:
        return {**unit, "label": label}, {f"{_UNIT}.label"}
    named = {f"{_UNIT}.numerator.label", f"{_UNIT}.denominator.label"}
    if label == RATIO:
        same = dict.fromkeys(("numerator", "denominator"), unit["numerator"])
        return same, {f"{_UNIT}.denominator.label"}
    if PER not in label:
        return unit, set()
    numerator, denominator = label.split(PER, 1)
    return {
        "numerator": {**unit["numerator"], "label": numerator},
        "denominator": {**unit["denominator"], "label": denominator},
    }, named


def _step_in(steps: Sequence[Mapping[str, Any]], unit: Mapping[str, Any]) -> str | None:
    """The id of the last of `steps` before the card's, which made its rows, where that is in
    `unit`, whatever words either has."""
    made = [step for step in steps if step["op"] != _SELECT]
    if not made or _wordless(made[-1].get("unit")) != _wordless(unit):
        return None
    return cast(str, made[-1]["id"])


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
    warning states it: its `code` as the `kind`, its `detail` as the `text`, and once. A warning that
    the figures are not in the unit they are labelled with is the first caveat, since the
    description names that unit and the version's record does not know the warning. `trace` is what
    the version's manifest records of its build."""
    details = {warning["code"]: warning["detail"] for warning in warnings}
    ops = {step["id"]: step["op"] for step in description["steps"] or ()}
    wrong_unit = [
        warning["detail"] for warning in warnings if warning["code"] == UNIT_CONVERSION_UNAVAILABLE
    ]
    caveats: list[Mapping[str, Any]] = [
        {"kind": UNIT_CONVERSION_UNAVAILABLE, "text": text} for text in dict.fromkeys(wrong_unit)
    ]
    placed: dict[str, int] = {}
    for index, caveat in enumerate(description["caveats"]):
        if len(caveats) == CAVEATS_MAX:
            break
        code = _repeated(caveat, details, ops=ops, trace=trace)
        if code is None:
            placed[f"{_CAVEATS}{index}."] = len(caveats)
            caveats.append(caveat)
        elif not any(each["kind"] == code for each in caveats):
            caveats.append({"kind": code, "text": details[code]})
    gaps = [
        gap if held is None else f"{_CAVEATS}{placed[held]}.{gap.removeprefix(held)}"
        for gap in description["gaps"]
        for held in [next((at for at in placed if gap.startswith(at)), None)]
        if held is not None or not gap.startswith(_CAVEATS)
    ]
    return {**description, "caveats": caveats, "gaps": gaps}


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
