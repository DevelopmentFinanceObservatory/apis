"""What `/v2` settles in the description of a card once its rows and its component's warnings are
known, so that the card says each thing once and in one wording."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, cast

from dfo_apis.datasets.versions.manifests.description_facts import (
    CONVERSION_GAP_CODES,
    CONVERT_OP,
    SUM_VARIABLES_OP,
    WARNING_DESTINATIONS,
)
from dfo_apis.datasets.wire.warnings import UNIT_CONVERSION_UNAVAILABLE
from dfo_data_tools.description.text.blocks import CAVEATS_MAX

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

    Its unit has the label the rows state, which names their prices, where they have one unit. The
    parts of a composed unit keep their own words. A step of a `calculation` that nobody counted has gaps for its
    counts, and the dataset such a step reads has one for how many variables were summed."""
    about, gaps = dict(description["about"]), list(description["gaps"])
    unit = about.get("unit")
    labels = {row.get("unit_label") for row in rows}
    label = labels.pop() if len(labels) == 1 else None
    if unit is not None and "ref" in unit and label:
        about["unit"] = {**unit, "label": label}
        gaps = [gap for gap in gaps if gap != "about.unit.label"]
    if description["freshness"].get("partial_periods", ()) is None:
        gaps.append("freshness.partial_periods")
    if calculation:
        gaps += _uncounted(description["steps"] or ())
    return {**description, "about": about, "gaps": list(dict.fromkeys(gaps))}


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
