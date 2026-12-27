"""``request``: the window and unit the answer's identity records.

Reads ``definition.identity.requested_window.{kind,start_year,end_year}`` and
``definition.identity.facets.unit.request``, comparing only the unit fields the case sets.
``unit: none`` asserts no conversion request, which the wire shows by omitting the unit
facet, or the whole facets map.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import ExpectedUnit, StatusExpect, Window
from search.eval.checks.answers import Answer, over_answers
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    PartView,
    Result,
    ScoreContext,
    all_of,
    fail,
    infra_error,
    register_part,
    unverifiable,
)
from search.eval.checks.native import dataset_ids


def _window(expected: Window, answer: Answer, ctx: ScoreContext) -> Result:
    got = tuple(
        answer.identity(f"requested_window.{name}", ctx)
        for name in ("kind", "start_year", "end_year")
    )
    want = (expected.kind, expected.start, expected.end)
    return PASS if got == want else fail(f"window: got {got}, expected {want}")


def _unit(expected: ExpectedUnit | str, answer: Answer, ctx: ScoreContext) -> Result:
    request = answer.identity("facets.unit.request", ctx)
    if isinstance(expected, str):
        return PASS if request is None else fail(f"unit: got {request}, expected none")
    want = expected.model_dump(mode="json", include=expected.model_fields_set)
    got = {name: request.get(name) for name in want} if request is not None else None
    return PASS if got == want else fail(f"unit: got {request}, expected {want}")


def match_request(block: StatusExpect, answer: Answer, ctx: ScoreContext) -> Result:
    return all_of(
        [
            _window(block.window, answer, ctx) if block.window is not None else NA,
            _unit(block.unit, answer, ctx) if block.unit is not None else NA,
        ]
    )


@register_part("request")
def request(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer's identity records the expected window and unit request."""
    if block.window is None and block.unit is None:
        return NA
    if ctx.api_version == 2:
        return _native_request(block, part, ctx)
    return over_answers(part, ctx, lambda answer: match_request(block, answer, ctx), reading=False)


def _native_request(block: StatusExpect, part: PartView, ctx: ScoreContext) -> Result:
    ids = dataset_ids(part)
    if ctx.datasets is None or ids is None:
        return unverifiable("request: dataset definitions are unavailable or incomplete")
    results = []
    try:
        for dataset_id in ids:
            dataset = ctx.datasets(dataset_id)
            definition = dataset.get("definition")
            if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
                results.append(unverifiable("request: base definition is unavailable"))
                continue
            checks = []
            if block.window is not None:
                window = definition.get("window", {"kind": "all"})
                if not isinstance(window, Mapping):
                    checks.append(unverifiable("request: invalid window"))
                else:
                    got = (window.get("kind"), window.get("from"), window.get("to"))
                    want = (block.window.kind, block.window.start, block.window.end)
                    checks.append(
                        PASS if got == want else fail(f"window: got {got}, expected {want}")
                    )
            if block.unit is not None:
                unit = definition.get("unit")
                if isinstance(block.unit, str):
                    checks.append(
                        PASS if unit is None else fail(f"unit: got {unit}, expected none")
                    )
                elif unit is not None and not isinstance(unit, Mapping):
                    checks.append(unverifiable("request: invalid conversion unit"))
                else:
                    want = block.unit.model_dump(mode="json", include=block.unit.model_fields_set)
                    currency = want.get("currency")
                    if isinstance(currency, Mapping) and "role" in currency:
                        roles = {
                            "observationAbout": "place",
                            "origin": "provider",
                            "destination": "recipient",
                        }
                        want["currency"] = {"role": roles.get(currency["role"], currency["role"])}
                    got = {name: unit.get(name) for name in want} if unit is not None else None
                    checks.append(
                        PASS if got == want else fail(f"unit: got {got}, expected {want}")
                    )
            results.append(all_of(checks))
    except READ_ERRORS as exc:
        return infra_error(f"request: dataset read failed: {exc}")
    return all_of(results)
