"""``request``: the window and unit the answer's datasets ask for.

Reads ``window.{kind,from,to}`` and ``unit`` in the stored definition of each dataset the part
names, comparing only the unit fields the case sets. ``unit: none`` asserts no conversion
request, which a definition states by omitting ``unit``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.stores.specs.definition import ROLES
from search.eval.cases import StatusExpect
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


@register_part("request")
def request(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Every named dataset's definition records the expected window and unit request."""
    if block.window is None and block.unit is None:
        return NA
    return _native_request(block, part, ctx)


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
                        want["currency"] = {"role": ROLES.get(currency["role"], currency["role"])}
                    got = {name: unit.get(name) for name in want} if unit is not None else None
                    checks.append(
                        PASS if got == want else fail(f"unit: got {got}, expected {want}")
                    )
            results.append(all_of(checks))
    except READ_ERRORS as exc:
        return infra_error(f"request: dataset read failed: {exc}")
    return all_of(results)
