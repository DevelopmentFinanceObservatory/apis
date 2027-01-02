"""`operations`: the part's operations, echoed in order or met by what the answer shows.

A reader that echoes none, such as the parser, passes when each is met another way. Any verb without
another way must be echoed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from dfo_spec_kit.identity import IdentityError

from dfo_apis.stores.specs.definition import ENGINE_ROLES, PARTIES
from search.eval.cases import ExpectedOperation, StatusExpect
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    all_of,
    fail,
    infra_error,
    register_part,
    unverifiable,
)
from search.eval.checks.native import base_definitions, open_slot, slot_bindings

_FIELDS = ("verb", "over", "target_year")
_LISTED = frozenset({"origin", "destination", "place"})
_STUDIO_MODES = frozenset({"offer", "auto"})


def _matches(got: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    return all(got[field] == value for field, value in want.items() if field in _FIELDS)


@register_part("operations")
def operations(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    if block.operations is None and block.open_roles is None:
        return NA
    return _native_operations(block, part, response, ctx)


def _native_operations(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    try:
        results = []
        if block.operations is not None:
            results.append(_native_steps(block.operations, part, response, ctx))
        if block.open_roles is not None:
            results.append(_native_open_roles(block.open_roles, part, ctx))
        return all_of(results)
    except READ_ERRORS as exc:
        return infra_error(f"operations: dataset read failed: {exc}")


def _native_steps(
    expected: Sequence[ExpectedOperation],
    part: PartView,
    response: Mapping[str, Any],
    ctx: ScoreContext,
) -> Result:
    if not ctx.schema.has("parts[].steps"):
        return unverifiable("native answer schema does not declare steps")
    steps = part.body.get("steps", [])
    if not isinstance(steps, list) or not all(isinstance(step, Mapping) for step in steps):
        return fail("invalid native steps")
    got = [
        {"verb": step.get("verb"), "over": step.get("over"), "target_year": step.get("period")}
        for step in steps
    ]
    want = [op.model_dump(include={"verb"} | op.model_fields_set) for op in expected]
    unexpected = [g for g in got if not any(_matches(g, w) for w in want)]
    if unexpected:
        return fail(f"unexpected operations: {unexpected}")
    return all_of(_native_met(w, got, part, response, ctx) for w in want) if want else PASS


def _native_met(
    want: Mapping[str, Any],
    echoed: Sequence[Mapping[str, Any]],
    part: PartView,
    response: Mapping[str, Any],
    ctx: ScoreContext,
) -> Result:
    verb, over, dimension = want["verb"], want.get("over"), want.get("dimension")
    absent = fail(f"operations: got {list(echoed)}, expected {dict(want)}")
    leaves_open = NA if dimension is None else _native_leaves_open(dimension, part, ctx)
    if any(_matches(step, want) for step in echoed):
        return PASS if dimension is None else leaves_open
    if verb == "rank" and over != "category":
        met = _native_lists({over} if over is not None else _LISTED, part, ctx)
        return absent if met.verdict == Verdict.FAIL else met
    if (verb == "rank" and dimension is None) or verb not in {
        "rank",
        "growth",
        "explain",
        "report",
    }:
        return absent
    if not ctx.schema.has("route.mode"):
        return unverifiable("native answer schema does not declare a route")
    route = response.get("route")
    mode = route.get("mode") if isinstance(route, Mapping) else None
    if verb == "rank":
        return leaves_open if mode in _STUDIO_MODES else absent
    if mode == "auto":
        return PASS
    return _native_spans_years(part, ctx) if verb == "growth" and mode == "offer" else absent


def _native_leaves_open(dimension: str, part: PartView, ctx: ScoreContext) -> Result:
    definitions = base_definitions(part, ctx)
    if isinstance(definitions, Result):
        return definitions.at("operation dimension")
    results = []
    for definition in definitions:
        try:
            results.append(open_slot(dimension, definition, slot_bindings(definition)))
        except IdentityError as exc:
            results.append(unverifiable(f"the definition's slots are unreadable: {exc}"))
    return all_of(results).at("operation dimension")


def _native_lists(axes: AbstractSet[str], part: PartView, ctx: ScoreContext) -> Result:
    definitions = base_definitions(part, ctx)
    if isinstance(definitions, Result):
        return definitions.at("rank")
    names = part.body.get("names")
    members = {
        (name.get("kind"), name.get("node"))
        for name in (names if isinstance(names, list) else ())
        if isinstance(name, Mapping) and name.get("member_of")
    }
    for definition in definitions:
        listed = {ENGINE_ROLES.get(role, role) for role in definition.get("open_roles", ())} | {
            ENGINE_ROLES.get(role, role)
            for role, refs in definition.get("roles", {}).items()
            if any((role, ref) in members for ref in refs)
        }
        if not {"place" if axis == "observationAbout" else axis for axis in listed} & axes:
            return fail(f"rank: the answer lists {sorted(listed)}, expected one of {sorted(axes)}")
    return PASS


def _native_spans_years(part: PartView, ctx: ScoreContext) -> Result:
    definitions = base_definitions(part, ctx)
    if isinstance(definitions, Result):
        return definitions.at("growth")
    for definition in definitions:
        window = definition.get("window", {"kind": "all"})
        if not isinstance(window, Mapping):
            return unverifiable("growth: invalid window")
        kind = window.get("kind")
        if kind == "all":
            continue
        if kind == "range":
            start, end = window.get("from"), window.get("to")
            if any(value is not None and type(value) is not int for value in (start, end)):
                return unverifiable("growth: invalid window bounds")
            if start is None or end is None or start < end:
                continue
        elif kind != "latest":
            return unverifiable("growth: unknown window kind")
        return fail("growth: the offered dataset does not span multiple years")
    return PASS


def _native_open_roles(expected: Sequence[str], part: PartView, ctx: ScoreContext) -> Result:
    definitions = base_definitions(part, ctx)
    if isinstance(definitions, Result):
        return definitions.at("open roles")
    want = set(expected)
    for definition in definitions:
        opened = definition.get("open_roles", [])
        if not isinstance(opened, list) or not all(
            isinstance(role, str) and role in PARTIES for role in opened
        ):
            return unverifiable("open roles: invalid native roles")
        got = {ENGINE_ROLES[role] for role in opened}
        if got != want:
            return fail(f"open_roles: got {sorted(got)}, expected {sorted(want)}")
    return PASS
