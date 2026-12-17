"""``operations``: the part's operations, echoed or carried by the answer.

Reads ``parts[].operations[].{verb,over,target_year}``, ``route.mode`` and, on each answer,
``definition.identity.{open_roles,slots}`` and ``resolved.entity_groups``.

The part passes when its echoed operations match the expected ones in order: each
asserts its verb, and its ``over`` and ``target_year`` when the case sets them. The
``phrase`` an operation echoes is wording and is ignored.

A reader that echoes no operations, such as the parser, passes when every expected
operation is met another way and every echoed one is expected:

- ``rank`` is met when every answer lists the axis it runs over. An answer lists origin or
  destination when its identity opens that role or reads an entity there as its members,
  place when it reads the subject entity as its members, and category when it leaves a
  slot unbound. A rank with no ``over`` is met by any of these.
- ``growth``, ``explain`` and ``report`` are met by a Studio route, ``offer`` or ``auto``,
  since Studio carries the analysis. The case must ask for routing (``studio_routing``).
- Any other verb, such as ``forecast``, must be echoed.

``[]`` asserts no echoed operation and no answer listing origin or destination.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import ExpectedOperation, StatusExpect
from search.eval.checks.answers import Answer, answers
from search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    fail,
    read_path,
    register_part,
)

_FIELDS = ("verb", "over", "target_year")
_SIDES = frozenset({"origin", "destination"})
_LISTED = frozenset({"origin", "destination", "place", "category"})
# The verbs whose analysis a Studio route hands to Studio.
_STUDIO_VERBS = frozenset({"growth", "explain", "report"})
_STUDIO_MODES = frozenset({"offer", "auto"})


def listed_axes(answer: Answer, ctx: ScoreContext) -> frozenset[str]:
    """The axes `answer` gives one value per member on: its open roles, the roles whose
    entities it reads as a group's members (``observationAbout`` as place), and category
    when it leaves a slot unbound."""
    axes: set[str] = set(answer.identity("open_roles", ctx) or ())
    if answer.is_spec:
        groups = answer.read("resolved.entity_groups", ctx) or {}
        axes |= {"place" if role == "observationAbout" else role for role in groups}
    slots = answer.identity("slots", ctx) or ()
    if any((slot.get("binding") or {}).get("state") == "unbound" for slot in slots):
        axes.add("category")
    return frozenset(axes)


def _matches(got: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    return all(got[field] == value for field, value in want.items())


def _met(
    want: Mapping[str, Any],
    echoed: list[dict[str, Any]],
    listed: list[frozenset[str]],
    route: object,
) -> bool:
    if any(_matches(got, want) for got in echoed):
        return True
    verb = want["verb"]
    if verb == "rank":
        axes = {want["over"]} if "over" in want else _LISTED
        return bool(listed) and all(axes & found for found in listed)
    if verb in _STUDIO_VERBS:
        return route in _STUDIO_MODES
    return False


@register_part("operations")
def operations(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The part includes the expected operations, echoed in order or met another way."""
    expected: list[ExpectedOperation] | None = block.operations
    if expected is None:
        return NA
    at = f"{PartView.path}.operations[]"
    ops = read_path(part.body, "operations", ctx, at=PartView.path) or []
    got = [{f: read_path(op, f, ctx, at=at) for f in _FIELDS} for op in ops]
    want = [
        op.model_dump(include={"verb"} | (op.model_fields_set & set(_FIELDS))) for op in expected
    ]
    listed = [listed_axes(answer, ctx) for answer in answers(part, ctx)]
    if not want:
        if got:
            return fail(f"operations: got {got}, expected none")
        sides = sorted(set().union(*listed) & _SIDES)
        return fail(f"operations: expected none, the answer lists {sides}") if sides else PASS
    if len(got) == len(want) and all(_matches(g, w) for g, w in zip(got, want, strict=True)):
        return PASS
    unexpected = [g for g in got if not any(_matches(g, w) for w in want)]
    needs_route = any(w["verb"] in _STUDIO_VERBS for w in want)
    route = read_path(response, "route.mode", ctx) if needs_route else None
    unmet = [w for w in want if not _met(w, got, listed, route)]
    if unexpected or unmet:
        return fail(
            f"operations: got {got}, listed {[sorted(axes) for axes in listed]}, "
            f"route {route}, expected {want}"
        )
    return PASS
