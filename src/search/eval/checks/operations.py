"""``operations``: the part's operations, echoed by the answer or met by what it shows.

Reads ``parts[].operations[].{verb,over,target_year}``, ``route.mode`` and, on each answer,
``definition.identity.{open_roles,slots,requested_window}`` and ``resolved.entity_groups``.

The part passes when its echoed operations match the expected ones in order: each
asserts its verb, and its ``over`` and ``target_year`` when the case sets them. The
``phrase`` an operation echoes is wording and is ignored. A rank over category whose case
names a ``dimension`` also needs every answer to leave that slot open, however it is met.

A reader that echoes no operations, such as the parser, passes when every expected
operation is met another way and every echoed one is expected. Each way asserts the
operation as well as the axis it runs over:

- A rank over origin, destination or place is met when every answer lists that axis. An
  answer lists origin or destination when its identity opens that role or reads an entity
  there as its members, and place when it reads the subject entity as its members. A rank
  with no ``over`` is met by any of these.
- A rank over category is met when the case names its ``dimension``, every answer leaves
  that slot open, and the response has a Studio route, ``offer`` or ``auto``, which
  ranks what the answer lists. Search ranks no category itself, so an open slot alone is
  a listing, and an open slot other than the dimension lists something else.
- ``growth`` is met by a Studio route when the data it hands to Studio spans more than
  one year: ``auto``, or ``offer`` with every answer reading every year or a range of
  years. An ``offer`` beside one year is the one any comparison or rank gets.
- ``explain`` and ``report`` are met by an ``auto`` route alone: the question needs
  analysis, so the answer declines and moves to Studio. An ``offer`` beside data means
  only that Studio may help.
- Any other verb, such as ``forecast``, must be echoed.

A Studio route needs the case to ask for routing (``studio_routing``).

``[]`` asserts no echoed operation. A breakdown (`"by donor"`, `"each donor"`) is no
operation, so a case asserts one through ``open_roles``: the flow sides every answer's
identity opens, as a set, ``[]`` asserting none.

A group read whole (an ``entity_groups`` entry with a ``total``, such as the DAC providers
read as ``DACOfficialDonors``) lists none of its members, so it meets no rank.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from dfo_spec_kit.identity import IdentityError

from dfo_apis.stores.specs.definition import ENGINE_ROLES, PARTIES
from search.eval.cases import ExpectedOperation, StatusExpect
from search.eval.checks import answer_view
from search.eval.checks.answers import Answer, answers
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
    read_path,
    register_part,
    unverifiable,
)
from search.eval.checks.native import base_definitions, open_slot, slot_bindings

_FIELDS = ("verb", "over", "target_year")
_SIDES = frozenset({"origin", "destination"})
_LISTED = frozenset({"origin", "destination", "place"})
_STUDIO_MODES = frozenset({"offer", "auto"})


def listed_axes(answer: Answer, ctx: ScoreContext) -> frozenset[str]:
    """The flow and place axes `answer` gives one value per member on: its open roles, and
    the roles whose entities it reads as a group's members (``observationAbout`` as
    place). A group read whole (``total``) does not list its members."""
    axes: set[str] = set(answer.identity("open_roles", ctx) or ())
    if answer.is_spec:
        groups = answer.read("resolved.entity_groups", ctx) or {}
        axes |= {
            "place" if role == "observationAbout" else role
            for role, group in groups.items()
            if not (isinstance(group, Mapping) and group.get("total"))
        }
    return frozenset(axes)


def open_slots(answer: Answer, ctx: ScoreContext) -> frozenset[str]:
    """The slot properties `answer` leaves unbound."""
    slots = answer.identity("slots", ctx) or ()
    return frozenset(
        slot.get("property")
        for slot in slots
        if (slot.get("binding") or {}).get("state") == "unbound"
    )


def _spans_years(answer: Answer, ctx: ScoreContext) -> bool:
    """Whether `answer` reads more than one year: every year, or a range whose ends
    differ or are open."""
    window = answer.identity("requested_window", ctx) or {}
    if window.get("kind") == "all":
        return True
    if window.get("kind") != "range":
        return False
    start, end = window.get("start_year"), window.get("end_year")
    return start is None or end is None or start < end


class _Answers:
    """The facts about a part's answers the expected operations are met by."""

    def __init__(self, found: list[Answer], route: object, ctx: ScoreContext) -> None:
        self.route = route
        self.listed = [listed_axes(answer, ctx) for answer in found]
        self.open = [open_slots(answer, ctx) for answer in found]
        self.spans = [_spans_years(answer, ctx) for answer in found]

    def leave_open(self, dimension: str | None) -> bool:
        return dimension is None or (bool(self.open) and all(dimension in s for s in self.open))


def _matches(got: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    return all(got[field] == value for field, value in want.items() if field in _FIELDS)


def _met(want: Mapping[str, Any], echoed: list[dict[str, Any]], found: _Answers) -> bool:
    dimension = want.get("dimension")
    if any(_matches(got, want) for got in echoed):
        return found.leave_open(dimension)
    verb, over = want["verb"], want.get("over")
    if verb == "rank" and over == "category":
        return (
            dimension is not None and found.leave_open(dimension) and found.route in _STUDIO_MODES
        )
    if verb == "rank":
        axes = {over} if over is not None else _LISTED
        return bool(found.listed) and all(axes & listed for listed in found.listed)
    if verb == "growth":
        return found.route == "auto" or (
            found.route == "offer" and bool(found.spans) and all(found.spans)
        )
    if verb in {"explain", "report"}:
        return found.route == "auto"
    return False


@register_part("operations")
def operations(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The part includes the expected operations, echoed in order or met another way, and
    its answers open the expected flow sides."""
    if block.operations is None and block.open_roles is None:
        return NA
    if ctx.api_version == 2:
        return _native_operations(block, part, response, ctx)
    if block.operations is not None:
        result = _operations(block.operations, part, response, ctx)
        if result is not PASS:
            return result
    if block.open_roles is not None:
        return _open_roles(block.open_roles, part, ctx)
    return PASS


def _native_operations(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The v1 rules on a native part: ``steps`` echo the operations, the stored definitions
    state the open roles, slots and window, and a party's ``member_of`` states the group read
    as members."""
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
    """Whether the part echoes `want` or meets it as ``_met`` does."""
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
    """Whether every answer gives one value per member on one of `axes`: an open role, or a
    role that binds a named group's members."""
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


def _open_roles(expected: Sequence[str], part: PartView, ctx: ScoreContext) -> Result:
    """Every answer opens exactly the `expected` flow sides."""
    want = sorted(set(expected))
    opened = [
        sorted(set(answer.identity("open_roles", ctx) or ()) & _SIDES)
        for answer in answers(part, ctx)
    ]
    if want and not opened:
        return fail(f"open_roles: no answer opens {want}")
    if any(got != want for got in opened):
        return fail(f"open_roles: got {opened}, expected {want}")
    return PASS


def _operations(
    expected: list[ExpectedOperation],
    part: PartView,
    response: Mapping[str, Any],
    ctx: ScoreContext,
) -> Result:
    at = f"{PartView.path}.operations[]"
    ops = answer_view.operations(part.body, ctx, at=PartView.path) or []
    got = [{f: read_path(op, f, ctx, at=at) for f in _FIELDS} for op in ops]
    want = [op.model_dump(include={"verb"} | op.model_fields_set) for op in expected]
    if not want:
        return fail(f"operations: got {got}, expected none") if got else PASS
    needs_route = any(not any(_matches(g, w) for g in got) for w in want)
    route = answer_view.route_mode(response, ctx) if needs_route else None
    found = _Answers(answers(part, ctx), route, ctx)
    if (
        len(got) == len(want)
        and all(_matches(g, w) for g, w in zip(got, want, strict=True))
        and all(found.leave_open(w.get("dimension")) for w in want)
    ):
        return PASS
    unexpected = [g for g in got if not any(_matches(g, w) for w in want)]
    unmet = [w for w in want if not _met(w, got, found)]
    if unexpected or unmet:
        return fail(
            f"operations: got {got}, listed {[sorted(axes) for axes in found.listed]}, "
            f"open {[sorted(slots) for slots in found.open]}, route {route}, expected {want}"
        )
    return PASS
