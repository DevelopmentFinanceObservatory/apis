"""Structure rules for step lists and descriptions beyond their JSON Schemas."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from importlib import resources
from itertools import pairwise
from typing import Any

import rfc8785

MAX_STEPS = 64

# Counted as JCS (RFC 8785) UTF-8 JSON.
MAX_STEPS_BYTES = 65_536

# Must match `$defs.cite.properties.text` in the description schema.
MAX_CITE_TEXT_LENGTH = 2048

# Read from the mirror of `registries/flow-role-axes.json`. An open dimension states `party_kinds`
# only on one of these.
FLOW_ROLES = frozenset(
    entry["role"]
    for entry in json.loads(
        resources.files("dfo_descriptions")
        .joinpath("registry", "flow-role-axes.json")
        .read_text(encoding="utf-8")
    )["entries"]
)

# Only these require `sides`, though the schema defines it for any two-sided operation.
_SIDES_OPS = frozenset({"compare"})

_RANK_COUNTS = ("unranked_members", "undeclared_totals")


class StepsErrorReason(StrEnum):
    """Why a schema-valid step list or description breaks the structure rules.

    The values are permanent once published. A changed meaning gets a new
    reason. The vector record schema lists the same values, and the package
    tests verify that the two sets match.
    """

    TOO_MANY_STEPS = "too_many_steps"
    STEPS_TOO_LARGE = "steps_too_large"
    NOT_I_JSON = "not_i_json"
    """A lone surrogate, non-finite number or integer outside ±(2**53 - 1), which JCS cannot write.
    """

    DUPLICATE_STEP_ID = "duplicate_step_id"
    UNKNOWN_INPUT = "unknown_input"
    INPUT_NOT_EARLIER = "input_not_earlier"
    """Inputs naming only earlier steps cannot form a cycle, so this is the cycle rule too."""

    MISSING_SIDES = "missing_sides"
    """A reader names the written variable from the entities of each side."""

    SIDES_ROLES_MISMATCH = "sides_roles_mismatch"
    UNKNOWN_CAVEAT_STEP = "unknown_caveat_step"
    UNKNOWN_GAP_STEP = "unknown_gap_step"
    DRAWN_VALUES_COUNT_MISMATCH = "drawn_values_count_mismatch"
    DUPLICATE_DRAWN_VALUE = "duplicate_drawn_value"
    SOURCE_CODES_NOT_ASCENDING = "source_codes_not_ascending"
    """By provenance then code, so each pair appears once."""

    REPORTER_KINDS_MIXED = "reporter_kinds_mixed"
    """A frame either sets reporting organisations side by side or adds their rows."""

    REPORTERS_COMBINED_REPEATED = "reporters_combined_repeated"
    REPORTERS_COMBINED_NOT_LAST = "reporters_combined_not_last"
    """The member belongs to the step whose result is the frame."""

    PARTY_KINDS_COUNT_MISMATCH = "party_kinds_count_mismatch"
    PARTY_KINDS_NOT_FLOW_ROLE = "party_kinds_not_flow_role"
    UNRANKED_ROLE_NOT_RANKED = "unranked_role_not_ranked"


class StepsError(ValueError):
    """A step list or description breaks the structure rules.

    `step` is the 0-based position of the breaking step, or None for a rule on the whole list, a
    caveat or a gap. `detail` is for logs.
    """

    def __init__(
        self, *, reason: StepsErrorReason, step: int | None, detail: str
    ) -> None:
        where = "" if step is None else f" at step {step}"
        super().__init__(f"{reason}{where}: {detail}")
        self.reason = reason
        self.step = step
        self.detail = detail


def steps_bytes(steps: Sequence[Mapping[str, Any]]) -> int:
    """The bytes a validated step list takes as JCS, the same count TypeScript gets with
    `JSON.stringify`.

    Raises StepsError with `NOT_I_JSON` when JCS cannot serialise a value.
    """
    try:
        return len(rfc8785.dumps([dict(step) for step in steps]))
    except rfc8785.CanonicalizationError as error:
        raise StepsError(
            reason=StepsErrorReason.NOT_I_JSON, step=None, detail=str(error)
        ) from error


def check_steps(steps: Sequence[Mapping[str, Any]]) -> None:
    """Check a stored step list, raising `StepsError` on the first rule broken.

    `steps` must already validate against `steps.schema.json`, or `KeyError` or `TypeError` may
    result. The bounds are checked first, so an oversized list costs one serialisation.
    """
    _check_count(steps)
    size = steps_bytes(steps)
    if size > MAX_STEPS_BYTES:
        raise StepsError(
            reason=StepsErrorReason.STEPS_TOO_LARGE,
            step=None,
            detail=f"{size} bytes, at most {MAX_STEPS_BYTES}",
        )
    _check_each_step(steps)
    _check_reporter_steps(steps)


def check_description(description: Mapping[str, Any]) -> None:
    """Check a schema-valid description, raising `StepsError` on the first rule broken.

    The byte bound is not checked: served labels come from the vocabulary, so served bytes differ
    from the stored list's, and the bound is checked where the list is written.
    """
    steps = description["steps"]
    if steps is not None:
        _check_count(steps)
        steps_bytes(steps)
        _check_each_step(steps)
        _check_reporter_steps(steps)
    held = {step["id"] for step in steps or []}
    for position, caveat in enumerate(description["caveats"]):
        if "step" in caveat and caveat["step"] not in held:
            raise StepsError(
                reason=StepsErrorReason.UNKNOWN_CAVEAT_STEP,
                step=None,
                detail=f"caveat {position} names step {caveat['step']!r}",
            )
    for gap in description["gaps"]:
        segments = gap.split(".")
        if segments[0] == "steps" and len(segments) > 2 and segments[1] not in held:
            raise StepsError(
                reason=StepsErrorReason.UNKNOWN_GAP_STEP,
                step=None,
                detail=f"gap {gap!r} names step {segments[1]!r}",
            )
    _check_reporter_caveats(description["caveats"])
    _check_drawn_values(description)
    _check_source_codes(description)
    _check_party_kinds(description)


def _check_count(steps: Sequence[Mapping[str, Any]]) -> None:
    if len(steps) > MAX_STEPS:
        raise StepsError(
            reason=StepsErrorReason.TOO_MANY_STEPS,
            step=None,
            detail=f"{len(steps)} steps, at most {MAX_STEPS}",
        )


def _check_each_step(steps: Sequence[Mapping[str, Any]]) -> None:
    every_id = {step["id"] for step in steps}
    seen: set[str] = set()
    for position, step in enumerate(steps):
        step_id = step["id"]
        if step_id in seen:
            raise StepsError(
                reason=StepsErrorReason.DUPLICATE_STEP_ID,
                step=position,
                detail=f"step id {step_id!r} is already taken",
            )
        for role, named in _step_inputs(step):
            if named in seen:
                continue
            reason = (
                StepsErrorReason.INPUT_NOT_EARLIER
                if named in every_id
                else StepsErrorReason.UNKNOWN_INPUT
            )
            raise StepsError(
                reason=reason,
                step=position,
                detail=f"input {role!r} names step {named!r}",
            )
        if step["op"] in _SIDES_OPS:
            _check_sides(step, position)
        _check_rank_counts(step, position)
        seen.add(step_id)


def _check_reporter_steps(steps: Sequence[Mapping[str, Any]]) -> None:
    combined = [
        position for position, step in enumerate(steps) if "reporters_combined" in step
    ]
    if not combined:
        return
    if any(step.get("reporters_summed") for step in steps):
        raise StepsError(
            reason=StepsErrorReason.REPORTER_KINDS_MIXED,
            step=combined[0],
            detail="a list holds reporters_combined and reporters_summed",
        )
    for position in combined:
        if position != len(steps) - 1:
            raise StepsError(
                reason=StepsErrorReason.REPORTERS_COMBINED_NOT_LAST,
                step=position,
                detail=f"step {steps[position]['id']!r} is not the last step",
            )


def _check_reporter_caveats(caveats: Sequence[Mapping[str, Any]]) -> None:
    kinds = [caveat["kind"] for caveat in caveats]
    if "reporters_combined" in kinds and "reporters_summed" in kinds:
        raise StepsError(
            reason=StepsErrorReason.REPORTER_KINDS_MIXED,
            step=None,
            detail="caveats hold reporters_combined and reporters_summed",
        )
    if kinds.count("reporters_combined") > 1:
        raise StepsError(
            reason=StepsErrorReason.REPORTERS_COMBINED_REPEATED,
            step=None,
            detail="caveats hold reporters_combined twice",
        )


def _check_sides(step: Mapping[str, Any], position: int) -> None:
    if "sides" not in step:
        raise StepsError(
            reason=StepsErrorReason.MISSING_SIDES,
            step=position,
            detail=f"{step['op']} step {step['id']!r} has no sides",
        )
    roles = set(step.get("inputs", {}))
    if set(step["sides"]) != roles:
        raise StepsError(
            reason=StepsErrorReason.SIDES_ROLES_MISMATCH,
            step=position,
            detail=f"sides {sorted(step['sides'])} are not the input roles {sorted(roles)}",
        )


def _check_rank_counts(step: Mapping[str, Any], position: int) -> None:
    """The schema cannot compare an entry's `role` with `params.rank_by`."""
    rank_by = step.get("params", {}).get("rank_by")
    ranked = rank_by if isinstance(rank_by, list) else []
    for entry in step.get("left_out", []):
        if any(name in entry for name in _RANK_COUNTS) and entry["role"] not in ranked:
            raise StepsError(
                reason=StepsErrorReason.UNRANKED_ROLE_NOT_RANKED,
                step=position,
                detail=(
                    f"left_out counts unranked members on {entry['role']!r}, "
                    f"which rank_by {ranked} does not hold"
                ),
            )


def _step_inputs(step: Mapping[str, Any]) -> list[tuple[str, str]]:
    """A single `input` reads as role `input`. Version references are skipped."""
    inputs = {"input": step["input"]} if "input" in step else step.get("inputs", {})
    return [(role, named) for role, named in inputs.items() if isinstance(named, str)]


def _check_drawn_values(description: Mapping[str, Any]) -> None:
    drawn = description["about"].get("drawn") or {}
    for position, dimension in enumerate(drawn.get("dimensions", [])):
        values = dimension.get("values")
        if values is None:
            continue
        if len(values) != dimension["count"]:
            raise StepsError(
                reason=StepsErrorReason.DRAWN_VALUES_COUNT_MISMATCH,
                step=None,
                detail=(
                    f"drawn dimension {position} lists {len(values)} values "
                    f"for a count of {dimension['count']}"
                ),
            )
        refs = [value["ref"] for value in values]
        if len(set(refs)) != len(refs):
            raise StepsError(
                reason=StepsErrorReason.DUPLICATE_DRAWN_VALUE,
                step=None,
                detail=f"drawn dimension {position} lists a ref twice",
            )


def _check_source_codes(description: Mapping[str, Any]) -> None:
    about = description["about"]
    lists = [("about.source_codes", about.get("source_codes"))]
    drawn = about.get("drawn") or {}
    for position, dimension in enumerate(drawn.get("dimensions", [])):
        for index, value in enumerate(dimension.get("values") or []):
            where = f"drawn dimension {position} value {index}"
            lists.append((where, value.get("source_codes")))
    for where, codes in lists:
        keys = [(code["provenance"], code["code"]) for code in codes or []]
        for earlier, later in pairwise(keys):
            if earlier >= later:
                raise StepsError(
                    reason=StepsErrorReason.SOURCE_CODES_NOT_ASCENDING,
                    step=None,
                    detail=f"{where} lists {later} after {earlier}",
                )


def _check_party_kinds(description: Mapping[str, Any]) -> None:
    for position, dimension in enumerate(description["about"].get("varies", [])):
        kinds = dimension.get("party_kinds")
        if kinds is None:
            continue
        role = dimension["property"]["ref"]
        if role not in FLOW_ROLES:
            raise StepsError(
                reason=StepsErrorReason.PARTY_KINDS_NOT_FLOW_ROLE,
                step=None,
                detail=f"open dimension {position} counts party kinds on {role!r}",
            )
        counted = kinds["party"] + kinds["total"] + kinds["residual"]
        if counted != dimension["count"]:
            raise StepsError(
                reason=StepsErrorReason.PARTY_KINDS_COUNT_MISMATCH,
                step=None,
                detail=(
                    f"open dimension {position} counts {counted} values by party "
                    f"kind for a count of {dimension['count']}"
                ),
            )
