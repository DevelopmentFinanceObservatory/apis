"""`refusal`: why the answer refused, for a no-data part, an unsupported part or a declined answer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, get_args

from dfo_apis.search.models.terms.vocab import (
    UNRESOLVED_NO_DATA_REASONS,
    NoDataGate,
    NoDataReason,
)
from search.eval.cases import Case, NoDataExpect, StatusExpect, UnsupportedExpect
from search.eval.checks import answer_view
from search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    all_of,
    answer_kind,
    asks_which_entity,
    expected_parts,
    fail,
    over_parts,
    register,
    register_part,
    unverifiable,
)


def _no_data(block: NoDataExpect, part: PartView, ctx: ScoreContext) -> Result:
    code = (
        "entity_ambiguous"
        if asks_which_entity(part, ctx)
        else answer_view.refusal_code(part.body, ctx, at=PartView.path)
    )
    if not isinstance(code, str):
        return unverifiable("no_data: refusal code is absent")
    gate = code if code in get_args(NoDataGate) else None
    reason = "no_observations" if gate else code
    results = []
    if "reason" in block.model_fields_set:
        expected = block.reason
        accepted = expected if isinstance(expected, list) else [expected]
        results.append(
            PASS
            if reason in accepted
            else fail(f"no_data reason: got {reason!r}, expected {expected!r}")
        )
    if "gate" in block.model_fields_set:
        if gate is None and reason != "no_observations":
            results.append(unverifiable("no_data: the public refusal does not state this gate"))
        else:
            results.append(
                PASS
                if gate == block.gate
                else fail(f"no_data gate: got {gate!r}, expected {block.gate!r}")
            )
    if "category" in block.model_fields_set:
        if reason not in get_args(NoDataReason):
            results.append(unverifiable("no_data: unknown reason has no known category"))
        else:
            category = "unresolved" if reason in UNRESOLVED_NO_DATA_REASONS else "absent"
            results.append(
                PASS
                if category == block.category
                else fail(f"no_data category: got {category!r}, expected {block.category!r}")
            )
    return all_of(results)


@register_part("refusal", case_check=False)
def part_refusal(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    if isinstance(block, NoDataExpect) and (
        part.status == "no_data" or asks_which_entity(part, ctx)
    ):
        return _no_data(block, part, ctx)
    if isinstance(block, UnsupportedExpect) and part.status == "unsupported":
        if block.code is None:
            return NA
        code = answer_view.refusal_code(part.body, ctx, at=PartView.path)
        return (
            PASS
            if code == block.code
            else fail(f"unsupported code: got {code!r}, expected {block.code!r}")
        )
    return NA


def _declined(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """Unreached when the answer pairs with no accepted block, n/a when it is another accepted
    answer.
    """
    expected = case.expect.declined
    if expected is None:
        return NA
    if answer_kind(response, ctx) == "declined":
        reason = answer_view.refusal_code(response, ctx)
        if reason != expected.reason:
            return fail(f"declined reason: got {reason!r}, expected {expected.reason!r}")
        return PASS
    parts = expected_parts(case, response, ctx)
    if parts and all(part.block is None for part in parts):
        return Result(Verdict.UNREACHED, parts[0].missed)
    return NA


_parts_refusal = over_parts(part_refusal, name="refusal")


@register("refusal")
def refusal(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    return all_of([_declined(case, response, ctx), _parts_refusal(case, response, ctx)])
