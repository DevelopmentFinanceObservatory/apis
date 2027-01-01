"""The step record of one verb call (`steps.Step`): what the call did to its inputs, built from
its engine result as each of dfo-ai's verb tools built it (`steps.build_step`).

A call's step names its inputs by the frame pairs its op-spec's slots have, its id is the
call's `ops_` id, and its policy is the verb's one fixed policy (`VERB_POLICIES`). A call's
values are a ratio already when its derived marker says so (`calls.DerivedMarker`): a
single-input verb and `sum_of` read the call's marker, and `compare` and `join` each
input's, since their sides keep their units.

`compare` and `sum_of` paired member by member (`engine.paired`) record the periods both sides
match, the paired keys, and the keys either side has that the other does not match,
or that occur in no shared period, as entities.

A step list over a byte bound sheds its coverage members, largest first, until it fits
(`shed_coverage`), as dfo-ai's publisher sheds the list it sends.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import rfc8785
from pydantic import MISSING, JsonValue

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.paired_verbs.paired import PairedResult
from dfo_analysis_engine.paired_verbs.quotient_of import QuotientOfResult
from dfo_analysis_engine.paired_verbs.share_of import ShareOfResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)
from dfo_analysis_engine.spec.steps import (
    WITHOUT_FIGURES_PARAM,
    LeftOut,
    Step,
    TotalMembers,
    build_step,
    caller_params,
    entity_ref,
    left_out_from_exclusions,
    left_out_keys,
    shared_step_unit,
    step_unit,
    unranked_counts,
    window_params,
)
from dfo_analysis_engine.verbs.aggregate import AggregateResult
from dfo_analysis_engine.verbs.compare import CompareResult
from dfo_analysis_engine.verbs.filter import FilterResult
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.verbs.join import JoinResult
from dfo_analysis_engine.verbs.leave_out import LeavingOut
from dfo_analysis_engine.verbs.rank import RankResult
from dfo_analysis_engine.verbs.sum_of import SumOfResult
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, growth_unit

__all__ = ["COVERAGE_MEMBERS", "VERB_POLICIES", "call_step", "left_out_before", "shed_coverage"]

VERB_POLICIES: Mapping[str, str] = {
    "aggregate": "aggregate_skip_absent_grain_cells",
    "growth": "growth_endpoint_years",
    "rank": "rank_what_is_present",
    "filter": "filter_row_value_predicates",
    "compare": "compare_intersect_periods",
    "sum_of": "sum_of_intersect_periods",
    "share_of": "share_of_intersect_periods",
    "quotient_of": "quotient_of_intersect_periods",
    "join": "join_inner",
}
"""Each verb's one fixed policy, as dfo-ai's verb tools name it on a trace."""

COVERAGE_MEMBERS = ("entity_coverage", "period_coverage")
"""The step members a list over its byte bound sheds, in the order it sheds them. A coverage
member restates per entity or per period what `kept` counts."""


@dataclass
class _Policy:
    policy_name: str | None


@dataclass
class _Record:
    content: str


@dataclass(frozen=True, kw_only=True)
class _CallTrace:
    """What `build_step` reads of a call (`steps.Trace`)."""

    op_spec_hash: str
    applied_policy: _Policy
    execution_record: _Record


def call_step(
    op_spec: OpSpecVariant,
    result: object,
    *,
    op_spec_hash: str,
    canonical_op_spec: str,
    ratio: bool,
    input_ratios: Sequence[bool],
    total_members: TotalMembers | None = None,
) -> Step:
    """The step of the call that ran `op_spec` and gave `result`, its engine result.

    Args:
        op_spec: The call's op-spec, its slots with its inputs' pairs.
        result: The engine's result for `op_spec`.
        op_spec_hash: The call's `ops_` id.
        canonical_op_spec: The op-spec's RFC 8785 canonical JSON text.
        ratio: Whether the call's values are a ratio already (its derived marker).
        input_ratios: The same of each input, the first slot first.
        total_members: The members of each party total, by which a rank counts the members
            of the totals it leaves out that it does not rank and the totals with no
            declared group (`steps.unranked_counts`). `None` counts none.
    """
    trace = _CallTrace(
        op_spec_hash=op_spec_hash,
        applied_policy=_Policy(VERB_POLICIES[str(op_spec.verb)]),
        execution_record=_Record(canonical_op_spec),
    )
    sides_ratio = (input_ratios[0], input_ratios[-1])
    match op_spec, result:
        case AggregateOpSpec(), AggregateResult():
            return _aggregate(op_spec, result, trace=trace, ratio=ratio)
        case GrowthOpSpec(), GrowthResult():
            return _growth(op_spec, result, trace=trace, ratio=ratio)
        case RankOpSpec(), RankResult():
            return _rank(op_spec, result, trace=trace, ratio=ratio, total_members=total_members)
        case FilterOpSpec(), FilterResult():
            return _filter(op_spec, result, trace=trace, ratio=ratio)
        case CompareOpSpec() | SumOfOpSpec(), PairedResult():
            return _paired(op_spec, result, trace=trace, ratio=ratio)
        case CompareOpSpec(), CompareResult():
            return _compare(op_spec, result, trace=trace, ratio=sides_ratio)
        case SumOfOpSpec(), SumOfResult():
            return _sum(op_spec, result, trace=trace, ratio=ratio)
        case ShareOfOpSpec(), ShareOfResult():
            return _share(op_spec, result, trace=trace)
        case QuotientOfOpSpec(), QuotientOfResult():
            return _quotient(op_spec, result, trace=trace)
        case JoinOpSpec(), JoinResult():
            return _join(op_spec, result, trace=trace, ratio=sides_ratio)
        case _:
            raise TypeError(f"no step for {op_spec.verb} giving {type(result).__name__}")


def shed_coverage(
    steps: Sequence[Mapping[str, Any]], *, size: int, max_bytes: int
) -> tuple[list[dict[str, Any]], int]:
    """`steps`, which take `size` bytes as JCS (RFC 8785) UTF-8 JSON, less the coverage members
    it sheds to fit `max_bytes`, with how many it shed.

    The list sheds each step's `entity_coverage`, then each step's `period_coverage`, the
    largest of a kind first, until it fits. No other member is ever shed, so a list still over
    the bound with no coverage left stays over it. `steps` itself is left as it is.
    """
    fitted = [dict(step) for step in steps]
    shed = 0
    for member in COVERAGE_MEMBERS:
        # A member's bytes in its step: `"name":value` and the comma before it, since no step
        # has it alone.
        sizes = {
            index: len(rfc8785.dumps({member: step[member]})) - 1
            for index, step in enumerate(fitted)
            if member in step
        }
        for index in sorted(sizes, key=sizes.__getitem__, reverse=True):
            if size <= max_bytes:
                return fitted, shed
            del fitted[index][member]
            size -= sizes[index]
            shed += 1
    return fitted, shed


def _two(first: FrameRef, second: FrameRef | None) -> tuple[FrameRef, FrameRef]:
    """A two-sided call's sides, the first read twice when the op-spec names no second."""
    return first, second or first


def _one_sided(left: Sequence[str], right: Sequence[str]) -> list[LeftOut]:
    """The periods one side alone reports, as one count when there are any."""
    count = len(set(left) ^ set(right))
    return [LeftOut(reason="period_unmatched", count=count, of="periods")] if count else []


def _aggregate(
    op_spec: AggregateOpSpec, result: AggregateResult, *, trace: _CallTrace, ratio: bool
) -> Step:
    params = caller_params(trace.execution_record.content)
    if result.leaving_out is not None:
        # The names as the caller chose them, without the coverage the runner filled.
        params["leave_out"] = [
            {"column": one.column, "values": list(one.values)} for one in op_spec.leave_out
        ]
        absent: dict[str, list[str]] = {}
        for one in result.leaving_out.members:
            if not one.refs:
                absent.setdefault(one.column, []).append(one.member)
        if absent:
            params[WITHOUT_FIGURES_PARAM] = [
                {"column": column, "values": list(members)} for column, members in absent.items()
            ]
    return build_step(
        op="aggregate",
        trace=trace,
        inputs={"input": op_spec.frame_ref},
        params=params,
        kept={
            "groups": len(result.group_summaries),
            "entities": result.entity_count,
            "periods": len(result.collapsed_periods),
            **_leaving_out_counts(result.leaving_out),
        },
        left_out=left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        unit=step_unit(result.resolved_unit, ratio=ratio),
        period_entities=result.period_entities,
    )


def _leaving_out_counts(leaving_out: LeavingOut | None) -> dict[str, int]:
    """What `leave_out` did to a sum, as counts in its step's `kept`, none of them zero and none
    for a sum without it. The kit's step has no member for the refs and periods themselves, which
    `evaluate.EvaluatedStep.leaving_out` has.

    `left_out_refs` counts the distinct cells whose rows went, `left_out_groups` the names read
    by their members, `periods_short_of_left_out` the sum's periods in which a member of a
    column it adds across has no figure, less a member with none in any
    (`WITHOUT_FIGURES_PARAM`), `left_out_residuals` the unallocated residuals the
    sum still adds in the party columns named, `left_out_unstated` the cells for no stated
    code it still adds in the others, and `groups_left_empty` the result's groups with no row
    left (`LeavingOut.groups_left_empty`)."""
    if leaving_out is None:
        return {}
    members = leaving_out.members
    in_every = set(leaving_out.periods).intersection(
        *(one.periods for one in members if one.refs and not one.listed)
    )
    counts = {
        "left_out_refs": len({(one.column, ref) for one in members for ref in one.refs}),
        "left_out_groups": sum(one.group for one in members),
        "periods_short_of_left_out": len(leaving_out.periods) - len(in_every),
        "left_out_residuals": sum(
            len(cells) for column, cells in leaving_out.residuals_kept if column in PARTY_ROLES
        ),
        "left_out_unstated": sum(
            len(cells) for column, cells in leaving_out.residuals_kept if column not in PARTY_ROLES
        ),
        "groups_left_empty": len(leaving_out.groups_left_empty),
    }
    return {name: count for name, count in counts.items() if count}


def left_out_before(leaving_out: LeavingOut, core_contributors: Sequence[str]) -> dict[str, Any]:
    """One side's entry of `LEFT_OUT_BEFORE_PARAM`, empty where nothing is to be stated. The step
    that listed the column states the rest, which rests on the members alone."""
    dropped = replace(
        leaving_out, members=tuple(replace(one, at="") for one in leaving_out.members)
    )
    counts = {
        name: count
        for name, count in _leaving_out_counts(dropped).items()
        if name not in ("left_out_refs", "left_out_groups")
    }
    stated = {
        **({"kept": counts} if counts else {}),
        **({"core_contributors": list(core_contributors)} if core_contributors else {}),
    }
    names: dict[str, list[str]] = {}
    for one in leaving_out.members:
        names.setdefault(one.column, []).append(one.member)
    entries = [
        {"column": column, "values": list(dict.fromkeys(values))}
        for column, values in names.items()
    ]
    return {"leave_out": entries, **stated} if stated else {}


def _growth(op_spec: GrowthOpSpec, result: GrowthResult, *, trace: _CallTrace, ratio: bool) -> Step:
    return build_step(
        op="growth",
        trace=trace,
        inputs={"input": op_spec.frame_ref},
        params=window_params(caller_params(trace.execution_record.content)),
        kept={"entities": len(result.entity_growths)},
        left_out=[
            *(
                LeftOut(reason=reason, count=count, of="entities")
                for reason, count in result.entities_left_out.items()
            ),
            *left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        ],
        unit=step_unit(growth_unit(result.change, result.resolved_unit), ratio=ratio),
    )


def _rank(
    op_spec: RankOpSpec,
    result: RankResult,
    *,
    trace: _CallTrace,
    ratio: bool,
    total_members: TotalMembers | None,
) -> Step:
    """A rank's step. Each `party_total` entry on a role it ranks states `unranked_members`
    and `undeclared_totals` when `total_members` is given, counted against the whole ranking,
    the `limit` aside."""
    params = window_params(caller_params(trace.execution_record.content))
    params["order"] = "ascending" if params.pop("ascending", False) else "descending"
    ranking = result.entity_ranks
    coverage = {
        ranking.entity_keys[entity]: (
            entity_ref(ranking.entity_keys[entity]),
            ranking.period_counts[entity],
            result.window_period_count,
        )
        for entity in result.kept_ranks.entity_order()
    }
    return build_step(
        op="rank",
        trace=trace,
        inputs={"input": op_spec.frame_ref},
        params=params,
        kept={"entities": len(coverage)},
        left_out=_counted_totals(
            left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
            result,
            rank_by=op_spec.rank_by,
            total_members=total_members,
        ),
        unit=None if result.ordinal else step_unit(result.resolved_unit, ratio=ratio),
        entity_coverage=coverage.values(),
    )


def _counted_totals(
    left_out: list[LeftOut],
    result: RankResult,
    *,
    rank_by: Sequence[str],
    total_members: TotalMembers | None,
) -> list[LeftOut]:
    """`left_out` with each `party_total` entry on a role of `rank_by` stating
    `unranked_members`, the members of its totals with a declared group that `result`'s whole
    ranking does not rank in that role, and `undeclared_totals`, its totals with none;
    `left_out` as it is when `total_members` is `None`."""
    if total_members is None:
        return left_out
    ranked: dict[str, set[str]] = {role: set() for role in rank_by}
    for key in result.entity_ranks.entity_keys:
        for role, value in key:
            if role in ranked:
                ranked[role].add(value.removeprefix("dcid:"))
    counts = unranked_counts(result.exclusions, ranked=ranked, total_members=total_members)
    return [
        gap.model_copy(
            update={
                "unranked_members": counts[gap.role].members,
                "undeclared_totals": counts[gap.role].undeclared_totals,
            }
        )
        if gap.reason == "party_total" and isinstance(gap.role, str) and gap.role in counts
        else gap
        for gap in left_out
    ]


def _kit_predicate(predicate: JsonValue) -> JsonValue:
    """One canonical predicate as a step names it: its kind left implicit in its members, and
    a threshold's `value` as its `operand`."""
    assert isinstance(predicate, dict)
    return {
        "operand" if name == "value" else name: value
        for name, value in predicate.items()
        if name != "kind"
    }


def _filter(op_spec: FilterOpSpec, result: FilterResult, *, trace: _CallTrace, ratio: bool) -> Step:
    params = caller_params(trace.execution_record.content)
    if isinstance(predicates := params.get("predicates"), list):
        params["predicates"] = [_kit_predicate(predicate) for predicate in predicates]
    return build_step(
        op="filter",
        trace=trace,
        inputs={"input": op_spec.frame_ref},
        params=params,
        kept={"entity_periods": result.kept_row_count},
        left_out=left_out_from_exclusions(result.exclusions),
        unit=step_unit(result.units[0], ratio=ratio) if len(result.units) == 1 else MISSING,
    )


def _compare(
    op_spec: CompareOpSpec,
    result: CompareResult,
    *,
    trace: _CallTrace,
    ratio: tuple[bool, bool],
) -> Step:
    left, right = _two(op_spec.frame_ref, op_spec.right_frame_ref)
    return build_step(
        op="compare",
        trace=trace,
        inputs={"left": left, "right": right},
        kept={"periods": len(result.intersected_periods)},
        left_out=[
            *_one_sided(result.left_periods, result.right_periods),
            *left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        ],
        unit=shared_step_unit(result.left_resolved_unit, result.right_resolved_unit, ratio=ratio),
        sides={"left": result.left_entities, "right": result.right_entities},
    )


def _sum(op_spec: SumOfOpSpec, result: SumOfResult, *, trace: _CallTrace, ratio: bool) -> Step:
    left, right = _two(op_spec.frame_ref, op_spec.right_frame_ref)
    one_sided = len({entry.time_period for entry in result.left_out})
    return build_step(
        op="sum",
        trace=trace,
        inputs={"left": left, "right": right},
        kept={"periods": len(result.intersected_periods)},
        left_out=[
            *(
                [LeftOut(reason="period_unmatched", count=one_sided, of="periods")]
                if one_sided
                else []
            ),
            *left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        ],
        unit=step_unit(result.unit, ratio=ratio),
    )


def _paired(
    op_spec: CompareOpSpec | SumOfOpSpec,
    result: PairedResult,
    *,
    trace: _CallTrace,
    ratio: bool,
) -> Step:
    left, right = _two(op_spec.frame_ref, op_spec.right_frame_ref)
    compare = isinstance(op_spec, CompareOpSpec)
    return build_step(
        op="compare" if compare else "sum",
        trace=trace,
        inputs={"left": left, "right": right},
        kept={
            "entities": len({cell.key for cell in result.cells}),
            "periods": len(result.intersected_periods),
        },
        left_out=[
            *_one_sided(result.left_periods, result.right_periods),
            *left_out_keys(
                (
                    ("unmatched_key", (*result.left_unmatched_keys, *result.right_unmatched_keys)),
                    ("period_unmatched", result.keys_without_shared_period),
                )
            ),
            *left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        ],
        unit=step_unit(result.unit, ratio=ratio),
        sides={"left": result.left_entities, "right": result.right_entities} if compare else None,
    )


def _share(op_spec: ShareOfOpSpec, result: ShareOfResult, *, trace: _CallTrace) -> Step:
    numerator, denominator = _two(op_spec.frame_ref, op_spec.denominator_frame_ref)
    coverage = result.coverage
    return build_step(
        op="share",
        trace=trace,
        inputs={"numerator": numerator, "denominator": denominator},
        kept={
            "entities": coverage.entities,
            "periods": coverage.periods,
            "entities_with_fewer_periods": coverage.entities_with_fewer_periods,
        },
        left_out=[
            *left_out_keys(
                (
                    ("unmatched_key", result.unmatched_keys),
                    ("period_unmatched", result.keys_without_shared_period),
                )
            ),
            *left_out_from_exclusions(result.exclusions),
        ],
        unit=step_unit(PERCENT_UNIT),
        period_entities=coverage.period_entities,
    )


def _quotient(op_spec: QuotientOfOpSpec, result: QuotientOfResult, *, trace: _CallTrace) -> Step:
    numerator, denominator = _two(op_spec.frame_ref, op_spec.denominator_frame_ref)
    coverage = result.coverage
    return build_step(
        op="quotient",
        trace=trace,
        inputs={"numerator": numerator, "denominator": denominator},
        kept={
            "entities": coverage.entities,
            "periods": coverage.periods,
            "entities_with_fewer_periods": coverage.entities_with_fewer_periods,
        },
        left_out=[
            *left_out_keys(
                (
                    ("unmatched_key", result.unmatched_keys),
                    ("period_unmatched", result.keys_without_shared_period),
                    ("zero_denominator", result.keys_with_zero_denominator),
                )
            ),
            *left_out_from_exclusions(result.exclusions, row_reasons=("unit_unbound",)),
        ],
        unit=step_unit(result.unit),
        period_entities=coverage.period_entities,
    )


def _join(
    op_spec: JoinOpSpec, result: JoinResult, *, trace: _CallTrace, ratio: tuple[bool, bool]
) -> Step:
    return build_step(
        op="join",
        trace=trace,
        inputs={"left": op_spec.frame_ref, "right": op_spec.right_frame_ref},
        kept={"entity_periods": len(result.matched_keys)},
        left_out=left_out_from_exclusions(
            result.exclusions, row_reasons=("unit_unbound", "unmatched_key")
        ),
        unit=shared_step_unit(result.left_resolved_unit, result.right_resolved_unit, ratio=ratio),
    )
