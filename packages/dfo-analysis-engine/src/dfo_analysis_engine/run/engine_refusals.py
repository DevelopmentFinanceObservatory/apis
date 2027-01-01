from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.common import (
    FacetHeterogeneousError,
    PlaceLevelsMixedError,
    StatVarUnresolvedError,
    UnitHeterogeneousError,
    UnitNotPresentError,
    UnknownEntityColumnError,
)
from dfo_analysis_engine.kernel.compared_units import ComparedUnit, PlaceCurrency, UnitVerdict
from dfo_analysis_engine.paired_verbs.paired import (
    PairedNoKeyMatchedError,
    PairedUnknownColumnError,
)
from dfo_analysis_engine.paired_verbs.quotient_of import (
    QuotientOfNoKeyMatchedError,
    QuotientOfPeriodsDisjointError,
    QuotientOfSideUnitUnsupportedError,
    QuotientOfUnitMismatchError,
    QuotientOfZeroDenominatorError,
)
from dfo_analysis_engine.paired_verbs.share_of import (
    ShareOfFacetMismatchError,
    ShareOfGrainMismatchError,
    ShareOfKeyUnknownError,
    ShareOfKeyUnmatchedError,
    ShareOfNonFiniteResultError,
    ShareOfUnitMismatchError,
    ShareOfUnitUnboundError,
)
from dfo_analysis_engine.paired_verbs.two_sided import NonFiniteCellError
from dfo_analysis_engine.refusal import Refusal, RefusalCode
from dfo_analysis_engine.verbs.aggregate import (
    AGGREGATIONS,
    ComposedUnitSumError,
    NonFiniteAggregateResultError,
    UnknownGroupByColumnError,
    UnsupportedAggregationError,
    UntypedCodeGroupError,
    UntypedCodeMatchError,
)
from dfo_analysis_engine.verbs.aggregate import (
    StatVarUnresolvedError as AggregateStatVarUnresolvedError,
)
from dfo_analysis_engine.verbs.compare import (
    CompareAmbiguousSliceError,
    CompareFacetMismatchError,
    CompareNonFiniteResultError,
    CompareUnitMismatchError,
    CompareUnitUnboundError,
    ComparisonPeriodsDisjointError,
)
from dfo_analysis_engine.verbs.filter import (
    FilterPlaceLevelUnknownError,
    FilterPredicateTypeMismatchError,
    FilterPredicateValueTypeMismatchError,
    FilterUnitConversionUnsupportedError,
    FilterUnknownColumnError,
    FilterValuesAbsentError,
)
from dfo_analysis_engine.verbs.growth import (
    GrowthAmbiguousEntityError,
    GrowthEndpointsMissingError,
    GrowthNonFiniteResultError,
)
from dfo_analysis_engine.verbs.join import (
    JoinAmbiguousKeyError,
    JoinNoCommonKeyColumnsError,
    JoinOutputCollisionError,
    JoinResultTooLargeError,
    JoinUnknownKeyError,
)
from dfo_analysis_engine.verbs.leave_out import (
    LeaveOutRuleError,
    LeftOutGroupWithoutMembersError,
    LeftOutMemberAbsentError,
    LeftOutMemberHeldError,
)
from dfo_analysis_engine.verbs.rank import RankAmbiguousEntityError, RankNoRowsInWindowError

__all__ = [
    "CompositeComponent",
    "composite_refusal",
    "places_apart_refusal",
    "refusal_for_engine_error",
]


@dataclass(frozen=True, kw_only=True)
class CompositeComponent:
    """One component of a composite root frame: what it contains (`role`) and its
    member statistical variables, as the root's manifest lists them under `trace.components`."""

    role: str
    stat_vars: tuple[str, ...]


def composite_refusal(
    refusal: Refusal, components: Iterable[Sequence[CompositeComponent]]
) -> Refusal:
    """`refusal`, or, when it refuses an input frame's several statistical variables and those are
    members of one of `components`' composites, the refusal naming that composite's
    components and the `get_data` read that sums them.

    `components` has each input's composite components, empty for an input of
    one table. A verb reading two frames refuses one side's statistical variables, so the
    composite whose components have them is the side refused. A refusal of a plain
    frame beside a composite stays the plain one.
    """
    if refusal.code is not RefusalCode.STAT_VAR_UNRESOLVED:
        return refusal
    distinct = refusal.fix.get("distinct_stat_vars") or []
    if len(distinct) < 2:
        return refusal
    for composite in components:
        members = {stat_var for component in composite for stat_var in component.stat_vars}
        if members.intersection(distinct):
            return Refusal.composite_stat_vars_unsummed(
                distinct_stat_vars=list(distinct),
                components=[
                    {"role": component.role, "stat_vars": len(component.stat_vars)}
                    for component in composite
                ],
            )
    return refusal


@dataclass(frozen=True, kw_only=True)
class _Vocabulary:
    """What a verb refuses and how it names its parameters.

    `errors` are the engine exceptions the verb refuses. `unit` names its unit
    pin, `entity` the parameter an unknown entity column is blamed on, and
    `composed` how a composed-unit sum names its side: not at all for a verb of
    one input, by `side` for `sum_of`, and by `side` over one cell for
    `share_of`, whose side computes over one row per key and period."""

    errors: tuple[type[Exception], ...]
    unit: str = "unit"
    entity: str = ""
    composed: Literal["none", "side", "cell"] = "none"


_LEFT_OR_RIGHT_UNIT = "left_unit or right_unit"


_NUMERATOR_OR_DENOMINATOR_UNIT = "numerator_unit or denominator_unit"


_NUMERATOR_OR_DENOMINATOR_ENTITY = "numerator_entity or denominator_entity"


_SLICE_PAIR_ERRORS: tuple[type[Exception], ...] = (
    CompareAmbiguousSliceError,
    ComparisonPeriodsDisjointError,
    CompareUnitMismatchError,
    CompareUnitUnboundError,
    CompareFacetMismatchError,
    CompareNonFiniteResultError,
    PairedNoKeyMatchedError,
    PairedUnknownColumnError,
    UnitNotPresentError,
    UnitHeterogeneousError,
    UnknownEntityColumnError,
    FacetHeterogeneousError,
    UntypedCodeGroupError,
    UntypedCodeMatchError,
)


_SLICE_PAIR = _Vocabulary(
    errors=_SLICE_PAIR_ERRORS, unit=_LEFT_OR_RIGHT_UNIT, entity="left_entity or right_entity"
)


# Refused exceptions by verb. `run_aggregate` raises the aggregate module's
# `StatVarUnresolvedError`. Every other verb raises `engine.common`'s.
_VERBS: Mapping[str, _Vocabulary] = {
    "aggregate": _Vocabulary(
        errors=(
            UnsupportedAggregationError,
            ComposedUnitSumError,
            UnknownGroupByColumnError,
            AggregateStatVarUnresolvedError,
            UnitNotPresentError,
            UnitHeterogeneousError,
            FacetHeterogeneousError,
            NonFiniteAggregateResultError,
            PlaceLevelsMixedError,
            LeaveOutRuleError,
            LeftOutMemberAbsentError,
            LeftOutMemberHeldError,
            LeftOutGroupWithoutMembersError,
        )
    ),
    "growth": _Vocabulary(
        errors=(
            UnknownEntityColumnError,
            StatVarUnresolvedError,
            UnitNotPresentError,
            UnitHeterogeneousError,
            FacetHeterogeneousError,
            GrowthAmbiguousEntityError,
            GrowthEndpointsMissingError,
            GrowthNonFiniteResultError,
            UntypedCodeGroupError,
        ),
        entity="entity_by",
    ),
    "rank": _Vocabulary(
        errors=(
            UnsupportedAggregationError,
            ComposedUnitSumError,
            UnknownEntityColumnError,
            StatVarUnresolvedError,
            UnitNotPresentError,
            UnitHeterogeneousError,
            FacetHeterogeneousError,
            RankNoRowsInWindowError,
            RankAmbiguousEntityError,
            NonFiniteAggregateResultError,
            PlaceLevelsMixedError,
        ),
        entity="rank_by",
    ),
    "filter": _Vocabulary(
        errors=(
            FilterUnknownColumnError,
            FilterPredicateTypeMismatchError,
            FilterPredicateValueTypeMismatchError,
            FilterPlaceLevelUnknownError,
            FilterValuesAbsentError,
            FilterUnitConversionUnsupportedError,
        )
    ),
    "compare": _SLICE_PAIR,
    "sum_of": _Vocabulary(
        errors=(*_SLICE_PAIR_ERRORS, ComposedUnitSumError),
        unit=_SLICE_PAIR.unit,
        entity=_SLICE_PAIR.entity,
        composed="side",
    ),
    "share_of": _Vocabulary(
        errors=(
            ShareOfGrainMismatchError,
            ShareOfKeyUnknownError,
            ShareOfKeyUnmatchedError,
            ShareOfNonFiniteResultError,
            ShareOfUnitMismatchError,
            ShareOfUnitUnboundError,
            ShareOfFacetMismatchError,
            StatVarUnresolvedError,
            UnitHeterogeneousError,
            UnitNotPresentError,
            UnknownEntityColumnError,
            FacetHeterogeneousError,
            PlaceLevelsMixedError,
            ComposedUnitSumError,
            UntypedCodeGroupError,
            UntypedCodeMatchError,
        ),
        unit=_NUMERATOR_OR_DENOMINATOR_UNIT,
        entity=_NUMERATOR_OR_DENOMINATOR_ENTITY,
        composed="cell",
    ),
    "quotient_of": _Vocabulary(
        errors=(
            QuotientOfSideUnitUnsupportedError,
            QuotientOfUnitMismatchError,
            QuotientOfNoKeyMatchedError,
            QuotientOfPeriodsDisjointError,
            QuotientOfZeroDenominatorError,
            NonFiniteCellError,
            StatVarUnresolvedError,
            UnitNotPresentError,
            UnitHeterogeneousError,
            UnknownEntityColumnError,
            FacetHeterogeneousError,
            PlaceLevelsMixedError,
            UntypedCodeGroupError,
            UntypedCodeMatchError,
        ),
        unit=_NUMERATOR_OR_DENOMINATOR_UNIT,
        entity=_NUMERATOR_OR_DENOMINATOR_ENTITY,
    ),
    "join": _Vocabulary(
        errors=(
            JoinUnknownKeyError,
            JoinAmbiguousKeyError,
            JoinOutputCollisionError,
            JoinNoCommonKeyColumnsError,
            JoinResultTooLargeError,
            StatVarUnresolvedError,
            UnitNotPresentError,
            UnitHeterogeneousError,
            FacetHeterogeneousError,
            UntypedCodeGroupError,
            UntypedCodeMatchError,
        ),
        unit=_LEFT_OR_RIGHT_UNIT,
    ),
}


def refusal_for_engine_error(
    verb: str,
    exc: Exception,
    *,
    lacking: Callable[[], Mapping[str, Sequence[int]]] | None = None,
) -> Refusal | None:
    """The refusal `verb` gives for `exc`, an exception its `run_<verb>` raised, or
    `None` when `exc` is none of the exceptions `verb` refuses, which then
    propagates as a failure of the engine. `lacking` gives the years each side of a ratio has no
    row in, which the refusal of two sides that share no period states.

    Raises:
        KeyError: `verb` is no verb.
    """
    vocabulary = _VERBS[verb]
    if not isinstance(exc, vocabulary.errors):
        return None
    refusal = _refusal(verb, vocabulary, exc)
    apart = isinstance(exc, ShareOfGrainMismatchError | QuotientOfPeriodsDisjointError)
    if apart and lacking is not None and (years := lacking()):
        return refusal.lacking_years(years)
    return refusal


def places_apart_refusal(
    units: Sequence[UnitCell], *, side: ComparedUnit, early: Mapping[str, PlaceCurrency]
) -> Refusal:
    """The refusal of one figure or ranking of several places, whose `units` are each in the currency
    of its place. `side` is what the first of them is read as, and `early` has the currency of each
    place with a year read before it had it: the `fix` then has the year `shared_from` which every
    such place does."""
    refusal = Refusal.unit_heterogeneous(parameter="unit", units=[*units])
    fix = dict(refusal.fix)
    if early:
        fix["shared_from"] = max(each.since for each in early.values())
        fix["places_before"] = sorted(early)
    return _telling_apart(replace(refusal, fix=fix), UnitVerdict("place", {"frame_ref": side}))


def _telling_apart(refusal: Refusal, verdict: UnitVerdict) -> Refusal:
    """`refusal` of two units with what `verdict` read of each side and why they are no one unit. Two
    units of which one is no money tell themselves apart."""
    sides = {slot: dict(each.about) for slot, each in verdict.sides.items()}
    match verdict.reason:
        case "place":
            found = {"sides": sides, "places_apart": True}
        case "series":
            found = {
                "sides": sides,
                "unlike_at": sorted(verdict.unlike_at),
                "alike_elsewhere": verdict.alike_elsewhere,
            }
        case _:
            money = bool(sides) and all(each.money for each in verdict.sides.values())
            found = {"sides": sides} if money else {}
    return replace(refusal, fix={**refusal.fix, **found})


def _refusal(verb: str, vocabulary: _Vocabulary, exc: Exception) -> Refusal:
    """`refusal_for_engine_error` for an exception `vocabulary` refuses."""
    match exc:
        case UnsupportedAggregationError():
            return Refusal.operation_uncovered(
                aggregation=exc.aggregation, supported=list(AGGREGATIONS)
            )
        case UnknownGroupByColumnError():
            return Refusal.role_ambiguous(
                parameter="group_by", columns=list(exc.columns), available=list(exc.available)
            )
        case UntypedCodeGroupError():
            return Refusal.untyped_code_group(
                parameter=exc.parameter, column=exc.column, role=exc.role, places=list(exc.places)
            )
        case UntypedCodeMatchError():
            return Refusal.untyped_code_match(
                parameter=exc.parameter, column=exc.column, role=exc.role, places=list(exc.places)
            )
        case UnknownEntityColumnError():
            return Refusal.role_ambiguous(
                parameter=vocabulary.entity,
                columns=list(exc.columns),
                available=list(exc.available),
            )
        case AggregateStatVarUnresolvedError() | StatVarUnresolvedError():
            return Refusal.stat_var_unresolved(
                reason=exc.reason, distinct_stat_vars=list(exc.distinct_stat_vars)
            )
        case UnitNotPresentError():
            return Refusal.unit_not_present(
                parameter=vocabulary.unit, pinned_unit=exc.pinned_unit, units=list(exc.units)
            )
        case UnitHeterogeneousError():
            return Refusal.unit_heterogeneous(parameter=vocabulary.unit, units=list(exc.units))
        case FacetHeterogeneousError():
            return Refusal.facet_heterogeneous(axis=exc.axis, values=list(exc.values))
        case PlaceLevelsMixedError():
            return Refusal.place_levels_mixed(
                column=exc.column,
                types=list(exc.types),
                whole_total=exc.whole_total,
                whole_class=exc.whole_class,
                member_count=exc.member_count,
                members=list(exc.members),
            )
        case ComposedUnitSumError():
            return Refusal.composed_unit_sum_unsupported(
                verb=verb,
                unit=exc.unit,
                side=None if vocabulary.composed == "none" else exc.side,
                sums_a_cell=vocabulary.composed == "cell",
            )
        case LeaveOutRuleError():
            return Refusal.op_spec_invalid(detail=exc.detail)
        case LeftOutMemberAbsentError():
            return Refusal.left_out_member_absent(exc.members)
        case LeftOutGroupWithoutMembersError():
            return Refusal.left_out_group_without_members(
                column=exc.column, member=exc.member, group=exc.group, earlier=exc.earlier
            )
        case LeftOutMemberHeldError():
            return Refusal.left_out_member_held(
                column=exc.column,
                member=exc.member,
                held_by=list(exc.held_by),
                earlier=exc.earlier,
            )
        case NonFiniteAggregateResultError():
            return Refusal.non_finite_result(group_key=exc.group_key, aggregation=exc.aggregation)
        case GrowthAmbiguousEntityError():
            return Refusal.role_ambiguous(
                parameter="entity_by", columns=list(exc.entity_by), available=list(exc.available)
            )
        case GrowthEndpointsMissingError():
            return Refusal.growth_gap_year(
                window_start=exc.window_start,
                window_end=exc.window_end,
                entity_count=exc.entity_count,
                missing_start=exc.missing_start,
                missing_end=exc.missing_end,
                suggested_window=list(exc.suggested_window),
                suggested_window_entities=exc.suggested_window_entities,
            )
        case GrowthNonFiniteResultError():
            return Refusal.growth_non_finite_result(
                entity_count=exc.entity_count,
                zero_or_sign_crossing_base=exc.zero_or_sign_crossing_base,
                non_finite=exc.non_finite,
            )
        case RankNoRowsInWindowError():
            return Refusal.stat_var_unresolved(reason=exc.reason, distinct_stat_vars=[])
        case RankAmbiguousEntityError():
            return Refusal.rank_rows_unreduced(
                rank_by=list(exc.rank_by), available=list(exc.available)
            )
        case FilterUnknownColumnError():
            return Refusal.role_ambiguous(
                parameter="predicates", columns=list(exc.columns), available=list(exc.available)
            )
        case FilterPredicateTypeMismatchError():
            return Refusal.filter_predicate_type_mismatch(
                column=exc.column, predicate_kind=exc.predicate_kind, actual_type=exc.actual_type
            )
        case FilterPredicateValueTypeMismatchError():
            return Refusal.filter_predicate_value_type_mismatch(
                column=exc.column, actual_type=exc.actual_type, expected_type=exc.expected_type
            )
        case FilterPlaceLevelUnknownError():
            return Refusal.filter_predicate_type_mismatch(
                column=exc.column, predicate_kind="place_level", actual_type="untyped place entity"
            )
        case FilterValuesAbsentError():
            return Refusal.filter_values_absent(column=exc.column, values=exc.values, held=exc.held)
        case FilterUnitConversionUnsupportedError():
            return Refusal.filter_unit_conversion_unsupported(
                column=exc.column, predicate_kind=exc.predicate_kind, actual_type=exc.actual_type
            )
        case PairedNoKeyMatchedError():
            return Refusal.slice_pair_no_key_matched(
                verb="compare" if verb == "compare" else "sum_of",
                left_keys=[dict(key) for key in exc.left_keys],
                right_keys=[dict(key) for key in exc.right_keys],
                left_key_count=exc.left_key_count,
                right_key_count=exc.right_key_count,
            )
        case _:
            return _two_sided_refusal(exc)


def _two_sided_refusal(exc: Exception) -> Refusal:
    """`_refusal` for the exceptions of the verbs that read two sides."""
    match exc:
        case CompareAmbiguousSliceError() if exc.by:
            return Refusal.paired_member_ambiguous(
                side=exc.side,
                members=list(exc.by),
                entity=list(exc.entity),
                available=list(exc.available),
            )
        case CompareAmbiguousSliceError():
            return Refusal.role_ambiguous(
                parameter=f"{exc.side}_entity",
                columns=list(exc.entity),
                available=list(exc.available),
            )
        case PairedUnknownColumnError():
            return Refusal.role_ambiguous(
                parameter="on",
                columns=list(exc.columns),
                available=list(exc.available),
                side=exc.side,
            )
        case ComparisonPeriodsDisjointError():
            return Refusal.comparison_periods_disjoint(
                left_periods=list(exc.left_periods), right_periods=list(exc.right_periods)
            )
        case CompareUnitMismatchError():
            refusal = Refusal.cross_frame_unit_mismatch(
                left_label="left",
                left_unit=exc.left_unit,
                right_label="right",
                right_unit=exc.right_unit,
            )
            return _telling_apart(refusal, exc.verdict)
        case CompareUnitUnboundError() | ShareOfUnitUnboundError():
            refusal = Refusal.cross_frame_unit_unbound(
                unbound_label=exc.unbound_side,
                bound_label=exc.bound_side,
                bound_unit=exc.bound_unit,
            )
            return _telling_apart(refusal, exc.verdict)
        case CompareFacetMismatchError():
            return Refusal.cross_frame_facet_mismatch(
                left_label="left",
                right_label="right",
                axis=exc.axis,
                left_ref=exc.left_ref,
                right_ref=exc.right_ref,
                stat_vars=exc.stat_vars,
                stat_var_count=exc.stat_var_count,
            )
        case CompareNonFiniteResultError():
            return Refusal.non_finite_result(
                group_key={"time_period": exc.time_period}, aggregation=exc.quantity
            )
        case ShareOfGrainMismatchError():
            return Refusal.share_of_grain_mismatch(
                numerator_periods=list(exc.numerator_periods),
                denominator_periods=list(exc.denominator_periods),
                key=dict(exc.key),
            )
        case ShareOfKeyUnknownError():
            return Refusal.share_of_key_unknown(
                column=exc.column,
                numerator_by=list(exc.numerator_by),
                denominator_by_keys=list(exc.denominator_by_keys),
            )
        case ShareOfKeyUnmatchedError():
            return Refusal.share_of_key_unmatched(
                numerator_keys=[dict(key) for key in exc.numerator_keys],
                denominator_keys=[dict(key) for key in exc.denominator_keys],
                numerator_key_count=exc.numerator_key_count,
                denominator_key_count=exc.denominator_key_count,
                totals_left_out=exc.totals_left_out,
            )
        case ShareOfNonFiniteResultError():
            # A zero denominator is retryable over another denominator. An
            # overflow is not.
            if exc.reason == "zero denominator":
                return Refusal.share_of_zero_denominator(time_period=exc.time_period)
            return Refusal.non_finite_result(
                group_key={"time_period": exc.time_period}, aggregation="share_of"
            )
        case ShareOfUnitMismatchError() | QuotientOfUnitMismatchError():
            refusal = Refusal.cross_frame_unit_mismatch(
                left_label="numerator",
                left_unit=exc.numerator_unit,
                right_label="denominator",
                right_unit=exc.denominator_unit,
            )
            return _telling_apart(refusal, exc.verdict)
        case ShareOfFacetMismatchError():
            return Refusal.cross_frame_facet_mismatch(
                left_label="numerator",
                right_label="denominator",
                axis=exc.axis,
                left_ref=exc.numerator_ref,
                right_ref=exc.denominator_ref,
                stat_vars=(exc.stat_var,),
            )
        case QuotientOfSideUnitUnsupportedError():
            return Refusal.quotient_of_side_unit_unsupported(
                side=exc.side, reason=exc.reason, unit=exc.unit
            )
        case QuotientOfNoKeyMatchedError():
            return Refusal.quotient_of_no_key_matched(
                numerator_keys=[dict(key) for key in exc.numerator_keys],
                denominator_keys=[dict(key) for key in exc.denominator_keys],
                numerator_key_count=exc.numerator_key_count,
                denominator_key_count=exc.denominator_key_count,
                totals_left_out=exc.totals_left_out,
            )
        case QuotientOfPeriodsDisjointError():
            return Refusal.comparison_periods_disjoint(
                left_periods=list(exc.numerator_periods),
                right_periods=list(exc.denominator_periods),
                left_label="numerator",
                right_label="denominator",
            )
        case QuotientOfZeroDenominatorError():
            return Refusal.quotient_of_zero_denominator(
                time_periods=list(exc.time_periods), cell_count=exc.cell_count
            )
        case NonFiniteCellError():
            # quotient_of leaves a zero denominator out, so this is an overflow.
            return Refusal.non_finite_result(
                group_key={"time_period": exc.time_period}, aggregation="quotient_of"
            )
        case JoinUnknownKeyError():
            return Refusal.role_ambiguous(
                parameter=exc.parameter, columns=list(exc.columns), available=list(exc.available)
            )
        case JoinAmbiguousKeyError():
            return Refusal.role_ambiguous(
                parameter="join_keys", columns=list(exc.key_columns), available=list(exc.available)
            )
        case JoinOutputCollisionError():
            return Refusal.join_output_collision(
                left_stat_var=exc.left_stat_var, right_stat_var=exc.right_stat_var
            )
        case JoinNoCommonKeyColumnsError():
            return Refusal.join_no_common_key_columns(
                left_columns=list(exc.left_columns), right_columns=list(exc.right_columns)
            )
        case JoinResultTooLargeError():
            return Refusal.frame_too_large_on_write(
                reason=f"frame has {exc.row_count} rows, over this store's {exc.ceiling}-row ceiling"
            )
    raise TypeError(f"no refusal for {type(exc).__name__}")
