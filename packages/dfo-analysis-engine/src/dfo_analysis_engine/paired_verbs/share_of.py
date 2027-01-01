"""`share_of`: numerator over denominator in per cent, per key and period.

A side with several rows per period is summed, since a denominator is often a deliberate total.
Units must match, and so must facets when both sides have one `StatVar`. `numerator_by` keys the
sum. `denominator_by` pairs columns by name, never by position, since array parameters are sorted
independently; empty means one pooled denominator per period. A zero denominator refuses, and
unpaired keys and periods are recorded. A composed unit allows one row per cell only, since per-head
numbers have no total. `stat_var` and `PERCENT_UNIT` let a computed share plot beside a published
one.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel, unit_cell_array
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    agreed_cells,
    attribute_column,
    cells_of,
    coded,
    constant,
    no_sets,
    release_freed_memory,
    reported,
    reporters_of,
    summed_sets_of,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    KeyPairs,
    PooledParties,
    combine_exclusions,
    cross_side_differing_facet_axes,
    cross_side_one_sided_facet_axes,
    first_cross_side_facet_mismatch,
    frame_keeping_role_types,
)
from dfo_analysis_engine.kernel.compared_units import ComparesUnits, UnitVerdict, compare_cells
from dfo_analysis_engine.kernel.memberships import Memberships, PartOfNoWhole, ShareFault
from dfo_analysis_engine.kernel.party_totals import SAME_TOTAL
from dfo_analysis_engine.paired_verbs.two_sided import (
    DenominatorByPartialError,
    KeyPeriods,
    NonFiniteCellError,
    ResultCoverage,
    SideSums,
    SummedRows,
    denominator_key_columns,
    divide_cell,
    key_sample,
    keys_of_totals_left_out,
    pair_periods,
    record_unmatched_keys,
    record_unmatched_periods,
    refuse_untyped_key_matches,
    result_coverage,
    rows_of_totals,
    split_keys,
    sum_side,
    sum_sides,
    totals_only_one_side_keeps,
    totals_the_whole_lacks,
)
from dfo_analysis_engine.verbs.side_read import SideRead, same_names
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT


class ShareOfGrainMismatchError(Exception):
    """No numerator key shares a period with its group. `key` is set only when there is exactly one.
    Both tuples empty means a side matched no row.
    """

    def __init__(
        self,
        *,
        numerator_periods: Sequence[str],
        denominator_periods: Sequence[str],
        key: Sequence[tuple[str, str]] = (),
    ) -> None:
        self.numerator_periods = tuple(numerator_periods)
        self.denominator_periods = tuple(denominator_periods)
        self.key = tuple(key)
        super().__init__(
            f"numerator periods {self.numerator_periods!r} share none with denominator "
            f"periods {self.denominator_periods!r} for key {dict(self.key)!r}"
        )


class ShareOfNonFiniteResultError(Exception):
    """A period's denominator summed to zero, or the ratio overflowed."""

    def __init__(self, *, time_period: str, reason: str) -> None:
        self.time_period = time_period
        self.reason = reason
        super().__init__(f"non-finite share for period {time_period!r}: {reason}")


class ShareOfUnitMismatchError(Exception):
    """The two sides resolved to different units."""

    def __init__(
        self,
        *,
        numerator_unit: UnitCell | None,
        denominator_unit: UnitCell | None,
        verdict: UnitVerdict,
    ) -> None:
        self.numerator_unit = numerator_unit
        self.denominator_unit = denominator_unit
        self.verdict = verdict
        super().__init__(
            f"numerator resolved to unit {numerator_unit!r}, denominator to {denominator_unit!r}"
        )


class ShareOfUnitUnboundError(Exception):
    """One side never declared a unit, and inheriting the other's would state what its rows never
    did.
    """

    def __init__(
        self, *, unbound_side: str, bound_side: str, bound_unit: UnitCell, verdict: UnitVerdict
    ) -> None:
        self.unbound_side = unbound_side
        self.bound_side = bound_side
        self.bound_unit = bound_unit
        self.verdict = verdict
        super().__init__(
            f"{unbound_side} side's own rows leave `unit` unbound; {bound_side} resolved "
            f"to {bound_unit!r}"
        )


class ShareOfFacetMismatchError(Exception):
    """Both sides have one `stat_var` but disagree on a facet axis, which mixes two sources."""

    def __init__(
        self, *, axis: str, numerator_ref: str, denominator_ref: str, stat_var: str
    ) -> None:
        self.axis = axis
        self.numerator_ref = numerator_ref
        self.denominator_ref = denominator_ref
        self.stat_var = stat_var
        super().__init__(
            f"both sides hold {stat_var!r}; numerator resolved facet {axis!r} to "
            f"{numerator_ref!r}, denominator to {denominator_ref!r}"
        )


class ShareOfKeyUnknownError(Exception):
    """A non-empty `denominator_by` leaves out `column`, the first such `numerator_by` column."""

    def __init__(
        self, *, column: str, numerator_by: Sequence[str], denominator_by_keys: Sequence[str]
    ) -> None:
        self.column = column
        self.numerator_by = tuple(numerator_by)
        self.denominator_by_keys = tuple(denominator_by_keys)
        super().__init__(
            f"denominator_by does not cover numerator_by column {column!r}; "
            f"denominator_by names: {self.denominator_by_keys!r}"
        )


class ShareOfKeyUnmatchedError(Exception):
    """No numerator key has a denominator group. `totals_left_out` are numerator group totals that
    the denominator left out.
    """

    def __init__(
        self,
        *,
        numerator_keys: Sequence[KeyPairs],
        denominator_keys: Sequence[KeyPairs],
        numerator_key_count: int,
        denominator_key_count: int,
        totals_left_out: Sequence[str] = (),
    ) -> None:
        self.numerator_keys = tuple(numerator_keys)
        self.denominator_keys = tuple(denominator_keys)
        self.numerator_key_count = numerator_key_count
        self.denominator_key_count = denominator_key_count
        self.totals_left_out = tuple(totals_left_out)
        super().__init__(
            f"none of the numerator's {numerator_key_count} key(s) has a denominator group "
            f"among the denominator's {denominator_key_count}"
        )


@dataclass(frozen=True, kw_only=True)
class PeriodShare:
    """Read by `time_period` and `key`, never by row order. `key` is `()` for an un-keyed call."""

    time_period: str
    numerator_value: float
    denominator_value: float
    percent: float
    key: KeyPairs = ()


@dataclass(frozen=True, kw_only=True)
class ShareOfResult:
    """A `share_of` result. Periods and coverage read as in `QuotientOfResult`.

    `dropped_key_count` counts `unmatched_keys` and `keys_without_shared_period` only.
    `reporters_summed` is the most overlapping reporters one side's sum adds, 0 for none; a row's
    reporter cell follows the numerator alone, whose figure it states. `outside` has the rows, by
    number, that are no share of the denominator.
    """

    frame: Frame
    stat_var: str
    numerator_stat_var: str
    denominator_stat_var: str
    numerator_resolved_unit: UnitCell | None
    denominator_resolved_unit: UnitCell | None
    numerator_facet_selections: tuple[FacetSelection, ...]
    denominator_facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    numerator_periods: tuple[str, ...]
    denominator_periods: tuple[str, ...]
    matched_periods: tuple[str, ...]
    numerator_coverage_fraction: float
    denominator_coverage_fraction: float
    period_shares: tuple[PeriodShare, ...]
    unmatched_keys: tuple[KeyPairs, ...] = ()
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    numerator_only_periods: tuple[KeyPeriods, ...] = ()
    denominator_only_periods: tuple[KeyPeriods, ...] = ()
    coverage: ResultCoverage = field(default_factory=ResultCoverage)
    exclusions: Exclusions = field(default_factory=Exclusions)
    numerator_pooled: tuple[PooledParties, ...] = ()
    denominator_pooled: tuple[PooledParties, ...] = ()
    keys_of_totals_left_out: tuple[KeyPairs, ...] = field(
        default=(), repr=False, metadata={NOT_A_FACT: True}
    )
    reporters_summed: int = field(default=0, metadata={NOT_A_FACT: True})
    summed_reporters: pa.Array = field(
        default_factory=no_sets, repr=False, metadata={NOT_A_FACT: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})
    outside: Mapping[int, PartOfNoWhole] = field(
        default_factory=dict, repr=False, metadata={NOT_A_FACT: True}
    )

    @property
    def dropped_key_count(self) -> int:
        return len(self.unmatched_keys) + len(self.keys_without_shared_period)


@dataclass(frozen=True, kw_only=True)
class DividedAmounts:
    """The two amounts of each share row, kept apart from `ShareOfResult` so its lists can be freed."""

    rows: pa.Table
    part_stat_var: str
    whole_stat_var: str
    part_unit: UnitCell | None
    whole_unit: UnitCell | None

    def beside(self, frame: Frame) -> DividedAmounts | None:
        """Row for row of `frame`, null where the share has no such row, or None where it has none
        of them.
        """
        names = self.rows.column_names[:-2]
        if not set(names) <= set(frame.columns):
            return None
        keys = {name: _key_cells(frame.table.column(name)) for name in names}
        rows = pa.table({**keys, "row": pa.array(range(frame.num_rows), pa.int64())})
        found = rows.join(self.rows, keys=names, join_type="left outer").sort_by("row")
        found = found.select(self.rows.column_names)
        if found.column("part").null_count == frame.num_rows:
            return None
        return replace(self, rows=found)


def _key_cells(cells: pa.ChunkedArray) -> pa.ChunkedArray:
    """A join matches no null, so a missing member is the empty text."""
    return cells.cast(pa.string()).fill_null(pa.scalar(""))


def divided_amounts(result: ShareOfResult) -> DividedAmounts:
    shares = result.period_shares
    roles = [column for column, _ in shares[0].key] if shares else []
    columns = {
        TIME_PERIOD_COLUMN: pa.array((each.time_period for each in shares), pa.string()),
        **{
            role: pa.array((each.key[index][1] or "" for each in shares), pa.string())
            for index, role in enumerate(roles)
        },
        "part": pa.array((each.numerator_value for each in shares), pa.float64()),
        "whole": pa.array((each.denominator_value for each in shares), pa.float64()),
    }
    return DividedAmounts(
        rows=pa.table(columns),
        part_stat_var=result.numerator_stat_var,
        whole_stat_var=result.denominator_stat_var,
        part_unit=result.numerator_resolved_unit,
        whole_unit=result.denominator_resolved_unit,
    )


def _exceeding_whole_warnings(period_shares: Sequence[PeriodShare]) -> tuple[str, ...]:
    """A share above 100 per cent means the numerator is no part of the denominator, such as gross
    over net, or something counts twice.
    """
    above = [share for share in period_shares if share.percent > 100.0]
    if not above:
        return ()
    largest = max(above, key=lambda share: share.percent)
    return (
        f"share_exceeds_whole: {len(above)} share(s) above 100%, the largest "
        f"{largest.percent:.1f}% in {largest.time_period}; the numerator is not a part of "
        "the denominator",
    )


def _differing_facet_warning(axis: str, numerator_ref: str, denominator_ref: str) -> str:
    """Must fit `refusal.MAX_LABEL_CHARS` with refs of 45 characters, the digest's cap on a warning
    line.
    """
    return (
        f"facet {axis!r} differs: numerator {numerator_ref!r}, denominator "
        f"{denominator_ref!r}; two stat_vars, each keeps its own"
    )


def _one_sided_facet_warning(
    axis: str, numerator_ref: str | None, denominator_ref: str | None
) -> str:
    """Says whether the other side's value reaches the result, which has only the numerator's
    facets.
    """
    if numerator_ref is not None:
        return (
            f"facet {axis!r} was left unbound on the denominator's own rows; the "
            f"numerator's own declared value {numerator_ref!r} is what the trace's own "
            "resolved_facets record."
        )
    return (
        f"facet {axis!r} was left unbound on the numerator's own rows; the "
        f"denominator's own declared value {denominator_ref!r} exists but the trace's "
        "own resolved_facets record carries no value for this axis (share_of's own "
        "resolved_facets always reflects the numerator's own facet selections)."
    )


@contextmanager
def _share_of_refusals() -> Generator[None]:
    try:
        yield
    except NonFiniteCellError as exc:
        raise ShareOfNonFiniteResultError(time_period=exc.time_period, reason=exc.reason) from exc
    except DenominatorByPartialError as exc:
        raise ShareOfKeyUnknownError(
            column=exc.column,
            numerator_by=exc.numerator_by,
            denominator_by_keys=exc.denominator_by_keys,
        ) from exc


def run_share_of(
    numerator_frame: Frame,
    denominator_frame: Frame,
    *,
    stat_var: str,
    numerator_entity: Mapping[str, str],
    denominator_entity: Mapping[str, str],
    numerator_by: Sequence[str] = (),
    denominator_by: Mapping[str, str] | None = None,
    numerator_pinned_unit: UnitCell | None = None,
    denominator_pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    memberships: Memberships | None = None,
    summed: SummedRows | None = None,
    compare_units: ComparesUnits = compare_cells,
) -> ShareOfResult:
    """Compute the numerator's share of the denominator per matched (key, period), in per cent.

    `memberships` is used as `without_party_totals`'s members, and `summed` is told the rows of each
    side. `compare_units` defaults to comparing unit cells.
    """
    numerator_by = tuple(numerator_by)
    denominator_by = dict(denominator_by or {})

    with _share_of_refusals():
        denominator_columns = denominator_key_columns(
            numerator_by=numerator_by, denominator_by=denominator_by
        )
        numerator, denominator = sum_sides(
            lambda whole_lacks: sum_side(
                numerator_frame,
                side="numerator",
                entity=numerator_entity,
                by=numerator_by,
                pinned_unit=numerator_pinned_unit,
                memberships=memberships,
                summed=summed,
                whole_lacks=whole_lacks,
            ),
            lambda: sum_side(
                denominator_frame,
                side="denominator",
                entity=denominator_entity,
                by=denominator_columns,
                pinned_unit=denominator_pinned_unit,
                numerator_by=numerator_by,
                memberships=memberships,
                summed=summed,
            ),
            pooled=memberships is not None and not denominator_columns,
        )
    refuse_untyped_key_matches(
        numerator_frame,
        denominator_frame,
        numerator=numerator,
        denominator=denominator,
        numerator_by=numerator_by,
        denominator_columns=denominator_columns,
    )
    # `sum_side` records only keys that a row produced, so `()` is added for an un-keyed call with
    # no rows, for the grain check below to run.
    numerator_cells = numerator.cells if numerator_by else numerator.cells.with_key(())
    denominator_cells = denominator.cells if denominator_columns else denominator.cells.with_key(())
    numerator_unit, denominator_unit = numerator.unit, denominator.unit
    numerator_facets = numerator.facet_selections
    denominator_facets = denominator.facet_selections

    # A keyed numerator that matched nothing must refuse, not return an empty success.
    if numerator_by and not numerator_cells.keys:
        if memberships is not None and (lacking := totals_the_whole_lacks(numerator)):
            raise ShareOfKeyUnmatchedError(
                numerator_keys=(),
                denominator_keys=(),
                numerator_key_count=0,
                denominator_key_count=len(denominator_cells.keys),
                totals_left_out=lacking,
            )
        raise ShareOfGrainMismatchError(numerator_periods=(), denominator_periods=())

    # Only with rows on both sides: an empty slice resolves to no unit or facet and would read as a
    # mismatch. The grain check below names that fault.
    numerator_has_rows = len(numerator_cells) > 0
    denominator_has_rows = len(denominator_cells) > 0
    cross_side_facet_warnings: tuple[str, ...] = ()
    if numerator_has_rows and denominator_has_rows:
        if (verdict := compare_units(numerator_unit, denominator_unit)).reason is not None:
            if numerator_unit is None and denominator_unit is not None:
                raise ShareOfUnitUnboundError(
                    unbound_side="numerator",
                    bound_side="denominator",
                    bound_unit=denominator_unit,
                    verdict=verdict,
                )
            if denominator_unit is None and numerator_unit is not None:
                raise ShareOfUnitUnboundError(
                    unbound_side="denominator",
                    bound_side="numerator",
                    bound_unit=numerator_unit,
                    verdict=verdict,
                )
            raise ShareOfUnitMismatchError(
                numerator_unit=numerator_unit, denominator_unit=denominator_unit, verdict=verdict
            )

        facet_mismatch = first_cross_side_facet_mismatch(
            numerator_facets,
            denominator_facets,
            left_stat_vars=(numerator.stat_var,),
            right_stat_vars=(denominator.stat_var,),
        )
        if facet_mismatch is not None:
            axis, numerator_ref, denominator_ref = facet_mismatch
            raise ShareOfFacetMismatchError(
                axis=axis,
                numerator_ref=numerator_ref,
                denominator_ref=denominator_ref,
                stat_var=numerator.stat_var,
            )

        # The trace records only the numerator's facet selections, so one-sided axes are worded
        # here. Axes with different values reach here only for different statistical variables.
        cross_side_facet_warnings = (
            *(
                _differing_facet_warning(axis, numerator_ref, denominator_ref)
                for axis, numerator_ref, denominator_ref in cross_side_differing_facet_axes(
                    numerator_facets, denominator_facets
                )
            ),
            *(
                _one_sided_facet_warning(axis, numerator_ref, denominator_ref)
                for axis, numerator_ref, denominator_ref in cross_side_one_sided_facet_axes(
                    numerator_facets, denominator_facets
                )
            ),
        )

    # Pooled: every numerator key shares the group `()`. Otherwise a key pairs with the same values,
    # `denominator_columns` being in `numerator_by`'s order.
    pooled = not denominator_columns
    paired_keys, unmatched_keys = split_keys(
        sorted(numerator_cells.keys), denominator_cells.keys, pooled=pooled
    )
    if not paired_keys:
        raise ShareOfKeyUnmatchedError(
            numerator_keys=key_sample(numerator_cells.keys, numerator_by),
            denominator_keys=key_sample(denominator_cells.keys, denominator_columns),
            numerator_key_count=len(numerator_cells.keys),
            denominator_key_count=len(denominator_cells.keys),
            totals_left_out=()
            if memberships is None
            else totals_only_one_side_keeps(
                numerator_cells.keys, numerator_by, denominator.exclusions, denominator_columns
            ),
        )
    pairing = pair_periods(
        numerator_cells,
        denominator_cells,
        numerator_by=numerator_by,
        paired_keys=paired_keys,
        pooled=pooled,
    )
    # No shared period, including two empty sides, leaves no share to report.
    if not pairing.matched_periods:
        unshared = pairing.keys_without_shared_period
        raise ShareOfGrainMismatchError(
            numerator_periods=pairing.numerator_periods,
            denominator_periods=pairing.denominator_periods,
            key=unshared[0] if len(unshared) == 1 else (),
        )
    percents = _percents(
        numerator_cells.value.take(pairing.matched),
        denominator_cells.value.take(pairing.matched_denominator),
        periods=numerator_cells.period.take(pairing.matched),
        names=numerator_cells.periods,
    )
    # Read everything off the cells before building the output frame, so the sides are freed before
    # its sort.
    coverage = result_coverage(
        numerator_cells,
        denominator,
        cells=pairing.matched,
        groups=pairing.matched_denominator,
        keyed=bool(numerator_by),
    )
    exclusions = record_unmatched_periods(
        record_unmatched_keys(
            combine_exclusions(numerator.exclusions, denominator.exclusions),
            numerator=numerator,
            numerator_by=numerator_by,
            keys=unmatched_keys,
        ),
        pairing,
        numerator=numerator,
        denominator=denominator,
        numerator_by=numerator_by,
        denominator_columns=denominator_columns,
    )
    numerator_pooled = numerator.pooled_over(pairing.matched)
    denominator_pooled = denominator.pooled_over(pairing.matched_denominator)
    reads = (
        numerator.read(
            pairing.matched,
            frame=numerator_frame,
            slot="frame_ref",
            names=same_names(numerator_by, keeps_variable=False),
        ),
        denominator.read(
            pairing.matched_denominator,
            frame=denominator_frame,
            slot="denominator_frame_ref",
            names=dict(zip(denominator_columns, numerator_by, strict=False)),
        ),
    )
    numerator_members = numerator.members(pairing.matched, overlapping=overlapping_reporters)
    denominator_members = denominator.members(
        pairing.matched_denominator, overlapping=overlapping_reporters
    )
    numerator_values = numerator_cells.value.take(pairing.matched)
    denominator_values = denominator_cells.value.take(pairing.matched_denominator)
    keys, key_codes = numerator_cells.keys, numerator_cells.key.take(pairing.matched)
    periods, period_codes = numerator_cells.periods, numerator_cells.period.take(pairing.matched)
    numerator_stat_var, denominator_stat_var = numerator.stat_var, denominator.stat_var
    warnings = (*numerator.warnings, *denominator.warnings)
    numerator_periods, denominator_periods = pairing.numerator_periods, pairing.denominator_periods
    matched_periods = pairing.matched_periods
    numerator_coverage_fraction = pairing.numerator_coverage_fraction
    denominator_coverage_fraction = pairing.denominator_coverage_fraction
    keys_without_shared_period = pairing.keys_without_shared_period
    total_keys = keys_of_totals_left_out(
        numerator_cells.keys, numerator_by, denominator.exclusions, denominator_columns
    )
    numerator_only_periods = pairing.numerator_only_periods
    denominator_only_periods = pairing.denominator_only_periods
    outside = _outside_the_whole(
        numerator, denominator, cells=pairing.matched, wholes=pairing.matched_denominator
    )
    del numerator, denominator, numerator_cells, denominator_cells, pairing

    count = len(percents)
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(
            {
                STAT_VAR_COLUMN: constant(stat_var, count),
                TIME_PERIOD_COLUMN: coded(periods, period_codes),
                VALUE_COLUMN: percents,
                UNIT_COLUMN: unit_cell_array(PERCENT_UNIT, count),
                **{
                    column: pa.array([key[index] for key in keys], type=pa.string()).take(key_codes)
                    for index, column in enumerate(numerator_by)
                },
                **attribute_column(
                    agreed_cells(
                        cells_of(numerator_members),
                        cells_of(denominator_members),
                        overlapping=overlapping_reporters,
                        carried=(0,),
                    )
                ),
            },
            role_keys=numerator_by,
            source=numerator_frame,
        )
    )
    release_freed_memory(rows=count)
    key_pairs = [tuple(zip(numerator_by, key, strict=True)) for key in keys]
    period_shares = tuple(
        PeriodShare(
            time_period=periods[period],
            numerator_value=numerator_value,
            denominator_value=denominator_value,
            percent=percent,
            key=key_pairs[key],
        )
        for key, period, numerator_value, denominator_value, percent in zip(
            cast("list[int]", key_codes.to_pylist()),
            cast("list[int]", period_codes.to_pylist()),
            cast("list[float]", numerator_values.to_pylist()),
            cast("list[float]", denominator_values.to_pylist()),
            cast("list[float]", percents.to_pylist()),
            strict=True,
        )
    )
    return ShareOfResult(
        frame=output_frame,
        stat_var=stat_var,
        numerator_stat_var=numerator_stat_var,
        denominator_stat_var=denominator_stat_var,
        numerator_resolved_unit=numerator_unit,
        denominator_resolved_unit=denominator_unit,
        numerator_facet_selections=numerator_facets,
        denominator_facet_selections=denominator_facets,
        warnings=tuple(
            dict.fromkeys(
                (
                    *warnings,
                    *cross_side_facet_warnings,
                    *_exceeding_whole_warnings(period_shares),
                )
            )
        ),
        numerator_periods=numerator_periods,
        denominator_periods=denominator_periods,
        matched_periods=matched_periods,
        numerator_coverage_fraction=numerator_coverage_fraction,
        denominator_coverage_fraction=denominator_coverage_fraction,
        period_shares=period_shares,
        unmatched_keys=tuple(tuple(zip(numerator_by, key, strict=True)) for key in unmatched_keys),
        keys_of_totals_left_out=total_keys,
        keys_without_shared_period=keys_without_shared_period,
        numerator_only_periods=numerator_only_periods,
        denominator_only_periods=denominator_only_periods,
        coverage=coverage,
        exclusions=exclusions,
        numerator_pooled=numerator_pooled,
        denominator_pooled=denominator_pooled,
        reporters_summed=reporters_of(numerator_members, denominator_members),
        summed_reporters=summed_sets_of(numerator_members, denominator_members),
        reporter_cells=reporter_cells,
        reads=reads,
        outside=_by_row(outside, output_frame, by=numerator_by) if outside else {},
    )


def _outside_the_whole(
    numerator: SideSums, denominator: SideSums, *, cells: pa.Array, wholes: pa.Array
) -> dict[tuple[str, ...], PartOfNoWhole]:
    """A figure with a group total row the denominator left out, larger than the denominator's
    amounts of its sign together, can be no part of them.
    """
    if not denominator.totals_left_out:
        return {}
    values = denominator.table.column(VALUE_COLUMN).combine_chunks()
    signs = array_kernel("sign", denominator.cells.value)
    signed = array_kernel("multiply", values, signs.take(denominator.row_cells))
    alike = pa.table({"cell": denominator.row_cells, "value": signed})
    alike = alike.filter(array_kernel("greater", signed, 0.0))
    most = alike.group_by("cell").aggregate([("value", "sum")])
    at = array_kernel("index_in", wholes, value_set=most.column("cell").combine_chunks())
    larger = array_kernel(
        "greater",
        array_kernel("multiply", numerator.cells.value.take(cells), signs.take(wholes)),
        array_kernel(
            "multiply", most.column("value_sum").combine_chunks().take(at), 1 + SAME_TOTAL
        ),
    )
    if not scalar_kernel("any", larger, min_count=0).as_py():
        return {}
    rows = array_kernel("is_in", numerator.row_cells, value_set=cells.filter(larger))
    found: dict[tuple[str, ...], PartOfNoWhole] = {}
    for role, left_out in denominator.totals_left_out.items():
        if role not in numerator.table.column_names:
            continue
        of_total = array_kernel("and", rows, rows_of_totals(numerator.table, left_out, role=role))
        parties = numerator.table.column(role).filter(of_total).to_pylist()
        figures = numerator.cells.pairs(numerator.row_cells.filter(of_total))
        for party, (key, period) in zip(parties, figures, strict=True):
            found.setdefault(
                (*key, period),
                PartOfNoWhole(
                    ShareFault.LARGER,
                    series=(numerator.stat_var, denominator.stat_var),
                    refs=(cast("str", party),),
                    dimension=role,
                    period=period,
                ),
            )
    return found


def _by_row(
    outside: Mapping[tuple[str, ...], PartOfNoWhole], frame: Frame, *, by: Sequence[str]
) -> dict[int, PartOfNoWhole]:
    columns = [frame.table.column(name).to_pylist() for name in (*by, TIME_PERIOD_COLUMN)]
    return {
        row: outside[figure]
        for row, figure in enumerate(zip(*columns, strict=True))
        if figure in outside
    }


def _percents(
    numerator_values: pa.Array,
    denominator_values: pa.Array,
    *,
    periods: pa.Array,
    names: Sequence[str],
) -> pa.Array:
    """Refuses (`ShareOfNonFiniteResultError`) at the first cell with a zero denominator or
    overflow.
    """
    quotients = array_kernel("divide", numerator_values, denominator_values)
    percents = array_kernel("multiply", array_kernel("add", quotients, 0.0), 100.0)
    failing = array_kernel(
        "or",
        array_kernel("equal", denominator_values, 0.0),
        array_kernel("invert", array_kernel("is_finite", percents)),
    )
    first = cast("int", scalar_kernel("index", failing, value=True).as_py())
    if first >= 0:
        period = names[cast("int", periods[first].as_py())]
        with _share_of_refusals():
            divide_cell(
                numerator_value=cast("float", numerator_values[first].as_py()),
                denominator_value=cast("float", denominator_values[first].as_py()),
                time_period=period,
            )
        raise ShareOfNonFiniteResultError(time_period=period, reason="overflow")
    return percents
