"""The `quotient_of` engine: one slice divided by another per key and
period, in the unit the two sides compose.

Each side is summed as `share_of` sums it (`dfo_analysis_engine.paired_verbs.two_sided.
sum_side`): `frame_ref` (or `denominator_frame_ref`) narrowed by an `entity`
binding, unit and facets resolved over that slice, then one `sums.summed_total` per
(key, period). `numerator_by` and `denominator_by` key the sum and pair the
sides by column name as they do for `share_of`. An empty `denominator_by` is
one pooled denominator every numerator key divides by.

Units: any pair of sides divides, except for a caller whose `compare_units` finds two
unlike units of money (`QuotientOfUnitMismatchError`). Every output row includes
`ComposedUnit(numerator part, denominator part)`, where a side's part is its
resolved unit, or `StatVarPart(<the side's StatVar>)` when none of its rows
declares one (GDP in `dcid:USDollar` over `dcid:Count_Person` reads "US
dollars per person"). A composed unit has one level, so a side whose
resolved unit is itself composed refuses (`QuotientOfSideUnitUnsupportedError`).

Facets: a quotient across two datasets differs in `provenance` and
`measurementMethod` by construction, so an axis the sides disagree on, or
that one side alone declares, is a warning. The result includes an axis only
where both sides declare the same value (`dfo_analysis_engine.kernel.common.
agreed_facets`, `sum_of`'s policy).

Periods and keys follow the proceeding side of the partial-overlap policy in
`dfo_analysis_engine.kernel.common`. Each numerator key divides over the periods it
shares with its denominator group, and every (key, period) a paired key or
its group has outside that intersection is recorded as a
`period_unmatched` exclusion with its side. A numerator key with no
denominator group is left out and recorded as `unmatched_key`, the reason
`join` records for a key one side lacks. A matched cell whose denominator
sums to exactly zero has no quotient: it is left out and recorded as
`zero_denominator`, and nothing is divided by zero.

A dropped key is a numerator key the result has no row for. There are
three kinds, and `QuotientOfResult` names each: a key with no denominator
group, a key sharing no period with its group, and a key whose every
matched cell has a zero denominator.

Three calls have no row to return and refuse: both sides have keys and none
pairs (`QuotientOfNoKeyMatchedError`). No key shares a period with its
group, or a side's slice has no row
(`QuotientOfPeriodsDisjointError`), and every matched cell has a zero
denominator (`QuotientOfZeroDenominatorError`).

`stat_var` on every result row is the caller-supplied `stat_var`, the
operation's ref, since one variable over another is a third.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel, unit_cell_array
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    StatVarPart,
    UnitCell,
    UnitPart,
)

from dfo_analysis_engine.kernel.columnar import (
    agreed_cells,
    attribute_column,
    cells_of,
    code_sums,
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
    agreed_facets,
    combine_exclusions,
    facet_columns,
    frame_keeping_role_types,
    require_single_stat_var,
)
from dfo_analysis_engine.kernel.compared_units import ComparesUnits, UnitVerdict
from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.paired_verbs.two_sided import (
    Cells,
    Key,
    KeyPeriods,
    NonFiniteCellError,
    ResultCoverage,
    Side,
    SideSums,
    SummedRows,
    denominator_key_columns,
    divide_cell,
    key_sample,
    keys_of_totals_left_out,
    pair_periods,
    period_names,
    record_cells,
    record_unmatched_keys,
    record_unmatched_periods,
    refuse_untyped_key_matches,
    result_coverage,
    split_keys,
    sum_side,
    sum_sides,
    totals_only_one_side_keeps,
    totals_the_whole_lacks,
)
from dfo_analysis_engine.verbs.aggregate import ComposedUnitSumError
from dfo_analysis_engine.verbs.side_read import SideRead, same_names


class QuotientOfSideUnitUnsupportedError(Exception):
    """`side` cannot be one part of a composed unit. `reason` is `composed`:
    the side's resolved unit is itself a `ComposedUnit` (`unit`), a quotient
    already, and a composed unit has no composed part.
    """

    def __init__(self, *, side: Side, reason: Literal["composed"], unit: UnitCell) -> None:
        self.side = side
        self.reason = reason
        self.unit = unit
        super().__init__(f"{side} side resolved to the composed unit {unit!r}")


class QuotientOfUnitMismatchError(Exception):
    """Both sides are money, in units the caller does not divide by each other
    (`run_quotient_of`'s `compare_units`)."""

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
            f"numerator unit {numerator_unit!r} and denominator unit {denominator_unit!r} "
            "are not one unit of money"
        )


class QuotientOfNoKeyMatchedError(Exception):
    """Both sides have keys and no numerator key has a denominator group
    under `denominator_by`'s mapping. `numerator_keys`/`denominator_keys` are
    each side's sample of keys (`dfo_analysis_engine.paired_verbs.two_sided.key_sample`),
    each as `(column, value)` pairs under that side's column names.
    `numerator_key_count`/`denominator_key_count` are how many keys each side contains.
    `totals_left_out` are the numerator's group totals that the denominator left out.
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
            f"none of the numerator's {numerator_key_count} key(s) matches any of the "
            f"denominator's {denominator_key_count}"
        )


class QuotientOfPeriodsDisjointError(Exception):
    """No numerator key shares a `time_period` with its denominator group.
    `numerator_periods`/`denominator_periods` are every period the paired
    keys and their groups contain, sorted. An empty tuple is a side whose
    `entity` binding matched no rows; when a keyed side has no rows, the
    other side's tuple is every period in its slice.
    """

    def __init__(
        self, *, numerator_periods: Sequence[str], denominator_periods: Sequence[str]
    ) -> None:
        self.numerator_periods = tuple(numerator_periods)
        self.denominator_periods = tuple(denominator_periods)
        super().__init__("the numerator and the denominator share no time_period for any key")


class QuotientOfZeroDenominatorError(Exception):
    """Every matched (key, period) has a denominator that sums to exactly
    zero, so the call has no quotient to return. `time_periods` are those
    cells' periods, sorted; `cell_count` is how many cells there are.
    """

    def __init__(self, *, time_periods: Sequence[str], cell_count: int) -> None:
        self.time_periods = tuple(time_periods)
        self.cell_count = cell_count
        super().__init__(
            f"the denominator sums to zero in all {cell_count} matched cell(s), over "
            f"period(s) {self.time_periods!r}"
        )


@dataclass(frozen=True, kw_only=True)
class PeriodQuotient:
    """One matched (key, period)'s numerator and denominator sums and their
    quotient, addressed by `time_period` and `key`. `key` is `()` for an
    un-keyed call."""

    time_period: str
    numerator_value: float
    denominator_value: float
    quotient: float
    key: KeyPairs = ()


@dataclass(frozen=True, kw_only=True)
class ZeroDenominatorCell:
    """One matched (key, period) left out because its denominator sums to
    exactly zero, with the numerator's sum there."""

    time_period: str
    numerator_value: float
    key: KeyPairs = ()


@dataclass(frozen=True, kw_only=True)
class QuotientOfResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the
    store and render the digest.

    `facet_selections` are the axes both sides agree on, the ones the result
    includes. Each side's selections are kept for the trace. Periods and
    coverage read the keys that pair: `numerator_periods` and
    `denominator_periods` are every period those keys and their denominator
    groups contain, and `matched_periods` every period some key shares with its
    group. A side's coverage fraction counts (key, period) cells: those a
    key shares with its group, over those the side has for the keys that
    pair. A pooled denominator group counts each of its periods once, and an
    un-keyed call has one cell per period.

    Three sorted tuples name the dropped keys, the numerator keys the frame
    has no row for: `unmatched_keys`, with no denominator group;
    `keys_without_shared_period`, which pair and do not share any period with their
    group; and `keys_with_zero_denominator`, whose every shared period has a
    zero denominator. `dropped_key_count` is their total, and with the keys
    in `period_quotients` they are every numerator key. `keys_of_totals_left_out`
    has the numerator keys that name a group total this call left out of the
    denominator (`dfo_analysis_engine.paired_verbs.two_sided.keys_of_totals_left_out`).
    `zero_denominator_cells` are the matched cells left out, whether or not
    their key has another row. `coverage` counts the keys and periods the
    result has and the entities each period's denominator sums
    (`dfo_analysis_engine.paired_verbs.two_sided.ResultCoverage`).

    `numerator_only_periods` and `denominator_only_periods` are, for each
    key of a keyed call that has a row, the periods present on that side
    and not on the other, sorted by key under `numerator_by`'s names. A key
    with none is absent, and a pooled denominator has no periods of one
    specific key, so `denominator_only_periods` is empty for it.

    `numerator_pooled` and `denominator_pooled` have what each side's sums
    pooled in each flow party role (`dfo_analysis_engine.kernel.common.PooledParties`),
    read from the cells behind `frame`'s rows, so a cell left out adds nothing.
    `reporters_summed` is the most overlapping reporters
    (`overlapping_reporters`) one side's sum of two or more rows behind a row
    adds together, every one those rows read (`columnar.group_cells`); a
    ratio itself adds none. Each row's reporter cell continues the overlapping
    reporters its numerator read, whose figure the row states; the denominator
    only divides it.
    `summed_reporters` has the distinct sets of them each value adding two or
    more adds (`columnar.summed_sets_of`), none when `reporters_summed` is 0.
    `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows.
    """

    frame: Frame
    stat_var: str
    numerator_stat_var: str
    denominator_stat_var: str
    numerator_resolved_unit: UnitCell | None
    denominator_resolved_unit: UnitCell | None
    unit: ComposedUnit
    facet_selections: tuple[FacetSelection, ...]
    numerator_facet_selections: tuple[FacetSelection, ...]
    denominator_facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    numerator_periods: tuple[str, ...]
    denominator_periods: tuple[str, ...]
    matched_periods: tuple[str, ...]
    numerator_coverage_fraction: float
    denominator_coverage_fraction: float
    period_quotients: tuple[PeriodQuotient, ...]
    unmatched_keys: tuple[KeyPairs, ...] = ()
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    keys_with_zero_denominator: tuple[KeyPairs, ...] = ()
    zero_denominator_cells: tuple[ZeroDenominatorCell, ...] = ()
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

    @property
    def dropped_key_count(self) -> int:
        return (
            len(self.unmatched_keys)
            + len(self.keys_without_shared_period)
            + len(self.keys_with_zero_denominator)
        )


def _unit_part(side: Side, unit: UnitCell | None, *, stat_var: str) -> UnitPart:
    """`side`'s part of the composed unit: its resolved unit, or the
    `StatVar` it counts when no row declares one. Refuses
    (`QuotientOfSideUnitUnsupportedError`) a unit that is itself composed."""
    if unit is None:
        return StatVarPart(stat_var)
    if isinstance(unit, ComposedUnit):
        raise QuotientOfSideUnitUnsupportedError(side=side, reason="composed", unit=unit)
    return unit


def _sum_side(
    frame: Frame,
    *,
    side: Side,
    entity: Mapping[str, str],
    by: Sequence[str],
    pinned_unit: UnitCell | None,
    numerator_by: Sequence[str] = (),
    memberships: Memberships | None = None,
    summed: SummedRows | None = None,
    whole_lacks: Mapping[str, pa.Table] | None = None,
) -> SideSums:
    """`sum_side` for `side`. A composed side refuses as `_unit_part`
    refuses it (`QuotientOfSideUnitUnsupportedError`) whether its cells have
    one row or several."""
    try:
        return sum_side(
            frame,
            side=side,
            entity=entity,
            by=by,
            pinned_unit=pinned_unit,
            numerator_by=numerator_by,
            memberships=memberships,
            summed=summed,
            whole_lacks=whole_lacks,
        )
    except ComposedUnitSumError as exc:
        raise QuotientOfSideUnitUnsupportedError(
            side=side, reason="composed", unit=exc.unit
        ) from exc


def run_quotient_of(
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
    compare_units: ComparesUnits | None = None,
) -> QuotientOfResult:
    """Divide `numerator_frame`'s (narrowed by `numerator_entity`) sum by
    `denominator_frame`'s (narrowed by `denominator_entity`) per matched
    (key, period), labelling every result row `stat_var`. See the module
    docstring for the unit, facet, period, key and zero-denominator
    policies, and each raised exception's docstring for its refusal
    condition. A side's sum or a quotient that overflows raises
    `dfo_analysis_engine.paired_verbs.two_sided.NonFiniteCellError` with
    `reason="overflow"`, and a `denominator_by` that leaves a `numerator_by`
    column out raises `DenominatorByPartialError`, which
    `QuotientOfOpSpec` refuses first.
    `overlapping_reporters` names the member provenances whose accounts overlap,
    which the result's `reporters_summed` counts. `memberships` is
    `without_party_totals`'s `members`, for both sides. `summed` is told the rows of each side.
    `compare_units` says which pairs of units it refuses to divide, none where it is not given.
    """
    numerator_by = tuple(numerator_by)
    denominator_columns = denominator_key_columns(
        numerator_by=numerator_by, denominator_by=dict(denominator_by or {})
    )
    numerator, denominator = sum_sides(
        lambda whole_lacks: _sum_side(
            numerator_frame,
            side="numerator",
            entity=numerator_entity,
            by=numerator_by,
            pinned_unit=numerator_pinned_unit,
            memberships=memberships,
            summed=summed,
            whole_lacks=whole_lacks,
        ),
        lambda: _sum_side(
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
    numerator_stat_var = require_single_stat_var(numerator_frame)
    denominator_stat_var = require_single_stat_var(denominator_frame)
    unit = ComposedUnit(
        numerator=_unit_part("numerator", numerator.unit, stat_var=numerator_stat_var),
        denominator=_unit_part("denominator", denominator.unit, stat_var=denominator_stat_var),
    )
    if (
        compare_units is not None
        and numerator.cells.keys
        and denominator.cells.keys
        and (verdict := compare_units(numerator.unit, denominator.unit)).reason is not None
    ):
        raise QuotientOfUnitMismatchError(
            numerator_unit=numerator.unit, denominator_unit=denominator.unit, verdict=verdict
        )

    # An un-keyed side has one implicit key, `()`, whatever it summed to.
    # `sum_side` records only a key some row produced, so a slice with no
    # rows is read here as that one key with no periods.
    pooled = not denominator_columns
    numerator_keys = sorted(numerator.cells.keys) if numerator_by else [()]
    # A keyed side whose slice has no row has no key to pair, which no
    # `denominator_by` mapping changes, so it refuses as an un-keyed side
    # with no rows does.
    if (
        memberships is not None
        and not numerator_keys
        and (lacking := totals_the_whole_lacks(numerator))
    ):
        raise QuotientOfNoKeyMatchedError(
            numerator_keys=(),
            denominator_keys=(),
            numerator_key_count=0,
            denominator_key_count=len(denominator.cells.keys),
            totals_left_out=lacking,
        )
    if not numerator_keys or not (pooled or denominator.cells.keys):
        raise QuotientOfPeriodsDisjointError(
            numerator_periods=numerator.cells.periods,
            denominator_periods=denominator.cells.periods,
        )

    paired_keys, unmatched_keys = split_keys(numerator_keys, denominator.cells.keys, pooled=pooled)
    if not paired_keys:
        raise QuotientOfNoKeyMatchedError(
            numerator_keys=key_sample(numerator.cells.keys, numerator_by),
            denominator_keys=key_sample(denominator.cells.keys, denominator_columns),
            numerator_key_count=len(numerator.cells.keys),
            denominator_key_count=len(denominator.cells.keys),
            totals_left_out=()
            if memberships is None
            else totals_only_one_side_keeps(
                numerator.cells.keys, numerator_by, denominator.exclusions, denominator_columns
            ),
        )
    pairing = pair_periods(
        numerator.cells,
        denominator.cells,
        numerator_by=numerator_by,
        paired_keys=paired_keys,
        pooled=pooled,
    )
    if not pairing.matched_periods:
        raise QuotientOfPeriodsDisjointError(
            numerator_periods=pairing.numerator_periods,
            denominator_periods=pairing.denominator_periods,
        )

    numerator_values = numerator.cells.value.take(pairing.matched)
    denominator_values = denominator.cells.value.take(pairing.matched_denominator)
    period_codes = numerator.cells.period.take(pairing.matched)
    periods = numerator.cells.periods
    # A matched cell whose denominator sums to zero is left out. Every other
    # one divides, and the first of them in order whose quotient overflows
    # refuses as `divide_cell` refuses it.
    zero = array_kernel("equal", denominator_values, 0.0)
    kept = array_kernel("invert", zero)
    quotients = array_kernel("divide", numerator_values, denominator_values)
    overflowing = array_kernel(
        "and", kept, array_kernel("invert", array_kernel("is_finite", quotients))
    )
    first = cast("int", scalar_kernel("index", overflowing, value=True).as_py())
    if first >= 0:
        period = periods[cast("int", period_codes[first].as_py())]
        divide_cell(
            numerator_value=cast("float", numerator_values[first].as_py()),
            denominator_value=cast("float", denominator_values[first].as_py()),
            time_period=period,
        )
        raise NonFiniteCellError(time_period=period, reason="overflow")
    zero_cells = pairing.matched.filter(zero)
    if len(zero_cells) == len(pairing.matched):
        raise QuotientOfZeroDenominatorError(
            time_periods=period_names(period_codes, periods),
            cell_count=len(zero_cells),
        )
    kept_cells = pairing.matched.filter(kept)
    kept_groups = pairing.matched_denominator.filter(kept)
    keys_with_zero_denominator = _keys_with_zero_denominator(
        pa.array(_ranks(numerator.cells, paired_keys), type=pa.int64()).take(
            numerator.cells.key.take(pairing.matched)
        ),
        zero,
        keys=paired_keys,
    )
    # A key whose every matched cell divides by zero has no row, so the
    # periods present only on one side are not named against it.
    zero_keys = {tuple(zip(numerator_by, key, strict=True)) for key in keys_with_zero_denominator}

    # Both sides have rows here, so each one's facet selections describe a
    # real slice.
    shared_facets, facet_warnings = agreed_facets(
        numerator.facet_selections,
        denominator.facet_selections,
        sides=("numerator", "denominator"),
        result="quotient",
    )

    exclusions = combine_exclusions(numerator.exclusions, denominator.exclusions)
    exclusions = record_unmatched_keys(
        exclusions, numerator=numerator, numerator_by=numerator_by, keys=unmatched_keys
    )
    exclusions = record_unmatched_periods(
        exclusions,
        pairing,
        numerator=numerator,
        denominator=denominator,
        numerator_by=numerator_by,
        denominator_columns=denominator_columns,
    )
    exclusions = record_cells(
        exclusions,
        reason="zero_denominator",
        side="numerator",
        sums=numerator,
        columns=numerator_by,
        cells=zero_cells,
    )
    exclusions = record_cells(
        exclusions,
        reason="zero_denominator",
        side="denominator",
        sums=denominator,
        columns=denominator_columns,
        cells=array_kernel("unique", pairing.matched_denominator.filter(zero)),
    )
    coverage = result_coverage(
        numerator.cells,
        denominator,
        cells=kept_cells,
        groups=kept_groups,
        keyed=bool(numerator_by),
    )
    numerator_pooled = numerator.pooled_over(kept_cells)
    denominator_pooled = denominator.pooled_over(kept_groups)
    reads = (
        numerator.read(
            kept_cells,
            frame=numerator_frame,
            slot="frame_ref",
            names=same_names(numerator_by, keeps_variable=False),
        ),
        denominator.read(
            kept_groups,
            frame=denominator_frame,
            slot="denominator_frame_ref",
            names=dict(zip(denominator_columns, numerator_by, strict=False)),
        ),
    )
    numerator_members = numerator.members(kept_cells, overlapping=overlapping_reporters)
    denominator_members = denominator.members(kept_groups, overlapping=overlapping_reporters)

    keys = numerator.cells.keys
    key_codes = numerator.cells.key.take(pairing.matched)
    quotients = array_kernel("add", quotients, 0.0)
    numerator_resolved_unit, denominator_resolved_unit = numerator.unit, denominator.unit
    numerator_facets, denominator_facets = (
        numerator.facet_selections,
        denominator.facet_selections,
    )
    warnings = (*numerator.warnings, *denominator.warnings, *facet_warnings)
    total_keys = keys_of_totals_left_out(
        numerator.cells.keys, numerator_by, denominator.exclusions, denominator_columns
    )
    del numerator, denominator, kept_cells, kept_groups

    count = len(pairing.matched) - len(zero_cells)
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(
            {
                STAT_VAR_COLUMN: constant(stat_var, count),
                TIME_PERIOD_COLUMN: coded(periods, period_codes.filter(kept)),
                VALUE_COLUMN: quotients.filter(kept),
                UNIT_COLUMN: unit_cell_array(unit, count),
                **facet_columns(shared_facets, count=count),
                **{
                    column: pa.array([key[index] for key in keys], type=pa.string()).take(
                        key_codes.filter(kept)
                    )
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
    period_quotients: list[PeriodQuotient] = []
    zero_denominator_cells: list[ZeroDenominatorCell] = []
    for key, period, numerator_value, denominator_value, quotient, is_zero in zip(
        cast("list[int]", key_codes.to_pylist()),
        cast("list[int]", period_codes.to_pylist()),
        cast("list[float]", numerator_values.to_pylist()),
        cast("list[float]", denominator_values.to_pylist()),
        cast("list[float]", quotients.to_pylist()),
        cast("list[bool]", zero.to_pylist()),
        strict=True,
    ):
        if is_zero:
            zero_denominator_cells.append(
                ZeroDenominatorCell(
                    time_period=periods[period], numerator_value=numerator_value, key=key_pairs[key]
                )
            )
        else:
            period_quotients.append(
                PeriodQuotient(
                    time_period=periods[period],
                    numerator_value=numerator_value,
                    denominator_value=denominator_value,
                    quotient=quotient,
                    key=key_pairs[key],
                )
            )

    return QuotientOfResult(
        frame=output_frame,
        stat_var=stat_var,
        numerator_stat_var=numerator_stat_var,
        denominator_stat_var=denominator_stat_var,
        numerator_resolved_unit=numerator_resolved_unit,
        denominator_resolved_unit=denominator_resolved_unit,
        unit=unit,
        facet_selections=shared_facets,
        numerator_facet_selections=numerator_facets,
        denominator_facet_selections=denominator_facets,
        warnings=tuple(dict.fromkeys(warnings)),
        numerator_periods=pairing.numerator_periods,
        denominator_periods=pairing.denominator_periods,
        matched_periods=pairing.matched_periods,
        numerator_coverage_fraction=pairing.numerator_coverage_fraction,
        denominator_coverage_fraction=pairing.denominator_coverage_fraction,
        period_quotients=tuple(period_quotients),
        unmatched_keys=tuple(tuple(zip(numerator_by, key, strict=True)) for key in unmatched_keys),
        keys_of_totals_left_out=total_keys,
        keys_without_shared_period=pairing.keys_without_shared_period,
        keys_with_zero_denominator=tuple(
            tuple(zip(numerator_by, key, strict=True)) for key in keys_with_zero_denominator
        ),
        zero_denominator_cells=tuple(zero_denominator_cells),
        numerator_only_periods=tuple(
            entry for entry in pairing.numerator_only_periods if entry[0] not in zero_keys
        ),
        denominator_only_periods=tuple(
            entry for entry in pairing.denominator_only_periods if entry[0] not in zero_keys
        ),
        coverage=coverage,
        exclusions=exclusions,
        numerator_pooled=numerator_pooled,
        denominator_pooled=denominator_pooled,
        reporters_summed=reporters_of(numerator_members, denominator_members),
        summed_reporters=summed_sets_of(numerator_members, denominator_members),
        reporter_cells=reporter_cells,
        reads=reads,
    )


def _ranks(cells: Cells, keys: Sequence[Key]) -> list[int]:
    """Each of `cells.keys`' place among `keys`, -1 for one outside them."""
    places = {key: rank for rank, key in enumerate(keys)}
    return [places.get(key, -1) for key in cells.keys]


def _keys_with_zero_denominator(
    ranks: pa.Array, zero: pa.Array, *, keys: Sequence[Key]
) -> list[Key]:
    """The `keys` whose every matched cell has a zero denominator, in order:
    `ranks` is each matched cell's key as its place among `keys` and `zero`
    whether its denominator is zero."""
    ranked, zeros = code_sums(ranks, array_kernel("cast", zero, pa.int64()))
    _, cells = code_sums(ranks, pa.repeat(pa.scalar(1, type=pa.int64()), len(ranks)))
    return [
        keys[rank]
        for rank, zero_count, count in zip(ranked, zeros, cells, strict=True)
        if zero_count == count
    ]
