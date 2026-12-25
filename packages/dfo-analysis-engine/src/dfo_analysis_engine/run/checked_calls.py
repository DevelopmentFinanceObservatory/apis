from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Any, assert_never, cast, overload

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, unit_cells, unit_codes
from dfo_frame_grammar.frame import unit_cell_array
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    StatVarPart,
    UnitCell,
    parse_time_period,
)

from dfo_analysis_engine.identity.identity import (
    OP_SPEC_HASH_PATTERN,
    OpSpecVariant,
    canonicalize_op_spec,
)
from dfo_analysis_engine.kernel.columnar import distinct, no_sets, with_reporter_cells
from dfo_analysis_engine.kernel.common import Exclusions, ExclusionSide, FloorGrid, entity_roles
from dfo_analysis_engine.kernel.compared_units import PlaceCurrency, ReadsUnit, SideUnits
from dfo_analysis_engine.kernel.keys import ZeroYears
from dfo_analysis_engine.kernel.memberships import Amounts, Memberships
from dfo_analysis_engine.paired_verbs.paired import (
    DATA_SIDE,
    PairedResult,
    run_paired_compare,
    run_paired_sum_of,
)
from dfo_analysis_engine.paired_verbs.quotient_of import run_quotient_of
from dfo_analysis_engine.paired_verbs.share_of import run_share_of
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import (
    FAILED,
    Feed,
    amount_columns,
    fed,
    names_its_amounts,
    picked,
)
from dfo_analysis_engine.run.artifact import Exclusion, Time
from dfo_analysis_engine.run.call_steps import call_step
from dfo_analysis_engine.run.calls import (
    ADDITIVE_AGGREGATIONS,
    CALENDAR_YEAR,
    DEFAULT_COVERAGE_FLOOR,
    DEFAULT_MAX_FRAME_ROWS,
    RESULT_FACTS_BUDGET_S,
    RESULT_FACTS_MAX_CELLS,
    SHAPE_FRAME_REF,
    SUM_ALL,
    SUM_OVER,
    CarriedFacts,
    DerivedMarker,
    DroppedSeries,
    Input,
    Outcome,
    VerbCall,
    admit,
    binding,
    build_op_spec,
    canonical_columns,
    canonical_predicates,
    carry,
    carry_rule,
    check_coverage,
    check_slots,
    derive_frame_content_version,
    framed_reporters,
    input_content_versions,
    interval,
    keyed,
    logger,
    merged_marker,
    merged_time,
    mint_identity,
    op_spec_hash_checked,
    partial_periods,
    refuse_untyped_keys,
    require_measured,
    run_with_refusals,
    unchecked_move_facts,
)
from dfo_analysis_engine.run.engine_refusals import CompositeComponent
from dfo_analysis_engine.run.move_facts import (
    MoveFacts,
    PeriodFacts,
    RoleMoveFacts,
    StatedCall,
    SummedRead,
)
from dfo_analysis_engine.run.result import VerbResult, observed_shape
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
from dfo_analysis_engine.spec.steps import Step, TotalMembers
from dfo_analysis_engine.verbs.aggregate import (
    AggregateGrid,
    CheckedAggregateInput,
    aggregate_grid,
    checked_aggregate_input,
    reduce_aggregate,
)
from dfo_analysis_engine.verbs.compare import run_compare
from dfo_analysis_engine.verbs.filter import run_filter
from dfo_analysis_engine.verbs.growth import run_growth
from dfo_analysis_engine.verbs.join import run_join
from dfo_analysis_engine.verbs.rank import (
    CheckedRankInput,
    RankWindow,
    checked_rank_input,
    rank_window,
    reduce_rank,
    year_in_window,
)
from dfo_analysis_engine.verbs.sum_of import SumOfResult, run_sum_of
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE
from dfo_analysis_engine.vocabulary.unit_refs import is_relative_change

__all__ = [
    "CheckedAggregateCall",
    "CheckedRankCall",
    "call_verb",
    "checked_call",
    "move_facts",
]


def call_verb(
    op_spec: OpSpecVariant,
    inputs: Mapping[str, Input],
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
    max_frame_rows: int = DEFAULT_MAX_FRAME_ROWS,
    with_move_facts: bool = True,
    overlapping_reporters: frozenset[str] = frozenset(),
    total_members: TotalMembers | None = None,
    memberships: Memberships | None = None,
    with_amounts: bool = False,
    most_amounts: int | None = None,
    states_coverage: bool = False,
    compared_unit: ReadsUnit | None = None,
    zeros: ZeroYears | None = None,
) -> VerbCall:
    """Run `op_spec` over `inputs`, keyed by frame slot. See the module docstring.
    `with_move_facts` false leaves `move_facts` out of the shape, for a call whose
    facts no caller reads.
    `overlapping_reporters` names the member provenances (`reporting_organisation` cells)
    whose accounts overlap, which `VerbCall.reporters_summed` counts.
    `total_members` gives each party total's members, which a rank's step counts where it
    leaves totals out of a role it ranks (`call_steps.call_step`).
    `memberships` gives the parties inside each total, by which a sum over a flow role keeps its
    totals or leaves them out (`kernel.party_totals`), and places of any level are added up. With
    them a sum of rank positions is refused.
    `None` reads the frame's party and place-type columns alone, and refuses what they do not
    tell apart (`kernel.common`). `with_amounts` states what each value of the result adds up,
    for the check of the last step's values (`run.amounts.counted_twice`), where that takes no
    more than `most_amounts` rows.
    `states_coverage` says that the caller states what a call lacks (`evaluate.Policy`): the
    coverage floor then holds only for an `aggregate` that can add rows and does not set
    `allow_sparse_breakdowns`, no `stat_var_<axis>` column is in the grid of any call, and `VerbCall.cells_short` has the grid of a call below it.
    `compared_unit` reads a unit as the two sides of a step compare it, and refuses a quotient of
    two unlike units of money (`kernel.compared_units`). `None` compares the cells as they are.
    `zeros` gives the years without a row that a mean or lowest value over years, or a change
    between two years, counts as zero (`kernel.keys`).
    `None` counts none.

    Raises:
        AnalysisRefused: The call is refused, or `op_spec_invalid` when `inputs`
            fills other slots than `frame_ref` and those the op-spec sets.
    """
    check_slots(op_spec, inputs)
    first = inputs["frame_ref"]
    if memberships is not None and (
        isinstance(op_spec, SumOfOpSpec)
        or (isinstance(op_spec, AggregateOpSpec) and op_spec.aggregation == "sum")
    ):
        require_measured([(f"the {slot}", frame) for slot, frame in inputs.items()])
    # A step that names no second slot reads both sides from the first.
    second = next((slot for slot in inputs if slot != "frame_ref"), "frame_ref")
    units = SideUnits(
        compared_unit,
        second,
        at_one_place=functools.partial(_at_one_place, op_spec, first, inputs[second]),
        shared_places=functools.partial(shared_places, op_spec, first, inputs[second]),
    )
    if compared_unit is not None and isinstance(op_spec, AggregateOpSpec | RankOpSpec):
        first = _in_one_currency(op_spec, first, compared_unit)
    match op_spec:
        case AggregateOpSpec():
            outcome = _aggregate(
                op_spec,
                first,
                coverage_floor=coverage_floor,
                states_coverage=states_coverage,
                overlapping=overlapping_reporters,
                memberships=memberships,
                zeros=zeros,
            )
        case GrowthOpSpec():
            outcome = growth(op_spec, first, overlapping=overlapping_reporters, zeros=zeros)
        case RankOpSpec():
            outcome = _rank(
                op_spec,
                first,
                coverage_floor=coverage_floor,
                states_coverage=states_coverage,
                overlapping=overlapping_reporters,
                memberships=memberships,
                zeros=zeros,
            )
        case FilterOpSpec():
            outcome = _filter(op_spec, first)
        case CompareOpSpec() | SumOfOpSpec():
            outcome = _slice_pair(
                op_spec,
                first,
                inputs.get("right_frame_ref", first),
                overlapping=overlapping_reporters,
                units=units,
            )
        case ShareOfOpSpec():
            outcome = _share_of(
                op_spec,
                first,
                inputs.get("denominator_frame_ref", first),
                overlapping=overlapping_reporters,
                memberships=memberships,
                units=units,
            )
        case QuotientOfOpSpec():
            outcome = _quotient_of(
                op_spec,
                first,
                inputs.get("denominator_frame_ref", first),
                overlapping=overlapping_reporters,
                memberships=memberships,
                units=units,
            )
        case JoinOpSpec():
            outcome = _join(op_spec, first, inputs["right_frame_ref"], max_rows=max_frame_rows)
        case _:
            assert_never(op_spec)
    # The first slot before the second, whatever order the tree lists them in.
    ordered = [first, *(frame for slot, frame in inputs.items() if slot != "frame_ref")]
    return _finished(
        op_spec,
        outcome,
        ordered,
        components=first.components,
        facts_floor=coverage_floor if with_move_facts else None,
        overlapping=overlapping_reporters,
        total_members=total_members,
        with_amounts=with_amounts,
        most_amounts=most_amounts,
    )


def _in_one_currency(
    op_spec: AggregateOpSpec | RankOpSpec, frame: Input, compared_unit: ReadsUnit
) -> Input:
    """`frame` for a step that puts the rows of several places into one figure, or ranks them
    against each other. Where each is in the currency of its own place, and all of those are one
    (`ComparedUnit.currencies`), its rows state that currency as their unit, so that the figure
    does. Refused where they are not one, or one is not known, and where a row is of a year before
    its place had it: the `fix` then has the year `shared_from` which every such place does."""
    grouped = isinstance(op_spec, AggregateOpSpec)
    keys = (op_spec.group_by if grouped else op_spec.partition_by) or ()
    columns = frame.frame.columns
    if PLACE_ROLE in keys or PLACE_ROLE not in columns or UNIT_COLUMN not in columns:
        return frame
    table = frame.frame.table
    if len(table.column(PLACE_ROLE).unique()) < 2:
        return frame
    column = table.column(UNIT_COLUMN)
    cells = set(unit_cells(column, unit_codes(column)))
    read = {cell: compared_unit(cell, "frame_ref") for cell in cells}
    units = [cell for cell, each in read.items() if each.by_place]
    if not units:
        return frame
    refusal = Refusal.unit_heterogeneous(
        parameter="unit", units=[cell for cell in units if cell is not None]
    )
    first_years = _first_years(op_spec, table)
    currencies = read[units[0]].currencies if len(cells) == 1 else {}
    shared = {place: currencies.get(place) for place in first_years}
    found = {None if each is None else each.unit for each in shared.values()}
    if len(found) != 1 or None in found:
        raise AnalysisRefused(refusal)
    known = cast("dict[str, PlaceCurrency]", shared)
    if early := {place for place, each in known.items() if first_years[place] < each.since}:
        fix = {
            "shared_from": max(known[place].since for place in early),
            "places_before": sorted(early),
        }
        raise AnalysisRefused(replace(refusal, fix={**refusal.fix, **fix}))
    stated = unit_cell_array(next(iter(known.values())).unit, table.num_rows)
    stated_table = table.set_column(table.schema.get_field_index(UNIT_COLUMN), UNIT_COLUMN, stated)
    return replace(frame, frame=replace(frame.frame, table=stated_table))


def _first_years(op_spec: AggregateOpSpec | RankOpSpec, table: pa.Table) -> dict[str, int]:
    """The first year of each place in the rows of `table` that `op_spec` reads. The places outside
    its window have none, and where it reads no row every place has its own."""
    lines = table.select([PLACE_ROLE, TIME_PERIOD_COLUMN]).group_by(
        [PLACE_ROLE, TIME_PERIOD_COLUMN]
    )
    rows = cast("list[dict[str, str]]", lines.aggregate([]).to_pylist())
    if (
        isinstance(op_spec, RankOpSpec)
        and op_spec.window_start is not None
        and op_spec.window_end is not None
    ):
        start, end = int(op_spec.window_start), int(op_spec.window_end)
        rows = [
            row
            for row in rows
            if year_in_window(row[TIME_PERIOD_COLUMN], start_year=start, end_year=end)
        ] or rows
    found: dict[str, int] = {}
    for row in rows:
        year = int(parse_time_period(row[TIME_PERIOD_COLUMN]).start[: len("YYYY")])
        place = row[PLACE_ROLE]
        found[place] = min(year, found.get(place, year))
    return found


def _at_one_place(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> bool:
    """Whether `op_spec` takes its two sides together at one place: it pairs them by place, or the
    rows of both are of one and the same. `first_place` and `second_place` are the place of a side
    whose rows no longer name it."""
    sides = _places_of_sides(op_spec, first, second, first_place, second_place)
    if sides is None:
        return False
    paired, one, other = sides
    return paired or (len(one) == 1 and None not in one and one == other)


def shared_places(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> frozenset[str]:
    """The places at which `op_spec` takes its two sides together (`_at_one_place`): those that the
    rows of both have where it pairs them by place, else the one place of both."""
    sides = _places_of_sides(op_spec, first, second, first_place, second_place)
    if sides is None:
        return frozenset()
    paired, one, other = sides
    if not paired and (len(one) != 1 or one != other):
        return frozenset()
    return frozenset(place for place in one & other if place is not None)


def _places_of_sides(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> tuple[bool, frozenset[str | None], frozenset[str | None]] | None:
    """Whether `op_spec` pairs its two sides by place, and the places of each. `None` for a call that
    has no two sides."""
    match op_spec:
        case CompareOpSpec() | SumOfOpSpec():
            pairs, entities = op_spec.on, (op_spec.left_entity, op_spec.right_entity)
        case ShareOfOpSpec() | QuotientOfOpSpec():
            pairs = op_spec.denominator_by
            entities = (op_spec.numerator_entity, op_spec.denominator_entity)
        case _:
            return None
    one, other = (
        _places(side.frame, binding(entity), stated=stated)
        for side, entity, stated in zip(
            (first, second), entities, (first_place, second_place), strict=True
        )
    )
    return binding(pairs).get(PLACE_ROLE) == PLACE_ROLE, one, other


def _places(
    frame: Frame, entity: Mapping[str, str], *, stated: str | None
) -> frozenset[str | None]:
    """The places of the rows of `frame` that `entity` names, and `stated` where they name none."""
    if PLACE_ROLE in entity:
        found = {entity[PLACE_ROLE]}
    elif PLACE_ROLE in frame.columns:
        found = set(frame.table.column(PLACE_ROLE).unique().to_pylist())
    else:
        found = {stated}
    return frozenset(None if place is None else place.removeprefix("dcid:") for place in found)


def _finished(
    op_spec: OpSpecVariant,
    outcome: Outcome,
    inputs: Sequence[Input],
    *,
    components: tuple[CompositeComponent, ...],
    facts_floor: float | None,
    overlapping: frozenset[str] = frozenset(),
    total_members: TotalMembers | None = None,
    with_amounts: bool = False,
    most_amounts: int | None = None,
) -> VerbCall:
    """The `VerbCall` of `outcome`, with the shape's `move_facts` read under the coverage
    floor `facts_floor`, or left out when it is None, and the members of `overlapping` its
    rows set side by side (`framed_reporters`)."""
    op_spec_hash, execution_identity, content_version = mint_identity(
        op_spec, input_content_versions=outcome.input_content_versions
    )
    frame: Frame = outcome.result.frame
    frame_content_version = derive_frame_content_version(frame)
    exclusions = _exclusions(outcome.result.exclusions)
    time = merged_time(outcome.own_interval, inputs)
    role_keys, stat_var_count = observed_shape(frame)
    rule = carry_rule(op_spec, marker=outcome.marker)
    carried = carry(rule, [frame.carried for frame in inputs])
    canonical_text = canonicalize_op_spec(op_spec)
    canonical = json.loads(canonical_text)
    shape = VerbResult(
        spec_id=op_spec_hash,
        content_version=content_version,
        frame_content_version=frame_content_version,
        rows=frame.num_rows,
        role_keys=role_keys,
        stat_var_count=stat_var_count,
        dropped_key_count=outcome.dropped_key_count,
        right_dropped_key_count=outcome.right_dropped_key_count,
        ranked_before_limit=outcome.ranked_before_limit,
        exclusions=exclusions,
        time=time,
        move_facts=None
        if facts_floor is None
        else result_facts(
            frame,
            carried,
            time=time,
            marker=outcome.marker,
            components=components,
            coverage_floor=facts_floor,
            verb=str(op_spec.verb),
            content_version=content_version,
            inputs=inputs,
        ),
    )
    return VerbCall(
        ref=FrameRef(spec_id=op_spec_hash, content_version=content_version),
        frame=frame,
        frame_content_version=frame_content_version,
        canonical_op_spec=canonical,
        execution_identity=execution_identity,
        exclusions=exclusions,
        time=time,
        marker=outcome.marker,
        components=components,
        carried=carried,
        carry_rule=rule,
        shape=shape,
        sides=outcome.sides,
        result=outcome.result,
        partition_by=tuple(op_spec.partition_by) if isinstance(op_spec, RankOpSpec) else (),
        dropped=_dropped(outcome.result.exclusions),
        reporters_summed=outcome.reporters_summed,
        summed_reporters=outcome.summed_reporters,
        reporter_cells=outcome.result.reporter_cells,
        cells_short=outcome.cells_short,
        framed_reporters=framed_reporters(
            frame,
            cells=outcome.result.reporter_cells,
            inputs=inputs,
            overlapping=overlapping,
        ),
        step=_step(
            op_spec,
            outcome,
            op_spec_hash=op_spec_hash,
            canonical_op_spec=canonical_text.decode(),
            inputs=inputs,
            total_members=total_members,
        ),
        amounts=_amounts(outcome, inputs, most=most_amounts) if with_amounts else None,
    )


def _amounts(outcome: Outcome, inputs: Sequence[Input], *, most: int | None) -> Amounts | None:
    """What each row of the call's result adds up, `None` where the row still names it, and not
    known where it would take more than `most` rows, or, logged, where it cannot be read: it warns
    of a result and never refuses one, so no error of it leaves here."""
    try:
        frame = with_reporter_cells(outcome.result.frame, outcome.result.reporter_cells)
        if outcome.names_rows and names_its_amounts(
            frame, [(read.frame, read.amounts) for read in inputs]
        ):
            return None
        return fed(frame.table, outcome.feeds, divisor=outcome.divisor, most_rows=most)
    except Exception:
        logger.warning("What a result adds up could not be read", exc_info=True)
        return FAILED


def result_facts(
    frame: Frame,
    carried: CarriedFacts,
    *,
    time: Time,
    marker: DerivedMarker | None,
    components: Sequence[CompositeComponent],
    coverage_floor: float,
    verb: str,
    content_version: str,
    inputs: Sequence[Input],
) -> MoveFacts | None:
    """The move facts over a call's result `frame`, read as the next call reads it
    (`VerbCall.as_input`), or None, logged, when they cannot be read. A result of more than
    `RESULT_FACTS_MAX_CELLS` rows, or whose checks cannot end within `RESULT_FACTS_BUDGET_S`,
    states the facts its columns give, unchecked (`MoveFacts.checked`). The facts describe a
    result and refuse nothing. Its periods after `carried.complete_through` are partial, and
    every one is when no root states that bound. A root's bound is the last period before its
    first partial one, so a partial run in the middle of its observations marks every later period
    partial (C190)."""
    try:
        partial = partial_periods(
            distinct(frame.table, TIME_PERIOD_COLUMN), carried.complete_through
        )

        def facts(*, checked: bool) -> MoveFacts:
            return move_facts(
                frame,
                time=time,
                marker=marker,
                components=components,
                partial_periods=partial,
                dimensionless=carried.dimensionless,
                additive_across_entities=carried.additive_across_entities,
                coverage_floor=coverage_floor,
                checked=checked,
                deadline=monotonic() + RESULT_FACTS_BUDGET_S,
                clock=monotonic,
            )

        if frame.num_rows > RESULT_FACTS_MAX_CELLS:
            logger.info(
                "Unchecked move facts for a %s result of %d rows, past %d content_version=%s",
                verb,
                frame.num_rows,
                RESULT_FACTS_MAX_CELLS,
                content_version,
            )
            return facts(checked=False)
        try:
            return facts(checked=True)
        except TimeoutError:
            logger.info(
                "Unchecked move facts for a %s result past their %.1f s budget content_version=%s",
                verb,
                RESULT_FACTS_BUDGET_S,
                content_version,
            )
            return facts(checked=False)
    except Exception:
        logger.warning(
            "No move facts for a %s result content_version=%s input_content_versions=%s",
            verb,
            content_version,
            [frame.content_version for frame in inputs],
            exc_info=True,
        )
        return None


def move_facts(
    frame: Frame,
    *,
    time: Time | None = None,
    marker: DerivedMarker | None = None,
    components: Sequence[CompositeComponent] = (),
    rows: int | None = None,
    partial_periods: Collection[str] | None,
    dimensionless: bool | None = None,
    additive_across_entities: bool | None = None,
    summed_read: SummedRead | None = None,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
    checked: bool = True,
    deadline: float | None = None,
    clock: Callable[[], float] = monotonic,
) -> MoveFacts:
    """The facts over `frame` that guard the calls a caller offers on it
    (`engine.move_facts.MoveFacts`), read as a call's input reads it: admitted with `time`,
    `marker` and `components` (`admit`), each sum's code the refusal `checked_call` gives it
    under `coverage_floor`, so a code is one `call_verb` gives before it computes a value,
    and each stated rank's and the growth's the refusal its run gives (`_stated_calls`),
    a rank summing an entity's rows only when `additive_across_entities` is true. An input `admit` refuses states that refusal
    for every shape. With `checked` False none of these checks runs, and the facts are those
    `frame`'s columns give (`unchecked_move_facts`).

    `rows` is the row count the facts state, the count from `frame` when None. A caller that hands
    the distinct cells of a frame, each once, with their values, states the frame's.
    `partial_periods` are the periods served partly reported or projected
    (`PeriodFacts.complete_through`), None when nothing states them. `ordinal` is `marker`'s,
    and `dimensionless`, `additive_across_entities` and `summed_read` are stated as given.

    Raises:
        TimeoutError: `deadline`, a reading of `clock`, passed before one of the checks.
    """

    def in_time() -> None:
        if deadline is not None and clock() >= deadline:
            raise TimeoutError("the move facts passed their deadline")

    table = frame.table
    unchecked = unchecked_move_facts(
        {name: table.column(name) for name in table.column_names},
        roles=entity_roles(frame),
        rows=frame.num_rows if rows is None else rows,
        partial_periods=partial_periods,
        marker=marker,
        dimensionless=dimensionless,
        additive_across_entities=additive_across_entities,
        summed_read=summed_read,
    )
    if not checked:
        return unchecked
    in_time()
    try:
        admitted: Input | AnalysisRefused = admit(
            frame,
            content_version=SHAPE_FRAME_REF["content_version"],
            time=time,
            marker=marker,
            components=components,
        )
    except AnalysisRefused as refused:
        admitted = refused

    def code(arguments: Mapping[str, object]) -> RefusalCode | None:
        in_time()
        return _shape_code(arguments, admitted, coverage_floor=coverage_floor)

    sum_all = code(SUM_ALL)
    roles = tuple(
        dataclasses.replace(
            role,
            sum_over=code({**SUM_OVER, "group_by": [role.column, TIME_PERIOD_COLUMN]}),
        )
        for role in unchecked.roles
    )
    return dataclasses.replace(
        unchecked,
        sum_all=sum_all,
        roles=roles,
        calls=_stated_calls(
            admitted,
            periods=unchecked.periods,
            roles=roles,
            dimensionless=dimensionless,
            additive_across_entities=additive_across_entities,
            coverage_floor=coverage_floor,
            in_time=in_time,
        ),
        checked=True,
    )


def _stated_calls(
    frame: Input | AnalysisRefused,
    *,
    periods: PeriodFacts,
    roles: Sequence[RoleMoveFacts],
    dimensionless: bool | None,
    additive_across_entities: bool | None,
    coverage_floor: float,
    in_time: Callable[[], None],
) -> tuple[StatedCall, ...]:
    """The windowed calls `MoveFacts.calls` states over `frame`, each ending at
    `periods.complete_through`, with the code `call_verb` gives each. `in_time` runs before
    each check. The growth runs last, as the longest check.

    Each rank sums an entity's rows only when `additive_across_entities` is true. Otherwise
    it reduces nothing, so an entity of more than one row in the period refuses
    (`role_ambiguous`) where a sum would add values that do not add, as two rates."""
    through = periods.complete_through
    if through is None or CALENDAR_YEAR.fullmatch(through) is None:
        return ()
    stated: list[StatedCall] = []
    for role in roles:
        arguments: dict[str, str | list[str]] = {
            "rank_by": [role.column],
            **({"aggregation": "sum"} if additive_across_entities is True else {}),
            "window_start": through,
            "window_end": through,
        }
        in_time()
        code = _rank_code(arguments, frame, coverage_floor=coverage_floor)
        stated.append(StatedCall(verb="rank", arguments=arguments, code=code))
    first = periods.first
    if first is not None and CALENDAR_YEAR.fullmatch(first) is not None and first < through:
        changes = ("relative", "absolute") if dimensionless is False else ("absolute", "relative")
        tried: list[dict[str, str | list[str]]] = [
            {
                "window_start": first,
                "window_end": through,
                "entity_by": [role.column for role in roles if role.count > 1],
                "change": change,
            }
            for change in changes
        ]
        codes: list[RefusalCode | None] = []
        for arguments in tried:
            in_time()
            codes.append(_growth_code(arguments, frame))
            if codes[-1] is None:
                break
        chosen = len(codes) - 1 if codes[-1] is None else 0
        stated.append(StatedCall(verb="growth", arguments=tried[chosen], code=codes[chosen]))
    return tuple(stated)


def _shape_code(
    arguments: Mapping[str, object],
    frame: Input | AnalysisRefused,
    *,
    coverage_floor: float,
) -> RefusalCode | None:
    """The code of the refusal `checked_call` gives the call `arguments` over `frame`,
    the facts from `frame` when it is a refusal, None when it passes."""
    if isinstance(frame, AnalysisRefused):
        return frame.code
    op_spec = build_op_spec({**arguments, "frame_ref": SHAPE_FRAME_REF})
    assert isinstance(op_spec, AggregateOpSpec | RankOpSpec)
    try:
        checked_call(op_spec, frame, coverage_floor=coverage_floor).check_coverage()
    except AnalysisRefused as refused:
        return refused.code
    return None


def _rank_code(
    arguments: Mapping[str, object], frame: Input | AnalysisRefused, *, coverage_floor: float
) -> RefusalCode | None:
    """The code of the refusal a `rank` call of `arguments` over `frame` gives when it
    runs (`_rank`), its reduction's included, the facts from `frame` when it is a refusal, None when
    it ranks."""
    if isinstance(frame, AnalysisRefused):
        return frame.code
    op_spec = build_op_spec({"verb": "rank", **arguments, "frame_ref": SHAPE_FRAME_REF})
    assert isinstance(op_spec, RankOpSpec)
    try:
        _rank(
            op_spec,
            frame,
            coverage_floor=coverage_floor,
            states_coverage=False,
            overlapping=frozenset(),
            memberships=None,
        )
    except AnalysisRefused as refused:
        return refused.code
    return None


def _growth_code(
    arguments: Mapping[str, object], frame: Input | AnalysisRefused
) -> RefusalCode | None:
    """The code of the refusal a `growth` call of `arguments` over `frame` gives when it
    runs (`growth`), the facts from `frame` when it is a refusal, None when it computes."""
    if isinstance(frame, AnalysisRefused):
        return frame.code
    op_spec = build_op_spec({"verb": "growth", **arguments, "frame_ref": SHAPE_FRAME_REF})
    assert isinstance(op_spec, GrowthOpSpec)
    try:
        growth(op_spec, frame, overlapping=frozenset())
    except AnalysisRefused as refused:
        return refused.code
    return None


def _step(
    op_spec: OpSpecVariant,
    outcome: Outcome,
    *,
    op_spec_hash: str,
    canonical_op_spec: str,
    inputs: Sequence[Input],
    total_members: TotalMembers | None,
) -> Step | None:
    """The call's step record, or `None`, logged, when none can be built: a step
    describes a result and never refuses one."""
    try:
        return call_step(
            op_spec,
            outcome.result,
            op_spec_hash=op_spec_hash,
            canonical_op_spec=canonical_op_spec,
            ratio=_ratio(outcome.marker),
            input_ratios=[_ratio(frame.marker) for frame in inputs],
            total_members=total_members,
        )
    except (ValueError, TypeError):
        logger.warning(
            "No step record for the %s call %s", op_spec.verb, op_spec_hash, exc_info=True
        )
        return None


def _ratio(marker: DerivedMarker | None) -> bool:
    return marker is not None and marker.dimensionless


def _dropped(exclusions: Exclusions) -> tuple[DroppedSeries, ...]:
    return tuple(
        DroppedSeries(coordinates=coordinates, reason=record.reason, side=record.side, rows=rows)
        for record in exclusions.records
        for coordinates, rows in record.series or ()
    )


def _exclusions(exclusions: Exclusions) -> tuple[Exclusion, ...]:
    return tuple(
        Exclusion(
            reason=record.reason,
            rows=record.row_count,
            entities=record.entities,
            entities_truncated=record.entities_truncated,
            side=record.side,
        )
        for record in exclusions.records
    )


@dataclass(frozen=True, kw_only=True)
class _CoverageCheck:
    """The coverage floor a checked call refuses below (`check_coverage`): the grid's
    `floor` read over `floor_columns` against `coverage_floor`."""

    floor: FloorGrid
    floor_columns: tuple[str, ...]
    coverage_floor: float
    allow_sparse_breakdowns: bool

    @property
    def cells_short(self) -> FloorGrid | None:
        """The call's grid where it is below the floor."""
        return self.floor if self.floor.fraction < self.coverage_floor else None

    def check_coverage(self) -> None:
        """Refuse `coverage_insufficient` when the call's grid is below the floor.
        `call_verb` runs it after the reduction, so a refusal that names the fault in the
        rows (a non-finite total, a `rank` entity of several rows with no `aggregation`)
        comes first.

        Raises:
            AnalysisRefused: `coverage_insufficient`.
        """
        check_coverage(
            self.floor.fraction,
            floor=self.coverage_floor,
            skipped=self.floor.skipped_cell_count,
            columns=self.floor_columns,
            allow_sparse_breakdowns=self.allow_sparse_breakdowns,
        )


@dataclass(frozen=True, kw_only=True)
class CheckedAggregateCall(_CoverageCheck):
    """An `aggregate` call `checked_call` passed: its canonical `group_by`, the rows the
    engine reduces (`engine.aggregate.checked_aggregate_input`) and their groups and
    coverage grid (`engine.aggregate.aggregate_grid`)."""

    group_by: tuple[str, ...]
    checked: CheckedAggregateInput
    grid: AggregateGrid

    @property
    def adds_nothing(self) -> bool:
        """Whether the input has one member of each role the call pools, and one period where it
        pools periods, so that no group can have more rows than one of its members has. What the
        rows happen to fill is no sign: two members that never meet in a group could."""
        pooled = [*self.checked.pooled]
        if TIME_PERIOD_COLUMN not in self.group_by:
            pooled.append(TIME_PERIOD_COLUMN)
        table = self.checked.table
        return all(len(array_kernel("unique", table.column(name))) <= 1 for name in pooled)


@dataclass(frozen=True, kw_only=True)
class CheckedRankCall(_CoverageCheck):
    """A `rank` call `checked_call` passed: the rows the engine ranks
    (`engine.rank.checked_rank_input`) and the window it reads of them, with its coverage
    grid (`engine.rank.rank_window`)."""

    checked: CheckedRankInput
    window: RankWindow


@overload
def checked_call(
    op_spec: AggregateOpSpec,
    frame: Input,
    *,
    coverage_floor: float = ...,
    memberships: Memberships | None = ...,
    states_coverage: bool = ...,
) -> CheckedAggregateCall: ...


@overload
def checked_call(
    op_spec: RankOpSpec,
    frame: Input,
    *,
    coverage_floor: float = ...,
    memberships: Memberships | None = ...,
    states_coverage: bool = ...,
) -> CheckedRankCall: ...


@overload
def checked_call(
    op_spec: AggregateOpSpec | RankOpSpec,
    frame: Input,
    *,
    coverage_floor: float = ...,
    memberships: Memberships | None = ...,
    states_coverage: bool = ...,
) -> CheckedAggregateCall | CheckedRankCall: ...


def checked_call(
    op_spec: AggregateOpSpec | RankOpSpec,
    frame: Input,
    *,
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR,
    memberships: Memberships | None = None,
    states_coverage: bool = False,
) -> CheckedAggregateCall | CheckedRankCall:
    """Every refusal `call_verb` gives an `aggregate` or `rank` call of `op_spec` over
    `frame` before it reduces, in the order it gives them, and what the call then reduces,
    with the coverage floor `coverage_floor` it checks once the reduction passes
    (`CheckedAggregateCall.check_coverage`). `call_verb` runs this, the reduction, then the
    floor. With `states_coverage` the grid has no `stat_var_<axis>` column (`call_verb`).
    `move_facts` runs this and the floor to state whether a call would refuse.

    For `aggregate`: a duplicate `group_by` entry (`op_spec_invalid`) and the engine's
    checks (`engine.aggregate.checked_aggregate_input`: aggregation, columns, `StatVar`,
    place level, party kind, unit, facet and composed unit). For `rank`: a duplicate
    `rank_by` or `partition_by` entry, an input of rank positions (`derived_input_ordinal`),
    the engine's checks (`engine.rank.checked_rank_input`) and a window with no row
    (`rank_no_rows_in_window`). An engine refusal over an input with composite components
    is rewritten for them (`refusal.composite_refusal`). The reduction refuses a non-finite
    total, and for a `rank` with no `aggregation` an entity of more than one row
    (`role_ambiguous`), each ahead of the floor (`coverage_insufficient`), since each names
    the fault in the rows.

    Raises:
        AnalysisRefused: The call is refused.
    """
    # A breakdown a member has nothing in is no gap, and a caller that states coverage says so for
    # every call.
    no_breakdowns = states_coverage or op_spec.allow_sparse_breakdowns
    match op_spec:
        case AggregateOpSpec():
            group_by = canonical_columns(op_spec.group_by, description="group_by")
            checked = run_with_refusals(
                "aggregate",
                lambda: checked_aggregate_input(
                    frame.frame,
                    group_by=group_by,
                    aggregation=op_spec.aggregation,
                    pinned_unit=op_spec.unit,
                    memberships=memberships,
                ),
                [frame],
            )
            refuse_untyped_keys(frame, keyed("group_by", group_by), table=checked.table)
            grid = aggregate_grid(
                checked,
                group_by=group_by,
                pinned_unit=op_spec.unit,
                allow_sparse_breakdowns=no_breakdowns,
            )
            return CheckedAggregateCall(
                group_by=group_by,
                checked=checked,
                grid=grid,
                floor=grid.floor_grid
                or FloorGrid(present=grid.present_cell_count, expected=grid.expected_cell_count),
                floor_columns=group_by,
                coverage_floor=coverage_floor,
                allow_sparse_breakdowns=no_breakdowns,
            )
        case RankOpSpec():
            rank_by = canonical_columns(op_spec.rank_by, description="rank_by")
            partition_by = canonical_columns(op_spec.partition_by, description="partition_by")
            require_measured([("this frame_ref", frame)])
            checked_rank = run_with_refusals(
                "rank",
                lambda: checked_rank_input(
                    frame.frame,
                    rank_by=rank_by,
                    partition_by=partition_by,
                    aggregation=op_spec.aggregation,
                    pinned_unit=op_spec.unit,
                    memberships=memberships,
                ),
                [frame],
            )
            window = run_with_refusals(
                "rank",
                lambda: rank_window(
                    checked_rank,
                    window_start=op_spec.window_start,
                    window_end=op_spec.window_end,
                    pinned_unit=op_spec.unit,
                    allow_sparse_breakdowns=no_breakdowns,
                ),
                [frame],
            )
            refuse_untyped_keys(
                frame,
                {**keyed("partition_by", partition_by), **keyed("rank_by", rank_by)},
                table=window.table,
            )
            return CheckedRankCall(
                checked=checked_rank,
                window=window,
                floor=window.floor_grid
                or FloorGrid(
                    present=window.present_cell_count, expected=window.expected_cell_count
                ),
                floor_columns=(*partition_by, *rank_by),
                coverage_floor=coverage_floor,
                allow_sparse_breakdowns=no_breakdowns,
            )
        case _:
            assert_never(op_spec)


def _aggregate(
    op_spec: AggregateOpSpec,
    frame: Input,
    *,
    coverage_floor: float,
    states_coverage: bool,
    overlapping: frozenset[str],
    memberships: Memberships | None,
    zeros: ZeroYears | None = None,
) -> Outcome:
    call = checked_call(
        op_spec,
        frame,
        coverage_floor=coverage_floor,
        memberships=memberships,
        states_coverage=states_coverage,
    )
    result = run_with_refusals(
        "aggregate",
        lambda: reduce_aggregate(
            call.checked,
            call.grid,
            group_by=call.group_by,
            aggregation=op_spec.aggregation,
            overlapping_reporters=overlapping,
            zeros=zeros,
        ),
        [frame],
    )
    sparse = states_coverage and op_spec.allow_sparse_breakdowns
    if not sparse and not (states_coverage and call.adds_nothing):
        call.check_coverage()
    collapses = result.period_label is not None and len(result.collapsed_periods) > 1
    return Outcome(
        result=result,
        feeds=_reduced(
            frame,
            call.checked.table,
            on=call.group_by,
            by=op_spec.aggregation,
            totals_beside=memberships is not None,
        ),
        # A row over several periods names none of them.
        names_rows=not collapses,
        input_content_versions=[frame.content_version],
        marker=merged_marker([frame.marker]),
        own_interval=interval(
            start=result.collapsed_periods[0],
            end=result.collapsed_periods[-1],
            observed=result.collapsed_periods,
        )
        if collapses
        else None,
        reporters_summed=result.reporters_summed,
        summed_reporters=result.summed_reporters,
        cells_short=call.cells_short if sparse and not call.adds_nothing else None,
    )


# The aggregations that count an amount once for each row that has it. A largest or smallest value
# counts one row.
ADDING = frozenset({"sum", "mean"})


def _feed(
    frame: Input,
    rows: pa.Table,
    *,
    on: Collection[str] | Mapping[str, str],
    in_part: bool = False,
    taken: bool = False,
    totals_beside: bool = False,
) -> Feed:
    """The `rows` of `frame` a call reads, by the columns its result has of them, and how its
    values count them (`Feed`)."""
    return Feed(
        frame=frame.frame,
        amounts=frame.amounts,
        rows=rows,
        on=dict(on) if isinstance(on, Mapping) else {column: column for column in on},
        in_part=in_part,
        taken=taken,
        totals_beside=totals_beside,
    )


def _reduced(
    frame: Input, rows: pa.Table, *, on: Collection[str], by: str | None, totals_beside: bool
) -> tuple[Feed, ...]:
    """The `rows` of `frame` that the values of an aggregation `by` count, a largest or smallest
    value the row it is taken from (`picked`)."""
    feed = replace(
        _feed(frame, rows, on=on, in_part=by == "mean", totals_beside=totals_beside),
        averages=by == "mean"
        and TIME_PERIOD_COLUMN not in on
        and len(distinct(rows, TIME_PERIOD_COLUMN)) > 1,
    )
    return picked(feed, largest=by == "max") if by in ("max", "min") else (feed,)


def growth(
    op_spec: GrowthOpSpec,
    frame: Input,
    *,
    overlapping: frozenset[str],
    zeros: ZeroYears | None = None,
) -> Outcome:
    entity_by = canonical_columns(op_spec.entity_by, description="entity_by")
    if frame.span is not None:
        raise AnalysisRefused(Refusal.derived_input_unusable(span=frame.span))
    if op_spec.change == "relative":
        require_measured([("this frame_ref", frame)])
    result = run_with_refusals(
        "growth",
        lambda: run_growth(
            frame.frame,
            window_start=op_spec.window_start,
            window_end=op_spec.window_end,
            entity_by=entity_by,
            change=op_spec.change,
            pinned_unit=op_spec.unit,
            overlapping_reporters=overlapping,
            zeros=zeros,
        ),
        [frame],
    )
    relative = op_spec.change == "relative"
    table = frame.frame.table
    periods = table.column(TIME_PERIOD_COLUMN).cast(pa.string()).combine_chunks()
    return Outcome(
        result=result,
        feeds=tuple(
            _feed(
                frame,
                table.filter(array_kernel("equal", periods, pa.scalar(end))),
                on=entity_by,
                in_part=True,
                taken=taken,
            )
            for end, taken in ((op_spec.window_end, False), (op_spec.window_start, True))
        ),
        names_rows=True,
        input_content_versions=[frame.content_version],
        marker=merged_marker([frame.marker], dimensionless=relative, inherited_stat_var=True),
        own_interval=interval(
            start=op_spec.window_start, end=op_spec.window_end, observed=result.observed_periods
        ),
    )


def _rank(
    op_spec: RankOpSpec,
    frame: Input,
    *,
    coverage_floor: float,
    states_coverage: bool,
    overlapping: frozenset[str],
    memberships: Memberships | None,
    zeros: ZeroYears | None = None,
) -> Outcome:
    call = checked_call(
        op_spec,
        frame,
        coverage_floor=coverage_floor,
        memberships=memberships,
        states_coverage=states_coverage,
    )
    result = run_with_refusals(
        "rank",
        lambda: reduce_rank(
            call.checked,
            call.window,
            aggregation=op_spec.aggregation,
            ascending=op_spec.ascending,
            per_period=op_spec.per_period,
            limit=op_spec.limit,
            overlapping_reporters=overlapping,
            measure_additive=_reduced_additive(op_spec.aggregation, frame.carried),
            zeros=zeros,
        ),
        [frame],
    )
    window = result.periods_in_window
    collapses = not result.per_period and len(window) > 1
    if not states_coverage:
        call.check_coverage()
    by = (*call.checked.partition_by, *call.checked.rank_by)
    if result.per_period:
        by = (*by, TIME_PERIOD_COLUMN)
    return Outcome(
        result=result,
        feeds=_reduced(
            frame,
            call.window.table,
            on=by,
            by=op_spec.aggregation,
            totals_beside=memberships is not None,
        ),
        # A row over several periods names none of them.
        names_rows=not collapses,
        input_content_versions=[frame.content_version],
        marker=merged_marker([frame.marker], ordinal=result.ordinal),
        own_interval=interval(start=min(window), end=max(window), observed=window)
        if collapses
        else None,
        ranked_before_limit=len(result.entity_ranks) if result.limit is not None else None,
        reporters_summed=result.reporters_summed,
        summed_reporters=result.summed_reporters,
        # What one value of several periods lacks is in `RankResult.years_held`.
        cells_short=call.cells_short if states_coverage and not collapses else None,
    )


def _reduced_additive(aggregation: str | None, carried: CarriedFacts) -> bool | None:
    """Whether a rank's values, its input's rows reduced by `aggregation`, add across
    entities: when the input's measure does (`carried.additive_across_entities`) and the
    reduction keeps additivity (`ADDITIVE_AGGREGATIONS`). False under `mean`, `max` or
    `min`, and None when no root states the measure's additivity."""
    if aggregation not in ADDITIVE_AGGREGATIONS:
        return False
    return carried.additive_across_entities


def _filter(op_spec: FilterOpSpec, frame: Input) -> Outcome:
    predicates = canonical_predicates(op_spec.predicates)
    result = run_with_refusals(
        "filter",
        lambda: run_filter(frame.frame, predicates=predicates, span=frame.span),
        [frame],
    )
    return Outcome(
        result=result,
        feeds=(_feed(frame, frame.frame.table, on=amount_columns(frame.frame)),),
        names_rows=True,
        input_content_versions=[frame.content_version],
        marker=merged_marker([frame.marker]),
    )


_PERIOD = {TIME_PERIOD_COLUMN: TIME_PERIOD_COLUMN}


def _slice_pair(
    op_spec: CompareOpSpec | SumOfOpSpec,
    left: Input,
    right: Input,
    *,
    overlapping: frozenset[str],
    units: SideUnits,
) -> Outcome:
    """`compare` or `sum_of`, one observation group a side or, with `on`, paired member by
    member (`engine.paired`). `data` is compare's right side and sum_of's left."""
    stat_var = f"dcid:{op_spec_hash_checked(op_spec)}"
    compare = isinstance(op_spec, CompareOpSpec)
    data = DATA_SIDE[op_spec.verb]
    read: list[pa.Table] = []
    arguments: dict[str, Any] = {
        "stat_var": stat_var,
        "read": lambda *slices: read.extend(each.table for each in slices),
        "left_entity": binding(op_spec.left_entity),
        "right_entity": binding(op_spec.right_entity),
        "left_pinned_unit": op_spec.left_unit,
        "right_pinned_unit": op_spec.right_unit,
        "units_differ": units.differ,
        "overlapping_reporters": overlapping,
    }
    if op_spec.on:
        paired = run_paired_compare if compare else run_paired_sum_of
        result = run_with_refusals(
            str(op_spec.verb),
            lambda: paired(left.frame, right.frame, on=binding(op_spec.on), **arguments),
            [left, right],
        )
        dropped = (result.left_dropped_key_count, result.right_dropped_key_count)
    else:
        engine = run_compare if compare else run_sum_of
        result = run_with_refusals(
            str(op_spec.verb), lambda: engine(left.frame, right.frame, **arguments), [left, right]
        )
        dropped = (0, 0)
    on = binding(op_spec.on)
    # A `compare` gives its right side less its left.
    left_rows, right_rows = read
    left_feed = _feed(
        left,
        left_rows,
        on={**{key: key for key in on}, **_PERIOD},
        taken=compare,
    )
    right_feed = _feed(right, right_rows, on={**on, **_PERIOD})
    return Outcome(
        result=result,
        feeds=(left_feed, replace(right_feed, adds=not compare)),
        input_content_versions=input_content_versions(
            left, right, second_set=op_spec.right_frame_ref is not None
        ),
        marker=merged_marker([left.marker, right.marker]),
        dropped_key_count=dropped[0],
        right_dropped_key_count=dropped[1],
        sides={"data": data, "other": "left" if data == "right" else "right"},
        reporters_summed=result.reporters_summed
        if isinstance(result, SumOfResult | PairedResult)
        else 0,
        summed_reporters=result.summed_reporters
        if isinstance(result, SumOfResult | PairedResult)
        else no_sets(),
    )


def _refuse_ratio_sides(
    numerator: Input,
    denominator: Input,
    *,
    units: tuple[UnitCell | None, UnitCell | None] | None = None,
) -> None:
    """Refuse `quotient_of_side_unit_unsupported` for the first side whose values are a ratio
    already, no amount to divide: one marked `dimensionless` (a share or a relative growth, or a
    result derived from one), or, given `units`, the units the step's operands resolved to
    after their entity and unit selection, one in `RelativeChange`, as a stored growth read
    back as a root states. A row the selection leaves out does not take any part. A share of growth
    rates would otherwise read as a share in `Percent`."""
    for index, (side, frame) in enumerate((("numerator", numerator), ("denominator", denominator))):
        relative = units is not None and is_relative_change(units[index])
        if relative or (frame.marker is not None and frame.marker.dimensionless):
            raise AnalysisRefused(
                Refusal.quotient_of_side_unit_unsupported(side=side, reason="dimensionless")
            )


@dataclass(kw_only=True)
class _SummedSides:
    """The rows the two sides of a share or a quotient sum, as `run_share_of` or `run_quotient_of`
    reads them (`two_sided.SummedRows`): `feeds` has the numerator's, whose amounts the result's
    values count, and `divisor` the denominator's, the `whole` of a share."""

    numerator: Input
    denominator: Input
    by: Sequence[str]
    totals_beside: bool
    whole: bool = False
    feeds: tuple[Feed, ...] = field(default=(), init=False)
    divisor: Feed | None = field(default=None, init=False)

    def __call__(self, side: ExclusionSide, rows: pa.Table, keys: Sequence[str]) -> None:
        rows = rows.select(
            [name for name in rows.column_names if name not in (VALUE_COLUMN, UNIT_COLUMN)]
        )
        if side == "numerator":
            feed = _feed(
                self.numerator,
                rows,
                on=(*self.by, TIME_PERIOD_COLUMN),
                totals_beside=self.totals_beside,
            )
            self.feeds = (feed,)
            return
        # The denominator's keys pair with the numerator's in order, and a pooled one has none.
        paired = (
            dict(zip((*self.by, TIME_PERIOD_COLUMN), keys, strict=True))
            if len(keys) > 1
            else _PERIOD
        )
        divisor = _feed(self.denominator, rows, on=paired, totals_beside=self.totals_beside)
        self.divisor = replace(divisor, whole=self.whole)


def _share_of(
    op_spec: ShareOfOpSpec,
    numerator: Input,
    denominator: Input,
    *,
    overlapping: frozenset[str],
    memberships: Memberships | None,
    units: SideUnits,
) -> Outcome:
    require_measured(
        [("the numerator frame_ref", numerator), ("the denominator frame_ref", denominator)]
    )
    _refuse_ratio_sides(numerator, denominator)
    numerator_by = canonical_columns(op_spec.numerator_by, description="numerator_by")
    stat_var = f"dcid:{op_spec_hash_checked(op_spec)}"
    summed = _SummedSides(
        numerator=numerator,
        denominator=denominator,
        by=numerator_by,
        totals_beside=memberships is not None,
        whole=True,
    )
    result = run_with_refusals(
        "share_of",
        lambda: run_share_of(
            numerator.frame,
            denominator.frame,
            stat_var=stat_var,
            numerator_entity=binding(op_spec.numerator_entity),
            denominator_entity=binding(op_spec.denominator_entity),
            numerator_by=numerator_by,
            denominator_by=binding(op_spec.denominator_by),
            numerator_pinned_unit=op_spec.numerator_unit,
            denominator_pinned_unit=op_spec.denominator_unit,
            overlapping_reporters=overlapping,
            memberships=memberships,
            summed=summed,
            units_differ=units.differ,
        ),
        [numerator, denominator],
    )
    _refuse_ratio_sides(
        numerator,
        denominator,
        units=(result.numerator_resolved_unit, result.denominator_resolved_unit),
    )
    return Outcome(
        result=result,
        feeds=summed.feeds,
        divisor=summed.divisor,
        input_content_versions=input_content_versions(
            numerator, denominator, second_set=op_spec.denominator_frame_ref is not None
        ),
        marker=merged_marker([numerator.marker, denominator.marker], dimensionless=True),
        dropped_key_count=result.dropped_key_count,
        reporters_summed=result.reporters_summed,
        summed_reporters=result.summed_reporters,
    )


def _quotient_of(
    op_spec: QuotientOfOpSpec,
    numerator: Input,
    denominator: Input,
    *,
    overlapping: frozenset[str],
    memberships: Memberships | None,
    units: SideUnits,
) -> Outcome:
    for side, frame in (("numerator", numerator), ("denominator", denominator)):
        require_measured([(f"the {side} frame_ref", frame)])
    _refuse_ratio_sides(numerator, denominator)
    numerator_by = canonical_columns(op_spec.numerator_by, description="numerator_by")
    stat_var = f"dcid:{op_spec_hash_checked(op_spec)}"
    summed = _SummedSides(
        numerator=numerator,
        denominator=denominator,
        by=numerator_by,
        totals_beside=memberships is not None,
    )
    result = run_with_refusals(
        "quotient_of",
        lambda: run_quotient_of(
            numerator.frame,
            denominator.frame,
            stat_var=stat_var,
            numerator_entity=binding(op_spec.numerator_entity),
            denominator_entity=binding(op_spec.denominator_entity),
            numerator_by=numerator_by,
            denominator_by=binding(op_spec.denominator_by),
            numerator_pinned_unit=op_spec.numerator_unit,
            denominator_pinned_unit=op_spec.denominator_unit,
            overlapping_reporters=overlapping,
            memberships=memberships,
            summed=summed,
            units_clash=units.money_differs,
        ),
        [numerator, denominator],
    )
    # A side with no unit under an operation's `StatVar` names nothing a unit can.
    for side, part in (
        ("numerator", result.unit.numerator),
        ("denominator", result.unit.denominator),
    ):
        if isinstance(part, StatVarPart) and OP_SPEC_HASH_PATTERN.fullmatch(
            part.stat_var.removeprefix("dcid:")
        ):
            raise AnalysisRefused(
                Refusal.quotient_of_side_unit_unsupported(
                    side=side, reason="operation_stat_var", stat_var=part.stat_var
                )
            )
    _refuse_ratio_sides(
        numerator,
        denominator,
        units=(result.numerator_resolved_unit, result.denominator_resolved_unit),
    )
    return Outcome(
        result=result,
        feeds=summed.feeds,
        divisor=summed.divisor,
        input_content_versions=input_content_versions(
            numerator, denominator, second_set=op_spec.denominator_frame_ref is not None
        ),
        marker=merged_marker([numerator.marker, denominator.marker]),
        dropped_key_count=result.dropped_key_count,
        reporters_summed=result.reporters_summed,
        summed_reporters=result.summed_reporters,
    )


def _join(op_spec: JoinOpSpec, left: Input, right: Input, *, max_rows: int) -> Outcome:
    join_keys = canonical_columns(op_spec.join_keys, description="join_keys")
    result = run_with_refusals(
        "join",
        lambda: run_join(
            left.frame,
            right.frame,
            join_keys=join_keys,
            right_keys=op_spec.right_keys,
            left_pinned_unit=op_spec.left_unit,
            right_pinned_unit=op_spec.right_unit,
            max_output_rows=max_rows,
        ),
        [left, right],
    )
    both = {**_PERIOD, STAT_VAR_COLUMN: STAT_VAR_COLUMN}
    return Outcome(
        result=result,
        feeds=(
            _feed(
                left,
                left.frame.table,
                on={**{key: key for key in result.join_keys}, **both},
                in_part=True,
            ),
            _feed(
                right,
                right.frame.table,
                on={**dict(zip(result.join_keys, result.right_key_columns, strict=True)), **both},
                in_part=True,
            ),
        ),
        names_rows=True,
        input_content_versions=input_content_versions(left, right, second_set=True),
        marker=merged_marker([left.marker, right.marker]),
        dropped_key_count=result.left_unmatched_entity_count,
        right_dropped_key_count=result.right_unmatched_entity_count,
    )
