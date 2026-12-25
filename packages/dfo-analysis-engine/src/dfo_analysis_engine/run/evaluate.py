"""`evaluate`: a recipe tree computed over its root frames.

A recipe tree is the `tree` of a recipe (`recipe`): a derived node is
`{"op_spec", "inputs"}`, `op_spec` a parsed canonical op-spec and `inputs` its
frame slots, each to the node of the frame in it; a root node is `{"root": i}`.
A node's `frame` pair, when present, is not read. `input_frames` gives each
root index its frame (`RootFrame`).

The tree is computed from its roots up. Each derived node's op-spec is rebuilt
with its slots naming its inputs' new pairs, and run as the verb's call runs it
(`calls.call_verb`), so each node's frame, `ops_` id and `ocv_` content version
are those the verbs give called one at a time on the same frames.

A tree whose op-specs have a rolling overlay has its latest period found once,
before any verb runs (`anchor.latest_period`), over the root frames a path
through a rolling op-spec reaches (`rolling.rolling_roots`) and the one
population list every rolling op-spec includes. A derived node may name the
roots the period is taken over instead, in `anchor_roots`, a list of root nodes
no slot reads: the roots a caller found the period over beside this tree, such
as both sides of a pairing whose one side the tree grows. The period is then
taken over the roots `rolling.anchor_roots_of` gives: the top node's anchor roots, or, along
each rolling path, those of the nearest node naming them, else the path's rolling roots. Rolling op-specs that include
different lists refuse `rolling_populations_differ`, even where the lists give
one period, since the recipe then names no single latest period. Under
`Policy(latest=False)` each rolling literal must already be the latest period
at its offset, else the tree refuses `rolling_anchor_unresolved` with detail
`literal_differs`. Under `Policy(latest=True)` each literal is rewritten to it,
so the tree follows newer data.

`evaluate` takes the root frames whole and bounds no input's rows:
`Policy.max_frame_rows` bounds only the rows a `join` writes. A caller bounds
the roots' rows before it reads them.

Every refusal is raised as `refusal.AnalysisRefused`.
"""

from __future__ import annotations

import copy
import functools
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UnitCell,
    unit_cell_from_json,
)
from pydantic import TypeAdapter, ValidationError

from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.columnar import distinct, in_periods, no_sets
from dfo_analysis_engine.kernel.common import (
    Exclusions,
    FloorGrid,
    GapReason,
    KeyPairs,
    Units,
    entity_roles,
)
from dfo_analysis_engine.kernel.compared_units import (
    ComparedUnit,
    SharedPlaces,
    places_unlike,
    places_unsure,
)
from dfo_analysis_engine.kernel.keys import (
    YearsHeld,
    ZeroYears,
    keys_without_row,
    with_members_at_zero,
    years_at_zero,
)
from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    Amounts,
    Checked,
    CountedTwice,
    Cut,
    Memberships,
    PartOfNoWhole,
    surer_cut,
)
from dfo_analysis_engine.paired_verbs.paired import PairedResult
from dfo_analysis_engine.paired_verbs.quotient_of import QuotientOfResult
from dfo_analysis_engine.paired_verbs.share_of import ShareOfResult
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import (
    FAILED,
    added_over_years,
    certain_below,
    counted_twice,
    part_of_no_whole,
)
from dfo_analysis_engine.run.anchor import (
    Asked,
    ResolvedPeriods,
    latest_period,
    named_columns_under,
)
from dfo_analysis_engine.run.artifact import Exclusion
from dfo_analysis_engine.run.calls import (
    DEFAULT_COVERAGE_FLOOR,
    DEFAULT_MAX_FRAME_ROWS,
    CarriedFacts,
    CarryRule,
    DroppedSeries,
    Input,
    VerbCall,
    admit,
    build_op_spec,
    build_op_spec_request,
    carry,
    refused_parameter,
)
from dfo_analysis_engine.run.checked_calls import ADDING, call_verb, shared_places
from dfo_analysis_engine.run.currency_years import EarlyYears, PlaceYear, place_years, years_before
from dfo_analysis_engine.run.engine_refusals import CompositeComponent
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    WINDOW_BOUNDS,
    AggregateOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    OpSpecRequestVariant,
    OrderedThresholdPredicateRequest,
    ParameterInvalid,
    Populations,
    QuotientOfOpSpec,
    RankOpSpec,
    RelativeYear,
    RollingRef,
    ShareOfOpSpec,
    Verb,
    WindowRolling,
)
from dfo_analysis_engine.spec.recipe import check_rolling_place, derived_nodes, pair, rolling_places
from dfo_analysis_engine.spec.rolling import anchor_roots_of, canonical_populations
from dfo_analysis_engine.spec.steps import Step, TotalMembers
from dfo_analysis_engine.verbs.aggregate import ZERO_YEAR_AGGREGATIONS, AggregateResult
from dfo_analysis_engine.verbs.compare import CompareResult
from dfo_analysis_engine.verbs.filter import FilterResult
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.verbs.join import JoinResult
from dfo_analysis_engine.verbs.rank import RankResult, year_in_window
from dfo_analysis_engine.verbs.sum_of import SumOfResult

__all__ = [
    "ComparesUnits",
    "DropReason",
    "DroppedKeys",
    "EvaluatedStep",
    "Evaluation",
    "InputRefused",
    "Policy",
    "RootFrame",
    "carried_through",
    "evaluate",
    "latest_period_of",
    "node_op_spec",
    "op_specs_parse",
]

_ROLLING = "rolling"
_ANCHOR_ROOTS = "anchor_roots"

# The refusals of a step for the units that its policy compared.
_UNIT_REFUSALS = (
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH,
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND,
    RefusalCode.UNIT_HETEROGENEOUS,
)

_POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


@dataclass(frozen=True, kw_only=True)
class RootFrame:
    """A root frame: the `{spec_id, content_version}` pair a tree's op-specs
    name it by, its rows, for a composite frame, its components as its
    manifest lists them, and the facts about its measure and periods its
    manifest states (`calls.CarriedFacts`). The pair's `content_version` is the
    `cv_` a verb reading the frame mints over."""

    ref: FrameRef
    frame: Frame
    components: tuple[CompositeComponent, ...] = ()
    carried: CarriedFacts = field(default_factory=CarriedFacts)


type InputRefused = Callable[[Frame, Mapping[str, Any]], Refusal | None]
"""The refusal of a step that puts the rows of a frame under one key, `None` where it may. The frame
is given with its node of the computed tree (`Evaluation.tree`), which says what made it."""


type ComparesUnits = Callable[[UnitCell | None, Mapping[str, Any]], ComparedUnit]
"""A `unit` cell of a frame as the two sides of a step compare it. The cell is given with the
frame's node of the computed tree (`Evaluation.tree`), which says what made it."""


type CountsZeroYears = Callable[[Mapping[str, Any]], ZeroYears | None]
"""The years without a row that a step over years of the frame a computed tree gives counts as zero."""


@dataclass(frozen=True, kw_only=True)
class Policy:
    """How a tree is evaluated.

    `latest` rewrites each rolling literal to the latest period of the roots,
    where `False` requires it to be that period already. `coverage_floor` is the
    least share of the expected grid an `aggregate` or `rank` result covers
    (`states_coverage` narrows it), and
    `max_frame_rows` the most rows a `join` writes. `overlapping_reporters` names
    the member provenances, as `reporting_organisation` cells have them, whose
    accounts overlap, so that a value adding rows of two or more of them counts
    them (`EvaluatedStep.reporters_summed`). `total_members`, given the indices of the roots
    whose rows a call reads (`_data_roots`), gives the members of each party total those
    roots' data may lack (`steps.TotalMembers`), by which a rank's step counts the members of
    the totals it leaves out that it does not rank, and the totals with no declared group
    (`steps.unranked_counts`). `None` counts none. `memberships` says which places and parties
    overlap, by which the values of the last step state what they count twice
    (`Evaluation.counted_twice`). `None` checks nothing. With `sums_by_members`, every sum over a
    flow role leaves out the totals its members add up to, by the `memberships`, and adds places of
    any level (`checked_calls.call_verb`). Without it, the party and place-type columns of a frame
    say what a sum leaves out or refuses. With `states_coverage`, the caller tells its reader how
    much each step lacks (`EvaluatedStep.years_held`, `EvaluatedStep.cells_short`), so the floor
    holds only for an `aggregate` that can add rows and does not set `allow_sparse_breakdowns`,
    and never counts a `stat_var_<axis>` column. `input_refused` gives the refusal of a frame
    whose rows no step may put under one key, as those of two measures. It is asked of every
    input of every step, a stored result's as a step's, except one that keeps each variable apart
    (`_keeps_variables`). `None` refuses none, which no policy with `sums_by_members` may
    state. `compared_unit` reads each unit as every two-sided step compares it, and has a quotient
    of two unlike units of money refused, and a step that puts the local currencies of several places
    into one figure (`kernel.compared_units`). `None` compares the cells as they are and divides any
    pair. `zero_years` gives, for the computed tree of the input of a mean or lowest value over
    years, or of a change between two, the years without a row that it counts as zero
    (`kernel.keys.ZeroYears`), and `None` for an input whose missing rows say nothing. `None`
    counts none. A share or quotient of two sums over years takes them as sums over the same years
    where the years one side has no row in count so (`_Walk._over_one_span`). In the latest period
    a step that reads it alone has a row of zero for each named place or party it counts as zero
    for. `is_ratio` says of a unit whether its values are ratios,
    and has a step that adds several years of them into one value refused, with the periods in the
    refusal's `fix`, whatever steps are between it and the ratio. `None` refuses a sum of composed
    units alone (`composed_unit_sum_unsupported`). `asked` says how a reader asked for the latest
    period (`anchor.Asked`), and `None` leaves it to the recipe's rule."""

    latest: bool = False
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR
    max_frame_rows: int = DEFAULT_MAX_FRAME_ROWS
    overlapping_reporters: frozenset[str] = frozenset()
    total_members: Callable[[frozenset[int]], TotalMembers] | None = None
    memberships: Memberships | None = None
    sums_by_members: bool = False
    states_coverage: bool = False
    input_refused: InputRefused | None = None
    compared_unit: ComparesUnits | None = None
    zero_years: CountsZeroYears | None = None
    is_ratio: Callable[[UnitCell], bool] | None = None
    asked: Asked | None = None

    def __post_init__(self) -> None:
        if self.sums_by_members and self.input_refused is None:
            raise TypeError("a policy with sums_by_members needs input_refused")


logger = logging.getLogger(__name__)

# The verbs that add values of their inputs, and those that take one from another.
_ADDING_VERBS = frozenset({Verb.AGGREGATE, Verb.SUM_OF, Verb.SHARE_OF, Verb.QUOTIENT_OF})
_TAKING_VERBS = frozenset({Verb.COMPARE, Verb.GROWTH})


def verb_of(node: Mapping[str, Any]) -> Verb:
    return Verb(node["step"].verb if "step" in node else node["op_spec"]["verb"])


type StepCall = tuple[str, Mapping[str, Any]]
"""The verb of a step, and its parameters."""


def _recorded_call(node: Mapping[str, Any]) -> StepCall | None:
    op_spec = node.get("op_spec")
    return None if op_spec is None else (op_spec["verb"], op_spec["parameters"])


def _names_its_amount(root: int, taken: bool) -> bool:
    """Each row of a root is an amount of its own."""
    return False


def may_add(
    node: Mapping[str, Any],
    *,
    call_of: Callable[[Mapping[str, Any]], StepCall | None] = _recorded_call,
    root_adds: Callable[[int, bool], bool] = _names_its_amount,
    taken: bool = False,
) -> bool:
    """Whether a value of the tree `node` may add two amounts: a step sums or averages values, or
    takes a difference from another, which adds what the second takes away. `call_of` reads the call
    of a node, `None` for a root, and `taken` says that a step above takes a difference. `root_adds`
    says it of each root, given `taken`."""
    if (call := call_of(node)) is None:
        return root_adds(node["root"], taken)
    verb, parameters = call
    takes = verb in _TAKING_VERBS
    return (
        verb in _ADDING_VERBS
        or (verb == Verb.RANK and parameters.get("aggregation") in ADDING)
        or (takes and taken)
        or any(
            may_add(each, call_of=call_of, root_adds=root_adds, taken=takes or taken)
            for each in node["inputs"].values()
        )
    )


_EXACT = Policy()


type DropReason = (
    GapReason
    | Literal[
        "unmatched_key",
        "period_unmatched",
        "zero_denominator",
        "some_periods_unmatched",
        "some_zero_denominators",
        "unit_unbound",
        "level_unknown",
    ]
)
"""Why a step leaves out a key or some rows of it. A key it has no row for (`GapReason` for a verb
over one input) the other input lacks in every period (`unmatched_key`), has in other periods only
(`period_unmatched`), or has as zero in every period both have (`zero_denominator`). A key it keeps
loses the periods one input alone has (`some_periods_unmatched`) and those with a zero denominator
(`some_zero_denominators`). `unit_unbound` is rows with no unit beside rows that have one. A `filter` on a level of place leaves
out a place whose level is not known (`level_unknown`)."""


@dataclass(frozen=True, slots=True)
class DroppedKeys:
    """The sorted `keys` of the input `slot` that a step leaves out for `reason`, each the members
    it names in the order of the columns the step reads. `without_rows` are the members of `keys`
    no row of the result names, in key order. `rows` counts what a reason about rows left out, and
    is `None` for a reason that leaves out whole keys. A step that names no member has rows alone."""

    slot: Literal["data", "other"]
    keys: tuple[tuple[str, ...], ...]
    without_rows: tuple[str, ...]
    reason: DropReason
    rows: int | None = None


type _Dropped = tuple[Literal["data", "other"], DropReason, Sequence[KeyPairs], int | None]


def dropped_keys(
    result: object, *, frame: Frame, exclusions: Exclusions, sides: Mapping[str, str] | None
) -> list[DroppedKeys]:
    """What a verb's `result`, whose rows are `frame`, left out of each input (`DropReason`), a reason with nothing left
    out. A ratio has what its numerator lost alone, since a denominator no numerator asks for is
    left out of nothing, and nothing of a group total its own call left out of the denominator.
    `sides` maps `data` and `other` to the engine sides, `None` for a verb whose `data` is its left
    side. The rows a predicate or a period leaves out, and those past a limit, were asked for and
    are no part of this, save the places whose level a `place_level` predicate cannot tell."""
    found: list[_Dropped] = []
    named = sides or {"data": "left", "other": "right"}
    totals: frozenset[KeyPairs] = frozenset()
    match result:
        case GrowthResult() | RankResult():
            found += [("data", reason, keys, None) for reason, keys in result.keys_left_out.items()]
        case FilterResult():
            found.append(("data", "level_unknown", result.keys_of_unknown_level, None))
        case ShareOfResult() | QuotientOfResult():
            totals = frozenset(result.keys_of_totals_left_out)
            found += _ratio_drops(result)
        case PairedResult() | JoinResult():
            absent = {"left": result.left_unmatched_keys, "right": result.right_unmatched_keys}
            found += [
                ("data", "unmatched_key", absent[named["data"]], None),
                ("other", "unmatched_key", absent[named["other"]], None),
                ("data", "period_unmatched", result.keys_without_shared_period, None),
                *_some_periods(result, named),
            ]
        case CompareResult() | SumOfResult():
            found += _some_periods(result, named)
    slots: dict[str | None, Literal["data", "other"]] = {
        None: "data",
        "numerator": "data",
        "denominator": "other",
        named["data"]: "data",
        named["other"]: "other",
    }
    for record in exclusions.records:
        if record.reason == "unit_unbound":
            keys = [
                tuple(pair for pair in coordinates if pair[0] != STAT_VAR_COLUMN)
                for coordinates, _ in record.series or ()
            ]
            found.append((slots[record.side], "unit_unbound", keys, record.row_count))
    held: set[object] | None = None
    dropped = []
    for slot, reason, pairs, rows in found:
        keys = sorted(
            {tuple(member for _, member in key) for key in pairs if key and key not in totals}
        )
        if not keys and not rows:
            continue
        if held is None:
            held = {
                member
                for column in entity_roles(frame)
                for member in frame.table.column(column).unique().to_pylist()
            }
        dropped.append(
            DroppedKeys(
                slot=slot,
                keys=tuple(keys),
                without_rows=tuple(
                    dict.fromkeys(member for key in keys for member in key if member not in held)
                ),
                reason=reason,
                rows=rows,
            )
        )
    return dropped


def _of_named(
    result: object, tree: Mapping[str, Any], asked: Asked | None
) -> tuple[tuple[str, int, int], ...]:
    """The series that a ranking of the input `tree` computed leaves out for want of a figure in its
    period, by the member of the one column whose members `asked` names: each member, how many of
    its series are left out, and how many are ranked or left out. Empty for series of one column."""
    if asked is None or not isinstance(result, RankResult):
        return ()
    lost = result.keys_left_out["no_figure_in_period"]
    columns = [column for column, _ in lost[0]] if lost else []
    named = named_columns_under(tree, columns, asked.named)
    if len(columns) < 2 or len(named) != 1:
        return ()
    ranked, out = (
        Counter(dict(key)[named[0]] for key in of) for of in (result.entity_ranks.entity_keys, lost)
    )
    return tuple((member, out[member], out[member] + ranked[member]) for member in sorted(out))


def _ratio_drops(result: ShareOfResult | QuotientOfResult) -> Iterator[_Dropped]:
    yield "data", "unmatched_key", result.unmatched_keys, None
    yield "data", "period_unmatched", result.keys_without_shared_period, None
    totals = frozenset(result.keys_of_totals_left_out)
    alone = [entry for entry in result.numerator_only_periods if entry[0] not in totals]
    lost = sum(len(periods) for _, periods in alone)
    if not entity_roles(result.frame):
        lost = len(set(result.numerator_periods) - set(result.matched_periods))
    yield "data", "some_periods_unmatched", [key for key, _ in alone], lost
    if isinstance(result, QuotientOfResult):
        yield "data", "zero_denominator", result.keys_with_zero_denominator, None
        whole = frozenset(result.keys_with_zero_denominator)
        cells = [cell.key for cell in result.zero_denominator_cells if cell.key not in whole]
        yield "data", "some_zero_denominators", cells, len(cells)


def _some_periods(
    result: PairedResult | JoinResult | CompareResult | SumOfResult, named: Mapping[str, str]
) -> Iterator[_Dropped]:
    """The periods one side alone has, of the keys that keep a row."""
    by_side: dict[str, tuple[Sequence[KeyPairs], int]]
    match result:
        case PairedResult():
            by_side = {
                side: ([key for key, _ in only], sum(len(periods) for _, periods in only))
                for side, only in (
                    ("left", result.left_only_periods),
                    ("right", result.right_only_periods),
                )
            }
        case JoinResult():
            by_side = {
                side: ([key for key, _ in only], sum(rows for _, rows in only))
                if result.join_keys
                else ((), dropped)
                for side, only, dropped in (
                    ("left", result.left_only_rows, result.left_dropped_key_count),
                    ("right", result.right_only_rows, result.right_dropped_key_count),
                )
            }
        case _:
            shared = set(result.intersected_periods)
            by_side = {
                "left": ((), len(set(result.left_periods) - shared)),
                "right": ((), len(set(result.right_periods) - shared)),
            }
    slots: tuple[Literal["data", "other"], ...] = ("data", "other")
    for slot in slots:
        keys, rows = by_side[named[slot]]
        yield slot, "some_periods_unmatched", keys, rows


@dataclass(frozen=True, kw_only=True)
class EvaluatedStep:
    """One derived node's call: `node`, its index in `recipe.derived_nodes`
    order over the tree, its `verb`, the engine side each of its call's `data`
    and `other` fills where the call names them (`calls.VerbCall.sides`, `None`
    otherwise), the observation group it dropped for a data gap
    (`calls.VerbCall.dropped`), its step record (`calls.VerbCall.step`), whose inputs
    name the pairs of the frames it read, `None` when it could not be built, and the
    most overlapping reporters (`Policy.overlapping_reporters`) one of its values adds
    together (`calls.VerbCall.reporters_summed`), with the sets of them its values add
    (`calls.VerbCall.summed_reporters`). A value adding two or more rows counts the reporters
    those rows read in every step below it, so a sum over an earlier sum counts the reporters
    both read (`calls.VerbCall.as_input`). `framed_reporters` are the overlapping reporters its
    result's rows set side by side (`calls.VerbCall.framed_reporters`). `exclusions` are the rows
    its call left out, each record naming every flow party it left out. `dropped_keys` is what
    it left out of its inputs with nobody asking it to (`dropped_keys`), and `of_named` counts the
    series among it by the member a reader names (`_of_named`). `years_held` states how
    much of the years behind its values its rows have, where it makes one value of several years
    (`kernel.keys.YearsHeld`). `cells_short` is the grid of a step served below the coverage floor
    (`calls.VerbCall.cells_short`). `unsure_at` are the places at which it takes two amounts together
    that may be in two units (`kernel.compared_units.places_unsure`). `early_years` has, by place,
    the years before its currency whose amounts it takes together with another's
    (`run.currency_years`)."""

    node: int
    verb: str
    sides: Mapping[str, str] | None
    dropped: tuple[DroppedSeries, ...]
    step: Step | None
    reporters_summed: int = 0
    summed_reporters: pa.Array = field(default_factory=no_sets, repr=False)
    framed_reporters: frozenset[str] = frozenset()
    exclusions: Exclusions = field(default_factory=Exclusions, repr=False)
    dropped_keys: tuple[DroppedKeys, ...] = field(default=(), repr=False)
    of_named: tuple[tuple[str, int, int], ...] = field(default=(), repr=False)
    years_held: YearsHeld | None = field(default=None, repr=False)
    keys_at_zero: Mapping[str, tuple[KeyPairs, ...]] = field(default_factory=dict, repr=False)
    cells_short: FloorGrid | None = None
    unsure_at: frozenset[str] = frozenset()
    early_years: Mapping[str, EarlyYears] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Evaluation:
    """A tree's result.

    `ref` and `frame` are the top node's `{ops_, ocv_}` pair and frame, and
    `exclusions`, `execution_identity` and `shape` (`calls.VerbCall.shape`) its
    call's. `summary` is the top call's summary in its normal envelope
    (`calls.VerbCall.summary`), the only node's summary `evaluate` builds.
    `resolved_periods` is the latest period the rolling op-specs
    count from, `None` for a tree of fixed periods. `tree` is the tree as
    computed: each derived node with its `frame` pair and its canonical op-spec
    over its inputs' pairs, and each root node with its root frame's pair.
    `steps` has every derived node's call, in `recipe.derived_nodes` order,
    so a reader sees what each step of the tree dropped, not the top's alone. `carry` is how
    the top's facts were read from the roots' (`carried_through`): each derived node as
    `{"rule", "inputs"}`, its `calls.CarryRule` and its inputs' nodes in `calls.call_verb`'s
    order, `frame_ref` first, and each root node as `{"root": i}`. `counted_twice` is two places,
    two parties or two series that a value of the frame adds up although both include the same
    amounts, or may (`run.amounts.counted_twice`). One that is `certain` is for the caller to refuse
    the figure on. `added_over_years` is a series
    held at one date that a value adds over its periods, and `part_of_no_whole` a share whose whole
    does not have its part, each a fault of its own (`run.amounts`). `amounts` is
    what each row of `frame` adds up, where the policy's `Memberships.with_result` or
    `states_result` asks and a row does not name it itself. Each of the three is `Checked`: what was
    found, and why the check was cut short where it was. Under the first of the two nothing is."""

    ref: FrameRef
    frame: Frame
    resolved_periods: ResolvedPeriods | None
    exclusions: tuple[Exclusion, ...]
    execution_identity: ExecutionIdentity
    shape: VerbResult = field(repr=False)
    summary: dict[str, Any] = field(repr=False)
    tree: dict[str, Any] = field(repr=False)
    counted_twice: Checked[CountedTwice]
    added_over_years: Checked[AddedOverYears]
    part_of_no_whole: Checked[PartOfNoWhole]
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)
    carry: dict[str, Any] = field(default_factory=dict, repr=False)
    amounts: Amounts | None = field(default=None, repr=False)


def evaluate(
    recipe: Mapping[str, Any],
    input_frames: Mapping[int, RootFrame],
    *,
    policy: Policy = _EXACT,
) -> Evaluation:
    """Compute the recipe tree `recipe` over `input_frames`. See the module docstring.

    Args:
        recipe: The recipe tree. Its top node is derived.
        input_frames: The frame of every root index the tree names.
        policy: How rolling literals, coverage and output size are treated.

    Raises:
        AnalysisRefused: A node, or the tree's latest period, is refused.
        ValueError: The top node is a root, or a root index has no frame.
    """
    if "root" in recipe:
        raise ValueError("a recipe tree's top node is derived")
    roots = _admitted_roots(_root_indices(recipe), input_frames)
    if (memberships := policy.memberships) is not None and memberships.check:
        roots = {
            index: replace(
                root,
                input=replace(
                    root.input,
                    amounts=_stated_amounts(root, memberships=memberships),
                ),
            )
            for index, root in roots.items()
        }
    periods = _latest_period(recipe, roots, asked=policy.asked)
    walk = _Walk(roots=roots, periods=periods, policy=policy)
    call, tree, carried = walk.derived(recipe)
    checking = (
        replace(memberships, failed=functools.cache(memberships.failed))
        if memberships is not None
        and memberships.check
        and not memberships.with_result
        and may_add(recipe, root_adds=walk.root_adds)
        else None
    )
    twice = _checked(counted_twice, walk.amounts, memberships=checking)
    return Evaluation(
        ref=call.ref,
        frame=call.frame,
        resolved_periods=periods,
        exclusions=call.exclusions,
        execution_identity=call.execution_identity,
        shape=call.shape,
        summary=call.summary(),
        tree=tree,
        steps=tuple(sorted(walk.steps, key=lambda step: step.node)),
        carry=carried,
        counted_twice=_of_a_doubled_sum(twice, walk.amounts, memberships=checking),
        added_over_years=_checked(added_over_years, walk.amounts, memberships=checking),
        part_of_no_whole=_checked(part_of_no_whole, walk.amounts, memberships=checking),
        amounts=call.amounts
        if memberships is not None and (memberships.with_result or memberships.states_result)
        else None,
    )


def _stated_amounts(root: _Root, *, memberships: Memberships) -> Amounts | None:
    """`Memberships.stored` for `root`, not known, logged, where it cannot be read."""
    try:
        return memberships.stored(root.ref.content_version, root.input.frame, memberships.most_rows)
    except Exception:
        logger.warning("What an input adds up could not be read", exc_info=True)
        return FAILED


class _Check[T: (CountedTwice, AddedOverYears, PartOfNoWhole)](Protocol):
    def __call__(self, amounts: Amounts | None, *, memberships: Memberships) -> Checked[T]: ...


def _checked[T: (CountedTwice, AddedOverYears, PartOfNoWhole)](
    check: _Check[T],
    held: Sequence[tuple[int, Amounts | None]],
    *,
    memberships: Memberships | None,
) -> Checked[T]:
    """What a `check` of `run.amounts` finds in the last of `held`, which has what the result of
    each step adds up beside its node, inputs before the steps that read them. Nothing without
    `memberships`. A caller may refuse a result for a finding that is certain, and for no error, so
    none leaves here: it is logged, and the check is one to make again. The checks of one evaluation
    report one failure."""
    if memberships is None:
        return Checked()
    amounts = held[-1][1]
    try:
        checked = check(amounts, memberships=memberships)
        if checked.found is not None and checked.certain:
            checked = Checked(_at_its_step(check, checked.found, held, memberships=memberships))
    except Exception:
        logger.warning("What a result adds up could not be checked", exc_info=True)
        memberships.failed()
        return Checked(cut=Cut.AGAIN)
    if checked.cut is Cut.AGAIN:
        memberships.failed()
    return checked


def _at_its_step[T: (CountedTwice, AddedOverYears, PartOfNoWhole)](
    check: _Check[T],
    found: T,
    held: Sequence[tuple[int, Amounts | None]],
    *,
    memberships: Memberships,
) -> T:
    """The first certain fault of the steps in `held`, with the `node` of its step, where the last
    has the certain fault `found`: that one, or another that a step below it has of its own.
    `found` without a node where the time is over, or a read fails, before it is known."""
    for node, amounts in held[:-1]:
        each = check(amounts, memberships=memberships)
        if each.cut is Cut.AGAIN or memberships.spent():
            return found
        if each.found is not None and each.certain:
            return replace(each.found, node=node)
    return replace(found, node=held[-1][0])


def _of_a_doubled_sum(
    checked: Checked[CountedTwice],
    held: Sequence[tuple[int, Amounts | None]],
    *,
    memberships: Memberships | None,
) -> Checked[CountedTwice]:
    """`checked`, what the last of `held` counts twice, or where that is possible alone and its
    values are a mean, or the largest or smallest, of sums that surely count an amount twice, the
    fault of the step that adds them (`run.amounts.certain_below`)."""
    if memberships is None or checked.found is None or checked.certain:
        return checked
    cut = checked.cut
    try:
        for node, amounts in held[:-1]:
            if memberships.spent():
                cut = Cut.AGAIN
                break
            below = certain_below(held[-1][1], amounts, memberships=memberships)
            if below.found is not None:
                return Checked(replace(below.found, node=node))
            cut = surer_cut(cut, below.cut)
    except Exception:
        logger.warning("What the steps of a result add up could not be checked", exc_info=True)
        cut = Cut.AGAIN
    if cut is Cut.AGAIN:
        memberships.failed()
    return Checked(checked.found, cut)


def carried_through(tree: Mapping[str, Any], roots: Mapping[int, CarriedFacts]) -> CarriedFacts:
    """The facts the top result of a tree includes when its roots include `roots`, each root
    index's facts, read under `tree`, the tree's `Evaluation.carry`, node by node as `evaluate`
    reads them (`calls.carry`). A tree's rows decide no part of them, so a result computed
    under other root facts includes these once its roots state them."""
    if "root" in tree:
        return roots[tree["root"]]
    return carry(
        CarryRule(**tree["rule"]), [carried_through(node, roots) for node in tree["inputs"]]
    )


@dataclass(frozen=True, kw_only=True)
class _Root:
    ref: FrameRef
    input: Input


def _data_roots(node: Mapping[str, Any]) -> frozenset[int]:
    """The indices of the roots whose rows `node`'s call reads: the roots under its inputs,
    through every derived node between, and none of the anchor roots, which only place a
    period."""
    held: set[int] = set()
    pending = list(node["inputs"].values())
    while pending:
        child = pending.pop()
        if "root" in child:
            held.add(child["root"])
        else:
            pending.extend(child["inputs"].values())
    return frozenset(held)


def _root_indices(tree: Mapping[str, Any]) -> Iterator[int]:
    if "root" in tree:
        yield tree["root"]
        return
    for node in (*tree["inputs"].values(), *tree.get(_ANCHOR_ROOTS, ())):
        yield from _root_indices(node)


def latest_period_of(
    tree: Mapping[str, Any],
    input_frames: Mapping[int, RootFrame],
    *,
    asked: Asked | None = None,
) -> ResolvedPeriods | None:
    """The latest period `evaluate` counts the rolling op-specs of `tree` from under a policy with
    `asked`, `None` for a tree of fixed periods. Only the roots the period is taken over are admitted.

    Raises:
        AnalysisRefused: `rolling_populations_differ`, `op_spec_invalid` for populations that
            do not parse, or the anchor's refusals.
        ValueError: A root the period is taken over has no frame.
    """
    reached = (node["root"] for node in anchor_roots_of(tree))
    return _latest_period(tree, _admitted_roots(reached, input_frames), asked=asked)


def _admitted_roots(
    indices: Iterable[int], input_frames: Mapping[int, RootFrame]
) -> dict[int, _Root]:
    """The roots at `indices`, admitted once each, by index."""
    admitted: dict[int, _Root] = {}
    for index in indices:
        if index in admitted:
            continue
        if index not in input_frames:
            raise ValueError(f"no frame is given for root {index}")
        root = input_frames[index]
        admitted[index] = _Root(
            ref=root.ref,
            input=admit(
                root.frame,
                content_version=root.ref.content_version,
                components=root.components,
                carried=root.carried,
            ),
        )
    return admitted


def _latest_period(
    tree: Mapping[str, Any], roots: Mapping[int, _Root], *, asked: Asked | None
) -> ResolvedPeriods | None:
    """The latest period of a rolling `tree`, `None` for a tree of fixed periods."""
    stated: list[Any] = []
    for node in derived_nodes(tree):
        overlay = node["op_spec"]["parameters"].get(_ROLLING)
        if isinstance(overlay, Mapping) and overlay.get("population") not in stated:
            stated.append(overlay.get("population"))
    if not stated:
        return None
    if len(stated) > 1:
        raise AnalysisRefused(Refusal.rolling_populations_differ(populations=stated))
    try:
        populations = _POPULATIONS.validate_python(canonical_populations(stated[0]))
    except (ValidationError, ValueError, KeyError, TypeError) as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=f"rolling.population: {exc}")) from exc
    reached: dict[tuple[str, str], tuple[str, Input]] = {}
    for node in anchor_roots_of(tree):
        root = roots[node["root"]]
        reached.setdefault(
            (root.ref.spec_id, root.ref.content_version), (root.ref.spec_id, root.input)
        )
    return latest_period(populations, list(reached.values()), asked=asked)


def _anchored(
    parameters: Mapping[str, Any], *, verb: object, period: str, latest: bool
) -> dict[str, Any]:
    """`parameters` of a rolling op-spec on the latest `period`: each literal a
    rolling reference governs (`recipe.rolling_places`) rewritten to `period` at
    its offset under `latest`, else checked to be it. Each place must be one
    `verb`'s op-spec declares (`op_spec.latest_fills`), and under `latest` a literal
    the op-spec leaves out there is filled (`recipe.check_rolling_place`). A `verb` no
    op-spec names declares nothing.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, with detail `literal_differs`
            for a literal that is not the period at its offset, or
            `literal_unshiftable` for an offset that moves the period off the calendar;
            `op_spec_invalid` for a rolling entry or predicate list that does not parse,
            a place `verb`'s op-spec does not declare, a rolling threshold without its
            `op` or `column`, or, without `latest`, a literal the op-spec leaves out.
    """
    anchored = copy.deepcopy(dict(parameters))
    try:
        places = []
        for holder, key, reference in rolling_places(anchored):
            check_rolling_place(anchored, holder, key, verb=verb, fill=latest)
            places.append((holder, key, reference, _place(anchored, holder, key)))
    except ParameterInvalid as exc:
        raise refused_parameter(exc) from exc
    for holder, key, reference, place in places:
        _anchor(holder, key, reference, place=place, period=period, latest=latest)
    return anchored


def _place(parameters: Mapping[str, Any], holder: Mapping[str, Any], key: str) -> str:
    """How a refusal gives the literal at `holder[key]`, a place
    `recipe.check_rolling_place` passed: the parameter's name, or the threshold
    containing it."""
    if holder is parameters:
        return key
    return f"the {holder['op']} threshold on {holder['column']}"


def _anchor(
    holder: dict[str, Any],
    key: str,
    reference: RollingRef,
    *,
    place: str,
    period: str,
    latest: bool,
) -> None:
    """Rewrite or check `holder[key]`, the literal at `place`. See `_anchored`."""
    offset = reference.offset
    try:
        expected: str | None = shift_period(period, offset)
    except (RollingError, FrameError):
        expected = None
    literal = holder.get(key)
    if expected is not None:
        if latest:
            holder[key] = expected
            return
        if literal == expected:
            return
    raise AnalysisRefused(
        Refusal.rolling_anchor_unresolved(
            detail="literal_unshiftable" if expected is None else "literal_differs",
            reason=(
                f"{place} is {literal}, and the latest period {period} at offset "
                f"{offset} is {expected}"
            ),
            context={"period": period, "offset": offset, "literal": literal, "expected": expected},
        )
    )


def _keeps_variables(op_spec: OpSpecVariant) -> bool:
    """Whether every row of the step's result is of one statistical variable of its input."""
    return op_spec.verb == Verb.FILTER or (
        isinstance(op_spec, AggregateOpSpec) and STAT_VAR_COLUMN in op_spec.group_by
    )


def node_op_spec(
    op_spec: Mapping[str, Any], pairs: Mapping[str, Mapping[str, str]]
) -> OpSpecVariant:
    """The op-spec a recipe tree's derived node runs: its stated `op_spec`'s `verb` and
    `parameters`, with each frame slot in `pairs` naming the pair given for it.

    Raises:
        AnalysisRefused: `op_spec_invalid`.
    """
    return build_op_spec({**op_spec["parameters"], **pairs, "verb": op_spec.get("verb")})


# A well-formed pair `op_specs_parse` fills each input slot with. A run names each slot by the
# frame it read or computed there, so the pair's value determines no parse.
_SLOT_PAIR = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}


def op_specs_parse(tree: Mapping[str, Any]) -> bool:
    """Whether every derived node of the recipe `tree` states an op-spec the engine parses
    (`node_op_spec`), each of its input slots naming a well-formed pair as a run names it, and
    containing no `RelativeYear` as a window bound or threshold value. A tree that parses can
    still be refused by a run for the frames it reads. One that does not is refused
    `op_spec_invalid` by every run. Only a request states a relative year, which the analysis
    door lifts into the rolling overlay before the tree is stored, so a stored op-spec still
    containing one is refused by every run. The overlay's entries are rolling references.

    An op-spec that leaves out a literal a rolling reference governs, one a `latest` run
    fills (`op_spec.latest_fills`), is read only by such a run, which writes every literal
    the references govern from a latest period the frames give. It is parsed with each of
    those literals as the relative year its reference stands for (`_as_relative`), so a rule
    that orders a filled literal against a fixed one, which is true at some latest periods and
    not at others, is left to the run. Such an op-spec is parsed in its request form
    (`build_op_spec_request`), which alone contains a relative year.

    The tree is taken as one whose derived nodes each have an `op_spec` naming a `verb` and
    `parameters` mapping, and an `inputs` mapping."""
    try:
        for node in derived_nodes(tree):
            op_spec = node["op_spec"]
            parameters, relative = _as_relative(op_spec)
            pairs = dict.fromkeys(node["inputs"], _SLOT_PAIR)
            if not relative:
                node_op_spec(op_spec, pairs)
                continue
            built = build_op_spec_request({**parameters, **pairs, "verb": op_spec.get("verb")})
            if _holds_relative_year(built, besides=relative):
                return False
    except AnalysisRefused:
        return False
    return True


def _as_relative(op_spec: Mapping[str, Any]) -> tuple[Mapping[str, Any], frozenset[str]]:
    """The parameters of the stored `op_spec`, or, where it leaves out a literal a rolling
    reference governs, those parameters with every literal a reference governs written as
    the `RelativeYear` at the reference's offset in place of the reference: the form the
    analysis door lifted it from. Beside them, where each relative year was written: a window
    bound by name, a threshold as `predicates.<n>`.

    A window overlay, which then names no bound, is checked as one (`WindowRolling`) and
    dropped, since an op-spec takes a relative bound beside no overlay entry. A filter keeps its
    overlay, which may stand beside a relative threshold.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a rolling entry that does not parse, a place
            `recipe.check_rolling_place` refuses under `latest`, or a window overlay
            `WindowRolling` refuses.
    """
    parameters = op_spec["parameters"]
    verb = op_spec.get("verb")
    try:
        places = list(rolling_places(parameters))
        if all(key in holder for holder, key, _ in places):
            return parameters, frozenset()
        for holder, key, _ in places:
            check_rolling_place(parameters, holder, key, verb=verb, fill=True)
        relative = copy.deepcopy(dict(parameters))
        written: set[str] = set()
        for (holder, key, reference), (copied, _, _) in zip(
            places, list(rolling_places(relative)), strict=True
        ):
            copied[key] = RelativeYear(anchor="latest", offset=reference.offset).model_dump()
            if holder is parameters:
                del relative[_ROLLING][key]
                written.add(key)
            else:
                del copied[_ROLLING]
                index = next(
                    at for at, stated in enumerate(parameters["predicates"]) if stated is holder
                )
                written.add(f"predicates.{index}")
        if written & set(WINDOW_BOUNDS):
            try:
                WindowRolling.model_validate(parameters[_ROLLING])
            except ValidationError as exc:
                raise ParameterInvalid(_ROLLING, exc) from exc
            del relative[_ROLLING]
    except ParameterInvalid as exc:
        raise refused_parameter(exc) from exc
    return relative, frozenset(written)


def _holds_relative_year(op_spec: OpSpecRequestVariant, *, besides: frozenset[str]) -> bool:
    """Whether `op_spec` contains a `RelativeYear` as a window bound or a threshold's value,
    other than at the places `besides` names (`_as_relative`)."""
    bounds = [
        getattr(op_spec, bound, None)
        for bound in ("window_start", "window_end")
        if bound not in besides
    ]
    values = [
        predicate.value
        for index, predicate in enumerate(getattr(op_spec, "predicates", None) or ())
        if isinstance(predicate, OrderedThresholdPredicateRequest)
        and f"predicates.{index}" not in besides
    ]
    return any(isinstance(value, RelativeYear) for value in (*bounds, *values))


def _counts_zero_years(op_spec: OpSpecVariant) -> bool:
    return isinstance(op_spec, GrowthOpSpec) or (
        isinstance(op_spec, AggregateOpSpec | RankOpSpec)
        and op_spec.aggregation in ZERO_YEAR_AGGREGATIONS
    )


def _span_of(frame: Frame) -> tuple[int, int] | None:
    """The first and last year of the one period of `frame`, `None` for any other frame."""
    periods = distinct(frame.table, TIME_PERIOD_COLUMN)
    years = periods[0].split("/") if len(periods) == 1 else []
    if not years or any(len(year) != 4 for year in years):
        return None
    return int(years[0]), int(years[-1])


def _over_years(read: Input, span: str) -> Input:
    """`read`, sums over years, with `span` as the period of each."""
    table = read.frame.table
    at = table.schema.get_field_index(TIME_PERIOD_COLUMN)
    cells = pa.array([span] * table.num_rows, table.schema.field(at).type)
    table = table.set_column(at, table.schema.field(at), cells)
    frame = Frame.from_table(columns=read.frame.columns, table=table)
    over = admit(frame, content_version=read.content_version)
    return replace(read, frame=frame, span=over.span, time=over.time)


def _years_added(op_spec: OpSpecVariant, frame: Frame) -> list[str]:
    """The periods of `frame` that `op_spec` reads, where it adds two of them or more into one value.
    Empty for any other call, and for one that names a column `frame` lacks."""
    if not isinstance(op_spec, AggregateOpSpec | RankOpSpec) or op_spec.aggregation != "sum":
        return []
    if isinstance(op_spec, AggregateOpSpec):
        keys = {*op_spec.group_by}
    else:
        keys = {*op_spec.rank_by, *op_spec.partition_by}
        if op_spec.per_period:
            keys.add(TIME_PERIOD_COLUMN)
    table = frame.table
    if TIME_PERIOD_COLUMN in keys or not keys <= {*table.column_names}:
        return []
    periods = distinct(table, TIME_PERIOD_COLUMN)
    if (
        isinstance(op_spec, RankOpSpec)
        and op_spec.window_start is not None
        and op_spec.window_end is not None
    ):
        start, end = int(op_spec.window_start), int(op_spec.window_end)
        periods = [
            period for period in periods if year_in_window(period, start_year=start, end_year=end)
        ]
        table = table.filter(in_periods(table, periods))
    if len(periods) < 2:
        return []
    lines = table.group_by([*keys]).aggregate([(TIME_PERIOD_COLUMN, "count_distinct")])
    counts = cast("list[int]", lines.column(f"{TIME_PERIOD_COLUMN}_count_distinct").to_pylist())
    return periods if max(counts) > 1 else []


def _refuse_ratios_added(
    op_spec: OpSpecVariant, frame: Frame, *, is_ratio: Callable[[UnitCell], bool]
) -> None:
    """Refuse `composed_unit_sum_unsupported` for an `op_spec` that adds several years of ratios."""
    if not (periods := _years_added(op_spec, frame)):
        return
    units = Units.of(frame.table).declared()
    if units and all(map(is_ratio, units)):
        raise AnalysisRefused(
            Refusal.composed_unit_sum_unsupported(verb=op_spec.verb, unit=units[0], periods=periods)
        )


def _one_period(op_spec: OpSpecVariant) -> str | None:
    """The one period whose rows a `rank` or `filter` keeps, `None` where it keeps those of others."""
    if isinstance(op_spec, RankOpSpec):
        return op_spec.window_end if op_spec.window_start == op_spec.window_end else None
    if isinstance(op_spec, FilterOpSpec):
        return next(
            (
                str(each.value)
                for each in op_spec.predicates
                if each.kind == "ordered_threshold"
                and each.column == TIME_PERIOD_COLUMN
                and each.op == "eq"
            ),
            None,
        )
    return None


@dataclass(kw_only=True)
class _Walk:
    roots: Mapping[int, _Root]
    periods: ResolvedPeriods | None
    policy: Policy
    steps: list[EvaluatedStep] = field(default_factory=list)
    amounts: list[tuple[int, Amounts | None]] = field(default_factory=list)
    # What each sum over years added and by which columns, by node, until the step over it reads it.
    summed: dict[int, tuple[Frame, Sequence[str]]] = field(default_factory=dict)
    place_years: dict[str, frozenset[PlaceYear]] = field(default_factory=dict)
    reached: int = 0

    def _years_before(
        self, op_spec: OpSpecVariant, inputs: Mapping[str, Input], trees: Mapping[str, Any], cv: str
    ) -> dict[str, EarlyYears]:
        """`EvaluatedStep.early_years` of `op_spec`, whose `inputs` `trees` computed and whose result is of
        the content version `cv`."""
        if (compared := self.policy.compared_unit) is None:
            return {}
        rows = frozenset[PlaceYear]()
        for slot, side in inputs.items():
            tree = trees[slot]
            under = self.place_years.get(tree["frame"]["content_version"], ())
            rows |= place_years(
                side.frame, under, read=lambda unit, tree=tree: compared(unit, tree)
            )
        self.place_years[cv] = rows
        return years_before(op_spec, inputs, rows)

    def root_adds(self, root: int, taken: bool) -> bool:
        """Whether a value of `root` may add two amounts: the root states several for a value, or
        they are not known and a step above takes a difference, so it may be one itself."""
        amounts = self.roots[root].input.amounts
        return amounts is not None and (taken or amounts.parts is not None)

    def _named_at_zero(
        self, op_spec: OpSpecVariant, read: Input, tree: Mapping[str, Any]
    ) -> tuple[Input, dict[str, tuple[KeyPairs, ...]], tuple[DroppedKeys, ...]]:
        """`read`, the input `tree` computed, with a row of zero in the latest period for each line
        of a named place or party that has no row there, where `op_spec` reads that period alone
        and the period counts as zero for the line (`Policy.zero_years`), and the named by it. Beside them
        are the named that a filter to that period alone leaves out, which have no row in it."""
        asked, count = self.policy.asked, self.policy.zero_years
        if asked is None:
            return read, {}, ()
        period = asked.period if self.periods is None else self.periods.period
        if period is None or _one_period(op_spec) != period:
            return read, {}, ()
        columns = named_columns_under(tree, read.frame.columns, asked.named)
        if not columns:
            return read, {}, ()
        frame, named = read.frame, ()
        if count is not None and (zeros := count(tree)) is not None:
            frame, named = with_members_at_zero(frame, zeros, members_by=columns, year=period)
        without: tuple[DroppedKeys, ...] = ()
        alone = isinstance(op_spec, FilterOpSpec) and len(op_spec.predicates) == 1
        if alone and (lacking := keys_without_row(frame.table, columns, year=period)):
            keys = tuple(tuple(member for _, member in key) for key in lacking)
            members = tuple(member for (member,) in keys) if len(columns) == 1 else ()
            without = (
                DroppedKeys(
                    slot="data", keys=keys, without_rows=members, reason="no_figure_in_period"
                ),
            )
        if named:
            read = replace(read, frame=frame)
        return read, {period: named} if named else {}, without

    def _over_one_span(
        self,
        inputs: dict[str, Input],
        trees: Mapping[str, Mapping[str, Any]],
        summed: Mapping[str, tuple[int, Frame, Sequence[str]]],
    ) -> dict[str, list[int]]:
        """The years each of the two sides `inputs` of a share or quotient lacks of those their sums
        cover together, by side. Where each counts as zero in the sum that made the side (`summed`,
        `Policy.zero_years`), and the other side is not known to be asked for other years, the side
        is put over the years of both, its step says what counted as zero, and none is lacking."""
        spans = {
            slot: span
            for slot, each in inputs.items()
            if (slot in summed or "root" in trees[slot]) and (span := _span_of(each.frame))
        }
        if (count := self.policy.zero_years) is None or len({*spans.values()}) != 2:
            return {}
        first, last = min(span[0] for span in spans.values()), max(s[1] for s in spans.values())
        lacking = {
            slot: years
            for slot, (start, end) in spans.items()
            if (years := [*range(first, start), *range(end + 1, last + 1)])
        }
        zeros = {slot: count(trees[slot]["inputs"]["frame_ref"]) for slot in summed}
        alike = len({(each.first, each.last) for each in zeros.values() if each}) == 1
        for slot, years in lacking.items():
            held = None
            if alike and (of_side := zeros.get(slot)) is not None:
                node, frame, by = summed[slot]
                held = years_at_zero(frame, of_side, group_by=by, years=years, window=(first, last))
            if held is None:
                names = {"frame_ref": "numerator"}
                return {names.get(side, "denominator"): each for side, each in lacking.items()}
            self.steps = [
                replace(step, years_held=held) if step.node == node else step for step in self.steps
            ]
        for slot in lacking:
            inputs[slot] = _over_years(inputs[slot], f"{first}/{last}")
        return {}

    def derived(self, node: Mapping[str, Any]) -> tuple[VerbCall, dict[str, Any], dict[str, Any]]:
        """`node` computed, its computed tree, and how its facts were copied from its roots'
        (`Evaluation.carry`). Nodes are numbered as they are reached, before their inputs,
        which is `recipe.derived_nodes` order."""
        index = self.reached
        self.reached += 1
        inputs: dict[str, Input] = {}
        pairs: dict[str, dict[str, str]] = {}
        trees: dict[str, dict[str, Any]] = {}
        carries: dict[str, dict[str, Any]] = {}
        summed: dict[str, tuple[int, Frame, Sequence[str]]] = {}
        lacking: dict[str, list[int]] = {}
        for slot, child in node["inputs"].items():
            if "root" in child:
                root = self.roots[child["root"]]
                inputs[slot] = root.input
                pairs[slot] = pair(root.ref)
                trees[slot] = {"frame": pair(root.ref), "root": child["root"]}
                carries[slot] = {"root": child["root"]}
            else:
                reached = self.reached
                try:
                    call, trees[slot], carries[slot] = self.derived(child)
                except AnalysisRefused as refused:
                    if refused.path is not None:
                        refused.path = (slot, *refused.path)
                    raise
                if (added := self.summed.pop(reached, None)) is not None:
                    summed[slot] = reached, *added
                inputs[slot] = call.as_input()
                pairs[slot] = pair(call.ref)
        op_spec = node["op_spec"]
        memberships = self.policy.memberships
        parameters: Mapping[str, Any] = op_spec["parameters"]
        if self.periods is not None and isinstance(parameters.get(_ROLLING), Mapping):
            parameters = _anchored(
                parameters,
                verb=op_spec.get("verb"),
                period=self.periods.period,
                latest=self.policy.latest,
            )
        # What the last comparison of the two sides read, by slot.
        units: dict[str, ComparedUnit] = {}

        def compared(cell: UnitCell | None, slot: str) -> ComparedUnit:
            assert self.policy.compared_unit is not None
            units[slot] = self.policy.compared_unit(cell, trees[slot])
            return units[slot]

        def two_sides() -> tuple[ComparedUnit, ComparedUnit, SharedPlaces] | None:
            """The two sides that `units` has, with the places at which the call takes them
            together, `None` where it compared none."""
            if len(units) != 2:
                return None
            second = next(slot for slot in units if slot != "frame_ref")
            between = functools.partial(shared_places, built, inputs["frame_ref"], inputs[second])
            return units["frame_ref"], units[second], between

        try:
            built = node_op_spec({**op_spec, "parameters": parameters}, pairs)
            if (refused_by := self.policy.input_refused) and not _keeps_variables(built):
                for slot, each in inputs.items():
                    if (refusal := refused_by(each.frame, trees[slot])) is not None:
                        raise AnalysisRefused(replace(refusal, fix={**refusal.fix, "slot": slot}))
            if self.policy.is_ratio is not None:
                _refuse_ratios_added(
                    built, inputs["frame_ref"].frame, is_ratio=self.policy.is_ratio
                )
            inputs["frame_ref"], at_zero, without = self._named_at_zero(
                built, inputs["frame_ref"], trees["frame_ref"]
            )
            if isinstance(built, ShareOfOpSpec | QuotientOfOpSpec):
                lacking = self._over_one_span(inputs, trees, summed)
            call = call_verb(
                built,
                inputs,
                coverage_floor=self.policy.coverage_floor,
                max_frame_rows=self.policy.max_frame_rows,
                # Only the top node's facts reach the caller (`Evaluation.shape`).
                with_move_facts=index == 0,
                overlapping_reporters=self.policy.overlapping_reporters,
                total_members=None
                if self.policy.total_members is None
                else self.policy.total_members(_data_roots(node)),
                memberships=memberships if self.policy.sums_by_members else None,
                states_coverage=self.policy.states_coverage,
                compared_unit=None if self.policy.compared_unit is None else compared,
                with_amounts=memberships is not None and memberships.check,
                most_amounts=None if memberships is None else memberships.most_rows,
                zeros=self.policy.zero_years(trees["frame_ref"])
                if self.policy.zero_years is not None and _counts_zero_years(built)
                else None,
            )
        except AnalysisRefused as refused:
            if lacking and "denominator_periods" in refused.refusal.fix:
                refused.refusal = refused.refusal.lacking_years(lacking)
            if refused.code is RefusalCode.CROSS_FRAME_UNIT_UNBOUND and self.policy.compared_unit:
                # The refusal names the unbound side first, and each side is read by its slot.
                stated = refused.refusal.fix
                first = "frame_ref"
                second = next((slot for slot in inputs if slot != first), first)
                if stated["unbound_side"] not in ("left", "numerator"):
                    first, second = second, first
                compared(None, first)
                compared(unit_cell_from_json(stated["bound_unit"]), second)
            if units and refused.code in _UNIT_REFUSALS:
                apart = any(each.by_place or each.national for each in units.values()) and (
                    len({each.key for each in units.values()}) == 1
                    or (
                        op_spec["verb"] == "quotient_of"
                        and any(each.of_place for each in units.values())
                    )
                )
                unlike = others = frozenset[str]()
                if (sides := two_sides()) is not None:
                    one, other, between = sides
                    unlike = places_unlike(one, other, between)
                    others = between(one.place, other.place) - unlike
                # Two series that are no one unit at a place are paired at one place already.
                apart = apart and not unlike
                mixed = refused.code is RefusalCode.UNIT_HETEROGENEOUS
                if apart or unlike or (not mixed and all(each.money for each in units.values())):
                    found = {
                        "sides": {slot: dict(each.about) for slot, each in units.items()},
                        **({"places_apart": True} if apart else {}),
                        **(
                            {"unlike_at": sorted(unlike), "alike_elsewhere": bool(others)}
                            if unlike
                            else {}
                        ),
                    }
                    fix = {**refused.refusal.fix, **found}
                    refused.refusal = replace(refused.refusal, fix=fix)
            if refused.roots is None:
                refused.roots = tuple(sorted(set(_root_indices(node))))
                refused.verb = str(op_spec["verb"])
                refused.path = ()
            raise
        tree = {"frame": pair(call.ref), "op_spec": call.canonical_op_spec, "inputs": trees}
        if anchors := node.get(_ANCHOR_ROOTS):
            tree[_ANCHOR_ROOTS] = [
                {"frame": pair(self.roots[anchor["root"]].ref), "root": anchor["root"]}
                for anchor in anchors
            ]
        if (
            self.policy.zero_years is not None
            and isinstance(built, AggregateOpSpec)
            and built.aggregation == "sum"
            and TIME_PERIOD_COLUMN not in built.group_by
        ):
            self.summed[index] = inputs["frame_ref"].frame, built.group_by
        self.amounts.append((index, call.amounts))
        self.steps.append(
            EvaluatedStep(
                node=index,
                verb=str(op_spec["verb"]),
                sides=call.sides,
                dropped=call.dropped,
                step=call.step,
                reporters_summed=call.reporters_summed,
                summed_reporters=call.summed_reporters,
                framed_reporters=call.framed_reporters,
                exclusions=call.result.exclusions,
                dropped_keys=tuple(
                    dropped_keys(
                        call.result,
                        frame=call.result.frame,
                        exclusions=call.result.exclusions,
                        sides=call.sides,
                    )
                )
                + without,
                of_named=_of_named(call.result, trees["frame_ref"], self.policy.asked),
                years_held=call.result.years_held
                if isinstance(call.result, AggregateResult | RankResult)
                else None,
                keys_at_zero=call.result.keys_at_zero
                if isinstance(call.result, GrowthResult)
                else at_zero,
                cells_short=call.cells_short,
                unsure_at=frozenset() if (sides := two_sides()) is None else places_unsure(*sides),
                early_years=self._years_before(built, inputs, trees, call.ref.content_version),
            )
        )
        rule = call.carry_rule
        carried = {
            "rule": {"additive": rule.additive, "dimensionless": rule.dimensionless},
            # `call_verb`'s order: `frame_ref` first, then the other slots as the tree lists them.
            "inputs": [carries.pop("frame_ref"), *carries.values()],
        }
        return call, tree, carried
