"""`evaluate`: a recipe tree computed over its root frames.

A recipe tree is the `tree` of a recipe (`recipe`): a derived node is
`{"op_spec", "inputs"}`, `op_spec` a parsed canonical op-spec and `inputs` its
frame slots, each to the node of the frame in it; a root node is `{"root": i}`.
A node's `frame` pair, when present, is not read. `input_frames` gives each
root index its frame (`RootFrame`).

The tree is computed from its roots up. Each derived node's op-spec is rebuilt
with its slots naming its inputs' new pairs, and run as the verb's call runs it
(`calls.call_verb`), so each node's frame, `ops_` id and `ocv_` content version
are those the verbs give called one at a time on the same frames under the same policy. An `ocv_`
is unique within one policy. It is minted over the op-spec and the versions of the inputs, and the
policy says which rows a step leaves out and which years without a row it reads as zero
(`missing_years`).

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
import re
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
from dfo_analysis_engine.kernel.keys import MissingYears, YearsHeld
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
from dfo_analysis_engine.paired_verbs.share_of import (
    DividedAmounts,
    ShareOfResult,
    divided_amounts,
)
from dfo_analysis_engine.refusal import AnalysisRefused, PeriodReversed, Refusal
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
from dfo_analysis_engine.run.call_steps import left_out_before
from dfo_analysis_engine.run.calls import (
    CarriedFacts,
    CarryRule,
    DroppedSeries,
    Input,
    LeftOutNames,
    VerbCall,
    admit,
    build_op_spec,
    build_op_spec_request,
    carry,
    refused_parameter,
)
from dfo_analysis_engine.run.checked_calls import ADDING, call_verb
from dfo_analysis_engine.run.currency_years import EarlyYears, place_years, years_before
from dfo_analysis_engine.run.engine_refusals import CompositeComponent
from dfo_analysis_engine.run.missing_years import (
    at_period,
    counts_zero_years,
    keys_without_row,
)
from dfo_analysis_engine.run.one_year import (
    Change,
    OneYearMembers,
    RootRead,
    SummedRows,
    carries_sums,
    change_of,
    one_year_members,
)
from dfo_analysis_engine.run.policy import EXACT, Policy
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.run.step_places import PlaceYear
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    WINDOW_BOUNDS,
    AggregateOpSpec,
    FilterOpSpec,
    OpSpecRequestVariant,
    OrderedThresholdPredicateRequest,
    ParameterInvalid,
    Populations,
    RankOpSpec,
    RelativeYear,
    RollingRef,
    Verb,
    WindowRolling,
)
from dfo_analysis_engine.spec.recipe import check_rolling_place, derived_nodes, pair, rolling_places
from dfo_analysis_engine.spec.rolling import anchor_roots_of, canonical_populations
from dfo_analysis_engine.spec.steps import (
    CORE_CONTRIBUTORS_PARAM,
    LEFT_OUT_BEFORE_PARAM,
    Step,
)
from dfo_analysis_engine.verbs.aggregate import AggregateResult
from dfo_analysis_engine.verbs.compare import CompareResult
from dfo_analysis_engine.verbs.filter import FilterResult
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.verbs.join import JoinResult
from dfo_analysis_engine.verbs.leave_out import LeavingOut
from dfo_analysis_engine.verbs.rank import RankResult, year_in_window
from dfo_analysis_engine.verbs.side_read import same_names
from dfo_analysis_engine.verbs.sum_of import SumOfResult

__all__ = [
    "REPLAYED",
    "DropReason",
    "DroppedKeys",
    "EvaluatedStep",
    "Evaluation",
    "Policy",
    "RootFrame",
    "carried_through",
    "data_roots",
    "evaluate",
    "latest_period_of",
    "node_op_spec",
    "op_specs_parse",
]

_ROLLING = "rolling"
_YEAR = re.compile(r"[0-9]{4}")
_ANCHOR_ROOTS = "anchor_roots"

_POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


@dataclass(frozen=True, kw_only=True)
class RootFrame:
    """A root frame: the `{spec_id, content_version}` pair a tree's op-specs
    name it by, its rows, for a composite frame, its components as its
    manifest lists them, the facts about its measure and periods its
    manifest states (`calls.CarriedFacts`), and the dataset version it was
    read from (`read`), `None` where that is the pair itself. The pair's `content_version` is the
    `cv_` a verb reading the frame mints over. `left_out` are the members the sums that made the
    frame left out (`calls.Input.left_out`), for a frame that is itself a tree's result."""

    ref: FrameRef
    frame: Frame
    components: tuple[CompositeComponent, ...] = ()
    carried: CarriedFacts = field(default_factory=CarriedFacts)
    read: RootRead | None = None
    left_out: LeftOutNames = field(default_factory=dict, repr=False)


logger = logging.getLogger(__name__)

# The verbs that add values of their inputs, and those that take one from another.
_ADDING_VERBS = frozenset({Verb.AGGREGATE, Verb.SUM_OF, Verb.SHARE_OF, Verb.QUOTIENT_OF})
_TAKING_VERBS = frozenset({Verb.COMPARE, Verb.GROWTH})


def verb_of(node: Mapping[str, Any]) -> Verb:
    return Verb(node["step"].verb if "step" in node else node["op_spec"]["verb"])


type StepCall = tuple[str, Mapping[str, Any]]
"""The verb of a step, and its parameters."""


REPLAYED = "replayed"
"""The member of a recipe tree's node, true for a stored op-spec run over the versions it was
stored for, whose left-out members are not checked for holders again (`NO_HOLDERS`). The
computed tree states none."""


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
    says whether a value of a root may add two amounts, given `taken`."""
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
        "class_unknown",
    ]
)
"""Why a step leaves out a key or some rows of it. A verb over one input gives a `GapReason` for a
key it has no row for. Over two inputs, the step has no row for a key that the other input lacks in
every period (`unmatched_key`), has in other periods only (`period_unmatched`), or has as zero in
every period both have (`zero_denominator`). A key the step keeps loses the periods one input alone
has (`some_periods_unmatched`) and those with a zero denominator (`some_zero_denominators`).
`unit_unbound` is rows with no unit beside rows that have one. A `filter` on a level of place
leaves out a place whose level is not known (`level_unknown`), and one on the class or type of a
party or place a member with none (`class_unknown`)."""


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
    """What a verb's `result`, whose rows are `frame`, left out of each input (`DropReason`). A
    reason that left nothing out has no entry. A ratio has only what its numerator lost, since a
    denominator that no numerator asks for is left out of nothing. It also has nothing of a group
    total that its call left out of the denominator. `sides` maps `data` and `other` to the engine
    sides, `None` for a verb whose `data` is its left side. The rows a predicate or a period leaves
    out, and those past a limit, were asked for and are no part of this, save the members whose
    level, class or type a predicate cannot tell."""
    found: list[_Dropped] = []
    named = sides or {"data": "left", "other": "right"}
    totals: frozenset[KeyPairs] = frozenset()
    match result:
        case GrowthResult() | RankResult():
            found += [("data", reason, keys, None) for reason, keys in result.keys_left_out.items()]
        case FilterResult():
            found.append(("data", "level_unknown", result.keys_of_unknown_level, None))
            found.append(("data", "class_unknown", result.keys_of_unknown_class, None))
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
    that may be in two units (`calls.VerbCall.unsure_at`). `early_years` has, by place,
    the years before its currency whose amounts it takes together with another's
    (`run.currency_years`). `leaving_out` is what an `aggregate` left out of its sum
    (`AggregateResult.leaving_out`), None for any other call. `core_contributors` are those of its
    members whose core contributions stay in the sum (`Policy.core_contributors`), which `step`
    names under `CORE_CONTRIBUTORS_PARAM`. `left_out_before` has, for each side whose input lists a
    column without a member and whose result drops it, what the call still adds beside that member
    (`calls.VerbCall.left_out_before`), with the core contributors among those left out."""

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
    leaving_out: LeavingOut | None = None
    core_contributors: tuple[str, ...] = ()
    left_out_before: tuple[tuple[LeavingOut, tuple[str, ...]], ...] = ()


def _with_params(step: Step | None, stated: Mapping[str, Sequence[Any]]) -> Step | None:
    """`step` with each parameter of `stated` that has an entry."""
    added = {name: list(entries) for name, entries in stated.items() if entries}
    if step is None or not added:
        return step
    params = step.params if isinstance(step.params, dict) else {}
    return step.model_copy(update={"params": dict(sorted({**params, **added}.items()))})


# What is known of a frame under a policy without rules.
_NOT_ASKED: Any = None


@dataclass(frozen=True, kw_only=True)
class Evaluation[Known]:
    """A tree's result.

    `ref` and `frame` are the top node's `{ops_, ocv_}` pair and frame, and
    `exclusions`, `execution_identity` and `shape` (`calls.VerbCall.shape`) its
    call's. `summary` is the top call's summary in its normal envelope
    (`calls.VerbCall.summary`), the only node's summary `evaluate` builds.
    `resolved_periods` is the latest period the rolling op-specs
    count from, `None` for a tree of fixed periods. `tree` is the tree as
    computed: each derived node with its `frame` pair and its canonical op-spec
    over its inputs' pairs, and each root node with its root frame's pair. `known` is what the
    policy's rules know of `frame` beyond its cells (`policy.Rules.after`), `None` without rules.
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
    found, and why the check was cut short where it was. Under `with_result` nothing is checked.
    `divided` has the two amounts of each row where the rows are those of a `share_of`
    (`_keeps_values`) and `states_result` asks. `one_year_members` are the
    members with a figure in one year alone of a change the tree computes over a sum
    (`dfo_analysis_engine.run.one_year`), empty when there are none, and None when the tree
    computes no such change or its rows do not tell the members. `sums` are the rows of the sums that
    the values of `frame` are, the last sum's first, where the policy's `states_sums` asks.
    `left_out` are the members the sums behind each variable of `frame` left out, for a caller that
    reads the result as a root of another tree (`RootFrame.left_out`)."""

    ref: FrameRef
    frame: Frame
    resolved_periods: ResolvedPeriods | None
    exclusions: tuple[Exclusion, ...]
    execution_identity: ExecutionIdentity
    shape: VerbResult = field(repr=False)
    summary: dict[str, Any] = field(repr=False)
    tree: dict[str, Any] = field(repr=False)
    known: Known = field(default=_NOT_ASKED, repr=False)
    counted_twice: Checked[CountedTwice]
    added_over_years: Checked[AddedOverYears]
    part_of_no_whole: Checked[PartOfNoWhole]
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)
    carry: dict[str, Any] = field(default_factory=dict, repr=False)
    amounts: Amounts | None = field(default=None, repr=False)
    divided: DividedAmounts | None = field(default=None, repr=False)
    one_year_members: tuple[OneYearMembers, ...] | None = None
    sums: tuple[SummedRows, ...] = field(default=(), repr=False)
    left_out: LeftOutNames = field(default_factory=dict, repr=False)


def evaluate[Known](
    recipe: Mapping[str, Any],
    input_frames: Mapping[int, RootFrame],
    *,
    policy: Policy[Known] = EXACT,
) -> Evaluation[Known]:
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
    if (rules := policy.rules) is not None:
        roots = {
            index: replace(
                root,
                input=replace(root.input, known=rules.of_root(root.ref.content_version)),
            )
            for index, root in roots.items()
        }
    periods = _latest_period(recipe, roots, asked=policy.asked)
    walk = _Walk(
        roots=roots,
        periods=periods,
        policy=policy,
        states_result=memberships is not None and memberships.states_result,
    )
    call, tree, carried, known, sums, changes = walk.derived(recipe, sums_wanted=policy.states_sums)
    checking = (
        replace(memberships, failed=functools.cache(memberships.failed))
        if memberships is not None
        and memberships.check
        and not memberships.with_result
        and may_add(recipe, root_adds=walk.root_adds)
        else None
    )
    twice = _checked(counted_twice, walk.amounts, memberships=checking)
    divided = walk.divided.get(call.ref.content_version)
    return Evaluation(
        ref=call.ref,
        frame=call.frame,
        resolved_periods=periods,
        exclusions=call.exclusions,
        execution_identity=call.execution_identity,
        shape=call.shape,
        summary=call.summary(),
        tree=tree,
        known=known,
        steps=tuple(sorted(walk.steps, key=lambda step: step.node)),
        carry=carried,
        counted_twice=_of_a_doubled_sum(twice, walk.amounts, memberships=checking),
        added_over_years=_checked(added_over_years, walk.amounts, memberships=checking),
        part_of_no_whole=_checked(part_of_no_whole, walk.amounts, memberships=checking),
        amounts=call.amounts
        if memberships is not None and (memberships.with_result or memberships.states_result)
        else None,
        divided=None if divided is None else divided.beside(call.frame),
        one_year_members=one_year_members(changes.values()),
        sums=sums,
        left_out=call.left_out,
    )


def _stated_amounts(root: _Root, *, memberships: Memberships) -> Amounts | None:
    """`Memberships.stored` for `root`, not known, logged, where it cannot be read."""
    frame, version = root.input.frame, root.ref.content_version
    try:
        amounts = memberships.stored(version, frame, memberships.most_rows)
    except Exception:
        logger.warning("What an input adds up could not be read", exc_info=True)
        return FAILED
    if amounts is not None and amounts.parts is None:
        logger.warning(
            "What the %d rows of the input %s add up is not known", frame.num_rows, version
        )
    return amounts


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
    if checked.cut is not None and checked.found is None:
        logger.warning(
            "What a result adds up was not checked by %s: %s",
            getattr(check, "__name__", check),
            _why_unmade(amounts, checked.cut),
        )
    if checked.cut is Cut.AGAIN:
        memberships.failed()
    return checked


def _why_unmade(amounts: Amounts | None, cut: Cut) -> str:
    """Why a check of `amounts` ended with nothing found, for a log."""
    if amounts is None or amounts.parts is None:
        return "the amounts are not known"
    over = "its time was over or a read failed" if cut is Cut.AGAIN else "it is past a limit"
    return f"{over}, with sums of {', '.join(map(str, amounts.sum_rows))} amounts"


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
    """`checked`, what the last of `held` counts twice. Where that is only possible, and its
    values are a mean, or the largest or smallest, of sums that are certain to count an amount
    twice, this is the fault of the step that adds them (`run.amounts.certain_below`)."""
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
    read: RootRead
    input: Input


def data_roots(node: Mapping[str, Any]) -> frozenset[int]:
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
            read=root.read or RootRead(**pair(root.ref)),
            input=admit(
                root.frame,
                content_version=root.ref.content_version,
                components=root.components,
                carried=root.carried,
                left_out=root.left_out,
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


def _in_known_years(
    op_spec: Mapping[str, Any], pairs: Mapping[str, Mapping[str, str]]
) -> OpSpecVariant:
    """`node_op_spec` of an `op_spec` whose window holds the years it runs on.

    Raises:
        PeriodReversed: The window of a `growth` does not end after its start, or that of a `rank`
            ends before it.
        AnalysisRefused: `op_spec_invalid`, for any other fault.
    """
    try:
        return node_op_spec(op_spec, pairs)
    except AnalysisRefused as refused:
        start, end = (op_spec["parameters"].get(bound) for bound in WINDOW_BOUNDS)
        if not all(isinstance(year, str) and _YEAR.fullmatch(year) for year in (start, end)):
            raise
        if start > end or (start == end and op_spec.get("verb") == Verb.GROWTH):
            raise PeriodReversed(refused.refusal, start=start, end=end) from refused
        raise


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


def _keeps_values(op_spec: OpSpecVariant) -> bool:
    """Whether each row of the step's result has the value of the row of its input with the same
    members and period: a `filter`, and a `rank` that neither reduces periods to one value nor
    gives positions."""
    if isinstance(op_spec, RankOpSpec):
        return op_spec.aggregation is None and not (op_spec.per_period and op_spec.limit is None)
    return op_spec.verb == Verb.FILTER


def _without_period(
    op_spec: OpSpecVariant, frame: Frame, columns: Sequence[str], *, period: str
) -> tuple[DroppedKeys, ...]:
    """The keys of `columns` in `frame` that a filter to `period` alone leaves out, which have no
    row in it. Empty for any other `op_spec`."""
    if not isinstance(op_spec, FilterOpSpec) or len(op_spec.predicates) != 1:
        return ()
    lacking = keys_without_row(frame.table, columns, period=period)
    if not lacking:
        return ()
    keys = tuple(tuple(member for _, member in key) for key in lacking)
    members = tuple(member for (member,) in keys) if len(columns) == 1 else ()
    return (
        DroppedKeys(slot="data", keys=keys, without_rows=members, reason="no_figure_in_period"),
    )


# What tells one change over a sum from another (`_Walk._recorded_change`).
type _Place = tuple[object, ...]


@dataclass(kw_only=True)
class _Walk[Known]:
    roots: Mapping[int, _Root]
    periods: ResolvedPeriods | None
    policy: Policy[Known]
    states_result: bool
    steps: list[EvaluatedStep] = field(default_factory=list)
    amounts: list[tuple[int, Amounts | None]] = field(default_factory=list)
    place_years: dict[str, tuple[PlaceYear, ...]] = field(default_factory=dict)
    divided: dict[str, DividedAmounts] = field(default_factory=dict)
    reached: int = 0
    # Each change over a sum by the totals, years and entities it reads, so the relative
    # and the absolute change of the same totals are read once.
    changes: dict[_Place, Change] = field(default_factory=dict)

    def _years_before(
        self, op_spec: OpSpecVariant, inputs: Mapping[str, Input], pairs: Mapping[str, Any], cv: str
    ) -> dict[str, EarlyYears]:
        """`EvaluatedStep.early_years` of `op_spec`, whose `inputs` are the frames of `pairs` and
        whose result is of the content version `cv`."""
        if (rules := self.policy.rules) is None:
            return {}
        rows: dict[PlaceYear, None] = {}
        for slot, side in inputs.items():
            under = self.place_years.get(pairs[slot]["content_version"], ())
            read = functools.partial(rules.compared_unit, known=side.known)
            rows |= dict.fromkeys(place_years(side.frame, under, read=read))
        self.place_years[cv] = tuple(rows)
        return years_before(op_spec, inputs, rows)

    def root_adds(self, root: int, taken: bool) -> bool:
        """Whether a value of `root` may add two amounts: the root states several for a value, or
        they are not known and a step above takes a difference, so it may be one itself."""
        amounts = self.roots[root].input.amounts
        return amounts is not None and (taken or amounts.parts is not None)

    def _named_in_latest(
        self, op_spec: OpSpecVariant, frame: Frame, tree: Mapping[str, Any]
    ) -> tuple[str, tuple[str, ...]] | None:
        """The latest period, where `op_spec` reads it alone, and the columns of `frame`, which
        `tree` computed, that have the places or parties a reader names, `None` for any other."""
        if (asked := self.policy.asked) is None:
            return None
        period = asked.period if self.periods is None else self.periods.period
        if period is None or _one_period(op_spec) != period:
            return None
        columns = named_columns_under(tree, frame.columns, asked.named)
        return (period, columns) if columns else None

    def derived(
        self, node: Mapping[str, Any], *, sums_wanted: bool = False
    ) -> tuple[
        VerbCall,
        dict[str, Any],
        dict[str, Any],
        Known,
        tuple[SummedRows, ...],
        dict[_Place, Change],
    ]:
        """`node` computed, its computed tree, how its facts were copied from its roots'
        (`Evaluation.carry`), what is known of it (`policy.Rules.after`), where the step above asks
        for them (`sums_wanted`) the rows of the sums its result is made of, its own first
        (`one_year.carries_sums`), and the changes over a sum at or below it, each with the groups
        its result keeps. Nodes are numbered as they are reached, before their inputs, which is
        `recipe.derived_nodes` order."""
        index = self.reached
        self.reached += 1
        inputs: dict[str, Input] = {}
        pairs: dict[str, dict[str, str]] = {}
        trees: dict[str, dict[str, Any]] = {}
        carries: dict[str, dict[str, Any]] = {}
        sums: tuple[SummedRows, ...] = ()
        below: dict[str, dict[_Place, Change]] = {}
        reads_sums = carries_sums(node["op_spec"].get("verb"), wanted=sums_wanted)
        for slot, child in node["inputs"].items():
            if "root" in child:
                root = self.roots[child["root"]]
                inputs[slot] = root.input
                pairs[slot] = pair(root.ref)
                trees[slot] = {"frame": pair(root.ref), "root": child["root"]}
                carries[slot] = {"root": child["root"]}
                if reads_sums and self.policy.root_sums is not None:
                    sums = self.policy.root_sums(root.ref.content_version)
            else:
                try:
                    call, trees[slot], carries[slot], known, sums, below[slot] = self.derived(
                        child, sums_wanted=reads_sums
                    )
                except AnalysisRefused as refused:
                    if refused.path is not None:
                        refused.path = (slot, *refused.path)
                    raise
                inputs[slot] = replace(call.as_input(), known=known)
                pairs[slot] = pair(call.ref)
        op_spec = node["op_spec"]
        parameters: Mapping[str, Any] = op_spec["parameters"]
        if self.periods is not None and isinstance(parameters.get(_ROLLING), Mapping):
            parameters = _anchored(
                parameters,
                verb=op_spec.get("verb"),
                period=self.periods.period,
                latest=self.policy.latest,
            )
        try:
            built = _in_known_years({**op_spec, "parameters": parameters}, pairs)
            if (rules := self.policy.rules) is not None and not _keeps_variables(built):
                for slot, each in inputs.items():
                    if (refusal := rules.input_refused(each.frame, trees[slot])) is not None:
                        raise AnalysisRefused(replace(refusal, fix={**refusal.fix, "slot": slot}))
            if self.policy.is_ratio is not None:
                _refuse_ratios_added(
                    built, inputs["frame_ref"].frame, is_ratio=self.policy.is_ratio
                )
            frame = inputs["frame_ref"].frame
            named = self._named_in_latest(built, frame, trees["frame_ref"])
            zeros = None
            if rules is not None and (named or counts_zero_years(built)):
                zeros = rules.zero_years(trees["frame_ref"])
            added = MissingYears()
            without: tuple[DroppedKeys, ...] = ()
            if named is not None:
                period, columns = named
                if zeros is not None:
                    added = at_period(frame, zeros, by=columns, period=period)
                if added.rows is not None:
                    frame = Frame.from_table(
                        columns=frame.columns, table=pa.concat_tables([frame.table, added.rows])
                    )
                    inputs["frame_ref"] = replace(inputs["frame_ref"], frame=frame)
                without = _without_period(built, frame, columns, period=period)
            call = call_verb(
                built,
                inputs,
                policy=self.policy,
                trees=trees,
                zeros=zeros,
                # Only the top node's facts reach the caller (`Evaluation.shape`).
                with_move_facts=index == 0,
                total_members=None
                if self.policy.total_members is None
                else self.policy.total_members(data_roots(node)),
                covers=None if self.policy.covers is None else self.policy.covers(data_roots(node)),
                replayed=node.get(REPLAYED) is True,
            )
        except AnalysisRefused as refused:
            if refused.roots is None:
                refused.roots = tuple(sorted(set(_root_indices(node))))
                refused.verb = str(op_spec["verb"])
                refused.path = ()
            raise
        changes = _kept_changes(below, call)
        if not reads_sums:
            sums = ()
        elif isinstance(call.result, AggregateResult) and isinstance(built, AggregateOpSpec):
            sums = _with_own_rows(built, call.result, sums)
        elif isinstance(call.result, GrowthResult) and sums:
            place, change = self._recorded_change(
                node, call.result, read=inputs["frame_ref"], pairs=pairs, sums=sums
            )
            changes[place] = change
            sums = ()
        tree = {"frame": pair(call.ref), "op_spec": call.canonical_op_spec, "inputs": trees}
        if anchors := node.get(_ANCHOR_ROOTS):
            tree[_ANCHOR_ROOTS] = [
                {"frame": pair(self.roots[anchor["root"]].ref), "root": anchor["root"]}
                for anchor in anchors
            ]
        self.amounts.append((index, call.amounts))
        if self.states_result:
            under = self.divided.get(pairs["frame_ref"]["content_version"])
            if isinstance(call.result, ShareOfResult):
                self.divided[call.ref.content_version] = divided_amounts(call.result)
            elif under is not None and _keeps_values(built):
                self.divided[call.ref.content_version] = under
        leaving_out = call.result.leaving_out if isinstance(call.result, AggregateResult) else None
        contributors = self._core_contributors(node, leaving_out)
        before = tuple(
            (facts, self._core_contributors(node["inputs"][slot], facts))
            for slot, facts in call.left_out_before
        )
        self.steps.append(
            EvaluatedStep(
                node=index,
                verb=str(op_spec["verb"]),
                sides=call.sides,
                dropped=call.dropped,
                step=_with_params(
                    call.step,
                    {
                        CORE_CONTRIBUTORS_PARAM: contributors,
                        LEFT_OUT_BEFORE_PARAM: [
                            entry
                            for facts, stay in before
                            if (entry := left_out_before(facts, stay))
                        ],
                    },
                ),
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
                else added.at_zero,
                cells_short=call.cells_short,
                unsure_at=call.unsure_at,
                early_years=self._years_before(built, inputs, pairs, call.ref.content_version),
                leaving_out=leaving_out,
                core_contributors=contributors,
                left_out_before=before,
            )
        )
        rule = call.carry_rule
        carried = {
            "rule": {"additive": rule.additive, "dimensionless": rule.dimensionless},
            # `call_verb`'s order: `frame_ref` first, then the other slots as the tree lists them.
            "inputs": [carries.pop("frame_ref"), *carries.values()],
        }
        known = _NOT_ASKED
        if (rules := self.policy.rules) is not None:
            by_slot = {slot: each.known for slot, each in inputs.items()}
            known = rules.after(built, by_slot, name=call.ref.spec_id)
        return call, tree, carried, known, sums, changes

    def _core_contributors(
        self, node: Mapping[str, Any], leaving_out: LeavingOut | None
    ) -> tuple[str, ...]:
        """`Policy.core_contributors` of `leaving_out` over the roots `node` reads, or is."""
        if leaving_out is None or self.policy.core_contributors is None:
            return ()
        roots = frozenset({node["root"]}) if "root" in node else data_roots(node)
        return tuple(self.policy.core_contributors(roots)(leaving_out))

    def _recorded_change(
        self,
        node: Mapping[str, Any],
        growth: GrowthResult,
        *,
        read: Input,
        pairs: Mapping[str, Mapping[str, str]],
        sums: tuple[SummedRows, ...],
    ) -> tuple[_Place, Change]:
        """The one-year members behind `growth`, the result of `node` over the totals `read` of
        `sums`, and their place, read once for every change over the same totals and entities."""
        ref = FrameRef(**pairs["frame_ref"])
        keys = frozenset(one.entity_key for one in growth.entity_growths)
        place = (ref.content_version, growth.window_start, growth.window_end, keys)
        if place in self.changes:
            return place, self.changes[place]
        read_roots = data_roots(node)
        newest = self.policy.newest_year
        self.changes[place] = change_of(
            growth,
            totals=read.frame,
            ref=ref,
            sums=sums,
            roots=tuple(dict.fromkeys(self.roots[index].read for index in sorted(read_roots))),
            root_rows=[self.roots[index].input.frame.table for index in sorted(read_roots)],
            newest_year=None if newest is None else newest(read_roots),
            memberships=None if self.policy.rules is None else self.policy.memberships,
        )
        return place, self.changes[place]


def _kept_changes(
    below: Mapping[str, Mapping[_Place, Change]], call: VerbCall
) -> dict[_Place, Change]:
    """The changes `below` each input of `call`, each with the groups its result is made of:
    those the rows read of the input name (`SideRead.rows`) and the result, by the columns it has
    from that input, still names. A change two sides read keeps the groups of either."""
    kept: dict[_Place, Change] = {}
    for side in call.reads:
        for place, change in below.get(side.slot, {}).items():
            read = change.kept(side.rows, same_names(change.columns)).kept(
                call.frame.table, side.names
            )
            kept[place] = read if place not in kept else kept[place].joined(read)
    return kept


def _with_own_rows(
    op_spec: AggregateOpSpec, result: AggregateResult, below: tuple[SummedRows, ...]
) -> tuple[SummedRows, ...]:
    """The sums behind the result of the `aggregate` `op_spec`, its own rows before those of the
    sums it read, `below`. None for any other aggregation, whose values are no sum of its
    members' figures, and for a sum across periods."""
    if op_spec.aggregation != "sum" or TIME_PERIOD_COLUMN not in op_spec.group_by:
        return ()
    (read,) = result.reads
    return (SummedRows(rows=read.rows, group_by=tuple(op_spec.group_by)), *below)
