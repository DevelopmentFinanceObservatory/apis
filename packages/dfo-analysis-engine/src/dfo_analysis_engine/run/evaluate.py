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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from pydantic import TypeAdapter, ValidationError

from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.columnar import no_sets
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.run.anchor import ResolvedPeriods, latest_period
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
from dfo_analysis_engine.run.checked_calls import (
    call_verb,
)
from dfo_analysis_engine.run.engine_refusals import CompositeComponent
from dfo_analysis_engine.run.one_year import (
    Change,
    OneYearMembers,
    RootRead,
    SummedRows,
    carries_sums,
    change_of,
    one_year_members,
)
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    WINDOW_BOUNDS,
    AggregateOpSpec,
    CompareOpSpec,
    JoinOpSpec,
    OpSpecRequestVariant,
    OrderedThresholdPredicateRequest,
    ParameterInvalid,
    Populations,
    QuotientOfOpSpec,
    RelativeYear,
    RollingRef,
    ShareOfOpSpec,
    SumOfOpSpec,
    WindowRolling,
)
from dfo_analysis_engine.spec.recipe import check_rolling_place, derived_nodes, pair, rolling_places
from dfo_analysis_engine.spec.rolling import anchor_roots_of, canonical_populations
from dfo_analysis_engine.spec.steps import Step, TotalMembers
from dfo_analysis_engine.verbs.aggregate import AggregateResult
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.verbs.leave_out import NO_HOLDERS, Covers, LeavingOut

__all__ = [
    "REPLAYED",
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
_ANCHOR_ROOTS = "anchor_roots"

_POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


@dataclass(frozen=True, kw_only=True)
class RootFrame:
    """A root frame: the `{spec_id, content_version}` pair a tree's op-specs
    name it by, its rows, for a composite frame, its components as its
    manifest lists them, the facts about its measure and periods its
    manifest states (`calls.CarriedFacts`), and the dataset version it was
    read from (`read`), `None` where that is the pair itself. The pair's `content_version` is the
    `cv_` a verb reading the frame mints over."""

    ref: FrameRef
    frame: Frame
    components: tuple[CompositeComponent, ...] = ()
    carried: CarriedFacts = field(default_factory=CarriedFacts)
    read: RootRead | None = None


type CoreContributors = Callable[[LeavingOut], Sequence[str]]
"""Of the members a sum left out, by the names the call gives them, those whose core
contributions stay in the figures of the multilateral organisations the sum still adds. The
caller reads it from its code index, which the engine cannot."""

CORE_CONTRIBUTORS_PARAM = "core_contributors"
"""The parameter of an `aggregate` step that names them, beside `leave_out`. A step's `kept`
holds counts alone, and a reader needs to know whose money stays."""


def _with_core_contributors(step: Step | None, members: Sequence[str]) -> Step | None:
    """`step` naming `members` under `CORE_CONTRIBUTORS_PARAM`, as it is with none."""
    if step is None or not members:
        return step
    params = step.params if isinstance(step.params, dict) else {}
    stated = {**params, CORE_CONTRIBUTORS_PARAM: list(members)}
    return step.model_copy(update={"params": dict(sorted(stated.items()))})


@dataclass(frozen=True, kw_only=True)
class Policy:
    """How a tree is evaluated.

    `latest` rewrites each rolling literal to the latest period of the roots,
    where `False` requires it to be that period already. `coverage_floor` is the
    least share of the expected grid an `aggregate` or `rank` result covers, and
    `max_frame_rows` the most rows a `join` writes. `overlapping_reporters` names
    the member provenances, as `reporting_organisation` cells have them, whose
    accounts overlap, so that a value adding rows of two or more of them counts
    them (`EvaluatedStep.reporters_summed`). `total_members`, given the indices of the roots
    whose rows a call reads (`data_roots`), gives the members of each party total those
    roots' data may lack (`steps.TotalMembers`), by which a rank's step counts the members of
    the totals it leaves out that it does not rank, and the totals with no declared group
    (`steps.unranked_counts`). `None` counts none. `covers`, given the same indices, states
    which cells of those roots' data may hold each member an `aggregate` leaves out
    (`dfo_analysis_engine.verbs.leave_out`). `None` refuses every `leave_out` but one on a node
    marked `REPLAYED`. `newest_year`, given the same indices, gives the newest year the sources
    of those roots report for the variables read, whatever years the roots hold, and `None`
    where it is unknown, as it is under a policy without it (`one_year.change_of`).
    `core_contributors`, given the same indices, gives of the members an `aggregate` left out
    those whose core contributions stay in the figures of the multilaterals it still adds,
    which its step states (`_with_core_contributors`). `None` states none."""

    latest: bool = False
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR
    max_frame_rows: int = DEFAULT_MAX_FRAME_ROWS
    overlapping_reporters: frozenset[str] = frozenset()
    total_members: Callable[[frozenset[int]], TotalMembers] | None = None
    covers: Callable[[frozenset[int]], Covers] | None = None
    newest_year: Callable[[frozenset[int]], int | None] | None = None
    core_contributors: Callable[[frozenset[int]], CoreContributors] | None = None


REPLAYED = "replayed"
"""The member of a recipe tree's node, true for a stored op-spec run over the versions it was
stored for, whose left-out members are not checked for holders again (`NO_HOLDERS`). The
computed tree states none."""

_EXACT = Policy()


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
    result's rows set side by side (`calls.VerbCall.framed_reporters`). `leaving_out` is what
    an `aggregate` left out of its sum (`AggregateResult.leaving_out`), None for any other call."""

    node: int
    verb: str
    sides: Mapping[str, str] | None
    dropped: tuple[DroppedSeries, ...]
    step: Step | None
    reporters_summed: int = 0
    summed_reporters: pa.Array = field(default_factory=no_sets, repr=False)
    framed_reporters: frozenset[str] = frozenset()
    leaving_out: LeavingOut | None = None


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
    order, `frame_ref` first, and each root node as `{"root": i}`. `one_year_members` are the
    members with a figure in one year alone of a change the tree computes over a sum
    (`dfo_analysis_engine.run.one_year`), empty when there are none, and None when the tree
    computes no such change or its rows do not tell the members."""

    ref: FrameRef
    frame: Frame
    resolved_periods: ResolvedPeriods | None
    exclusions: tuple[Exclusion, ...]
    execution_identity: ExecutionIdentity
    shape: VerbResult = field(repr=False)
    summary: dict[str, Any] = field(repr=False)
    tree: dict[str, Any] = field(repr=False)
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)
    carry: dict[str, Any] = field(default_factory=dict, repr=False)
    one_year_members: tuple[OneYearMembers, ...] | None = None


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
    periods = _latest_period(recipe, roots)
    walk = _Walk(roots=roots, periods=periods, policy=policy)
    call, tree, carried, _, changes = walk.derived(recipe)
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
        one_year_members=one_year_members(changes.values()),
    )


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
    tree: Mapping[str, Any], input_frames: Mapping[int, RootFrame]
) -> ResolvedPeriods | None:
    """The latest period `evaluate` counts the rolling op-specs of `tree` from, `None` for a
    tree of fixed periods. Only the roots the period is taken over are admitted.

    Raises:
        AnalysisRefused: `rolling_populations_differ`, `op_spec_invalid` for populations that
            do not parse, or the anchor's refusals.
        ValueError: A root the period is taken over has no frame.
    """
    reached = (node["root"] for node in anchor_roots_of(tree))
    return _latest_period(tree, _admitted_roots(reached, input_frames))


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
            ),
        )
    return admitted


def _latest_period(tree: Mapping[str, Any], roots: Mapping[int, _Root]) -> ResolvedPeriods | None:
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
    return latest_period(populations, list(reached.values()))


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


# What tells one change over a sum from another (`_Walk._recorded_change`).
type _Place = tuple[object, ...]


@dataclass(kw_only=True)
class _Walk:
    roots: Mapping[int, _Root]
    periods: ResolvedPeriods | None
    policy: Policy
    steps: list[EvaluatedStep] = field(default_factory=list)
    reached: int = 0
    # Each change over a sum by the totals, years and entities it reads, so the relative
    # and the absolute change of the same totals are read once.
    changes: dict[_Place, Change] = field(default_factory=dict)

    def derived(
        self, node: Mapping[str, Any], *, sums_wanted: bool = False
    ) -> tuple[
        VerbCall, dict[str, Any], dict[str, Any], tuple[SummedRows, ...], dict[_Place, Change]
    ]:
        """`node` computed, its computed tree, how its facts were copied from its roots'
        (`Evaluation.carry`), where the step above asks for them (`sums_wanted`) the rows
        of the sums its result is made of, its own first (`one_year.carries_sums`), and the
        changes over a sum at or below it, each with the groups its result keeps. Nodes are
        numbered as they are reached, before their inputs, which is `recipe.derived_nodes`
        order."""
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
            else:
                call, trees[slot], carries[slot], sums, below[slot] = self.derived(
                    child, sums_wanted=reads_sums
                )
                inputs[slot] = call.as_input()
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
            built = node_op_spec({**op_spec, "parameters": parameters}, pairs)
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
                else self.policy.total_members(data_roots(node)),
                covers=NO_HOLDERS
                if node.get(REPLAYED) is True
                else None
                if self.policy.covers is None
                else self.policy.covers(data_roots(node)),
            )
        except AnalysisRefused as refused:
            if refused.roots is None:
                refused.roots = tuple(sorted(set(_root_indices(node))))
            raise
        changes = _kept_changes(below, built, call)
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
        leaving_out = call.result.leaving_out if isinstance(call.result, AggregateResult) else None
        self.steps.append(
            EvaluatedStep(
                node=index,
                verb=str(op_spec["verb"]),
                sides=call.sides,
                dropped=call.dropped,
                step=call.step
                if leaving_out is None or self.policy.core_contributors is None
                else _with_core_contributors(
                    call.step, self.policy.core_contributors(data_roots(node))(leaving_out)
                ),
                reporters_summed=call.reporters_summed,
                summed_reporters=call.summed_reporters,
                framed_reporters=call.framed_reporters,
                leaving_out=leaving_out,
            )
        )
        rule = call.carry_rule
        carried = {
            "rule": {"additive": rule.additive, "dimensionless": rule.dimensionless},
            # `call_verb`'s order: `frame_ref` first, then the other slots as the tree lists them.
            "inputs": [carries.pop("frame_ref"), *carries.values()],
        }
        return call, tree, carried, sums, changes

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
            newest_year=None if newest is None else newest(read_roots),
        )
        return place, self.changes[place]


@dataclass(frozen=True, kw_only=True)
class _Side:
    """What a step reads of one input: the `slot`, the `entity` its rows are bound to, and the
    column of the step's result that `names` gives each input column its rows are matched by,
    None where the result keeps the input's columns under their own names."""

    slot: str
    entity: Mapping[str, str] = field(default_factory=dict)
    names: Mapping[str, str] | None = None


def _sides_read(op_spec: OpSpecVariant) -> tuple[_Side, ...]:
    """The sides `op_spec` reads. Its result takes its columns from one side, a `compare`'s
    `right_frame_ref` and any other's `frame_ref`, and matches the other side by the columns
    the op-spec pairs, or by none, as a share does with the one total it divides by. A side
    with no frame of its own is a second slice of `frame_ref`."""

    def other(paired: Mapping[str, str]) -> dict[str, str]:
        return {theirs: ours for ours, theirs in paired.items()}

    match op_spec:
        case CompareOpSpec() | SumOfOpSpec():
            right = "frame_ref" if op_spec.right_frame_ref is None else "right_frame_ref"
            names = other(op_spec.on)
            compares = isinstance(op_spec, CompareOpSpec)
            return (
                _Side(
                    slot="frame_ref",
                    entity=op_spec.left_entity,
                    names=names if compares else None,
                ),
                _Side(slot=right, entity=op_spec.right_entity, names=None if compares else names),
            )
        case ShareOfOpSpec() | QuotientOfOpSpec():
            return (
                _Side(slot="frame_ref", entity=op_spec.numerator_entity),
                _Side(
                    slot="frame_ref"
                    if op_spec.denominator_frame_ref is None
                    else "denominator_frame_ref",
                    entity=op_spec.denominator_entity,
                    names=other(op_spec.denominator_by),
                ),
            )
        case JoinOpSpec():
            keys = op_spec.right_keys or {column: column for column in op_spec.join_keys}
            return (_Side(slot="frame_ref"), _Side(slot="right_frame_ref", names=other(keys)))
        case _:
            return (_Side(slot="frame_ref"),)


def _kept_changes(
    below: Mapping[str, Mapping[_Place, Change]], op_spec: OpSpecVariant, call: VerbCall
) -> dict[_Place, Change]:
    """The changes `below` each input of `call`, the call of `op_spec`, each with the groups
    its result reads. The rows an `aggregate` added name the groups its result pools, and any
    other result names those it keeps. A change two sides read keeps the groups of either."""
    tables = [call.frame.table]
    if isinstance(call.result, AggregateResult) and call.result.reduced_rows is not None:
        tables.append(call.result.reduced_rows)
    kept: dict[_Place, Change] = {}
    for side in _sides_read(op_spec):
        for place, change in below.get(side.slot, {}).items():
            own = {column: column for column in change.columns}
            bound = pa.table({column: [value] for column, value in side.entity.items()})
            read = change.kept(bound, own)
            for table in tables:
                read = read.kept(table, own if side.names is None else side.names)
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
    assert result.reduced_rows is not None
    return (SummedRows(rows=result.reduced_rows, group_by=tuple(op_spec.group_by)), *below)
