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

A tree whose op-specs hold a rolling overlay has its latest period found once,
before any verb runs (`anchor.latest_period`), over the root frames a path
through a rolling op-spec reaches (`rolling.rolling_roots`) and the one
population list every rolling op-spec carries. A derived node may name the
roots the period is taken over instead, in `anchor_roots`, a list of root nodes
no slot reads: the roots a caller found the period over beside this tree, such
as both sides of a pairing whose one side the tree grows. The period is then
taken over the anchor roots of every node, and over no other root. Rolling op-specs that carry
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
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from pydantic import TypeAdapter, ValidationError

from dfo_analysis_engine.anchor import ResolvedPeriods, latest_period
from dfo_analysis_engine.artifact import Exclusion
from dfo_analysis_engine.calls import (
    DEFAULT_COVERAGE_FLOOR,
    DEFAULT_MAX_FRAME_ROWS,
    DroppedSeries,
    Input,
    VerbCall,
    admit,
    build_op_spec,
    call_verb,
    refused_parameter,
)
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.op_spec import ParameterInvalid, Populations, RollingRef
from dfo_analysis_engine.recipe import derived_nodes, pair, rolling_places
from dfo_analysis_engine.refusal import AnalysisRefused, CompositeComponent, Refusal
from dfo_analysis_engine.rolling import canonical_populations, rolling_roots
from dfo_analysis_engine.steps import Step

__all__ = ["EvaluatedStep", "Evaluation", "Policy", "RootFrame", "evaluate", "latest_period_of"]

_ROLLING = "rolling"
_ANCHOR_ROOTS = "anchor_roots"

_POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


@dataclass(frozen=True, kw_only=True)
class RootFrame:
    """A root frame: the `{spec_id, content_version}` pair a tree's op-specs
    name it by, its rows, and, for a composite frame, its components as its
    manifest lists them. The pair's `content_version` is the `cv_` a verb
    reading the frame mints over."""

    ref: FrameRef
    frame: Frame
    components: tuple[CompositeComponent, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Policy:
    """How a tree is evaluated.

    `latest` rewrites each rolling literal to the latest period of the roots,
    where `False` requires it to be that period already. `coverage_floor` is the
    least share of the expected grid an `aggregate` or `rank` result covers, and
    `max_frame_rows` the most rows a `join` writes."""

    latest: bool = False
    coverage_floor: float = DEFAULT_COVERAGE_FLOOR
    max_frame_rows: int = DEFAULT_MAX_FRAME_ROWS


_EXACT = Policy()


@dataclass(frozen=True, kw_only=True)
class EvaluatedStep:
    """One derived node's call: `node`, its index in `recipe.derived_nodes`
    order over the tree, its `verb`, the engine side each of its call's `data`
    and `other` fills where the call names them (`calls.VerbCall.summary`'s
    `sides`, `None` otherwise), the series it dropped for a data gap
    (`calls.VerbCall.dropped`), and its step record (`calls.VerbCall.step`), whose inputs
    name the pairs of the frames it read, `None` when it could not be built."""

    node: int
    verb: str
    sides: Mapping[str, str] | None
    dropped: tuple[DroppedSeries, ...]
    step: Step | None


@dataclass(frozen=True, kw_only=True)
class Evaluation:
    """A tree's result.

    `ref` and `frame` are the top node's `{ops_, ocv_}` pair and frame, and
    `exclusions`, `execution_identity` and `summary` (`calls.VerbCall.summary`)
    its call's. `resolved_periods` is the latest period the rolling op-specs
    count from, `None` for a tree of fixed periods. `tree` is the tree as
    computed: each derived node with its `frame` pair and its canonical op-spec
    over its inputs' pairs, and each root node with its root frame's pair.
    `steps` holds every derived node's call, in `recipe.derived_nodes` order,
    so a reader sees what each step of the tree dropped, not the top's alone."""

    ref: FrameRef
    frame: Frame
    resolved_periods: ResolvedPeriods | None
    exclusions: tuple[Exclusion, ...]
    execution_identity: ExecutionIdentity
    summary: dict[str, Any] = field(repr=False)
    tree: dict[str, Any] = field(repr=False)
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)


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
    call, tree = walk.derived(recipe)
    return Evaluation(
        ref=call.ref,
        frame=call.frame,
        resolved_periods=periods,
        exclusions=call.exclusions,
        execution_identity=call.execution_identity,
        summary=call.summary,
        tree=tree,
        steps=tuple(sorted(walk.steps, key=lambda step: step.node)),
    )


@dataclass(frozen=True, kw_only=True)
class _Root:
    ref: FrameRef
    input: Input


def _root_indices(tree: Mapping[str, Any]) -> Iterator[int]:
    if "root" in tree:
        yield tree["root"]
        return
    for node in (*tree["inputs"].values(), *tree.get(_ANCHOR_ROOTS, ())):
        yield from _root_indices(node)


def _anchor_roots(tree: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The anchor root nodes every derived node of `tree` names, in walk order."""
    return [root for node in derived_nodes(tree) for root in node.get(_ANCHOR_ROOTS, ())]


def latest_period_of(
    tree: Mapping[str, Any], input_frames: Mapping[int, RootFrame]
) -> ResolvedPeriods | None:
    """The latest period `evaluate` counts the rolling op-specs of `tree` from, `None` for a
    tree of fixed periods. Only the roots the period is taken over are admitted.

    Raises:
        AnalysisRefused: `rolling_populations_differ`, `op_spec_invalid` for populations that
            do not parse, or the anchor's own refusals.
        ValueError: A root the period is taken over has no frame.
    """
    reached = (node["root"] for node in _anchor_roots(tree) or rolling_roots(tree))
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
            input=admit(
                root.frame, content_version=root.ref.content_version, components=root.components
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
    for node in _anchor_roots(tree) or rolling_roots(tree):
        root = roots[node["root"]]
        reached.setdefault(
            (root.ref.spec_id, root.ref.content_version), (root.ref.spec_id, root.input)
        )
    return latest_period(populations, list(reached.values()))


def _anchored(parameters: Mapping[str, Any], *, period: str, latest: bool) -> dict[str, Any]:
    """`parameters` of a rolling op-spec on the latest `period`: each literal a
    rolling reference governs (`recipe.rolling_places`) rewritten to `period` at
    its offset under `latest`, else checked to be it. Under `latest` a literal the
    op-spec leaves out is one to fill, as a `rank` window bound can be.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, with detail `literal_differs`
            for a literal that is not the period at its offset, or
            `literal_unshiftable` for an offset that moves the period off the calendar;
            `op_spec_invalid` for a rolling entry or predicate list that does not parse,
            a rolling threshold without its `op` or `column`, or, unless `latest`, a
            literal the op-spec leaves out.
    """
    anchored = copy.deepcopy(dict(parameters))
    try:
        places = [
            (holder, key, reference, _place(anchored, holder, key, latest=latest))
            for holder, key, reference in rolling_places(anchored)
        ]
    except ParameterInvalid as exc:
        raise refused_parameter(exc) from exc
    for holder, key, reference, place in places:
        _anchor(holder, key, reference, place=place, period=period, latest=latest)
    return anchored


def _place(
    parameters: Mapping[str, Any], holder: Mapping[str, Any], key: str, *, latest: bool
) -> str:
    """How a refusal names the literal at `holder[key]`: the parameter's name, or the
    threshold holding it.

    Raises:
        ParameterInvalid: a threshold lacks `op` or `column`, or, unless `latest`
            fills it, `holder` holds no `key`.
    """
    if holder is parameters:
        if key not in holder and not latest:
            raise ParameterInvalid(
                f"rolling.{key}", ValueError("must name a parameter the op-spec states")
            )
        return key
    index = next(at for at, predicate in enumerate(parameters["predicates"]) if predicate is holder)
    wanted = ("op", "column") if latest else ("op", "column", key)
    missing = [name for name in wanted if name not in holder]
    if missing:
        raise ParameterInvalid(
            f"predicates.{index}",
            ValueError(f"a rolling threshold must state {', '.join(missing)}"),
        )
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
    if latest and expected is not None:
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


@dataclass(kw_only=True)
class _Walk:
    roots: Mapping[int, _Root]
    periods: ResolvedPeriods | None
    policy: Policy
    steps: list[EvaluatedStep] = field(default_factory=list)
    reached: int = 0

    def derived(self, node: Mapping[str, Any]) -> tuple[VerbCall, dict[str, Any]]:
        """`node` computed, and its computed tree. Nodes are numbered as they are reached,
        before their inputs, which is `recipe.derived_nodes` order."""
        index = self.reached
        self.reached += 1
        inputs: dict[str, Input] = {}
        pairs: dict[str, dict[str, str]] = {}
        trees: dict[str, dict[str, Any]] = {}
        for slot, child in node["inputs"].items():
            if "root" in child:
                root = self.roots[child["root"]]
                inputs[slot] = root.input
                pairs[slot] = pair(root.ref)
                trees[slot] = {"frame": pair(root.ref), "root": child["root"]}
            else:
                call, trees[slot] = self.derived(child)
                inputs[slot] = call.as_input()
                pairs[slot] = pair(call.ref)
        op_spec = node["op_spec"]
        parameters: Mapping[str, Any] = op_spec["parameters"]
        if self.periods is not None and isinstance(parameters.get(_ROLLING), Mapping):
            parameters = _anchored(
                parameters, period=self.periods.period, latest=self.policy.latest
            )
        try:
            built = build_op_spec({**parameters, **pairs, "verb": op_spec["verb"]})
            call = call_verb(
                built,
                inputs,
                coverage_floor=self.policy.coverage_floor,
                max_frame_rows=self.policy.max_frame_rows,
            )
        except AnalysisRefused as refused:
            if refused.roots is None:
                refused.roots = tuple(sorted(set(_root_indices(node))))
            raise
        tree = {"frame": pair(call.ref), "op_spec": call.canonical_op_spec, "inputs": trees}
        if anchors := node.get(_ANCHOR_ROOTS):
            tree[_ANCHOR_ROOTS] = [
                {"frame": pair(self.roots[anchor["root"]].ref), "root": anchor["root"]}
                for anchor in anchors
            ]
        self.steps.append(
            EvaluatedStep(
                node=index,
                verb=str(op_spec["verb"]),
                sides=call.summary.get("sides"),
                dropped=call.dropped,
                step=call.step,
            )
        )
        return call, tree
