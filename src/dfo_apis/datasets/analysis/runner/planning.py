from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from dfo_descriptions import MAX_STEPS_BYTES, StepsError, check_steps, steps_bytes
from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
)
from pydantic import TypeAdapter

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.run.anchor import Asked
from dfo_analysis_engine.run.call_steps import shed_coverage
from dfo_analysis_engine.run.calls import rolling_ref
from dfo_analysis_engine.run.evaluate import REPLAYED, Evaluation
from dfo_analysis_engine.spec.op_spec import (
    MAX_LEFT_OUT_VALUES,
    WINDOW_BOUNDS,
    Populations,
    RollingRef,
)
from dfo_analysis_engine.spec.recipe import derived_nodes, rolling_literals
from dfo_analysis_engine.spec.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
    anchor_populations,
    anchor_roots_of,
)
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, is_type_column, type_column
from dfo_apis.datasets.analysis.recipes.forms import (
    RENDERING_SHARED,
)
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot
from dfo_apis.datasets.analysis.runner.requests import (
    ANCHOR_ROOTS,
    PLACE_COLUMN,
    PLACE_ROLE_WORD,
    PRIMARY_SLOT,
    ROLLING,
    AnalysisTooLarge,
    DerivedRoot,
    LatestAsked,
    ResolvedRoot,
    RootRecipeMissing,
    RootSource,
    logger,
    recipe_roots,
)
from dfo_apis.datasets.models.recipe import (
    MAX_STEPS,
)
from dfo_apis.datasets.render.collapse import KEPT_AXIS_PREFIX
from dfo_apis.datasets.versions.manifests.description_facts import MAX_SUMMED_NAMED
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_text
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

__all__ = [
    "PlannedRoot",
    "column_for",
    "described_steps",
    "role_columns",
]


@dataclass(frozen=True, kw_only=True)
class PlannedRoot:
    """A root of the working tree. `recorded_stamps` has the enrichment stamp that each record of
    the recipe that reads it states, `None` for a record stating none."""

    root: DatasetRoot
    recorded_stamps: frozenset[str | None] = frozenset()


@dataclass(kw_only=True)
class Plan:
    """The roots of a recipe's working tree, each numbered by its first reach. Nodes are counted as
    the walk reaches them, so a tree past `max_nodes` refuses at the first node over it."""

    max_nodes: int
    nodes: int = 0
    indices: dict[str, int] = field(default_factory=dict)
    roots: list[PlannedRoot] = field(default_factory=list)
    # The dataset pair of each root the recipe marks `RENDERING_SHARED`, once each in the order
    # met: roots whose recorded options may be another request's.
    shared: dict[tuple[str, str], None] = field(default_factory=dict)

    def count(self) -> None:
        """Count one node.

        Raises:
            AnalysisTooLarge: The node is past `max_nodes`.
        """
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise AnalysisTooLarge(
                ceiling_kind="analysis_nodes", count=self.nodes, cap=self.max_nodes
            )

    def root(self, root: DatasetRoot, *, stamp: str | None) -> dict[str, Any]:
        """Count `root`, whose record states the enrichment `stamp`, and number it, once per
        distinct root."""
        self.count()
        index = self.indices.setdefault(root.model_dump_json(), len(self.roots))
        if index == len(self.roots):
            self.roots.append(PlannedRoot(root=root))
        held = self.roots[index]
        self.roots[index] = replace(held, recorded_stamps=held.recorded_stamps | {stamp})
        return {"root": index}


def leave_out_entries(arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The entries of an `aggregate`'s `leave_out` that are objects. The engine refuses any
    other."""
    entries = arguments.get("leave_out")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def plan_recipe(
    derived: DerivedRoot, *, source: RootSource, max_nodes: int, pinned: bool = False
) -> tuple[dict[str, Any], Plan]:
    """The stored recipe of `derived` as the runner's working tree, and the plan that walked it: a
    node as `{"op_spec", "inputs"}`, a root as `{"root": i}`. Any recipe whose roots the runner
    reads and none of whose roots states a scope is planned (`recipe_roots`), and with `pinned`, as
    archived replay reads it, each root is pinned to the file its record names.

    Raises:
        FrameUnavailable: The recipe is not stored, or reads a root in a rendering the runner does
            not reproduce.
        RecipeFrozen: As `recipe_roots` raises it.
        AnalysisTooLarge: The tree has more than `max_nodes` nodes.
    """
    stored = source.recipe(spec_id=derived.spec_id, content_version=derived.content_version)
    if stored is None:
        raise RootRecipeMissing(
            spec_id=derived.spec_id,
            content_version=derived.content_version,
            reason="no recipe is stored for it",
        )
    roots = recipe_roots(derived, stored, pinned=pinned)
    plan = Plan(max_nodes=max_nodes)
    # `recipe_roots` read every root record as naming a dataset pair.
    for record in stored["roots"]:
        if record.get(RENDERING_SHARED) is True:
            dataset = record["dataset"]
            plan.shared[(dataset["spec_id"], dataset["content_version"])] = None
    stamps = [record.get("enrichment_stamp") for record in stored["roots"]]
    return _expand(stored["tree"], list(zip(roots, stamps, strict=True)), plan), plan


def _expand(
    tree: Mapping[str, Any], roots: Sequence[tuple[DatasetRoot, str | None]], plan: Plan
) -> dict[str, Any]:
    """A stored recipe's `tree` as working nodes over `roots`, the dataset root each of its
    root records names (`recipe_roots`), with the enrichment stamp the record states. Filter values
    stay as stored, and are matched to the frames read once they are read (`Engine.matched`)."""
    if "root" in tree:
        root, stamp = roots[tree["root"]]
        return plan.root(root, stamp=stamp)
    plan.count()
    op_spec = tree["op_spec"]
    expanded: dict[str, Any] = {
        "op_spec": {
            "verb": op_spec["verb"],
            "parameters": copy.deepcopy(op_spec["parameters"]),
        },
        "inputs": {slot: _expand(child, roots, plan) for slot, child in tree["inputs"].items()},
    }
    if anchors := tree.get(ANCHOR_ROOTS):
        expanded[ANCHOR_ROOTS] = [_expand(root, roots, plan) for root in anchors]
    return expanded


def role_columns(frame: Frame) -> tuple[str, ...]:
    """The role columns of `frame`, between `stat_var` and `time_period`."""
    return frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]


def column_for(word: str, columns: Sequence[str], *, parameter: str) -> str:
    """The column of `columns` that `word` names: itself when a column is so named, else
    `stat_var_<word>` when a groupby kept the summable axis `word` as that column, else
    `observationAbout` for `place`, else the one column on the flow axis `origin` or
    `destination` names. The type column of any of these is that of the column it names
    (`destination_type`). Any other word passes through for the engine to judge.

    Raises:
        AnalysisRefused: `role_ambiguous`, when several columns sit on the axis.
    """
    if word in columns:
        return word
    if (kept := f"{STAT_VAR_PREFIX}{word}") in columns:
        return kept
    if word == PLACE_ROLE_WORD:
        return PLACE_COLUMN
    if is_type_column(word):
        role = column_for(word.removesuffix(type_column("")), columns, parameter=parameter)
        return type_column(role) if role in TYPED_ROLES else word
    on_axis = [column for column in columns if role_key_axis(column) == word]
    if len(on_axis) > 1:
        raise AnalysisRefused(
            EngineRefusal.role_ambiguous(
                parameter=parameter, columns=[word], available=list(columns)
            )
        )
    return on_axis[0] if on_axis else word


def _axis_of(word: object, codes: CodeIndex) -> str | None:
    """The code system the column word `word` names, as the axis or as its `stat_var_<axis>`
    column, else `None`."""
    if not isinstance(word, str):
        return None
    axis = word.removeprefix(STAT_VAR_PREFIX)
    return axis if axis in codes.declarations else None


def _codes_named(value: str, axis: str, codes: CodeIndex) -> tuple[CodeRow, ...]:
    """The codes of `axis` that `value` names: the code whose dcid it is, else the code whose
    publisher code it is, else the codes whose label it is under `fold_text`, else those
    whose synonym it is (`CodeIndex.codes_by_text`)."""
    if (row := codes.code_by_dcid(value)) is not None and row.code_system == axis:
        return (row,)
    if (row := codes.code_by_code(axis, value)) is not None:
        return (row,)
    hits = [row for row in codes.codes_by_text(value) if row.code_system == axis]
    folded = fold_text(value)
    return tuple([row for row in hits if fold_text(row.label) == folded] or hits)


def _label_names_one_code(row: CodeRow, codes: CodeIndex) -> bool:
    """Whether no other code of `row`'s axis has `row`'s label, so a frame with label cells used this label for `row` alone."""
    folded = fold_text(row.label)
    return [
        hit.dcid
        for hit in codes.codes_by_text(row.label)
        if hit.code_system == row.code_system and fold_text(hit.label) == folded
    ] == [row.dcid]


def _one_code_named(value: str, *, column: str, axis: str, codes: CodeIndex) -> CodeRow | None:
    """The one code of `axis` that `value` names, `None` when it names none.

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
    """
    named = _codes_named(value, axis, codes)
    if len(named) > 1:
        raise AnalysisRefused(
            EngineRefusal.breakdown_label_ambiguous(
                column=column,
                value=value,
                candidates=[{"dcid": row.dcid, "label": row.label} for row in named],
            )
        )
    return named[0] if named else None


def _engine_values(values: list[Any], *, column: str, axis: str, codes: CodeIndex) -> list[Any]:
    """`values` of a `category_match` on the breakdown column `column` as the engine matches
    them: a value naming one code of `axis` as the code's dcid, followed by its label when that
    label names no other code of the axis, and any other value as given.

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
    """
    sent: list[Any] = []
    for value in values:
        row = (
            _one_code_named(value, column=column, axis=axis, codes=codes)
            if isinstance(value, str)
            else None
        )
        if row is None:
            spelled = [value]
        elif _label_names_one_code(row, codes):
            spelled = [row.dcid, row.label]
        else:
            spelled = [row.dcid]
        sent.extend(one for one in spelled if one not in sent)
    return sent


def refuse_long_left_out(entries: Sequence[Mapping[str, Any]]) -> None:
    """Refuse `leave_out` `entries` naming more than `MAX_LEFT_OUT_VALUES` members of one column,
    over all the entries of it, which the op-spec holds as one. The planner checks it on the
    names as sent, so a list too long to run reads no root.

    Raises:
        AnalysisRefused: `op_spec_invalid`, naming the column and the limit.
    """
    counts: Counter[str] = Counter()
    for entry in entries:
        column, values = entry.get("column"), entry.get("values")
        if isinstance(column, str) and isinstance(values, list):
            counts[column.removeprefix(STAT_VAR_PREFIX)] += len(values)
    for column, count in counts.items():
        if count > MAX_LEFT_OUT_VALUES:
            raise AnalysisRefused(
                EngineRefusal.op_spec_invalid(
                    detail=f"leave_out: names {count} members of {column!r}, and a sum leaves "
                    f"out at most {MAX_LEFT_OUT_VALUES} of one column"
                )
            )


@dataclass(kw_only=True)
class Engine:
    """The working tree turned to the engine's tree over the read root frames. `codes` is the
    code index an op-spec's filter values resolve through (`matched`)."""

    frames: Sequence[Frame]
    codes: CodeIndex | None = None
    lifted: bool = False

    def matched(self, node: Mapping[str, Any]) -> Mapping[str, Any]:
        """The op-spec of the working node `node`, each `category_match` predicate on a
        breakdown column of `codes` resolved by `_engine_values` when a value
        it specifies is missing from the column in the root frames under `node` while a code it
        names is present there, as a stored label is against a frame whose cells have dcids. Any
        other predicate stays as stored, so a recipe whose values match its frames keeps its
        ids.

        Raises:
            AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
        """
        op_spec = node["op_spec"]
        predicates = op_spec["parameters"].get("predicates")
        codes = self.codes
        if codes is None or not isinstance(predicates, list):
            return op_spec
        resolved: list[Any] = []
        for predicate in predicates:
            if (
                isinstance(predicate, dict)
                and predicate.get("kind") == "category_match"
                and isinstance(values := predicate.get("values"), list)
                and (axis := _axis_of(column := predicate.get("column"), codes)) is not None
            ):
                assert isinstance(column, str)
                held = self.held(node, column)
                if any(
                    row.dcid in held
                    for value in values
                    if isinstance(value, str) and value not in held
                    for row in _codes_named(value, axis, codes)
                ):
                    predicate = {
                        **predicate,
                        "values": _engine_values(values, column=column, axis=axis, codes=codes),
                    }
            resolved.append(predicate)
        if resolved == predicates:
            return op_spec
        return {**op_spec, "parameters": {**op_spec["parameters"], "predicates": resolved}}

    def held(self, node: Mapping[str, Any], column: str) -> set[object]:
        """The values of `column` in the root frames under `node` that have it."""
        held: set[object] = set()
        for index in roots_under(node):
            frame = self.frames[index]
            if column in frame.columns:
                held.update(frame.table.column(column).unique().to_pylist())
        return held

    def tree(self, node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return {"root": node["root"]}
        # A null literal is a relative year `plan.bound` lifted, left for `fill_literals`.
        self.lifted |= any(
            literal is None for literal, _ in rolling_literals(node["op_spec"]["parameters"])
        )
        return {
            "op_spec": self.matched(node),
            "inputs": {slot: self.tree(child) for slot, child in node["inputs"].items()},
            **{key: node[key] for key in (REPLAYED, ANCHOR_ROOTS) if key in node},
        }


def roots_under(node: Mapping[str, Any]) -> Iterator[int]:
    """The root indices of the working tree `node`, its anchor roots included."""
    if "root" in node:
        yield node["root"]
        return
    for child in (*node["inputs"].values(), *node.get(ANCHOR_ROOTS, ())):
        yield from roots_under(child)


def renumbered(tree: dict[str, Any], count: int) -> tuple[dict[str, Any], list[int]]:
    """`tree` with its roots numbered in the order a depth-first walk first reaches them,
    slots in `recipe.input_slots` order and then a node's anchor roots, and the old index of
    each new one."""
    order: list[int] = []

    def walk(node: dict[str, Any]) -> dict[str, Any]:
        if "root" in node:
            if node["root"] not in order:
                order.append(node["root"])
            return {"root": order.index(node["root"])}
        inputs = node["inputs"]
        ordered = [PRIMARY_SLOT, *sorted(slot for slot in inputs if slot != PRIMARY_SLOT)]
        walked = {slot: walk(inputs[slot]) for slot in ordered if slot in inputs}
        renumbered = {"op_spec": node["op_spec"], "inputs": walked}
        if REPLAYED in node:
            renumbered[REPLAYED] = True
        if ANCHOR_ROOTS in node:
            renumbered[ANCHOR_ROOTS] = [walk(root) for root in node[ANCHOR_ROOTS]]
        return renumbered

    renumbered = walk(tree)
    assert len(order) <= count
    return renumbered, order


def uncounted_columns(
    tree: Mapping[str, Any], roots: Sequence[ResolvedRoot], frames: Sequence[Frame]
) -> list[frozenset[str]]:
    """The code columns (`stat_var_<axis>`) of each of `roots` that no anchor root of its dataset
    has: a breakdown of the rows the latest period of `tree` is taken over, whose lines do not
    decide it. None for a root that does not ask for it (`ResolvedRoot.counted_without_codes`)."""
    counted: dict[str, set[str]] = {}
    for node in anchor_roots_of(tree):
        dataset = roots[node["root"]].dataset.spec_id
        counted.setdefault(dataset, set()).update(frames[node["root"]].columns)
    return [
        frozenset(
            column
            for column in frame.columns
            if column.startswith(KEPT_AXIS_PREFIX) and column not in counted[root.dataset.spec_id]
        )
        if root.counted_without_codes and root.dataset.spec_id in counted
        else frozenset()
        for root, frame in zip(roots, frames, strict=True)
    ]


def fill_populations(
    tree: dict[str, Any], roots: Sequence[ResolvedRoot], frames: Sequence[Frame]
) -> None:
    """Set the populations of every rolling overlay that states none, from the tree. Its latest
    period is counted without the columns of `uncounted_columns`."""
    missing = [
        node["op_spec"]["parameters"][ROLLING]
        for node in derived_nodes(tree)
        if isinstance(node["op_spec"]["parameters"].get(ROLLING), dict)
        and "population" not in node["op_spec"]["parameters"][ROLLING]
    ]
    if not missing:
        return
    populations = _populations(tree, roots, frames)
    for overlay in missing:
        overlay["population"] = populations


def asked_populations(
    tree: Mapping[str, Any],
    roots: Sequence[ResolvedRoot],
    frames: Sequence[Frame],
    latest: LatestAsked,
) -> Asked:
    """What `latest` asks of the latest period of `tree`: the populations of its pairs too, where a
    step matches a dataset that states no relative period with one that does and the anchor roots
    of `tree` have both."""
    anchored = {roots[node["root"]].dataset.spec_id for node in anchor_roots_of(tree)}
    partners = [
        index
        for index, root in enumerate(roots)
        if root.dataset.spec_id in latest.partners & anchored
    ]
    pairs = _populations(tree, roots, frames, partners=partners) if partners else None
    return Asked(
        named=latest.named, pairs=None if pairs is None else POPULATIONS.validate_python(pairs)
    )


def _populations(
    tree: Mapping[str, Any],
    roots: Sequence[ResolvedRoot],
    frames: Sequence[Frame],
    *,
    partners: Collection[int] = (),
) -> list[dict[str, Any]]:
    try:
        return anchor_populations(
            tree,
            [root.record for root in roots],
            root_columns=[frame.columns for frame in frames],
            uncounted=uncounted_columns(tree, roots, frames),
            partners=partners,
        )
    except (
        PopulationEmptyError,
        PopulationLevelColumnMissingError,
        PairingKeysUnstatedError,
    ) as exc:
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(detail=f"rolling.population: {exc}")
        ) from exc


POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


def fill_literals(tree: Mapping[str, Any], period: str) -> None:
    """Set each period left to fill to the latest `period` at its rolling reference's offset
    (`dfo_analysis_engine.run.calls.rolling_ref`). A null period no rolling reference states is
    left for the engine to refuse.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for an overlay entry that is no rolling reference
            and for an offset that moves `period` off the calendar.
    """

    def shifted(reference: RollingRef) -> str:
        offset = reference.offset
        try:
            return shift_period(period, offset)
        except (RollingError, FrameError) as exc:
            raise AnalysisRefused(
                EngineRefusal.op_spec_invalid(
                    detail=f"offset {offset} from {period} leaves the calendar"
                )
            ) from exc

    for node in derived_nodes(tree):
        parameters = node["op_spec"]["parameters"]
        overlay = parameters.get(ROLLING)
        for bound in WINDOW_BOUNDS:
            if (
                parameters.get(bound, "") is None
                and isinstance(overlay, Mapping)
                and (reference := rolling_ref(overlay.get(bound), at=f"rolling.{bound}"))
                is not None
            ):
                parameters[bound] = shifted(reference)
        for index, predicate in enumerate(parameters.get("predicates") or ()):
            at = f"predicates.{index}.rolling"
            if (
                isinstance(predicate, Mapping)
                and predicate.get("value", "") is None
                and (reference := rolling_ref(predicate.get(ROLLING), at=at)) is not None
            ):
                predicate["value"] = shifted(reference)


_STEPS: TypeAdapter[list[Step]] = TypeAdapter(list[Step])


def described_steps(evaluation: Evaluation, roots: Sequence[ResolvedRoot]) -> list[Step] | None:
    """The step list of `evaluation`'s frame: each root as a `retrieve` step whose input is its
    dataset pair and whose `options` are its mint options, and each derived node as its call's
    step (`EvaluatedStep.step`), each once, after the steps of the frames it reads, in the
    order a depth-first walk of the inputs first finishes them. Steps are numbered `s1`,
    `s2`, ..., and each input names the step of the frame in that role. A list over the kit's
    byte bound (`MAX_STEPS_BYTES`) sheds coverage members until it fits
    (`dfo_analysis_engine.run.call_steps.shed_coverage`). A step states `reporters_summed` where a
    value of it adds the rows of two or more reporting organisations of an overlapping-accounts
    dataset: a call's step whose `EvaluatedStep.reporters_summed` is 2 or more, and a root's
    `retrieve` step whose version's sum warns so (`ResolvedRoot.reporters_summed`). No step states `reporters_combined`: a read states it on
    the top step from the frame's serving run row (`description_record.served_record`). A
    list over `MAX_STEPS`, or still over
    the kit's bounds with no coverage left, or with a step the engine could not build
    (`EvaluatedStep.step` `None`), is logged and gives `None`."""
    ref = evaluation.ref
    if any(call.step is None for call in evaluation.steps):
        logger.warning(
            "A step of %s %s could not be built, so its frame has no step list",
            ref.spec_id,
            ref.content_version,
        )
        return None
    calls = iter(evaluation.steps)
    ids: dict[tuple[str, str], str] = {}
    steps: list[dict[str, Any]] = []

    def emit(pair: Mapping[str, str], step: dict[str, Any]) -> str:
        key = (pair["spec_id"], pair["content_version"])
        if key not in ids:
            ids[key] = step["id"] = f"s{len(steps) + 1}"
            steps.append(step)
        return ids[key]

    def walk(node: Mapping[str, Any]) -> str:
        if "root" in node:
            root = roots[node["root"]]
            retrieve: dict[str, Any] = {
                "op": "retrieve",
                "input": {
                    "id": root.dataset.spec_id,
                    "content_version": root.dataset.content_version,
                },
                "options": dict(root.record.get("options") or {}),
            }
            if root.summed_count:
                retrieve["summed"] = {
                    "count": root.summed_count,
                    "variables": [{"ref": ref} for ref in root.stat_vars_summed[:MAX_SUMMED_NAMED]],
                }
            if root.reporters_summed:
                retrieve["reporters_summed"] = True
            return emit(node["frame"], retrieve)
        call = next(calls)
        # Every step was built: a `None` step returned above.
        assert call.step is not None
        step = call.step.model_dump(mode="json")
        if call.reporters_summed >= 2:
            step["reporters_summed"] = True
        read = {slot: walk(child) for slot, child in node["inputs"].items()}
        by_pair = {
            (child["frame"]["spec_id"], child["frame"]["content_version"]): read[slot]
            for slot, child in node["inputs"].items()
        }

        def named(ref: Mapping[str, str]) -> str:
            return by_pair[ref["id"], ref["content_version"]]

        if "input" in step:
            step["input"] = named(step["input"])
        else:
            step["inputs"] = {role: named(ref) for role, ref in step["inputs"].items()}
        return emit(node["frame"], step)

    walk(evaluation.tree)
    try:
        if len(steps) > MAX_STEPS:
            raise ValueError(f"{len(steps)} steps, over MAX_STEPS={MAX_STEPS}")
        size = steps_bytes(steps)
        if size > MAX_STEPS_BYTES:
            steps, shed = shed_coverage(steps, size=size, max_bytes=MAX_STEPS_BYTES)
            logger.info(
                "The steps of %s %s over the %d-byte bound shed %d coverage member(s)",
                ref.spec_id,
                ref.content_version,
                MAX_STEPS_BYTES,
                shed,
            )
        check_steps(steps)
    except (StepsError, ValueError):
        logger.warning(
            "The steps of %s %s pass the kit's bounds, so its frame has no step list",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )
        return None
    return _STEPS.validate_python(steps)
