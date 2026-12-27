from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from dfo_descriptions import MAX_STEPS_BYTES, StepsError, check_steps, steps_bytes
from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
)
from pydantic import JsonValue, TypeAdapter

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.run.anchor import Asked
from dfo_analysis_engine.run.call_steps import shed_coverage
from dfo_analysis_engine.run.calls import lift_relative_years, rolling_ref, states_relative_year
from dfo_analysis_engine.run.evaluate import REPLAYED, Evaluation
from dfo_analysis_engine.spec.op_spec import (
    MAX_LEFT_OUT_VALUES,
    WINDOW_BOUNDS,
    Populations,
    RollingRef,
    Verb,
)
from dfo_analysis_engine.spec.recipe import derived_nodes, rolling_literals, rolling_places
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
    canonical_recipe,
    recipe_hashes,
)
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot, RootRendering
from dfo_apis.datasets.analysis.runner.requests import (
    ANCHOR_ROOTS,
    PLACE_COLUMN,
    PLACE_ROLE_WORD,
    PRIMARY_SLOT,
    ROLLING,
    SLOTS,
    AnalysisTooLarge,
    DerivedRoot,
    EvaluationFacts,
    LatestAsked,
    Node,
    RefRoot,
    ResolvedRoot,
    RootRecipeMissing,
    RootSource,
    SeveralMembers,
    SpecRoot,
    StepNode,
    _RefMember,
    _RefRendering,
    logger,
    recipe_roots,
)
from dfo_apis.datasets.models.recipe import (
    MAX_RECIPE_LEFT_OUT_SERIES,
    MAX_STEPS,
    RecipeDroppedSeries,
    RecipeLeftOut,
    RecipeStepRef,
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
    "left_out_of",
    "role_columns",
]


@dataclass(frozen=True, kw_only=True)
class PlannedRoot:
    """A root of the working tree. `path_words` are the column words the steps over it name on
    its side, set only on a root the request states with no `groupby` under a step other than
    `filter` (`_path_words`, `plan_node`), so a stored recipe's roots, a stated groupby and a
    root under filters alone are read as stated. `codes`, set only beside `path_words`, maps a
    code system to the code dcids the `filter` steps between the root and the nearest step
    above it that is no `filter` keep on its `stat_var_<axis>` column (`Plan.planned`), the
    `groupby.codes` selection an implied sum keeping that axis reads with
    (`analysis_roots.implied_groupby`). `recorded_stamps` has the enrichment stamp the record of
    each stored recipe that reads it states, `None` for a record stating none."""

    root: SpecRoot | DatasetRoot
    path_words: frozenset[str] | None = None
    codes: Mapping[str, tuple[str, ...]] | None = None
    recorded_stamps: frozenset[str | None] = frozenset()


# The code dcids the `filter` steps over a root keep on each code system's `stat_var_<axis>`
# column (`_kept_codes`), or `None` where a value names no code of its axis or two filters on
# one axis do not keep any code in common, so the root is read with no selection.
type _Selection = Mapping[str, frozenset[str]] | None


@dataclass(kw_only=True)
class Plan:
    """The tree with every root numbered by its first reach, derived roots expanded. Nodes are
    counted as the walk reaches them, so a tree past `max_nodes` refuses at the first node over
    it, before the rest is expanded or any further recipe is read. A root reached under two
    sets of path words is two roots until they resolve alike (`merged_roots`)."""

    max_nodes: int
    rolling_tree: bool = False
    # Whether the run stores its answer, so it expands `Replayable` recipes, and `Settleable`
    # ones only with `refuse_unmigrated_recipes` off (`recipe_roots`).
    stores_answer: bool = False
    # Whether such a run refuses a `Settleable` recipe (`AnalysisBounds`).
    refuse_unmigrated_recipes: bool = False
    # Whether a run storing nothing pins each expanded root to the file its record names, as
    # archived replay reads a recipe (`recipe_roots`).
    pinned_records: bool = False
    # Whether a sum the planner infers reads a selection at all (`AnalysisBounds`).
    sum_selected_codes: bool = False
    nodes: int = 0
    indices: dict[str, int] = field(default_factory=dict)
    roots: list[PlannedRoot] = field(default_factory=list)
    # The selection each reach of a request root read with path words includes, by `_root_key`,
    # with whether a rolling step is above it (`_is_rolling_step`).
    selections: dict[str, list[tuple[_Selection, bool]]] = field(default_factory=dict)
    # Whether a rolling overlay of the tree states its population rather than taking it from
    # the tree (`_states_population`).
    stated_population: bool = False
    # The dataset pair of each root an expanded recipe marks `RENDERING_SHARED`, once each in
    # the order met: roots whose recorded options may be another request's, which only a run
    # storing nothing reads (`recipe_roots`).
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

    def root(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        path_words: frozenset[str] | None = None,
        selection: _Selection = None,
        rolled: bool = False,
    ) -> dict[str, Any]:
        """Count `root` and number it, once per distinct root and path words, and keep the
        `selection` of a reach with path words, and whether a rolling step is above it
        (`rolled`). A root that states a `groupby` does not keep any path words."""
        self.count()
        if root.rendering.groupby is not None:
            path_words = None
        key = _root_key(root)
        if path_words is not None:
            self.selections.setdefault(key, []).append((selection, rolled))
            key += f":{sorted(path_words)}"
        if key not in self.indices:
            self.indices[key] = len(self.roots)
            self.roots.append(PlannedRoot(root=root, path_words=path_words))
        return {"root": self.indices[key]}

    def recorded(self, root: DatasetRoot, *, stamp: str | None) -> dict[str, Any]:
        """`root` counted and numbered as a stored recipe names it, whose record states the
        enrichment `stamp`."""
        node = self.root(root)
        held = self.roots[node["root"]]
        self.roots[node["root"]] = replace(held, recorded_stamps=held.recorded_stamps | {stamp})
        return node

    def planned(self) -> list[PlannedRoot]:
        """The roots, each with path words given the codes its reaches select when every reach
        of its request root with path words selects the same codes. A request root read by two
        branches that keep different codes, or by one that keeps none, is read with no
        selection, so its reaches resolve as they would with none and still merge into one
        root (`merged_roots`). Where a rolling overlay states its population, the latest
        period is counted over every row of each root a rolling step reads, whatever the
        filters keep, so such a reach selects none; a population taken from the tree binds the
        filters' values, so it counts the rows a selection keeps. With
        `sum_selected_codes` off no root selects."""
        if not self.sum_selected_codes:
            return list(self.roots)
        planned: list[PlannedRoot] = []
        for held in self.roots:
            reaches = [
                None if rolled and self.stated_population else selection
                for selection, rolled in self.selections.get(_root_key(held.root), [])
            ]
            first = reaches[0] if reaches and held.path_words is not None else None
            if first and all(reach == first for reach in reaches):
                held = replace(
                    held, codes={axis: tuple(sorted(codes)) for axis, codes in first.items()}
                )
            planned.append(held)
        return planned


def _root_key(root: SpecRoot | DatasetRoot) -> str:
    """The key that tells request roots apart: their kind and JSON form."""
    return f"{type(root).__name__}:{root.model_dump_json()}"


def _member_root(member: _RefMember) -> DerivedRoot | DatasetRoot:
    if member.spec.spec_id.startswith("ops_"):
        return DerivedRoot(spec_id=member.spec.spec_id, content_version=member.content_version)
    rendering = member.artifact.rendering if member.artifact is not None else _RefRendering()
    return DatasetRoot(
        spec_id=member.spec.spec_id,
        content_version=member.content_version,
        rendering=RootRendering(
            without_party_totals=rendering.without_party_totals, groupby=rendering.groupby
        ),
    )


# The arguments that list columns of a verb's primary slot.
_COLUMN_LISTS = ("group_by", "entity_by", "rank_by", "partition_by", "numerator_by", "join_keys")


def _words(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {word for word in value if isinstance(word, str)}
    return set()


def leave_out_entries(arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The entries of an `aggregate`'s `leave_out` that are objects. The engine refuses any
    other."""
    entries = arguments.get("leave_out")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def _path_words(step: StepNode) -> dict[str, set[str]]:
    """The column words `step` names on each input, `data` and `other`, slot by slot as
    `_translated` names its columns: each of `_COLUMN_LISTS`, each predicate's column and each
    `leave_out` entry's on the verb's primary slot, an entity binding's keys on its slot, a pairing's keys on one side
    and its values on the other, and a join's `join_keys` on its other side too when it states
    no `right_keys`."""
    data_slot, other_slot = SLOTS[step.verb]
    paired = step.inputs.other is not None
    side_of = {data_slot: "data", other_slot: "other"} if paired else {}

    def side(slot: str | None) -> str:
        return side_of.get(slot or data_slot, "data")

    words: dict[str, set[str]] = {"data": set(), "other": set()}
    arguments = step.arguments
    for name in _COLUMN_LISTS:
        words[side(PRIMARY_SLOT)] |= _words(arguments.get(name))
    for name, slot in (
        ("left_entity", PRIMARY_SLOT),
        ("right_entity", "right_frame_ref"),
        ("numerator_entity", PRIMARY_SLOT),
        ("denominator_entity", "denominator_frame_ref"),
    ):
        if isinstance(binding := arguments.get(name), dict):
            words[side(slot)] |= set(binding)
    for name, left in (
        ("on", data_slot),
        ("denominator_by", PRIMARY_SLOT),
        ("right_keys", PRIMARY_SLOT),
    ):
        pairs = arguments.get(name)
        if isinstance(pairs, list):
            words[side(left)] |= _words(pairs)
            words[side(other_slot)] |= _words(pairs)
        elif isinstance(pairs, dict):
            words[side(left)] |= set(pairs)
            words[side(other_slot)] |= _words(list(pairs.values()))
    predicates = arguments.get("predicates")
    for predicate in predicates if isinstance(predicates, list) else ():
        if isinstance(predicate, dict):
            words[side(PRIMARY_SLOT)] |= _words(predicate.get("column"))
    for entry in leave_out_entries(arguments):
        words[side(PRIMARY_SLOT)] |= _words(entry.get("column"))
    if step.verb is Verb.JOIN and not arguments.get("right_keys"):
        # With no `right_keys`, each `join_keys` column keys both sides under its name.
        words[side(other_slot)] |= _words(arguments.get("join_keys"))
    return words


# The columns a filter predicate on which keeps other rows of a frame's statistical variables than of their
# sum: the value, its status, its reporting organisation, and the facets a sum across statistical variables
# does not keep row by row.
_OBSERVATION_COLUMNS = frozenset(
    {VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN, *FACET_IDENTITY_COLUMNS}
)


def _reads_observations(step: StepNode) -> bool:
    """Whether `step`, a `filter`, has a predicate on one of `_OBSERVATION_COLUMNS`. A
    predicate on a role, a kept `stat_var_<axis>` column, `time_period` or `unit` keeps the
    same rows before a sum as after it."""
    predicates = step.arguments.get("predicates")
    return any(
        isinstance(predicate, dict) and predicate.get("column") in _OBSERVATION_COLUMNS
        for predicate in (predicates if isinstance(predicates, list) else ())
    )


# The verbs whose two sides have one grain, so the words of the steps over them name both.
_SYMMETRIC = frozenset({Verb.COMPARE, Verb.SUM_OF})


def _is_rolling_step(arguments: Mapping[str, Any], *, verb: Verb) -> bool:
    """Whether a `verb` step with `arguments`, as the caller sent them, states a period
    relative to the latest one: a window bound or predicate value that is a relative year
    (`_lift_rolling`), a `rolling` overlay, or a rolling predicate.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for an object in place of a period that is no
            relative year, and for a relative year where `verb` declares no period
            (`dfo_analysis_engine.run.calls.states_relative_year`).
    """
    if states_relative_year(arguments, verb=verb):
        return True
    if isinstance(arguments.get(ROLLING), Mapping):
        return True
    predicates = arguments.get("predicates")
    return isinstance(predicates, list) and any(
        isinstance(predicate, Mapping)
        and rolling_ref(predicate.get(ROLLING), at=f"predicates.{index}.rolling") is not None
        for index, predicate in enumerate(predicates)
    )


def _working_rolling(node: Mapping[str, Any]) -> bool:
    """Whether the derived working node `node`, an expanded op-spec or a request step, has a
    rolling period."""
    if "op_spec" in node:
        return isinstance(node["op_spec"]["parameters"].get(ROLLING), Mapping)
    step: StepNode = node["step"]
    return _is_rolling_step(step.arguments, verb=step.verb)


def _holds_working_rolling(node: Mapping[str, Any]) -> bool:
    if "root" in node:
        return False
    return _working_rolling(node) or any(
        _holds_working_rolling(child) for child in node["inputs"].values()
    )


def _unanchored_working(node: Mapping[str, Any]) -> Mapping[str, Any]:
    """The working node `node` with no `anchor_roots` on it or below it."""
    if "root" in node:
        return node
    out = {key: value for key, value in node.items() if key != ANCHOR_ROOTS}
    out["inputs"] = {slot: _unanchored_working(child) for slot, child in node["inputs"].items()}
    return out


def _anchors_read(node: Mapping[str, Any], *, top: bool, rolled: bool) -> Mapping[str, Any]:
    """The working tree `node` keeping the `anchor_roots` the anchor rule reads
    (`dfo_analysis_engine.spec.rolling.anchor_roots_of`): a top node's roots, else along each
    rolling path the nearest node's below the top. Every other `anchor_roots` is removed."""
    if "root" in node:
        return node
    stated = node.get(ANCHOR_ROOTS)
    if stated and (top or rolled or _holds_working_rolling(node)):
        return {
            **node,
            "inputs": {slot: _unanchored_working(child) for slot, child in node["inputs"].items()},
        }
    rolled = rolled or _working_rolling(node)
    out = {key: value for key, value in node.items() if key != ANCHOR_ROOTS}
    out["inputs"] = {
        slot: _anchors_read(child, top=False, rolled=rolled)
        for slot, child in node["inputs"].items()
    }
    return out


def read_anchors_only(
    working: dict[str, Any], roots: Sequence[PlannedRoot]
) -> tuple[dict[str, Any], list[PlannedRoot]]:
    """`working` keeping only the `anchor_roots` the anchor rule reads (`_anchors_read`), and
    the planned roots it still reaches, renumbered in their planned order, so a root only a
    dropped anchor named is never resolved and no run waits on its build."""
    kept = dict(_anchors_read(working, top=True, rolled=False))
    reached = sorted(set(roots_under(kept)))
    if len(reached) == len(roots):
        return kept, list(roots)
    renumbered = {old: new for new, old in enumerate(reached)}

    def renumber(node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return {**node, "root": renumbered[node["root"]]}
        out = {**node, "inputs": {slot: renumber(child) for slot, child in node["inputs"].items()}}
        if ANCHOR_ROOTS in node:
            out[ANCHOR_ROOTS] = [renumber(anchor) for anchor in node[ANCHOR_ROOTS]]
        return out

    return renumber(kept), [roots[index] for index in reached]


def _states_population(parameters: Mapping[str, Any]) -> bool:
    """Whether `parameters`' rolling overlay states the `population` its latest period is
    counted over, which the runner otherwise fills from the tree (`fill_populations`)."""
    overlay = parameters.get(ROLLING)
    return isinstance(overlay, Mapping) and "population" in overlay


def _kept_codes(step: StepNode, codes: CodeIndex | None, held: _Selection) -> _Selection:
    """`held`, the codes the filters above `step` keep, narrowed by `step`, a `filter` as the
    caller sent it: each `category_match` on a code system's column, `<axis>` or
    `stat_var_<axis>`, keeps the codes its values name (`_codes_named`), and the codes two
    predicates or filters keep on one axis intersect. `None` when `held` is, when a value
    names no code of its axis, so the filter still lists every value the column has
    (`unmatched_breakdown_values`), or when an axis does not keep any code."""
    predicates = step.arguments.get("predicates")
    if held is None or codes is None or not isinstance(predicates, list):
        return held
    kept = dict(held)
    for predicate in predicates:
        if not (
            isinstance(predicate, dict)
            and predicate.get("kind") == "category_match"
            and isinstance(values := predicate.get("values"), list)
            and (axis := _axis_of(predicate.get("column"), codes)) is not None
        ):
            continue
        named: set[str] = set()
        for value in values:
            rows = _codes_named(value, axis, codes) if isinstance(value, str) else ()
            if len(rows) != 1:
                return None
            named.add(rows[0].dcid)
        kept[axis] = kept[axis] & named if axis in kept else frozenset(named)
        if not kept[axis]:
            return None
    return kept


def plan_node(
    node: Node,
    plan: Plan,
    *,
    source: RootSource,
    verb: str,
    side: str,
    path_words: frozenset[str] = frozenset(),
    reduced: bool = False,
    value_filtered: bool = False,
    selection: _Selection = None,
    rolled: bool = False,
) -> Any:
    """`node` as the runner's working tree: a step as `{"step", "inputs"}`, a stored recipe's
    node as `{"op_spec", "inputs"}`, a root as `{"root": i}`. A ref or a derived root counts as
    the nodes it stands for.

    `path_words` are the words the steps above `node` name on its side. A step adds words
    through `_path_words`. Its `data` input inherits the words above it, and its `other` input
    inherits them under `compare` and `sum_of` only, whose sides have one grain. Under
    `share_of`, `quotient_of` and `join` the other side is keyed by its words.
    `reduced` is whether a step above `node` is a verb other than `filter`, which reads one
    `StatVar`. A root under `filter` steps alone selects rows and keeps every `StatVar`'s, so it is
    planned with no path words and read as stated. `value_filtered` is whether a `filter`
    between `node` and the nearest step above it that is no `filter` has a predicate that
    does not commute with a sum (`_reads_observations`): a threshold on `value` keeps other
    rows of the statistical variables than of their sum, so a root under one is read as stated too, as a
    saved filter's root is. `selection` is the codes the `filter` steps between `node` and
    the nearest step above it that is no `filter` keep (`_kept_codes`): a step that is no
    `filter` starts it afresh for its inputs, so a filter above a step that reduces or
    reshapes the rows selects nothing below it. `rolled` is whether a rolling step is above
    `node` (`_is_rolling_step`), whose latest period may read every row of the roots under it
    (`Plan.planned`)."""
    match node:
        case StepNode():
            plan.count()
            sent = node
            plan.stated_population |= _states_population(sent.arguments)
            # Every step is checked, so a relative year its verb declares no period for refuses
            # before any frame is read.
            rolled = _is_rolling_step(sent.arguments, verb=sent.verb) or rolled
            node = resolved_breakdown_values(node, source.code_index)
            node = resolved_left_out(node, source.code_index)
            words = _path_words(node)
            below = reduced or node.verb is not Verb.FILTER
            filtered = (
                value_filtered or _reads_observations(node) if node.verb is Verb.FILTER else False
            )
            kept = (
                _kept_codes(sent, source.code_index, selection) if node.verb is Verb.FILTER else {}
            )
            inputs = {
                "data": plan_node(
                    node.inputs.data,
                    plan,
                    source=source,
                    verb=node.verb,
                    side="data",
                    path_words=path_words | words["data"],
                    reduced=below,
                    value_filtered=filtered,
                    selection=kept,
                    rolled=rolled,
                )
            }
            if node.inputs.other is not None:
                inherited = path_words if node.verb in _SYMMETRIC else frozenset()
                inputs["other"] = plan_node(
                    node.inputs.other,
                    plan,
                    source=source,
                    verb=node.verb,
                    side="other",
                    path_words=inherited | words["other"],
                    reduced=below,
                    value_filtered=filtered,
                    selection=kept,
                    rolled=rolled,
                )
            return {"step": node, "inputs": inputs}
        case RefRoot():
            members = node.ref.members
            if len(members) > 1:
                raise SeveralMembers(
                    verb=str(verb), side=side, spec_ids=[m.spec.spec_id for m in members]
                )
            return plan_node(
                _member_root(members[0]),
                plan,
                source=source,
                verb=verb,
                side=side,
                path_words=path_words,
                reduced=reduced,
                value_filtered=value_filtered,
                selection=selection,
                rolled=rolled,
            )
        case DerivedRoot():
            stored = source.recipe(spec_id=node.spec_id, content_version=node.content_version)
            if stored is None:
                raise RootRecipeMissing(
                    spec_id=node.spec_id,
                    content_version=node.content_version,
                    reason="no recipe is stored for it",
                )
            roots = recipe_roots(
                node,
                stored,
                stores_answer=plan.stores_answer,
                refuse_unmigrated=plan.refuse_unmigrated_recipes,
                pinned=plan.pinned_records,
            )
            # `recipe_roots` read every root record as naming a dataset pair.
            for record in stored["roots"]:
                if record.get(RENDERING_SHARED) is True:
                    dataset = record["dataset"]
                    plan.shared[(dataset["spec_id"], dataset["content_version"])] = None
            stamps = [record.get("enrichment_stamp") for record in stored["roots"]]
            return _expand(stored["tree"], list(zip(roots, stamps, strict=True)), plan)
        case SpecRoot() | DatasetRoot():
            summed = reduced and not value_filtered
            return plan.root(
                node,
                path_words=path_words if summed else None,
                selection=selection,
                rolled=rolled,
            )


def _expand(
    tree: Mapping[str, Any], roots: Sequence[tuple[DatasetRoot, str | None]], plan: Plan
) -> dict[str, Any]:
    """A stored recipe's `tree` as working nodes over `roots`, the dataset root each of its
    root records names (`recipe_roots`), with the enrichment stamp the record states. Under `plan.rolling_tree` each rolling overlay
    follows the larger tree (`_follow_tree`) and the stored `anchor_roots` are dropped, so the
    period is taken over that tree. Filter values stay as stored, and are matched to the frames
    read once they are read (`Engine.matched`)."""
    if "root" in tree:
        root, stamp = roots[tree["root"]]
        return plan.recorded(root, stamp=stamp)
    plan.count()
    op_spec = tree["op_spec"]
    parameters = copy.deepcopy(op_spec["parameters"])
    if plan.rolling_tree:
        _follow_tree(parameters)
    plan.stated_population |= _states_population(parameters)
    expanded: dict[str, Any] = {
        "op_spec": {"verb": op_spec["verb"], "parameters": parameters},
        "inputs": {slot: _expand(child, roots, plan) for slot, child in tree["inputs"].items()},
    }
    if (anchors := tree.get(ANCHOR_ROOTS)) and not plan.rolling_tree:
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


def resolved_breakdown_values(step: StepNode, codes: CodeIndex | None) -> StepNode:
    """`step` with each `category_match` value on a breakdown column, `<axis>` or
    `stat_var_<axis>` for a code system of `codes`, as the engine matches it
    (`_engine_values`): a code dcid, a publisher code and a label naming one code of the axis
    all become that code's dcid and, while its label names no other code, that label, so a
    frame with dcid cells and one with label cells both match. A value naming
    no code of the axis stays as given, and does not keep any row the column does not have. The planner
    resolves values before the request key is taken, so each spelling of one code keys one
    stored answer, and the engine's filter stays exact.

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
    """
    predicates = step.arguments.get("predicates")
    if codes is None or not isinstance(predicates, list):
        return step
    resolved: list[JsonValue] = []
    for predicate in predicates:
        if (
            isinstance(predicate, dict)
            and predicate.get("kind") == "category_match"
            and isinstance(values := predicate.get("values"), list)
            and (axis := _axis_of(column := predicate.get("column"), codes)) is not None
        ):
            assert isinstance(column, str)
            predicate = {
                **predicate,
                "values": _engine_values(values, column=column, axis=axis, codes=codes),
            }
        resolved.append(predicate)
    return step.model_copy(update={"arguments": {**step.arguments, "predicates": resolved}})


def _refuse_long_left_out(entries: Sequence[Mapping[str, Any]]) -> None:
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


def resolved_left_out(step: StepNode, codes: CodeIndex | None) -> StepNode:
    """`step` with each `leave_out` value spelled as a frame's cell: on a breakdown column the
    dcid of the one code it names, by dcid, publisher code or label (`_codes_named`), and on any
    other column the bare dcid. Each value stays one name, since each must have a row of its
    own, so a code's label is left to what the name covers (`covering.left_out_covers`). A value
    naming no code of the axis stays as given, less any `dcid:`. The planner resolves values before the request key
    is taken, as it does a filter's (`resolved_breakdown_values`).

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes, and
            `op_spec_invalid` for an entry stating `covered`, which the runner fills, and for
            a column with more names than a sum takes (`_refuse_long_left_out`).
    """
    if not (stated := leave_out_entries(step.arguments)):
        return step
    if any("covered" in entry for entry in stated):
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(
                detail="leave_out: names members by column and values; DFO fills covered"
            )
        )
    _refuse_long_left_out(stated)

    def spelled(value: JsonValue, *, column: object, axis: str | None) -> JsonValue:
        if not isinstance(value, str):
            return value
        if codes is None or axis is None:
            return value.removeprefix("dcid:")
        value = value.removeprefix("dcid:")
        row = _one_code_named(value, column=str(column), axis=axis, codes=codes)
        return value if row is None else row.dcid

    entries = copy.deepcopy(step.arguments["leave_out"])
    assert isinstance(entries, list)
    for entry in entries:
        if isinstance(entry, dict) and isinstance(values := entry.get("values"), list):
            column = entry.get("column")
            axis = None if codes is None else _axis_of(column, codes)
            entry["values"] = [spelled(value, column=column, axis=axis) for value in values]
    return step.model_copy(update={"arguments": {**step.arguments, "leave_out": entries}})


@dataclass(frozen=True, kw_only=True)
class _Sides:
    """The role columns each frame slot of one step reads."""

    by_slot: Mapping[str, Sequence[str]]

    def name(self, slot: str, word: object, *, parameter: str) -> object:
        if not isinstance(word, str):
            return word
        return column_for(
            word, self.by_slot.get(slot, self.by_slot[PRIMARY_SLOT]), parameter=parameter
        )

    def names(self, slot: str, words: object, *, parameter: str) -> object:
        if isinstance(words, list):
            return [self.name(slot, word, parameter=parameter) for word in words]
        return self.name(slot, words, parameter=parameter)

    def keys(self, slot: str, binding: object, *, parameter: str) -> object:
        if not isinstance(binding, Mapping):
            return binding
        return {self.name(slot, key, parameter=parameter): value for key, value in binding.items()}

    def pairing(self, left: str, right: str, pairs: object, *, parameter: str) -> object:
        if isinstance(pairs, list):
            pairs = {word: word for word in pairs if isinstance(word, str)}
        if not isinstance(pairs, Mapping):
            return pairs
        return {
            self.name(left, key, parameter=parameter): self.name(right, value, parameter=parameter)
            for key, value in pairs.items()
        }


def _translated(verb: Verb, arguments: Mapping[str, Any], sides: _Sides) -> dict[str, Any]:
    """`arguments` with every column named in the caller's vocabulary named by its column."""
    data_slot, other_slot = SLOTS[verb]
    other = other_slot or data_slot
    out = copy.deepcopy(dict(arguments))
    for name in _COLUMN_LISTS:
        if name in out:
            out[name] = sides.names(PRIMARY_SLOT, out[name], parameter=name)
    for name, slot in (
        ("left_entity", PRIMARY_SLOT),
        ("right_entity", "right_frame_ref"),
        ("numerator_entity", PRIMARY_SLOT),
        ("denominator_entity", "denominator_frame_ref"),
    ):
        if name in out:
            out[name] = sides.keys(slot, out[name], parameter=name)
    if "on" in out:
        out["on"] = sides.pairing(data_slot, other, out["on"], parameter="on")
        if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF, Verb.JOIN):
            _keyed(verb, out)
    for name in ("denominator_by", "right_keys"):
        if name in out:
            out[name] = sides.pairing(PRIMARY_SLOT, other, out[name], parameter=name)
    for predicate in out.get("predicates") or ():
        if isinstance(predicate, dict) and "column" in predicate:
            predicate["column"] = sides.name(
                PRIMARY_SLOT, predicate["column"], parameter="predicates"
            )
    for entry in leave_out_entries(out):
        if "column" in entry:
            entry["column"] = sides.name(PRIMARY_SLOT, entry["column"], parameter="leave_out")
    return out


def _keyed(verb: Verb, arguments: dict[str, Any]) -> None:
    """`on` as the keys of a keyed verb: `numerator_by` and `denominator_by` for `share_of` and
    `quotient_of`, `join_keys` and, where a pair names two columns, `right_keys` for `join`."""
    on = arguments.pop("on")
    if not isinstance(on, Mapping):
        raise AnalysisRefused(EngineRefusal.op_spec_invalid(detail="on: a mapping or a list"))
    if verb is Verb.JOIN:
        arguments["join_keys"] = sorted({*arguments.get("join_keys", ()), *on})
        if any(key != value for key, value in on.items()):
            arguments["right_keys"] = {**arguments.get("right_keys", {}), **on}
        return
    arguments["numerator_by"] = sorted({*arguments.get("numerator_by", ()), *on})
    arguments["denominator_by"] = {**arguments.get("denominator_by", {}), **on}


def _lift_rolling(parameters: dict[str, Any], *, verb: Verb) -> bool:
    """Move each relative year given in place of a period into the rolling overlay of the
    `verb` op-spec (`dfo_analysis_engine.run.calls.lift_relative_years`). Return whether one was.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for `predicates` stated as anything but a list of
            objects, null included, which the rolling walks read before the engine checks the
            op-spec, and for a relative year where `verb` declares no period or the op-spec's
            rules refuse it.
    """
    predicates = parameters.get("predicates", [])
    if not isinstance(predicates, list) or not all(isinstance(p, dict) for p in predicates):
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(detail="predicates: must be a list of objects")
        )
    return lift_relative_years(parameters, verb=verb)


def _follow_tree(parameters: dict[str, Any]) -> None:
    """Leave each literal period the rolling overlay of a stored op-spec governs to fill, and
    drop its stated `population`, so both follow the tree the op-spec is expanded into. The
    mirror of `_lift_rolling` for an op-spec already lifted. What its `leave_out` names cover is
    dropped too, and filled again as a request's is (`covering.with_left_out`)."""
    for holder, key, _ in list(rolling_places(parameters)):
        holder[key] = None
    if isinstance(overlay := parameters.get(ROLLING), dict):
        overlay.pop("population", None)
    for entry in leave_out_entries(parameters):
        entry.pop("covered", None)


@dataclass(kw_only=True)
class Engine:
    """The working tree turned to the engine's tree over the read root frames. `codes` is the
    code index a stored op-spec's filter values resolve through (`matched`)."""

    frames: Sequence[Frame]
    resolved: Sequence[ResolvedRoot]
    codes: CodeIndex | None = None
    lifted: bool = False

    def columns(self, node: Mapping[str, Any]) -> Sequence[str]:
        """The role columns of the root `node`'s `data` chain reaches."""
        while "root" not in node:
            inputs = node["inputs"]
            if "step" in node:
                node = inputs["data"]
            elif node["op_spec"]["verb"] == Verb.COMPARE and "right_frame_ref" in inputs:
                node = inputs["right_frame_ref"]
            else:
                node = inputs[PRIMARY_SLOT]
        return role_columns(self.frames[node["root"]])

    def matched(self, node: Mapping[str, Any]) -> Mapping[str, Any]:
        """The op-spec of the stored recipe node `node`, each `category_match` predicate on a
        breakdown column of `codes` resolved as a request's is (`_engine_values`) when a value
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
        anchors = {ANCHOR_ROOTS: node[ANCHOR_ROOTS]} if ANCHOR_ROOTS in node else {}
        if "op_spec" in node:
            # A stored op-spec has every literal filled, so a null one is a period
            # `_follow_tree` left to fill.
            self.lifted |= any(
                literal is None for literal, _ in rolling_literals(node["op_spec"]["parameters"])
            )
            return {
                "op_spec": self.matched(node),
                "inputs": {slot: self.tree(child) for slot, child in node["inputs"].items()},
                **({REPLAYED: True} if REPLAYED in node else {}),
                **anchors,
            }
        step: StepNode = node["step"]
        data_slot, other_slot = SLOTS[step.verb]
        inputs = node["inputs"]
        if "other" in inputs and other_slot is None:
            raise AnalysisRefused(
                EngineRefusal.op_spec_invalid(detail=f"{step.verb} takes no other input")
            )
        slots = {data_slot if "other" in inputs else PRIMARY_SLOT: inputs["data"]}
        if "other" in inputs:
            assert other_slot is not None
            slots[other_slot] = inputs["other"]
        sides = _Sides(by_slot={slot: self.columns(child) for slot, child in slots.items()})
        parameters = _translated(step.verb, step.arguments, sides)
        for slot in ("frame_ref", "right_frame_ref", "denominator_frame_ref"):
            parameters.pop(slot, None)
        self.lifted |= _lift_rolling(parameters, verb=step.verb)
        return {
            "op_spec": {"verb": str(step.verb), "parameters": parameters},
            "inputs": {slot: self.tree(child) for slot, child in slots.items()},
            **({REPLAYED: True} if REPLAYED in node else {}),
            **anchors,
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


def recipe_body(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> Mapping[str, Any]:
    """The `tree`, `roots` and `execution_identity` of the recipe of `evaluation` over
    `roots`, in the canonical form every stored recipe takes (`recipe_store.canonical_recipe`):
    the evaluated tree already is, its anchors placed (`_evaluated_tree`) and its roots
    numbered (`renumbered`) by the same rule."""
    return canonical_recipe(
        {
            "tree": evaluation.tree,
            "roots": [dict(root.record) for root in roots],
            "execution_identity": evaluation.execution_identity.canonical_string(),
        }
    )


def evaluation_recipe_hashes(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> dict[str, str]:
    """The `normal_form_hash` and `replay_key` of the recipe of `evaluation` over `roots`
    (`recipe_store.recipe_hashes`)."""
    normal_hash, key = recipe_hashes(recipe_body(evaluation, roots))
    return {"normal_form_hash": normal_hash, "replay_key": key}


# The call's word for each engine side a two-input verb names, where its summary states no
# `sides`: `join` and the keyed verbs read `data` on the left or the numerator.
_CALLER_SIDES: Mapping[str, Literal["data", "other"]] = {
    "left": "data",
    "right": "other",
    "numerator": "data",
    "denominator": "other",
}


def _caller_side(
    engine_side: str | None, sides: Mapping[str, str] | None
) -> Literal["data", "other"]:
    """The step input, `data` or `other`, that `engine_side` names. A single-input verb's
    rows come from `data`. `compare` and `sum_of` state which side each input fills."""
    if engine_side is None:
        return "data"
    if sides is not None:
        return "data" if sides.get("data") == engine_side else "other"
    return _CALLER_SIDES[engine_side]


def compact_bytes(value: object) -> int:
    """The UTF-8 bytes of `value`'s compact JSON, as `Recipe` measures a recipe."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def left_out_of(evaluation: Evaluation, *, max_bytes: int | None = None) -> RecipeLeftOut:
    """Every observation group a step of the evaluated tree dropped for a data gap, step by step in
    `derived_nodes` order, each naming its step, the step input it came from and why, at
    most `MAX_RECIPE_LEFT_OUT_SERIES` of them, and with `max_bytes` set only those whose
    compact JSON list fits in it."""
    series = [
        RecipeDroppedSeries(
            coordinates=dict(dropped.coordinates),
            step=RecipeStepRef(verb=step.verb, node=step.node),
            side=_caller_side(dropped.side, step.sides),
            reason=dropped.reason,
            rows=dropped.rows,
        )
        for step in evaluation.steps
        for dropped in step.dropped
    ]
    kept = series[:MAX_RECIPE_LEFT_OUT_SERIES]
    if max_bytes is not None:
        room = max_bytes
        for count, one in enumerate(kept):
            # Each observation group after the first adds its separating comma.
            room -= compact_bytes(one.model_dump(mode="json")) + (1 if count else 0)
            if room < 0:
                kept = kept[:count]
                break
    return RecipeLeftOut(series=kept, complete=len(kept) == len(series))


_STEPS: TypeAdapter[list[Step]] = TypeAdapter(list[Step])


def described_steps(evaluation: Evaluation, roots: Sequence[ResolvedRoot]) -> list[Step] | None:
    """The step list of `evaluation`'s frame, as `common.steps.assemble_steps` in dfo-ai joins
    the steps of a frame the MCP published: each root as a `retrieve` step whose input is its
    dataset pair and whose `options` are its mint options, and each derived node as its call's
    step (`EvaluatedStep.step`), each once, after the steps of the frames it reads, in the
    order a depth-first walk of the inputs first finishes them. Steps are numbered `s1`,
    `s2`, ..., and each input names the step of the frame in that role. A list over the kit's
    byte bound (`MAX_STEPS_BYTES`) sheds coverage members until it fits
    (`dfo_analysis_engine.run.call_steps.shed_coverage`). A step states `reporters_summed` where a
    value of it adds the rows of two or more reporting organisations of an overlapping-accounts
    dataset: a call's step whose `EvaluatedStep.reporters_summed` is 2 or more, and a root's
    `retrieve` step whose version's sum warns so (`ResolvedRoot.reporters_summed`), the
    facts `analysis_warnings` reads. No step states `reporters_combined`: a read states it on
    the top step from the frame's serving run row (`description_record.served_record`). A
    list over `MAX_STEPS`, or still over
    the kit's bounds with no coverage left, or with a step the engine could not build
    (`EvaluatedStep.step` `None`), is logged and gives `None`, which publishes the frame without
    steps."""
    ref = evaluation.ref
    if any(call.step is None for call in evaluation.steps):
        logger.warning(
            "A step of %s %s could not be built; publishing it without steps",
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
            "The steps of %s %s pass the kit's bounds; publishing it without steps",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )
        return None
    return _STEPS.validate_python(steps)
