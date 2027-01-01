"""The identity version 2 derived definition a legacy `ops_` recipe computes, where the derived
build's compiler (`datasets.analysis.builds.tree`) can write that recipe, and the structural
check that the two compute the same function.

`decompile` inverts the compiler on its image. It reads a stored recipe body (`tree` and
`roots`, `datasets.analysis.recipes.forms`) and writes one definition step per distinct derived
node, inputs before the steps that read them, each verb's parameters read back into the words
a definition names columns by (`dfo_analysis_engine.definition.lines.column_word`). Inputs are
named `in0`, `in1`, ... in the order a depth-first walk first reaches their dataset version, and steps
`step0`, `step1`, ... in the order they are written. Each input is the live dataset its root
names: a recipe root names a version, which a fixed input and a live one compile alike, so the
decompiler writes the live form. The definition it returns is in the canonical form
(`stores.specs.derived.canonical_derived`).

Some version 1 calls do what several steps of a definition do, and are written as those steps
before anything else is read (`_one_step_each`):

- A filter of several predicates is one filter for each, and a side cut to one member (`left_entity`
  and its like) is a filter under that side, with a sum by the paired columns under a `compare`.
- A two-sided call that names one frame reads both sides from it.
- A compare that pairs its two sides by no column reads one line of each, so two sides that share a
  key column, which a definition would pair them by, are each summed to one line. A join whose sides name its columns alike states no pairs.
- A rank that states no aggregation, and a growth, refuse two rows of one member, so where the input
  has columns they do not name, they read its sum by those they do.
- A rank that first adds up rows of other columns, or reduces them in each period, reads an
  aggregate that does so, over its whole window where it reads several years.
- A root read at a level of codes that the step over it does not name is summed at that level.
- A unit pin is left out, since a verb refuses a frame of two units that it is not told to choose
  from. A `join` refuses none, so a recipe with one stays unproven.

Anything the compiler never writes answers `Held` with a reason code (`HeldReason`) and the
place it was found: a rank of a line's years with no window and no aggregation whose input is not
known to have one year, a filter with a predicate kind other than `category_match`, `ordered_threshold` and `place_level`, a rolling entry
the compiler does not write, a join that states no keys, a period that is no four-digit year or
relative window the compiler writes, a rank of each period that also states an aggregation or
reads one year, which takes a filter step before it, a root read with a rendering other
than the `groupby` sum it writes and `without_party_totals`, and two root records that name one dataset at two versions, an anchor root the
tree does not reach among them, since a definition names each input by its dataset alone and
reads it at one version. Each such recipe stays on the v1 path.
A rank with no window that states no aggregation refuses a line of two years, so it is read as a rank
of the one year its input has, by a dataset whose window is that year or by a filter
(`_with_one_year`): its later versions then add no second year.
`structural_proof` also holds a recipe two of whose distinct legacy datasets map to one version
2 dataset (`mapped_together`), since the definition would read that one dataset on both sides.

Four readings of the compiler's output are not one-to-one, so the decompiler picks one form:
a `growth` with no `from` compiles to the literal period the build was given and decompiles to
that year. A `rank` over a span input compiles to no window and decompiles to `"latest"`, one that
sums or averages each line's one span among them. A
`period` threshold compiles to the year's string and decompiles to the integer year. An
`aggregate` by `time_period` alone compiles from `by: "period"` and from `by: ["period"]`, and
decompiles to `["period"]`, the canonical form.

`structural_proof` is the first of the two checks that prove a recipe (`ops_proof`): the
decompiled definition, its inputs re-pointed to their mapped version 2 datasets and
canonicalised (`stores.specs.v2.prepare_definition`), is compiled again (`tree.calculation_plan`)
and its engine normal form (`dfo_analysis_engine.spec.recipe.normal_form`) must equal the
legacy tree's with each root re-pointed. A root of several statistical variables that states their
sum is one that states none, since the build sums it alike, and a sum over a root reads the same from
one that keeps a column the sum does not name (`_comparable`). Three parts of the
normal form are read by the data and not by the tree, so both sides leave them out of the
comparison: a root rendering's `columns` and `enrichment`, which the read resolves from the
version's coverage, its `without_party_totals`, which holds a recipe whose mapped dataset a derived
build reads with its group totals, and the order of the top node's `anchor_roots`, compared as a
set. The rows check (`out_` digests) covers both.

Each rolling overlay's `population` decides which observation groups the latest period is
counted over on every later release, so it is compared in its canonical spelling
(`dfo_analysis_engine.spec.rolling.canonical_populations`), each dataset it names re-pointed
through the root map. The candidate's is the one its build fills from its tree
(`anchor_populations` over each input's frame columns, `MappedRoot.frame_columns`), as the
runner fills an overlay that states none. A legacy overlay that states none is filled the same
way from the legacy tree. A legacy population the candidate's differs from, such as one bound
to a card's selection, which no definition states, is held as `population`.

`classify` counts a batch of referenced recipes for the checkpoint between the decompiler and
the proof run: how many there are, how many are `Replayable`, and how many of those decompile.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import rfc8785
from dfo_frame_grammar import shift_period
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_spec_kit.identity import IdentityError

from dfo_analysis_engine.definition.lines import (
    STAT_VAR_PREFIX,
    VALUE,
    Lines,
    column_word,
    step_lines,
    tree_lines,
    unpaired_keys,
)
from dfo_analysis_engine.definition.periods import PERIOD, several_periods
from dfo_analysis_engine.definition.values import Use
from dfo_analysis_engine.identity.identity import build_op_spec_preimage
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.run.calls import build_op_spec, lift_relative_years
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.spec.recipe import normal_form
from dfo_analysis_engine.spec.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
    anchor_populations,
    canonical_populations,
)
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role, type_column
from dfo_apis.datasets.analysis.builds.plan import Call, Read, named
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.recipes.replay_verdict import Replayable, Verdict
from dfo_apis.datasets.analysis.recipes.root_options import (
    RootRendering,
    canonical_options,
    mint_options,
    stated_options,
)
from dfo_apis.datasets.analysis.runner.requests import PRIMARY_SLOT, SLOTS
from dfo_apis.stores.specs.derived import canonical_pairing, canonical_period
from dfo_apis.stores.specs.v2 import IdentityRules, prepare_definition


class HeldReason(StrEnum):
    """Why a recipe has no version 2 definition the compiler writes, or failed check 1."""

    TREE_UNREADABLE = "tree_unreadable"
    NO_STEP = "no_step"
    VERB = "verb"
    PARAMETER = "parameter"
    UNIT_PIN = "unit_pin"
    SEVERAL_PREDICATES = "several_predicates"
    PLACE_LEVEL = "place_level"
    PREDICATE_KIND = "predicate_kind"
    ROLLING_ENTRY = "rolling_entry"
    PERIOD = "period"
    ROOT_RENDERING = "root_rendering"
    ROOT_LEVELS = "root_levels"
    ROOT_UNMAPPED = "root_unmapped"
    SEVERAL_VERSIONS = "several_versions"
    MAPPED_TOGETHER = "mapped_together"
    POPULATION = "population"
    DEFINITION_INVALID = "definition_invalid"
    COMPILE_FAILED = "compile_failed"
    STRUCTURE_DIFFERS = "structure_differs"


@dataclass(frozen=True, slots=True)
class Held:
    """A recipe that stays on the v1 path: `reason`, found at `at` in its tree or roots."""

    reason: HeldReason
    at: str


@dataclass(frozen=True, slots=True)
class Proven:
    """A recipe whose structure the canonical version 2 `definition` computes."""

    definition: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MappedRoot:
    """The version 2 dataset a legacy root's dataset maps to, its lines, the role columns of
    its frame as the build reads it (`planning.role_columns`), which name each column a step
    states, every column of that frame, which a rolling population binds, and the `year` its
    definition's window is, where that is one fixed year. `without_party_totals` says that a derived
    build reads the dataset without the group totals of every party it leaves unbound, as a legacy
    root with that option does. It is false where the definition opens a party and keeps its totals
    (`unstated_parties.parties_read_with_totals`)."""

    dataset_id: str
    lines: Lines
    columns: tuple[str, ...] = ()
    frame_columns: tuple[str, ...] = ()
    year: int | None = None
    without_party_totals: bool = False


@dataclass(frozen=True, slots=True)
class RecipeCounts:
    """The checkpoint's three numbers over referenced recipes, and each `Held` reason among
    the `Replayable` ones that do not decompile."""

    referenced: int
    replayable: int
    decompiles: int
    held: Mapping[HeldReason, int] = field(default_factory=dict)


class _Hold(Exception):
    def __init__(self, reason: HeldReason, at: str) -> None:
        super().__init__(f"{reason} at {at}")
        self.held = Held(reason=reason, at=at)


_YEAR = re.compile(r"^[0-9]{4}$")
_ROLLING = "rolling"
_POPULATION = "population"
_ANCHOR_ROOTS = "anchor_roots"
_PAIR = "pair"
_BOUNDS = ("window_start", "window_end")
_SPARSE = "allow_sparse_breakdowns"
_LEAVE_OUT = "leave_out"
_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "ne": "!="}
# The parameters that list columns of a verb's `frame_ref` slot (`planning._COLUMN_LISTS`).
_COLUMN_LISTS = ("group_by", "entity_by", "rank_by", "partition_by", "numerator_by", "join_keys")
# The derived node slots: frame references, which no definition step states.
_FRAME_SLOTS = frozenset({"frame_ref", "right_frame_ref", "denominator_frame_ref"})
# The parameter that cuts each slot of a two-sided verb to one member.
_ENTITIES: Mapping[str, Mapping[str, str]] = {
    Verb.COMPARE: {"frame_ref": "left_entity", "right_frame_ref": "right_entity"},
    Verb.SHARE_OF: {
        "frame_ref": "numerator_entity",
        "denominator_frame_ref": "denominator_entity",
    },
}
_ENTITIES = {
    **_ENTITIES,
    Verb.SUM_OF: _ENTITIES[Verb.COMPARE],
    Verb.QUOTIENT_OF: _ENTITIES[Verb.SHARE_OF],
}
# Each verb's parameters the compiler leaves at the engine's default, with that default.
_DEFAULTS: Mapping[str, Mapping[str, object]] = {
    Verb.AGGREGATE: {"unit": None},
    Verb.RANK: {"unit": None},
    Verb.GROWTH: {"unit": None},
    Verb.SHARE_OF: {
        "numerator_entity": {},
        "denominator_entity": {},
        "numerator_unit": None,
        "denominator_unit": None,
    },
    Verb.COMPARE: {"left_entity": {}, "right_entity": {}, "left_unit": None, "right_unit": None},
    Verb.JOIN: {"left_unit": None, "right_unit": None},
    Verb.FILTER: {},
}
_DEFAULTS = {
    **_DEFAULTS,
    Verb.QUOTIENT_OF: _DEFAULTS[Verb.SHARE_OF],
    Verb.SUM_OF: _DEFAULTS[Verb.COMPARE],
}
# Each verb's parameters the compiler states.
_STATED: Mapping[str, frozenset[str]] = {
    Verb.AGGREGATE: frozenset({"group_by", "aggregation", _SPARSE, _LEAVE_OUT}),
    Verb.RANK: frozenset(
        {
            "rank_by",
            "ascending",
            "limit",
            "aggregation",
            "per_period",
            "partition_by",
            _SPARSE,
            *_BOUNDS,
            _ROLLING,
        }
    ),
    Verb.GROWTH: frozenset({"entity_by", "change", *_BOUNDS, _ROLLING}),
    Verb.SHARE_OF: frozenset({"numerator_by", "denominator_by"}),
    Verb.QUOTIENT_OF: frozenset({"numerator_by", "denominator_by"}),
    Verb.COMPARE: frozenset({"on"}),
    Verb.SUM_OF: frozenset({"on"}),
    Verb.JOIN: frozenset({"join_keys", "right_keys"}),
    Verb.FILTER: frozenset({"predicates", _ROLLING}),
}
_AGGREGATIONS = frozenset({"sum", "mean", "max", "min"})


def decompile(
    recipe: Mapping[str, Any],
    *,
    years: Mapping[str, int] | None = None,
    lines: Mapping[str, Lines] | None = None,
) -> dict[str, Any] | Held:
    """The canonical derived definition whose compiled tree is the stored recipe body
    `recipe`'s, each input the dataset its root names, or `Held` naming the first part of the
    recipe the compiler never writes. `years` has each root dataset whose definition's window is
    one fixed year, with that year, and `lines` has the lines of each, neither of which a recipe
    states. See the module docstring."""
    try:
        tree = _with_one_year(_one_step_each(recipe, lines), years or {})
        roots = recipe["roots"]
        if "root" in tree:
            raise _Hold(HeldReason.NO_STEP, "tree")
        walk = _Decompiler(roots=roots)
        walk.name(tree, at="tree")
        _one_version_each(roots)
    except _Hold as hold:
        return hold.held
    except (LookupError, TypeError, AttributeError, ValueError) as error:
        return Held(reason=HeldReason.TREE_UNREADABLE, at=f"{type(error).__name__}: {error}")
    return {"identity_version": 2, "inputs": walk.inputs, "steps": walk.steps}


def _one_version_each(roots: Sequence[Mapping[str, Any]]) -> None:
    """Refuse `roots` when two records name one dataset at two versions, whether the tree or
    the top node's `anchor_roots` reaches them.

    Raises:
        _Hold: `several_versions`, at the second record's dataset.
    """
    versions: dict[str, str] = {}
    for index, record in enumerate(roots):
        dataset = record["dataset"]
        held = versions.setdefault(dataset["spec_id"], dataset["content_version"])
        if held != dataset["content_version"]:
            raise _Hold(HeldReason.SEVERAL_VERSIONS, f"roots.{index}.dataset")


@dataclass(kw_only=True)
class _Decompiler:
    roots: Sequence[Mapping[str, Any]]
    inputs: dict[str, str] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    by_version: dict[tuple[str, str], str] = field(default_factory=dict)
    by_node: dict[bytes, str] = field(default_factory=dict)
    # The periods of each input and step, whose columns no rule here reads.
    lines: dict[str, Lines] = field(default_factory=dict)

    def name(
        self, node: Mapping[str, Any], *, at: str, levels: Mapping[str, int] | None = None
    ) -> str:
        """The input or step name `node` is written as, written first when new."""
        if "root" in node:
            return self.root(node["root"], at=at, levels=levels or {})
        key = rfc8785.dumps(_without_frames(node))
        if (known := self.by_node.get(key)) is not None:
            return known
        step = self.step(node, at=at)
        name = f"step{len(self.steps)}"
        self.steps.append({"as": name, **step})
        self.lines[name] = step_lines(step, self.lines)
        self.by_node[key] = name
        return name

    def root(self, index: int, *, at: str, levels: Mapping[str, int]) -> str:
        record = self.roots[index]
        where = f"roots.{index}"
        options = canonical_options(record.get("options") or {})
        if options is None:
            raise _Hold(HeldReason.ROOT_RENDERING, f"{where}.options")
        rendering = RootRendering.of_options(options)
        stated: dict[str, Any] = {}
        if rendering.groupby is not None:
            stated = rendering.groupby.model_dump(mode="json", exclude_none=True)
            if set(stated) - {"by", "op", "levels"} or stated["op"] != "sum":
                raise _Hold(HeldReason.ROOT_RENDERING, f"{where}.options.groupby")
            if TIME_PERIOD_COLUMN not in stated["by"]:
                raise _Hold(HeldReason.ROOT_RENDERING, f"{where}.options.groupby.by")
        if dict(stated.get("levels") or {}) != dict(levels):
            raise _Hold(HeldReason.ROOT_LEVELS, f"{where}.options.groupby.levels")
        dataset = record["dataset"]
        version = (dataset["spec_id"], dataset["content_version"])
        if (known := self.by_version.get(version)) is None:
            if dataset["spec_id"] in self.inputs.values():
                raise _Hold(HeldReason.SEVERAL_VERSIONS, f"{where}.dataset")
            known = f"in{len(self.inputs)}"
            self.by_version[version] = known
            self.inputs[known] = dataset["spec_id"]
            self.lines[known] = Lines(keys=frozenset(), base=True)
        return known

    def step(self, node: Mapping[str, Any], *, at: str) -> dict[str, Any]:
        op_spec = node["op_spec"]
        verb = op_spec["verb"]
        if verb not in _STATED:
            raise _Hold(HeldReason.VERB, f"{at}.op_spec.verb")
        parameters = op_spec["parameters"]
        within = f"{at}.op_spec.parameters"
        _check_parameters(verb, parameters, at=within)
        inputs = node["inputs"]

        def child(slot: str, **levels: Any) -> str:
            return self.name(inputs[slot], at=f"{at}.inputs.{slot}", **levels)

        match verb:
            case Verb.AGGREGATE:
                return self.aggregate(node, parameters, at=at)
            case Verb.RANK:
                return self.rank(child("frame_ref"), parameters, at=within)
            case Verb.GROWTH:
                bounds = _bounds(parameters, at=within)
                if None in bounds.values():
                    raise _Hold(HeldReason.PERIOD, within)
                return {
                    "op": "growth",
                    "input": child("frame_ref"),
                    "operation": "difference" if parameters["change"] == "absolute" else "relative",
                    "period": {"from": bounds["window_start"], "to": bounds["window_end"]},
                }
            case Verb.SHARE_OF | Verb.QUOTIENT_OF:
                step: dict[str, Any] = {
                    "op": "share",
                    "input": child("frame_ref"),
                    "of": child("denominator_frame_ref"),
                    "operation": "share" if verb == Verb.SHARE_OF else "quotient",
                }
                by = parameters.get("numerator_by") or []
                keyed = parameters.get("denominator_by") or {}
                if keyed and set(keyed) != set(by):
                    raise _Hold(HeldReason.PARAMETER, f"{within}.denominator_by")
                if by:
                    pairs = keyed or {column: column for column in by}
                    step["by"] = _pairing(pairs, at=f"{within}.numerator_by")
                    step["match"] = "keyed" if keyed else "pooled"
                return step
            case Verb.COMPARE | Verb.SUM_OF:
                on = parameters.get("on") or {}
                if not isinstance(on, Mapping):
                    raise _Hold(HeldReason.PARAMETER, f"{within}.on")
                data, other = SLOTS[verb]
                assert other is not None
                if verb == Verb.SUM_OF:
                    self.hold_positions(inputs, (data, other), at=at)
                compare = {
                    "op": "compare",
                    "input": child(data),
                    "of": child(other),
                    "operation": "difference" if verb == Verb.COMPARE else "sum",
                }
                # Columns of the same name are those a compare that states no `by` matches.
                by = _pairing(on, at=f"{within}.on") if on else None
                return {**compare, "by": by} if isinstance(by, dict) else compare
            case Verb.JOIN:
                keys = parameters["join_keys"]
                if not keys:
                    raise _Hold(HeldReason.PARAMETER, f"{within}.join_keys")
                right = parameters.get("right_keys") or {column: column for column in keys}
                if set(right) != set(keys):
                    raise _Hold(HeldReason.PARAMETER, f"{within}.right_keys")
                return {
                    "op": "join",
                    "input": child("frame_ref"),
                    "of": child("right_frame_ref"),
                    "by": _pairing(right, at=f"{within}.join_keys"),
                }
            case _:
                return {
                    "op": "filter",
                    "input": child("frame_ref"),
                    "where": _where(parameters, at=within),
                }

    def hold_positions(self, inputs: Mapping[str, Any], slots: Iterable[str], *, at: str) -> None:
        """Hold a step that adds the positions of a ranking, which route 5 refuses."""
        for slot in slots:
            if self.lines[self.name(inputs[slot], at=f"{at}.inputs.{slot}")].ordinal:
                raise _Hold(HeldReason.PARAMETER, f"{at}.inputs.{slot}")

    def rank(self, source: str, parameters: Mapping[str, Any], *, at: str) -> dict[str, Any]:
        # A stored recipe leaves an unset `limit` out.
        limit = parameters.get("limit")
        step: dict[str, Any] = {
            "op": "rank",
            "input": source,
            "by": "value",
            "order": "asc" if parameters["ascending"] else "desc",
            "limit": "all" if limit is None else limit,
        }
        if within := parameters.get("partition_by"):
            words = sorted(map(column_word, within))
            if len(set(words)) < len(words):
                raise _Hold(HeldReason.PARAMETER, f"{at}.partition_by")
            step["partition_by"] = words
        if parameters.get(_SPARSE):
            step["allow_sparse"] = True
        bounds = _bounds(parameters, at=at)
        start, end = bounds["window_start"], bounds["window_end"]
        aggregation = parameters.get("aggregation")
        if aggregation is not None and aggregation not in _AGGREGATIONS:
            raise _Hold(HeldReason.PARAMETER, f"{at}.aggregation")
        period = "all" if start is None else canonical_period({"from": start, "to": end})
        spans = self.lines[source].kind == "span"
        if parameters.get("per_period"):
            if aggregation is not None:
                raise _Hold(HeldReason.PARAMETER, f"{at}.aggregation")
            if spans or not several_periods(period):
                raise _Hold(HeldReason.PERIOD, at)
            step |= {"period": period, "per_period": True}
            return step | ({"output": "position"} if limit is None else {})
        if spans:
            # Each line has one span, which its sum and its mean are.
            if start is not None or aggregation in ("max", "min"):
                raise _Hold(HeldReason.PERIOD, at)
            return {**step, "period": "latest"}
        if several_periods(period):
            if aggregation is None:
                raise _Hold(HeldReason.PERIOD, at)
            if aggregation != "sum":
                step["operation"] = aggregation
        return {**step, "period": period}

    def aggregate(
        self, node: Mapping[str, Any], parameters: Mapping[str, Any], *, at: str
    ) -> dict[str, Any]:
        within = f"{at}.op_spec.parameters"
        operation = parameters["aggregation"]
        if operation not in _AGGREGATIONS:
            raise _Hold(HeldReason.PARAMETER, f"{within}.aggregation")
        columns = list(parameters["group_by"])
        options: dict[str, Any] = {}
        if TIME_PERIOD_COLUMN not in columns:
            options["period"] = "all"
        if parameters.get(_SPARSE):
            options["allow_sparse"] = True
        if entries := parameters.get(_LEAVE_OUT):
            # What each name covers is a fact of a version, which no definition states.
            options["leave_out"] = sorted(
                (
                    {"column": column_word(entry["column"]), "values": sorted(entry["values"])}
                    for entry in entries
                ),
                key=lambda entry: entry["column"],
            )
        source = node["inputs"]["frame_ref"]
        levels = _root_levels(self.roots, source)
        by: list[str | dict[str, Any]] = []
        used: dict[str, int] = {}
        for column in sorted(set(columns) - {TIME_PERIOD_COLUMN}):
            word = column_word(column)
            if column.startswith(STAT_VAR_PREFIX) and word in levels:
                used[word] = levels[word]
                by.append({"role": word, "level": levels[word]})
            else:
                by.append(word)
        name = self.name(source, at=f"{at}.inputs.frame_ref", levels=used)
        if operation == "sum" and self.lines[name].ordinal:
            raise _Hold(HeldReason.PARAMETER, f"{at}.inputs.frame_ref")
        if not by and "period" not in options:
            by = [PERIOD]
        by.sort(key=lambda item: item if isinstance(item, str) else item["role"])
        return {"op": "aggregate", "input": name, "by": by, "operation": operation, **options}


def _one_step_each(
    recipe: Mapping[str, Any], lines: Mapping[str, Lines] | None = None
) -> dict[str, Any]:
    """`recipe` with each call that does what several steps of a definition do written as those
    steps, as the module docstring lists. The rows check runs the recipe as it is stored, so it
    finds any step written here that gives other rows. `lines` has those of each root dataset."""
    roots = recipe["roots"]

    def walk(node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return dict(node)
        op_spec = node["op_spec"]
        verb = op_spec["verb"]
        parameters = dict(op_spec["parameters"])
        inputs = {slot: walk(child) for slot, child in node["inputs"].items()}
        inputs = both_sides(verb, inputs)
        if verb != Verb.JOIN:
            # Every other verb refuses a frame of two units that it is not told to choose from.
            parameters |= dict.fromkeys(name for name in parameters if name.endswith("unit"))
        for slot, name in _ENTITIES.get(verb, {}).items():
            if not (entity := parameters.get(name)):
                continue
            for column in sorted(entity, key=column_word):
                inputs[slot] = _filtered(
                    inputs[slot],
                    {"kind": "category_match", "column": column, "values": [entity[column]]},
                )
            if verb in (Verb.COMPARE, Verb.SUM_OF):
                # A side cut to one member is matched without the column that names it.
                pairs = parameters.get("on") or {}
                columns = pairs if slot == SLOTS[verb][0] else pairs.values()
                operation = "sum" if _adds(inputs[slot], roots, lines or {}) else "mean"
                inputs[slot] = _summed(inputs[slot], columns, operation=operation)
            parameters[name] = {}
        sides = [_keys(side, roots, lines or {}, held=False) for side in inputs.values()]
        if (
            verb in (Verb.COMPARE, Verb.SUM_OF)
            and not parameters.get("on")
            and frozenset.intersection(*sides)
        ):
            for slot, side in inputs.items():
                operation = "sum" if _adds(side, roots, lines or {}) else "mean"
                inputs[slot] = _summed(side, (), operation=operation)
        if verb == Verb.JOIN and _alike(parameters.get("right_keys") or {}):
            parameters.pop("right_keys", None)
        for slot, child in inputs.items():
            by = _read_by(verb, parameters, slot)
            levels = {STAT_VAR_PREFIX + word for word in _root_levels(roots, child)}
            if levels and by is not None and not (verb == Verb.AGGREGATE and levels <= set(by)):
                inputs[slot] = _summed(child, levels.union(by), sparse=True)
        if verb in (Verb.RANK, Verb.GROWTH):
            by = (
                *parameters["rank_by" if verb == Verb.RANK else "entity_by"],
                *(parameters.get("partition_by") or ()),
            )
            others = _keys(inputs[PRIMARY_SLOT], roots, lines or {}) - set(map(column_word, by))
            apart = parameters.get("per_period")
            if (operation := parameters.get("aggregation")) is None:
                if others:
                    operation = "sum" if _adds(inputs[PRIMARY_SLOT], roots, lines or {}) else "mean"
                    inputs[PRIMARY_SLOT] = _summed(
                        inputs[PRIMARY_SLOT], by, operation=operation, sparse=True
                    )
            elif apart or (
                others and (_reads_one_period(parameters) or operation in ("max", "min"))
            ):
                inputs[PRIMARY_SLOT] = _summed(
                    inputs[PRIMARY_SLOT], by, operation=operation, sparse=True
                )
                if apart:
                    parameters["aggregation"] = None
            elif others:
                # One step over every year, since a mean of yearly means is another figure and a sum
                # of yearly sums can differ in the last digit.
                inputs[PRIMARY_SLOT] = _summed(
                    _windowed(inputs[PRIMARY_SLOT], parameters),
                    by,
                    operation=operation,
                    sparse=True,
                    by_period=False,
                )
                parameters |= dict.fromkeys(_BOUNDS)
                parameters.pop(_ROLLING, None)
        if verb == Verb.FILTER and len(parameters["predicates"]) > 1:
            *first, last = parameters["predicates"]
            population = parameters.get(_ROLLING)
            for predicate in first:
                inputs[PRIMARY_SLOT] = _filtered(inputs[PRIMARY_SLOT], predicate, population)
            return {**node, **_filtered(inputs[PRIMARY_SLOT], last, population)}
        return {**node, "op_spec": {**op_spec, "parameters": parameters}, "inputs": inputs}

    return {**recipe, "tree": walk(recipe["tree"])}


def _alike(pairs: Mapping[str, str]) -> bool:
    """Whether each of `pairs` names one column."""
    return all(left == right for left, right in pairs.items())


def _keys(
    node: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    lines: Mapping[str, Lines],
    *,
    held: bool = True,
) -> frozenset[str]:
    """The words of the columns that tell the rows of `node` apart and, with `held`, of those its
    definition holds to one member (`Lines.columns`). None under a root whose dataset `lines` lacks."""
    if "root" in node:
        read = lines.get(roots[node["root"]]["dataset"]["spec_id"])
        if read is None:
            return frozenset()
        return read.names if held else read.keys
    op_spec = node["op_spec"]
    parameters, verb = op_spec["parameters"], op_spec["verb"]
    if verb in (Verb.FILTER, Verb.RANK, Verb.GROWTH):
        return _keys(node["inputs"][PRIMARY_SLOT], roots, lines, held=held)
    columns = (
        parameters["join_keys"]
        if verb == Verb.JOIN
        else _read_by(verb, {**parameters, "aggregation": None}, SLOTS[verb][0])
    )
    words = frozenset(map(column_word, columns or ())) - {column_word(TIME_PERIOD_COLUMN)}
    if verb == Verb.JOIN and not held:
        words &= _keys(node["inputs"][PRIMARY_SLOT], roots, lines, held=False)
    return words


def _adds(
    node: Mapping[str, Any], roots: Sequence[Mapping[str, Any]], lines: Mapping[str, Lines]
) -> bool:
    """Whether a step may add up values of `node`. A build adds up no ratios of two measures and no
    places in a ranking, a single one included."""
    if "root" in node:
        held = lines.get(roots[node["root"]]["dataset"]["spec_id"])
        return held is None or held.values is None or held.values.may(Use.ADD_MEMBERS)
    parameters, verb = node["op_spec"]["parameters"], node["op_spec"]["verb"]
    if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF):
        return verb == Verb.SHARE_OF
    if verb == Verb.RANK and parameters.get("per_period") and parameters.get("limit") is None:
        return False
    if verb == Verb.GROWTH and parameters["change"] != "absolute":
        return True
    return _adds(node["inputs"][SLOTS[verb][0]], roots, lines)


def both_sides(verb: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """`inputs` of a call of `verb`, with the frame that a call of two sides reads both from, where it
    names no other, in each slot."""
    if verb not in _ENTITIES:
        return dict(inputs)
    return dict.fromkeys(_ENTITIES[verb], inputs[PRIMARY_SLOT]) | dict(inputs)


def _read_by(verb: str, parameters: Mapping[str, Any], slot: str) -> Collection[str] | None:
    """The columns that tell apart the rows a call reads in `slot`, `None` where it does not say or
    makes one value of several rows by something else than their sum."""
    if parameters.get("aggregation") not in (None, "sum"):
        return None
    match verb:
        case Verb.AGGREGATE:
            return parameters["group_by"]
        case Verb.RANK:
            return (*parameters["rank_by"], *(parameters.get("partition_by") or ()))
        case Verb.GROWTH:
            return parameters["entity_by"]
        case Verb.SHARE_OF | Verb.QUOTIENT_OF:
            keyed = parameters.get("denominator_by") or {}
            return keyed.values() if slot != PRIMARY_SLOT else parameters["numerator_by"]
        case Verb.COMPARE | Verb.SUM_OF:
            pairs = parameters.get("on") or {}
            return pairs if slot == SLOTS[verb][0] else pairs.values()
    return None


def _written(verb: Verb, child: Mapping[str, Any], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """A node of `verb` over `child`, its op-spec as the runner records one."""
    spec = build_op_spec({**parameters, PRIMARY_SLOT: _SLOT_PAIR, "verb": str(verb)})
    return {"op_spec": build_op_spec_preimage(spec), "inputs": {PRIMARY_SLOT: dict(child)}}


def _filtered(
    child: Mapping[str, Any],
    predicate: Mapping[str, Any],
    rolling: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`child` cut by `predicate`, with the overlay `rolling` where it counts from the latest
    period."""
    parameters: dict[str, Any] = {"predicates": [predicate]}
    if predicate.get(_ROLLING) is not None and rolling is not None:
        parameters[_ROLLING] = rolling
    return _written(Verb.FILTER, child, parameters)


def _windowed(child: Mapping[str, Any], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """`child` cut to the window that the `parameters` of a rank state."""
    overlay = parameters.get(_ROLLING) or {}
    population = {name: value for name, value in overlay.items() if name not in _BOUNDS}
    for bound, op in zip(_BOUNDS, ("gte", "lte"), strict=True):
        if (year := parameters.get(bound)) is None:
            continue
        predicate = {
            "kind": "ordered_threshold",
            "column": TIME_PERIOD_COLUMN,
            "op": op,
            "value": year,
        }
        if (reference := overlay.get(bound)) is not None:
            predicate[_ROLLING] = reference
        child = _filtered(child, predicate, population)
    return dict(child)


def _summed(
    child: Mapping[str, Any],
    by: Iterable[str],
    *,
    operation: str = "sum",
    sparse: bool = False,
    by_period: bool = True,
) -> dict[str, Any]:
    """`child` with one row for each group of `by`, and of period with `by_period`."""
    columns = {*by, TIME_PERIOD_COLUMN} if by_period else {*by}
    parameters = {"group_by": sorted(columns), "aggregation": operation}
    return _written(Verb.AGGREGATE, child, parameters | ({_SPARSE: True} if sparse else {}))


def _with_one_year(recipe: Mapping[str, Any], years: Mapping[str, int]) -> dict[str, Any]:
    """The tree of `recipe` with the year each rank reads that states no window and no
    aggregation, where its input has one: the rank refuses a line of two years, so it is the rank
    of that year. `years` has the year of each root dataset that has one."""

    def walk(node: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
        """The node, and the one year its rows are in, where that is known."""
        if "root" in node:
            year = years.get(recipe["roots"][node["root"]]["dataset"]["spec_id"])
            return dict(node), None if year is None else str(year)
        walked = {slot: walk(child) for slot, child in node["inputs"].items()}
        read = next((year for _, year in walked.values() if year is not None), None)
        op_spec = node["op_spec"]
        parameters = dict(op_spec["parameters"])
        verb = op_spec["verb"]
        year = read
        if verb == Verb.GROWTH or (
            verb == Verb.AGGREGATE and TIME_PERIOD_COLUMN not in parameters["group_by"]
        ):
            year = None
        elif verb == Verb.RANK and not parameters.get("per_period"):
            start, end = (parameters.get(bound) for bound in _BOUNDS)
            if start is None and not parameters.get(_ROLLING):
                if parameters.get("aggregation") is None and read is not None:
                    parameters |= dict.fromkeys(_BOUNDS, read)
                else:
                    year = None
            else:
                year = start if start == end and not parameters.get(_ROLLING) else None
        elif verb == Verb.FILTER and not parameters.get(_ROLLING):
            for predicate in parameters["predicates"]:
                if (predicate["column"], predicate.get("op")) == (TIME_PERIOD_COLUMN, "eq"):
                    year = predicate["value"]
        inputs = {slot: child for slot, (child, _) in walked.items()}
        return {**node, "op_spec": {**op_spec, "parameters": parameters}, "inputs": inputs}, year

    return walk(recipe["tree"])[0]


def _without_frames(node: Mapping[str, Any]) -> dict[str, Any]:
    """`node` without the `frame` pairs a run names its nodes by, roots kept by dataset
    version, so two reaches of one step are one key."""
    if "root" in node:
        return {"root": node["root"]}
    op_spec = node["op_spec"]
    return {
        "verb": op_spec["verb"],
        "parameters": {
            key: value for key, value in op_spec["parameters"].items() if key not in _FRAME_SLOTS
        },
        "inputs": {slot: _without_frames(child) for slot, child in node["inputs"].items()},
    }


def _root_levels(roots: Sequence[Mapping[str, Any]], node: Mapping[str, Any]) -> dict[str, int]:
    """The `groupby.levels` the root `node` is read with, none for a derived node."""
    if "root" not in node:
        return {}
    options = canonical_options(roots[node["root"]].get("options") or {}) or {}
    return dict((options.get("groupby") or {}).get("levels") or {})


def _check_parameters(verb: str, parameters: Mapping[str, Any], *, at: str) -> None:
    """Refuse, as `_Hold`, a parameter the compiler never states or states at another value
    than the engine's default."""
    stated = _STATED[verb]
    defaults = _DEFAULTS[verb]
    for name, value in parameters.items():
        if name in stated or name in _FRAME_SLOTS:
            continue
        if name in defaults and value == defaults[name]:
            continue
        reason = HeldReason.UNIT_PIN if name.endswith("unit") else HeldReason.PARAMETER
        raise _Hold(reason, f"{at}.{name}")


def _pairing(columns: Mapping[str, str], *, at: str) -> str | list[str] | dict[str, str]:
    """The `by` that matches each column of a verb's `input` side with that of its `of` side.

    Raises:
        _Hold: `parameter`, for two columns one word names.
    """
    try:
        words = {column_word(left): column_word(right) for left, right in columns.items()}
        if len(words) < len(columns):
            raise _Hold(HeldReason.PARAMETER, at)
        return canonical_pairing(words, {})
    except IdentityError:
        raise _Hold(HeldReason.PARAMETER, at) from None


def _bounds(parameters: Mapping[str, Any], *, at: str) -> dict[str, object]:
    """Each window bound as a definition states it: a rolling reference's offset as
    `"latest"` or `{"latest": k}`, a four-digit year as the integer year, `None` when unset."""
    overlay = parameters.get(_ROLLING)
    if overlay is not None and (
        not isinstance(overlay, Mapping) or set(overlay) - {*_BOUNDS, _POPULATION}
    ):
        raise _Hold(HeldReason.ROLLING_ENTRY, f"{at}.{_ROLLING}")
    overlay = overlay or {}
    bounds: dict[str, object] = {}
    for bound in _BOUNDS:
        if (reference := overlay.get(bound)) is not None:
            bounds[bound] = _relative(reference, at=f"{at}.{_ROLLING}.{bound}")
        elif (literal := parameters.get(bound)) is None:
            bounds[bound] = None
        elif isinstance(literal, str) and _YEAR.match(literal):
            bounds[bound] = int(literal)
        else:
            raise _Hold(HeldReason.PERIOD, f"{at}.{bound}")
    return bounds


def _relative(reference: Mapping[str, Any], *, at: str) -> object:
    """A rolling reference as a definition states it, `"latest"` or `{"latest": k}`."""
    if reference.get("anchor") != "latest" or reference.get("rule") != "half1":
        raise _Hold(HeldReason.ROLLING_ENTRY, at)
    offset = reference["offset"]
    return "latest" if offset == 0 else {"latest": offset}


def _where(parameters: Mapping[str, Any], *, at: str) -> dict[str, Any]:
    """A `filter` step's `where` from its one predicate."""
    overlay = parameters.get(_ROLLING)
    if overlay is not None and (not isinstance(overlay, Mapping) or set(overlay) - {_POPULATION}):
        raise _Hold(HeldReason.ROLLING_ENTRY, f"{at}.{_ROLLING}")
    predicates = parameters["predicates"]
    at = f"{at}.predicates"
    if not isinstance(predicates, list) or len(predicates) != 1:
        raise _Hold(HeldReason.SEVERAL_PREDICATES, at)
    predicate = predicates[0]
    at = f"{at}.0"
    reference = predicate.get(_ROLLING)
    if reference is not None and (
        predicate.get("kind") != "ordered_threshold" or predicate["column"] != TIME_PERIOD_COLUMN
    ):
        raise _Hold(HeldReason.ROLLING_ENTRY, f"{at}.{_ROLLING}")
    stated = {key for key, value in predicate.items() if value is not None}
    match predicate.get("kind"):
        case "category_match":
            if stated != {"kind", "column", "values"}:
                raise _Hold(HeldReason.PARAMETER, at)
            values = predicate["values"]
            if not values or not all(isinstance(value, str) for value in values):
                raise _Hold(HeldReason.PARAMETER, f"{at}.values")
            return {"column": column_word(predicate["column"]), "in": sorted(set(values))}
        case "ordered_threshold":
            if stated - {_ROLLING} != {"kind", "column", "op", "value"}:
                raise _Hold(HeldReason.PARAMETER, at)
            column = predicate["column"]
            value = predicate["value"]
            if reference is not None:
                value = _relative(reference, at=f"{at}.{_ROLLING}")
            elif column == TIME_PERIOD_COLUMN:
                if not isinstance(value, str) or not _YEAR.match(value):
                    raise _Hold(HeldReason.PERIOD, f"{at}.value")
                value = int(value)
            elif isinstance(value, bool) or not isinstance(value, str | int | float):
                raise _Hold(HeldReason.PARAMETER, f"{at}.value")
            return {
                "column": column_word(column),
                "comparison": _COMPARISONS[predicate["op"]],
                "value": value,
            }
        case "place_level":
            role = enrichment_role(predicate["column"], roles=TYPED_ROLES)
            # A definition names a place or party, and the build reads its type column.
            if stated - {"strict"} != {"kind", "column", "level"} or (
                role is None or predicate["column"] != type_column(role)
            ):
                raise _Hold(HeldReason.PLACE_LEVEL, at)
            where = {"column": column_word(role), "place_level": predicate["level"]}
            return {**where, "strict": True} if predicate.get("strict") else where
    raise _Hold(HeldReason.PREDICATE_KIND, at)


# A pair each frame slot of a compiled op-spec names: the normal form drops every slot.
_SLOT_PAIR = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
# The latest period each lifted relative bound is filled from, as a run fills it
# (`planning.fill_literals`): the normal form drops every literal a rolling reference governs.
_FILLED = "9999"


def compiled_recipe(
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    columns: Mapping[str, Sequence[str]] | None = None,
    frame_columns: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """The recipe body (`tree` and `roots`) the derived build of the canonical `definition`
    computes over `versions`, as the runner records it: each step's columns named by the role
    columns of the input its `data` side reads (`columns` by input name, none when left out),
    as the runner names them (`planning.column_for`), its op-spec in the engine's canonical
    form, each relative period lifted into its rolling overlay, and the anchor roots on the top
    node. Every rolling overlay states the populations the runner fills from the tree
    (`planning.fill_populations`), over each input's frame columns (`frame_columns` by input
    name, none when left out).

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a step the engine refuses or a population the
            tree empties, and `role_ambiguous`, for a word on an axis two of an input's columns
            sit on.
    """
    plan = calculation_plan(definition, versions=versions, lines=lines)
    by_dataset = {versions[name].dataset_id: tuple(read) for name, read in (columns or {}).items()}
    framed = {
        versions[name].dataset_id: tuple(read) for name, read in (frame_columns or {}).items()
    }
    rolling: list[dict[str, Any]] = []
    roots: list[dict[str, Any]] = []
    numbered: dict[bytes, int] = {}

    def root(read: Read) -> dict[str, Any]:
        rendering = RootRendering.model_validate(
            {} if read.groupby is None else {"groupby": read.groupby}
        )
        # A read resolves `enrichment` to the version's columns (`frame_refs.record_options`),
        # which the comparison leaves out.
        options = {k: v for k, v in mint_options(rendering).items() if k != "enrichment"}
        record = {
            "dataset": {"spec_id": read.dataset_id, "content_version": read.version_id},
            "options": options,
        }
        key = rfc8785.dumps(record)
        if key not in numbered:
            numbered[key] = len(roots)
            roots.append(record)
        return {"root": numbered[key]}

    def walk(node: Call | Read) -> dict[str, Any]:
        if isinstance(node, Read):
            return root(node)
        verb = node.verb
        slots = {slot: walk(child) for slot, child in node.inputs.items()}
        first, *second = (by_dataset.get(_first_read(child), ()) for child in node.inputs.values())
        parameters = named(node.parameters, first, second[0] if second else first)
        if lift_relative_years(parameters, verb=verb):
            overlay = parameters[_ROLLING]
            for bound in _BOUNDS:
                if bound in parameters and parameters[bound] is None:
                    parameters[bound] = shift_period(_FILLED, overlay[bound]["offset"])
            for predicate in parameters.get("predicates") or ():
                if predicate["kind"] == "ordered_threshold" and predicate["value"] is None:
                    predicate["value"] = shift_period(_FILLED, predicate[_ROLLING]["offset"])
            rolling.append(overlay)
        return {"op_spec": {"verb": str(verb), "parameters": parameters}, "inputs": slots}

    def built(node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return dict(node)
        op_spec, slots = node["op_spec"], node["inputs"]
        spec = build_op_spec(
            {**op_spec["parameters"], **dict.fromkeys(slots, _SLOT_PAIR), "verb": op_spec["verb"]}
        )
        inputs = {slot: built(child) for slot, child in slots.items()}
        return {"op_spec": build_op_spec_preimage(spec), "inputs": inputs}

    planned = walk(plan.top)
    if rolling:
        root_columns = [framed.get(record["dataset"]["spec_id"], ()) for record in roots]
        populations = _tree_populations(planned, roots, root_columns)
        for overlay in rolling:
            overlay[_POPULATION] = populations
    tree = built(planned)
    if plan.anchors:
        tree[_ANCHOR_ROOTS] = [root(read) for read in plan.anchors]
    return {"tree": tree, "roots": roots}


def _tree_populations(
    tree: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    root_columns: Sequence[Sequence[str]],
) -> list[dict[str, Any]]:
    """The populations the runner fills a rolling overlay that states none with
    (`planning.fill_populations`): `anchor_populations` of `tree` over `roots`, each root's
    frame having `root_columns`.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a population the tree empties or leaves
            without a column it limits to a level, or a pairing that states no keys.
    """
    try:
        return anchor_populations(tree, roots, root_columns=root_columns)
    except (
        PopulationEmptyError,
        PopulationLevelColumnMissingError,
        PairingKeysUnstatedError,
    ) as exc:
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(detail=f"rolling.population: {exc}")
        ) from exc


def _first_read(node: Call | Read) -> str:
    while isinstance(node, Call):
        node = next(iter(node.inputs.values()))
    return node.dataset_id


def structural_proof(
    recipe: Mapping[str, Any],
    root_map: Mapping[str, MappedRoot],
    *,
    rules: IdentityRules,
) -> Proven | Held:
    """Check 1 of an `ops_` recipe's proof: the decompiled definition (`decompile`), each input
    re-pointed through `root_map` (a legacy root's `spec_id` to its version 2 dataset and
    lines) and canonicalised under `rules`, compiled again computes the stored recipe body
    `recipe`'s tree, compared by engine normal form as the module docstring describes.
    `Proven` gives the canonical definition, `Held` why it is not."""
    years = {old: mapped.year for old, mapped in root_map.items() if mapped.year is not None}
    legacy_lines = {old: mapped.lines for old, mapped in root_map.items()}
    decompiled = decompile(recipe, years=years, lines=legacy_lines)
    if isinstance(decompiled, Held):
        return decompiled
    tree = _with_one_year(_one_step_each(recipe, legacy_lines), years)
    roots = recipe["roots"]
    for index, record in enumerate(roots):
        if record["dataset"]["spec_id"] not in root_map:
            return Held(reason=HeldReason.ROOT_UNMAPPED, at=f"roots.{index}")
        options = canonical_options(record.get("options") or {}) or {}
        if (
            RootRendering.of_options(options).without_party_totals
            and not root_map[record["dataset"]["spec_id"]].without_party_totals
        ):
            return Held(
                reason=HeldReason.ROOT_RENDERING, at=f"roots.{index}.options.without_party_totals"
            )
    names = decompiled["inputs"]
    to = {old: mapped.dataset_id for old, mapped in root_map.items()}
    if len({to[spec_id] for spec_id in names.values()}) < len(names):
        return Held(reason=HeldReason.MAPPED_TOGETHER, at="inputs")
    repointed = {
        **decompiled,
        "inputs": {name: root_map[spec_id].dataset_id for name, spec_id in names.items()},
    }
    try:
        _, canonical = prepare_definition(repointed, rules=rules)
    except IdentityError:
        return Held(reason=HeldReason.DEFINITION_INVALID, at="definition")
    definition = json.loads(canonical)
    lines = tree_lines(
        definition["steps"], {name: root_map[spec_id].lines for name, spec_id in names.items()}
    )
    for index, step in enumerate(definition["steps"]):
        if step["op"] == "compare" and "by" in step and unpaired_keys(step, lines):
            # Route 5 stores no compare that leaves a key column out.
            return Held(reason=HeldReason.DEFINITION_INVALID, at=f"definition.steps.{index}")
    unread = "cv_" + "0" * 32
    try:
        compiled = compiled_recipe(
            definition,
            versions={
                name: InputVersion(dataset_id=root_map[spec_id].dataset_id, version_id=unread)
                for name, spec_id in names.items()
            },
            lines={name: root_map[spec_id].lines for name, spec_id in names.items()},
            columns={name: root_map[spec_id].columns for name, spec_id in names.items()},
            frame_columns={
                name: root_map[spec_id].frame_columns for name, spec_id in names.items()
            },
        )
    except (AnalysisRefused, LookupError, ValueError):
        return Held(reason=HeldReason.COMPILE_FAILED, at="definition")
    legacy_roots = [
        {**record, "dataset": {**record["dataset"], "spec_id": to[record["dataset"]["spec_id"]]}}
        for record in roots
    ]
    try:
        legacy_tree = _legacy_populations(
            tree,
            legacy_roots,
            to=to,
            root_columns=[root_map[record["dataset"]["spec_id"]].frame_columns for record in roots],
        )
    except (_Hold, AnalysisRefused) as exc:
        at = exc.held.at if isinstance(exc, _Hold) else "tree"
        return Held(reason=HeldReason.POPULATION, at=at)
    legacy = normal_form(legacy_tree, legacy_roots)
    candidate = normal_form(compiled["tree"], compiled["roots"])
    if _comparable(legacy, populations=False) != _comparable(candidate, populations=False):
        return Held(reason=HeldReason.STRUCTURE_DIFFERS, at="tree")
    if _comparable(legacy, populations=True) != _comparable(candidate, populations=True):
        return Held(reason=HeldReason.POPULATION, at="tree")
    return Proven(definition=definition)


def _legacy_populations(
    tree: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    *,
    to: Mapping[str, str],
    root_columns: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """The legacy `tree` with each rolling overlay's population naming the mapped datasets
    (`to`) in its canonical spelling, and an overlay that states none filled from the tree over
    the re-pointed `roots`, each root's frame having `root_columns`, as the runner fills it.

    Raises:
        _Hold: `population`, for a population naming a dataset `to` does not map, or one with
            no canonical spelling.
        AnalysisRefused: As `_tree_populations`.
    """
    unstated: list[dict[str, Any]] = []

    def walk(node: Mapping[str, Any], at: str) -> dict[str, Any]:
        if "root" in node:
            return dict(node)
        op_spec = dict(node["op_spec"])
        parameters = dict(op_spec["parameters"])
        if isinstance(overlay := parameters.get(_ROLLING), Mapping):
            overlay = dict(overlay)
            if _POPULATION in overlay:
                where = f"{at}.op_spec.parameters.{_ROLLING}.{_POPULATION}"
                repointed = _repointed_populations(overlay[_POPULATION], to, at=where)
                try:
                    overlay[_POPULATION] = canonical_populations(repointed)
                except (LookupError, TypeError, ValueError, AttributeError):
                    raise _Hold(HeldReason.POPULATION, where) from None
            else:
                unstated.append(overlay)
            parameters[_ROLLING] = overlay
        op_spec["parameters"] = parameters
        inputs = {
            slot: walk(child, f"{at}.inputs.{slot}") for slot, child in node["inputs"].items()
        }
        return {**node, "op_spec": op_spec, "inputs": inputs}

    walked = walk(tree, "tree")
    if unstated:
        populations = _tree_populations(walked, roots, root_columns)
        for overlay in unstated:
            overlay[_POPULATION] = populations
    return walked


def _repointed_populations(populations: object, to: Mapping[str, str], *, at: str) -> list[Any]:
    """`populations` with each flat population's `spec_id` mapped through `to`, pairings
    walked side by side.

    Raises:
        _Hold: `population`, for a list that is not one of populations, or a dataset `to`
            does not map.
    """
    if not isinstance(populations, list):
        raise _Hold(HeldReason.POPULATION, at)
    repointed: list[Any] = []
    for population in populations:
        if not isinstance(population, Mapping):
            raise _Hold(HeldReason.POPULATION, at)
        if _PAIR in population:
            sides = population[_PAIR]
            if not isinstance(sides, list):
                raise _Hold(HeldReason.POPULATION, at)
            pair = [_repointed_populations(side, to, at=at) for side in sides]
            repointed.append({**population, _PAIR: pair})
        elif (mapped := to.get(population.get("spec_id"))) is not None:
            repointed.append({**population, "spec_id": mapped})
        else:
            raise _Hold(HeldReason.POPULATION, at)
    return repointed


def _reads_one_period(parameters: Mapping[str, Any]) -> bool:
    """Whether the window of a rank with `parameters` is one period."""
    overlay = parameters.get(_ROLLING) or {}
    start, end = (overlay.get(bound) or parameters.get(bound) for bound in _BOUNDS)
    return start is not None and start == end


def _reads_one_value(parameters: Mapping[str, Any]) -> bool:
    """Whether the aggregation of a rank with `parameters` may be left unstated. A rank that
    states none refuses a line with two rows, so over no window it gives what the sum or the
    mean of a line's one value does, and over one year what any aggregation does. The
    decompiler writes a stated one as it is, so leaving it out here hides no other difference."""
    if parameters.get("per_period"):
        return False
    if all(parameters.get(bound) is None for bound in _BOUNDS) and not parameters.get(_ROLLING):
        return parameters.get("aggregation") in (None, "sum", "mean")
    return _reads_one_period(parameters)


_TOTAL = {"by": [TIME_PERIOD_COLUMN], "op": "sum"}


def _comparable(
    normal: Mapping[str, Any],
    *,
    populations: bool,
    summed: bool = False,
    added_by: frozenset[str] | None = None,
) -> dict[str, Any]:
    """The normal form `normal` without what the roots' data gives: a root rendering's `columns`
    and `enrichment`, its `without_party_totals`, which the mapped dataset's definition decides
    (`MappedRoot.without_party_totals`), and the order of `anchor_roots`. Each rolling `population`
    is kept in its canonical spelling with `populations`, and left out without.

    `summed` is whether the step over `normal` reads a root of several statistical variables as
    their sum with none stated (`runner.planning.plan_node`), as the build does
    (`StoredVersions`), so a root that states that sum (`_TOTAL`) is one that states none.
    `added_by` has the words an `aggregate` over `normal`, directly or through filters, adds its rows
    up by, and is `None` where none does. That sum adds up every other column a root keeps, so the
    root's `groupby` is compared without them."""
    if "verb" not in normal:
        rendering = stated_options(normal.get("rendering") or {})
        groupby = rendering.get("groupby") or {}
        if added_by is not None and groupby.get("op") == "sum" and not groupby.get("levels"):
            named = {*added_by, column_word(TIME_PERIOD_COLUMN)}
            kept = [column for column in groupby["by"] if column_word(column) in named]
            rendering["groupby"] = {**groupby, "by": kept}
        if summed and rendering.get("groupby") == _TOTAL:
            del rendering["groupby"]
        return {
            "spec_id": normal["spec_id"],
            "rendering": {
                key: value
                for key, value in rendering.items()
                if key not in ("columns", "enrichment", "without_party_totals")
            },
        }
    parameters = dict(normal["parameters"])
    if normal["verb"] != Verb.FILTER:
        summed, added_by = True, None
        if normal["verb"] == Verb.AGGREGATE and parameters["aggregation"] == "sum":
            left_out = (entry["column"] for entry in parameters.get(_LEAVE_OUT) or ())
            added_by = frozenset(map(column_word, (*parameters["group_by"], *left_out)))
    elif any(predicate["column"] == VALUE for predicate in parameters["predicates"]):
        summed, added_by = False, None
    elif added_by is not None:
        added_by |= {column_word(predicate["column"]) for predicate in parameters["predicates"]}
    if normal["verb"] == Verb.RANK and _reads_one_value(parameters):
        parameters.pop("aggregation", None)
    if isinstance(overlay := parameters.get(_ROLLING), Mapping):
        kept = {key: value for key, value in overlay.items() if key != _POPULATION}
        if populations:
            kept[_POPULATION] = canonical_populations(overlay.get(_POPULATION) or [])
        parameters[_ROLLING] = kept
    comparable = {
        **normal,
        "parameters": parameters,
        "inputs": {
            slot: _comparable(child, populations=populations, summed=summed, added_by=added_by)
            for slot, child in normal["inputs"].items()
        },
    }
    if anchors := normal.get(_ANCHOR_ROOTS):
        distinct = {
            rfc8785.dumps(_comparable(anchor, populations=populations, summed=True)): anchor
            for anchor in anchors
        }
        comparable[_ANCHOR_ROOTS] = [
            _comparable(distinct[key], populations=populations, summed=True)
            for key in sorted(distinct)
        ]
    return comparable


def classify(recipes: Iterable[Mapping[str, Any]], verdicts: Iterable[Verdict]) -> RecipeCounts:
    """The checkpoint's counts over referenced recipe bodies `recipes` and their
    `replay_verdict` outcomes `verdicts`, in the same order: how many are referenced, how many
    are `Replayable`, how many of those decompile, and the `Held` reasons of the rest."""
    referenced = replayable = decompiles = 0
    held: Counter[HeldReason] = Counter()
    for recipe, verdict in zip(recipes, verdicts, strict=True):
        referenced += 1
        if not isinstance(verdict, Replayable):
            continue
        replayable += 1
        outcome = decompile(recipe)
        if isinstance(outcome, Held):
            held[outcome.reason] += 1
        else:
            decompiles += 1
    return RecipeCounts(
        referenced=referenced, replayable=replayable, decompiles=decompiles, held=dict(held)
    )


__all__ = [
    "Held",
    "HeldReason",
    "MappedRoot",
    "Proven",
    "RecipeCounts",
    "classify",
    "compiled_recipe",
    "decompile",
    "structural_proof",
]
