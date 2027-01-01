"""The plan a derived definition's build computes: each step as one engine verb over its inputs'
lines.

A step two later steps read is a node under each. Relative periods count from one latest period over
the inputs that steps with a relative period read, so a definition and the same steps stored apart
count one year. The compiler raises `StepRefused` only for a step every build would refuse, whatever
the data, so `check_steps` lets route 5 store only a definition its build compiles.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_frame_grammar.rolling import shift_period
from pydantic import ValidationError

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import VALUE, Lines, engine_column
from dfo_analysis_engine.definition.periods import (
    PERIOD,
    bound_offset,
    relative_periods,
    years_operation,
)
from dfo_analysis_engine.definition.values import Use
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.spec.op_spec import OpSpecRequestAdapter, Verb
from dfo_analysis_engine.vocabulary.place_type import ATTRIBUTE_WORDS, type_column
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, Call, Read
from dfo_apis.datasets.analysis.runner.requests import SLOTS, LatestAsked
from dfo_apis.datasets.models.options import GroupbyOptions
from dfo_apis.stores.specs.definition import ROLES

_THRESHOLDS = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq", "!=": "ne"}
# A run names a computed input this way.
_SLOT_PAIR = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
_MEMBERS = {
    "window_start": "period",
    "window_end": "period",
    "rolling": "period",
    "limit": "limit",
    "aggregation": "operation",
    "per_period": "per_period",
    "partition_by": "partition_by",
    "allow_sparse_breakdowns": "allow_sparse",
    "leave_out": "leave_out",
    "predicates": "where",
    "group_by": "by",
    "join_keys": "by",
    "right_keys": "by",
    "on": "by",
    "numerator_by": "by",
    "denominator_by": "by",
}
# Stand-ins the compiler never reads: a recorded version and a start are known only once a build
# reads data.
_UNREAD_VERSION = "cv_" + "0" * 32
_UNREAD_START = "0000"


class StepRefused(AnalysisRefused):
    """The engine refusal every build of `step` meets. `member` is `None` for the step as a whole."""

    def __init__(self, refusal: Refusal, *, step: str, member: str | None) -> None:
        super().__init__(refusal)
        self.step = step
        self.member = member


@dataclass(frozen=True, slots=True)
class InputVersion:
    """The version of one input a derived build reads. `unchecked` says that its amounts were checked
    for a double count under earlier rules, and that no check under today's has ended yet."""

    dataset_id: str
    version_id: str
    unchecked: bool = False


def calculation_plan(
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    growth_from: Mapping[str, str] | None = None,
    period: str | None = None,
    counts_pairs: bool = False,
) -> CalculationPlan:
    """The plan over the input `versions`. `counts_pairs` says its latest period also reads the
    `partners` of `latest_asked`, as a build does.
    """
    builder = _Builder(
        definition=definition,
        versions=versions,
        lines=line_rules.tree_lines(definition["steps"], lines),
        growth_from=growth_from or {},
        period=period,
    )
    last = definition["steps"][-1]["as"]
    top = builder.node(last)
    assert isinstance(top, Call)
    anchors: tuple[Read, ...] = ()
    if builder.rolling and period is None:
        anchored = set().union(*(builder.upstream(name) for name in builder.rolling))
        if counts_pairs:
            anchored |= _partners(definition, builder.lines)
        anchors = tuple(builder.read(name, anchors=True) for name in sorted(anchored))
    return CalculationPlan(top, anchors)


def latest_asked(definition: Mapping[str, Any], *, lines: Mapping[str, Lines]) -> LatestAsked:
    ids = {
        name: value if isinstance(value, str) else value["dataset"]
        for name, value in definition["inputs"].items()
    }
    axes = {word: "place" if word == "place" else axis for axis, word in ROLES.items()}
    named: dict[str, frozenset[str]] = {}
    for name, dataset_id in ids.items():
        listed = frozenset(axes[word] for word in lines[name].named)
        named[dataset_id] = named.get(dataset_id, frozenset()) | listed
    partners = _partners(definition, line_rules.tree_lines(definition["steps"], lines))
    return LatestAsked(named=named, partners=frozenset(ids[name] for name in partners))


def _partners(definition: Mapping[str, Any], lines: Mapping[str, Lines]) -> set[str]:
    """The inputs a step matches, year by year, with a side counted from the latest period, with
    every step between keeping its years.
    """
    steps = {step["as"]: step for step in definition["steps"]}

    def under(name: str) -> list[Mapping[str, Any]]:
        if (step := steps.get(name)) is None:
            return []
        return [
            step,
            *(each for side in ("input", "of") if side in step for each in under(step[side])),
        ]

    def inputs(name: str) -> set[str]:
        return {
            step[side]
            for step in under(name)
            for side in ("input", "of")
            if side in step and step[side] not in steps
        } or {name}

    def keeps_years(step: Mapping[str, Any]) -> bool:
        if step["op"] == "filter":
            return step["where"]["column"] not in (PERIOD, VALUE)
        return step["op"] not in ("rank", "growth") and years_operation(step) is None

    def by_year(name: str) -> bool:
        return lines[name].kind != "span" and not lines[name].spans

    found: set[str] = set()
    for step in steps.values():
        if "of" not in step or not (by_year(step["input"]) and by_year(step["of"])):
            continue
        for one, other in ((step["input"], step["of"]), (step["of"], step["input"])):
            if any(map(relative_periods, under(one))) and all(map(keeps_years, under(other))):
                found |= inputs(other)
    return found


def check_steps(definition: Mapping[str, Any], *, lines: Mapping[str, Lines]) -> None:
    """Raises:
    StepRefused: A step that every build would refuse.
    """
    versions = {
        name: InputVersion(
            dataset_id=value if isinstance(value, str) else value["dataset"],
            version_id=_UNREAD_VERSION if isinstance(value, str) else value["version"],
        )
        for name, value in definition["inputs"].items()
    }
    calculation_plan(
        definition,
        versions=versions,
        lines=lines,
        growth_from=dict.fromkeys((name for name, *_ in growth_inputs(definition)), _UNREAD_START),
    )
    for step in definition["steps"]:
        if step["op"] == "join":
            _check_join(step)


def refuse_added_wholes(definition: Mapping[str, Any], *, lines: Mapping[str, Lines]) -> None:
    """A step that may not use ratios, or adds their years, is left to the run.

    Raises:
        AnalysisRefused: `composed_unit_sum_unsupported`, at the first step adding ratios of
            different wholes.
    """
    over = line_rules.tree_lines(definition["steps"], lines)
    for step in definition["steps"]:
        sides = [side for side in ("input", "of") if side in step]
        if any(line_rules.barred(step, side, over) == {Use.ADD_WHOLES} for side in sides):
            verb = verb_of(step)
            raise AnalysisRefused(
                Refusal.ratios_of_several_wholes(verb=verb),
                verb=verb,
                path=path_to(definition, step["as"]),
            )


def input_read(
    definition: Mapping[str, Any],
    name: str,
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
) -> Read:
    builder = _Builder(
        definition=definition,
        versions=versions,
        lines=line_rules.tree_lines(definition["steps"], lines),
        growth_from={},
        period=None,
    )
    return builder.read(name)


def subtree_plan(
    definition: Mapping[str, Any],
    name: str,
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    period: str | None = None,
) -> CalculationPlan | None:
    """`None` when `name` is an input, which is read as it is."""
    if name in definition["inputs"]:
        return None
    steps = definition["steps"]
    upto = next(index for index, step in enumerate(steps) if step["as"] == name)
    return calculation_plan(
        {**definition, "steps": steps[: upto + 1]},
        versions=versions,
        lines=lines,
        period=period,
        counts_pairs=True,
    )


@dataclass(kw_only=True)
class _Builder:
    definition: Mapping[str, Any]
    versions: Mapping[str, InputVersion]
    lines: Mapping[str, Lines]
    growth_from: Mapping[str, str]
    period: str | None
    rolling: set[str] = field(default_factory=set)

    @property
    def steps(self) -> dict[str, Mapping[str, Any]]:
        return {step["as"]: step for step in self.definition["steps"]}

    def read(
        self,
        name: str,
        *,
        levels: Mapping[str, int] | None = None,
        codes: frozenset[str] = frozenset(),
        anchors: bool = False,
        one_variable: bool = False,
    ) -> Read:
        """A derived input is read as computed, but for the root that `anchors` a latest period,
        which drops the columns a step under it broke a base down by.
        """
        version = self.versions[name]
        groupby: dict[str, Any] | None = None
        lines = self.lines[name]
        kept = set(lines.slots) | set(levels or {}) | codes
        if not lines.base:
            kept -= lines.broken_down
        if kept if lines.base else anchors and lines.broken_down:
            groupby = {"by": sorted({TIME_PERIOD_COLUMN, *kept}), "op": "sum"}
            if levels:
                groupby["levels"] = dict(levels)
            groupby = GroupbyOptions.model_validate(groupby).model_dump(exclude_none=True)
        return Read(
            version.dataset_id,
            version.version_id,
            groupby=groupby,
            one_variable=one_variable and groupby is None,
        )

    def node(
        self,
        name: str,
        *,
        levels: Mapping[str, int] | None = None,
        codes: frozenset[str] = frozenset(),
        one_variable: bool = False,
    ) -> Call | Read:
        if name in self.definition["inputs"]:
            return self.read(name, levels=levels, codes=codes, one_variable=one_variable)
        step = self.steps[name]
        source = self.lines[step["input"]]
        match step["op"]:
            case "rank":
                return self._step("rank", self._rank(step, source), step["input"], step=name)
            case "aggregate":
                return self._aggregate(step)
            case "share":
                return self._share(step)
            case "growth":
                return self._step("growth", self._growth(step, source), step["input"], step=name)
            case "compare":
                on = self._pairs(step, line_rules.compare_pairs(step, self.lines))
                arguments: dict[str, Any] = {}
                if on:
                    arguments["on"] = on if _renames(on) else sorted(on)
                return self._step(verb_of(step), arguments, step["input"], step["of"], step=name)
            case "join":
                keys = self._pairs(step, line_rules.pairs_of(step["by"]))
                arguments = {"join_keys": sorted(keys)}
                if _renames(keys):
                    arguments["right_keys"] = keys
                return self._step("join", arguments, step["input"], step["of"], step=name)
            case "filter":
                return self._step(
                    "filter",
                    {"predicates": [self._predicate(step, source)]},
                    step["input"],
                    step=name,
                    one_variable=one_variable and step["where"]["column"] != VALUE,
                )
        raise ValueError(f"unknown op {step['op']!r}")

    def _step(
        self,
        verb: str,
        arguments: Mapping[str, Any],
        data: str,
        other: str | None = None,
        *,
        step: str,
        one_variable: bool = True,
    ) -> Call:
        _check_arguments(verb, arguments, step=step)
        sides = [self.node(side, one_variable=one_variable) for side in (data, other) if side]
        slots = [slot for slot in SLOTS[verb] if slot is not None]
        return Call(Verb(verb), dict(arguments), dict(zip(slots, sides, strict=True)))

    def _column(self, word: str, lines: Lines) -> str:
        return engine_column(word, slots=lines.slots)

    def _pairs(self, step: Mapping[str, Any], pairs: Mapping[str, str]) -> dict[str, str]:
        source, of = self.lines[step["input"]], self.lines[step["of"]]
        return {self._column(key, source): self._column(pairs[key], of) for key in sorted(pairs)}

    def _members(self, lines: Lines) -> list[str]:
        return sorted(self._column(word, lines) for word in lines.names)

    def upstream(self, name: str) -> set[str]:
        if name in self.definition["inputs"]:
            return {name}
        step = self.steps[name]
        return set().union(*(self.upstream(step[side]) for side in ("input", "of") if side in step))

    def _bound(self, bound: object, *, step: str) -> object:
        offset = bound_offset(bound)
        if offset is None:
            return str(bound)
        if self.period is not None:
            return shift_period(self.period, offset)
        self.rolling.add(step)
        return {"anchor": "latest", "offset": offset}

    def _rank(self, step: Mapping[str, Any], source: Lines) -> dict[str, Any]:
        within = sorted(self._column(word, source) for word in step.get("partition_by", ()))
        arguments: dict[str, Any] = {
            "rank_by": [column for column in self._members(source) if column not in within],
            "ascending": step["order"] == "asc",
        }
        if step["limit"] != "all":
            arguments["limit"] = step["limit"]
        if within:
            arguments["partition_by"] = within
        if step.get("allow_sparse"):
            arguments["allow_sparse_breakdowns"] = True
        period = step["period"]
        if source.kind == "span":
            return arguments
        if step.get("per_period"):
            arguments["per_period"] = True
        if (operation := years_operation(step)) is not None:
            arguments["aggregation"] = operation
        if period == "all":
            return arguments
        start = end = period
        if isinstance(period, dict) and "last" in period:
            start, end = {"latest": 1 - period["last"]}, "latest"
        elif isinstance(period, dict) and "from" in period:
            start, end = period["from"], period["to"]
        arguments["window_start"] = self._bound(start, step=step["as"])
        arguments["window_end"] = self._bound(end, step=step["as"])
        return arguments

    def _growth(self, step: Mapping[str, Any], source: Lines) -> dict[str, Any]:
        period = step["period"]
        start = period.get("from")
        return {
            "entity_by": self._members(source),
            "change": "absolute" if step["operation"] == "difference" else "relative",
            "window_start": (
                self._bound(start, step=step["as"])
                if start is not None
                else self.growth_from[step["as"]]
            ),
            "window_end": self._bound(period["to"], step=step["as"]),
        }

    def _aggregate(self, step: Mapping[str, Any]) -> Call:
        source = self.lines[step["input"]]
        levels = _levels(step)
        words = line_rules.by_words(step)
        named = {*words, *line_rules.left_out_words(step)}
        codes = source.codes & named if source.base else frozenset[str]()
        slots = source.slots | codes | levels.keys()
        columns = [engine_column(word, slots=slots) for word in words]
        kept = {TIME_PERIOD_COLUMN} if years_operation(step) is None else set()
        arguments: dict[str, Any] = {
            "group_by": sorted({*columns} | kept),
            "aggregation": step["operation"],
        }
        if step.get("allow_sparse"):
            arguments["allow_sparse_breakdowns"] = True
        if "leave_out" in step:
            arguments["leave_out"] = [
                {
                    "column": engine_column(entry["column"], slots=slots),
                    "values": [value.removeprefix("dcid:") for value in entry["values"]],
                }
                for entry in step["leave_out"]
            ]
        _check_arguments("aggregate", arguments, step=step["as"])
        read = self.node(step["input"], levels=levels or None, codes=codes, one_variable=True)
        return Call(Verb.AGGREGATE, arguments, {SLOTS["aggregate"][0]: read})

    def _share(self, step: Mapping[str, Any]) -> Call:
        arguments: dict[str, Any] = {}
        if pairs := line_rules.pairs_of(step.get("by")):
            keys = self._pairs(step, pairs)
            arguments["numerator_by"] = sorted(keys)
            if step["match"] == "keyed":
                arguments["denominator_by"] = keys
        return self._step(verb_of(step), arguments, step["input"], step["of"], step=step["as"])

    def _predicate(self, step: Mapping[str, Any], source: Lines) -> dict[str, Any]:
        where = step["where"]
        column = self._column(where["column"], source)
        if "in" in where:
            return {"kind": "category_match", "column": column, "values": list(where["in"])}
        if "place_level" in where:
            if where["column"] not in line_rules.PARTY_WORDS:
                raise StepRefused(
                    Refusal.filter_predicate_type_mismatch(
                        column=column, predicate_kind="place_level", actual_type="no place or party"
                    ),
                    step=step["as"],
                    member="where",
                )
            return {
                "kind": "place_level",
                "column": type_column(column),
                "level": where["place_level"],
                **({"strict": True} if where.get("strict") else {}),
            }
        value = where["value"]
        if where["column"] == PERIOD and bound_offset(value) is not None:
            value = self._bound(value, step=step["as"])
        if where["column"] not in (PERIOD, VALUE):
            raise StepRefused(
                Refusal.filter_predicate_type_mismatch(
                    column=column, predicate_kind="ordered_threshold", actual_type="str"
                ),
                step=step["as"],
                member="where",
            )
        if where["column"] == VALUE and not isinstance(value, int | float):
            raise StepRefused(
                Refusal.filter_predicate_type_mismatch(
                    column=VALUE, predicate_kind="ordered_threshold", actual_type="number"
                ),
                step=step["as"],
                member="where",
            )
        if where["column"] == PERIOD and isinstance(value, int | float):
            # A number names the year of its whole part, so a stored `2018.5` builds as 2018.
            value = str(int(value))
        return {
            "kind": "ordered_threshold",
            "column": column,
            "op": _THRESHOLDS[where["comparison"]],
            "value": value,
        }


def _renames(pairs: Mapping[str, str]) -> bool:
    return any(left != right for left, right in pairs.items())


def _check_join(step: Mapping[str, Any]) -> None:
    if step["of"] == step["input"]:
        raise StepRefused(
            Refusal.op_spec_invalid(detail="a join matches two different inputs or steps"),
            step=step["as"],
            member="of",
        )


def _check_arguments(verb: str, arguments: Mapping[str, Any], *, step: str) -> None:
    slots = [slot for slot in SLOTS[verb] if slot is not None]
    try:
        OpSpecRequestAdapter.validate_python(
            {**arguments, **dict.fromkeys(slots, _SLOT_PAIR), "verb": verb}
        )
    except ValidationError as exc:
        error = exc.errors()[0]
        # The first part of the location is the verb the discriminated union chose.
        place = ".".join(str(part) for part in error["loc"][1:])
        parameter = str(error["loc"][1]) if len(error["loc"]) > 1 else ""
        raise StepRefused(
            Refusal.op_spec_invalid(detail=f"{place}: {error['msg']}" if place else error["msg"]),
            step=step,
            member=_MEMBERS.get(parameter),
        ) from None


def step_at(definition: Mapping[str, Any], path: Sequence[str]) -> Mapping[str, Any] | None:
    """`path` is the engine slots from the last step down (`AnalysisRefused.path`)."""
    steps = {step["as"]: step for step in definition["steps"]}
    step = definition["steps"][-1]
    for slot in path:
        if (step := steps.get(step.get(side_of(step, slot), ""))) is None:
            return None
    return step


def side_of(step: Mapping[str, Any], slot: str) -> str:
    return "input" if slot == SLOTS[verb_of(step)][0] else "of"


def step_names(definition: Mapping[str, Any], tree: Mapping[str, Any]) -> list[str]:
    """A step read twice is a node under each reader."""

    def walk(node: Mapping[str, Any], path: tuple[str, ...]) -> Iterator[str]:
        if "root" in node:
            return
        step = step_at(definition, path)
        assert step is not None
        yield step["as"]
        for slot, child in node["inputs"].items():
            yield from walk(child, (*path, slot))

    return list(walk(tree, ()))


def path_to(definition: Mapping[str, Any], name: str) -> tuple[str, ...] | None:
    steps = {step["as"]: step for step in definition["steps"]}

    def below(step: Mapping[str, Any]) -> tuple[str, ...] | None:
        if step["as"] == name:
            return ()
        for side, slot in zip(("input", "of"), SLOTS[verb_of(step)], strict=True):
            child = steps.get(step.get(side, ""))
            if child is not None and slot is not None and (rest := below(child)) is not None:
                return (slot, *rest)
        return None

    return below(definition["steps"][-1])


def takes_from_a_difference(steps: Sequence[Mapping[str, Any]]) -> bool:
    """An amount can then be taken away twice or added back."""
    differs: set[str] = set()
    for step in steps:
        above = {step.get("input"), step.get("of")} & differs
        if above and step["op"] == "compare" and is_difference(step):
            return True
        if above or is_difference(step):
            differs.add(step["as"])
    return False


def is_difference(step: Mapping[str, Any]) -> bool:
    return step["op"] in ("compare", "growth") and step["operation"] == "difference"


def reads_two_roots(definition: Mapping[str, Any]) -> bool:
    """The definition does not tell a column its input leaves out from one it keeps, so an
    `aggregate` by a kept one counts too.
    """
    read = {
        (step[side], tuple(sorted(_levels(step).items())), _code_words(step))
        for step in definition["steps"]
        for side in ("input", "of")
        if step.get(side) in definition["inputs"]
    }
    return len(read) > 1


def _levels(step: Mapping[str, Any]) -> dict[str, int]:
    if step["op"] != "aggregate":
        return {}
    return {item["role"]: item["level"] for item in step["by"] if line_rules.is_level(item)}


def one_variable_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """A `filter` keeps each variable's rows, and a `compare` takes one for each member and period."""
    others = {step["op"] for step in definition["steps"]} - {"filter", "compare"}
    return _datasets(definition, _read_through_filters(definition, others))


def value_filtered_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """The rows a `filter` on `value` keeps are not those of a sum over the variables."""
    return _datasets(definition, _read_by_value(definition))


def _read_by_value(definition: Mapping[str, Any]) -> set[str]:
    values = [
        step
        for step in definition["steps"]
        if step["op"] == "filter" and step["where"]["column"] == VALUE
    ]
    return _read_through_filters(definition, (), of=values)


def compared_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """An input a `filter` on `value` reads is left out, since its variables' rows are not those of
    their sum.
    """
    chosen = _read_by_value(definition)
    read = _datasets(definition, _read_through_filters(definition, {"compare"}) - chosen)
    return read - one_variable_inputs(definition)


def place_level_columns(definition: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(
        step["where"]["column"]
        for step in definition["steps"]
        if step["op"] == "filter" and "place_level" in step["where"]
    )


def level_columns_read(
    definition: Mapping[str, Any], lines: Mapping[str, Lines] | None = None
) -> dict[str, frozenset[str]]:
    """A share or comparison's members are those of its `input`, so its `of` is not followed."""
    return _columns_followed(
        definition,
        [
            (step["input"], step["where"]["column"])
            for step in definition["steps"]
            if step["op"] == "filter" and "place_level" in step["where"]
        ],
        has=lambda name, column: lines is None or column in lines[name].names,
    )


def attributes_read(
    definition: Mapping[str, Any], lines: Mapping[str, Lines] | None = None
) -> dict[str, frozenset[str]]:
    named = [
        (step["input"], word)
        for step in definition["steps"]
        for word in (
            line_rules.by_words(step)
            if step["op"] == "aggregate"
            else [step["where"]["column"]]
            if step["op"] == "filter"
            else []
        )
        if word in ATTRIBUTE_WORDS
    ]
    return _columns_followed(
        definition,
        named,
        has=lambda name, word: lines is None or word in lines[name].attributes | lines[name].names,
    )


def _columns_followed(
    definition: Mapping[str, Any],
    named: Sequence[tuple[str, str]],
    *,
    has: Callable[[str, str], bool],
) -> dict[str, frozenset[str]]:
    steps = {step["as"]: step for step in definition["steps"]}
    found: dict[str, set[str]] = {}

    def follow(name: str, column: str) -> None:
        if (step := steps.get(name)) is not None:
            follow(step["input"], column)
            if step["op"] == "join":
                follow(step["of"], column)
        elif has(name, column):
            value = definition["inputs"][name]
            dataset_id = value["dataset"] if isinstance(value, Mapping) else value
            found.setdefault(dataset_id, set()).add(column)

    for name, column in named:
        follow(name, column)
    return {dataset_id: frozenset(columns) for dataset_id, columns in found.items()}


def kept_by_filters(
    definition: Mapping[str, Any],
) -> dict[str, tuple[tuple[Mapping[str, Any], ...], ...]]:
    """The predicates of each way a dataset is read through `filter`s. A dataset read whole is left
    out. A filter on `value`, a code or a latest-relative period leaves every row, as it is
    unknown before the rows are summed.
    """
    ways: dict[str, list[tuple[Mapping[str, Any], ...]]] = {}

    def follow(name: str, dataset_id: str, passed: tuple[Mapping[str, Any], ...]) -> None:
        above = [
            step for step in definition["steps"] if name in (step.get("input"), step.get("of"))
        ]
        for step in above:
            if step["op"] != "filter":
                ways[dataset_id].append(passed)
                continue
            where = step["where"]
            known = where["column"] in {PERIOD, *line_rules.PARTY_WORDS} and (
                "value" not in where or bound_offset(where["value"]) is None
            )
            follow(step["as"], dataset_id, (*passed, _literal(where)) if known else passed)
        if not above:
            ways[dataset_id].append(passed)

    for name, value in definition["inputs"].items():
        dataset_id = value["dataset"] if isinstance(value, Mapping) else value
        ways.setdefault(dataset_id, [])
        follow(name, dataset_id, ())
    return {dataset_id: tuple(found) for dataset_id, found in ways.items() if all(found)}


def _literal(where: Mapping[str, Any]) -> dict[str, Any]:
    column = engine_column(where["column"])
    if "in" in where:
        return {"kind": "category_match", "column": column, "values": list(where["in"])}
    if "place_level" in where:
        return {"kind": "place_level", "column": column, "level": where["place_level"]}
    value = where["value"]
    return {
        "kind": "ordered_threshold",
        "column": column,
        "op": _THRESHOLDS[where["comparison"]],
        "value": str(int(value)) if isinstance(value, int | float) else value,
    }


def _read_through_filters(
    definition: Mapping[str, Any], ops: Collection[str], *, of: Sequence[Mapping[str, Any]] = ()
) -> set[str]:
    read: set[str] = set()
    for step in reversed(definition["steps"]):
        if step["op"] in ops or step in of or (step["op"] == "filter" and step["as"] in read):
            read |= {step[side] for side in ("input", "of") if side in step}
    return read


def _datasets(definition: Mapping[str, Any], names: Collection[str]) -> frozenset[str]:
    return frozenset(
        value["dataset"] if isinstance(value, Mapping) else value
        for name, value in definition["inputs"].items()
        if name in names
    )


def _code_words(step: Mapping[str, Any]) -> frozenset[str]:
    if step["op"] != "aggregate":
        return frozenset()
    words = {*line_rules.by_words(step), *line_rules.left_out_words(step)}
    return frozenset(words).difference(line_rules.PARTY_WORDS, ATTRIBUTE_WORDS)


def steps_running(definition: Mapping[str, Any], verb: str) -> list[str]:
    return [step["as"] for step in definition["steps"] if verb_of(step) == verb]


def verb_of(step: Mapping[str, Any]) -> str:
    match step["op"]:
        case "share":
            return "quotient_of" if step["operation"] == "quotient" else "share_of"
        case "compare":
            return "sum_of" if step["operation"] == "sum" else "compare"
        case op:
            return str(op)


def growth_inputs(definition: Mapping[str, Any]) -> Sequence[tuple[str, str, Any]]:
    return [
        (step["as"], step["input"], step["period"]["to"])
        for step in definition["steps"]
        if step["op"] == "growth" and "from" not in step["period"]
    ]


__all__ = [
    "InputVersion",
    "StepRefused",
    "attributes_read",
    "calculation_plan",
    "check_steps",
    "growth_inputs",
    "input_read",
    "is_difference",
    "kept_by_filters",
    "level_columns_read",
    "path_to",
    "place_level_columns",
    "reads_two_roots",
    "refuse_added_wholes",
    "step_at",
    "step_names",
    "steps_running",
    "subtree_plan",
    "takes_from_a_difference",
    "verb_of",
]
