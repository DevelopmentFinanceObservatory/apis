"""The plan a derived definition's build computes: each step as one engine verb
over its inputs' lines (`lines`).

`calculation_plan` expands the steps from the last one down, so a step two later steps read is a
node under each, and every input is a dataset root at the version the build recorded for it,
its `groupby` stated by the build. A base input whose lines keep slot properties is read
summed over every other statistical variable axis, keeping those slots as `stat_var_<slot>`
columns. An `aggregate` by a role at a level reads its input rolled up to that level
(`{"by", "levels", "op": "sum"}`), and one by a code column its base input leaves out
(`Lines.codes`), or that leaves codes of one out, reads it summed by that column too. Any other input states no `groupby`, and the
build sums one with several statistical variables to one amount for each party and period under
every step but a `filter` (`one_variable_inputs`, `compared_inputs`).

The steps become these verbs, every column named in the engine's words (`engine_column`):

- `rank`: `rank` by the input's role columns outside `partition_by`, `ascending` for
  `order: "asc"`, with `limit`, and with none for `"all"`. `latest` and `{"latest": -k}` read
  one period, a year that year, `{"last": n}` the n periods to the latest, `{"from", "to"}`
  the periods of that span, and `"all"` every period, with no window. The values of several
  periods become one per line by `operation`, or rank apart with `per_period`, whose values
  are positions where there is no limit. Over a span (`Lines.kind`), whose lines each have
  one row, it reads every row with no window, so each line ranks by its span's value. Every
  member tied at the limit stays.
- `aggregate`: `aggregate` grouped by the `by` columns and `time_period`, by `operation`, and
  by the `by` columns alone for `period: "all"`. A role at a level groups by the
  `stat_var_<role>` column its rolled-up root keeps.
  Its `leave_out` has the names alone, and the run fills what each covers (`runner.covering`).
- `allow_sparse` on either is `allow_sparse_breakdowns`, which in a derived build takes the whole
  coverage floor from an `aggregate`. A `rank` has none there, and no step counts a code column
  as coverage (`dfo_analysis_engine.run.policy.Policy`).
- `share`: `share_of`, or `quotient_of` for `operation: "quotient"`, keyed on `by` per the
  step's `match`: `keyed` pairs each column on both sides, `pooled` divides by the total of `of`.
- `growth`: `growth` per member of the input's role columns, `change` `absolute` for
  `difference`, from `from` to `to`. A `growth` that states no `from` starts at the period
  `growth_from` gives it.
- `compare`: `compare` (`input` less `of`), or `sum_of` for `operation: "sum"`, on the columns
  of `by`, else the key columns both sides share (`lines.compare_pairs`).
- `join`: `join` on `by`.
- `filter`: `category_match` for `in`, `place_level` on the type column of a party or place for
  `place_level`, `ordered_threshold` for a comparison, a whole number compared with `period` sent
  as the year it names, and a value counted from the latest period as a relative period.

A relative period counts from one latest period over every input a step with a relative period
reads, directly or through the steps under it (`CalculationPlan.anchors`), as a `RelativeYear` the runner
fills, unless `period` gives the latest period a version recorded, which a rebuild reads under,
when each is that period moved by its offset. Those inputs are the roots the engine counts a
rolling population over (`dfo_analysis_engine.spec.rolling.rolling_roots`). Where a step matches
two of them by columns, the engine counts each pair once, with the periods both sides have
(`dfo_analysis_engine.spec.rolling.anchor_populations`). An input read
beside such a step, such as a span joined to a `growth` of an annual input, has no period the
anchor counts and stays out of it. An input that a step matches, year by year, with a side counted
from the latest period does count (`latest_asked`), so the period is one the pairs have. Where no
period is, it counts from the side with the relative period alone. Places and parties a reader names
(`Lines.named`) are counted in the newest period every one of them has, where one is. Each is counted without the code columns an `aggregate` over it
names (`codes`), and without those a derived input was broken down by (`Lines.broken_down`), so a
definition and the same steps stored apart count one year where the stored steps keep every line
beside those codes. A stored `filter`, `rank` or sum over a party counts its latest year over the
rows it has, which can be another year than over the rows of its input. A code with no row in a year is one with
no amount, so the lines of a breakdown do not decide the latest year, and its total does.

The compiler refuses a step whose every build the engine would refuse, whatever the data, by
raising `StepRefused` with an engine refusal. Each verb's arguments must parse as the engine's
op-spec request (`dfo_analysis_engine.spec.op_spec.OpSpecRequest`), so a period offset past
`MIN_ROLLING_OFFSET` or a threshold string past the engine's length refuses `op_spec_invalid`.
A `filter` comparison reads an ordered column, since the engine orders no role column's codes:
a role column, or `value` against text, refuses `filter_predicate_type_mismatch`, and so does a
`place_level` of a column that is no party or place. `period` is
compared with a period string or a number, which names the year of its whole part, so `2018.5`
compares as 2018, which the engine computes, so route 5 stores it.

`check_steps` runs the compiler over a definition with no version read, so route 5 stores only
a definition its build compiles. It also refuses a `join` of a step or input with itself
(`op_spec_invalid`), which every build refuses. A `join` whose sides are keyed by a column
beyond `by` compiles: the engine's `join` refuses it (`role_ambiguous`) only where that column
holds two members with data in one period, which repeats a `by` member, so it is a refusal of
the build that meets such data.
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
# The frame pair each slot of an op-spec names while its arguments are checked, as a run names
# a computed input.
_SLOT_PAIR = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
# The step member each op-spec parameter comes from, which a refusal of it points at.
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
# The version and `growth` start `check_steps` compiles a definition under, which it never
# reads: an input's recorded version and a start are known only once a build reads data.
_UNREAD_VERSION = "cv_" + "0" * 32
_UNREAD_START = "0000"


class StepRefused(AnalysisRefused):
    """The engine refusal (`refusal`) every build of the step named `step` meets, whatever its
    inputs hold, about the step's `member`, `None` for the step as a whole."""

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
    """The plan that computes the canonical derived `definition` over the input `versions`,
    whose lines are `lines` by input name, as the module docstring describes. `counts_pairs` says
    that its latest period reads the `partners` of `latest_asked` too, as a build does."""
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
    """How the canonical derived `definition`, whose inputs' lines are `lines`, asks for its latest
    period."""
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
    """The inputs of `definition` that a step matches, year by year, with a side that counts a
    period from the latest one, and that no such period is stated over. Every step between such an
    input and that step keeps its years. `lines` are those of every input and step by name."""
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
    """Compile the canonical derived `definition`, whose inputs' lines are `lines`, as its
    build does, reading no version: each fixed input at the version it names, each live one
    and each `growth` start at a stand-in the compiler never reads.

    Raises:
        StepRefused: as the module docstring lists.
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
    """Refuse a step of the canonical derived `definition` that adds ratios of different wholes, where
    `lines` are those of the versions it reads (`StoredInputs.lines`), which say so of the ratios that
    a publisher states too. A step that uses ratios as none may be used, or adds their years, is left
    to the run.

    Raises:
        AnalysisRefused: `composed_unit_sum_unsupported`, at the first such step.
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
    """The input `name` of `definition` as its build reads it."""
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
    """The plan computing the step `name` of `definition` alone, for a reading of its rows
    before the whole tree is computed. `None` when `name` is an input, which is read as it is."""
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
    # The steps with a relative period, which the engine computes as rolling op-specs.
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
        """The input `name` as it is read, summed where it has a `groupby`. `codes` are the columns it
        leaves out that the step over it names. A derived input is read as it was computed, its
        code columns included, but for the root that `anchors` a latest period, which has none of
        the columns that a step under it broke a base down by (`Lines.broken_down`)."""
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
        """The engine's columns of `pairs`, columns of the step's `input` by those of its `of`."""
        source, of = self.lines[step["input"]], self.lines[step["of"]]
        return {self._column(key, source): self._column(pairs[key], of) for key in sorted(pairs)}

    def _members(self, lines: Lines) -> list[str]:
        """The engine columns of every role column of `lines`, which name each member."""
        return sorted(self._column(word, lines) for word in lines.names)

    def upstream(self, name: str) -> set[str]:
        """The inputs the step or input `name` reads, directly or through the steps under it."""
        if name in self.definition["inputs"]:
            return {name}
        step = self.steps[name]
        return set().union(*(self.upstream(step[side]) for side in ("input", "of") if side in step))

    def _bound(self, bound: object, *, step: str) -> object:
        """A period or bound of the step `step` as the engine reads it."""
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
    """Whether one of `pairs` names two columns."""
    return any(left != right for left, right in pairs.items())


def _check_join(step: Mapping[str, Any]) -> None:
    """Refuse a `join` of a step or input with itself."""
    if step["of"] == step["input"]:
        raise StepRefused(
            Refusal.op_spec_invalid(detail="a join matches two different inputs or steps"),
            step=step["as"],
            member="of",
        )


def _check_arguments(verb: str, arguments: Mapping[str, Any], *, step: str) -> None:
    """Refuse `arguments` of the step `step` that the engine's op-spec request for `verb` does
    not parse, each slot naming a stand-in pair."""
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
    """The step of `definition` at `path`, the engine slots from its last step down
    (`AnalysisRefused.path`), `None` where no step is there."""
    steps = {step["as"]: step for step in definition["steps"]}
    step = definition["steps"][-1]
    for slot in path:
        if (step := steps.get(step.get(side_of(step, slot), ""))) is None:
            return None
    return step


def side_of(step: Mapping[str, Any], slot: str) -> str:
    """The member of `step` that names what its verb reads in the engine's `slot`."""
    return "input" if slot == SLOTS[verb_of(step)][0] else "of"


def step_names(definition: Mapping[str, Any], tree: Mapping[str, Any]) -> list[str]:
    """The step of `definition` each derived node of the evaluated `tree` computes, by the node's
    index (`run.evaluate.EvaluatedStep.node`). A step read twice is a node under each reader."""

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
    """The path of the step `name`, as `step_at` reads it, `None` where the last step does not
    read it."""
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
    """Whether one of `steps` takes a difference or a growth away, or takes from one, so that an
    amount can be taken away twice or added back."""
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
    """Whether the steps of `definition` read two roots: two inputs, or one summed two ways, as an
    `aggregate` by a role at a level, or by a code column its input leaves out, reads it beside a
    step that reads it plain. The definition alone does not tell a column its input leaves out from
    one it keeps, so an `aggregate` by a kept one counts too."""
    read = {
        (step[side], tuple(sorted(_levels(step).items())), _code_words(step))
        for step in definition["steps"]
        for side in ("input", "of")
        if step.get(side) in definition["inputs"]
    }
    return len(read) > 1


def _levels(step: Mapping[str, Any]) -> dict[str, int]:
    """The level of each role an `aggregate` sums up to one."""
    if step["op"] != "aggregate":
        return {}
    return {item["role"]: item["level"] for item in step["by"] if line_rules.is_level(item)}


def one_variable_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """The datasets of the inputs of `definition` that a step taking one statistical variable reads,
    directly or through `filter` steps. A `filter` takes several and keeps the rows of each, and a
    `compare` one for each member and period (`compared_inputs`)."""
    others = {step["op"] for step in definition["steps"]} - {"filter", "compare"}
    return _datasets(definition, _read_through_filters(definition, others))


def value_filtered_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """The datasets of the inputs of `definition` that a `filter` on `value` reads, directly or
    through other `filter` steps. The rows it keeps are not those of a sum over the variables."""
    return _datasets(definition, _read_by_value(definition))


def _read_by_value(definition: Mapping[str, Any]) -> set[str]:
    values = [
        step
        for step in definition["steps"]
        if step["op"] == "filter" and step["where"]["column"] == VALUE
    ]
    return _read_through_filters(definition, (), of=values)


def compared_inputs(definition: Mapping[str, Any]) -> frozenset[str]:
    """The datasets of the inputs of `definition` that a `compare` reads, directly or through `filter`
    steps, and no step of `one_variable_inputs` does. An input a `filter` on `value` reads is left
    out, since the rows of its variables are not those of their sum."""
    chosen = _read_by_value(definition)
    read = _datasets(definition, _read_through_filters(definition, {"compare"}) - chosen)
    return read - one_variable_inputs(definition)


def place_level_columns(definition: Mapping[str, Any]) -> frozenset[str]:
    """The columns, `place` or a party, that a `filter` of `definition` keeps one level of."""
    return frozenset(
        step["where"]["column"]
        for step in definition["steps"]
        if step["op"] == "filter" and "place_level" in step["where"]
    )


def level_columns_read(
    definition: Mapping[str, Any], lines: Mapping[str, Lines] | None = None
) -> dict[str, frozenset[str]]:
    """The columns of each dataset `definition` reads whose places a `filter` keeps one level of,
    directly or through the steps under it. The members of a share or a comparison are those of its
    `input`, so its `of` is not among them. `lines` are those of each input, where they are known,
    and leave out a column the input lacks."""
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
    """The class and type columns (`ATTRIBUTE_WORDS`) of each dataset `definition` reads that an
    `aggregate` or a `filter` names, directly or through the steps under it. `lines` are as in
    `level_columns_read`."""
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
    """The columns of each dataset under the steps and inputs that `named` gives with a column, of
    those that the input `has`."""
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
    """The rows that the `filter` steps of `definition` leave of the dataset of each input that every
    step reads through one: the engine's predicates of each way to it, all of which a row passes to
    be read that way. A dataset that a step reads whole is left out. The columns are in the engine's
    words, and a `place_level` predicate names the column of the places (`absent_codes.of_members`).
    A `filter` on `value`, on a code, or on a period counted from the latest leaves every
    row, as it is not known before the rows are summed."""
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
    """The engine's predicate of a `filter` on a party or a stated period (`_Builder._predicate`)."""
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
    """The names the steps of `ops`, and those `of` lists, read, directly or through `filter`s."""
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
    """The columns of codes an `aggregate` groups by or leaves members of out, none for any other
    step."""
    if step["op"] != "aggregate":
        return frozenset()
    words = {*line_rules.by_words(step), *line_rules.left_out_words(step)}
    return frozenset(words).difference(line_rules.PARTY_WORDS, ATTRIBUTE_WORDS)


def steps_running(definition: Mapping[str, Any], verb: str) -> list[str]:
    """The names of the steps of `definition` that become the engine's `verb`, in step order."""
    return [step["as"] for step in definition["steps"] if verb_of(step) == verb]


def verb_of(step: Mapping[str, Any]) -> str:
    """The engine's verb for `step`."""
    match step["op"]:
        case "share":
            return "quotient_of" if step["operation"] == "quotient" else "share_of"
        case "compare":
            return "sum_of" if step["operation"] == "sum" else "compare"
        case op:
            return str(op)


def growth_inputs(definition: Mapping[str, Any]) -> Sequence[tuple[str, str, Any]]:
    """Each `growth` that states no `from`, as `(step name, input name, its to)`, in step order."""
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
