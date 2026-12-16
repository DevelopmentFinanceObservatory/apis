"""The analysis request a derived definition's build computes: each step as one engine verb
over its inputs' lines (`lines`).

`derived_request` expands the steps from the last one down, so a step two later steps read is a
node under each, and every input is a dataset root at the version the build recorded for it,
its `groupby` stated by the build. A base input whose lines keep slot properties is read
summed over every other statistical variable axis, keeping those slots as `stat_var_<slot>`
columns, and an `aggregate` by a role at a level reads its input rolled up to that level
(`{"by", "levels", "op": "sum"}`). Any other input states no `groupby`, and the steps name no
column a planner's implied sum keeps (`analysis.implied_groupby`).

The steps become these verbs, every column named in the engine's words (`engine_column`):

- `rank`: `rank` by the input's role columns, `ascending` for `order: "asc"`, with `limit`.
  `latest` and `{"latest": -k}` read one period, `{"last": n}` the n periods to the latest,
  summed per member, and a year that year. Over a span (`Lines.kind`), whose lines each have
  one row labelled with the whole span, it reads every row with no window, so each line ranks
  by its span's value. Every member tied at the limit stays.
- `aggregate`: `aggregate` grouped by the `by` columns and `time_period`, by `operation`. A
  role at a level groups by the `stat_var_<role>` column its rolled-up root keeps.
- `share`: `share_of`, or `quotient_of` for `operation: "quotient"`, keyed on `by` per the
  step's `match`: `keyed` pairs the column on both sides, `pooled` divides by the total of `of`.
- `growth`: `growth` per member of the input's role columns, `change` `absolute` for
  `difference`, from `from` to `to`. A `growth` that states no `from` starts at the period
  `growth_from` gives it.
- `compare`: `compare` (`input` less `of`), or `sum_of` for `operation: "sum"`, on the key
  columns both sides share.
- `join`: `join` on `by`.
- `filter`: `category_match` for `in`, `ordered_threshold` for a comparison, a number
  compared with `period` sent as the year it names.

A relative period counts from one latest period over every input a step with a relative period
reads, directly or through the steps under it (`anchor_roots`), as a `RelativeYear` the runner
fills, unless `period` gives the latest period a version recorded, which a rebuild reads under,
when each is that period moved by its offset. Those inputs are the roots the engine counts a
rolling population over (`dfo_analysis_engine.spec.rolling.rolling_roots`). An input read
beside such a step, such as a span joined to a `growth` of an annual input, has no period the
anchor counts and stays out of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_frame_grammar.rolling import shift_period

from dfo_apis.datasets.analysis.builds import lines as line_rules
from dfo_apis.datasets.analysis.builds.lines import PERIOD, Lines, engine_column
from dfo_apis.datasets.analysis.runner.requests import STAT_VAR_PREFIX, AnalysisRequest

_THRESHOLDS = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq", "!=": "ne"}


@dataclass(frozen=True, slots=True)
class InputVersion:
    """The version of one input a derived build reads."""

    dataset_id: str
    version_id: str


def derived_request(
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    growth_from: Mapping[str, str] | None = None,
    period: str | None = None,
) -> AnalysisRequest:
    """The request that computes the canonical derived `definition` over the input `versions`,
    whose lines are `lines` by input name, as the module docstring describes."""
    builder = _Builder(
        definition=definition,
        versions=versions,
        lines=line_rules.tree_lines(definition["steps"], lines),
        growth_from=growth_from or {},
        period=period,
    )
    last = definition["steps"][-1]["as"]
    body: dict[str, Any] = {"tree": builder.node(last), "latest": False}
    if builder.rolling and period is None:
        anchored = set().union(*(builder.upstream(name) for name in builder.rolling))
        body["anchor_roots"] = [builder.root(name) for name in sorted(anchored)]
    return AnalysisRequest.model_validate(body)


def subtree_request(
    definition: Mapping[str, Any],
    name: str,
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    period: str | None = None,
) -> AnalysisRequest | None:
    """The request computing the step `name` of `definition` alone, for a reading of its rows
    before the whole tree is computed. `None` when `name` is an input, which is read as it is."""
    if name in definition["inputs"]:
        return None
    steps = definition["steps"]
    upto = next(index for index, step in enumerate(steps) if step["as"] == name)
    return derived_request(
        {**definition, "steps": steps[: upto + 1]}, versions=versions, lines=lines, period=period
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

    def root(self, name: str, *, levels: Mapping[str, int] | None = None) -> dict[str, Any]:
        """The input `name` as a dataset root, its `groupby` stated."""
        version = self.versions[name]
        root: dict[str, Any] = {
            "spec_id": version.dataset_id,
            "content_version": version.version_id,
        }
        kept = set(self.lines[name].slots) | set(levels or {})
        if kept:
            groupby: dict[str, Any] = {"by": sorted({TIME_PERIOD_COLUMN, *kept}), "op": "sum"}
            if levels:
                groupby["levels"] = dict(levels)
            root["rendering"] = {"groupby": groupby}
        return root

    def node(self, name: str, *, levels: Mapping[str, int] | None = None) -> dict[str, Any]:
        if name in self.definition["inputs"]:
            return self.root(name, levels=levels)
        step = self.steps[name]
        source = self.lines[step["input"]]
        match step["op"]:
            case "rank":
                return self._step("rank", self._rank(step, source), step["input"])
            case "aggregate":
                return self._aggregate(step)
            case "share":
                return self._share(step)
            case "growth":
                return self._step("growth", self._growth(step, source), step["input"])
            case "compare":
                verb = "sum_of" if step["operation"] == "sum" else "compare"
                keys = sorted(source.keys & self.lines[step["of"]].keys)
                arguments = {"on": [self._column(key, source) for key in keys]} if keys else {}
                return self._step(verb, arguments, step["input"], step["of"])
            case "join":
                column = self._column(step["by"], source)
                return self._step("join", {"join_keys": [column]}, step["input"], step["of"])
            case "filter":
                return self._step(
                    "filter", {"predicates": [self._predicate(step, source)]}, step["input"]
                )
        raise ValueError(f"unknown op {step['op']!r}")

    def _step(
        self, verb: str, arguments: Mapping[str, Any], data: str, other: str | None = None
    ) -> dict[str, Any]:
        inputs = {"data": self.node(data)}
        if other is not None:
            inputs["other"] = self.node(other)
        return {"verb": verb, "arguments": dict(arguments), "inputs": inputs}

    def _column(self, word: str, lines: Lines) -> str:
        return engine_column(word, slots=lines.slots)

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
        offset = line_rules.offset(bound)
        if offset is None:
            return str(bound)
        if self.period is not None:
            return shift_period(self.period, offset)
        self.rolling.add(step)
        return {"anchor": "latest", "offset": offset}

    def _rank(self, step: Mapping[str, Any], source: Lines) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "rank_by": self._members(source),
            "ascending": step["order"] == "asc",
            "limit": step["limit"],
        }
        period = step["period"]
        if source.kind == "span":
            return arguments
        name = step["as"]
        if isinstance(period, dict) and "last" in period:
            arguments["window_start"] = self._bound({"latest": 1 - period["last"]}, step=name)
            arguments["window_end"] = self._bound("latest", step=name)
            arguments["aggregation"] = "sum"
        else:
            arguments["window_start"] = arguments["window_end"] = self._bound(period, step=name)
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

    def _aggregate(self, step: Mapping[str, Any]) -> dict[str, Any]:
        source = self.lines[step["input"]]
        levels = {item["role"]: item["level"] for item in step["by"] if line_rules.is_level(item)}
        columns = [
            f"{STAT_VAR_PREFIX}{word}" if word in levels else self._column(word, source)
            for word in line_rules.by_words(step)
        ]
        return {
            "verb": "aggregate",
            "arguments": {
                "group_by": sorted({*columns, TIME_PERIOD_COLUMN}),
                "aggregation": step["operation"],
            },
            "inputs": {"data": self.node(step["input"], levels=levels or None)},
        }

    def _share(self, step: Mapping[str, Any]) -> dict[str, Any]:
        verb = "quotient_of" if step["operation"] == "quotient" else "share_of"
        arguments: dict[str, Any] = {}
        if (by := step.get("by")) is not None:
            column = self._column(by, self.lines[step["input"]])
            arguments["numerator_by"] = [column]
            if step["match"] == "keyed":
                arguments["denominator_by"] = {column: self._column(by, self.lines[step["of"]])}
        return self._step(verb, arguments, step["input"], step["of"])

    def _predicate(self, step: Mapping[str, Any], source: Lines) -> dict[str, Any]:
        where = step["where"]
        column = self._column(where["column"], source)
        if "in" in where:
            return {"kind": "category_match", "column": column, "values": list(where["in"])}
        value = where["value"]
        if where["column"] == PERIOD and isinstance(value, int | float):
            value = str(int(value))
        return {
            "kind": "ordered_threshold",
            "column": column,
            "op": _THRESHOLDS[where["comparison"]],
            "value": value,
        }


def growth_inputs(definition: Mapping[str, Any]) -> Sequence[tuple[str, str]]:
    """Each `growth` that states no `from`, as `(step name, input name)`, in step order."""
    return [
        (step["as"], step["input"])
        for step in definition["steps"]
        if step["op"] == "growth" and "from" not in step["period"]
    ]


__all__ = ["InputVersion", "derived_request", "growth_inputs", "subtree_request"]
