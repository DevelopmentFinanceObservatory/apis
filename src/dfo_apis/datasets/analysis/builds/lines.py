"""What identifies a line of each input and step of a derived definition, read from
definitions alone.

A line of a dataset is the rows that share every key column. `Lines` gives a frame's key
columns and the other role columns it has, as the public words a derived definition names
them (`provider`, `recipient`, `place`, or a slot or role property), and the kind of its
periods:

- `points`: one row per line and period.
- `span`: one row per line for all its periods, as a `growth`, and a `rank` or an `aggregate`
  that makes one value of several years (`years_operation`), gives.
- `ratio`: a `share`, whose value is a ratio.

A base definition's key columns are its open roles, each role bound to more than one member and
each slot bound to a set of more than one node, since each member has a line. A role bound
to one member is a column of the frame and identifies no line. A definition that names no role
of a measure observed at places reads every place (`stores.specs.runtime.holds_every_place`),
and its key column is `place`. A party role a definition leaves unnamed is no column, though its
version has a row for every party: the definition says nothing of it, so no step may name it
(`Lines.unstated`), and a step reads its rows without their group totals
(`serving.builds.unstated_parties`). Neither is a slot it leaves unbound a column. Its rows still
hold every code of such a slot, so an `aggregate` directly over the definition may name one whose
codes add up to the total (`Lines.codes`), and its root is then summed by that slot too. The same
goes for a slot bound to one code, whose rows hold that code and those below it. An open
role that is no party
(`provider`, `recipient` or `place`), such as `sector`, and a slot bound to a set are properties
of the statistical variables, which the build keeps as `stat_var_<slot>` columns (`base_lines`).
Each step derives its lines from its inputs' (`step_lines`): `rank`, `growth` and `filter` keep
them, `aggregate` gives its `by`, `share` gives its `by` or none, `compare` gives the columns it
matches its sides on (`compare_pairs`), and `join` gives its `by`. What the values are follows the
steps too (`Values`), as do which keys hold one member and whether each line has one period. Each
two-sided step names a
column its sides call by two names as its `input` does (`pairs_of`). Route 5 reads them to refuse a
step the definition alone rules out, and the derived build reads them for each step's engine
arguments, so both read the same lines.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1

from dfo_analysis_engine.run.anchor import MAX_NAMED
from dfo_apis.datasets.analysis.runner.requests import STAT_VAR_PREFIX
from dfo_apis.stores.specs.definition import ROLES, public_definition
from dfo_apis.stores.specs.derived import bound_offset, several_periods
from dfo_apis.stores.specs.runtime import (
    bound_codes,
    holds_every_place,
    is_summable,
    left_out_codes,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

type Kind = Literal["points", "span", "ratio"]
type Values = Literal["figures", "rates", "positions", "position_changes"]
"""What values are to a step that adds: `figures` are amounts, counts and percentages, `rates` are of
one measure per another (a `quotient`), which have no sum, `positions` are places in a ranking (a
`rank` with `output: "position"`), and `position_changes` differences of those."""

PERIOD = "period"
VALUE = "value"
# The engine's column of each word a derived definition names a frame column by: a party role
# by its flow axis (`dfo_data_tools.platform.vocabulary.roles.role_key_axis`), which the
# analysis planner reads as the one column on that axis.
_ENGINE_WORDS = {"provider": "origin", "recipient": "destination", PERIOD: TIME_PERIOD_COLUMN}
_FLOW_PARTIES = frozenset({"provider", "recipient"})
PARTY_WORDS = _FLOW_PARTIES | {"place"}


@dataclass(frozen=True, slots=True)
class Lines:
    """The key columns, other role columns and period kind of one input or step. `slots` are
    the key columns that are open slots of a base definition, which the build keeps as
    `stat_var_<slot>` columns. `base` is whether the frame is a base dataset's version as
    built, which a root rendering can roll up by level. `values` is what the values are, `None` where
    the definition does not say, and `one_member` the keys that hold one member by definition: a
    column with one that a step names, and a key that a filter cut to one. `one_period` is whether
    each line has one period in every version of the definition. `codes` are the code columns a base definition
    under this frame leaves out, or binds to one code, whose codes add up to its total, which an
    `aggregate` directly over the base may name, and `overlapping` such columns whose codes do not
    (`stores.specs.runtime.left_out_codes`). `bound` are the codes a base definition binds
    each code column to. `unstated` are the parties of a flow the base
    definition neither binds nor opens. None of `codes`, `overlapping` and `unstated` is a column of
    this frame. `broken_down` are the columns of this frame that were `codes` of a base definition
    under it and a step named: a
    latest period is counted without them (`tree.derived_request`). `spans` is
    whether each line has one value for several years, or a value made with one, as a yearly amount
    divided by a peak: its period says where that value comes from, as the year of a line's peak,
    and not which years the line has. `named` are the party and place columns whose members a
    reader names: a definition lists them, and no more than one question can name
    (`dfo_analysis_engine.run.anchor.MAX_NAMED`). A definition writes a group out as its members, so
    a longer list is a group, and a group as small as the G7 reads as its members by name."""

    keys: frozenset[str]
    columns: frozenset[str] = frozenset()
    kind: Kind = "points"
    slots: frozenset[str] = frozenset()
    base: bool = False
    values: Values | None = "figures"
    one_member: frozenset[str] = frozenset()
    one_period: bool = False
    codes: frozenset[str] = frozenset()
    overlapping: frozenset[str] = frozenset()
    bound: Mapping[str, frozenset[str]] = field(default_factory=dict)
    unstated: frozenset[str] = frozenset()
    broken_down: frozenset[str] = frozenset()
    spans: bool = False
    named: frozenset[str] = frozenset()

    @property
    def names(self) -> frozenset[str]:
        """Every role column a step may name: the keys and the other role columns."""
        return self.keys | self.columns

    @property
    def ordinal(self) -> bool:
        """Whether the values are positions in a ranking or changes of those, which are no
        amounts."""
        return self.values in ("positions", "position_changes")

    @property
    def held_to_one(self) -> frozenset[str]:
        """The columns that hold one member by definition, keys or not."""
        return self.columns | self.one_member

    def one_period_by(self, keys: Collection[str]) -> bool:
        """Whether the rows of this frame that share `keys` have one period. Lines of values made of
        several years may each have a period of their own, as the years of two peaks."""
        return self.one_period and (not self.spans or self.keys <= {*keys})

    def groups_by(self, word: str) -> bool:
        """Whether an `aggregate` over this frame may name `word`."""
        return word in self.names or (self.base and word in self.codes)


def party_word(role: str) -> str:
    """The word a definition names the party column `role` of a frame by."""
    words = {axis: word for word, axis in _ENGINE_WORDS.items()}
    return words.get(role_key_axis(role) or "", "place")


def variables_between_parties(code_index: CodeIndex | None) -> Callable[[str], bool]:
    """Whether `code_index` observes a statistical variable between parties, as `base_lines`
    asks. A variable the index lacks is taken as observed at places.

    Raises:
        ValueError: from the answer, where there is no index to ask.
    """

    def between_parties(variable: str) -> bool:
        if code_index is None:
            raise ValueError(f"No code index says what {variable} is observed at")
        row = code_index.statvar_by_dcid(variable)
        return row is not None and any(map(role_key_axis, row.observation_properties))

    return between_parties


def base_lines(
    definition: Mapping[str, Any],
    *,
    between_parties: Callable[[str], bool],
    name: Callable[[str], str] = str,
) -> Lines:
    """The lines of a public or legacy base definition, with the deployment's column aliases.
    `between_parties` says whether a statistical variable is observed between parties, so that
    it has no `place` column (`variables_between_parties`)."""
    legacy = definition.get("identity_version") == SPEC1
    if legacy:
        definition = public_definition(dict(definition))

    def role_name(role: str) -> str:
        # A legacy pin preserves the caller's graph role spelling, as named before materialisation.
        axis = role_key_axis(role) if legacy else None
        return name(role if axis is None else ROLES[axis])

    opened = {role_name(role) for role in definition.get("open_roles", ())}
    keys: set[str] = set(opened)
    columns: set[str] = set()
    for role, members in definition.get("roles", {}).items():
        (keys if isinstance(members, list) and len(members) > 1 else columns).add(role_name(role))
    named_lists = {
        role_name(role)
        for role, members in definition.get("roles", {}).items()
        if isinstance(members, list) and is_named(members)
    }
    slots = opened - PARTY_WORDS
    for slot, binding in definition.get("shape", {}).get("slots", {}).items():
        if isinstance(binding, dict) and len(binding.get("set", ())) > 1:
            slots.add(name(slot))
    every_place = holds_every_place(definition, between_parties=between_parties)
    if every_place:
        keys.add("place")
    named = keys | columns
    # A definition that names a party measures a flow, and so does one that names no role and
    # reads no places.
    unstated = (
        _FLOW_PARTIES - named
        if named & _FLOW_PARTIES or not (named or every_place)
        else frozenset[str]()
    )
    codes, overlapping = (
        frozenset(map(name, left_out)) - named - slots - _FLOW_PARTIES
        for left_out in left_out_codes(definition)
    )
    held = bound_codes(definition)
    one_code = {slot for slot, bound in held.items() if len(bound) == 1}
    summable = {slot for slot in one_code if is_summable(slot)}
    window = definition.get("window", {})
    first, last = window.get("from"), window.get("to")
    return Lines(
        keys=frozenset(keys | slots),
        columns=frozenset(columns),
        slots=frozenset(slots),
        base=True,
        values=_base_values(definition.get("shape", {})),
        one_period=window.get("kind") == "latest" or (first is not None and first == last),
        codes=codes | set(map(name, summable)),
        overlapping=overlapping | set(map(name, one_code - summable)),
        bound={name(slot): bound for slot, bound in held.items()},
        unstated=unstated,
        named=frozenset(named_lists & PARTY_WORDS),
    )


def _base_values(shape: Mapping[str, Any]) -> Values | None:
    """What the values of a base definition of `shape` are. A denominator is of a rate or of a
    percentage, and the name of a variable says neither."""
    return None if {"variable", "measurement_denominator"} & shape.keys() else "figures"


def is_named(members: Sequence[str]) -> bool:
    """Whether a list of `members` is one a reader names (`Lines.named`)."""
    return 1 < len(members) <= MAX_NAMED


def by_items(step: Mapping[str, Any]) -> list[Any]:
    """An `aggregate` step's `by` as a list."""
    by = step.get("by")
    return by if isinstance(by, list) else [by]


def is_level(item: object) -> bool:
    """Whether an `aggregate` `by` item is a `{role, level}`."""
    return isinstance(item, dict) and "level" in item and isinstance(item.get("role"), str)


def by_words(step: Mapping[str, Any]) -> list[str]:
    """The column words an `aggregate` step groups by, a level item by its role, with
    `period`, which every aggregate keeps, left out."""
    words = [item["role"] if is_level(item) else item for item in by_items(step)]
    return [word for word in words if word != PERIOD]


def years_operation(step: Mapping[str, Any]) -> str | None:
    """The operation by which the canonical step `step` makes one value of several years of a
    line: `sum`, `mean`, `max` or `min`. `None` for a step that keeps each year apart, reads one,
    or takes one from another. No other step adds years, so a rule about adding them reads this."""
    if step["op"] == "aggregate" and step.get("period") == "all":
        return step["operation"]
    if (
        step["op"] == "rank"
        and several_periods(step.get("period", "latest"))
        and not step.get("per_period")
    ):
        return step.get("operation", "sum")
    return None


def relative_periods(step: Mapping[str, Any]) -> bool:
    """Whether the canonical step `step` states a period counted from the latest period."""
    match step["op"]:
        case "rank":
            period = step["period"]
            if isinstance(period, dict) and "from" in period:
                return any(bound_offset(bound) is not None for bound in period.values())
            return period == "latest" or isinstance(period, dict)
        case "filter":
            where = step["where"]
            return where["column"] == PERIOD and bound_offset(where.get("value")) is not None
        case "growth":
            period = step["period"]
            return "from" not in period or any(
                bound_offset(period.get(bound)) is not None for bound in ("from", "to")
            )
    return False


def stated_period(step: Mapping[str, Any]) -> object | None:
    """The period that the canonical `step` keeps of what it reads, `None` for one that keeps all."""
    match step["op"]:
        case "rank":
            return None if step["period"] == "all" else step["period"]
        case "growth":
            return step["period"]
        case "filter" if step["where"]["column"] == PERIOD:
            return step["where"]
    return None


def step_lines(step: Mapping[str, Any], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of the canonical step `step`, over the lines of every input and earlier
    step by name."""
    spans = (
        any(inputs[step[side]].spans for side in ("input", "of") if side in step)
        or step["op"] == "growth"
        or years_operation(step) is not None
    )
    source = inputs[step["input"]]
    lines = _step_lines(step, source, inputs)
    sides = [inputs[step[side]] for side in ("input", "of") if side in step]
    named = source.codes if source.base else frozenset[str]()
    return replace(
        lines,
        spans=spans,
        codes=source.codes - lines.names,
        overlapping=source.overlapping - lines.names,
        bound=source.bound,
        broken_down=named.union(*(side.broken_down for side in sides)) & lines.names,
        named=_named(step, source, inputs) & lines.names,
    )


def _named(step: Mapping[str, Any], source: Lines, inputs: Mapping[str, Lines]) -> frozenset[str]:
    """The columns of `source`, the input of `step`, whose members a reader names on either side of
    it, or in the list it keeps."""
    match step["op"]:
        case "filter":
            where = step["where"]
            kept = is_named(where["in"]) if "in" in where else False
            return source.named | ({where["column"]} & PARTY_WORDS if kept else set())
        case "aggregate":
            # The groups of a level are no members a reader names.
            return source.named - {item["role"] for item in by_items(step) if is_level(item)}
        case "share" | "join" | "compare":
            pairs = (
                compare_pairs(step, inputs) if step["op"] == "compare" else pairs_of(step.get("by"))
            )
            of = inputs[step["of"]].named
            return source.named | {key for key, paired in pairs.items() if paired in of}
    return source.named


def _step_lines(step: Mapping[str, Any], source: Lines, inputs: Mapping[str, Lines]) -> Lines:
    of = inputs[step["of"]] if "of" in step else source
    match step["op"]:
        case "rank":
            return replace(
                source,
                kind=source.kind if years_operation(step) is None else "span",
                base=False,
                values="positions" if step.get("output") == "position" else source.values,
                one_period=source.one_period or not step.get("per_period"),
            )
        case "growth":
            relative = step["operation"] == "relative"
            return replace(
                source,
                kind="span",
                base=False,
                values="figures" if relative else _difference(source.values),
                one_period=True,
            )
        case "filter":
            where = step["where"]
            one = len(where["in"]) == 1 if "in" in where else where.get("comparison") == "="
            return replace(
                source,
                base=False,
                one_member=source.one_member | ({where["column"]} & source.keys if one else set()),
                one_period=source.one_period or (one and where["column"] == PERIOD),
            )
        case "aggregate":
            keys = frozenset(by_words(step))
            return Lines(
                keys=keys,
                kind=source.kind if years_operation(step) is None else "span",
                slots=(source.slots | source.codes) & keys,
                values=source.values,
                one_member=source.held_to_one & keys,
                one_period=step.get("period") == "all" or source.one_period_by(keys),
            )
        case "share":
            pairs = pairs_of(step.get("by"))
            keys = frozenset(pairs)
            # A share of a pooled total matches no column of it.
            matched = pairs if step.get("match") == "keyed" else {}
            return Lines(
                keys=keys,
                kind="ratio",
                slots=source.slots & keys,
                values="rates" if step["operation"] == "quotient" else "figures",
                one_member=(source.held_to_one & keys) | _of_one_member(matched, of),
                one_period=source.one_period_by(keys) or of.one_period_by(matched.values()),
            )
        case "compare":
            # Compare and sum emit only the roles they pair on.
            pairs = compare_pairs(step, inputs)
            keys = frozenset(pairs)
            both = _of_both(source.values, of.values)
            return Lines(
                keys=keys,
                kind=source.kind,
                slots=source.slots & keys,
                values=_difference(both) if step["operation"] == "difference" else both,
                one_member=(source.held_to_one & keys) | _of_one_member(pairs, of),
                one_period=source.one_period_by(keys) or of.one_period_by(pairs.values()),
            )
        case "join":
            # A join emits only the roles it matches on, a column with one member among them.
            pairs = pairs_of(step["by"])
            names = frozenset(pairs)
            return Lines(
                keys=names & source.keys,
                columns=names - source.keys,
                kind=source.kind,
                slots=source.slots & names,
                values=_of_both(source.values, of.values),
                one_member=(source.one_member | _of_one_member(pairs, of)) & names & source.keys,
                one_period=source.one_period_by(names) or of.one_period_by(pairs.values()),
            )
    raise ValueError(f"unknown op {step['op']!r}")


def _of_one_member(pairs: Mapping[str, str], of: Lines) -> frozenset[str]:
    """The columns that `pairs` matches with a column of `of` that holds one member."""
    return frozenset(key for key, paired in pairs.items() if paired in of.held_to_one)


def _difference(values: Values | None) -> Values | None:
    """What the differences of `values` are."""
    return "position_changes" if values == "positions" else values


def _of_both(one: Values | None, other: Values | None) -> Values | None:
    """What the values of a step are that takes some from each of two sides: what either has that
    bars a sum, and not known where a side is not."""
    for values in ("position_changes", "positions", "rates", None):
        if values in (one, other):
            return values
    return "figures"


def tree_lines(steps: Sequence[Mapping[str, Any]], inputs: Mapping[str, Lines]) -> dict[str, Lines]:
    """The lines of every input and step of a canonical derived definition, by name."""
    lines = dict(inputs)
    for step in steps:
        lines[step["as"]] = step_lines(step, lines)
    return lines


def output_lines(definition: Mapping[str, Any], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of the last step of the canonical derived `definition`, which are the
    dataset's. A derived dataset read as an input is no base frame."""
    steps = definition["steps"]
    return replace(
        tree_lines(steps, inputs)[steps[-1]["as"]],
        base=False,
        codes=frozenset(),
        overlapping=frozenset(),
        bound={},
        unstated=frozenset(),
    )


def pairs_of(by: str | Sequence[str] | Mapping[str, str] | None) -> dict[str, str]:
    """The columns a two-sided step's `by` matches: each column of `input` with the column of `of`
    that has the same members, none where it states no `by`."""
    if by is None:
        return {}
    if isinstance(by, str):
        return {by: by}
    if isinstance(by, Mapping):
        return dict(by)
    return {word: word for word in by}


def compare_pairs(step: Mapping[str, Any], lines: Mapping[str, Lines]) -> dict[str, str]:
    """The columns a `compare` matches its sides on: its `by`, else each key column both share."""
    if "by" in step:
        return pairs_of(step["by"])
    return {key: key for key in lines[step["input"]].keys & lines[step["of"]].keys}


def unpaired_keys(step: Mapping[str, Any], lines: Mapping[str, Lines]) -> dict[str, frozenset[str]]:
    """The key columns of `input` and of `of` a `compare` matches on nothing, by side, a side with
    none left out. A line of such a side has no one line to be compared with."""
    pairs = compare_pairs(step, lines)
    left_out = {
        "input": lines[step["input"]].keys - pairs.keys(),
        "of": lines[step["of"]].keys - {*pairs.values()},
    }
    return {side: keys for side, keys in left_out.items() if keys}


def share_match(step: Mapping[str, Any], lines: Mapping[str, Lines]) -> str | None:
    """How a `share` by the columns of `by`, named alike on both sides, that states no `match`
    matches its `of`: `keyed` when each is a key column of `of`, and `pooled` when a total is the
    only thing `of` can be. That is an `of` whose every column is a column of the input other
    than `by`'s, or a single line under an input with one member of each.

    `None` when the lines leave two readings: `of` has some of the columns, or one member of one,
    which may be a group of the input's members or one of them, or a column the input lacks,
    which may be one of `by` under another name."""
    by, source, of = pairs_of(step["by"]).keys(), lines[step["input"]], lines[step["of"]]
    if by <= of.keys:
        return "keyed"
    if of.names <= source.names - by or not (of.keys or by & source.keys):
        return "pooled"
    return None


def expanded_nodes(steps: Sequence[Mapping[str, Any]]) -> int:
    """The nodes of the analysis tree the last step expands to: a step read by two later
    steps is computed once for each, and every input is one root node."""
    sizes: dict[str, int] = {}
    for step in steps:
        size = 1 + sizes.get(step["input"], 1)
        if "of" in step:
            size += sizes.get(step["of"], 1)
        sizes[step["as"]] = size
    return sizes[steps[-1]["as"]]


def engine_column(word: str, *, slots: frozenset[str] = frozenset()) -> str:
    """The analysis engine's name of the column a derived definition names `word`: a party
    role as its flow axis, `period` as `time_period`, a slot in `slots` as the `stat_var_<slot>`
    column its root's sum keeps, any other word as itself."""
    if word in slots:
        return f"{STAT_VAR_PREFIX}{word}"
    return _ENGINE_WORDS.get(word, word)


__all__ = [
    "PARTY_WORDS",
    "PERIOD",
    "VALUE",
    "Kind",
    "Lines",
    "Values",
    "base_lines",
    "by_items",
    "by_words",
    "compare_pairs",
    "engine_column",
    "expanded_nodes",
    "is_level",
    "output_lines",
    "pairs_of",
    "party_word",
    "relative_periods",
    "share_match",
    "stated_period",
    "step_lines",
    "tree_lines",
    "unpaired_keys",
    "variables_between_parties",
    "years_operation",
]
