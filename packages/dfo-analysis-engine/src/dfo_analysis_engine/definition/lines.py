"""What identifies a line of each input and step of a derived definition, read from
definitions alone.

A line of a dataset is the rows that share every key column. `Lines` gives a frame's key
columns and the other role columns it has, as the public words a derived definition names
them (`provider`, `recipient`, `place`, or a slot or role property), and the kind of its
periods:

- `points`: one row per line and period.
- `span`: one row per line for all its periods, as a `growth`, and a `rank` or an `aggregate`
  that makes one value of several years (`periods.years_operation`), gives.

The lines of a base dataset come from its definition, and those of a dataset known only by its
address from what it states (`as_input.read_as_input`). A role that a base definition binds to one
member is a column of the frame and identifies no line. A party that it leaves unnamed is no column,
though its version has a row for every party: the definition says nothing of it, so no step may name
it (`Lines.unstated`). Neither is a slot that it leaves unbound a column. Its rows still hold every
code of such a slot, so an `aggregate` directly over the definition may name one whose codes add up
to the total (`Lines.codes`).

Each step derives its lines from its inputs' (`step_lines`): `rank`, `growth` and `filter` keep
them, `aggregate` gives its `by`, `share` gives its `by` or none, `compare` gives the columns it
matches its sides on (`compare_pairs`), and `join` gives its `by`. What the values are follows the
steps too (`values.result`), as do which keys hold one member, whether each line has one period, and
by which columns the wholes of ratios differ (`Lines.wholes`). `barred` says what a step does with
values that may not be used so.
Each two-sided step names a column its sides call by two names as its `input` does (`pairs_of`). The
check of a posted step and the build of a stored one read the same lines. A reader that follows
something else through the steps, such as the unit of the values, keeps it beside the `Lines` of each
step.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.definition.periods import PERIOD, years_operation
from dfo_analysis_engine.definition.values import (
    Use,
    Values,
    makes,
    of_joined,
    of_two_sides,
    result,
    uses,
)
from dfo_analysis_engine.run.anchor import MAX_NAMED
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    AXIS_WORDS,
    IDENTITY_KEY_AXES,
)

type Kind = Literal["points", "span"]

VALUE = "value"
"""The word a definition names the value column by."""
FLOW_PARTIES = frozenset({"provider", "recipient"})
"""The words of the two sides of a flow."""
PARTY_WORDS = FLOW_PARTIES | {"place"}
"""The words of the columns that hold a party or a place."""
STAT_VAR_PREFIX = "stat_var_"
"""What a sum that keeps a slot of its variables puts before the slot's name in its column."""
# The engine's column of each word a derived definition names a frame column by: a party role
# by its flow axis (`place_type.IDENTITY_KEY_AXES`), which the analysis planner reads as the one
# column on that axis.
_ENGINE_WORDS = {"provider": "origin", "recipient": "destination", PERIOD: TIME_PERIOD_COLUMN}


@dataclass(frozen=True, slots=True)
class Lines:
    """The key columns, other role columns and period kind of one input or step. `slots` are
    the key columns that are open slots of a base definition, which the build keeps as
    `stat_var_<slot>` columns. `base` is whether the frame is a base dataset's version as
    built, which a root rendering can roll up by level. `values` is what the values are, `None` where
    the definition does not say, and `one_member` the keys that hold one member by definition: a
    column with one that a step names, and a key that a filter cut to one. `one_period` is whether
    each line has one period in every version of the definition. `codes` are the code columns that a
    base definition under this frame leaves out, or binds to one code, whose codes add up to its
    total, which an `aggregate` directly over the base may name, and `overlapping` such columns
    whose codes do not. `bound` are the codes a base definition binds each code column to.
    `unstated` are the parties of a flow the base definition neither binds nor opens. None of
    `codes`, `overlapping` and `unstated` is a column of this frame. `broken_down` are the columns of
    this frame that were `codes` of a base definition under it and a step named: a latest period is
    counted without them. `spans` is
    whether each line has one value for several years, or a value made with one, as a yearly amount
    divided by a peak: its period says where that value comes from, as the year of a line's peak,
    and not which years the line has. `named` are the party and place columns whose members a
    reader names: a definition lists them, and no more than one question can name
    (`dfo_analysis_engine.run.anchor.MAX_NAMED`). A definition writes a group out as its members, so
    a longer list is a group, and a group as small as the G7 reads as its members by name.

    `members` has the one member that every row is of, by the party column or slot a definition binds
    to it or the column a filter cuts to it, and keeps it where a step drops the column. `wholes` has
    the columns by which the whole of a ratio differs, so that the rows of two members are of two
    wholes and have no sum: each with the one member whose whole it is, `None` where the rows are of
    several. It is empty where every ratio is of one whole, and for amounts."""

    keys: frozenset[str]
    columns: frozenset[str] = frozenset()
    kind: Kind = "points"
    slots: frozenset[str] = frozenset()
    base: bool = False
    values: Values | None = Values.AMOUNTS
    one_member: frozenset[str] = frozenset()
    one_period: bool = False
    codes: frozenset[str] = frozenset()
    overlapping: frozenset[str] = frozenset()
    bound: Mapping[str, frozenset[str]] = field(default_factory=dict)
    unstated: frozenset[str] = frozenset()
    broken_down: frozenset[str] = frozenset()
    spans: bool = False
    named: frozenset[str] = frozenset()
    members: Mapping[str, str] = field(default_factory=dict)
    wholes: Mapping[str, str | None] = field(default_factory=dict)

    @property
    def names(self) -> frozenset[str]:
        """Every role column a step may name: the keys and the other role columns."""
        return self.keys | self.columns

    @property
    def ordinal(self) -> bool:
        """Whether the values are positions in a ranking or changes of those, which are no
        amounts."""
        return self.values is not None and self.values.ordinal

    @property
    def held_to_one(self) -> frozenset[str]:
        """The columns that hold one member by definition, keys or not."""
        return self.columns | self.one_member

    def one_period_by(self, keys: Collection[str]) -> bool:
        """Whether the rows of this frame that share `keys` have one period. Lines of values made of
        several years may each have a period of their own, as the years of two peaks."""
        return self.one_period and (not self.spans or self.keys <= {*keys})

    @property
    def attributes(self) -> frozenset[str]:
        """The class and type of each party and place of this frame (`ATTRIBUTE_WORDS`), which an
        `aggregate` or a `filter` may name though they tell no line from another."""
        return (
            frozenset(
                word for word, described in ATTRIBUTE_WORDS.items() if described in self.names
            )
            - self.names
        )

    def groups_by(self, word: str) -> bool:
        """Whether an `aggregate` over this frame may name `word`."""
        return word in self.names | self.attributes or (self.base and word in self.codes)


def party_word(role: str) -> str:
    """The word a definition names the party column `role` of a frame by."""
    return AXIS_WORDS[IDENTITY_KEY_AXES.get(role, "place")]


def column_word(column: str) -> str:
    """The word a definition names the frame column `column` by, as `engine_column` inverts: a
    party column by its side of the flow or as `place`, the time column as `period`, a kept slot
    without its prefix, and any other column as itself."""
    if column.startswith(STAT_VAR_PREFIX):
        return column.removeprefix(STAT_VAR_PREFIX)
    if column == TIME_PERIOD_COLUMN:
        return PERIOD
    return party_word(column) if column in IDENTITY_KEY_AXES else column


def engine_column(word: str, *, slots: frozenset[str] = frozenset()) -> str:
    """The analysis engine's name of the column a derived definition names `word`: a party
    role as its flow axis, `period` as `time_period`, a slot in `slots` as the `stat_var_<slot>`
    column its root's sum keeps, any other word as itself."""
    if word in slots:
        return f"{STAT_VAR_PREFIX}{word}"
    return _ENGINE_WORDS.get(word, word)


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


def left_out_words(step: Mapping[str, Any]) -> list[str]:
    """The column words of the members an `aggregate` step leaves out."""
    return [entry["column"] for entry in step.get("leave_out", ())]


def step_lines(step: Mapping[str, Any], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of the canonical step `step`, over the lines of every input and earlier
    step by name."""
    spans = (
        any(inputs[step[side]].spans for side in ("input", "of") if side in step)
        or step["op"] == "growth"
        or years_operation(step) is not None
    )
    source = inputs[step["input"]]
    lines = replace(
        _step_lines(step, source, inputs), members=_members(step, source, inputs), wholes={}
    )
    sides = [inputs[step[side]] for side in ("input", "of") if side in step]
    named = source.codes if source.base else frozenset[str]()
    return replace(
        lines,
        wholes=_wholes(step, lines, source, inputs),
        spans=spans,
        codes=source.codes - lines.names,
        overlapping=source.overlapping - lines.names,
        bound=source.bound,
        broken_down=named.union(*(side.broken_down for side in sides)) & lines.names,
        named=_named(step, source, inputs) & lines.names,
    )


def barred(step: Mapping[str, Any], side: str, lines: Mapping[str, Lines]) -> frozenset[Use]:
    """What the canonical `step` does with the values of its `side`, `input` or `of`, that they may
    not be used for, in every version of the definition. `lines` are those of every input and
    earlier step by name. Values that each stand for several years are in one period or in several by
    the data, so whether a sum of theirs adds years is for the build to say."""
    read = lines[step[side]]
    found: set[Use] = {Use.ADD_WHOLES} if _adds_wholes(step, side, lines) else set()
    if read.values is not None:
        asked = uses(step)
        if read.one_period or read.spans:
            asked -= {Use.ADD_YEARS}
        found |= {use for use in asked if not read.values.may(use)}
    return frozenset(found)


def _adds_wholes(step: Mapping[str, Any], side: str, lines: Mapping[str, Lines]) -> bool:
    """Whether `step` adds up ratios of its `side` that are of different wholes, or adds such a ratio
    to one of its other side."""
    read = lines[step[side]]
    match step["op"]:
        case "aggregate" if step["operation"] == "sum":
            kept = {item for item in by_items(step) if not is_level(item)}
        case "share":
            pairs = pairs_of(step.get("by"))
            kept = {*(pairs if side == "input" else _matched(step, lines).values())}
        case "compare" if step["operation"] == "sum":
            source, of = lines[step["input"]], lines[step["of"]]
            pairs = _matched(step, lines)
            other = _renamed(of.wholes, pairs)
            return Values.RELATIVE_CHANGES in (source.values, of.values) or any(
                None not in (one, other[column]) and one != other[column]
                for column, one in source.wholes.items()
                if column in other
            )
        case _:
            return False
    several = {column for column, member in read.wholes.items() if member is None}
    return bool(several - kept - read.held_to_one)


def _matched(step: Mapping[str, Any], lines: Mapping[str, Lines]) -> dict[str, str]:
    """The columns that a two-sided `step` matches its sides on, none for a pooled `share`."""
    if step["op"] == "compare":
        return compare_pairs(step, lines)
    if step["op"] == "share" and step.get("match") != "keyed":
        return {}
    return pairs_of(step.get("by"))


def _renamed[T](of: Mapping[str, T], pairs: Mapping[str, str]) -> dict[str, T]:
    """`of`, by the columns of the `of` side of a step, by those of its `input` that `pairs` matches
    with them."""
    names = {paired: key for key, paired in pairs.items()}
    return {names.get(column, column): value for column, value in of.items()}


def _members(
    step: Mapping[str, Any], source: Lines, inputs: Mapping[str, Lines]
) -> Mapping[str, str]:
    """`Lines.members` of the result of `step` over `source`."""
    match step["op"]:
        case "filter":
            where = step["where"]
            if where["column"] != PERIOD and len(where.get("in", ())) == 1:
                return {**source.members, where["column"]: where["in"][0]}
        case "aggregate" if source.base:
            # Rows by a slot bound to one code are of that code and of those below it.
            broken_down = source.codes & {*by_words(step)}
            return {key: one for key, one in source.members.items() if key not in broken_down}
        case "share" | "compare" | "join":
            pairs = _matched(step, inputs)
            of = _renamed(inputs[step["of"]].members, pairs)
            paired = {column: member for column, member in of.items() if column in pairs}
            if step["op"] == "share":
                return {**source.members, **paired}
            # Both sides are in each row, or have rows of their own.
            both = {
                key: one
                for key, one in source.members.items()
                if key in pairs or one == of.get(key)
            }
            return {**both, **paired}
    return source.members


def _wholes(
    step: Mapping[str, Any], result: Lines, source: Lines, inputs: Mapping[str, Lines]
) -> Mapping[str, str | None]:
    """`Lines.wholes` of the `result` of `step` over `source`."""
    if result.ordinal:
        return {}

    def kept(wholes: Mapping[str, str | None]) -> dict[str, str | None]:
        # A step that takes the mean of several, or one of them, leaves a ratio of no one's whole.
        # Ratios each of the whole of its own member are of one whole where the rows are of one.
        return {
            column: result.members.get(column) if member is None else member
            for column, member in wholes.items()
            if column in result.names or member is not None
        }

    match step["op"]:
        case "growth" if result.values is Values.RELATIVE_CHANGES:
            return {**dict.fromkeys(source.names), **source.members}
        case "aggregate" | "filter":
            return kept(source.wholes)
        case "share":
            pairs = _matched(step, inputs)
            whole = _renamed(inputs[step["of"]].members, pairs)
            return {
                **whole,
                **{key: result.members.get(key) for key in pairs},
                **kept(source.wholes),
            }
        case "compare" | "join":
            pairs = _matched(step, inputs)
            one, other = source.wholes, _renamed(inputs[step["of"]].wholes, pairs)
            return kept(
                {
                    column: member
                    for column, member in {**other, **one}.items()
                    if column in pairs or member == other.get(column, member)
                }
            )
    return source.wholes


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
    values = result(makes(step), source.values)
    match step["op"]:
        case "rank":
            return replace(
                source,
                kind=source.kind if years_operation(step) is None else "span",
                base=False,
                values=values,
                one_period=source.one_period or not step.get("per_period"),
            )
        case "growth":
            return replace(
                source,
                kind="span",
                base=False,
                values=values,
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
                values=values,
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
                slots=source.slots & keys,
                values=values,
                one_member=(source.held_to_one & keys) | _of_one_member(matched, of),
                one_period=source.one_period_by(keys) or of.one_period_by(matched.values()),
            )
        case "compare":
            # Compare and sum emit only the roles they pair on.
            pairs = compare_pairs(step, inputs)
            keys = frozenset(pairs)
            return Lines(
                keys=keys,
                kind=source.kind,
                slots=source.slots & keys,
                values=result(makes(step), of_two_sides(source.values, of.values)),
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
                values=of_joined(source.values, of.values),
                one_member=(source.one_member | _of_one_member(pairs, of)) & names & source.keys,
                one_period=source.one_period_by(names) or of.one_period_by(pairs.values()),
            )
    raise ValueError(f"unknown op {step['op']!r}")


def _of_one_member(pairs: Mapping[str, str], of: Lines) -> frozenset[str]:
    """The columns that `pairs` matches with a column of `of` that holds one member."""
    return frozenset(key for key, paired in pairs.items() if paired in of.held_to_one)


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


__all__ = [
    "FLOW_PARTIES",
    "PARTY_WORDS",
    "STAT_VAR_PREFIX",
    "VALUE",
    "Kind",
    "Lines",
    "barred",
    "by_items",
    "by_words",
    "column_word",
    "compare_pairs",
    "engine_column",
    "expanded_nodes",
    "is_level",
    "is_named",
    "left_out_words",
    "output_lines",
    "pairs_of",
    "party_word",
    "share_match",
    "step_lines",
    "tree_lines",
    "unpaired_keys",
]
