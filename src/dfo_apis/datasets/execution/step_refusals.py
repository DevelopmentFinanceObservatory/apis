"""What a derived build says when one of its steps refuses the data it reads.

The analysis engine words a refusal for a caller of its own operations, by frame references and
parameters a v2 definition does not have. `step_refusal_detail` words each refusal a build can
reach by the definition's steps, columns and inputs, with a change to the definition that
settles it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from dfo_frame_grammar.grammar import unit_cell_from_json

from dfo_analysis_engine.definition.lines import Lines, column_word, party_word
from dfo_analysis_engine.definition.periods import relative_periods, stated_period, years_operation
from dfo_analysis_engine.paired_verbs.paired import DATA_SIDE
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode, deflated_apart
from dfo_analysis_engine.verbs.leave_out import NoMemberLeftError
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, TYPED_ROLES, enrichment_role
from dfo_analysis_engine.vocabulary.time_grain import distinct_time_grains, is_interval
from dfo_apis.datasets.analysis.builds.divided_totals import (
    divided_totals,
    inputs_read,
    ratio_sides,
)
from dfo_apis.datasets.analysis.builds.reader_words import period_word
from dfo_apis.datasets.analysis.builds.tree import side_of, step_at, steps_running
from dfo_apis.datasets.shared_amounts import GROUP_TOTAL_REASON
from dfo_apis.stores.specs.definition import SHAPE_FIELDS
from dfo_data_tools.materialise.vocabulary.named_members import UNNAMED

# The verbs that name the column they group by in `by`.
_AGGREGATE = "aggregate"
# The verbs whose step has an `operation` that takes a mean.
_REDUCING = frozenset({_AGGREGATE, "rank"})

_OR_A_MEAN = ", or set the step's operation to mean"

_NO_ROWS = (
    "{step} reads no rows: the step or input before it keeps none. Change that filter, or widen "
    "the input's window."
)

# What each refusal found and the change that settles it, by code. `{step}` names the step.
_DETAILS: Mapping[RefusalCode, str] = {
    # `dfo_analysis_engine.refusal.PeriodReversed`. A sum with no member left has its own words.
    RefusalCode.OP_SPEC_INVALID: (
        "The period of {step} does not start before it ends, counted from the latest period of "
        "the inputs. Choose an earlier from, a later to, or an input with more years."
    ),
    RefusalCode.STAT_VAR_UNRESOLVED: (
        "{step} reads rows of more than one variable, which it cannot put into one figure. Bind "
        "the slots that tell the variables apart in the input's definition, or read an input of "
        "a join step in place of the join."
    ),
    RefusalCode.UNIT_HETEROGENEOUS: (
        "{step} reads values in more than one unit. State one unit in the input's definition."
    ),
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH: (
        "The two sides of {step} are in different units. State the same unit in the definitions "
        "of both inputs."
    ),
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND: (
        "One side of {step} has a unit and the other has none, so the two cannot be combined. "
        "Use inputs that both have a unit."
    ),
    RefusalCode.FACET_HETEROGENEOUS: (
        "{step} reads values by more than one measurement method or source. Bind one in the "
        "facets of the input's definition."
    ),
    RefusalCode.CROSS_FRAME_FACET_MISMATCH: (
        "The two sides of {step} use different measurement methods or sources. Bind the same "
        "one in the facets of both inputs' definitions."
    ),
    RefusalCode.COMPARISON_PERIODS_DISJOINT: (
        "One side of {step} has no rows: the step or input before it keeps none. Change that "
        "filter, or widen the input's window."
    ),
    RefusalCode.SHARE_OF_GRAIN_MISMATCH: (
        "One side of {step} has no rows: the step or input before it keeps none. Change that "
        "filter, or widen the input's window."
    ),
    RefusalCode.COMPARE_NO_KEY_MATCHED: (
        "No member of one side of {step} is on the other. Use inputs that have the same members."
    ),
    RefusalCode.SUM_OF_NO_KEY_MATCHED: (
        "No member of one side of {step} is on the other. Use inputs that have the same members."
    ),
    RefusalCode.SHARE_OF_KEY_UNMATCHED: (
        "No member {step} divides is on the side it divides by. Use inputs that have the same "
        "members, or {pooled} to divide by the total of the other side."
    ),
    RefusalCode.QUOTIENT_OF_NO_KEY_MATCHED: (
        "No member {step} divides is on the side it divides by. Use inputs that have the same "
        "members, or {pooled} to divide by the total of the other side."
    ),
    RefusalCode.SHARE_OF_ZERO_DENOMINATOR: (
        "The side {step} divides by adds up to zero in {period}. Add a filter step that leaves "
        "that period out of both sides, or divide by another input."
    ),
    RefusalCode.QUOTIENT_OF_ZERO_DENOMINATOR: (
        "The side {step} divides by adds up to zero in every period. Divide by another input."
    ),
    RefusalCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED: (
        "{step} divides a value that is itself a ratio. Divide the figures the ratio was made from."
    ),
    RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED: (
        "{step} adds up ratios, and a sum of ratios is not a ratio. Add up each measure first, "
        "then divide the sums with a share step{mean}."
    ),
    RefusalCode.COVERAGE_INSUFFICIENT: (
        "{step} has figures for only {present:,} of the {expected:,} combinations of its members "
        "and periods, fewer than half. Set its allow_sparse to true to compute it from those, or "
        "add a filter step before it that keeps the members or periods with data."
    ),
    RefusalCode.GROWTH_GAP_YEAR: (
        "No member {step} reads has a value in both the first and the last period. Choose "
        "periods that have data."
    ),
    RefusalCode.MIXED_TIME_GRAIN: (
        "{step} reads periods of different lengths, such as years and months. Add a filter step "
        "on period that keeps one length."
    ),
    RefusalCode.NON_FINITE_RESULT: (
        "{step} gives no finite value, because it divides by zero or the figures are too large. "
        "Add a filter step that leaves those rows out."
    ),
    RefusalCode.ROLE_AMBIGUOUS: (
        "{step} finds more than one row for one member in one period. Add an aggregate step "
        "before it, or bind more slots in the input's definition."
    ),
    RefusalCode.JOIN_OUTPUT_COLLISION: (
        "The two sides of {step} are the same variable in the same unit, so the joined rows "
        "could not be told apart. Join two different variables, or compare the two with a compare "
        "step."
    ),
    RefusalCode.LEFT_OUT_MEMBER_ABSENT: (
        "{step} leaves out {members} of its own in what it reads. A total there may still include "
        "what is left out. Read an input with a row for each one, or remove leave_out from the step."
    ),
    RefusalCode.LEFT_OUT_GROUP_WITHOUT_MEMBERS: (
        "{step} leaves out {member}, and {group} is a group, or may be one, whose members are not "
        "known, so their rows would stay. Name each member in leave_out."
    ),
    RefusalCode.LEFT_OUT_MEMBER_HELD: (
        "{step} leaves out {member}, and the rows of {held_by} may include its amounts and would "
        "stay in the sum. Add a filter step before it that keeps rows that do not include one "
        "another."
    ),
    RefusalCode.JOIN_NO_COMMON_KEY_COLUMNS: (
        "The two sides of {step} have no column in common to match on. Use inputs that share one."
    ),
    RefusalCode.FILTER_PREDICATE_TYPE_MISMATCH: (
        "{step} compares a column with a value of another type. Use a number on value and a "
        "period on period."
    ),
    RefusalCode.FILTER_UNIT_CONVERSION_UNSUPPORTED: (
        "{step} cannot filter on a converted unit. State the unit in the input's definition."
    ),
    RefusalCode.DERIVED_INPUT_ORDINAL: (
        "{step} reads the places of a ranking, which are not measured values. Read the input of "
        "the rank step."
    ),
    RefusalCode.DERIVED_INPUT_UNUSABLE: (
        "{step} reads one value for a whole span of years, and it needs one value a year. Read "
        "the input of the step before it."
    ),
    RefusalCode.ROLLING_ANCHOR_UNRESOLVED: (
        "No latest period could be found for the inputs. State the period of {step} as a year."
    ),
    RefusalCode.ROLLING_GRAIN_UNSUPPORTED: (
        "A latest period can be found for yearly data only. State the period of {step} as a year."
    ),
    RefusalCode.ROLLING_POPULATIONS_DIFFER: (
        "The steps do not count their latest period over the same inputs. State the period of "
        "{step} as a year."
    ),
    RefusalCode.BREAKDOWN_LABEL_AMBIGUOUS: (
        "A name {step} filters on stands for more than one code. Filter on the id of one code."
    ),
}


type Labels = Callable[[Collection[str]], Mapping[str, str]]
"""The name of each place or party asked for that has one, by its id."""

# The entries of a refusal's `fix` that name places or parties.
_REF_KEYS = (
    "example_members",
    "totals_left_out",
    "held_by",
)
# Encloses an id in a detail until its name is put beside it.
_MARK = "\x00"
# Encloses the id of a statistical variable, which gives way to its name.
_VARIABLE_MARK = "\x01"


# Encloses the ids of members that a definition names, each with its place in `leave_out` after it
# where it has one. A definition can state any text as an id, so one with no name has its place in
# the id's stead, and no id of theirs is written.
_STATED_MARK = "\x02"
_STATED_BETWEEN = "\x03"
_STATED_PLACE = "\x04"


# What the engine adds to the two units of a refusal.
_MOST_NAMED = 3
"""The most places that a sentence names. It counts them where there are more."""

_SAID_OF_SIDES = (
    "sides",
    "places_apart",
    "unlike_at",
    "alike_elsewhere",
    "shared_from",
    "places_before",
)


def _no_labels(_refs: Collection[str]) -> Mapping[str, str]:
    return {}


def none_left(refused: AnalysisRefused) -> bool:
    """Whether the step of `refused` leaves out every member it reads."""
    return isinstance(refused.__cause__, NoMemberLeftError)


def step_refusal_detail(
    refused: AnalysisRefused,
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
    labels: Labels = _no_labels,
    at_one_date: Collection[str] = (),
) -> str:
    """What the step of `definition` that raised `refused` found, and a change to the definition
    that settles it. `lines` are the lines of the definition's inputs by name, which say the
    columns a step can filter on, and `at_one_date` the inputs whose amounts are held at one date,
    whose years do not add up. A place or party has its name from `labels` with its id after
    it, since a filter step reads the id, and its name alone from then on."""
    refusal = _marked(refused.refusal)
    step = None if refused.path is None else step_at(definition, refused.path)
    name = None if step is None else str(step["as"])
    if none_left(refused):
        which = _step_words(refused.verb, definition) if name is None else f"the step {name}"
        return _sentence(
            f"{which} leaves out every member it reads, so no figure is left. Take a member "
            "out of leave_out."
        )
    if (
        name is not None
        and refusal.code is RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED
        and "periods" in refusal.fix
    ):
        return ratio_years_detail(name, definition, at_one_date=at_one_date)
    if name is not None and "of_several_wholes" in refusal.fix:
        return ratio_wholes_detail(name, definition)
    return _named(_step_detail(refusal, refused.verb, name, definition, lines=lines), labels)


def ratio_of_totals(
    refused: AnalysisRefused,
    definition: Mapping[str, Any],
    *,
    at_one_date: Collection[str],
    most_steps: int,
) -> dict[str, Any] | None:
    """The `inputs` and `steps` that settle the `refused` sum of several years of a ratio in
    `definition` (`divided_totals`), or `None` for any other refusal, where the definition does not
    say how, and where a side reads an input `at_one_date`, whose years do not add up."""
    periods = refused.refusal.fix.get("periods")
    if refused.code is not RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED or not periods:
        return None
    if refused.path is None or (step := step_at(definition, refused.path)) is None:
        return None
    sides = ratio_sides(definition, step["as"])
    if sides is None or inputs_read(definition, sides) & {*at_one_date}:
        return None
    return divided_totals(definition, step["as"], periods=periods, most_steps=most_steps)


def levels_mixed_detail(
    refusal: Refusal,
    *,
    verb: str | None,
    lines: Mapping[str, Lines],
    labels: Labels = _no_labels,
) -> str:
    """What a `place_levels_mixed` refusal of `verb` found, and the change that settles it, with
    names as `step_refusal_detail` gives them."""
    return _named(_levels_mixed(_marked(refusal), verb=verb, lines=lines), labels)


def _marked(refusal: Refusal) -> Refusal:
    """`refusal` with a mark on each side of every id its `fix` names."""

    def marked(value: Any) -> Any:
        if isinstance(value, str):
            return f"{_MARK}{value}{_MARK}"
        return [marked(ref) for ref in value] if isinstance(value, Sequence) else value

    fix = {key: marked(value) if key in _REF_KEYS else value for key, value in refusal.fix.items()}
    return replace(refusal, fix=fix)


def _named(detail: str, labels: Labels) -> str:
    """`detail` with a name for each marked id that has one. Statistical variables are one and
    another where their names do not tell them apart."""
    parts = detail.split(_VARIABLE_MARK)
    if variables := list(dict.fromkeys(parts[1::2])):
        named = labels(sorted(variables))
        told = [name for ref in variables if (name := named.get(ref)) and name != ref]
        apart = len(set(told)) == len(variables)
        words = [f'"{name}"' for name in told] if apart else ["one variable", "another"]
        called = dict(zip(variables, words, strict=False))
        parts[1::2] = [called[ref] for ref in parts[1::2]]
        detail = "".join(parts)
    parts = detail.split(_STATED_MARK)
    parts[1::2] = [_stated_words(stated, labels) for stated in parts[1::2]]
    pieces = "".join(parts).split(_MARK)
    refs = set(pieces[1::2])
    names = labels(sorted(refs)) if refs else {}
    met: set[str] = set()
    for at in range(1, len(pieces), 2):
        ref = pieces[at]
        name = names.get(ref)
        if name and name != ref:
            pieces[at] = name if ref in met else f"{name} ({ref})"
        met.add(ref)
    return "".join(pieces)


def _step_detail(
    refusal: Refusal,
    verb: str | None,
    name: str | None,
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
) -> str:
    step = _step_words(verb, definition) if name is None else f"the step {name}"
    if refusal.code is RefusalCode.PLACE_LEVELS_MIXED:
        return _levels_mixed(refusal, verb=verb, lines=lines)
    if why := _two_measures(refusal, name, definition, lines=lines) or _why_unsummed(
        refusal, name, definition
    ):
        return why
    if refusal.fix.get("predicate_kind") == "place_level":
        return _sentence(
            f"{step} keeps the places of one level, and the level of one it reads is not known. "
            "Leave strict out to drop such a place, or name the places to keep with in."
        )
    if "held" in refusal.fix:
        held = ", ".join(map(repr, refusal.fix["held"])) or "none that is known"
        return _sentence(
            f"{step} keeps {refusal.fix['column']} by {_absent(refusal, name, definition)} that no "
            f"row it reads has. The rows have {held}."
        )
    if totals := refusal.fix.get("totals_left_out"):
        return _sentence(_total_not_divided_by(totals, step=step))
    if _deflated_apart(refusal):
        return _sentence(
            f"the two sides of {step} are in constant prices taken from different deflators. State "
            "current prices in the definitions of both inputs."
        )
    if (sides := refusal.fix.get("sides")) and (
        words := _amounts_apart(sides, refusal, name, definition, step=step)
    ):
        return _sentence(words)
    if (apart := _sides_apart(refusal)) is not None:
        found = next((each for each in definition["steps"] if each["as"] == name), None)
        words = _sides_words(apart, found, definition, step=step, verb=verb, lines=lines)
        return _sentence(words)
    if refusal.code is RefusalCode.STAT_VAR_UNRESOLVED and not refusal.fix.get(
        "distinct_stat_vars"
    ):
        words = _NO_ROWS
    else:
        words = _DETAILS.get(
            refusal.code,
            "{step} cannot use the rows it reads. Add a filter step before it that keeps fewer.",
        )
    present, expected = _cells(refusal)
    column = refusal.fix.get("column", "")
    left_out = [
        _placed(member, of_column, name, definition) for of_column, member in _left_out(refusal)
    ]
    detail = words.format(
        step=step,
        present=present,
        expected=expected,
        period=refusal.fix.get("time_period", "one period"),
        pooled=_pooled_edit(name, definition),
        mean=_OR_A_MEAN if verb in _REDUCING else "",
        member=_stated([left_out[0] if left_out else ""]),
        members=_with_no_row(left_out),
        group=_stated([_placed(refusal.fix.get("group", ""), column, name, definition)]),
        held_by=_some_of(refusal.fix.get("held_by", ()), count=refusal.fix.get("held_by_count", 0)),
    )
    return detail[0].upper() + detail[1:]


def _some_of(refs: Sequence[str], *, count: int) -> str:
    """The first of `refs`, and how many more of the `count` there are."""
    if count > _MOST_NAMED:
        return f"{', '.join(refs[:_MOST_NAMED])} and {count - _MOST_NAMED} more"
    return " and ".join(filter(None, (", ".join(refs[:-1]), *refs[-1:])))


def _with_no_row(members: Sequence[str]) -> str:
    """Who has no row, `members`, as a clause that ends in the row."""
    clause = "which has no row" if len(members) == 1 else "none of which has a row"
    return f"{_stated(members)}, {clause}"


def _left_out(refusal: Refusal) -> list[tuple[str, str]]:
    """The members of `leave_out` that `refusal` is about, each after its column."""
    if members := refusal.fix.get("members"):
        return [(each["column"], each["member"]) for each in members]
    fix = refusal.fix
    return [(fix["column"], fix["member"])] if {"column", "member"} <= fix.keys() else []


@dataclass(frozen=True, slots=True)
class _Place:
    """Where a definition leaves a member out, each number from 0: the step, the entry of its
    `leave_out`, whose `column` it is, and the value of the entry."""

    step: int
    entry: int
    column: str
    value: int


def _place_of(
    member: str, column: str, name: str | None, definition: Mapping[str, Any]
) -> _Place | None:
    """Where `definition` leaves out `member` of the frame's `column`: in the step `name`, else in
    the nearest of the steps it reads, since a step can be refused for what one it reads left out.
    `None` where none of them does, as where an input left it out."""
    word = column_word(column)
    steps = {step["as"]: (number, step) for number, step in enumerate(definition["steps"])}
    reads = [name]
    for read in reads:
        if read not in steps:
            continue
        number, step = steps[read]
        for at, entry in enumerate(step.get("leave_out", ())):
            if entry["column"] == word and member in entry["values"]:
                return _Place(number, at, word, entry["values"].index(member))
        reads += (step[side] for side in ("input", "of") if step.get(side) not in (None, *reads))
    return None


def left_out_pointer(refused: AnalysisRefused, definition: Mapping[str, Any]) -> str | None:
    """The pointer into `{"derive": definition}` of the one member of `leave_out` that `refused` is
    about, or of `leave_out` for several. `None` for another refusal, and where an input left the
    member out."""
    step = None if refused.path is None else step_at(definition, refused.path)
    name = None if step is None else step["as"]
    members = _left_out(refused.refusal)
    if refused.refusal.fix.get("parameter") != "leave_out" or not members:
        return None
    column, member = members[0]
    if (place := _place_of(member, column, name, definition)) is None:
        return None
    at = f"/derive/steps/{place.step}/leave_out"
    return f"{at}/{place.entry}/values/{place.value}" if len(members) == 1 else at


def _placed(member: str, column: str, name: str | None, definition: Mapping[str, Any]) -> str:
    """`member` for `_stated`, with its place in `leave_out` after it, by the stored order that the
    pointer of `left_out_pointer` counts in too."""
    if (place := _place_of(member, column, name, definition)) is None:
        return member
    return f"{member}{_STATED_PLACE}{place.column} {place.value + 1} in the stored leave_out"


def _absent(refusal: Refusal, name: str | None, definition: Mapping[str, Any]) -> str:
    """The values of a `filter` that no row has, by their place in its stored `in`. A caller can
    write any text there, so none is quoted."""
    step = next((each for each in definition["steps"] if each["as"] == name), {})
    stated = step.get("where", {}).get("in", ())
    places = [str(at) for at, value in enumerate(stated, 1) if value in refusal.fix["values"]]
    if not places:
        return "a value"
    return f"value{'s' * (len(places) > 1)} {_listed(places)} of the stored in"


def _stated(refs: Sequence[str]) -> str:
    """The members `refs` that a definition names (`_placed`), marked for `_named`."""
    return f"{_STATED_MARK}{_STATED_BETWEEN.join(refs)}{_STATED_MARK}"


def _stated_words(stated: str, labels: Labels) -> str:
    """The members of `stated`, a text of `_stated`: the first `_MOST_NAMED` by name and id, those of
    them with no name by their place, and how many more there are. One with neither, which an
    input left out, is a member with no name."""
    refs = [each.partition(_STATED_PLACE)[::2] for each in stated.split(_STATED_BETWEEN)]
    first = refs[:_MOST_NAMED]
    names = labels(sorted({ref for ref, _ in first}))
    words = [
        f"{_MARK}{ref}{_MARK}" if names.get(ref) else f"{UNNAMED} ({place})" if place else UNNAMED
        for ref, place in first
    ]
    if more := len(refs) - len(first):
        return f"{', '.join(words)} and {more} more"
    return " and ".join(filter(None, (", ".join(words[:-1]), *words[-1:])))


def ratio_detail(code: RefusalCode, step: Mapping[str, Any]) -> str:
    """Why the `step` of a definition cannot use the ratios it reads: it adds them up
    (`composed_unit_sum_unsupported`) or divides them (`quotient_of_side_unit_unsupported`)."""
    mean = _OR_A_MEAN if step["op"] in _REDUCING else ""
    return _sentence(_DETAILS[code].format(step=f"the step {step['as']}", mean=mean))


def ratio_years_detail(
    name: str, definition: Mapping[str, Any], *, at_one_date: Collection[str]
) -> str:
    """Why the step `name` cannot add several years of a ratio, and how to get the ratio of the
    years together. `at_one_date` are the inputs whose years do not add up either."""
    why = (
        f"The step {name} adds up a ratio over several years, and the sum is not the ratio of "
        "those years together."
    )
    sides = ratio_sides(definition, name)
    if sides is not None and inputs_read(definition, sides) & {*at_one_date}:
        return (
            f"{why} Read one year, or set the step's operation to mean. The amounts it divides "
            "are held at one date, so their years do not add up either."
        )
    two = "the two amounts that the ratio divides" if sides is None else " and ".join(sides)
    return (
        f"{why} Add up {two} over the same years first, then divide the sums with a share step, "
        "or set the step's operation to mean."
    )


def ratio_wholes_detail(name: str, definition: Mapping[str, Any]) -> str:
    """Why the step `name` cannot add ratios of different wholes, and how to get one ratio of them."""
    step = next(each for each in definition["steps"] if each["as"] == name)
    why = (
        f"The step {name} adds up ratios of different wholes, such as the percentages of several "
        "places, and the sum is not the ratio of those wholes together."
    )
    if step["op"] == "compare":
        return f"{why} Set the step's operation to difference to compare the two."
    sides = ratio_sides(definition, name) if step["op"] == "aggregate" else None
    two = "the two amounts that the ratio divides" if sides is None else " and ".join(sides)
    edit = (
        f"{why} Add up {two} first, over the members that have both, then divide the sums with a "
        "share step"
    )
    if step["op"] == "aggregate":
        return f"{edit}, or set the step's operation to mean, max or min."
    return f"{edit}."


def _amounts_apart(
    sides: Mapping[str, Mapping[str, Any]],
    refusal: Refusal,
    name: str | None,
    definition: Mapping[str, Any],
    *,
    step: str,
) -> str | None:
    """What each of the `sides` of `step`, amounts of money by slot (`compared_units`), is in, and
    the edits that put them in one unit. `None` where a unit that both definitions state does."""
    at = next((each for each in definition["steps"] if each["as"] == name), None)
    read = {"its input": next(iter(sides.values()))}
    if at is not None:
        # A step names its input before the data it takes with it, whichever the engine reads first.
        by_member = {side_of(at, slot): about for slot, about in sides.items()}
        read = {str(at[member]): by_member[member] for member in sorted(by_member)}
    if unlike_at := refusal.fix.get("unlike_at"):
        return _no_one_base_year(
            read, unlike_at, elsewhere=refusal.fix["alike_elsewhere"], step=step
        )
    if refusal.fix.get("places_apart"):
        each = " and ".join(read)
        own = "in the local currency of each place, which no definition converts"
        if any(about.get("of_each_base_year") for about in read.values()):
            own = "at constant prices whose base year is each place's own"
        rates = [side for side, about in read.items() if about.get("rate")]
        dollars = [] if rates else [_in_dollars(side, about) for side, about in read.items()]
        way = f", or read {' and '.join(filter(None, dollars))}" if dollars and all(dollars) else ""
        if refusal.code is RefusalCode.UNIT_HETEROGENEOUS:
            ranks = at is not None and at["op"] == "rank"
            does = (
                "ranks several places together" if ranks else "puts several places into one figure"
            )
            edit = (
                "Keep one place with a filter step before it" if ranks else "Keep the places apart"
            )
            if year := refusal.fix.get("shared_from"):
                before = refusal.fix["places_before"]
                places = (
                    f"{len(before)} of them"
                    if len(before) > _MOST_NAMED
                    else _listed([f"{_MARK}{place}{_MARK}" for place in before])
                )
                own = (
                    f"in the currency they share, which {places} did not use in every year it reads"
                )
                edit = (
                    f"Give {step} a period that starts in {year} or later"
                    if ranks
                    else f"Keep the periods from {year} with a filter step before it"
                )
            return f"{step} {does}, and {each} is {own}. {edit}{way}."
        two = None not in {about["place"] for about in read.values()}
        edit = "Use figures of one place on both sides" if two else "Pair the two sides by place"
        if not two and (dropped := _without_the_place(definition, read)):
            edit = (
                f"Keep place in the by of {' and '.join(dropped)}, and pair the two sides by place"
            )
        since = f"{each} {'is' if len(read) == 1 else 'are'} {own}"
        if rates:
            since = f"{rates[0]} converts the currency of its own place alone"
        return f"{step} needs both sides at one place, since {since}. {edit}{way}."
    if all(about.get("convertible") for about in read.values()):
        return None
    found = " and ".join(f"{side} is {_in_words(about)}" for side, about in read.items())
    needs = f"{step} needs both sides in one currency at the same prices, and {found}."
    if len(read) == 1:
        return f"{needs} Use another series."
    edits = []
    for side, about in read.items():
        current = (about["currency"], about["prices"]) == ("USD", "current")
        if edit := _in_dollars(side, about):
            edits.append(f"read {edit}")
        elif about["convertible"] and not current:
            edits.append(f"state current US dollars in the definition of {side}")
        elif about["vouched"]:
            edits.append(
                f"state current US dollars in the definition of {side}, only if you know that its "
                "figures are at current prices, since the data does not say so"
            )
        elif not current:
            alike = (
                f"other series of the {about['collection']} in the same currency and prices"
                if about["collection"]
                else "figures of the same series"
            )
            return (
                f"{needs} The data has no series of {side} in current US dollars, so use {side} "
                f"with {alike} alone."
            )
    joined = ", and ".join(edits)
    return f"{needs} {joined[0].upper()}{joined[1:]}." if edits else needs


def _no_one_base_year(
    read: Mapping[str, Mapping[str, Any]], places: Sequence[str], *, elsewhere: bool, step: str
) -> str:
    """Why `step` cannot take the sides it `read` together at `places`, in constant prices of no one
    base year there, and the edits: to leave those places out where the sides have others
    (`elsewhere`), and the series to read in their place. Constant US dollars are named only where
    both sides have them at each of `places`."""
    named = _listed([f"{_MARK}{place}{_MARK}" for place in places])
    dollars = [
        None
        if set(places) & set(about["without_constant_dollars"])
        else _named_for(side, about, "in_constant_dollars")
        for side, about in read.items()
    ]
    edits = []
    if elsewhere:
        edits.append(f"leave out {named} with a filter step that keeps the other places")
    if all(dollars):
        edits.append(f"read {' and '.join(filter(None, dollars))}, in constant US dollars")
    edits.append("read both sides in current local currency")
    joined = ", or ".join(edits)
    return (
        f"{step} needs both sides at constant prices of one base year, and the series in local "
        f"currency that {' and '.join(read)} read have no one base year for {named}. "
        f"{joined[0].upper()}{joined[1:]}."
    )


def _without_the_place(definition: Mapping[str, Any], read: Iterable[str]) -> list[str]:
    """The aggregates under the inputs or steps `read` whose rows have no place."""
    steps = {step["as"]: step for step in definition["steps"]}
    found: dict[str, None] = {}
    left = [name for name in read if name in steps]
    while left:
        step = steps[left.pop(0)]
        if step["op"] == "aggregate" and "place" not in step["by"]:
            found[step["as"]] = None
        left += [step[side] for side in ("input", "of") if step.get(side) in steps]
    return list(found)


def _in_dollars(side: str, about: Mapping[str, Any]) -> str | None:
    """The series to read in place of `side`, for its measure in current US dollars."""
    return _named_for(side, about, "in_dollars")


def _named_for(side: str, about: Mapping[str, Any], key: str) -> str | None:
    """The series that `about` has under `key`, to read in place of `side`."""
    series = about.get(key)
    of = f"the amounts of {side}" if about.get("quotient") else side
    return f"{_MARK}{series}{_MARK} for {of}" if series else None


def _in_words(about: Mapping[str, Any]) -> str:
    """The currency and prices of an amount of money, "in US dollars at current prices"."""
    currency = {
        "USD": "US dollars",
        "international": "purchasing-power dollars",
        "local": "the local currency of each place",
        None: "a currency that the data does not name",
    }.get(about["currency"], about["currency"])
    if about["prices"] is None:
        return f"in {currency} at prices that the data does not state"
    if about["prices"] == "current":
        return f"in {currency} at current prices"
    if about["base_year"] is None:
        return f"in {currency} at constant prices, whose base year the data does not state"
    return f"in {currency} at constant {about['base_year']} prices"


def _deflated_apart(refusal: Refusal) -> bool:
    """Whether the sides of a `cross_frame_unit_mismatch` differ by nothing but whose prices
    deflated them, which no unit stated in constant prices settles."""
    if refusal.code is not RefusalCode.CROSS_FRAME_UNIT_MISMATCH:
        return False
    units = (unit for key, unit in refusal.fix.items() if key not in _SAID_OF_SIDES)
    left, right = map(unit_cell_from_json, units)
    return left is not None and right is not None and deflated_apart(left, right)


def _cells(refusal: Refusal) -> tuple[int, int]:
    """The cells present and expected in the grid of a `coverage_insufficient` refusal, whose `fix`
    states the share present, under half, and the count missing. Zeros for any other."""
    if refusal.code is not RefusalCode.COVERAGE_INSUFFICIENT:
        return 0, 0
    missing = refusal.fix["skipped_cell_count"]
    expected = round(missing / (1 - refusal.fix["realised_coverage_fraction"]))
    return expected - missing, expected


type _Stated = tuple[list[tuple[bool, str]], list[tuple[bool, str]]]


@dataclass(frozen=True, slots=True)
class _Apart:
    """The `periods` of each side of a pair that matches in none, `shared` where the sides have one
    in common all the same, for unlike members, the years each side alone has no row in, and what each
    input measures, by its `label` or its `variable`."""

    periods: tuple[Sequence[str], Sequence[str]]
    shared: bool
    missing: tuple[Sequence[int], Sequence[int]] = ((), ())
    measures: Mapping[str, Mapping[str, str | None]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Side:
    """One side of a pair: its `name`, its `periods` as its rows have them, whether each line has
    one value for several years (`covers`), whether its periods are the years of each line's
    highest or lowest value (`peak`), and whether a stored calculation made it so (`stored`)."""

    name: str
    periods: Sequence[str]
    covers: bool = False
    peak: bool = False
    stored: bool = False

    @property
    def latest(self) -> str:
        return max(self.periods).replace("/", " to ")


def _side(
    name: str,
    periods: Sequence[str],
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
) -> _Side:
    """The side `name` of a step of `definition`, by the step or input that gave its `periods`."""
    steps = {each["as"]: each for each in definition["steps"]}
    at = name
    while (step := steps.get(at)) and step["op"] != "growth" and years_operation(step) is None:
        at = step["input"]
    span = any(map(is_interval, periods))
    if step is not None:
        peak = step["op"] == "aggregate" and years_operation(step) in ("max", "min")
        return _Side(name, periods, covers=not peak, peak=peak)
    stored = at in lines and lines[at].spans
    # A total of one year has one period, and the peaks of several lines have several.
    peak = stored and not span and len(periods) > 1
    return _Side(name, periods, covers=span or (stored and not peak), peak=peak, stored=stored)


def _sides_words(
    apart: _Apart,
    found: Mapping[str, Any] | None,
    definition: Mapping[str, Any],
    *,
    step: str,
    verb: str | None,
    lines: Mapping[str, Lines],
) -> str:
    """Why the sides of `step`, the step `found` of `definition`, match in no period, and the edit
    that gives them one."""
    names = ["one side", "the other"]
    if found is not None:
        names = [found["input"], found["of"]]
        if DATA_SIDE.get(verb or "") == "right":
            names.reverse()
    first, second = (
        _side(*each, definition, lines=lines) for each in zip(names, apart.periods, strict=True)
    )
    if peaks := [side.name for side in (first, second) if side.peak]:
        return (
            f"in {step}, {' and '.join(peaks)} {'keep' if len(peaks) > 1 else 'keeps'} the year of "
            "each member's highest or lowest value, and no member has a figure for the same year "
            "on both sides. Read one year on both sides, or the sum or the mean of the same years."
        )
    word = period_word((*first.periods, *second.periods))
    if set(distinct_time_grains(first.periods)).isdisjoint(distinct_time_grains(second.periods)):
        return (
            f"the two sides of {step} have periods of different lengths: {first.name} has "
            f"{period_word(first.periods)}s, and {second.name} {period_word(second.periods)}s. "
            "Read figures for periods of one length on both sides."
        )
    stated = ([], []) if found is None else _periods_of_sides(definition, found)
    if apart.shared:
        why = (
            f"no member has a figure on both sides of {step} in the same {word}. Choose other "
            "members"
        )
        if not any(stated):
            return f"{why}."
        return f"{why}, or state one {word} on both sides in which the same members have figures."
    if first.covers and second.covers:
        lacking = "".join(
            f"{side.name} has no figure{_measure_of(side.name, apart, definition)} for "
            f"{', '.join(map(str, years))}. "
            for side, years in zip((first, second), apart.missing, strict=True)
            if years
        )
        return (
            f"the two sides of {step} cover different {word}s: {first.name} covers {first.latest}, "
            f"and {second.name} {second.latest}. {lacking}"
            f"{_one_span(first, second, stated, word=word)}"
        )
    if first.covers or second.covers:
        one, other = (first, second) if first.covers else (second, first)
        return (
            f"{step} cannot match one value for several {word}s with a value for each {word}: "
            f"{one.name} covers {one.latest}, and the latest {word} of {other.name} is "
            f"{other.latest}. Give both sides one value for the same {word}s, or both a value for "
            f"each {word}."
        )
    why = (
        f"the two sides of {step} have no {word} in common. The latest {word} of {first.name} is "
        f"{first.latest}, and of {second.name} {second.latest}. "
    )
    if any(relative for relative, _ in stated[0]) != any(relative for relative, _ in stated[1]):
        return why + f"Take the latest {word} on both sides, or state one {word} that both have."
    if stated[0] != stated[1]:
        return why + "State the same period on both sides, one that both have figures for."
    return why + "Give their inputs windows that overlap."


def _measure_of(name: str, apart: _Apart, definition: Mapping[str, Any]) -> str:
    """The measure of the one input that the side `name` of `definition` reads, where it is known."""
    steps = {each["as"]: each for each in definition["steps"]}
    while (step := steps.get(name)) and "of" not in step:
        name = step["input"]
    found = apart.measures.get(name, {})
    if label := found.get("label"):
        return f' of "{label}"'
    variable = found.get("variable")
    return f" of {_MARK}{variable}{_MARK}" if variable else ""


def _one_span(first: _Side, second: _Side, stated: _Stated, *, word: str) -> str:
    """The edit that gives two sides of one value each the same years, those both cover where they
    have some in common."""
    spans = [max(side.periods).split("/") for side in (first, second)]
    start, end = max(span[0] for span in spans), min(span[-1] for span in spans)
    both = None
    if start <= end:
        both = start if start == end else f"{start} to {end}"
    if first.stored or second.stored:
        such = f", such as {both}, which both cover" if both else ""
        return f"Read calculations that cover the same {word}s{such}."
    if all(stated) and stated[0] != stated[1]:
        return (
            "State the same period on both sides, "
            f"{f'such as {both}, which both cover' if both else 'one that both have figures for'}."
        )
    between = (
        f"from {start} to {end}, which both cover"
        if both
        else (f"from a first to a last {word} that both have figures for")
    )
    return f"Put the same filters on period under both sides, {between}."


def _periods_of_sides(definition: Mapping[str, Any], step: Mapping[str, Any]) -> _Stated:
    """The periods that the steps under each side of the two-sided `step` state, each with whether
    it counts from the latest one."""
    steps = {each["as"]: each for each in definition["steps"]}

    def under(name: str) -> set[tuple[bool, str]]:
        if (each := steps.get(name)) is None:
            return set()
        stated = stated_period(each)
        own = set() if stated is None else {(relative_periods(each), str(stated))}
        return own.union(*(under(each[side]) for side in ("input", "of") if side in each))

    return sorted(under(step["input"])), sorted(under(step["of"]))


def _sides_apart(refusal: Refusal) -> _Apart | None:
    """The sides of a pair that matches in no period. `None` for any other refusal, and where a
    side has no rows. A refusal of a latest period is raised before any step runs, so it names no
    step, and gives the latest period of the inputs under each side."""
    fix = refusal.fix
    match refusal.code:
        case RefusalCode.ROLLING_ANCHOR_UNRESOLVED:
            if (latest := fix.get("latest_periods")) is None:
                return None
            first, second = latest
            shared = "latest_shared_period" in fix
            return _Apart(([first], [second]), shared=shared)
        case RefusalCode.COMPARISON_PERIODS_DISJOINT | RefusalCode.SHARE_OF_GRAIN_MISMATCH:
            sides = [periods for key, periods in fix.items() if key.endswith("_periods")]
            if len(sides) != 2 or not all(sides):
                return None
            years = fix.get("years_missing") or {}
            return _Apart(
                (sides[0], sides[1]),
                shared=bool({*sides[0]} & {*sides[1]}),
                missing=(years.get("numerator", ()), years.get("denominator", ())),
                measures=fix.get("measures") or {},
            )
    return None


def _why_unsummed(refusal: Refusal, name: str | None, definition: Mapping[str, Any]) -> str | None:
    """Why the variables of an input that the step `name` reads do not add up, as the build found
    (`stored_versions.StoredVersions.explains`), and the datasets to make in its place. With no `name`, the
    build met it as it read the input, for the first step over it that is no filter."""
    found: Mapping[str, Mapping[str, Any]] = refusal.fix.get("unsummed") or {}
    if not found:
        return None
    inputs = {
        key: value["dataset"] if isinstance(value, Mapping) else value
        for key, value in definition["inputs"].items()
    }
    read: dict[str, set[str]] = {key: {key} for key in inputs}
    for step in definition["steps"]:
        read[step["as"]] = set().union(*(read[step[at]] for at in ("input", "of") if at in step))
    over = [name] if name else [s["as"] for s in definition["steps"] if s["op"] != "filter"]
    for step_name in over:
        for source in sorted(read[step_name]):
            if (why := found.get(inputs[source])) is None:
                continue
            column = why["column"]
            return (
                f"The step {step_name} reads several codes of {column} from {source}, which "
                f"are not declared to add up. Set shape.slots.{column} of that dataset to one "
                "code, or to a set of codes for a line for each."
            )
    return None


def _two_measures(
    refusal: Refusal,
    name: str | None,
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
) -> str | None:
    """The two measures that the step `name` reads from one input, as the build found
    (`row_measures.RowMeasures.refusal`), and the datasets to make in its place. `None` where the
    two are the sides of a join under it, each a dataset of its own already."""
    why: Mapping[str, Any] | None = refusal.fix.get("two_measures")
    if why is None or name is None:
        return None
    steps = {str(step["as"]): step for step in definition["steps"]}
    # Every step but a filter and a join gives rows of one variable.
    source = str(steps[name][side_of(steps[name], str(refusal.fix["slot"]))])
    while source in steps:
        if steps[source]["op"] == "join":
            return None
        source = str(steps[source]["input"])
    stated = " and ".join(
        f"{value or 'not stated'} in {_VARIABLE_MARK}{variable}{_VARIABLE_MARK}"
        for value, variable in zip(why["values"], why["variables"], strict=True)
    )
    member = SHAPE_FIELDS.get(why["property"], f"slots.{why['property']}")
    # The two of a calculation can be of datasets that it was made from, as a join's are.
    edit = (
        f"Make one dataset for each measure, told apart by shape.{member}."
        if lines[source].base
        else f"Read one dataset for each measure in place of {source}."
    )
    return (
        f"The step {name} reads two measures from {source}, which it cannot put into one figure: "
        f"{why['property']} is {stated}. {edit}"
    )


def _pooled_edit(name: str | None, definition: Mapping[str, Any]) -> str:
    """The edit that makes the share `name` of `definition`, or any where it names none, pooled.
    A share by a map is keyed, so its `by` changes as well."""
    mapped = any(
        isinstance(step.get("by"), Mapping)
        for step in definition["steps"]
        if step["op"] == "share" and name in (None, step["as"])
    )
    return (
        "set by to the input's columns alone, with no map, and match to pooled,"
        if mapped
        else "set match to pooled"
    )


def _step_words(verb: str | None, definition: Mapping[str, Any]) -> str:
    """The step that runs `verb`, by its name where one step alone does."""
    names = [] if verb is None else steps_running(definition, verb)
    return f"the step {names[0]}" if len(names) == 1 else "a step"


def _levels_mixed(refusal: Refusal, *, verb: str | None, lines: Mapping[str, Lines]) -> str:
    fix = refusal.fix
    role = enrichment_role(str(fix["column"]), roles=TYPED_ROLES)
    word = "place" if role is None else party_word(role)
    is_party = role in PARTY_ROLES
    # A step cannot filter on a flow role its input's definition does not name.
    unnamed = [name for name, line in lines.items() if is_party and word not in line.names]
    opening = f"add {word} to open_roles in the definition of {_inputs(unnamed)}"
    first = f"{opening}, then " if unnamed else ""
    if is_party and (members := fix.get("example_members")):
        one = len(members) == 1
        return (
            f"The {word} column has {_listed(members)}, and it is not known whether "
            f"{'it is a single party or a total' if one else 'they are single parties or totals'} "
            f"of others, so a sum could count amounts twice. "
            f"{_sentence(f'{first}add a filter step on {word}')} that leaves "
            f"{'it' if one else 'them'} out."
        )
    if is_party and not fix.get("types"):
        return (
            f"The rows come from an earlier step, which does not say which {word}s are totals of "
            "others, so a sum could count amounts twice. Sum the input itself in one step, or "
            f"{first}add a filter step on {word} that keeps one."
        )
    detail = (
        f"The {word} column has members that may include one another, so they cannot be "
        f"ranked or summed together. {_sentence(f'{first}add a filter step on {word}')} that "
        f"keeps members of one level{'' if is_party else ', such as place_level Country'}"
    )
    return f"{detail}, or keep {word} in the step's by." if verb == _AGGREGATE else f"{detail}."


def _inputs(names: Sequence[str]) -> str:
    return f"the {'input' if len(names) == 1 else 'inputs'} {_listed(names)}" if names else ""


def _total_not_divided_by(totals: Sequence[str], *, step: str) -> str:
    one = len(totals) == 1
    return (
        f"{step} divides {_listed(totals)}, left out of its of input as "
        f"{'a group total' if one else 'group totals'}, because "
        f"{GROUP_TOTAL_REASON}. Filter the of input to "
        f"keep {'that total' if one else 'one of those totals'} alone"
        f"{'' if one else ', and divide the same one by it'}."
    )


def _listed(names: Sequence[str]) -> str:
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


__all__ = [
    "Labels",
    "left_out_pointer",
    "levels_mixed_detail",
    "ratio_detail",
    "ratio_of_totals",
    "ratio_wholes_detail",
    "ratio_years_detail",
    "step_refusal_detail",
]
