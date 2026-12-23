"""What a derived build says when one of its steps refuses the data it reads.

The analysis engine words a refusal for a caller of its own operations, by frame references and
parameters a v2 definition does not have. `step_refusal_detail` words each refusal a build can
reach by the definition's steps, columns and inputs, with a change to the definition that
settles it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, TYPED_ROLES, enrichment_role
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import step_at, steps_running
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

_AXIS_WORDS = {"origin": "provider", "destination": "recipient"}

# The verbs that name the column they group by in `by`.
_AGGREGATE = "aggregate"

_NO_ROWS = (
    "{step} reads no rows: the step or input before it keeps none. Change that filter, or widen "
    "the input's window."
)

# What each refusal found and the change that settles it, by code. `{step}` names the step.
_DETAILS: Mapping[RefusalCode, str] = {
    RefusalCode.STAT_VAR_UNRESOLVED: (
        "{step} reads rows of more than one variable, which it cannot put into one figure. Bind "
        "the slots that tell the variables apart in the input's definition, or add variable to "
        "the step's by."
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
        "The two sides of {step} have no period in common. Give their inputs windows that overlap."
    ),
    RefusalCode.SHARE_OF_GRAIN_MISMATCH: (
        "The two sides of {step} have no period in common. Give their inputs windows that overlap."
    ),
    RefusalCode.COMPARE_NO_KEY_MATCHED: (
        "No member of one side of {step} is on the other. Use inputs that have the same members."
    ),
    RefusalCode.SUM_OF_NO_KEY_MATCHED: (
        "No member of one side of {step} is on the other. Use inputs that have the same members."
    ),
    RefusalCode.SHARE_OF_KEY_UNMATCHED: (
        "No member {step} divides is on the side it divides by. Use inputs that have the same "
        "members, or set match to pooled to divide by the total of the other side."
    ),
    RefusalCode.QUOTIENT_OF_NO_KEY_MATCHED: (
        "No member {step} divides is on the side it divides by. Use inputs that have the same "
        "members, or set match to pooled to divide by the total of the other side."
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
        "then divide the sums with a share step."
    ),
    RefusalCode.COVERAGE_INSUFFICIENT: (
        "{step} would read too few of the values its members and periods should have. Add a "
        "filter step that keeps the members or periods with data."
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
        "could not be told apart. Join two different variables."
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
    "amounts_of",
    "counted_beside",
    "example_members",
    "member_in_some_years_of",
    "places",
    "shared_member",
    "total",
    "totals_left_out",
)
# Encloses an id in a detail until its name is put beside it.
_MARK = "\x00"


def _no_labels(_refs: Collection[str]) -> Mapping[str, str]:
    return {}


def step_refusal_detail(
    refused: AnalysisRefused,
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
    labels: Labels = _no_labels,
) -> str:
    """What the step of `definition` that raised `refused` found, and a change to the definition
    that settles it. `lines` are the lines of the definition's inputs by name, which say the
    columns a step can filter on. A place or party has its name from `labels` with its id after
    it, since a filter step reads the id, and its name alone from then on."""
    refusal = _marked(refused.refusal)
    step = None if refused.path is None else step_at(definition, refused.path)
    name = None if step is None else str(step["as"])
    return _named(_step_detail(refusal, refused.verb, name, definition, lines=lines), labels)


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
    """`detail` with a name for each marked id that has one."""
    pieces = detail.split(_MARK)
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
    if "places" in refusal.fix:
        return _sentence(_overlapping_places(refusal.fix, step=step, verb=verb))
    if "amounts_of" in refusal.fix:
        return _sentence(_shared_amounts(refusal.fix, step=step))
    if refusal.code is RefusalCode.PLACE_LEVELS_MIXED:
        return _levels_mixed(refusal, verb=verb, lines=lines)
    if totals := refusal.fix.get("totals_left_out"):
        return _sentence(_total_not_divided_by(totals, step=step))
    if refusal.code is RefusalCode.STAT_VAR_UNRESOLVED and not refusal.fix.get(
        "distinct_stat_vars"
    ):
        words = _NO_ROWS
    else:
        words = _DETAILS.get(
            refusal.code,
            "{step} cannot use the rows it reads. Add a filter step before it that keeps fewer.",
        )
    detail = words.format(step=step, period=refusal.fix.get("time_period", "one period"))
    return detail[0].upper() + detail[1:]


def _step_words(verb: str | None, definition: Mapping[str, Any]) -> str:
    """The step that runs `verb`, by its name where one step alone does."""
    names = [] if verb is None else steps_running(definition, verb)
    return f"the step {names[0]}" if len(names) == 1 else "a step"


def column_word(role: str | None) -> str:
    """The word a definition names the column of `role` by."""
    if role is None:
        return "place"
    return _AXIS_WORDS.get(role_key_axis(role) or "", "place")


def _levels_mixed(refusal: Refusal, *, verb: str | None, lines: Mapping[str, Lines]) -> str:
    fix = refusal.fix
    role = enrichment_role(str(fix["column"]), roles=TYPED_ROLES)
    word = column_word(role)
    is_party = role in PARTY_ROLES
    # A step cannot filter on a flow role its input's definition does not name.
    unnamed = [name for name, line in lines.items() if is_party and word not in line.names]
    opening = f"add {word} to open_roles in the definition of {_inputs(unnamed)}"
    if "total" in fix:
        found = _unsettled_total(fix, word=word)
        if unnamed:
            return f"{found} {_sentence(opening)}, which leaves group totals out."
        return (
            f"{found} Add a filter step on {word} that keeps {fix['total']} alone or the others "
            f"alone. An input that lists {word} in open_roles can set party_totals to left_out."
            + (f" Or keep {word} in the step's by." if "counted_beside" in fix else "")
        )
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
        "keeps members of one level"
    )
    return f"{detail}, or keep {word} in the step's by." if verb == _AGGREGATE else f"{detail}."


def _inputs(names: Sequence[str]) -> str:
    return f"the {'input' if len(names) == 1 else 'inputs'} {_listed(names)}" if names else ""


def _total_not_divided_by(totals: Sequence[str], *, step: str) -> str:
    one = len(totals) == 1
    return (
        f"{step} divides {_listed(totals)}, left out of its of input as "
        f"{'a group total' if one else 'group totals'}, because rows beside "
        f"{'it' if one else 'them'} there can include the same amounts. Filter the of input to "
        f"keep {'that total' if one else 'one of those totals'} alone"
        f"{'' if one else ', and divide the same one by it'}."
    )


def _overlapping_places(fix: Mapping[str, Any], *, step: str, verb: str | None) -> str:
    first, second = fix["places"]
    shared = fix["shared_member"]
    if (group := fix["member_in_some_years_of"]) is not None:
        found = (
            f"{step} would add up {first} and {second}, and "
            f"{_in_some_years(shared, group, (first, second))}, so it could count amounts twice."
        )
        fixes = "Add a filter step on place that keeps one of the two"
        return (
            f"{found} {fixes}, or keep place in the step's by."
            if verb == _AGGREGATE
            else f"{found} {fixes}."
        )
    if shared is None:
        found = (
            f"{step} would add up {first} and {second}, and the members of {first} are not all "
            "known, so it could count amounts twice."
        )
    elif shared in fix["places"]:
        whole = first if shared == second else second
        found = (
            f"{step} would add up {first} and {second}, and {whole} includes {shared}, so amounts "
            "would count twice."
        )
    else:
        found = (
            f"{step} would add up {first} and {second}, which both include {shared}, so amounts "
            "would count twice."
        )
    fixes = "Add a filter step on place that keeps places apart from one another"
    return (
        f"{found} {fixes}, or keep place in the step's by."
        if verb == _AGGREGATE
        else f"{found} {fixes}."
    )


def _in_some_years(shared: str, group: str, refs: tuple[str, str]) -> str:
    """That `shared`, which has left `group`, may be counted in both of `refs`."""
    if shared in refs:
        return f"{group} may include {shared}, which was in the group in some years"
    return f"both may include {shared}, which was in {group} in some years"


def _shared_amounts(fix: Mapping[str, Any], *, step: str) -> str:
    if not fix["amounts_of"]:
        return (
            f"{step} reads values of an input that was itself computed, and what they add up is "
            "not known, so the result could count amounts twice. Read the datasets that input was "
            "made from and repeat its steps here, or make that input from fewer rows."
        )
    first, second = fix["amounts_of"]
    shared = fix["shared_member"]
    taken = fix.get("taken_away", False)
    # The step may be a difference, which adds what an earlier step took away.
    opening = (
        f"the result of {step} would {'take away' if taken else 'count'} two values for "
        f"{fix['period']}"
    )
    twice = "amounts would be taken away twice" if taken else "amounts would count twice"
    if fix.get("in_part"):
        found = (
            f"{opening}, one that counts {first} and one that counts {second}. At least one of the "
            "two is a mean, a share, a largest or smallest value or a relative growth, so how "
            "often it counts an amount is not known, and the result could count amounts twice."
        )
    elif fix.get("same_data"):
        named = f" for {first}" if first else ""
        found = f"{opening} that both count the same data{named}, so {twice}."
    elif first == second:
        found = f"{opening} that both include {first}, so {twice}."
    elif (group := fix["member_in_some_years_of"]) is not None:
        found = (
            f"{opening}, one with {first} and one with {second}, and "
            f"{_in_some_years(shared, group, (first, second))}, so it could count amounts twice."
        )
    elif shared is None:
        found = (
            f"{opening}, one with {first} and one with {second}, and it is not known whether those "
            "share members, so it could count amounts twice."
        )
    elif shared in (first, second):
        whole = first if shared == second else second
        found = (
            f"{opening}, one with {first} and one with {second}, and {whole} includes {shared}, so "
            f"{twice}."
        )
    else:
        found = (
            f"{opening}, one with {first} and one with {second}, which both include {shared}, so "
            f"{twice}."
        )
    return f"{found} Leave one of the two out."


def _unsettled_total(fix: Mapping[str, Any], *, word: str) -> str:
    if other := fix.get("counted_beside"):
        return (
            f"{fix['total']} is a group total beside {other}, and a mean, max or min would count "
            f"it as one {word}."
        )
    total, value, period = fix["total"], fix["total_value"], fix["period"]
    others, count = _listed(fix["example_members"]), fix["member_count"]
    beside = f"the {count} {word}s beside it" if count > 3 else others
    if fix["parties_value"] is None:
        return (
            f"In {period}, {total} may include the same amounts as {beside}, so a sum could "
            "count them twice."
        )
    added = f"{'is' if count == 1 else 'add up to'} {fix['parties_value']:,.10g}"
    if not fix["members_known"]:
        return (
            f"In {period}, {total} is {value:,.10g}, and {beside} {added}. It is not known "
            f"whether {total} includes {'that amount' if count == 1 else 'those amounts'}, so a "
            "sum could count them twice."
        )
    return (
        f"In {period}, {total} is {value:,.10g}, and {beside} {added}. A sum of them all "
        f"would count amounts twice, and a sum without {total} would not match it."
    )


def _listed(names: Sequence[str]) -> str:
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]


__all__ = ["Labels", "column_word", "levels_mixed_detail", "step_refusal_detail"]
