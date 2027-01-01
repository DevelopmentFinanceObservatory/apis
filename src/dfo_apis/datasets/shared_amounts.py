"""What a `/v2` figure says, or why it is refused, where it may count the same amounts twice. A sure
double count is refused and a possible one warned of.

Sentences name series and places by the labels a reader sees and never by id. A cause always has a
sentence, because the functions here make every refusal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from dfo_analysis_engine.kernel.memberships import CountedTwice, SeriesRelation
from dfo_analysis_engine.refusal import RefusalCode

AMOUNTS_OVERLAP = "amounts_overlap"
"""Also warns of a share whose whole may lack its part and of an unchecked base year."""

AMOUNTS_OVERLAP_SEVERITY = "warn"

type Labels = tuple[str, str]
"""The first label includes the second where one series includes the other."""

type AddedOverYears = Literal["money", "people", "not_known"]
GROUP_TOTAL_REASON = "a group total can include the same amounts as the figures beside it"
_AS_A_RATIO = 'To divide one by the other as a ratio, send operation "quotient".'


class SharedAmountsCause(StrEnum):
    """The causes of `derive_step_invalid` for a step that surely misstates what it counts."""

    SERIES_COUNTED_TWICE = "series_counted_twice"
    STOCK_ADDED_OVER_YEARS = "stock_added_over_years"
    SHARE_PART_OUTSIDE = "share_part_outside"


STORED_FAULTS: Mapping[str, str] = {
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value: (
        "Values in different units, such as two currencies or the prices of two years, are combined."
    ),
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND.value: (
        "Values that have a unit are combined with values whose unit the data does not state."
    ),
    RefusalCode.UNIT_HETEROGENEOUS.value: (
        "Values in different units, such as the currencies of two countries, are put into one figure."
    ),
    RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value: (
        "Percentages or other ratios of several years, or of different wholes such as several places, "
        "are added into one figure."
    ),
}
"""What a stored version with each fault says of itself, naming no step or input, as a warning
cannot.
"""


REFUSED_REASONS: Mapping[str, str] = {
    **{cause.value: cause.value for cause in SharedAmountsCause},
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value: "unlike_units",
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND.value: "unlike_units",
    RefusalCode.UNIT_HETEROGENEOUS.value: "unlike_units",
    RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value: "ratio_added_over_years",
}
"""The `stale_reason` a component states while its dataset's next version stays refused."""


def certain_cause(problem: Mapping[str, object]) -> str | None:
    """The cause of a certain fault, `None` for any other. A limit or fault of the service can be
    removed by a later deployment, so recording it would hold the dataset back.
    """
    cause = problem.get("cause") or problem.get("code")
    return str(cause) if cause in {*SharedAmountsCause, *STORED_FAULTS} else None


@dataclass(frozen=True, slots=True)
class SharedAmountsRefusal:
    """Why a step is refused. A stored version's caution states the `fault` alone, as its reader
    cannot change the step.
    """

    cause: SharedAmountsCause
    fault: str
    edit: str
    amounts: tuple[str, ...]

    @property
    def detail(self) -> str:
        return f"{self.fault} {self.edit}"


def series_counted_twice(
    labels: Labels, relation: SeriesRelation, *, in_one_input: bool = False
) -> SharedAmountsRefusal:
    if in_one_input:
        edit = "Pick one of the two in the input that has both."
    else:
        includes = _told_apart(labels) and relation is SeriesRelation.INCLUDES
        edit = f"Use {labels[0]} alone" if includes else "Use one of the two"
        if relation is not SeriesRelation.EQUAL:
            edit += ', or send operation "difference" to compare them'
        edit += "."
    return SharedAmountsRefusal(
        SharedAmountsCause.SERIES_COUNTED_TWICE,
        f"{_opening(_related(labels, relation, both=_both(labels)))}, so adding the two counts "
        "the same amounts twice.",
        edit,
        named_amounts(*labels),
    )


def amount_added_twice(
    label: str,
    periods: Sequence[str],
    *,
    in_every_period: bool = False,
    name: str = "",
    role: str = "",
) -> SharedAmountsRefusal:
    """The refusal of a step that adds one amount of series `label` twice."""
    where = f"for {_listed(periods)} is in two of the sums added here"
    if in_every_period and len(periods) > 1:
        period = "year" if all(len(each) == 4 for each in periods) else "period"
        where = f"is in two of the sums added here in every {period} that has it"
    amount = amount_of(label, name, role=role) if name else label or "One amount"
    return SharedAmountsRefusal(
        SharedAmountsCause.SERIES_COUNTED_TWICE,
        f"{_opening(amount)} {where}, so adding them counts it twice.",
        "Leave it out of one of the two, so that it is read once.",
        (amount,) if label else (),
    )


_MOST_PERIODS_NAMED = 3


def _listed(periods: Sequence[str]) -> str:
    if len(periods) > _MOST_PERIODS_NAMED:
        return f"{len(periods)} periods from {periods[0]} to {periods[-1]}"
    if len(periods) == _MOST_PERIODS_NAMED:
        return f"{', '.join(periods[:-1])}, and {periods[-1]}"
    return " and ".join(periods)


_AT_ONE_DATE = "an amount at one date, such as a debt owed at the end of a year"
_AGAIN = "may count some amounts more than once"
_NO_TRUE_SHARE = "may not be a true share"


def stock_added_over_years(label: str, *, part: str = "") -> SharedAmountsRefusal:
    inside = part if part != label else ""
    has = f", and includes {inside}" if inside else ""
    return SharedAmountsRefusal(
        SharedAmountsCause.STOCK_ADDED_OVER_YEARS,
        f"{_opening(label or 'a series')} is {_AT_ONE_DATE}{has}, so adding years counts the same "
        "money more than once.",
        'Use the latest year, or send operation "mean".',
        ((label, inside) if inside else (label,)) if label else (),
    )


_OF_ROLE = {"financingProvider": "from", "financingRecipient": "to"}
_NOUN_OF_ROLE = {"financingProvider": "donor", "financingRecipient": "recipient"}


def share_part_outside(
    part: str,
    whole: str,
    *,
    whole_inside_part: bool = False,
    larger_total: bool = False,
    coded_under_whole: bool = False,
) -> SharedAmountsRefusal:
    """The refusal of a share whose `whole` has nothing of its `part`, or with `whole_inside_part`
    has the two sides the wrong way round.
    """
    edit = _AS_A_RATIO
    if whole_inside_part:
        fault = f"{_opening(part)} includes {whole}, so the total of this share is inside its part."
        edit = f"Swap the two to get the share. {edit}"
    elif larger_total:
        fault = (
            f"{_opening(part)} is larger than {whole}, which leaves that group total out, so it "
            "cannot be a share of it."
        )
    elif coded_under_whole:
        fault = (
            f"{_opening(whole)} has only the amounts coded to it directly, which leave out those of {part}, "
            "so it cannot be the total of this share."
        )
        edit = f"Divide by the sum of the two and of the other codes under it. {edit}"
    else:
        fault = f"{_opening(part)} is not part of {whole}, so it cannot be a share of that total."
    return SharedAmountsRefusal(SharedAmountsCause.SHARE_PART_OUTSIDE, fault, edit, (part, whole))


def _not_checked(whether: str, so: str = "may count some amounts twice") -> str:
    return f"It could not be checked whether {whether}, so the figure {so}."


def _figure_of(both: str, *, period: str, taken_away: bool) -> str:
    does = "takes away" if taken_away else "adds up or averages"
    return f"A figure here {does} {both}{f' for {period}' if period else ''}."


def _twice(amounts: str = "the same amounts", *, taken_away: bool, certain: bool) -> str:
    verb = "take" if taken_away else "count"
    verb = f"{verb}s" if certain else f"may {verb}"
    return f"{verb} {amounts}{' away' if taken_away else ''} twice"


def places_overlap_message(found: CountedTwice | None) -> str:
    """The `places_or_donors_overlap` message, `found` `None` for an unmade check. A place without a
    name is called so, never by id.
    """
    if found is None or not found.refs:
        return _not_checked("the places or donors combined here include the same amounts")
    one, other = found.refs
    noun, taken_away = _NOUN_OF_ROLE.get(found.dimension, "place"), found.taken_away
    names = found.names
    if one == other:
        named = (
            f"{names.get(one) or _unnamed(noun)}{f' for {found.period}' if found.period else ''}"
        )
        if taken_away:
            return (
                f"A figure here takes {named} away more than once, because two of the figures it "
                "takes away include it."
            )
        return (
            f"A figure here counts {named} more than once, because two of the figures it adds up "
            "or averages include it."
        )
    alike = names.get(one) == names.get(other)
    if alike:
        both = f"two {noun}s {f'named {names[one]}' if names.get(one) else 'without a name'}"
    else:
        both = " and ".join(names.get(ref) or _unnamed(noun) for ref in found.refs)
    opening = _figure_of(both, period=found.period, taken_away=taken_away)
    shared = found.member
    if shared is None:
        so = _twice("some amounts", taken_away=taken_away, certain=False)
        return f"{opening} {_not_checked('they include the same amounts', so)}"

    def called(ref: str) -> str:
        return "one of the two" if alike else names.get(ref) or f"that {noun}"

    if shared not in found.refs:
        inside = names.get(shared) or _unnamed(noun)
    else:
        inside = "the other" if alike else called(shared)
    if (partly := found.in_some_years) is not None:
        known = f"{_opening(called(partly))} may include {inside} in some years only"
    elif shared in found.refs:
        known = f"{_opening(called(other if shared == one else one))} includes {inside}"
    else:
        known = f"Both include {inside}"
    told = names.get(shared) and not (alike and shared in found.refs)
    amounts = names[shared] if told else "the same amounts"
    twice = _twice(amounts, taken_away=taken_away, certain=partly is None)
    return f"{opening} {known}, so the figure {twice}."


def _unnamed(noun: str) -> str:
    return f"a {noun} without a name"


def own_figure_message(name: str, figure: str, *, period: str, role: str) -> str:
    if not name:
        owner = _opening(_unnamed(_NOUN_OF_ROLE.get(role, "place")))
        return f"{owner} has its own figure for {period}, {figure}, which covers both."
    owner = f"{name}'" if name.endswith("s") else f"{name}'s"
    return f"{owner} own figure for {period}, {figure}, covers both."


def total_gap_message(
    total: str, counted: str | None, *, role: str, beside: Sequence[str], period: str
) -> str:
    parties = f"{_NOUN_OF_ROLE.get(role, 'place')}s"
    lacks = (
        f"and the data does not say which {parties} it includes"
        if counted is None
        else f"and the {parties} counted in its place add up to {counted}"
    )
    where = " for ".join([period, *beside])
    return f"The largest gap is in {where}. {total} is left out, {lacks}."


def series_overlap_message(
    labels: Labels,
    relation: SeriesRelation,
    *,
    period: str = "",
    taken_away: bool = False,
    certain: bool = False,
) -> str:
    """`certain` says the value surely counts twice, as one stored before such a step was refused
    does.
    """
    both = _both(labels) if _told_apart(labels) else f"t{_both(labels)[1:]}"
    opening = _figure_of(both, period=period, taken_away=taken_away)
    if relation is SeriesRelation.NOT_KNOWN:
        so = _twice("some amounts", taken_away=taken_away, certain=False)
        return f"{opening} {_not_checked('they include the same amounts', so)}"
    known = _opening(_related(labels, relation, both="The two"))
    return f"{opening} {known}, so the figure {_twice(taken_away=taken_away, certain=certain)}."


_WITH_ARTICLE = frozenset({"Netherlands", "United Kingdom"})


def passed_on_message(
    amounts: Sequence[str],
    donors: tuple[str, str],
    *,
    period: str = "",
    taken_away: bool = False,
    funded: Literal["itself", "by_members"] | None = None,
) -> str:
    """The message for two donors, one of which may give again money the other gave it. With
    `funded`, the first donor pays for what the EU Institutions give.
    """
    opening = _figure_of(" and ".join(amounts), period=period, taken_away=taken_away)
    if funded is not None:
        giver, passer = donors
        owner = f"{giver}'" if giver.endswith("s") else f"{giver}'s"
        owner = f"The {owner}" if funded == "by_members" or giver in _WITH_ARTICLE else owner
        pays = "its EU members pay" if funded == "by_members" else "it pays"
        return (
            f"{opening} {owner} figure includes what {pays} to the {passer}, which their own figure "
            "counts again."
        )
    passes = (
        f"Some of the donors in {donors[0]} may pass on money that others in it gave them"
        if donors[0] == donors[1]
        else "One of the two donors may pass on money the other gave it"
    )
    return f"{opening} {passes}, so the figure {_twice(taken_away=taken_away, certain=False)}."


def series_unchecked_message() -> str:
    return _not_checked("the series combined here include the same amounts")


def inputs_unchecked_message(data: str, *, one: bool) -> str:
    return _not_checked(f"{data} {'counts' if one else 'count'} the same amounts twice")


def figures_unchecked_message() -> str:
    return _not_checked("the figures combined here include the same amounts")


def years_unchecked_message() -> str:
    return _not_checked(f"{_AT_ONE_DATE}, is added over several years here", _AGAIN)


def share_unchecked_message() -> str:
    return _not_checked("the total of a share here includes all of its part", _NO_TRUE_SHARE)


def base_year_unchecked_message(places: str, *, two_series: bool) -> str:
    series = "these two series" if two_series else "the series combined here"
    return _not_checked(
        f"{series} have the same base year for {places}",
        "may combine the prices of different years",
    )


def added_over_years_message(label: str, counted: AddedOverYears, *, certain: bool = False) -> str:
    """`certain` says the sum surely counts amounts more than once."""
    if counted == "people":
        return (
            f"A figure here adds up {label} over several years. {_opening(label)} is a count at one "
            "date, so the figure adds the same people once for each year. It is in person-years, and "
            "is not a number of people."
        )
    opening = f"A figure here adds up {label} over several years."
    if counted == "not_known":
        return f"{opening} {_not_checked(f'{label} is {_AT_ONE_DATE}', _AGAIN)}"
    return (
        f"{opening} {_opening(label)} is {_AT_ONE_DATE}, so the figure "
        f"{'counts' if certain else 'may count'} the same money more than once."
    )


def amount_of(label: str, name: str, *, role: str) -> str:
    return f"{label} {_OF_ROLE.get(role, 'in')} {name}"


def share_unsettled_message(
    part: str,
    whole: str,
    *,
    partly: bool = False,
    lacking: str = "",
    role: str = "",
    period: str = "",
) -> str:
    """The message for a share whose `whole` is not known to have all of its `part`."""
    when = f" for {period}" if period else ""
    opening = f"A figure here gives {part} as a share of {whole}."
    if lacking:
        at = f"{_OF_ROLE.get(role, 'in')} {lacking}{when}"
        known = f"{_opening(whole)} has no amount {at}, which {part} includes"
    elif partly:
        known = f"{_opening(whole)} includes only some of {part}"
    else:
        return f"{opening} {_not_checked(f'{whole} includes all of {part}', _NO_TRUE_SHARE)}"
    return f"{opening} {known}, so the figure {_NO_TRUE_SHARE}."


def named_amounts(*labels: str) -> tuple[str, ...]:
    """None where a label is missing, as the sentence then names neither."""
    return labels if all(labels) else ()


def _opening(text: str) -> str:
    """`text` as a sentence start. An id keeps its case."""
    first = text.partition(" ")[0].replace("-", "")
    return text[:1].upper() + text[1:] if first.isalpha() and first.islower() else text


def _told_apart(labels: Labels) -> bool:
    one, other = labels
    return bool(one and other) and one != other


def _both(labels: Labels) -> str:
    one, other = labels
    if _told_apart(labels):
        return f"{one} and {other}"
    return f"Two series named {one}" if one and one == other else "Two series"


def _related(labels: Labels, relation: SeriesRelation, *, both: str) -> str:
    one, other = labels
    match relation:
        case SeriesRelation.INCLUDES:
            told = _told_apart(labels)
            return f"{one} includes {other}" if told else f"{both} overlap, as one has the other"
        case SeriesRelation.EQUAL:
            return f"{both} are the same amounts"
        case SeriesRelation.OVERLAPS:
            return f"{both} count some of the same amounts"
        case _:
            raise ValueError(f"{relation} is no way for two series to share amounts")
