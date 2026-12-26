"""What a figure says, or why it is refused, where it may count the same amounts twice.

A step that surely counts amounts twice is refused with one of the `SharedAmountsCause`s, and one
that may is served with the `AMOUNTS_OVERLAP` warning. Only `/v2` compares the series of a figure,
so neither the causes nor the warning are among the `/api` catalogues. Two places or donors that
overlap have a warning of their own
(`dfo_apis.datasets.wire.warnings.places_or_donors_overlap_message`).

A `SharedAmountsRefusal` is a cause with its sentence, and the functions here are what makes one,
so a cause has a sentence wherever it is raised. The sentences name series by the labels given,
which are the names a reader sees. Two series whose labels are the same or missing are told of
without saying which is which.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from dfo_analysis_engine.kernel.memberships import SeriesRelation
from dfo_analysis_engine.refusal import RefusalCode

AMOUNTS_OVERLAP = "amounts_overlap"
"""The warning of a derived dataset whose values may count the same amounts twice, by their series
or by their years, or whose share may not be of a whole that has its part. It also says that the base year
of amounts at constant prices could not be checked, so that they may not be of one kind to combine."""

AMOUNTS_OVERLAP_SEVERITY = "warn"

type Labels = tuple[str, str]
"""The labels of two series. The first includes the second where one includes the other."""

type AddedOverYears = Literal["money", "people", "not_known"]
"""What a series added over years counts at one date, or that it is not known to count anything at
one date."""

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
        "Percentages or other ratios of several years are added into one figure."
    ),
}
"""The refusals of a step that puts amounts in unlike units into one figure or adds several years of a
ratio, which the rows of its inputs settle, with what a stored version that has the fault says of
itself: a warning names no step and no input."""


REFUSED_REASONS: Mapping[str, str] = {
    **{cause.value: cause.value for cause in SharedAmountsCause},
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value: "unlike_units",
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND.value: "unlike_units",
    RefusalCode.UNIT_HETEROGENEOUS.value: "unlike_units",
    RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value: "ratio_added_over_years",
}
"""The `stale_reason` that a component states while the next version of its dataset stays refused, by
the `certain_cause` of that refusal. The refusals for unlike units share one."""


def certain_cause(problem: Mapping[str, object]) -> str | None:
    """The `SharedAmountsCause` or the one of `STORED_FAULTS` that a build failed with `problem` for.
    `None` for any other lasting refusal, which can come from a fault or a limit of the service that a
    later deployment removes, and a record of it would hold the dataset back until an input moves."""
    cause = problem.get("cause") or problem.get("code")
    return str(cause) if cause in {*SharedAmountsCause, *STORED_FAULTS} else None


@dataclass(frozen=True, slots=True)
class SharedAmountsRefusal:
    """Why a step is refused: the `cause`, the `fault` of the figure, and the `edit` that corrects
    it. `amounts` are those that the `fault` names, in its words, and none where it names none. A
    caution of a stored version says the `fault` alone, since its reader cannot change the step."""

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
    """The refusal of a step that adds two series with the same amounts. `in_one_input` says that
    one input has both, so that the edit is to that input."""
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
    """The refusal of a step that adds one amount of the series `label` twice, in each of
    `periods`, as part of two sums. `in_every_period` says that they have it in no other period,
    though the result may have others, and `name`
    is that of its place or party, of a `role`."""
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
    """`periods`, in order, as a sentence names them."""
    if len(periods) > _MOST_PERIODS_NAMED:
        return f"{len(periods)} periods from {periods[0]} to {periods[-1]}"
    if len(periods) == _MOST_PERIODS_NAMED:
        return f"{', '.join(periods[:-1])}, and {periods[-1]}"
    return " and ".join(periods)


_AT_ONE_DATE = "an amount at one date, such as a debt owed at the end of a year"


def stock_added_over_years(label: str, *, part: str = "") -> SharedAmountsRefusal:
    """The refusal of a step that adds the years of an amount of money held or owed at one date.
    `part` is the label of a series inside it, where one of the years is of that."""
    inside = part if part != label else ""
    has = f", and includes {inside}" if inside else ""
    return SharedAmountsRefusal(
        SharedAmountsCause.STOCK_ADDED_OVER_YEARS,
        f"{_opening(label or 'a series')} is {_AT_ONE_DATE}{has}, so adding years counts the same "
        "money again.",
        'Use the latest year, or send operation "mean".',
        ((label, inside) if inside else (label,)) if label else (),
    )


_OF_ROLE = {"financingProvider": "from", "financingRecipient": "to"}
"""The word between an amount and its donor or recipient. A place has `in`."""


def share_part_outside(
    part: str, whole: str, *, whole_inside_part: bool = False, coded_under_whole: bool = False
) -> SharedAmountsRefusal:
    """The refusal of a share whose `whole` has nothing of its `part`, or with `whole_inside_part`
    one whose two sides are the wrong way round. `coded_under_whole` says that the code of the part
    is under that of the whole, whose rows are those coded to it alone."""
    edit = _AS_A_RATIO
    if whole_inside_part:
        fault = f"{_opening(part)} includes {whole}, so the total of this share is inside its part."
        edit = f"Swap the two to get the share. {edit}"
    elif coded_under_whole:
        fault = (
            f"{_opening(whole)} has only the amounts coded to it directly, which leave out those of {part}, "
            "so it cannot be the total of this share."
        )
        edit = f"Divide by the sum of the two and of the other codes under it. {edit}"
    else:
        fault = f"{_opening(part)} is not part of {whole}, so it cannot be a share of that total."
    return SharedAmountsRefusal(SharedAmountsCause.SHARE_PART_OUTSIDE, fault, edit, (part, whole))


def series_overlap_message(
    labels: Labels,
    relation: SeriesRelation,
    *,
    period: str = "",
    taken_away: bool = False,
    certain: bool = False,
) -> str:
    """The `AMOUNTS_OVERLAP` message for a value that adds up or averages two series, or with
    `taken_away` takes both away. `certain` says that the value surely counts amounts twice, as one
    stored before such a step was refused does."""
    does = "takes away" if taken_away else "adds up or averages"
    both = _both(labels) if _told_apart(labels) else f"t{_both(labels)[1:]}"
    when = f" for {period}" if period else ""
    counts = (
        ("takes" if certain else "may take") + " the same amounts away twice"
        if taken_away
        else ("counts" if certain else "may count") + " the same amounts twice"
    )
    if relation is SeriesRelation.NOT_KNOWN:
        known = "It could not be checked whether they include the same amounts"
    else:
        known = _opening(_related(labels, relation, both="The two"))
    return f"A figure here {does} {both}{when}. {known}, so the figure {counts}."


_WITH_ARTICLE = frozenset({"Netherlands", "United Kingdom"})
"""The countries that pay the EU Institutions whose name takes an article in a sentence."""


def passed_on_message(
    amounts: Sequence[str],
    donors: tuple[str, str],
    *,
    period: str = "",
    taken_away: bool = False,
    funded: Literal["itself", "by_members"] | None = None,
) -> str:
    """The `AMOUNTS_OVERLAP` message for the `amounts` of two `donors`, one of which may give again
    money that the other gave it, or of one group of donors where some may. Each of the `amounts`
    has its donor in it (`amount_of`), and there is one where both are called the same. With `funded`
    the first of the `donors` pays for what the second, the EU Institutions, gives: `itself`, or a
    group `by_members` of it that do."""
    does = "takes away" if taken_away else "adds up or averages"
    counts = "take the same amounts away twice" if taken_away else "count the same amounts twice"
    when = f" for {period}" if period else ""
    opening = f"A figure here {does} {' and '.join(amounts)}{when}."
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
    return f"{opening} {passes}, so the figure may {counts}."


def series_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message where the check of the series could not be made."""
    return (
        "It could not be checked whether the series combined here include the same amounts, so the "
        "figure may count some amounts twice."
    )


def years_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message where the check of the years added could not be made."""
    return (
        f"It could not be checked whether {_AT_ONE_DATE}, is added over several years here, so the "
        "figure may count the same amounts more than once."
    )


def share_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message where the check of a share could not be made."""
    return (
        "It could not be checked whether the whole of a share here includes all of its part, so "
        "the figure may not be a true share."
    )


def base_year_unchecked_message(places: str, *, two_series: bool) -> str:
    """The `AMOUNTS_OVERLAP` message where it could not be checked that the series combined at
    `places`, in words, are at the prices of one year. `two_series` says that there are two."""
    series = "these two series" if two_series else "the series combined here"
    return (
        f"It could not be checked whether {series} have the same base year for {places}, so the "
        "figure may combine the prices of different years."
    )


def added_over_years_message(label: str, counted: AddedOverYears, *, certain: bool = False) -> str:
    """The `AMOUNTS_OVERLAP` message for a value that adds the years of one series. `certain` says
    that it surely counts amounts more than once, as money at one date does in a version stored
    before such a step was refused. A sum of people over years surely counts them each year."""
    if counted == "people":
        return (
            f"A figure here adds up {label} over several years. {_opening(label)} is a count at one "
            "date, so the figure adds the same people once for each year. It is in person-years, and "
            "is not a number of people."
        )
    again = "money" if counted == "money" else "amounts"
    known = (
        f"It could not be checked whether {label} is {_AT_ONE_DATE}"
        if counted == "not_known"
        else f"{_opening(label)} is {_AT_ONE_DATE}"
    )
    return (
        f"A figure here adds up {label} over several years. {known}, so the figure "
        f"{'counts' if certain else 'may count'} the same {again} more than once."
    )


def amount_of(label: str, name: str, *, role: str) -> str:
    """The series `label` of the place or party `name`, as a sentence says it."""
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
    """The `AMOUNTS_OVERLAP` message for a share whose `whole` is not known to have all of its
    `part`, or with `partly` is known to have only some of it. `lacking` names a place or party of
    the part, of a `role`, that the whole has no amount of in the `period`. Where two places or
    parties tell the sides apart, the labels are those of `amount_of`."""
    when = f" for {period}" if period else ""
    known = (
        f"{_opening(whole)} has no amount {_OF_ROLE.get(role, 'in')} {lacking}{when}, which {part} includes, "
        "so the figure may not be a true share"
        if lacking
        else f"{_opening(whole)} includes only some of {part}, so the figure may not be a true share"
        if partly
        else f"It could not be checked whether {whole} includes all of {part}, so the figure may "
        "not be a true share"
    )
    return f"A figure here gives {part} as a share of {whole}. {known}."


def named_amounts(*labels: str) -> tuple[str, ...]:
    """The `labels` as the amounts that a sentence names, and none where one of them is missing,
    since the sentence then names neither."""
    return labels if all(labels) else ()


def _opening(text: str) -> str:
    """`text` as the start of a sentence, with a capital where its first word is a plain one in
    lower case. An id stays as it is."""
    first = text.partition(" ")[0].replace("-", "")
    return text[:1].upper() + text[1:] if first.isalpha() and first.islower() else text


def _told_apart(labels: Labels) -> bool:
    one, other = labels
    return bool(one and other) and one != other


def _both(labels: Labels) -> str:
    """The two series at the start of a sentence, by name where their labels tell them apart."""
    one, other = labels
    if _told_apart(labels):
        return f"{one} and {other}"
    return f"Two series named {one}" if one and one == other else "Two series"


def _related(labels: Labels, relation: SeriesRelation, *, both: str) -> str:
    """How two series share amounts, as the start of a sentence that calls the pair `both`."""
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
