"""What a `/v2` figure says, or why it is refused, where it may count the same amounts twice.

A step that surely counts amounts twice is refused with one of the `SharedAmountsCause`s, and one
that may is served with the `AMOUNTS_OVERLAP` warning. Only `/v2` compares the series of a figure,
so neither the causes nor the warning are among the `/api` catalogues. Two places or donors that
overlap have a warning of their own, `places_or_donors_overlap`, which `/v2` words here
(`places_overlap_message`) and `/api` in
`dfo_apis.datasets.wire.warnings.places_or_donors_overlap_message`.

A caution whose check could not be made opens with one clause (`_not_checked`), and says that the
figure may count "some amounts" twice. One whose check found the overlap says "the same amounts", or
names what is counted twice.

A `SharedAmountsRefusal` is a cause with its sentence, and the functions here are what makes one,
so a cause has a sentence wherever it is raised. The sentences name series by the labels given,
which are the names a reader sees, and have no id. Two series whose labels are the same or missing
are told of without saying which is which, and so are two places or donors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from dfo_analysis_engine.kernel.memberships import CountedTwice, SeriesRelation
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

GROUP_TOTAL_REASON = "a group total can include the same amounts as the figures beside it"
"""Why a step leaves the total of a group out, after "because"."""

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
"""The refusals of a step that puts amounts in unlike units into one figure or adds several years of a
ratio or ratios of different wholes, with what a stored version that has the fault says of itself: a
warning names no step and no input."""


REFUSED_REASONS: Mapping[str, str] = {
    **{cause.value: cause.value for cause in SharedAmountsCause},
    RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value: "unlike_units",
    RefusalCode.CROSS_FRAME_UNIT_UNBOUND.value: "unlike_units",
    RefusalCode.UNIT_HETEROGENEOUS.value: "unlike_units",
    RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value: "ratio_added_over_years",
}
"""The `stale_reason` that a component states while the next version of its dataset stays refused, by
the `certain_cause` of that refusal. The refusals for unlike units share one, and
`ratio_added_over_years` is of ratios of different wholes too."""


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
    `periods`, as part of two sums. `in_every_period` says that `periods` are all those in which
    the sums have the amount, though the result may have others. `name` is that of its place or
    party, of a `role`."""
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
_AGAIN = "may count some amounts more than once"
_NO_TRUE_SHARE = "may not be a true share"


def stock_added_over_years(label: str, *, part: str = "") -> SharedAmountsRefusal:
    """The refusal of a step that adds the years of an amount of money held or owed at one date.
    `part` is the label of a series inside it, where one of the years is of that."""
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
"""The word between an amount and its donor or recipient. A place has `in`."""

_NOUN_OF_ROLE = {"financingProvider": "donor", "financingRecipient": "recipient"}
"""What a sentence calls a donor or a recipient. Any other is a place."""


def share_part_outside(
    part: str,
    whole: str,
    *,
    whole_inside_part: bool = False,
    larger_total: bool = False,
    coded_under_whole: bool = False,
) -> SharedAmountsRefusal:
    """The refusal of a share whose `whole` has nothing of its `part`, or with `whole_inside_part`
    one whose two sides are the wrong way round. With `larger_total` the part is of a group total
    that the whole leaves out, and is larger than the whole. `coded_under_whole` says that the code
    of the part is under that of the whole, whose rows are those coded to it alone."""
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
    """The clause of every check that could not be made, and what the figure then may do (`so`)."""
    return f"It could not be checked whether {whether}, so the figure {so}."


def _figure_of(both: str, *, period: str, taken_away: bool) -> str:
    """The opening of a caution on a figure made of `both`."""
    does = "takes away" if taken_away else "adds up or averages"
    return f"A figure here {does} {both}{f' for {period}' if period else ''}."


def _twice(amounts: str = "the same amounts", *, taken_away: bool, certain: bool) -> str:
    """What the figure does, or may do unless `certain`, with the `amounts` both sides include."""
    verb = "take" if taken_away else "count"
    verb = f"{verb}s" if certain else f"may {verb}"
    return f"{verb} {amounts}{' away' if taken_away else ''} twice"


def places_overlap_message(found: CountedTwice | None) -> str:
    """The `places_or_donors_overlap` message for the two places or donors of `found`, or for a check
    that could not be made where it is `None` or names none. The `names` of `found` are those a
    reader sees, and a place or donor without one is called so, since its id tells a reader
    nothing. A figure surely counts the member of both twice, unless one of the two had it in some
    years only."""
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
    """The sentence before `places_overlap_message` with the one `figure` of the place or party
    `name`, of a `role`, which includes the other. `name` is empty where it has none."""
    if not name:
        owner = _opening(_unnamed(_NOUN_OF_ROLE.get(role, "place")))
        return f"{owner} has its own figure for {period}, {figure}, which covers both."
    owner = f"{name}'" if name.endswith("s") else f"{name}'s"
    return f"{owner} own figure for {period}, {figure}, covers both."


def total_gap_message(
    total: str, counted: str | None, *, role: str, beside: Sequence[str], period: str
) -> str:
    """What the group `total` left out of a sum of a `role` amounts to, where the parties it may
    include fall furthest short of it, in the `period` and with the other members (`beside`), and
    what those `counted` in its place add up to, `None` where its members are not declared."""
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
    """The `AMOUNTS_OVERLAP` message for a value that adds up or averages two series, or with
    `taken_away` takes both away. `certain` says that the value surely counts amounts twice, as one
    stored before such a step was refused does."""
    both = _both(labels) if _told_apart(labels) else f"t{_both(labels)[1:]}"
    opening = _figure_of(both, period=period, taken_away=taken_away)
    if relation is SeriesRelation.NOT_KNOWN:
        so = _twice("some amounts", taken_away=taken_away, certain=False)
        return f"{opening} {_not_checked('they include the same amounts', so)}"
    known = _opening(_related(labels, relation, both="The two"))
    return f"{opening} {known}, so the figure {_twice(taken_away=taken_away, certain=certain)}."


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
    has its donor in it (`amount_of`), and there is one where both are called the same.

    With `funded`, the first of the `donors` pays for what the second, the EU Institutions,
    gives. `itself` says that the first of the `donors` pays, and `by_members` that it is a group
    whose EU members pay."""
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
    """The `AMOUNTS_OVERLAP` message where the check of the series could not be made."""
    return _not_checked("the series combined here include the same amounts")


def inputs_unchecked_message(data: str, *, one: bool) -> str:
    """The `AMOUNTS_OVERLAP` message where the amounts of the inputs called `data`, `one` or more,
    wait to be checked again."""
    return _not_checked(f"{data} {'counts' if one else 'count'} the same amounts twice")


def figures_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message of a stored version whose amounts cannot be checked again,
    which does not say of what they are."""
    return _not_checked("the figures combined here include the same amounts")


def years_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message where the check of the years added could not be made."""
    return _not_checked(f"{_AT_ONE_DATE}, is added over several years here", _AGAIN)


def share_unchecked_message() -> str:
    """The `AMOUNTS_OVERLAP` message where the check of a share could not be made."""
    return _not_checked("the total of a share here includes all of its part", _NO_TRUE_SHARE)


def base_year_unchecked_message(places: str, *, two_series: bool) -> str:
    """The `AMOUNTS_OVERLAP` message where it could not be checked that the series combined at
    `places`, in words, are at the prices of one year. `two_series` says that there are two."""
    series = "these two series" if two_series else "the series combined here"
    return _not_checked(
        f"{series} have the same base year for {places}",
        "may combine the prices of different years",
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
    opening = f"A figure here adds up {label} over several years."
    if counted == "not_known":
        return f"{opening} {_not_checked(f'{label} is {_AT_ONE_DATE}', _AGAIN)}"
    return (
        f"{opening} {_opening(label)} is {_AT_ONE_DATE}, so the figure "
        f"{'counts' if certain else 'may count'} the same money more than once."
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
