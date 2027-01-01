"""What a caller knows of the groups in a frame, and what a sum over them can count twice.

A frame can list a place beside a place that includes it, such as World beside Kenya, or two
regions that share a country. A sum or a mean over both counts the shared amounts twice, and no
column of the frame says so. A step that sums a place or a party away leaves no column to ask about
at all. `Amounts` keeps what each value adds up, so that a later sum can tell whether two values
share any (`dfo_analysis_engine.run.amounts`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.party_totals import PartOf, PartyCells, PartyMembers


@dataclass(frozen=True, slots=True)
class PlaceOverlap:
    """Two `places`, or two parties, that may include the same amounts. `shared` is one inside both,
    which is one of the two where the other includes it, and `None` where the members of either are
    not all known. `in_some_years` is the one of the two that `shared` was in for some years, having
    left it or joined it later, so that the two overlap in those years alone, and `None` where
    `shared` is in both."""

    places: tuple[str, str]
    shared: str | None
    in_some_years: str | None = None

    @property
    def doubt(self) -> int:
        """How far the overlap is from known (`overlap_doubt`)."""
        return overlap_doubt(self.shared, self.in_some_years)


def overlap_doubt(shared: str | None, in_some_years: str | None) -> int:
    """How far two groups that `shared` is inside are from being known to overlap: 0 where they
    do, 1 where `shared` was in one of them, `in_some_years`, for some years only, and 2 where no
    shared member is known."""
    if shared is None:
        return 2
    return 0 if in_some_years is None else 1


class ReadFailed(Exception):
    """Something that a check of `run.amounts` asks of its `Memberships` could not be read. A check
    that meets one ends with `Cut.AGAIN`, unless what it finds is certain without it."""


@dataclass(frozen=True, slots=True)
class PlacesNotTold:
    """Two groups of places where any of `ones` may include the same amounts as any of `others`,
    since nothing tells them apart. With `named` false nothing could be asked, as when a read
    fails, and a finding names no two of them."""

    ones: frozenset[str]
    others: frozenset[str]
    named: bool = True


type PlacesOverlapping = Callable[[Collection[str]], Iterable[PlaceOverlap | PlacesNotTold]]
"""The places given that share a member, or that may: every two known to share one first, then the
groups not told apart. A caller may stop reading them at any one."""

type SharedIn = Callable[[str, str, str, str, str], PlaceOverlap | None]
"""How two places or parties, in the role column named first, overlap in the period named last, given
one that is inside both today: by a member both have in all of the period, else by one that joined
either later (`PlaceOverlap.in_some_years`). `None` where the days that would tell are not known."""

type LeftOver = Callable[[str, str, str, Collection[str], str | None], str | None]
"""A country or a party, in the role column named first, that the next two places or parties both
include, or are, in all of the period named last, and that none of the group taken away includes, in
any year, or may include. `None` where there is none or it is not known, and `ReadFailed` where it
could not be read. With no period named, one that both include today."""

type MayMeet = Callable[[str, str, str], bool]
"""Whether two parties of the role column named first may ever have included the same amounts, by
their past members too."""

type ReadAhead = Callable[[str, str, str, Collection[str]], None]
"""Reads at once what `LeftOver` would read for each member of two places or parties on its own,
beside each of the group taken away, or raises `ReadFailed`. It takes the role column, the two and
the group."""

type PartyDescribed = Callable[[str, str, str, str | None], PartyCells]
"""What is known of a party, given its role column, its id, and the period and provenance of a row
that names it."""

type VariablesRead = Callable[[str], frozenset[str]]
"""The statistical variables a `stat_var` cell of a root adds up: the cell itself, or those a read
summed under the cell's name."""


class SeriesRelation(StrEnum):
    """How the amounts of a first series lie to those of a second, for one place, party and
    period."""

    APART = "apart"
    EQUAL = "equal"
    INCLUDES = "includes"
    """The first has all the amounts of the second."""
    INSIDE = "inside"
    """The second has all the amounts of the first."""
    OVERLAPS = "overlaps"
    """The two share some, and neither has all of the other's."""
    NOT_KNOWN = "not_known"


@dataclass(frozen=True, slots=True)
class SeriesRelated:
    """How two series relate, and with `refuses` that the fact is strong enough to refuse a figure
    that adds both, or beside `APART` a share of the one in the other. It says nothing beside
    `NOT_KNOWN`. `forms` says that two that overlap are forms of one flow, such as its net and its
    gross amount, so that either may be the whole of a share.

    `relation` is of amounts of one donor. Money a donor gives an organisation that passes it on is
    counted again as what that organisation gives, so `gives` says that the first of the two counts
    money given so which the second may count again, and that the second does of the first. `core`
    says the same of the amounts alone whose recipient is such an organisation or a total with some
    (`SeriesFacts.receives_core`), whatever recipient the other names. `imputes` says of those that
    the other may count them again as their own donor's share of what the organisation gives.

    `ratio` says that the first over the second is a ratio and no share of a whole: the two count
    different subjects, such as aid and the population, or the second is a scale, as the national
    income is of exports.

    `bilateral` says that the fact is strong enough to refuse a figure only where the donor's aid is
    all bilateral (`SeriesFacts.gives_bilaterally`), and `refuses` is then false."""

    relation: SeriesRelation
    refuses: bool = False
    gives: tuple[bool, bool] = (False, False)
    forms: bool = False
    core: tuple[bool, bool] = (False, False)
    imputes: tuple[bool, bool] = (False, False)
    bilateral: bool = False
    ratio: bool = False


type RelateSeries = Callable[[str, str], SeriesRelated]
"""How the first of two statistical variables relates to the second: `relate(one, other)`.

The two may be equal, for their `gives` alone. They are written as the `stat_var` cells of the roots write them, or as
`VariablesRead` gives them. The places, parties, periods and reporters of the amounts are no part
of the question, since the check compares those itself. The answer to `relate(other, one)` is the
same with `INCLUDES` and `INSIDE` exchanged, and the two of `gives`, `core` and `imputes`, so a pair
is asked once, in either order. A variable that is not known gives `NOT_KNOWN` and no error. A check of 300 series asks 44,850 times in the
time it has (`Memberships.spent`), so an answer reads nothing."""

type RelateSums = Callable[[frozenset[str], frozenset[str]], SeriesRelated]
"""How the sum of some variables may at most relate to the sum of others. It is `APART` only where
each of the first is apart from each of the second, with `refuses` only where all those facts have
it, and `gives`, `core` and `imputes` are false only where they are for every two. Any other answer
says nothing: the caller asks of the variables two at a time (`RelateSeries`). A sum may have
thousands, so an answer does not relate every two."""


class AtOneDate(StrEnum):
    """What the amounts of a series are at one date, so that a sum of its years counts them again."""

    NO = "no"
    """Nothing: the series counts what happens in a period, and its years add up."""
    MONEY = "money"
    """Money held or owed, such as a debt."""
    PEOPLE = "people"
    NOT_KNOWN = "not_known"


type HeldAtOneDate = Callable[[str], AtOneDate]
"""What the amounts of a statistical variable are at one date. It is asked once for each variable
of a sum, and an answer reads nothing."""

type IsSingle = Callable[[str, str], bool]
"""Whether the place or party named last, in the role column named first, is one country or one
party. A group is none, nor is one of which that is not known."""


type IsInside = Callable[[str, str, str], bool]
"""Whether the place or party named second, in the role column named first, lies in the total named
last by what that total is, though its members are not declared: a country in the total of all
recipients."""


class PassesOn(StrEnum):
    """Whether a donor gives money that others gave it, as a multilateral organisation does."""

    NO = "no"
    ITSELF = "itself"
    """It is one such organisation."""
    SOME = "some"
    """It is a group that may have one among others."""


type DonorPassesOn = Callable[[str], PassesOn]
"""Whether the donor named passes on what others gave it. It is asked of what a donor's role column
names, once each."""

type ReceivesCore = Callable[[str, str | None], bool]
"""Whether the recipient named first is an organisation that passes on what it is given, or may have
one, so that money given to it may be counted again as what the donor named last gives, or with
`None` as what any gives. It is asked once of each two."""

type GivesBilaterally = Callable[[str], bool]
"""Whether the donor named is a country, or a group of countries alone. It is asked once of each."""


class Pays(StrEnum):
    """Whether a donor pays for what another donor gives."""

    YES = "yes"
    """It does, or a member of it does, as a member state for the European Union's aid."""
    NO = "no"
    """It gives the other nothing, so that no money of its own is counted again there."""
    NOT_KNOWN = "not_known"


type Funds = Callable[[str, str, str], Pays]
"""Whether the donor named first pays for what the donor named next gives, in the period named
last."""

type CountsPayment = Callable[[frozenset[str], str | None, frozenset[str], str | None], bool]
"""Whether an amount of the variables and the recipient named first surely has all that its donor
pays an organisation, and one of those named next all that the organisation gives. A recipient is
`None` where the amounts name none."""


SHARED_AMOUNTS_RULES = 11
"""The version of the rules by which a result is refused, or has a caution, for what its values add
up: the checks of `run.amounts`, the facts of series, places and parties that they are given, and
the refusal of ratios of different wholes added up (`definition.lines.barred`), of amounts in the
currencies of several places, or at a place whose series have no one
base year (`run.checked_calls`), and the caution where that cannot be checked
(`kernel.compared_units`). Whoever changes a check, or a declared fact such as a row of
`NESTINGS` in the code index, raises it in the same change where that alters what is refused or
cautioned. A caller stores it with a result, so that one checked under
earlier rules can be told."""


class Cut(StrEnum):
    """Why a check ended before it was done."""

    AGAIN = "again"
    """Its time was over, or something could not be read. Another run may settle it."""
    LASTING = "lasting"
    """Too many rows, pairs or comparisons, or facts that leave it open. Another run of the same
    result ends the same way."""


def surer_cut(one: Cut | None, other: Cut | None) -> Cut | None:
    """The one of two that another run may settle, or else the one there is."""
    return Cut.AGAIN if Cut.AGAIN in (one, other) else one or other


@dataclass(frozen=True, slots=True)
class Checked[T: (CountedTwice, AddedOverYears, PartOfNoWhole)]:
    """How a check ended. With neither `found` nor `cut` there is nothing to find. A finding is
    certain (`certain`), which leaves nothing to `cut`, or possible, and `cut` then says why a surer
    one was not looked for to the end. With a `cut` alone the check could not be made."""

    found: T | None = None
    cut: Cut | None = None

    def __post_init__(self) -> None:
        if self.certain and self.cut is not None:
            raise ValueError("a certain finding leaves nothing to look for")

    @property
    def certain(self) -> bool:
        return self.found is not None and self.found.certain


@dataclass(frozen=True, slots=True)
class CountedRows:
    """Rows of `source` that values of a frame count: `rows` are row numbers in `source`, whose
    columns identify an amount (`run.amounts.amount_columns`), beside its value and unit, and `values`, beside each, the row number
    in the frame of the value that counts it. `in_part` says that a value is no
    plain sum of them, as a mean or a share is not, and `taken` that they are taken away, as those
    of the side a difference subtracts are. `chosen` says that their values chose them among others,
    as a largest value does its row, and `in_doubt` that a value counts one of the rows it has here
    and not which, as a largest value that several rows share does. `again` says that a sum added
    the value's other side to itself, which only a check with `Memberships.series` finds. Two rows with one number of `sides` were read together and are
    of one place, or are told apart by the step that read them, so they are no two amounts to
    compare.

    `difference` tells apart the amounts that a step took from one another, whatever adds them
    later: two parts have one number where every difference on the way to the frame has both on one
    side of it, and 0 is that of the parts no difference has read. `averaged` does so for the amounts
    of several periods that a mean read together: those of one number, but for 0, were never added
    to one another."""

    source: pa.Table
    rows: pa.Array
    values: pa.Array
    sides: pa.Array
    in_part: bool = False
    taken: bool = False
    chosen: bool = False
    in_doubt: bool = False
    again: bool = False
    difference: int = 0
    averaged: int = 0


@dataclass(frozen=True, slots=True)
class Divisors:
    """The sums that values of a frame are divided by. The `values` of `parts` number the sums, and
    `sums`, beside each of `values`, is the one a value of the frame is divided by.

    `counted` is what each quotient divides, a sum of its own. Its `values` number the quotients, and
    `quotients`, beside each of `values`, is the one a value of the frame reads. `whole` says that
    the step gave shares, so that each sum is a whole that has what is divided. `outside` has the
    quotients that their size alone shows to be no share
    (`dfo_analysis_engine.paired_verbs.share_of.ShareOfResult.outside`)."""

    parts: tuple[CountedRows, ...]
    sums: pa.Array
    values: pa.Array
    counted: tuple[CountedRows, ...]
    quotients: pa.Array
    whole: bool = False
    outside: Mapping[int, PartOfNoWhole] = field(default_factory=dict)

    def read_by(self, rows: pa.Array, values: pa.Array) -> Divisors:
        """The quotients of the numbered `rows` of these, read by the `values` of a frame."""
        return replace(
            self, sums=self.sums.take(rows), values=values, quotients=self.quotients.take(rows)
        )


@dataclass(frozen=True, slots=True)
class Amounts:
    """What the values of a frame add up: the `parts`, or `None` where it is not known. A value
    with no row in any part counts none. The parts hold row numbers alone, three a counted row, and
    share the columns of the frames they number. `divisors` are the sums the values were divided by,
    in any step. `cut` is why the parts are not known, `None` where they are."""

    parts: tuple[CountedRows, ...] | None
    divisors: tuple[Divisors, ...] = ()
    cut: Cut | None = None

    @property
    def counted_rows(self) -> int:
        """How many rows the values count, and their divisors with them."""
        return sum(len(part.rows) for part in self._all_parts())

    @property
    def sum_rows(self) -> tuple[int, ...]:
        """The rows of each sum the check compares, one at a time: what the values count, then the
        sums they are divided by in each step."""
        sums = (self.parts or (), *(each.parts for each in self.divisors))
        return tuple(sum(len(part.rows) for part in parts) for parts in sums)

    @property
    def nbytes(self) -> int:
        """The bytes of the row numbers and of the columns they number, each table once."""
        parts = [*self._all_parts(), *(part for each in self.divisors for part in each.counted)]
        numbers = [array for part in parts for array in (part.rows, part.values, part.sides)]
        numbers += [
            array for each in self.divisors for array in (each.sums, each.values, each.quotients)
        ]
        numbers = list({id(array): array for array in numbers}.values())
        sources = {id(part.source): part.source for part in parts}
        return sum(held.nbytes for held in (*numbers, *sources.values()))

    def _all_parts(self) -> Iterator[CountedRows]:
        yield from self.parts or ()
        for each in self.divisors:
            yield from each.parts


type StoredAmounts = Callable[[str, Frame, int | None], Amounts | None]
"""What the values of a root frame add up, given its content version, `None` where each row is an
amount of its own. A root whose values cannot be told gives `Amounts(parts=None)`, so that a result
that adds them says that it could not be checked."""


def _own_amounts(content_version: str, frame: Frame, most_rows: int | None) -> Amounts | None:
    """Each row of a root is an amount of its own."""
    return None


@dataclass(frozen=True, slots=True)
class CountedTwice:
    """Two groups, or two series, a value adds up although both include the same amounts.

    `refs` are the two places or parties, one ref twice where the value adds one place's amounts
    twice, and empty for two series. `member` is a place or party inside both,
    which is one of the two where the other includes it, and `None` where the members of the two
    are not all known, so that they may or may not share any. `in_some_years` is the one of the two
    that `member` was in for some years only. `period` is the period of an amount both
    have, or empty. `taken_away` says that the value takes the amounts of both away, where else it
    adds them. `names` maps each ref to the name the caller gives it, empty until it does.

    `dimension` is the column the two are values of: a role column for two places or parties, the
    `stat_var` column for two series. A finding whose
    amounts are of two series names them in `series`, with their `relation` (`EQUAL`, `INCLUDES`,
    `OVERLAPS` or `NOT_KNOWN`), the first being the one that includes the other. One of two series
    has no `refs`. One that has both and no `periods` is of two places or parties, and its series
    surely share amounts. `certain` says that the value surely counts the amounts of two series, or
    one amount, twice, on a fact that may refuse it. Every other finding is possible at most, that
    of two places or parties too, as the weaker fact.

    `donors` are the donors of the two `series`, in their order, where money that one gave may be
    counted again as what the other passed on (`SeriesRelated.gives` and `core`). `dimension` is then the
    donor's role column, the relation is `NOT_KNOWN`, and the two series may be one.

    `funded` says that the first of the `donors`, or a member of it, surely pays for what the second
    gives, and that the two series count the payment and what is made of it. Such a finding has no
    doubt. How much is counted twice is not known, so it is not `certain`.

    `periods` are those of one amount that two sums added to each other both have, all of them in
    order, and empty in every other finding. The finding is then `certain`, its `series` are one
    variable twice, `EQUAL`, and `refs` its place or party twice. They are empty where it names none,
    or where all that the sums have of the series, of several places or parties, is added twice.
    `in_every_period` says that the sums have the amount in no other period.

    `groups` are all the group totals of `dimension` that a value counts beside another party that
    each may include, in order, where the two `refs` are of a party's role: the two are the surest
    of what may be many. Each of the `refs` that is a group total is among them, and where the time of
    the check is over no other is.

    `node` is the step whose values are the first to have the fault
    (`run.evaluate.EvaluatedStep.node`). Only a finding that is `certain` has one, and `None` says
    that it is not known."""

    refs: tuple[str, str] | tuple[()] = ()
    member: str | None = None
    in_some_years: str | None = None
    period: str = ""
    taken_away: bool = False
    names: Mapping[str, str] = field(default_factory=dict)
    dimension: str = ""
    series: tuple[str, str] | tuple[()] = ()
    relation: SeriesRelation | None = None
    certain: bool = False
    donors: tuple[str, str] | tuple[()] = ()
    funded: bool = False
    groups: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    in_every_period: bool = False
    node: int | None = None

    @property
    def doubt(self) -> int:
        """How far the two are from being known to share an amount (`overlap_doubt`)."""
        if self.certain or self.funded:
            return 0
        return overlap_doubt(self.member, self.in_some_years)


@dataclass(frozen=True, slots=True)
class CoveringAmount:
    """The one amount of `member`, a place or party of a finding that includes the other, which
    covers both: its `value` in `unit`, of the variable `series`."""

    member: str
    value: float
    unit: UnitCell | None
    series: str


@dataclass(frozen=True, slots=True)
class AddedOverYears:
    """A series held at one date that a value adds over several periods, for one place and party.

    `series` is its variable, `at_one_date` what it counts and `periods` the first two of those
    added. Where the amounts of one of the two are of a variable that `series` includes, `part` is that
    one: total debt of one year and the long-term debt of the next. `taken_away` says that the value
    takes them away. `certain` says that the value surely adds money again, on a fact that may
    refuse it.

    `node` is the step whose values are the first to have the fault
    (`run.evaluate.EvaluatedStep.node`). Only a finding that is `certain` has one, and `None` says
    that it is not known."""

    series: str
    at_one_date: AtOneDate
    periods: tuple[str, str]
    taken_away: bool = False
    certain: bool = False
    part: str = ""
    node: int | None = None


class ShareFault(StrEnum):
    """What keeps a value from being a share of the whole it is divided by."""

    OUTSIDE = "outside"
    """The whole has nothing of the part."""
    LARGER = "larger"
    """The part has a group total that the whole leaves out, and is larger than the whole."""
    REVERSED = "reversed"
    """The part has all of the whole, and more."""
    PARTLY = "partly"
    """The whole is known to have some of the part, and not known to have the rest."""
    NOT_KNOWN = "not_known"


@dataclass(frozen=True, slots=True)
class PartOfNoWhole:
    """A share whose whole does not have its part, or is not known to.

    `series` are the variables of an amount of the part and of one of the whole. `refs` are their places or parties where those tell the two apart, or
    that of the part alone where the whole has several. With `lacking` the whole has no amount of
    that one in the `period`. `dimension` is the role of `refs`, the `stat_var` column where the
    series tell the two apart, and empty where neither is known to. `period` is that of the part.

    `node` is the step whose values are the first to have the fault
    (`run.evaluate.EvaluatedStep.node`). Only a finding that is `certain` has one, and `None` says
    that it is not known."""

    fault: ShareFault
    series: tuple[str, str]
    refs: tuple[str, str] | tuple[str] | tuple[()] = ()
    dimension: str = ""
    period: str = ""
    lacking: bool = False
    node: int | None = None

    @property
    def certain(self) -> bool:
        """Whether the figure is surely no share, on a fact that may refuse it."""
        return self.fault in (ShareFault.OUTSIDE, ShareFault.LARGER, ShareFault.REVERSED)


@dataclass(frozen=True, kw_only=True, slots=True)
class SeriesFacts:
    """What is known of the series of a run. `relate` relates two variables, and `relate_sums` two
    sums of several, of which it knows less. `passes_on` tells the
    donors for which the relation of one donor's amounts does not hold (`SeriesRelated.gives`),
    `receives_core` the recipients for which it does not (`SeriesRelated.core`), and
    `gives_bilaterally` the donors for which a fact of bilateral aid refuses
    (`SeriesRelated.bilateral`). `funds` tells the donors that pay for what another gives, and
    `counts_payment` the amounts that surely have the payment and what is made of it.
    `at_one_date` tells the variables whose years do not add up. `part_of` tells the parties that a
    party is a part of, as an agency is of its country.

    None has a default, since a check without one of them would find less and say nothing of it."""

    relate: RelateSeries
    relate_sums: RelateSums
    passes_on: DonorPassesOn
    receives_core: ReceivesCore
    gives_bilaterally: GivesBilaterally
    funds: Funds
    counts_payment: CountsPayment
    at_one_date: HeldAtOneDate
    part_of: PartOf


@dataclass(frozen=True, kw_only=True, slots=True)
class Memberships:
    """What lies inside the groups of a frame: the `parties` of each group total
    (`dfo_analysis_engine.kernel.party_totals`), which `places` overlap, what is known of one
    `party`, what two of them share in a period (`shared_in`) and what others leave of it
    (`left_over`, whose reads for many members `ahead` makes as one), which parties `may_meet`, and
    the `variables` a root's `stat_var` cell adds up. `series` is what is known of those variables.
    With `None`, two amounts of different ones share nothing, nor do those of an agency and its
    country, the years of each add up, and no share is compared with its whole. Two places or
    parties refuse a share only where each is `single`.
    `inside` tells the parties of a total whose members are not declared.
    `failed` is called where a check cannot be made. `spent` says that the time of the check, which
    starts when it is first asked, is over. `stored` gives what the values of a root add up.
    `with_result` asks an evaluation to state what its result adds up
    (`dfo_analysis_engine.run.evaluate.Evaluation.amounts`) in place of the check, for a caller that
    reads the result as a root of another tree, and `states_result` beside it. With `check` false an evaluation does neither, for
    a caller that reads the figures alone. `most_rows` is the most amounts of one sum the check may
    hold (`Amounts.sum_rows`), and a result with a larger one could not be checked, `None` for a
    caller that bounds none."""

    parties: PartyMembers
    places: PlacesOverlapping
    party: PartyDescribed
    series: SeriesFacts | None
    single: IsSingle
    inside: IsInside
    shared_in: SharedIn = lambda role, one, other, shared, period: PlaceOverlap(
        places=(one, other), shared=shared
    )
    left_over: LeftOver = lambda role, one, other, taken, period: None
    ahead: ReadAhead = lambda role, one, other, taken: None
    may_meet: MayMeet = lambda role, one, other: False
    variables: VariablesRead = lambda stat_var: frozenset({stat_var})
    failed: Callable[[], None] = lambda: None
    spent: Callable[[], bool] = lambda: False
    stored: StoredAmounts = _own_amounts
    with_result: bool = False
    states_result: bool = False
    check: bool = True
    most_rows: int | None = None


def parties_of(memberships: Memberships | None) -> PartyMembers | None:
    return None if memberships is None else memberships.parties
