"""What a caller knows of the groups in a frame, and what a sum over them can count twice.

World beside Kenya double counts and no column says so, and a sum that drops a column leaves nothing
to ask about, so `Amounts` keeps what each value adds up (`run.amounts`).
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
    """Two places or parties that may include the same amounts. `shared` is one inside both, None
    when not all members are known; `in_some_years` is set when it was in one for some years
    only.
    """

    places: tuple[str, str]
    shared: str | None
    in_some_years: str | None = None

    @property
    def doubt(self) -> int:
        return overlap_doubt(self.shared, self.in_some_years)


def overlap_doubt(shared: str | None, in_some_years: str | None) -> int:
    """0 where they overlap, 1 where `shared` was in one for some years only, 2 where none is known."""
    if shared is None:
        return 2
    return 0 if in_some_years is None else 1


class ReadFailed(Exception):
    """A check that meets this ends with `Cut.AGAIN`, unless its finding is certain anyway."""


@dataclass(frozen=True, slots=True)
class PlacesNotTold:
    """With `named` false nothing could be asked (a read failed), and a finding names no two of
    them.
    """

    ones: frozenset[str]
    others: frozenset[str]
    named: bool = True


type PlacesOverlapping = Callable[[Collection[str]], Iterable[PlaceOverlap | PlacesNotTold]]
"""Known sharers come first, then groups not told apart. A caller may stop at any one."""

type SharedIn = Callable[[str, str, str, str, str], PlaceOverlap | None]
"""(role, two places or parties, one inside both today, period). None where the days that would tell
are unknown.
"""

type LeftOver = Callable[[str, str, str, Collection[str], str | None], str | None]
"""A member both include for all the period that none of the group taken away includes, or None.
Raises `ReadFailed` when it cannot be read. With no period, one both include today.
"""

type MayMeet = Callable[[str, str, str], bool]
"""Past members count too."""

type ReadAhead = Callable[[str, str, str, Collection[str]], None]
"""Reads at once what `LeftOver` would read per member, or raises `ReadFailed`."""

type PartyDescribed = Callable[[str, str, str, str | None], PartyCells]
"""(role, id, period, provenance of a row that names it)."""

type VariablesRead = Callable[[str], frozenset[str]]
"""The variables a root's `stat_var` cell adds up."""


class SeriesRelation(StrEnum):
    """How the amounts of a first series lie to those of a second, for one place, party and
    period."""

    APART = "apart"
    EQUAL = "equal"
    INCLUDES = "includes"
    INSIDE = "inside"
    OVERLAPS = "overlaps"
    NOT_KNOWN = "not_known"


@dataclass(frozen=True, slots=True)
class SeriesRelated:
    """How two series of one donor relate. `refuses` means the fact can refuse a figure adding both.

    `gives` says that the first (and the second) counts money given to an organisation that the
    other may count again as its giving, `core` the same only for such recipients, `imputes` as the
    donor's own share of it. `ratio` says the first over the second is no share of a whole.
    `bilateral` means refusal only where the donor's aid is all bilateral, with `refuses` false.
    `forms` are forms of one flow, such as net and gross.
    """

    relation: SeriesRelation
    refuses: bool = False
    gives: tuple[bool, bool] = (False, False)
    forms: bool = False
    core: tuple[bool, bool] = (False, False)
    imputes: tuple[bool, bool] = (False, False)
    bilateral: bool = False
    ratio: bool = False


type RelateSeries = Callable[[str, str], SeriesRelated]
"""`relate(one, other)` for two statistical variables; unknown ones give `NOT_KNOWN`.

The reverse swaps `INCLUDES` with `INSIDE` and the two of `gives`, `core` and `imputes`, so a pair
is asked once. A check asks tens of thousands of times within its time limit, so an answer reads
nothing.
"""

type RelateSums = Callable[[frozenset[str], frozenset[str]], SeriesRelated]
"""At most how two sums relate. `APART` only when every pair is, with `refuses` only when all have
it, and `gives`, `core` and `imputes` false only when they are for every pair. Any other answer says
nothing, and the caller asks pair by pair. Sums may have thousands, so it does not relate every two.
"""


class AtOneDate(StrEnum):
    """What the amounts of a series are at one date, so that a sum of its years counts them again."""

    NO = "no"
    """A flow counts a period, so its years add up."""
    MONEY = "money"
    """Held or owed, such as a debt."""
    PEOPLE = "people"
    NOT_KNOWN = "not_known"


type HeldAtOneDate = Callable[[str], AtOneDate]
"""Asked once per variable, and an answer reads nothing."""

type IsSingle = Callable[[str, str], bool]
"""A group is not single, nor is one of which that is unknown."""


type IsInside = Callable[[str, str, str], bool]
"""Whether the second lies in the total named last though its members are not declared."""


class PassesOn(StrEnum):
    """Whether a donor gives money that others gave it, as a multilateral organisation does."""

    NO = "no"
    ITSELF = "itself"
    SOME = "some"


type DonorPassesOn = Callable[[str], PassesOn]
type ReceivesCore = Callable[[str, str | None], bool]
"""Whether money given to the recipient may be counted again as what the donor (None: any) gives."""

type GivesBilaterally = Callable[[str], bool]
"""Whether the donor is a country or a group of countries alone."""


class Pays(StrEnum):
    """Whether a donor pays for what another donor gives."""

    YES = "yes"
    """It does, or a member of it does."""
    NO = "no"
    NOT_KNOWN = "not_known"


type Funds = Callable[[str, str, str], Pays]
"""(donor, next donor, period)."""

type CountsPayment = Callable[[frozenset[str], str | None, frozenset[str], str | None], bool]
"""Whether one amount surely has all the donor pays an organisation, and another all it gives."""


SHARED_AMOUNTS_RULES = 11
"""Version of the refusal and caution rules for what values add up. Raise it in the same change as
any check or declared fact (such as `NESTINGS`) that alters what is refused or cautioned. Stored
with results, so older checks can be told.
"""


class Cut(StrEnum):
    """Why a check ended before it was done."""

    AGAIN = "again"
    """Time ran out or a read failed. Another run may settle it."""
    LASTING = "lasting"
    """Too much to compare, or facts leave it open. Another run ends the same way."""


def surer_cut(one: Cut | None, other: Cut | None) -> Cut | None:
    return Cut.AGAIN if Cut.AGAIN in (one, other) else one or other


@dataclass(frozen=True, slots=True)
class Checked[T: (CountedTwice, AddedOverYears, PartOfNoWhole)]:
    """With neither `found` nor `cut` there is nothing to find. A `certain` finding leaves nothing
    to `cut`; with `cut` alone the check could not be made.
    """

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
    """Rows of `source` that values of a frame count: `values` is, per row, the counting value.

    `in_part` is a non-plain sum such as a mean, `taken` subtracted, `chosen` picked by value,
    `in_doubt` a tie, `again` a side added to itself. Rows with one number of `sides` are never
    compared. `difference` numbers parts no difference separates (0: untouched); `averaged` numbers
    amounts of periods a mean read together, never added to one another.
    """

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
    """The sums that values are divided by; `values` of `parts` number them. `counted` is what each
    quotient divides. `whole` marks shares, and `outside` quotients too large to be shares.
    """

    parts: tuple[CountedRows, ...]
    sums: pa.Array
    values: pa.Array
    counted: tuple[CountedRows, ...]
    quotients: pa.Array
    whole: bool = False
    outside: Mapping[int, PartOfNoWhole] = field(default_factory=dict)

    def read_by(self, rows: pa.Array, values: pa.Array) -> Divisors:
        return replace(
            self, sums=self.sums.take(rows), values=values, quotients=self.quotients.take(rows)
        )


@dataclass(frozen=True, slots=True)
class Amounts:
    """What the values of a frame add up. A value with no row counts none. With `parts` None it is
    unknown and `cut` says why.
    """

    parts: tuple[CountedRows, ...] | None
    divisors: tuple[Divisors, ...] = ()
    cut: Cut | None = None

    @property
    def counted_rows(self) -> int:
        return sum(len(part.rows) for part in self._all_parts())

    @property
    def sum_rows(self) -> tuple[int, ...]:
        """What the values count, then the sums they are divided by, compared one at a time."""
        sums = (self.parts or (), *(each.parts for each in self.divisors))
        return tuple(sum(len(part.rows) for part in parts) for parts in sums)

    @property
    def nbytes(self) -> int:
        """Each shared table counts once."""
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
"""None means each row is a separate amount; `Amounts(parts=None)` that it cannot be told."""


def _own_amounts(content_version: str, frame: Frame, most_rows: int | None) -> Amounts | None:
    return None


@dataclass(frozen=True, slots=True)
class CountedTwice:
    """Two places, parties or series that a value adds although both include the same amounts.

    `refs` is one ref twice for one place added twice, empty for series. `member` inside both is
    None when unknown. `certain` is set only on a fact that may refuse. `donors` and `funded` mark
    money one gave that may recur in the other's giving (`funded` is never `certain`). `periods` are
    of one amount two sums both have, and make it certain. `groups` are the group totals counted
    beside a party each may include. Only a `certain` finding has a `node`, the first step with the
    fault.
    """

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
        if self.certain or self.funded:
            return 0
        return overlap_doubt(self.member, self.in_some_years)


@dataclass(frozen=True, slots=True)
class CoveringAmount:
    """The one amount of `member` that covers both of a finding."""

    member: str
    value: float
    unit: UnitCell | None
    series: str


@dataclass(frozen=True, slots=True)
class AddedOverYears:
    """A series held at one date that a value adds over periods, for one place and party.

    `part` is an included variable of one of the two amounts. Only a `certain` finding has a `node`.
    """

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
    LARGER = "larger"
    """The part has a group total that the whole leaves out, and is larger."""
    REVERSED = "reversed"
    PARTLY = "partly"
    NOT_KNOWN = "not_known"


@dataclass(frozen=True, slots=True)
class PartOfNoWhole:
    """A share whose whole lacks its part, or is not known to have it.

    `refs` tell part and whole apart, or name the part alone where the whole has several. `lacking`
    says that the whole has no amount of the part's in `period`. `dimension` is empty where neither
    `refs` nor `series` are known to tell them apart. Only a `certain` finding has a `node`.
    """

    fault: ShareFault
    series: tuple[str, str]
    refs: tuple[str, str] | tuple[str] | tuple[()] = ()
    dimension: str = ""
    period: str = ""
    lacking: bool = False
    node: int | None = None

    @property
    def certain(self) -> bool:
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
    """What lies inside the groups of a frame, and the facts a check asks for.

    Without `series`, amounts of different variables share nothing, years add up and no share is
    compared with its whole. Places refuse a share only where each is `single`. `with_result` states
    what a result adds up instead of checking it, `states_result` does both, `check` false neither.
    Beyond `most_rows` amounts in one sum, a result cannot be checked.
    """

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
