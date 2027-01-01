"""Leaving named members out of a sum (`AggregateOpSpec.leave_out`).

A sum without a member is the whole's sum less that member's rows, so `aggregate` settles
its input as it does for the whole, party totals and units included, and only then takes the
members' rows out. Taking them out first would settle another population: a total beside one
member stops being a total beside members once that member is gone.

What a name covers is no fact of the frame. A donor's rows can sit under its own agencies and
a sector's under its sub-sectors, and a row can have an amount that includes the member under
another name. The caller states both per name (`Covers`), and without that a call is refused.
The first is part of the op-spec (`LeaveOut.covered`, filled by `with_coverage`), since it
decides the rows summed. The second decides refusals alone, so it is read as the call runs, and
a caller running a stored op-spec over the data it was stored for gives `NO_HOLDERS`: that sum
was checked when it was first computed.

A column in `group_by` lists its members, and the names go from the list. Each row that stays
is its own cell's figure, so a total that includes a member counts nothing twice and is no
holder: `LeftOutMemberHeldError` is for the columns the sum adds across. No total is settled on
a listed column either, so a group's own total stands beside its members, and `with_coverage`
has it go with them.

The refusals:

- `LeaveOutRuleError`: the column is not one the sum reads by its members, no caller states
  what the names cover, or no row is left to sum.
- `LeftOutGroupWithoutMembersError`: the name is a group, or covers a party total, whose
  members the caller does not state and whose own row the settled input does not have, or has
  on a listed column beside a party that may be one of them. The members' rows would stay in
  the sum.
- `LeftOutMemberAbsentError`: nothing any name of the call covers has a row among those the sum
  reads, so the sum would be the whole's under another name.
- `LeftOutMemberHeldError`: a row that stays may include the member's amount.

A name with no row beside others that have rows takes nothing out, and the sum stands. The
record says so (`LeftOutMember.refs` empty), on whichever column it is named, since a reader is
told of the call's names together. No row of its own shows where its amount is, so it is judged
further than a name with rows: against every total that stays, against the regions that stay
beside a country, and as a group with no members stated where the caller does not know the name
(`Covered.unlisted`).

A group goes by the members the caller states and by its own total, which is settled like any
other. `without_party_totals` keeps a party total only where no member present may belong to
it, so a total with a row in the settled input is its group's money, apart from every member
beside it, and goes with the name. A party a name covers that has no row is not present for
that rule to read, and neither is one total read against another, so `without_members` applies
it to both (`Covered.classes`): a total stays only where its class differs.

Given `Memberships`, totals are settled cell by cell (`dfo_analysis_engine.kernel.party_totals`),
so a total stays in a year that lists no party that may be inside it. Every total that stays in any
cell is then judged against all that the name covers, by the members of each, and so is every
group of places. A total that goes is judged against the parties that stay in the same way.

Which rows are totals comes from the party's kind column, so a sum across a party column of a
frame without one is refused by `LeaveOutRuleError`.

An exclusion outlives the call that makes it. Each later call has its `LeftOutMember` records,
with the cells each name covered when the sum was computed. Two results leave the same members
out where those bodies are the same, whatever the names (`LeftOutMember.bodies`). A total that
may stand in a list is no figure of a member not listed until the result of a later call drops
the column, by adding across it, by reading its one row or by naming one of its cells. That
call is the sum without the member with the member's rows already gone, so one function
(`_judged`) judges both and says what each still adds, by the rows the verb states it read and
the columns its result has (`verbs.side_read.SideRead`). A later call settles its totals with
no row of the member beside them, so it may refuse a total that the sum itself drops. A column
is judged while the result has it, under the name the result gives it (`LeftOutMember.at`): the
column of a side that dropped its own is another list's, whose members no sum left out. A
member one side of a `sum_of` left out is not looked for in the rows of the other.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import count_distinct, distinct
from dfo_analysis_engine.kernel.common import Exclusions, may_hold, party_classes
from dfo_analysis_engine.kernel.memberships import Memberships, PlacesNotTold
from dfo_analysis_engine.kernel.party_totals import PartyCells, totals_left_out, totals_over
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_LEVELS,
    PLACE_ROLE,
    TOTAL_KIND,
    TYPED_ROLES,
    WHOLE_CELL,
    PartyKind,
    kind_column,
    levels_of,
    names_a_country,
    type_column,
    whole_column,
)
from dfo_analysis_engine.vocabulary.time_grain import is_interval

_MEMBER_KIND: PartyKind = "party"
_RESIDUAL_KIND: PartyKind = "residual"
_NONE_SETTLED = Exclusions()


@dataclass(frozen=True, kw_only=True)
class Covered:
    """What one member's name covers in a column, as the column's cells spell it.

    `refs` are the cells whose rows are the member's: a party's own bodies, a code and the
    codes below it, a label beside its code. The name itself always counts as one. `held_by`
    are the other cells whose own rows may include the member's amounts: a code whose rows
    total its children's, or a total of parties.

    `group` says the name is a group of members. `refs` are then its members, each with what
    it covers. The group's own cell is a total, which goes with the name where the settled
    input has its row.

    `unstated` are the column's cells for rows whose source states no code. They may include
    the member's amounts, so those that stay are counted (`LeavingOut.residuals_kept`).

    `classes` gives the class of each party of `refs` (`place_type.PartyClass`). A party with
    no class there may be inside any total.

    `unlisted` says the caller cannot tell the name from that of a group, whose members' rows
    would stay. It decides nothing for a name with a row.
    """

    refs: frozenset[str] = frozenset()
    held_by: frozenset[str] = frozenset()
    unstated: frozenset[str] = frozenset()
    group: bool = False
    classes: Mapping[str, str | None] = field(default_factory=dict)
    unlisted: bool = False


type Covers = Callable[[str, str], Covered]
"""What the member named second covers in the column named first. The caller builds it from
its code index, which the engine cannot read."""


def covered_beside(covered: Covered, member: str, *, listed: bool) -> frozenset[str]:
    """The cells beside `member`'s own whose rows go with it, by what it `covered`. Where the sum
    has `listed` the column's members, a group with members stated also takes its own total, the
    one cell that holds a group."""
    beside = covered.refs - {member}
    if listed and covered.group and beside:
        beside |= covered.held_by - {member}
    return beside


def with_coverage(
    entries: Sequence[Mapping[str, Any]], covers: Covers, *, grouped: Collection[str] = ()
) -> list[dict[str, Any]]:
    """The `leave_out` `entries` of an op-spec's JSON, each that states no `covered` given what
    `covers` says each of its values covers (`covered_beside`). `grouped` are the columns the sum
    lists the members of. An entry that is not of `LeaveOut`'s shape stays as it is, for the op-spec
    to refuse."""

    def coverage(column: str, member: str) -> dict[str, Any]:
        covered = covers(column, member)
        beside = covered_beside(covered, member, listed=column in grouped)
        stated: dict[str, Any] = {"refs": sorted(beside)}
        if covered.group:
            stated["group"] = True
        if covered.unstated:
            stated["unstated"] = sorted(covered.unstated)
        return stated

    filled: list[dict[str, Any]] = []
    for entry in entries:
        column, values = entry.get("column"), entry.get("values")
        if (
            "covered" not in entry
            and isinstance(column, str)
            and isinstance(values, list)
            and all(isinstance(value, str) for value in values)
        ):
            entry = {**entry, "covered": {value: coverage(column, value) for value in values}}
        filled.append(dict(entry))
    return filled


@dataclass(frozen=True, kw_only=True)
class LeftOutMember:
    """One member a sum left out: the `member` named in `column`, every cell it `covered`, itself
    among them, the `refs` of those whose rows went with it, and the `periods` in which it had
    one, each sorted. `group` is whether members of a group went, which are those the caller
    states for every period. A member with no row in the sum has no `refs` and no `periods`.
    `levels` are the place levels of its own row, or those all its rows share where every cell
    it covered had one, else none. `totals` are the cells it covered that are party totals, and
    `unstated` is `Covered.unstated`.

    A sum adds no party total but a whole one, or by `Memberships` those its cell has no members
    for, so a later call that drops the column reads of those `refs` the others and `whole`, each
    such total with its class. `summed_periods` are the `periods` in which one of these had a row
    a sum adds.

    `at` is the column of the result that lists the members beside this one: `column` where the
    sum groups by it, another where a later call paired it with one, and empty once a call has
    pooled it. The record stays then, since the figures still lack the member."""

    column: str
    member: str
    covered: tuple[str, ...]
    refs: tuple[str, ...]
    periods: tuple[str, ...]
    group: bool = False
    levels: tuple[str, ...] = ()
    totals: tuple[str, ...] = ()
    whole: tuple[tuple[str, str | None], ...] = ()
    summed_periods: tuple[str, ...] = ()
    unstated: tuple[str, ...] = ()
    at: str = ""

    @property
    def listed(self) -> bool:
        """Whether the result has a column that lists the members beside this one."""
        return bool(self.at)

    @property
    def bodies(self) -> frozenset[str]:
        """The cells it covered, less a group's name and its totals. Such a total is the money of
        the group's members, so a group and its members named one by one leave out the same. A
        total of the group with no row is not known for one, and stays among them."""
        named = {self.member, *self.totals} if self.group else set()
        return frozenset(self.covered) - named


@dataclass(frozen=True, kw_only=True)
class LeavingOut:
    """What `leave_out` did to a sum. A row that two `members` cover is counted under each.

    `periods` are those the whole has a row in, sorted, against which a member's own say
    where it has no figure.
    `residuals_kept` gives, for each column members left, the unallocated residuals and
    the cells for no stated code (`Covered.unstated`) the sum still adds, which may include a
    member's amounts. `cells_kept` gives, for each party role members left, the sorted cells
    the sum still adds. Neither has a column the sum lists. `groups_left_empty` are the
    keys of the groups whose every row went, which the result has no row for, less those of a
    member the sum lists, whose absence is what was asked.
    """

    members: tuple[LeftOutMember, ...]
    periods: tuple[str, ...]
    residuals_kept: tuple[tuple[str, tuple[str, ...]], ...] = ()
    cells_kept: tuple[tuple[str, tuple[str, ...]], ...] = ()
    groups_left_empty: tuple[tuple[tuple[str, str], ...], ...] = ()


class LeaveOutRuleError(Exception):
    """A `leave_out` the call cannot take, `detail` naming the rule. Maps to `op_spec_invalid`."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class NoMemberLeftError(LeaveOutRuleError):
    """The names cover every row the sum would add, which only the data show."""


class LeftOutMemberAbsentError(Exception):
    """Nothing any of `members`, each a `(column, member)` the call names, covers has a row among
    those the sum reads."""

    def __init__(self, members: Sequence[tuple[str, str]]) -> None:
        self.members = tuple(members)
        super().__init__(f"no row for any of {self.members!r}")


class LeftOutGroupWithoutMembersError(Exception):
    """`member` of `column` is a group, or covers one, with no members stated. `group` is that
    group's cell. `earlier` is `LeftOutMemberHeldError`'s."""

    def __init__(self, *, column: str, member: str, group: str, earlier: bool = False) -> None:
        self.earlier = earlier
        self.column = column
        self.member = member
        self.group = group
        super().__init__(f"{group!r} in {column!r} is a group with no members stated")


class LeftOutMemberHeldError(Exception):
    """The rows of `held_by`, cells of `column` the call reads, may include `member`, which the
    call names or, where `earlier`, a step before it left out."""

    def __init__(self, *, column: str, member: str, held_by: Sequence[str], earlier: bool) -> None:
        self.earlier = earlier
        self.column = column
        self.member = member
        self.held_by = tuple(held_by)
        super().__init__(f"{member!r} may be inside {self.held_by!r} in {column!r}")


class MemberCoverage(Protocol):
    """What an op-spec states one name covers (`Covered`, whose holders and classes it leaves
    out)."""

    @property
    def refs(self) -> Collection[str]: ...
    @property
    def group(self) -> bool: ...
    @property
    def unstated(self) -> Collection[str]: ...


class LeftOutColumn[C: MemberCoverage](Protocol):
    """The names one entry of `leave_out` takes out of a column, with what each covers."""

    @property
    def column(self) -> str: ...
    @property
    def values(self) -> Sequence[str]: ...
    @property
    def covered(self) -> Mapping[str, C] | None: ...


@dataclass(frozen=True, kw_only=True)
class NamedMember:
    """A member to leave out, with what it covers. `refs` are the cells whose rows are its own,
    the name itself among them. `totals` are those of `refs` that are party totals in the
    frame before its totals are settled. `unlisted` is `Covered.unlisted`, `judged` whether the
    name is checked at all (`NO_HOLDERS`), and `listed` is `LeftOutMember`'s."""

    column: str
    member: str
    refs: frozenset[str]
    group: bool
    totals: frozenset[str]
    unstated: frozenset[str]
    unlisted: bool
    judged: bool
    listed: bool


NO_HOLDERS: Literal["no_holders"] = "no_holders"
"""In place of a `Covers`, for a stored op-spec run again over the data it was stored for."""

type Checked = Covers | Literal["no_holders"]
"""What a call checks its left-out members' holders by."""


def named_members(
    frame: Frame,
    leave_out: Sequence[LeftOutColumn[Any]],
    *,
    columns: Collection[str],
    group_by: Collection[str],
    covers: Checked | None,
    memberships: Memberships | None = None,
) -> tuple[NamedMember, ...]:
    """The members `leave_out` names, each with the rows its entry's `covered` gives it.
    `frame` is the call's input before its totals are settled, which tells a total settling
    drops from one with no row. `columns` are those the call sums across or, those in
    `group_by`, lists by the members they name. `memberships` tell a place from the regions
    around it without a type column.

    Raises:
        LeaveOutRuleError: A column outside `columns`, a place column whose rows no type
            column tells apart from the regions around them, or no `covers` or `covered`.
    """
    named: list[NamedMember] = []
    for entry in leave_out:
        column = entry.column
        if column not in columns:
            raise LeaveOutRuleError(
                f"leave_out names {column!r}, which this sum does not read by its members; it "
                f"takes {sorted(columns)}"
            )
        listed = column in group_by
        if (
            not listed
            and memberships is None
            and column in TYPED_ROLES
            and column not in PARTY_ROLES
            and type_column(column) not in frame.columns
            and count_distinct(frame.table, column) > 1
        ):
            raise LeaveOutRuleError(
                f"leave_out on {column!r} needs the {type_column(column)!r} column, which tells "
                "a place from the regions whose figures include it"
            )
        if covers is None or entry.covered is None:
            raise LeaveOutRuleError(
                "leave_out needs to know what each name covers, which is not available here"
            )
        for member in entry.values:
            covered = entry.covered[member]
            refs = frozenset({member, *covered.refs})
            named.append(
                NamedMember(
                    column=column,
                    member=member,
                    refs=refs,
                    totals=frozenset(_of_kind(frame.table, column, TOTAL_KIND, among=refs)),
                    unstated=frozenset(covered.unstated),
                    group=covered.group,
                    unlisted=covers != NO_HOLDERS and covers(column, member).unlisted,
                    judged=covers != NO_HOLDERS,
                    listed=listed,
                )
            )
    return tuple(named)


def rows_covered(table: pa.Table, named: Sequence[NamedMember]) -> pa.Array:
    """Whether one of `named` covers each row of `table`."""
    covered = pa.repeat(pa.scalar(False), table.num_rows)
    for one in named:
        covered = array_kernel("or", covered, _is_one_of(table, one.column, one.refs))
    return covered


def without_members(
    table: pa.Table,
    named: Sequence[NamedMember],
    *,
    covers: Checked | None,
    settled_out: Exclusions = _NONE_SETTLED,
    memberships: Memberships | None = None,
) -> tuple[pa.Table, LeavingOut]:
    """`table`, the rows the sum reads once its totals and unit are settled, less every row
    one of `named` covers, and the record of what went. `settled_out` has the totals that
    settling left out of any cell, and `memberships` what is inside the totals and groups of
    places that stay.

    Raises:
        LeftOutGroupWithoutMembersError: A name is a group, or covers a party total, whose
            members its coverage does not state, with no row in `table` or, on a listed column,
            beside a party that may be one of them. Or it has no row, and the caller does not
            know whether it is a group.
        LeftOutMemberAbsentError: No member covers any of the rows.
        LeftOutMemberHeldError: A row that stays may include a member's amount.
        NoMemberLeftError: No row stays.
    """
    members: list[LeftOutMember] = []
    dropped = _totals_dropped(settled_out)
    for one in named:
        rows = table.filter(_is_one_of(table, one.column, one.refs))
        went = distinct(rows, one.column)
        group = (
            _listed_group_without_members(one, table)
            if one.listed
            else _group_without_members(one, went, dropped=dropped.get(one.column, frozenset()))
        )
        if group is not None:
            raise LeftOutGroupWithoutMembersError(column=one.column, member=one.member, group=group)
        whole, summed = _added(rows, one, table=table, memberships=memberships)
        members.append(
            LeftOutMember(
                column=one.column,
                member=one.member,
                covered=tuple(sorted(one.refs)),
                refs=tuple(went),
                periods=tuple(distinct(rows, TIME_PERIOD_COLUMN)),
                group=one.group and bool(went) and went != [one.member],
                levels=_levels(rows, one, went),
                totals=tuple(sorted(one.totals)),
                whole=whole,
                summed_periods=tuple(distinct(summed, TIME_PERIOD_COLUMN)),
                unstated=tuple(sorted(one.unstated)),
                at=one.column if one.listed else "",
            )
        )
    if named and not any(gone.refs for gone in members):
        raise LeftOutMemberAbsentError([(one.column, one.member) for one in named])
    for one, gone in zip(named, members, strict=True):
        if one.unlisted and not gone.refs:
            raise LeftOutGroupWithoutMembersError(
                column=one.column, member=one.member, group=one.member
            )
    kept = table.filter(array_kernel("invert", rows_covered(table, named)))
    if not kept.num_rows:
        raise NoMemberLeftError("leave_out names every member this sum adds, so none is left")
    pooled = [gone for one, gone in zip(named, members, strict=True) if not one.listed]
    facts = _judged([(kept, pooled)], covers=covers, settled=True, memberships=memberships)
    periods = distinct(without_listed(table, named), TIME_PERIOD_COLUMN)
    return kept, replace(facts, members=tuple(members), periods=tuple(periods))


def judged_cells(
    column: str, member: str, covered: Collection[str], covers: Covers
) -> list[tuple[str, Covered]]:
    """The cells a sum across `column` is checked for where `member` is left out, each with what
    `covers` says of it: the name, and each cell of `covered`, what it covered when it was left
    out, that `covers` no longer gives it. `_judged` reads the caller's coverage of these alone,
    so a caller that keeps an answer keys it by them."""
    named = covers(column, member)
    lapsed = sorted(set(covered) - named.refs - {member})
    return [(member, named), *((cell, covers(column, cell)) for cell in lapsed)]


def judge_dropped(
    table: pa.Table,
    left_out: Mapping[str, Collection[LeftOutMember]],
    *,
    dropped: Collection[str],
    covers: Checked | None,
    memberships: Memberships | None = None,
) -> LeavingOut | None:
    """What a call that reads `table`, its totals settled, still adds of the members the sums
    behind each variable left out (`left_out`, by `stat_var` cell) of the columns its result
    drops (`dropped`, against `LeftOutMember.at`), None where there are none. Its `periods` are
    the points in time `table` has a row in, since an interval says no year.

    Raises:
        LeaveOutRuleError, LeftOutMemberHeldError: As `_judged`.
        LeftOutGroupWithoutMembersError: As `_judged`, or a whole total left out may include a
            party that stays.
    """
    parts = [
        (table.filter(_is_one_of(table, STAT_VAR_COLUMN, {variable})), gone)
        for variable in (distinct(table, STAT_VAR_COLUMN) if left_out else ())
        if (gone := [_summed(one) for one in left_out.get(variable, ()) if one.at in dropped])
    ]
    if not parts:
        return None
    return _judged(parts, covers=covers, settled=False, memberships=memberships)


def _summed(one: LeftOutMember) -> LeftOutMember:
    """`one` with the rows a sum across its column would have read of it."""
    refs = set(one.refs).difference(set(one.totals).difference(dict(one.whole)))
    return replace(one, refs=tuple(sorted(refs)), periods=one.summed_periods)


def _judged(
    parts: Sequence[tuple[pa.Table, Collection[LeftOutMember]]],
    *,
    covers: Checked | None,
    settled: bool,
    memberships: Memberships | None,
) -> LeavingOut:
    """What the rows of each of `parts` still hold, or may, of the members beside them, whose rows
    are gone. `settled` is whether the totals of the rows were settled with the members' rows
    beside them, as in the sum that leaves them out: a total that stayed is then none of a party
    that had a row, and a place is of its level. A later call has the rows alone, so there each
    cell a member covered is judged as one with no row is.

    A member is judged by its name and by each cell it covered that `covers` no longer gives it
    (`judged_cells`). A stored call was judged when it was first computed (`NO_HOLDERS`).

    Raises:
        LeaveOutRuleError: No `covers`, or a party column with no kind column.
        LeftOutMemberHeldError: A row may include a member's amount.
        LeftOutGroupWithoutMembersError: The caller does not know a place's name
            (`Covered.unlisted`), and a place of another level, which it may include, stays.
    """
    if covers is None and any(gone for _, gone in parts):
        raise LeaveOutRuleError(
            "this input leaves members out, and what may include them is not available here"
        )
    members: dict[LeftOutMember, None] = {}
    residuals: dict[str, set[str]] = {}
    cells: dict[str, set[str]] = {}
    periods: set[str] = set()
    for rows, gone in parts:
        periods.update(distinct(rows, TIME_PERIOD_COLUMN))
        for one in sorted(gone, key=lambda one: (one.column, one.member)) if not settled else gone:
            members[one] = None
            column = one.at or one.column
            if covers is not None and covers != NO_HOLDERS:
                _refuse_holders(
                    rows, one, column, covers=covers, settled=settled, memberships=memberships
                )
            held = set(distinct(rows, column))
            unallocated = {
                *_of_kind(rows, column, _RESIDUAL_KIND),
                *held.intersection(one.unstated),
            }
            if unallocated:
                residuals.setdefault(one.column, set()).update(unallocated)
            if one.column in PARTY_ROLES:
                cells.setdefault(one.column, set()).update(held)
    return LeavingOut(
        members=tuple(members),
        periods=tuple(sorted(period for period in periods if not is_interval(period))),
        residuals_kept=tuple((column, tuple(sorted(held))) for column, held in residuals.items()),
        cells_kept=tuple((column, tuple(sorted(held))) for column, held in cells.items()),
    )


def _refuse_holders(
    rows: pa.Table,
    gone: LeftOutMember,
    column: str,
    *,
    covers: Covers,
    settled: bool,
    memberships: Memberships | None,
) -> None:
    """Refuse `rows` where a cell of `column` may include amounts of `gone` (`_judged`)."""
    place = column in TYPED_ROLES and column not in PARTY_ROLES
    beside = gone.refs if settled else ()
    present = set(distinct(rows, column))
    for cell, held in judged_cells(gone.column, gone.member, gone.covered, covers):
        held_by = present.intersection(held.held_by)
        if column in PARTY_ROLES and memberships is not None:
            over, group = _parties_overlapping(
                rows, gone, column, cell=cell, held=held, memberships=memberships
            )
            if group is not None:
                raise LeftOutGroupWithoutMembersError(
                    column=column, member=gone.member, group=group, earlier=not settled
                )
            held_by |= over
        elif column in PARTY_ROLES:
            # A group's name is no party of its own where its members are known.
            own = {cell} if beside or (held.refs - {cell} and held.group) else set()
            unseen = (held.refs | {cell}).difference(beside, own)
            classes = {**held.classes, **dict(gone.whole)}
            held_by |= _totals_holding(
                rows, column, {classes.get(ref) for ref in unseen.union(dict(gone.whole))}
            )
            if not settled and (group := _whole_with_members(rows, gone, column)):
                raise LeftOutGroupWithoutMembersError(
                    column=column, member=gone.member, group=group, earlier=True
                )
        elif place and memberships is not None:
            held_by |= _places_over(held.refs | {cell}, rows, column, memberships=memberships)
        elif place and not beside:
            held_by |= _regions(rows, column, apart=gone.levels)
        if held_by:
            raise LeftOutMemberHeldError(
                column=column, member=gone.member, held_by=sorted(held_by), earlier=not settled
            )
        if (
            held.unlisted
            and place
            and memberships is None
            and not beside
            and _others(rows, column, apart=gone.levels)
        ):
            raise LeftOutGroupWithoutMembersError(
                column=column, member=gone.member, group=cell, earlier=not settled
            )


def without_listed(table: pa.Table, named: Sequence[NamedMember]) -> pa.Table:
    """`table` less the rows of the `named` members the sum lists, whose groups the result is
    not asked for, so its coverage counts none of them."""
    for one in named:
        if one.listed:
            covered = _is_one_of(table, one.column, one.refs)
            table = table.filter(array_kernel("invert", covered))
    return table


def _totals_dropped(settled_out: Exclusions) -> dict[str, frozenset[str]]:
    """The party totals `settled_out` names, by role column."""
    dropped: dict[str, frozenset[str]] = {}
    for record in settled_out.records:
        for role in record.entities:
            dropped[role] = dropped.get(role, frozenset()).union(record.parties or ())
    return dropped


def _group_without_members(
    one: NamedMember, went: Collection[str], *, dropped: Collection[str]
) -> str | None:
    """The group `one` is or covers whose members' rows would stay in the sum, None when there
    is none. `went` are the cells of `one` with a row once totals are settled, and `dropped` the
    totals settling left out of any cell. A total settling dropped stood beside members, so it
    needs them stated. The name's own total has them when the name covers any other cell."""
    others = one.refs - {one.member}
    if one.group and not others:
        return None if went and one.member not in dropped else one.member
    unstated = one.totals.difference(went) | one.totals.intersection(dropped)
    if one.group:
        unstated -= {one.member}
    return min(unstated, default=None)


def _listed_group_without_members(one: NamedMember, table: pa.Table) -> str | None:
    """The group `one`, a member of a listed column, is or covers whose members' rows would stay
    in `table`, None when there is none. No total was settled there, so one with no members
    stated is judged against the parties `one` does not cover. A stored sum was judged when it
    was first computed (`NO_HOLDERS`)."""
    if not one.judged or (one.group and one.refs != {one.member}):
        return None
    if one.group and not one.totals:
        return one.member
    classes = party_classes(table, one.column)
    beside = set(_of_kind(table, one.column, _MEMBER_KIND)) - one.refs
    return min(
        (
            total
            for total in one.totals
            if any(may_hold(classes.get(total), classes.get(party)) for party in beside)
        ),
        default=None,
    )


def _totals_holding(table: pa.Table, column: str, classes: Collection[str | None]) -> set[str]:
    """The party totals of `column` in `table` that may have a party of one of `classes`.

    Raises:
        LeaveOutRuleError: As `_totals_of`.
    """
    totals = _totals_of(table, column)
    of_total = party_classes(table, column) if totals else {}
    return {total for total in totals if any(may_hold(of_total.get(total), one) for one in classes)}


def _totals_of(table: pa.Table, column: str) -> list[str]:
    """The party totals of `column` in `table`.

    Raises:
        LeaveOutRuleError: No kind column tells the totals.
    """
    if kind_column(column) not in table.column_names:
        raise LeaveOutRuleError(
            f"leaving a member out of {column!r} needs the {kind_column(column)!r} "
            "column, which tells a party from the totals whose figures include it"
        )
    return _of_kind(table, column, TOTAL_KIND)


def _whole_totals(rows: pa.Table, column: str) -> tuple[tuple[str, str | None], ...]:
    """The party totals of `column` that every row of `rows` marks whole, each with its class."""
    totals = _of_kind(rows, column, TOTAL_KIND)
    if not totals or whole_column(column) not in rows.column_names:
        return ()
    in_part = rows.filter(
        array_kernel("invert", _is_one_of(rows, whole_column(column), {WHOLE_CELL}))
    )
    classes = party_classes(rows, column)
    return tuple(
        (total, classes.get(total))
        for total in sorted(set(totals).difference(distinct(in_part, column)))
    )


def _added(
    rows: pa.Table, one: NamedMember, *, table: pa.Table, memberships: Memberships | None
) -> tuple[tuple[tuple[str, str | None], ...], pa.Table]:
    """`LeftOutMember.whole` of `one`, whose `rows` of `table` go, and those of the rows that a sum
    across its column would read."""
    if memberships is None:
        whole = _whole_totals(rows, one.column)
        unread = one.totals.difference(dict(whole))
        return whole, rows.filter(array_kernel("invert", _is_one_of(rows, one.column, unread)))
    if not one.totals:
        return (), rows
    if one.listed:
        # No total is settled on a listed column, and a sum over the list settles them.
        left_out = totals_left_out(table, role=one.column, members=memberships.parties)
        read = table.filter(array_kernel("invert", left_out))
        rows = read.filter(_is_one_of(read, one.column, one.refs))
    classes = party_classes(table, one.column)
    added = distinct(rows.filter(_is_one_of(rows, one.column, one.totals)), one.column)
    return tuple((total, classes.get(total)) for total in added), rows


def _whole_with_members(rows: pa.Table, gone: LeftOutMember, column: str) -> str | None:
    """The whole total of `gone` that may include a party `rows` has, None when there is none."""
    classes = party_classes(rows, column) if gone.whole else {}
    parties = set(classes).difference(_of_kind(rows, column, TOTAL_KIND))
    return next(
        (
            total
            for total, of_class in gone.whole
            if any(may_hold(of_class, classes[party]) for party in parties)
        ),
        None,
    )


def _levels(rows: pa.Table, one: NamedMember, went: Collection[str]) -> tuple[str, ...]:
    """`LeftOutMember.levels` of `one`, whose `rows` name the cells `went`."""
    if one.member in went:
        rows = rows.filter(_is_one_of(rows, one.column, {one.member}))
    elif not one.refs.issubset(went):
        return ()
    return _shared_levels(rows, one.column)


def _shared_levels(table: pa.Table, column: str) -> tuple[str, ...]:
    """The levels every place of `column` in `table` sits at, none where no type column tells."""
    types = type_column(column)
    if column not in TYPED_ROLES or types not in table.column_names:
        return ()
    cells = [levels_of(cell) for cell in distinct(table, types)]
    return tuple(sorted(PLACE_LEVELS.intersection(*cells)))


def _regions(table: pa.Table, column: str, *, apart: Collection[str]) -> set[str]:
    """The places of `column` that no row's type calls a country or puts at a level of `apart`,
    every one where `table` has no type column."""
    return _others(table, column, apart=apart, countries_apart=True)


def _others(
    table: pa.Table, column: str, *, apart: Collection[str], countries_apart: bool = False
) -> set[str]:
    """The places of `column` that no row's type puts at a level of `apart`, less the countries
    where `countries_apart`, every one where `table` has no type column."""
    places = set(distinct(table, column))
    types = type_column(column)
    if types not in table.column_names:
        return places
    disjoint = {
        cell
        for cell in distinct(table, types)
        if (countries_apart and names_a_country(cell)) or not levels_of(cell).isdisjoint(apart)
    }
    return places.difference(distinct(table.filter(_is_one_of(table, types, disjoint)), column))


def _parties_overlapping(
    rows: pa.Table,
    gone: LeftOutMember,
    column: str,
    *,
    cell: str,
    held: Covered,
    memberships: Memberships,
) -> tuple[set[str], str | None]:
    """The party totals of `column` in `rows` that may include a party of `held`, what the `cell`
    that `gone` covered has in it, and the total that went with `gone` that may include a party of
    `rows`, `None` when there is none, by the `memberships` of each total.

    Raises:
        LeaveOutRuleError: No kind column tells the totals.
    """
    totals = set(_totals_of(rows, column))
    known = {ref: of_class for ref, of_class in held.classes.items() if of_class is not None}
    classes = {**party_classes(rows, column), **dict(gone.whole), **known}
    stated = held.refs - {cell} if held.group else frozenset[str]()

    def members(ref: str) -> frozenset[str] | None:
        # A group the caller states the members of is judged by those.
        return stated if ref == cell and stated else memberships.parties(ref)

    def cells(refs: Collection[str], *, of_kind: Collection[str]) -> dict[str, PartyCells]:
        return {
            ref: PartyCells(TOTAL_KIND if ref in of_kind else None, classes.get(ref))
            for ref in refs
        }

    over = totals_over(
        cells(totals, of_kind=totals),
        cells(held.refs | {cell}, of_kind=gone.totals),
        members=members,
    )
    went = (held.refs | {cell}).intersection(dict(gone.whole))
    parties = set(distinct(rows, column)) - totals
    under = totals_over(cells(went, of_kind=went), cells(parties, of_kind=()), members=members)
    return over, min(under, default=None)


def _places_over(
    refs: frozenset[str], rows: pa.Table, column: str, *, memberships: Memberships
) -> set[str]:
    """The places of `column` in `rows` that may include, or be inside, a place of `refs`. Two
    countries share nothing, so where every one of `refs` is one, only groups of places are asked
    about."""

    def is_country(ref: str) -> bool:
        return memberships.single(PLACE_ROLE, ref)

    stay = set(distinct(rows, column)) - refs
    if all(is_country(ref) for ref in refs):
        stay = {ref for ref in stay if not is_country(ref)}
    if not stay:
        return set()
    held_by: set[str] = set()
    for overlap in memberships.places(refs | stay):
        sides = (
            (overlap.ones, overlap.others)
            if isinstance(overlap, PlacesNotTold)
            else (frozenset(overlap.places[:1]), frozenset(overlap.places[1:]))
        )
        for ones, others in (sides, sides[::-1]):
            if not refs.isdisjoint(ones):
                held_by |= stay & others
    return held_by


def _is_one_of(table: pa.Table, column: str, refs: Collection[str]) -> pa.Array:
    """Whether each row's `column` cell is one of `refs`, a null cell being none of them."""
    return array_kernel(
        "is_in",
        table.column(column).combine_chunks(),
        value_set=pa.array(sorted(refs), type=pa.string()),
    )


def _of_kind(
    table: pa.Table, column: str, kind: PartyKind, *, among: Collection[str] | None = None
) -> list[str]:
    """The distinct `column` parties, those `among` when given, that a row of `table` gives
    `kind`. None where `column` is no flow party role or has no kind column."""
    kinds = kind_column(column)
    if column not in PARTY_ROLES or kinds not in table.column_names:
        return []
    of_kind = table.filter(_is_one_of(table, kinds, {kind}))
    if among is not None:
        of_kind = of_kind.filter(_is_one_of(of_kind, column, among))
    return distinct(of_kind, column)
