"""Leaving named members out of a sum (`AggregateOpSpec.leave_out`).

The input is settled as for the whole, party totals and units included, and only then are the
members' rows taken out. Removing them first would settle another population.

What a name covers is no fact of the frame, so the caller states it (`Covers`): the cells that are
the member's and those that may include its amounts. A sum that may still include a member is
refused. The exclusion outlives the call, so a later call that drops the column is judged by the
same function (`_judged`).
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
    """What one member's name covers in a column.

    `refs` are the cells whose rows are the member's (for a `group`, its members and what each
    covers), and `held_by` other cells whose rows may include its amounts. `unstated` are cells for
    rows with no stated code. A party with no class in `classes` may be inside any total. `unlisted`
    says the name may be a group, whose members' rows would stay.
    """

    refs: frozenset[str] = frozenset()
    held_by: frozenset[str] = frozenset()
    unstated: frozenset[str] = frozenset()
    group: bool = False
    classes: Mapping[str, str | None] = field(default_factory=dict)
    unlisted: bool = False


type Covers = Callable[[str, str], Covered]
"""The caller builds it from its code index, which the engine cannot read."""


def covered_beside(covered: Covered, member: str, *, listed: bool) -> frozenset[str]:
    """The other cells whose rows go with `member`'s. A listed group with members stated also takes
    its total cell.
    """
    beside = covered.refs - {member}
    if listed and covered.group and beside:
        beside |= covered.held_by - {member}
    return beside


def with_coverage(
    entries: Sequence[Mapping[str, Any]], covers: Covers, *, grouped: Collection[str] = ()
) -> list[dict[str, Any]]:
    """Fill `covered` on each `leave_out` entry that states none. A malformed entry stays for the
    op-spec to refuse.
    """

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
    """One member a sum left out.

    `refs` and `periods` are empty for a member with no row. `at` is the result column that lists
    the members beside this one, empty once a call has pooled it. The record stays, since the
    figures still lack the member.
    """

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
        return bool(self.at)

    @property
    def bodies(self) -> frozenset[str]:
        """The cells it covered, less a group's name and its totals, so that a group and its members
        named one by one compare equal.
        """
        named = {self.member, *self.totals} if self.group else set()
        return frozenset(self.covered) - named


@dataclass(frozen=True, kw_only=True)
class LeavingOut:
    """What `leave_out` did to a sum. `residuals_kept` and `cells_kept` are what the sum still adds,
    which may include a member's amounts.
    """

    members: tuple[LeftOutMember, ...]
    periods: tuple[str, ...]
    residuals_kept: tuple[tuple[str, tuple[str, ...]], ...] = ()
    cells_kept: tuple[tuple[str, tuple[str, ...]], ...] = ()
    groups_left_empty: tuple[tuple[tuple[str, str], ...], ...] = ()


class LeaveOutRuleError(Exception):
    """A `leave_out` the call cannot take. Maps to `op_spec_invalid`."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class NoMemberLeftError(LeaveOutRuleError):
    """The names cover every row the sum would add."""


class LeftOutMemberAbsentError(Exception):
    """No name of the call has a row, so the sum would be the whole under another name."""

    def __init__(self, members: Sequence[tuple[str, str]]) -> None:
        self.members = tuple(members)
        super().__init__(f"no row for any of {self.members!r}")


class LeftOutGroupWithoutMembersError(Exception):
    """`member` is a group, or covers one, with no members stated, so their rows would stay."""

    def __init__(self, *, column: str, member: str, group: str, earlier: bool = False) -> None:
        self.earlier = earlier
        self.column = column
        self.member = member
        self.group = group
        super().__init__(f"{group!r} in {column!r} is a group with no members stated")


class LeftOutMemberHeldError(Exception):
    """Rows of `held_by` may include `member`, which the call or, where `earlier`, an earlier step
    left out.
    """

    def __init__(self, *, column: str, member: str, held_by: Sequence[str], earlier: bool) -> None:
        self.earlier = earlier
        self.column = column
        self.member = member
        self.held_by = tuple(held_by)
        super().__init__(f"{member!r} may be inside {self.held_by!r} in {column!r}")


class MemberCoverage(Protocol):
    @property
    def refs(self) -> Collection[str]: ...
    @property
    def group(self) -> bool: ...
    @property
    def unstated(self) -> Collection[str]: ...


class LeftOutColumn[C: MemberCoverage](Protocol):
    @property
    def column(self) -> str: ...
    @property
    def values(self) -> Sequence[str]: ...
    @property
    def covered(self) -> Mapping[str, C] | None: ...


@dataclass(frozen=True, kw_only=True)
class NamedMember:
    """A member to leave out. `totals` are the party totals among `refs` before totals are settled,
    and `judged` is false under `NO_HOLDERS`.
    """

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
"""For a stored op-spec run again over the data it was stored for, which was checked then."""

type Checked = Covers | Literal["no_holders"]


def named_members(
    frame: Frame,
    leave_out: Sequence[LeftOutColumn[Any]],
    *,
    columns: Collection[str],
    group_by: Collection[str],
    covers: Checked | None,
    memberships: Memberships | None = None,
) -> tuple[NamedMember, ...]:
    """The members `leave_out` names. `frame` is the input before totals are settled, which tells a
    total that settling drops from one with no row.

    Raises:
        LeaveOutRuleError: A column not summed or listed, regions that cannot be told apart,
            or no coverage.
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
    """`table` less every row a named member covers, and the record of what went.

    Raises:
        LeftOutGroupWithoutMembersError, LeftOutMemberAbsentError, LeftOutMemberHeldError,
        NoMemberLeftError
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
    """The cells a sum is checked for where `member` is left out. Only these coverages are read, so
    a caller that caches an answer keys it by them.
    """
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
    """What a call that reads `table` still adds of the members left out of the columns its result
    drops. Its `periods` are points in time, since an interval says no year.

    Raises:
        LeaveOutRuleError, LeftOutMemberHeldError, LeftOutGroupWithoutMembersError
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
    refs = set(one.refs).difference(set(one.totals).difference(dict(one.whole)))
    return replace(one, refs=tuple(sorted(refs)), periods=one.summed_periods)


def _judged(
    parts: Sequence[tuple[pa.Table, Collection[LeftOutMember]]],
    *,
    covers: Checked | None,
    settled: bool,
    memberships: Memberships | None,
) -> LeavingOut:
    """What the rows of each part still have, or may, of the members whose rows are gone.

    `settled` is whether totals were settled with the members' rows beside them. A later call has
    the rows alone, so each covered cell is judged as one with no row is.

    Raises:
        LeaveOutRuleError, LeftOutMemberHeldError, LeftOutGroupWithoutMembersError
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
            # A group's name is not itself a party where its members are known.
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
    """`table` less the rows of listed members, so coverage counts none of their groups."""
    for one in named:
        if one.listed:
            covered = _is_one_of(table, one.column, one.refs)
            table = table.filter(array_kernel("invert", covered))
    return table


def _totals_dropped(settled_out: Exclusions) -> dict[str, frozenset[str]]:
    dropped: dict[str, frozenset[str]] = {}
    for record in settled_out.records:
        for role in record.entities:
            dropped[role] = dropped.get(role, frozenset()).union(record.parties or ())
    return dropped


def _group_without_members(
    one: NamedMember, went: Collection[str], *, dropped: Collection[str]
) -> str | None:
    """The group whose members' rows would stay in the sum, `None` when there is none."""
    others = one.refs - {one.member}
    if one.group and not others:
        return None if went and one.member not in dropped else one.member
    unstated = one.totals.difference(went) | one.totals.intersection(dropped)
    if one.group:
        unstated -= {one.member}
    return min(unstated, default=None)


def _listed_group_without_members(one: NamedMember, table: pa.Table) -> str | None:
    """As `_group_without_members` for a listed column, where no total was settled."""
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
    totals = _totals_of(table, column)
    of_total = party_classes(table, column) if totals else {}
    return {total for total in totals if any(may_hold(of_total.get(total), one) for one in classes)}


def _totals_of(table: pa.Table, column: str) -> list[str]:
    """Raises:
    LeaveOutRuleError: No kind column tells the totals.
    """
    if kind_column(column) not in table.column_names:
        raise LeaveOutRuleError(
            f"leaving a member out of {column!r} needs the {kind_column(column)!r} "
            "column, which tells a party from the totals whose figures include it"
        )
    return _of_kind(table, column, TOTAL_KIND)


def _whole_totals(rows: pa.Table, column: str) -> tuple[tuple[str, str | None], ...]:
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
    if one.member in went:
        rows = rows.filter(_is_one_of(rows, one.column, {one.member}))
    elif not one.refs.issubset(went):
        return ()
    return _shared_levels(rows, one.column)


def _shared_levels(table: pa.Table, column: str) -> tuple[str, ...]:
    types = type_column(column)
    if column not in TYPED_ROLES or types not in table.column_names:
        return ()
    cells = [levels_of(cell) for cell in distinct(table, types)]
    return tuple(sorted(PLACE_LEVELS.intersection(*cells)))


def _regions(table: pa.Table, column: str, *, apart: Collection[str]) -> set[str]:
    return _others(table, column, apart=apart, countries_apart=True)


def _others(
    table: pa.Table, column: str, *, apart: Collection[str], countries_apart: bool = False
) -> set[str]:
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
    """The party totals in `rows` that may include a party of `held`, and the total gone with `gone`
    that may include a party of `rows`.
    """
    totals = set(_totals_of(rows, column))
    known = {ref: of_class for ref, of_class in held.classes.items() if of_class is not None}
    classes = {**party_classes(rows, column), **dict(gone.whole), **known}
    stated = held.refs - {cell} if held.group else frozenset[str]()

    def members(ref: str) -> frozenset[str] | None:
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
    """Two countries share nothing, so where every ref is one, only groups of places are asked
    about.
    """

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
    return array_kernel(
        "is_in",
        table.column(column).combine_chunks(),
        value_set=pa.array(sorted(refs), type=pa.string()),
    )


def _of_kind(
    table: pa.Table, column: str, kind: PartyKind, *, among: Collection[str] | None = None
) -> list[str]:
    kinds = kind_column(column)
    if column not in PARTY_ROLES or kinds not in table.column_names:
        return []
    of_kind = table.filter(_is_one_of(table, kinds, {kind}))
    if among is not None:
        of_kind = of_kind.filter(_is_one_of(of_kind, column, among))
    return distinct(of_kind, column)
