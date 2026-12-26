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
so a total stays in a year that lists none of its members, and beside members that do not add up
to it. Every total that stays in any cell is then judged against all that the name covers, by the
members of each, and so is every group of places.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import count_distinct, distinct
from dfo_analysis_engine.kernel.common import Exclusions, may_hold, party_classes
from dfo_analysis_engine.kernel.memberships import Memberships, PlacesNotTold
from dfo_analysis_engine.kernel.party_totals import PartyCells, totals_over
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    TOTAL_KIND,
    TYPED_ROLES,
    PartyKind,
    kind_column,
    names_a_country,
    type_column,
)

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
    """One member a sum left out: the `member` named in `column`, every cell `refs` whose rows
    went with it, how many rows, and the `periods` in which it had one, each sorted. `group` is
    whether members of a group went, which are those the caller states for every period. A
    member with no row in the sum has no `refs` and no `periods`. `listed` is whether the sum
    groups by `column`."""

    column: str
    member: str
    refs: tuple[str, ...]
    row_count: int
    periods: tuple[str, ...]
    group: bool = False
    listed: bool = False


@dataclass(frozen=True, kw_only=True)
class LeavingOut:
    """What `leave_out` did to a sum. A row that two `members` cover is counted under each.

    `periods` are those the whole has a row in, sorted, against which a member's own say
    where it has no figure.
    `residuals_kept` counts, for each column members left, the unallocated residuals and
    the cells for no stated code (`Covered.unstated`) the sum still adds, which may include a
    member's amounts. `cells_kept` gives, for each party role members left, the sorted cells
    the sum still adds. Neither has a column the sum lists. `groups_left_empty` are the
    keys of the groups whose every row went, which the result has no row for, less those of a
    member the sum lists, whose absence is what was asked.
    """

    members: tuple[LeftOutMember, ...]
    periods: tuple[str, ...]
    residuals_kept: tuple[tuple[str, int], ...] = ()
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
    group's cell."""

    def __init__(self, *, column: str, member: str, group: str) -> None:
        self.column = column
        self.member = member
        self.group = group
        super().__init__(f"{group!r} in {column!r} is a group with no members stated")


class LeftOutMemberHeldError(Exception):
    """The rows of `held_by`, cells of `column` that stay in the sum, may include `member`."""

    def __init__(self, *, column: str, member: str, held_by: Sequence[str]) -> None:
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
    frame before its totals are settled. `classes` is `Covered.classes`, None where no total
    is checked for holding a party (`NO_HOLDERS`). `unlisted` is `Covered.unlisted`, and
    `listed` is `LeftOutMember.listed`."""

    column: str
    member: str
    refs: frozenset[str]
    totals: frozenset[str]
    held_by: frozenset[str]
    unstated: frozenset[str]
    group: bool
    classes: Mapping[str, str | None] | None
    unlisted: bool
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
    """The members `leave_out` names, each with the rows its entry's `covered` gives it and the
    cells `covers` says may hold its amounts, none under `NO_HOLDERS`. `frame` is the call's
    input before its totals are settled, which tells a total settling drops from one with no
    row. `columns` are those the call sums across or, those in `group_by`, lists by the members
    they name. `memberships` tell a place from the regions around it without a type column.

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
            holders = None if covers == NO_HOLDERS else covers(column, member)
            refs = frozenset({member, *covered.refs})
            named.append(
                NamedMember(
                    column=column,
                    member=member,
                    refs=refs,
                    totals=frozenset(_of_kind(frame.table, column, TOTAL_KIND, among=refs)),
                    held_by=frozenset() if holders is None else holders.held_by - refs,
                    unstated=frozenset(covered.unstated),
                    group=covered.group,
                    classes=None if holders is None else holders.classes,
                    unlisted=holders is not None and holders.unlisted,
                    listed=listed,
                )
            )
    return tuple(named)


def without_members(
    table: pa.Table,
    named: Sequence[NamedMember],
    *,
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
    removed = pa.array([False] * table.num_rows, type=pa.bool_())
    members: list[LeftOutMember] = []
    dropped = _totals_dropped(settled_out)
    for one in named:
        covered = _is_one_of(table, one.column, one.refs)
        rows = table.filter(covered)
        went = distinct(rows, one.column)
        group = (
            _listed_group_without_members(one, table)
            if one.listed
            else _group_without_members(one, went, dropped=dropped.get(one.column, frozenset()))
        )
        if group is not None:
            raise LeftOutGroupWithoutMembersError(column=one.column, member=one.member, group=group)
        removed = array_kernel("or", removed, covered)
        members.append(
            LeftOutMember(
                column=one.column,
                member=one.member,
                refs=tuple(went),
                row_count=rows.num_rows,
                periods=tuple(distinct(rows, TIME_PERIOD_COLUMN)),
                group=one.group and bool(went) and went != [one.member],
                listed=one.listed,
            )
        )
    if named and not any(gone.refs for gone in members):
        raise LeftOutMemberAbsentError([(one.column, one.member) for one in named])
    for one, gone in zip(named, members, strict=True):
        if one.unlisted and not gone.refs:
            raise LeftOutGroupWithoutMembersError(
                column=one.column, member=one.member, group=one.member
            )
    kept = table.filter(array_kernel("invert", removed))
    if not kept.num_rows:
        raise NoMemberLeftError("leave_out names every member this sum adds, so none is left")
    for one, gone in zip(named, members, strict=True):
        if one.listed:
            continue
        if held_by := _holders_kept(
            one, gone.refs, whole=table, kept=kept, memberships=memberships
        ):
            raise LeftOutMemberHeldError(
                column=one.column, member=one.member, held_by=sorted(held_by)
            )
    pooled = [one for one in named if not one.listed]
    return kept, LeavingOut(
        members=tuple(members),
        periods=tuple(distinct(without_listed(table, named), TIME_PERIOD_COLUMN)),
        residuals_kept=_residuals_kept(kept, pooled),
        cells_kept=tuple(
            (column, tuple(sorted(distinct(kept, column))))
            for column in dict.fromkeys(one.column for one in pooled)
            if column in PARTY_ROLES
        ),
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
    if one.classes is None or (one.group and one.refs != {one.member}):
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


def _holders_kept(
    one: NamedMember,
    went: Collection[str],
    *,
    whole: pa.Table,
    kept: pa.Table,
    memberships: Memberships | None,
) -> set[str]:
    """The cells of `kept` whose rows may include amounts of `one`, whose rows `went` left
    `whole`. Without `memberships`, settling judged each total against every member with a row,
    so a total that stays is judged here against the parties with no row and the totals that
    went. With them, settling judged a total against its own cell alone, so one that stays in any
    cell is judged against all that `one` covers. A name with no row at all was judged against
    nothing, so its own class counts too, and a place that is no country may include it."""
    held_by = set(one.held_by.intersection(distinct(kept, one.column)))
    if one.classes is None:
        return held_by
    if memberships is not None and one.column == PLACE_ROLE:
        return held_by | _places_over(one, kept, memberships=memberships)
    if not went and one.column == PLACE_ROLE:
        return held_by | _regions(kept, one.column)
    if not (totals := _of_kind(kept, one.column, TOTAL_KIND)):
        return held_by
    classes = party_classes(whole, one.column)
    if memberships is not None:
        return held_by | totals_over(
            {ref: PartyCells(TOTAL_KIND, classes.get(ref)) for ref in totals},
            {
                ref: PartyCells(
                    TOTAL_KIND if ref in one.totals else None,
                    one.classes.get(ref) or classes.get(ref),
                )
                for ref in one.refs
            },
            # A group the caller states the members of is judged by those.
            members=lambda ref: (
                one.refs - {ref} if one.group and ref == one.member else memberships.parties(ref)
            ),
        )
    settled = {one.member} if went or one.group else set()
    judged = [one.classes.get(ref) for ref in one.refs.difference(went, settled)]
    judged += [classes.get(total) for total in one.totals.intersection(went)]
    return held_by | {
        total
        for total in totals
        if any(may_hold(classes.get(total), party_class) for party_class in judged)
    }


def _regions(table: pa.Table, column: str) -> set[str]:
    """The places of `column` that no row's type calls a country, every one where `table` has no
    type column."""
    places = set(distinct(table, column))
    types = type_column(column)
    if types not in table.column_names:
        return places
    countries = {cell for cell in distinct(table, types) if names_a_country(cell)}
    return places.difference(distinct(table.filter(_is_one_of(table, types, countries)), column))


def _places_over(one: NamedMember, kept: pa.Table, *, memberships: Memberships) -> set[str]:
    """The places of `kept` that may include, or be inside, a place `one` covers. Two countries
    share nothing, so where every place it covers is one, only groups of places are asked about."""

    def is_country(ref: str) -> bool:
        return memberships.single(one.column, ref)

    stay = set(distinct(kept, one.column))
    if all(is_country(ref) for ref in one.refs):
        stay = {ref for ref in stay if not is_country(ref)}
    if not stay:
        return set()
    held_by: set[str] = set()
    for overlap in memberships.places(one.refs | stay):
        sides = (
            (overlap.ones, overlap.others)
            if isinstance(overlap, PlacesNotTold)
            else (frozenset(overlap.places[:1]), frozenset(overlap.places[1:]))
        )
        for ones, others in (sides, sides[::-1]):
            if not one.refs.isdisjoint(ones):
                held_by |= stay & others
    return held_by


def _residuals_kept(kept: pa.Table, named: Sequence[NamedMember]) -> tuple[tuple[str, int], ...]:
    """`LeavingOut.residuals_kept` for the rows `kept`."""
    unstated: dict[str, set[str]] = {}
    for one in named:
        unstated.setdefault(one.column, set()).update(one.unstated)
    counts = (
        (
            column,
            len(
                {
                    *_of_kind(kept, column, _RESIDUAL_KIND),
                    *cells.intersection(distinct(kept, column)),
                }
            ),
        )
        for column, cells in unstated.items()
    )
    return tuple((column, count) for column, count in counts if count)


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
