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

The refusals:

- `LeaveOutRuleError`: the column is not one the sum pools by its members, no caller states
  what the names cover, or no row is left to sum.
- `LeftOutGroupWithoutMembersError`: the name is a group, or covers a party total, whose
  members the caller does not state. Their own rows would stay in the sum.
- `LeftOutMemberAbsentError`: nothing the name covers has a row among those the sum reads. A
  total or a residual may have the member's amount, so the sum could still include it.
- `LeftOutMemberHeldError`: a row that stays may include the member's amount.

A group goes by the members the caller states, and its own total is settled like any other.
`without_party_totals` keeps a party total only where no member present may belong to it, and
refuses the others. A party a name covers that has no row is not present for that rule to
read, so `without_members` applies it to that party's class as the caller states it
(`Covered.classes`): a total stays beside it only where its class differs.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import count_distinct, distinct
from dfo_analysis_engine.kernel.common import may_hold, party_classes
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    TOTAL_KIND,
    TYPED_ROLES,
    PartyKind,
    kind_column,
    type_column,
)

if TYPE_CHECKING:
    from dfo_analysis_engine.spec.op_spec import LeaveOut

_RESIDUAL_KIND: PartyKind = "residual"


@dataclass(frozen=True, kw_only=True)
class Covered:
    """What one member's name covers in a column, as the column's cells spell it.

    `refs` are the cells whose rows are the member's: a party's own bodies, a code and the
    codes below it, a label beside its code. The name itself always counts as one. `held_by`
    are the other cells whose own rows may include the member's amounts: a code whose rows
    total its children's, or a total of parties.

    `group` says the name is a group of members. `refs` are then its members, each with what
    it covers, and the group's own cell is a total that may hold them, never one of them.

    `classes` gives the class of each party of `refs` (`place_type.PartyClass`). A party with
    no class there may be inside any total.
    """

    refs: frozenset[str] = frozenset()
    held_by: frozenset[str] = frozenset()
    group: bool = False
    classes: Mapping[str, str | None] = field(default_factory=dict)


type Covers = Callable[[str, str], Covered]
"""What the member named second covers in the column named first. The caller builds it from
its code index, which the engine cannot read."""


def with_coverage(entries: Sequence[Mapping[str, Any]], covers: Covers) -> list[dict[str, Any]]:
    """The `leave_out` `entries` of an op-spec's JSON, each that states no `covered` given what
    `covers` says each of its values covers. An entry that is not of `LeaveOut`'s shape stays as
    it is, for the op-spec to refuse."""

    def coverage(column: str, member: str) -> dict[str, Any]:
        covered = covers(column, member)
        stated: dict[str, Any] = {"refs": sorted(covered.refs - {member})}
        return {**stated, "group": True} if covered.group else stated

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
    whether the name is a group, whose members are those the caller states for every period."""

    column: str
    member: str
    refs: tuple[str, ...]
    row_count: int
    periods: tuple[str, ...]
    group: bool = False


@dataclass(frozen=True, kw_only=True)
class LeavingOut:
    """What `leave_out` did to a sum. A row that two `members` cover is counted under each.

    `periods` are those the whole has a row in, sorted, against which a member's own say
    where it has no figure.
    `residuals_kept` counts, for each party column members left, the unallocated residuals
    the sum still adds, which may include a member's amounts. `groups_left_empty` are the
    keys of the groups whose every row went, which the result has no row for.
    """

    members: tuple[LeftOutMember, ...]
    periods: tuple[str, ...]
    residuals_kept: tuple[tuple[str, int], ...] = ()
    groups_left_empty: tuple[tuple[tuple[str, str], ...], ...] = ()


class LeaveOutRuleError(Exception):
    """A `leave_out` the call cannot take, `detail` naming the rule. Maps to `op_spec_invalid`."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class LeftOutMemberAbsentError(Exception):
    """Nothing `member` covers in `column` has a row among those the sum reads."""

    def __init__(self, *, column: str, member: str) -> None:
        self.column = column
        self.member = member
        super().__init__(f"{member!r} has no row in {column!r}")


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


@dataclass(frozen=True, kw_only=True)
class NamedMember:
    """A member to leave out, with what it covers: its own name is among `refs`, or, for a
    `group`, among `held_by`. `classes` is `Covered.classes`, None where no total is checked for
    holding a party with no row (`NO_HOLDERS`)."""

    column: str
    member: str
    refs: frozenset[str]
    held_by: frozenset[str]
    group: bool
    classes: Mapping[str, str | None] | None


NO_HOLDERS: Literal["no_holders"] = "no_holders"
"""In place of a `Covers`, for a stored op-spec run again over the data it was stored for."""

type Checked = Covers | Literal["no_holders"]
"""What a call checks its left-out members' holders by."""


def named_members(
    frame: Frame,
    leave_out: Sequence[LeaveOut],
    *,
    columns: Collection[str],
    covers: Checked | None,
) -> tuple[NamedMember, ...]:
    """The members `leave_out` names, each with the rows its entry's `covered` gives it and the
    cells `covers` says may hold its amounts, none under `NO_HOLDERS`. `frame` is the call's
    input before its totals are settled, since settling removes a total's row and keeps its
    members'. `columns` are those the call sums across by the members they name.

    Raises:
        LeaveOutRuleError: A column outside `columns`, a place column whose rows no type
            column tells apart from the regions around them, or no `covers` or `covered`.
        LeftOutGroupWithoutMembersError: A name is a group, or covers a party total, whose
            members `covered` does not state.
    """
    named: list[NamedMember] = []
    for entry in leave_out:
        column = entry.column
        if column not in columns:
            raise LeaveOutRuleError(
                f"leave_out names {column!r}, which this sum does not add across; it adds "
                f"across {sorted(columns)}"
            )
        if (
            column in TYPED_ROLES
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
            itself = frozenset({member})
            stated = frozenset(covered.refs)
            refs = stated - itself if covered.group else stated | itself
            held_by = frozenset() if holders is None else holders.held_by
            if not refs:
                raise LeftOutGroupWithoutMembersError(column=column, member=member, group=member)
            if totals := _of_kind(frame.table, column, TOTAL_KIND, among=refs):
                raise LeftOutGroupWithoutMembersError(column=column, member=member, group=totals[0])
            named.append(
                NamedMember(
                    column=column,
                    member=member,
                    refs=refs,
                    held_by=held_by | itself if covered.group else held_by,
                    group=covered.group,
                    classes=None if holders is None else holders.classes,
                )
            )
    return tuple(named)


def without_members(table: pa.Table, named: Sequence[NamedMember]) -> tuple[pa.Table, LeavingOut]:
    """`table`, the rows the sum reads once its totals and unit are settled, less every row
    one of `named` covers, and the record of what went.

    Raises:
        LeftOutMemberAbsentError: A member covers none of the rows.
        LeftOutMemberHeldError: A row that stays may include a member's amount.
        LeaveOutRuleError: No row stays.
    """
    removed = pa.array([False] * table.num_rows, type=pa.bool_())
    members: list[LeftOutMember] = []
    for one in named:
        covered = _is_one_of(table, one.column, one.refs)
        rows = table.filter(covered)
        if not rows.num_rows:
            raise LeftOutMemberAbsentError(column=one.column, member=one.member)
        removed = array_kernel("or", removed, covered)
        members.append(
            LeftOutMember(
                column=one.column,
                member=one.member,
                refs=tuple(distinct(rows, one.column)),
                row_count=rows.num_rows,
                periods=tuple(distinct(rows, TIME_PERIOD_COLUMN)),
                group=one.group,
            )
        )
    kept = table.filter(array_kernel("invert", removed))
    if not kept.num_rows:
        raise LeaveOutRuleError("leave_out names every member this sum adds, so none is left")
    for one, went in zip(named, members, strict=True):
        held_by = one.held_by.intersection(distinct(kept, one.column))
        classes = one.classes
        absent = one.refs.difference(went.refs)
        if classes is not None and absent and (totals := _of_kind(kept, one.column, TOTAL_KIND)):
            total_classes = party_classes(kept, one.column)
            held_by |= {
                total
                for total in totals
                if any(may_hold(total_classes.get(total), classes.get(ref)) for ref in absent)
            }
        if held_by:
            raise LeftOutMemberHeldError(
                column=one.column, member=one.member, held_by=sorted(held_by)
            )
    residuals = (
        (column, len(_of_kind(kept, column, _RESIDUAL_KIND)))
        for column in dict.fromkeys(one.column for one in named)
    )
    return kept, LeavingOut(
        members=tuple(members),
        periods=tuple(distinct(table, TIME_PERIOD_COLUMN)),
        residuals_kept=tuple((column, count) for column, count in residuals if count),
    )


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
