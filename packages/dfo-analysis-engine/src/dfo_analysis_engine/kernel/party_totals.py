"""Which group totals a sum over flow parties leaves out, given the members of each total.

A flow frame can list a total beside the parties inside it, such as DAC countries, total beside
France. One rule decides what a sum over the role adds. It reads one cell at a time: the rows
that share every column but the role, so one other party, one period, one variable and one unit.

- A total is left out only when parties of its cell stand for it: those inside it add up to it.
- A total that no other party of its cell can overlap is kept, so a cell whose only record is a
  total keeps it.
- Any other total is refused (`PartyTotalsUnsettledError`). Its cell has some of its members
  and they do not add up to it, or its members are not known.

Parties that add up to a whole total are that total's whole population. They stand for every
total inside it, whether or not the members of those are known.

Two parties can overlap unless something says otherwise (`_Party.can_overlap`): neither is a
total, their classes differ, the one is not a declared member of the other, or the declared
members of two totals differ throughout.

A role a verb keys by adds nothing across its parties. It leaves out the totals a sum would
leave out or refuse, so each member keeps its row. The verb still adds a total's own rows, such as
DAC countries to Nigeria and to Kenya, so a total stays on all the rows added into one figure or
on none: it stays where a sum would keep it on any of them.

A mean, a maximum and a minimum count each party once, so a total beside any other party would
count as one of them. `refuse_totals_counted_as_parties` refuses it after the rule above, which
leaves such a verb's unsettled totals in place for it.

A sum over several party roles at once can also add a total on one to a total on another: all
donors to Kenya, and Germany to Africa. `refuse_crossed_totals` refuses two such rows.

A row with no measurement method or source is read beside those that state the frame's one
method or source (`_cells_with_totals`), as `kernel.common.resolve_facets` adds them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from math import fsum
from typing import Literal, cast, get_args

import pyarrow as pa
from dfo_frame_grammar import array_kernel
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)

from dfo_analysis_engine.kernel.columnar import Groups, count_distinct, group_rows
from dfo_analysis_engine.vocabulary.place_type import (
    TOTAL_KIND,
    WHOLE_CELL,
    PartyClass,
    class_column,
    enrichment_columns,
    kind_column,
    whole_column,
)

type PartyMembers = Callable[[str], frozenset[str] | None]
"""The parties and unallocated residuals inside the total named, as role cells name them, or
`None` where none are declared."""


@dataclass(frozen=True, slots=True)
class PartyCells:
    """What the party columns say of one party: its `kind` and `party_class`, `None` for each that
    is not known."""

    kind: str | None = None
    party_class: str | None = None


type Unsettled = Literal["refuse", "leave_out", "keep"]
"""What becomes of a total that parties of its cell may lie inside and do not add up to."""

# How far the parties of a cell may be from a total they stand for, relative to the larger of
# the total and the sum of their sizes. Published totals equal the sum of their published
# members or miss it by a member: over DAC1 and DAC2A net ODA, 2020 to 2023, the gaps are zero
# or above 2e-5.
_SAME_TOTAL = 1e-6

_CLASSES: frozenset[str | None] = frozenset(get_args(PartyClass))

_NOT_IN_CELL = frozenset({VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN})


class PartyTotalsUnsettledError(Exception):
    """A sum would add a group total to parties that may lie inside it, and those parties do
    not add up to it. `role` is the role summed, `total` the total and `total_value` its value
    in the cell `period` names. `overlapping` are the parties it may overlap there and
    `parties_value` their sum, `None` for a total on one role beside a total on another.
    `members_known` says whether those parties are known to lie inside the total. Maps to the
    `place_levels_mixed` refusal."""

    def __init__(
        self,
        *,
        role: str,
        total: str,
        total_value: float,
        period: str,
        overlapping: Sequence[str],
        parties_value: float | None,
        members_known: bool,
    ) -> None:
        self.role = role
        self.total = total
        self.total_value = total_value
        self.period = period
        self.overlapping = tuple(overlapping)
        self.parties_value = parties_value
        self.members_known = members_known
        super().__init__(
            f"the total {total!r} of {role!r} is summed beside {self.overlapping[:3]!r} in "
            f"{period}, which may lie inside it"
        )


class TotalCountedAsPartyError(Exception):
    """A mean, maximum or minimum over `role` would count the group total `total` as one party
    beside `other`. Maps to the `place_levels_mixed` refusal."""

    def __init__(self, *, role: str, total: str, other: str) -> None:
        self.role = role
        self.total = total
        self.other = other
        super().__init__(
            f"the total {total!r} of {role!r} would count as one party beside {other!r}"
        )


@dataclass(frozen=True, slots=True)
class _Party:
    """One party of a cell. `classes` is empty when its class is not known, and `members`
    `None` for a party that is no total or whose members are not declared."""

    ref: str
    value: float
    is_total: bool
    is_whole: bool
    classes: frozenset[str | None]
    members: frozenset[str] | None

    def can_overlap(self, other: _Party) -> bool:
        """Whether the two may include the same amounts."""
        if self.ref == other.ref:
            return True
        if not (self.is_total or other.is_total) or self.apart_by_class(other):
            return False
        if self.is_total and other.is_total:
            return (
                self.members is None
                or other.members is None
                or not self.members.isdisjoint(other.members)
            )
        total, party = (self, other) if self.is_total else (other, self)
        return total.members is None or party.ref in total.members

    def apart_by_class(self, other: _Party) -> bool:
        return bool(self.classes and other.classes) and self.classes.isdisjoint(other.classes)

    def shared_with(self, other: _Party) -> str | None:
        """A party known to be inside both this total and `other`."""
        inside = {other.ref} if not other.is_total else other.members or frozenset()
        return min(inside & (self.members or frozenset()), default=None)

    def surely_holds(self, other: _Party) -> bool:
        """Whether `other` is known to lie inside this total."""
        if self.members is None:
            return False
        if other.is_total:
            return other.members is not None and other.members <= self.members
        return other.ref in self.members


def party_overlaps(
    parties: Mapping[str, PartyCells], *, members: PartyMembers
) -> Iterator[tuple[str, str, str | None]]:
    """Every two of `parties` that may include the same amounts, by the rule a sum over their
    role follows (`_Party.can_overlap`), and a party inside both, `None` where none is known. A
    party of no known kind may overlap any other."""
    held = [
        _Party(
            ref=ref,
            value=0.0,
            is_total=cells.kind == TOTAL_KIND,
            is_whole=False,
            classes=_CLASSES & {cells.party_class},
            members=members(ref) if cells.kind == TOTAL_KIND else None,
        )
        for ref, cells in sorted(parties.items())
    ]
    # Two parties that are no totals share nothing, so each pair has one of these.
    groups = [one for one in held if one.is_total or parties[one.ref].kind is None]
    met: set[str] = set()
    for one in groups:
        met.add(one.ref)
        for other in held:
            if other.ref in met:
                continue
            if parties[one.ref].kind is None or parties[other.ref].kind is None:
                yield one.ref, other.ref, None
            elif one.can_overlap(other):
                yield one.ref, other.ref, one.shared_with(other)


def _adds_up(parties: Iterable[_Party], total: _Party) -> bool:
    values = [party.value for party in parties]
    size = max(fsum(abs(value) for value in values), abs(total.value))
    return bool(values) and abs(fsum(values) - total.value) <= _SAME_TOTAL * size


def _left_out_of(
    cell: Sequence[_Party], *, role: str, period: str, unsettled: Unsettled
) -> set[str]:
    """The totals of `cell` a sum leaves out, as the module docstring describes, with `unsettled`
    for a total it would refuse."""
    kept = [party for party in cell if not party.is_total]
    totals = [party for party in cell if party.is_total]
    left_out: set[str] = set()
    for whole in totals:
        inside = [party for party in kept if not whole.apart_by_class(party)]
        if whole.is_whole and _adds_up(inside, whole):
            left_out.update(
                total.ref
                for total in totals
                if not whole.classes
                or total.classes == whole.classes
                # A group with no class of its own lies inside the whole total when no party of
                # another class is beside it.
                or not (total.classes or total.is_whole or len(inside) < len(kept))
            )
    # Smaller totals first, so a total is read beside the totals nested in it that stay.
    for total in sorted(
        (total for total in totals if total.ref not in left_out),
        key=lambda total: (total.members is None, len(total.members or ()), total.ref),
    ):
        overlapping = [party for party in kept if total.can_overlap(party)]
        if not overlapping:
            kept.append(total)
            continue
        held = all(total.surely_holds(party) for party in overlapping)
        if unsettled == "leave_out" or (held and _adds_up(overlapping, total)):
            left_out.add(total.ref)
            continue
        if unsettled == "keep":
            kept.append(total)
            continue
        raise PartyTotalsUnsettledError(
            role=role,
            total=total.ref,
            total_value=total.value,
            period=period,
            overlapping=sorted(party.ref for party in overlapping),
            parties_value=fsum(party.value for party in overlapping),
            members_known=held or total.is_whole,
        )
    return left_out


def totals_left_out(
    table: pa.Table,
    *,
    role: str,
    members: PartyMembers,
    unsettled: Unsettled = "refuse",
    keyed_by: Sequence[str] | None = None,
) -> pa.Array:
    """Which rows of `table` are totals of `role` that a verb over it leaves out: a sum, or with
    `keyed_by` a verb that groups its rows by those columns, `role` among them, and leaves out
    the totals a sum would refuse. `table` has `role`'s kind column.

    Raises:
        PartyTotalsUnsettledError: The parties of a cell do not settle one of its totals.
    """
    members = cache(members)
    if keyed_by is not None:
        unsettled = "leave_out"
    dropped = [False] * table.num_rows
    for rows in _cells_with_totals(table, (role,)):
        frame = table.take(rows)
        cell = _parties(frame, role, members)
        # A party on several rows of a cell is one party with their sum.
        merged: dict[str, list[_Party]] = {}
        for party in cell:
            merged.setdefault(party.ref, []).append(party)
        if len(merged) < 2:
            continue
        left_out = _left_out_of(
            [_together(same) for same in merged.values()],
            role=role,
            period=_period(frame),
            unsettled=unsettled,
        )
        for position, party in zip(rows.to_pylist(), cell, strict=True):
            dropped[cast("int", position)] = party.ref in left_out
    if keyed_by is not None and any(dropped):
        for rows in _figures(table, (role, *keyed_by)):
            whole = all(dropped[row] for row in rows)
            for row in rows:
                dropped[row] = whole
    return pa.array(dropped, type=pa.bool_())


def _figures(table: pa.Table, by: Sequence[str]) -> Iterable[list[int]]:
    """The row positions of each figure a verb grouping by `by` reduces: the rows sharing those
    columns, a variable and a unit."""
    columns = dict.fromkeys((*by, STAT_VAR_COLUMN, UNIT_COLUMN))
    groups = group_rows(table, [column for column in columns if column in table.column_names])
    indices = cast("list[int]", groups.indices.to_pylist())
    for start, end in pairwise(groups.offsets):
        yield indices[start:end]


def refuse_totals_counted_as_parties(
    table: pa.Table, roles: Sequence[str], *, by: Sequence[str]
) -> None:
    """Refuse a total on one of `roles` that a mean, a maximum or a minimum of `table` by `by`
    would count as one party beside another.

    Raises:
        TotalCountedAsPartyError: Naming the total and the first other party beside it.
    """
    for role in roles:
        if count_distinct(table, role) < 2:
            continue
        refs = cast("list[str]", table.column(role).to_pylist())
        kinds = table.column(kind_column(role)).to_pylist()
        if TOTAL_KIND not in kinds:
            continue
        for rows in _figures(table, by):
            parties = sorted({refs[row] for row in rows})
            totals = sorted({refs[row] for row in rows if kinds[row] == TOTAL_KIND})
            if totals and len(parties) > 1:
                # Beside a party that is no total where there is one.
                total = totals[0]
                other = next((party for party in parties if party not in totals), totals[-1])
                raise TotalCountedAsPartyError(role=role, total=total, other=other)


def refuse_crossed_totals(table: pa.Table, roles: Sequence[str], *, members: PartyMembers) -> None:
    """Refuse two rows of `table` that a sum over all of `roles` would add, whose parties differ
    on two of them or more and can overlap on each where they differ.

    Raises:
        PartyTotalsUnsettledError: Naming a total of one of the two rows.
    """
    roles = [role for role in roles if count_distinct(table, role) > 1]
    if len(roles) < 2:
        return
    members = cache(members)
    for rows in _cells_with_totals(table, roles):
        cell = table.take(rows)
        parties = [_parties(cell, role, members) for role in roles]
        crossed = _crossed(_nested(parties), _nested(parties), [_near(held) for held in parties])
        if crossed is None:
            continue
        at = next(at for at, (one, other) in enumerate(crossed) if one != other)
        one, other = crossed[at]
        held = {party.ref: party for party in parties[at]}
        total, inside = (one, other) if held[one].is_total else (other, one)
        raise PartyTotalsUnsettledError(
            role=roles[at],
            total=total,
            total_value=held[total].value,
            period=_period(cell),
            overlapping=(inside,),
            parties_value=None,
            members_known=False,
        )


type _Nested = dict[str, _Nested]
"""The rows of a cell as their parties: those of the first role, and under each the parties of
the next role beside it."""


def _nested(parties: Sequence[Sequence[_Party]]) -> _Nested:
    first: _Nested = {}
    for row in zip(*parties, strict=True):
        under = first
        for party in row:
            under = under.setdefault(party.ref, {})
    return first


def _near(parties: Iterable[_Party]) -> dict[str, set[str]]:
    """The other parties each of `parties` can overlap."""
    distinct = {party.ref: party for party in parties}
    near: dict[str, set[str]] = {ref: set() for ref in distinct}
    for total in distinct.values():
        if not total.is_total:
            continue
        for party in distinct.values():
            if party.ref != total.ref and total.can_overlap(party):
                near[total.ref].add(party.ref)
                near[party.ref].add(total.ref)
    return near


def _crossed(
    one: _Nested, other: _Nested, near: Sequence[Mapping[str, set[str]]], *, differing: int = 0
) -> tuple[tuple[str, str], ...] | None:
    """The parties of a row of `one` and a row of `other`, role by role, for the first two rows
    that differ on two roles or more, counting the `differing` before these, and can overlap on
    each. `near` has the parties each party can overlap, for each role."""
    if differing + len(near) < 2:
        return None
    if not near:
        return ()
    for ref, under in one.items():
        for match in (*sorted(near[0][ref] & other.keys()), *({ref} & other.keys())):
            rest = _crossed(under, other[match], near[1:], differing=differing + (match != ref))
            if rest is not None:
                return ((ref, match), *rest)
    return None


def _cells_with_totals(table: pa.Table, roles: Sequence[str]) -> Iterable[pa.Array]:
    """The row positions of each cell of `table` that has two rows or more and a total on one
    of `roles`: the rows sharing every column but `roles`, what describes them, and the value. A
    method or source is one of the columns only where `table` states two of them, since a row
    that states none counts beside those that state the one."""
    one_stated = {
        column
        for column in FACET_IDENTITY_COLUMNS
        if column in table.column_names
        and len(array_kernel("drop_null", table.column(column).unique())) < 2
    }
    left = _NOT_IN_CELL.union(roles, one_stated, *(enrichment_columns(role) for role in roles))
    groups: Groups = group_rows(
        table, [column for column in table.column_names if column not in left]
    )
    is_total = pa.array([False] * table.num_rows)
    for role in roles:
        kinds = table.column(kind_column(role)).combine_chunks()
        is_total = array_kernel(
            "or", is_total, array_kernel("equal", kinds, pa.scalar(TOTAL_KIND, pa.string()))
        )
    in_order = cast("list[bool]", is_total.take(groups.indices).to_pylist())
    for start, end in pairwise(groups.offsets):
        if end - start > 1 and any(in_order[start:end]):
            yield groups.indices.slice(start, end - start)


def _parties(cell: pa.Table, role: str, members: PartyMembers) -> list[_Party]:
    """The party of each row of `cell`."""

    def column(name: str) -> list[str | None]:
        if name not in cell.column_names:
            return [None] * cell.num_rows
        return cell.column(name).to_pylist()

    return [
        _Party(
            ref=ref,
            value=value,
            is_total=kind == TOTAL_KIND,
            is_whole=whole == WHOLE_CELL,
            classes=_CLASSES & {classes},
            members=members(ref) if kind == TOTAL_KIND else None,
        )
        for ref, value, kind, whole, classes in zip(
            cast("list[str]", cell.column(role).to_pylist()),
            cast("list[float]", cell.column(VALUE_COLUMN).to_pylist()),
            column(kind_column(role)),
            column(whole_column(role)),
            column(class_column(role)),
            strict=True,
        )
    ]


def _period(cell: pa.Table) -> str:
    return cast("list[str]", cell.column(TIME_PERIOD_COLUMN).slice(0, 1).to_pylist())[0]


def _together(rows: Sequence[_Party]) -> _Party:
    first = rows[0]
    if len(rows) == 1:
        return first
    return _Party(
        ref=first.ref,
        value=fsum(row.value for row in rows),
        is_total=any(row.is_total for row in rows),
        is_whole=all(row.is_whole for row in rows),
        classes=first.classes,
        members=first.members,
    )


__all__ = [
    "PartyCells",
    "PartyMembers",
    "PartyTotalsUnsettledError",
    "TotalCountedAsPartyError",
    "party_overlaps",
    "refuse_crossed_totals",
    "refuse_totals_counted_as_parties",
    "totals_left_out",
]
