"""Which group totals a verb over flow parties leaves out, given the members of each total.

A flow frame can list a total beside the parties inside it, such as DAC countries, total beside
France. One rule decides what counts, whether a verb sums the role, keys by it or groups by its
class. It reads one cell at a time: the rows that share every column but the role, so one other
party, one period, one variable and one unit.

- A party that is no total counts.
- A total is left out where a party of its cell may be inside it (`_Party.can_overlap`), however
  near the two amounts are. `TotalGap` states what a sum then lacks.
- The other totals are read widest first: whole totals, then those with the most declared members,
  then those with none declared, the larger amount first. Each counts unless it may overlap one
  that counts already, so a cell of totals alone counts its widest.

Parties that add up to a whole total are that total's whole population. They stand for every
total inside it, whether or not the members of those are known.

Two parties can overlap unless something says otherwise (`_Party.can_overlap`): neither is a
total, their classes differ, the one is not a declared member of the other, or the declared
members of two totals differ throughout.

A line that a verb keys by a total adds that total's own rows, such as DAC countries to Nigeria and
to Kenya, so it keeps all of them where the rule keeps any.

A row with no measurement method or source is read beside those that state the frame's one
method or source (`_cells_with_totals`), as `kernel.common.resolve_facets` adds them.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from math import fsum
from typing import Any, cast, get_args

import pyarrow as pa
from dfo_frame_grammar import array_kernel, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import Groups, group_rows
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    TOTAL_KIND,
    WHOLE_CELL,
    PartyClass,
    attribute_columns,
    class_column,
    enrichment_columns,
    kind_column,
    whole_column,
)

type PartyMembers = Callable[[str], frozenset[str] | None]
"""The parties and unallocated residuals inside the total named, as role cells name them, or
`None` where none are declared."""

type PartOf = Callable[[str], Collection[str]]
"""The parties that the party named is a part of, at any depth, such as the ministry above an agency
and its country. Empty for one that is a part of none, and for one of which that is not known."""


@dataclass(frozen=True, slots=True)
class PartyCells:
    """What is known of one party: its `kind` and `party_class`, `None` for each that
    is not known."""

    kind: str | None = None
    party_class: str | None = None


# How far the parties of a cell may be from a total they stand for, relative to the larger of
# the total and the sum of their sizes. Published totals equal the sum of their published
# members or miss it by a member: over DAC1 and DAC2A net ODA, 2020 to 2023, the gaps are zero
# or above 2e-5.
_SAME_TOTAL = 1e-6

_CLASSES: frozenset[str | None] = frozenset(get_args(PartyClass))

_NOT_IN_CELL = frozenset({VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN})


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


@dataclass(frozen=True, slots=True, kw_only=True)
class TotalGap:
    """The cell where a sum falls furthest short of a total it leaves out: the `value` of `total`,
    what the parties `counted` in its place add up to, and the `unit`, variable (`series`) and
    `period` of the cell, with what its other parties and codes are (`beside`)."""

    total: str
    value: float
    counted: float
    unit: UnitCell | None
    series: str
    period: str
    beside: tuple[str, ...]

    @property
    def short(self) -> float:
        return self.value - self.counted


def party_overlaps(
    parties: Mapping[str, PartyCells],
    *,
    members: PartyMembers,
    part_of: PartOf = lambda party: (),
) -> Iterator[tuple[str, str, str | None]]:
    """Every two of `parties` that may include the same amounts, by the rule a sum over their
    role follows (`_Party.can_overlap`), and a party inside both, `None` where none is known. A
    party of no known kind may overlap any other. A total may also include the amounts of a party
    that is `part_of` it or of one of its members."""
    held = [_described(ref, cells, members) for ref, cells in sorted(parties.items())]
    # Two parties that are no totals share nothing, so each pair has one of these.
    groups = [one for one in held if one.is_total or parties[one.ref].kind is None]
    met: set[str] = set()
    for one in groups:
        met.add(one.ref)
        holders = {one.ref, *(one.members or ())}
        for other in held:
            if other.ref in met:
                continue
            if parties[one.ref].kind is None or parties[other.ref].kind is None:
                yield one.ref, other.ref, None
            elif one.can_overlap(other):
                yield one.ref, other.ref, one.shared_with(other)
            elif not (
                other.is_total
                or one.apart_by_class(other)
                or holders.isdisjoint(part_of(other.ref))
            ):
                yield one.ref, other.ref, None


def totals_over(
    totals: Mapping[str, PartyCells], parties: Mapping[str, PartyCells], *, members: PartyMembers
) -> set[str]:
    """Those of `totals` that may include amounts of any of `parties` (`_Party.can_overlap`)."""
    under = [_described(ref, cells, members) for ref, cells in parties.items()]
    return {
        ref
        for ref, cells in totals.items()
        if any(_described(ref, cells, members).can_overlap(party) for party in under)
    }


def _described(ref: str, cells: PartyCells, members: PartyMembers) -> _Party:
    """The party `ref` with what `cells` says of it, and no value."""
    is_total = cells.kind == TOTAL_KIND
    return _Party(
        ref=ref,
        value=0.0,
        is_total=is_total,
        is_whole=False,
        classes=_CLASSES & {cells.party_class},
        members=members(ref) if is_total else None,
    )


def _adds_up(parties: Iterable[_Party], total: _Party) -> bool:
    values = [party.value for party in parties]
    size = max(fsum(abs(value) for value in values), abs(total.value))
    return bool(values) and abs(fsum(values) - total.value) <= _SAME_TOTAL * size


def _left_out_of(cell: Sequence[_Party]) -> tuple[set[str], tuple[_Party, float] | None]:
    """The totals of `cell` left out, as the module docstring describes, and the one that exceeds
    the parties counted in its place by the most, with what those add up to."""
    counted = [party for party in cell if not party.is_total]
    totals = [party for party in cell if party.is_total]
    stood_for: set[str] = set()
    for whole in totals:
        inside = [party for party in counted if not whole.apart_by_class(party)]
        if whole.is_whole and _adds_up(inside, whole):
            stood_for.update(
                total.ref
                for total in totals
                if not whole.classes
                or total.classes == whole.classes
                # A group with no class of its own lies inside the whole total when no party of
                # another class is beside it.
                or not (total.classes or total.is_whole or len(inside) < len(counted))
            )
    left_out: list[_Party] = []
    for total in sorted(
        (total for total in totals if total.ref not in stood_for),
        key=lambda total: (
            not total.is_whole,
            -len(total.members or ()),
            -abs(total.value),
            total.ref,
        ),
    ):
        overlaps = any(total.can_overlap(party) for party in counted)
        (left_out if overlaps else counted).append(total)
    short = []
    for total in left_out:
        inside = [party for party in counted if total.can_overlap(party)]
        if not _adds_up(inside, total):
            short.append((total, fsum(party.value for party in inside)))
    most = max(short, key=lambda each: each[0].value - each[1], default=None)
    return stood_for.union(total.ref for total in left_out), most


def totals_left_out(
    table: pa.Table,
    *,
    role: str,
    members: PartyMembers,
    keyed_by: Sequence[str] | None = None,
) -> tuple[pa.Array, TotalGap | None]:
    """Which rows of `table` are totals of `role` that a verb over it leaves out, and the largest
    gap they leave in its sums: a sum, or with `keyed_by` a verb that groups its rows by those
    columns, `role` among them, which leaves none. `table` has `role`'s kind column."""
    members = cache(members)
    dropped = [False] * table.num_rows
    gap: TotalGap | None = None
    for rows in _cells_with_totals(table, role):
        frame = table.take(rows)
        cell = _parties(frame, role, members)
        # A party on several rows of a cell is one party with their sum.
        merged: dict[str, list[_Party]] = {}
        for party in cell:
            merged.setdefault(party.ref, []).append(party)
        if len(merged) < 2:
            continue
        left_out, most = _left_out_of([_together(same) for same in merged.values()])
        for position, party in zip(rows.to_pylist(), cell, strict=True):
            dropped[cast("int", position)] = party.ref in left_out
        if most is not None and keyed_by is None:
            total, counted = most
            if total.value - counted > (0 if gap is None else gap.short):
                gap = _gap_in(frame, total, counted, role=role)
    if keyed_by is not None and any(dropped):
        for rows in _figures(table, (role, *keyed_by)):
            whole = all(dropped[row] for row in rows)
            for row in rows:
                dropped[row] = whole
    return pa.array(dropped, type=pa.bool_()), gap


def largest_gap(gaps: Iterable[TotalGap | None]) -> TotalGap | None:
    return max((gap for gap in gaps if gap is not None), key=lambda gap: gap.short, default=None)


def _gap_in(cell: pa.Table, total: _Party, counted: float, *, role: str) -> TotalGap:
    others = {PLACE_ROLE, *PARTY_ROLES} - {role}
    one = cell.slice(0, 1)
    row: dict[str, Any] = one.drop_columns([UNIT_COLUMN]).to_pylist()[0]
    units = one.column(UNIT_COLUMN)
    return TotalGap(
        total=total.ref,
        value=total.value,
        counted=counted,
        unit=unit_cells(units, unit_codes(units))[0],
        series=row[STAT_VAR_COLUMN],
        period=row[TIME_PERIOD_COLUMN],
        beside=tuple(
            ref
            for name, ref in row.items()
            if ref and (name in others or name.startswith(f"{STAT_VAR_COLUMN}_"))
        ),
    )


def _figures(table: pa.Table, by: Sequence[str]) -> Iterable[list[int]]:
    """The row positions of each figure a verb grouping by `by` reduces: the rows sharing those
    columns, a variable and a unit."""
    columns = dict.fromkeys((*by, STAT_VAR_COLUMN, UNIT_COLUMN))
    groups = group_rows(table, [column for column in columns if column in table.column_names])
    indices = cast("list[int]", groups.indices.to_pylist())
    for start, end in pairwise(groups.offsets):
        yield indices[start:end]


def _cells_with_totals(table: pa.Table, role: str) -> Iterable[pa.Array]:
    """The row positions of each cell of `table` that has two rows or more and a total of
    `role`: the rows sharing every column but `role`, what describes it, and the value. A
    method or source is one of the columns only where `table` states two of them, since a row
    that states none counts beside those that state the one."""
    one_stated = {
        column
        for column in FACET_IDENTITY_COLUMNS
        if column in table.column_names
        and len(array_kernel("drop_null", table.column(column).unique())) < 2
    }
    left = _NOT_IN_CELL.union(
        (role,), one_stated, enrichment_columns(role), attribute_columns(role)
    )
    groups: Groups = group_rows(
        table, [column for column in table.column_names if column not in left]
    )
    kinds = table.column(kind_column(role)).combine_chunks()
    is_total = array_kernel("equal", kinds, pa.scalar(TOTAL_KIND, pa.string()))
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
    "PartOf",
    "PartyCells",
    "PartyMembers",
    "TotalGap",
    "largest_gap",
    "party_overlaps",
    "totals_left_out",
    "totals_over",
]
