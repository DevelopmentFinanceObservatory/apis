"""Which group totals a verb over flow parties leaves out, judged one cell at a time.

A cell is the rows sharing every column but the role. A total is left out where a party in the cell
may be inside it. The rest count widest first (whole totals, then most members, then largest amount)
unless known to overlap one already counted; unknown overlap counts both, which `run.amounts` finds.
Parties adding up to a whole total stand for its whole population. A line keyed by a total keeps all
its rows where the rule keeps any. Rows with no method or source are read beside those stating the
frame's only one, as `resolve_facets` adds them.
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
"""None where no members are declared."""

type PartOf = Callable[[str], Collection[str]]
"""At any depth. Empty for one that is a part of none or unknown."""


@dataclass(frozen=True, slots=True)
class PartyCells:
    kind: str | None = None
    party_class: str | None = None


# How far a cell's parties may be from a total they stand for, relative to the larger. Published
# totals either match their members or miss one by far more than this.
SAME_TOTAL = 1e-6

_CLASSES: frozenset[str | None] = frozenset(get_args(PartyClass))

_NOT_IN_CELL = frozenset({VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN})


@dataclass(frozen=True, slots=True)
class _Party:
    """`classes` is empty when unknown; `members` is None for a non-total or undeclared members."""

    ref: str
    value: float
    is_total: bool
    is_whole: bool
    classes: frozenset[str | None]
    members: frozenset[str] | None

    def can_overlap(self, other: _Party) -> bool:
        if self.ref == other.ref or self.holds(other) or other.holds(self):
            return True
        if not (self.is_total or other.is_total) or self.apart_by_class(other):
            return False
        if self.is_total and other.is_total:
            return (
                self.members is None
                or other.members is None
                or not self.members.isdisjoint(other.members)
            )
        return (self if self.is_total else other).members is None

    def holds(self, other: _Party) -> bool:
        return self.members is not None and other.ref in self.members

    def overlaps(self, other: _Party) -> bool:
        if self.members and other.members and not self.members.isdisjoint(other.members):
            return True
        return any(
            wider.holds(inner)
            or (wider.is_whole and (not wider.classes or wider.classes == inner.classes))
            for wider, inner in ((self, other), (other, self))
        )

    def apart_by_class(self, other: _Party) -> bool:
        return bool(self.classes and other.classes) and self.classes.isdisjoint(other.classes)

    def shared_with(self, other: _Party) -> str | None:
        inside = {other.ref} if not other.is_total else other.members or frozenset()
        return min(inside & (self.members or frozenset()), default=None)


@dataclass(frozen=True, slots=True, kw_only=True)
class TotalGap:
    """The cell where a sum falls furthest short of a total it leaves out. `lacking` is the share of
    the total that the parties it may include fall short by.
    """

    total: str
    value: float
    counted: float | None
    unit: UnitCell | None
    series: str
    period: str
    beside: tuple[str, ...]
    lacking: float


def widest_gap(gaps: Iterable[TotalGap | None]) -> TotalGap | None:
    """Totals with declared members come first, then the largest share lacked."""
    return max(
        (gap for gap in gaps if gap is not None),
        key=lambda gap: (gap.counted is not None, gap.lacking),
        default=None,
    )


def party_overlaps(
    parties: Mapping[str, PartyCells],
    *,
    members: PartyMembers,
    part_of: PartOf = lambda party: (),
) -> Iterator[tuple[str, str, str | None]]:
    """Every two of `parties` that may include the same amounts, with a party inside both or None.

    A party of unknown kind may overlap any. A total may include a party that is `part_of` it.
    """
    held = [_described(ref, cells, members) for ref, cells in sorted(parties.items())]
    # Two parties that are no totals share nothing.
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
    under = [_described(ref, cells, members) for ref, cells in parties.items()]
    return {
        ref
        for ref, cells in totals.items()
        if any(_described(ref, cells, members).can_overlap(party) for party in under)
    }


def _described(ref: str, cells: PartyCells, members: PartyMembers) -> _Party:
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
    return bool(values) and abs(fsum(values) - total.value) <= SAME_TOTAL * size


def _left_out_of(cell: Sequence[_Party]) -> set[str]:
    counted = [party for party in cell if not party.is_total]
    totals = [party for party in cell if party.is_total]
    left_out: set[str] = set()
    for whole in totals:
        inside = [party for party in counted if not whole.apart_by_class(party)]
        if whole.is_whole and _adds_up(inside, whole):
            left_out.update(
                total.ref
                for total in totals
                if not whole.classes
                or total.classes == whole.classes
                # A group with no class of its own lies inside the whole total when no other class
                # is beside it.
                or not (total.classes or total.is_whole or len(inside) < len(counted))
            )
    left_out.update(
        total.ref for total in totals if any(total.can_overlap(party) for party in counted)
    )
    widest: list[_Party] = []
    for total in sorted(
        (total for total in totals if total.ref not in left_out),
        key=lambda total: (
            not total.is_whole,
            -len(total.members or ()),
            -abs(total.value),
            total.ref,
        ),
    ):
        if any(total.overlaps(wider) for wider in widest):
            left_out.add(total.ref)
        else:
            widest.append(total)
    return left_out


def totals_left_out(
    table: pa.Table,
    *,
    role: str,
    members: PartyMembers,
    keyed_by: Sequence[str] | None = None,
) -> pa.Array:
    """With `keyed_by`, for a verb grouping by those columns, `role` among them. `table` has
    `role`'s kind column.
    """
    parties = _parties(table, role, members)
    dropped = [False] * table.num_rows
    for rows in _cells_with_totals(table, role):
        cell = _merged(parties[row] for row in rows)
        if len(cell) < 2:
            continue
        left_out = _left_out_of(cell)
        for row in rows:
            dropped[row] = parties[row].ref in left_out
    if keyed_by is not None and any(dropped):
        for rows in _figures(table, (role, *keyed_by)):
            whole = all(dropped[row] for row in rows)
            for row in rows:
                dropped[row] = whole
    return pa.array(dropped, type=pa.bool_())


def largest_gap(
    left_out: pa.Table,
    added: pa.Table,
    *,
    role: str,
    members: PartyMembers,
    stays: pa.Array | None = None,
) -> TotalGap | None:
    """Where the sum of `added` falls furthest short of a total whose rows it `left_out`, or None.

    `stays` marks the rows a sum that leaves named members out adds. The gap is stated by these but
    judged with those members, since the sum lacks them by choice.
    """
    if not left_out.num_rows:
        return None
    table = pa.concat_tables([left_out, added.select(left_out.column_names)])
    parties = _parties(table, role, members)
    first = left_out.num_rows
    gone = (
        set[int]()
        if stays is None
        else {row for row, stay in enumerate(stays.to_pylist(), first) if not stay}
    )
    units = unit_codes(table.column(UNIT_COLUMN))
    codes = cast("list[int]", units.codes.to_pylist())
    series = cast("list[str]", table.column(STAT_VAR_COLUMN).to_pylist())
    found: dict[tuple[bool, int, str], tuple[float, int, _Party, float]] = {}
    for rows in _cells_with_totals(table, role):
        beside = _merged(parties[row] for row in rows if row >= first)
        counted = {party.ref for party in beside}
        named = {parties[row].ref for row in rows if row in gone}
        for total in _merged(parties[row] for row in rows if row < first):
            inside = [party for party in beside if total.can_overlap(party)]
            short = abs(total.value) - abs(fsum(party.value for party in inside))
            stated = [party.value for party in inside if party.ref not in named]
            if total.ref in counted or not inside or short <= 0 or _adds_up(inside, total):
                continue
            key = (total.members is not None, codes[rows[0]], series[rows[0]])
            gap = (short, rows[0], total, fsum(stated))
            found[key] = max(found.get(key, gap), gap, key=lambda each: each[0])
    others = {PLACE_ROLE, *PARTY_ROLES} - {role}
    several = len(added.column(STAT_VAR_COLUMN).unique()) > 1

    def stated_gap(declared: bool, short: float, row: int, total: _Party, value: float) -> TotalGap:
        one = table.slice(row, 1)
        cells: dict[str, Any] = one.drop_columns([UNIT_COLUMN]).to_pylist()[0]
        return TotalGap(
            total=total.ref,
            value=total.value,
            counted=value if declared else None,
            unit=unit_cells(one.column(UNIT_COLUMN), unit_codes(one.column(UNIT_COLUMN)))[0],
            series=cells[STAT_VAR_COLUMN],
            period=cells[TIME_PERIOD_COLUMN],
            beside=tuple(
                ref
                for name, ref in cells.items()
                if ref
                and (
                    name in others
                    or name.startswith(f"{STAT_VAR_COLUMN}_")
                    or (several and name == STAT_VAR_COLUMN)
                )
            ),
            lacking=short / abs(total.value),
        )

    return widest_gap(stated_gap(key[0], *gap) for key, gap in found.items())


def _figures(table: pa.Table, by: Sequence[str]) -> Iterable[list[int]]:
    columns = dict.fromkeys((*by, STAT_VAR_COLUMN, UNIT_COLUMN))
    groups = group_rows(table, [column for column in columns if column in table.column_names])
    indices = cast("list[int]", groups.indices.to_pylist())
    for start, end in pairwise(groups.offsets):
        yield indices[start:end]


def _cells_with_totals(table: pa.Table, role: str) -> Iterable[list[int]]:
    """A method or source separates cells only where the table states two."""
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
    indices = cast("list[int]", groups.indices.to_pylist())
    for start, end in pairwise(groups.offsets):
        if end - start > 1 and any(in_order[start:end]):
            yield indices[start:end]


def _parties(table: pa.Table, role: str, members: PartyMembers) -> list[_Party]:
    members = cache(members)

    def column(name: str) -> list[str | None]:
        if name not in table.column_names:
            return [None] * table.num_rows
        return table.column(name).to_pylist()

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
            cast("list[str]", table.column(role).to_pylist()),
            cast("list[float]", table.column(VALUE_COLUMN).to_pylist()),
            column(kind_column(role)),
            column(whole_column(role)),
            column(class_column(role)),
            strict=True,
        )
    ]


def _merged(parties: Iterable[_Party]) -> list[_Party]:
    rows: dict[str, list[_Party]] = {}
    for party in parties:
        rows.setdefault(party.ref, []).append(party)
    return [_together(same) for same in rows.values()]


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
    "SAME_TOTAL",
    "PartOf",
    "PartyCells",
    "PartyMembers",
    "TotalGap",
    "largest_gap",
    "party_overlaps",
    "totals_left_out",
    "totals_over",
    "widest_gap",
]
