"""What each value of a result adds up, and the refusal of a sum that would count an amount twice.

A sum over places or parties leaves a frame that does not name them. A later step that adds two
such values, such as a sum for Kenya and a sum for the World, reads two rows with nothing to say
that the one includes the other. So a step states, beside its rows, the amounts each value counts
(`kernel.memberships.Amounts`): the rows of the roots under it, each by its variable, period,
roles and other dimensions (`amount_columns`).

Each amount has a signed count, how many times the value counts it:

- A `filter` and a `rank` keep each row's counts.
- An `aggregate` and a `sum_of` add the counts of what they add up.
- A `compare` takes the counts of the side it subtracts from the other's, and a `growth` those of
  its first period from those of its last. An amount whose counts come to 0 drops out, so World
  less Kenya, plus Kenya, is World.
- A mean, a share, a quotient, a largest or smallest value, a relative growth and a `join` count
  their amounts in part, as no whole number says. Such an amount keeps its sign and does not cancel
  another. A share or a quotient counts the amounts of its numerator.

A frame whose rows still name their own cells states none, since each row is one amount counted
once. A root whose rows are sums of its own, under a variable no other root has, states the rows
they were summed from (`Amounts.own`).

`refuse_shared` is the one rule. Values are combined only where no two amounts from different ones
may share a member while the result counts both with one sign. World less Kenya, plus Nigeria,
counts World and Nigeria, and World less Kenya, less Africa, takes Kenya away twice. Two amounts may
share a member when they have one variable, periods that meet, roles whose places or parties overlap
(`Memberships`), and equal cells on every other dimension, where a reporter one of them does not
name may be the other's. One amount that two values both count with one sign is
refused as well, except where a step reads one frame twice: a definition that adds a figure to
itself asks for twice the figure, and one that adds two inputs with the same amounts does not. So
World less Kenya, less Kenya, is refused, and World less twice Kenya is not.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from math import prod
from typing import Any, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    parse_time_period,
)

from dfo_analysis_engine.kernel.columnar import count_distinct, group_codes
from dfo_analysis_engine.kernel.common import entity_roles
from dfo_analysis_engine.kernel.memberships import Amounts, Memberships
from dfo_analysis_engine.kernel.party_totals import PartyCells, party_overlaps
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, PLACE_ROLE, TOTAL_KIND

_PROVENANCE = "provenance"
# The value an amount belongs to, by its row number in the frame.
_ROW = "amounts.row"
# The output value a sum adds an amount to, and the value it adds it from.
_CELL = "amounts.cell"
_SIDE = "amounts.side"
_CODE = "amounts.code"
# How many times a value counts an amount, below 0 where it is taken away.
_COUNT = "amounts.count"
# 0, or for an amount a value counts in part, 1 where it is added and -1 where it is taken away.
_PART = "amounts.part"

# Rows compared as Python objects at a time, past which a batch only finishes its last code.
_BATCH_ROWS = 50_000

NOT_KNOWN = Amounts(cells=None)


@dataclass(frozen=True, kw_only=True)
class Feed:
    """Rows a step reads: the `rows` it uses of `frame`, whose values add up `amounts`, and the
    column of `rows` that each column of the result in `on` was read from. `taken` says that the
    step subtracts them, and `in_part` that a value is no plain sum of them."""

    frame: Frame
    amounts: Amounts | None
    rows: pa.Table
    on: Mapping[str, str]
    taken: bool = False
    in_part: bool = False


@dataclass(frozen=True, kw_only=True)
class _Member:
    """A member of two refs that overlap, `None` where none is known, and the one of the two it
    was in only in some years."""

    ref: str | None
    in_some_years: str | None = None


type _Key = tuple[str | None, ...]
type _Amount = Mapping[str, str | None]
type _Overlapping = Mapping[str | None, Mapping[str | None, _Member]]


@dataclass(frozen=True, kw_only=True)
class _Partners:
    """The values of a column that overlap. `known` has those of each value, each with a member of
    both, where `None` is a cell with no value, which only a reporter's can overlap another.
    `unsure` are pairs of sets, of which each value of the one may overlap any other of the
    second, so a column of places nothing is known of takes no row for each two."""

    known: _Overlapping = field(default_factory=dict)
    unsure: Sequence[tuple[frozenset[str], frozenset[str]]] = ()

    def values(self) -> set[str]:
        """Every value that may overlap another."""
        return {ref for ref in self.known if ref is not None}.union(
            *(one | other for one, other in self.unsure)
        )

    def by_group(self) -> tuple[dict[str, str], _Overlapping]:
        """The group of each value in `unsure`, those in the same sets being one group, and the
        groups that may overlap each group, itself included where its values may one another."""
        sets: dict[str, set[tuple[int, int]]] = {}
        for index, pair in enumerate(self.unsure):
            for side, held in enumerate(pair):
                for ref in held:
                    sets.setdefault(ref, set()).add((index, side))
        named = {ref: repr(sorted(in_sets)) for ref, in_sets in sets.items()}
        groups = {named[ref]: in_sets for ref, in_sets in sets.items()}
        return named, {
            one: {
                other: _Member(ref=None)
                for other, beside in groups.items()
                if any((index, 1 - side) in beside for index, side in in_sets)
            }
            for one, in_sets in groups.items()
        }


@dataclass(frozen=True, kw_only=True)
class _Shared:
    """Two amounts counted with one sign that may share a member: the refs that overlap on one
    role, a member of both, the period, and whether they are one amount."""

    refs: tuple[str, str]
    member: _Member
    period: str
    same: bool


def amount_columns(frame: Frame) -> list[str]:
    """The columns of `frame` that identify an amount."""
    columns = (
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        *entity_roles(frame),
        _PROVENANCE,
        REPORTING_ORGANISATION_COLUMN,
    )
    return [column for column in columns if column in frame.columns]


def names_its_amounts(frame: Frame, read: Sequence[tuple[Frame, Amounts | None]]) -> bool:
    """Whether each row of a result `frame` still names what it counts: every frame `read` does,
    and the result has all their columns."""
    held = set(frame.columns)
    return all(
        (amounts is None or amounts.own) and held.issuperset(amount_columns(each))
        for each, amounts in read
    )


def fed(result: pa.Table, feeds: Sequence[Feed], *, most: int | None = None) -> Amounts:
    """The amounts each row of `result` counts, from the rows of `feeds` it matches.

    Raises:
        AnalysisRefused: `frame_too_large`, before more than `most` rows are written.
    """
    parts: list[pa.Table] = []
    for feed in feeds:
        left = None if most is None else most - sum(part.num_rows for part in parts)
        matched = _matches(result, feed.rows, feed.on, most=left)
        if feed.amounts is None:
            rows = feed.rows.select(amount_columns(feed.frame)).take(matched.column(_SIDE))
            parts.append(_counted(rows.append_column(_ROW, matched.column(_ROW)), feed))
            continue
        if feed.amounts.cells is None:
            return NOT_KNOWN
        sources = _source_rows(feed.rows, feed.frame)
        read = pa.table({_ROW: matched.column(_ROW), _CODE: sources.take(matched.column(_SIDE))})
        _refuse_past(left, read, _CODE, feed.amounts.cells, _ROW)
        joined = read.join(feed.amounts.cells, keys=_CODE, right_keys=_ROW, join_type="inner")
        parts.append(_counted(joined.drop([_CODE]), feed))
    return Amounts(cells=_summed(parts))


def _counted(cells: pa.Table, feed: Feed) -> pa.Table:
    """`cells`, amounts of the rows of `feed`, with the counts the step's result has of them."""
    if _COUNT not in cells.column_names:
        cells = cells.append_column(_COUNT, _repeated(1, cells.num_rows))
        cells = cells.append_column(_PART, _repeated(0, cells.num_rows))
    count, part = (cells.column(name).combine_chunks() for name in (_COUNT, _PART))
    if feed.in_part:
        part = array_kernel("sign", count)
    if feed.taken:
        count, part = array_kernel("negate", count), array_kernel("negate", part)
    return cells.drop([_COUNT, _PART]).append_column(_COUNT, count).append_column(_PART, part)


def _summed(parts: Sequence[pa.Table]) -> pa.Table:
    """The amounts of `parts` with their counts added, less those that come to 0."""
    together = _together(parts)
    if _COUNT not in together.column_names:
        return together
    keys = [name for name in together.column_names if name != _COUNT]
    added = together
    # Regrouping copies every cell, so it is left out where no amount is there twice.
    if group_codes(together, keys).count < together.num_rows:
        added = together.group_by(keys).aggregate([(_COUNT, "sum")])
        added = added.rename_columns([*keys, _COUNT])
    return added.filter(
        array_kernel("not_equal", added.column(_COUNT).combine_chunks(), pa.scalar(0))
    )


def grown(frame: Frame, *, relative: bool) -> Amounts:
    """The amounts of a `growth` whose rows still name what they compare, read off its rows: each
    span's last period less its first, or both in part for a `relative` growth."""
    rows = frame.table.select(amount_columns(frame)).append_column(_ROW, _numbers(frame.num_rows))
    spans = rows.column(TIME_PERIOD_COLUMN).cast(pa.string()).to_pylist()
    ends = [parse_time_period(cast("str", span)) for span in spans]
    index = rows.column_names.index(TIME_PERIOD_COLUMN)
    parts = [
        _counted(
            rows.set_column(index, TIME_PERIOD_COLUMN, pa.array(periods, type=pa.string())),
            Feed(frame=frame, amounts=None, rows=rows, on={}, taken=taken, in_part=relative),
        )
        for periods, taken in (
            ([each.end for each in ends], False),
            ([each.start for each in ends], not relative),
        )
    ]
    return Amounts(cells=_summed(parts), own=True)


def onto(
    frame: Frame, computed: Frame, amounts: Amounts | None, *, most: int | None = None
) -> Amounts:
    """The amounts of the stored `frame`, read from `amounts`, those of the same rows as
    `computed` again. Not known where the two frames differ."""
    shared = {column: column for column in amount_columns(frame) if column in computed.columns}
    rows = _matches(frame.table, computed.table, shared)
    if not frame.num_rows == computed.num_rows == rows.num_rows:
        return NOT_KNOWN
    feed = Feed(frame=computed, amounts=amounts, rows=computed.table, on=shared)
    return replace(
        fed(frame.table, [feed], most=most), own=False if amounts is None else amounts.own
    )


def summed_from(frame: Frame, source: Frame, *, coded: pa.Table) -> Amounts:
    """The amounts of a root `frame` whose rows are sums of the rows of `source`. `coded` is those
    rows with the columns `frame` adds to them. Not known where a row of either has no match."""
    shared = {
        column: column
        for column in amount_columns(frame)
        if column != STAT_VAR_COLUMN and column in coded.column_names
    }
    if not set(entity_roles(frame)) <= set(shared):
        return replace(NOT_KNOWN, own=True)
    matched = _matches(frame.table, coded, shared)
    if (
        count_distinct(matched, _ROW) < frame.num_rows
        or count_distinct(matched, _SIDE) < source.num_rows
    ):
        return replace(NOT_KNOWN, own=True)
    amounts = fed(frame.table, [Feed(frame=source, amounts=None, rows=coded, on=shared)])
    return replace(amounts, own=True)


def refuse_pair(
    result: pa.Table, left: Feed, right: Feed, *, one_frame: bool, memberships: Memberships
) -> None:
    """Refuse a `sum_of` or a `compare` that combines two values of `left` and `right` whose
    amounts may not be combined (`refuse_shared`). `one_frame` says that both sides are the same
    rows of one frame, which a `sum_of` doubles and a `compare` leaves nothing of.

    Raises:
        AnalysisRefused: `place_levels_mixed`.
    """
    if one_frame:
        return
    sides: list[pa.Table] = []
    for number, feed in enumerate((left, right)):
        amounts = fed(result, [feed], most=memberships.most_amounts)
        if amounts.cells is None:
            if left.taken:
                return
            raise AnalysisRefused(Refusal.amounts_not_known())
        cells = amounts.cells.rename_columns(
            [_CELL if name == _ROW else name for name in amounts.cells.column_names]
        )
        sides.append(cells.append_column(_SIDE, _repeated(number, cells.num_rows)))
    refuse_shared(_together(sides), memberships=memberships)


def refuse_cells(
    rows: pa.Table,
    *,
    frame: Frame,
    amounts: Amounts | None,
    keys: Sequence[str],
    memberships: Memberships,
) -> None:
    """Refuse a sum of `rows`, rows of `frame`, into a value for each of `keys`, that adds two
    whose `amounts` share one. A frame whose rows name their own amounts is checked by its
    columns (`kernel.memberships.require_places_apart`, `kernel.party_totals`).

    Raises:
        AnalysisRefused: `place_levels_mixed`.
    """
    if amounts is None or amounts.own:
        return
    groups = group_codes(rows, list(keys))
    if groups.count == rows.num_rows:
        return
    if amounts.cells is None:
        raise AnalysisRefused(Refusal.amounts_not_known())
    read = pa.table({_ROW: _source_rows(rows, frame), _CELL: groups.codes})
    cells = read.join(amounts.cells, keys=_ROW, join_type="inner")
    refuse_shared(
        cells.rename_columns([_SIDE if name == _ROW else name for name in cells.column_names]),
        memberships=memberships,
    )


def refuse_shared(cells: pa.Table, *, memberships: Memberships) -> None:
    """Refuse to combine the values of each cell of `cells` where the cell counts two amounts
    from different values with one sign, and they are one amount or may share a member. Amounts counted in full are compared first, as what they share is certain.

    Raises:
        AnalysisRefused: `place_levels_mixed`, naming the two and what they share.
    """
    if not cells.num_rows:
        return
    codes = group_codes(cells, [_CELL, STAT_VAR_COLUMN]).codes
    # Most sums add values of different variables, or one value a cell, and end here.
    cells = cells.append_column(_CODE, codes).filter(_on_several(codes, cells))
    if not cells.num_rows:
        return
    names = [
        name
        for name in cells.column_names
        if name not in (_CELL, _SIDE, _CODE, _COUNT, _PART, STAT_VAR_COLUMN, _PROVENANCE)
    ]
    amounts = group_codes(cells, [_CODE, _PART, *names]).codes
    totals = (
        pa.table({_ROW: amounts, _COUNT: cells.column(_COUNT)})
        .group_by(_ROW)
        .aggregate([(_COUNT, "sum")])
        .sort_by(_ROW)
    )
    signs = array_kernel("sign", totals.column(f"{_COUNT}_sum").combine_chunks()).take(amounts)
    kept = array_kernel("equal", array_kernel("sign", cells.column(_COUNT).combine_chunks()), signs)
    in_full = array_kernel("equal", cells.column(_PART).combine_chunks(), pa.scalar(0))
    for rows, in_part in ((array_kernel("and", kept, in_full), False), (kept, True)):
        if in_part and scalar_kernel("all", in_full).as_py():
            return
        for sign in (1, -1):
            alike = cells.filter(
                array_kernel("and", rows, array_kernel("equal", signs, pa.scalar(sign)))
            )
            found = _first_shared(alike, names, memberships=memberships)
            if found is not None:
                raise AnalysisRefused(
                    Refusal.amounts_shared(
                        refs=found.refs,
                        member=found.member.ref,
                        period=found.period,
                        in_some_years=found.member.in_some_years,
                        in_part=in_part,
                        same=found.same,
                        taken=sign < 0,
                    )
                )


def _first_shared(
    cells: pa.Table, names: Sequence[str], *, memberships: Memberships
) -> _Shared | None:
    """The first two of `cells`, amounts counted with one sign, that different values of one
    `_CODE` have and that are one amount or may share a member. A role or dimension that only some of the amounts state is not compared."""
    if not cells.num_rows:
        return None
    cells = cells.filter(_on_several(cells.column(_CODE).combine_chunks(), cells))
    if not cells.num_rows:
        return None
    partners = {
        name: found
        for name in names
        if (found := _partners(cells, name, memberships=memberships)).values()
    }
    # Most sums add places and parties apart in every period, which their distinct values show.
    placed = [name for name in names if name != TIME_PERIOD_COLUMN]
    known = cells.group_by([STAT_VAR_COLUMN, *placed]).aggregate([(_SIDE, "min"), (_SIDE, "max")])
    beside = _holders(known, STAT_VAR_COLUMN, placed, (f"{_SIDE}_min", f"{_SIDE}_max"))
    if not any(_first_pair(held, placed, partners) for held in beside.values()):
        return None
    if not any(
        cells.column(name).null_count for name in names if name != REPORTING_ORGANISATION_COLUMN
    ):
        # An amount no other can overlap, and that one value alone has, is shared with none.
        near = _on_several(group_codes(cells, [_CODE, *names]).codes, cells)
        for name, overlapping in partners.items():
            nameless = [None] if None in overlapping.known else []
            values = pa.array([*overlapping.values(), *nameless], type=pa.string())
            column = cells.column(name).combine_chunks()
            near = array_kernel("or", near, array_kernel("is_in", column, value_set=values))
        cells = cells.filter(near)
    for batch in _by_code(cells.select([_CODE, _SIDE, *names])):
        for _, held in sorted(_holders(batch, _CODE, names, (_SIDE,)).items()):
            if (pair := _first_pair(held, names, partners)) is not None:
                return _described(*pair, partners)
    return None


def _by_code(cells: pa.Table) -> Iterable[pa.Table]:
    """`cells` in order of `_CODE`, in batches that each hold every row of their codes."""
    cells = cells.sort_by(_CODE)
    codes = cells.column(_CODE).combine_chunks()
    start = 0
    while start < cells.num_rows:
        last = codes[min(start + _BATCH_ROWS, cells.num_rows) - 1]
        end = scalar_kernel("sum", array_kernel("less_equal", codes, last)).as_py()
        yield cells.slice(start, end - start)
        start = end


def _holders(
    cells: pa.Table, code: str, names: Sequence[str], sides: Sequence[str]
) -> dict[Any, dict[_Key, set[int]]]:
    """The values that have each amount, by its cells in `names`, for each `code`."""
    held: dict[Any, dict[_Key, set[int]]] = {}
    columns = [cells.column(name).to_pylist() for name in (code, *sides, *names)]
    for each, *row in zip(*columns, strict=True):
        amounts = held.setdefault(each, {})
        amounts.setdefault(tuple(row[len(sides) :]), set()).update(row[: len(sides)])
    return held


def _on_several(codes: pa.Array, cells: pa.Table) -> pa.Array:
    """Whether each of `cells` has a code, its own in `codes`, that two or more values have."""
    counts = (
        pa.table({_CODE: codes, _SIDE: cells.column(_SIDE)})
        .group_by(_CODE)
        .aggregate([(_SIDE, "count_distinct")])
    )
    several = array_kernel(
        "greater", counts.column(f"{_SIDE}_count_distinct").combine_chunks(), pa.scalar(1)
    )
    chosen = counts.column(_CODE).combine_chunks().filter(several)
    return array_kernel("is_in", codes, value_set=chosen)


def _first_pair(
    held: Mapping[_Key, set[int]], names: Sequence[str], partners: Mapping[str, _Partners]
) -> tuple[_Amount, _Amount] | None:
    """The first two amounts of `held` that different values have and that are one amount or may
    share a member, by the columns both state. Those known to share one come before those that
    may, which are compared by the groups their values are in (`_Partners.by_group`)."""
    stated = [
        index
        for index, name in enumerate(names)
        if name == REPORTING_ORGANISATION_COLUMN or len({key[index] is None for key in held}) == 1
    ]
    amounts = [
        (tuple(key[index] for index in stated), side)
        for key, sides in held.items()
        for side in sides
    ]
    known = [found.known if (found := partners.get(names[index])) else {} for index in stated]
    unsure = {
        at: found.by_group()
        for at, index in enumerate(stated)
        if (found := partners.get(names[index])) and found.unsure
    }
    for grouped in product((False, True), repeat=len(unsure)):
        chosen = {
            at: groups for (at, groups), each in zip(unsure.items(), grouped, strict=True) if each
        }
        if (pair := _first_beside(amounts, known, chosen)) is not None:
            one, other = (
                dict(zip((names[index] for index in stated), key, strict=True)) for key in pair
            )
            return one, other
    return None


def _first_beside(
    amounts: Iterable[tuple[_Key, int]],
    known: Sequence[_Overlapping],
    groups: Mapping[int, tuple[Mapping[str, str], _Overlapping]],
) -> tuple[_Key, _Key] | None:
    """The first two of `amounts`, each with a value that has it, that two values have and that
    meet in every column: by the columns `groups` has, in groups that may overlap, and by the
    others, in one cell or two of `known`."""
    # An amount of each value, by its cells, those in a column of `groups` by their group.
    holders: dict[_Key, dict[int, _Key]] = {}
    for key, side in amounts:
        cells = [
            groups[at][0].get(cell or "") if at in groups else cell for at, cell in enumerate(key)
        ]
        if all(cells[at] is not None for at in groups):
            holders.setdefault(tuple(cells), {}).setdefault(side, key)
    for key in sorted(holders, key=lambda key: [cell or "" for cell in key]):
        options = [
            tuple(groups[at][1][cell]) if at in groups else (cell, *known[at].get(cell, ()))
            for at, cell in enumerate(key)
        ]
        candidates: Iterable[_Key] = (
            product(*options)
            if prod(map(len, options)) <= len(holders)
            else (
                other
                for other in holders
                if all(cell in option for cell, option in zip(other, options, strict=True))
            )
        )
        for other in candidates:
            for side, one in holders[key].items():
                for beside, two in holders.get(other, {}).items():
                    if side != beside:
                        return one, two
    return None


def _described(one: _Amount, other: _Amount, partners: Mapping[str, _Partners]) -> _Shared:
    """The two amounts by the first role they differ on, or the first they have."""
    roles = [
        name
        for name, ref in one.items()
        if name == PLACE_ROLE or (name in PARTY_ROLES and ref is not None)
    ]
    period = str(one[TIME_PERIOD_COLUMN])
    if not roles:
        return _Shared(refs=("", ""), member=_Member(ref=None), period=period, same=one == other)
    name = next((name for name in roles if one[name] != other[name]), roles[0])
    first, second = one[name], other[name]
    if first == second:
        member = _Member(ref=first)
    else:
        member = partners[name].known.get(first, {}).get(second, _Member(ref=None))
    return _Shared(refs=(str(first), str(second)), member=member, period=period, same=one == other)


def _partners(cells: pa.Table, name: str, *, memberships: Memberships) -> _Partners:
    """The other values of the column `name` that overlap each of its values, each with a member
    of both."""
    values = sorted(cast("list[str]", cells.column(name).unique().drop_null().to_pylist()))
    if name == REPORTING_ORGANISATION_COLUMN and cells.column(name).null_count:
        # An amount that names no reporter may be any reporter's.
        named: dict[str | None, _Member] = {value: _Member(ref=None) for value in values}
        unnamed: _Overlapping = {value: {None: _Member(ref=None)} for value in values}
        return _Partners(known={**unnamed, None: named} if values else {})
    if len(values) < 2:
        return _Partners()
    unsure: list[tuple[frozenset[str], frozenset[str]]] = []
    pairs: Iterable[tuple[str, str, _Member]]
    if name == PLACE_ROLE:
        found_places = list(memberships.places(values))
        unsure = [found.unsure for found in found_places if found.unsure is not None]
        pairs = (
            (*found.places, _Member(ref=found.shared, in_some_years=found.in_some_years))
            for found in found_places
            if found.unsure is None
        )
    elif name in PARTY_ROLES:
        parties = _parties(cells, name, memberships=memberships)
        # A party of no known kind may be a total, so it may overlap any other.
        if unknown := frozenset(ref for ref, party in parties.items() if party.kind is None):
            unsure = [(unknown, frozenset(parties))]
        parties = {ref: party for ref, party in parties.items() if party.kind is not None}
        pairs = (
            (one, other, _Member(ref=shared))
            for one, other, shared in party_overlaps(parties, members=memberships.parties)
        )
    elif name == TIME_PERIOD_COLUMN:
        pairs = ((one, other, _Member(ref=None)) for one, other in _periods_that_meet(values))
    else:
        return _Partners()
    found: dict[str | None, dict[str | None, _Member]] = {}
    for one, other, shared in pairs:
        found.setdefault(one, {})[other] = shared
        found.setdefault(other, {})[one] = shared
    return _Partners(known=found, unsure=unsure)


def _parties(cells: pa.Table, role: str, *, memberships: Memberships) -> dict[str, PartyCells]:
    """What is known of each party of `role`. One that is a total in any row is a total, and one
    with several classes has none."""
    columns = [role, TIME_PERIOD_COLUMN]
    if _PROVENANCE in cells.column_names:
        columns.append(_PROVENANCE)
    rows = cells.select(columns).group_by(columns).aggregate([])
    described: dict[str, set[PartyCells]] = {}
    for ref, period, *provenance in zip(
        *(rows.column(name).to_pylist() for name in columns), strict=True
    ):
        if ref is not None:
            described.setdefault(ref, set()).add(
                memberships.party(role, ref, period, provenance[0] if provenance else None)
            )
    found: dict[str, PartyCells] = {}
    for ref, several in described.items():
        kinds = {one.kind for one in several}
        known = sorted(kind for kind in kinds if kind is not None)
        classes = {one.party_class for one in several}
        found[ref] = PartyCells(
            kind=TOTAL_KIND if TOTAL_KIND in kinds else None if None in kinds else known[0],
            party_class=classes.pop() if len(classes) == 1 else None,
        )
    return found


def _periods_that_meet(periods: Sequence[str]) -> Iterable[tuple[str, str]]:
    """Every two of `periods` with a day in common, none where all are points of one length."""
    if len({len(period) for period in periods}) == 1 and not any("/" in each for each in periods):
        return
    parsed = {period: parse_time_period(period) for period in periods}
    for one, other in combinations(periods, 2):
        first, second = parsed[one], parsed[other]
        # A month starts with its year, so points of two lengths compare by the shorter.
        if _not_after(first.start, second.end) and _not_after(second.start, first.end):
            yield one, other


def _not_after(start: str, end: str) -> bool:
    width = min(len(start), len(end))
    return start[:width] <= end[:width]


def _matches(
    result: pa.Table, rows: pa.Table, on: Mapping[str, str], *, most: int | None = None
) -> pa.Table:
    """Each row number of `result` (`_ROW`) with each row number of `rows` (`_SIDE`) whose cells
    equal its own in the columns `on` pairs, a null equal to a null."""
    names = [f"key.{index}" for index in range(len(on))]
    both = pa.concat_tables(
        [
            _texts(result, list(on), names),
            _texts(rows, [on[column] for column in on], names),
        ]
    )
    codes = group_codes(both, names).codes if names else _repeated(0, both.num_rows)
    count = result.num_rows
    mine = pa.table({_CODE: codes.slice(0, count), _ROW: _numbers(count)})
    theirs = pa.table({_CODE: codes.slice(count), _SIDE: _numbers(rows.num_rows)})
    _refuse_past(most, mine, _CODE, theirs, _CODE)
    return mine.join(theirs, keys=_CODE, join_type="inner").select([_ROW, _SIDE])


def _refuse_past(
    most: int | None, one: pa.Table, column: str, other: pa.Table, other_column: str
) -> None:
    """Refuse a join of `one` and `other` on a column of each that would write more than `most`
    rows.

    Raises:
        AnalysisRefused: `frame_too_large`.
    """
    if most is None or one.num_rows * other.num_rows <= most:
        return
    counts = other.group_by(other_column).aggregate([([], "count_all")])
    matched = one.select([column]).join(
        counts, keys=column, right_keys=other_column, join_type="inner"
    )
    written = scalar_kernel("sum", matched.column("count_all")).as_py() or 0
    if written > most:
        raise AnalysisRefused(
            Refusal.frame_too_large_on_write(
                reason=f"its values add up {written} rows of its inputs, over the ceiling of {most}"
            )
        )


def _source_rows(rows: pa.Table, frame: Frame) -> pa.Array:
    """The row number in `frame` of each of `rows`, some of its rows. A frame has one row for each
    of its cells and facets, so the first match is the row."""
    if rows.num_rows == frame.num_rows:
        return _numbers(frame.num_rows)
    keys = [
        name
        for name in rows.column_names
        if name in frame.columns and pa.types.is_string(_plain(rows.schema.field(name).type))
    ]
    matched = _matches(rows, frame.table, {name: name for name in keys})
    first = matched.group_by(_ROW).aggregate([(_SIDE, "min")]).sort_by(_ROW)
    return first.column(f"{_SIDE}_min").combine_chunks()


def _texts(table: pa.Table, columns: Sequence[str], names: Sequence[str]) -> pa.Table:
    """`columns` of `table` as plain strings under `names`, so two tables' cells compare."""
    if not columns:
        return pa.table({_ROW: _numbers(table.num_rows)})
    return pa.table(
        {
            name: table.column(column).cast(pa.string())
            for name, column in zip(names, columns, strict=True)
        }
    )


def _plain(kind: pa.DataType) -> pa.DataType:
    return kind.value_type if pa.types.is_dictionary(kind) else kind


def _together(parts: Sequence[pa.Table]) -> pa.Table:
    """The rows of `parts`, a column one of them lacks null in its rows."""
    if not parts:
        return pa.table({_ROW: _numbers(0), STAT_VAR_COLUMN: pa.array([], type=pa.string())})
    plain = [
        pa.table(
            {
                name: part.column(name).cast(_plain(part.schema.field(name).type))
                for name in part.column_names
            }
        )
        for part in parts
    ]
    return pa.concat_tables(plain, promote_options="default")


def _numbers(count: int) -> pa.Array:
    return pa.array(range(count), type=pa.int64())


def _repeated(number: int, count: int) -> pa.Array:
    return pa.repeat(pa.scalar(number, pa.int64()), count)
