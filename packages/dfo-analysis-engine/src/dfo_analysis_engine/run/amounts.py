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

A set of amounts has numbers in place of text: each column is a dictionary column, one list of its
distinct values and each row's place in it (`_listed`). Rows are matched, joined, and counted by
those numbers (`_codes`), so no step copies a name for each row.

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

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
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
# The place of a row in a table.
_FIRST = "amounts.first"
# Amounts that no amount of another piece can overlap (`_first_of`).
_PIECE = "amounts.piece"
# A run of periods that meet (`_stretches`).
_STRETCH = "amounts.stretch"
# How many times a value counts an amount, below 0 where it is taken away.
_COUNT = "amounts.count"
# 0, or for an amount a value counts in part, 1 where it is added and -1 where it is taken away.
_PART = "amounts.part"

# Rows compared as Python objects at a time, past which a batch only finishes its last code.
_BATCH_ROWS = 50_000
# The most numbers the digits of `_codes` may make, which an `int64` holds.
_MOST_CODES = 2**62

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
    """A member of two refs that overlap, `None` where none is known, the one of the two it was in
    only in some years, and whether the two amounts are the `same`."""

    ref: str | None
    in_some_years: str | None = None
    same: bool = False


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

    @cached_property
    def by_group(self) -> tuple[dict[str, str], _Overlapping]:
        """The group of each value in `unsure`, those in the same sets being one group, and the
        groups that may overlap each group, itself included where its values may one another."""
        sets: dict[str, set[tuple[int, int]]] = {}
        for index, pair in enumerate(self.unsure):
            for side, held in enumerate(pair):
                for ref in sorted(held):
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
            rows = _listed(feed.rows.select(amount_columns(feed.frame)))
            rows = rows.take(matched.column(_SIDE))
            parts.append(_counted(rows.append_column(_ROW, matched.column(_ROW)), feed))
            continue
        if feed.amounts.cells is None:
            return NOT_KNOWN
        sources = _source_rows(feed.rows, feed.frame)
        read = pa.table({_ROW: matched.column(_ROW), _CODE: sources.take(matched.column(_SIDE))})
        _refuse_past(left, read, _CODE, feed.amounts.cells, _ROW)
        parts.append(_counted(_joined(read, _CODE, feed.amounts.cells), feed))
    return Amounts(cells=_summed(parts))


def _counted(cells: pa.Table, feed: Feed) -> pa.Table:
    """`cells`, amounts of the rows of `feed`, with the counts the step's result has of them."""
    if _COUNT not in cells.column_names:
        cells = cells.append_column(_COUNT, _repeated(1, cells.num_rows))
        cells = cells.append_column(_PART, _repeated(0, cells.num_rows).cast(pa.int8()))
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
    runs = _runs(_codes(together, keys))
    added = together
    if runs.count < together.num_rows:
        firsts = runs.firsts()
        order = array_kernel("sort_indices", firsts)
        added = together.select(keys).take(firsts.take(order))
        added = added.append_column(_COUNT, runs.sums(together.column(_COUNT)).take(order))
    return added.filter(
        array_kernel("not_equal", added.column(_COUNT).combine_chunks(), pa.scalar(0))
    )


def grown(frame: Frame, *, relative: bool) -> Amounts:
    """The amounts of a `growth` whose rows still name what they compare, read off its rows: each
    span's last period less its first, or both in part for a `relative` growth."""
    rows = _listed(frame.table.select(amount_columns(frame))).append_column(
        _ROW, _numbers(frame.num_rows)
    )
    spans = rows.column(TIME_PERIOD_COLUMN).cast(pa.string()).to_pylist()
    ends = [parse_time_period(cast("str", span)) for span in spans]
    index = rows.column_names.index(TIME_PERIOD_COLUMN)
    parts = [
        _counted(
            rows.set_column(
                index, TIME_PERIOD_COLUMN, _numbered(pa.array(periods, type=pa.string()))
            ),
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
    rows of one frame, which a `sum_of` doubles and a `compare` leaves nothing of. A side whose
    amounts are not known is refused, but for a root that a `compare` takes from or takes away,
    as its rows are plain sums of its own.

    Raises:
        AnalysisRefused: `place_levels_mixed`.
    """
    if one_frame:
        return
    sides: list[pa.Table] = []
    for number, feed in enumerate((left, right)):
        amounts = fed(result, [feed], most=memberships.most_amounts)
        if amounts.cells is None:
            if left.taken and feed.amounts is not None and feed.amounts.own:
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
    cells = _joined(read.append_column(_SIDE, read.column(_ROW)), _ROW, amounts.cells)
    refuse_shared(cells, memberships=memberships)


def refuse_shared(cells: pa.Table, *, memberships: Memberships) -> None:
    """Refuse to combine the values of each cell of `cells` where the cell counts two amounts
    from different values with one sign, and they are one amount or may share a member. Amounts
    counted in full are compared first, as what they share is certain.

    Raises:
        AnalysisRefused: `place_levels_mixed`, naming the two and what they share.
    """
    if not cells.num_rows:
        return
    # Read in order of their text, so that a refusal names one pair however the rows come.
    cells = _in_order(_listed(cells))
    codes = _codes(cells, [_CELL, STAT_VAR_COLUMN])
    # Most sums add values of different variables, or one value a cell, and end here.
    cells = cells.append_column(_CODE, codes).filter(_on_several(codes, cells))
    if not cells.num_rows:
        return
    names = [
        name
        for name in cells.column_names
        if name not in (_CELL, _SIDE, _CODE, _COUNT, _PART, STAT_VAR_COLUMN, _PROVENANCE)
    ]
    runs = _runs(_codes(cells, [_CODE, _PART, *names]))
    signs = runs.each(array_kernel("sign", runs.sums(cells.column(_COUNT))))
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
                refs, member, period = found
                raise AnalysisRefused(
                    Refusal.amounts_shared(
                        refs=refs,
                        member=member.ref,
                        period=period,
                        in_some_years=member.in_some_years,
                        in_part=in_part,
                        same=member.same,
                        taken=sign < 0,
                    )
                )


def _first_shared(
    cells: pa.Table, names: Sequence[str], *, memberships: Memberships
) -> tuple[tuple[str, str], _Member, str] | None:
    """The first two of `cells`, amounts counted with one sign, that different values of one
    `_CODE` have and that are one amount or may share a member. A role or dimension that only
    some of the amounts state is not compared. The two are given by the refs that overlap on one
    role, a member of both, and the period."""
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
    stated = not any(
        cells.column(name).null_count for name in names if name != REPORTING_ORGANISATION_COLUMN
    )
    if stated:
        # An amount no other can overlap, and that one value alone has, is shared with none.
        near = _on_several(_codes(cells, [_CODE, *names]), cells)
        for name, overlapping in partners.items():
            beside = overlapping.values() | ({None} if None in overlapping.known else set())
            near = array_kernel("or", near, _among(cells.column(name), beside))
        cells = cells.filter(near)
        if not cells.num_rows:
            return None
    # Most sums add places and parties apart in every period, which their distinct values show.
    placed = [name for name in names if name != TIME_PERIOD_COLUMN]
    runs = _runs(_codes(cells, [STAT_VAR_COLUMN, *placed]), then=cells.column(_SIDE))
    ends = pa.concat_arrays([runs.firsts(), runs.lasts()])
    known = cells.select([STAT_VAR_COLUMN, *placed, _SIDE]).take(ends)
    known = known.append_column(_CODE, _codes(known, [STAT_VAR_COLUMN]))
    if _first_of(known, placed, partners, split=stated) is None:
        return None
    pair = _first_of(cells, names, partners, split=stated)
    return None if pair is None else _described(*pair, partners)


def _first_of(
    cells: pa.Table,
    names: Sequence[str],
    partners: Mapping[str, _Partners],
    *,
    split: bool,
) -> tuple[_Amount, _Amount] | None:
    """`_first_pair` in the first `_CODE` that has one. With `split`, amounts that no two can
    share, being unlike in a column where nothing overlaps or of periods apart, are read a batch
    at a time."""
    columns = [_CODE]
    if split:
        columns += [name for name in names if name not in partners and name != TIME_PERIOD_COLUMN]
        if TIME_PERIOD_COLUMN in names:
            periods = partners.get(TIME_PERIOD_COLUMN, _Partners())
            cells = cells.append_column(_STRETCH, _stretches(cells, periods))
            columns.append(_STRETCH)
    pieces = _codes(cells, columns)
    cells = cells.append_column(_PIECE, pieces).filter(_on_several(pieces, cells))
    first: _Found | None = None
    of: int | None = None
    for batch in _by_piece(cells.select([_PIECE, _CODE, _SIDE, *names]), names):
        for code, held in _holders(batch, names):
            if first is not None and code != of:
                return first.pair
            found = _first_pair(held, names, partners)
            if found is not None and (first is None or found.rank < first.rank):
                first, of = found, code
    return None if first is None else first.pair


def _stretches(cells: pa.Table, periods: _Partners) -> pa.Array:
    """The number of the stretch of periods that meet which each of `cells` is in. Amounts of two
    stretches share none."""
    column = cells.column(TIME_PERIOD_COLUMN).combine_chunks()
    assert isinstance(column, pa.DictionaryArray)
    stretch: dict[str | None, int] = {}
    for first in column.dictionary.to_pylist():
        ahead: list[str | None] = [first] if first not in stretch else []
        number = len(stretch)
        while ahead:
            period = ahead.pop()
            if period not in stretch:
                stretch[period] = number
                ahead.extend(periods.known.get(period, ()))
    numbers = pa.array(map(stretch.__getitem__, column.dictionary.to_pylist()), type=pa.int64())
    return numbers.take(column.indices)


def _by_piece(cells: pa.Table, names: Sequence[str]) -> Iterable[pa.Table]:
    """`cells` in order of `_PIECE`, of their cells in `names`, and of `_SIDE`, in batches that each hold every
    row of their pieces."""
    cells = cells.take(array_kernel("sort_indices", _codes(cells, [_PIECE, *names, _SIDE])))
    pieces = cells.column(_PIECE).combine_chunks()
    start = 0
    while start < cells.num_rows:
        last = pieces[min(start + _BATCH_ROWS, cells.num_rows) - 1]
        end = scalar_kernel("sum", array_kernel("less_equal", pieces, last)).as_py()
        yield cells.slice(start, end - start)
        start = end


def _holders(
    cells: pa.Table, names: Sequence[str]
) -> Iterable[tuple[int, dict[_Key, tuple[int, ...]]]]:
    """The values that have each amount, by its cells in `names`, for each `_PIECE` of `cells`, with
    the piece's `_CODE`. The cells and the values of two rows are one object where they are equal,
    as a cell may hold every row of a build."""
    columns = [_shared(cells.column(name)) for name in (_PIECE, _CODE, _SIDE, *names)]
    alike: dict[tuple[int, ...], tuple[int, ...]] = {}
    held: dict[_Key, tuple[int, ...]] = {}
    last: tuple[int, int] | None = None
    for piece, code, side, *key in zip(*columns, strict=True):
        if last is not None and last[0] != piece:
            yield last[1], held
            held = {}
        last = piece, code
        amount = tuple(key)
        before = held.get(amount, ())
        if side not in before:
            sides = (*before, side)
            held[amount] = alike.setdefault(sides, sides)
    if last is not None:
        yield last[1], held


def _shared(column: pa.ChunkedArray) -> Iterable[Any]:
    """The values of `column`, each one object however many rows have it."""
    whole = _numbered(column) if pa.types.is_string(_plain(column.type)) else column
    if not isinstance(whole, pa.DictionaryArray):
        return (each for chunk in column.chunks for each in chunk.to_numpy().tolist())
    values = [*whole.dictionary.to_pylist(), None]
    places = array_kernel("fill_null", whole.indices, -1).to_numpy().tolist()
    return (values[at] for at in places)


def _on_several(codes: pa.Array, cells: pa.Table) -> pa.Array:
    """Whether each of `cells` has a number, its own in `codes`, that two or more values have."""
    sides = cells.column(_SIDE).combine_chunks()
    runs = _runs(codes, then=sides)
    several = array_kernel("not_equal", sides.take(runs.firsts()), sides.take(runs.lasts()))
    return runs.each(several)


@dataclass(frozen=True, slots=True)
class _Found:
    """A `pair` of amounts counted twice, and its `rank` among those of its cell: the pair of the
    lowest is the one a refusal names, whichever batch it is read in."""

    rank: tuple[int, tuple[str, ...]]
    pair: tuple[_Amount, _Amount]


def _first_pair(
    held: Mapping[_Key, Sequence[int]], names: Sequence[str], partners: Mapping[str, _Partners]
) -> _Found | None:
    """The first two amounts of `held` that different values have and that are one amount or may
    share a member, by the columns both state. Those known to share one come before those that
    may, which are compared by the groups their values are in (`_Partners.by_group`)."""
    stated = [
        index
        for index, name in enumerate(names)
        if name == REPORTING_ORGANISATION_COLUMN or len({key[index] is None for key in held}) == 1
    ]
    if len(stated) < len(names):
        fewer: dict[_Key, Sequence[int]] = {}
        for key, sides in held.items():
            cells = tuple(key[index] for index in stated)
            fewer[cells] = tuple(dict.fromkeys((*fewer.get(cells, ()), *sides)))
        held = {key: fewer[key] for key in sorted(fewer, key=_in_text)}
    known = [found.known if (found := partners.get(names[index])) else {} for index in stated]
    unsure = {
        at: found.by_group
        for at, index in enumerate(stated)
        if (found := partners.get(names[index])) and found.unsure
    }
    for turn, grouped in enumerate(product((False, True), repeat=len(unsure))):
        chosen = {
            at: groups for (at, groups), each in zip(unsure.items(), grouped, strict=True) if each
        }
        if (found := _first_beside(held, known, chosen)) is not None:
            rank, *pair = found
            one, other = (
                dict(zip((names[index] for index in stated), key, strict=True)) for key in pair
            )
            return _Found(rank=(turn, rank), pair=(one, other))
    return None


def _in_text(key: _Key) -> tuple[str, ...]:
    """What `key` sorts by, a null as an empty text."""
    return tuple(cell or "" for cell in key)


def _first_beside(
    held: Mapping[_Key, Sequence[int]],
    known: Sequence[_Overlapping],
    groups: Mapping[int, tuple[Mapping[str, str], _Overlapping]],
) -> tuple[tuple[str, ...], _Key, _Key] | None:
    """The first two amounts of `held`, which is in order of its cells, that two values have and that
    meet in every column: by the columns `groups` has, in groups that may overlap, and by the
    others, in one cell or two of `known`. With them is where the first comes among all amounts."""
    holders: dict[_Key, dict[int, _Key]] = {}
    if groups:
        # An amount of each value, by its cells, those in a column of `groups` by their group.
        for key, sides in held.items():
            cells = [
                groups[at][0].get(cell or "") if at in groups else cell
                for at, cell in enumerate(key)
            ]
            if all(cells[at] is not None for at in groups):
                for side in sides:
                    holders.setdefault(tuple(cells), {}).setdefault(side, key)

    everyone: Mapping[_Key, Collection[int]] = holders if groups else held
    for key in sorted(holders, key=_in_text) if groups else held:
        options = [
            tuple(groups[at][1][cell]) if at in groups else (cell, *known[at].get(cell, ()))
            for at, cell in enumerate(key)
        ]
        candidates: Iterable[_Key] = product(*options)
        if prod(map(len, options)) > len(everyone):
            # The same amounts in the same order, from the fewer there are.
            places = [{cell: at for at, cell in enumerate(option)} for option in options]
            candidates = sorted(
                (
                    other
                    for other in everyone
                    if all(cell in place for cell, place in zip(other, places, strict=True))
                ),
                key=lambda other: [place[cell] for cell, place in zip(other, places, strict=True)],
            )
        for other in candidates:
            if (theirs := everyone.get(other)) is None:
                continue
            for side in everyone[key]:
                for beside in theirs:
                    if side != beside:
                        one = holders[key][side] if groups else key
                        two = holders[other][beside] if groups else other
                        return _in_text(key), one, two
    return None


def _described(
    one: _Amount, other: _Amount, partners: Mapping[str, _Partners]
) -> tuple[tuple[str, str], _Member, str]:
    """The two amounts by the first role they differ on, or the first they have."""
    roles = [
        name
        for name, ref in one.items()
        if name == PLACE_ROLE or (name in PARTY_ROLES and ref is not None)
    ]
    period = str(one[TIME_PERIOD_COLUMN])
    if not roles:
        return ("", ""), _Member(ref=None, same=one == other), period
    name = next((name for name in roles if one[name] != other[name]), roles[0])
    first, second = one[name], other[name]
    if first == second:
        member = _Member(ref=first, same=one == other)
    else:
        member = partners[name].known.get(first, {}).get(second, _Member(ref=None))
    return (str(first), str(second)), member, period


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
    held = cells.select(columns)
    rows = held.take(_runs(_codes(held, columns)).firsts())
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
    both = _together(
        [
            pa.table({f"key.{at}": table.column(name) for at, name in enumerate(names)})
            if names
            else pa.table({_ROW: _repeated(0, table.num_rows)})
            for table, names in ((result, list(on)), (rows, list(on.values())))
        ]
    )
    codes = _codes(both, both.column_names)
    count = result.num_rows
    mine, theirs = codes.slice(0, count), codes.slice(count)
    _refuse_past(most, pa.table({_CODE: mine}), _CODE, pa.table({_CODE: theirs}), _CODE)
    one, other = _meeting(mine, theirs)
    return pa.table({_ROW: one, _SIDE: other})


def _joined(read: pa.Table, column: str, cells: pa.Table) -> pa.Table:
    """The rows of `read`, less `column`, with the amounts of `cells` of the row it numbers."""
    one, other = _meeting(
        read.column(column).combine_chunks().cast(pa.int32()),
        cells.column(_ROW).combine_chunks().cast(pa.int32()),
    )
    found = cells.drop([_ROW]).take(other)
    for name in read.column_names:
        if name != column:
            found = found.append_column(name, read.column(name).take(one))
    return found


def _meeting(one: pa.Array, other: pa.Array) -> tuple[pa.Array, pa.Array]:
    """The places in `one` and in `other` of every two equal numbers of theirs, in the order of
    `one`."""
    if scalar_kernel("count_distinct", one).as_py() == len(one):
        # A join holds both sides and its output, and a lookup only the places it finds.
        at = array_kernel("index_in", other, value_set=one)
        found = array_kernel("is_valid", at)
        at, beside = at.filter(found), _numbers(len(other)).filter(found)
        order = array_kernel("sort_indices", at)
        return at.take(order), beside.take(order)
    mine = pa.table({_CODE: one, _ROW: _numbers(len(one))})
    theirs = pa.table({_CODE: other, _SIDE: _numbers(len(other))})
    met = mine.join(theirs, keys=_CODE, join_type="inner").sort_by(
        [(_ROW, "ascending"), (_SIDE, "ascending")]
    )
    return met.column(_ROW).combine_chunks(), met.column(_SIDE).combine_chunks()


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


def _plain(kind: pa.DataType) -> pa.DataType:
    return kind.value_type if pa.types.is_dictionary(kind) else kind


def _numbered(column: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`column` as a list of its distinct values and the place of each row's in it, a null having
    none."""
    whole = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if not isinstance(whole, pa.DictionaryArray):
        whole = array_kernel("dictionary_encode", whole.cast(pa.string()))
        assert isinstance(whole, pa.DictionaryArray)
        return whole
    # A list that names a value twice would tell two equal cells apart.
    values = array_kernel("dictionary_encode", whole.dictionary.cast(pa.string()))
    assert isinstance(values, pa.DictionaryArray)
    return pa.DictionaryArray.from_arrays(values.indices.take(whole.indices), values.dictionary)


def _listed(table: pa.Table) -> pa.Table:
    """`table` with its text columns `_numbered`."""
    return pa.table(
        {
            name: _numbered(table.column(name))
            if _plain(table.schema.field(name).type) in (pa.string(), pa.null())
            else table.column(name)
            for name in table.column_names
        }
    )


def _in_order(table: pa.Table) -> pa.Table:
    """`table`, `_listed`, with the lists of its text columns in order, so that its rows sort by
    their numbers as they do by their text."""
    for index, name in enumerate(table.column_names):
        column = table.column(name).combine_chunks()
        if isinstance(column, pa.DictionaryArray):
            order = array_kernel("sort_indices", column.dictionary)
            numbers = array_kernel("inverse_permutation", order.cast(pa.int32()))
            column = pa.DictionaryArray.from_arrays(
                numbers.take(column.indices), column.dictionary.take(order)
            )
            table = table.set_column(index, name, column)
    return table


def _together(parts: Sequence[pa.Table]) -> pa.Table:
    """The rows of `parts` with one list of values a column, a column one of them lacks null in its
    rows."""
    if not parts:
        return pa.table({_ROW: _numbers(0), STAT_VAR_COLUMN: _numbered(pa.array([], pa.string()))})
    joined = pa.concat_tables([_listed(part) for part in parts], promote_options="default")
    return joined.unify_dictionaries().combine_chunks()


def _codes(table: pa.Table, names: Sequence[str]) -> pa.Array:
    """A number for each row of `table`, the same for rows equal in each of `names`, a null equal to
    a null. The numbers are in the order of the rows by `names`, one column after another.

    A row's number has its number in each column as a digit, so that no table of the rows is
    kept."""
    codes, most = _repeated(0, table.num_rows), 1
    if not table.num_rows:
        return codes
    for name in names:
        column = table.column(name).combine_chunks()
        if column.null_count == len(column):
            continue
        if isinstance(column, pa.DictionaryArray):
            # A null comes first, as no text does.
            numbers = array_kernel("fill_null", column.indices, -1)
            numbers = array_kernel("add", numbers.cast(pa.int64()), 1)
            size = len(column.dictionary) + 1
        else:
            ends = scalar_kernel("min_max", column).as_py()
            numbers = array_kernel("subtract", column.cast(pa.int64()), ends["min"])
            size = ends["max"] - ends["min"] + 1
        if most * size > _MOST_CODES:
            each = _runs(codes)
            codes, most = each.each(_numbers(each.count)).cast(pa.int64()), each.count
        codes = array_kernel("add", array_kernel("multiply", codes, size), numbers.cast(pa.int64()))
        most *= size
    return codes


@dataclass(frozen=True, slots=True)
class _Runs:
    """Rows in order of a number, those with one number a run: `order` are the rows, `starts` says
    which of them start a run, and `count` is the number of runs."""

    order: pa.Array
    starts: pa.Array
    count: int

    def firsts(self) -> pa.Array:
        """The first row of each run."""
        return self.order.filter(self.starts)

    def lasts(self) -> pa.Array:
        """The last row of each run."""
        return self.order.filter(self._ends())

    def _ends(self) -> pa.Array:
        last = pa.array([True] if len(self.starts) else [], type=pa.bool_())
        return pa.concat_arrays([self.starts.slice(1), last])

    def sums(self, values: pa.ChunkedArray) -> pa.Array:
        """The sum of `values`, one a row, over each run."""
        ordered = values.combine_chunks().take(self.order)
        ends = array_kernel("cumulative_sum", ordered).filter(self._ends())
        before = pa.concat_arrays(
            [_repeated(0, min(1, len(ends))), ends.slice(0, max(0, len(ends) - 1))]
        )
        return array_kernel("subtract", ends, before)

    def each(self, values: pa.Array) -> pa.Array:
        """For each row, the one of `values`, one a run, of its run."""
        run = array_kernel("cumulative_sum", self.starts.cast(pa.int32()))
        run = array_kernel("subtract", run, pa.scalar(1, pa.int32()))
        return values.take(run).take(array_kernel("inverse_permutation", self.order))


def _runs(codes: pa.Array, *, then: pa.Array | pa.ChunkedArray | None = None) -> _Runs:
    """The rows by their number in `codes`, those of one run in order of `then`, or as they are."""
    if then is None:
        order = array_kernel("sort_indices", codes)
    else:
        rows = pa.table({_CODE: codes, _SIDE: then})
        keys = [(_CODE, "ascending"), (_SIDE, "ascending")]
        order = array_kernel("sort_indices", rows, sort_keys=keys)
    order = order.cast(pa.int32())
    ordered = codes.take(order)
    first = pa.array([True] if len(codes) else [], type=pa.bool_())
    later = array_kernel("not_equal", ordered.slice(1), ordered.slice(0, max(0, len(ordered) - 1)))
    starts = pa.concat_arrays([first, later])
    return _Runs(order=order, starts=starts, count=scalar_kernel("sum", starts).as_py() or 0)


def _among(column: pa.ChunkedArray, values: Collection[str | None]) -> pa.Array:
    """Whether each cell of `column`, a `_numbered` one, is among `values`."""
    whole = column.combine_chunks()
    assert isinstance(whole, pa.DictionaryArray)
    chosen = pa.array([value in values for value in whole.dictionary.to_pylist()], pa.bool_())
    return array_kernel("fill_null", chosen.take(whole.indices), None in values)


def _numbers(count: int) -> pa.Array:
    return pa.array(range(count), type=pa.int32())


def _repeated(number: int, count: int) -> pa.Array:
    return pa.repeat(pa.scalar(number, pa.int64()), count)
