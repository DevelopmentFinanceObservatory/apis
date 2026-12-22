"""What each value of a result adds up, and the refusal of a sum that would count an amount twice.

A sum over places or parties leaves a frame that does not name them. A later step that adds two
such values, such as a sum for Kenya and a sum for the World, reads two rows with nothing to say
that the one includes the other. So a step states, beside its rows, the amounts each value counts
(`kernel.memberships.Amounts`): the rows of the roots under it, each by its variable, period,
roles and other dimensions (`amount_columns`).

- A `filter`, a `rank` and a `growth` keep each row's amounts, as does a `join` those of both
  sides.
- An `aggregate`, a `share_of` and a `quotient_of` give a value the amounts of the rows summed
  into it, a share those of its numerator.
- A `sum_of` gives a value the amounts of both sides.
- A `compare` gives a difference the amounts of both sides, those of the side it subtracts as
  taken away.

An amount is counted in full, by its change, as a growth's difference counts it, or in part, as a
mean or a share does, and any of these may be taken away. An amount taken away and the same amount
counted the same way, in full or by its change, leave nothing, so World less Kenya, plus Kenya, is
World. World less Kenya, plus Nigeria, still counts Nigeria twice.

A frame whose rows still name their own cells states none, since each row is one amount. A root
whose rows are sums of its own, under a variable no other root has, states the rows they were
summed from (`Amounts.own`).

Two values share an amount when some amount of the one and some amount of the other, both counted
or both taken away, have one variable, periods that meet, roles whose places or parties overlap
(`Memberships`), and equal cells on every other dimension, where a reporter one of them does not
name may be the other's. `refuse_shared` refuses to add them, except a `sum_of` of one frame and
itself (`Input.content_version`): a definition that adds a figure to itself asks for twice the
figure, and one that adds two inputs with the same amounts does not.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, product
from math import prod
from typing import cast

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
# How a value counts an amount: in full, in part (`_PART`) or by its change (`_CHANGE`), and
# whether it is taken away (`_TAKEN`). An absent column or cell is an amount counted in full.
_COUNTED = "amounts.counted"
_FULL, _PART, _TAKEN, _CHANGE = 0, 1, 2, 4

NOT_KNOWN = Amounts(cells=None)


@dataclass(frozen=True, kw_only=True)
class Feed:
    """Rows a step reads: the `rows` it uses of `frame`, whose values add up `amounts`, and the
    column of `rows` that each column of the result in `on` was read from. `taken` says that the
    step subtracts them, `in_part` that a value is no plain sum of them, and `change` that it is
    the difference between two periods of them."""

    frame: Frame
    amounts: Amounts | None
    rows: pa.Table
    on: Mapping[str, str]
    taken: bool = False
    in_part: bool = False
    change: bool = False


@dataclass(frozen=True, kw_only=True)
class _Member:
    """A member of two refs that overlap, `None` where none is known, and the one of the two it
    was in only in some years."""

    ref: str | None
    in_some_years: str | None = None


type _Partners = Mapping[str | None, Mapping[str | None, _Member]]
"""The values that overlap each value of a column, each with a member of both. `None` is a cell with
no value, which only a reporter's can overlap another."""


@dataclass(frozen=True, kw_only=True)
class _Shared:
    """Two amounts a sum would count twice: the refs that overlap on one role, a member of both,
    and the period."""

    refs: tuple[str, str]
    member: _Member
    period: str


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
    return Amounts(cells=_settled(_distinct_rows(parts)))


def _counted(cells: pa.Table, feed: Feed) -> pa.Table:
    """`cells`, amounts of the rows of `feed`, as the step's result counts them."""
    if not (feed.taken or feed.in_part or feed.change):
        return cells
    counted = _how_counted(cells)
    if marks := _PART * feed.in_part | _CHANGE * feed.change:
        counted = array_kernel("bit_wise_or", counted, pa.scalar(marks, pa.int8()))
    if feed.taken:
        counted = array_kernel("bit_wise_xor", counted, pa.scalar(_TAKEN, pa.int8()))
    if _COUNTED in cells.column_names:
        cells = cells.drop([_COUNTED])
    return cells.append_column(_COUNTED, counted)


def _how_counted(cells: pa.Table) -> pa.Array:
    if _COUNTED not in cells.column_names:
        return pa.repeat(pa.scalar(_FULL, pa.int8()), cells.num_rows)
    return array_kernel("fill_null", cells.column(_COUNTED).combine_chunks(), _FULL)


def _settled(cells: pa.Table) -> pa.Table:
    """`cells` without each amount that is taken away and counted the same way, in full or by its
    change, once for each time it is taken away."""
    if _COUNTED not in cells.column_names:
        return cells
    counted = cast("list[int]", _how_counted(cells).to_pylist())
    if not any(how & _TAKEN for how in counted) or all(how & _TAKEN for how in counted):
        return cells
    keys = [
        name for name in cells.column_names if name not in (_COUNTED, _PROVENANCE, _SIDE, _CODE)
    ]
    codes = cast("list[int]", group_codes(cells, keys).codes.to_pylist())
    added: dict[tuple[int, int], list[int]] = {}
    for row, (code, how) in enumerate(zip(codes, counted, strict=True)):
        if not how & (_TAKEN | _PART):
            added.setdefault((code, how), []).append(row)
    gone: set[int] = set()
    for row, (code, how) in enumerate(zip(codes, counted, strict=True)):
        if how & _TAKEN and (same := added.get((code, how & ~_TAKEN))):
            gone.update((row, same.pop()))
    return cells.filter(pa.array([row not in gone for row in range(cells.num_rows)]))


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


def refuse_sum_of(
    result: pa.Table, left: Feed, right: Feed, *, one_frame: bool, memberships: Memberships
) -> None:
    """Refuse a `sum_of` that adds two values of `left` and `right` that share an amount.
    `one_frame` says that both sides are one frame, so a value may be added to itself.

    Raises:
        AnalysisRefused: `place_levels_mixed`.
    """
    sides: list[pa.Table] = []
    for number, feed in enumerate((left, right)):
        amounts = fed(result, [feed], most=memberships.most_amounts)
        if amounts.cells is None:
            raise AnalysisRefused(Refusal.amounts_not_known())
        cells = amounts.cells.rename_columns(
            [_CELL if name == _ROW else name for name in amounts.cells.column_names]
        )
        sides.append(cells.append_column(_SIDE, _repeated(number, cells.num_rows)))
    refuse_shared(_together(sides), memberships=memberships, may_repeat=one_frame)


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


def refuse_shared(cells: pa.Table, *, memberships: Memberships, may_repeat: bool = False) -> None:
    """Refuse where two values of one cell of `cells` share an amount. With `may_repeat`, two
    that count exactly the same amounts share none.

    Raises:
        AnalysisRefused: `place_levels_mixed`, naming the two and what they share.
    """
    groups = group_codes(cells, [_CELL, STAT_VAR_COLUMN]) if cells.num_rows else None
    if groups is None:
        return
    # Most sums add values of different variables, or one value a cell, and end here.
    cells = cells.append_column(_CODE, groups.codes).filter(_on_several(groups.codes, cells))
    cells = _settled(cells)
    if not cells.num_rows:
        return
    bits = array_kernel("bit_wise_and", _how_counted(cells), pa.scalar(_TAKEN, pa.int8()))
    taken = array_kernel("equal", bits, pa.scalar(_TAKEN, pa.int8()))
    for alike in (array_kernel("invert", taken), taken):
        _refuse_overlaps(cells.filter(alike), memberships=memberships, may_repeat=may_repeat)


def _refuse_overlaps(cells: pa.Table, *, memberships: Memberships, may_repeat: bool) -> None:
    """`refuse_shared` over `cells` all counted, or all taken away, those of a sum's cell and
    variable under one `_CODE`."""
    if not cells.num_rows:
        return
    cells = cells.filter(_on_several(cells.column(_CODE).combine_chunks(), cells))
    if not cells.num_rows:
        return
    names = [
        name
        for name in cells.column_names
        if name not in (_CELL, _SIDE, _CODE, _COUNTED, STAT_VAR_COLUMN, _PROVENANCE)
    ]
    partners = {
        name: found for name in names if (found := _partners(cells, name, memberships=memberships))
    }
    # An amount no other can overlap, and that one value alone has, is shared with none. It says
    # only that its value has amounts no other value has.
    alone: set[tuple[int, int]] = set()
    if not any(
        cells.column(name).null_count for name in names if name != REPORTING_ORGANISATION_COLUMN
    ):
        near = _on_several(group_codes(cells, [_CODE, *names]).codes, cells)
        for name, beside in partners.items():
            values = pa.array(list(beside), type=pa.string())
            column = cells.column(name).combine_chunks()
            near = array_kernel("or", near, array_kernel("is_in", column, value_set=values))
        far = cells.filter(array_kernel("invert", near)).group_by([_CODE, _SIDE]).aggregate([])
        codes, sides = (cast("list[int]", far.column(name).to_pylist()) for name in (_CODE, _SIDE))
        alone.update(zip(codes, sides, strict=True))
        cells = cells.filter(near)
        if not cells.num_rows:
            return
    held: dict[int, dict[int, set[tuple[str | None, ...]]]] = {}
    columns = [cells.column(name).to_pylist() for name in names]
    for code, side, *key in zip(
        cells.column(_CODE).to_pylist(), cells.column(_SIDE).to_pylist(), *columns, strict=True
    ):
        held.setdefault(cast("int", code), {}).setdefault(cast("int", side), set()).add(tuple(key))
    for code in sorted(held):
        unlike = {side for side in held[code] if not may_repeat or (code, side) in alone}
        if (found := _first_shared(held[code], names, partners, unlike=unlike)) is not None:
            raise AnalysisRefused(
                Refusal.amounts_shared(
                    refs=found.refs,
                    member=found.member.ref,
                    period=found.period,
                    in_some_years=found.member.in_some_years,
                )
            )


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


def _first_shared(
    sides: Mapping[int, set[tuple[str | None, ...]]],
    names: Sequence[str],
    partners: Mapping[str, _Partners],
    *,
    unlike: Collection[int],
) -> _Shared | None:
    """The first two amounts that different `sides` share. Sides with the same amounts share
    none, but for those in `unlike`, which are each compared with every other. A role or dimension
    that only some of the amounts state is not compared."""
    every = set().union(*sides.values())
    stated = [
        index
        for index, name in enumerate(names)
        if name == REPORTING_ORGANISATION_COLUMN or len({key[index] is None for key in every}) == 1
    ]
    kinds: dict[tuple[frozenset[tuple[str | None, ...]], int | None], int] = {}
    holders: dict[tuple[str | None, ...], set[int]] = {}
    for side, amounts in sides.items():
        cut = frozenset(tuple(key[index] for index in stated) for key in amounts)
        kind = kinds.setdefault((cut, side if side in unlike else None), len(kinds))
        for key in cut:
            holders.setdefault(key, set()).add(kind)
    if len(kinds) < 2:
        return None
    columns = [partners.get(names[index], {}) for index in stated]
    for key in sorted(holders, key=lambda key: [cell or "" for cell in key]):
        options = [(cell, *beside.get(cell, ())) for cell, beside in zip(key, columns, strict=True)]
        candidates: Iterable[tuple[str | None, ...]] = (
            product(*options)
            if prod(map(len, options)) <= len(holders)
            else (
                other
                for other in holders
                if all(cell in option for cell, option in zip(other, options, strict=True))
            )
        )
        for other in candidates:
            if len(holders[key] | holders.get(other, set())) < 2 or other not in holders:
                continue
            return _described(key, other, [names[index] for index in stated], columns)
    return None


def _described(
    key: tuple[str | None, ...],
    other: tuple[str | None, ...],
    names: Sequence[str],
    partners: Sequence[_Partners],
) -> _Shared:
    """The two amounts by the first role they differ on, or the first they have."""
    roles = [
        index
        for index, name in enumerate(names)
        if name == PLACE_ROLE or (name in PARTY_ROLES and key[index] is not None)
    ]
    period = str(key[names.index(TIME_PERIOD_COLUMN)])
    for index in sorted(roles, key=lambda index: (key[index] == other[index], index)):
        one, two = str(key[index]), str(other[index])
        member = _Member(ref=one) if one == two else partners[index][one][two]
        return _Shared(refs=(one, two), member=member, period=period)
    return _Shared(refs=("", ""), member=_Member(ref=None), period=period)


def _partners(cells: pa.Table, name: str, *, memberships: Memberships) -> _Partners:
    """The other values of the column `name` that overlap each of its values, each with a member
    of both."""
    values = sorted(cast("list[str]", cells.column(name).unique().drop_null().to_pylist()))
    if name == REPORTING_ORGANISATION_COLUMN and cells.column(name).null_count:
        # An amount that names no reporter may be any reporter's.
        unnamed: dict[str | None, dict[str | None, _Member]] = {
            value: {None: _Member(ref=None)} for value in values
        }
        return {**unnamed, None: {value: _Member(ref=None) for value in values}} if values else {}
    if len(values) < 2:
        return {}
    pairs: Iterable[tuple[str, str, _Member]]
    if name == PLACE_ROLE:
        pairs = (
            (*found.places, _Member(ref=found.shared, in_some_years=found.in_some_years))
            for found in memberships.places(values)
        )
    elif name in PARTY_ROLES:
        parties = _parties(cells, name, memberships=memberships)
        pairs = (
            (one, other, _Member(ref=shared))
            for one, other, shared in party_overlaps(parties, members=memberships.parties)
        )
    elif name == TIME_PERIOD_COLUMN:
        pairs = ((one, other, _Member(ref=None)) for one, other in _periods_that_meet(values))
    else:
        return {}
    found: dict[str | None, dict[str | None, _Member]] = {}
    for one, other, shared in pairs:
        found.setdefault(one, {})[other] = shared
        found.setdefault(other, {})[one] = shared
    return found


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


def _distinct_rows(parts: Sequence[pa.Table]) -> pa.Table:
    together = _together(parts)
    return together.group_by(together.column_names).aggregate([])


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
