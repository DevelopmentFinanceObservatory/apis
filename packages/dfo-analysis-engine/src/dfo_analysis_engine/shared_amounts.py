"""Which amounts two values of one sum both count.

Two values share an amount when some amount of the one and some amount of the other, both counted
or both taken away, have a variable in common, periods that meet, roles whose places or parties
overlap (`Memberships`), and equal cells on every other dimension, where a reporter one of them
does not name may be the other's. An amount one value counts and another takes away leaves nothing,
so World less Kenya, plus Kenya, is World, while World less Kenya, plus Nigeria, counts Nigeria
twice. Two values that count exactly the same amounts share none: a definition that adds a figure
to itself asks for twice the figure. What is found changes no figure and refuses none.

The amounts are compared as whole numbers (`run.row_codes`), and most sums end there: two amounts
that differ on a dimension other than their variable, period, places, parties and reporter share
nothing, so where all do nothing is asked of the memberships. What remains is read an amount at a time, up to
`_MOST_STEPS` of them, over the first `_MOST_PAIRS` overlaps of each column.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    parse_time_period,
)

from dfo_analysis_engine.engine.memberships import (
    CountedRows,
    CountedTwice,
    Memberships,
    PlacesNotTold,
    VariablesRead,
    overlap_doubt,
)
from dfo_analysis_engine.engine.party_overlaps import PartyCells, party_overlaps
from dfo_analysis_engine.place_type import PARTY_ROLES, PLACE_ROLE, TOTAL_KIND
from dfo_analysis_engine.row_codes import combined, dense, row_numbers, text_codes

PROVENANCE = "provenance"

_MOST_STEPS = 1_000_000
"""The most amounts one search compares one at a time, about a second's work. A search that needs
more has not shown that nothing is counted twice, and says that it could not be checked."""

_MOST_PAIRS = 100_000
"""The most overlaps a search takes of one column, a group of places not told apart counting its
size. A search that meets more finds what it can of those it has, and else says that it could not
be checked."""

_ROWS_AHEAD = 20_000

_CELL, _SIDE, _TAKEN, _PART, _ALIKE = "cell", "side", "taken", "part", "alike"


@dataclass(frozen=True, kw_only=True)
class Added:
    """Amounts a sum adds: for each of `counted`, the value of the result it is added to
    (`cells`), and the value read that counts it (`sides`)."""

    counted: CountedRows
    cells: pa.Array
    sides: pa.Array


@dataclass(frozen=True, slots=True)
class _Beside:
    """A value that overlaps another of its column: the `member` both include, `None` where none
    is known, and the one of the two that `member` was in for some years only. `doubt` is that of
    a place or a party (`overlap_doubt`), and 0 for the rest. With `named` false a finding names
    neither."""

    member: str | None = None
    in_some_years: str | None = None
    doubt: int = 0
    named: bool = True


@dataclass(frozen=True, kw_only=True)
class _Partners:
    """The codes that overlap each code of a column: the `pairs` that do, and in `not_told` the
    groups of codes that a code may overlap. A group is held once, however many codes it has."""

    pairs: Mapping[int, Mapping[int, _Beside]]
    not_told: Mapping[int, Sequence[tuple[frozenset[int], _Beside]]]

    def beside(self, code: int, other: int) -> _Beside | None:
        found = self.pairs.get(code, {}).get(other)
        if found is not None:
            return found
        return next((why for held, why in self.not_told.get(code, ()) if other in held), None)

    def count(self, code: int) -> int:
        return len(self.pairs.get(code, ())) + sum(
            len(held) for held, _ in self.not_told.get(code, ())
        )

    def of(self, code: int) -> Iterator[int]:
        yield from self.pairs.get(code, ())
        for held, _ in self.not_told.get(code, ()):
            yield from held

    def doubts(self) -> set[int]:
        found = {beside.doubt for held in self.pairs.values() for beside in held.values()}
        return found | {why.doubt for held in self.not_told.values() for _, why in held}

    def as_sure(self, doubt: int) -> _Partners:
        """The overlaps of no more than `doubt`."""
        return _Partners(
            pairs={
                code: {other: beside for other, beside in held.items() if beside.doubt <= doubt}
                for code, held in self.pairs.items()
            },
            not_told={
                code: [(others, why) for others, why in held if why.doubt <= doubt]
                for code, held in self.not_told.items()
            },
        )

    def components(self, size: int) -> pa.Array:
        """A number for each code below `size`, one number for those that overlap, directly or
        through others."""
        joined = _Joined()
        for code, held in self.pairs.items():
            for other in held:
                joined.join(code, other)
        met: set[frozenset[int]] = set()
        for code, groups in self.not_told.items():
            for held, _ in groups:
                joined.join(code, next(iter(held)))
                if held not in met:
                    met.add(held)
                    for other in held:
                        joined.join(code, other)
        return joined.numbers(size)


@dataclass(frozen=True, kw_only=True)
class _Search:
    """Some amounts and what their codes stand for. `codes` has a row for each amount: its cell,
    side, whether it is taken away or counted in part, and a code for each of `names`, the columns
    compared. `texts` has the text of each code, from 1, and 0 is a cell with none."""

    codes: pa.Table
    names: tuple[str, ...]
    texts: Mapping[str, pa.Array]

    def of(self, mask: pa.Array) -> _Search:
        return replace(self, codes=self.codes.filter(mask))

    def with_column(self, name: str, column: pa.Array) -> _Search:
        at = self.codes.column_names.index(name)
        return replace(self, codes=self.codes.set_column(at, name, column))

    def column(self, name: str) -> pa.Array:
        return self.codes.column(name).combine_chunks()

    def key(self, *names: str, instead: Mapping[str, pa.Array] | None = None) -> pa.Array:
        """One code for the cells of `names`, with the columns of `instead` in place of theirs."""
        parts = []
        for name in names:
            held = (instead or {}).get(name)
            column = self.column(name) if held is None else held
            parts.append(([column], (scalar_kernel("max", column).as_py() or 0) + 1))
        return combined(parts, counts=(self.codes.num_rows,))[0]

    def text(self, name: str, code: int) -> str | None:
        return self.texts[name][code - 1].as_py() if code else None

    def held(self, name: str) -> dict[str, int]:
        """The code of each text of the column `name`, in the order of the texts."""
        found = cast("list[int]", self.column(name).unique().to_pylist())
        return dict(sorted((cast("str", self.text(name, code)), code) for code in found if code))


def shared_amount(added: Sequence[Added], *, memberships: Memberships) -> CountedTwice | None:
    """What two values of one cell of `added` both count, the surest found, or `None` where no two
    share any."""
    search = _coded(added)
    several = _on_several(search.column(_CELL), search.column(_SIDE))
    search = search.of(several)
    if not search.codes.num_rows:
        return None
    families = _families(search, variables=memberships.variables)
    search = _of_families(_settled(search), families)
    if not search.codes.num_rows:
        return None
    return _surest(search, memberships=memberships)


def _coded(added: Sequence[Added]) -> _Search:
    names = list(dict.fromkeys(name for each in added for name in each.counted.source.column_names))
    parts: list[dict[str, pa.Array]] = [
        {
            _CELL: each.cells,
            _SIDE: each.sides,
            _TAKEN: _flag(each.counted.taken, len(each.cells)),
            _PART: _flag(each.counted.in_part, len(each.cells)),
        }
        for each in added
    ]
    texts: dict[str, pa.Array] = {}
    for name in names:
        having = [each for each in added if name in each.counted.source.column_names]
        codes, texts[name] = text_codes([each.counted.source.column(name) for each in having])
        held = {id(each): code for each, code in zip(having, codes, strict=True)}
        for each, part in zip(added, parts, strict=True):
            code = held.get(id(each))
            part[name] = (
                _flag(False, len(each.cells)) if code is None else code.take(each.counted.rows)
            )
    schema = pa.schema([(name, pa.int32()) for name in (_CELL, _SIDE, _TAKEN, _PART, *names)])
    return _Search(
        codes=pa.concat_tables([pa.table(part).cast(schema) for part in parts])
        if parts
        else schema.empty_table(),
        names=tuple(name for name in names if name != PROVENANCE),
        texts=texts,
    )


def _flag(on: bool, count: int) -> pa.Array:
    return pa.repeat(pa.scalar(int(on), pa.int32()), count)


def _on_several(codes: pa.Array, sides: pa.Array) -> pa.Array:
    """Whether each of `codes` is one that two or more of the `sides` beside it have."""
    held = pa.table({"code": codes, "side": sides}).group_by("code")
    ends = held.aggregate([("side", "min"), ("side", "max")])
    several = array_kernel(
        "not_equal",
        ends.column("side_min").combine_chunks(),
        ends.column("side_max").combine_chunks(),
    )
    return array_kernel(
        "is_in", codes, value_set=ends.column("code").combine_chunks().filter(several)
    )


def _families(search: _Search, *, variables: VariablesRead) -> pa.Array:
    """The family of each code of `stat_var`: a number that two cells have when they add up a
    variable in common, directly or through another cell."""
    held = search.held(STAT_VAR_COLUMN)
    joined = _Joined()
    holders: dict[str, int] = {}
    for value, code in held.items():
        for variable in variables(value):
            joined.join(holders.setdefault(variable, code), code)
    return joined.numbers(len(search.texts[STAT_VAR_COLUMN]) + 1)


def _settled(search: _Search) -> _Search:
    """`search` without each amount counted that one the same taken away in its cell leaves nothing
    of, and without the one taken away. The two are both counted in full or both in part."""
    if not scalar_kernel("any", array_kernel("equal", search.column(_TAKEN), 1)).as_py():
        return search
    taken = array_kernel("equal", search.column(_TAKEN), 1)
    counted = array_kernel("invert", taken)
    same = search.key(_CELL, _PART, *search.names)
    # The first of several counted meets the first of several taken away, and so on.
    ordinal = _ordinals(search.key(_TAKEN, _PART, _CELL, *search.names))
    each = combined(
        [([dense(same)[0]], len(same) + 1), ([ordinal], len(same) + 1)], counts=(len(same),)
    )[0]
    gone = array_kernel(
        "or_",
        array_kernel("and_", counted, array_kernel("is_in", each, value_set=each.filter(taken))),
        array_kernel("and_", taken, array_kernel("is_in", each, value_set=each.filter(counted))),
    )
    return search.of(array_kernel("invert", gone))


def _ordinals(codes: pa.Array) -> pa.Array:
    """How many of `codes` before each are its equal."""
    order = array_kernel("sort_indices", codes)
    held = codes.take(order)
    numbers = row_numbers(len(codes))
    # In order, the first of each code is where the sorted codes first have it.
    within = array_kernel("subtract", numbers, array_kernel("index_in", held, value_set=held))
    return within.take(array_kernel("sort_indices", order)).cast(pa.int32())


def _of_families(search: _Search, families: pa.Array) -> _Search:
    """`search` by cell and family of variables in place of the cell alone, less the amounts of
    one value alone. A role or dimension that only some of the amounts there state is left out of
    them, but for the reporter."""
    if not search.codes.num_rows:
        return search
    family = families.take(search.column(STAT_VAR_COLUMN))
    groups = dense(search.key(_CELL, STAT_VAR_COLUMN, instead={STAT_VAR_COLUMN: family}))[0]
    several = _on_several(groups, search.column(_SIDE))
    search = search.with_column(_CELL, groups).of(several)
    groups = search.column(_CELL)
    for name in search.names:
        held = search.column(name)
        stated = array_kernel("not_equal", held, 0)
        lacking = groups.filter(array_kernel("invert", stated)).unique()
        if (
            name != REPORTING_ORGANISATION_COLUMN
            and len(lacking)
            and scalar_kernel("any", stated).as_py()
        ):
            partly = array_kernel("is_in", groups, value_set=lacking)
            search = search.with_column(
                name, array_kernel("if_else", partly, pa.scalar(0, pa.int32()), held)
            )
    return search


def _surest(search: _Search, *, memberships: Memberships) -> CountedTwice | None:
    """The surest amount that two sides of a cell share: first by the overlaps known, then by those
    of some years only, then by those not known."""
    names = [name for name in search.names if _can_overlap(name)]
    near = _alike(search, [name for name in search.names if name not in names])
    if not near.codes.num_rows:
        return None
    read = {name: _partners(near, name, memberships=memberships) for name in names}
    whole = True
    doubts = {doubt for held, _ in read.values() for doubt in held.doubts()}
    kinds: pa.Array | None = None
    for doubt in sorted({0, *doubts}):
        sure = {name: held.as_sure(doubt) for name, (held, _) in read.items()}
        groups = {name: sure[name].components(len(search.texts[name]) + 1) for name in names}
        found = _alike(search, search.names, groups=groups)
        if not found.codes.num_rows:
            continue
        if kinds is None:
            kinds = _kinds(search)
            search = search.with_column(_SIDE, kinds)
            found = _alike(search, search.names, groups=groups)
        shared, read_all = _first_shared(found, names, sure)
        if shared is not None:
            return shared
        whole = whole and read_all
    if whole and not all(read_all for _, read_all in read.values()):
        # Any two values of a column whose overlaps were not all read may overlap.
        groups = {
            name: held.components(size) if read_all else pa.repeat(pa.scalar(0, pa.int32()), size)
            for name, (held, read_all) in read.items()
            for size in (len(search.texts[name]) + 1,)
        }
        whole = not _alike(search, search.names, groups=groups).codes.num_rows
    return None if whole else CountedTwice()


def _can_overlap(name: str) -> bool:
    return (
        name in (PLACE_ROLE, TIME_PERIOD_COLUMN, STAT_VAR_COLUMN, REPORTING_ORGANISATION_COLUMN)
        or name in PARTY_ROLES
    )


def _alike(
    search: _Search, names: Sequence[str], *, groups: Mapping[str, pa.Array] | None = None
) -> _Search:
    """The amounts of `search` that one of another side is equal to on each of `names`, where
    `groups` has a number for each code of some of them. Those equal have one `_ALIKE` code."""
    instead = {name: held.take(search.column(name)) for name, held in (groups or {}).items()}
    alike = search.key(_CELL, _TAKEN, *names, instead=instead)
    codes = search.codes.append_column(_ALIKE, alike)
    return replace(search, codes=codes.filter(_on_several(alike, search.column(_SIDE))))


def _kinds(search: _Search) -> pa.Array:
    """A number for the side of each amount, one number for the sides of a cell that have exactly
    the same amounts."""
    sides = dense(search.key(_CELL, _SIDE))[0]
    amounts = dense(search.key(_TAKEN, *search.names))[0]
    each = pa.table({"side": sides, "amount": amounts}).group_by(["side", "amount"]).aggregate([])
    # A set is told by its size and two sums of its members' scrambled numbers.
    number = each.column("amount").combine_chunks().cast(pa.uint64())
    each = each.append_column("one", _scrambled(number, 0x9E3779B97F4A7C15))
    each = each.append_column("two", _scrambled(number, 0xC2B2AE3D27D4EB4F))
    sets = each.group_by("side").aggregate([("amount", "count"), ("one", "sum"), ("two", "sum")])
    told = [
        dense(sets.column(name).combine_chunks()) for name in ("amount_count", "one_sum", "two_sum")
    ]
    kind = dense(combined([([codes], above) for codes, above in told], counts=(len(sets),))[0])[0]
    return kind.take(
        array_kernel("index_in", sides, value_set=sets.column("side").combine_chunks())
    )


def _scrambled(numbers: pa.Array, factor: int) -> pa.Array:
    """`numbers` spread over the 64-bit range, as SplitMix64 does."""
    mixed = array_kernel(
        "multiply",
        array_kernel("add", numbers, pa.scalar(1, pa.uint64())),
        pa.scalar(factor, pa.uint64()),
    )
    for shift, by in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        mixed = array_kernel(
            "bit_wise_xor", mixed, array_kernel("shift_right", mixed, pa.scalar(shift, pa.uint64()))
        )
        mixed = array_kernel("multiply", mixed, pa.scalar(by, pa.uint64()))
    return array_kernel(
        "bit_wise_xor", mixed, array_kernel("shift_right", mixed, pa.scalar(31, pa.uint64()))
    )


type _Key = tuple[int, ...]
"""The codes of an amount in the columns that can overlap."""


def _first_shared(
    search: _Search, names: Sequence[str], partners: Mapping[str, _Partners]
) -> tuple[CountedTwice | None, bool]:
    """The first amount two sides of `search` share by `partners`, and whether every amount it had
    to compare was compared (`_MOST_STEPS`)."""
    columns = [partners[name] for name in names]
    steps = 0
    for holders in _groups(search, names):
        steps += len(holders)
        for key, sides in holders.items():
            each = list(zip(key, columns, strict=True))
            size = prod(1 + held.count(code) for code, held in each)
            others: Iterable[_Key]
            if size > len(holders):
                size = len(holders)
                others = (other for other in holders if _all_beside(key, other, columns))
            else:
                others = product(*((code, *held.of(code)) for code, held in each))
            steps += size
            if steps > _MOST_STEPS:
                return None, False
            for other in others:
                if other not in holders or len(sides | holders[other]) < 2:
                    continue
                if (found := _described(search, names, key, other, columns)) is not None:
                    return found, True
    return None, True


def _all_beside(key: _Key, other: _Key, partners: Sequence[_Partners]) -> bool:
    return all(
        code == beside or held.beside(code, beside) is not None
        for code, beside, held in zip(key, other, partners, strict=True)
    )


def _groups(search: _Search, names: Sequence[str]) -> Iterator[dict[_Key, set[int]]]:
    """The amounts of `search` with one `_ALIKE` code, each with the sides that count it, a code at
    a time. Few rows are read ahead of the group that is asked for."""
    rows = search.codes.select([_ALIKE, _SIDE, *names]).sort_by(_ALIKE)
    group: dict[_Key, set[int]] = {}
    last: int | None = None
    for batch in rows.to_batches(max_chunksize=_ROWS_AHEAD):
        for alike, side, *key in zip(
            *(column.to_pylist() for column in batch.columns), strict=True
        ):
            if alike != last and group:
                yield group
                group = {}
            last = alike
            group.setdefault(tuple(key), set()).add(side)
    if group:
        yield group


def _described(
    search: _Search,
    names: Sequence[str],
    key: _Key,
    other: _Key,
    partners: Sequence[_Partners],
) -> CountedTwice | None:
    """The two amounts by a role they differ on, or by the first they have. `None` where they
    differ on no role and are of two variables, which is no overlap of places or parties."""
    roles = [
        index
        for index, name in enumerate(names)
        if (name == PLACE_ROLE or name in PARTY_ROLES) and key[index]
    ]
    at = names.index(TIME_PERIOD_COLUMN)
    period = search.text(names[at], key[at]) or ""
    differing = [index for index in roles if key[index] != other[index]]
    if not differing:
        variable = names.index(STAT_VAR_COLUMN) if STAT_VAR_COLUMN in names else None
        if not roles or (variable is not None and key[variable] != other[variable]):
            return None
        ref = search.text(names[roles[0]], key[roles[0]]) or ""
        return CountedTwice(refs=(ref, ref), member=ref, period=period)
    # The two share an amount only where they overlap on every role, so the least sure role decides.
    found = [
        (index, beside)
        for index in differing
        if (beside := partners[index].beside(key[index], other[index])) is not None
    ]
    index, beside = max(found, key=lambda each: each[1].doubt)
    if not beside.named:
        return CountedTwice()
    one, two = sorted(search.text(names[index], code) or "" for code in (key[index], other[index]))
    return CountedTwice(
        refs=(one, two), member=beside.member, in_some_years=beside.in_some_years, period=period
    )


def _partners(search: _Search, name: str, *, memberships: Memberships) -> tuple[_Partners, bool]:
    """The other values of the column `name` that overlap each of its values, and whether all were
    read (`_MOST_PAIRS`)."""
    held = search.held(name)
    pairs: dict[int, dict[int, _Beside]] = {}
    not_told: dict[int, list[tuple[frozenset[int], _Beside]]] = {}
    partners = _Partners(pairs=pairs, not_told=not_told)
    if name == REPORTING_ORGANISATION_COLUMN:
        # An amount that names no reporter may be any reporter's.
        if held and scalar_kernel("any", array_kernel("equal", search.column(name), 0)).as_py():
            pairs[0] = dict.fromkeys(held.values(), _Beside())
            pairs.update({code: {0: _Beside()} for code in held.values()})
        return partners, True
    if len(held) < 2:
        return partners, True
    taken = 0
    for found in _overlaps(search, name, list(held), memberships=memberships):
        if isinstance(found, PlacesNotTold):
            taken += len(found.ones) + len(found.others)
            if taken > _MOST_PAIRS:
                return partners, False
            why = _Beside(doubt=overlap_doubt(None, None), named=found.named)
            ones, others = (
                frozenset(held[ref] for ref in refs) for refs in (found.ones, found.others)
            )
            for codes, beside in ((ones, others), (others, ones)):
                for code in codes:
                    not_told.setdefault(code, []).append((beside, why))
            continue
        taken += 1
        if taken > _MOST_PAIRS:
            return partners, False
        one, other, beside = found
        pairs.setdefault(held[one], {})[held[other]] = beside
        pairs.setdefault(held[other], {})[held[one]] = beside
    return partners, True


def _overlaps(
    search: _Search, name: str, values: Sequence[str], *, memberships: Memberships
) -> Iterator[tuple[str, str, _Beside] | PlacesNotTold]:
    """The overlaps among `values` of the column `name`, read one at a time."""
    if name == PLACE_ROLE:
        for found in memberships.places(values):
            yield (
                found
                if isinstance(found, PlacesNotTold)
                else (*found.places, _Beside(found.shared, found.in_some_years, found.doubt))
            )
    elif name in PARTY_ROLES:
        parties = _parties(search, name, memberships=memberships)
        for one, other, shared in party_overlaps(parties, members=memberships.parties):
            yield one, other, _Beside(shared, None, overlap_doubt(shared, None))
    elif name == TIME_PERIOD_COLUMN:
        for one, other in _periods_that_meet(values):
            yield one, other, _Beside()
    else:
        for one, other in _variables_that_meet(values, variables=memberships.variables):
            yield one, other, _Beside()


class _Joined:
    """Codes joined into sets."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}

    def join(self, one: int, other: int) -> None:
        first, second = sorted((self._first(one), self._first(other)))
        if first != second:
            self._parent[second] = first

    def numbers(self, size: int) -> pa.Array:
        """The least code of the set of each code below `size`."""
        return pa.array([self._first(code) for code in range(size)], type=pa.int32())

    def _first(self, code: int) -> int:
        while (above := self._parent.get(code, code)) != code:
            self._parent[code] = self._parent.get(above, above)
            code = above
        return code


def _variables_that_meet(
    values: Sequence[str], *, variables: VariablesRead
) -> Iterator[tuple[str, str]]:
    """Every two of the `stat_var` cells `values` that add up a variable in common, once for each
    they have in common."""
    holders: dict[str, list[str]] = {}
    for value in values:
        for variable in variables(value):
            for holder in holders.setdefault(variable, []):
                yield holder, value
            holders[variable].append(value)


def _periods_that_meet(periods: Sequence[str]) -> Iterator[tuple[str, str]]:
    """Every two of `periods` with a day in common, none where all are points of one length. The
    periods are read by their start, each beside those before it that have not ended."""
    if len({len(period) for period in periods}) == 1 and not any("/" in each for each in periods):
        return
    parsed = sorted(
        ((parse_time_period(period), period) for period in periods), key=lambda each: each[0].start
    )
    running: list[tuple[str, str]] = []
    for time, period in parsed:
        running = [(end, other) for end, other in running if end >= time.start]
        for _, other in running:
            yield other, period
        running.append((f"{time.end}{_AFTER_ITS_MONTHS}", period))


_AFTER_ITS_MONTHS = "~"
"""Sorts a period's end after every month and day of it: 2020 ends after 2020-12-31 starts."""


def _parties(search: _Search, role: str, *, memberships: Memberships) -> dict[str, PartyCells]:
    """What is known of each party of `role`. One that is a total in any row is a total, and one
    with several classes has none."""
    columns = [role, TIME_PERIOD_COLUMN]
    if PROVENANCE in search.codes.column_names:
        columns.append(PROVENANCE)
    rows = search.codes.select(columns).group_by(columns).aggregate([])
    described: dict[str, set[PartyCells]] = {}
    for codes in zip(*(rows.column(name).to_pylist() for name in columns), strict=True):
        ref, period, *provenance = (
            search.text(name, code) for name, code in zip(columns, codes, strict=True)
        )
        if ref is not None:
            described.setdefault(ref, set()).add(
                memberships.party(role, ref, period or "", provenance[0] if provenance else None)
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
