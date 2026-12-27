"""Which amounts a value of a result counts twice.

Two amounts added overlap when they have a variable in common, periods that meet, roles whose places
or parties overlap (`Memberships`), and equal cells on every other dimension, where a reporter one
of them does not name may be the other's. What is found changes no figure, and a caller may refuse
one for a finding that is certain (`CountedTwice.certain`) alone.

Two amounts of different variables overlap as well where the caller relates the two
(`Memberships.series`), which `SeriesCheck` compares apart from the rest. That a value counts them
twice is certain where the relation refuses, all else about the two is equal, nothing the value
takes away may be in both, and the two meet in a step that adds with no difference between them
(`CountedRows.difference`). Where one of those fails the finding is possible, and never silent:
what is left of a series beside another is not solved, and a difference may set two quantities
beside each other. So total aid less bilateral aid, less bilateral grants, is a possible finding,
as is all that is taken away twice.

One amount that two sums both have, equal on all it states, is as certain where the two sums are
added (`added_again`), as Kenya's debt is in that of Kenya and Nigeria plus that of Kenya. So is a
figure added to itself, as where a request names one dataset twice.

Two amounts of two donors are apart, but for money that one gives an organisation which passes it on
as its own (`SeriesRelated.gives`, `SeriesFacts.passes_on`). France's imputed multilateral aid and
the outflows of the World Bank may be the same money, and so may those of a group of donors and its
own bilateral aid, where the group has such an organisation. Some series count such money only
where the recipient is one of those organisations, or a total that has them (`SeriesRelated.core`,
`SeriesFacts.receives_core`): France's aid to all recipients has what it gave the World Bank, and so
may be the same money as the World Bank's aid to Kenya, or as France's imputed aid to Kenya. It is
not known how much of either is, so that finding is possible at most, whatever else is known of the
two series. Where the one donor is known to pay for what the other gives (`SeriesFacts.funds`), and
the two series to count it, the finding has no doubt (`CountedTwice.funded`). A donor known to give
the other nothing is none.

An agency and what it is a part of (`SeriesFacts.part_of`), such as the ministry above it or its
country, share nothing within one dataset, where each reports payments of its own. Another dataset
may count the agency's payments as those of its country, so there the two may overlap, and so may
the agency and a total with its country, in any dataset. No fact says how much they share, so that
finding is possible at most. Two agencies of one country are apart.

An amount added and the same taken away leave nothing: World less Kenya, plus Kenya, is World. Of
what else is taken away, only what overlaps both of two amounts can leave the two counted once.
Where something does, the two are a finding only with a witness: a country or a party that is in
both, or is one of them, and in nothing taken away (`Memberships.left_over`). So World less Kenya,
plus Nigeria, counts Nigeria twice, and World less Africa, plus Kenya, is no finding. Where further
amounts overlap the two, the witness may be in some of what is taken away, if the amounts added that
have it are two more than those taken away that may (`_TakenAway.counted`): World less Africa, plus
Eastern Africa, plus Kenya, counts Kenya twice. Nor is a sum
that takes away a part of what it counts twice, where no one country tells. Without
`Memberships.series`, a figure added to itself is no finding (`CountedRows.again`).

Two amounts taken away are compared by the same rule with the signs turned, but for one thing: a
value adds an amount once so that something can be taken from it. So the witness need be in only one
more of those taken away than of those added. World less Kenya, less Kenya, takes Kenya away twice,
and World plus Africa, less Kenya, less Kenya, does not.

A member that joined one of two groups after the period of the amounts, or in it, is in both in some
years only, and so is the overlap (`Memberships.shared_in`). Where something is taken away from the
two, such a member is no witness. Two periods that meet share the days from the later start on.

Two faults are no overlap of two amounts, and are found apart from the rest. A sum of the years of
money owed counts the same debt again, though no two of its amounts are of one period
(`years_added`). A share is no share where its whole does not have its part (`ShareCheck`).

The amounts are compared as whole numbers (`kernel.row_codes`), and most sums end
there: two amounts that differ on a dimension other than their variable, period, places, parties and
reporter share nothing, so where all do nothing is asked of the memberships. What remains is read an
amount at a time, up to `_MOST_STEPS` of them, over the first `_MOST_PAIRS` overlaps of each column,
until the time of the check is over (`Memberships.spent`). Two amounts that no period can show to be
counted twice, beside the same taken away, are compared in one period alone (`_Away.silent`).
"""

from __future__ import annotations

import functools
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cached_property
from itertools import chain, groupby, product
from math import prod
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    parse_time_period,
)

from dfo_analysis_engine.kernel.common import BREAKDOWN_PREFIX, breakdown_columns
from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    AtOneDate,
    Checked,
    CountedRows,
    CountedTwice,
    Cut,
    Memberships,
    PartOfNoWhole,
    PassesOn,
    Pays,
    PlacesNotTold,
    SeriesFacts,
    SeriesRelated,
    SeriesRelation,
    ShareFault,
    VariablesRead,
    overlap_doubt,
    surer_cut,
)
from dfo_analysis_engine.kernel.party_totals import PartOf, PartyCells, party_overlaps
from dfo_analysis_engine.kernel.row_codes import combined, dense, row_numbers, text_codes
from dfo_analysis_engine.vocabulary.place_type import (
    FLOW_ROLE_COLUMNS,
    PARTY_ROLES,
    PLACE_ROLE,
    TOTAL_KIND,
)

PROVENANCE = "provenance"

NOUGHT = "value is 0"
"""The column of `CountedRows.source` that says which of its amounts are 0, there where any is."""

_DONOR_ROLE = FLOW_ROLE_COLUMNS["origin"]
_RECIPIENT_ROLE = FLOW_ROLE_COLUMNS["destination"]

_MOST_STEPS = 1_000_000
"""The most amounts one search compares one at a time, about a second's work. A search that needs
more has not shown that nothing is counted twice, and says that it could not be checked."""

_MOST_PAIRS = 100_000
"""The most overlaps a search takes of one column, a group of places not told apart counting its
size. A search that meets more finds what it can of those it has, and else says that it could not
be checked."""

_MOST_WITNESSES = 300
"""The most countries or parties in both of two amounts that `_TakenAway.counted` counts, more than
there are countries."""

_ROWS_AHEAD = 20_000

_ROWS_WIDENED = 500_000
"""How many amounts of a part a check of shares widens at once, which bounds its memory."""

_MOST_WIDENED = 1_000_000
"""The most rows that `_ROWS_WIDENED` amounts are widened to, one for each series, place and party of
the whole that has the amount. Past it they are compared with the whole one pair at a time."""

_CELL, _SIDE, _TAKEN, _PART, _ALIKE = "cell", "side", "taken", "part", "alike"
_CHOSEN, _DOUBT, _AGAIN, _KIND, _OWN = "chosen", "doubt", "again", "kind", "own"
_DIFFERENCE, _AVERAGED, _NOUGHT = "difference", "averaged", "nought"
_MARKS = (_TAKEN, _PART, _CHOSEN, _DOUBT, _AGAIN, _DIFFERENCE, _AVERAGED)


@dataclass(frozen=True, kw_only=True)
class Added:
    """Amounts a sum adds: for each of `counted`, the value of the result it is added to
    (`cells`), and a number that two amounts to compare do not share (`sides`)."""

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
    side, its `_MARKS`, `_NOUGHT` where any amount is 0, and a code for each of `names`, the
    columns compared. `texts` has the text of each code, from 1, and 0 is a cell with none.
    `partly` are the columns that a cell of the code 0 may still state, each with the column of
    what it states (`_of_families`)."""

    codes: pa.Table
    names: tuple[str, ...]
    texts: Mapping[str, pa.Array]
    partly: Mapping[str, str] = field(default_factory=dict)
    _said: dict[tuple[str, int], str | None] = field(default_factory=dict)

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
        if (name, code) not in self._said:
            self._said[name, code] = self.texts[name][code - 1].as_py() if code else None
        return self._said[name, code]

    def held(self, name: str) -> dict[str, int]:
        """The code of each text of the column `name`, in the order of the texts."""
        found = cast("list[int]", self.column(name).unique().to_pylist())
        return dict(sorted((cast("str", self.text(name, code)), code) for code in found if code))


def shared_amount(
    added: Sequence[Added],
    *,
    memberships: Memberships,
    taken_away: bool = False,
    beside: SeriesCheck | None = None,
) -> Checked[CountedTwice]:
    """What a cell of `added` counts twice, the surest found. With `taken_away`, what it takes
    away twice. `beside` is the check of the same amounts by their series. An overlap that an
    amount of another series may take away could not be checked."""
    search = _coded(added, turned=taken_away)
    if beside is not None:
        search = _ranked(_noughts_once(search))
        search = replace(search, codes=search.codes.append_column(_OWN, search.column(_CELL)))
    several = _on_several(search.column(_CELL), search.column(_SIDE))
    search = search.of(several)
    if not search.codes.num_rows:
        return Checked()
    families = _families(search, variables=memberships.variables)
    search = _of_families(_settled(search), families)
    if not search.codes.num_rows:
        return Checked()
    checked = _surest(search, memberships=memberships, spare=taken_away, beside=beside)
    if checked.found is None:
        return checked
    return Checked(replace(checked.found, taken_away=taken_away), checked.cut)


def added_again(added: Sequence[Added], *, memberships: Memberships) -> CountedTwice | None:
    """One amount that two sides of a cell of `added` both add in full, alike on all it states, with
    the periods in which they do in any cell. It is certain: no difference is between the two,
    neither was chosen by its value, nothing taken away may be of it, and it is not 0. Its place or
    party is named, but where the sums add several and all that they have of the series is added
    twice."""
    search = _named_once(_coded(added), memberships=memberships)
    if _NOUGHT in search.codes.column_names:
        search = search.of(array_kernel("equal", search.column(_NOUGHT), 0))
    search = _settled(search.of(array_kernel("not_equal", search.column(TIME_PERIOD_COLUMN), 0)))
    counted = array_kernel("equal", search.column(_TAKEN), 0)
    every, taken = search.of(counted), search.of(array_kernel("invert", counted))
    plain = array_kernel("not_equal", every.column(STAT_VAR_COLUMN), 0)
    for mark in (_PART, _CHOSEN, _DOUBT):
        plain = array_kernel("and_", plain, array_kernel("equal", every.column(mark), 0))
    rows = every.of(plain)
    rows = rows.of(_on_several(rows.key(_CELL, _DIFFERENCE, *rows.names), rows.column(_SIDE)))
    if rows.codes.num_rows and taken.codes.num_rows:
        rows = rows.of(array_kernel("invert", _may_be_taken(rows, taken, memberships=memberships)))
    if not rows.codes.num_rows:
        return None
    series = scalar_kernel("min", rows.column(STAT_VAR_COLUMN))
    rows, every = (
        each.of(array_kernel("equal", each.column(STAT_VAR_COLUMN), series))
        for each in (rows, every)
    )
    others = [name for name in rows.names if name not in (STAT_VAR_COLUMN, TIME_PERIOD_COLUMN)]
    roles = [
        name for name in others if (name == PLACE_ROLE or name in PARTY_ROLES) and rows.held(name)
    ]
    several = any(len(rows.held(name)) > 1 for name in roles)
    if not several or _amounts(rows, _CELL, *rows.names) < _amounts(every, _CELL, *rows.names):
        alike = rows.key(*others)
        rows = rows.of(array_kernel("equal", alike, scalar_kernel("min", alike)))
        # The role that tells the amount from others of its series, or else the first it has.
        roles.sort(key=lambda name: len(every.held(name)) < 2)
        for name in others:
            code = rows.column(name)[0]
            every = every.of(array_kernel("equal", every.column(name), code))
    else:
        roles = []
    periods = tuple(rows.held(TIME_PERIOD_COLUMN))
    ref = next(iter(rows.held(roles[0]))) if roles else None
    stat_var = next(iter(rows.held(STAT_VAR_COLUMN)))
    return CountedTwice(
        refs=() if ref is None else (ref, ref),
        member=ref,
        period=periods[0],
        dimension=roles[0] if roles else STAT_VAR_COLUMN,
        series=(stat_var, stat_var),
        relation=SeriesRelation.EQUAL,
        certain=True,
        periods=periods,
        in_every_period=len(periods) == len(every.held(TIME_PERIOD_COLUMN)),
    )


def _amounts(search: _Search, *names: str) -> int:
    """How many different amounts `search` has by `names`."""
    return scalar_kernel("count_distinct", search.key(*names)).as_py()


def _noughts_once(search: _Search) -> _Search:
    """`search` with an amount that is 0 in each cell once, since 0 counted again adds nothing. It
    stays there, as the money in a net amount of 0 may be counted again under another."""
    if _NOUGHT not in search.codes.column_names:
        return search
    nought = search.column(_NOUGHT)
    again = _ordinals(search.key(_CELL, _TAKEN, _NOUGHT, *search.names))
    kept = array_kernel("or_", array_kernel("equal", nought, 0), array_kernel("equal", again, 0))
    return search.of(kept)


def groups_beside(
    added: Sequence[Added],
    role: str,
    *,
    refs: Collection[str],
    memberships: Memberships,
    taken_away: bool = False,
) -> tuple[set[str], Cut | None]:
    """The group totals of `role` that a cell of `added` adds, or with `taken_away` takes away,
    beside another party that each may include, the two alike in all else. Of what is taken away as
    well, only an equal amount leaves a group out. Those of `refs` that are group totals here are
    among them, and they are all where the check was cut."""
    search = _settled(_coded(added, turned=taken_away))
    if role not in search.names:
        return set(), None
    codes = [code for ref, code in search.held(role).items() if ref in refs]
    rows = array_kernel("is_in", search.column(role), value_set=pa.array(codes, pa.int32()))
    named = {
        ref
        for ref, cells in _parties(search.of(rows), role, memberships=memberships).items()
        if cells.kind == TOTAL_KIND
    }
    search = search.of(array_kernel("equal", search.column(_TAKEN), 0))
    search = search.of(array_kernel("not_equal", search.column(role), 0))
    others = [name for name in search.names if name not in (role, REPORTING_ORGANISATION_COLUMN)]
    alike = search.key(_CELL, *others)
    several = _on_several(alike, search.column(_SIDE))
    search, alike = search.of(several), alike.filter(several)
    if not search.codes.num_rows:
        return named, None
    if memberships.spent():
        return named, Cut.AGAIN
    parties = _parties(search, role, memberships=memberships)
    partners, _ = _partners(search, role, memberships=memberships)
    totals = {
        code: ref for ref, code in search.held(role).items() if parties[ref].kind == TOTAL_KIND
    }
    may_include = {
        code: sum(1 << other for other in set(partners.of(code)) - {code}) for code in totals
    }
    found: set[int] = set()
    try:
        _, _, sets = _masks(alike, search.column(role), memberships=memberships)
        for held in sets:
            if memberships.spent():
                raise _CutShort(Cut.AGAIN)
            found |= {
                code
                for code in totals.keys() - found
                if held >> code & 1 and held & may_include[code]
            }
    except _CutShort as short:
        return named, short.cut
    return named | {totals[code] for code in found}, None


def years_added(
    added: Sequence[Added], *, memberships: Memberships, taken_away: bool = False
) -> Checked[AddedOverYears]:
    """A series held at one date (`SeriesFacts.at_one_date`) that a cell of `added` adds in two
    periods for one place and party, the surest found, or with `taken_away` takes away so. The
    periods that a mean reads together are not added (`CountedRows.averaged`), and nor are two of
    which a value counts one. It is certain for money that a plain sum adds with no difference
    between the two, where nothing taken away may be of it. Money of one period and a part of it
    in another, by a relation of their series that refuses, are one series here."""
    search = _named_once(_ranked(_coded(added, turned=taken_away)), memberships=memberships)
    held = {
        code: _at_one_date(ref, memberships=memberships)
        for ref, code in search.held(STAT_VAR_COLUMN).items()
    }
    held = {code: kind for code, kind in held.items() if kind is not AtOneDate.NO}
    series = pa.array(list(held), pa.int32())
    search = search.of(array_kernel("is_in", search.column(STAT_VAR_COLUMN), value_set=series))
    search = _settled(search.of(array_kernel("not_equal", search.column(TIME_PERIOD_COLUMN), 0)))
    codes = search.codes.append_column(_OWN, search.column(STAT_VAR_COLUMN))
    search = replace(search, codes=codes)
    counted = array_kernel("equal", search.column(_TAKEN), 0)
    rows, taken = search.of(counted), search.of(array_kernel("invert", counted))
    found = _again_later(rows, taken, held=held, memberships=memberships)
    money = {code for code, kind in held.items() if kind is AtOneDate.MONEY}
    for whole, parts in () if found and found.certain else _with_parts(money, rows, memberships):
        if memberships.spent():
            break
        series = rows.column(STAT_VAR_COLUMN)
        of_one = array_kernel("is_in", series, value_set=pa.array([whole, *parts], pa.int32()))
        one = rows.of(of_one)
        one = one.with_column(STAT_VAR_COLUMN, _number(whole, one.codes.num_rows))
        beside = _again_later(one, taken, held=held, memberships=memberships, whole=whole)
        if beside is not None and (found is None or beside.certain):
            found = beside
        if found is not None and found.certain:
            break
    if found is not None:
        found = replace(found, taken_away=taken_away)
        if found.certain:
            return Checked(found)
    return Checked(found, Cut.AGAIN if memberships.spent() else None)


def _with_parts(
    codes: Collection[int], search: _Search, memberships: Memberships
) -> Iterator[tuple[int, list[int]]]:
    """Each series among `codes` that includes others of them, or equals them, by a relation that
    refuses, with those."""
    facts = memberships.series
    if facts is None:
        return
    variables = {
        code: next(iter(held))
        for code in sorted(codes)
        if len(held := memberships.variables(search.text(STAT_VAR_COLUMN, code) or "")) == 1
    }
    holds = (SeriesRelation.INCLUDES, SeriesRelation.EQUAL)
    for whole, variable in variables.items():
        parts = [
            code
            for code, other in variables.items()
            if code != whole
            and not memberships.spent()
            and (related := facts.relate(variable, other)).refuses
            and related.relation in holds
        ]
        if parts:
            yield whole, parts


def _again_later(
    rows: _Search,
    taken: _Search,
    *,
    held: Mapping[int, AtOneDate],
    memberships: Memberships,
    whole: int | None = None,
) -> AddedOverYears | None:
    """The surest amounts of `rows` that are again those of another period, by the series that each
    has there, given what is `taken` away. `_OWN` has the series an amount is of. With `whole`,
    one of the two periods is of that series."""
    others = [name for name in rows.names if name != TIME_PERIOD_COLUMN]
    rows = _over_periods(rows, _CELL, *others, having=whole)
    if not rows.codes.num_rows:
        return None
    money = [code for code, kind in held.items() if kind is AtOneDate.MONEY]
    plain = array_kernel(
        "is_in", rows.column(STAT_VAR_COLUMN), value_set=pa.array(money, pa.int32())
    )
    for mark in (_PART, _DOUBT):
        plain = array_kernel("and_", plain, array_kernel("equal", rows.column(mark), 0))
    sure = rows.of(plain)
    if sure.codes.num_rows and taken.codes.num_rows:
        sure = sure.of(array_kernel("invert", _may_be_taken(sure, taken, memberships=memberships)))
    sure = _over_periods(sure, _CELL, _DIFFERENCE, *others, having=whole)
    certain = bool(sure.codes.num_rows)
    rows = sure if certain else rows
    # The first series, and of it the first cell and place.
    order = (STAT_VAR_COLUMN, *([_DIFFERENCE] if certain else []), _CELL)
    alike = rows.key(*order, *(name for name in others if name != STAT_VAR_COLUMN))
    at = scalar_kernel("index", alike, scalar_kernel("min", alike)).as_py()
    rows = rows.of(array_kernel("equal", alike, alike[at]))
    code = rows.column(STAT_VAR_COLUMN)[0].as_py()
    pairs = zip(
        *(rows.column(name).to_pylist() for name in (TIME_PERIOD_COLUMN, _OWN)), strict=True
    )
    by_period = sorted(set(cast("Iterator[tuple[int, int]]", pairs)))
    one = by_period[0] if whole is None else next(each for each in by_period if each[1] == whole)
    other = next(each for each in by_period if each[0] != one[0])
    first, second = sorted((one[0], other[0]))
    return AddedOverYears(
        series=rows.text(STAT_VAR_COLUMN, code) or "",
        at_one_date=held[code],
        periods=(
            rows.text(TIME_PERIOD_COLUMN, first) or "",
            rows.text(TIME_PERIOD_COLUMN, second) or "",
        ),
        certain=certain,
        part="" if whole is None else rows.text(STAT_VAR_COLUMN, other[1]) or "",
    )


def _at_one_date(ref: str, *, memberships: Memberships) -> AtOneDate:
    """What a `stat_var` cell counts at one date, not known where its variables differ."""
    assert memberships.series is not None
    kinds = {memberships.series.at_one_date(variable) for variable in memberships.variables(ref)}
    return kinds.pop() if len(kinds) == 1 else AtOneDate.NOT_KNOWN


def _over_periods(search: _Search, *names: str, having: int | None = None) -> _Search:
    """The amounts of `search` that agree on `names` with one of another period that was added to
    them: not by a mean of the two, nor as one of some of which a value counts one. With `having`,
    those among which one is of that series (`_OWN`)."""
    if not search.codes.num_rows:
        return search
    zero = pa.scalar(0, pa.int32())
    doubt = array_kernel("not_equal", search.column(_DOUBT), 0)
    side = array_kernel("if_else", doubt, dense(search.column(_SIDE))[0], zero)
    one_of = array_kernel("or_", doubt, array_kernel("not_equal", search.column(_AVERAGED), 0))
    period = array_kernel("if_else", one_of, zero, search.column(TIME_PERIOD_COLUMN))
    lots = search.key(
        _DOUBT,
        _SIDE,
        _AVERAGED,
        TIME_PERIOD_COLUMN,
        instead={_SIDE: side, TIME_PERIOD_COLUMN: period},
    )
    alike = search.key(*names)
    several = array_kernel(
        "and_", _on_several(alike, lots), _on_several(alike, search.column(TIME_PERIOD_COLUMN))
    )
    if having is not None:
        its = alike.filter(array_kernel("equal", search.column(_OWN), having))
        several = array_kernel("and_", several, array_kernel("is_in", alike, value_set=its))
    return search.of(several)


def _may_be_taken(search: _Search, taken: _Search, *, memberships: Memberships) -> pa.Array:
    """Whether each amount of `search` may be one of its cell that is `taken` away, whatever its
    series and period: on no role are the two of different single places or parties."""
    apart = [
        name
        for name in search.names
        if (name == PLACE_ROLE or name in PARTY_ROLES)
        and all(
            memberships.single(name, ref) for each in (search, taken) for ref in each.held(name)
        )
        and not any(
            scalar_kernel("any", array_kernel("equal", each.column(name), 0)).as_py()
            for each in (search, taken)
        )
    ]
    both = replace(search, codes=pa.concat_tables([search.codes, taken.codes]))
    key = both.key(_CELL, *apart)
    count = search.codes.num_rows
    return array_kernel("is_in", key.slice(0, count), value_set=key.slice(count))


def same_years(
    counted: Sequence[CountedRows], whole: Sequence[CountedRows], *, sums: pa.Array
) -> pa.Array:
    """The values that divide one sum over several years by another over the same, given what each
    has `counted` and, by its number in `sums`, what the `whole` of each adds. The years cancel, as
    those of a debt and of the income of the country that owes it do, and the value is an average.

    Every series of each place, recipient and breakdown, on either side, has to have all of the
    years. Which donors gave in a year is no matter, since one that did not is none of its sum."""
    parts = [*counted, *whole]
    if not all(TIME_PERIOD_COLUMN in part.source.column_names for part in parts):
        return pa.array([], pa.int32())
    # The sums are numbered after the values, so that one search has both.
    above = pa.scalar(len(sums), pa.int32())
    search = _coded(
        [
            *(Added(counted=part, cells=part.values, sides=part.sides) for part in counted),
            *(
                Added(
                    counted=part,
                    cells=array_kernel("add", part.values, above).cast(pa.int32()),
                    sides=part.sides,
                )
                for part in whole
            ),
        ]
    )
    plain = array_kernel("not_equal", search.column(TIME_PERIOD_COLUMN), 0)
    for mark in (_PART, _CHOSEN, _DOUBT, _AVERAGED):
        plain = array_kernel("and_", plain, array_kernel("equal", search.column(mark), 0))
    cells = search.column(_CELL)
    unlike = cells.filter(array_kernel("invert", plain)).unique()
    search = search.of(array_kernel("invert", array_kernel("is_in", cells, value_set=unlike)))
    lines = [name for name in (PLACE_ROLE, _RECIPIENT_ROLE) if name in search.names]
    lines += breakdown_columns(search.names)
    line = search.key(_CELL, _TAKEN, STAT_VAR_COLUMN, *lines)
    held = pa.table(
        {
            "cell": search.column(_CELL),
            "period": search.column(TIME_PERIOD_COLUMN),
            "line": line,
        }
    )
    held = held.group_by(["cell", "period", "line"]).aggregate([])
    # The lines of a cell all have its years where there are as many as of each with each.
    ends = held.group_by("cell").aggregate(
        [("period", "count_distinct"), ("line", "count_distinct"), ("line", "count")]
    )
    years = _whole(ends, "period_count_distinct")
    full = array_kernel(
        "equal",
        array_kernel("multiply", years, _whole(ends, "line_count_distinct")),
        _whole(ends, "line_count"),
    )
    several = array_kernel("and_", full, array_kernel("greater", years, 1))
    ends = ends.filter(several).combine_chunks()
    many, cells = _whole(ends, "period_count_distinct"), _whole(ends, "cell")
    values = row_numbers(len(sums))
    mine = array_kernel("index_in", values, value_set=cells)
    theirs = array_kernel(
        "index_in", array_kernel("add", sums, above).cast(pa.int32()), value_set=cells
    )
    alike = array_kernel("equal", many.take(mine), many.take(theirs))
    values = values.filter(array_kernel("fill_null", alike, False))
    if not len(values):
        return values
    # Of as many years, they are the same where the sum has each of the value's.
    held = held.filter(array_kernel("is_in", _whole(held, "cell"), value_set=values))
    held = held.select(["cell", "period"]).group_by(["cell", "period"]).aggregate([])
    cells, periods = _whole(held, "cell"), _whole(held, "period")
    beside = array_kernel("add", sums.take(cells), above).cast(pa.int32())
    pairs = [
        ([beside, search.column(_CELL)], 2 * len(sums) + len(search.codes) + 1),
        ([periods, search.column(TIME_PERIOD_COLUMN)], len(search.texts[TIME_PERIOD_COLUMN]) + 1),
    ]
    codes, known = combined(pairs, counts=(len(cells), len(search.codes)))
    lacking = array_kernel("invert", array_kernel("is_in", codes, value_set=known))
    other = cells.filter(lacking)
    return values.filter(array_kernel("invert", array_kernel("is_in", values, value_set=other)))


def same_amounts(ones: Sequence[CountedRows], others: Sequence[CountedRows]) -> pa.Array:
    """The values that count exactly the same amounts in `ones` and in `others`."""
    search = _coded(
        [
            Added(counted=part, cells=part.values, sides=_flag(bool(side), len(part.values)))
            for side, parts in enumerate((ones, others))
            for part in parts
        ]
    )
    cells = search.column(_CELL)
    apart = _on_several(cells, _kinds(search))
    return cells.filter(array_kernel("invert", apart)).unique()


def _coded(added: Sequence[Added], *, turned: bool = False) -> _Search:
    """The codes of `added`, with what is added as taken away and the reverse where `turned`."""
    names = list(dict.fromkeys(name for each in added for name in each.counted.source.column_names))
    names = [name for name in names if name not in (NOUGHT, VALUE_COLUMN, UNIT_COLUMN)]
    parts: list[dict[str, pa.Array]] = [
        {
            _CELL: each.cells,
            _SIDE: each.sides,
            _TAKEN: _flag(each.counted.taken != turned, len(each.cells)),
            _PART: _flag(each.counted.in_part, len(each.cells)),
            _CHOSEN: _flag(each.counted.chosen, len(each.cells)),
            _DOUBT: _flag(each.counted.in_doubt, len(each.cells)),
            _AGAIN: _flag(each.counted.again, len(each.cells)),
            _DIFFERENCE: _number(each.counted.difference, len(each.cells)),
            _AVERAGED: _number(each.counted.averaged, len(each.cells)),
        }
        for each in added
    ]
    marks = _MARKS
    if any(NOUGHT in each.counted.source.column_names for each in added):
        marks = (*_MARKS, _NOUGHT)
        for each, part in zip(added, parts, strict=True):
            part[_NOUGHT] = _noughts(each)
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
    schema = pa.schema([(name, pa.int32()) for name in (_CELL, _SIDE, *marks, *names)])
    return _Search(
        codes=pa.concat_tables([pa.table(part).cast(schema) for part in parts])
        if parts
        else schema.empty_table(),
        names=tuple(name for name in names if name != PROVENANCE),
        texts=texts,
    )


def _noughts(added: Added) -> pa.Array:
    source = added.counted.source
    if NOUGHT not in source.column_names:
        return _flag(False, len(added.cells))
    return source.column(NOUGHT).combine_chunks().take(added.counted.rows).cast(pa.int32())


def _named_once(search: _Search, *, memberships: Memberships) -> _Search:
    """`search` with no `stat_var_<axis>` cell beside a variable that is one alone. The variable has
    that code already, and one of another table, or read without the column, states it in none."""
    names = breakdown_columns(search.names)
    if not names:
        return search
    held = search.held(STAT_VAR_COLUMN)
    alone = [code for ref, code in held.items() if len(memberships.variables(ref)) == 1]
    series = search.column(STAT_VAR_COLUMN)
    named = array_kernel("is_in", series, value_set=pa.array(alone, series.type))
    for name in names:
        cells = array_kernel("if_else", named, pa.scalar(0, pa.int32()), search.column(name))
        search = search.with_column(name, cells)
    return search


def _any_marked(search: _Search, mark: str) -> bool:
    return bool(scalar_kernel("any", array_kernel("not_equal", search.column(mark), 0)).as_py())


def _flag(on: bool, count: int) -> pa.Array:
    return _number(int(on), count)


def _number(number: int, count: int) -> pa.Array:
    return pa.repeat(pa.scalar(number, pa.int32()), count)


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
    of, and without the one taken away. The two are both counted in full or both in part, and
    neither is in doubt."""
    if not scalar_kernel("any", array_kernel("equal", search.column(_TAKEN), 1)).as_py():
        return search
    sure = array_kernel("equal", search.column(_DOUBT), 0)
    taken = array_kernel("equal", search.column(_TAKEN), 1)
    counted = array_kernel("and_", sure, array_kernel("invert", taken))
    taken = array_kernel("and_", sure, taken)
    same = search.key(_CELL, _PART, *search.names)
    # The first of several counted meets the first of several taken away, and so on.
    ordinal = _ordinals(search.key(_TAKEN, _PART, _DOUBT, _CELL, *search.names))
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
    one side alone. A role or dimension that only some of the amounts there state is left out of
    them, but for the reporter, and what they state is kept aside (`_Search.partly`)."""
    if not search.codes.num_rows:
        return search
    family = families.take(search.column(STAT_VAR_COLUMN))
    groups = dense(search.key(_CELL, STAT_VAR_COLUMN, instead={STAT_VAR_COLUMN: family}))[0]
    several = _on_several(groups, search.column(_SIDE))
    search = search.with_column(_CELL, groups).of(several)
    groups = search.column(_CELL)
    nothing = pa.scalar(0, pa.int32())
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
            aside = f"{name} aside"
            search = search.with_column(name, array_kernel("if_else", partly, nothing, held))
            search = replace(
                search,
                codes=search.codes.append_column(
                    aside, array_kernel("if_else", partly, held, nothing)
                ),
                partly={**search.partly, name: aside},
            )
    return search


def _surest(
    search: _Search, *, memberships: Memberships, spare: bool, beside: SeriesCheck | None
) -> Checked[CountedTwice]:
    """The surest amount that two sides of a cell add: first by the overlaps known, then by those
    of some years only, then by those not known. `spare` is that of `_TakenAway`."""
    names = [name for name in search.names if _can_overlap(name)]
    # Amounts that can overlap or take one another away agree on every other dimension.
    kinds = dense(search.key(_CELL, *(name for name in search.names if name not in names)))[0]
    search = replace(search, codes=search.codes.append_column(_KIND, kinds))
    adds = array_kernel("equal", search.column(_TAKEN), 0)
    several = _on_several(kinds.filter(adds), search.column(_SIDE).filter(adds))
    near = search.of(array_kernel("is_in", kinds, value_set=kinds.filter(adds).filter(several)))
    if not near.codes.num_rows:
        return Checked()
    read = {name: _partners(near, name, memberships=memberships) for name in names}
    adds = array_kernel("equal", near.column(_TAKEN), 0)
    taken = _TakenAway.of(
        near.of(array_kernel("invert", adds)),
        names,
        partners=read,
        memberships=memberships,
        spare=spare,
    )
    crossed = None if beside is None else beside.crossed(near)
    added = near.of(adds)
    cut: Cut | None = None
    for doubt in sorted({0, *(doubt for held, _ in read.values() for doubt in held.doubts())}):
        sure = {name: held.as_sure(doubt) for name, (held, _) in read.items()}
        groups = {name: sure[name].components(len(search.texts[name]) + 1) for name in names}
        found = _alike(added, names, groups=groups)
        if not found.codes.num_rows:
            continue
        shared, each = _first_shared(
            found, names, sure, doubt=doubt, taken=taken, memberships=memberships, crossed=crossed
        )
        cut = surer_cut(cut, each)
        if shared is _UNREAD:
            return Checked(cut=Cut.AGAIN)
        if shared is not None:
            if shared.doubt:
                cut = surer_cut(cut, _short(read))
            return Checked(shared, cut)
    if cut is None and (short := _short(read)) is not None:
        # Any two values of a column whose overlaps were not all read may overlap.
        groups = {
            name: held.components(size)
            if why is None
            else pa.repeat(pa.scalar(0, pa.int32()), size)
            for name, (held, why) in read.items()
            for size in (len(search.texts[name]) + 1,)
        }
        if _alike(added, names, groups=groups).codes.num_rows:
            cut = short
    return Checked(cut=cut)


def _short(read: Mapping[str, tuple[_Partners, Cut | None]]) -> Cut | None:
    """Why the overlaps of some column were not all asked for, `None` where they were. A read that
    failed is told by `run.amounts` alone, for every check."""
    return functools.reduce(surer_cut, (short for _, short in read.values()), None)


def _can_overlap(name: str) -> bool:
    return (
        name in (PLACE_ROLE, TIME_PERIOD_COLUMN, STAT_VAR_COLUMN, REPORTING_ORGANISATION_COLUMN)
        or name in PARTY_ROLES
    )


def _alike(search: _Search, names: Sequence[str], *, groups: Mapping[str, pa.Array]) -> _Search:
    """The amounts of `search` that one of another side is equal to on each of `names`, by the
    number `groups` has for each code. Those equal have one `_ALIKE` code."""
    instead = {name: held.take(search.column(name)) for name, held in groups.items()}
    alike = search.key(_KIND, *names, instead=instead)
    codes = search.codes.append_column(_ALIKE, alike)
    return replace(search, codes=codes.filter(_on_several(alike, search.column(_SIDE))))


def _kinds(search: _Search) -> pa.Array:
    """A number for the side of each amount, one number for the sides of a cell that have exactly
    the same amounts."""
    sides = dense(search.key(_CELL, _SIDE))[0]
    amounts = dense(search.key(_TAKEN, _CHOSEN, *search.names))[0]
    held, kind, _ = _sets(sides, amounts)
    return kind.take(array_kernel("index_in", sides, value_set=held))


def _sets(groups: pa.Array, members: pa.Array) -> tuple[pa.Array, pa.Array, pa.Table]:
    """The distinct `groups`, a number for the set of `members` that rows of each have, one number
    for equal sets, and each member of each group once, as `side` and `amount`."""
    each = pa.table({"side": groups, "amount": members}).group_by(["side", "amount"]).aggregate([])
    held = each
    # A set is told by its size and two sums of its members' scrambled numbers.
    number = each.column("amount").combine_chunks().cast(pa.uint64())
    each = each.append_column("one", _scrambled(number, 0x9E3779B97F4A7C15))
    each = each.append_column("two", _scrambled(number, 0xC2B2AE3D27D4EB4F))
    sets = each.group_by("side").aggregate([("amount", "count"), ("one", "sum"), ("two", "sum")])
    told = [
        dense(sets.column(name).combine_chunks()) for name in ("amount_count", "one_sum", "two_sum")
    ]
    kind = dense(combined([([codes], above) for codes, above in told], counts=(len(sets),))[0])[0]
    return sets.column("side").combine_chunks(), kind, held


def _masks(
    groups: pa.Array, members: pa.Array, *, memberships: Memberships
) -> tuple[pa.Array, pa.Array, list[int]]:
    """The distinct `groups`, the number of the set of `members` each has, and the sets, each a
    whole number with the bit of every member.

    Raises:
        _CutShort: The time of the check is over.
    """
    held, kinds, each = _sets(groups, members)
    firsts = pa.table({"kind": kinds, "group": held}).group_by("kind")
    firsts = firsts.aggregate([("group", "min")])
    groups = _whole(firsts, "group_min")
    each = each.filter(array_kernel("is_in", _whole(each, "side"), value_set=groups))
    at = array_kernel("index_in", _whole(each, "side"), value_set=groups)
    of = _whole(firsts, "kind").take(at)
    sets = [0] * firsts.num_rows
    rows = pa.table({"kind": of, "one": _whole(each, "amount")})
    for batch in rows.to_batches(max_chunksize=_ROWS_AHEAD):
        if memberships.spent():
            raise _CutShort(Cut.AGAIN)
        for kind, one in zip(*(column.to_pylist() for column in batch.columns), strict=True):
            sets[kind] |= 1 << one
    return held, kinds, sets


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
"""The codes of an amount in the columns that can overlap, but for its period."""


type _Aside = tuple[int, ...]
"""The codes an amount states of the columns left out of the comparison (`_Search.partly`)."""


@dataclass(slots=True)
class _Sides:
    """The sides that add one amount: those that surely do, those of them that do not repeat
    another, and those in doubt."""

    sure: set[int] = field(default_factory=set)
    first: set[int] = field(default_factory=set)
    in_doubt: set[int] = field(default_factory=set)

    def beside(self, other: _Sides) -> int | None:
        """0 where two sides add the one amount and the other, 2 where they may, and else `None`."""
        ones, others = (self.first, other.first) if self is other else (self.sure, other.sure)
        if ones and others and len(ones | others) > 1:
            return 0
        if any(
            sure and unsure and len(sure | unsure) > 1
            for sure, unsure in ((ones, other.in_doubt), (others, self.in_doubt))
        ):
            return 2
        return None


type _Period = Mapping[_Key, Mapping[_Aside, _Sides]]
"""The amounts of one period, each with the sides that add it."""


type _Held = Mapping[int, _Period]
"""Amounts by the code of their period, each with the sides that add it."""


def _first_shared(
    search: _Search,
    names: Sequence[str],
    partners: Mapping[str, _Partners],
    *,
    doubt: int,
    taken: _TakenAway,
    memberships: Memberships,
    crossed: _Crossed | None,
) -> tuple[CountedTwice | None, Cut | None]:
    """The first two amounts of `search` that overlap by `partners`, no less surely than `doubt`,
    and that `taken` leaves counted twice, or else the first two that do in some years only. And
    why the rest is not known, `None` where every amount it had to compare was compared
    (`_MOST_STEPS`, `Memberships.spent`), and none may be counted twice."""
    rest = _but_the_period(names)
    pairs = _Pairs(
        search=search,
        names=rest,
        columns=[partners[name] for name in rest],
        taken=taken,
        memberships=memberships,
        whole=not any(_any_marked(search, mark) for mark in (_PART, _CHOSEN)),
    )
    near = pairs.near
    in_some_years: CountedTwice | None = None
    steps = 0
    cut: Cut | None = None
    for kind, held in _groups(search, rest, spent=memberships.spent):
        for periods in _met(held, partners[TIME_PERIOD_COLUMN]):
            ones, twos = (held[period] for period in periods)
            away = taken.beside(kind, *periods)
            steps += len(ones)
            for key, sides in ones.items():
                others = near.of(key, twos)
                if away is not None and key in away.silent:
                    silent = away.silent[key]
                    others = {
                        other
                        for other in others
                        if other not in silent or pairs.beside(key, other, periods, ones)
                    }
                steps += len(others)
                for other in sorted(others):
                    if memberships.spent():
                        return in_some_years, Cut.AGAIN
                    if steps + near.steps + taken.steps > _MOST_STEPS:
                        return in_some_years, surer_cut(cut, Cut.LASTING)
                    if other < key and periods[0] == periods[1]:
                        continue
                    for (aside, one), (beside, two) in product(sides.items(), twos[other].items()):
                        steps += 1
                        unsure = None if _differ(aside, beside) else one.beside(two)
                        if unsure is None:
                            continue
                        found, open_for = pairs.left_twice(
                            (key, aside),
                            (other, beside),
                            periods,
                            away,
                            held=ones,
                            unsure=bool(unsure),
                        )
                        cut = surer_cut(cut, open_for)
                        if found is None:
                            continue
                        if crossed is None:
                            across = None
                        else:
                            across = crossed(
                                kind,
                                pairs.cells(periods[0], key, aside),
                                pairs.cells(periods[1], other, beside),
                                0
                                if away is None
                                else len(taken.from_both(away, (key, aside), (other, beside))),
                            )
                        if across is not None:
                            cut = surer_cut(cut, across)
                            continue
                        if found.doubt <= doubt:
                            return found, None
                        in_some_years = in_some_years or found
    return in_some_years, Cut.AGAIN if memberships.spent() else cut


@dataclass(frozen=True, kw_only=True)
class _Pairs:
    """What tells whether two amounts that overlap by `columns`, one for each of `names`, are counted
    twice. `whole` says that the search counts every amount in full and once for each side."""

    search: _Search
    names: Sequence[str]
    columns: Sequence[_Partners]
    taken: _TakenAway
    memberships: Memberships
    whole: bool

    @cached_property
    def near(self) -> _Near:
        return _Near(columns=self.columns)

    def cells(self, period: int, key: _Key, aside: _Aside) -> dict[str, int]:
        """The code an amount states of each column, what is kept aside with the rest."""
        stated = dict(zip(self.names, key, strict=True)) | {TIME_PERIOD_COLUMN: period}
        return stated | {
            name: code for name, code in zip(self.search.partly, aside, strict=True) if code
        }

    def beside(
        self, key: _Key, other: _Key, periods: tuple[int, int], held: _Period
    ) -> Mapping[_Key, set[int]]:
        """The sides of `held`, the amounts of the period, that add an amount overlapping both of
        two, by the amount. Empty where no side but the two does, or not all are counted in full."""
        if not self.whole or periods[0] != periods[1]:
            return {}
        found = {
            each: set[int]().union(*(sides.first for sides in held[each].values()))
            for each in self.near.of(key, held) & self.near.of(other, held)
        }
        return found if len(set[int]().union(*found.values())) > 2 else {}

    def left_twice(
        self,
        one: _Amount,
        other: _Amount,
        periods: tuple[int, int],
        away: _Away | None,
        *,
        held: _Period,
        unsure: bool,
    ) -> tuple[CountedTwice | None, Cut | None]:
        """What two amounts of `periods` count twice beside what is taken `away`, and why the rest
        is not known, `None` where it is. The two amounts share the days from the start of the
        later period. `held` are the amounts of the first period. `unsure` says that a value may
        add but one of the two."""
        when, then = (self.search.text(TIME_PERIOD_COLUMN, code) or "" for code in periods)
        start = _later_start(when, then)
        key, against = one[0], other[0]
        found = _described(self.search, self.names, key, against, self.columns, period=when)
        if found is None:
            return None, None
        if away is not None and self.taken.cut is not None:
            return None, self.taken.cut
        from_both = [] if away is None else self.taken.from_both(away, one, other)
        if away is None or not from_both:
            found = _in_the_period(
                self.search, self.names, self.columns, self.memberships, found, key, against, start
            )
            return (None, Cut.LASTING) if found is not None and unsure else (found, None)
        # What states nothing aside is taken from the two whatever they state.
        whatever = [each for each, aside in from_both if not any(aside)]
        more = self.beside(key, against, periods, held)
        if (
            whatever
            and not more
            and (found.doubt or self.taken.left_over(key, against, whatever, None) is None)
        ):
            away.silent.setdefault(key, set()).add(against)
            away.silent.setdefault(against, set()).add(key)
        if unsure or found.doubt:
            return None, None
        keys = [each for each, _ in from_both]
        if self.taken.left_over(key, against, keys, None, more) is None:
            return None, None
        found = _in_the_period(
            self.search, self.names, self.columns, self.memberships, found, key, against, start
        )
        if found is None:
            return None, None
        if (left := self.taken.left_over(key, against, keys, start, more)) is None:
            return None, None
        between, member = left
        if between == set(found.refs) and found.member not in between:
            found = replace(found, member=member)
        return found, None


def _in_the_period(
    search: _Search,
    names: Sequence[str],
    columns: Sequence[_Partners],
    memberships: Memberships,
    found: CountedTwice,
    one: _Key,
    other: _Key,
    period: str,
) -> CountedTwice | None:
    """`found`, how two amounts overlap by the members of today, by those of `period`
    (`Memberships.shared_in`). The least sure role decides, and `None` is one that no day tells
    of."""
    for name, code, against, column in zip(names, one, other, columns, strict=True):
        if code == against or (name != PLACE_ROLE and name not in PARTY_ROLES):
            continue
        beside = column.beside(code, against)
        if beside is None or beside.member is None or beside.doubt:
            continue
        first, second = sorted(search.text(name, each) or "" for each in (code, against))
        shared = memberships.shared_in(name, first, second, beside.member, period)
        if shared is None:
            return None
        if shared.doubt > found.doubt or (first, second) == found.refs:
            found = replace(
                found,
                refs=(first, second),
                member=shared.shared,
                in_some_years=shared.in_some_years,
                dimension=name,
            )
    return found


def _later_start(one: str, other: str) -> str:
    """The one of two periods that starts later, an empty one before any other."""
    return max(one, other, key=lambda period: parse_time_period(period).start if period else "")


def _but_the_period(names: Sequence[str]) -> list[str]:
    return [name for name in names if name != TIME_PERIOD_COLUMN]


def _met(held: _Held, periods: _Partners) -> Iterator[tuple[int, int]]:
    """Every two periods of `held` that meet, each with itself too."""
    for period in held:
        yield period, period
        yield from ((period, other) for other in periods.of(period) if period < other in held)


@dataclass(kw_only=True)
class _Near:
    """The amounts that overlap each amount by `columns`, whatever their period, kept for the
    periods to come. `steps` counts those compared."""

    columns: Sequence[_Partners]
    steps: int = 0
    _all: dict[_Key, set[_Key]] = field(default_factory=dict, init=False)
    _some: dict[_Key, tuple[set[_Key], set[_Key]]] = field(default_factory=dict, init=False)

    def of(self, key: _Key, held: Mapping[_Key, object]) -> set[_Key]:
        """Those of `held` that overlap `key`, with `key` itself where it is there."""
        if (every := self._all.get(key)) is not None:
            return held.keys() & every
        met, apart = self._some.setdefault(key, (set(), set()))
        new = held.keys() - met - apart
        if new:
            each = list(zip(key, self.columns, strict=True))
            size = prod(1 + column.count(code) for code, column in each)
            if size <= len(new):
                self.steps += size
                every = self._all[key] = set(
                    product(*((code, *column.of(code)) for code, column in each))
                )
                return held.keys() & every
            self.steps += len(new)
            for other in new:
                (met if _all_beside(key, other, self.columns) else apart).add(other)
        return held.keys() & met


def _differ(one: _Aside, other: _Aside) -> bool:
    """Whether two amounts state different values of one column."""
    return any(
        first and second and first != second for first, second in zip(one, other, strict=True)
    )


def _all_beside(key: _Key, other: _Key, partners: Sequence[_Partners]) -> bool:
    return all(
        code == beside or held.beside(code, beside) is not None
        for code, beside, held in zip(key, other, partners, strict=True)
    )


def _groups(
    search: _Search, rest: Sequence[str], *, spent: Callable[[], bool]
) -> Iterator[tuple[int, _Held]]:
    """The amounts of `search` with one `_ALIKE` code, by their period and then by the columns
    `rest`, each with the sides that add it, a code at a time, after their `_KIND`. Few rows are
    read ahead of the group that is asked for, and none once the time of the check is `spent`."""
    asides = list(search.partly.values())
    names = [_ALIKE, _KIND, _SIDE, _DOUBT, _AGAIN, TIME_PERIOD_COLUMN, *rest, *asides]
    group: dict[int, dict[_Key, dict[_Aside, _Sides]]] = {}
    last: tuple[int, int] | None = None
    ordered = search.codes.select(names).sort_by(_ALIKE)
    for batch in ordered.to_batches(max_chunksize=_ROWS_AHEAD):
        if spent():
            return
        for alike, kind, side, in_doubt, again, period, *codes in zip(
            *(column.to_pylist() for column in batch.columns), strict=True
        ):
            if last is not None and alike != last[0]:
                yield last[1], group
                group = {}
            last = alike, kind
            key, aside = tuple(codes[: len(rest)]), tuple(codes[len(rest) :])
            sides = group.setdefault(period, {}).setdefault(key, {}).setdefault(aside, _Sides())
            if in_doubt:
                sides.in_doubt.add(side)
                continue
            sides.sure.add(side)
            if not again:
                sides.first.add(side)
    if last is not None:
        yield last[1], group


type _Amount = tuple[_Key, _Aside]


@dataclass(kw_only=True)
class _Away:
    """`amounts` taken away in the periods two amounts share, one for all the cells and periods that
    have the same, each with how often it is. `silent` are the amounts that, beside each amount and
    no third, these leave no witness in any period, and `reach` those of them that overlap each
    amount."""

    amounts: Mapping[_Amount, int]
    silent: dict[_Key, set[_Key]] = field(default_factory=dict, init=False)
    reach: dict[_Amount, frozenset[_Amount]] = field(default_factory=dict, init=False)


@dataclass(kw_only=True)
class _TakenAway:
    """The amounts of a search that are taken away, by their `_KIND` and period. `cut` is why not all
    that overlap them were read, `None` where they were. With `spare`, a
    witness need be in only one more amount than in those taken away. `steps` counts those
    compared."""

    kinds: Mapping[int, Mapping[int, Mapping[_Amount, int]]]
    search: _Search
    names: Sequence[str]
    partners: Mapping[str, _Partners]
    memberships: Memberships
    cut: Cut | None
    spare: bool
    steps: int = 0
    _counted: dict[Hashable, tuple[set[str], str] | None] = field(default_factory=dict, init=False)
    _meet: dict[tuple[int, int, int], bool] = field(default_factory=dict, init=False)
    _beside: dict[tuple[int, int, int], _Away] = field(default_factory=dict, init=False)
    _alike: dict[frozenset[tuple[_Amount, int]], _Away] = field(default_factory=dict, init=False)

    @classmethod
    def of(
        cls,
        search: _Search,
        names: Sequence[str],
        *,
        partners: Mapping[str, tuple[_Partners, Cut | None]],
        memberships: Memberships,
        spare: bool,
    ) -> _TakenAway:
        rest = _but_the_period(names)
        columns = [_KIND, TIME_PERIOD_COLUMN, *rest, *search.partly.values()]
        rows = search.codes.select(columns).group_by(columns).aggregate([([], "count_all")])
        kinds: dict[int, dict[int, dict[_Amount, int]]] = {}
        for count, kind, period, *codes in zip(
            *(rows.column(name).to_pylist() for name in ("count_all", *columns)), strict=True
        ):
            amount = tuple(codes[: len(rest)]), tuple(codes[len(rest) :])
            kinds.setdefault(kind, {}).setdefault(period, {})[amount] = count
        return cls(
            kinds=kinds,
            search=search,
            names=rest,
            partners={name: held for name, (held, _) in partners.items()},
            memberships=memberships,
            cut=_short(partners),
            spare=spare,
        )

    def beside(self, kind: int, one: int, other: int) -> _Away | None:
        """What is taken away of a `_KIND` in periods that meet both of two, `None` where the kind
        has nothing taken away."""
        if kind not in self.kinds:
            return None
        at = kind, one, other
        if at not in self._beside:
            periods = self.partners[TIME_PERIOD_COLUMN]
            near = {one, *periods.of(one)} & {other, *periods.of(other)}
            counts: Counter[_Amount] = Counter()
            for period in near:
                counts.update(self.kinds[kind].get(period, {}))
            amounts = frozenset(counts.items())
            if amounts not in self._alike:
                self._alike[amounts] = _Away(amounts=counts)
            self._beside[at] = self._alike[amounts]
        return self._beside[at]

    def from_both(self, away: _Away, one: _Amount, other: _Amount) -> list[_Amount]:
        """Those of `away` that may overlap both of two amounts, each as often as it is there."""
        for amount in (one, other):
            if amount not in away.reach:
                self.steps += len(away.amounts)
                away.reach[amount] = frozenset(
                    each for each in away.amounts if self._meets(each, amount)
                )
        both = away.reach[one] & away.reach[other]
        return [each for each in sorted(both) for _ in range(away.amounts[each])]

    def _meets(self, one: _Amount, other: _Amount) -> bool:
        (key, aside), (against, beside) = one, other
        return all(
            self._meet_in(index, *codes)
            for index, codes in enumerate(zip(key, against, strict=True))
        ) and not any(
            stated and held and stated != held and not _can_overlap(name)
            for name, stated, held in zip(self.search.partly, aside, beside, strict=True)
        )

    def _meet_in(self, index: int, one: int, other: int) -> bool:
        if one == other:
            return True
        at = (index, one, other)
        if at not in self._meet:
            name = self.names[index]
            texts = [self.search.text(name, code) for code in (one, other)]
            self._meet[at] = self.partners[name].beside(one, other) is not None or (
                name in PARTY_ROLES
                and (None in texts or self.memberships.may_meet(name, *cast("list[str]", texts)))
            )
        return self._meet[at]

    def left_over(
        self,
        one: _Key,
        other: _Key,
        away: Sequence[_Key],
        period: str | None,
        more: Mapping[_Key, set[int]] | None = None,
    ) -> tuple[set[str], str] | None:
        """The places or parties of `one` and `other` in a role that alone tells them from all of
        `away`, and a country or a party in both that none of `away` has, in `period` or today
        (`Memberships.left_over`). Else, with `more` (`_Pairs.beside`) or `spare`, one that is
        `counted` twice."""
        if (left := self._left_over(one, other, away, period)) is not None:
            return left
        if not more and not self.spare:
            return None
        # The same amounts in another cell or year give the same count.
        numbers = {side: at for at, side in enumerate(sorted(set().union(*(more or {}).values())))}
        added = {
            key: frozenset(numbers[side] for side in sides)
            for key, sides in sorted((more or {}).items())
        }
        asked = one, other, tuple(away), period, tuple(added.items())
        if asked not in self._counted:
            self._counted[asked] = self.counted(one, other, away, period, added)
        return self._counted[asked]

    def counted(
        self,
        one: _Key,
        other: _Key,
        away: Sequence[_Key],
        period: str | None,
        more: Mapping[_Key, frozenset[int]],
    ) -> tuple[set[str], str] | None:
        """The places or parties of `one` and `other` in a role, and a country or a party in both
        that is surely in two more of the amounts added than those of `away` it may be in, or one
        more with `spare`. The amounts of `more` count that differ from the two in that role alone,
        and at most `_MOST_WITNESSES` of what is in both are tried."""
        for index, name in enumerate(self.names):
            if name != PLACE_ROLE and name not in PARTY_ROLES:
                continue
            first, second = (self.search.text(name, key[index]) for key in (one, other))
            taken = [self.search.text(name, key[index]) for key in away]
            if first is None or second is None or None in taken:
                continue
            refs = Counter(cast("list[str]", taken))
            added = {
                text: sides
                for key, sides in more.items()
                if {(*each[:index], *each[index + 1 :]) for each in (one, other, key)}
                == {(*key[:index], *key[index + 1 :])}
                and (text := self.search.text(name, key[index])) is not None
            }
            tried: set[str] = set()
            if refs and not self.memberships.spent():
                self.memberships.ahead(name, first, second, refs)
            while len(tried) < _MOST_WITNESSES and not self.memberships.spent():
                left = self.memberships.left_over(name, first, second, tried, period)
                if left is None or left in tried:
                    break
                tried.add(left)
                self.steps += len(refs) + len(added)
                away_from = sum(
                    count for ref, count in refs.items() if not self._apart(name, left, ref)
                )
                sides = set[int]().union(
                    *(held for ref, held in added.items() if self._has(name, ref, left, period))
                )
                if max(2, len(sides)) - away_from >= (1 if self.spare else 2):
                    return {first, second}, left
        return None

    def _apart(self, name: str, member: str, ref: str) -> bool:
        """Whether `ref` surely has nothing of `member`, in any year."""
        return self.memberships.left_over(name, member, member, {ref}, None) is not None

    def _has(self, name: str, ref: str, member: str, period: str | None) -> bool:
        """Whether `ref` surely has all of `member`, in `period` or today."""
        if ref == member:
            return True
        if self.memberships.left_over(name, member, ref, (), period) != member:
            return False
        if period is None:
            return True
        one, other = sorted((member, ref))
        shared = self.memberships.shared_in(name, one, other, member, period)
        return shared is not None and not shared.doubt

    def _left_over(
        self, one: _Key, other: _Key, away: Sequence[_Key], period: str | None
    ) -> tuple[set[str], str] | None:
        for index, name in enumerate(self.names):
            if name != PLACE_ROLE and name not in PARTY_ROLES:
                continue
            first, second = (self.search.text(name, key[index]) for key in (one, other))
            taken = {self.search.text(name, key[index]) for key in away}
            if first is None or second is None or None in taken:
                continue
            refs = cast("set[str]", taken)
            if (left := self.memberships.left_over(name, first, second, refs, period)) is not None:
                return {first, second}, left
        return None


_UNREAD = CountedTwice()
"""Two amounts that may overlap only for a read that failed. It stays in this module, and `_surest`
gives `Cut.AGAIN` for it."""


def _described(
    search: _Search,
    names: Sequence[str],
    key: _Key,
    other: _Key,
    partners: Sequence[_Partners],
    *,
    period: str,
) -> CountedTwice | None:
    """The two amounts by a role they differ on, or by the first they have, `_UNREAD` where a read
    failed that would tell of them. `None` where they differ on no role and are of two variables,
    which is no overlap of places or parties."""
    roles = [
        index
        for index, name in enumerate(names)
        if (name == PLACE_ROLE or name in PARTY_ROLES) and key[index]
    ]
    differing = [index for index in roles if key[index] != other[index]]
    if not differing:
        variable = names.index(STAT_VAR_COLUMN) if STAT_VAR_COLUMN in names else None
        if not roles or (variable is not None and key[variable] != other[variable]):
            return None
        ref = search.text(names[roles[0]], key[roles[0]]) or ""
        return CountedTwice(refs=(ref, ref), member=ref, period=period, dimension=names[roles[0]])
    # The two share an amount only where they overlap on every role, so the least sure role decides.
    found = [
        (index, beside)
        for index in differing
        if (beside := partners[index].beside(key[index], other[index])) is not None
    ]
    index, beside = max(found, key=lambda each: each[1].doubt)
    if not beside.named:
        return _UNREAD
    one, two = sorted(search.text(names[index], code) or "" for code in (key[index], other[index]))
    return CountedTwice(
        refs=(one, two),
        member=beside.member,
        in_some_years=beside.in_some_years,
        period=period,
        dimension=names[index],
    )


def _partners(
    search: _Search, name: str, *, memberships: Memberships
) -> tuple[_Partners, Cut | None]:
    """The other values of the column `name` that overlap each of its values, and why not all were
    read (`_MOST_PAIRS`, `Memberships.spent`), `None` where they were."""
    held = search.held(name)
    pairs: dict[int, dict[int, _Beside]] = {}
    not_told: dict[int, list[tuple[frozenset[int], _Beside]]] = {}
    partners = _Partners(pairs=pairs, not_told=not_told)
    if name == REPORTING_ORGANISATION_COLUMN:
        # An amount that names no reporter may be any reporter's.
        if held and scalar_kernel("any", array_kernel("equal", search.column(name), 0)).as_py():
            pairs[0] = dict.fromkeys(held.values(), _Beside())
            pairs.update({code: {0: _Beside()} for code in held.values()})
        return partners, None
    if len(held) < 2:
        return partners, None
    taken = 0
    for found in _overlaps(search, name, list(held), memberships=memberships):
        if memberships.spent():
            return partners, Cut.AGAIN
        if isinstance(found, PlacesNotTold):
            taken += len(found.ones) + len(found.others)
            if taken > _MOST_PAIRS:
                return partners, Cut.LASTING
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
            return partners, Cut.LASTING
        one, other, beside = found
        pairs.setdefault(held[one], {})[held[other]] = beside
        pairs.setdefault(held[other], {})[held[one]] = beside
    return partners, None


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
        if memberships.series is None:
            pairs = party_overlaps(parties, members=memberships.parties)
        else:
            part_of = memberships.series.part_of
            pairs = chain(
                party_overlaps(parties, members=memberships.parties, part_of=part_of),
                _parts_reported_apart(search, name, parties, part_of=part_of),
            )
        for one, other, shared in pairs:
            yield one, other, _Beside(shared, None, overlap_doubt(shared, None))
    elif name == TIME_PERIOD_COLUMN:
        for one, other in _periods_that_meet(values):
            yield one, other, _Beside()
    else:
        for one, other in _variables_that_meet(values, variables=memberships.variables):
            yield one, other, _Beside()


def _parts_reported_apart(
    search: _Search, role: str, parties: Mapping[str, PartyCells], *, part_of: PartOf
) -> Iterator[tuple[str, str, None]]:
    """Every two of `parties`, neither a total, of which one is `part_of` the other, unless all the
    amounts of both are known to be of one dataset."""
    datasets = _datasets(search, role)
    for ref, cells in parties.items():
        for whole in part_of(ref):
            if whole not in parties or TOTAL_KIND in (cells.kind, parties[whole].kind):
                continue
            held = datasets[ref] | datasets[whole]
            if None in held or len(held) > 1:
                yield ref, whole, None


def _datasets(search: _Search, role: str) -> dict[str, set[str | None]]:
    """The datasets that the amounts of each party of `role` are of, `None` among them where an
    amount names none."""
    columns = [name for name in (role, PROVENANCE) if name in search.codes.column_names]
    rows = search.codes.select(columns).group_by(columns).aggregate([])
    found: dict[str, set[str | None]] = {}
    for party, *dataset in zip(*(rows.column(name).to_pylist() for name in columns), strict=True):
        if (ref := search.text(role, party)) is not None:
            found.setdefault(ref, set()).add(
                search.text(PROVENANCE, dataset[0]) if dataset else None
            )
    return found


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


type _Crossed = Callable[[int, Mapping[str, int], Mapping[str, int], int], Cut | None]
"""Whether an amount of another series may take away what two amounts share, given their `_KIND`,
the codes of each, and how many of their own series may."""


class _CutShort(Exception):
    """The time of the check, or its steps, are over."""

    def __init__(self, cut: Cut) -> None:
        super().__init__(cut)
        self.cut = cut


def _ranked(search: _Search) -> _Search:
    """`search` with codes in the order of the texts they stand for, whatever that of the rows."""
    texts = dict(search.texts)
    for name in search.names:
        order = array_kernel("sort_indices", texts[name])
        ranks = array_kernel("add", array_kernel("sort_indices", order), 1).cast(pa.int32())
        codes = pa.concat_arrays([pa.array([0], pa.int32()), ranks])
        search = search.with_column(name, codes.take(search.column(name)))
        texts[name] = texts[name].take(order)
    return replace(search, texts=texts)


def _whole(rows: pa.Table, name: str) -> pa.Array:
    return rows.column(name).combine_chunks()


def _bits(mask: int) -> Iterator[int]:
    """The numbers of the bits of `mask`, the least first."""
    while mask:
        least = mask & -mask
        yield least.bit_length() - 1
        mask ^= least


@dataclass(frozen=True, slots=True)
class _Kinship:
    """Two variables that may share amounts, the first the one that includes the other, and
    whether that is `sure`."""

    series: tuple[str, str]
    relation: SeriesRelation
    sure: bool
    bilateral: bool


class _Way(Enum):
    """How money that one amount counts as given to an organisation may be counted again in another,
    by the field of `SeriesRelated` that says so of their series."""

    GIVEN = "gives"
    """The other is what a donor that passes money on gives, to the one's recipient."""
    CORE = "core"
    """The same, where the one's recipient is such an organisation, whatever the other's is."""
    IMPUTED = "imputes"
    """The other is the one's donor's share of what the one's recipient gives."""


type _Turned = tuple[_Way, bool]
"""A way from the first of two amounts to the second, or with false from the second to the first."""

_TURNED: tuple[_Turned, ...] = tuple((way, on) for way in _Way for on in (True, False))

_LOOSENED = {
    _Way.GIVEN: frozenset({_DONOR_ROLE}),
    _Way.CORE: frozenset({_DONOR_ROLE, _RECIPIENT_ROLE}),
    _Way.IMPUTED: frozenset({_RECIPIENT_ROLE}),
}
"""The roles on which two amounts may be apart and one still count the other's money by a way."""


def _allowed(related: SeriesRelated, turned: _Turned) -> bool:
    """Whether two series may share amounts by a way."""
    way, on = turned
    first, second = cast("tuple[bool, bool]", getattr(related, way.value))
    return first if on else second


_PAIRS_PER_CLOCK = 64
"""The pairs of series related between two looks at the clock."""
_BLOCK = 8
"""How many `stat_var` cells, next to each other by name, are related to as many others by one question
(`SeriesFacts.relate_sums`), which settles every two of them where the blocks are apart. All the aid
to a country in a year has 643 series and 207,000 pairs, of which 6,600 are related one by one."""
_PAIRS_AFTER = 1_000
"""The most pairs of two sums related for a known relation once one that is not known is found."""


@dataclass(frozen=True, kw_only=True)
class _Relating:
    """How the series that two `stat_var` cells add up relate, each of the one with each of the
    other. A cell may add up thousands, so no answer relates every two where the two sums as wholes
    (`SeriesFacts.relate_sums`) or the first pairs give it."""

    facts: SeriesFacts
    spent: Callable[[], bool]

    def each(
        self, ones: Iterable[str], others: Collection[str]
    ) -> Iterator[tuple[tuple[str, str], SeriesRelated]]:
        """Each two with their relation.

        Raises:
            _CutShort: The time of the check is over.
        """
        held = sorted(others)
        for at, pair in enumerate(product(sorted(ones), held)):
            if at % _PAIRS_PER_CLOCK == _PAIRS_PER_CLOCK - 1 and self.spent():
                raise _CutShort(Cut.AGAIN)
            yield pair, self.facts.relate(*pair)

    def widest(self, ones: frozenset[str], others: frozenset[str]) -> SeriesRelated:
        if len(ones) == len(others) == 1:
            return self.facts.relate(*ones, *others)
        return self.facts.relate_sums(ones, others)

    def ways(
        self,
        ones: frozenset[str],
        others: frozenset[str],
        *,
        widest: SeriesRelated,
        among: Collection[_Way] = tuple(_Way),
    ) -> frozenset[_Turned]:
        """The ways of `among` by which some two may share amounts."""
        left = {turned for turned in _TURNED if turned[0] in among and _allowed(widest, turned)}
        found = set[_Turned]()
        for _, related in self.each(ones, others) if left else ():
            found |= {turned for turned in left if _allowed(related, turned)}
            left -= found
            if not left:
                break
        return frozenset(found)

    def nearest(
        self, ones: frozenset[str], others: frozenset[str]
    ) -> tuple[tuple[str, str], SeriesRelated] | None:
        """The first two that are not apart, one of a known relation before the rest, `None` where
        every two are apart."""
        if both := ones & others:
            shared = min(both)
            return (shared, shared), self.facts.relate(shared, shared)
        first, after = None, 0
        for pair, related in self.each(ones, others):
            if related.relation not in (SeriesRelation.APART, SeriesRelation.NOT_KNOWN):
                return pair, related
            if first is None and related.relation is SeriesRelation.NOT_KNOWN:
                first = pair, related
            after += first is not None
            if after > _PAIRS_AFTER:
                break
        return first


@dataclass(kw_only=True)
class _Passing:
    """Which donors of a search pass money on (`SeriesFacts.passes_on`), and which recipients are
    such organisations or may have some (`SeriesFacts.receives_core`), each asked once. A donor or a
    recipient that an amount leaves out may be any.

    With `by_donor`, one organisation does not pass on what another is given where the two are known
    to give under their own names. No publisher says that none of it reaches the second, so a check
    that refuses a figure for what is apart leaves it off."""

    search: _Search
    names: Sequence[str]
    facts: SeriesFacts
    by_donor: bool
    donors: dict[int, PassesOn] = field(default_factory=dict, init=False)
    recipients: dict[int, bool] = field(default_factory=dict, init=False)
    _from: dict[tuple[int, int], bool] = field(default_factory=dict, init=False)

    def ways(self, one: Sequence[int], other: Sequence[int]) -> Iterator[_Turned]:
        """The ways that the donors and recipients of two amounts leave open, given their codes in
        the columns `names`."""
        donor, recipient = self._at
        for on, giver, passer in ((True, one, other), (False, other, one)):
            passed = False
            if donor is not None:
                held = self.passes(passer[donor])
                passed = held is PassesOn.SOME or (
                    held is PassesOn.ITSELF and giver[donor] != passer[donor]
                )
            if passed:
                yield _Way.GIVEN, on
            if recipient is not None and self.receives(giver[recipient]):
                if passed and (
                    not self.by_donor
                    or donor is None
                    or self._receives_from(giver[recipient], passer[donor])
                ):
                    yield _Way.CORE, on
                yield _Way.IMPUTED, on

    @cached_property
    def _at(self) -> tuple[int | None, int | None]:
        donor, recipient = (
            self.names.index(role) if role in self.names else None
            for role in (_DONOR_ROLE, _RECIPIENT_ROLE)
        )
        return donor, recipient

    def passes(self, donor: int) -> PassesOn:
        if donor not in self.donors:
            ref = self.search.text(_DONOR_ROLE, donor)
            self.donors[donor] = PassesOn.SOME if ref is None else self.facts.passes_on(ref)
        return self.donors[donor]

    def receives(self, recipient: int) -> bool:
        if recipient not in self.recipients:
            ref = self.search.text(_RECIPIENT_ROLE, recipient)
            self.recipients[recipient] = ref is None or self.facts.receives_core(ref, None)
        return self.recipients[recipient]

    def _receives_from(self, recipient: int, donor: int) -> bool:
        """`receives` where what the recipient gives is named as the donor's."""
        if (recipient, donor) not in self._from:
            to = self.search.text(_RECIPIENT_ROLE, recipient)
            by = self.search.text(_DONOR_ROLE, donor)
            self._from[recipient, donor] = to is None or self.facts.receives_core(to, by)
        return self._from[recipient, donor]


@dataclass(kw_only=True)
class _Kin:
    """How the `stat_var` cells of a search relate, each two asked once. A set of cells is a whole
    number with the bit of each code. `met` are those that a cell may share amounts with, `sure`
    those of them that a figure is refused for, and `same` those with a variable in common, which
    are compared as one series. `bilateral` are those for which one is refused only of a donor whose
    aid is all bilateral. By each of the `ways` that the donors and recipients of the search leave
    open, `again` has those that may count again money that a cell counts as given, itself among them,
    and the reverse."""

    search: _Search
    memberships: Memberships
    facts: SeriesFacts
    ways: frozenset[_Way]
    met: dict[int, int] = field(default_factory=dict, init=False)
    sure: dict[int, int] = field(default_factory=dict, init=False)
    bilateral: dict[int, int] = field(default_factory=dict, init=False)
    same: dict[int, int] = field(default_factory=dict, init=False)
    again: dict[_Turned, dict[int, int]] = field(
        default_factory=lambda: {turned: {} for turned in _TURNED}, init=False
    )
    _asked: dict[int, int] = field(default_factory=dict, init=False)
    _blocks: dict[int, frozenset[str]] = field(default_factory=dict, init=False)
    _apart: dict[tuple[int, int], bool] = field(default_factory=dict, init=False)
    _found: dict[tuple[int, int], _Kinship] = field(default_factory=dict, init=False)
    _variables: dict[int, frozenset[str]] = field(default_factory=dict, init=False)

    def ask(self, mask: int) -> bool:
        """Whether two cells of `mask` may share amounts, or one with itself of two donors, each two
        of them asked, alone or in two blocks that are apart.

        Raises:
            _CutShort: The time of the check is over.
        """
        if self.memberships.spent():
            raise _CutShort(Cut.AGAIN)
        blocks: dict[int, int] = {}
        for code in _bits(mask):
            blocks[code // _BLOCK] = blocks.get(code // _BLOCK, 0) | 1 << code
        for code in _bits(mask):
            asked = self._asked.get(code, 0 if self.ways else 1 << code)
            if not (new := mask & ~asked):
                continue
            if self.memberships.spent():
                raise _CutShort(Cut.AGAIN)
            at = code // _BLOCK
            for beside, held in blocks.items():
                if not (left := held & new):
                    continue
                # One question of two blocks costs as much as one of two cells, or more.
                many = blocks[at].bit_count() * held.bit_count() >= _BLOCK
                if many and at != beside and self._are_apart(at, beside):
                    continue
                for other in _bits(left):
                    self._relate(*sorted((code, other)))
                    before = self._asked.get(other, 0 if self.ways else 1 << other)
                    self._asked[other] = before | 1 << code
            self._asked[code] = asked | new
        return any(
            held.get(code, 0) & mask
            for held in (self.met, *self.again.values())
            for code in _bits(mask)
        )

    def _are_apart(self, one: int, other: int) -> bool:
        """Whether every cell of one block shares nothing with any of another, by any of the
        `ways`, each two blocks asked once.

        Raises:
            _CutShort: The time of the check is over.
        """
        key = min(one, other), max(one, other)
        if key not in self._apart:
            if self.memberships.spent():
                raise _CutShort(Cut.AGAIN)
            related = self.facts.relate_sums(*(self._of_block(each) for each in key))
            self._apart[key] = related.relation is SeriesRelation.APART and not any(
                _allowed(related, turned) for turned in _TURNED if turned[0] in self.ways
            )
        return self._apart[key]

    def _of_block(self, block: int) -> frozenset[str]:
        """The variables that the cells of a block add up. The code 0 is of no cell."""
        if block not in self._blocks:
            last = len(self.search.texts[STAT_VAR_COLUMN])
            codes = range(max(block * _BLOCK, 1), min((block + 1) * _BLOCK, last + 1))
            self._blocks[block] = frozenset().union(*map(self._added_up, codes))
        return self._blocks[block]

    def pairs(self, mask: int, other: int) -> Iterator[tuple[int, int]]:
        """Each cell of `mask` with each of `other` it may share amounts with."""
        for code in _bits(mask):
            for beside in _bits(self.met.get(code, 0) & other):
                yield code, beside

    def sure_pairs(self, mask: int, other: int, *, bilateral: bool) -> Iterator[tuple[int, int]]:
        """Those that a figure is refused for, with `bilateral` that of a donor whose aid is."""
        for code in _bits(mask):
            held = self.sure.get(code, 0) | (self.bilateral.get(code, 0) if bilateral else 0)
            for beside in _bits(held & other):
                yield code, beside

    def touching(self, code: int) -> int:
        """The cells that may have an amount of `code`, itself among them."""
        return self.met.get(code, 0) | self.same.get(code, 0) | 1 << code

    def of(self, one: int, other: int) -> _Kinship:
        return self._found[min(one, other), max(one, other)]

    def _relate(self, one: int, other: int) -> None:
        ones, others = (self._added_up(code) for code in (one, other))
        widest = self._relating.widest(ones, others)
        if self.ways:
            for way, on in self._relating.ways(ones, others, widest=widest, among=self.ways):
                for held, code, beside in (
                    (self.again[way, on], one, other),
                    (self.again[way, not on], other, one),
                ):
                    held[code] = held.get(code, 0) | 1 << beside
        if one == other:
            return
        if ones & others:
            self._mark(self.same, one, other)
            return
        if widest.relation is SeriesRelation.APART:
            return
        # Of a cell that adds up several variables, it is not known which its amount has.
        alone = len(ones) == len(others) == 1
        nearest = self._relating.nearest(ones, others)
        best = None if nearest is None else self._kinship(*nearest, alone=alone)
        if best is None:
            return
        self._found[one, other] = best
        self._mark(self.met, one, other)
        if best.sure:
            self._mark(self.sure, one, other)
        if best.bilateral:
            self._mark(self.bilateral, one, other)

    @cached_property
    def _relating(self) -> _Relating:
        return _Relating(facts=self.facts, spent=self.memberships.spent)

    @staticmethod
    def _kinship(series: tuple[str, str], found: SeriesRelated, *, alone: bool) -> _Kinship:
        relation = found.relation
        if relation is SeriesRelation.INSIDE:
            relation, series = SeriesRelation.INCLUDES, (series[1], series[0])
        known = relation is not SeriesRelation.NOT_KNOWN
        return _Kinship(
            series,
            relation,
            sure=alone and known and found.refuses,
            bilateral=alone and known and found.bilateral,
        )

    def _added_up(self, code: int) -> frozenset[str]:
        if code not in self._variables:
            text = self.search.text(STAT_VAR_COLUMN, code) or ""
            self._variables[code] = self.memberships.variables(text)
        return self._variables[code]

    @staticmethod
    def _mark(held: dict[int, int], one: int, other: int) -> None:
        held[one] = held.get(one, 0) | 1 << other
        held[other] = held.get(other, 0) | 1 << one


@dataclass(frozen=True, slots=True)
class _Box:
    """The amounts of a cell, with no difference between them, that differ in their series alone.
    `series` has the bit of each. `side` is that of amounts in doubt, from 1, of which a value
    counts one, and 0 for the rest. An amount taken away more than once is in as many boxes."""

    cell: int
    period: int
    key: _Key
    series: int
    part: bool = False
    side: int = 0


@dataclass(frozen=True, slots=True)
class _Link:
    """How two boxes that agree on all but their series, donors and recipients may share amounts:
    `meets`, as those of one donor and recipient or of two that overlap, and by the `ways` that
    money one counts as given may be counted again."""

    meets: bool
    ways: tuple[_Turned, ...] = ()


_BOX = "box"
_SET = "set"
_STEPS_AFTER = 100_000
"""The most boxes compared for a surer finding once there is one."""


def _beside_any(partners: _Partners, passing: Mapping[int, bool]) -> _Partners:
    """`partners` with each code of `passing` that is true beside every other there."""
    why = _Beside(doubt=2, named=False)
    every = frozenset(passing)
    some = frozenset(code for code, held in passing.items() if held)
    return _Partners(
        pairs=partners.pairs,
        not_told={
            code: [*partners.not_told.get(code, ()), (every if code in some else some, why)]
            for code in every
        },
    )


class SeriesCheck:
    """What the cells of `added` count twice under two different series, or with `taken_away` take
    away twice. `Memberships.series` must be there. No two amounts are read one at a time: those
    that differ in their series alone are one `_Box`."""

    def __init__(
        self, added: Sequence[Added], *, memberships: Memberships, taken_away: bool = False
    ) -> None:
        assert memberships.series is not None
        self._memberships = memberships
        self._facts = memberships.series
        self._taken_away = taken_away
        self._steps = 0
        self._cut: Cut | None = None
        self._last: tuple[int, list[_Box]] | None = None
        self._reached: dict[tuple[int, int, _Key], list[tuple[_Box, _Link]]] = {}
        self._paid: dict[tuple[int, int, int], Pays] = {}
        search = _named_once(_ranked(_coded(added, turned=taken_away)), memberships=memberships)
        # The rows of the cells the check needs come back in `_read`, and no others are held.
        self._search = replace(search, codes=search.codes.schema.empty_table())
        self._names = [
            name for name in self._search.names if name not in (STAT_VAR_COLUMN, TIME_PERIOD_COLUMN)
        ]
        self._donor_at = self._names.index(_DONOR_ROLE) if _DONOR_ROLE in self._names else None
        self._passing = _Passing(
            search=self._search, names=self._names, facts=self._facts, by_donor=True
        )
        self._ways = self._left_open(search)
        self._loosened = frozenset[str]().union(*(_LOOSENED[way] for way in self._ways))
        self._kin = _Kin(
            search=self._search, memberships=memberships, facts=self._facts, ways=self._ways
        )
        self._bilateral: dict[int, bool] = {}
        self._sets: list[int] = []
        self._added = self._taken = pa.table({_CELL: pa.array([], pa.int32())})
        try:
            self._read(search)
        except _CutShort as short:
            self._cut = short.cut

    def _read(self, search: _Search) -> None:
        """Reads the boxes of the cells of `search` that have two series that may share amounts."""
        search = search.of(array_kernel("not_equal", search.column(STAT_VAR_COLUMN), 0))
        search = search.of(self._with_two(search))
        if not search.codes.num_rows:
            return
        cells, kinds, sets = _masks(
            search.column(_CELL), search.column(STAT_VAR_COLUMN), memberships=self._memberships
        )
        meeting = pa.array([kind for kind, held in enumerate(sets) if self._kin.ask(held)])
        if not len(meeting):
            return
        kept = cells.filter(array_kernel("is_in", kinds, value_set=meeting.cast(kinds.type)))
        search = _settled(search.of(array_kernel("is_in", search.column(_CELL), value_set=kept)))
        if not search.codes.num_rows:
            return
        self._search = search
        doubt = array_kernel("not_equal", search.column(_DOUBT), 0)
        side = array_kernel("add", dense(search.column(_SIDE))[0], 1)
        side = array_kernel("if_else", doubt, side, pa.scalar(0, side.type))
        columns = [_CELL, _TAKEN, _PART, _SIDE, _DIFFERENCE, TIME_PERIOD_COLUMN, *self._names]
        search = search.with_column(_SIDE, side.cast(pa.int32()))
        boxes = search.key(*columns)
        if _any_marked(search, _TAKEN):
            taken = array_kernel("equal", search.column(_TAKEN), 1)
            again = _ordinals(search.key(*columns, STAT_VAR_COLUMN))
            again = array_kernel("if_else", taken, again, pa.scalar(0, pa.int32()))
            above = scalar_kernel("max", again).as_py() + 1
            parts = [([dense(boxes)[0]], len(boxes) + 1), ([again], above)]
            boxes = combined(parts, counts=(len(boxes),))[0]
        boxes = dense(boxes)[0]
        held, kinds, self._sets = _masks(
            boxes, search.column(STAT_VAR_COLUMN), memberships=self._memberships
        )
        rows = search.codes.select(columns).append_column(_BOX, boxes)
        rows = rows.group_by([_BOX, *columns]).aggregate([])
        kinds = kinds.take(array_kernel("index_in", _whole(rows, _BOX), value_set=held))
        rows = rows.append_column(_SET, kinds)
        order = [_CELL, TIME_PERIOD_COLUMN, *self._names, _PART, _SIDE]
        rows = rows.sort_by([(name, "ascending") for name in order]).combine_chunks()
        taken = array_kernel("equal", _whole(rows, _TAKEN), 1)
        self._taken = rows.filter(taken).combine_chunks()
        self._added = rows.filter(array_kernel("invert", taken)).combine_chunks()

    def _left_open(self, search: _Search) -> frozenset[_Way]:
        """The ways that some donor and recipient of `search` leave open. An amount that names none,
        beside one that does, may be of any."""
        for name, ask in (
            (_DONOR_ROLE, self._passing.passes),
            (_RECIPIENT_ROLE, self._passing.receives),
        ):
            if name in self._names and search.held(name):
                for code in search.column(name).unique().to_pylist():
                    ask(cast("int", code))
        ways = set[_Way]()
        if any(held is not PassesOn.NO for held in self._passing.donors.values()):
            ways.add(_Way.GIVEN)
        if any(self._passing.recipients.values()):
            ways |= {_Way.IMPUTED, *([_Way.CORE] if ways else [])}
        return frozenset(ways)

    def _with_two(self, search: _Search) -> pa.Array:
        """The rows of the cells that have two series, or two donors or recipients of one that may
        count again money it counts as given."""
        cells, series = search.column(_CELL), search.column(STAT_VAR_COLUMN)
        several = _on_several(cells, series)
        if not self._ways:
            return several
        codes = set(search.held(STAT_VAR_COLUMN).values())
        again = [code for code in codes if self._kin.ask(1 << code)]
        rows = array_kernel("is_in", series, value_set=pa.array(again, series.type))
        held = search.of(rows)
        parties = held.key(*(name for name in self._names if name in self._loosened))
        cells_held = held.column(_CELL)
        cells_held = cells_held.filter(_on_several(cells_held, parties))
        return array_kernel("or_", several, array_kernel("is_in", cells, value_set=cells_held))

    def certain(self) -> Checked[CountedTwice]:
        """Two series of one box that a figure is refused for adding, with nothing taken away that
        may be in both."""
        if not self._added.num_rows:
            return Checked(cut=self._cut)
        plain = array_kernel(
            "and_",
            array_kernel("equal", _whole(self._added, _PART), 0),
            array_kernel("equal", _whole(self._added, _SIDE), 0),
        )
        rows = self._added.filter(plain)
        found = self._certain(rows, bilateral=False)
        if found.found is not None or not self._kin.bilateral or self._donor_at is None:
            return found
        donors = _whole(rows, _DONOR_ROLE)
        held = cast("list[int]", donors.unique().to_pylist())
        codes = [code for code in held if self._gives_bilaterally(code)]
        rows = rows.filter(array_kernel("is_in", donors, value_set=pa.array(codes, donors.type)))
        by_donor = self._certain(rows, bilateral=True)
        return by_donor if by_donor.found else Checked(cut=surer_cut(found.cut, by_donor.cut))

    def _certain(self, rows: pa.Table, *, bilateral: bool) -> Checked[CountedTwice]:
        """`certain` for the boxes `rows`, with `bilateral` those of donors whose aid is."""
        sure: dict[int, tuple[int, int]] = {}
        for kind, held in enumerate(self._sets):
            if self._memberships.spent():
                return Checked(cut=Cut.AGAIN)
            pair = next(self._kin.sure_pairs(held, held, bilateral=bilateral), None)
            if pair is not None:
                sure[kind] = pair
        kinds = pa.array(list(sure), _whole(rows, _SET).type)
        rows = rows.filter(array_kernel("is_in", _whole(rows, _SET), value_set=kinds))
        if not rows.num_rows:
            return Checked()
        if not self._taken.num_rows:
            held = set(_whole(rows, _SET).unique().to_pylist())
            one, other = min(pair for kind, pair in sure.items() if kind in held)
            both = 1 << one | 1 << other
            having = [kind for kind in sure if self._sets[kind] & both == both]
            value_set = pa.array(having, _whole(rows, _SET).type)
            rows = rows.filter(array_kernel("is_in", _whole(rows, _SET), value_set=value_set))
            period = scalar_kernel("min", _whole(rows, TIME_PERIOD_COLUMN)).as_py()
            return Checked(self._of_series(self._kin.of(one, other), period, certain=True))
        self._steps = 0
        try:
            for box in self._boxes(rows):
                for one, other in self._kin.sure_pairs(box.series, box.series, bilateral=bilateral):
                    self._step()
                    if other < one:
                        continue
                    if self._stands(box, box, one, other):
                        kin = self._kin.of(one, other)
                        return Checked(self._of_series(kin, box.period, certain=True))
        except _CutShort as short:
            return Checked(cut=short.cut)
        return Checked()

    def _gives_bilaterally(self, donor: int) -> bool:
        if donor not in self._bilateral:
            ref = self._search.text(_DONOR_ROLE, donor)
            self._bilateral[donor] = ref is not None and self._facts.gives_bilaterally(ref)
        return self._bilateral[donor]

    def possible(self) -> Checked[CountedTwice]:
        """Two amounts of different series that a value may count twice, the surest found: two
        places or parties that overlap, of series that surely do, before the rest."""
        if self._cut is not None or not self._added.num_rows:
            return Checked(cut=self._cut)
        best: CountedTwice | None = None
        self._steps = 0
        try:
            for boxes in self._cells(self._added):
                for one, other, link in self._meeting(boxes):
                    pair, surely = None, False
                    if link.meets:
                        at = self._donor_at
                        bilateral = at is not None and all(
                            self._gives_bilaterally(box.key[at]) for box in (one, other)
                        )
                        pair = next(
                            self._kin.sure_pairs(one.series, other.series, bilateral=bilateral),
                            None,
                        )
                        surely = pair is not None
                        pair = pair or next(self._kin.pairs(one.series, other.series), None)
                    found = self._of_groups(one, other, *pair) if pair and surely else None
                    if found is None and best is None:
                        found = (
                            self._counted_again(one, other, link)
                            if pair is None
                            else self._of_series(self._kin.of(*pair), one.period, certain=False)
                        )
                    if found is not None and (best is None or found.doubt < best.doubt):
                        self._steps = max(self._steps, _MOST_STEPS - _STEPS_AFTER)
                        best = found
                        if found.doubt:
                            best = self._of_funder(found, one, other, boxes)
                    if best is not None and (
                        not best.doubt or not (self._kin.sure or self._kin.bilateral)
                    ):
                        return Checked(best, _short(self._partners) if best.doubt else None)
        except _CutShort as short:
            return Checked(best, short.cut)
        return Checked(best, None if best is None else _short(self._partners))

    def crossed(self, near: _Search) -> _Crossed | None:
        """Tells for two amounts of `near`, of one series, why what they share is open: one of
        another may take it away, or that could not be told. `None` where nothing of another series
        is taken away."""
        if not self._taken.num_rows:
            return None
        others = [name for name in near.names if not _can_overlap(name)]
        stated: dict[int, dict[str, int]] = {}

        def of_kind(kind: int) -> dict[str, int]:
            if kind not in stated:
                at = scalar_kernel("index", near.column(_KIND), kind).as_py()
                stated[kind] = near.codes.select([_OWN, *others]).slice(at, 1).to_pylist()[0]
            return stated[kind]

        def crossed(
            kind: int, one: Mapping[str, int], other: Mapping[str, int], alike: int
        ) -> Cut | None:
            shared = of_kind(kind)
            first, second = (
                _Box(
                    cell=shared[_OWN],
                    period=cells[TIME_PERIOD_COLUMN],
                    key=tuple(cells.get(name) or shared.get(name, 0) for name in self._names),
                    series=1 << cells[STAT_VAR_COLUMN],
                )
                for cells in (one, other)
            )
            codes = one[STAT_VAR_COLUMN], other[STAT_VAR_COLUMN]
            own = first.series | second.series
            for code in codes:
                own |= self._kin.same.get(code, 0)
            try:
                count = self._taking(first, second, *codes, but=own)
            except _CutShort as short:
                return short.cut
            crosses = count > 0 and not (self._taken_away and count + alike <= 1)
            return Cut.LASTING if crosses else None

        self._steps = 0
        return crossed

    def _step(self, count: int = 1) -> None:
        self._steps += count
        if self._memberships.spent():
            raise _CutShort(Cut.AGAIN)
        if self._steps > _MOST_STEPS:
            raise _CutShort(Cut.LASTING)

    def _boxes(self, rows: pa.Table) -> Iterator[_Box]:
        columns = [_CELL, TIME_PERIOD_COLUMN, _SET, _PART, _SIDE, *self._names]
        for batch in rows.select(columns).to_batches(max_chunksize=_ROWS_AHEAD):
            for cell, period, kind, part, side, *key in zip(
                *(column.to_pylist() for column in batch.columns), strict=True
            ):
                yield _Box(cell, period, tuple(key), self._sets[kind], bool(part), side)

    def _cells(self, rows: pa.Table) -> Iterator[list[_Box]]:
        for _, boxes in groupby(self._boxes(rows), key=lambda box: box.cell):
            yield list(boxes)

    def _taken_from(self, cell: int) -> list[_Box]:
        """What is taken away in a cell, its rows found by their order."""
        if self._last is None or self._last[0] != cell:
            cells = _whole(self._taken, _CELL)
            start, end = (
                find(range(len(cells)), cell, key=lambda at: cells[at].as_py())
                for find in (bisect_left, bisect_right)
            )
            self._last = cell, list(self._boxes(self._taken.slice(start, end - start)))
            self._reached.clear()
        return self._last[1]

    def _taking(self, one: _Box, other: _Box, first: int, second: int, *, but: int = 0) -> int:
        """How many amounts are taken away that may overlap both that of the series `first` in one
        box and that of `second` in the other, less those of the series `but` as one donor's."""
        held = self._taken_from(one.cell)
        at = one.cell, one.period, one.key
        if at not in self._reached:
            self._step(len(held))
            self._reached[at] = [
                (box, link) for box in held if (link := self._link(one, box, ever=True)) is not None
            ]
        found = 0
        for box, link in self._reached[at]:
            self._step()
            both = box.series & self._beside_series(first, link, but=but)
            if not both:
                continue
            if (one.period, one.key) != (other.period, other.key):
                link = self._link(other, box, ever=True)
            if link is not None:
                found += (both & self._beside_series(second, link, but=but)).bit_count()
        return found

    def _beside_series(self, code: int, link: _Link, *, but: int = 0) -> int:
        """The series that an amount of `code` may share amounts with in a box it has `link` to."""
        found = self._kin.touching(code) & ~but if link.meets else 0
        for turned in link.ways:
            found |= self._kin.again[turned].get(code, 0)
        return found

    def _stands(self, one: _Box, other: _Box, first: int, second: int) -> bool:
        """Whether two amounts of the series `first` and `second` are surely left counted twice. One
        amount that is added leaves two taken away once too often."""
        if not self._taken.num_rows:
            return True
        return self._taking(one, other, first, second) <= int(self._taken_away)

    @cached_property
    def _partners(self) -> dict[str, tuple[_Partners, Cut | None]]:
        nothing = _Partners(pairs={}, not_told={})
        return {
            name: _partners(self._search, name, memberships=self._memberships)
            if _can_overlap(name)
            else (nothing, None)
            for name in (TIME_PERIOD_COLUMN, *self._names)
        }

    @cached_property
    def _loose(self) -> bool:
        """Whether two amounts may overlap that no `_Partners` tell of: one leaves out a column the
        other states, or not all overlaps were read."""
        return any(
            short is not None
            or (
                name != REPORTING_ORGANISATION_COLUMN
                and scalar_kernel("min", self._search.column(name)).as_py() == 0
                and scalar_kernel("max", self._search.column(name)).as_py() > 0
            )
            for name, (_, short) in self._partners.items()
        )

    @cached_property
    def _near(self) -> _Near:
        # Any donor may have given to one that passes money on, and what one recipient got may be
        # counted again as money to any other.
        passing = {
            _DONOR_ROLE: {
                code: held is not PassesOn.NO for code, held in self._passing.donors.items()
            },
            _RECIPIENT_ROLE: self._passing.recipients,
        }
        return _Near(
            columns=[
                _beside_any(self._partners[name][0], passing[name])
                if name in self._loosened
                else self._partners[name][0]
                for name in self._names
            ]
        )

    def _beside(self, name: str, one: int, other: int) -> _Beside | None:
        """How two codes of a column overlap, one that names nothing where either is left out or
        not all were read, and `None` where they are apart."""
        if one == other:
            return _Beside()
        partners, short = self._partners[name]
        if (found := partners.beside(one, other)) is not None:
            return found
        return None if one and other and short is None else _Beside(doubt=2, named=False)

    def _link(self, one: _Box, other: _Box, *, ever: bool = False) -> _Link | None:
        """How two boxes may share amounts, `None` where they are apart whatever their series.
        `ever` reads the past members of parties too."""
        apart = set[str]()
        for name, code, against in (
            (TIME_PERIOD_COLUMN, one.period, other.period),
            *zip(self._names, one.key, other.key, strict=True),
        ):
            if self._meet(name, code, against, ever=ever):
                continue
            if name not in self._loosened:
                return None
            apart.add(name)
        ways = (
            tuple(
                (way, on)
                for way, on in self._passing.ways(one.key, other.key)
                if way in self._ways and apart <= _LOOSENED[way]
            )
            if self._ways
            else ()
        )
        return _Link(not apart, ways) if ways or not apart else None

    def _meet(self, name: str, one: int, other: int, *, ever: bool) -> bool:
        return self._beside(name, one, other) is not None or (
            ever
            and name in PARTY_ROLES
            and self._memberships.may_meet(
                name, self._search.text(name, one) or "", self._search.text(name, other) or ""
            )
        )

    def _meeting(self, boxes: Sequence[_Box]) -> Iterator[tuple[_Box, _Box, _Link]]:
        """Every two of the `boxes` of a cell that overlap but for their series, each with itself
        too, and no two amounts in doubt of which a value counts one."""
        by_period: dict[int, dict[_Key, list[int]]] = {}
        for at, box in enumerate(boxes):
            if not box.side:
                self._step()
                if (link := self._link(box, box)) is not None:
                    yield box, box, link
            by_period.setdefault(box.period, {}).setdefault(box.key, []).append(at)
        if len(boxes) < 2:
            return
        for at, one in enumerate(boxes):
            for other in self._others(at, boxes, by_period):
                self._step()
                if one.side and one.side == other.side:
                    continue
                if (link := self._link(one, other)) is not None:
                    yield one, other, link

    def _others(
        self, at: int, boxes: Sequence[_Box], by_period: Mapping[int, Mapping[_Key, list[int]]]
    ) -> Iterator[_Box]:
        """The boxes after the one `at` that may overlap it."""
        if self._loose:
            yield from boxes[at + 1 :]
            return
        one = boxes[at]
        for period in (one.period, *self._partners[TIME_PERIOD_COLUMN][0].of(one.period)):
            held = by_period.get(period, {})
            before = self._near.steps
            keys = self._near.of(one.key, held)
            self._step(self._near.steps - before)
            yield from (boxes[each] for key in sorted(keys) for each in held[key] if each > at)

    def _counted_again(self, one: _Box, other: _Box, link: _Link) -> CountedTwice | None:
        """Two amounts of which one may count again money that the other counts as given."""
        for (way, on), code in product(link.ways, _bits(one.series)):
            beside = other.series & self._kin.again[way, on].get(code, 0)
            loosened = [at for at, name in enumerate(self._names) if name in _LOOSENED[way]]
            if all(one.key[at] == other.key[at] for at in loosened):
                # One series of one donor, and of one recipient where that may differ, is one amount.
                beside &= ~(1 << code | self._kin.same.get(code, 0))
            if not beside:
                continue
            series = (code, next(_bits(beside)))
            first, second = (self._search.text(STAT_VAR_COLUMN, each) or "" for each in series)
            found = CountedTwice(
                period=self._search.text(TIME_PERIOD_COLUMN, one.period) or "",
                taken_away=self._taken_away,
                dimension=STAT_VAR_COLUMN,
                series=(first, second),
                relation=SeriesRelation.NOT_KNOWN,
            )
            if way is _Way.IMPUTED or self._donor_at is None:
                return found
            ours, theirs = (
                self._search.text(_DONOR_ROLE, box.key[self._donor_at]) for box in (one, other)
            )
            if self._pays(*((one, other) if on else (other, one))) is Pays.NO:
                continue
            donors = (ours, theirs) if ours and theirs else ()
            return replace(found, dimension=_DONOR_ROLE, donors=donors)
        return None

    def _of_funder(
        self, found: CountedTwice, one: _Box, other: _Box, boxes: Sequence[_Box]
    ) -> CountedTwice:
        """`found`, which is in doubt, or in its place that a donor of the `boxes` pays for what
        another gives: for one of `one` and `other` before the rest."""
        at = self._donor_at
        if at is None:
            return found
        better: CountedTwice | None = None
        try:
            for passer in dict.fromkeys((one, other, *boxes)):
                self._step()
                if self._passing.passes(passer.key[at]) is not PassesOn.ITSELF:
                    continue
                for giver in boxes:
                    self._step()
                    if self._pays(giver, passer) is not Pays.YES:
                        continue
                    link = self._link(giver, passer)
                    again = None if link is None else self._counted_again(giver, passer, link)
                    if again is None or not again.donors:
                        continue
                    if self._counts_payment(giver, passer, again):
                        return replace(again, funded=True)
                    better = better or again
        except _CutShort:
            pass
        return found if better is None or not found.donors else better

    def _pays(self, giver: _Box, passer: _Box) -> Pays:
        """Whether the donor of one box pays for what that of another gives (`SeriesFacts.funds`)."""
        at = cast("int", self._donor_at)
        asked = giver.key[at], passer.key[at], giver.period
        if asked not in self._paid:
            donor, through = (self._search.text(_DONOR_ROLE, code) for code in asked[:2])
            period = self._search.text(TIME_PERIOD_COLUMN, giver.period) or ""
            self._paid[asked] = (
                self._facts.funds(donor, through, period) if donor and through else Pays.NOT_KNOWN
            )
        return self._paid[asked]

    def _counts_payment(self, giver: _Box, passer: _Box, found: CountedTwice) -> bool:
        """Whether the two series of `found` surely count what the donor of one box pays that of the
        other, and what is made of it. Nothing is sure of an amount that a value may not count, or
        beside others that are taken away."""
        if giver.side or passer.side or self._taken.num_rows:
            return False
        given, passed = (self._memberships.variables(each) for each in found.series)
        to, by = (
            self._search.text(_RECIPIENT_ROLE, box.key[self._names.index(_RECIPIENT_ROLE)])
            if _RECIPIENT_ROLE in self._names
            else None
            for box in (giver, passer)
        )
        return self._facts.counts_payment(given, to, passed, by)

    def _of_series(self, kin: _Kinship, period: int, *, certain: bool) -> CountedTwice:
        return CountedTwice(
            period=self._search.text(TIME_PERIOD_COLUMN, period) or "",
            taken_away=self._taken_away,
            dimension=STAT_VAR_COLUMN,
            series=kin.series,
            relation=kin.relation,
            certain=certain,
        )

    def _of_groups(self, one: _Box, other: _Box, first: int, second: int) -> CountedTwice | None:
        """Two boxes of series that surely share amounts, by the places or parties that differ:
        `None` where none do, or where more than that is not sure."""
        differing = [
            (name, self._beside(name, code, against))
            for name, code, against in zip(self._names, one.key, other.key, strict=True)
            if code != against
        ]
        if one.side or other.side or not differing:
            return None
        if any(
            beside is None or not beside.named or not (name == PLACE_ROLE or name in PARTY_ROLES)
            for name, beside in differing
        ):
            return None
        when, then = (
            self._search.text(TIME_PERIOD_COLUMN, box.period) or "" for box in (one, other)
        )
        if (when == "") != (then == "") or not self._stands(one, other, first, second):
            return None
        columns = [self._partners[name][0] for name in self._names]
        found = _described(self._search, self._names, one.key, other.key, columns, period=when)
        if found is None:
            return None
        found = _in_the_period(
            self._search,
            self._names,
            columns,
            self._memberships,
            found,
            one.key,
            other.key,
            _later_start(when, then),
        )
        if found is None:
            return None
        kin = self._kin.of(first, second)
        return replace(found, taken_away=self._taken_away, series=kin.series, relation=kin.relation)


class _Lie(Enum):
    """How an amount of a part lies to one of its whole."""

    INSIDE = auto()
    APART = auto()
    """The two share nothing, on a fact that may refuse the share."""
    HOLDS = auto()
    """The part's has all of the whole's, on such a fact, and the two differ in their series
    alone."""
    SOME = auto()
    """The two share some, and the rest of the part's is not known to be in the whole's."""
    NOT_KNOWN = auto()


type _Codes = tuple[int, ...]
"""The codes of an amount in the columns compared."""


@dataclass(frozen=True, slots=True)
class _SeriesLie:
    """How the series of an amount of a part lies to that of one of its whole, whether that is
    `sure`, or so for `bilateral` aid alone, and the `ways` in which either may count money that the
    other counts as given. `ratio` says that the two are of different subjects
    (`SeriesRelated.ratio`)."""

    lie: _Lie
    sure: bool
    bilateral: bool = False
    ways: frozenset[_Turned] = frozenset()
    ratio: bool = False


@dataclass(slots=True)
class _Whole:
    """The amounts of one sum that shares are of: those it adds, those of which a value counts one,
    and those it takes away, by the code of their period."""

    added: list[_Codes] = field(default_factory=list)
    in_doubt: list[_Codes] = field(default_factory=list)
    taken: dict[int, list[_Codes]] = field(default_factory=dict)


class ShareCheck:
    """Whether the `whole` of each share has what the share `counted`. `sums` gives the cell of
    `whole` for each cell of `counted`. `Memberships.series` must be there.

    A share is sound where every amount it adds is inside one that its whole adds, and no amount
    the whole takes away in a period that meets its own may be of it. So the aid of 2025 in a change
    since 2024 is compared with that of 2025. Where both take something away, as two changes do their
    first year, the same is asked of that with the signs turned (`_starts`), which gives a caution at
    most. A share is surely none where every amount of the part is apart
    from every one of the whole, by their series or as those of two single places or parties, and
    where every amount of the whole is inside one of the part that differs in its series alone. A
    part of several series that together make up one of the whole, or the reverse, is not solved, so
    those and all others are not known.

    An amount of another subject than every whole here has, such as aid over the national income, is
    no part of one and is not asked about: the figure is a ratio.

    That a group lacks a place or a party refuses nothing, as the weaker fact: each donor as a share
    of the official ones lists private donors too."""

    def __init__(
        self,
        counted: Sequence[Added],
        whole: Sequence[Added],
        *,
        sums: Mapping[int, int],
        memberships: Memberships,
    ) -> None:
        assert memberships.series is not None
        self._memberships = memberships
        self._facts = memberships.series
        self._steps = 0
        # The cells of the whole are numbered after those of the part, so that one search has both.
        self._above = max(sums, default=0) + 1
        self._cells = pa.array(list(sums), pa.int32())
        self._sums = pa.array([each + self._above for each in sums.values()], pa.int32())
        above = pa.scalar(self._above, pa.int32())
        beside = [
            replace(each, cells=array_kernel("add", each.cells, above).cast(pa.int32()))
            for each in whole
        ]
        search = _named_once(_ranked(_coded([*counted, *beside])), memberships=memberships)
        self._search = _settled(search)
        self._names = self._search.names
        self._series_at = self._names.index(STAT_VAR_COLUMN)
        self._period_at = self._names.index(TIME_PERIOD_COLUMN)
        self._donor_at = self._names.index(_DONOR_ROLE) if _DONOR_ROLE in self._names else None
        self._read: dict[str, tuple[_Partners, Cut | None]] = {}
        self._related: dict[tuple[int, int], _SeriesLie] = {}
        self._placed: dict[tuple[str, int, int, int], _Lie] = {}
        self._passing = _Passing(
            search=self._search, names=self._names, facts=self._facts, by_donor=False
        )

    def found(self) -> Checked[PartOfNoWhole]:
        """What is wrong with a share, the surest found. A whole that has no amount tells
        nothing."""
        best: PartOfNoWhole | None = None
        cut: Cut | None = None
        try:
            counted, less, wholes = self._sides()
            counted = counted.of(array_kernel("invert", self._put_back(counted, less, wholes)))
            for part, whole, within in self._shares(counted, wholes):
                if not (whole.added or whole.in_doubt):
                    cut = Cut.LASTING
                    continue
                found = self._of_share(part, whole, within=within)
                if found is not None and found.certain:
                    return Checked(found)
                best = best or found
            if best is None and _any_marked(self._search, _TAKEN):
                for part, whole, within in self._shares(*self._starts(counted, less, wholes)):
                    best = self._of_share(part, whole, within=within, start=True)
                    if best is not None:
                        break
        except _CutShort as short:
            cut = surer_cut(cut, short.cut)
        if best is not None:
            cut = surer_cut(cut, _short(self._read))
        return Checked(best, cut)

    def _step(self) -> None:
        self._steps += 1
        if self._memberships.spent():
            raise _CutShort(Cut.AGAIN)
        if self._steps > _MOST_STEPS:
            raise _CutShort(Cut.LASTING)

    def _sides(self) -> tuple[_Search, _Search, _Search]:
        """What the parts add, what they take away, and the amounts of their wholes."""
        columns = [_CELL, _TAKEN, _DOUBT, *self._names]
        search = replace(self._search, codes=self._search.codes.select(columns))
        taken = array_kernel("not_equal", search.column(_TAKEN), 0)
        of_whole = array_kernel("greater_equal", search.column(_CELL), self._above)
        return (
            search.of(array_kernel("invert", array_kernel("or_", taken, of_whole))),
            search.of(array_kernel("and_not", taken, of_whole)),
            search.of(of_whole),
        )

    def _put_back(self, part: _Search, less: _Search, whole: _Search) -> pa.Array:
        """Which amounts a `part` adds back of a larger one in `less`, which it takes away, where its
        whole takes something away in that period and adds nothing. A change of a total less a member
        adds the member's first year back so, and `_starts` compares the total."""
        mine = self._in_whole(part)
        taken = array_kernel("not_equal", whole.column(_TAKEN), 0)
        there = self._meets(mine, whole.of(taken))
        added = self._meets(mine, whole.of(array_kernel("invert", taken)))
        rows = row_numbers(part.codes.num_rows).filter(array_kernel("and_not", there, added))
        return self._surely_inside(part, rows, less)

    def _starts(self, part: _Search, less: _Search, whole: _Search) -> tuple[_Search, _Search]:
        """The parts and the wholes with the signs turned, where a whole both adds some and takes
        some away. Of the parts there is what they take away, `less`, in a period of which they add
        nothing in `part`: what a part takes away from amounts of its own period leaves less of them
        to be in the whole."""
        less = less.of(array_kernel("invert", self._meets(less, part)))
        both = _on_several(whole.column(_CELL), whole.column(_TAKEN))
        cells = whole.column(_CELL).filter(both).unique()
        read = array_kernel("is_in", self._in_whole(less).column(_CELL), value_set=cells)
        turned = array_kernel("equal", whole.column(_TAKEN), 0).cast(pa.int32())
        return less.of(read), whole.with_column(_TAKEN, turned)

    def _in_whole(self, part: _Search) -> _Search:
        """`part` with the cell of its whole in place of its own."""
        at = array_kernel("index_in", part.column(_CELL), value_set=self._cells)
        return part.with_column(_CELL, self._sums.take(at))

    @cached_property
    def _met(self) -> pa.Array:
        """The codes of the periods that meet each period, itself among them, by its code. An amount
        with no period may be of any."""
        held = self._search.held(TIME_PERIOD_COLUMN)
        met = {code: {0, code} for code in held.values()}
        for one, other in _periods_that_meet(list(held)):
            met[held[one]].add(held[other])
            met[held[other]].add(held[one])
        met[0] = {0, *held.values()}
        size = len(self._search.texts[TIME_PERIOD_COLUMN]) + 1
        return pa.array([sorted(met.get(code, ())) for code in range(size)], pa.list_(pa.int32()))

    def _meets(self, ones: _Search, others: _Search) -> pa.Array:
        """Whether each amount of `ones` is of a period that meets that of one of `others` in its
        cell."""
        on = [_CELL, TIME_PERIOD_COLUMN]
        periods = replace(others, codes=others.codes.select(on).group_by(on).aggregate([]))
        near, _ = _spread(
            periods, TIME_PERIOD_COLUMN, self._met.take(periods.column(TIME_PERIOD_COLUMN))
        )
        return _rows_among(ones, near, on=on)

    def _shares(self, part: _Search, whole: _Search) -> Iterator[tuple[list[_Codes], _Whole, bool]]:
        """The amounts of `part` that their `whole` is not seen to have at once, by share, with the
        whole, and whether it has some of the rest."""
        if not part.codes.num_rows:
            return
        beside = whole.held(STAT_VAR_COLUMN).values()
        ratios = [
            code
            for code in part.held(STAT_VAR_COLUMN).values()
            if beside and all(self._on_series(code, other).ratio for other in beside)
        ]
        ratio = array_kernel(
            "is_in", part.column(STAT_VAR_COLUMN), value_set=pa.array(ratios, pa.int32())
        )
        part = part.of(array_kernel("invert", ratio))
        held = self._held_at_once(self._in_whole(part), whole)
        within = set(cast("list[int]", part.column(_CELL).filter(held).unique().to_pylist()))
        part = part.of(array_kernel("invert", held))
        if not part.codes.num_rows:
            return
        read = self._in_whole(part).column(_CELL).unique()
        wholes = self._wholes(whole.of(array_kernel("is_in", whole.column(_CELL), value_set=read)))
        sums = dict(zip(self._cells.to_pylist(), self._sums.to_pylist(), strict=True))
        for cell, rows in groupby(self._amounts(part, _CELL), key=lambda row: row[0]):
            yield (
                [tuple(codes) for _, *codes in rows],
                wholes.get(sums[cell], _Whole()),
                cell in within,
            )

    def _held_at_once(self, part: _Search, whole: _Search) -> pa.Array:
        """Which amounts of `part` their whole surely has, being inside one it adds with nothing
        taken away in a period that meets theirs."""
        taken = array_kernel("not_equal", whole.column(_TAKEN), 0)
        sure = array_kernel("equal", whole.column(_DOUBT), 0)
        rows = row_numbers(part.codes.num_rows)
        rows = rows.filter(array_kernel("invert", self._meets(part, whole.of(taken))))
        return self._surely_inside(part, rows, whole.of(array_kernel("and_not", sure, taken)))

    def _surely_inside(self, part: _Search, rows: pa.Array, whole: _Search) -> pa.Array:
        """Which amounts of `part`, of its `rows` alone, are surely inside one of `whole`. First those
        equal to one, for which nothing is asked of the memberships, then those of a place or a party
        inside that of one and alike in all else, and then those of a series inside its own as
        well."""
        count = part.codes.num_rows
        roles = [name for name in self._names if name == PLACE_ROLE or name in PARTY_ROLES]
        found = [pa.array([], pa.int32())]
        for names in ((), roles, (*roles, STAT_VAR_COLUMN)):
            size = _ROWS_WIDENED if names else max(count, 1)
            for start in range(0, len(rows), size):
                some = rows.slice(start, size)
                found.append(some.filter(self._held_by(part, some, whole, wider=names)))
            rows = rows.filter(
                array_kernel(
                    "invert", array_kernel("is_in", rows, value_set=pa.concat_arrays(found))
                )
            )
        return array_kernel("is_in", row_numbers(count), value_set=pa.concat_arrays(found))

    def _held_by(
        self, part: _Search, rows: pa.Array, whole: _Search, *, wider: Sequence[str]
    ) -> pa.Array:
        """Whether each of the `rows` of `part` is an amount of `whole`, or is inside one that has
        another code in the columns `wider`. None is where they would be more than
        `_MOST_WIDENED`."""
        columns = [_CELL, *self._names]
        near = replace(part, codes=part.codes.select(columns).take(rows))
        at = numbers = row_numbers(len(rows))
        none = _flag(False, len(rows)).cast(pa.bool_())
        for index, name in enumerate(wider):
            if not index or name == STAT_VAR_COLUMN:
                # Only of amounts alike on the columns read so far is more asked. To relate two series
                # takes the longest.
                read = [each for each in columns if each not in wider[index:]]
                alike = _rows_among(near, whole, on=read)
                near, at = near.of(alike), at.filter(alike)
            if not near.codes.num_rows:
                return none
            keys, count = dense(near.key(name, TIME_PERIOD_COLUMN))
            holders = self._holders(name, near, keys=keys, count=count, whole=whole)
            lengths = array_kernel("list_value_length", holders).take(keys)
            if (scalar_kernel("sum", lengths).as_py() or 0) > _MOST_WIDENED:
                return none
            near, spread = _spread(near, name, holders.take(keys))
            at = at.take(spread)
        held = _rows_among(near, whole, on=columns)
        return array_kernel("is_in", numbers, value_set=at.filter(held))

    def _holders(
        self, name: str, search: _Search, *, keys: pa.Array, count: int, whole: _Search
    ) -> pa.Array:
        """The codes that `whole` has in the column `name` and that surely have that of an amount of
        `search`, for each of the `count` pairs of its code and period that `keys` numbers."""
        others = set(cast("list[int]", whole.column(name).unique().to_pylist()))
        first = array_kernel("index_in", row_numbers(count), value_set=keys)
        pairs = zip(
            *(search.column(each).take(first).to_pylist() for each in (name, TIME_PERIOD_COLUMN)),
            strict=True,
        )
        found = []
        for one, period in cast("Iterator[tuple[int, int]]", pairs):
            if self._memberships.spent():
                raise _CutShort(Cut.AGAIN)
            if name == STAT_VAR_COLUMN:
                held = [each for each in others if self._on_series(one, each).lie is _Lie.INSIDE]
            else:
                near = others.intersection((0, *self._beside(name)[0].of(one))) - {one}
                held = [
                    each for each in near if self._on_column(name, one, each, period) is _Lie.INSIDE
                ]
                held += others & {one}
            found.append(held)
        return pa.array(found, pa.list_(pa.int32()))

    def _amounts(self, search: _Search, *marks: str) -> Iterator[tuple[int, ...]]:
        """The distinct amounts of `search` by its `marks`, in the order of their codes."""
        columns = [*marks, *self._names]
        rows = search.codes.select(columns).group_by(columns).aggregate([])
        rows = rows.sort_by([(name, "ascending") for name in columns])
        for batch in rows.to_batches(max_chunksize=_ROWS_AHEAD):
            if self._memberships.spent():
                raise _CutShort(Cut.AGAIN)
            yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)

    def _wholes(self, search: _Search) -> dict[int, _Whole]:
        found: dict[int, _Whole] = {}
        for cell, taken, in_doubt, *codes in self._amounts(search, _CELL, _TAKEN, _DOUBT):
            whole = found.setdefault(cell, _Whole())
            if taken:
                held = whole.taken.setdefault(codes[self._period_at], [])
            else:
                held = whole.in_doubt if in_doubt else whole.added
            held.append(tuple(codes))
        return found

    def _of_share(
        self, part: Sequence[_Codes], whole: _Whole, *, within: bool, start: bool = False
    ) -> PartOfNoWhole | None:
        """What is wrong with one share, of the amounts `part` with `within` that others of it are
        in the whole. Of what the two take away (`start`) nothing is surely wrong."""
        outside: tuple[_Codes, _Codes] | None = None
        unsure: tuple[_Codes, _Codes] | None = None
        every = [*whole.added, *whole.in_doubt]
        for one in part:
            inside = self._inside(one, whole.added)
            if inside is not None:
                met = cast("list[int]", self._met[one[self._period_at]].as_py())
                taken = (each for period in met for each in whole.taken.get(period, ()))
                if all(self._apart(one, each) for each in taken):
                    within = True
                else:
                    unsure = unsure or (one, inside)
                continue
            meets = next((each for each in every if not self._apart(one, each)), None)
            if meets is not None:
                unsure = unsure or (one, meets)
            else:
                outside = outside or (one, every[0])
        if outside is None and unsure is None:
            return None
        if outside is not None and unsure is None and not (within or start):
            return self._finding(ShareFault.OUTSIDE, *outside, every)
        if not (whole.taken or whole.in_doubt) and (pair := self._reversed(part, whole.added)):
            return self._finding(ShareFault.REVERSED, *pair, every)
        partly = within or outside is not None
        for one in part if partly else ():
            for at, name in enumerate(self._names):
                if self._lacks(name, one, every, at=at):
                    found = self._finding(ShareFault.PARTLY, one, every[0], every)
                    ref = self._search.text(name, one[at]) or ""
                    return replace(found, dimension=name, refs=(ref,), lacking=True)
        one, other = unsure or outside or (part[0], every[0])
        partly = partly or (
            self._lie(one, other) is _Lie.SOME and not self._made_up(one, whole.added)
        )
        return self._finding(
            ShareFault.PARTLY if partly else ShareFault.NOT_KNOWN, one, other, every
        )

    def _lacks(self, name: str, one: _Codes, whole: Sequence[_Codes], *, at: int) -> bool:
        """Whether no amount of `whole` in the period of `one` is of its place or party `name`, or
        of any that may include it."""
        if not one[at] or not (name == PLACE_ROLE or name in PARTY_ROLES):
            return False
        for each in whole:
            self._step()
            if each[self._period_at] == one[self._period_at] and (
                each[at] == one[at]
                or self._on_column(name, one[at], each[at], one[self._period_at]) is not _Lie.APART
            ):
                return False
        return True

    def _made_up(self, one: _Codes, whole: Sequence[_Codes]) -> bool:
        """Whether several amounts of `whole` lie inside the total `one` is of, alike in all but
        their series, and so may make it up."""
        inside = 0
        for each in whole:
            self._step()
            differ = [
                at for at, code in enumerate(each) if code != one[at] and at != self._series_at
            ]
            inside += (
                len(differ) == 1
                and (name := self._names[differ[0]]) in PARTY_ROLES
                and self._on_column(name, each[differ[0]], one[differ[0]], one[self._period_at])
                is _Lie.INSIDE
            )
            if inside > 1:
                return True
        return False

    def _inside(self, one: _Codes, whole: Sequence[_Codes]) -> _Codes | None:
        """An amount of `whole` that has all of `one`."""
        for each in whole:
            self._step()
            if self._lie(one, each) is _Lie.INSIDE:
                return each
        return None

    def _apart(self, one: _Codes, other: _Codes) -> bool:
        self._step()
        return self._lie(one, other) is _Lie.APART

    def _reversed(
        self, part: Sequence[_Codes], whole: Sequence[_Codes]
    ) -> tuple[_Codes, _Codes] | None:
        """An amount of `part` and one of `whole` inside it, where each of `whole` is so and all are
        of one series, which several of could make up the part."""
        if len({each[self._series_at] for each in whole}) != 1:
            return None
        found = None
        for each in whole:
            holder = None
            for one in part:
                self._step()
                if self._lie(one, each) is _Lie.HOLDS:
                    holder = one
                    break
            if holder is None:
                return None
            found = found or (holder, each)
        return found

    def _lie(self, one: _Codes, other: _Codes) -> _Lie:
        """How an amount of the part lies to one of the whole. The surest fact that keeps the two
        apart decides, and else the least sure column."""
        on_series = self._on_series(one[self._series_at], other[self._series_at])
        series = on_series.lie
        sure = on_series.sure or (on_series.bilateral and self._bilateral(one))
        again = [
            _LOOSENED[way]
            for way, on in (self._passing.ways(one, other) if on_series.ways else ())
            if (way, on) in on_series.ways
        ]
        if series is _Lie.APART and sure and not again:
            return _Lie.APART
        found = {_Lie.NOT_KNOWN if series is _Lie.APART else series}
        apart = set[str]()
        for at, name in enumerate(self._names):
            if at == self._series_at or one[at] == other[at]:
                continue
            on = self._on_column(name, one[at], other[at], one[self._period_at])
            if on is _Lie.APART:
                apart.add(name)
                if not any(apart <= loosened for loosened in again):
                    return _Lie.APART
                on = _Lie.NOT_KNOWN
            found.add(on)
            if series is _Lie.HOLDS:
                # Of two that each have more on one column, neither has the other.
                found.add(_Lie.SOME)
        for lie in (_Lie.NOT_KNOWN, _Lie.SOME, _Lie.HOLDS):
            if lie in found:
                return lie if lie is not _Lie.HOLDS or sure else _Lie.SOME
        return _Lie.INSIDE

    def _bilateral(self, one: _Codes) -> bool:
        ref = (
            None if self._donor_at is None else self._search.text(_DONOR_ROLE, one[self._donor_at])
        )
        return ref is not None and self._facts.gives_bilaterally(ref)

    def _on_series(self, one: int, other: int) -> _SeriesLie:
        if (one, other) not in self._related:
            self._related[one, other] = self._relate(one, other)
        return self._related[one, other]

    def _relate(self, one: int, other: int) -> _SeriesLie:
        ones, others = (
            self._memberships.variables(self._search.text(STAT_VAR_COLUMN, code) or "")
            for code in (one, other)
        )
        relating = _Relating(facts=self._facts, spent=self._memberships.spent)
        widest = relating.widest(ones, others)
        ways = relating.ways(ones, others, widest=widest)
        if all(related.ratio for _, related in relating.each(ones, others)):
            return _SeriesLie(_Lie.NOT_KNOWN, False, ways=ways, ratio=True)
        if all(
            one in others
            or any(_on_relation(*each) is _Lie.INSIDE for each in relating.each((one,), others))
            for one in ones
        ):
            return _SeriesLie(_Lie.INSIDE, True, ways=ways)
        if len(ones) == len(others) == 1:
            lie = _on_relation((min(ones), min(others)), widest)
            return _SeriesLie(lie, widest.refuses, bilateral=widest.bilateral, ways=ways)
        apart = widest.relation is SeriesRelation.APART
        nearest = None if apart else relating.nearest(ones, others)
        if nearest is None:
            refuses = (apart and widest.refuses) or all(
                related.refuses for _, related in relating.each(ones, others)
            )
            return _SeriesLie(_Lie.APART, refuses, ways=ways)
        known = nearest[1].relation is not SeriesRelation.NOT_KNOWN
        return _SeriesLie(_Lie.SOME if known else _Lie.NOT_KNOWN, False, ways=ways)

    def _on_column(self, name: str, one: int, other: int, period: int) -> _Lie:
        """How two different codes of a column but that of the series lie to each other."""
        if name == REPORTING_ORGANISATION_COLUMN and not (one and other):
            return _Lie.INSIDE
        if one and not other and (name in PARTY_ROLES or name.startswith(BREAKDOWN_PREFIX)):
            # A table with no recipients, as DAC1 has none, counts the aid to all of them, one with no
            # creditors the debt to all, and a sum that is not broken down has every code. Official
            # aid leaves private donors out.
            private = name == _DONOR_ROLE and self._is_private(one, period)
            return _Lie.NOT_KNOWN if private else _Lie.INSIDE
        if not (one and other) or not (name == PLACE_ROLE or name in PARTY_ROLES):
            return _Lie.NOT_KNOWN
        key = name, one, other, period
        if key not in self._placed:
            self._placed[key] = self._on_role(*key)
        return self._placed[key]

    def _is_private(self, donor: int, period: int) -> bool:
        ref = self._search.text(_DONOR_ROLE, donor) or ""
        when = self._search.text(TIME_PERIOD_COLUMN, period) or ""
        return self._memberships.party(_DONOR_ROLE, ref, when, None).party_class == "private"

    def _beside(self, name: str) -> tuple[_Partners, Cut | None]:
        if name not in self._read:
            self._read[name] = _partners(self._search, name, memberships=self._memberships)
        return self._read[name]

    def _on_role(self, name: str, one: int, other: int, period: int) -> _Lie:
        """How a place or a party of the part lies to one of the whole, in the period of the
        part."""
        partners, short = self._beside(name)
        mine, theirs = (self._search.text(name, code) or "" for code in (one, other))
        beside = partners.beside(one, other)
        if beside is None:
            single = short is None and all(
                self._memberships.single(name, ref) for ref in (mine, theirs)
            )
            met = name in PARTY_ROLES and self._memberships.may_meet(name, mine, theirs)
            return _Lie.APART if single and not met else _Lie.NOT_KNOWN
        if self._memberships.inside(name, mine, theirs):
            return _Lie.INSIDE
        if beside.member is None or beside.doubt:
            return _Lie.NOT_KNOWN
        if beside.member != mine and not self._all_in(name, mine, theirs):
            return _Lie.SOME
        when = self._search.text(TIME_PERIOD_COLUMN, period) or ""
        first, second = sorted((mine, theirs))
        shared = self._memberships.shared_in(name, first, second, beside.member, when)
        return _Lie.NOT_KNOWN if shared is None or shared.doubt else _Lie.INSIDE

    def _all_in(self, name: str, one: str, other: str) -> bool:
        """Whether every declared member of the first of two parties is one of the second."""
        if name not in PARTY_ROLES:
            return False
        inside, holding = (self._memberships.parties(ref) for ref in (one, other))
        return inside is not None and holding is not None and inside <= holding

    def _finding(
        self, fault: ShareFault, one: _Codes, other: _Codes, whole: Sequence[_Codes]
    ) -> PartOfNoWhole:
        """`fault` as an amount of the part and one of the whole tell it, by their series where
        those do, and else by the first role on which one is not inside the other. One place or
        party of several in the `whole` is not named, since it is not what the part is divided by."""
        text = self._search.text
        series = self._on_series(one[self._series_at], other[self._series_at])
        lie = series.lie
        dimension = ""
        refs: tuple[str, str] | tuple[str] | tuple[()] = ()
        if lie is _Lie.INSIDE or (lie is _Lie.APART and not series.sure):
            for at, name in enumerate(self._names):
                if at == self._series_at or one[at] == other[at] or not (one[at] and other[at]):
                    continue
                if (name == PLACE_ROLE or name in PARTY_ROLES) and self._on_column(
                    name, one[at], other[at], one[self._period_at]
                ) is not _Lie.INSIDE:
                    dimension = name
                    mine, theirs = text(name, one[at]) or "", text(name, other[at]) or ""
                    several = any(each[at] != other[at] for each in whole)
                    refs = (mine,) if several else (mine, theirs)
                    break
        if not dimension and lie is not _Lie.INSIDE:
            dimension = STAT_VAR_COLUMN
        return PartOfNoWhole(
            fault,
            series=(
                text(STAT_VAR_COLUMN, one[self._series_at]) or "",
                text(STAT_VAR_COLUMN, other[self._series_at]) or "",
            ),
            refs=refs,
            dimension=dimension,
            period=text(TIME_PERIOD_COLUMN, one[self._period_at]) or "",
        )


def _spread(search: _Search, name: str, codes: pa.Array) -> tuple[_Search, pa.Array]:
    """`search` with a row for each of the codes that `codes` lists beside a row, which has it in the
    column `name`, and the number of the row that each is of."""
    rows = array_kernel("list_parent_indices", codes)
    wide = replace(search, codes=search.codes.take(rows))
    return wide.with_column(name, array_kernel("list_flatten", codes)), rows


def _rows_among(ones: _Search, others: _Search, *, on: Sequence[str]) -> pa.Array:
    """Which rows of `ones` have the codes of a row of `others` in the columns `on`. The two are of
    one search."""
    count = ones.codes.num_rows
    both = pa.concat_tables([each.codes.select(on) for each in (ones, others)])
    key = replace(ones, codes=both).key(*on)
    return array_kernel("is_in", key.slice(0, count), value_set=key.slice(count))


def _on_relation(pair: tuple[str, str], related: SeriesRelated) -> _Lie:
    """How the series of a part lies to that of its whole."""
    if pair[0] == pair[1] or (related.relation is SeriesRelation.OVERLAPS and related.forms):
        return _Lie.INSIDE
    match related.relation:
        case SeriesRelation.INSIDE | SeriesRelation.EQUAL:
            return _Lie.INSIDE
        case SeriesRelation.APART:
            return _Lie.APART
        case SeriesRelation.INCLUDES:
            return _Lie.HOLDS
        case SeriesRelation.OVERLAPS:
            return _Lie.SOME
        case _:
            return _Lie.NOT_KNOWN
