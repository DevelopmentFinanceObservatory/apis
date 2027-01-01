"""What each value of a result adds up, kept to tell at the last step what it counts twice.

A sum over places or parties leaves a frame that does not name them. A later step that adds two
such values, such as a sum for Kenya and a sum for the World, reads two rows with nothing to say
that the one includes the other. So a step states, beside its rows, the amounts each value counts
(`kernel.memberships.Amounts`): the rows of the roots under it, by their numbers.

- A `filter`, a `rank` and a `growth` keep each row's amounts, as does a `join` those of both
  sides.
- An `aggregate`, a `share_of` and a `quotient_of` give a value the amounts of the rows summed
  into it, a share those of its numerator. A largest or smallest value has those of the row it is
  taken from alone (`picked`).
- A `sum_of` gives a value the amounts of both sides.
- A `compare` gives a difference the amounts of both sides, those of the side it subtracts as
  taken away, and a `growth` those of its start.

The sums a share or a quotient divides by are kept beside them (`Divisors`), since no later step
takes anything from those. What the values of the last step count twice is read once, from all of
this (`counted_twice`), so an amount a later step takes away or filters out is no finding.

A frame whose rows still name their own cells states none, since each row is one amount. A root
whose rows are sums of others states the rows they were summed from (`summed_from`), and a stored
result read as a root those its definition reads when it is computed again (`onto`).
`dfo_analysis_engine.run.shared_amounts` finds the amounts two values share.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)

from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.kernel.common import Units, entity_roles
from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    Amounts,
    Checked,
    CountedRows,
    CountedTwice,
    CoveringAmount,
    Cut,
    Divisors,
    Memberships,
    PartOfNoWhole,
    PlaceOverlap,
    PlacesNotTold,
    ReadFailed,
    SeriesFacts,
    SeriesRelation,
    surer_cut,
)
from dfo_analysis_engine.kernel.row_codes import (
    combined,
    dense,
    plain,
    row_codes,
    row_numbers,
    text_codes,
)
from dfo_analysis_engine.run.shared_amounts import (
    NOUGHT,
    PROVENANCE,
    Added,
    SeriesCheck,
    ShareCheck,
    added_again,
    groups_beside,
    same_amounts,
    same_years,
    shared_amount,
    years_added,
)
from dfo_analysis_engine.vocabulary.place_type import (
    COUNTRY_LEVEL,
    LEVELS_IN_COUNTRIES,
    PARTY_ROLES,
    PLACE_ROLE,
    TOTAL_KIND,
    kind_column,
    levels_of,
    type_column,
)

NOT_KNOWN = Amounts(parts=None, cut=Cut.LASTING)
FAILED = Amounts(parts=None, cut=Cut.AGAIN)

_MOST_A_ROW = 4
_MOST_ANYWHERE = 1_000_000
"""The most rows a result's amounts have: `_MOST_A_ROW` for each row they are read from, or
`_MOST_ANYWHERE` where that is more. A join that repeats a large total beside every row passes it,
and what its values add up is then not known. A row takes twelve bytes."""


@dataclass(frozen=True, kw_only=True)
class Feed:
    """Rows a step reads: the `rows` it uses of `frame`, whose values add up `amounts`, and the
    column of `rows` that each column of the result in `on` was read from. `in_part`, `taken`,
    `chosen` and `in_doubt` say how the step counts them (`CountedRows`), and `averages` that it
    takes the mean of several periods. `whole` says that the rows are the whole the values are a
    share of (`Divisors.whole`), and `outside` which rows of the result are none
    (`Divisors.outside`). `adds` says that the step
    adds them to those of the feed before, which may be the same (`CountedRows.again`).
    `totals_beside` says that a group total may be among them beside parties inside it: each cell
    leaves its own out (`kernel.party_totals`), and two that differ by another party too are in two
    cells."""

    frame: Frame
    amounts: Amounts | None
    rows: pa.Table
    on: Mapping[str, str]
    in_part: bool = False
    taken: bool = False
    chosen: bool = False
    in_doubt: bool = False
    averages: bool = False
    whole: bool = False
    outside: Mapping[int, PartOfNoWhole] = field(default_factory=dict)
    adds: bool = False
    totals_beside: bool = False


def amount_columns(frame: Frame) -> list[str]:
    """The columns of `frame` that identify an amount."""
    columns = (
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        *entity_roles(frame),
        PROVENANCE,
        REPORTING_ORGANISATION_COLUMN,
    )
    return [column for column in columns if column in frame.columns]


def names_its_amounts(frame: Frame, read: Sequence[tuple[Frame, Amounts | None]]) -> bool:
    """Whether each row of a result `frame` still names the one amount it counts: every frame
    `read` does, and the result has all their columns."""
    held = set(frame.columns)
    return all(amounts is None and held.issuperset(amount_columns(each)) for each, amounts in read)


def fed(
    result: pa.Table,
    feeds: Sequence[Feed],
    *,
    divisor: Feed | None = None,
    most_rows: int | None = None,
) -> Amounts:
    """The amounts each row of `result` counts, from the rows of `feeds` it matches, and those of
    the sum of `divisor` rows it is divided by. A quotient is no plain sum of what it divides
    (`CountedRows.in_part`), and that sum is kept as well (`Divisors.counted`). Not known where the values count more than
    `most_rows`, or their divisors do. The inputs tell most such cases before any row is matched,
    and the rows a feed matches are counted before they are read."""
    if most_rows is not None and _rows_read(feeds) > most_rows:
        return NOT_KNOWN
    parts: list[CountedRows] = []
    divisors: list[Divisors] = []
    if divisor is not None:
        by = {name: divisor.rows.column(held) for name, held in divisor.on.items()}
        sums = pa.table(by).group_by(list(by)).aggregate([])
        summed = fed(sums, [divisor], most_rows=most_rows)
        if summed.parts is None:
            return summed
        rows, cells = row_codes(
            [(result.column(name), sums.column(name)) for name in by],
            counts=(result.num_rows, sums.num_rows),
        )
        at = array_kernel("index_in", rows, value_set=cells)
        values = row_numbers(result.num_rows)
        divisors.append(
            Divisors(
                parts=summed.parts,
                sums=at,
                values=values,
                counted=(),
                quotients=values,
                whole=divisor.whole,
                outside=divisor.outside,
            )
        )
        for each in summed.divisors:
            joined = _paired(at, each.values, most=max(_MOST_ANYWHERE, len(at)))
            if joined is None:
                return NOT_KNOWN
            divisors.append(each.read_by(joined[1], joined[0]))
    read = 0
    for feed in feeds:
        if feed.amounts is not None and feed.amounts.parts is None:
            return feed.amounts
        read += feed.rows.num_rows
        read += sum(len(part.rows) for part in _parts(feed.amounts))
    room = max(_MOST_ANYWHERE, _MOST_A_ROW * read)
    # The rows the values may still count within `most_rows`, which the divisors take none of.
    left = room if most_rows is None else most_rows
    takes = any(feed.taken for feed in feeds)
    for feed in feeds:
        above = max((part.difference for part in parts), default=0)
        lots = max((part.averaged for part in parts), default=0)
        mine, theirs = row_codes(
            [(result.column(name), feed.rows.column(held)) for name, held in feed.on.items()],
            counts=(result.num_rows, feed.rows.num_rows),
        )
        most = room if feed.amounts is not None else min(room, left)
        matched = _paired(theirs, mine, most=most)
        if matched is None:
            return NOT_KNOWN
        rows, values = matched
        mine_before = len(parts)
        if feed.amounts is None:
            parts.append(
                CountedRows(
                    source=_source(feed),
                    rows=rows,
                    values=values,
                    sides=_sides(feed, rows, values),
                    in_part=feed.in_part,
                    taken=feed.taken,
                    chosen=feed.chosen,
                    in_doubt=feed.in_doubt,
                    difference=_differing(0, above=above, takes=takes),
                    averaged=_differing(0, above=lots, takes=feed.averages),
                )
            )
            room -= len(rows)
            left -= len(rows)
            if feed.adds:
                parts[mine_before:] = _again(parts[:mine_before], parts[mine_before:])
            continue
        sources = _source_rows(feed.rows, feed.frame).take(rows)
        for part in _parts(feed.amounts):
            joined = _paired(part.values, sources, most=min(room, left))
            if joined is None:
                return NOT_KNOWN
            counted, at = joined
            parts.append(
                replace(
                    part,
                    rows=part.rows.take(counted),
                    values=values.take(at),
                    sides=part.sides.take(counted),
                    in_part=part.in_part or feed.in_part,
                    taken=part.taken != feed.taken,
                    chosen=part.chosen or feed.chosen,
                    in_doubt=part.in_doubt or feed.in_doubt,
                    difference=_differing(part.difference, above=above, takes=takes),
                    # Amounts that a mean reads together are of one lot, whatever they were of.
                    averaged=_differing(
                        0 if feed.averages else part.averaged, above=lots, takes=feed.averages
                    ),
                )
            )
            room -= len(counted)
            left -= len(counted)
        if feed.adds:
            parts[mine_before:] = _again(parts[:mine_before], parts[mine_before:])
        # A value taken from one of some equal rows was divided by a sum of one, not known which.
        for each in () if feed.in_doubt else feed.amounts.divisors:
            joined = _paired(each.values, sources, most=room)
            if joined is None:
                return NOT_KNOWN
            counted, at = joined
            divisors.append(each.read_by(counted, values.take(at)))
            room -= len(counted)
    if divisor is not None:
        # The first is the sum that this step divides by.
        first = divisors[0]
        # A row of either side that names its one amount is of the one period of its quotient.
        cancel = (
            row_numbers(0)
            if all(feed.amounts is None for feed in (divisor, *feeds))
            else same_years(parts, first.parts, sums=first.sums)
        )
        parts = _averaging(parts, cancel)
        kept = array_kernel("invert", array_kernel("is_in", first.values, value_set=cancel))
        summed_so = array_kernel(
            "invert",
            array_kernel("is_in", first.sums.unique(), value_set=first.sums.filter(kept)),
        )
        divisors[0] = replace(
            first,
            parts=tuple(_averaging(first.parts, first.sums.unique().filter(summed_so))),
            counted=tuple(parts),
        )
        parts = [replace(part, in_part=True) for part in parts]
    return Amounts(parts=tuple(parts), divisors=tuple(divisors))


def _source(feed: Feed) -> pa.Table:
    """The columns of a feed's rows that identify an amount, with its value and unit, and which of
    them are 0 where any is."""
    figures = [name for name in (VALUE_COLUMN, UNIT_COLUMN) if name in feed.rows.column_names]
    source = feed.rows.select([*amount_columns(feed.frame), *figures])
    if VALUE_COLUMN not in figures:
        return source
    nought = array_kernel("equal", feed.rows.column(VALUE_COLUMN).combine_chunks(), 0.0)
    if not scalar_kernel("any", nought).as_py():
        return source
    return source.append_column(NOUGHT, nought)


def _averaging(parts: Sequence[CountedRows], values: pa.Array) -> list[CountedRows]:
    """`parts` with the amounts that `values` count as those of one average over their years."""
    if not len(values):
        return list(parts)
    above = max((part.averaged for part in parts), default=0) + 1
    split: list[CountedRows] = []
    for part in parts:
        among = array_kernel("is_in", part.values, value_set=values)
        for each, averaged in ((among, above), (array_kernel("invert", among), part.averaged)):
            held = _of_rows(part, each)
            if len(held.rows):
                split.append(replace(held, averaged=averaged))
    return split


def _differing(number: int, *, above: int, takes: bool) -> int:
    """The `CountedRows.difference` of a part a step reads that had `number` in its input: apart
    from those of the feeds before, `above` at most, and where the step `takes` one of its feeds
    from another, from 0 as well. `CountedRows.averaged` is numbered so too, by the steps that
    average."""
    return number + above + 1 if takes else number and number + above


def _rows_read(feeds: Iterable[Feed]) -> int:
    """The rows of the largest sum a result of `feeds` has: the rows they read of inputs that name
    their amounts, with the amounts of each other input once, however many feeds read it, since a
    growth and a largest value read rows of one input that differ. A sum an input was divided by is
    one of its own."""
    feeds = list(feeds)
    stated = {id(feed.amounts): feed.amounts for feed in feeds if feed.amounts is not None}
    counted = sum(feed.rows.num_rows for feed in feeds if feed.amounts is None)
    divided = [0]
    for amounts in stated.values():
        added, *divisors = amounts.sum_rows
        counted += added
        divided += divisors
    return max(counted, *divided)


def onto(
    frame: Frame, computed: Frame, amounts: Amounts | None, *, most_rows: int | None = None
) -> Amounts | None:
    """What the rows of the stored `frame` add up, given `amounts`, what those of `computed` do, the
    same result computed again. Not known where the two frames differ, or they are more than
    `most_rows`."""
    if amounts is None and set(amount_columns(computed)).issubset(frame.columns):
        return None
    read = Feed(frame=computed, amounts=amounts, rows=computed.table, on={})
    if most_rows is not None and _rows_read([read]) > most_rows:
        return NOT_KNOWN
    shared = [column for column in amount_columns(frame) if column in computed.columns]
    if not _one_to_one(frame.table, computed.table, on=shared):
        return NOT_KNOWN
    on = {column: column for column in shared}
    return fed(frame.table, [replace(read, on=on)])


def summed_from(
    frame: Frame, source: Frame, *, coded: pa.Table, named: str | None = None
) -> Amounts:
    """What the rows of a root `frame` add up, sums of the rows of `source` under a variable of
    their own. `coded` is those rows with the columns `frame` adds to them. `named` is the column
    of `coded` that holds the variable of `frame` each row is added under, where it has several. Not
    known where a row of either has no match."""
    shared = [
        column
        for column in amount_columns(frame)
        if column != STAT_VAR_COLUMN and column in coded.column_names
    ]
    if not set(entity_roles(frame)).issubset(shared):
        return NOT_KNOWN
    on = {column: column for column in shared}
    if named is not None:
        on[STAT_VAR_COLUMN] = named
    keyed = pa.table({column: coded.column(held) for column, held in on.items()})
    mine, theirs = _codes_of(frame.table, keyed, on=list(on))
    if not _all_in(mine, theirs) or not _all_in(theirs, mine):
        return NOT_KNOWN
    return fed(frame.table, [Feed(frame=source, amounts=None, rows=coded, on=on)])


def _codes_of(one: pa.Table, other: pa.Table, *, on: Sequence[str]) -> list[pa.Array]:
    """The codes of the rows of two tables by the columns `on`."""
    columns = [(one.column(name), other.column(name)) for name in on]
    return row_codes(columns, counts=(one.num_rows, other.num_rows))


def _one_to_one(one: pa.Table, other: pa.Table, *, on: Sequence[str]) -> bool:
    """Whether each row of either table agrees with exactly one of the other `on` some columns."""
    codes = _codes_of(one, other, on=on)
    return one.num_rows == other.num_rows and all(
        _all_in(mine, theirs) and scalar_kernel("count_distinct", mine).as_py() == len(mine)
        for mine, theirs in (codes, codes[::-1])
    )


def _all_in(codes: pa.Array, others: pa.Array) -> bool:
    # `all` of no rows is null.
    return scalar_kernel("all", array_kernel("is_in", codes, value_set=others)).as_py() is not False


def picked(feed: Feed, *, largest: bool) -> tuple[Feed, ...]:
    """`feed` by the row each value is taken from where the values are the `largest` or the smallest
    of the rows they match: the rows with no other to match, those that have the value alone, and
    those that share it, in doubt."""
    rows = feed.rows
    by = [(rows.column(held),) for held in feed.on.values()]
    cells = dense(row_codes(by, counts=(rows.num_rows,))[0])[0]
    values = rows.column(VALUE_COLUMN).combine_chunks()
    held = pa.table({"cell": cells, "value": values}).group_by("cell")
    ends = held.aggregate([("value", "max" if largest else "min")])
    at = array_kernel("index_in", cells, value_set=ends.column("cell").combine_chunks())
    end = ends.column(f"value_{'max' if largest else 'min'}").combine_chunks().take(at)
    has_it = array_kernel("equal", values, end)
    sole = _once(cells, cells)
    alone = array_kernel("and_", has_it, _once(cells, cells.filter(has_it)))
    shared = array_kernel("and_not", has_it, alone)
    alone = array_kernel("and_not", alone, sole)
    return (
        replace(feed, rows=rows.filter(sole)),
        replace(feed, rows=rows.filter(alone), chosen=True),
        replace(feed, rows=rows.filter(shared), chosen=True, in_doubt=True),
    )


def _once(cells: pa.Array, among: pa.Array) -> pa.Array:
    """Whether each of `cells` is there once `among` others."""
    counted = array_kernel("value_counts", among)
    assert isinstance(counted, pa.StructArray)
    once = counted.field("values").filter(array_kernel("equal", counted.field("counts"), 1))
    return array_kernel("is_in", cells, value_set=once)


def _parts(amounts: Amounts | None) -> tuple[CountedRows, ...]:
    return () if amounts is None or amounts.parts is None else amounts.parts


def _outcome[T: (CountedTwice, AddedOverYears, PartOfNoWhole)](
    check: Callable[[Memberships], Checked[T]], *, memberships: Memberships
) -> Checked[T]:
    """What `check` finds, given `memberships` that note each read that fails and the end of the
    time. After either, only a certain finding is the whole answer, and any other outcome is one to
    look for again. A read that fails tells the check nothing, so it keeps what it has found, and
    any two places not read may overlap."""
    unmade = False

    def noted[**P](read: Callable[P, str | None]) -> Callable[P, str | None]:
        def reading(*args: P.args, **kwargs: P.kwargs) -> str | None:
            nonlocal unmade
            try:
                return read(*args, **kwargs)
            except ReadFailed:
                unmade = True
                return None

        return reading

    def places(refs: Collection[str]) -> Iterator[PlaceOverlap | PlacesNotTold]:
        nonlocal unmade
        try:
            for found in memberships.places(refs):
                unmade = unmade or (isinstance(found, PlacesNotTold) and not found.named)
                yield found
        except ReadFailed:
            unmade = True
            yield PlacesNotTold(frozenset(refs), frozenset(refs), named=False)

    def spent() -> bool:
        nonlocal unmade
        over = memberships.spent()
        unmade = unmade or over
        return over

    noting = replace(
        memberships,
        places=places,
        left_over=noted(memberships.left_over),
        ahead=noted(memberships.ahead),
        spent=spent,
    )
    try:
        checked = check(noting)
    except ReadFailed:
        return Checked(cut=Cut.AGAIN)
    return Checked(checked.found, Cut.AGAIN) if unmade and not checked.certain else checked


def counted_twice(amounts: Amounts | None, *, memberships: Memberships) -> Checked[CountedTwice]:
    """What a value of a frame counts twice, the surest found, given what the frame's values add up:
    in its own sum, or in one it was divided by. A row that names its one amount counts none
    twice. What a value takes away twice is found as well, such as Kenya in World less Kenya, less
    Kenya. With `Memberships.series`, so are two series that share amounts. Every sum is checked in
    the one time `Memberships.spent` allows, and a result with a sum of more amounts than
    `Memberships.most_rows` is not checked. A finding of two parties names all the group totals the
    values add beside others too."""
    return _outcome(functools.partial(_counted_twice, amounts), memberships=memberships)


def _counted_twice(amounts: Amounts | None, memberships: Memberships) -> Checked[CountedTwice]:
    if amounts is None:
        return Checked()
    if amounts.parts is None:
        return Checked(cut=amounts.cut or Cut.LASTING)
    if memberships.spent():
        return Checked(cut=Cut.AGAIN)
    most = memberships.most_rows
    if most is not None and max(amounts.sum_rows) > most:
        return Checked(cut=Cut.LASTING)
    checked = (
        _of_groups(amounts, memberships=memberships)
        if memberships.series is None
        else _with_series(amounts, memberships=memberships)
    )
    found = checked.found
    if found is None or found.certain or not found.refs or found.dimension not in PARTY_ROLES:
        return checked
    groups: set[str] = set()
    cut = checked.cut
    for parts in _sums(amounts):
        beside, each = groups_beside(
            _added(parts),
            found.dimension,
            refs=found.refs,
            memberships=memberships,
            taken_away=found.taken_away,
        )
        groups |= beside
        cut = surer_cut(cut, each)
    return Checked(replace(found, groups=tuple(sorted(groups))), cut)


def _with_series(amounts: Amounts, *, memberships: Memberships) -> Checked[CountedTwice]:
    """What a value counts twice of one series or of two. A certain finding (`_certain`) comes
    before all others, and is looked for first, since it refuses the figure. One that is possible
    comes after two places or parties known to overlap."""
    # What a sum adds to itself is a double like any other.
    amounts = _with_marks(amounts, again=False)
    sure, checks = _certain(amounts, memberships=memberships)
    if sure.found is not None:
        return sure
    groups = _of_groups(amounts, memberships=memberships, checks=checks)
    best, cut = groups.found, surer_cut(sure.cut, groups.cut)
    if best is not None and not best.doubt:
        return Checked(best, cut)
    for held in checks:
        for check in held.values():
            possible = check.possible()
            cut = surer_cut(cut, possible.cut)
            if possible.found is not None and (best is None or possible.found.doubt < best.doubt):
                best = possible.found
    return Checked(best, cut)


def _certain(
    amounts: Amounts, *, memberships: Memberships
) -> tuple[Checked[CountedTwice], list[_Checks]]:
    """Two series that a value surely counts twice, or else one amount that two sums both have
    (`added_again`), and the checks of each sum by its series. What is taken away is never one,
    since only a difference takes it."""
    checks: list[_Checks] = []
    again: CountedTwice | None = None
    cut: Cut | None = None
    for parts in _divided(amounts):
        added = _added(parts)
        sure = SeriesCheck(added, memberships=memberships).certain()
        if sure.found is not None:
            return sure, checks
        cut = surer_cut(cut, sure.cut)
        again = again or added_again(added, memberships=memberships)
    for parts in _sums(amounts):
        added = _added(parts)
        ways = (False, True) if any(part.taken for part in parts) else (False,)
        held = {
            taken_away: SeriesCheck(added, memberships=memberships, taken_away=taken_away)
            for taken_away in ways
        }
        sure = held[False].certain()
        if sure.found is not None:
            return sure, checks
        cut = surer_cut(cut, sure.cut)
        again = again or added_again(added, memberships=memberships)
        checks.append(held)
    return Checked(again) if again is not None else Checked(cut=cut), checks


def _with_marks(amounts: Amounts, **marks: bool) -> Amounts:
    """`amounts` with `marks` in place of those of every part."""

    def marked(parts: Iterable[CountedRows]) -> tuple[CountedRows, ...]:
        return tuple(replace(part, **marks) for part in parts)

    return replace(
        amounts,
        parts=None if amounts.parts is None else marked(amounts.parts),
        divisors=tuple(
            replace(each, parts=marked(each.parts), counted=marked(each.counted))
            for each in amounts.divisors
        ),
    )


def certain_below(
    amounts: Amounts | None, below: Amounts | None, *, memberships: Memberships
) -> Checked[CountedTwice]:
    """What the values `below`, of a step under that of `amounts`, surely count twice and the values
    of `amounts` still do, though they are a mean of those, or the largest or smallest, and so no
    plain sum. Nothing where the double was left out on the way, or something is taken away that may
    have it."""
    return _outcome(functools.partial(_certain_below, amounts, below), memberships=memberships)


def _certain_below(
    amounts: Amounts | None, below: Amounts | None, memberships: Memberships
) -> Checked[CountedTwice]:
    if memberships.series is None or any(
        each is None or each.parts is None for each in (amounts, below)
    ):
        return Checked()
    assert amounts is not None and below is not None
    sure, _ = _certain(_with_marks(below, again=False), memberships=memberships)
    if sure.found is None:
        return sure
    read = _with_marks(amounts, again=False, in_part=False, chosen=False)
    still, _ = _certain(read, memberships=memberships)
    if still.found is None:
        return still
    alike = (still.found.series, still.found.refs) == (sure.found.series, sure.found.refs)
    return sure if alike else Checked()


def added_over_years(
    amounts: Amounts | None, *, memberships: Memberships
) -> Checked[AddedOverYears]:
    """A series held at one date that a value of a frame adds over its periods, the surest found, in
    its own sum or in one it was divided by, or takes away so. It is a fault of its own beside
    `counted_twice`, which takes two periods for apart."""
    return _outcome(functools.partial(_added_over_years, amounts), memberships=memberships)


def _added_over_years(amounts: Amounts | None, memberships: Memberships) -> Checked[AddedOverYears]:
    if amounts is None or memberships.series is None:
        return Checked()
    if amounts.parts is None:
        return Checked(cut=amounts.cut or Cut.LASTING)
    if memberships.spent():
        return Checked(cut=Cut.AGAIN)
    best: AddedOverYears | None = None
    cut: Cut | None = None
    # What a quotient divides is added in part as well, so of it only a certain finding is new.
    for new, parts in (
        *((True, parts) for parts in _divided(amounts)),
        *((False, parts) for parts in _sums(amounts)),
    ):
        for taken_away in (False, True) if any(part.taken for part in parts) else (False,):
            if memberships.spent():
                return Checked(best, Cut.AGAIN)
            each = years_added(_added(parts), memberships=memberships, taken_away=taken_away)
            if each.certain:
                return each
            cut = surer_cut(cut, each.cut)
            best = best or (None if new else each.found)
    return Checked(best, cut)


def part_of_no_whole(
    amounts: Amounts | None, *, memberships: Memberships
) -> Checked[PartOfNoWhole]:
    """A share among what the values of a frame are read from whose whole does not have its part,
    the surest found."""
    return _outcome(functools.partial(_part_of_no_whole, amounts), memberships=memberships)


def _surely_inside(series: tuple[str, str], facts: SeriesFacts) -> bool:
    """Whether the first of two `series` has nothing that the second lacks, for one party. Of two
    others, such as commitments over disbursements, a figure above 100% can be right."""
    one, other = series
    if one == other:
        return True
    related = facts.relate(one, other)
    return related.refuses and related.relation in (SeriesRelation.EQUAL, SeriesRelation.INSIDE)


def _part_of_no_whole(amounts: Amounts | None, memberships: Memberships) -> Checked[PartOfNoWhole]:
    if amounts is None or memberships.series is None:
        return Checked()
    if amounts.parts is None:
        return Checked(cut=amounts.cut or Cut.LASTING)
    best: PartOfNoWhole | None = None
    cut: Cut | None = None
    for each in amounts.divisors:
        if not each.whole:
            continue
        quotients = cast("list[int]", each.quotients.to_pylist() if each.outside else [])
        for quotient in quotients:
            outside = each.outside.get(quotient)
            if outside is not None and _surely_inside(outside.series, memberships.series):
                return Checked(outside)
        read = array_kernel("is_valid", each.sums)
        pairs = pa.table({"share": each.quotients.filter(read), "sum": each.sums.filter(read)})
        pairs = pairs.group_by(["share", "sum"]).aggregate([])
        shares, sums = (pairs.column(name).combine_chunks() for name in ("share", "sum"))
        counted, whole = (
            [_of_rows(part, array_kernel("is_in", part.values, value_set=held)) for part in parts]
            for parts, held in ((each.counted, shares), (each.parts, sums))
        )
        checked = ShareCheck(
            _added(counted),
            _added(whole),
            sums=dict(
                cast(
                    "Iterable[tuple[int, int]]",
                    zip(shares.to_pylist(), sums.to_pylist(), strict=True),
                )
            ),
            memberships=memberships,
        ).found()
        if checked.certain:
            return checked
        best = best or checked.found
        cut = surer_cut(cut, checked.cut)
    return Checked(best, cut)


def _sums(amounts: Amounts) -> Iterator[Sequence[CountedRows]]:
    """The parts of each sum: what the values count, then what they are divided by in each step."""
    yield amounts.parts or ()
    for divisors in amounts.divisors:
        read = divisors.sums.unique()
        yield [
            _of_rows(part, array_kernel("is_in", part.values, value_set=read))
            for part in divisors.parts
        ]


def covering_amount(amounts: Amounts | None, found: CountedTwice) -> CoveringAmount | None:
    """The amount of the one of the two places or parties of `found` that includes the other, in the
    period of the finding, where a plain sum adds one amount of each and the two are of one series:
    alike in all but the place or party and the source. `None` where neither includes the other in
    all of the period, a value adds no such two, or several do."""
    if (
        amounts is None
        or not found.refs
        or found.refs[0] == found.refs[1]
        or found.member not in found.refs
        or found.in_some_years is not None
        or not found.period
    ):
        return None
    one, other = found.refs
    outer = other if found.member == one else one
    for parts in _sums(amounts):
        inside = _amounts_of(parts, found.member, found)
        covering = _amounts_of(parts, outer, found)
        if len(inside) != 1 or len(covering) != 1:
            continue
        ((part, summed),), ((whole, by),) = inside.values(), covering.values()
        apart = (found.dimension, VALUE_COLUMN, PROVENANCE)
        if (
            summed & by
            and whole.get(VALUE_COLUMN) is not None
            and {name: cell for name, cell in part.items() if name not in apart}
            == {name: cell for name, cell in whole.items() if name not in apart}
        ):
            return CoveringAmount(
                member=outer,
                value=whole[VALUE_COLUMN],
                unit=whole.get(UNIT_COLUMN),
                series=whole[STAT_VAR_COLUMN],
            )
    return None


def _amounts_of(
    parts: Sequence[CountedRows], ref: str, found: CountedTwice
) -> dict[str, tuple[dict[str, Any], set[int]]]:
    """Each amount of `ref` that a plain sum adds in the period of `found`: its cells, and the values
    that add it. Two at most, since more than one is as good as many."""
    amounts: dict[str, tuple[dict[str, Any], set[int]]] = {}
    for part in parts:
        source = part.source
        if (
            part.in_part
            or part.taken
            or part.difference
            or part.in_doubt
            or found.dimension not in source.column_names
        ):
            continue
        of_ref = array_kernel(
            "and_",
            array_kernel("equal", source.column(found.dimension).combine_chunks(), ref),
            array_kernel("equal", source.column(TIME_PERIOD_COLUMN).combine_chunks(), found.period),
        )
        at = array_kernel("indices_nonzero", of_ref).cast(part.rows.type)
        counted = _of_rows(part, array_kernel("is_in", part.rows, value_set=at))
        for row in cast("list[int]", counted.rows.unique()[:2].to_pylist()):
            held = source.select([name for name in source.column_names if name != NOUGHT])
            held = held.slice(row, 1)
            cells = held.to_pylist()[0]
            if UNIT_COLUMN in cells:
                cells[UNIT_COLUMN] = Units.of(held).cells[0]
            values = counted.values.filter(array_kernel("equal", counted.rows, row))
            key = repr(sorted(cells.items(), key=lambda cell: cell[0]))
            amounts.setdefault(key, (cells, set()))[1].update(cast("list[int]", values.to_pylist()))
            if len(amounts) > 1:
                return amounts
    return amounts


def _divided(amounts: Amounts) -> Iterator[Sequence[CountedRows]]:
    """The parts of the sum that each step divides, where some are added in full."""
    for divisors in amounts.divisors:
        if all(part.in_part for part in divisors.counted):
            continue
        read = divisors.quotients.unique()
        yield [
            _of_rows(part, array_kernel("is_in", part.values, value_set=read))
            for part in divisors.counted
        ]


type _Checks = Mapping[bool, SeriesCheck]
"""The check of a sum by its series, of what it adds and, where it takes anything away, of that."""


def _of_groups(
    amounts: Amounts, *, memberships: Memberships, checks: Sequence[_Checks] = ()
) -> Checked[CountedTwice]:
    """The surest two places or parties that a value counts twice. `checks` has those of each
    sum."""
    held: list[Checked[CountedTwice]] = []
    for at, parts in enumerate(_sums(amounts)):
        if any(_surely(each) for each in held):
            break
        if at and memberships.spent():
            held.append(Checked(cut=Cut.AGAIN))
            break
        held += _both_ways(parts, memberships=memberships, checks=checks[at] if checks else {})
    cut = functools.reduce(surer_cut, (each.cut for each in held), None)
    # Of two that are not known, the first: a sum that was not checked is as open as a named pair.
    told = [each for each in held if each != Checked()]
    if not told:
        return Checked()
    best = min(told, key=lambda each: 2 if each.found is None else each.found.doubt)
    return Checked(best.found, cut)


def _surely(checked: Checked[CountedTwice]) -> bool:
    return checked.found is not None and not checked.found.doubt


def _both_ways(
    parts: Sequence[CountedRows], *, memberships: Memberships, checks: _Checks
) -> list[Checked[CountedTwice]]:
    """What a sum of `parts` adds twice, and unless that is sure what it takes away twice."""
    found = shared_amount(_added(parts), memberships=memberships, beside=checks.get(False))
    if _surely(found) or not any(part.taken for part in parts):
        return [found]
    if memberships.spent():
        return [found, Checked(cut=Cut.AGAIN)]
    taken = shared_amount(
        _added(parts), memberships=memberships, taken_away=True, beside=checks.get(True)
    )
    return [found, taken]


def _added(parts: Sequence[CountedRows]) -> list[Added]:
    added = []
    above = 0
    for part in parts:
        sides = array_kernel("add", part.sides, pa.scalar(above, pa.int32()))
        added.append(Added(counted=part, cells=part.values, sides=sides))
        above += (scalar_kernel("max", part.sides).as_py() or 0) + 1
    return added


def _of_rows(part: CountedRows, kept: pa.Array) -> CountedRows:
    return replace(
        part,
        rows=part.rows.filter(kept),
        values=part.values.filter(kept),
        sides=part.sides.filter(kept),
    )


def _sides(feed: Feed, rows: pa.Array, values: pa.Array) -> pa.Array:
    """A number for each of `rows`, rows of `feed` that `values` count, one number for those of a
    value and place. The parties of a flow role that has no total among them
    (`kernel.common.without_party_totals`) share nothing, so the party tells two rows apart only
    where `Feed.totals_beside` says that one may be left. Places at one level inside countries share
    nothing either, and of rows in doubt a value has one alone."""
    value = dense(values)
    if feed.in_doubt:
        return value[0]
    names = feed.rows.column_names
    roles = (
        [PLACE_ROLE] if PLACE_ROLE in names and not _at_one_level_in_countries(feed.rows) else []
    )
    if feed.totals_beside:
        roles += [
            role
            for role in sorted(PARTY_ROLES.intersection(names))
            if kind_column(role) in names and TOTAL_KIND in distinct(feed.rows, kind_column(role))
        ]
    if not roles:
        return value[0]
    codes = [([value[0]], value[1] + 1)]
    for role in roles:
        (refs,), texts = text_codes([feed.rows.column(role)])
        codes.append(([refs.take(rows)], len(texts) + 1))
    return dense(combined(codes, counts=(len(rows),))[0])[0]


def _again(before: Sequence[CountedRows], parts: Sequence[CountedRows]) -> list[CountedRows]:
    """`parts` with those of a value that `before` has exactly the same amounts of as `again`."""
    if not before or not parts:
        return list(parts)
    ones, others = (
        pa.table({"value": pa.concat_arrays([part.values for part in held])})
        .group_by("value")
        .aggregate([([], "count_all")])
        for held in (before, parts)
    )
    alike = ones.join(others, keys=["value", "count_all"], join_type="inner")
    values = alike.column("value").combine_chunks()
    if not len(values):
        return list(parts)
    same = same_amounts(
        *(
            [_of_rows(part, array_kernel("is_in", part.values, value_set=values)) for part in held]
            for held in (before, parts)
        )
    )
    found = []
    for part in parts:
        repeated = array_kernel("is_in", part.values, value_set=same)
        found.append(replace(_of_rows(part, repeated), again=True))
        found.append(_of_rows(part, array_kernel("invert", repeated)))
    return [part for part in found if len(part.rows)]


def _at_one_level_in_countries(rows: pa.Table) -> bool:
    """Whether the places of `rows` are parts of countries at one level by their place-type column,
    such as states, so that none includes another. Two places typed `Country` can overlap, as a
    former state and its successors do, and so can two regions."""
    column = type_column(PLACE_ROLE)
    if column not in rows.column_names:
        return False
    levels = [levels_of(cell) for cell in distinct(rows, column)]
    return bool(frozenset.intersection(LEVELS_IN_COUNTRIES, *levels)) and not any(
        COUNTRY_LEVEL in each for each in levels
    )


def _paired(ones: pa.Array, others: pa.Array, *, most: int) -> tuple[pa.Array, pa.Array] | None:
    """The row numbers of every two equal codes, one of `ones` and one of `others`, or `None`
    where they are more than `most`."""
    if scalar_kernel("count_distinct", others).as_py() == len(others):
        found = array_kernel("index_in", ones, value_set=others)
        if len(found) - found.null_count > most:
            return None
        if not found.null_count:
            return row_numbers(len(ones)), found
        kept = array_kernel("is_valid", found)
        return row_numbers(len(ones)).filter(kept), found.filter(kept)
    held = array_kernel("value_counts", others)
    assert isinstance(held, pa.StructArray)
    counts = held.field("counts").take(
        array_kernel("index_in", ones, value_set=held.field("values"))
    )
    if (scalar_kernel("sum", counts).as_py() or 0) > most:
        return None
    joined = pa.table({"code": ones, "one": row_numbers(len(ones))}).join(
        pa.table({"code": others, "other": row_numbers(len(others))}),
        keys="code",
        join_type="inner",
    )
    return joined.column("one").combine_chunks(), joined.column("other").combine_chunks()


def _source_rows(rows: pa.Table, frame: Frame) -> pa.Array:
    """The row number in `frame` of each of `rows`, some of its rows. A frame has one row for each
    of its cells and facets, so the first match is the row."""
    if rows.num_rows == frame.num_rows:
        return row_numbers(frame.num_rows)
    keys = [
        name
        for name in rows.column_names
        if name in frame.columns and pa.types.is_string(plain(rows.schema.field(name).type))
    ]
    mine, theirs = row_codes(
        [(rows.column(name), frame.table.column(name)) for name in keys],
        counts=(rows.num_rows, frame.num_rows),
    )
    return array_kernel("index_in", mine, value_set=theirs)
