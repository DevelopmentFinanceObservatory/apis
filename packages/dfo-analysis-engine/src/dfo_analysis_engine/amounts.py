"""What each value of a result adds up, kept so that a later sum can tell what it counts twice.

A sum over places or parties leaves a frame that does not name them. A later step that adds two
such values, such as a sum for Kenya and a sum for the World, reads two rows with nothing to say
that the one includes the other. So a step states, beside its rows, the amounts each value counts
(`engine.memberships.Amounts`): the rows of the roots under it, by their numbers.

- A `filter`, a `rank` and a `growth` keep each row's amounts, as does a `join` those of both
  sides.
- An `aggregate`, a `share_of` and a `quotient_of` give a value the amounts of the rows summed
  into it, a share those of its numerator. A largest or smallest value has those of the row it is
  taken from alone (`picked`).
- A `sum_of` gives a value the amounts of both sides.
- A `compare` gives a difference the amounts of both sides, those of the side it subtracts as
  taken away.

A frame whose rows still name their own cells states none, since each row is one amount.
`dfo_analysis_engine.shared_amounts` finds the amounts two values share.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
)

from dfo_analysis_engine.engine.columnar import distinct
from dfo_analysis_engine.engine.common import entity_roles
from dfo_analysis_engine.engine.memberships import Amounts, CountedRows, CountedTwice, Memberships
from dfo_analysis_engine.place_type import (
    COUNTRY_LEVEL,
    LEVELS_IN_COUNTRIES,
    PLACE_ROLE,
    levels_of,
    type_column,
)
from dfo_analysis_engine.row_codes import dense, plain, row_codes, row_numbers, text_codes
from dfo_analysis_engine.shared_amounts import (
    PROVENANCE,
    Added,
    shared_amount,
)

NOT_KNOWN = Amounts(parts=None)

_MOST_A_ROW = 4
_MOST_ANYWHERE = 1_000_000
"""The most rows a result's amounts have: `_MOST_A_ROW` for each row they are read from, or
`_MOST_ANYWHERE` where that is more. A join that repeats a large total beside every row passes it,
and what its values add up is then not known. A row takes eight bytes."""


@dataclass(frozen=True, kw_only=True)
class Feed:
    """Rows a step reads: the `rows` it uses of `frame`, whose values add up `amounts`, and the
    column of `rows` that each column of the result in `on` was read from. `in_part`, `taken`,
    `chosen` and `in_doubt` say how the step counts them (`CountedRows`)."""

    frame: Frame
    amounts: Amounts | None
    rows: pa.Table
    on: Mapping[str, str]
    in_part: bool = False
    taken: bool = False
    chosen: bool = False
    in_doubt: bool = False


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


def fed(result: pa.Table, feeds: Sequence[Feed]) -> Amounts:
    """The amounts each row of `result` counts, from the rows of `feeds` it matches."""
    parts: list[CountedRows] = []
    read = 0
    for feed in feeds:
        if feed.amounts is not None and feed.amounts.parts is None:
            return NOT_KNOWN
        read += feed.rows.num_rows
        read += sum(len(part.rows) for part in _parts(feed.amounts))
    room = max(_MOST_ANYWHERE, _MOST_A_ROW * read)
    for feed in feeds:
        mine, theirs = row_codes(
            [(result.column(name), feed.rows.column(held)) for name, held in feed.on.items()],
            counts=(result.num_rows, feed.rows.num_rows),
        )
        matched = _paired(theirs, mine, most=room)
        if matched is None:
            return NOT_KNOWN
        rows, values = matched
        if feed.amounts is None:
            parts.append(
                CountedRows(
                    source=feed.rows.select(amount_columns(feed.frame)),
                    rows=rows,
                    values=values,
                    in_part=feed.in_part,
                    taken=feed.taken,
                    chosen=feed.chosen,
                    in_doubt=feed.in_doubt,
                )
            )
            room -= len(rows)
            continue
        sources = _source_rows(feed.rows, feed.frame).take(rows)
        for part in _parts(feed.amounts):
            joined = _paired(part.values, sources, most=room)
            if joined is None:
                return NOT_KNOWN
            counted, at = joined
            parts.append(
                replace(
                    part,
                    rows=part.rows.take(counted),
                    values=values.take(at),
                    in_part=part.in_part or feed.in_part,
                    taken=part.taken != feed.taken,
                    chosen=part.chosen or feed.chosen,
                    in_doubt=part.in_doubt or feed.in_doubt,
                )
            )
            room -= len(counted)
    return Amounts(parts=tuple(parts))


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


def shared_by_sum_of(
    result: pa.Table, left: Feed, right: Feed, *, memberships: Memberships
) -> CountedTwice | None:
    """What a `sum_of` counts twice where it adds a value of `left` to one of `right`."""
    added: list[Added] = []
    for number, feed in enumerate((left, right)):
        amounts = fed(result, [feed])
        if amounts.parts is None:
            return CountedTwice()
        added.extend(
            Added(
                counted=part,
                cells=part.values,
                sides=pa.repeat(pa.scalar(number, pa.int32()), len(part.rows)),
            )
            for part in amounts.parts
        )
    return shared_amount(added, memberships=memberships)


def shared_by_cells(
    rows: pa.Table,
    *,
    frame: Frame,
    amounts: Amounts | None,
    keys: Sequence[str],
    memberships: Memberships,
) -> CountedTwice | None:
    """What a sum or a mean of `rows`, rows of `frame`, into a value for each of `keys` counts
    twice.

    In a frame whose rows name their own amounts, two rows of one place share nothing, since the
    parties of a flow role have had their totals left out (`engine.common.without_party_totals`)."""
    if amounts is None and (
        PLACE_ROLE in keys
        or PLACE_ROLE not in rows.column_names
        or _at_one_level_in_countries(rows)
    ):
        return None
    cells, count = dense(
        row_codes([(rows.column(key),) for key in keys], counts=(rows.num_rows,))[0]
    )
    if count == rows.num_rows:
        return None
    if amounts is None:
        numbers = row_numbers(rows.num_rows)
        each = CountedRows(source=rows.select(amount_columns(frame)), rows=numbers, values=numbers)
        (places,), _ = text_codes([rows.column(PLACE_ROLE)])
        return shared_amount(
            [Added(counted=each, cells=cells, sides=places)], memberships=memberships
        )
    if amounts.parts is None:
        return CountedTwice()
    sources = _source_rows(rows, frame)
    added = []
    for part in amounts.parts:
        at = array_kernel("index_in", part.values, value_set=sources)
        read = array_kernel("is_valid", at)
        added.append(
            Added(
                counted=replace(part, rows=part.rows.filter(read), values=part.values.filter(read)),
                cells=cells.take(at.filter(read)),
                sides=part.values.filter(read),
            )
        )
    return shared_amount(added, memberships=memberships)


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
