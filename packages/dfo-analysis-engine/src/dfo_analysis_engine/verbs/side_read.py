"""What a verb read of one input (`SideRead`), stated by the verb in its result.

A result without a column its input listed gives that column's rows as the figure of all of
them, whether the call added rows or read the one there was, so it may bring back a member an
earlier sum left out. A column may also have another name in the result than in the input. Only
the verb knows which rows it read, the entity it was asked for and how it paired its columns, so
each result has a `reads` with one `SideRead` a side, and what reads them (`run.checked_calls`,
`run.evaluate`) names no verb.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import equal_rows
from dfo_analysis_engine.kernel.common import entity_roles, role_columns
from dfo_analysis_engine.verbs.leave_out import LeftOutMember


@dataclass(frozen=True, kw_only=True)
class SideRead:
    """One side of a call.

    `slot` is the op-spec's frame slot of the side, whose frame is `frame_ref`'s where the
    op-spec leaves the slot out. `rows` are the rows of that input behind the result, those a
    reduction added or a pairing matched, with at least its roles, `stat_var` and `time_period`,
    under the input's own names. `names` gives the result's column for each input column the
    result has from this side. It names `stat_var` where the result keeps the side's variables,
    and leaves it out where the verb writes one. `bound` are the columns whose one cell the
    op-spec names for the figure (`left_entity`, `numerator_entity`), which says whose it is.
    `left_out` are the members the call itself left out of `rows`."""

    slot: str
    rows: pa.Table = field(repr=False)
    names: Mapping[str, str]
    bound: tuple[str, ...] = ()
    left_out: tuple[LeftOutMember, ...] = ()

    def dropped(self, frame: Frame) -> tuple[str, ...]:
        """The entity roles of `frame`, this side's input, that the result has no column for and
        the op-spec bound to no cell. A place role is one of them where the result has its type
        alone: a row of one type may have the amount of a place of another."""
        return tuple(
            role
            for role in entity_roles(frame)
            if role not in self.names and role not in self.bound
        )


def same_names(columns: Iterable[str], *, keeps_variable: bool = True) -> dict[str, str]:
    """`SideRead.names` for a side whose `columns` the result has under their own names."""
    names = {column: column for column in columns}
    return {**names, STAT_VAR_COLUMN: STAT_VAR_COLUMN} if keeps_variable else names


def bound_alike(rows: pa.Table, other: pa.Table, entity: Iterable[str]) -> tuple[str, ...]:
    """`SideRead.bound` for a side of a sum of `rows` and `other`, aligned row by row: the columns
    of `entity` whose cells are the same in both. The sum adds across any other."""
    return tuple(
        column
        for column in entity
        if column in other.column_names and equal_rows(rows, other, column) == rows.num_rows
    )


def described(frame: Frame, table: pa.Table) -> pa.Table:
    """`table`, rows of `frame`, with the columns `SideRead.rows` needs alone, so a copy of some
    of them takes no values or units."""
    return table.select([STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, *role_columns(frame)])
