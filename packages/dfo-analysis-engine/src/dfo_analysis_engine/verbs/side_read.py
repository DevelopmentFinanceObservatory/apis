"""What a verb read of one input (`SideRead`).

A result without a column its input listed may bring back a member an earlier sum left out, and only
the verb knows which rows it read, so each verb states it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.common import entity_roles, role_columns
from dfo_analysis_engine.verbs.leave_out import LeftOutMember


@dataclass(frozen=True, kw_only=True)
class SideRead:
    """One side of a call. `rows` use the input's column names, and `names` maps them to the
    result's. `names` leaves out `stat_var` where the verb writes one.
    """

    slot: str
    rows: pa.Table = field(repr=False)
    names: Mapping[str, str]
    left_out: tuple[LeftOutMember, ...] = ()

    def dropped(self, frame: Frame) -> tuple[str, ...]:
        """The entity roles the result has no column for. A place with only its type kept counts,
        since a row of one type may include a place of another.
        """
        return tuple(role for role in entity_roles(frame) if role not in self.names)


def same_names(columns: Iterable[str], *, keeps_variable: bool = True) -> dict[str, str]:
    names = {column: column for column in columns}
    return {**names, STAT_VAR_COLUMN: STAT_VAR_COLUMN} if keeps_variable else names


def described(frame: Frame, table: pa.Table) -> pa.Table:
    return table.select([STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, *role_columns(frame)])
