from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

import pyarrow as pa
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.groupby import SpliceCheck
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage, ReporterCheck
from dfo_apis.datasets.identities.adapter import identity_composite, provenance_pin
from dfo_apis.datasets.wire.warnings import (
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    reporters_combined_message,
    reporters_summed_message,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.formats import ArrowRows, Table
from dfo_data_tools.materialise.output.groupby_codes import CodesCollapse
from dfo_data_tools.materialise.output.pivot import DecodePlan
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN

STAT_VAR_COLUMN = "stat_var"
"""Shared with decode and groupby. A non-empty collapse set includes `stat_var`."""


STAT_VAR_REF_PREFIX = "dcid:"
"""Mirrors `datasets_api.groupby`'s own constant of the same name -- the
family ref a collapse to a frame mints when more than one member contributed
rows."""


STATUS_COLUMN = "status"
"""`Frame.build` reserves `status`. `_full_collapse_frame` strips it before rebuilding. The local
constant avoids importing the grammar package for one name."""


@dataclass(frozen=True)
class GroupbyCollapseRendering:
    """The canonical frame from a collapse, with `stat_var` restored on every row and each kept
    code axis as a string grain column. `role_columns` names the frame's roles, each kept code
    axis's column included. It is independent of selected columns, pivot, and format.
    `frame_sha256` is the hash of `frame`. `content_version` is the version `frame` is: minted
    from that hash alone, or the base version's token when `frame` is the base frame
    (`render_and_store`).
    `contributing_member_count` counts distinct statistical variables with rows that a `groupby.codes`
    selection keeps, every one with no selection. Callers use it to warn about sums. `adds` says
    whether the collapse added those statistical variables together (`groupby.adds_stat_vars`). A re-key
    that keeps each `StatVar` in a tuple of its adds none. `summed_reporters` counts the
    reporting organisations of the totals adding the rows of two or more of them, 0 when none
    does (`groupby.ReporterCheck.summed_reporters`), the count the `reporters_summed` warning
    states. `framed_reporters` counts the reporting organisations whose rows the frame has
    (`groupby.ReporterCheck.framed_reporters`), the count the `reporters_combined` warning
    states. Both are 0 for a frame of a dataset declaring no overlap."""

    frame: Frame
    role_columns: tuple[str, ...]
    frame_sha256: str
    content_version: str
    stat_var_ref: str
    contributing_member_count: int
    adds: bool = True
    summed_reporters: int = 0
    framed_reporters: int = 0

    @property
    def reporters_summed(self) -> bool:
        """Whether a total adds the rows of two or more reporting organisations."""
        return self.summed_reporters > 0


KEPT_AXIS_PREFIX = f"{STAT_VAR_COLUMN}_"
"""The prefix of the role column a collapse keeps a code axis in (`stat_var_<code_system>`)."""


def groupby_population(
    *,
    decoded_code_systems: Sequence[str],
    resolved_stat_var_refs: Iterable[str],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[tuple[str, ...], frozenset[tuple[object, ...]]]:
    """Projects each resolved `StatVar` to `(stat_var, decoded values...)` for groupby population
    checks. It uses the same decode lookup as the table. `refuse_decode_gaps` must run first because
    this function indexes every requested code system directly."""
    columns = (STAT_VAR_COLUMN, *(f"{STAT_VAR_COLUMN}_{cs}" for cs in decoded_code_systems))
    members = frozenset(
        (ref, *(lookup[ref][cs] for cs in decoded_code_systems)) for ref in resolved_stat_var_refs
    )
    return columns, members


@dataclass(frozen=True)
class FrameSlice(ArrowRows):
    """A slice of a canonical frame: its Arrow `table`, and the tuple rows `Frame.rows` gives
    built on first read of `rows`. A decoded slice (`_decode_in_arrow`) is an `ArrowRows` that
    has more than a frame's columns, so it is no `FrameSlice`."""


class Collapsed(NamedTuple):
    """`_reshape_groupby_collapse`'s result: the collapsed table, any decode plan it left, its
    grammar frame, and the fold of a check-only collapse, which builds none of the others."""

    table: Table
    decode_plan: DecodePlan | None
    collapse: GroupbyCollapseRendering | None
    checked: CodesCollapse | None = None


def member_coverage(
    index: Callable[[], CoverageIndex] | None,
    *,
    identity: Mapping[str, object],
    code_index: CodeIndex,
) -> MemberCoverage | None:
    """The release coverage a collapse of `identity`'s frame reads an absent member's observation groups
    from (`groupby.MemberCoverage`): `index`, read only when a total misses a member, scoped
    to the member provenances `identity` pins (`adapter.provenance_pin`). A composite
    identity pins no member, so it reads every member. None without `index`."""
    if index is None:
        return None
    if identity_composite(MemberQuery(identity), code_index=code_index) is not None:
        return MemberCoverage(index=index)
    return MemberCoverage(
        index=index, scope=provenance_pin(MemberQuery(identity), code_index=code_index)
    )


def reporter_warnings(*, summed: int, framed: int) -> list[MaterialisationWarning]:
    """The reporter warning of a collapse whose totals adding two or more reporting
    organisations name `summed` of them and whose frame has the rows of `framed`:
    `reporters_summed` when a total adds two or more, which already says the frame has
    several, else `reporters_combined` when the frame sets two or more side by side, else
    none. Each states its count in `reporting_organisation_count`."""
    if summed >= 2:
        return [
            {
                "code": REPORTERS_SUMMED,
                "severity": "warn",
                "message": reporters_summed_message(),
                "reporting_organisation_count": summed,
            }
        ]
    if framed >= 2:
        return [
            {
                "code": REPORTERS_COMBINED,
                "severity": "warn",
                "message": reporters_combined_message(framed),
                "reporting_organisation_count": framed,
            }
        ]
    return []


def note_splice_rows(splice: SpliceCheck, table: Table) -> None:
    """Note every row of `table` in `splice`: from its Arrow table when it is a frame slice
    (`FrameSlice`), else from its tuple rows, a non-string `stat_var` cell noted as none."""
    if isinstance(table, FrameSlice):
        _note_splice_arrow(splice, table.table)
        return
    stat_var = table.columns.index(STAT_VAR_COLUMN)
    splice.note(
        pa.array(
            [row[stat_var] if isinstance(row[stat_var], str) else None for row in table.rows],
            pa.string(),
        ),
        pa.table(
            {
                column: [row[table.columns.index(column)] for row in table.rows]
                for column in splice.cell_columns
            }
        ),
    )


def _note_splice_arrow(splice: SpliceCheck, table: pa.Table) -> None:
    """Note every row of the frame slice `table` in `splice`."""
    splice.note(table.column(STAT_VAR_COLUMN), table.select(list(splice.cell_columns)))


def note_reporter_rows(reporters: ReporterCheck, table: Table) -> None:
    """Note every row of `table` in `reporters`: from its Arrow table when it is a frame
    slice (`FrameSlice`), else from its tuple rows, a non-string `stat_var` cell noted as
    none."""
    if isinstance(table, FrameSlice):
        _note_reporter_arrow(reporters, table.table)
        return
    stat_var = table.columns.index(STAT_VAR_COLUMN)
    reporter = table.columns.index(REPORTING_ORGANISATION_COLUMN)
    reporters.note(
        pa.array(
            [row[stat_var] if isinstance(row[stat_var], str) else None for row in table.rows],
            pa.string(),
        ),
        pa.array([row[reporter] for row in table.rows], pa.string()),
        pa.table(
            {
                column: [row[table.columns.index(column)] for row in table.rows]
                for column in reporters.cell_columns
            }
        ),
    )


def _note_reporter_arrow(reporters: ReporterCheck, table: pa.Table) -> None:
    """Note every row of the frame slice `table` in `reporters`."""
    reporters.note(
        table.column(STAT_VAR_COLUMN),
        table.column(REPORTING_ORGANISATION_COLUMN),
        table.select(list(reporters.cell_columns)),
    )


def noting_reporters(
    slices: Iterable[FrameSlice], reporters: ReporterCheck
) -> Iterator[FrameSlice]:
    """`slices`, each noted in `reporters` from its Arrow table as it passes."""
    for frame_slice in slices:
        _note_reporter_arrow(reporters, frame_slice.table)
        yield frame_slice


def selected_table_rows(table: Table, selection: Mapping[str, frozenset[str]]) -> Table:
    """The rows of the decoded `table` whose `stat_var_<axis>` cell is one of `selection`'s
    codes on each of its axes, in their order."""
    positions = {
        table.columns.index(f"{KEPT_AXIS_PREFIX}{axis}"): codes for axis, codes in selection.items()
    }
    return cast(
        Table,
        ReshapeTable(
            columns=table.columns,
            rows=tuple(
                row
                for row in table.rows
                if all(row[position] in codes for position, codes in positions.items())
            ),
        ),
    )


def declared_frame_composite(
    code_index: CodeIndex, provenance_refs: Sequence[str]
) -> CompositeDeclaration | None:
    """The declared composite a frame's rows include as their one provenance, or `None` for a
    frame of a dataset or of several provenances."""
    distinct = set(provenance_refs)
    return code_index.composite(next(iter(distinct))) if len(distinct) == 1 else None


def monotonic() -> float:
    return time.monotonic()
