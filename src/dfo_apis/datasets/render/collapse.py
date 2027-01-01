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

STAT_VAR_REF_PREFIX = "dcid:"
"""Must match `groupby`'s constant of the same name."""


STATUS_COLUMN = "status"
"""`Frame.build` reserves `status`. Local to avoid importing the grammar package."""


@dataclass(frozen=True)
class GroupbyCollapseRendering:
    """The canonical frame from a collapse, `stat_var` restored and each kept code axis a string
    column. `content_version` is minted from `frame_sha256`, or is the base's when `frame` is the
    base frame. The reporter counts are 0 for a dataset declaring no overlap.
    """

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
        return self.summed_reporters > 0


KEPT_AXIS_PREFIX = f"{STAT_VAR_COLUMN}_"


def groupby_population(
    *,
    decoded_code_systems: Sequence[str],
    resolved_stat_var_refs: Iterable[str],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[tuple[str, ...], frozenset[tuple[object, ...]]]:
    """`refuse_decode_gaps` must run first, since every requested code system is indexed directly."""
    columns = (STAT_VAR_COLUMN, *(f"{STAT_VAR_COLUMN}_{cs}" for cs in decoded_code_systems))
    members = frozenset(
        (ref, *(lookup[ref][cs] for cs in decoded_code_systems)) for ref in resolved_stat_var_refs
    )
    return columns, members


@dataclass(frozen=True)
class FrameSlice(ArrowRows):
    """A decoded slice has more than a frame's columns, so it is no `FrameSlice`."""


class Collapsed(NamedTuple):
    """A check-only collapse builds only the fold."""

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
    """The coverage a collapse reads an absent member from, scoped to the pinned member provenances.
    A composite identity pins none.
    """
    if index is None:
        return None
    if identity_composite(MemberQuery(identity), code_index=code_index) is not None:
        return MemberCoverage(index=index)
    return MemberCoverage(
        index=index, scope=provenance_pin(MemberQuery(identity), code_index=code_index)
    )


def reporter_warnings(*, summed: int, framed: int) -> list[MaterialisationWarning]:
    """`reporters_summed` already says the frame has several, so it replaces `reporters_combined`."""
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
    splice.note(table.column(STAT_VAR_COLUMN), table.select(list(splice.cell_columns)))


def note_reporter_rows(reporters: ReporterCheck, table: Table) -> None:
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
    reporters.note(
        table.column(STAT_VAR_COLUMN),
        table.column(REPORTING_ORGANISATION_COLUMN),
        table.select(list(reporters.cell_columns)),
    )


def noting_reporters(
    slices: Iterable[FrameSlice], reporters: ReporterCheck
) -> Iterator[FrameSlice]:
    for frame_slice in slices:
        _note_reporter_arrow(reporters, frame_slice.table)
        yield frame_slice


def selected_table_rows(table: Table, selection: Mapping[str, frozenset[str]]) -> Table:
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
    distinct = set(provenance_refs)
    return code_index.composite(next(iter(distinct))) if len(distinct) == 1 else None


def monotonic() -> float:
    return time.monotonic()
