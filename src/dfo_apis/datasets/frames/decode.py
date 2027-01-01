"""Build the decode plan of a frame's code-system columns from the `CodeIndex`, with no I/O.

A decoded cell is the code's dcid, so a relabelled code keeps its cell.
"""

from __future__ import annotations

from collections.abc import Iterable

import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.materialise.output.pivot import DecodePlan
from dfo_data_tools.materialise.output.reshape import TableLike
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_STAT_VAR_COLUMN = "stat_var"
"""Must match `dfo_data_tools.materialise.output.reshape.STAT_VAR_COLUMN`."""


_STAT_VAR_REF_PREFIX = "dcid:"
"""Must match `frame_build._STAT_VAR_REF_PREFIX`. The code index spells a `StatVar` without the
prefix, so it is stripped before matching.
"""


def _bare_dcid(ref: str) -> str:
    return ref.removeprefix(_STAT_VAR_REF_PREFIX)


def distinct_string_cells(table: TableLike, column: str) -> list[str]:
    """The distinct `str` cells in first-seen order. An Arrow table answers without building `rows`,
    which is slow on large frames.
    """
    arrow = getattr(table, "table", None)
    if isinstance(arrow, pa.Table) and column in arrow.column_names:
        values = arrow.column(column)
        if pa.types.is_string(values.type) or pa.types.is_large_string(values.type):
            return pc.unique(values).drop_null().to_pylist()
    position = table.columns.index(column)
    seen: dict[str, None] = {}
    for row in table.rows:
        cell = row[position]
        if isinstance(cell, str):
            seen[cell] = None
    return list(seen)


def build_decode_plan(
    table: TableLike, *, index: CodeIndex, extra_refs: Iterable[str] = ()
) -> DecodePlan | None:
    """The `(requests, lookup)` plan, or `None` when decoding would add no column. `extra_refs` adds
    statistical variables with no table rows.

    A composite frame leaves out the code systems its components bind: they restate the component,
    which `stat_var` names, and a sum would split on them.

    A ref or code that cannot be resolved has no `lookup` entry, so its cell is empty with an
    `enrichment_unavailable` warning.
    """
    refs: set[str] = set(extra_refs)
    if _STAT_VAR_COLUMN in table.columns:
        refs.update(distinct_string_cells(table, _STAT_VAR_COLUMN))
    if not refs:
        return None
    marked = _component_marker_axes(table, index=index)

    statvars = _index_rows(refs, index=index)
    code_systems = set(_code_systems(statvars.values(), index=index)) - marked
    if not code_systems:
        return None

    lookup: dict[str, dict[str, str]] = {}
    for ref in refs:
        statvar = statvars.get(ref)
        cells: dict[str, str] = {}
        for code_system in code_systems:
            if statvar is None:
                continue  # A genuine index gap for every code system on this row.
            value_dcid = statvar.constraint_properties.get(code_system)
            if value_dcid is None:
                cells[code_system] = index.declarations[code_system].absent_reading
                continue
            if index.code_by_dcid(value_dcid) is not None:
                cells[code_system] = value_dcid
        lookup[ref] = cells

    requests = tuple((_STAT_VAR_COLUMN, code_system) for code_system in sorted(code_systems))
    return DecodePlan(requests=requests, lookup=lookup)


def statvar_code_systems(refs: Iterable[str], *, index: CodeIndex) -> frozenset[str] | None:
    """The code systems the refs' `StatVar` rows constrain. `None` where there are refs but the
    index has none of them, so their systems are unknown.
    """
    refs = list(refs)
    rows = _index_rows(refs, index=index)
    if refs and not rows:
        return None
    return _code_systems(rows.values(), index=index)


def _index_rows(refs: Iterable[str], *, index: CodeIndex) -> dict[str, StatVarRow]:
    rows: dict[str, StatVarRow] = {}
    for ref in refs:
        dcid = _bare_dcid(ref)
        if dcid in index.family_by_dcid and (row := index.statvar_by_dcid(dcid)) is not None:
            rows[ref] = row
    return rows


def _code_systems(rows: Iterable[StatVarRow], *, index: CodeIndex) -> frozenset[str]:
    return frozenset(
        code_system
        for row in rows
        for code_system in row.constraint_properties.keys() & index.declarations.keys()
    )


def _component_marker_axes(table: TableLike, *, index: CodeIndex) -> frozenset[str]:
    if PROVENANCE_COLUMN not in table.columns:
        return frozenset()
    provenances = distinct_string_cells(table, PROVENANCE_COLUMN)
    return frozenset(
        code_system
        for provenance in provenances
        if (composite := index.composite(provenance)) is not None
        for recipe in composite.components
        for code_system in recipe.bind
    )
