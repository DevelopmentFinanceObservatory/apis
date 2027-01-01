"""Whether a build read a source row that an operator named as wrong. It compares rows, not
datasets, so a dataset with another year or place that reads the same row is caught. Unit and
value take no part, so a converted row matches too. A build with one such row is refused whole.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.stores.database.withheld_rows import RowsChecked, WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.composites import can_be_from
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace


def refused_rows(
    tables: Iterable[pa.Table],
    entries: Collection[WithheldRows],
    *,
    trace: ManifestTrace | Mapping[str, object],
    index: CodeIndex | None,
    variables: Collection[str] | None = None,
) -> WithheldRows | None:
    """The first entry a row of `tables` matches. `variables` of `None` means the caller does not
    know them.
    """
    known = None if variables is None else set(map(bare_dcid, variables))
    left = [
        each
        for each in of_sources(entries, source_refs_of(trace), index)
        if known is None or each.stat_var in known
    ]
    if not left:
        return None
    return next((each for table in tables if (each := _first_match(table, left))), None)


def matching_rows(
    table: pa.Table,
    entries: Collection[WithheldRows],
    *,
    trace: ManifestTrace | Mapping[str, object],
    index: CodeIndex | None,
) -> pa.Table:
    roles = frame_entity_columns(table.column_names)
    wanted = pa.chunked_array([pa.repeat(pa.scalar(False), table.num_rows)])
    for entry in of_sources(entries, source_refs_of(trace), index):
        rows = _holds(table, (STAT_VAR_COLUMN,), entry.stat_var)
        for node in entry.nodes:
            rows = pc.and_(rows, _holds(table, roles, node))
        periods = table.column(TIME_PERIOD_COLUMN)
        covered = [each for each in periods.unique().to_pylist() if entry.covers(each)]
        of_period = pc.is_in(periods, value_set=pa.array(covered, periods.type))
        wanted = pc.or_(wanted, pc.and_(rows, of_period))
    return table.filter(cast("pa.ChunkedArray", wanted))


def checked_rows(
    entries: Collection[WithheldRows], variables: Iterable[frozenset[str] | None]
) -> RowsChecked:
    every = list(variables)
    known = [each for each in every if each is not None]
    return RowsChecked(
        entries=frozenset(entries),
        variables=frozenset().union(*known) if len(known) == len(every) else None,
    )


def of_sources(
    entries: Collection[WithheldRows], sources: Sequence[str], index: CodeIndex | None
) -> list[WithheldRows]:
    return sorted(
        (each for each in entries if can_be_from(each.source, sources, index=index)),
        key=lambda each: (each.version_id, each.stat_var, sorted(each.nodes)),
    )


def _first_match(table: pa.Table, entries: Sequence[WithheldRows]) -> WithheldRows | None:
    named = {bare_dcid(str(each)) for each in table.column(STAT_VAR_COLUMN).unique().to_pylist()}
    roles = frame_entity_columns(table.column_names)
    compared = table.select([STAT_VAR_COLUMN, *roles, TIME_PERIOD_COLUMN])
    of_variable: dict[str, pa.Table] = {}
    for entry in entries:
        variable = entry.stat_var
        if variable not in named:
            continue
        if variable not in of_variable:
            of_variable[variable] = compared.filter(_holds(compared, (STAT_VAR_COLUMN,), variable))
        rows = of_variable[variable]
        for node in entry.nodes:
            rows = rows.filter(_holds(rows, roles, node))
        if any(map(entry.covers, rows.column(TIME_PERIOD_COLUMN).unique().to_pylist())):
            return entry
    return None


def _holds(table: pa.Table, columns: Sequence[str], node: str) -> pa.ChunkedArray:
    names = pa.array([node, f"dcid:{node}"])
    found = pa.chunked_array([pa.repeat(pa.scalar(False), table.num_rows)])
    for name in columns:
        cells = pc.is_in(table.column(name).cast(pa.string()), value_set=names)
        found = cast("pa.ChunkedArray", pc.or_(found, cells))
    return found


__all__ = ["checked_rows", "matching_rows", "of_sources", "refused_rows"]
