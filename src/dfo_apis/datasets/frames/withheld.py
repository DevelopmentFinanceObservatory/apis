"""Whether a build read a source row that an operator named as wrong (`stores.database.withheld_rows`).

A block compares what two datasets say, so it misses a dataset with another year or place that
reads the same wrong row. This compares the rows themselves, whatever dataset they are for: the
variable, the nodes in the role columns, the period and the source. The unit and the value take no
part, so a converted row is found too. A build with one such row is refused whole.

A figure that the source publishes for a region, or under another variable, is another row, which
the operator names too. A calculation compares the stored rows of each base version under it
(`analysis.builds.withheld_inputs`).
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
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace


def refused_rows(
    tables: Iterable[pa.Table],
    entries: Collection[WithheldRows],
    *,
    trace: ManifestTrace | Mapping[str, object],
    index: CodeIndex | None,
) -> WithheldRows | None:
    """The first of `entries` that a row of `tables`, a frame read from the sources of `trace`,
    matches, `None` where none does. With no entry nothing is read."""
    left = of_sources(entries, source_refs_of(trace), index)
    if not left:
        return None
    return next((each for table in tables if (each := _first_match(table, left))), None)


def checked_rows(
    entries: Collection[WithheldRows], variables: Iterable[frozenset[str] | None]
) -> RowsChecked:
    """What publication compares the rows named since with, of a build that compared `entries` and
    read rows of each set of `variables`, `None` for one it does not know."""
    every = list(variables)
    known = [each for each in every if each is not None]
    return RowsChecked(
        entries=frozenset(entries),
        variables=frozenset().union(*known) if len(known) == len(every) else None,
    )


def of_sources(
    entries: Collection[WithheldRows], sources: Sequence[str], index: CodeIndex | None
) -> list[WithheldRows]:
    """Those of `entries` that can be read from `sources`, in a fixed order. A declared dataset and
    each provenance it is made of are one source here, since a row has the id of the dataset."""

    def one_dataset(source: str) -> str:
        return source if index is None else index.dataset_of(source)

    read = set(map(one_dataset, sources))
    return sorted(
        (
            each
            for each in entries
            if each.source is None or not read or one_dataset(each.source) in read
        ),
        key=lambda each: (each.version_id, each.stat_var, sorted(each.nodes)),
    )


def _first_match(table: pa.Table, entries: Sequence[WithheldRows]) -> WithheldRows | None:
    named = {bare_dcid(str(each)) for each in table.column(STAT_VAR_COLUMN).unique().to_pylist()}
    roles = frame_entity_columns(table.column_names)
    for entry in entries:
        if entry.stat_var not in named:
            continue
        rows = _holds(table, (STAT_VAR_COLUMN,), entry.stat_var)
        for node in entry.nodes:
            rows = pc.and_(rows, _holds(table, roles, node))
        periods = table.column(TIME_PERIOD_COLUMN).filter(rows).unique()
        if any(entry.covers(period) for period in periods.to_pylist()):
            return entry
    return None


def _holds(table: pa.Table, columns: Sequence[str], node: str) -> pa.ChunkedArray:
    """Whether one of `columns` has `node` in each row of `table`, written with `dcid:` or not."""
    names = pa.array([node, f"dcid:{node}"])
    found = pa.chunked_array([pa.repeat(pa.scalar(False), table.num_rows)])
    for name in columns:
        cells = pc.is_in(table.column(name).cast(pa.string()), value_set=names)
        found = cast("pa.ChunkedArray", pc.or_(found, cells))
    return found


__all__ = ["checked_rows", "of_sources", "refused_rows"]
