"""A groupby result held as Arrow or as rows, and its rows as the row engine reads them.

A collapse over frame slices gives an Arrow table (`groupby_codes.CodesCollapse.table`), and one
over a frame held as rows a `reshape.Table`. `rows_table` reads either as rows.
"""

from __future__ import annotations

import pyarrow as pa

from materialise.formats import canonical_frame_rows
from materialise.reshape import Table

type GroupedTable = pa.Table | Table
"""A groupby result: an Arrow table from `groupby_codes.collapse_codes`, or a `reshape.Table`
where the row engine gave it."""


def rows_table(table: GroupedTable) -> Table:
    """`table` as a `reshape.Table`, its cells as `Frame.rows` gives them
    (`formats.canonical_frame_rows`)."""
    if isinstance(table, Table):
        return table
    return Table(columns=tuple(table.column_names), rows=tuple(canonical_frame_rows(table)))
