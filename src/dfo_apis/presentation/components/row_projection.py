"""The JSON rows of a version, the one row shape `/v2` serves, and the bound on them.

Route 11's `format=json` pages and every component's `payload.rows` state the canonical
Parquet's rows as the CSV states them (`page_rows`): each id bare, a unit as its text, then the
variable's label and each role's label, code, code system and party columns, read from the graph
when the rows are served (`read_enrichment`). `served_rows` projects the rows a component
selected from the Parquet and bounds the projection (`selection.bounded_rows`), so the `/v2`
component read and the component pass's check of a drawing measure the same rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import UNIT_COLUMN, Frame, unit_cell_array, unit_cell_from_json

from dfo_apis.datasets.serving.builds.facts import frame_refs, read_entity_fields
from dfo_apis.datasets.serving.builds.files import CsvEnrichment, enriched_chunks
from dfo_apis.presentation.components.selection import bounded_rows, encoded
from dfo_data_tools.assembler.pipeline.export_component import ShownRows
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup


def page_rows(table: pa.Table, enrichment: CsvEnrichment) -> list[dict[str, Any]]:
    """The JSON rows of `table`, rows of the canonical Parquet, with the CSV's columns and
    cells, as the CSV's writer enriches them (`files.enriched_chunks`): each id bare, a unit as
    its text, then `stat_var_label` and each role's label, code, code system and party columns.
    A cell the CSV leaves empty is null, such as the label of a variable the graph has no name
    for, and a text cell is the value before the CSV's spreadsheet escape
    (`sanitize_csv_cell`), so a label the CSV writes as `'-` is `-` here. The ids, values and
    units are the version's. The label, code and party columns come from `enrichment`, which
    is read from the graph when the rows are served (`read_enrichment`), so they can differ
    from the stored CSV's, read at the build. A version kept by `migrate-pins` has empty
    enrichment columns in its stored CSV and labels in its JSON rows."""
    frame = Frame(columns=tuple(table.column_names), table=table)
    return [
        {
            column: None if cell == "" else cell
            for column, cell in zip(chunk.columns, row, strict=True)
        }
        for chunk in enriched_chunks(iter([frame]), enrichment)
        for row in chunk.rows
    ]


def read_enrichment(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    table: pa.Table,
    *,
    deadline: float | None,
) -> CsvEnrichment:
    """The enrichment of the rows of `table`, read from the graph when they are served: the
    fields of the nodes the rows name (`facts.frame_refs`, `facts.read_entity_fields`), read
    through `lookup`, the process's cached `EnrichmentLookup`, so the read grows with the rows
    and a node read once is cached across reads; and `code_index`. The read stops at
    `deadline`, an absolute `time.monotonic()` value, or at the graph transport's timeout when
    it is `None`.

    Raises:
        GraphReadError: the graph read failed.
    """
    frame = Frame(columns=tuple(table.column_names), table=table)
    fields = read_entity_fields(lookup, frame_refs(lambda: iter([frame])), deadline=deadline)
    return CsvEnrichment(fields=fields, code_index=code_index)


def stored_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """`rows`, rows of a frame document (`formats.canonical_frame_document`), such as a chart's
    drawn rows, in the form the Parquet stores them (`selection.read_rows`): each `unit` its
    canonical struct (`unit_cell_array`) and not its JSON form."""
    structs: dict[bytes, object] = {}

    def struct(cell: object) -> object:
        key = encoded(cell)
        if key not in structs:
            structs[key] = unit_cell_array(unit_cell_from_json(cell), 1).to_pylist()[0]
        return structs[key]

    return [
        {**row, UNIT_COLUMN: struct(row[UNIT_COLUMN])} if UNIT_COLUMN in row else dict(row)
        for row in rows
    ]


def saved_card_rows(shown: ShownRows) -> list[dict[str, object]]:
    """The rows a saved v1 card shows (`component_shown_rows`) in the Parquet's row form
    (`stored_rows`), within the stored-row bound (`selection.bounded_rows`) that guards the
    label read. The `/v2` read of a mapped card and the component pass's check of it both
    read them, then project and bound them (`served_rows`)."""
    return stored_rows(
        bounded_rows(dict(zip(shown.columns, row, strict=True)) for row in shown.rows)
    )


def served_rows(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    rows: Sequence[Mapping[str, object]],
    *,
    deadline: float | None,
) -> list[dict[str, Any]]:
    """`rows`, rows of a version's canonical Parquet as read (`selection.read_rows`,
    `stored_rows`), as route 11's JSON pages state them (`page_rows`), within the component
    row bounds (`selection.bounded_rows`) measured on the projected rows, whose variable name
    the byte bound leaves out (`selection.UNCOUNTED_COLUMN`): what the component
    read sends.

    Raises:
        GraphReadError: the label read failed (`read_enrichment`).
        SelectionRejected: `limit_exceeded` for projected rows past the row or byte bound.
    """
    return bounded_rows(projected_rows(lookup, code_index, rows, deadline=deadline))


def projected_rows(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    rows: Sequence[Mapping[str, object]],
    *,
    deadline: float | None,
) -> list[dict[str, Any]]:
    """`rows` as route 11's JSON pages state them (`page_rows`), before the component bound
    `served_rows` applies.

    Raises:
        GraphReadError: the label read failed (`read_enrichment`).
    """
    if not rows:
        return []
    table = pa.Table.from_pylist([dict(row) for row in rows])
    return page_rows(table, read_enrichment(lookup, code_index, table, deadline=deadline))


__all__ = [
    "page_rows",
    "projected_rows",
    "read_enrichment",
    "saved_card_rows",
    "served_rows",
    "stored_rows",
]
