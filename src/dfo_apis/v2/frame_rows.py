"""The JSON rows of a version, the one row shape `/v2` serves.

Route 11's `format=json` pages and every component's `payload.rows` state the canonical
Parquet's rows as the CSV states them (`page_rows`): each id bare, a unit as its text, then each
role's label, code, code system and party columns, read from the graph when the rows are served
(`page_enrichment`). `served_rows` applies the same projection to rows a component selected
from the Parquet, so the two cannot differ in shape.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import UNIT_COLUMN, Frame, unit_cell_array, unit_cell_from_json

from dfo_apis.datasets.doors.minting.definition import sdmx_deadline
from dfo_apis.datasets.serving.builds.facts import frame_refs, read_entity_fields
from dfo_apis.datasets.serving.builds.files import CsvEnrichment, enriched_chunks
from dfo_apis.presentation.components.selection import encoded
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_data_tools.datacommons.graph.errors import GraphReadError


def page_rows(table: pa.Table, enrichment: CsvEnrichment) -> list[dict[str, Any]]:
    """The JSON rows of `table`, rows of the canonical Parquet, with the CSV's columns and
    cells, as the CSV's writer enriches them (`files.enriched_chunks`): each id bare, a unit as
    its text, then each role's label, code, code system and party columns. A cell the CSV leaves
    empty is null, and a text cell is the value before the CSV's spreadsheet escape
    (`sanitize_csv_cell`), so a label the CSV writes as `'-` is `-` here. The ids, values and
    units are the version's. The label, code and party columns come from `enrichment`, which
    is read from the graph when the rows are served (`page_enrichment`), so they can differ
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


def page_enrichment(runtime: DatasetsRuntime, table: pa.Table, *, deadline: float) -> CsvEnrichment:
    """The enrichment of the rows of `table`, read from the graph when they are served: the
    fields of the nodes the rows name (`facts.frame_refs`, `facts.read_entity_fields`), so the
    read grows with the rows and not the version, and the bound release's code index. The
    label, code and party columns come from it, and the ids, values and units are the
    version's. The read stops at `deadline`, an absolute `time.monotonic()` value.

    Raises:
        ProblemError: a retryable `503 service_unavailable` with `Retry-After` when the graph
            read fails.
    """
    deps = runtime.definition_deps()
    frame = Frame(columns=tuple(table.column_names), table=table)
    try:
        fields = read_entity_fields(
            deps.enrichment, frame_refs(lambda: iter([frame])), deadline=deadline
        )
    except GraphReadError:
        raise ProblemError(
            "service_unavailable",
            detail="The labels of these rows could not be read.",
            retry_after=CAPACITY_RETRY_AFTER_SECONDS,
        ) from None
    return CsvEnrichment(fields=fields, code_index=deps.code_index)


def stored_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """`rows`, rows of a frame document (`formats.canonical_frame_document`), such as a chart's
    drawn rows, in the form the Parquet stores them (`selection.read_rows`): each `unit` its
    canonical struct (`unit_cell_array`) and not its JSON form."""
    structs: dict[str, object] = {}

    def struct(cell: object) -> object:
        key = encoded(cell)
        if key not in structs:
            structs[key] = unit_cell_array(unit_cell_from_json(cell), 1).to_pylist()[0]
        return structs[key]

    return [
        {**row, UNIT_COLUMN: struct(row[UNIT_COLUMN])} if UNIT_COLUMN in row else dict(row)
        for row in rows
    ]


def served_rows(
    runtime: DatasetsRuntime, rows: Sequence[Mapping[str, object]]
) -> list[dict[str, Any]]:
    """`rows`, rows of a version's canonical Parquet as read (`selection.read_rows`,
    `stored_rows`), as route 11's JSON pages state them (`page_rows`). The label read stops at the
    deadline route 11's page read takes (`definition.sdmx_deadline`).

    Raises:
        ProblemError: as `page_enrichment`.
    """
    if not rows:
        return []
    table = pa.Table.from_pylist([dict(row) for row in rows])
    deadline = sdmx_deadline(runtime.settings.definition_timeout_seconds)
    return page_rows(table, page_enrichment(runtime, table, deadline=deadline))


__all__ = ["page_enrichment", "page_rows", "served_rows", "stored_rows"]
