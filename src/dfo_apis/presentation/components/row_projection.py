"""The rows a component serves, and the bound on them.

Names are read from the graph when rows are served, so they can differ from those in the version's
files. The `/v2` read and the component pass's check both use `served_rows`, so they measure the
same rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import (
    UNIT_COLUMN,
    VALUE_COLUMN,
    Frame,
    unit_cell_array,
    unit_cell_from_json,
)

from dfo_apis.datasets.analysis.builds.variable_names import (
    frame_codes,
    frame_variables,
    variable_labels,
)
from dfo_apis.datasets.serving.builds.facts import frame_refs, read_entity_fields
from dfo_apis.datasets.serving.builds.files import LABEL_FIELD, CsvEnrichment, enriched_chunks
from dfo_apis.datasets.serving.builds.version_units import version_units
from dfo_apis.presentation.components.selection import bounded_rows, encoded
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.assembler.pipeline.export_component import ShownRows
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup


def page_rows(table: pa.Table, enrichment: CsvEnrichment) -> list[dict[str, Any]]:
    """A cell the CSV leaves empty is null, and text is the value before the CSV's spreadsheet
    escape. Labels, codes and party columns come from `enrichment`, read when served.
    """
    frame = Frame(columns=tuple(table.column_names), table=table)
    return [
        dict(zip(chunk.columns, row, strict=True))
        for chunk in enriched_chunks(iter([frame]), enrichment)
        for row in chunk.rows
    ]


def read_enrichment(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    table: pa.Table,
    *,
    version: Version | None,
    deadline: float | None,
    names: Mapping[str, str] | None = None,
) -> CsvEnrichment:
    """The enrichment of the rows of `table`, read from the graph when they are served.

    `deadline` is an absolute `time.monotonic()` value; `None` leaves the graph transport's timeout.

    Raises:
        GraphReadError: The graph read failed.
    """
    frame = Frame(columns=tuple(table.column_names), table=table)
    refs = frame_refs(lambda: iter([frame]))
    fields = read_entity_fields(lookup, refs, deadline=deadline)
    if names is None:
        names = variable_labels(frame_variables(table), codes=frame_codes(table), version=version)
    fields = {
        **fields,
        **{ref: {**fields.get(ref, {}), LABEL_FIELD: label} for ref, label in names.items()},
    }
    return CsvEnrichment(
        fields=fields,
        code_index=code_index,
        units=version_units(version),
    )


def stored_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Each `unit` as its canonical struct and each `value` a float, since Arrow may refuse a whole
    number written as an integer beside a fraction.
    """
    structs: dict[bytes, object] = {}

    def struct(cell: object) -> object:
        key = encoded(cell)
        if key not in structs:
            structs[key] = unit_cell_array(unit_cell_from_json(cell), 1).to_pylist()[0]
        return structs[key]

    def stored(row: Mapping[str, object]) -> dict[str, object]:
        cells = dict(row)
        if UNIT_COLUMN in cells:
            cells[UNIT_COLUMN] = struct(cells[UNIT_COLUMN])
        if isinstance(value := cells.get(VALUE_COLUMN), int):
            cells[VALUE_COLUMN] = float(value)
        return cells

    return [stored(row) for row in rows]


def saved_card_rows(shown: ShownRows) -> list[dict[str, object]]:
    """Within the stored-row bound, which guards the label read."""
    return stored_rows(
        bounded_rows(dict(zip(shown.columns, row, strict=True)) for row in shown.rows)
    )


def served_rows(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    rows: Sequence[Mapping[str, object]],
    *,
    version: Version | None,
    deadline: float | None,
    names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Rows as route 11's JSON states them, within the component bounds measured after projection.

    Raises:
        GraphReadError: The label read failed.
        SelectionRejected: `limit_exceeded` for projected rows past the row or byte bound.
    """
    return bounded_rows(
        projected_rows(
            lookup,
            code_index,
            rows,
            version=version,
            deadline=deadline,
            names=names,
        )
    )


def projected_rows(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    rows: Sequence[Mapping[str, object]],
    *,
    version: Version | None,
    deadline: float | None,
    names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Without the component bound `served_rows` applies.

    Raises:
        GraphReadError: The label read failed.
    """
    if not rows:
        return []
    table = pa.Table.from_pylist([dict(row) for row in rows])
    return page_rows(
        table,
        read_enrichment(
            lookup,
            code_index,
            table,
            version=version,
            deadline=deadline,
            names=names,
        ),
    )


__all__ = [
    "page_rows",
    "projected_rows",
    "read_enrichment",
    "saved_card_rows",
    "served_rows",
    "stored_rows",
]
