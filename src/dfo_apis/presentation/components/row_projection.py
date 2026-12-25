"""The rows a component serves, and the bound on them.

Every component's `payload.rows` states the canonical Parquet's rows in the row shape of route 11's
`format=json` pages (`page_rows`): each id bare, a unit as its text, then the variable's label,
each role's label, code, code system and party columns, and the label of the unit, the measurement
method and the provenance. A component's names are read from the graph when the rows are served
(`read_enrichment`), while route 11 serves the names the version's files have, so the two can
differ. `served_rows` projects the rows a component
selected from the Parquet and bounds the projection (`selection.bounded_rows`), so the `/v2`
component read and the component pass's check of a drawing measure the same rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
from dfo_frame_grammar import UNIT_COLUMN, Frame, unit_cell_array, unit_cell_from_json

from dfo_apis.datasets.analysis.builds.variable_names import (
    frame_codes,
    frame_variables,
    variable_labels,
)
from dfo_apis.datasets.serving.builds.facts import frame_refs, read_entity_fields
from dfo_apis.datasets.serving.builds.files import LABEL_FIELD, CsvEnrichment, enriched_chunks
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    quotient_prices,
    version_price_basis,
)
from dfo_apis.presentation.components.selection import bounded_rows, encoded
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.assembler.pipeline.export_component import ShownRows
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup


def page_rows(table: pa.Table, enrichment: CsvEnrichment) -> list[dict[str, Any]]:
    """The JSON rows of `table`, rows of the canonical Parquet, with the CSV's columns and
    cells, as the CSV's writer enriches them (`files.enriched_chunks`). A cell the CSV leaves
    empty is null, such as the label of a variable the graph has no name for, and a text cell is
    the value before the CSV's spreadsheet escape (`sanitize_csv_cell`), so a label the CSV
    writes as `'-` is `-` here. The ids, values and units are the version's. The label, code and
    party columns come from `enrichment`, which is read from the graph when the rows are served
    (`read_enrichment`), so they can differ from those of the version's files."""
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
    datasets: DatasetStore | None = None,
    names: Mapping[str, str] | None = None,
    prices: NativePrices | None = None,
) -> CsvEnrichment:
    """The enrichment of the rows of `table`, read from the graph when they are served: the
    fields of the nodes the rows name (`facts.frame_refs`, `facts.read_entity_fields`), read
    through `lookup`, the process's cached `EnrichmentLookup`, so the read grows with the rows
    and a node read once is cached across reads; `code_index`; and the price basis the build of
    `version`, the version the rows are of, gave its native units (`version_price_basis`), none
    for a saved v1 card's rows of no v2 version. `datasets` holds the definitions that name the
    variables a calculation wrote (`variable_names.variable_labels`) and the versions that state
    its prices, so without it those variables have no name and those units no prices. `names` are
    the labels of the variables, and `prices` those of the native units, where the caller has read
    them. The read stops at `deadline`, an absolute `time.monotonic()` value, or at the graph
    transport's timeout when it is `None`.

    Raises:
        GraphReadError: the graph read failed.
    """
    frame = Frame(columns=tuple(table.column_names), table=table)
    refs = frame_refs(lambda: iter([frame]))
    fields = read_entity_fields(lookup, refs, deadline=deadline)
    if names is None:
        names = variable_labels(
            {ref: fields.get(ref, {}).get(LABEL_FIELD) for ref in frame_variables(table)},
            codes={ref: fields.get(ref, {}).get(LABEL_FIELD) for ref in frame_codes(table)},
            version=version,
            datasets=datasets,
            enrichment=lookup,
            deadline=deadline,
        )
    fields = {
        **fields,
        **{ref: {**fields.get(ref, {}), LABEL_FIELD: label} for ref, label in names.items()},
    }
    return CsvEnrichment(
        fields=fields,
        code_index=code_index,
        price_basis=version_price_basis(
            version, code_index, datasets=datasets, deadline=deadline, prices=prices
        ),
        quotient_prices=quotient_prices(version),
    )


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
    version: Version | None,
    deadline: float | None,
    datasets: DatasetStore | None = None,
    names: Mapping[str, str] | None = None,
    prices: NativePrices | None = None,
) -> list[dict[str, Any]]:
    """`rows`, rows of a version's canonical Parquet as read (`selection.read_rows`,
    `stored_rows`), as route 11's JSON pages state them (`page_rows`), within the component
    row bounds (`selection.bounded_rows`) measured on the projected rows, whose variable, unit,
    method and provenance names the byte bound leaves out (`selection.UNCOUNTED_COLUMNS`): what
    the component read sends.

    Raises:
        GraphReadError: the label read failed (`read_enrichment`).
        SelectionRejected: `limit_exceeded` for projected rows past the row or byte bound.
    """
    return bounded_rows(
        projected_rows(
            lookup,
            code_index,
            rows,
            version=version,
            deadline=deadline,
            datasets=datasets,
            names=names,
            prices=prices,
        )
    )


def projected_rows(
    lookup: EnrichmentLookup,
    code_index: CodeIndex | None,
    rows: Sequence[Mapping[str, object]],
    *,
    version: Version | None,
    deadline: float | None,
    datasets: DatasetStore | None = None,
    names: Mapping[str, str] | None = None,
    prices: NativePrices | None = None,
) -> list[dict[str, Any]]:
    """`rows`, rows of `version`, as route 11's JSON pages state them (`page_rows`), before the
    component bound `served_rows` applies.

    Raises:
        GraphReadError: the label read failed (`read_enrichment`).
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
            datasets=datasets,
            names=names,
            prices=prices,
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
