"""Reads a frame-layout Parquet file as data-mcp's `get_data` does.

The grammar refuses an empty role cell, so empty enrichment cells are filled, by the rule of the
frame grammar's `fill_empty_enrichment`. A `<role>_label` cell takes the place's ref, so a step over
it keeps two places apart. Other empty cells read `untyped`, and a step keyed on one that would
merge places refuses `role_ambiguous`.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    Frame,
    build_frame_from_arrow,
    canonical_frame_schema,
    map_units,
    unit_cell_array,
)
from dfo_frame_grammar.grammar import (
    STATUS_COLUMN,
    UNIT_COLUMN,
    UnitRequest,
    unit_cell_from_json,
)

from dfo_analysis_engine.vocabulary.place_type import UNTYPED, enrichment_role
from dfo_data_tools.materialise.output.formats import RESERVED_FRAME_COLUMNS

__all__ = ["frame_from_frame_layout", "frame_from_frame_layout_table", "frame_layout_units"]

_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, "measurementMethod", "provenance"})
_LABEL_FIELD = "label"
_CODE_FIELDS = ("iso2", "iso3")
# The recipe layout has every member a converted cell can include.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def _field_role(column: str, *, roles: Collection[str], fields: Collection[str]) -> str | None:
    for field in fields:
        role = column.removesuffix(f"_{field}")
        if role != column and role in roles:
            return role
    return None


def _with_untyped_enrichment(table: pa.Table) -> pa.Table:
    roles = [name for name in table.schema.names if name not in RESERVED_FRAME_COLUMNS]
    for name in roles:
        labelled = _field_role(name, roles=roles, fields=(_LABEL_FIELD,))
        if (
            labelled is None
            and enrichment_role(name, roles=roles) is None
            and _field_role(name, roles=roles, fields=_CODE_FIELDS) is None
        ):
            continue
        index = table.schema.get_field_index(name)
        column = table.column(index).combine_chunks()
        fill: pa.Array | pa.Scalar = (
            table.column(labelled).combine_chunks().cast(pa.string())
            if labelled is not None
            else pa.scalar(UNTYPED, pa.string())
        )
        if pa.types.is_null(column.type):
            column = pa.nulls(len(column), pa.string())
        else:
            column = column.cast(pa.string())
        empty = pc.or_kleene(pc.is_null(column), pc.equal(column, pa.scalar("", pa.string())))
        table = table.set_column(index, name, pc.if_else(empty, fill, column))
    return table


def frame_layout_units(column: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    if not pa.types.is_string(column.type):
        return column
    return map_units(column, _unit_struct, result_type=_UNIT_TYPE)


def _unit_struct(text: object) -> object:
    if text is None:
        return None
    cell = cast(str, text)
    unit = (
        unit_cell_from_json(json.loads(cell)) if cell.startswith("{") else unit_cell_from_json(cell)
    )
    if cell.startswith("{") and not isinstance(unit, UnitRequest):
        raise ValueError(f"unit text {cell[:80]!r} is not a converted-unit object")
    return unit_cell_array(unit, 1)[0].as_py()


def frame_from_frame_layout_table(table: pa.Table) -> Frame:
    table = _with_untyped_enrichment(table)
    for index, schema_field in enumerate(table.schema):
        column = table.column(index)
        if (
            schema_field.name in _OPTIONAL_COLUMNS
            and len(column) > 0
            and column.null_count == len(column)
            and not (schema_field.name == UNIT_COLUMN and pa.types.is_struct(schema_field.type))
        ):
            table = table.set_column(index, schema_field.name, pa.nulls(len(column), pa.string()))
    if UNIT_COLUMN in table.schema.names:
        index = table.schema.get_field_index(UNIT_COLUMN)
        table = table.set_column(index, UNIT_COLUMN, frame_layout_units(table.column(index)))
    if STATUS_COLUMN in table.schema.names:
        table = table.drop_columns(STATUS_COLUMN)
    role_keys = [name for name in table.schema.names if name not in RESERVED_FRAME_COLUMNS]
    return build_frame_from_arrow(table, role_keys=role_keys)


def frame_from_frame_layout(data: bytes) -> Frame:
    return frame_from_frame_layout_table(pq.read_table(pa.BufferReader(data)))
