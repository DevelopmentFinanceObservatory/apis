"""The frame a frame-layout Parquet file of this service's holds (`render.FRAME_LAYOUT`), read
as data-mcp's `get_data` and the analysis runner's roots read it: every column outside the
grammar's reserved set is a role key, and a text `unit` cell holds a unit ref or the JCS text
of a converted unit.

The render leaves an enrichment cell empty where the graph or the code index holds no value
for the place, and the grammar refuses an empty or null role cell, so the reader fills it, by
the rule of the frame grammar's `fill_empty_enrichment`. An empty `<role>_label` cell reads
the place's own ref, as the graph names a node with no display name by its dcid
(`dc_graph.label_or_self_name`), so a step over the column keeps two places apart. An empty
`<role>_iso2` or `<role>_iso3` cell reads `untyped`, since a place with no code has none to
give it. A step keyed on the column whose `untyped` key holds more than one place among the
rows the step keeps refuses `role_ambiguous`, in every keyed verb
(`dfo_analysis_engine.engine.aggregate.refuse_untyped_code_groups`), and
so does a two-input step whose key matches `untyped` across its inputs in one period without
the place column beside it, even for one place on both inputs
(`dfo_analysis_engine.engine.aggregate.refuse_untyped_code_matches`). An empty type or party cell, a category,
reads `untyped` too."""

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

from dfo_analysis_engine.place_type import UNTYPED, enrichment_role

__all__ = ["frame_from_frame_layout", "frame_from_frame_layout_table", "frame_layout_units"]

_RESERVED_COLUMNS = frozenset(
    {"stat_var", "time_period", "value", "unit", "measurementMethod", "provenance", "status"}
)
_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, "measurementMethod", "provenance"})
_LABEL_FIELD = "label"
_CODE_FIELDS = ("iso2", "iso3")
"""The ISO code fields read from the graph (`materialise.enrichment`)."""
# The recipe layout holds every member a converted cell can carry. The frame build narrows
# a column whose cells carry no conversion member to the layout without them.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def _field_role(column: str, *, roles: Collection[str], fields: Collection[str]) -> str | None:
    """The role among `roles` whose column of one of `fields` `column` is, else `None`."""
    for field in fields:
        role = column.removesuffix(f"_{field}")
        if role != column and role in roles:
            return role
    return None


def _with_untyped_enrichment(table: pa.Table) -> pa.Table:
    """`table` with each empty or null enrichment cell filled as the module docstring says."""
    roles = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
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
    """A frame-layout file's `unit` column as the frame holds it: a text column decoded to the
    tagged unit struct, any other as it is."""
    if not pa.types.is_string(column.type):
        return column
    return map_units(column, _unit_struct, result_type=_UNIT_TYPE)


def _unit_struct(text: object) -> object:
    """A text `unit` cell as the frame's tagged unit struct value."""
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
    """The frame `table`, the Arrow table of a frame-layout Parquet file or of a run of its
    rows, holds. See the module docstring."""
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
    role_keys = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    return build_frame_from_arrow(table, role_keys=role_keys)


def frame_from_frame_layout(data: bytes) -> Frame:
    """The frame a frame-layout Parquet file of this service's holds. See the module docstring."""
    return frame_from_frame_layout_table(pq.read_table(pa.BufferReader(data)))
