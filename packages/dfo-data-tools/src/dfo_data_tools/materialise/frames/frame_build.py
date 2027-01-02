"""Build grammar `Frame`s from SDMX rows or Arrow tables."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    REPORTING_ORGANISATION_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    Frame,
    canonical_frame_schema,
    derive_columns,
    parse_time_period,
    widen_frame_table,
)
from dfo_frame_grammar.arrow import build_frame_from_arrow
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest, unit_cell_to_json

from dfo_data_tools.datacommons.sdmx.results import VALUE_COLUMN, VARIABLE_COLUMN, SdmxDataResult
from dfo_data_tools.materialise.frames.columnar import (
    as_boolean_array,
    as_dictionary_array,
    observed_values,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationUsageError,
    UpstreamResponseError,
)

RECIPE_UNIT_TYPE = canonical_frame_schema(derive_columns(()), recipe=True).field(UNIT_COLUMN).type
# Mirrors the grammar's internal prefix. A test checks it.
_STAT_VAR_REF_PREFIX = "dcid:"
_MEASUREMENT_METHOD_COLUMN = "measurementMethod"


def canonicalize_stat_var_ref(value: str) -> str:
    if value.startswith(_STAT_VAR_REF_PREFIX):
        return value
    return f"{_STAT_VAR_REF_PREFIX}{value}"


def build_frame(*, role_keys: Iterable[str], rows: Iterable[Mapping[str, object]]) -> Frame:
    return Frame.build(role_keys=role_keys, rows=rows)


@dataclass(frozen=True)
class ParquetFrameChunks:
    """A canonical frame as Parquet bytes, read back one row group at a time on each pass.

    Every `Frame` takes the recipe `unit` layout when `recipe`, whatever the bytes encode.
    """

    parquet_bytes: bytes | memoryview
    columns: tuple[str, ...]
    recipe: bool

    def __call__(self) -> Iterator[Frame]:
        reader = pq.ParquetFile(pa.BufferReader(self.parquet_bytes))
        for row_group_index in range(reader.num_row_groups):
            table = widen_frame_table(reader.read_row_group(row_group_index), recipe=self.recipe)
            yield Frame(columns=self.columns, table=table)

    def column_chunks(self, column: str) -> Iterator[pa.ChunkedArray]:
        reader = pq.ParquetFile(pa.BufferReader(self.parquet_bytes))
        for row_group_index in range(reader.num_row_groups):
            yield reader.read_row_group(row_group_index, columns=[column])[column]

    @property
    def num_rows(self) -> int:
        return pq.ParquetFile(pa.BufferReader(self.parquet_bytes)).metadata.num_rows


class ParquetFrameSink:
    """Writes frame chunks as row groups of an in-memory Parquet file.

    A later chunk can need the recipe `unit` layout, so every row group is written in it and the
    frame's layout is applied on read.
    """

    def __init__(self) -> None:
        self._sink = io.BytesIO()
        self._writer: pq.ParquetWriter | None = None
        self._recipe = False

    def write(self, table: pa.Table) -> None:
        own = widen_frame_table(table)
        self._recipe = self._recipe or own.schema.field(UNIT_COLUMN).type == RECIPE_UNIT_TYPE
        widened = widen_frame_table(own, recipe=True)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._sink, widened.schema)
        self._writer.write_table(widened)

    def finish(self, *, columns: tuple[str, ...]) -> ParquetFrameChunks:
        """Must be the last call, as the zero-copy view blocks later writes."""
        assert self._writer is not None, "ParquetFrameSink.finish() called before any chunk"
        self._writer.close()
        return ParquetFrameChunks(self._sink.getbuffer(), columns=columns, recipe=self._recipe)


def unit_cell_for_rebuild(value: object) -> object:
    """`Frame.build` rejects `UnitRequest` and `ComposedUnit`, so convert them to JSON."""
    if isinstance(value, (UnitRequest, ComposedUnit)):
        return unit_cell_to_json(value)
    return value


def _canonical_variable_column(table: pa.Table) -> pa.Array:
    dict_array = as_dictionary_array(pc.dictionary_encode(table[VARIABLE_COLUMN]).combine_chunks())
    canonical_dictionary = pa.array(
        [
            canonicalize_stat_var_ref(value) if value is not None else None
            for value in dict_array.dictionary.to_pylist()
        ],
        type=pa.string(),
    )
    return canonical_dictionary.take(dict_array.indices)


def names_reporters(table: pa.Table) -> bool:
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return False
    return table[REPORTING_ORGANISATION_COLUMN].null_count < table.num_rows


def _grammar_table(
    table: pa.Table, *, role_keys: Sequence[str], stat_var: str, reporting_organisation: bool
) -> pa.Table:
    """Validate `table` and derive the grammar table.

    Raises `MaterialisationUsageError` for an unprefixed `stat_var` or null parsed values, which
    callers must filter, and `UpstreamResponseError` for another variable's rows.
    """
    if not stat_var.startswith(_STAT_VAR_REF_PREFIX):
        raise MaterialisationUsageError(
            f"build_frame_from_table() requires a dcid:-prefixed stat_var, got {stat_var!r}"
        )
    canonical_stat_var = canonicalize_stat_var_ref(stat_var)
    role_keys = tuple(role_keys)

    canonical_variables = _canonical_variable_column(table)
    mismatches = as_boolean_array(
        pc.not_equal(canonical_variables, pa.scalar(canonical_stat_var, type=pa.string()))
    )
    if pc.any(mismatches).as_py():
        offending_index = pc.index(mismatches, True).as_py()
        assert offending_index is not None
        offending_wire_value = table[VARIABLE_COLUMN].combine_chunks()[offending_index].as_py()
        offending_canonical = canonical_variables[offending_index].as_py()
        raise UpstreamResponseError(
            f"SDMX response row's variableMeasured {offending_wire_value!r} "
            f"(normalized {offending_canonical!r}) does not match the requested "
            f"stat_var {stat_var!r}"
        )

    values = observed_values(table[VALUE_COLUMN])
    if pc.any(pc.is_null(values)).as_py():
        raise MaterialisationUsageError(
            "build_frame_from_table() requires table to already be filtered to "
            "observed rows; a null OBS_VALUE reached the grammar table"
        )

    grammar_columns: dict[str, object] = {"stat_var": canonical_variables}
    for role in role_keys:
        grammar_columns[role] = table[role]
    grammar_columns["time_period"] = table["TIME_PERIOD"]
    grammar_columns["value"] = values
    grammar_columns["unit"] = table["unit"]
    grammar_columns["measurementMethod"] = table["measurementMethod"]
    grammar_columns["provenance"] = table["provenance"]
    if reporting_organisation:
        grammar_columns[REPORTING_ORGANISATION_COLUMN] = (
            table[REPORTING_ORGANISATION_COLUMN]
            if REPORTING_ORGANISATION_COLUMN in table.column_names
            else pa.nulls(table.num_rows, type=pa.string())
        )

    return pa.table(grammar_columns)


def build_frame_from_table(
    table: pa.Table,
    *,
    role_keys: Sequence[str],
    stat_var: str,
    reporting_organisation: bool | None = None,
) -> Frame:
    """With `reporting_organisation=None` the column appears only when a row names its reporter."""
    role_keys = tuple(role_keys)
    if reporting_organisation is None:
        reporting_organisation = names_reporters(table)
    grammar_table = _grammar_table(
        table,
        role_keys=role_keys,
        stat_var=stat_var,
        reporting_organisation=reporting_organisation,
    )
    return build_frame_from_arrow(grammar_table, role_keys=role_keys)


def build_frame_from_member_tables(
    tables_by_stat_var: Sequence[tuple[str, pa.Table]],
    *,
    role_keys: Sequence[str],
    reporting_organisation: bool | None = None,
) -> Frame:
    """A caller building one frame in chunks passes `reporting_organisation`, so columns match."""
    role_keys = tuple(role_keys)
    if reporting_organisation is None:
        reporting_organisation = any(names_reporters(table) for _, table in tables_by_stat_var)
    if not tables_by_stat_var:
        empty_columns: dict[str, object] = {"stat_var": pa.array([], type=pa.string())}
        for role in role_keys:
            empty_columns[role] = pa.array([], type=pa.string())
        empty_columns["time_period"] = pa.array([], type=pa.string())
        empty_columns["value"] = pa.array([], type=pa.float64())
        empty_columns["unit"] = pa.array([], type=pa.string())
        empty_columns["measurementMethod"] = pa.array([], type=pa.string())
        empty_columns["provenance"] = pa.array([], type=pa.string())
        if reporting_organisation:
            empty_columns[REPORTING_ORGANISATION_COLUMN] = pa.array([], type=pa.string())
        return build_frame_from_arrow(pa.table(empty_columns), role_keys=role_keys)

    grammar_tables = [
        _grammar_table(
            table,
            role_keys=role_keys,
            stat_var=stat_var,
            reporting_organisation=reporting_organisation,
        )
        for stat_var, table in tables_by_stat_var
    ]
    combined = pa.concat_tables(grammar_tables)
    return build_frame_from_arrow(combined, role_keys=role_keys)


def period_grains(frame: Frame) -> dict[str, str]:
    grains: dict[str, str] = {}
    periods = pc.unique(frame.table[TIME_PERIOD_COLUMN]).to_pylist()
    for period in sorted(str(period) for period in periods if period is not None):
        grains.setdefault(parse_time_period(period).grain, period)
    return grains


def fold_method_periods(held: dict[str, tuple[str, str]], frame: Frame) -> None:
    """Rows with no method are left out. Periods compare as strings, which orders one grain."""
    table = frame.table
    if table.num_rows == 0:
        return
    bounds = table.group_by(_MEASUREMENT_METHOD_COLUMN).aggregate(
        ((TIME_PERIOD_COLUMN, "min"), (TIME_PERIOD_COLUMN, "max"))
    )
    for method, first, last in zip(
        bounds[_MEASUREMENT_METHOD_COLUMN].to_pylist(),
        bounds[f"{TIME_PERIOD_COLUMN}_min"].to_pylist(),
        bounds[f"{TIME_PERIOD_COLUMN}_max"].to_pylist(),
        strict=True,
    ):
        if method is None or first is None or last is None:
            continue
        if (earlier := held.get(method)) is not None:
            first, last = min(earlier[0], first), max(earlier[1], last)
        held[method] = (first, last)


def declared_roles(result: SdmxDataResult) -> tuple[str, ...]:
    """The response header supplies roles even when every entity is unbound."""
    return result.roles
