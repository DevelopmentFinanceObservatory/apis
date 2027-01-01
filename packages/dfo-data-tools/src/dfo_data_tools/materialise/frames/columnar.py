"""Vectorised filtering, matching and aggregation over `observation_schema` tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import FrameError, array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import parse_time_period

from dfo_data_tools.datacommons.sdmx.errors import SdmxResponseError
from dfo_data_tools.datacommons.sdmx.results import (
    ATTRIBUTE_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    VALUE_COLUMN,
    VARIABLE_COLUMN,
    observed_value,
)
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, Undocumented
from dfo_data_tools.indexes.source_facts.held_back import (
    Judgement,
    cut_catalogue,
    held_back,
    judge,
    last_year_before,
)
from dfo_data_tools.indexes.source_facts.member_folds import is_projection, partial_mark
from dfo_data_tools.materialise.facets.candidates import (
    CoverageAdmission,
    PlaceAdmission,
    RowAdmission,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    RequestedWindow,
    latest_period,
    leading_year,
)

# The wire's SDMX component name, for which there is no exported constant.
_TIME_PERIOD_COLUMN = "TIME_PERIOD"

_STAT_VAR_REF_PREFIX = "dcid:"

_PLACE_COLUMN = "observationAbout"
_FACET_ID_COLUMN = "facetId"

_PROVENANCE_COLUMN = "provenance"
_METHOD_COLUMN = "measurementMethod"

# `pc.cast`'s forms. `observed_values` handles what Python `float()` also accepts.
_NUMERIC_RE = r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(nan|inf|infinity)$"

_EMPTY_STRING_SCALAR = pa.scalar("", type=pa.string())

# The columns that vary within one observation group. The member provenance that reported a row is
# an attribute of the observation, not part of the group.
_NOT_SERIES_KEYS = frozenset(
    {
        _TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        "measurementMethod",
        *ATTRIBUTE_COLUMNS,
        REPORTING_ORGANISATION_COLUMN,
    }
)
_FALSE_SCALAR = pa.scalar(False, type=pa.bool_())
_TRUE_SCALAR = pa.scalar(True, type=pa.bool_())


def as_dictionary_array(array: pa.Array) -> pa.DictionaryArray:
    """Narrows a type the stubs leave generic."""
    if not isinstance(array, pa.DictionaryArray):
        raise TypeError(
            f"pc.dictionary_encode() returned {type(array).__name__}, expected DictionaryArray"
        )
    return array


def as_boolean_array(
    value: pa.Array | pa.ChunkedArray | pa.Scalar | pc.Expression,
) -> pa.BooleanArray:
    """Combines chunked results first, as the stubs include scalar and expression results."""
    if not isinstance(value, pa.Array | pa.Scalar | pc.Expression):
        value = value.combine_chunks()
    if not isinstance(value, pa.BooleanArray):
        raise TypeError(f"expected a pa.BooleanArray, got {type(value).__name__}")
    return value


def _map_dictionary_values(
    array: pa.Array | pa.ChunkedArray,
    *,
    map_value: Callable[[str | None], object],
    result_type: pa.DataType,
) -> pa.Array:
    if not isinstance(array, pa.Array):
        array = array.combine_chunks()
    dict_array = as_dictionary_array(pc.dictionary_encode(array))
    mapped_dictionary = pa.array(
        [map_value(value) for value in dict_array.dictionary.to_pylist()], type=result_type
    )
    return mapped_dictionary.take(dict_array.indices)


def dataset_cells(batch: pa.RecordBatch) -> pa.RecordBatch:
    """Replace each member `provenance` cell with its dataset's id, naming the member.

    The member goes in `reporting_organisation`, added last if absent. A batch with no member
    provenance is returned as it is, so a plain table's rows keep their bytes.

    Raises:
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: no graph release is bound.
    """
    index = batch.schema.get_field_index(_PROVENANCE_COLUMN)
    if index < 0 or batch.num_rows == 0:
        return batch
    column = batch.column(index)
    distinct = cast("list[str | None]", pc.unique(column).to_pylist())
    mapped = {value: dataset_of(value) for value in distinct if value is not None}
    members = {value for value, dataset in mapped.items() if dataset != value}
    if not members:
        return batch
    cells = _map_dictionary_values(
        column,
        map_value=lambda value: value if value is None else mapped[value],
        result_type=column.type,
    )
    reporters = _map_dictionary_values(
        column,
        map_value=lambda value: value if value in members else None,
        result_type=pa.string(),
    )
    batch = batch.set_column(index, batch.schema.field(index), cells)
    reporter_index = batch.schema.get_field_index(REPORTING_ORGANISATION_COLUMN)
    if reporter_index < 0:
        return batch.append_column(REPORTING_ORGANISATION_COLUMN, reporters)
    return batch.set_column(reporter_index, batch.schema.field(reporter_index), reporters)


def distinct_combinations(
    columns: Sequence[pa.Array | pa.ChunkedArray],
) -> tuple[pa.Array, list[tuple[object, ...]]]:
    """Encodes column by column, so a code stays below rows times distinct values."""
    positions: pa.Array | None = None
    combinations: list[tuple[object, ...]] = [()]
    for column in columns:
        if not isinstance(column, pa.Array):
            column = column.combine_chunks()
        encoded = as_dictionary_array(pc.dictionary_encode(column, null_encoding="encode"))
        values = encoded.dictionary.to_pylist()
        codes = encoded.indices.cast(pa.int64())
        if positions is not None:
            codes = array_kernel(
                "add",
                array_kernel("multiply", positions, pa.scalar(len(values), pa.int64())),
                codes,
            )
        joined = as_dictionary_array(pc.dictionary_encode(codes))
        combinations = [
            (*combinations[code // len(values)], values[code % len(values)])
            for code in cast(list[int], joined.dictionary.to_pylist())
        ]
        positions = joined.indices.cast(pa.int64())
    assert positions is not None
    return positions, combinations


def row_positions(count: int) -> pa.Array:
    """Built in Arrow, which is several times faster than converting a `range`."""
    every = pa.repeat(pa.scalar(True), count)
    return array_kernel("cast", array_kernel("indices_nonzero", every), pa.int64())


_FIRST_ROW_COLUMN = "__first_row"


def _unused_first_row_column(taken: Sequence[str]) -> str:
    name = _FIRST_ROW_COLUMN
    while name in taken or f"{name}_min" in taken:
        name = f"_{name}"
    return name


def grouped_in_row_order(
    table: pa.Table, *, keys: Sequence[str], aggregations: Sequence[tuple[str, str]] = ()
) -> pa.Table:
    """Group in order of each group's first row.

    Arrow's `group_by` states no output order and reorders large results even with
    `use_threads=False`.
    """
    first_row_column = _unused_first_row_column(table.column_names)
    positions = row_positions(table.num_rows)
    grouped = (
        table.append_column(first_row_column, positions)
        .group_by(list(keys), use_threads=False)
        .aggregate([*aggregations, (first_row_column, "min")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs narrow the aggregation name to literals
    )
    first_row = f"{first_row_column}_min"
    return grouped.sort_by(first_row).drop_columns([first_row])


def observed_values(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`OBS_VALUE` as `float64`, by `observed_value`'s rule: invalid is null, NaN and infinities
    count.
    """
    if not isinstance(values, pa.Array):
        values = values.combine_chunks()
    is_valid = pc.is_valid(values)
    is_blank = pc.equal(values, _EMPTY_STRING_SCALAR)
    non_empty = pc.and_(is_valid, pc.invert(is_blank))
    is_numeric_literal = as_boolean_array(
        pc.match_substring_regex(values, _NUMERIC_RE, ignore_case=True)
    )
    is_numeric = pc.and_(
        non_empty, as_boolean_array(pc.fill_null(is_numeric_literal, _FALSE_SCALAR))
    )
    null_string = pa.scalar(None, type=pa.string())
    castable = pc.if_else(is_numeric, values, null_string)
    cast_part = pc.cast(castable, pa.float64())

    residual = pc.and_(non_empty, pc.invert(is_numeric))
    residual_as_int = pc.cast(residual, pa.int64())
    residual_count = pc.sum(residual_as_int).as_py()
    if residual_count in (None, 0):
        return cast_part

    raw = values.to_pylist()
    cast_values = cast_part.to_pylist()
    is_residual = residual.to_pylist()
    merged: list[float | None] = []
    for raw_value, cast_value, residual_flag in zip(raw, cast_values, is_residual, strict=True):
        merged.append(observed_value(raw_value) if residual_flag else cast_value)
    return pa.array(merged, type=pa.float64())


def observed_mask(table: pa.Table) -> pa.BooleanArray:
    return pc.is_valid(observed_values(table[VALUE_COLUMN]))


def leading_years(table: pa.Table) -> pa.Array:
    return _map_dictionary_values(
        table[_TIME_PERIOD_COLUMN], map_value=leading_year, result_type=pa.int64()
    )


def range_window_mask(table: pa.Table, *, window: RequestedWindow) -> pa.BooleanArray:
    """Null or unparseable years and unstated bounds pass."""
    years = leading_years(table)
    start_year = pa.scalar(window.start_year, type=pa.int64())
    end_year = pa.scalar(window.end_year, type=pa.int64())
    above_start = as_boolean_array(pc.greater_equal(years, start_year))
    below_end = as_boolean_array(pc.less_equal(years, end_year))
    lower_ok = as_boolean_array(pc.fill_null(above_start, _TRUE_SCALAR))
    upper_ok = as_boolean_array(pc.fill_null(below_end, _TRUE_SCALAR))
    return pc.and_(lower_ok, upper_ok)


def year_mask(table: pa.Table, *, year: int) -> pa.BooleanArray:
    """Null or unparseable years fail."""
    in_year = as_boolean_array(pc.equal(leading_years(table), pa.scalar(year, type=pa.int64())))
    return as_boolean_array(pc.fill_null(in_year, _FALSE_SCALAR))


def latest_rows(table: pa.Table, *, year: int | None = None, pinned: str | None = None) -> pa.Table:
    """Keep the latest period's rows, plus those of `year` or `pinned` for `elected_rows` to choose."""
    periods = table[_TIME_PERIOD_COLUMN]
    distinct = pc.unique(periods).to_pylist()
    kept = [
        period
        for period in (latest_period(distinct), latest_period(distinct, year=year, pinned=pinned))
        if period is not None
    ]
    return table.filter(pc.is_in(periods, value_set=pa.array(kept, type=pa.string())))


def elected_rows(table: pa.Table, *, year: int | None, pinned: str | None = None) -> pa.Table:
    """The rows a `latest` window serves: `pinned` if set, else `year`'s newest, else all of
    `table`.
    """
    periods = table[_TIME_PERIOD_COLUMN]
    if pinned is not None:
        return table.filter(pc.equal(periods, pa.scalar(pinned, type=pa.string())))
    elected = latest_period(pc.unique(periods).to_pylist(), year=year) if year is not None else None
    if elected is None:
        return table
    return table.filter(pc.equal(periods, pa.scalar(elected, type=pa.string())))


def family_rows(table: pa.Table, *, year: int, pinned: str | None = None) -> pa.Table:
    """As `elected_rows`, but a member with no row in the family's year serves nothing, so every
    member serves the same year.
    """
    periods = table[_TIME_PERIOD_COLUMN]
    elected = (
        pinned if pinned is not None else latest_period(pc.unique(periods).to_pylist(), year=year)
    )
    if elected is None:
        return table.slice(0, 0)
    return table.filter(pc.equal(periods, pa.scalar(elected, type=pa.string())))


def selection_mask(table: pa.Table, *, selections: Mapping[str, FacetSelection]) -> pa.BooleanArray:
    """Rows matching every selection, as `FacetSelection.admits` matches a facet.

    A national-currency selection matches every row, since `admission_mask` restricts each place.
    """
    mask: pa.BooleanArray | None = None
    for axis, selection in selections.items():
        if selection.national_currency is not None:
            continue
        column = table[axis]
        axis_mask = _equal_mask(column, selection.ref)
        if selection.continued_by is not None:
            axis_mask = as_boolean_array(
                pc.or_(axis_mask, _equal_mask(column, selection.continued_by))
            )
        mask = axis_mask if mask is None else as_boolean_array(pc.and_(mask, axis_mask))
    if mask is None:
        return pa.array([True] * table.num_rows, type=pa.bool_())
    return mask


def _equal_mask(column: pa.ChunkedArray, ref: str | None) -> pa.BooleanArray:
    if ref is None:
        return pc.is_null(column)
    matches = as_boolean_array(pc.equal(column, pa.scalar(ref, type=pa.string())))
    return as_boolean_array(pc.fill_null(matches, _FALSE_SCALAR))


def continuation_mask(
    table: pa.Table, *, selections: Mapping[str, FacetSelection]
) -> pa.BooleanArray:
    """Keep a `continued_by` row only after its group's last period under the selected method.

    The served value wins any period both cover. Periods compare as strings, which orders one grain;
    a frame mixing grains is refused later.
    """
    selection = next((one for one in selections.values() if one.continued_by is not None), None)
    if selection is None or table.num_rows == 0:
        return pa.array([True] * table.num_rows, type=pa.bool_())
    method = table[selection.axis]
    continuing = cast("list[bool]", _equal_mask(method, selection.continued_by).to_pylist())
    served = cast("list[bool]", _equal_mask(method, selection.ref).to_pylist())
    periods = cast("list[str | None]", table[_TIME_PERIOD_COLUMN].to_pylist())
    key_columns = [
        table[name].to_pylist() for name in table.column_names if name not in _NOT_SERIES_KEYS
    ]
    keys = list(zip(*key_columns, strict=True)) if key_columns else [()] * table.num_rows
    last: dict[tuple[object, ...], str] = {}
    for key, period, is_served in zip(keys, periods, served, strict=True):
        if is_served and period is not None and (key not in last or period > last[key]):
            last[key] = period
    return pa.array(
        [
            not is_continuing or key not in last or (period is not None and period > last[key])
            for key, period, is_continuing in zip(keys, periods, continuing, strict=True)
        ],
        type=pa.bool_(),
    )


def admission_mask(table: pa.Table, *, admission: RowAdmission) -> pa.BooleanArray:
    """Keep rows admitted at their place, or for role-bearing reads, for their provider and
    recipient pair.

    Under `PlaceAdmission` a null `facetId` or place raises `SdmxResponseError`, as the row's
    admission cannot be checked.
    """
    if isinstance(admission, CoverageAdmission):
        if admission.pairs_by_facet is None:
            return pa.array([True] * table.num_rows, type=pa.bool_())
        if admission.role_names is None:
            raise ValueError("scoped coverage admission requires role names")
        role_columns = admission.role_names.declared
        missing_columns = [
            column
            for column in (_FACET_ID_COLUMN, *role_columns)
            if column not in table.column_names
        ]
        if missing_columns:
            raise SdmxResponseError(
                "a scoped coverage admission cannot check SDMX rows without "
                f"{', '.join(missing_columns)}"
            )
        for column in (_FACET_ID_COLUMN, *role_columns):
            missing = table[column].null_count
            if missing:
                raise SdmxResponseError(
                    f"{missing} of {table.num_rows} SDMX rows carry no {column}, so their "
                    "scoped coverage admission cannot be checked"
                )
        # A role the shape lacks reads as "".
        donor, recipient = admission.role_names.donor, admission.role_names.recipient
        names = [_FACET_ID_COLUMN, *(name for name in (donor, recipient) if name is not None)]
        positions, combinations = distinct_combinations([table[name] for name in names])
        admitted = []
        for combination in combinations:
            cells = dict(zip(names, combination, strict=True))
            pair = (
                "" if donor is None else cells[donor],
                "" if recipient is None else cells[recipient],
            )
            admitted.append(
                pair
                in admission.pairs_by_facet.get(cast(str, cells[_FACET_ID_COLUMN]), frozenset())
            )
        return as_boolean_array(pa.array(admitted, type=pa.bool_()).take(positions))
    for column in (_FACET_ID_COLUMN, _PLACE_COLUMN):
        missing = table[column].null_count
        if missing:
            raise SdmxResponseError(
                f"{missing} of {table.num_rows} SDMX rows carry no {column}, so their "
                "admission cannot be checked; a masked read must name the facet and the "
                "place on every row"
            )
    facet_ids = table[_FACET_ID_COLUMN]
    places = table[_PLACE_COLUMN]
    mask: pa.BooleanArray = pa.array([False] * table.num_rows, type=pa.bool_())
    for facet_id in pc.unique(facet_ids).drop_null().to_pylist():
        admitted_places = admission.places_by_facet.get(facet_id)
        if not admitted_places:
            continue
        is_facet = pc.equal(facet_ids, pa.scalar(facet_id, type=pa.string()))
        at_admitted_place = pc.is_in(
            places, value_set=pa.array(sorted(admitted_places), type=pa.string())
        )
        admitted = as_boolean_array(
            pc.fill_null(pc.and_(is_facet, at_admitted_place), _FALSE_SCALAR)
        )
        mask = as_boolean_array(pc.or_(mask, admitted))
    return mask


def survivor_mask(
    table: pa.Table,
    *,
    selections: Mapping[str, FacetSelection],
    window: RequestedWindow,
    admission: RowAdmission,
) -> pa.BooleanArray:
    return pc.and_(
        selected_mask(table, selections=selections, window=window),
        admission_mask(table, admission=admission),
    )


def selected_mask(
    table: pa.Table,
    *,
    selections: Mapping[str, FacetSelection],
    window: RequestedWindow,
    observed: pa.BooleanArray | None = None,
) -> pa.BooleanArray:
    if observed is None:
        observed = observed_mask(table)
    mask = pc.and_(selection_mask(table, selections=selections), observed)
    mask = pc.and_(mask, pc.invert(held_back_mask(table, include=window.include)))
    if window.kind == "range":
        mask = pc.and_(mask, range_window_mask(table, window=window))
    return mask


def held_back_mask(table: pa.Table, *, include: frozenset[str]) -> pa.BooleanArray:
    """Rows a read opting in to `include` excludes: projected and partial-period rows.

    A row with no period is kept.

    Raises:
        CatalogueNotBound: partial rows are to be cut and no origin catalogue is bound.
    """
    if table.num_rows == 0 or include >= {"partial", "projected"}:
        return pa.array([False] * table.num_rows, type=pa.bool_())
    catalogue = None if "partial" in include else cut_catalogue()
    positions, combinations = distinct_combinations(
        [table[_PROVENANCE_COLUMN], table[_METHOD_COLUMN], table[_TIME_PERIOD_COLUMN]]
    )
    held: list[bool] = []
    for provenance, method, period in combinations:
        source, row_method = cast("str | None", provenance), cast("str | None", method)
        if period is None:
            held.append(False)
        elif catalogue is None:
            held.append("projected" not in include and is_projection(source, row_method))
        else:
            judgement = judge(
                source=source, method=row_method, period=cast(str, period), catalogue=catalogue
            )
            held.append(held_back(judgement, include=include))
    return as_boolean_array(pa.array(held, type=pa.bool_()).take(positions))


def held_back_through(table: pa.Table) -> int | None:
    """`None` when no row reaches a partial period, as for projected rows."""
    if table.num_rows == 0:
        return None
    catalogue = cut_catalogue()
    _, combinations = distinct_combinations(
        [table[_PROVENANCE_COLUMN], table[_METHOD_COLUMN], table[_TIME_PERIOD_COLUMN]]
    )
    years = [
        year
        for provenance, method, period in combinations
        if period is not None
        and (
            judgement := judge(
                source=cast("str | None", provenance),
                method=cast("str | None", method),
                period=cast(str, period),
                catalogue=catalogue,
            )
        )
        is not None
        and (year := last_year_before(judgement)) is not None
    ]
    return min(years, default=None)


def share_year_mask(table: pa.Table, *, catalogue: Catalogue) -> pa.BooleanArray:
    """Annual rows of the year the source's partial mark starts in or the year before."""
    if table.num_rows == 0:
        return pa.array([], type=pa.bool_())
    positions, combinations = distinct_combinations(
        [table[_PROVENANCE_COLUMN], table[_TIME_PERIOD_COLUMN]]
    )
    partial_years: dict[str, int | None] = {}
    kept: list[bool] = []
    for provenance, period in combinations:
        if (
            not isinstance(provenance, str)
            or not isinstance(period, str)
            or not (len(period) == 4 and period.isdigit())
        ):
            kept.append(False)
            continue
        if provenance not in partial_years:
            partial_years[provenance] = _partial_year(provenance, catalogue=catalogue)
        partial_year = partial_years[provenance]
        kept.append(partial_year is not None and int(period) in (partial_year - 1, partial_year))
    return as_boolean_array(pa.array(kept, type=pa.bool_()).take(positions))


def _partial_year(provenance: str, *, catalogue: Catalogue) -> int | None:
    """`None` for no mark, an undocumented source or an unreadable mark."""
    try:
        mark = partial_mark(catalogue, provenance)
    except Undocumented:
        return None
    if mark is None:
        return None
    before = last_year_before(Judgement(status="partial", partial_period=mark))
    return None if before is None else before + 1


def period_grains(table: pa.Table) -> frozenset[Literal["year", "month", "day"]]:
    """Unreadable periods are skipped; `year` alone when none is left."""
    grains: set[Literal["year", "month", "day"]] = set()
    for period in cast("list[str]", pc.unique(table[_TIME_PERIOD_COLUMN]).drop_null().to_pylist()):
        try:
            grains.add(parse_time_period(period).grain)
        except FrameError:
            continue
    return frozenset(grains or {"year"})


def _distinct_non_null_values(
    values: pa.Array | pa.ChunkedArray,
) -> frozenset[str | int]:
    return frozenset(
        value for value in pc.unique(values).drop_null().to_pylist() if value is not None
    )


def coverage(
    table: pa.Table, *, declared_roles: Sequence[str], applied_window: AppliedWindow | None
) -> Coverage:
    dimensions: list[dict[str, object]] = []
    entity_refs: dict[str, frozenset[str | int]] = {}
    for role in declared_roles:
        distinct_entities = _distinct_non_null_values(table[role])
        dimensions.append({"label": role, "count": len(distinct_entities)})
        entity_refs[role] = distinct_entities
    distinct_years = _distinct_non_null_values(leading_years(table))
    dimensions.append({"label": "years", "count": len(distinct_years)})
    entity_refs["years"] = distinct_years
    window_entry = applied_window.as_trace_entry() if applied_window is not None else None
    return Coverage(
        rows=table.num_rows,
        dimensions=tuple(dimensions),
        window=window_entry,
        entity_refs=entity_refs,
    )


def served_entities_by_role(table: pa.Table, *, roles: Sequence[str]) -> dict[str, set[str]]:
    served: dict[str, set[str]] = {}
    for role in roles:
        distinct = {value for value in table[role].drop_null().to_pylist() if value is not None}
        if distinct:
            served[role] = distinct
    return served


def served_year_bounds(table: pa.Table) -> tuple[int, int] | None:
    bounds = pc.min_max(leading_years(table))
    minimum = bounds["min"].as_py()
    maximum = bounds["max"].as_py()
    if minimum is None or maximum is None:
        return None
    return minimum, maximum


def newest_period(table: pa.Table) -> str | None:
    """Periods of one grain order as text."""
    if table.num_rows == 0:
        return None
    column = table[_TIME_PERIOD_COLUMN]
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    newest = pc.max(column).as_py()
    return None if newest is None else str(newest)


def dispatched_rows(
    batch: pa.RecordBatch, *, facet_ids: Sequence[str], admission: RowAdmission
) -> pa.RecordBatch:
    return batch.filter(dispatched_mask(batch, facet_ids=facet_ids, admission=admission))


def dispatched_mask(
    batch: pa.RecordBatch, *, facet_ids: Sequence[str], admission: RowAdmission
) -> pa.BooleanArray:
    """Whether each row is from a facet this member dispatched.

    A chunk fetches the union of its members' facet ids. A row with no facet or place is kept, for
    `admission_mask` to refuse.
    """
    facet = batch[_FACET_ID_COLUMN]
    keep = as_boolean_array(
        pc.or_(
            pc.is_in(facet, value_set=pa.array(list(facet_ids), type=pa.string())),
            pc.is_null(facet),
        )
    )
    if isinstance(admission, PlaceAdmission) and _PLACE_COLUMN in batch.schema.names:
        keep = pc.or_(keep, pc.is_null(batch[_PLACE_COLUMN]))
    return as_boolean_array(keep)


def member_indices(batch: pa.RecordBatch, *, index_by_bare_stat_var: Mapping[str, int]) -> pa.Array:
    def _member_index(value: str | None) -> int | None:
        if value is None:
            return None
        return index_by_bare_stat_var.get(value.removeprefix(_STAT_VAR_REF_PREFIX))

    return _map_dictionary_values(
        batch[VARIABLE_COLUMN], map_value=_member_index, result_type=pa.int64()
    )


def split_by_variable(
    batch: pa.RecordBatch, *, index_by_bare_stat_var: Mapping[str, int]
) -> dict[int, pa.RecordBatch]:
    """Rows with unknown variables are dropped."""
    target_index = member_indices(batch, index_by_bare_stat_var=index_by_bare_stat_var)
    return {
        member_index: batch.filter(pc.equal(target_index, pa.scalar(member_index, type=pa.int64())))
        for member_index in set(index_by_bare_stat_var.values())
    }


def strictly_increasing(keys: Sequence[pa.Array]) -> bool:
    """Arrow orders text by UTF-8 bytes, the order Python compares strings in."""
    if not keys or len(keys[0]) < 2:
        return True
    count = len(keys[0])
    increasing: pa.Array | None = None
    for array in reversed(keys):
        after, before = array.slice(1), array.slice(0, count - 1)
        greater = array_kernel("greater", after, before)
        increasing = (
            greater
            if increasing is None
            else array_kernel(
                "or", greater, array_kernel("and", array_kernel("equal", after, before), increasing)
            )
        )
    return bool(scalar_kernel("all", increasing).as_py())
