"""Vectorised filtering, matching, and aggregation over
`dfo_data_tools.datacommons.sdmx.results.observation_schema` tables."""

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

# `dfo_data_tools.datacommons.sdmx.results.DIMENSION_COLUMNS`'s trailing entry, the wire's SDMX
# component name. Kept as a literal here, the same way `test_observation_
# schema.py` spells every contract column name, since `dfo_data_tools.datacommons.sdmx.results`
# exposes no separate `TIME_PERIOD_COLUMN` constant.
_TIME_PERIOD_COLUMN = "TIME_PERIOD"

# Strip `dcid:` where coverage and member mappings use bare `StatVar` ids.
_STAT_VAR_REF_PREFIX = "dcid:"

# The columns `admission_mask` reads: a subject-only row's place and its facet id.
_PLACE_COLUMN = "observationAbout"
_FACET_ID_COLUMN = "facetId"

# The columns `held_back_mask` judges a row by.
_PROVENANCE_COLUMN = "provenance"
_METHOD_COLUMN = "measurementMethod"

# `_NUMERIC_RE` covers `pc.cast`'s signed integers/decimals (including `.5` and `5.`),
# exponents, and case-insensitive nan/inf/infinity. `observed_values` handles Python `float()`'s
# extra whitespace and digit-grouping underscores.
_NUMERIC_RE = r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(nan|inf|infinity)$"

_EMPTY_STRING_SCALAR = pa.scalar("", type=pa.string())

# The columns that vary within one observation group: its period and value, and the facet's
# method and attributes, which a continued observation group changes at its last served period. The
# member provenance that reported a row is an attribute of the observation too: a
# dataset's observation group is one observation group whichever member reported each of its periods.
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
    """Narrows `pc.dictionary_encode`'s string-array result to `pa.DictionaryArray`,
    which its stubs type as the input's generic array type."""
    if not isinstance(array, pa.DictionaryArray):
        raise TypeError(
            f"pc.dictionary_encode() returned {type(array).__name__}, expected DictionaryArray"
        )
    return array


def as_boolean_array(
    value: pa.Array | pa.ChunkedArray | pa.Scalar | pc.Expression,
) -> pa.BooleanArray:
    """Narrows array comparisons to `pa.BooleanArray`. PyArrow's stubs include scalar and
    expression results, so chunked table-column results are combined before the type check."""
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
    """Maps each distinct dictionary value once, then expands results by row index.
    Combines `pa.ChunkedArray` columns first. Record-batch arrays are already unchunked."""
    if not isinstance(array, pa.Array):
        array = array.combine_chunks()
    dict_array = as_dictionary_array(pc.dictionary_encode(array))
    mapped_dictionary = pa.array(
        [map_value(value) for value in dict_array.dictionary.to_pylist()], type=result_type
    )
    return mapped_dictionary.take(dict_array.indices)


def dataset_cells(batch: pa.RecordBatch) -> pa.RecordBatch:
    """`batch` with each `provenance` cell with its dataset's id in the bound release's
    code index (`dfo_data_tools.indexes.code_index.model.shared.dataset_of`), and the `reporting_organisation` cell of
    each row whose cell that rewrites with the member provenance it had. A row of a
    declared dataset's member provenance has the dataset's id and names its member, and a
    plain table's row has its provenance and names none. Each distinct cell is mapped
    once, and a batch with no member provenance is returned as it is, so a plain table's
    rows keep their bytes. Every reader of a row's provenance after the read (the
    selection, the exclusion filter, the frame) reads the dataset. A batch without a
    `reporting_organisation` column gains one, last, when it has a member's row.

    Raises:
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: no graph release is bound."""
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
    """The distinct combinations of `columns`' values, and each row's position among them.
    Each column joins by encoding the (combination so far, value) codes again, so a code
    stays below the row count times the column's distinct values."""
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
    """`0` to `count - 1` as `int64`, built in Arrow: a Python `range` of 2,000,000 rows takes
    about 0.09 s to convert, this about 0.03 s."""
    every = pa.repeat(pa.scalar(True), count)
    return array_kernel("cast", array_kernel("indices_nonzero", every), pa.int64())


# The prefix of the row-position column `grouped_in_row_order` adds.
_FIRST_ROW_COLUMN = "__first_row"


def _unused_first_row_column(taken: Sequence[str]) -> str:
    """`_FIRST_ROW_COLUMN`, prefixed with underscores until neither it nor the `_min`
    column Arrow generates for it is in `taken`."""
    name = _FIRST_ROW_COLUMN
    while name in taken or f"{name}_min" in taken:
        name = f"_{name}"
    return name


def grouped_in_row_order(
    table: pa.Table, *, keys: Sequence[str], aggregations: Sequence[tuple[str, str]] = ()
) -> pa.Table:
    """`table.group_by(keys).aggregate(aggregations)`, its groups in order of each group's
    first row in `table`. Arrow's `group_by` states no output order and, with
    `use_threads=False` too, reorders its groups once a table has about a hundred
    distinct keys, so the order comes from each group's smallest row position. The
    position column takes a name the table does not have."""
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
    """Parses `OBS_VALUE` as `float64` by the rule of `dfo_data_tools.datacommons.sdmx.results.observed_value`:
    nulls, empty strings, and invalid values become null, and NaN and infinities count as
    observations. `pc.cast` handles `_NUMERIC_RE` matches, which parse alike, and
    `observed_value` itself the residual cells, such as those with whitespace or
    digit-grouping underscores."""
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
    """Returns a validity mask from `observed_values`. A true value marks a row whose
    `OBS_VALUE` cell parses as a float."""
    return pc.is_valid(observed_values(table[VALUE_COLUMN]))


def leading_years(table: pa.Table) -> pa.Array:
    """Returns each `TIME_PERIOD`'s leading year as `int64`. Parses with `int(period[:4])` and
    returns null for null cells or `ValueError`. Low-cardinality periods are parsed once each
    through `_map_dictionary_values`, then mapped back to their rows."""
    return _map_dictionary_values(
        table[_TIME_PERIOD_COLUMN], map_value=leading_year, result_type=pa.int64()
    )


def range_window_mask(table: pa.Table, *, window: RequestedWindow) -> pa.BooleanArray:
    """Keeps rows within the requested year bounds. Null or unparseable years pass, as do
    unstated bounds. Comparisons that return null are filled with `True`."""
    years = leading_years(table)
    start_year = pa.scalar(window.start_year, type=pa.int64())
    end_year = pa.scalar(window.end_year, type=pa.int64())
    above_start = as_boolean_array(pc.greater_equal(years, start_year))
    below_end = as_boolean_array(pc.less_equal(years, end_year))
    lower_ok = as_boolean_array(pc.fill_null(above_start, _TRUE_SCALAR))
    upper_ok = as_boolean_array(pc.fill_null(below_end, _TRUE_SCALAR))
    return pc.and_(lower_ok, upper_ok)


def year_mask(table: pa.Table, *, year: int) -> pa.BooleanArray:
    """Keeps rows whose `TIME_PERIOD` leads with `year`. Null or unparseable years fail."""
    in_year = as_boolean_array(pc.equal(leading_years(table), pa.scalar(year, type=pa.int64())))
    return as_boolean_array(pc.fill_null(in_year, _FALSE_SCALAR))


def latest_rows(table: pa.Table, *, year: int | None = None, pinned: str | None = None) -> pa.Table:
    """Keeps the rows at the table's latest period (`window.latest_period` over its distinct
    `TIME_PERIOD`s), in input order. A table with one `StatVar`'s rows keeps the one period
    its `latest` window serves when it elected no year, and only the observation groups with a row in that period. With
    `year`, the year the `StatVar` elected, the rows at the newest period in `year` are kept
    beside them, for `elected_rows` to choose between, or the rows at `pinned` when it is a
    period of `year` a row has (`window.latest_period`). Rows without a parseable period are
    dropped. Empty input returns empty."""
    periods = table[_TIME_PERIOD_COLUMN]
    distinct = pc.unique(periods).to_pylist()
    kept = [
        period
        for period in (latest_period(distinct), latest_period(distinct, year=year, pinned=pinned))
        if period is not None
    ]
    return table.filter(pc.is_in(periods, value_set=pa.array(kept, type=pa.string())))


def elected_rows(table: pa.Table, *, year: int | None, pinned: str | None = None) -> pa.Table:
    """The rows a `latest` window serves of `table`, the rows after `latest_rows` of a `StatVar`
    read alone. These are the rows at the newest period in `year`, the year the `StatVar`
    elected. For `year=None` or an absent year, return all of `table`. In either
    case, `latest_rows` supplied only the rows at the newest period overall.
    A window that pins a period (`pinned`) serves the rows at that period alone, none when
    no row has it, whatever `year` is.
    A family member uses `family_rows` and yields an empty table if the year is absent."""
    periods = table[_TIME_PERIOD_COLUMN]
    if pinned is not None:
        return table.filter(pc.equal(periods, pa.scalar(pinned, type=pa.string())))
    elected = latest_period(pc.unique(periods).to_pylist(), year=year) if year is not None else None
    if elected is None:
        return table
    return table.filter(pc.equal(periods, pa.scalar(elected, type=pa.string())))


def family_rows(table: pa.Table, *, year: int, pinned: str | None = None) -> pa.Table:
    """The rows a `latest` read of a family of statistical variables serves of one member's `table`: those
    at the newest period in `year`, the year the family elected
    (`dfo_data_tools.materialise.run.served_rows.family_latest_year`), and none when no row falls in `year`.
    A window that pins a period (`pinned`) serves the rows at that period alone, none when no
    row has it. A
    member with no row in the family's year serves nothing, so every member of the read
    serves the same year."""
    periods = table[_TIME_PERIOD_COLUMN]
    elected = (
        pinned if pinned is not None else latest_period(pc.unique(periods).to_pylist(), year=year)
    )
    if elected is None:
        return table.slice(0, 0)
    return table.filter(pc.equal(periods, pa.scalar(elected, type=pa.string())))


def selection_mask(table: pa.Table, *, selections: Mapping[str, FacetSelection]) -> pa.BooleanArray:
    """For every axis in `selections`, the row's cell in that axis's
    column (`provenance`, `measurementMethod`, or `unit`, the axis name is
    already the contract column name, see `dfo_data_tools.materialise.facets.candidates.FACET_AXES`)
    equals `selection.ref`, a null cell equal to a `None` ref, or the selection's
    `continued_by`, as `FacetSelection.admits` matches a facet. A row's `provenance` cell
    has its dataset's id (`dataset_cells`), as a facet's provenance axis value does. A
    national-currency selection matches every row on its axis, since the
    probe's place admission (`admission_mask`) restricts each place to its currency. All
    given axes must agree (an AND across axes). No axes given means every row matches.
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
    """Whether each cell equals `ref`, a null cell equal to a `None` ref."""
    if ref is None:
        return pc.is_null(column)
    matches = as_boolean_array(pc.equal(column, pa.scalar(ref, type=pa.string())))
    return as_boolean_array(pc.fill_null(matches, _FALSE_SCALAR))


def continuation_mask(
    table: pa.Table, *, selections: Mapping[str, FacetSelection]
) -> pa.BooleanArray:
    """Keeps every row, except that a row of a selection's `continued_by` method is kept
    only when its period is later than the last period its observation group has under the selected
    method. an observation group is the rows sharing every column but the period, the value, the
    method and the facet's attributes. an observation group with no row under the selected
    method keeps all its continuing rows. So the served value wins any period covered by both methods, and the continuing method serves only the periods after the served observation group ends.
    Periods compare as strings, which orders periods of one grain; a frame mixing grains is
    refused later (`errors.MixedGrainError`)."""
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
    """Keeps a row whose `facetId` was admitted at its `observationAbout`. `CoverageAdmission`
    keeps every row when its coverage probe was unscoped. A scoped coverage probe checks the
    facet and its complete provider/recipient pair.

    Every masked read filters on `c[facetId]` and names the subject places, so a conforming
    response includes a facet and a place on every row. The parser fills an absent `facetId`
    column with nulls and maps an empty `facetId` cell or an empty or `NotApplicable` place to
    null, so under `PlaceAdmission` a null in either column raises `SdmxResponseError`: the
    row's admission cannot be checked."""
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
        # Rows repeat a few (facet, provider, recipient) triples, so each distinct one is
        # checked once. A role the shape lacks reads as "".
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
    """Combines `selected_mask` with the admission mask."""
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
    """Combines facet selection, observed-value and period-exclusion masks (`held_back_mask`), adding
    a year-range mask only for `window.kind == "range"`. Each mask reads a row alone.
    `observed` is `observed_mask(table)`, computed here when not given."""
    if observed is None:
        observed = observed_mask(table)
    mask = pc.and_(selection_mask(table, selections=selections), observed)
    mask = pc.and_(mask, pc.invert(held_back_mask(table, include=window.include)))
    if window.kind == "range":
        mask = pc.and_(mask, range_window_mask(table, window=window))
    return mask


def held_back_mask(table: pa.Table, *, include: frozenset[str]) -> pa.BooleanArray:
    """Whether each row is one a read opting in to `include` excludes
    (`dfo_data_tools.indexes.source_facts.held_back`): a projected row unless `include` names `"projected"`, and a row
    of its source's partial period unless it names `"partial"`. A row is judged by its
    `provenance`, `measurementMethod` and `TIME_PERIOD` cells, each distinct combination once.
    A row with no period is kept. The rows a mint reads include their source's provenance,
    a composite component's included, since a composite composes its components' frames
    afterwards.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound, so the partial cut cannot be judged (`held_back.cut_catalogue`).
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
    """The newest year before every partial period the rows of `table` reach
    (`held_back.last_year_before`), the year a `latest` read whose newest rows a partial cut
    excludes serves instead. `None` when no row of `table` reaches one, as for projected
    rows, which have no actual year under their method."""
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
    """Whether each row is an annual row of the calendar year its source's partial mark
    starts in, or of the year before it (`held_back.last_year_before`): the rows a partial
    year's reported share is counted over (`reported_share`). A row is judged by its
    `provenance` cell against `catalogue`. A row is false when it names no provenance, when
    `catalogue` does not document its source or marks nothing in it, or when its period is
    finer than a year."""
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
    """The calendar year `provenance`'s partial mark starts in, `None` when `catalogue` marks
    none, does not document the source, or the frame grammar cannot read the mark."""
    try:
        mark = partial_mark(catalogue, provenance)
    except Undocumented:
        return None
    if mark is None:
        return None
    before = last_year_before(Judgement(status="partial", partial_period=mark))
    return None if before is None else before + 1


def period_grains(table: pa.Table) -> frozenset[Literal["year", "month", "day"]]:
    """The grains of `table`'s `TIME_PERIOD` cells (`parse_time_period`), a span's by its
    ends. Cells the frame grammar cannot read are skipped. `year` alone when none is left."""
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
    """Returns the distinct, non-null scalar values from an Arrow column."""
    return frozenset(
        value for value in pc.unique(values).drop_null().to_pylist() if value is not None
    )


def coverage(
    table: pa.Table, *, declared_roles: Sequence[str], applied_window: AppliedWindow | None
) -> Coverage:
    """`rows` is the table row count. `dimensions` lists distinct non-null values per declared
    role, then `years`. `entity_refs` has the counted values for each label. `window` is
    `applied_window.as_trace_entry()` or `None`."""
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
    """The distinct non-null dcid values served in each role column. Only a
    role with at least one non-null cell gets a key.
    """
    served: dict[str, set[str]] = {}
    for role in roles:
        distinct = {value for value in table[role].drop_null().to_pylist() if value is not None}
        if distinct:
            served[role] = distinct
    return served


def served_year_bounds(table: pa.Table) -> tuple[int, int] | None:
    """The minimum and maximum of `leading_years(table)`, nulls skipped, the
    input `window.compute_applied_window` takes as `served_years`. `None`
    when `table` has no row with a parseable leading year, an empty table
    included.
    """
    bounds = pc.min_max(leading_years(table))
    minimum = bounds["min"].as_py()
    maximum = bounds["max"].as_py()
    if minimum is None or maximum is None:
        return None
    return minimum, maximum


def newest_period(table: pa.Table) -> str | None:
    """The newest `TIME_PERIOD` `table` has, as its source states it (`2024`, `2024-06`),
    None for a table with none. A read serves periods of one grain, which order as text."""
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
    """The rows of `batch` from one of `facet_ids`, the facets a member dispatched
    (`dispatched_mask`)."""
    return batch.filter(dispatched_mask(batch, facet_ids=facet_ids, admission=admission))


def dispatched_mask(
    batch: pa.RecordBatch, *, facet_ids: Sequence[str], admission: RowAdmission
) -> pa.BooleanArray:
    """Whether each row of `batch` is from one of `facet_ids`, the facets a member dispatched.
    A chunk fetches the union of its members' facet ids, so a member's variable can come back
    under an id only another member dispatched, such as a reissue of the shared facet that only
    one member's probe reported. A row naming no facet is kept, and under `PlaceAdmission` so is
    a row naming no `observationAbout`: `admission_mask` refuses both as malformed there."""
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
    """Each row's member index by its bare `variableMeasured`, stripping `dcid:` if present,
    null for a variable no member measures."""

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
    """Routes rows by bare `variableMeasured` (`member_indices`). Returns one batch per
    distinct member index, including empty batches. Rows with unknown variables are
    dropped."""
    target_index = member_indices(batch, index_by_bare_stat_var=index_by_bare_stat_var)
    return {
        member_index: batch.filter(pc.equal(target_index, pa.scalar(member_index, type=pa.int64())))
        for member_index in set(index_by_bare_stat_var.values())
    }


def strictly_increasing(keys: Sequence[pa.Array]) -> bool:
    """Whether each row's key, the tuple of `keys`' cells at that row, is lexicographically
    greater than the previous row's. Arrow orders text by UTF-8 bytes, the code-point order
    Python compares strings in."""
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
