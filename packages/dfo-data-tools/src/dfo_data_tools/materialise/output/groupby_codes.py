"""A groupby collapse folded over integer codes, one axis after another.

It must give the outputs, totals and refusals of `reshape.groupby_sum` over the whole table, while
holding no copy of the frame. To refuse, it rebuilds the failing rows and runs them through
`groupby_sum`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NoReturn, Protocol, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    STATUS_COLUMN,
    UNIT_COLUMN,
    FrameError,
    array_kernel,
    scalar_kernel,
    unit_cells,
    unit_codes,
    widen_frame_table,
)

from dfo_analysis_engine.vocabulary.sums import summed_total
from dfo_data_tools.indexes.source_facts.method_status import method_status_classes
from dfo_data_tools.materialise.output.formats import canonical_frame_rows
from dfo_data_tools.materialise.output.pivot import (
    DecodePlan,
    refuse_duplicate_requests,
)
from dfo_data_tools.materialise.output.reshape import (
    MEASUREMENT_METHOD_COLUMN,
    STAT_VAR_COLUMN,
    VALUE_COLUMN,
    ExpectedPopulation,
    GroupbySumFoldPlan,
    Table,
    cell_sort_key,
    classify_columns,
    enrichment_unavailable_warning,
    groupby_sum,
    lookup_cell,
    plan_groupby_sum_fold,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError

_LOGGER = logging.getLogger(__name__)

_TEXT_BATCH_ROWS = 65_536
"""Bounds the Python objects a stage has at once."""

_ALL_VALUES = pc.CountOptions(mode="all")
_VALID_VALUES = pc.CountOptions(mode="only_valid")


class FoldDeadlinePassed(TimeoutError):
    """The deadline passed before the fold ended."""


class FrameSlice(Protocol):
    @property
    def table(self) -> pa.Table: ...


class SpliceRows(Protocol):
    """The checks of a spliced composite's collapse; `note` reads every row before the first stage."""

    @property
    def cell_columns(self) -> tuple[str, ...]: ...

    def note(self, stat_vars: pa.Array | pa.ChunkedArray, cells: pa.Table) -> None: ...

    def refuse_structure(self) -> None: ...

    def refuse_missing(self) -> None: ...


@dataclass(frozen=True)
class Column:
    """A frame column stored as codes. `cells[codes[row]]` is the row's cell, of the column's
    type. `codes` is `None` for a column of one cell over every row, `cells[only]`."""

    codes: pa.Array | None
    cells: pa.Array
    only: int = 0

    def take(self, origin: pa.Array) -> pa.Array:
        indices = (
            pa.repeat(pa.scalar(self.only, pa.int32()), len(origin))
            if self.codes is None
            else self.codes.take(origin)
        )
        return self.cells.take(indices)


@dataclass(frozen=True)
class Codes:
    """The frame's coded columns. A column of one value over every row is `None`, as it orders
    nothing.
    """

    columns: Mapping[str, Column]
    frame_columns: tuple[str, ...]
    decoded_columns: tuple[str, ...]
    stat_vars: tuple[str | None, ...]
    readings: Mapping[str, tuple[str | None, ...]]
    grain_columns: tuple[str, ...]
    facet_columns: tuple[str, ...]
    attribute_columns: tuple[str, ...]
    facet_order: Mapping[str, tuple[int, ...] | None]
    methods: tuple[str | None, ...]
    rows: Rows


@dataclass(frozen=True)
class Rows:
    """One stage's input rows. An `attributes` code of 0 is null, also the cell of a mixed total."""

    origin: pa.Array
    stat_var: pa.Array
    value: pa.Array
    grain: tuple[pa.Array | None, ...]
    facets: tuple[pa.Array | None, ...]
    attributes: tuple[pa.Array | None, ...]

    def __len__(self) -> int:
        return len(self.value)

    def take(self, positions: pa.Array) -> Rows:
        return Rows(
            origin=self.origin.take(positions),
            stat_var=self.stat_var.take(positions),
            value=self.value.take(positions),
            grain=tuple(None if codes is None else codes.take(positions) for codes in self.grain),
            facets=tuple(None if codes is None else codes.take(positions) for codes in self.facets),
            attributes=tuple(
                None if codes is None else codes.take(positions) for codes in self.attributes
            ),
        )


@dataclass(frozen=True)
class _Stage:
    axis: str
    columns: tuple[str, ...]
    plan: GroupbySumFoldPlan
    population: ExpectedPopulation
    summable_axes: frozenset[str]
    reads_zero: bool
    first: bool


type GroupedTable = pa.Table | Table


def rows_table(table: GroupedTable) -> Table:
    if isinstance(table, Table):
        return table
    return Table(columns=tuple(table.column_names), rows=tuple(canonical_frame_rows(table)))


class CodesCollapse:
    def __init__(
        self,
        *,
        codes: Codes,
        rows: Rows,
        columns: tuple[str, ...],
        stat_vars: frozenset[str],
        warnings: tuple[MaterialisationWarning, ...],
    ) -> None:
        self._codes = codes
        self._rows = rows
        self._columns = columns
        self.stat_vars = stat_vars
        """Every distinct `stat_var` of the frame, whatever the selection keeps."""
        self.warnings = warnings
        """As `reshape.decode_columns` warns over the whole frame."""

    @property
    def num_rows(self) -> int:
        return len(self._rows)

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    def table(self) -> pa.Table:
        """Rows are in `cell_sort_key` order of every cell, as `reshape.groupby_sum` gives them."""
        return output_table(self._codes, self._rows, columns=self._columns)

    def cells(self, columns: Sequence[str]) -> pa.Table:
        """The output's `columns` in no set order.

        Raises:
            MaterialisationUsageError: a column the output does not keep.
        """
        unknown = [column for column in columns if column not in self._columns]
        if unknown:
            raise MaterialisationUsageError(f"cells() reads no column {unknown!r} of the output")
        return _frame_cells(self._codes, self._rows, columns)


def collapse_codes(
    slices: Iterable[FrameSlice],
    *,
    axes: Sequence[str],
    summable_axes: frozenset[str],
    missing_declared_as_zero: bool,
    expected_population: ExpectedPopulation,
    decode_plan: DecodePlan | None,
    selection: Mapping[str, frozenset[str]] | None = None,
    splice: SpliceRows | None = None,
    refuse_stat_vars: Callable[[frozenset[str]], None] | None = None,
    after_first_stage: Callable[[], None] | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> CodesCollapse:
    """Collapse `axes` in turn, `stat_var` first, with `reshape.groupby_sum`'s checks and totals.

    A refusal raised while `slices` are read comes before every collapse refusal. `splice` makes
    every stage read an absent member as zero. Checks run in the whole-table render's order. A
    deadline, checked before each stage, changes no answer that finishes in time.

    Raises:
        RollupNotSummableError: a stage's or a supplied check's refusal.
        ValueError, KeyError, FrameError, MaterialisationUsageError: malformed input.
        FoldDeadlinePassed: `deadline` passed before a stage.
    """
    encoder = Encoder(decode_plan=decode_plan)
    malformed: FrameError | MaterialisationUsageError | KeyError | None = None
    for frame_slice in slices:
        if malformed is None:
            raw = frame_slice.table
            try:
                encoder.add(raw)
                if splice is not None:
                    splice.note(raw.column(STAT_VAR_COLUMN), raw.select(list(splice.cell_columns)))
            except (FrameError, MaterialisationUsageError, KeyError) as refused:
                # Keep reading to the end, so a refusal the slices raise comes first.
                malformed = refused
            del raw
        del frame_slice
    if malformed is not None:
        raise malformed
    codes = encoder.finish()
    stat_vars = frozenset(ref for ref in codes.stat_vars if ref is not None)
    warnings = _decode_warnings(codes, decode_plan=decode_plan)
    if refuse_stat_vars is not None:
        refuse_stat_vars(stat_vars)
    if splice is not None:
        splice.refuse_structure()

    rows = _selected_rows(codes, selection=selection)
    reads_zero = missing_declared_as_zero or splice is not None
    columns = (*codes.frame_columns, *codes.decoded_columns)
    remaining = expected_population.columns
    for index, axis in enumerate(axes):
        if deadline is not None and clock() >= deadline:
            raise FoldDeadlinePassed(f"the fold's deadline passed before its {axis!r} stage")
        positions = tuple(expected_population.columns.index(column) for column in remaining)
        population = ExpectedPopulation(
            columns=remaining,
            members=frozenset(
                tuple(member[position] for position in positions)
                for member in expected_population.members
            ),
        )
        stage = _stage(
            columns,
            axis=axis,
            population=population,
            summable_axes=summable_axes,
            reads_zero=reads_zero,
            first=index == 0,
        )
        rows = fold_stage(codes, rows, stage)
        if index == 0 and splice is not None:
            splice.refuse_missing()
        if index == 0 and after_first_stage is not None:
            after_first_stage()
        columns = stage.plan.output_columns
        remaining = tuple(column for column in remaining if column != axis)
    return CodesCollapse(
        codes=codes, rows=rows, columns=columns, stat_vars=stat_vars, warnings=warnings
    )


class Encoder:
    """Codes a frame's slices as they arrive.

    Raises:
        MaterialisationUsageError: bad decode requests, no slice, or slices of other columns.
    """

    def __init__(self, *, decode_plan: DecodePlan | None) -> None:
        requests = decode_plan.requests if decode_plan is not None else ()
        refuse_duplicate_requests(requests, caller_name="collapse_codes", field_noun="code_system")
        if any(entity_column != STAT_VAR_COLUMN for entity_column, _ in requests):
            raise MaterialisationUsageError(
                f"collapse_codes() decodes {STAT_VAR_COLUMN!r} alone, got requests {requests!r}"
            )
        self._decode_plan = decode_plan
        self._frame_columns: tuple[str, ...] | None = None
        self._coders: dict[str, _ColumnCoder] = {}
        self._values: list[pa.Array] = []

    def add(self, raw: pa.Table) -> None:
        table = widen_frame_table(raw, recipe=True)
        columns = tuple(table.column_names)
        if self._frame_columns is None:
            self._frame_columns = columns
            self._coders = {
                column: _ColumnCoder(unit=column == UNIT_COLUMN)
                for column in columns
                if column != VALUE_COLUMN
            }
        elif columns != self._frame_columns:
            raise MaterialisationUsageError(
                f"collapse_codes() reads slices of one frame, got columns {columns!r} after "
                f"{self._frame_columns!r}"
            )
        for column, coder in self._coders.items():
            coder.add(table.column(column))
        self._values.append(table.column(VALUE_COLUMN).combine_chunks())

    def finish(self) -> Codes:
        frame_columns = self._frame_columns
        if frame_columns is None:
            raise MaterialisationUsageError("collapse_codes() requires at least one slice")
        decode_plan = self._decode_plan
        requests = decode_plan.requests if decode_plan is not None else ()
        lookup = decode_plan.lookup if decode_plan is not None else {}
        value = pa.concat_arrays(self._values)
        self._values = []
        coded: dict[str, _Coded] = {}
        for column in frame_columns:
            if column != VALUE_COLUMN:
                coded[column] = self._coders.pop(column).finish()
        stat_var = coded[STAT_VAR_COLUMN]
        stat_vars = cast("tuple[str | None, ...]", tuple(stat_var.column.cells.to_pylist()))
        readings = {
            f"{entity_column}_{code_system}": tuple(
                lookup_cell(lookup, ref, code_system) for ref in stat_vars
            )
            for entity_column, code_system in requests
        }
        classification = classify_columns(frame_columns)
        facet_columns = tuple(
            column
            for column in frame_columns
            if column in classification.facet_axis_columns or column == STATUS_COLUMN
        )
        attribute_columns = tuple(
            column for column in frame_columns if column in classification.attribute_columns
        )
        grain_columns = tuple(
            column
            for column in frame_columns
            if column not in facet_columns
            and column not in attribute_columns
            and column not in (STAT_VAR_COLUMN, VALUE_COLUMN)
        )
        methods: tuple[str | None, ...] = (None,)
        if MEASUREMENT_METHOD_COLUMN in coded:
            methods = cast(  # ty: ignore[redundant-cast]  # SUM_FOLD_VERSION pins this code
                "tuple[str | None, ...]",
                tuple(coded[MEASUREMENT_METHOD_COLUMN].column.cells.to_pylist()),
            )
        rows = Rows(
            origin=_positions(len(value)),
            stat_var=stat_var.ranks,
            value=value,
            grain=tuple(_varying(coded[column].ranks) for column in grain_columns),
            facets=tuple(_varying(coded[column].ranks) for column in facet_columns),
            attributes=tuple(_varying(coded[column].ranks) for column in attribute_columns),
        )
        return Codes(
            columns={column: entry.column for column, entry in coded.items()},
            frame_columns=frame_columns,
            decoded_columns=tuple(readings),
            stat_vars=stat_vars,
            readings=readings,
            grain_columns=grain_columns,
            facet_columns=facet_columns,
            attribute_columns=attribute_columns,
            facet_order={column: coded[column].order for column in facet_columns},
            methods=methods,
            rows=rows,
        )


@dataclass(frozen=True)
class _Coded:
    ranks: pa.Array
    order: tuple[int, ...] | None
    column: Column


class _ColumnCoder:
    """Codes one column slice by slice, keeping each distinct value once.

    Codes rank in `cell_sort_key` order with null first, but equal `unit` cells share one code.
    """

    def __init__(self, *, unit: bool) -> None:
        self._unit = unit
        self._ids: dict[object, int] = {}
        self._new: list[pa.Array] = []
        self._parts: list[pa.Array] = []
        self._type: pa.DataType | None = None

    def add(self, column: pa.ChunkedArray) -> None:
        if self._type is None:
            self._type = column.type
        if self._unit or pa.types.is_null(column.type):
            local = unit_codes(column)
            distinct, indices = _flat(column).take(local.first_rows), local.codes
        else:
            # A null is coded like any other value.
            encoded = cast(
                pa.DictionaryArray, pc.dictionary_encode(_flat(column), null_encoding="encode")
            )
            distinct, indices = encoded.dictionary, encoded.indices
        mapped: list[int] = []
        new: list[int] = []
        for position, value in enumerate(distinct.to_pylist()):
            key = _unit_key(value)
            if key not in self._ids:
                self._ids[key] = len(self._ids)
                new.append(position)
            mapped.append(self._ids[key])
        if new:
            self._new.append(distinct.take(pa.array(new, pa.int32())))
        self._parts.append(pa.array(mapped, pa.int32()).take(indices))

    def finish(self) -> _Coded:
        ids = pa.concat_arrays(self._parts)
        distinct = (
            pa.concat_arrays(self._new) if self._new else pa.array([], self._type or pa.null())
        )
        self._parts, self._new, self._ids = [], [], {}
        if self._unit:
            return _unit_coded(ids, distinct)
        valid = cast("list[bool]", array_kernel("is_valid", distinct).to_pylist())
        present = [position for position, kept in enumerate(valid) if kept]
        values = distinct.take(pa.array(present, pa.int32()))
        order = cast("list[int]", array_kernel("sort_indices", values).to_pylist())
        rank_of_id = [0] * len(distinct)
        for rank, at in enumerate(order, start=1):
            rank_of_id[present[at]] = rank
        ranks = pa.array(rank_of_id, pa.int32()).take(ids)
        cells = pa.concat_arrays(
            [pa.array([None], distinct.type), values.take(pa.array(order, pa.int32()))]
        )
        varying = _varying(ranks)
        return _Coded(
            ranks=ranks,
            order=None,
            column=Column(
                codes=varying,
                cells=cells,
                only=rank_of_id[0] if varying is None and rank_of_id else 0,
            ),
        )


def _unit_coded(ids: pa.Array, distinct: pa.Array) -> _Coded:
    cells = unit_cells(distinct, unit_codes(distinct))
    classes: dict[object, int] = {}
    first: list[int] = []
    class_of_id: list[int] = []
    for position, cell in enumerate(cells):
        key = _unit_key(cell)
        if key not in classes:
            classes[key] = len(classes)
            first.append(position)
        class_of_id.append(classes[key])
    by_key = sorted(range(len(first)), key=lambda code: (cell_sort_key(cells[first[code]]), code))
    order = [0] * len(first)
    for rank, code in enumerate(by_key):
        order[code] = rank
    codes = pa.array(class_of_id, pa.int32()).take(ids)
    varying = _varying(codes)
    if len(first) == len(class_of_id):
        # A class's one stored value reads its cell back.
        column = Column(
            codes=varying,
            cells=distinct.take(pa.array(first, pa.int32())),
            only=class_of_id[0] if varying is None and class_of_id else 0,
        )
    else:
        column = Column(codes=ids, cells=distinct)
    return _Coded(ranks=codes, order=tuple(order), column=column)


def _unit_key(cell: object) -> object:
    """Equal grammar cells have equal `repr`, as fields come in the struct's order."""
    try:
        hash(cell)
    except TypeError:
        return (type(cell).__name__, repr(cell))
    return cell


def _varying(codes: pa.Array) -> pa.Array | None:
    if len(codes) == 0:
        return None
    low, high = _min_max(codes)
    return None if low == high else codes


def _min_max(codes: pa.Array) -> tuple[int, int]:
    extremes = scalar_kernel("min_max", codes).as_py()
    assert isinstance(extremes, dict)
    return cast(int, extremes["min"]), cast(int, extremes["max"])


def _positions(length: int) -> pa.Array:
    every = pa.repeat(pa.scalar(True), length)
    return array_kernel("cast", array_kernel("indices_nonzero", every), pa.int32())


def _decode_warnings(
    codes: Codes, *, decode_plan: DecodePlan | None
) -> tuple[MaterialisationWarning, ...]:
    if decode_plan is None:
        return ()
    rows_per_code = _rows_per_code(codes.rows.stat_var, len(codes.stat_vars))
    warnings: list[MaterialisationWarning] = []
    for column in codes.decoded_columns:
        readings = codes.readings[column]
        if count := sum(rows for code, rows in enumerate(rows_per_code) if readings[code] is None):
            warnings.append(enrichment_unavailable_warning(column=column, count=count))
    return tuple(warnings)


def _rows_per_code(stat_var: pa.Array, codes: int) -> list[int]:
    counted = _aggregate(
        {"code": stat_var}, key="code", aggregations=[("code", "count", _ALL_VALUES)]
    )
    per_code = [0] * codes
    for code, rows in zip(
        cast("list[int]", counted.column("code").to_pylist()),
        cast("list[int]", counted.column("code_count").to_pylist()),
        strict=True,
    ):
        per_code[code] = rows
    return per_code


def _selected_rows(codes: Codes, *, selection: Mapping[str, frozenset[str]] | None) -> Rows:
    """A missing reading matches as the empty cell `decode_columns` writes."""
    rows = codes.rows
    if selection is None:
        return rows
    kept = [
        all(
            _decoded(codes, f"{STAT_VAR_COLUMN}_{axis}", code) in listed
            for axis, listed in selection.items()
        )
        for code in range(len(codes.stat_vars))
    ]
    mask = pa.array(kept, pa.bool_()).take(rows.stat_var)
    return rows.take(array_kernel("indices_nonzero", mask))


def _decoded(codes: Codes, column: str, code: int) -> str:
    readings = codes.readings.get(column)
    reading = None if readings is None else readings[code]
    return "" if reading is None else reading


def _stage(
    columns: tuple[str, ...],
    *,
    axis: str,
    population: ExpectedPopulation,
    summable_axes: frozenset[str],
    reads_zero: bool,
    first: bool,
) -> _Stage:
    """Refuses as `groupby_sum` does before it reads a row."""
    classification = classify_columns(columns)
    groupby_sum(
        Table(columns=columns, rows=()),
        axis=axis,
        classification=classification,
        summable_axes=summable_axes,
        missing_declared_as_zero=reads_zero,
        expected_population=population,
    )
    plan = plan_groupby_sum_fold(
        columns,
        axis=axis,
        classification=classification,
        summable_axes=summable_axes,
        value_column=VALUE_COLUMN,
        expected_population=population,
    )
    return _Stage(
        axis=axis,
        columns=columns,
        plan=plan,
        population=population,
        summable_axes=summable_axes,
        reads_zero=reads_zero,
        first=first,
    )


def fold_stage(codes: Codes, rows: Rows, stage: _Stage) -> Rows:
    """The checks must run in `groupby_sum`'s order, each over every group before the next."""
    grouped = _group(codes, rows, stage)
    for check in (_repeated_grain, _facet_mix, _undescribed_group, _null_member, _absent_member):
        if (positions := check(grouped)) is not None:
            _refuse_through_row_engine(codes, rows, positions, stage)
    totals, held_null = group_totals(
        rows.value,
        grouped.groups,
        grouped.count,
        sizes=grouped.sizes,
        representative=grouped.representative,
    )
    if (positions := _unfinished_total(grouped, totals, held_null)) is not None:
        _refuse_through_row_engine(codes, rows, positions, stage)

    output = rows if grouped.stats is None else rows.take(grouped.representative)
    facets = output.facets
    if grouped.rewrite is not None and grouped.stats is not None:
        method = codes.facet_columns.index(MEASUREMENT_METHOD_COLUMN)
        current = facets[method]
        assert current is not None
        facets = (
            *facets[:method],
            array_kernel(
                "if_else", grouped.rewrite, estimated_codes(codes, grouped.stats), current
            ),
            *facets[method + 1 :],
        )
    return Rows(
        origin=output.origin,
        stat_var=output.stat_var,
        value=totals,
        grain=output.grain,
        facets=facets,
        attributes=_shared_attributes(output.attributes, grouped.stats),
    )


def _shared_attributes(
    attributes: tuple[pa.Array | None, ...], stats: pa.Table | None
) -> tuple[pa.Array | None, ...]:
    """A code where all the group's rows agree, else 0; null counts as a value."""
    if stats is None:
        return attributes
    shared: list[pa.Array | None] = []
    for index, codes in enumerate(attributes):
        if codes is None:
            shared.append(None)
            continue
        one = array_kernel(
            "equal", _flat(stats[f"attribute{index}_count_distinct"]), pa.scalar(1, pa.int64())
        )
        shared.append(array_kernel("if_else", one, codes, pa.scalar(0, pa.int32())))
    return tuple(shared)


@dataclass(frozen=True)
class _StageKeys:
    of_code: list[int]
    cells: list[tuple[str, ...]]
    columns: list[str]
    axis: list[str | None]

    def population_key(self, key: int, names: Sequence[str]) -> tuple[str, ...]:
        return tuple(self.cells[key][self.columns.index(name)] for name in names)


@dataclass(frozen=True)
class _Grouped:
    codes: Codes
    rows: Rows
    stage: _Stage
    keys: _StageKeys
    groups: pa.Array
    count: int
    stats: pa.Table | None
    representative: pa.Array
    sizes: pa.Array
    group_keys: pa.Array
    mixed: pa.Array | None
    rewrite: pa.Array | None

    def first_rows(self, failing: pa.Array) -> pa.Array | None:
        if not scalar_kernel("any", failing).as_py():
            return None
        first = _first_failing(self.rows, failing, self.representative, self.stage)
        return array_kernel(
            "indices_nonzero", pc.is_in(self.groups, value_set=first.cast(pa.int32()))
        )


def _group(codes: Codes, rows: Rows, stage: _Stage) -> _Grouped:
    plan = stage.plan
    grouping = [plan.columns[position] for position in plan.grouping_positions]
    decoded_keys = [column for column in grouping if column in codes.decoded_columns]
    key_of_code, cells = _key_codes(codes, decoded_keys)
    keys = _StageKeys(
        of_code=key_of_code, cells=cells, columns=decoded_keys, axis=_axis_cells(codes, stage)
    )
    key_rows = pa.array(key_of_code, pa.int32()).take(rows.stat_var)
    groups = _dense([*(codes for codes in rows.grain if codes is not None), key_rows])
    count = _count(groups)
    if count == len(rows):
        # Each row forms one group.
        return _Grouped(
            codes=codes,
            rows=rows,
            stage=stage,
            keys=keys,
            groups=_positions(count),
            count=count,
            stats=None,
            representative=_positions(count),
            sizes=pa.repeat(pa.scalar(1, pa.int64()), count),
            group_keys=key_rows,
            mixed=None,
            rewrite=None,
        )
    stats = _group_stats(rows, groups, count, codes)
    representative = _flat(stats["position_min"])
    mixed, rewrite = _facet_mixes(codes, stats)
    return _Grouped(
        codes=codes,
        rows=rows,
        stage=stage,
        keys=keys,
        groups=groups,
        count=count,
        stats=stats,
        representative=representative,
        sizes=_flat(stats["position_count"]),
        group_keys=key_rows.take(representative),
        mixed=mixed,
        rewrite=rewrite,
    )


def _repeated_grain(grouped: _Grouped) -> pa.Array | None:
    """Only the first stage can repeat a grain, as later stages read one row per group."""
    rows = grouped.rows
    if not grouped.stage.first or grouped.stats is None:
        return None
    grains = _dense(
        [grouped.groups, rows.stat_var, *(facet for facet in rows.facets if facet is not None)]
    )
    if _count(grains) == len(rows):
        return None
    counted = _aggregate(
        {"grain": grains},
        key="grain",
        aggregations=[("grain", "count", _ALL_VALUES)],
        ordered=False,
    )
    repeated = counted.filter(
        array_kernel("greater", _flat(counted["grain_count"]), pa.scalar(1, pa.int64()))
    ).column("grain")[0]
    return array_kernel("indices_nonzero", array_kernel("equal", grains, repeated))


def _facet_mix(grouped: _Grouped) -> pa.Array | None:
    return None if grouped.mixed is None else grouped.first_rows(grouped.mixed)


def _undescribed_group(grouped: _Grouped) -> pa.Array | None:
    names = list(grouped.stage.plan.other_population_columns)
    if not names:
        return None
    keys = grouped.keys
    described = [
        keys.population_key(key, names) in grouped.stage.plan.population_index
        for key in range(len(keys.cells))
    ]
    return grouped.first_rows(
        array_kernel("invert", pa.array(described, pa.bool_()).take(grouped.group_keys))
    )


def _null_member(grouped: _Grouped) -> pa.Array | None:
    """A decoded cell is never null, so only a null `stat_var` counts."""
    null_code = [cell is None for cell in grouped.keys.axis]
    if grouped.stage.reads_zero or not any(null_code):
        return None
    null_rows = pa.array(null_code, pa.bool_()).take(grouped.rows.stat_var)
    if not scalar_kernel("any", null_rows).as_py():
        return None
    held = _flat(
        _aggregate(
            {"group": grouped.groups, "null": null_rows},
            key="group",
            aggregations=[("null", "any")],
        ).column("null_any")
    )
    return grouped.first_rows(held)


def _absent_member(grouped: _Grouped) -> pa.Array | None:
    stage = grouped.stage
    if stage.reads_zero:
        return None
    names = list(stage.plan.other_population_columns)
    keys = grouped.keys
    expected_of_key = [
        frozenset(stage.plan.population_index.get(keys.population_key(key, names), ()))
        for key in range(len(keys.cells))
    ]
    axis_ids: dict[str | None, int] = {}
    member_of_code = [
        axis_ids.setdefault(cell, len(axis_ids))
        if cell in expected_of_key[keys.of_code[code]]
        else None
        for code, cell in enumerate(keys.axis)
    ]
    members = pa.array(member_of_code, pa.int32()).take(grouped.rows.stat_var)
    if grouped.stats is None:
        observed = array_kernel("cast", array_kernel("is_valid", members), pa.int64())
    else:
        observed = _flat(
            _aggregate(
                {"group": grouped.groups, "member": members},
                key="group",
                aggregations=[("member", "count_distinct", _VALID_VALUES)],
            ).column("member_count_distinct")
        )
    expected = pa.array([len(members) for members in expected_of_key], pa.int64()).take(
        grouped.group_keys
    )
    return grouped.first_rows(array_kernel("less", observed, expected))


def _unfinished_total(
    grouped: _Grouped, totals: pa.Array, held_null: pa.Array | None
) -> pa.Array | None:
    """A total is unfinished when not finite or when a value is null."""
    unfinished = array_kernel(
        "fill_null", array_kernel("invert", array_kernel("is_finite", totals)), True
    )
    if held_null is not None:
        unfinished = array_kernel("or", unfinished, held_null)
    return grouped.first_rows(unfinished)


def _key_codes(codes: Codes, columns: Sequence[str]) -> tuple[list[int], list[tuple[str, ...]]]:
    ids: dict[tuple[str, ...], int] = {}
    of_code = [
        ids.setdefault(tuple(_decoded(codes, column, code) for column in columns), len(ids))
        for code in range(len(codes.stat_vars))
    ]
    return of_code, list(ids)


def _axis_cells(codes: Codes, stage: _Stage) -> list[str | None]:
    if stage.axis == STAT_VAR_COLUMN:
        return list(codes.stat_vars)
    return [_decoded(codes, stage.axis, code) for code in range(len(codes.stat_vars))]


def _dense(keys: Sequence[pa.Array]) -> pa.Array:
    """Re-codes pair by pair when the mixed-radix product would not fit."""
    if not keys:
        return pa.repeat(pa.scalar(0, pa.int32()), 0)
    widths = [_min_max(key)[1] + 1 if len(key) else 1 for key in keys]
    span = math.prod(widths)
    if span < 2**62:
        wide = pa.int32() if span < 2**31 else pa.int64()
        combined = keys[0].cast(wide)
        for key, width in zip(keys[1:], widths[1:], strict=True):
            combined = array_kernel(
                "add",
                array_kernel("multiply", combined, pa.scalar(width, wide)),
                key.cast(wide),
            )
        return _recode(combined, span=span)
    combined = _recode(keys[0].cast(pa.int64()), span=widths[0])
    for key, width in zip(keys[1:], widths[1:], strict=True):
        wide = array_kernel(
            "add",
            array_kernel("multiply", combined.cast(pa.int64()), pa.scalar(width, pa.int64())),
            key.cast(pa.int64()),
        )
        combined = _recode(wide, span=(_min_max(combined)[1] + 1) * width)
    return combined


_HASHED_KEYS_PER_ROW = 0.25
"""Above this share of distinct keys a hash table costs more memory than a dense rank."""


def _recode(key: pa.Array, *, span: int) -> pa.Array:
    if span <= _HASHED_KEYS_PER_ROW * len(key):
        encoded = array_kernel("dictionary_encode", key)
        assert isinstance(encoded, pa.DictionaryArray)
        return array_kernel("cast", encoded.indices, pa.int32())
    ranks = array_kernel("rank", key, sort_keys="ascending", tiebreaker="dense")
    return array_kernel(
        "cast", array_kernel("subtract", ranks, pa.scalar(1, ranks.type)), pa.int32()
    )


def _count(groups: pa.Array) -> int:
    return _min_max(groups)[1] + 1 if len(groups) else 0


def _group_stats(rows: Rows, groups: pa.Array, count: int, codes: Codes) -> pa.Table:
    columns: dict[str, pa.Array] = {"group": groups, "position": _positions(len(rows))}
    aggregations: list[_Aggregation] = [
        ("position", "min"),
        ("position", "count", _ALL_VALUES),
    ]
    for index, facet in enumerate(rows.facets):
        if facet is None:
            continue
        name = f"facet{index}"
        columns[name] = facet
        aggregations.append((name, "count_distinct", _ALL_VALUES))
        if codes.facet_columns[index] == MEASUREMENT_METHOD_COLUMN:
            aggregations.extend(((name, "min"), (name, "max")))
    for index, attribute in enumerate(rows.attributes):
        if attribute is not None:
            name = f"attribute{index}"
            columns[name] = attribute
            aggregations.append((name, "count_distinct", _ALL_VALUES))
    stats = _aggregate(columns, key="group", aggregations=aggregations)
    assert stats.num_rows == count
    return stats


def _facet_mixes(codes: Codes, stats: pa.Table) -> tuple[pa.Array, pa.Array | None]:
    """Estimated totals need two methods, exactly one estimated; other facet columns can still
    refuse.
    """
    mixed: pa.Array = pa.repeat(pa.scalar(False), stats.num_rows)
    rewrite: pa.Array | None = None
    for index, column in enumerate(codes.facet_columns):
        name = f"facet{index}_count_distinct"
        if name not in stats.column_names:
            continue
        several = array_kernel("greater", _flat(stats[name]), pa.scalar(1, pa.int64()))
        if column != MEASUREMENT_METHOD_COLUMN:
            mixed = array_kernel("or", mixed, several)
            continue
        estimated = _estimated_methods(codes)
        low_estimated = estimated.take(_flat(stats[f"facet{index}_min"]))
        high_estimated = estimated.take(_flat(stats[f"facet{index}_max"]))
        two = array_kernel("equal", _flat(stats[name]), pa.scalar(2, pa.int64()))
        takes_estimate = array_kernel(
            "and", two, array_kernel("xor", low_estimated, high_estimated)
        )
        rewrite = array_kernel("and", several, takes_estimate)
        mixed = array_kernel(
            "or", mixed, array_kernel("and", several, array_kernel("invert", takes_estimate))
        )
    return mixed, rewrite


def _estimated_methods(codes: Codes) -> pa.Array:
    classes = method_status_classes()
    return pa.array(
        [method is not None and classes.get(method) == "estimated" for method in codes.methods],
        pa.bool_(),
    )


def estimated_codes(codes: Codes, stats: pa.Table) -> pa.Array:
    index = codes.facet_columns.index(MEASUREMENT_METHOD_COLUMN)
    low = _flat(stats[f"facet{index}_min"])
    high = _flat(stats[f"facet{index}_max"])
    return array_kernel("if_else", _estimated_methods(codes).take(low), low, high)


def _first_failing(
    rows: Rows, failing: pa.Array, representative: pa.Array, stage: _Stage
) -> pa.Array:
    """The failing groups in the order the row engine reaches them, ties all returned."""
    failing_groups = array_kernel("indices_nonzero", failing)
    first_rows = representative.take(failing_groups)
    if stage.first:
        earliest = scalar_kernel("min", first_rows)
        return failing_groups.filter(array_kernel("equal", first_rows, earliest))
    grain = [codes for codes in rows.grain if codes is not None]
    if not grain:
        return failing_groups
    prefix = pa.table({str(i): codes.take(first_rows) for i, codes in enumerate(grain)})
    least = prefix.take(
        array_kernel(
            "sort_indices",
            prefix,
            sort_keys=[(name, "ascending") for name in prefix.column_names],
        ).slice(0, 1)
    )
    same: pa.Array = pa.repeat(pa.scalar(True), prefix.num_rows)
    for name in prefix.column_names:
        same = array_kernel("and", same, array_kernel("equal", _flat(prefix[name]), least[name][0]))
    return failing_groups.filter(same)


def group_totals(
    values: pa.Array,
    groups: pa.Array,
    count: int,
    *,
    sizes: pa.Array,
    representative: pa.Array,
) -> tuple[pa.Array, pa.Array | None]:
    """One or two values add with Arrow and three or more with `math.fsum`, matching `summed_total`."""
    held_null: pa.Array | None = None
    if values.null_count:
        nulls = array_kernel("is_null", values)
        held_null = _flat(
            _aggregate(
                {"group": groups, "null": nulls}, key="group", aggregations=[("null", "any")]
            ).column("null_any")
        )
    zero = pa.scalar(0.0, pa.float64())
    totals = array_kernel("add", values.take(representative), zero)
    if count == len(values):
        return totals, held_null
    pairs = array_kernel("equal", sizes, pa.scalar(2, pa.int64()))
    if scalar_kernel("any", pairs).as_py():
        # A pair adds alike in either order.
        ordered = values.take(array_kernel("sort_indices", groups))
        ends = array_kernel("cumulative_sum", sizes)
        starts = array_kernel("subtract", ends, sizes)
        pair_starts = starts.filter(pairs)
        firsts = array_kernel("add", ordered.take(pair_starts), zero)
        seconds = ordered.take(array_kernel("add", pair_starts, pa.scalar(1, pa.int64())))
        totals = array_kernel(
            "replace_with_mask", totals, pairs, array_kernel("add", firsts, seconds)
        )
    many = array_kernel("greater", sizes, pa.scalar(2, pa.int64()))
    if scalar_kernel("any", many).as_py():
        in_many = many.take(groups)
        by_group = array_kernel("sort_indices", groups.filter(in_many))
        sums = _python_sums(
            values.filter(in_many).take(by_group),
            cast("list[int]", sizes.filter(many).to_pylist()),
        )
        totals = array_kernel("replace_with_mask", totals, many, sums)
    if held_null is not None:
        totals = array_kernel("if_else", held_null, pa.scalar(None, pa.float64()), totals)
    return totals, held_null


def value_texts(values: pa.Array) -> pa.Array:
    chunks = [
        pa.array(
            list(
                map(
                    float.__repr__,
                    cast("list[float]", values.slice(start, _TEXT_BATCH_ROWS).to_pylist()),
                )
            ),
            pa.string(),
        )
        for start in range(0, len(values), _TEXT_BATCH_ROWS)
    ]
    return pa.concat_arrays(chunks) if chunks else pa.array([], pa.string())


def _python_sums(ordered: pa.Array, sizes: list[int]) -> pa.Array:
    """Batches of whole runs bound the Python floats held. A run with a null sums as NaN."""
    sums: list[float] = []
    start = 0
    index = 0
    while index < len(sizes):
        end = index
        rows = 0
        while end < len(sizes) and (rows == 0 or rows + sizes[end] <= _TEXT_BATCH_ROWS):
            rows += sizes[end]
            end += 1
        batch = cast("list[float | None]", ordered.slice(start, rows).to_pylist())
        offset = 0
        for size in sizes[index:end]:
            run = batch[offset : offset + size]
            offset += size
            if None in run:
                sums.append(float("nan"))
                continue
            sums.append(summed_total(cast("list[float]", run)))
        start += rows
        index = end
    return pa.array(sums, pa.float64())


def _flat(column: pa.ChunkedArray | pa.Array) -> pa.Array:
    if isinstance(column, pa.ChunkedArray):
        return cast("pa.ChunkedArray", column).combine_chunks()
    return column


type _Aggregation = tuple[str, str] | tuple[str, str, pc.FunctionOptions]


def _aggregate(
    columns: Mapping[str, pa.Array],
    *,
    key: str,
    aggregations: Sequence[_Aggregation],
    ordered: bool = True,
) -> pa.Table:
    grouped = (
        pa.table(dict(columns)).group_by(key, use_threads=False).aggregate(list(aggregations))  # ty: ignore[invalid-argument-type]  # pyarrow-stubs narrow the aggregation name to literals
    )
    return grouped.sort_by(key) if ordered else grouped


def _refuse_through_row_engine(
    codes: Codes, rows: Rows, positions: pa.Array, stage: _Stage
) -> NoReturn:
    """Raise what `groupby_sum` raises over these rows, or if it does not, over every row of the
    stage.
    """
    _row_engine(codes, rows, positions, stage)
    _LOGGER.error(
        "groupby_codes: the row engine accepted the rows the %r stage refused; refusing "
        "the whole stage through it",
        stage.axis,
    )
    _row_engine(codes, rows, _positions(len(rows)), stage)
    raise AssertionError(f"the row engine accepted every row of the {stage.axis!r} stage")


def _row_engine(codes: Codes, rows: Rows, positions: pa.Array, stage: _Stage) -> None:
    table = _stage_rows(codes, rows, positions, stage)
    groupby_sum(
        table,
        axis=stage.axis,
        classification=classify_columns(stage.columns),
        summable_axes=stage.summable_axes,
        missing_declared_as_zero=stage.reads_zero,
        expected_population=stage.population,
    )


def _stage_rows(codes: Codes, rows: Rows, positions: pa.Array, stage: _Stage) -> Table:
    """Frame order at the first stage, `cell_sort_key` order after it."""
    chosen = rows.take(positions)
    frame_columns = [column for column in stage.columns if column in codes.frame_columns]
    cells = _frame_cells(codes, chosen, frame_columns)
    decoded = [column for column in stage.columns if column in codes.decoded_columns]
    stat_vars = cast("list[int]", chosen.stat_var.to_pylist())
    built = [
        (*frame_row, *(_decoded(codes, column, code) for column in decoded))
        for frame_row, code in zip(canonical_frame_rows(cells), stat_vars, strict=True)
    ]
    if not stage.first:
        built.sort(key=lambda row: tuple(cell_sort_key(cell) for cell in row))
    return Table(columns=stage.columns, rows=tuple(built))


def _method_cells(codes: Codes, rows: Rows) -> pa.Array:
    index = codes.facet_columns.index(MEASUREMENT_METHOD_COLUMN)
    method = rows.facets[index]
    methods = pa.array(codes.methods, pa.string())
    if method is None:
        return codes.columns[MEASUREMENT_METHOD_COLUMN].take(rows.origin)
    return methods.take(method)


def _attribute_cells(codes: Codes, rows: Rows, column: str) -> pa.Array:
    ranks = rows.attributes[codes.attribute_columns.index(column)]
    if ranks is None:
        return codes.columns[column].take(rows.origin)
    return codes.columns[column].cells.take(ranks)


def _frame_cells(codes: Codes, rows: Rows, columns: Sequence[str]) -> pa.Table:
    cells: dict[str, pa.Array] = {}
    for column in columns:
        if column == VALUE_COLUMN:
            cells[column] = rows.value.cast(pa.float64())
        elif column in codes.decoded_columns:
            cells[column] = _decoded_cells(codes, column, rows.stat_var)
        elif column == MEASUREMENT_METHOD_COLUMN:
            cells[column] = _method_cells(codes, rows)
        elif column in codes.attribute_columns:
            cells[column] = _attribute_cells(codes, rows, column)
        else:
            cells[column] = codes.columns[column].take(rows.origin)
    return pa.table(cells)


def output_table(codes: Codes, rows: Rows, *, columns: tuple[str, ...]) -> pa.Table:
    output = _frame_cells(codes, rows, columns)
    decoded = [column for column in columns if column in codes.decoded_columns]
    # With grain and decoded columns sorted no two rows tie, so `value` orders nothing.
    unkeyed = {
        column
        for column, ranks in zip(codes.grain_columns, rows.grain, strict=True)
        if ranks is not None
    }
    unkeyed.update(decoded)
    sort_keys: dict[str, pa.Array] = {}
    for column in columns:
        name = str(len(sort_keys))
        unkeyed.discard(column)
        if column in codes.grain_columns:
            ranks = rows.grain[codes.grain_columns.index(column)]
            if ranks is not None:
                sort_keys[name] = ranks
        elif column == VALUE_COLUMN:
            if unkeyed:
                sort_keys[name] = value_texts(rows.value)
        elif column in codes.facet_columns:
            index = codes.facet_columns.index(column)
            facet = rows.facets[index]
            order = codes.facet_order[column]
            if facet is not None:
                sort_keys[name] = (
                    facet if order is None else pa.array(order, pa.int32()).take(facet)
                )
        elif column in codes.attribute_columns:
            ranks = rows.attributes[codes.attribute_columns.index(column)]
            if ranks is not None:
                sort_keys[name] = ranks
        elif column in decoded:
            sort_keys[name] = output.column(column).combine_chunks()
    if not sort_keys or output.num_rows < 2:
        return output
    order = array_kernel(
        "sort_indices",
        pa.table(sort_keys),
        sort_keys=[(name, "ascending") for name in sort_keys],
    )
    return output.take(order)


def _decoded_cells(codes: Codes, column: str, stat_var: pa.Array) -> pa.Array:
    cells = pa.array(
        [_decoded(codes, column, code) for code in range(len(codes.stat_vars))], pa.string()
    )
    return cells.take(stat_var)
