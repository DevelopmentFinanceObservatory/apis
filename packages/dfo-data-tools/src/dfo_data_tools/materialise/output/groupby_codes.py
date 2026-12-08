"""A groupby collapse folded over integer codes: the `stat_var` axis, then each decoded axis, as
`reshape.groupby_sum` folds them one after another, with its outputs and its refusals.

The frame's slices are coded one at a time as they arrive, and each slice's table is dropped
once coded (`_Encoder`), so the fold stores codes, values and each column's distinct cells
and no copy of the frame. A role, `time_period`, `measurementMethod` and `provenance` cell becomes its
rank among the column's distinct values in `_cell_sort_key` order, a `unit` cell a code its
equal grammar cells share, and a `stat_var` cell its rank, which also indexes the `StatVar`'s
decoded readings. Any cell a refusal or the output reads is read back from its column's
distinct cells by its code (`_Column`). Decoded axis values stay out of columns of
input length. A row's `stat_var` code reaches them through tables of one entry per
distinct `StatVar`. Each stage then groups, checks and sums with Arrow aggregates over those
codes, a group key one integer per row (`_dense`). A stage reads the outputs of
the one before it, so a group's estimated-method rewrite (`reshape._estimated_total`) at one stage
is what the next stage's facet check sees.

The fold uses the row engine's refusals. A stage finds the first check that fires, in
`reshape.groupby_sum`'s order, and the groups that can have its first violation, then rebuilds
only those groups' rows and refuses them through `reshape.groupby_sum`, which raises the error
it raises over the whole table (`_refuse_through_row_engine`).

Every total is the one the whole-table row engine gives (`dfo_analysis_engine.vocabulary.sums.summed_total`): the
correctly rounded sum of the group's values, `math.fsum`, which no order of the rows changes,
for three or more, and plain addition from zero for one or two, done here by Arrow's add.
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
    _refuse_duplicate_requests,
)
from dfo_data_tools.materialise.output.reshape import (
    _MEASUREMENT_METHOD_COLUMN,
    _STAT_VAR_COLUMN,
    _VALUE_COLUMN,
    ExpectedPopulation,
    Table,
    _cell_sort_key,
    _GroupbySumFoldPlan,
    _plan_groupby_sum_fold,
    classify_columns,
    enrichment_unavailable_warning,
    groupby_sum,
    lookup_cell,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError

_LOGGER = logging.getLogger(__name__)

_TEXT_BATCH_ROWS = 65_536
"""Values read as Python floats at once, to write their text or add them, so the Python objects
a stage holds stay bounded whatever the frame's length."""

_ALL_VALUES = pc.CountOptions(mode="all")
_VALID_VALUES = pc.CountOptions(mode="only_valid")


class FoldDeadlinePassed(TimeoutError):
    """The deadline a collapse was given passed before its fold ended (`collapse_codes`)."""


class FrameSlice(Protocol):
    """A slice of a canonical frame had as Arrow, such as `dfo_apis.datasets.render.collapse._FrameSlice`."""

    @property
    def table(self) -> pa.Table: ...


class SpliceRows(Protocol):
    """The checks of a spliced composite's collapse, such as `dfo_apis.datasets.frames.groupby.SpliceCheck`:
    `note` reads every frame row before the `stat_var` stage, `refuse_structure` runs before
    that stage's refusals and `refuse_missing` after them."""

    @property
    def cell_columns(self) -> tuple[str, ...]: ...

    def note(self, stat_vars: pa.Array | pa.ChunkedArray, cells: pa.Table) -> None: ...

    def refuse_structure(self) -> None: ...

    def refuse_missing(self) -> None: ...


@dataclass(frozen=True)
class _Column:
    """A frame column stored as codes. `cells[codes[row]]` is the row's cell, of the column's
    type. `codes` is `None` for a column of one cell over every row, `cells[only]`."""

    codes: pa.Array | None
    cells: pa.Array
    only: int = 0

    def take(self, origin: pa.Array) -> pa.Array:
        """The cells of the frame rows `origin`."""
        indices = (
            pa.repeat(pa.scalar(self.only, pa.int32()), len(origin))
            if self.codes is None
            else self.codes.take(origin)
        )
        return self.cells.take(indices)


@dataclass(frozen=True)
class _Codes:
    """The frame's coded columns over every row, before any selection.

    `stat_vars[code]` is the `stat_var` cell of rank `code`, `None` at code 0, and
    `readings[column][code]` that `StatVar`'s reading in the decoded `column`, `None` where the
    lookup has none. `facet_order[column][code]` is the sort rank of a facet code. A facet
    column whose codes are ranks has `None` there. A column of one value over every row has
    `None` in `grain`, `facets` or `attributes`: it groups and orders nothing.
    `attribute_columns` are the frame's `reshape.ColumnClassification.attribute_columns`,
    which group nothing."""

    columns: Mapping[str, _Column]
    frame_columns: tuple[str, ...]
    decoded_columns: tuple[str, ...]
    stat_vars: tuple[str | None, ...]
    readings: Mapping[str, tuple[str | None, ...]]
    grain_columns: tuple[str, ...]
    facet_columns: tuple[str, ...]
    attribute_columns: tuple[str, ...]
    facet_order: Mapping[str, tuple[int, ...] | None]
    methods: tuple[str | None, ...]
    rows: _Rows


@dataclass(frozen=True)
class _Rows:
    """The rows one stage reads, one entry per row in each array: `origin`, the frame row
    with its role, `time_period`, `unit`, `provenance` and `status` cells; `stat_var`, the
    code of a `StatVar` whose decoded readings are the row's; its `value`, and its codes. An
    `attributes` code is the rank of the row's attribute cell, 0 for null, which is also the
    cell of a total whose rows have more than one."""

    origin: pa.Array
    stat_var: pa.Array
    value: pa.Array
    grain: tuple[pa.Array | None, ...]
    facets: tuple[pa.Array | None, ...]
    attributes: tuple[pa.Array | None, ...]

    def __len__(self) -> int:
        return len(self.value)

    def take(self, positions: pa.Array) -> _Rows:
        return _Rows(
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
    """One stage's columns, the row engine's plan over them and the population it checks."""

    axis: str
    columns: tuple[str, ...]
    plan: _GroupbySumFoldPlan
    population: ExpectedPopulation
    summable_axes: frozenset[str]
    reads_zero: bool
    first: bool


type GroupedTable = pa.Table | Table
"""A groupby result: an Arrow table from `collapse_codes` (`CodesCollapse.table`), or a
`reshape.Table` where the row engine gave it."""


def rows_table(table: GroupedTable) -> Table:
    """`table` as a `reshape.Table`, its cells as `Frame.rows` gives them
    (`formats.canonical_frame_rows`)."""
    if isinstance(table, Table):
        return table
    return Table(columns=tuple(table.column_names), rows=tuple(canonical_frame_rows(table)))


class CodesCollapse:
    """A collapse that passed every check of its stages: the statistical variables with rows and the decode
    warnings, and the output table built on demand (`table`)."""

    def __init__(
        self,
        *,
        codes: _Codes,
        rows: _Rows,
        columns: tuple[str, ...],
        stat_vars: frozenset[str],
        warnings: tuple[MaterialisationWarning, ...],
    ) -> None:
        self._codes = codes
        self._rows = rows
        self._columns = columns
        self.stat_vars = stat_vars
        """Every distinct `stat_var` text of the frame's rows, whatever the selection keeps."""
        self.warnings = warnings
        """One `enrichment_unavailable` warning per decode request whose reading some row
        lacks, with the count of those rows, in request order: what `reshape.decode_columns`
        warns over the whole frame."""

    @property
    def num_rows(self) -> int:
        """The output's rows: one per group of the last stage."""
        return len(self._rows)

    @property
    def columns(self) -> tuple[str, ...]:
        """The output's columns, in the order `table` writes them."""
        return self._columns

    def table(self) -> pa.Table:
        """The last stage's output as Arrow: the frame's columns but those collapsed, then each
        decoded column the collapse keeps, one row per group with its total and its method, in
        `_cell_sort_key` order of every cell, as `reshape.groupby_sum` gives it. Each cell is
        read for the output rows alone."""
        return _output_table(self._codes, self._rows, columns=self._columns)

    def cells(self, columns: Sequence[str]) -> pa.Table:
        """The output's `columns`, one row per group, each a frame column or a decoded column
        the collapse keeps, with each group's total as a `float64` `value` and its method as
        `table` writes them. The rows come in no set order, so the cost is one `take` of each
        column over the output's groups.

        Raises:
            MaterialisationUsageError: A column the output does not keep.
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
    """Collapse each of `axes` in turn over the canonical frame whose slices are `slices`, in
    frame order, as `reshape.groupby_sum` collapses `stat_var` and then each decoded axis over
    the whole decoded frame, with its checks, refusals and totals.

    The checks run in the order of the whole-table render
    (`dfo_apis.datasets.render.reshape._reshape_groupby_collapse`): `refuse_stat_vars` over every row's `StatVar`, `splice`'s
    structure, the `stat_var` stage, `splice`'s missing members, `after_first_stage`, then each
    later stage.

    Args:
        slices: The frame's slices, each coded, and its `splice` rows noted, as it arrives and
            then dropped. A refusal the slices raise as they are read, such as a ceiling on
            their rows, comes before every refusal of the collapse: a slice the grammar
            refuses, one of other columns, or one lacking a column of `splice`'s cells stops
            the coding, and its refusal is raised once the last slice is read.
        axes: `stat_var`, then the `stat_var_<code_system>` column of each decoded axis to sum.
        summable_axes: The columns a stage may collapse.
        missing_declared_as_zero: Whether the frame's source reads an absent member as zero.
            Every stage also reads it so while `splice` is set, since a spliced cell has one
            component's members.
        expected_population: Every resolved `StatVar`'s `(stat_var, decoded readings...)`, over
            `stat_var` and each decoded column. Each stage reads it projected onto the columns
            not yet collapsed.
        decode_plan: The `stat_var` decode requests and their lookup, after any level roll-up.
        selection: `groupby.codes`: the codes each decoded axis keeps. Only rows whose `StatVar`
            reads a kept code on every listed axis reach the stages.
        splice: A spliced composite's checks.
        refuse_stat_vars: The check of the frame's statistical variables, raising before any stage does.
        after_first_stage: A check run once the `stat_var` stage and `splice`'s missing
            members pass, such as `dfo_apis.datasets.frames.reporter_checks.ReporterCheck.refuse_unknown_absence`
            over rows its caller noted as the slices passed.
        deadline: The instant of `clock` by which the fold must end, checked before each
            stage, `None` for none. A deadline leaves every answer and refusal of a fold that
            ends by it as they are.
        clock: The clock `deadline` is read on.

    Raises:
        RollupNotSummableError: A stage's refusal, `refuse_stat_vars`'s, `splice`'s or
            `after_first_stage`'s.
        ValueError: A group the expected population does not describe.
        FoldDeadlinePassed: `deadline` passed before a stage.
        FrameError: A slice the grammar refuses to widen.
        KeyError: A slice lacking a column of `splice`'s cells.
        MaterialisationUsageError: No slice, slices of other columns, or a decode request on a
            column other than `stat_var`.
    """
    encoder = _Encoder(decode_plan=decode_plan)
    malformed: FrameError | MaterialisationUsageError | KeyError | None = None
    for frame_slice in slices:
        if malformed is None:
            raw = frame_slice.table
            try:
                encoder.add(raw)
                if splice is not None:
                    splice.note(raw.column(_STAT_VAR_COLUMN), raw.select(list(splice.cell_columns)))
            except (FrameError, MaterialisationUsageError, KeyError) as refused:
                # The slices are still read to their end, so a refusal they raise as they are
                # read comes first.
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
        rows = _fold_stage(codes, rows, stage)
        if index == 0 and splice is not None:
            splice.refuse_missing()
        if index == 0 and after_first_stage is not None:
            after_first_stage()
        columns = stage.plan.output_columns
        remaining = tuple(column for column in remaining if column != axis)
    return CodesCollapse(
        codes=codes, rows=rows, columns=columns, stat_vars=stat_vars, warnings=warnings
    )


class _Encoder:
    """Codes a frame's slices as they arrive (`add`), each column by `_ColumnCoder`, and gives
    the coded frame once the last has (`finish`).

    Raises:
        MaterialisationUsageError: A decode request on a column other than `stat_var`, or two
            for one code system, before any slice; no slice, or slices of other columns.
    """

    def __init__(self, *, decode_plan: DecodePlan | None) -> None:
        requests = decode_plan.requests if decode_plan is not None else ()
        _refuse_duplicate_requests(requests, caller_name="collapse_codes", field_noun="code_system")
        if any(entity_column != _STAT_VAR_COLUMN for entity_column, _ in requests):
            raise MaterialisationUsageError(
                f"collapse_codes() decodes {_STAT_VAR_COLUMN!r} alone, got requests {requests!r}"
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
                if column != _VALUE_COLUMN
            }
        elif columns != self._frame_columns:
            raise MaterialisationUsageError(
                f"collapse_codes() reads slices of one frame, got columns {columns!r} after "
                f"{self._frame_columns!r}"
            )
        for column, coder in self._coders.items():
            coder.add(table.column(column))
        self._values.append(table.column(_VALUE_COLUMN).combine_chunks())

    def finish(self) -> _Codes:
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
            if column != _VALUE_COLUMN:
                coded[column] = self._coders.pop(column).finish()
        stat_var = coded[_STAT_VAR_COLUMN]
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
            and column not in (_STAT_VAR_COLUMN, _VALUE_COLUMN)
        )
        methods: tuple[str | None, ...] = (None,)
        if _MEASUREMENT_METHOD_COLUMN in coded:
            methods = cast(  # ty: ignore[redundant-cast]  # SUM_FOLD_VERSION pins this code
                "tuple[str | None, ...]",
                tuple(coded[_MEASUREMENT_METHOD_COLUMN].column.cells.to_pylist()),
            )
        rows = _Rows(
            origin=_positions(len(value)),
            stat_var=stat_var.ranks,
            value=value,
            grain=tuple(_varying(coded[column].ranks) for column in grain_columns),
            facets=tuple(_varying(coded[column].ranks) for column in facet_columns),
            attributes=tuple(_varying(coded[column].ranks) for column in attribute_columns),
        )
        return _Codes(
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
    """A coded column: `ranks`, the code each row groups and orders by, `order[code]` the sort
    rank of a code where codes are not ranks, and `column`, which reads each row's cell back."""

    ranks: pa.Array
    order: tuple[int, ...] | None
    column: _Column


class _ColumnCoder:
    """Codes one column of a frame slice by slice. Each slice's distinct values take ids in
    order of first appearance across the frame, and only the values not seen before are kept,
    so the coder has one `int32` per row and each distinct value once.

    `finish` turns the ids into ranks among the distinct values in `_cell_sort_key` order: 0
    for a null, then each distinct value from 1, so a text column orders by code point, as
    UTF-8 bytes sort. A `unit` cell instead takes a code its equal grammar cells share, as
    `reshape.groupby_sum` compares them (`unit_cells`), with each code's `_cell_sort_key` rank,
    ties by code."""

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
            # A null is a separate value, coded as any other.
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
            column=_Column(
                codes=varying,
                cells=cells,
                only=rank_of_id[0] if varying is None and rank_of_id else 0,
            ),
        )


def _unit_coded(ids: pa.Array, distinct: pa.Array) -> _Coded:
    """The `unit` column of ids `ids` into its `distinct` values: each row's code the class
    of its grammar cell, classes in order of first appearance."""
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
    by_key = sorted(range(len(first)), key=lambda code: (_cell_sort_key(cells[first[code]]), code))
    order = [0] * len(first)
    for rank, code in enumerate(by_key):
        order[code] = rank
    codes = pa.array(class_of_id, pa.int32()).take(ids)
    varying = _varying(codes)
    if len(first) == len(class_of_id):
        # One stored value a class: a row's class reads its cell back.
        column = _Column(
            codes=varying,
            cells=distinct.take(pa.array(first, pa.int32())),
            only=class_of_id[0] if varying is None and class_of_id else 0,
        )
    else:
        column = _Column(codes=ids, cells=distinct)
    return _Coded(ranks=codes, order=tuple(order), column=column)


def _unit_key(cell: object) -> object:
    """`cell` itself where it hashes, else its type and `repr`: a grammar cell's fields come
    in its struct's order, so equal cells read alike."""
    try:
        hash(cell)
    except TypeError:
        return (type(cell).__name__, repr(cell))
    return cell


def _varying(codes: pa.Array) -> pa.Array | None:
    """`codes`, or `None` when every row has one code."""
    if len(codes) == 0:
        return None
    low, high = _min_max(codes)
    return None if low == high else codes


def _min_max(codes: pa.Array) -> tuple[int, int]:
    extremes = scalar_kernel("min_max", codes).as_py()
    assert isinstance(extremes, dict)
    return cast(int, extremes["min"]), cast(int, extremes["max"])


def _positions(length: int) -> pa.Array:
    """`0` to `length - 1` as `int32`."""
    every = pa.repeat(pa.scalar(True), length)
    return array_kernel("cast", array_kernel("indices_nonzero", every), pa.int32())


def _decode_warnings(
    codes: _Codes, *, decode_plan: DecodePlan | None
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


def _selected_rows(codes: _Codes, *, selection: Mapping[str, frozenset[str]] | None) -> _Rows:
    """Every row, or with `selection` those whose `StatVar` reads one of its codes on each of its
    axes, a missing reading read as the empty cell `decode_columns` writes."""
    rows = codes.rows
    if selection is None:
        return rows
    kept = [
        all(
            _decoded(codes, f"{_STAT_VAR_COLUMN}_{axis}", code) in listed
            for axis, listed in selection.items()
        )
        for code in range(len(codes.stat_vars))
    ]
    mask = pa.array(kept, pa.bool_()).take(rows.stat_var)
    return rows.take(array_kernel("indices_nonzero", mask))


def _decoded(codes: _Codes, column: str, code: int) -> str:
    """The cell `decode_columns` writes in `column` for the `StatVar` of `code`."""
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
    """The stage collapsing `axis` over a table of `columns`. Refuses as `groupby_sum` refuses
    before it reads a row: a facet axis, an axis not declared summable, a missing value
    column, or a population over a column that is not grouping."""
    classification = classify_columns(columns)
    groupby_sum(
        Table(columns=columns, rows=()),
        axis=axis,
        classification=classification,
        summable_axes=summable_axes,
        missing_declared_as_zero=reads_zero,
        expected_population=population,
    )
    plan = _plan_groupby_sum_fold(
        columns,
        axis=axis,
        classification=classification,
        summable_axes=summable_axes,
        value_column=_VALUE_COLUMN,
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


def _fold_stage(codes: _Codes, rows: _Rows, stage: _Stage) -> _Rows:
    """The rows of `stage`'s output, one per group with its total and its method, or the row
    engine's refusal of the first group that fails a check. The checks run in `groupby_sum`'s
    order (`_repeated_grain`, `_facet_mix`, `_undescribed_group`, `_null_member`,
    `_absent_member`, `_unfinished_total`), each over every group before the next."""
    grouped = _group(codes, rows, stage)
    for check in (_repeated_grain, _facet_mix, _undescribed_group, _null_member, _absent_member):
        if (positions := check(grouped)) is not None:
            _refuse_through_row_engine(codes, rows, positions, stage)
    totals, held_null = _totals(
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
        method = codes.facet_columns.index(_MEASUREMENT_METHOD_COLUMN)
        current = facets[method]
        assert current is not None
        facets = (
            *facets[:method],
            array_kernel(
                "if_else", grouped.rewrite, _estimated_codes(codes, grouped.stats), current
            ),
            *facets[method + 1 :],
        )
    return _Rows(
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
    """Each group's attribute codes `attributes`, taken at its first row: the code where every
    row of the group has it, and 0, the null cell, where they differ, a null counting as one
    value (`reshape.groupby_sum`)."""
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
    """A stage's group keys over its decoded grouping `columns`: the key code of each `StatVar`
    code (`of_code`), each key's cells, and each `StatVar` code's cell on the axis."""

    of_code: list[int]
    cells: list[tuple[str, ...]]
    columns: list[str]
    axis: list[str | None]

    def population_key(self, key: int, names: Sequence[str]) -> tuple[str, ...]:
        """Key `key`'s cells over the population's other columns `names`."""
        return tuple(self.cells[key][self.columns.index(name)] for name in names)


@dataclass(frozen=True)
class _Grouped:
    """A stage's rows and their groups: each row's group code (`groups`, from 0 in no stated
    order), and for each group its first row (`representative`), its row count and its
    key code. `stats` has `_group_stats`, `None` when every group has one row. `mixed`
    and `rewrite` say which groups' facet cells refuse and which take an estimated total."""

    codes: _Codes
    rows: _Rows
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
        """The positions of the rows of the failing groups the row engine can reach first
        (`_first_failing`), or `None` when no group fails."""
        if not scalar_kernel("any", failing).as_py():
            return None
        first = _first_failing(self.rows, failing, self.representative, self.stage)
        return array_kernel(
            "indices_nonzero", pc.is_in(self.groups, value_set=first.cast(pa.int32()))
        )


def _group(codes: _Codes, rows: _Rows, stage: _Stage) -> _Grouped:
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
        # Each row its group, numbered by its position.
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
    """`unique_input_grain`: the rows of one repeated grain, rows sharing every cell but
    `value`, which are their group, `stat_var` and facet codes, since a decoded cell follows
    from `stat_var`. A later stage reads the previous stage's output, one row per group of
    every column but that stage's axis, `value` and the facet columns, so only the first stage
    can repeat a grain."""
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
    """`facet_homogeneity`: a group whose facet cells mix, bar an estimated-method total."""
    return None if grouped.mixed is None else grouped.first_rows(grouped.mixed)


def _undescribed_group(grouped: _Grouped) -> pa.Array | None:
    """The `ValueError` of a group whose key the expected population has no member for."""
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
    """`missing_members`: a row whose axis cell is null, unless an absent member reads zero.
    A decoded cell is never null, so only a null `stat_var` is one."""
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
    """`missing_members`: a group lacking an axis member the population expects for its key,
    unless an absent member reads zero: fewer distinct expected axis cells among its rows than
    the key requires."""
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
    """`finite_total`: a group whose total is not finite, or whose values have a null, which
    `sum` cannot add."""
    unfinished = array_kernel(
        "fill_null", array_kernel("invert", array_kernel("is_finite", totals)), True
    )
    if held_null is not None:
        unfinished = array_kernel("or", unfinished, held_null)
    return grouped.first_rows(unfinished)


def _key_codes(codes: _Codes, columns: Sequence[str]) -> tuple[list[int], list[tuple[str, ...]]]:
    """For each `StatVar` code, the code of its decoded cells over `columns`, and those cells by
    key code."""
    ids: dict[tuple[str, ...], int] = {}
    of_code = [
        ids.setdefault(tuple(_decoded(codes, column, code) for column in columns), len(ids))
        for code in range(len(codes.stat_vars))
    ]
    return of_code, list(ids)


def _axis_cells(codes: _Codes, stage: _Stage) -> list[str | None]:
    """Each `StatVar` code's cell on the stage's axis: its `stat_var` text at the first stage,
    else its decoded cell."""
    if stage.axis == _STAT_VAR_COLUMN:
        return list(codes.stat_vars)
    return [_decoded(codes, stage.axis, code) for code in range(len(codes.stat_vars))]


def _dense(keys: Sequence[pa.Array]) -> pa.Array:
    """One `int32` code per row for the tuple of its `keys` codes, from 0, in no stated order.
    The keys join as one mixed-radix key where the product of their widths fits, and
    otherwise pair by pair, each pair re-coded before the next key joins it, so every
    intermediate key stays below the square of the row count (`_recode`)."""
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
"""The most distinct keys a row may stand for, as a share of the rows, that `_recode` codes
by hash: a hash table holds about 70 bytes a distinct key, a dense rank about 16 bytes a row."""


def _recode(key: pa.Array, *, span: int) -> pa.Array:
    """Dense `int32` codes of the integer `key`, whose values lie below `span`: by hash where
    `span` bounds the distinct keys to a quarter of the rows, else by dense rank, which sorts
    and has no hash table."""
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


def _group_stats(rows: _Rows, groups: pa.Array, count: int, codes: _Codes) -> pa.Table:
    """One row per group, in group code order: its first row (`position_min`), its row count,
    the distinct codes of each facet column, and the lowest and highest method code."""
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
        if codes.facet_columns[index] == _MEASUREMENT_METHOD_COLUMN:
            aggregations.extend(((name, "min"), (name, "max")))
    for index, attribute in enumerate(rows.attributes):
        if attribute is not None:
            name = f"attribute{index}"
            columns[name] = attribute
            aggregations.append((name, "count_distinct", _ALL_VALUES))
    stats = _aggregate(columns, key="group", aggregations=aggregations)
    assert stats.num_rows == count
    return stats


def _facet_mixes(codes: _Codes, stats: pa.Table) -> tuple[pa.Array, pa.Array | None]:
    """Whether each group's facet cells refuse `facet_homogeneity`, and whether each takes an
    estimated-method total (`reshape._estimated_total`): two methods, exactly one of them
    estimated. `None` for the latter where no method varies. A group taking one can still
    refuse for another facet column."""
    mixed: pa.Array = pa.repeat(pa.scalar(False), stats.num_rows)
    rewrite: pa.Array | None = None
    for index, column in enumerate(codes.facet_columns):
        name = f"facet{index}_count_distinct"
        if name not in stats.column_names:
            continue
        several = array_kernel("greater", _flat(stats[name]), pa.scalar(1, pa.int64()))
        if column != _MEASUREMENT_METHOD_COLUMN:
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


def _estimated_methods(codes: _Codes) -> pa.Array:
    classes = method_status_classes()
    return pa.array(
        [method is not None and classes.get(method) == "estimated" for method in codes.methods],
        pa.bool_(),
    )


def _estimated_codes(codes: _Codes, stats: pa.Table) -> pa.Array:
    """Each group's estimated method code of its two, where it has one."""
    index = codes.facet_columns.index(_MEASUREMENT_METHOD_COLUMN)
    low = _flat(stats[f"facet{index}_min"])
    high = _flat(stats[f"facet{index}_max"])
    return array_kernel("if_else", _estimated_methods(codes).take(low), low, high)


def _first_failing(
    rows: _Rows, failing: pa.Array, representative: pa.Array, stage: _Stage
) -> pa.Array:
    """The failing groups the row engine can reach first. At the first stage groups come in
    order of their first frame row, so that is the failing group whose first row is least. At
    a later stage they come in `_cell_sort_key` order of the previous
    output's rows. Compare the role and `time_period` cells before `value`. Return
    every failing group tied for the smallest key among their earliest rows."""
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


def _totals(
    values: pa.Array,
    groups: pa.Array,
    count: int,
    *,
    sizes: pa.Array,
    representative: pa.Array,
) -> tuple[pa.Array, pa.Array | None]:
    """Each group's total, `summed_total` of its values: Arrow's add from `0` for one
    or two, and `math.fsum` for three or more (`_python_sums`). Returns the totals and, where
    a value is null, which groups have one, whose totals are then null: no sum adds them."""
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
        # A pair adds alike in either order, so the rows' order within a group is free.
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


def _value_texts(values: pa.Array) -> pa.Array:
    """`str` of each value, the text `_cell_sort_key` orders a value by."""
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
    """`summed_total` of each run of `sizes` consecutive values of `ordered`, a run
    with a null summed as NaN. Values are read in batches of whole runs, so a batch's
    Python floats are all the sums have at once."""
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
    """One row per distinct `key` cell of the table of `columns`, with `aggregations`, in `key`
    order when `ordered`, else in no stated order."""
    grouped = (
        pa.table(dict(columns)).group_by(key, use_threads=False).aggregate(list(aggregations))  # ty: ignore[invalid-argument-type]  # pyarrow-stubs narrow the aggregation name to literals
    )
    return grouped.sort_by(key) if ordered else grouped


def _refuse_through_row_engine(
    codes: _Codes, rows: _Rows, positions: pa.Array, stage: _Stage
) -> NoReturn:
    """Raise what `groupby_sum` raises over the rows at `positions`, rebuilt as the stage's
    input rows, in the row engine's order of them. Each has no group's violation that
    precedes the one these rows have, so the row engine refuses as it refuses the whole
    table. Should it refuse nothing, every row of the stage is refused through it instead."""
    _row_engine(codes, rows, positions, stage)
    _LOGGER.error(
        "groupby_codes: the row engine accepted the rows the %r stage refused; refusing "
        "the whole stage through it",
        stage.axis,
    )
    _row_engine(codes, rows, _positions(len(rows)), stage)
    raise AssertionError(f"the row engine accepted every row of the {stage.axis!r} stage")


def _row_engine(codes: _Codes, rows: _Rows, positions: pa.Array, stage: _Stage) -> None:
    table = _stage_rows(codes, rows, positions, stage)
    groupby_sum(
        table,
        axis=stage.axis,
        classification=classify_columns(stage.columns),
        summable_axes=stage.summable_axes,
        missing_declared_as_zero=stage.reads_zero,
        expected_population=stage.population,
    )


def _stage_rows(codes: _Codes, rows: _Rows, positions: pa.Array, stage: _Stage) -> Table:
    """The stage's input rows at `positions` as `reshape.Table` rows, cells as `Frame.rows`
    gives them, in frame order at the first stage and in `_cell_sort_key` order after it."""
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
        built.sort(key=lambda row: tuple(_cell_sort_key(cell) for cell in row))
    return Table(columns=stage.columns, rows=tuple(built))


def _method_cells(codes: _Codes, rows: _Rows) -> pa.Array:
    index = codes.facet_columns.index(_MEASUREMENT_METHOD_COLUMN)
    method = rows.facets[index]
    methods = pa.array(codes.methods, pa.string())
    if method is None:
        return codes.columns[_MEASUREMENT_METHOD_COLUMN].take(rows.origin)
    return methods.take(method)


def _attribute_cells(codes: _Codes, rows: _Rows, column: str) -> pa.Array:
    ranks = rows.attributes[codes.attribute_columns.index(column)]
    if ranks is None:
        return codes.columns[column].take(rows.origin)
    return codes.columns[column].cells.take(ranks)


def _frame_cells(codes: _Codes, rows: _Rows, columns: Sequence[str]) -> pa.Table:
    """The cells of `rows` in `columns`, frame or decoded columns: each total as a `float64`
    `value`, each group's method, and every other cell read back from its column's codes."""
    cells: dict[str, pa.Array] = {}
    for column in columns:
        if column == _VALUE_COLUMN:
            cells[column] = rows.value.cast(pa.float64())
        elif column in codes.decoded_columns:
            cells[column] = _decoded_cells(codes, column, rows.stat_var)
        elif column == _MEASUREMENT_METHOD_COLUMN:
            cells[column] = _method_cells(codes, rows)
        elif column in codes.attribute_columns:
            cells[column] = _attribute_cells(codes, rows, column)
        else:
            cells[column] = codes.columns[column].take(rows.origin)
    return pa.table(cells)


def _output_table(codes: _Codes, rows: _Rows, *, columns: tuple[str, ...]) -> pa.Table:
    output = _frame_cells(codes, rows, columns)
    decoded = [column for column in columns if column in codes.decoded_columns]
    # One output row per group, a group being one cell of each varying grain column and of the
    # decoded columns. Once those are sorted on, no two rows tie and `value` orders nothing.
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
        elif column == _VALUE_COLUMN:
            if unkeyed:
                sort_keys[name] = _value_texts(rows.value)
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


def _decoded_cells(codes: _Codes, column: str, stat_var: pa.Array) -> pa.Array:
    """The `column` cells of rows whose `StatVar` codes are `stat_var`."""
    cells = pa.array(
        [_decoded(codes, column, code) for code in range(len(codes.stat_vars))], pa.string()
    )
    return cells.take(stat_var)
