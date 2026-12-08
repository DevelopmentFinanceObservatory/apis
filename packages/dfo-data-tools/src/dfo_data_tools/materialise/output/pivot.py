from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.materialise.output.reshape import (
    _MAX_HOMOGENEITY_VALUES_PER_GROUP,
    _MAX_NAMED_DUPLICATE_KEYS,
    _STATUS_COLUMN,
    _VALUE_COLUMN,
    SUPPORTED_ENRICHMENTS,
    TABLE_WIDE_ENRICHMENTS,
    ColumnClassification,
    ColumnUnknownError,
    ExpectedPopulation,
    PivotNotHomogeneousError,
    PivotNotUniqueError,
    PivotOverCellCapError,
    PivotOverColumnCapError,
    Table,
    TableLike,
    _cell_sort_key,
    _fill_lookup_columns,
    classify_columns,
    groupby_sum,
    select_columns,
)
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, is_party_role
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError


def _refuse_unknown_entity_columns(
    table: TableLike, *, requests: Sequence[tuple[str, str]], caller_name: str
) -> None:
    unknown_columns = sorted(
        {entity_column for entity_column, _field in requests if entity_column not in table.columns}
    )
    if unknown_columns:
        raise MaterialisationUsageError(
            f"{caller_name}() requires every request's entity_column to be present on "
            f"the table; table columns are {table.columns!r}, got unknown "
            f"column(s) {unknown_columns!r}"
        )


def _refuse_duplicate_requests(
    requests: Sequence[tuple[str, str]], *, caller_name: str, field_noun: str
) -> None:
    seen_requests: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    for request in requests:
        if request in seen_requests:
            duplicates.append(request)
        else:
            seen_requests.add(request)
    if duplicates:
        raise MaterialisationUsageError(
            f"{caller_name}() requires distinct (entity_column, {field_noun}) requests, "
            f"got duplicate(s) {duplicates!r}"
        )


def enrich_columns(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
    parties: Mapping[str, PartyRow] | None = None,
    per_row: bool = True,
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Append `{entity_column}_{field}` columns in request order.
    Fields must be supported, entity columns must exist, and requests must
    be unique. Invalid input raises `MaterialisationUsageError` before rows
    are processed. `parties` gives party fields' cells their reading on each
    column's axis, for each row's dataset and year unless `per_row` is false
    (`_fill_lookup_columns`).
    """
    unsupported = sorted(
        {
            field_name
            for _entity_column, field_name in requests
            if field_name not in SUPPORTED_ENRICHMENTS
        }
    )
    if unsupported:
        raise MaterialisationUsageError(
            f"enrich_columns() requires fields drawn from {sorted(SUPPORTED_ENRICHMENTS)!r}, "
            f"got unsupported field(s) {unsupported!r}"
        )
    _refuse_unknown_entity_columns(table, requests=requests, caller_name="enrich_columns")
    _refuse_duplicate_requests(requests, caller_name="enrich_columns", field_noun="field")

    return _fill_lookup_columns(
        table, requests=requests, lookup=lookup, parties=parties, per_row=per_row
    )


def decode_columns(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Append `{entity_column}_{code_system}` columns in request order,
    filling them from the caller's code-index lookup. The caller chooses the
    code systems per frame. Entity columns must exist and requests must be
    unique, or `MaterialisationUsageError` is raised before row processing.

    Decode runs before groupby so a decoded `StatVar` axis survives collapse.
    The caller stores a declared-absent reading as an explicit sentinel.
    A declared code missing from the index stays absent from `lookup`, so it
    yields an empty cell and an `enrichment_unavailable` warning.
    """
    check_decode_requests(table, requests=requests)
    return _fill_lookup_columns(table, requests=requests, lookup=lookup)


def check_decode_requests(table: TableLike, *, requests: Sequence[tuple[str, str]]) -> None:
    """The refusals `decode_columns` raises before it reads a row, for a caller that fills the
    decoded columns another way. Reads `table.columns` alone.

    Raises:
        MaterialisationUsageError: A request's entity column is not on `table`, or two
            requests repeat.
    """
    _refuse_unknown_entity_columns(table, requests=requests, caller_name="decode_columns")
    _refuse_duplicate_requests(requests, caller_name="decode_columns", field_noun="code_system")


@dataclass(frozen=True)
class PivotAnalysis:
    """Analysis facts for `pivot` before cells are built. `unique` fails for
    duplicate key pairs or stringified-name collisions. Separate fields
    preserve each refusal's details and truncation status. `homogeneous`
    checks dropped non-droppable columns within each index. `width` and
    `cells` give output dimensions. `varying` lists non-key, non-value,
    non-status columns that differ inside duplicate-key groups, with their
    frame-wide distinct counts. It is empty for stringification-only collisions.
    """

    index: str
    columns: str
    unique: bool
    homogeneous: bool
    width: int
    cells: int
    varying: tuple[tuple[str, int], ...]
    duplicate_keys: tuple[tuple[object, ...], ...]
    duplicate_keys_truncated: bool
    offenders: tuple[tuple[str, object, tuple[object, ...]], ...]
    offenders_truncated: bool
    stringification_collisions: tuple[tuple[object, ...], ...]
    stringification_truncated: bool


def analyse_pivot(
    table: TableLike,
    *,
    index: str,
    columns: str,
    classification: ColumnClassification,
    value_column: str = _VALUE_COLUMN,
) -> PivotAnalysis:
    """Computes `PivotAnalysis` for a candidate `index`/`columns` pivot
    pair, assuming `index`, `columns`, and `value_column` are already
    known to be present on `table.columns`. A caller asking about a
    candidate pair already knows this. `pivot` checks it before calling
    this function, because a caller of `pivot` may not know it.

    Tracks a set of seen `(index, columns)` keys to detect duplicates,
    since this function builds no output table and does not need any pivoted cell
    values. The homogeneity, duplicate-key, and stringification-collision
    bookkeeping run in one accumulation pass, so `pivot` can raise its
    refusals from this function's output unchanged.
    `varying`'s frame-wide distinct counts run a second, narrower pass
    restricted to rows whose key repeats. The large majority of rows,
    which belong to no duplicated key, stay out of memory for this pass.
    """
    index_pos = table.columns.index(index)
    columns_pos = table.columns.index(columns)

    # Each group's value set is capped as it accumulates, so it stays
    # bounded on a column with many distinct values per group.
    homogeneity_columns = tuple(
        c
        for c in table.columns
        if c in classification.non_droppable_columns and c not in (index, columns, value_column)
    )
    homogeneity_positions = tuple(table.columns.index(c) for c in homogeneity_columns)
    homogeneity_seen: dict[str, dict[object, set]] = {c: {} for c in homogeneity_columns}
    homogeneity_value_truncated = False

    # Tracks whether an `(index, columns)` key has already been seen, to
    # detect repeats.
    seen_keys: set[tuple[object, object]] = set()
    distinct_duplicate_keys: list[tuple[object, object]] = []
    seen_duplicate_keys: set[tuple[object, object]] = set()
    duplicate_keys_truncated = False
    pivot_values: list[object] = []
    seen_pivot_values: set[object] = set()
    index_values: list[object] = []
    seen_index_values: set[object] = set()

    for row in table.rows:
        index_value = row[index_pos]
        pivot_value = row[columns_pos]
        key = (index_value, pivot_value)
        if key in seen_keys:
            if key not in seen_duplicate_keys:
                seen_duplicate_keys.add(key)
                if len(distinct_duplicate_keys) < _MAX_NAMED_DUPLICATE_KEYS:
                    distinct_duplicate_keys.append(key)
                else:
                    duplicate_keys_truncated = True
        else:
            seen_keys.add(key)
        if pivot_value not in seen_pivot_values:
            seen_pivot_values.add(pivot_value)
            pivot_values.append(pivot_value)
        if index_value not in seen_index_values:
            seen_index_values.add(index_value)
            index_values.append(index_value)
        for column, pos in zip(homogeneity_columns, homogeneity_positions, strict=True):
            values = homogeneity_seen[column].setdefault(index_value, set())
            cell = row[pos]
            if cell not in values:
                if len(values) < _MAX_HOMOGENEITY_VALUES_PER_GROUP:
                    values.add(cell)
                else:
                    homogeneity_value_truncated = True

    found_offenders: list[tuple[str, object, tuple[object, ...]]] = []
    for column in homogeneity_columns:
        for index_value in index_values:
            values = homogeneity_seen[column].get(index_value, set())
            if len(values) > 1:
                found_offenders.append(
                    (column, index_value, tuple(sorted(values, key=_cell_sort_key)))
                )
    offenders_truncated = (
        len(found_offenders) > _MAX_NAMED_DUPLICATE_KEYS or homogeneity_value_truncated
    )
    offenders = tuple(found_offenders[:_MAX_NAMED_DUPLICATE_KEYS])

    pivot_column_names = tuple(v if isinstance(v, str) else str(v) for v in pivot_values)
    raw_values_by_name: dict[str, list[object]] = {}
    for raw, name in zip(pivot_values, pivot_column_names, strict=True):
        raw_values_by_name.setdefault(name, []).append(raw)
    name_collisions: list[tuple[object, ...]] = []
    for name, raws in raw_values_by_name.items():
        collides_with_index = name == index
        if len(raws) > 1 or collides_with_index:
            name_collisions.append((index, *raws) if collides_with_index else tuple(raws))
    stringification_truncated = len(name_collisions) > _MAX_NAMED_DUPLICATE_KEYS
    stringification_collisions = tuple(name_collisions[:_MAX_NAMED_DUPLICATE_KEYS])

    unique = not distinct_duplicate_keys and not stringification_collisions

    varying: tuple[tuple[str, int], ...] = ()
    if not unique and seen_duplicate_keys:
        candidate_columns = tuple(
            c for c in table.columns if c not in (index, columns, value_column, _STATUS_COLUMN)
        )
        candidate_positions = tuple(table.columns.index(c) for c in candidate_columns)
        first_value_by_key: dict[tuple[object, object], dict[str, object]] = {}
        differing_columns: set[str] = set()
        for row in table.rows:
            key = (row[index_pos], row[columns_pos])
            if key not in seen_duplicate_keys:
                continue
            first_values = first_value_by_key.setdefault(key, {})
            for column, pos in zip(candidate_columns, candidate_positions, strict=True):
                if column in differing_columns:
                    continue
                cell = row[pos]
                if column not in first_values:
                    first_values[column] = cell
                elif first_values[column] != cell:
                    differing_columns.add(column)
        if differing_columns:
            positions_by_column = dict(zip(candidate_columns, candidate_positions, strict=True))
            distinct_sets: dict[str, set] = {c: set() for c in differing_columns}
            for row in table.rows:
                for column in differing_columns:
                    distinct_sets[column].add(row[positions_by_column[column]])
            varying = tuple(
                (c, len(distinct_sets[c])) for c in candidate_columns if c in differing_columns
            )

    return PivotAnalysis(
        index=index,
        columns=columns,
        unique=unique,
        homogeneous=not offenders,
        width=1 + len(pivot_values),
        cells=len(index_values) * (1 + len(pivot_values)),
        varying=varying,
        duplicate_keys=tuple(distinct_duplicate_keys),
        duplicate_keys_truncated=duplicate_keys_truncated,
        offenders=offenders,
        offenders_truncated=offenders_truncated,
        stringification_collisions=stringification_collisions,
        stringification_truncated=stringification_truncated,
    )


def pivot(
    table: TableLike,
    *,
    index: str,
    columns: str,
    column_cap: int,
    cell_cap: int,
    classification: ColumnClassification,
    value_column: str = _VALUE_COLUMN,
) -> Table:
    """Pivot `value_column` from rows indexed by `index` into columns from
    distinct `columns` values. The output keeps only `index` and pivoted
    columns. Select any enrichment that must survive as an index or pivot
    column. Pivoting follows column selection, so its new columns cannot be
    selected in the same plan.

    All three input columns must exist. Refusals run in order: duplicate
    keys, inhomogeneous dropped columns, width cap, cell cap, then
    stringification collisions. Output columns follow first-seen row order.
    absent `(index, columns)` pairs contain `None`.
    """
    for name in (index, columns, value_column):
        if name not in table.columns:
            raise ColumnUnknownError(f"column {name!r} is not present on this table", column=name)

    analysis = analyse_pivot(
        table,
        index=index,
        columns=columns,
        classification=classification,
        value_column=value_column,
    )

    if analysis.duplicate_keys:
        raise PivotNotUniqueError(
            f"pivot on index={index!r}, columns={columns!r} is not unique: duplicate "
            f"keys {analysis.duplicate_keys!r}"
            f"{' (truncated)' if analysis.duplicate_keys_truncated else ''}",
            duplicate_keys=analysis.duplicate_keys,
            truncated=analysis.duplicate_keys_truncated,
            varying=analysis.varying,
        )

    if analysis.offenders:
        raise PivotNotHomogeneousError(
            f"pivot on index={index!r} would merge rows that differ on column(s) it drops: "
            f"{analysis.offenders!r}{' (truncated)' if analysis.offenders_truncated else ''}",
            offenders=analysis.offenders,
            truncated=analysis.offenders_truncated,
        )

    if analysis.width > column_cap:
        raise PivotOverColumnCapError(
            f"pivot output would carry {analysis.width} columns, exceeding the format's "
            f"column cap of {column_cap}",
            count=analysis.width,
            cap=column_cap,
        )

    if analysis.cells > cell_cap:
        index_count = analysis.cells // analysis.width
        raise PivotOverCellCapError(
            f"pivot output would carry {analysis.cells} cells ({index_count} rows x "
            f"{analysis.width} columns), exceeding this deployment's cap of {cell_cap}",
            count=analysis.cells,
            cap=cell_cap,
        )

    if analysis.stringification_collisions:
        raise PivotNotUniqueError(
            f"pivot on index={index!r}, columns={columns!r} is not unique: distinct "
            f"columns values collide once stringified into the same output column name: "
            f"{analysis.stringification_collisions!r}"
            f"{' (truncated)' if analysis.stringification_truncated else ''}",
            duplicate_keys=analysis.stringification_collisions,
            truncated=analysis.stringification_truncated,
        )

    index_pos = table.columns.index(index)
    columns_pos = table.columns.index(columns)
    value_pos = table.columns.index(value_column)

    cell_by_key: dict[tuple[object, object], object] = {}
    pivot_values: list[object] = []
    seen_pivot_values: set[object] = set()
    index_values: list[object] = []
    seen_index_values: set[object] = set()
    for row in table.rows:
        index_value = row[index_pos]
        pivot_value = row[columns_pos]
        key = (index_value, pivot_value)
        if key not in cell_by_key:
            cell_by_key[key] = row[value_pos]
        if pivot_value not in seen_pivot_values:
            seen_pivot_values.add(pivot_value)
            pivot_values.append(pivot_value)
        if index_value not in seen_index_values:
            seen_index_values.add(index_value)
            index_values.append(index_value)

    pivot_column_names = tuple(v if isinstance(v, str) else str(v) for v in pivot_values)
    output_columns = (index, *pivot_column_names)
    output_rows = tuple(
        (
            index_value,
            *(cell_by_key.get((index_value, pv)) for pv in pivot_values),
        )
        for index_value in index_values
    )
    return Table(columns=output_columns, rows=output_rows)


class PivotFacts(Protocol):
    """Facts about one `(index, columns)` pair over the rows a pivot fold
    reads, known before the fold runs. `dfo_data_tools.materialise.output.profile.PivotFeasibility`
    satisfies this as-is, without this module importing it.
    """

    @property
    def duplicate_keys(self) -> bool: ...

    @property
    def homogeneous(self) -> bool: ...

    @property
    def width(self) -> int: ...

    @property
    def cells(self) -> int: ...

    @property
    def varying(self) -> tuple[tuple[str, int], ...]: ...


@dataclass(frozen=True)
class PivotChunksOutcome:
    """Exactly one of `table` and `violation` is set. The fold stores
    refusals so callers can run higher-priority checks after scanning chunks.
    """

    table: Table | None
    violation: (
        PivotNotUniqueError
        | PivotOverColumnCapError
        | PivotOverCellCapError
        | PivotNotHomogeneousError
        | None
    )


def known_pivot_cap_violation(
    known: PivotFacts | None, *, column_cap: int, cell_cap: int
) -> PivotOverColumnCapError | PivotOverCellCapError | None:
    """The cap refusal `fold_pivot_chunks` returns before its scan for the facts `known`.

    `None` when there are no facts, when they report duplicate keys or a group that is not
    homogeneous (those refusals outrank the caps and need the scan), or when the pivot fits
    both caps.
    """
    if known is None or known.duplicate_keys or not known.homogeneous:
        return None
    return _pivot_cap_violation(
        width=known.width, cells=known.cells, column_cap=column_cap, cell_cap=cell_cap
    )


def fold_pivot_chunks(
    chunks: Iterator[TableLike],
    *,
    index: str,
    columns: str,
    column_cap: int,
    cell_cap: int,
    classification: ColumnClassification,
    value_column: str = _VALUE_COLUMN,
    known: PivotFacts | None = None,
) -> PivotChunksOutcome:
    """Fold chunks in one pass into distinct output-key state. The fold keeps
    the same refusal order as `pivot` and stores violations so callers can run
    higher-priority checks after the scan. Otherwise it returns the same table
    as whole-table `pivot`.

    Rows sharing an `index` may be separated by `row_sort_key`, so the fold
    reads the full stream before building rows. Memory scales with distinct
    `(index, columns)` keys, distinct axis values, and capped homogeneity
    samples.

    `known`, when given, must describe the rows `chunks` yields, as the stored
    output profile does for a frame pivoted without a collapsing groupby. When
    it reports unique keys and homogeneous groups, the column and cell caps are
    checked against its `width` and `cells` before any key is stored, which
    keeps the refusal order. A duplicate-key refusal includes its `varying`.
    Without `known` the fold finds `varying` itself, as `analyse_pivot` does:
    it keeps each key's first row of non-key columns and the distinct values
    of every such column, so memory grows with those columns as well.
    """
    first_chunk = next(chunks, None)
    if first_chunk is None:
        raise MaterialisationUsageError("pivot_chunks() requires at least one chunk")
    table_columns = first_chunk.columns
    for name in (index, columns, value_column):
        if name not in table_columns:
            raise ColumnUnknownError(f"column {name!r} is not present on this table", column=name)

    known_violation = known_pivot_cap_violation(known, column_cap=column_cap, cell_cap=cell_cap)
    if known_violation is not None:
        return PivotChunksOutcome(table=None, violation=known_violation)

    index_pos = table_columns.index(index)
    columns_pos = table_columns.index(columns)
    value_pos = table_columns.index(value_column)

    homogeneity_columns = tuple(
        c
        for c in table_columns
        if c in classification.non_droppable_columns and c not in (index, columns, value_column)
    )
    homogeneity_positions = tuple(table_columns.index(c) for c in homogeneity_columns)
    homogeneity_seen: dict[str, dict[object, set]] = {c: {} for c in homogeneity_columns}
    homogeneity_value_truncated = False

    distinct_duplicate_keys: list[tuple[object, object]] = []
    seen_duplicate_keys: set[tuple[object, object]] = set()
    duplicate_keys_truncated = False

    # Without stored facts, `varying` comes from the duplicate groups. `distinct_by_column` also
    # canonicalises each cell, so a key's first row costs a pointer per column.
    varying_columns = (
        tuple(c for c in table_columns if c not in (index, columns, value_column, _STATUS_COLUMN))
        if known is None
        else ()
    )
    varying_positions = tuple(table_columns.index(c) for c in varying_columns)
    distinct_by_column: dict[str, dict[object, object]] = {c: {} for c in varying_columns}
    first_cells_by_key: dict[tuple[object, object], tuple[object, ...]] = {}
    differing_columns: set[str] = set()

    cell_by_key: dict[tuple[object, object], object] = {}
    pivot_values: list[object] = []
    seen_pivot_values: set[object] = set()
    index_values: list[object] = []
    seen_index_values: set[object] = set()

    for chunk in itertools.chain((first_chunk,), chunks):
        for row in chunk.rows:
            index_value = row[index_pos]
            pivot_value = row[columns_pos]
            key = (index_value, pivot_value)
            if varying_columns:
                cells = tuple(
                    distinct_by_column[column].setdefault(row[pos], row[pos])
                    for column, pos in zip(varying_columns, varying_positions, strict=True)
                )
                first_cells = first_cells_by_key.setdefault(key, cells)
                differing_columns.update(
                    column
                    for column, first, cell in zip(varying_columns, first_cells, cells, strict=True)
                    if first != cell
                )
            if key in cell_by_key:
                if key not in seen_duplicate_keys:
                    seen_duplicate_keys.add(key)
                    if len(distinct_duplicate_keys) < _MAX_NAMED_DUPLICATE_KEYS:
                        distinct_duplicate_keys.append(key)
                    else:
                        duplicate_keys_truncated = True
            else:
                cell_by_key[key] = row[value_pos]
            if pivot_value not in seen_pivot_values:
                seen_pivot_values.add(pivot_value)
                pivot_values.append(pivot_value)
            if index_value not in seen_index_values:
                seen_index_values.add(index_value)
                index_values.append(index_value)
            for column, pos in zip(homogeneity_columns, homogeneity_positions, strict=True):
                values = homogeneity_seen[column].setdefault(index_value, set())
                cell = row[pos]
                if cell not in values:
                    if len(values) < _MAX_HOMOGENEITY_VALUES_PER_GROUP:
                        values.add(cell)
                    else:
                        homogeneity_value_truncated = True

    found_offenders: list[tuple[str, object, tuple[object, ...]]] = []
    for column in homogeneity_columns:
        for index_value in index_values:
            values = homogeneity_seen[column].get(index_value, set())
            if len(values) > 1:
                found_offenders.append(
                    (column, index_value, tuple(sorted(values, key=_cell_sort_key)))
                )
    offenders_truncated = (
        len(found_offenders) > _MAX_NAMED_DUPLICATE_KEYS or homogeneity_value_truncated
    )
    offenders = tuple(found_offenders[:_MAX_NAMED_DUPLICATE_KEYS])

    pivot_column_names = tuple(v if isinstance(v, str) else str(v) for v in pivot_values)
    raw_values_by_name: dict[str, list[object]] = {}
    for raw, name in zip(pivot_values, pivot_column_names, strict=True):
        raw_values_by_name.setdefault(name, []).append(raw)
    name_collisions: list[tuple[object, ...]] = []
    for name, raws in raw_values_by_name.items():
        collides_with_index = name == index
        if len(raws) > 1 or collides_with_index:
            name_collisions.append((index, *raws) if collides_with_index else tuple(raws))
    stringification_truncated = len(name_collisions) > _MAX_NAMED_DUPLICATE_KEYS
    stringification_collisions = tuple(name_collisions[:_MAX_NAMED_DUPLICATE_KEYS])

    width = 1 + len(pivot_values)
    cells = len(index_values) * width

    violation: (
        PivotNotUniqueError
        | PivotOverColumnCapError
        | PivotOverCellCapError
        | PivotNotHomogeneousError
        | None
    ) = None

    if distinct_duplicate_keys:
        violation = PivotNotUniqueError(
            f"pivot on index={index!r}, columns={columns!r} is not unique: duplicate "
            f"keys {tuple(distinct_duplicate_keys)!r}"
            f"{' (truncated)' if duplicate_keys_truncated else ''}",
            duplicate_keys=tuple(distinct_duplicate_keys),
            truncated=duplicate_keys_truncated,
            varying=known.varying
            if known is not None
            else tuple(
                (c, len(distinct_by_column[c])) for c in varying_columns if c in differing_columns
            ),
        )
    elif offenders:
        violation = PivotNotHomogeneousError(
            f"pivot on index={index!r} would merge rows that differ on column(s) it drops: "
            f"{offenders!r}{' (truncated)' if offenders_truncated else ''}",
            offenders=offenders,
            truncated=offenders_truncated,
        )
    elif (
        cap_violation := _pivot_cap_violation(
            width=width, cells=cells, column_cap=column_cap, cell_cap=cell_cap
        )
    ) is not None:
        violation = cap_violation
    elif stringification_collisions:
        violation = PivotNotUniqueError(
            f"pivot on index={index!r}, columns={columns!r} is not unique: distinct "
            f"columns values collide once stringified into the same output column name: "
            f"{stringification_collisions!r}"
            f"{' (truncated)' if stringification_truncated else ''}",
            duplicate_keys=stringification_collisions,
            truncated=stringification_truncated,
        )

    if violation is not None:
        return PivotChunksOutcome(table=None, violation=violation)

    output_columns = (index, *pivot_column_names)
    output_rows = tuple(
        (
            index_value,
            *(cell_by_key.get((index_value, pv)) for pv in pivot_values),
        )
        for index_value in index_values
    )
    return PivotChunksOutcome(table=Table(columns=output_columns, rows=output_rows), violation=None)


def _pivot_cap_violation(
    *, width: int, cells: int, column_cap: int, cell_cap: int
) -> PivotOverColumnCapError | PivotOverCellCapError | None:
    """The column-cap refusal, else the cell-cap refusal, for a pivot of this shape."""
    if width > column_cap:
        return PivotOverColumnCapError(
            f"pivot output would carry {width} columns, exceeding the format's "
            f"column cap of {column_cap}",
            count=width,
            cap=column_cap,
        )
    if cells > cell_cap:
        return PivotOverCellCapError(
            f"pivot output would carry {cells} cells ({cells // width} rows x "
            f"{width} columns), exceeding this deployment's cap of {cell_cap}",
            count=cells,
            cap=cell_cap,
        )
    return None


def pivot_chunks(
    chunks: Iterator[TableLike],
    *,
    index: str,
    columns: str,
    column_cap: int,
    cell_cap: int,
    classification: ColumnClassification,
    value_column: str = _VALUE_COLUMN,
) -> Table:
    """`pivot`'s streaming twin: a thin, always-raising wrapper over
    `fold_pivot_chunks` (`outcome.violation`, when present, is raised
    here. Otherwise `outcome.table` is returned) -- see that function's
    docstring for the one-pass accumulation this wraps.

    A caller not needing to interleave an external, higher-precedence
    check between reading `chunks` and this function's violation
    always gets this direct, raising contract; `dfo_apis.datasets.render.reshape
    ._stream_bare_pivot` is the one caller that does, and calls
    `fold_pivot_chunks` directly instead.
    """
    outcome = fold_pivot_chunks(
        chunks,
        index=index,
        columns=columns,
        column_cap=column_cap,
        cell_cap=cell_cap,
        classification=classification,
        value_column=value_column,
    )
    if outcome.violation is not None:
        raise outcome.violation
    assert outcome.table is not None
    return outcome.table


@dataclass(frozen=True)
class DecodePlan:
    """One `decode_columns` invocation's parameters, mirroring
    `EnrichmentPlan`'s shape. `requests` is a tuple of `(entity_column,
    code_system)` pairs, in the order `decode_columns` should append their
    output columns -- `stat_var` paired with every code system this frame's
    statistical variables declare that the code index also declares. `lookup` is
    `{ref: {code_system: label_or_absent_reading}}`, built by the caller
    from the code index: see `decode_columns`'s docstring for how a
    declared-absent reading and a genuine index miss both reach this
    mapping, kept distinguishable.
    """

    requests: tuple[tuple[str, str], ...]
    lookup: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class GroupbyPlan:
    """One `groupby_sum` invocation's parameters, everything but `table`
    and `classification` -- `apply_reshapes` supplies those from its
    inputs.
    """

    axis: str
    summable_axes: frozenset[str]
    hierarchy: Mapping[object, object] = field(default_factory=dict)
    missing_declared_as_zero: bool = False
    expected_population: ExpectedPopulation | None = None


@dataclass(frozen=True)
class EnrichmentPlan:
    """One `enrich_columns` invocation's parameters. `requests` is a tuple
    of `(entity_column, field)` pairs, in the order `enrich_columns` should
    append their output columns. `parties` is the code index's rows, which give
    each row's party cells (`PARTY_FIELDS`) on its entity column's axis, for the
    dataset and year of the row, or one cell per party where the plan pivots
    (`ReshapePlan.pivot`, `pivot_party_cell`), since a pivot's index groups rows;
    `None` reads the cells from `lookup`, as for every other field.
    """

    requests: tuple[tuple[str, str], ...]
    lookup: Mapping[str, Mapping[str, str]]
    parties: Mapping[str, PartyRow] | None = None


@dataclass(frozen=True)
class ParsedColumns:
    """The result of splitting a caller's `columns` token list into a
    selection tuple and enrichment requests, per `parse_column_tokens`.
    """

    select: tuple[str, ...]
    enrichments: tuple[tuple[str, str], ...]


def parse_column_tokens(
    tokens: Sequence[str],
    *,
    table_columns: Sequence[str],
    entity_columns: Sequence[str],
    supported_fields: frozenset[str],
) -> ParsedColumns:
    """Split tokens into selected columns and enrichment requests. Exact
    table-column matches take priority. Other tokens match an entity-column
    prefix plus a supported field, since names can contain underscores. A bare
    field in `TABLE_WIDE_ENRICHMENTS` (the party fields) requests that field for every
    party role of the table (`dfo_data_tools.materialise.reads.enrichment.is_party_role`), and a qualified
    token the bare one already covers adds nothing. A party field belongs to party roles
    only, so a token qualifying a subject role with one (`observationAbout_party_kind`)
    does not parse.
    Unknown tokens raise `ColumnUnknownError` with all qualified alternatives,
    independent of field enablement. Preserve token order. Callers reject
    duplicates.
    """
    table_column_set = set(table_columns)
    select: list[str] = []
    enrichments: list[tuple[str, str]] = []
    alternatives: tuple[str, ...] | None = None
    for token in tokens:
        if token in table_column_set:
            select.append(token)
            continue

        if token in supported_fields and token in TABLE_WIDE_ENRICHMENTS:
            enrichments.extend(
                (entity_column, token)
                for entity_column in entity_columns
                if is_party_role(entity_column) and (entity_column, token) not in enrichments
            )
            continue

        matched_request: tuple[str, str] | None = None
        for entity_column in entity_columns:
            prefix = f"{entity_column}_"
            if not token.startswith(prefix):
                continue
            field_name = token[len(prefix) :]
            if field_name in supported_fields and enrichment_qualifies(entity_column, field_name):
                matched_request = (entity_column, field_name)
                break
        if matched_request is not None:
            if matched_request not in enrichments:
                enrichments.append(matched_request)
            continue

        if alternatives is None:
            alternatives = tuple(
                f"{entity_column}_{field_name}"
                for entity_column in entity_columns
                for field_name in sorted(supported_fields)
                if enrichment_qualifies(entity_column, field_name)
            )
        raise ColumnUnknownError(
            f"column {token!r} is not present on this table and does not parse as a "
            "qualified enrichment token; a token must name a column of this table or "
            "read as {entity_column}_{field}",
            column=token,
            alternatives=alternatives,
        )

    return ParsedColumns(select=tuple(select), enrichments=tuple(enrichments))


def enrichment_qualifies(entity_column: str, field_name: str) -> bool:
    """Whether `field_name` can qualify `entity_column`: every field but the party fields
    (`PARTY_FIELDS`), which qualify a party role only."""
    return field_name not in PARTY_FIELDS or is_party_role(entity_column)


@dataclass(frozen=True)
class PivotPlan:
    """One `pivot` invocation's parameters, everything but `table` and
    `classification` -- `apply_reshapes` supplies those from its
    inputs, the same way it does for `GroupbyPlan`.
    """

    index: str
    columns: str
    column_cap: int
    cell_cap: int
    value_column: str = _VALUE_COLUMN


@dataclass(frozen=True)
class ReshapePlan:
    """The closed reshape list a caller wants applied. `apply_reshapes`
    always runs the steps present here in this module's ONE fixed order --
    decode, then groupby, then column selection, then enrichment, then
    pivot -- whatever order these fields are written in below. A step left
    Skip `None`.
    """

    decode: DecodePlan | None = None
    groupby: GroupbyPlan | None = None
    select: tuple[str, ...] | None = None
    enrichment: EnrichmentPlan | None = None
    pivot: PivotPlan | None = None


def apply_reshapes(
    table: TableLike, *, plan: ReshapePlan
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Apply requested steps in fixed order: decode, groupby, select,
    enrichment, and pivot. Derive column classification once from the input
    before decoding; groupby and selection share it, so decoded columns stay
    droppable and collapsed grain columns remain protected. Content-version
    minting precedes reshape, which never changes identity.
    """
    classification = classify_columns(table.columns)
    warnings: list[MaterialisationWarning] = []
    current = Table(columns=table.columns, rows=table.rows)

    if plan.decode is not None:
        current, decode_warnings = decode_columns(
            current,
            requests=plan.decode.requests,
            lookup=plan.decode.lookup,
        )
        warnings.extend(decode_warnings)

    if plan.groupby is not None:
        current = groupby_sum(
            current,
            axis=plan.groupby.axis,
            classification=classification,
            summable_axes=plan.groupby.summable_axes,
            hierarchy=plan.groupby.hierarchy,
            missing_declared_as_zero=plan.groupby.missing_declared_as_zero,
            expected_population=plan.groupby.expected_population,
        )

    if plan.select is not None:
        current = select_columns(current, keep=plan.select, classification=classification)

    if plan.enrichment is not None:
        current, enrichment_warnings = enrich_columns(
            current,
            requests=plan.enrichment.requests,
            lookup=plan.enrichment.lookup,
            parties=plan.enrichment.parties,
            # A pivot's index and columns group rows, so a cell that varied with the period or
            # the dataset would split one party into several index rows. A party takes one cell,
            # its kind over the datasets the frame serves it from (`pivot_party_cell`).
            per_row=plan.pivot is None,
        )
        warnings.extend(enrichment_warnings)

    if plan.pivot is not None:
        current = pivot(
            current,
            index=plan.pivot.index,
            columns=plan.pivot.columns,
            column_cap=plan.pivot.column_cap,
            cell_cap=plan.pivot.cell_cap,
            classification=classification,
            value_column=plan.pivot.value_column,
        )

    return current, tuple(warnings)
