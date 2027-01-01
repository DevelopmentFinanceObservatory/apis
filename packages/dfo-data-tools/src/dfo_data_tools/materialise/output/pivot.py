from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.materialise.output.reshape import (
    MAX_HOMOGENEITY_VALUES_PER_GROUP,
    MAX_NAMED_DUPLICATE_KEYS,
    STATUS_COLUMN,
    SUPPORTED_ENRICHMENTS,
    TABLE_WIDE_ENRICHMENTS,
    VALUE_COLUMN,
    ColumnClassification,
    ColumnUnknownError,
    ExpectedPopulation,
    PivotNotHomogeneousError,
    PivotNotUniqueError,
    PivotOverCellCapError,
    PivotOverColumnCapError,
    Table,
    TableLike,
    cell_sort_key,
    classify_columns,
    fill_lookup_columns,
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


def refuse_duplicate_requests(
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
    """Raises `MaterialisationUsageError` before any row for a bad field, column or duplicate
    request.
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
    refuse_duplicate_requests(requests, caller_name="enrich_columns", field_noun="field")

    return fill_lookup_columns(
        table, requests=requests, lookup=lookup, parties=parties, per_row=per_row
    )


def decode_columns(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Append `{entity_column}_{code_system}` columns from the caller's code-index lookup.

    Runs before groupby so a decoded `StatVar` axis survives collapse. A declared code missing from
    `lookup` gives an empty cell and an `enrichment_unavailable` warning. Raises
    `MaterialisationUsageError` before any row.
    """
    check_decode_requests(table, requests=requests)
    return fill_lookup_columns(table, requests=requests, lookup=lookup)


def check_decode_requests(table: TableLike, *, requests: Sequence[tuple[str, str]]) -> None:
    """Raises:
    MaterialisationUsageError: an entity column is not on `table`, or two requests repeat.
    """
    _refuse_unknown_entity_columns(table, requests=requests, caller_name="decode_columns")
    refuse_duplicate_requests(requests, caller_name="decode_columns", field_noun="code_system")


@dataclass(frozen=True)
class PivotAnalysis:
    """`unique` fails for duplicate key pairs and for stringified name collisions."""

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
    value_column: str = VALUE_COLUMN,
) -> PivotAnalysis:
    """Assumes `index`, `columns` and `value_column` are on the table; `pivot` checks that."""
    index_pos = table.columns.index(index)
    columns_pos = table.columns.index(columns)

    # Capped as it accumulates, so memory stays bounded.
    homogeneity_columns = tuple(
        c
        for c in table.columns
        if c in classification.non_droppable_columns and c not in (index, columns, value_column)
    )
    homogeneity_positions = tuple(table.columns.index(c) for c in homogeneity_columns)
    homogeneity_seen: dict[str, dict[object, set]] = {c: {} for c in homogeneity_columns}
    homogeneity_value_truncated = False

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
                if len(distinct_duplicate_keys) < MAX_NAMED_DUPLICATE_KEYS:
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
                if len(values) < MAX_HOMOGENEITY_VALUES_PER_GROUP:
                    values.add(cell)
                else:
                    homogeneity_value_truncated = True

    found_offenders: list[tuple[str, object, tuple[object, ...]]] = []
    for column in homogeneity_columns:
        for index_value in index_values:
            values = homogeneity_seen[column].get(index_value, set())
            if len(values) > 1:
                found_offenders.append(
                    (column, index_value, tuple(sorted(values, key=cell_sort_key)))
                )
    offenders_truncated = (
        len(found_offenders) > MAX_NAMED_DUPLICATE_KEYS or homogeneity_value_truncated
    )
    offenders = tuple(found_offenders[:MAX_NAMED_DUPLICATE_KEYS])

    pivot_column_names = tuple(v if isinstance(v, str) else str(v) for v in pivot_values)
    raw_values_by_name: dict[str, list[object]] = {}
    for raw, name in zip(pivot_values, pivot_column_names, strict=True):
        raw_values_by_name.setdefault(name, []).append(raw)
    name_collisions: list[tuple[object, ...]] = []
    for name, raws in raw_values_by_name.items():
        collides_with_index = name == index
        if len(raws) > 1 or collides_with_index:
            name_collisions.append((index, *raws) if collides_with_index else tuple(raws))
    stringification_truncated = len(name_collisions) > MAX_NAMED_DUPLICATE_KEYS
    stringification_collisions = tuple(name_collisions[:MAX_NAMED_DUPLICATE_KEYS])

    unique = not distinct_duplicate_keys and not stringification_collisions

    varying: tuple[tuple[str, int], ...] = ()
    if not unique and seen_duplicate_keys:
        candidate_columns = tuple(
            c for c in table.columns if c not in (index, columns, value_column, STATUS_COLUMN)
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
    value_column: str = VALUE_COLUMN,
) -> Table:
    """Pivot `value_column` from `index` rows into one column per distinct `columns` value.

    The output has only `index` and the pivoted columns. Refusals run in order: duplicate keys,
    inhomogeneous dropped columns, width cap, cell cap, then stringification collisions.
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
    """Exactly one of `table` and `violation` is set, so callers can run higher-priority checks
    first.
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
    """`None` also when duplicate keys or inhomogeneity are known, as those outrank the caps and
    need the scan.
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
    value_column: str = VALUE_COLUMN,
    known: PivotFacts | None = None,
) -> PivotChunksOutcome:
    """One-pass `pivot` over chunks, with the same result and refusal order.

    Rows sharing an `index` may be apart in sort order, so the whole stream is read before rows are
    built. `known` must describe the rows `chunks` yields, and lets the caps refuse before any key
    is stored. Without it, memory grows with the non-key columns too.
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

    # Canonicalising through `distinct_by_column` makes a key's first row cost a pointer per column.
    varying_columns = (
        tuple(c for c in table_columns if c not in (index, columns, value_column, STATUS_COLUMN))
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
                    if len(distinct_duplicate_keys) < MAX_NAMED_DUPLICATE_KEYS:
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
                    if len(values) < MAX_HOMOGENEITY_VALUES_PER_GROUP:
                        values.add(cell)
                    else:
                        homogeneity_value_truncated = True

    found_offenders: list[tuple[str, object, tuple[object, ...]]] = []
    for column in homogeneity_columns:
        for index_value in index_values:
            values = homogeneity_seen[column].get(index_value, set())
            if len(values) > 1:
                found_offenders.append(
                    (column, index_value, tuple(sorted(values, key=cell_sort_key)))
                )
    offenders_truncated = (
        len(found_offenders) > MAX_NAMED_DUPLICATE_KEYS or homogeneity_value_truncated
    )
    offenders = tuple(found_offenders[:MAX_NAMED_DUPLICATE_KEYS])

    pivot_column_names = tuple(v if isinstance(v, str) else str(v) for v in pivot_values)
    raw_values_by_name: dict[str, list[object]] = {}
    for raw, name in zip(pivot_values, pivot_column_names, strict=True):
        raw_values_by_name.setdefault(name, []).append(raw)
    name_collisions: list[tuple[object, ...]] = []
    for name, raws in raw_values_by_name.items():
        collides_with_index = name == index
        if len(raws) > 1 or collides_with_index:
            name_collisions.append((index, *raws) if collides_with_index else tuple(raws))
    stringification_truncated = len(name_collisions) > MAX_NAMED_DUPLICATE_KEYS
    stringification_collisions = tuple(name_collisions[:MAX_NAMED_DUPLICATE_KEYS])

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
    value_column: str = VALUE_COLUMN,
) -> Table:
    """`fold_pivot_chunks`, raising its violation."""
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
    """`lookup` is `{ref: {code_system: label_or_absent_reading}}`, built from the code index."""

    requests: tuple[tuple[str, str], ...]
    lookup: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class GroupbyPlan:
    axis: str
    summable_axes: frozenset[str]
    hierarchy: Mapping[object, object] = field(default_factory=dict)
    missing_declared_as_zero: bool = False
    expected_population: ExpectedPopulation | None = None


@dataclass(frozen=True)
class EnrichmentPlan:
    """`parties` gives party cells per row, or one per party where the plan pivots. `None` reads
    them from `lookup`.
    """

    requests: tuple[tuple[str, str], ...]
    lookup: Mapping[str, Mapping[str, str]]
    parties: Mapping[str, PartyRow] | None = None


@dataclass(frozen=True)
class ParsedColumns:
    select: tuple[str, ...]
    enrichments: tuple[tuple[str, str], ...]


def parse_column_tokens(
    tokens: Sequence[str],
    *,
    table_columns: Sequence[str],
    entity_columns: Sequence[str],
    supported_fields: frozenset[str],
) -> ParsedColumns:
    """Split tokens into selected columns and enrichment requests, exact column matches first.

    A bare party field applies to every party role, and a party field never qualifies a subject
    role. Unknown tokens raise `ColumnUnknownError`. Callers reject duplicates.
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
    return field_name not in PARTY_FIELDS or is_party_role(entity_column)


@dataclass(frozen=True)
class PivotPlan:
    index: str
    columns: str
    column_cap: int
    cell_cap: int
    value_column: str = VALUE_COLUMN


@dataclass(frozen=True)
class ReshapePlan:
    """Steps run in one fixed order: decode, groupby, select, enrichment, pivot."""

    decode: DecodePlan | None = None
    groupby: GroupbyPlan | None = None
    select: tuple[str, ...] | None = None
    enrichment: EnrichmentPlan | None = None
    pivot: PivotPlan | None = None


def apply_reshapes(
    table: TableLike, *, plan: ReshapePlan
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Column classification comes from the input before decoding, so decoded columns stay
    droppable.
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
            # A pivot groups rows, so one party must take one cell, or it would split into several
            # rows.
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
