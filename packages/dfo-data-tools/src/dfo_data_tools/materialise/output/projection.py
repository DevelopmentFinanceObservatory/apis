"""The column layout of long output, applied at the writer boundary.

Reshape and frames keep the grammar's column names, so content versions do not depend on the layout.
`status` is dropped. An empty name or kind beside a non-empty entity counts as unavailable, except
`measurementMethod_label`, since many methods have no name apart from the dcid.
"""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Literal

from dfo_frame_grammar import TIME_PERIOD_COLUMN, DeflationBasis, parse_time_period
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest

from dfo_data_tools.indexes.code_index.model.types import ANY_AXIS, PartyRow
from dfo_data_tools.materialise.output.reshape import Table, TableLike
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_FIELDS,
    is_party_role,
    is_whole_total,
    period_year,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

type Row = tuple[object, ...]
type Names = Mapping[str, str]
type PriceBasis = Literal["current", "constant"]
type Cell = Callable[[Row, NodeReads], object]
type Unavailable = Callable[[Row, NodeReads], bool]

_STAT_VAR_COLUMN = "stat_var"
_STATUS_COLUMN = "status"
_UNIT_COLUMN = "unit"
_AXIS_SOURCE_PREFIX = f"{_STAT_VAR_COLUMN}_"
_LABEL_SUFFIX = "_label"

_ENRICHMENT_FIELD_ORDER = ("iso2", "iso3", "type")
KIND_SUFFIX = "_kind"
TOTAL_CELL = "total"
WHOLE_TOTAL_CELL = "whole total"
RESIDUAL_CELL = "unallocated"
RECIPIENT_PARTY_CELL = "country or organisation"
"""No class tells official recipients apart."""

_YEAR_GRAIN = "year"

_TOTAL_CELLS = frozenset({TOTAL_CELL, WHOLE_TOTAL_CELL})
_METHOD_COLUMN = "measurementMethod"

_CURRENCY_DCID_PREFIX = "Currency"


def long_layout_default_enrichments(entity_columns: Sequence[str]) -> tuple[str, ...]:
    columns: list[str] = []
    for entity in entity_columns:
        columns.append(f"{entity}{_LABEL_SUFFIX}")
        if is_party_role(entity):
            columns.append(f"{entity}{KIND_SUFFIX}")
    return tuple(columns)


def long_layout_written_tokens(
    entity_columns: Sequence[str], *, table_columns: Collection[str]
) -> dict[str, str]:
    """`options.columns` tokens long output already writes, mapped to their roles.

    The render drops them and the options document flags them, so both read this one rule.
    """
    tokens: dict[str, str] = {}
    for role in entity_columns:
        suffixes = (_LABEL_SUFFIX,)
        if is_party_role(role):
            suffixes += (KIND_SUFFIX, *(f"_{field}" for field in PARTY_FIELDS))
        for suffix in suffixes:
            if (token := f"{role}{suffix}") not in table_columns:
                tokens[token] = role
    return tokens


def long_kind_cell(
    ref: object,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
    period: object,
    provenance: object,
) -> str | None:
    """The `<role>_kind` cell of a long-layout row.

    `None` for an unlisted or non-text ref, and for a party whose kind differs between the datasets
    read. A row with no `provenance` reads every dataset that publishes the party on the axis.
    """
    party = parties.get(ref) if isinstance(ref, str) else None
    if party is None:
        return None
    dataset = provenance if isinstance(provenance, str) else None
    axis = role_key_axis(role)
    kind = party.kind_over(
        ANY_AXIS if axis is None else axis, () if dataset is None else (dataset,)
    )
    if kind is None:
        return None
    if kind == "total":
        whole = is_whole_total(party, year=period_year(period), provenance=dataset)
        return WHOLE_TOTAL_CELL if whole else TOTAL_CELL
    if kind == "residual":
        return RESIDUAL_CELL
    party_class = party.class_of(kind)
    if party_class == "private" or role_key_axis(role) == "origin":
        return party_class
    return RECIPIENT_PARTY_CELL


def period_grain(periods: Iterable[object]) -> str | None:
    """`None` unless every period is a point of one grain. Read over the whole frame before any row."""
    grains: set[str] = set()
    for cell in periods:
        if not isinstance(cell, str) or not cell:
            return None
        period = parse_time_period(cell)
        if period.start != period.end:
            return None
        grains.add(period.grain)
    return grains.pop() if len(grains) == 1 else None


def period_cell(grain: str | None, cell: object) -> object:
    """A year point is an `int` so that spreadsheets and Parquet read a number."""
    if grain == _YEAR_GRAIN and isinstance(cell, str) and len(cell) == 4 and cell.isdigit():
        return int(cell)
    return cell


def totals_axes(identity: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
    """The flow axes whose total rows long output keeps apart, with the entities bound on each.

    A role bound to one entity asks for it, total included, so it never makes a total row. Keys
    compare by axis, as identities keep the caller's spelling.
    """
    open_roles = identity.get("open_roles")
    entities = identity.get("entities")
    axes: dict[str, tuple[str, ...]] = {}
    if isinstance(entities, Mapping):
        for role, bound in entities.items():
            axis = role_key_axis(str(role))
            if axis is not None and isinstance(bound, list | tuple) and len(bound) > 1:
                axes[axis] = tuple(str(entity) for entity in bound)
    if isinstance(open_roles, Sequence):
        for role in open_roles:
            if (axis := role_key_axis(str(role))) is not None:
                axes[axis] = ()
    return axes


def totals_roles(identity: Mapping[str, object], entity_columns: Sequence[str]) -> tuple[str, ...]:
    axes = totals_axes(identity)
    return tuple(
        entity
        for entity in entity_columns
        if is_party_role(entity) and role_key_axis(entity) in axes
    )


def split_totals(table: Table, *, roles: Sequence[str]) -> tuple[Table, Table]:
    """Splits a long table into the rows without and with a total in any of `roles`."""
    positions = [
        list(table.columns).index(column)
        for role in roles
        if (column := f"{role}{KIND_SUFFIX}") in table.columns
    ]
    if not positions:
        return table, Table(columns=table.columns, rows=())
    parties: list[Row] = []
    totals: list[Row] = []
    for row in table.rows:
        (totals if any(row[at] in _TOTAL_CELLS for at in positions) else parties).append(row)
    return Table(columns=table.columns, rows=tuple(parties)), Table(
        columns=table.columns, rows=tuple(totals)
    )


def axis_source_column(code_system: str) -> str:
    return f"{_AXIS_SOURCE_PREFIX}{code_system}"


@dataclass(frozen=True)
class NodeReads:
    names: Names
    parties: Mapping[str, PartyRow]


@dataclass(frozen=True)
class UnitParts:
    """`currency` is `None` for a non-currency unit. `deflated_by` is `None` unless known."""

    unit: str
    currency: str | None
    price_basis: PriceBasis | None
    base_year: int | None
    chained: bool = False
    deflated_by: DeflationBasis | None = None


@dataclass(frozen=True)
class NativeCurrency:
    """`prices` is `None` when the unit node states none."""

    currency: str
    prices: PriceBasis | None = None
    base_year: int | None = None
    chained: bool = False


def split_unit(
    cell: object,
    *,
    currency_of: Callable[[str], NativeCurrency | None],
    native_price_basis: PriceBasis | None,
) -> UnitParts | None:
    """The unit columns of one `unit` cell, `None` for an empty cell.

    A native unit that states no prices takes `native_price_basis`. A composed cell is no single
    currency.
    """
    if isinstance(cell, ComposedUnit):
        return UnitParts(
            unit=unit_cell_text(cell),
            currency=None,
            price_basis=None,
            base_year=None,
        )
    if isinstance(cell, UnitRequest):
        return UnitParts(
            unit=f"{_CURRENCY_DCID_PREFIX}{cell.currency}",
            currency=cell.currency,
            price_basis="constant" if cell.prices == "constant" else "current",
            base_year=cell.base_year,
            deflated_by=cell.deflation_basis if cell.prices == "constant" else None,
        )
    if not isinstance(cell, str) or not cell:
        return None
    native = currency_of(cell)
    if native is None:
        return UnitParts(unit=cell, currency=None, price_basis=None, base_year=None)
    if native.prices is not None:
        return UnitParts(
            unit=cell,
            currency=native.currency,
            price_basis=native.prices,
            base_year=native.base_year,
            chained=native.chained,
        )
    return UnitParts(
        unit=cell, currency=native.currency, price_basis=native_price_basis, base_year=None
    )


@dataclass(frozen=True)
class UnitNaming:
    currency_of: Callable[[str], NativeCurrency | None]
    native_price_basis: Callable[[object], PriceBasis | None]
    label: Callable[[UnitParts, str | None], str | None]


@dataclass(frozen=True)
class ProjectedTable:
    """A column with no unavailable cells is absent from `unavailable`."""

    table: Table
    unavailable: Mapping[str, int]


@dataclass(frozen=True)
class LongProjection:
    """One output layout: each column is filled by the matching entry of `cells`."""

    source_columns: tuple[str, ...]
    columns: tuple[str, ...]
    cells: tuple[Cell, ...]
    unavailable: tuple[tuple[str, Unavailable], ...]
    named_positions: tuple[int, ...]
    renamed: Mapping[str, str]

    def refs_to_name(self, table: TableLike) -> tuple[str, ...]:
        refs: dict[str, None] = {}
        for row in table.rows:
            for position in self.named_positions:
                cell = row[position]
                if isinstance(cell, str) and cell:
                    refs[cell] = None
        return tuple(refs)

    def apply(
        self, table: TableLike, *, names: Names, parties: Mapping[str, PartyRow]
    ) -> ProjectedTable:
        """Raises `MaterialisationUsageError` when the table's columns are not those planned for."""
        if tuple(table.columns) != self.source_columns:
            raise MaterialisationUsageError(
                f"a long projection planned for columns {self.source_columns!r} was applied to "
                f"a table with columns {tuple(table.columns)!r}"
            )
        source_rows = table.rows
        cells = self.cells
        reads = NodeReads(names=names, parties=parties)
        rows = tuple(tuple(cell(row, reads) for cell in cells) for row in source_rows)
        counts: Counter[str] = Counter()
        for column, is_unavailable in self.unavailable:
            missing = sum(1 for row in source_rows if is_unavailable(row, reads))
            if missing:
                counts[column] = missing
        return ProjectedTable(table=Table(columns=self.columns, rows=rows), unavailable=counts)


def plan_long_projection(
    source_columns: Sequence[str],
    *,
    entity_columns: Sequence[str],
    axis_labels: Mapping[str, Mapping[str, str]],
    unit_naming: UnitNaming,
    grain: str | None,
) -> LongProjection:
    """The canonical layout for a long table.

    A decoded cell is a code dcid, or a label in a version summed before decoding cells to dcids; a
    label several codes share leaves the code cell empty and counted unavailable.
    """
    source = tuple(source_columns)
    position = {name: index for index, name in enumerate(source)}
    columns: list[str] = []
    cells: list[Cell] = []
    unavailable: list[tuple[str, Unavailable]] = []
    named: list[int] = []
    used: set[str] = {_STATUS_COLUMN}
    renamed: dict[str, str] = {}

    def add(name: str, cell: Cell, missing: Unavailable | None = None) -> None:
        columns.append(name)
        cells.append(cell)
        if missing is not None:
            unavailable.append((name, missing))

    def take(name: str) -> None:
        at = itemgetter(position[name])
        add(name, lambda row, _reads: at(row))
        used.add(name)

    def take_named(name: str) -> None:
        take(name)
        at = position[name]
        named.append(at)
        add(
            f"{name}{_LABEL_SUFFIX}",
            lambda row, reads: _name_of(row[at], reads.names),
            lambda row, reads: _name_missing(row[at], reads.names),
        )

    def add_kind(entity: str) -> None:
        at = position[entity]
        period_at = position.get(TIME_PERIOD_COLUMN)
        provenance_at = position.get(PROVENANCE_COLUMN)
        # Memoised, as a frame repeats each party, year and provenance.
        memo: dict[tuple[str, int | None, str | None], str | None] = {}
        read_from: list[Mapping[str, PartyRow]] = []

        def kind(row: Row, reads: NodeReads) -> str | None:
            if not read_from or read_from[0] is not reads.parties:
                memo.clear()
                read_from[:] = [reads.parties]
            ref = row[at]
            if not isinstance(ref, str):
                return None
            year = None if period_at is None else period_year(row[period_at])
            cell = None if provenance_at is None else row[provenance_at]
            provenance = cell if isinstance(cell, str) else None
            key = (ref, year, provenance)
            if key not in memo:
                memo[key] = long_kind_cell(
                    ref,
                    role=entity,
                    parties=reads.parties,
                    period=year,
                    provenance=provenance,
                )
            return memo[key]

        def missing(row: Row, reads: NodeReads) -> bool:
            cell = row[at]
            return isinstance(cell, str) and cell != "" and kind(row, reads) is None

        add(f"{entity}{KIND_SUFFIX}", kind, missing)

    def take_method() -> None:
        take(_METHOD_COLUMN)
        at = position[_METHOD_COLUMN]
        named.append(at)
        add(
            f"{_METHOD_COLUMN}{_LABEL_SUFFIX}",
            lambda row, reads: _method_name(row[at], reads.names),
        )

    decodes_axes = any(axis_source_column(code_system) in position for code_system in axis_labels)
    if _STAT_VAR_COLUMN in position:
        if decodes_axes:
            take(_STAT_VAR_COLUMN)
        else:
            take_named(_STAT_VAR_COLUMN)

    for entity in entity_columns:
        if entity in position:
            take_named(entity)
        if entity in position and is_party_role(entity):
            add_kind(entity)
        for field in _ENRICHMENT_FIELD_ORDER:
            if f"{entity}_{field}" in position:
                take(f"{entity}_{field}")

    for code_system in sorted(axis_labels):
        source_column = axis_source_column(code_system)
        if source_column not in position:
            continue
        code_at = itemgetter(position[source_column])
        labels = axis_labels[code_system]
        by_label, shared = _codes_by_label(labels)
        add(
            code_system,
            lambda row, _reads, code_at=code_at, labels=labels, by_label=by_label: _axis_code(
                code_at(row), labels, by_label
            ),
            lambda row, _reads, code_at=code_at, labels=labels, shared=shared: (
                code_at(row) in shared and code_at(row) not in labels
            ),
        )
        add(
            f"{code_system}{_LABEL_SUFFIX}",
            lambda row, _reads, code_at=code_at, labels=labels: _axis_label(code_at(row), labels),
        )
        used.add(source_column)
        renamed[source_column] = f"{code_system}{_LABEL_SUFFIX}"

    if TIME_PERIOD_COLUMN in position:
        period_at = position[TIME_PERIOD_COLUMN]
        add(TIME_PERIOD_COLUMN, lambda row, _reads: period_cell(grain, row[period_at]))
        used.add(TIME_PERIOD_COLUMN)
    if "value" in position:
        take("value")

    if _UNIT_COLUMN in position:
        _add_unit_columns(
            add,
            unit_at=position[_UNIT_COLUMN],
            stat_var_at=position.get(_STAT_VAR_COLUMN),
            naming=unit_naming,
        )
        named.append(position[_UNIT_COLUMN])
        used.add(_UNIT_COLUMN)

    if _METHOD_COLUMN in position:
        take_method()
    if PROVENANCE_COLUMN in position:
        take_named(PROVENANCE_COLUMN)

    for name in source:
        if name not in used:
            take(name)

    return LongProjection(
        source_columns=source,
        columns=tuple(columns),
        cells=tuple(cells),
        unavailable=tuple(unavailable),
        named_positions=tuple(dict.fromkeys(named)),
        renamed=renamed,
    )


def _add_unit_columns(
    add: Callable[[str, Cell, Unavailable | None], None],
    *,
    unit_at: int,
    stat_var_at: int | None,
    naming: UnitNaming,
) -> None:
    """Splits and labels repeat across rows, so both are memoised."""

    @functools.cache
    def split(cell: object, price_basis: PriceBasis | None) -> UnitParts | None:
        return split_unit(cell, currency_of=naming.currency_of, native_price_basis=price_basis)

    @functools.cache
    def label(parts: UnitParts, name: str | None) -> str | None:
        return naming.label(parts, name)

    def parts_of(row: Row) -> UnitParts | None:
        price_basis = (
            naming.native_price_basis(row[stat_var_at]) if stat_var_at is not None else None
        )
        return split(row[unit_at], price_basis)

    def label_of(row: Row, reads: NodeReads) -> str | None:
        parts = parts_of(row)
        if parts is None:
            return None
        return label(parts, reads.names.get(parts.unit))

    def part(field: str) -> Cell:
        def cell(row: Row, _reads: NodeReads) -> object:
            parts = parts_of(row)
            return getattr(parts, field) if parts is not None else None

        return cell

    add(_UNIT_COLUMN, part("unit"), None)
    add(
        f"{_UNIT_COLUMN}{_LABEL_SUFFIX}",
        label_of,
        lambda row, reads: parts_of(row) is not None and label_of(row, reads) is None,
    )
    add("currency", part("currency"), None)
    add("price_basis", part("price_basis"), None)
    add("base_year", part("base_year"), None)


def _name_of(cell: object, names: Names) -> str | None:
    return names.get(cell) if isinstance(cell, str) else None


def _method_name(cell: object, names: Names) -> str | None:
    name = _name_of(cell, names)
    return name if name != cell else None


def _name_missing(cell: object, names: Mapping[str, object]) -> bool:
    return isinstance(cell, str) and cell != "" and cell not in names


def _codes_by_label(labels: Mapping[str, str]) -> tuple[dict[str, str], frozenset[str]]:
    by_label: dict[str, str] = {}
    shared: set[str] = set()
    for dcid, label in labels.items():
        if label in by_label:
            shared.add(label)
        by_label[label] = dcid
    for label in shared:
        del by_label[label]
    return by_label, frozenset(shared)


def _axis_code(cell: object, labels: Mapping[str, str], by_label: Mapping[str, str]) -> str | None:
    """`None` for a shared label, a declared absence or an empty cell."""
    if not isinstance(cell, str):
        return None
    return cell if cell in labels else by_label.get(cell)


def _axis_label(cell: object, labels: Mapping[str, str]) -> object:
    """A declared absence's reading and an empty cell pass through."""
    return labels.get(cell, cell) if isinstance(cell, str) else cell


def long_output_selection(
    select: Sequence[str] | None, *, axis_columns: Sequence[str]
) -> tuple[str, ...] | None:
    """A selection naming no decoded column keeps them all, as they describe `stat_var`, always
    kept.
    """
    if select is None:
        return None
    if any(column in select for column in axis_columns):
        return tuple(select)
    return (*select, *axis_columns)
