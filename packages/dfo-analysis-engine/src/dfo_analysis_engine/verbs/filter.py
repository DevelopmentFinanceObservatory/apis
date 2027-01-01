"""The `filter` engine: keeps the rows of a frame that satisfy every predicate.

Each mask reproduces the Python comparison it stands for, and a null matches no `category_match`.
Predicate kinds and operands are validated before any row is read, so a mistyped predicate cannot
look like one that matched nothing. Filter preserves values, so it checks no unit or facet.

A `category_match` on a party's class or type leaves out the same totals as an `aggregate` by it, so
the kept rows sum to that aggregate's line.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    distinct,
    frame_from_columns,
    reported,
)
from dfo_analysis_engine.kernel.common import (
    BREAKDOWN_PREFIX,
    FACT_WHEN_SET,
    NOT_A_FACT,
    Exclusions,
    KeyPairs,
    Units,
    record_counted_exclusion,
    record_exclusion,
    role_columns,
    smallest_distinct,
    with_gaps,
)
from dfo_analysis_engine.kernel.party_totals import PartyMembers, totals_left_out
from dfo_analysis_engine.verbs.side_read import SideRead, same_names
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    TYPE_WORDS,
    UNTYPED,
    described_role,
    kind_column,
    levels_of,
    types_in,
)
from dfo_analysis_engine.vocabulary.time_grain import is_interval

if TYPE_CHECKING:
    from dfo_analysis_engine.spec.op_spec import Predicate


class FilterUnknownColumnError(Exception):
    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"predicates name unknown column(s): {self.columns!r}")


class FilterPredicateTypeMismatchError(Exception):
    """The column exists but its cell type does not take this predicate kind."""

    def __init__(self, *, column: str, predicate_kind: str, actual_type: str) -> None:
        self.column = column
        self.predicate_kind = predicate_kind
        self.actual_type = actual_type
        super().__init__(
            f"predicate kind {predicate_kind!r} does not match column {column!r}'s own "
            f"declared cell type ({actual_type})"
        )


class FilterPredicateValueTypeMismatchError(Exception):
    """The column takes this kind, but `value` has the wrong type for it."""

    def __init__(self, *, column: str, actual_type: str, expected_type: str) -> None:
        self.column = column
        self.actual_type = actual_type
        self.expected_type = expected_type
        super().__init__(
            f"an ordered_threshold predicate's value on column {column!r} must be "
            f"{expected_type}, not {actual_type}"
        )


@dataclass(frozen=True, kw_only=True)
class UnmatchedBreakdownValues:
    """A `category_match` that matched nothing on a populated `stat_var_<axis>` column, such as a
    code given where a summable groupby gives labels.
    """

    column: str
    values: tuple[str, ...]
    labels: tuple[str, ...]
    labels_truncated: bool


class FilterPlaceLevelUnknownError(Exception):
    def __init__(self, *, column: str) -> None:
        self.column = column
        super().__init__(
            f"strict place-level predicate on {column!r} cannot classify every entity; "
            "request or retain its type enrichment"
        )


class FilterValuesAbsentError(Exception):
    """`values` are classes or types no row has. `held` are those rows have."""

    def __init__(self, *, column: str, values: Sequence[str], held: Sequence[str]) -> None:
        self.column = column
        self.values = tuple(values)
        self.held = tuple(held)
        super().__init__(f"no row of {column!r} has any of {self.values!r}")


class FilterUnitConversionUnsupportedError(Exception):
    """A `category_match` on `unit` where cells include a unit object, which a string would silently
    never match.
    """

    def __init__(self, *, column: str, predicate_kind: str, actual_type: str) -> None:
        self.column = column
        self.predicate_kind = predicate_kind
        self.actual_type = actual_type
        super().__init__(
            f"predicate kind {predicate_kind!r} on column {column!r} cannot match: this "
            f"frame's own unit cells carry a {actual_type} object, not a plain string"
        )


@dataclass(frozen=True, kw_only=True)
class FilterRowSummary:
    row_key: tuple[tuple[str, str], ...]
    value: float
    unit: UnitCell | None


@dataclass(frozen=True, kw_only=True)
class FilterResult:
    """What `call_verb` needs of a `filter`."""

    frame: Frame
    total_row_count: int
    kept_row_count: int
    dropped_row_count: int
    kept_row_summaries: tuple[FilterRowSummary, ...]
    exclusions: Exclusions = field(default_factory=Exclusions)
    units: tuple[UnitCell | None, ...] = ()
    unmatched_breakdown_values: tuple[UnmatchedBreakdownValues, ...] = field(
        default=(), metadata={FACT_WHEN_SET: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    keys_of_unknown_level: tuple[KeyPairs, ...] = field(
        default=(), repr=False, metadata={NOT_A_FACT: True}
    )
    keys_of_unknown_class: tuple[KeyPairs, ...] = field(
        default=(), repr=False, metadata={NOT_A_FACT: True}
    )
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})


def _predicate_columns(predicates: Sequence[Predicate]) -> tuple[str, ...]:
    return tuple(predicate.column for predicate in predicates)


_THRESHOLD_KERNELS = {
    "gt": "greater",
    "gte": "greater_equal",
    "lt": "less",
    "lte": "less_equal",
    "eq": "equal",
    "ne": "not_equal",
}


def _declared_cell_type(column: str) -> str:
    if column == VALUE_COLUMN:
        return "float"
    if column == STATUS_COLUMN:
        return "NoneType"
    if column == UNIT_COLUMN:
        return "str | UnitRequest | ComposedUnit | None"
    if column in FACET_IDENTITY_COLUMNS or column == REPORTING_ORGANISATION_COLUMN:
        return "str | None"
    if column == TIME_PERIOD_COLUMN:
        return "ordered_str"
    return "str"


def _predicate_kind_matches_column_type(*, column: str, kind: str) -> bool:
    """For `unit` this is necessary but not sufficient, as its cells are checked too."""
    if column == STATUS_COLUMN:
        return False
    if kind == "ordered_threshold":
        return column in (VALUE_COLUMN, TIME_PERIOD_COLUMN)
    if kind == "place_level":
        return _declared_cell_type(column) == "str"
    return column != VALUE_COLUMN


def _unit_object_types(table: pa.Table) -> str | None:
    """The unit object types in `table`'s `unit` cells, `None` when every cell is a ref or null."""
    column = table.column(UNIT_COLUMN).combine_chunks()
    is_request = array_kernel("is_valid", array_kernel("struct_field", column, "request"))
    is_object = array_kernel(
        "and",
        array_kernel("is_valid", column),
        array_kernel("is_null", array_kernel("struct_field", column, "ref")),
    )
    is_composed = array_kernel("and_not", is_object, is_request)
    held = [
        name
        for name, mask in (("UnitRequest", is_request), ("ComposedUnit", is_composed))
        if scalar_kernel("any", mask).as_py()
    ]
    return " | ".join(held) or None


def _validate_predicate_types(
    predicates: Sequence[Predicate], frame: Frame, *, span: str | None
) -> None:
    """Check every predicate against its column's cell type before any row is read.

    A `time_period` operand must be a point, and a frame of one span (`span`) takes no threshold on
    it: `"2018/2022"` compares as a string, so `gte` would drop 2018 and keep later years.
    """
    unit_checked = False
    for predicate in predicates:
        if (
            span is not None
            and predicate.kind == "ordered_threshold"
            and predicate.column == TIME_PERIOD_COLUMN
        ):
            raise FilterPredicateTypeMismatchError(
                column=predicate.column, predicate_kind=predicate.kind, actual_type="interval"
            )
        if not _predicate_kind_matches_column_type(column=predicate.column, kind=predicate.kind):
            raise FilterPredicateTypeMismatchError(
                column=predicate.column,
                predicate_kind=predicate.kind,
                actual_type=_declared_cell_type(predicate.column),
            )
        if predicate.kind == "ordered_threshold":
            operand_type = "str" if isinstance(predicate.value, str) else "float"
            expected_type = "str" if predicate.column == TIME_PERIOD_COLUMN else "float"
            if operand_type != expected_type:
                raise FilterPredicateValueTypeMismatchError(
                    column=predicate.column,
                    actual_type=operand_type,
                    expected_type=expected_type,
                )
            if isinstance(predicate.value, str) and is_interval(predicate.value):
                raise FilterPredicateValueTypeMismatchError(
                    column=predicate.column, actual_type="interval", expected_type="point"
                )
        if predicate.column == UNIT_COLUMN and predicate.kind == "category_match":
            unit_object_types = None if unit_checked else _unit_object_types(frame.table)
            unit_checked = True
            if unit_object_types is not None:
                raise FilterUnitConversionUnsupportedError(
                    column=UNIT_COLUMN,
                    predicate_kind=predicate.kind,
                    actual_type=unit_object_types,
                )


def unmatched_breakdown_values(
    predicates: Sequence[Predicate], frame: Frame
) -> tuple[UnmatchedBreakdownValues, ...]:
    """Tells a code given for a label apart from a value the data lacks."""
    unmatched: list[UnmatchedBreakdownValues] = []
    for predicate in predicates:
        if predicate.kind != "category_match" or not predicate.column.startswith(BREAKDOWN_PREFIX):
            continue
        held = distinct(frame.table, predicate.column)
        if held and not set(predicate.values).intersection(held):
            labels, truncated = smallest_distinct(held)
            unmatched.append(
                UnmatchedBreakdownValues(
                    column=predicate.column,
                    values=tuple(predicate.values),
                    labels=tuple(labels),
                    labels_truncated=truncated,
                )
            )
    return tuple(unmatched)


def _predicate_mask(table: pa.Table, predicate: Predicate) -> pa.Array:
    """Whether each row satisfies `predicate`, with no nulls."""
    column = table.column(predicate.column).combine_chunks()
    if predicate.kind == "ordered_threshold":
        return array_kernel(
            _THRESHOLD_KERNELS[predicate.op], column, pa.scalar(predicate.value, type=column.type)
        )
    if predicate.kind == "place_level":
        return _level_mask(column, predicate.level)
    if predicate.column in TYPE_WORDS:
        return _type_mask(column, predicate.values)
    if predicate.column == UNIT_COLUMN:
        column = array_kernel("struct_field", column, "ref")
    return array_kernel("is_in", column, value_set=pa.array(predicate.values, type=pa.string()))


def _mask_by_cell(column: pa.Array, matches: Callable[[str], bool]) -> pa.Array:
    encoded = array_kernel("dictionary_encode", column)
    assert isinstance(encoded, pa.DictionaryArray)
    cells = cast("list[str]", encoded.dictionary.to_pylist())
    return array_kernel(
        "take", pa.array([matches(cell) for cell in cells], type=pa.bool_()), encoded.indices
    )


def _type_mask(column: pa.Array, values: Sequence[str]) -> pa.Array:
    return _mask_by_cell(
        column, lambda cell: cell in values or not types_in(cell).isdisjoint(values)
    )


def _level_mask(column: pa.Array, level: str | None) -> pa.Array:
    """A cell with no known level matches no level. `level=None` asks which cells have none."""
    return _mask_by_cell(
        column, lambda cell: not levels_of(cell) if level is None else level in levels_of(cell)
    )


def _keep_mask(table: pa.Table, predicates: Sequence[Predicate]) -> pa.Array:
    """Whether each row satisfies every predicate. Predicate order changes neither the rows kept nor
    whether a strict `place_level` refuses.
    """
    masks = [_predicate_mask(table, predicate) for predicate in predicates]
    unknown = {
        index: _level_mask(table.column(predicate.column).combine_chunks(), None)
        for index, predicate in enumerate(predicates)
        if predicate.kind == "place_level" and predicate.strict
    }
    narrowing = [
        array_kernel("or", mask, unknown[index]) if index in unknown else mask
        for index, mask in enumerate(masks)
    ]
    for index, cells_unknown in unknown.items():
        judged = cells_unknown
        for other, mask in enumerate(narrowing):
            if other != index:
                judged = array_kernel("and", judged, mask)
        if scalar_kernel("any", judged).as_py():
            raise FilterPlaceLevelUnknownError(column=predicates[index].column)
    keep = pa.repeat(pa.scalar(True), table.num_rows)
    for mask in masks:
        keep = array_kernel("and", keep, mask)
    return keep


def _unknown_keys(
    table: pa.Table, predicates: Sequence[Predicate], *, kind: str
) -> tuple[KeyPairs, ...]:
    found: dict[KeyPairs, None] = {}
    for index, predicate in enumerate(predicates):
        if predicate.kind != kind:
            continue
        role = described_role(predicate.column, columns=table.column_names)
        if role is None and kind == "category_match":
            role = predicate.column
        if role not in table.column_names:
            continue
        cells = table.column(predicate.column).combine_chunks()
        if kind == "place_level":
            unknown = _level_mask(cells, None)
        elif predicate.column in ATTRIBUTE_WORDS:
            unknown = array_kernel("and_not", _untyped(cells), _predicate_mask(table, predicate))
        else:
            continue
        for other in (*predicates[:index], *predicates[index + 1 :]):
            unknown = array_kernel("and", unknown, _predicate_mask(table, other))
        places = cast("list[str]", table.column(role).filter(unknown).unique().to_pylist())
        found.update({((role, place),): None for place in sorted(places)})
    return tuple(found)


def _untyped(cells: pa.Array) -> pa.Array:
    return array_kernel("equal", cells, pa.scalar(UNTYPED, pa.string()))


def _totals_beside(
    table: pa.Table, predicates: Sequence[Predicate], *, members: PartyMembers | None
) -> tuple[pa.Array, Exclusions]:
    """Which rows are totals that an `aggregate` by the same class or type leaves out."""
    beside = pa.repeat(pa.scalar(False), table.num_rows)
    exclusions = Exclusions()
    by_role: dict[str, list[Predicate]] = {}
    for predicate in predicates:
        role = described_role(predicate.column, columns=table.column_names)
        if predicate.column in ATTRIBUTE_WORDS and role is not None:
            by_role.setdefault(role, []).append(predicate)
    for role, apart in by_role.items():
        if members is None or kind_column(role) not in table.column_names:
            continue
        read = array_kernel("invert", beside)
        for predicate in predicates:
            if predicate not in apart:
                read = array_kernel("and", read, _predicate_mask(table, predicate))
        rows = pa.array(range(table.num_rows), type=pa.int64()).filter(read)
        left_out = totals_left_out(table.take(rows), role=role, members=members)
        found = array_kernel(
            "is_in",
            pa.array(range(table.num_rows), type=pa.int64()),
            value_set=rows.filter(left_out),
        )
        asked, stays = found, pa.repeat(pa.scalar(True), table.num_rows)
        for predicate in apart:
            cells = table.column(predicate.column).combine_chunks()
            matched = _predicate_mask(table, predicate)
            stays = array_kernel("and", stays, matched)
            matched = array_kernel("or", matched, _untyped(cells))
            asked = array_kernel("and", asked, matched)
        parties = distinct(table.filter(asked), role)
        exclusions = record_counted_exclusion(
            exclusions,
            reason="party_total",
            row_count=table.filter(asked).num_rows,
            entities={role: parties},
            parties=tuple(parties),
        )
        kept = rows.filter(array_kernel("invert", left_out))
        exclusions = with_gaps(
            exclusions,
            {role: table.filter(asked)},
            table.take(kept),
            members=members,
            stays=stays.take(kept),
        )
        beside = array_kernel("or", beside, found)
    return beside, exclusions


def _refuse_absent_values(predicates: Sequence[Predicate], frame: Frame) -> None:
    for predicate in predicates:
        if predicate.kind != "category_match" or predicate.column not in ATTRIBUTE_WORDS:
            continue
        cells = distinct(frame.table, predicate.column)
        if not cells:
            continue
        held = (
            {each for cell in cells for each in types_in(cell)}
            if predicate.column in TYPE_WORDS
            else {*cells} - {UNTYPED}
        )
        if absent := [value for value in predicate.values if value not in held.union(cells)]:
            raise FilterValuesAbsentError(column=predicate.column, values=absent, held=sorted(held))


def _key_pairs(table: pa.Table, column: str) -> list[tuple[str, str]]:
    encoded = array_kernel("dictionary_encode", table.column(column).combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    cells = cast("list[str]", encoded.dictionary.to_pylist())
    pairs = [(column, cell) for cell in cells]
    codes = cast("list[int]", encoded.indices.to_pylist())
    return [pairs[index] for index in codes]


def _kept_row_summaries(
    output: pa.Table, *, roles: Sequence[str], units: Units
) -> tuple[FilterRowSummary, ...]:
    row_keys = zip(
        *(_key_pairs(output, column) for column in (STAT_VAR_COLUMN, *roles, TIME_PERIOD_COLUMN)),
        strict=True,
    )
    values = cast("list[float]", output.column(VALUE_COLUMN).to_pylist())
    unit_per_row = [units.cells[code] for code in cast("list[int]", units.codes.to_pylist())]
    return tuple(
        FilterRowSummary(row_key=row_key, value=value, unit=unit)
        for row_key, value, unit in zip(row_keys, values, unit_per_row, strict=True)
    )


def run_filter(
    frame: Frame,
    *,
    predicates: Sequence[Predicate],
    span: str | None = None,
    members: PartyMembers | None = None,
) -> FilterResult:
    """Keep the rows of `frame` satisfying every predicate. Without `members`, no total is left out."""
    invalid = [column for column in _predicate_columns(predicates) if column not in frame.columns]
    if invalid:
        raise FilterUnknownColumnError(invalid, available=list(frame.columns))

    shown, _ = reported(frame)
    _validate_predicate_types(predicates, shown, span=span)
    _refuse_absent_values(predicates, shown)
    unmatched = unmatched_breakdown_values(predicates, shown)

    table = shown.table
    beside, exclusions = _totals_beside(table, predicates, members=members)
    asked = _keep_mask(table, predicates)
    keep = array_kernel("and_not", asked, beside)
    kept = frame.table.filter(keep)
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="predicate",
        dropped=table.filter(array_kernel("invert", asked)),
    )
    apart = table.filter(array_kernel("invert", beside))

    roles = role_columns(frame)
    output_frame, reporter_cells = reported(
        frame_from_columns(
            {column: kept.column(column) for column in frame.columns if column != STATUS_COLUMN},
            role_keys=roles,
        )
    )

    units = Units.of(output_frame.table)
    return FilterResult(
        frame=output_frame,
        total_row_count=table.num_rows,
        kept_row_count=kept.num_rows,
        dropped_row_count=table.num_rows - kept.num_rows,
        kept_row_summaries=_kept_row_summaries(output_frame.table, roles=roles, units=units),
        exclusions=exclusions,
        units=tuple(units.cells),
        unmatched_breakdown_values=unmatched,
        reporter_cells=reporter_cells,
        keys_of_unknown_level=_unknown_keys(apart, predicates, kind="place_level"),
        keys_of_unknown_class=_unknown_keys(apart, predicates, kind="category_match"),
        reads=(SideRead(slot="frame_ref", rows=output_frame.table, names=same_names(roles)),),
    )
