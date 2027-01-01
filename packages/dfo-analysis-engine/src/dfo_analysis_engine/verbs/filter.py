"""The `filter` engine applies row-value predicate filtering over one
frame's Arrow table, using `dfo_analysis_engine.spec.op_spec.FilterOpSpec`'s closed
predicate vocabulary (`OrderedThresholdPredicate`, `CategoryMatchPredicate`,
`PlaceLevelPredicate`), each evaluated as a mask over its column. It
keeps a row only if the row satisfies every predicate (conjunction).

Each mask reproduces the Python comparison it stands for. An
`ordered_threshold` compares a float64 `value` with a float operand, or a
`time_period` string with a string operand, and Arrow's comparison kernels
follow IEEE 754 for floats and compare strings by UTF-8 bytes, which is the
code-point order of Python's `str`. Neither column has a null, and the
op-spec and frame grammar keep every number finite. A `category_match` is
`is_in`, under which a null cell matches none of the predicate's strings,
as `None in values` does. On the type of a party or place it matches each cell that lists one of
them (`_type_mask`). A `place_level` reads each distinct cell of a
place-type column with `dfo_analysis_engine.vocabulary.place_type.levels_of` and keeps the rows
whose place sits at its level. A strict one refuses a place with no known
level among the rows every other predicate keeps (`_keep_mask`).

A `category_match` on the class or type of a party (`ATTRIBUTE_WORDS`) tells the parties of a cell
apart as an `aggregate` by it does, so with the `members` of each total it leaves out the same
totals (`_totals_beside`), and a sum of the rows kept equals that aggregate's line.

Apart from those totals, filter inspects rows independently. It preserves their values, so it skips the
unit and facet checks reducing verbs enforce in `narrow_and_resolve`. Use a
`CategoryMatchPredicate` on `unit` to narrow a frame with mixed units to one unit.

A `unit` cell that is not a ref has an object: a `grammar.UnitRequest` in
a *converted* frame, a `grammar.ComposedUnit` in the output of a verb that
divides one frame by another (see `_unit_object_types`). A `category_match`
on `unit` refuses (`FilterUnitConversionUnsupportedError`) if the frame contains
either type, since the predicate's values are unit strings. Every other
predicate filters such a frame like any other, and a kept row includes its
unit object into the output unchanged.

The `dfo_frame_grammar.frame.Frame.build` docstring specifies that "an empty `rows` iterable
produces a valid, columns-only empty frame," so `run_filter` returns one when no row matches.

A frame whose `time_period` cells are one span (`"2018/2022"`, the label an
`aggregate` or `rank` over several years writes) refuses an `ordered_threshold`
on `time_period`, since a lexical comparison against the span's string says
nothing about the periods it covers. The refusal is a type mismatch with `actual_type`
`"interval"`. A `category_match` on the span string keeps its rows. For the
same reason an `ordered_threshold` on `time_period` takes a point operand, and
an interval operand refuses as a value type mismatch with `actual_type`
`"interval"` and `expected_type` `"point"`.

A predicate's `kind` is checked against its column's cell type once,
over every predicate, before any row is inspected for matching. For every
column except `unit`, this is a *declared*, schema-level check: `value` is
numeric, `time_period` is an ordered string (`"ordered_str"`:
`YYYY`/`YYYY-MM`/`YYYY-MM-DD`, zero-padded, comparing lexically across every
grain), `stat_var`/every role column is a non-null plain `str`, a facet axis
and `reporting_organisation` are `str | None`, and `status` is always `None`. The frame grammar pins
each of these domains at construction (`Frame.build`'s normalisation),
so the type is knowable without looking at a single cell, the same way
`AGGREGATIONS` is a closed set checked without looking at data.

`unit` is the one exception. Its declared type is
`dfo_frame_grammar.grammar.UnitCell | None` (a `unit` cell can include a
`UnitRequest` or `ComposedUnit` object, per the
`_DISALLOWED_GROUP_BY_COLUMNS` comment in `engine/aggregate.py`), so a
`category_match` predicate on `unit` is checked against what this
particular frame's rows include rather than against a schema-level
type (see `_unit_object_types`).

Checking once, up front, means a `None` cell on a nullable column (`unit`,
a facet axis) is treated as a valid value at match time rather than as a
type error. It fails to match a `category_match`'s closed set of
string values, the same as any other non-matching value.

An `ordered_threshold` predicate also includes an operand-pairing check. Its
`value` must be a number against `value` and a period string against
`time_period`, checked once alongside the column-type check
(`FilterPredicateValueTypeMismatchError`), so a swapped operand type refuses
before any row is inspected, the same as a swapped column or kind does.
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
    """One or more predicates name a column this frame does not declare."""

    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"predicates name unknown column(s): {self.columns!r}")


class FilterPredicateTypeMismatchError(Exception):
    """A predicate's target column exists but its declared cell type
    does not match that predicate kind -- an `ordered_threshold` against a
    plain-string-typed column, or either kind against `status` (always
    `None`). A retry naming a different predicate kind or column can fix
    this. See `FilterPredicateValueTypeMismatchError` for the case where the
    column is right and only the operand's type is wrong, and
    `FilterUnitConversionUnsupportedError` for the one `unit` case where no
    retry succeeds.

    Checking every predicate's declared type once, before any row inspection,
    prevents silent failures: a mistyped predicate would either silently drop
    every row (indistinguishable from "this predicate matched zero rows
    legitimately") or fail inconsistently depending on predicate order or row
    presence. `_validate_predicate_types` catches these cases upfront.
    """

    def __init__(self, *, column: str, predicate_kind: str, actual_type: str) -> None:
        self.column = column
        self.predicate_kind = predicate_kind
        self.actual_type = actual_type
        super().__init__(
            f"predicate kind {predicate_kind!r} does not match column {column!r}'s own "
            f"declared cell type ({actual_type})"
        )


class FilterPredicateValueTypeMismatchError(Exception):
    """An `ordered_threshold` predicate's `column` is a legal target for
    that kind, but `value`'s type is wrong for it: a string operand
    against `value` (numeric), or a numeric operand against `time_period`
    (an ordered string). Distinct from `FilterPredicateTypeMismatchError`,
    which fires when the column cannot take this predicate kind at all.
    Here the column is right, so retrying with the type required by the
    predicate can fix it.
    """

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
    """Describe a `category_match` with no matches on a populated `stat_var_<axis>`
    column, such as code `12220` used where a summable groupby gives labels.
    `labels` contains the first distinct values in sort order. `labels_truncated`
    means more labels are available. The predicate does not keep any rows."""

    column: str
    values: tuple[str, ...]
    labels: tuple[str, ...]
    labels_truncated: bool


class FilterPlaceLevelUnknownError(Exception):
    """A strict place-level predicate found entities with unknown typing."""

    def __init__(self, *, column: str) -> None:
        self.column = column
        super().__init__(
            f"strict place-level predicate on {column!r} cannot classify every entity; "
            "request or retain its type enrichment"
        )


class FilterValuesAbsentError(Exception):
    """A `category_match` names classes or types of a party or place, `values`, that no row of the
    frame has. `held` are those that rows have."""

    def __init__(self, *, column: str, values: Sequence[str], held: Sequence[str]) -> None:
        self.column = column
        self.values = tuple(values)
        self.held = tuple(held)
        super().__init__(f"no row of {column!r} has any of {self.values!r}")


class FilterUnitConversionUnsupportedError(Exception):
    """A `category_match` predicate targets `unit`, and this particular
    frame's `unit` cells include a `grammar.UnitRequest` or
    `grammar.ComposedUnit` object rather than a plain string or `None` (see
    the module docstring's note on this limit, and
    `_unit_object_types`). `actual_type` names the object types the cells
    include, joined by `" | "`.

    Distinct from `FilterPredicateTypeMismatchError`, which names the wrong
    predicate kind or column. Here the kind and column are legal, but
    `category_match`'s `values` is a closed set of plain strings, which never
    matches a unit object. Predicates on every other column still apply to
    this frame.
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
    """One surviving row's identity and value, for the digest's capped
    preview -- addressed by its grain, never by position in
    `FilterResult.frame` (the same "never trust row order" discipline every
    other engine result here follows).
    """

    row_key: tuple[tuple[str, str], ...]
    value: float
    unit: UnitCell | None


@dataclass(frozen=True, kw_only=True)
class FilterResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the store,
    and render the digest -- the frame is here for the store write and
    replay; the digest itself renders from `kept_row_summaries`, never
    `frame.rows`. `units` is every distinct unit the kept rows declare, with
    `None` for rows that declare none. `unmatched_breakdown_values` names each
    predicate on a breakdown column that matched no row, a fact only when there
    is one (`FACT_WHEN_SET`). `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows. `keys_of_unknown_level` names each place
    that a `place_level` predicate alone dropped because its type cell names no level, and
    `keys_of_unknown_class` each party or place that one on its class or type alone dropped because
    it is not known, or the line of them where the frame has no column of the parties."""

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


# The Arrow comparison kernel for each `ordered_threshold` op.
_THRESHOLD_KERNELS = {
    "gt": "greater",
    "gte": "greater_equal",
    "lt": "less",
    "lte": "less_equal",
    "eq": "equal",
    "ne": "not_equal",
}


def _declared_cell_type(column: str) -> str:
    """`column`'s declared cell type. Accurate for every column
    including `unit` (`str | UnitRequest | ComposedUnit | None`), but for
    `unit` this is only a *legality* check. Whether a `category_match`
    predicate on `unit` is valid for this frame depends on the cell values
    (`_unit_object_types`)."""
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
    """Whether `kind` is a legal predicate kind for `column`'s declared
    cell type: `ordered_threshold` only for `value` (numeric) and
    `time_period` (ordered string). `category_match` for every string-typed
    column, nullable or not, `time_period` included; `place_level` for a
    non-null plain-text column (`stat_var` or a role); no kind for
    `status` (always `None`, so no predicate can legitimately touch it). For
    `unit`, this is necessary but not sufficient. See
    `_validate_predicate_types`, which additionally checks `unit`'s actual
    cells before admitting a `category_match` predicate on it."""
    if column == STATUS_COLUMN:
        return False
    if kind == "ordered_threshold":
        return column in (VALUE_COLUMN, TIME_PERIOD_COLUMN)
    if kind == "place_level":
        return _declared_cell_type(column) == "str"
    return column != VALUE_COLUMN


def _unit_object_types(table: pa.Table) -> str | None:
    """The object types `table`'s `unit` cells include beside refs and nulls,
    joined by `" | "`: `"UnitRequest"` for a cell whose struct has a
    `request`, `"ComposedUnit"` for any other cell with no `ref`. `None`
    when every cell is a ref or null. The filter refuses `category_match` on
    `unit` when any row has a unit object, since its string values would silently exclude
    every such row (`FilterUnitConversionUnsupportedError`).
    """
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
    """Validate every predicate's `kind` against its column's cell
    type, once, before any row is inspected for matching. See the module
    docstring for why this replaces a per-cell check inside the row loop,
    and for why `unit` alone is checked against its actual cells rather
    than its declared type. A `category_match` on `unit` that is legal at
    the schema level can still refuse (`FilterUnitConversionUnsupportedError`,
    not `FilterPredicateTypeMismatchError`) once this frame's cells are
    checked. See that exception's docstring for why it is a distinct
    condition rather than another declared-type mismatch. An
    `ordered_threshold` predicate whose column is legal for that kind still
    needs its operand checked against that column
    (`FilterPredicateValueTypeMismatchError`). `value` takes a numeric
    operand and `time_period` takes a period-string operand, and the two
    cannot be swapped. A `time_period` operand must be a point: an interval
    such as `"2018/2022"` would compare as a string, so `gte "2018/2022"`
    would drop 2018 and keep every later year. When `span` is set, an
    `ordered_threshold` on `time_period` refuses as an `"interval"` type
    mismatch.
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
    """Each `category_match` on a `stat_var_<axis>` column whose values no row
    of `frame` has, with the labels the column has, so a code given for a
    label is told apart from a value the data lacks."""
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
    """Whether each row of `table` satisfies `predicate`, with no nulls.
    Types are already validated by `_validate_predicate_types` before any
    row is reached, so an `ordered_threshold` predicate's operand
    already matches its column's type (`float` against `value`, `str`
    against `time_period`). A `category_match` on `unit` reads the ref of
    each cell, since every cell is a ref or null by then.
    """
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
    """Whether each cell of `column` `matches`, decided once per distinct cell."""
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
    """Whether each place-type cell of `column` describes a place at `level`
    (`dfo_analysis_engine.vocabulary.place_type.levels_of`), decided once per distinct cell. A cell
    with no known level matches no level, and `level=None` asks instead
    whether a cell has no known level."""
    return _mask_by_cell(
        column, lambda cell: not levels_of(cell) if level is None else level in levels_of(cell)
    )


def _keep_mask(table: pa.Table, predicates: Sequence[Predicate]) -> pa.Array:
    """Whether each row of `table` satisfies every predicate. A strict
    `place_level` predicate refuses (`FilterPlaceLevelUnknownError`) when one
    of its cells with no known level sits in a row that every non-strict
    predicate keeps and that every other strict predicate keeps or cannot
    classify. Predicate order changes neither the rows kept nor whether the
    call refuses."""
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
    """The members that a predicate of `kind`, a `place_level` or a `category_match` on a class or
    type, leaves out because their cell states none, in the rows of `table` that every other
    predicate keeps."""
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
        # A role column has no null.
        places = cast("list[str]", table.column(role).filter(unknown).unique().to_pylist())
        found.update({((role, place),): None for place in sorted(places)})
    return tuple(found)


def _untyped(cells: pa.Array) -> pa.Array:
    return array_kernel("equal", cells, pa.scalar(UNTYPED, pa.string()))


def _totals_beside(
    table: pa.Table, predicates: Sequence[Predicate], *, members: PartyMembers | None
) -> tuple[pa.Array, Exclusions]:
    """Which rows of `table` are totals that an `aggregate` by the class or type a `category_match`
    reads leaves out (`party_totals.totals_left_out`), of the rows that the predicates on other
    columns keep. The record counts those of a class or type asked for, or of none known."""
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
    """`(column, cell)` for each row of `table`, one tuple per distinct cell,
    shared by every row that has it. The column has no null."""
    encoded = array_kernel("dictionary_encode", table.column(column).combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    cells = cast("list[str]", encoded.dictionary.to_pylist())
    pairs = [(column, cell) for cell in cells]
    codes = cast("list[int]", encoded.indices.to_pylist())
    return [pairs[index] for index in codes]


def _kept_row_summaries(
    output: pa.Table, *, roles: Sequence[str], units: Units
) -> tuple[FilterRowSummary, ...]:
    """One `FilterRowSummary` per row of `output`, in row order. Each key pair
    and unit is built once per distinct cell and reused across rows that contain
    it. Each row needs only one key tuple and one summary."""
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
    """Keep only the rows of `frame` satisfying every predicate in
    `predicates` (conjunction. An empty `predicates` keeps every row). `span`
    is the one span `frame`'s periods form (`AdmittedFrame.span`), or `None` for
    points, and makes an `ordered_threshold` on `time_period` refuse. `members` are those of each
    party total, without which no total is left out (`_totals_beside`). See
    the module docstring for why this engine resolves no unit/facet and
    refuses on no empty-result condition; see `FilterUnknownColumnError`'s,
    `FilterPredicateTypeMismatchError`'s, `FilterPredicateValueTypeMismatchError`'s,
    and `FilterUnitConversionUnsupportedError`'s docstrings for their
    refusal conditions.
    """
    invalid = [column for column in _predicate_columns(predicates) if column not in frame.columns]
    if invalid:
        raise FilterUnknownColumnError(invalid, available=list(frame.columns))

    # A predicate reads the frame as it shows (`columnar.reported`), and the kept rows keep
    # their reporter cells.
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
