"""Pure engines for decode, groupby, column selection, enrichment and pivot.

They do no I/O and keep no identity state: the content version is minted before reshape.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Protocol, TypeGuard

from dfo_analysis_engine.vocabulary.sums import summed_total
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.source_facts.method_status import method_status_classes
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_FIELDS,
    period_year,
    pivot_party_cell,
    row_party_cell,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationError,
)
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.wire.codes import CodeCatalogue
from dfo_data_tools.platform.wire.problem import Alternative, ProblemIssue

# Mirrors the grammar's column names, as this module must not import `dfo_frame_grammar`.
STAT_VAR_COLUMN = "stat_var"
_TIME_PERIOD_COLUMN = "time_period"
VALUE_COLUMN = "value"
_UNIT_COLUMN = "unit"
STATUS_COLUMN = "status"
MEASUREMENT_METHOD_COLUMN = "measurementMethod"
_FACET_IDENTITY_COLUMNS: tuple[str, ...] = (MEASUREMENT_METHOD_COLUMN, PROVENANCE_COLUMN)

SUPPORTED_ENRICHMENTS: frozenset[str] = frozenset({"iso2", "iso3", "label", "type", *PARTY_FIELDS})
"""Published capabilities read this directly."""

TABLE_WIDE_ENRICHMENTS: frozenset[str] = frozenset(PARTY_FIELDS)
"""A bare token requests these for every party role, as a sum across parties needs each one's kind.
"""

MAX_NAMED_DUPLICATE_KEYS = 10
MAX_HOMOGENEITY_VALUES_PER_GROUP = 3
"""The check needs only two values; the rest give the refusal message a sample."""


class TableLike(Protocol):
    """Properties, as a plain-attribute `Protocol` member is read-write and frozen classes cannot
    match.
    """

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def rows(self) -> tuple[tuple[object, ...], ...]: ...


@dataclass(frozen=True)
class Table:
    """A grouped or pivoted table cannot satisfy `Frame`'s invariants."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


@dataclass(frozen=True)
class ColumnClassification:
    """`attribute_columns` are outside the grain: a sum nulls a mixed cell and a pivot drops it."""

    facet_axis_columns: frozenset[str]
    non_droppable_columns: frozenset[str]
    attribute_columns: frozenset[str]


def classify_columns(columns: Sequence[str]) -> ColumnClassification:
    present = set(columns)
    facet_axis_columns = frozenset(
        name for name in (_UNIT_COLUMN, *_FACET_IDENTITY_COLUMNS) if name in present
    )
    attribute_columns = frozenset(present & {REPORTING_ORGANISATION_COLUMN})
    grain_columns = frozenset(
        name
        for name in columns
        if name not in facet_axis_columns
        and name not in attribute_columns
        and name not in (VALUE_COLUMN, STATUS_COLUMN)
    )
    non_droppable_columns = grain_columns | (present & {_UNIT_COLUMN, PROVENANCE_COLUMN})
    return ColumnClassification(
        facet_axis_columns=facet_axis_columns,
        non_droppable_columns=non_droppable_columns,
        attribute_columns=attribute_columns,
    )


# A refusal points at the `options` key whose value it refuses.
_GROUPBY_POINTER = "/options/groupby"
_COLUMNS_POINTER = "/options/columns"
_PIVOT_POINTER = "/options/pivot"


class RollupNotSummableError(MaterialisationError):
    """422, code="rollup_not_summable". Raised by `groupby_sum` when `axis`
    fails one of its preconditions. `axis` names the column. `precondition`
    is one of `"facet_axis"`, `"not_declared_summable"`,
    `"unique_input_grain"`, `"facet_homogeneity"`, `"parent_child_overlap"`,
    `"missing_members"`, or `"finite_total"` -- the message always names
    both. `cell` maps each cell column to its value for the one cell that
    breaks the precondition, where the refusal identifies one, else is `None`.
    """

    code = "rollup_not_summable"
    status = 422

    def __init__(
        self,
        *args: object,
        axis: str,
        precondition: str,
        cell: Mapping[str, object] | None = None,
    ) -> None:
        # The structured issue lets clients branch on the axis without parsing the detail.
        super().__init__(
            *args,
            pointer=_GROUPBY_POINTER,
            issues=(ProblemIssue(pointer=_GROUPBY_POINTER, axis=axis),),
        )
        self.axis = axis
        self.precondition = precondition
        self.cell = cell


class ColumnNotDroppableError(MaterialisationError):
    """422, code="column_not_droppable". Raised by `select_columns` when a
    caller's `keep` list omits one or more grain, unit, or provenance
    columns that are still present on the table. `columns` names every
    such column, in `table.columns` order.
    """

    code = "column_not_droppable"
    status = 422

    def __init__(self, *args: object, columns: tuple[str, ...]) -> None:
        super().__init__(
            *args,
            issues=tuple(
                ProblemIssue(pointer=_COLUMNS_POINTER, member=column) for column in columns
            ),
        )
        self.columns = columns


class ColumnUnknownError(MaterialisationError):
    """422, code="column_unknown". Raised by `select_columns` when a
    caller's `keep` list identifies a column the table does not include,
    including an axis a prior `groupby_sum` call already collapsed. Also
    raised by `pivot` for a missing index/columns/value column, and by
    `parse_column_tokens` for a token that neither selects a column nor
    parses as a qualified enrichment token. `alternatives` names every
    qualified enrichment token that would parse on this table, each as an
    `Alternative(ref=token, label=token)` (an enrichment token has no
    separate label). It is populated only by `parse_column_tokens`. Every
    other raise site leaves it `None`, through the base
    `MaterialisationError.alternatives`, which this class leaves unshadowed.
    """

    code = "column_unknown"
    status = 422

    def __init__(self, *args: object, column: str, alternatives: tuple[str, ...] = ()) -> None:
        super().__init__(
            *args,
            pointer=_COLUMNS_POINTER,
            alternatives=[Alternative(ref=token, label=token) for token in alternatives] or None,
        )
        self.column = column


class PivotNotUniqueError(MaterialisationError):
    """422, code="pivot_not_unique". Raised by `pivot` for either of two
    uniqueness failures: an `(index, columns)` pair repeating across more
    than one input row (pivoting would otherwise silently pick one value
    and drop the rest), or distinct `columns` values that stringify to the
    same output column name (pivoting would otherwise silently produce a
    `Table` with duplicate column names and different values).
    `duplicate_keys` names the offending group per collision -- a
    two-tuple `(index_value, columns_value)` for the first failure, or the
    tuple of colliding raw `columns` values (prefixed with `index` itself
    when one of them collides with the retained index column name) for the
    second -- capped at `MAX_NAMED_DUPLICATE_KEYS`. `truncated` is `True`
    when more existed than the cap could name. `varying` names the columns
    that differ inside duplicate key groups, with their frame-wide distinct
    counts, as `PivotAnalysis.varying` does; it is empty for a
    stringification collision.
    """

    code = "pivot_not_unique"
    status = 422

    def __init__(
        self,
        *args: object,
        duplicate_keys: tuple[tuple[object, ...], ...],
        truncated: bool,
        varying: tuple[tuple[str, int], ...] = (),
    ) -> None:
        super().__init__(
            *args,
            issues=(
                *(ProblemIssue(pointer=_PIVOT_POINTER, member=str(key)) for key in duplicate_keys),
                *(ProblemIssue(pointer=_PIVOT_POINTER, axis=column) for column, _ in varying),
            ),
        )
        self.duplicate_keys = duplicate_keys
        self.truncated = truncated
        self.varying = varying


class PivotOverColumnCapError(MaterialisationError):
    """422, code="pivot_over_column_cap". Raised by `pivot` when the
    pivot's output width (the index column plus one column per distinct
    `columns` value) exceeds the caller-injected `column_cap`. This is the
    reshape's output shape, checked before any format writer runs,
    against a cap the caller reads from the target format (this module
    never imports `formats.py` to learn it) -- distinct from
    `formats.excel_limit`.
    """

    code = "pivot_over_column_cap"
    status = 422

    def __init__(self, *args: object, count: int, cap: int) -> None:
        super().__init__(*args, pointer=_PIVOT_POINTER)
        self.count = count
        self.cap = cap


class PivotOverCellCapError(MaterialisationError):
    """422, code="pivot_over_cell_cap". Raised by `pivot` when the pivot's
    total output cell count (the number of distinct `index` values times
    the output width) exceeds the caller-injected `cell_cap`. Distinct
    from `pivot_over_column_cap`, which bounds only the output's width: a
    table with a narrow, capped width can still include an unbounded number
    of cells once its `index` axis is wide too -- csv and parquet report no
    column cap at all. Checked immediately after the column-cap check,
    against a cap the caller reads from its deployment configuration
    (this module never imports `dfo_apis.datasets.runtime.config` to learn it).
    """

    code = "pivot_over_cell_cap"
    status = 422

    def __init__(self, *args: object, count: int, cap: int) -> None:
        super().__init__(*args, pointer=_PIVOT_POINTER)
        self.count = count
        self.cap = cap


class PivotNotHomogeneousError(MaterialisationError):
    """422, code="pivot_not_homogeneous". Raised by `pivot` when a column
    `pivot` is about to drop -- one of `classification.non_droppable_columns`
    present on the table but not `index`/`columns`/`value_column` -- includes
    more than one distinct value within a single `index` group. Pivoting
    would otherwise silently blend those rows together under one output
    row without deciding which value to keep. A dropped column outside
    `classification.non_droppable_columns` never trips this check:
    it is expected to vary with the pivot key by construction, and is
    dropped like any other unselected column (see `pivot`'s
    docstring). `offenders` names each failing `(column, index_value,
    sorted_distinct_values)` tuple, capped at `MAX_NAMED_DUPLICATE_KEYS`;
    `truncated` is `True` when more existed than the cap could name --
    mirrors `PivotNotUniqueError`'s offender/truncation shape.
    """

    code = "pivot_not_homogeneous"
    status = 422

    def __init__(
        self,
        *args: object,
        offenders: tuple[tuple[str, object, tuple[object, ...]], ...],
        truncated: bool,
    ) -> None:
        super().__init__(
            *args,
            issues=tuple(
                ProblemIssue(pointer=_PIVOT_POINTER, member=f"{column}={index_value!r}")
                for column, index_value, _values in offenders
            ),
        )
        self.offenders = offenders
        self.truncated = truncated


RESHAPE_CODE_CATALOGUE: CodeCatalogue = {
    "rollup_not_summable": (
        "Rollup Not Summable",
        "This groupby axis cannot be summed under the current preconditions.",
    ),
    "column_not_droppable": (
        "Column Not Droppable",
        "This column is grain, unit, or provenance and cannot be dropped.",
    ),
    "column_unknown": (
        "Column Unknown",
        "This column name is not present on the table.",
    ),
    "pivot_not_unique": (
        "Pivot Not Unique",
        "The pivot's index and columns pair is not unique across the input.",
    ),
    "pivot_over_column_cap": (
        "Pivot Over Column Cap",
        "The pivot's output width exceeds the target format's column cap.",
    ),
    "pivot_over_cell_cap": (
        "Pivot Over Cell Cap",
        "The pivot's total output cell count exceeds this deployment's cap.",
    ),
    "pivot_not_homogeneous": (
        "Pivot Not Homogeneous",
        "The pivot would merge rows that differ on a grain, unit, or provenance column it drops.",
    ),
    "enrichment_unavailable": (
        "Enrichment Unavailable",
        "A name, code, or requested enrichment column has no value for some rows: the "
        "graph names nothing for the value, the name read failed, or two codes of the "
        "column's code system share its label. Those cells are left empty rather than "
        "fabricated. measurementMethod_label holds only a name that differs from the "
        "method's dcid, and its empty cells never raise this warning.",
    ),
}


class EnrichmentUnavailableWarning(MaterialisationWarning):
    """`enrichment_unavailable`'s own wider warning shape, one entry per
    affected `(entity_column, field)` request. `column` is that request's
    own output column name (`{entity_column}_{field}`), and `count` is how
    many rows left that column's cell empty.
    `dfo_apis.datasets.versions.manifests.coverage.reshape_warning_models` reads both to name the
    affected column and count in the wire `message` it composes.
    """

    column: str
    count: int


def enrichment_unavailable_warning(*, column: str, count: int) -> EnrichmentUnavailableWarning:
    """Public because a streamed pivot warns without building a `Table`."""
    _title, detail = RESHAPE_CODE_CATALOGUE["enrichment_unavailable"]
    return {
        "code": "enrichment_unavailable",
        "severity": "warn",
        "message": detail,
        "column": column,
        "count": count,
    }


def cell_sort_key(cell: object) -> tuple:
    """Output row order only, with no identity meaning. `None` sorts first."""
    if cell is None:
        return (0, "")
    return (1, str(cell))


def _first_ancestor_in(
    hierarchy: Mapping[object, object], start: object, candidates: frozenset[object]
) -> object | None:
    """The visited set stops cycles."""
    visited: set[object] = set()
    current = start
    while current in hierarchy:
        parent = hierarchy[current]
        if parent != start and parent in candidates:
            return parent
        if parent in visited:
            return None
        visited.add(parent)
        current = parent
    return None


@dataclass(frozen=True)
class ExpectedPopulation:
    """`members` includes declared members with no input row, to tell absent from undeclared."""

    columns: tuple[str, ...]
    members: frozenset[tuple[object, ...]]

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("ExpectedPopulation.columns must be non-empty")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(
                f"ExpectedPopulation.columns must not repeat a name, got {self.columns!r}"
            )
        width = len(self.columns)
        for member in self.members:
            if len(member) != width:
                raise ValueError(
                    f"ExpectedPopulation member {member!r} does not have one value per "
                    f"column in {self.columns!r}"
                )


def _estimated_total(column: str, values: Set[object]) -> str | None:
    """An observation group's method summed with its estimated continuation takes the estimated one.
    Any other mix stays refused.
    """
    if column != MEASUREMENT_METHOD_COLUMN or len(values) != 2:
        return None
    estimated = {v for v in values if is_estimated_method(v)}
    return next(iter(estimated)) if len(estimated) == 1 else None


def is_estimated_method(method: object) -> TypeGuard[str]:
    return isinstance(method, str) and method_status_classes().get(method) == "estimated"


def unique_grain_violation(*, axis: str, value_column: str) -> RollupNotSummableError:
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: input rows are not uniquely keyed by "
        f"their full grain (excluding {value_column!r})",
        axis=axis,
        precondition="unique_input_grain",
    )


def facet_homogeneity_violation(
    *, axis: str, column: str, values: Set[object]
) -> RollupNotSummableError:
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: column {column!r} is not "
        "homogeneous across the rows this axis would collapse together "
        f"(values {sorted(values, key=cell_sort_key)!r})",
        axis=axis,
        precondition="facet_homogeneity",
    )


def undescribed_group_error(*, columns: Sequence[str], values: Sequence[object]) -> ValueError:
    group_key = tuple(zip(columns, values, strict=True))
    return ValueError(
        f"expected_population has no member for group {group_key!r} on its kept "
        f"columns {tuple(columns)!r} -- every row group in this table "
        "must be described by the expected population"
    )


def null_member_violation(*, axis: str) -> RollupNotSummableError:
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: a null/suppressed member is present "
        "and the source has not declared missing members as zero",
        axis=axis,
        precondition="missing_members",
    )


def absent_members_violation(
    *, axis: str, absent: Set[object], columns: Sequence[str], values: Sequence[object]
) -> RollupNotSummableError:
    named = sorted(absent, key=cell_sort_key)
    truncated = len(named) > MAX_NAMED_DUPLICATE_KEYS
    named = named[:MAX_NAMED_DUPLICATE_KEYS]
    group_key = tuple(zip(columns, values, strict=True))
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: expected member(s) {tuple(named)!r} "
        f"never appear in this slice for group {group_key!r}"
        f"{' (truncated)' if truncated else ''}, and "
        "the source has not declared missing members as zero",
        axis=axis,
        precondition="missing_members",
    )


def non_finite_violation(*, axis: str, total: float) -> RollupNotSummableError:
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: the summed total for this slice is not a "
        f"finite number ({total!r})",
        axis=axis,
        precondition="finite_total",
    )


SUM_FOLD_VERSION = 10
"""Raise it when the rules for refusing `rollup_not_summable` change, here or in the callers.

Records of refused sums key on it, and a test pins it to a fingerprint of the refusing functions.
"""


def groupby_sum(
    table: TableLike,
    *,
    axis: str,
    classification: ColumnClassification,
    summable_axes: frozenset[str],
    hierarchy: Mapping[object, object] | None = None,
    missing_declared_as_zero: bool = False,
    expected_population: ExpectedPopulation | None = None,
    value_column: str = VALUE_COLUMN,
) -> Table:
    """Sum `value_column` by the remaining grain columns.

    Facet columns and `status` must be homogeneous within a group, bar an estimated continuation.
    Refusals run in order: facet axis, non-summable axis, duplicate grain, mixed pass-through
    columns, ancestor overlap, missing members, non-finite total. `expected_population` detects
    suppressed members. A missing value column raises `ColumnUnknownError`, and bad population input
    `ValueError`.
    """
    if axis in classification.facet_axis_columns:
        raise RollupNotSummableError(
            f"groupby axis {axis!r} is a facet axis and cannot be collapsed by summing",
            axis=axis,
            precondition="facet_axis",
        )
    if axis not in table.columns or axis not in summable_axes:
        raise RollupNotSummableError(
            f"groupby axis {axis!r} is not declared summable",
            axis=axis,
            precondition="not_declared_summable",
        )

    columns = table.columns
    if value_column not in columns:
        raise ColumnUnknownError(
            f"column {value_column!r} is not present on this table", column=value_column
        )
    axis_pos = columns.index(axis)
    value_pos = columns.index(value_column)
    hierarchy = hierarchy or {}

    attribute_positions = [
        i for i, c in enumerate(columns) if c in classification.attribute_columns
    ]
    full_grain_positions = [
        i for i in range(len(columns)) if i != value_pos and i not in attribute_positions
    ]
    seen_full_grain: set[tuple] = set()
    for row in table.rows:
        key = tuple(row[i] for i in full_grain_positions)
        if key in seen_full_grain:
            raise unique_grain_violation(axis=axis, value_column=value_column)
        seen_full_grain.add(key)

    passthrough_positions = [
        i
        for i, c in enumerate(columns)
        if c in classification.facet_axis_columns or c == STATUS_COLUMN
    ]
    grouping_positions = [
        i
        for i in range(len(columns))
        if i != axis_pos
        and i != value_pos
        and i not in passthrough_positions
        and i not in attribute_positions
    ]

    population_other_key_positions: tuple[int, ...] = ()
    population_index: dict[tuple, list[object]] = {}
    if expected_population is not None:
        if axis not in expected_population.columns:
            raise ValueError(
                f"expected_population.columns {expected_population.columns!r} must include "
                f"the collapsed axis {axis!r}"
            )
        grouping_column_names = {columns[i]: i for i in grouping_positions}
        for name in expected_population.columns:
            if name != axis and name not in grouping_column_names:
                raise ValueError(
                    f"expected_population column {name!r} is not a grouping column of this "
                    f"groupby_sum call (axis={axis!r}); grouping columns here are "
                    f"{sorted(grouping_column_names)!r}"
                )
        population_axis_pos = expected_population.columns.index(axis)
        other_population_columns = tuple(c for c in expected_population.columns if c != axis)
        other_member_positions = tuple(
            expected_population.columns.index(c) for c in other_population_columns
        )
        population_other_key_positions = tuple(
            grouping_positions.index(grouping_column_names[c]) for c in other_population_columns
        )
        for member in expected_population.members:
            other_values = tuple(member[i] for i in other_member_positions)
            population_index.setdefault(other_values, []).append(member[population_axis_pos])

    groups: dict[tuple, list[tuple]] = {}
    group_order: list[tuple] = []
    for row in table.rows:
        key = tuple(row[i] for i in grouping_positions)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(row)

    estimated_totals: dict[tuple, dict[int, str]] = {}
    for key in group_order:
        rows_in_group = groups[key]
        for pos in passthrough_positions:
            values = {row[pos] for row in rows_in_group}
            if len(values) > 1 and (method := _estimated_total(columns[pos], values)) is not None:
                estimated_totals.setdefault(key, {})[pos] = method
            elif len(values) > 1:
                raise facet_homogeneity_violation(axis=axis, column=columns[pos], values=values)
        if hierarchy:
            # Built once per group, as `_first_ancestor_in` excludes `start` itself.
            axis_values = frozenset(
                row[axis_pos] for row in rows_in_group if row[axis_pos] is not None
            )
            for value in axis_values:
                ancestor = _first_ancestor_in(hierarchy, value, axis_values)
                if ancestor is not None:
                    raise RollupNotSummableError(
                        f"groupby axis {axis!r} refused: {ancestor!r} and {value!r} are both "
                        "present in the same slice, and one is an ancestor of the other in "
                        "the declared hierarchy",
                        axis=axis,
                        precondition="parent_child_overlap",
                    )

    if expected_population is not None and other_population_columns:
        # Checked even when absent members read as zero: the population does not describe this
        # table.
        for key in group_order:
            group_key_values = tuple(key[i] for i in population_other_key_positions)
            if group_key_values not in population_index:
                raise undescribed_group_error(
                    columns=other_population_columns, values=group_key_values
                )

    if not missing_declared_as_zero:
        for row in table.rows:
            if row[axis_pos] is None:
                raise null_member_violation(axis=axis)
        if expected_population is not None:
            for key in group_order:
                group_key_values = tuple(key[i] for i in population_other_key_positions)
                expected = frozenset(population_index.get(group_key_values, ()))
                observed = {row[axis_pos] for row in groups[key] if row[axis_pos] is not None}
                absent = expected - observed
                if absent:
                    raise absent_members_violation(
                        axis=axis,
                        absent=absent,
                        columns=other_population_columns,
                        values=group_key_values,
                    )

    remaining_positions = [i for i in range(len(columns)) if i != axis_pos]
    value_pos_in_remaining = remaining_positions.index(value_pos)
    output_columns = tuple(columns[i] for i in remaining_positions)

    output_rows: list[tuple] = []
    for key in group_order:
        rows_in_group = groups[key]
        total = summed_total([row[value_pos] for row in rows_in_group])
        if not math.isfinite(total):
            raise non_finite_violation(axis=axis, total=total)
        representative = [rows_in_group[0][i] for i in remaining_positions]
        representative[value_pos_in_remaining] = total
        for pos, method in estimated_totals.get(key, {}).items():
            representative[remaining_positions.index(pos)] = method
        for pos in attribute_positions:
            if len({row[pos] for row in rows_in_group}) > 1:
                representative[remaining_positions.index(pos)] = None
        output_rows.append(tuple(representative))
    output_rows.sort(key=lambda r: tuple(cell_sort_key(c) for c in r))

    return Table(columns=output_columns, rows=tuple(output_rows))


@dataclass(frozen=True)
class GroupbySumFoldPlan:
    columns: tuple[str, ...]
    grouping_positions: tuple[int, ...]
    output_columns: tuple[str, ...]
    population_index: dict[tuple, list[object]]
    other_population_columns: tuple[str, ...]


def plan_groupby_sum_fold(
    columns: Sequence[str],
    *,
    axis: str,
    classification: ColumnClassification,
    summable_axes: frozenset[str],
    value_column: str,
    expected_population: ExpectedPopulation | None,
) -> GroupbySumFoldPlan:
    """Checks the preconditions that need no rows. Raises `ValueError` for a population over a
    column that is not grouping.
    """
    if axis not in columns or axis not in summable_axes:
        raise RollupNotSummableError(
            f"groupby axis {axis!r} is not declared summable",
            axis=axis,
            precondition="not_declared_summable",
        )
    if value_column not in columns:
        raise ColumnUnknownError(
            f"column {value_column!r} is not present on this table", column=value_column
        )

    axis_pos = columns.index(axis)
    value_pos = columns.index(value_column)

    attribute_positions = tuple(
        i for i, c in enumerate(columns) if c in classification.attribute_columns
    )
    passthrough_positions = {
        i
        for i, c in enumerate(columns)
        if c in classification.facet_axis_columns or c == STATUS_COLUMN
    }
    grouping_positions = tuple(
        i
        for i in range(len(columns))
        if i != axis_pos
        and i != value_pos
        and i not in passthrough_positions
        and i not in attribute_positions
    )
    output_columns = tuple(column for i, column in enumerate(columns) if i != axis_pos)

    population_index: dict[tuple, list[object]] = {}
    other_population_columns: tuple[str, ...] = ()
    if expected_population is not None:
        if axis not in expected_population.columns:
            raise ValueError(
                f"expected_population.columns {expected_population.columns!r} must include "
                f"the collapsed axis {axis!r}"
            )
        grouping_column_names = {columns[i] for i in grouping_positions}
        for name in expected_population.columns:
            if name != axis and name not in grouping_column_names:
                raise ValueError(
                    f"expected_population column {name!r} is not a grouping column of this "
                    f"groupby_sum call (axis={axis!r}); grouping columns here are "
                    f"{sorted(grouping_column_names)!r}"
                )
        population_axis_pos = expected_population.columns.index(axis)
        other_population_columns = tuple(c for c in expected_population.columns if c != axis)
        other_member_positions = tuple(
            expected_population.columns.index(c) for c in other_population_columns
        )
        for member in expected_population.members:
            other_values = tuple(member[i] for i in other_member_positions)
            population_index.setdefault(other_values, []).append(member[population_axis_pos])

    return GroupbySumFoldPlan(
        columns=tuple(columns),
        grouping_positions=grouping_positions,
        output_columns=output_columns,
        population_index=population_index,
        other_population_columns=other_population_columns,
    )


def select_columns(
    table: TableLike, *, keep: Sequence[str], classification: ColumnClassification
) -> Table:
    """Raises `ColumnUnknownError` for missing names and `ColumnNotDroppableError` for omitted ones."""
    present = set(table.columns)
    for name in keep:
        if name not in present:
            raise ColumnUnknownError(f"column {name!r} is not present on this table", column=name)

    keep_set = set(keep)
    missing_non_droppable = [
        c for c in table.columns if c in classification.non_droppable_columns and c not in keep_set
    ]
    if missing_non_droppable:
        columns = tuple(missing_non_droppable)
        raise ColumnNotDroppableError(
            f"column(s) {columns!r} are grain, unit, or provenance and cannot be dropped",
            columns=columns,
        )

    index_of = {name: i for i, name in enumerate(table.columns)}
    positions = [index_of[name] for name in keep]
    rows = tuple(tuple(row[i] for i in positions) for row in table.rows)
    return Table(columns=tuple(keep), rows=rows)


def fill_lookup_columns(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
    parties: Mapping[str, PartyRow] | None = None,
    per_row: bool = True,
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Append one `{entity_column}_{field}` column per request; callers validate the requests.

    A missing ref or field is an empty cell with a warning. With `parties`, party fields are read
    per row's dataset and year, or with `per_row=False` once per party, as a pivot needs.
    """
    entity_positions = {
        entity_column: table.columns.index(entity_column) for entity_column, _field in requests
    }
    period_at = (
        table.columns.index(_TIME_PERIOD_COLUMN)
        if per_row and _TIME_PERIOD_COLUMN in table.columns
        else None
    )
    provenance_at = (
        table.columns.index(PROVENANCE_COLUMN)
        if per_row and PROVENANCE_COLUMN in table.columns
        else None
    )
    pivot_datasets = (
        _party_datasets(table, requests=requests, entity_positions=entity_positions)
        if parties is not None and not per_row
        else {}
    )
    missing_counts: dict[tuple[str, str], int] = {}
    # Memoised, as a table repeats each party, year and provenance.
    party_cells: dict[tuple[str, str, object, int | None, str | None], str | None] = {}
    new_rows = []
    for row in table.rows:
        extra: list[object] = []
        for entity_column, field_name in requests:
            ref = row[entity_positions[entity_column]]
            value: str | None
            if parties is not None and field_name in PARTY_FIELDS and not isinstance(ref, str):
                value = None
            elif parties is not None and field_name in PARTY_FIELDS and not per_row:
                key = (field_name, entity_column, ref, None, None)
                if key not in party_cells:
                    party_cells[key] = pivot_party_cell(
                        field_name,
                        ref,
                        role=entity_column,
                        parties=parties,
                        datasets=pivot_datasets.get((entity_column, ref), ()),
                    )
                value = party_cells[key]
            elif parties is not None and field_name in PARTY_FIELDS:
                year = None if period_at is None else period_year(row[period_at])
                cell = None if provenance_at is None else row[provenance_at]
                provenance = cell if isinstance(cell, str) else None
                key = (field_name, entity_column, ref, year, provenance)
                if key not in party_cells:
                    party_cells[key] = row_party_cell(
                        field_name,
                        ref,
                        role=entity_column,
                        parties=parties,
                        period=year,
                        provenance=provenance,
                    )
                value = party_cells[key]
            else:
                value = lookup_cell(lookup, ref, field_name)
            if value is None:
                request = (entity_column, field_name)
                missing_counts[request] = missing_counts.get(request, 0) + 1
            extra.append("" if value is None else value)
        new_rows.append((*row, *extra))

    output_columns = (
        *table.columns,
        *(f"{entity_column}_{field_name}" for entity_column, field_name in requests),
    )
    warnings = tuple(
        enrichment_unavailable_warning(
            column=f"{entity_column}_{field_name}",
            count=missing_counts[(entity_column, field_name)],
        )
        for entity_column, field_name in requests
        if (entity_column, field_name) in missing_counts
    )
    return Table(columns=output_columns, rows=tuple(new_rows)), warnings


def _party_datasets(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    entity_positions: Mapping[str, int],
) -> dict[tuple[str, object], set[str]]:
    if PROVENANCE_COLUMN not in table.columns:
        return {}
    provenance_at = table.columns.index(PROVENANCE_COLUMN)
    columns = {entity_column for entity_column, field in requests if field in PARTY_FIELDS}
    datasets: dict[tuple[str, object], set[str]] = {}
    for row in table.rows:
        provenance = row[provenance_at]
        if not isinstance(provenance, str):
            continue
        for entity_column in columns:
            ref = row[entity_positions[entity_column]]
            datasets.setdefault((entity_column, ref), set()).add(provenance)
    return datasets


def lookup_cell(
    lookup: Mapping[str, Mapping[str, str]], ref: object, field_name: str
) -> str | None:
    """An empty string is a value, not a miss."""
    if not isinstance(ref, str):
        return None
    return lookup.get(ref, {}).get(field_name)
