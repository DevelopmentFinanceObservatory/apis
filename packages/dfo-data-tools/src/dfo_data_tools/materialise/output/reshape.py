"""Pure engines for decode, groupby, column selection, enrichment, and pivot.
`apply_reshapes` runs these steps in a fixed order before format writing. Graph,
code-index, hierarchy, and format-cap inputs arrive as parameters; the engines perform no I/O
and do not keep any identity state. The input frame's content version is minted before reshape.

Engines accept a structural `TableLike` with `.columns` and `.rows`. Reshape
results use this module's frozen `Table` because grouping and pivoting can break
`Frame`'s long-form identity invariants.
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

# Mirrors dfo_frame_grammar.grammar's fixed column names (frame_build.py's
# `_STAT_VAR_REF_PREFIX` is this same codebase's precedent for mirroring a
# grammar constant here rather than importing dfo_frame_grammar for it --
# this module's independence rule forbids that import).
_STAT_VAR_COLUMN = "stat_var"
_TIME_PERIOD_COLUMN = "time_period"
_VALUE_COLUMN = "value"
_UNIT_COLUMN = "unit"
_STATUS_COLUMN = "status"
_MEASUREMENT_METHOD_COLUMN = "measurementMethod"
_FACET_IDENTITY_COLUMNS: tuple[str, ...] = (_MEASUREMENT_METHOD_COLUMN, PROVENANCE_COLUMN)

SUPPORTED_ENRICHMENTS: frozenset[str] = frozenset({"iso2", "iso3", "label", "type", *PARTY_FIELDS})
"""The closed enrichment field vocabulary this engine can fill. Capabilities
publishing reads this constant directly rather than duplicating it."""

TABLE_WIDE_ENRICHMENTS: frozenset[str] = frozenset(PARTY_FIELDS)
"""The enrichment fields a bare token requests for every party role of the
table (`materialise.enrichment.is_party_role`): `party_kind`, `party_class` and
`party_whole`. A sum across any party role needs each party's kind, so a caller
asks for it without knowing which roles the table carries. Every other field
needs its entity-column prefix."""

_MAX_NAMED_DUPLICATE_KEYS = 10
"""Cap on how many duplicate pivot keys a `pivot_not_unique` message names,
mirroring `facets._MAX_ALTERNATIVES_PER_ISSUE`'s capped-list convention."""

_MAX_HOMOGENEITY_VALUES_PER_GROUP = 3
"""Cap on how many distinct values `pivot`'s homogeneity check tracks per
`(column, index_value)` group as it scans the table. `len(values) > 1` is
the only thing the check itself needs, so a cap at or above 2 preserves the
check exactly; the extra room above 2 gives `pivot_not_homogeneous`'s own
message a small, genuine sample of the offending values rather than just
proof that more than one exists."""


class TableLike(Protocol):
    """The structural table contract every reshape engine accepts: the
    grammar `Frame` satisfies this as-is, without either side
    importing the other. Declared as read-only properties rather than
    plain attributes -- a plain-attribute `Protocol` member is implicitly
    read-write, which a frozen dataclass (this module's `Table`, and
    the grammar `Frame`) can never satisfy since neither allows attribute
    assignment at all.
    """

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def rows(self) -> tuple[tuple[object, ...], ...]: ...


@dataclass(frozen=True)
class Table:
    """The module-local table shape every reshape engine returns: exactly
    `.columns`/`.rows`, matching `TableLike`. A grouped or pivoted table
    cannot satisfy `Frame`'s long-form invariants, so this is always the
    module's type, never a `Frame`.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


@dataclass(frozen=True)
class ColumnClassification:
    """Classify actual table column names, independent of declared roles.
    `facet_axis_columns` contains present `unit`, `measurementMethod`, and
    `provenance` fields; groupby refuses these axes. `non_droppable_columns`
    contains grain, unit, and provenance, while `measurementMethod` can be
    dropped after homogeneity checks. `attribute_columns` contains a present
    `reporting_organisation`, an attribute of each observation: it is out of the
    grain and droppable, a sum keeps its cell on a total whose rows share one and
    nulls it on any other, and a pivot drops it unchecked. `apply_reshapes`
    derives this before decoding, so decoded annotations stay droppable.
    """

    facet_axis_columns: frozenset[str]
    non_droppable_columns: frozenset[str]
    attribute_columns: frozenset[str]


def classify_columns(columns: Sequence[str]) -> ColumnClassification:
    """Classify the table's present names, even after earlier column selection.
    Every nonfixed, nonfacet, nonattribute column belongs to the grain.
    """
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
        and name not in (_VALUE_COLUMN, _STATUS_COLUMN)
    )
    non_droppable_columns = grain_columns | (present & {_UNIT_COLUMN, PROVENANCE_COLUMN})
    return ColumnClassification(
        facet_axis_columns=facet_axis_columns,
        non_droppable_columns=non_droppable_columns,
        attribute_columns=attribute_columns,
    )


# The Datasets mint `options` keys that request each reshape step. A refusal points at the key
# whose value it refuses.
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
    second -- capped at `_MAX_NAMED_DUPLICATE_KEYS`. `truncated` is `True`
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
        # One issue per duplicate key, then one per column varying inside the key groups.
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
    sorted_distinct_values)` tuple, capped at `_MAX_NAMED_DUPLICATE_KEYS`;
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
"""This module's own code-catalogue fragment. A later integration can merge
this into the served catalogue alongside `MATERIALISE_CODE_CATALOGUE`,
`FORMATS_CODE_CATALOGUE`, and `BUNDLE_CODE_CATALOGUE`."""


class EnrichmentUnavailableWarning(MaterialisationWarning):
    """`enrichment_unavailable`'s own wider warning shape, one entry per
    affected `(entity_column, field)` request. `column` is that request's
    own output column name (`{entity_column}_{field}`), and `count` is how
    many rows left that column's cell empty.
    `dfo_apis.datasets.versions.manifests.manifest.reshape_warning_models` reads both to name the
    affected column and count in the wire `message` it composes.
    """

    column: str
    count: int


def enrichment_unavailable_warning(*, column: str, count: int) -> EnrichmentUnavailableWarning:
    """Builds one `enrichment_unavailable` warning naming `column` (the
    request's `f"{entity_column}_{field}"` output name) and `count`
    (how many rows left that column's cell empty). Public: `_fill_lookup_columns`
    is the whole-table caller, and `dfo_apis.datasets.render.streaming._stream_bare_pivot`
    is a second caller that never builds a `Table` for `_fill_lookup_columns`
    to scan -- a streamed pivot's enrichment request only ever needs this
    warning (`pivot`'s docstring: the enrichment column itself never
    survives into a pivot's output), gathered from the distinct refs and
    per-ref row counts it collects during its one pass instead.
    """
    _title, detail = RESHAPE_CODE_CATALOGUE["enrichment_unavailable"]
    return {
        "code": "enrichment_unavailable",
        "severity": "warn",
        "message": detail,
        "column": column,
        "count": count,
    }


def _cell_sort_key(cell: object) -> tuple:
    """A lightweight local collation for reshape output row order --
    independent of the grammar's `cell_sort_key` (imported nowhere in
    this module). A reshaped table is not a `Frame`,
    and no reshape output's row order includes identity meaning (see the
    module docstring). `None` sorts first. Every other cell sorts by `str(cell)`.
    """
    if cell is None:
        return (0, "")
    return (1, str(cell))


def _first_ancestor_in(
    hierarchy: Mapping[object, object], start: object, candidates: frozenset[object]
) -> object | None:
    """Return the first ancestor of `start` in `candidates`, excluding
    `start`, or `None`. The visited set stops cycles and self-loops. Reusing
    `candidates` avoids a copy for every value in one group.
    """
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
    """Graph-declared population for a `groupby_sum` axis, scoped by named
    columns. `columns` includes the collapsed axis and may include grouping
    columns that scope members to each output group. `members` includes
    declared members with no input row, allowing absent observations to be
    distinguished from undeclared entities.

    Construction requires unique, non-empty column names and one value per
    column in each member. `groupby_sum` checks that these columns apply to
    its axis and grouping keys.
    """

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
    """The `measurementMethod` a total includes when the rows it sums have an observation group's method
    and the estimated method continuing it (`facets.continuation`): the estimated one
    (`is_estimated_method`), since a total containing an estimate is an estimate. `None` for
    another column, or for any other mix, such as no estimated method, two, or two other
    methods beside one, which stays refused (`facet_homogeneity`)."""
    if column != _MEASUREMENT_METHOD_COLUMN or len(values) != 2:
        return None
    estimated = {v for v in values if is_estimated_method(v)}
    return next(iter(estimated)) if len(estimated) == 1 else None


def is_estimated_method(method: object) -> TypeGuard[str]:
    """Whether `method`, a `measurementMethod` cell, is a method
    `method_status.method_status_classes` classes as estimated."""
    return isinstance(method, str) and method_status_classes().get(method) == "estimated"


def unique_grain_violation(*, axis: str, value_column: str) -> RollupNotSummableError:
    """`unique_input_grain`: two rows share every cell but `value_column`."""
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: input rows are not uniquely keyed by "
        f"their full grain (excluding {value_column!r})",
        axis=axis,
        precondition="unique_input_grain",
    )


def facet_homogeneity_violation(
    *, axis: str, column: str, values: Set[object]
) -> RollupNotSummableError:
    """`facet_homogeneity`: the rows one group sums have `values` in `column`."""
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: column {column!r} is not "
        "homogeneous across the rows this axis would collapse together "
        f"(values {sorted(values, key=_cell_sort_key)!r})",
        axis=axis,
        precondition="facet_homogeneity",
    )


def undescribed_group_error(*, columns: Sequence[str], values: Sequence[object]) -> ValueError:
    """A group whose `values` in the expected population's kept `columns` match no member."""
    group_key = tuple(zip(columns, values, strict=True))
    return ValueError(
        f"expected_population has no member for group {group_key!r} on its kept "
        f"columns {tuple(columns)!r} -- every row group in this table "
        "must be described by the expected population"
    )


def null_member_violation(*, axis: str) -> RollupNotSummableError:
    """`missing_members`: a null `axis` cell where missing members do not read as zero."""
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: a null/suppressed member is present "
        "and the source has not declared missing members as zero",
        axis=axis,
        precondition="missing_members",
    )


def absent_members_violation(
    *, axis: str, absent: Set[object], columns: Sequence[str], values: Sequence[object]
) -> RollupNotSummableError:
    """`missing_members`: the group whose `values` in the population's kept `columns` lacks
    the expected `absent` members. Names the first `_MAX_NAMED_DUPLICATE_KEYS` of them."""
    named = sorted(absent, key=_cell_sort_key)
    truncated = len(named) > _MAX_NAMED_DUPLICATE_KEYS
    named = named[:_MAX_NAMED_DUPLICATE_KEYS]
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
    """`finite_total`: a group's sum is infinite or not a number."""
    return RollupNotSummableError(
        f"groupby axis {axis!r} refused: the summed total for this slice is not a "
        f"finite number ({total!r})",
        axis=axis,
        precondition="finite_total",
    )


SUM_FOLD_VERSION = 9
"""The version of the rules by which a groupby sum refuses `rollup_not_summable`: `groupby_sum`
here, its fold over codes (`groupby_codes`), and the checks `datasets_api.groupby` and
`datasets_api.render` make around them. A record of a refused sum keys on it
(`datasets.version_sum_refusal.fold_version`), so
raising it when those rules change folds again every sum refused under the earlier rules.
`tests/apis/datasets/test_analysis_roots.py` pins it to a fingerprint of every function in those
modules that raises `RollupNotSummableError` and of every repository function it calls, in
any module."""


def groupby_sum(
    table: TableLike,
    *,
    axis: str,
    classification: ColumnClassification,
    summable_axes: frozenset[str],
    hierarchy: Mapping[object, object] | None = None,
    missing_declared_as_zero: bool = False,
    expected_population: ExpectedPopulation | None = None,
    value_column: str = _VALUE_COLUMN,
) -> Table:
    """Sum `value_column` by the remaining grain columns, each group's total the
    `summed_total` of its values. Facet columns and `status` pass through and must be
    homogeneous within each output group, except that a group mixing one estimated
    `measurementMethod` with other methods sums to a total with the estimated one
    (`_estimated_total`). An attribute column (`ColumnClassification.attribute_columns`) is
    no group key: a total keeps the common cell when every summed row agrees, and uses null
    otherwise.
    Parent-child overlap in `hierarchy` refuses a group that would double-count
    an ancestor.

    `expected_population.columns` must include `axis` and may include other
    grouping columns. Every output group must match a population key, even when
    missing members count as zero. The population detects suppressed members
    absent from the table. Missing or null axis members raise
    `rollup_not_summable` unless `missing_declared_as_zero=True`. Then both
    count as zero. Refusal reports name at most 10 absent members.

    `RollupNotSummableError` checks in order: facet axis, missing or
    non-summable axis, duplicate input grain, inhomogeneous pass-through
    columns, ancestor overlap, missing members, and non-finite totals. A
    missing `value_column` raises `ColumnUnknownError` before row processing.
    Invalid population columns or undescribed group keys raise `ValueError`.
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
        if c in classification.facet_axis_columns or c == _STATUS_COLUMN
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
        # Position of each kept column WITHIN a group's key tuple
        # (`grouping_positions` order), so a group's key can be projected
        # onto the same columns without re-deriving them per group.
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
            # Built ONCE per group and reused across every value's walk below
            # -- `_first_ancestor_in` excludes `start` from a match inline,
            # so this same frozenset is passed as-is to every call rather
            # than a fresh `axis_values - {value}` copy built per value.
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
        # Runs regardless of `missing_declared_as_zero`: a row group the
        # population has no member for at all is not a missingness question
        # -- the population does not describe this table -- so it is
        # refused here even when absent members elsewhere count as zero.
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
    output_rows.sort(key=lambda r: tuple(_cell_sort_key(c) for c in r))

    return Table(columns=output_columns, rows=tuple(output_rows))


@dataclass(frozen=True)
class _GroupbySumFoldPlan:
    """The facts a `groupby_sum` stage of `groupby_codes.collapse_codes` reads by column
    before it codes any row: the grouping columns' positions, the output columns, and (when
    `expected_population` is given) the population lookup its membership check reads from.
    Built by `_plan_groupby_sum_fold`.
    """

    columns: tuple[str, ...]
    grouping_positions: tuple[int, ...]
    output_columns: tuple[str, ...]
    population_index: dict[tuple, list[object]]
    other_population_columns: tuple[str, ...]


def _plan_groupby_sum_fold(
    columns: Sequence[str],
    *,
    axis: str,
    classification: ColumnClassification,
    summable_axes: frozenset[str],
    value_column: str,
    expected_population: ExpectedPopulation | None,
) -> _GroupbySumFoldPlan:
    """Validates `axis`/`value_column` against `columns`, the two
    row-content-independent preconditions `groupby_sum` checks before any
    row is read (`not_declared_summable`: `axis` absent from `columns` or not
    in `summable_axes`; a missing `value_column`), and derives the column
    positions a fold stage reads.

    `expected_population`, when given, must include `axis` among its
    columns and no column outside this call's grouping columns (raises
    `ValueError` otherwise). `population_index` is then
    `expected_population.members` keyed by each member's non-axis column
    values, with every axis member sharing a key collected under that key: what a membership check
    reads to tell "this member never
    appeared" from "this member was never expected".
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
        if c in classification.facet_axis_columns or c == _STATUS_COLUMN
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

    return _GroupbySumFoldPlan(
        columns=tuple(columns),
        grouping_positions=grouping_positions,
        output_columns=output_columns,
        population_index=population_index,
        other_population_columns=other_population_columns,
    )


def select_columns(
    table: TableLike, *, keep: Sequence[str], classification: ColumnClassification
) -> Table:
    """Select columns in `keep` order. Missing names raise `ColumnUnknownError`.
    omitted present grain, unit, or provenance columns raise
    `ColumnNotDroppableError` in table-column order.
    """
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


def _fill_lookup_columns(
    table: TableLike,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
    parties: Mapping[str, PartyRow] | None = None,
    per_row: bool = True,
) -> tuple[Table, tuple[MaterialisationWarning, ...]]:
    """Append one `{entity_column}_{field}` column per request, in request
    order. Missing refs or fields become empty cells. Each affected request
    gets an `enrichment_unavailable` warning with its empty-cell count.
    Callers validate entity columns, field names, and duplicate requests.

    With `parties` (the code index's rows), a party field's cell (`PARTY_FIELDS`) is `party_cell` of
    the row's party on its entity column's axis (`row_party_cell`) for the row's `provenance` and
    the year of its `time_period`, so `party_whole` reads `true` only in the dataset and years a
    whole total's marker applies (`PartyRow.whole`). With `per_row` false every row of a party
    takes one cell, as a pivot reads it (`pivot_party_cell`): its kind and class over the
    `provenance` cells of the table's rows with that party, and `party_whole` for no dataset and
    year. Where a table has no `provenance` or `time_period`
    column, or a row no readable value in one, the `party_whole` cell of a party with whole markers
    is empty (`dfo_data_tools.materialise.reads.enrichment.whole_cell`). Without `parties` the cell comes from `lookup`
    like every field. Only a cell `lookup_cell` reads as absent counts as missing.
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
    # A table repeats each party, year and provenance across rows, so each party cell is read
    # once per table.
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
    """The `provenance` cells of the rows of `table` containing each ref, by (entity column,
    ref), for the entity columns `requests` asks a party field of. Empty for a table without
    a `provenance` column."""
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
    """The `field_name` cell `lookup` gives `ref`. `None` when it gives none: a `ref` that is not
    text, or one `lookup` lacks or has no such field for. An empty string is a value, such as
    the `party_class` of a total with no single class, so it counts as
    no miss."""
    if not isinstance(ref, str):
        return None
    return lookup.get(ref, {}).get(field_name)
