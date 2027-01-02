"""Validates `groupby.by` and derives each frame's collapse axes: the decoded axes declared
summable, less `by`. Kept axes group by code dcid, so two codes sharing a label stay two rows.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import unit_codes

from dfo_apis.datasets.frames.decode import build_decode_plan, distinct_string_cells
from dfo_data_tools.indexes.code_index.model.composites import (
    component_of,
    components_splice,
    components_sum,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeSystemDeclaration,
    CompositeDeclaration,
    StatVarRow,
    summable_axes,
)
from dfo_data_tools.materialise.frames.columnar import grouped_in_row_order
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table, TableLike
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.declared_roles import KNOWN_ROLE_NAMES

if TYPE_CHECKING:
    from dfo_apis.datasets.models.options import GroupbyOptions
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role
    from dfo_data_tools.indexes.series_coverage.schema import RoleNames

STAT_VAR_COLUMN = "stat_var"
_STAT_VAR_REF_PREFIX = "dcid:"
"""Must match `decode`'s prefix, stripped before a table ref matches `index.statvars`."""

# Mirrors `dfo_data_tools.materialise.output.reshape`, kept here to avoid importing the grammar
# package. `value` stays valid in `by`.
_ALWAYS_PRESENT_COLUMNS: frozenset[str] = frozenset(
    ("time_period", "value", "unit", "measurementMethod", PROVENANCE_COLUMN, "status")
)


def bare_dcid(ref: str) -> str:
    return ref.removeprefix(_STAT_VAR_REF_PREFIX)


def declared_axes_present(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> frozenset[str]:
    return summable_axes(declarations) & frozenset(decoded_code_systems)


def collapse_axes(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    keep = frozenset(by)
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    return tuple(sorted(present - keep))


def unsummed_axes(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    return tuple(sorted(frozenset(decoded_code_systems) - summable_axes(declarations)))


def levels_in_frame(
    *, levels: Mapping[str, int] | None, decoded_code_systems: Sequence[str]
) -> dict[str, int]:
    decoded = frozenset(decoded_code_systems)
    return {axis: depth for axis, depth in (levels or {}).items() if axis in decoded}


def selected_stat_vars(
    lookup: Mapping[str, Mapping[str, str]],
    *,
    codes: Mapping[str, Sequence[str]] | None,
    decoded_code_systems: Sequence[str],
) -> frozenset[str] | None:
    """The `StatVar` refs `groupby.codes` selects, or `None` when `codes` names no axis of the
    frame. `lookup` must already be rolled up to `levels`.
    """
    decoded = frozenset(decoded_code_systems)
    in_frame = {
        axis: frozenset(listed) for axis, listed in (codes or {}).items() if axis in decoded
    }
    if not in_frame:
        return None
    return frozenset(
        ref
        for ref, cells in lookup.items()
        if all(cells.get(axis) in listed for axis, listed in in_frame.items())
    )


def selected_contributors(
    contributors: Iterable[str],
    *,
    index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None,
    levels: Mapping[str, int] | None = None,
) -> list[str]:
    """The `contributors` a groupby sums, as the render selects them."""
    refs = list(contributors)
    if not codes:
        return refs
    lookup: dict[str, dict[str, str]] = {}
    for ref in refs:
        statvar = index.statvar_by_dcid(bare_dcid(ref))
        lookup[ref] = dict(statvar.constraint_properties) if statvar is not None else {}
    if levels:
        lookup = roll_up_levels(lookup, index=index, levels=levels)
    carried = sorted({axis for cells in lookup.values() for axis in cells})
    selected = selected_stat_vars(lookup, codes=codes, decoded_code_systems=carried)
    return refs if selected is None else [ref for ref in refs if ref in selected]


def sums_components(*, by: Sequence[str], composite: CompositeDeclaration | None) -> bool:
    """Whether the groupby adds a stacked composite's components into one total. They are parts of
    one total by declaration, so they sum with or without a summable axis.
    """
    return composite is not None and components_sum(composite) and STAT_VAR_COLUMN not in by


def splices_components(*, by: Sequence[str], composite: CompositeDeclaration | None) -> bool:
    """Whether the groupby splices a composite's components, one serving each cell."""
    return composite is not None and components_splice(composite) and STAT_VAR_COLUMN not in by


def sums_stat_vars(
    *,
    by: Sequence[str],
    levels: Mapping[str, int] | None,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    composite: CompositeDeclaration | None = None,
) -> bool:
    return (
        bool(
            collapse_axes(
                by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
            )
        )
        or rekeys_stat_vars(
            by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
        )
        or bool(levels_in_frame(levels=levels, decoded_code_systems=decoded_code_systems))
        or sums_components(by=by, composite=composite)
        or splices_components(by=by, composite=composite)
    )


_COMPONENT_COLUMN = "__component"
CODES_COLUMN = "__codes"


class SpliceCheck:
    """Checks a spliced composite's rows, so each cell is served by one component, noting Arrow
    group-bys per chunk to avoid a Python object per row.

    `refuse_structure` reads every row whatever `selection` keeps. During a splice the folds read an
    absent member as no row, since components differ, so `refuse_missing` applies the missing-member
    rule per supplying component and must run after the `stat_var` fold's preconditions.

    Raises:
        RollupNotSummableError: From the `refuse_` methods.
    """

    def __init__(
        self,
        composite: CompositeDeclaration,
        *,
        index: CodeIndex,
        cell_columns: Sequence[str],
        members: Iterable[str],
        lookup: Mapping[str, Mapping[str, str]],
        kept_code_systems: Sequence[str],
        missing_reads_zero: bool,
        selection: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        self._composite = composite
        self._index = index
        self.cell_columns = tuple(cell_columns)
        self._lookup = lookup
        self._kept = tuple(kept_code_systems)
        self._missing_reads_zero = missing_reads_zero
        self._selection = selection
        self._component_of: dict[str, str | None] = {}
        self._unknown: str | None = None
        self._expected: dict[tuple[str, str], set[str]] = {}
        for ref in members:
            component = self._component(ref)
            if component is not None and self._selected(ref):
                self._expected.setdefault((component, self._codes(ref)), set()).add(ref)
        self._cell_parts: list[pa.Table] = []
        self._member_parts: list[pa.Table] = []
        self._null_rows = 0

    def note(self, stat_vars: pa.Array | pa.ChunkedArray, cells: pa.Table) -> None:
        stat_vars = pc.cast(stat_vars, pa.string())
        if stat_vars.null_count:
            if self._selection is None:
                self._null_rows += stat_vars.null_count
            valid = pc.is_valid(stat_vars)
            stat_vars, cells = stat_vars.filter(valid), cells.filter(valid)
        if len(stat_vars) == 0:
            return
        refs = cast("list[str]", pc.unique(stat_vars).to_pylist())
        positions = pc.index_in(stat_vars, value_set=pa.array(refs, pa.string()))
        components = pa.array([self._component(ref) for ref in refs], pa.string()).take(positions)
        keyed = cells.select(list(self.cell_columns)).append_column(_COMPONENT_COLUMN, components)
        self._cell_parts.append(
            grouped_in_row_order(keyed, keys=[*self.cell_columns, _COMPONENT_COLUMN])
        )
        if self._missing_reads_zero:
            return
        selected = pa.array([self._selected(ref) for ref in refs], pa.bool_()).take(positions)
        codes = pa.array([self._codes(ref) for ref in refs], pa.string()).take(positions)
        members = (
            keyed.append_column(CODES_COLUMN, codes)
            .append_column(STAT_VAR_COLUMN, stat_vars)
            .filter(selected)
        )
        self._member_parts.append(
            grouped_in_row_order(
                members,
                keys=[*self.cell_columns, _COMPONENT_COLUMN, CODES_COLUMN, STAT_VAR_COLUMN],
            )
        )

    def refuse_structure(self) -> None:
        if self._unknown is not None:
            raise RollupNotSummableError(
                f"groupby axis {STAT_VAR_COLUMN!r} refused: {self._unknown!r} is a member of "
                f"no one component of the spliced composite {self._composite.provenance!r}, "
                "so no cell can be read as one component's",
                axis=STAT_VAR_COLUMN,
                precondition="spliced_component_unknown",
            )
        if not self._cell_parts:
            return
        held = grouped_in_row_order(
            pa.concat_tables(self._cell_parts, promote_options="default"),
            keys=self.cell_columns,
            aggregations=[(_COMPONENT_COLUMN, "distinct")],
        )
        lengths = cast(
            "pa.Int32Array",
            pc.list_value_length(held.column(f"{_COMPONENT_COLUMN}_distinct").combine_chunks()),
        )
        overlapping = held.filter(
            cast("pa.BooleanArray", pc.greater(lengths, pa.scalar(1, pa.int32())))
        )
        if overlapping.num_rows == 0:
            return
        first = overlapping.slice(0, 1).to_pylist()[0]
        roles = sorted(first.pop(f"{_COMPONENT_COLUMN}_distinct"))
        raise RollupNotSummableError(
            f"groupby axis {STAT_VAR_COLUMN!r} refused: the spliced composite "
            f"{self._composite.provenance!r} serves one component in each cell, but the cell "
            f"{first!r} holds rows of {roles!r}, so the frame's components overlap and their "
            "values are not added",
            axis=STAT_VAR_COLUMN,
            precondition="spliced_overlap",
            cell=first,
        )

    def refuse_missing(self) -> None:
        if self._missing_reads_zero:
            return
        if self._null_rows:
            raise RollupNotSummableError(
                f"groupby axis {STAT_VAR_COLUMN!r} refused: {self._null_rows} row(s) of the "
                f"spliced composite {self._composite.provenance!r} hold no {STAT_VAR_COLUMN!r} "
                "(a null/suppressed member), and the source has not declared missing members "
                "as zero",
                axis=STAT_VAR_COLUMN,
                precondition="missing_members",
            )
        if not self._member_parts:
            return
        groups = grouped_in_row_order(
            pa.concat_tables(self._member_parts, promote_options="default"),
            keys=[*self.cell_columns, _COMPONENT_COLUMN, CODES_COLUMN],
            aggregations=[(STAT_VAR_COLUMN, "distinct")],
        )
        for group in groups.to_pylist():
            observed = set(group.pop(f"{STAT_VAR_COLUMN}_distinct"))
            component = group.pop(_COMPONENT_COLUMN)
            expected = self._expected.get((component, group.pop(CODES_COLUMN)), set())
            if absent := expected - observed:
                raise RollupNotSummableError(
                    f"groupby axis {STAT_VAR_COLUMN!r} refused: expected member(s) "
                    f"{tuple(sorted(absent))!r} of the spliced composite's component "
                    f"{component!r} never appear in the cell {group!r}, and the source has "
                    "not declared missing members as zero",
                    axis=STAT_VAR_COLUMN,
                    precondition="missing_members",
                    cell=group,
                )

    def _codes(self, ref: str) -> str:
        codes = self._lookup.get(ref, {})
        return json.dumps([codes.get(code_system) for code_system in self._kept])

    def _selected(self, ref: str) -> bool:
        if self._selection is None:
            return True
        codes = self._lookup.get(ref, {})
        return all(codes.get(axis) in kept for axis, kept in self._selection.items())

    def _component(self, ref: str) -> str | None:
        if ref not in self._component_of:
            row = self._index.statvar_by_dcid(bare_dcid(ref))
            role = component_of(self._composite, row) if row is not None else None
            self._component_of[ref] = role
            if role is None and self._unknown is None:
                self._unknown = ref
        return self._component_of[ref]


TOTAL_COLUMN = "__total"
SERIES_PROVENANCE_COLUMN = "provenance"


def role_column(names: RoleNames, role: Role) -> str | None:
    return names.donor if role == "donor" else names.recipient


_FILED_COUNTS = ("filed", "held")
_SUM: Literal["sum"] = "sum"


def filed_counts(table: pa.Table, keys: Sequence[str], column: str) -> pa.Table:
    return pa.table(
        {
            **{key: table.column(key) for key in keys},
            "filed": pc.cast(table.column(column), pa.int64()),
            "held": pa.array(np.zeros(table.num_rows, dtype=np.int64)),
        }
    )


def held_stat_vars(table: pa.Table, keys: Sequence[str]) -> pa.Table:
    counted = table.group_by(list(keys), use_threads=False).aggregate([distinct_stat_vars()])
    return pa.table(
        {
            **{key: counted.column(key) for key in keys},
            "filed": pa.array(np.zeros(counted.num_rows, dtype=np.int64)),
            "held": counted.column(f"{STAT_VAR_COLUMN}_count_distinct"),
        }
    )


def summed(tables: Sequence[pa.Table], keys: Sequence[str]) -> pa.Table:
    types = {TOTAL_COLUMN: pa.int64(), SERIES_PROVENANCE_COLUMN: pa.string()}
    schema = pa.schema(
        [*((key, types[key]) for key in keys), *((count, pa.int64()) for count in _FILED_COUNTS)]
    )
    if not tables:
        return schema.empty_table()
    summed = (
        pa.concat_tables([table.cast(schema) for table in tables])
        .group_by(list(keys), use_threads=False)
        .aggregate([(count, _SUM) for count in _FILED_COUNTS])
    )
    return pa.table(
        {
            **{key: summed.column(key) for key in keys},
            **{count: summed.column(f"{count}_sum") for count in _FILED_COUNTS},
        }
    )


def assert_held_within_filed(table: pa.Table, filed: np.ndarray, held: np.ndarray) -> None:
    over = held > filed
    if over.any():
        first = int(np.flatnonzero(over)[0])
        total = table.column(TOTAL_COLUMN).slice(first, 1).to_pylist()[0]
        raise AssertionError(
            f"the short total {total!r} holds {int(held[over][0])} StatVar(s) filed at its key, "
            f"more than the {int(filed[over][0])} its filers file there"
        )


def distinct_stat_vars() -> tuple[str, Literal["count_distinct"], pc.CountOptions]:
    return (STAT_VAR_COLUMN, "count_distinct", pc.CountOptions(mode="only_valid"))


def counts(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Null reads as 0."""
    return np.nan_to_num(column.to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.int64)


def aligned(
    keys: pa.ChunkedArray, table: pa.Table, key_column: str, value_column: str
) -> np.ndarray:
    """0 where `table` has no such key."""
    positions = pc.index_in(keys, value_set=table.column(key_column).combine_chunks())
    return counts(table.column(value_column).take(positions))


def row_codes(table: pa.Table, columns: Sequence[str]) -> pa.Int64Array:
    """One code per row, equal exactly where every one of `columns` has the same value or null."""
    return cast(
        "pa.Int64Array",
        unit_codes(
            pa.StructArray.from_arrays(
                [table.column(column).combine_chunks() for column in columns], names=list(columns)
            )
        ).codes,
    )


def leading_year(period: object) -> int | None:
    if not isinstance(period, str):
        return None
    try:
        return int(period[:4])
    except ValueError:
        return None


def rekeys_stat_vars(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> bool:
    """Whether the groupby reads one `stat_var` keyed by the axes `by` keeps. With all of them kept
    it sums nothing and still re-keys.
    """
    return STAT_VAR_COLUMN not in by and bool(
        declared_axes_present(decoded_code_systems=decoded_code_systems, declarations=declarations)
    )


def kept_axes(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    return tuple(sorted(present & frozenset(by)))


def yields_grammar_frame(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    lookup: Mapping[str, Mapping[str, str]],
    components: bool = False,
) -> bool:
    """Whether the sum leaves a grammar frame: it decodes a summable axis or `components` are added
    or spliced, and every unsummed axis has one value across the members.
    """
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    if not present and not components:
        return False
    return all(
        len({cells.get(code_system) for cells in lookup.values()}) == 1
        for code_system in unsummed_axes(
            decoded_code_systems=decoded_code_systems, declarations=declarations
        )
    )


def roll_up_levels(
    lookup: Mapping[str, Mapping[str, str]],
    *,
    index: CodeIndex,
    levels: Mapping[str, int],
) -> dict[str, dict[str, str]]:
    """`lookup` with each level axis's code replaced by its ancestor at that depth. A shallower code
    keeps its dcid. An ancestor with no code row drops the cell, which `refuse_decode_gaps`
    refuses.
    """
    bare_dcids = {bare_dcid(ref) for ref in lookup}
    statvar_by_dcid = {row.dcid: row for row in index.statvars if row.dcid in bare_dcids}
    rolled: dict[str, dict[str, str]] = {}
    for ref, cells in lookup.items():
        new_cells = dict(cells)
        statvar = statvar_by_dcid.get(bare_dcid(ref))
        for code_system, depth in levels.items():
            code = statvar.constraint_properties.get(code_system) if statvar else None
            if code is None or code_system not in cells:
                continue
            ancestor = index.ancestor_at_depth(code, depth)
            if ancestor is None:
                continue
            if index.code_by_dcid(ancestor) is None:
                del new_cells[code_system]
            else:
                new_cells[code_system] = ancestor
        rolled[ref] = new_cells
    return rolled


def recorded_fold_groups(
    *,
    by: Sequence[str],
    levels: Mapping[str, int] | None,
    rows: int,
    profile: OutputProfile,
    resolved_stat_var_refs: Sequence[str],
    index: CodeIndex,
) -> int:
    """An upper bound, from records alone, on the groups a groupby keeps of a stored frame of `rows`
    rows.

    The traced statistical variables narrow it only where the profile records every `StatVar` of the
    frame among them (`OutputProfile.stat_vars_within_trace`). Returns `rows` when `by` keeps
    `stat_var` or a counted column has no distinct count.
    """
    if STAT_VAR_COLUMN in by:
        return rows
    tuples = _profiled_stat_vars(profile)
    if tuples is None:
        return rows
    if profile.stat_vars_within_trace:
        traced = _traced_code_tuples(by, levels=levels, refs=resolved_stat_var_refs, index=index)
        if traced is not None:
            tuples = min(tuples, traced)
    groups = tuples
    for column in profile.columns:
        if column.kind not in ("grain", "role") or column.name == STAT_VAR_COLUMN:
            continue
        if column.distinct is None:
            return rows
        groups *= column.distinct
    return min(rows, groups)


def recorded_stat_var_bound(
    profile: OutputProfile | None, *, traced: Callable[[], int | None]
) -> int | None:
    """The most statistical variables the frame has by the records, or `None`. The trace's count
    applies only where the build recorded every `StatVar` of the frame in the trace.
    """
    counted = _profiled_stat_vars(profile)
    if counted is None or profile is None or not profile.stat_vars_within_trace:
        return counted
    bound = traced()
    return counted if bound is None else min(counted, bound)


def _profiled_stat_vars(profile: OutputProfile | None) -> int | None:
    if profile is None:
        return None
    return next(
        (
            column.distinct
            for column in profile.columns
            if column.name == STAT_VAR_COLUMN and column.kind in ("grain", "role")
        ),
        None,
    )


def _traced_code_tuples(
    by: Sequence[str],
    *,
    levels: Mapping[str, int] | None,
    refs: Sequence[str],
    index: CodeIndex,
) -> int | None:
    plan = build_decode_plan(Table(columns=(), rows=()), index=index, extra_refs=refs)
    if plan is None:
        return None
    decoded = tuple(code_system for _column, code_system in plan.requests)
    lookup: Mapping[str, Mapping[str, str]] = plan.lookup
    rolled = levels_in_frame(levels=levels, decoded_code_systems=decoded)
    if rolled:
        lookup = roll_up_levels(lookup, index=index, levels=rolled)
    summed = frozenset(
        collapse_axes(by=by, decoded_code_systems=decoded, declarations=index.declarations)
    )
    kept = tuple(code_system for code_system in decoded if code_system not in summed)
    tuples = {tuple(cells.get(code_system) for code_system in kept) for cells in lookup.values()}
    tuples.add((None,) * len(kept))
    return len(tuples)


def contributing_dcids(table: TableLike) -> frozenset[str]:
    """The statistical variables with rows, read before `stat_var` collapses."""
    if STAT_VAR_COLUMN not in table.columns:
        return frozenset()
    return frozenset(distinct_string_cells(table, STAT_VAR_COLUMN))


def refuse_stat_var_collision(
    table: TableLike,
    *,
    index: CodeIndex,
    decoded_code_systems: Sequence[str],
    composite: CompositeDeclaration | None = None,
) -> None:
    """Once `stat_var` collapses, only decoded axes tell rows apart, and population type and
    measured property are outside them. So refuse statistical variables alike on every decoded
    axis, even where their rows differ, unless each is a member of a different component of
    `composite`.

    Raises:
        RollupNotSummableError: `stat_var_ambiguous`.
    """
    if STAT_VAR_COLUMN not in table.columns:
        return
    pos = table.columns.index(STAT_VAR_COLUMN)
    bare_dcids: set[str] = set()
    for row in table.rows:
        cell = row[pos]
        if isinstance(cell, str):
            bare_dcids.add(bare_dcid(cell))
    statvar_by_dcid = {row.dcid: row for row in index.statvars if row.dcid in bare_dcids}

    sorted_systems = sorted(decoded_code_systems)
    groups: dict[tuple[str | None, ...], set[str]] = {}
    for row in statvar_by_dcid.values():
        key = tuple(row.constraint_properties.get(code_system) for code_system in sorted_systems)
        groups.setdefault(key, set()).add(row.dcid)

    for dcids in groups.values():
        if len(dcids) > 1 and not _one_per_component(dcids, composite, statvar_by_dcid):
            named = ", ".join(sorted(dcids))
            raise RollupNotSummableError(
                f"groupby axis 'stat_var' refused: StatVar(s) {named} decode to the same "
                f"values across {tuple(sorted_systems)!r} but are distinct measures; "
                "collapsing stat_var would merge them with no discriminating column left",
                axis=STAT_VAR_COLUMN,
                precondition="stat_var_ambiguous",
            )


def adds_stat_vars(
    contributors: Iterable[str],
    *,
    index: CodeIndex,
    kept: Sequence[str],
    levels: Mapping[str, int],
    components: bool,
    composite: CompositeDeclaration | None = None,
) -> bool:
    """Whether the collapse adds statistical variables together, as opposed to only re-keying them.
    In a splice only members of one component that share kept codes add.
    """
    spliced = composite is not None and composite.kind == "spliced"
    if levels or (components and not spliced):
        return True
    seen: set[tuple[str | None, ...]] = set()
    for ref in contributors:
        statvar = index.statvar_by_dcid(bare_dcid(ref))
        codes = statvar.constraint_properties if statvar is not None else {}
        key = tuple(codes.get(axis) for axis in kept)
        if spliced:
            assert composite is not None
            role = component_of(composite, statvar) if statvar is not None else None
            if role is None:
                # A `StatVar` no component serves reads as added; `SpliceCheck` refuses it at the
                # mint.
                return True
            key = (role, *key)
        if key in seen:
            return True
        seen.add(key)
    return False


def _one_per_component(
    dcids: Iterable[str],
    composite: CompositeDeclaration | None,
    statvar_by_dcid: Mapping[str, StatVarRow],
) -> bool:
    if composite is None:
        return False
    roles = [component_of(composite, statvar_by_dcid[dcid]) for dcid in dcids]
    return None not in roles and len(set(roles)) == len(roles)


def refuse_unknown_by_axes(
    *, by: Sequence[str], declarations: Mapping[str, CodeSystemDeclaration]
) -> None:
    """A known axis this frame omits is valid, since the check is deployment-wide.

    Raises:
        RollupNotSummableError: `not_declared_summable`.
    """
    known = (
        summable_axes(declarations) | KNOWN_ROLE_NAMES | {STAT_VAR_COLUMN} | _ALWAYS_PRESENT_COLUMNS
    )
    for name in by:
        if name not in known:
            raise RollupNotSummableError(
                f"groupby.by names {name!r}, which this deployment declares neither a "
                "summable code system, a role name, nor a column every frame carries",
                axis=name,
                precondition="not_declared_summable",
            )


def refuse_decode_gaps(
    *, lookup: Mapping[str, Mapping[str, str]], refs: Iterable[str], code_systems: Sequence[str]
) -> None:
    """A declared absence has a value. A lookup miss becomes an empty cell, which could merge
    distinct statistical variables, so every ref is checked, zero-row members included.

    Raises:
        RollupNotSummableError: `index_gap`.
    """
    missing: list[str] = []
    for ref in sorted(set(refs)):
        cells = lookup.get(ref, {})
        missing.extend(
            f"{ref}/{code_system}" for code_system in code_systems if code_system not in cells
        )
    if missing:
        raise RollupNotSummableError(
            f"groupby axis 'stat_var' refused: {', '.join(missing)} have no decoded value "
            "(a genuine code-index gap rather than a declared absence), and merging an "
            "undecoded StatVar into a rollup could silently combine distinct measures",
            axis=STAT_VAR_COLUMN,
            precondition="index_gap",
        )


def refuse_provenance_disagreement(*, provenance_refs: Sequence[str]) -> None:
    """Datasets differ on whether an absent observation counts as zero, so a sum over several is
    refused.

    Raises:
        RollupNotSummableError: `provenance_disagreement`.
    """
    distinct = sorted(set(provenance_refs))
    if len(distinct) > 1:
        raise RollupNotSummableError(
            f"groupby refused: this frame's rows come from {len(distinct)} distinct "
            f"datasets ({', '.join(distinct)}), and whether an absent member counts as "
            "zero is a per-source declaration -- a summed group spanning sources that could "
            "disagree on it cannot be resolved to one answer",
            axis="provenance",
            precondition="provenance_disagreement",
        )


def latest_window_spans_years(applied_window: Mapping[str, object] | None) -> bool:
    return (
        applied_window is not None
        and applied_window.get("kind") == "latest"
        and applied_window.get("start_year") != applied_window.get("end_year")
    )


def refuse_mixed_latest_sum(applied_window: Mapping[str, object] | None) -> None:
    """Refuse a sum over a stored `latest` frame spanning several years: its statistical variables
    are at different years, which the sum would add under one label.

    Raises:
        RollupNotSummableError: `latest_mixed_years`.
    """
    if applied_window is None or not latest_window_spans_years(applied_window):
        return
    start, end = applied_window.get("start_year"), applied_window.get("end_year")
    raise RollupNotSummableError(
        f"groupby refused: this version is a stored latest frame whose window spans several "
        f"years, {start} to {end}, so a sum across its StatVars would add figures of different "
        f"years; ask for one year, such as {end}, or read the spec again for a version whose "
        "latest window serves one year for every StatVar",
        axis=STAT_VAR_COLUMN,
        precondition="latest_mixed_years",
    )


def refuse_stored_mixed_latest_sum(
    groupby: GroupbyOptions | None, applied_window: Mapping[str, object] | None
) -> None:
    """`refuse_mixed_latest_sum` for a stored rendering, which is served without a render. Any
    groupby is checked, since one keeping `stat_var` still adds members on the axes it sums.
    """
    if groupby is not None:
        refuse_mixed_latest_sum(applied_window)


SUMMED_READ_BY: tuple[str, ...] = ("time_period",)


def lacks_summable_axis(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> bool:
    return STAT_VAR_COLUMN not in by and not declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )


def refuse_no_summable_axis(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    contributors: int,
) -> None:
    """Raises:
    RollupNotSummableError: `no_summable_axis`, for several contributors and no axis to add over.
    """
    if contributors > 1 and lacks_summable_axis(
        by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
    ):
        raise RollupNotSummableError(
            f"groupby.by omits {STAT_VAR_COLUMN!r} but this frame decodes no "
            "declared-summable axis to collapse its contributing StatVars over; "
            "this family's members carry no summable axis, so they cannot be summed",
            axis=STAT_VAR_COLUMN,
            precondition="no_summable_axis",
        )


def refuse_frameless_sum(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    lookup: Mapping[str, Mapping[str, str]],
    components: bool = False,
) -> None:
    """Refuse a sum written as a frame-layout file that would be no grammar frame, by the same rule
    as `yields_grammar_frame`, so an analysis root that meets it is read unsummed.

    Raises:
        RollupNotSummableError: `unsummed_axis_values` or `no_summable_axis`.
    """
    if yields_grammar_frame(
        decoded_code_systems=decoded_code_systems,
        declarations=declarations,
        lookup=lookup,
        components=components,
    ):
        return
    for code_system in unsummed_axes(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    ):
        if len({cells.get(code_system) for cells in lookup.values()}) > 1:
            raise RollupNotSummableError(
                f"groupby refused for a frame-layout file: the axis {code_system!r}, which no "
                "sum collapses, holds several values across the members, so the sum is no "
                "grammar frame",
                axis=code_system,
                precondition="unsummed_axis_values",
            )
    raise RollupNotSummableError(
        "groupby refused for a frame-layout file: this frame decodes no declared-summable "
        "axis to collapse its StatVars over, so the sum is no grammar frame",
        axis=STAT_VAR_COLUMN,
        precondition="no_summable_axis",
    )


def refuse_groupby_stat_vars(
    stat_vars: Iterable[str],
    *,
    sums: bool,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    index: CodeIndex,
    composite: CompositeDeclaration | None,
) -> None:
    distinct = sorted(set(stat_vars))
    if not sums:
        refuse_no_summable_axis(
            by=by,
            decoded_code_systems=decoded_code_systems,
            declarations=index.declarations,
            contributors=len(distinct),
        )
        return
    refuse_stat_var_collision(
        Table(columns=(STAT_VAR_COLUMN,), rows=tuple((ref,) for ref in distinct)),
        index=index,
        decoded_code_systems=decoded_code_systems,
        composite=composite,
    )
