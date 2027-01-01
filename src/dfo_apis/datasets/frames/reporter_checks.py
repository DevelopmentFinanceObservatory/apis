from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_apis.datasets.frames.groupby import (
    CODES_COLUMN,
    SERIES_PROVENANCE_COLUMN,
    STAT_VAR_COLUMN,
    TOTAL_COLUMN,
    aligned,
    assert_held_within_filed,
    bare_dcid,
    counts,
    distinct_stat_vars,
    filed_counts,
    held_stat_vars,
    leading_year,
    role_column,
    row_codes,
    summed,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.schema import RoleNames


_REPORTER_COLUMN = "__reporter"


_YEAR_COLUMN = "__year"


_SERIES_COLUMN = "__series"


class MemberCoverage:
    """`index` returns the bound release's `CoverageIndex`, read once, so one collapse reads one
    release. `scope` of `None` selects every member.
    """

    __slots__ = ("_index", "_read", "scope")

    def __init__(
        self, *, index: Callable[[], CoverageIndex], scope: frozenset[str] | None = None
    ) -> None:
        self._read = index
        self._index: CoverageIndex | None = None
        self.scope = scope

    def index(self) -> CoverageIndex:
        if self._index is None:
            self._index = self._read()
        return self._index


@dataclass(frozen=True, slots=True)
class _Located:
    """Where coverage files the expected members of the short totals. A `None` filer is a facet
    naming no provenance.
    """

    index: CoverageIndex
    refs: Mapping[str, str]
    names: Mapping[str, RoleNames]
    unlocatable: frozenset[str]
    rows: pa.Table
    filers: pa.Table
    any_filer: pa.Table


class ReporterCheck:
    """Notes the rows a collapse sums, for a dataset declaring
    `members_report_overlapping_accounts`, and refuses totals missing a member whose absence
    reads unknown.

    An absent member filed by some provenance reads zero when every one of them in the request's
    scope has data that year. One no member files reads zero when every reporter of the total's rows
    does. One that cannot be placed, or is filed by a facet naming no provenance, reads unknown.
    """

    def __init__(
        self,
        *,
        cell_columns: Sequence[str],
        members: Iterable[str],
        lookup: Mapping[str, Mapping[str, str]],
        kept_code_systems: Sequence[str],
        selection: Mapping[str, frozenset[str]] | None = None,
        reads_zero: Callable[[str | None, int | None], bool] | None = None,
        coverage: MemberCoverage | None = None,
        member_provenances: Iterable[str] = (),
        overlapping: frozenset[str],
    ) -> None:
        self.cell_columns = tuple(cell_columns)
        self._lookup = lookup
        self._kept = tuple(kept_code_systems)
        self._selection = selection
        self._reads_zero = reads_zero
        self._coverage = coverage
        self._member_provenances = frozenset(member_provenances)
        self._overlapping = overlapping
        self._expected: dict[str, set[str]] = {}
        for ref in members:
            if self._selected(ref):
                self._expected.setdefault(self._codes(ref), set()).add(ref)
        self._parts: list[pa.Table] = []

    def note(
        self,
        stat_vars: pa.Array | pa.ChunkedArray,
        reporters: pa.Array | pa.ChunkedArray,
        cells: pa.Table,
    ) -> None:
        stat_vars = pc.cast(stat_vars, pa.string())
        reporters = pc.cast(reporters, pa.string())
        valid = pc.is_valid(stat_vars)
        stat_vars, reporters, cells = (
            stat_vars.filter(valid),
            reporters.filter(valid),
            cells.filter(valid),
        )
        if len(stat_vars) == 0:
            return
        refs = cast("list[str]", pc.unique(stat_vars).to_pylist())
        positions = pc.index_in(stat_vars, value_set=pa.array(refs, pa.string()))
        selected = pa.array([self._selected(ref) for ref in refs], pa.bool_()).take(positions)
        codes = pa.array([self._codes(ref) for ref in refs], pa.string()).take(positions)
        noted = (
            cells.select(list(self.cell_columns))
            .append_column(CODES_COLUMN, codes)
            .append_column(STAT_VAR_COLUMN, stat_vars)
            .append_column(_REPORTER_COLUMN, reporters)
            .filter(selected)
        )
        self._parts.append(
            noted.group_by(
                [*self.cell_columns, CODES_COLUMN, STAT_VAR_COLUMN, _REPORTER_COLUMN],
                use_threads=False,
            ).aggregate([])
        )

    def summed_reporters(self) -> int:
        """Reporters of the totals that add two or more of them, else 0."""
        if not self._parts:
            return 0
        noted = pa.concat_tables(self._parts, promote_options="default")
        totals = row_codes(noted, [*self.cell_columns, CODES_COLUMN])
        reporters = noted.column(_REPORTER_COLUMN)
        aggregation: tuple[str, Literal["count_distinct"], pc.CountOptions] = (
            _REPORTER_COLUMN,
            "count_distinct",
            pc.CountOptions(mode="only_valid"),
        )
        per_total = (
            pa.table({TOTAL_COLUMN: totals, _REPORTER_COLUMN: reporters})
            .group_by(TOTAL_COLUMN, use_threads=False)
            .aggregate([aggregation])
        )
        mixing = per_total.filter(
            cast(
                "pa.BooleanArray",
                pc.greater_equal(
                    per_total.column(f"{_REPORTER_COLUMN}_count_distinct"),
                    pa.scalar(2, pa.int64()),
                ),
            )
        ).column(TOTAL_COLUMN)
        if len(mixing) == 0:
            return 0
        summed = reporters.filter(pc.is_in(totals, value_set=mixing.combine_chunks()))
        return len(pc.unique(summed).drop_null())

    def framed_reporters(self) -> int:
        """Members of the overlap policy named by any noted row."""
        if not self._parts:
            return 0
        reporters = pa.chunked_array(
            [part.column(_REPORTER_COLUMN) for part in self._parts], type=pa.string()
        )
        return len(named_reporters(reporters, self._overlapping))

    def refuse_unknown_absence(self) -> None:
        """A no-op without `reads_zero`, and run after the `stat_var` fold checks its preconditions.
        It counts per total and filer, so no coverage row of an unobserved group is listed.

        Raises:
            RollupNotSummableError: `missing_members`.
        """
        if self._reads_zero is None or not self._parts:
            return
        noted = pa.concat_tables(self._parts, promote_options="default")
        noted = noted.append_column(
            TOTAL_COLUMN, row_codes(noted, [*self.cell_columns, CODES_COLUMN])
        )
        short = self._short_totals(noted)
        if short is None:
            return
        rows = self._with_years(
            noted.filter(pc.is_in(noted.column(TOTAL_COLUMN), value_set=short.column(0)))
        )
        located = None if self._coverage is None else self._locate(self._coverage.index(), rows)
        if located is not None:
            self._refuse_unlocatable(located)
            self._refuse_filed(located)
        self._refuse_unfiled(rows, short, located)

    def _short_totals(self, noted: pa.Table) -> pa.Table | None:
        pair_columns = [CODES_COLUMN, STAT_VAR_COLUMN]
        pairs = [(codes, ref) for codes, refs in self._expected.items() for ref in refs]
        expected_pairs = pa.table(
            {
                CODES_COLUMN: pa.array([codes for codes, _ in pairs], pa.string()),
                STAT_VAR_COLUMN: pa.array([ref for _, ref in pairs], pa.string()),
            }
        )
        pair_codes = row_codes(
            pa.concat_tables(
                [noted.select(pair_columns).cast(expected_pairs.schema), expected_pairs]
            ),
            pair_columns,
        )
        rows = noted.num_rows
        expected_pair = pc.is_in(pair_codes.slice(0, rows), value_set=pair_codes.slice(rows))
        codes_order = list(self._expected)
        expected_count = pa.array(
            [len(self._expected[codes]) for codes in codes_order], pa.int64()
        ).take(
            pc.index_in(noted.column(CODES_COLUMN), value_set=pa.array(codes_order, pa.string()))
        )
        member = pc.if_else(expected_pair, pair_codes.slice(0, rows), pa.scalar(None, pa.int64()))
        counted: tuple[str, Literal["count_distinct"], pc.CountOptions] = (
            "member",
            "count_distinct",
            pc.CountOptions(mode="only_valid"),
        )
        highest: tuple[str, Literal["max"], None] = ("expected", "max", None)
        per_total = (
            pa.table(
                {
                    TOTAL_COLUMN: noted.column(TOTAL_COLUMN),
                    "member": member,
                    "expected": expected_count,
                }
            )
            .group_by(TOTAL_COLUMN, use_threads=False)
            .aggregate([counted, highest])
            .rename_columns([TOTAL_COLUMN, "observed", "expected"])
        )
        short = per_total.filter(
            cast(
                "pa.BooleanArray",
                pc.less(per_total.column("observed"), per_total.column("expected")),
            )
        )
        return short if short.num_rows else None

    def _with_years(self, rows: pa.Table) -> pa.Table:
        periods = rows.column(self.cell_columns[-1]).combine_chunks()
        distinct = pc.unique(periods)
        years = pa.array([leading_year(period) for period in distinct.to_pylist()], pa.int64())
        return rows.append_column(
            _YEAR_COLUMN, years.take(pc.index_in(periods, value_set=distinct))
        )

    def _locate(self, index: CoverageIndex, rows: pa.Table) -> _Located:
        """Statistical variables sharing coverage role names are one part. Parts are disjoint, so
        their counts add.
        """
        by_variable = {bare_dcid(ref): ref for refs in self._expected.values() for ref in refs}
        covered = {v: index.role_names.get(v) for v in by_variable if index.covers(v)}
        names = {v: found for v, found in covered.items() if found is not None}
        group_ids = {codes: group for group, codes in enumerate(self._expected)}
        codes_by_group = pa.array(list(self._expected), pa.string())
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in names.items():
            parts.setdefault(found, []).append(variable)
        totals = self._totals(rows)
        filers: list[pa.Table] = []
        any_filer: list[pa.Table] = []
        for found, variables in parts.items():
            key_columns, bound, open_roles = self._part_key(found, rows)
            refs = pa.array([by_variable[v] for v in variables], pa.string())
            queries = (
                rows.filter(pc.is_in(rows.column(STAT_VAR_COLUMN), value_set=refs))
                .select([TOTAL_COLUMN, STAT_VAR_COLUMN, *key_columns])
                .group_by([TOTAL_COLUMN, STAT_VAR_COLUMN, *key_columns], use_threads=False)
                .aggregate([])
            )
            counted = index.series_filers(
                variables={v: group_ids[self._codes(by_variable[v])] for v in variables},
                provenances=self._member_provenances,
                bound=bound,
                open_roles=open_roles,
                observed=self._observed_series(queries, found),
            )
            counts = counted.counts
            key = [*key_columns, CODES_COLUMN]
            count_keys = pa.table(
                {
                    **{
                        column: pc.cast(
                            counts.column("donor" if column == found.donor else "recipient"),
                            rows.schema.field(column).type,
                        )
                        for column in key_columns
                    },
                    CODES_COLUMN: codes_by_group.take(counts.column("group")),
                }
            )
            series = row_codes(
                pa.concat_tables([totals.select(key), count_keys], promote_options="default"), key
            )
            at_totals = pa.table(
                {
                    _SERIES_COLUMN: series.slice(totals.num_rows),
                    SERIES_PROVENANCE_COLUMN: counts.column(SERIES_PROVENANCE_COLUMN),
                    "filed": counts.column("series"),
                    "key_filed": counts.column("key_series"),
                }
            ).join(
                pa.table(
                    {
                        _SERIES_COLUMN: series.slice(0, totals.num_rows),
                        TOTAL_COLUMN: totals.column(TOTAL_COLUMN),
                    }
                ),
                keys=_SERIES_COLUMN,
                join_type="inner",
            )
            filers.append(
                filed_counts(at_totals, [TOTAL_COLUMN, SERIES_PROVENANCE_COLUMN], "filed")
            )
            highest: tuple[str, Literal["max"], None] = ("key_filed", "max", None)
            any_filer.append(
                filed_counts(
                    at_totals.group_by(TOTAL_COLUMN, use_threads=False).aggregate([highest]),
                    [TOTAL_COLUMN],
                    "key_filed_max",
                )
            )
            observed = counted.observed.column("observed")
            held = pa.table(
                {
                    TOTAL_COLUMN: queries.column(TOTAL_COLUMN).take(observed),
                    STAT_VAR_COLUMN: queries.column(STAT_VAR_COLUMN).take(observed),
                    SERIES_PROVENANCE_COLUMN: counted.observed.column(SERIES_PROVENANCE_COLUMN),
                }
            )
            filers.append(held_stat_vars(held, [TOTAL_COLUMN, SERIES_PROVENANCE_COLUMN]))
            any_filer.append(held_stat_vars(held, [TOTAL_COLUMN]))
        return _Located(
            index=index,
            refs=by_variable,
            names=names,
            unlocatable=frozenset(by_variable[v] for v, found in covered.items() if found is None),
            rows=rows,
            filers=summed(filers, [TOTAL_COLUMN, SERIES_PROVENANCE_COLUMN]),
            any_filer=summed(any_filer, [TOTAL_COLUMN]),
        )

    def _part_key(
        self, names: RoleNames, rows: pa.Table
    ) -> tuple[tuple[str, ...], dict[Role, frozenset[str]], tuple[Role, ...]]:
        """The cell columns, values and open roles a part keys a total by. An open role matches any
        value, a role the variables lack is `ABSENT_ENTITY`, and a cell column with no role
        matches any.
        """
        role_columns = self.cell_columns[:-1]
        key_columns: list[str] = []
        bound: dict[Role, frozenset[str]] = {}
        open_roles: list[Role] = []
        roles: tuple[Role, ...] = ("donor", "recipient")
        for role in roles:
            column = role_column(names, role)
            if column is None:
                bound[role] = frozenset({ABSENT_ENTITY})
            elif column in role_columns:
                key_columns.append(column)
                bound[role] = frozenset(
                    cast("list[str]", pc.unique(rows.column(column)).drop_null().to_pylist())
                )
            else:
                open_roles.append(role)
        return tuple(key_columns), bound, tuple(open_roles)

    def _observed_series(self, queries: pa.Table, names: RoleNames) -> pa.Table:
        refs = queries.column(STAT_VAR_COLUMN).combine_chunks()
        distinct = pc.unique(refs)
        bare = pa.array(
            [bare_dcid(ref) for ref in cast("list[str]", distinct.to_pylist())], pa.string()
        )
        roles: dict[str, pa.Array | pa.ChunkedArray] = {}
        for role in ("donor", "recipient"):
            column = names.donor if role == "donor" else names.recipient
            if column is None:
                roles[role] = pa.array([ABSENT_ENTITY] * queries.num_rows, pa.string())
            elif column in queries.column_names:
                roles[role] = pc.cast(queries.column(column), pa.string())
            else:
                roles[role] = pa.nulls(queries.num_rows, pa.string())
        return pa.table(
            {
                "variable": bare.take(pc.index_in(refs, value_set=distinct)),
                "donor": roles["donor"],
                "recipient": roles["recipient"],
            }
        )

    def _read_zero(self, table: pa.Table, column: str) -> pa.BooleanArray:
        assert self._reads_zero is not None
        keys = [column, _YEAR_COLUMN]
        pairs = table.select(keys).group_by(keys, use_threads=False).aggregate([]).select(keys)
        verdicts = pa.array(
            [
                self._reads_zero(provenance, year)
                for provenance, year in zip(
                    pairs.column(column).to_pylist(),
                    pairs.column(_YEAR_COLUMN).to_pylist(),
                    strict=True,
                )
            ],
            pa.bool_(),
        )
        codes = row_codes(
            pa.concat_tables([table.select(keys), pairs], promote_options="default"), keys
        )
        rows = table.num_rows
        return verdicts.take(pc.index_in(codes.slice(0, rows), value_set=codes.slice(rows)))

    def _totals(self, rows: pa.Table) -> pa.Table:
        columns = [
            *self.cell_columns,
            TOTAL_COLUMN,
            _YEAR_COLUMN,
            CODES_COLUMN,
            *([_SERIES_COLUMN] if _SERIES_COLUMN in rows.column_names else []),
        ]
        return rows.select(columns).group_by(columns, use_threads=False).aggregate([])

    def _filed_absences(self, located: _Located) -> pa.Table:
        filed = counts(located.filers.column("filed"))
        held = counts(located.filers.column("held"))
        assert_held_within_filed(located.filers, filed, held)
        absences = located.filers.filter(pa.array(filed > held))
        totals = self._totals(located.rows)
        at = pc.index_in(
            absences.column(TOTAL_COLUMN), value_set=totals.column(TOTAL_COLUMN).combine_chunks()
        )
        return totals.take(at).append_column(
            SERIES_PROVENANCE_COLUMN, absences.column(SERIES_PROVENANCE_COLUMN)
        )

    def _refuse_unlocatable(self, located: _Located) -> None:
        if not located.unlocatable:
            return
        unlocatable = pa.array(sorted(located.unlocatable), pa.string())
        counts = {codes: len(refs & located.unlocatable) for codes, refs in self._expected.items()}
        totals = self._totals(located.rows)
        expected = np.array(
            [counts[c] for c in cast("list[str]", totals.column(CODES_COLUMN).to_pylist())],
            dtype=np.int64,
        )
        held = (
            located.rows.filter(
                pc.is_in(located.rows.column(STAT_VAR_COLUMN), value_set=unlocatable)
            )
            .group_by(TOTAL_COLUMN, use_threads=False)
            .aggregate([distinct_stat_vars()])
            .rename_columns([TOTAL_COLUMN, "held"])
        )
        missing = expected - aligned(totals.column(TOTAL_COLUMN), held, TOTAL_COLUMN, "held")
        if not (missing > 0).any():
            return
        (row,) = python_rows(totals.filter(pa.array(missing > 0)).slice(0, 1))
        absent = (
            self._expected.get(cast(str, row[CODES_COLUMN]), set()) & located.unlocatable
        ) - self._observed_refs(located.rows, row)
        raise self._refusal(self._first_absent(absent, row), row)

    def _refuse_filed(self, located: _Located) -> None:
        """A filer refuses when it is in scope with no data that year, or names no provenance."""
        absences = self._filed_absences(located)
        assert self._coverage is not None
        unnamed = pc.is_null(absences.column(SERIES_PROVENANCE_COLUMN))
        scope = self._coverage.scope
        if scope is not None:
            in_scope = pc.is_in(
                absences.column(SERIES_PROVENANCE_COLUMN),
                value_set=pa.array(sorted(scope), pa.string()),
            )
            absences = absences.filter(cast("pa.BooleanArray", pc.or_(unnamed, in_scope)))
            unnamed = pc.is_null(absences.column(SERIES_PROVENANCE_COLUMN))
        if absences.num_rows == 0:
            return
        unread = pc.invert(self._read_zero(absences, SERIES_PROVENANCE_COLUMN))
        unknown = absences.filter(cast("pa.BooleanArray", pc.or_(unnamed, unread)))
        if unknown.num_rows == 0:
            return
        order: list[tuple[str, Literal["ascending", "descending"]]] = [
            (column, "ascending") for column in (*self.cell_columns, SERIES_PROVENANCE_COLUMN)
        ]
        (row,) = python_rows(unknown.sort_by(order).slice(0, 1))
        provenance = row[SERIES_PROVENANCE_COLUMN]
        observed = self._observed_refs(located.rows, row)
        absent = {
            ref
            for ref, filers in self._filed_at(located, row).items()
            if provenance in filers and ref not in observed
        }
        raise self._refusal(self._first_absent(absent, row), row)

    def _refuse_unfiled(self, rows: pa.Table, short: pa.Table, located: _Located | None) -> None:
        totals = self._totals(rows)
        total_codes = totals.column(TOTAL_COLUMN)
        missing = aligned(total_codes, short, TOTAL_COLUMN, "expected") - aligned(
            total_codes, short, TOTAL_COLUMN, "observed"
        )
        if located is not None:
            filed = aligned(total_codes, located.any_filer, TOTAL_COLUMN, "filed")
            held = aligned(total_codes, located.any_filer, TOTAL_COLUMN, "held")
            assert_held_within_filed(totals, filed, held)
            missing -= filed - held
        unfiled = totals.filter(pa.array(missing > 0)).column(TOTAL_COLUMN)
        if len(unfiled) == 0:
            return
        reporter_columns = [TOTAL_COLUMN, _REPORTER_COLUMN, _YEAR_COLUMN]
        reporters = (
            rows.filter(pc.is_in(rows.column(TOTAL_COLUMN), value_set=unfiled.combine_chunks()))
            .select(reporter_columns)
            .group_by(reporter_columns, use_threads=False)
            .aggregate([])
        )
        unknown = reporters.filter(pc.invert(self._read_zero(reporters, _REPORTER_COLUMN)))
        if unknown.num_rows == 0:
            return
        total = pc.min(unknown.column(TOTAL_COLUMN))
        (row,) = python_rows(totals.filter(pc.equal(totals.column(TOTAL_COLUMN), total)))
        filed_refs = set() if located is None else set(self._filed_at(located, row))
        absent = (
            self._expected.get(cast(str, row[CODES_COLUMN]), set())
            - self._observed_refs(rows, row)
            - filed_refs
        )
        raise self._refusal(self._first_absent(absent, row), row)

    def _first_absent(self, absent: set[str], row: Mapping[str, object]) -> str:
        cell = {column: row[column] for column in self.cell_columns}
        assert absent, (
            f"the short total {cell!r} with codes {row[CODES_COLUMN]!r} counted a missing "
            "member that a read of that total alone does not find"
        )
        return min(absent)

    def _observed_refs(self, rows: pa.Table, total: Mapping[str, object]) -> set[str]:
        held = rows.filter(
            pc.equal(rows.column(TOTAL_COLUMN), pa.scalar(total[TOTAL_COLUMN], pa.int64()))
        )
        return set(cast("list[str]", held.column(STAT_VAR_COLUMN).to_pylist()))

    def _filed_at(
        self, located: _Located, total: Mapping[str, object]
    ) -> dict[str, set[str | None]]:
        codes = total[CODES_COLUMN]
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in located.names.items():
            if self._codes(located.refs[variable]) == codes:
                parts.setdefault(found, []).append(variable)
        filed: dict[str, set[str | None]] = {}
        roles: tuple[Role, ...] = ("donor", "recipient")
        for found, variables in parts.items():
            bound: dict[Role, frozenset[str]] = {}
            for role in roles:
                column = role_column(found, role)
                if column is None:
                    bound[role] = frozenset({ABSENT_ENTITY})
                elif column in self.cell_columns:
                    value = total[column]
                    bound[role] = frozenset({value}) if isinstance(value, str) else frozenset()
            held = located.index.series_provenances(variables=variables, bound=bound)
            for variable, provenance in zip(
                cast("list[str]", held.column("variable").to_pylist()),
                cast("list[str | None]", held.column(SERIES_PROVENANCE_COLUMN).to_pylist()),  # ty: ignore[redundant-cast]  # SUM_FOLD_VERSION pins this code
                strict=True,
            ):
                if provenance is None or provenance in self._member_provenances:
                    filed.setdefault(located.refs[variable], set()).add(provenance)
        return filed

    def _refusal(self, member: str, row: Mapping[str, object]) -> RollupNotSummableError:
        cell = {column: row[column] for column in self.cell_columns}
        return RollupNotSummableError(
            f"groupby axis {STAT_VAR_COLUMN!r} refused: expected member {member!r} "
            f"never appears in the cell {cell!r}, and its reporting organisation holds no "
            "observation in that year, so its absence there is unknown rather than zero",
            axis=STAT_VAR_COLUMN,
            precondition="missing_members",
        )

    def _codes(self, ref: str) -> str:
        codes = self._lookup.get(ref, {})
        return json.dumps([codes.get(code_system) for code_system in self._kept])

    def _selected(self, ref: str) -> bool:
        if self._selection is None:
            return True
        codes = self._lookup.get(ref, {})
        return all(codes.get(axis) in kept for axis, kept in self._selection.items())


def python_rows(table: pa.Table) -> list[dict[str, object]]:
    return table.to_pylist()
