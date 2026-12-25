"""Composes a composite definition's component materialisations into one frame.

A composite provenance (`dfo_data_tools.indexes.code_index.model.types.CompositeDeclaration`) names the observation group it is
served from. Each component materialises through `pipeline.materialise_group` alone, and
`compose_components` makes one result of them:

- A stacked composite serves the years every component's table covers in the coverage
  snapshot (`read_table_years`) and every component that reads a missing row as unknown
  has a row in for some of the frame's keys, read from the rows the mint read for them
  (`stacked_years`), inside the requested window. Rows of other years are dropped, and each
  component's summary names the years it lost (`dropped_years`). Search states the same
  rule from the coverage snapshot alone (`read_component_years`,
  `dfo_apis.search.scope.composite.served_components`). Table years come from the snapshot on both
  sides, so a year no observation group of the table has in the snapshot (one a source published
  before the snapshot rebuilt) is dropped and named in `dropped_years`, while a year the
  table has for another key and the rows have for this one can appear in the mint before
  Search states it. A spliced composite serves each
  component's rows in its declared years.
- A component leaves out the rows of a year its conversion lacks an exchange rate for
  (`MaterialisationRequest.leave_out_missing_rates`). Such a year counts as held, so the
  composite's years are those its rows would give, and one the composite serves refuses with
  `rate_coverage_gap` (`_refuse_rate_gaps`). The rows of the other years are counted in the
  component's summary (`rate_missing`).
- Inside those years, each member of a component whose absence reads as zero
  (`ComponentRecipe.zero_absent`) gets a row of value 0 in every cell, a role tuple and
  period, that another component fills and it does not. Outside them no zero row is
  written, so a year a component does not cover is missing. A zero row states the unit its
  cell's rows state, its component's where that component has the cell, and the
  member's measurement method, so a cell's rows share one unit when the components'
  conversions agree on it. A zero-filling component with no row at all copies another
  component's row, with the one method its facet selection names, or none. Each component is converted before it is composed, and a
  converted zero is a zero in its cell's unit. A component without
  the flag contributes nothing where it has no row, and neither does a member its facet
  group election left out (`MaterialisationResult.unserved_members`), whose observation group sit under
  another source, unit or method.
- Every row includes the composite provenance. `stat_var` keeps naming the component's member,
  so the rows of two components never share a grain and no row is a total.

The frame keeps `row_sort_key` order by construction. Every row of one `stat_var` comes from
one component, and `stat_var` leads the sort key (`dfo_frame_grammar.grammar.derive_columns`),
so the composed frame is each component's rows of one member at a time, merged across
components by `stat_var` alone. It is composed once: the pass that hashes it also counts it,
folds its observation group statistics and output profile, and writes it as Parquet, one row group per
composed chunk (`COMPOSED_CHUNK_TARGET_ROWS`), which every later pass reads
(`frame_build.ParquetFrameChunks`). The output profile is measured and its role columns' graph
fields are left to read (`profile.MeasuredProfile`), so composing reads no graph.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
    Frame,
    array_kernel,
    unit_codes,
    widen_frame_table,
)
from dfo_frame_grammar.arrow import build_frame_from_arrow

from dfo_data_tools.indexes.binding.catalogue import pinned_reads
from dfo_data_tools.indexes.code_index.model.types import (
    ComponentRecipe,
    ComponentRole,
    CompositeDeclaration,
    PartyRow,
)
from dfo_data_tools.indexes.code_index.views.members import (
    SourceNotInFamily,
    identity_family_query,
    index_family,
    pinned_refs,
)
from dfo_data_tools.indexes.series_coverage.coverage_types import AXIS_COVERAGE_ROLES
from dfo_data_tools.materialise.facets.held_runs import merged_runs
from dfo_data_tools.materialise.frames.content_version import (
    mint_version_from_digest,
    stream_frame_sha256,
)
from dfo_data_tools.materialise.frames.frame_build import ParquetFrameSink, build_frame
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.profile import OutputProfileFold
from dfo_data_tools.materialise.rates.recipes import RateCoverageGapError
from dfo_data_tools.materialise.run import request as run_request
from dfo_data_tools.materialise.run.dependencies import Dependencies, members_digest
from dfo_data_tools.materialise.run.finish import (
    clamped_years,
    code_warning,
    conversion_trace,
    coverage_below_scope_warning,
    currency_unmapped_omitted_warning,
    deflator_missing_omitted_warning,
    plain_role_bindings,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError, ZeroRowUnitError
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    RequestedWindow,
    compute_applied_window,
)
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.composites import ComponentIdentity
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.conversion.convert import RateOmission
    from dfo_data_tools.materialise.run.request import (
        MaterialisationRequest,
        MaterialisationResult,
    )

_PROVENANCE_AXIS = "provenance"
_UNIT_AXIS = "unit"
_METHOD_AXIS = "measurementMethod"
_UNIT_COLUMN = "unit"
_METHOD_COLUMN = "measurementMethod"
_YEARS_LABEL = "years"
# The codes `compose_components` states anew over the composed frame. Every other component
# warning passes through once per distinct code and message.
_RESTATED_CODES = frozenset(
    (
        "empty_result",
        "coverage_below_scope",
        "currency_unmapped_omitted",
        "deflator_missing_omitted",
    )
)

_EMPTY_RUN = pa.table({STAT_VAR_COLUMN: pa.array([], type=pa.string())})
"""A member run with no row, which `_composed_chunks` skips."""

COMPOSED_CHUNK_TARGET_ROWS = 100_000
"""Composed members are joined into chunks of about this many rows, as a component's own frame
is (`generation._FRAME_CHUNK_TARGET_ROWS`). Every pass over a chunk (its frame build, hash,
statistics, profile and Parquet write) has a fixed Arrow cost of about 4 ms, and a composite
like total ODA composes some 600 members of about 76 rows each, so a chunk per member spends
most of the pass on that fixed cost. A member stays whole, so a series never spans two chunks,
as `statistics.SeriesStatisticsSink` requires. A member whose cells carry a conversion recipe has
a wider `unit` struct than one without, so each member's table is widened to the recipe layout
(`widen_frame_table`) before the members join."""


@dataclass(frozen=True, slots=True)
class ComponentYears:
    """The years one component of a stacked composite reads: those its table covers under
    any place (`table_years`), and, for a component that reads a missing row as unknown,
    those it has an observation group in for the frame's keys, which Search reads from the coverage
    snapshot (`held_years`, `read_component_years`) and the mint from the rows it read
    (`compose_components`). `held` is None for a zero-filling component
    (`ComponentRecipe.zero_absent`), whose zero rows fill the places it lacks, so its years
    are its table's."""

    table: frozenset[int]
    held: frozenset[int] | None


@dataclass(frozen=True)
class ComponentResult:
    """One component's materialisation: its role and recipe, the requests it read, the
    result `pipeline.materialise_group` returned for them, and, in a stacked composite, the
    years its table covers in the coverage snapshot (`read_table_years`), None in a spliced
    one."""

    role: ComponentRole
    recipe: ComponentRecipe
    requests: Sequence[MaterialisationRequest]
    result: MaterialisationResult
    table_years: frozenset[int] | None


def family_variables(index: CodeIndex, identity: Mapping[str, object]) -> list[str]:
    """The statistical variables of the index family `identity` reads (`dfo_data_tools.indexes.code_index.views.members.index_family`).
    Empty for a family the index does not decide, or one its named dataset does not
    publish."""
    try:
        family = index_family(index, identity_family_query(index, identity))
    except SourceNotInFamily:
        return []
    if family is None:
        return []
    return [row.dcid for row in family.rows]


def bound_roles(identity: Mapping[str, object]) -> BoundRoles:
    """The places `identity` binds on each coverage role, every entities key read by the
    coverage role of the flow axis it names (`role_key_axis`, `AXIS_COVERAGE_ROLES`), as
    `dfo_data_tools.indexes.code_index.model.composites` binds a component's destinations."""
    entities = cast("Mapping[str, Sequence[str]]", identity.get("entities") or {})
    bound: dict[Role, frozenset[str]] = {}
    for key, dcids in entities.items():
        axis = role_key_axis(key)
        if axis is not None and dcids:
            role = AXIS_COVERAGE_ROLES[axis]
            bound[role] = bound.get(role, frozenset()) | frozenset(dcids)
    return bound


def table_years(
    index: CodeIndex, coverage: CoverageIndex, identity: Mapping[str, object]
) -> frozenset[int]:
    """Return years with data anywhere in the component table's index family
    (`family_variables`). Read `coverage` under the caller's source scope and use
    `window_include` to decide which excluded rows count."""
    variables = family_variables(index, identity)
    if not variables:
        return frozenset()
    return coverage.years_held(variables=variables, include=window_include(identity))


def held_years(
    index: CodeIndex, coverage: CoverageIndex, identity: Mapping[str, object]
) -> frozenset[int]:
    """Return years with data in the index family (`family_variables`) at the component's
    bound places (`bound_roles`). Read the whole snapshot under the caller's source scope.
    Use `window_include` to decide which excluded rows count, as in
    `CoverageIndex.series_by_year`."""
    variables = family_variables(index, identity)
    if not variables:
        return frozenset()
    return coverage.years_held(
        variables=variables, bound=bound_roles(identity), include=window_include(identity)
    )


def window_include(identity: Mapping[str, object]) -> frozenset[str]:
    """The kinds of excluded rows the `requested_window` of `identity` opts in to
    (`window.RequestedWindow.include`), empty for a window naming none."""
    window = cast("Mapping[str, object]", identity.get("requested_window") or {})
    return frozenset(cast("Sequence[str]", window.get("include") or ()))


def component_reads(identity: Mapping[str, object]) -> AbstractContextManager[object]:
    """Binds the caller's catalogue with no source scope but the provenances component
    `identity` pins (`dfo_data_tools.indexes.code_index.views.members.pinned_refs`, `dfo_data_tools.indexes.binding.catalogue.pinned_reads`),
    whatever source scope the caller reads under, as a Datasets mint of the composite reads
    the component's rows. Raises `dfo_data_tools.indexes.binding.catalogue.CatalogueNotBound` for a component that
    pins provenances with no catalogue bound to the caller's context."""
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    return pinned_reads(frozenset(pinned_refs(facets)) or None)


def read_table_years(
    index: CodeIndex, coverage: CoverageIndex, component: ComponentIdentity
) -> frozenset[int]:
    """The years `component`'s table covers in `coverage` (`table_years`), under the
    provenances its identity pins alone (`component_reads`), as the mint reads its rows."""
    with component_reads(component.identity):
        return table_years(index, coverage, component.identity)


def read_component_years(
    index: CodeIndex, coverage: CoverageIndex, component: ComponentIdentity
) -> ComponentYears:
    """Read a stacked component's table years from the coverage snapshot under the
    provenances its identity pins (`component_reads`). If missing rows count as unknown,
    also read the years with data at its bound places. Search uses these years, while the
    mint gets the years with data from its rows (`compose_components`)."""
    with component_reads(component.identity):
        return ComponentYears(
            table=table_years(index, coverage, component.identity),
            held=(
                None
                if component.recipe.zero_absent
                else held_years(index, coverage, component.identity)
            ),
        )


def stacked_years(components: Iterable[ComponentYears]) -> frozenset[int]:
    """The years a stacked composite serves: those every component's table covers, in which
    every component that reads a missing row as unknown has an observation group under some of the
    frame's places. The rule reads the frame as a whole, the union over its keys. A year
    qualifies even if the components have data at different keys. Where one line lacks a
    cell, keep the other line's row. A zero-filling component (`held` is `None`) bounds
    the years by its table alone because its zero rows fill the places it lacks.

    Search states the years from the coverage snapshot (`read_component_years`), and the
    mint from the rows it read for the frame's keys (`compose_components`), so a year a
    source publishes before the snapshot rebuilds can appear in the mint before Search
    states it.

    A change to this rule bumps `dfo_data_tools.indexes.code_index.model.composites.STACKED_YEARS_RULE`, so stored heads
    composed under the old one re-mint."""
    return frozenset.intersection(
        *(
            component.table if component.held is None else component.table & component.held
            for component in components
        )
    )


def rows_in_years(frame_chunks: Callable[[], Iterator[Frame]], years: frozenset[int]) -> int:
    """How many rows of `frame_chunks` fall in `years`."""
    value_set = pa.array(sorted(years), pa.int64())
    return sum(
        _count_true(array_kernel("is_in", _years(frame.table), value_set=value_set))
        for frame in frame_chunks()
    )


def _count_true(mask: pa.Array) -> int:
    """How many rows `mask`, a boolean column with no null, marks."""
    return cast("int", pc.sum(mask.cast(pa.int64())).as_py() or 0)


@dataclass(frozen=True)
class ComponentSummary:
    """What one component contributed to a composed frame: the provenance it was served from,
    its content version, the years it serves in the frame as closed spans, the years
    dropped from it outside the composite's years, its members, its rows, the zero rows
    written for it, the codes of its warnings, its facet selections, and the rows its
    conversion left out for a missing rate, all in years the frame does not serve, stated only
    where it left some out."""

    role: ComponentRole
    provenance: str | None
    content_version: str
    periods: tuple[tuple[int, int], ...]
    dropped_years: tuple[int, ...]
    stat_vars: tuple[str, ...]
    rows: int
    zero_rows: int
    warnings: tuple[str, ...]
    facets: tuple[Mapping[str, object], ...]
    rate_omitted: tuple[RateOmission, ...]

    def as_trace_entry(self) -> dict[str, object]:
        entry: dict[str, object] = {
            "role": self.role,
            "provenance": self.provenance,
            "content_version": self.content_version,
            "periods": [list(span) for span in self.periods],
            "dropped_years": list(self.dropped_years),
            "stat_vars": list(self.stat_vars),
            "rows": self.rows,
            "zero_rows": self.zero_rows,
            "warnings": list(self.warnings),
            "facets": [dict(facet) for facet in self.facets],
        }
        if self.rate_omitted:
            entry["rate_missing"] = {
                "rows": sum(omission.rows for omission in self.rate_omitted),
                "years": sorted({omission.year for omission in self.rate_omitted}),
                "keys": sorted({key for omission in self.rate_omitted for key in omission.keys}),
            }
        return entry


@dataclass
class _Plan:
    """What the first pass over the components settles: the years each component's rows are
    kept in; the cells of those years (`covered`, `_COVERED_SCHEMA`), in row sort order;
    the distinct units the components' rows state, which `zero_units` codes by position;
    each zero-filling member's cells and the row its zero rows copy their measurement
    method from; and, for each zero-filling component, the cells it zero-fills with the unit
    code of its zero rows there (`_zero_units`)."""

    kept_years: dict[ComponentRole, frozenset[int]]
    held_years: dict[ComponentRole, frozenset[int]]
    covered: pa.Table
    units: list[object]
    member_cells: dict[str, pa.Array] = field(default_factory=dict)
    templates: dict[str, pa.Table] = field(default_factory=dict)
    zero_members: dict[ComponentRole, tuple[str, ...]] = field(default_factory=dict)
    zero_units: dict[ComponentRole, pa.Table] = field(default_factory=dict)


@dataclass
class _Fold:
    """What one pass over the composed chunks counts."""

    rows: int = 0
    by_stat_var: dict[str, int] = field(default_factory=dict)
    zero_rows: dict[ComponentRole, int] = field(default_factory=dict)
    years: dict[ComponentRole, set[int]] = field(default_factory=dict)
    served: dict[ComponentRole, dict[str, set[str]]] = field(default_factory=dict)
    role_values: dict[str, set[str]] = field(default_factory=dict)
    all_years: set[int] = field(default_factory=set)


def compose_components(
    components: Sequence[ComponentResult],
    *,
    composite: CompositeDeclaration,
    window: RequestedWindow,
    role_columns: Sequence[str],
    parties: Mapping[str, PartyRow],
    digest: str,
) -> MaterialisationResult:
    """One result composed from `components`, each materialised under its role, as the
    module docstring states. `window` is the composite's requested window, `role_columns`
    the role columns every component's frame has, and `digest` the composite's digest under
    the code index the run read (`dfo_data_tools.indexes.code_index.model.composites.composite_digest`), which the
    dependency fingerprint records. The result's output profile is measured, its graph fields
    left to the caller (`profile.MeasuredProfile.labelled`), so composing reads no graph.

    The frame's hash and `content_version` come from the composed chunks, in the one pass
    that composes them. The trace states
    the composite's provenance as its one provenance selection, keeps each component's
    selections in its summary (`ManifestTrace.components`), and lists every member served. A
    warning code is stated once: `coverage_below_scope` counts the requested entities any
    component leaves out of the composed frame and names, per component, how many it leaves
    out. `empty_result` stands for a composed frame with no row.

    Raises `MaterialisationUsageError` for no components, two components sharing a member,
    components with different role columns, a zero-filling member that needs zero rows and
    whose method neither its rows nor its component's one method states, or a cell
    needing zero rows whose rows state more than one unit (`_zero_units`). Raises
    `RateCoverageGapError` for a year the composite serves in which a component left out a
    row for a missing exchange rate (`_refuse_rate_gaps`)."""
    if not components:
        raise MaterialisationUsageError("compose_components requires at least one component")
    role_columns = tuple(role_columns)
    _check_components(components, role_columns=role_columns)
    plan = _plan(components, composite=composite)
    fold = _Fold()
    owner = {
        request.stat_var: component.role
        for component in components
        for request in component.requests
    }
    statistics = SeriesStatisticsSink(
        continuing=_continuations(components, composite=composite),
        component_of={
            request.stat_var.removeprefix("dcid:"): provenance
            for component in components
            if (provenance := _component_provenance(component)) is not None
            for request in component.requests
        },
    )
    profile = OutputProfileFold(role_columns=role_columns, parties=parties)
    sink = ParquetFrameSink()
    columns: list[tuple[str, ...]] = []

    def counted(chunks: Iterator[Frame]) -> Iterator[Frame]:
        for frame in chunks:
            _fold(fold, frame, owner=owner, role_columns=role_columns)
            statistics.write(compute_series_statistics_table(frame))
            profile.add(frame)
            sink.write(frame.table)
            columns[:] = [frame.columns]
            yield frame

    frame_digest = stream_frame_sha256(
        counted(
            _composed_chunks(
                components,
                plan=plan,
                composite=composite,
                role_columns=role_columns,
                zero_rows=fold.zero_rows,
            )
        )
    )
    frame_chunks = sink.finish(columns=columns[0])
    output_profile = profile.measure(frame_chunks)
    served_bounds = (min(fold.all_years), max(fold.all_years)) if fold.all_years else None
    applied = compute_applied_window(window, served_bounds)
    coverage = Coverage(
        rows=fold.rows,
        dimensions=(
            *(
                {"label": role, "count": len(fold.role_values.get(role, set()))}
                for role in role_columns
            ),
            {"label": _YEARS_LABEL, "count": len(fold.all_years)},
        ),
        window=applied.as_trace_entry() if applied is not None else None,
        entity_refs={
            **{role: frozenset(fold.role_values.get(role, set())) for role in role_columns},
            _YEARS_LABEL: frozenset(fold.all_years),
        },
    )
    summaries = tuple(_summary(component, plan=plan, fold=fold) for component in components)
    first = components[0].result
    traces = [component.result.trace for component in components]
    all_requests = [request for component in components for request in component.requests]
    family = run_request.definition_family(all_requests)
    trace = ManifestTrace(
        applied_window=coverage.window,
        graph_revision=first.trace.graph_revision,
        source_revisions=_union_entries(trace.source_revisions for trace in traces),
        resolved_stat_vars=tuple(
            {**entry, "observation_count": fold.by_stat_var.get(cast(str, entry["ref"]), 0)}
            for entry in sorted(
                (entry for trace in traces for entry in trace.resolved_stat_vars),
                key=lambda entry: cast(str, entry["ref"]),
            )
        ),
        facets=_composite_facets(traces, composite=composite),
        normalisations=(),
        conversion=conversion_trace(
            (stat_var, record)
            for component in components
            for stat_var, record in component.result.member_conversion_records.items()
            if record is not None
        ),
        frame_grammar_version=first.trace.frame_grammar_version,
        materialiser_build=first.trace.materialiser_build,
        capability_version=first.trace.capability_version,
        family=family.members,
        stub_candidates=family.stub_candidates,
        multi_valued_candidates=family.multi_valued_candidates,
        coverage_gaps=_union_entries(trace.coverage_gaps for trace in traces),
        choices=_union_entries(trace.choices for trace in traces),
        continuations=_union_entries(trace.continuations for trace in traces),
        stated_units=_union_entries(trace.stated_units for trace in traces),
        components=tuple(summary.as_trace_entry() for summary in summaries),
    )
    return run_request.MaterialisationResult(
        frame_chunks=frame_chunks,
        frame_sha256=frame_digest,
        content_version=mint_version_from_digest(frame_digest),
        trace=trace,
        coverage=coverage,
        warnings=_warnings(components, fold=fold, window=window, applied=applied),
        series_statistics=statistics.finish(),
        output_profile=output_profile,
        conversion_record=None,
        member_conversion_records={
            stat_var: record
            for component in components
            for stat_var, record in component.result.member_conversion_records.items()
        },
        dependencies=dependencies(
            components, composite=composite, requests=all_requests, digest=digest
        ),
        default_scope=tuple(
            dict.fromkeys(
                place for component in components for place in component.result.default_scope
            )
        ),
        series_conversions={
            key: conversion
            for component in components
            for key, conversion in component.result.series_conversions.items()
        },
        probe_empty=all(component.result.probe_empty for component in components),
        countries_fallback=fold.rows > 0
        and any(component.result.countries_fallback for component in components),
        year_totals=_year_totals(components, composite=composite),
        held_runs=merged_runs(
            run for component in components for run in component.result.held_runs
        ),
    )


def _year_totals(
    components: Sequence[ComponentResult], *, composite: CompositeDeclaration
) -> dict[tuple[str | None, str], YearTotals]:
    """Every component's year sums (`MaterialisationResult.year_totals`), keyed by the
    composite provenance its rows include in the composed frame."""
    totals: dict[tuple[str | None, str], YearTotals] = {}
    for component in components:
        for (_provenance, stat_var), held in component.result.year_totals.items():
            totals.setdefault((composite.provenance, stat_var), YearTotals()).add(held)
    return totals


def _check_components(
    components: Sequence[ComponentResult], *, role_columns: tuple[str, ...]
) -> None:
    """Refuse components sharing a member or a component whose requests declare other roles."""
    owners: dict[str, ComponentRole] = {}
    for component in components:
        for request in component.requests:
            if request.declared_roles != role_columns:
                raise MaterialisationUsageError(
                    f"component {component.role!r} declares roles {request.declared_roles!r}, "
                    f"not the composite's {role_columns!r}"
                )
            holder = owners.setdefault(request.stat_var, component.role)
            if holder != component.role:
                raise MaterialisationUsageError(
                    f"components {holder!r} and {component.role!r} both serve "
                    f"{request.stat_var!r}; a composite's components serve disjoint members"
                )


def _stacked_component_years(
    components: Sequence[ComponentResult], *, held: Mapping[ComponentRole, Iterable[int]]
) -> list[ComponentYears]:
    """Each stacked component's years: its table's in the coverage snapshot and, for a
    component that reads a missing row as unknown, the years its rows have in `held`, read
    for the frame's keys. Raises `MaterialisationUsageError` for a component whose table
    years were not read."""
    found: list[ComponentYears] = []
    for component in components:
        if component.table_years is None:
            raise MaterialisationUsageError(
                f"stacked component {component.role!r} carries no coverage years"
            )
        found.append(
            ComponentYears(
                table=component.table_years,
                held=None if component.recipe.zero_absent else frozenset(held[component.role]),
            )
        )
    return found


# The columns of `_cell_rows`: a row's role values (`_role_name`), period, leading year,
# member, unit code and component index, and once coded, its cell code.
_PERIOD = "period"
_YEAR = "year"
_MEMBER = "member"
_UNIT_CODE = "unit_code"
_COMPONENT = "component"
_CELL = "cell"
_ROW = "row"


def _role_name(position: int) -> str:
    """The `_cell_rows` column of the `position`-th role, named apart from the others."""
    return f"role_{position}"


def _cell_schema(roles: Sequence[str]) -> pa.Schema:
    return pa.schema(
        [
            *((_role_name(position), pa.string()) for position in range(len(roles))),
            (_PERIOD, pa.string()),
            (_YEAR, pa.int64()),
            (_MEMBER, pa.string()),
            (_UNIT_CODE, pa.int64()),
            (_COMPONENT, pa.int64()),
        ]
    )


def _cell_rows(
    table: pa.Table, *, roles: Sequence[str], component: int, units: list[object]
) -> pa.Table:
    """`table`'s rows as `_cell_schema` columns. A row's unit is its position in `units`,
    the distinct units by Python equality, which grows by each unit it has not seen."""
    coded = unit_codes(table[_UNIT_COLUMN])
    distinct = table[_UNIT_COLUMN].take(coded.first_rows).to_pylist()
    positions = pa.array([_unit_position(units, unit) for unit in distinct], type=pa.int64())
    return pa.table(
        [
            *(_flat(table[role]).cast(pa.string()) for role in roles),
            _flat(table[TIME_PERIOD_COLUMN]).cast(pa.string()),
            _years(table),
            _flat(table[STAT_VAR_COLUMN]).cast(pa.string()),
            array_kernel("take", positions, coded.codes),
            pa.repeat(pa.scalar(component, pa.int64()), table.num_rows),
        ],
        schema=_cell_schema(roles),
    )


def _unit_position(units: list[object], unit: object) -> int:
    """`unit`'s position in `units`, appended when no unit there equals it."""
    for position, known in enumerate(units):
        if known == unit:
            return position
    units.append(unit)
    return len(units) - 1


def _flat(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`values` as one array."""
    return values if isinstance(values, pa.Array) else values.combine_chunks()


def _codes(columns: Sequence[pa.Array]) -> pa.Array:
    """Dense `int64` codes for the rows' tuples of `columns` values, equal exactly when every
    column's value is, a null equal to a null."""
    combined: pa.Array | None = None
    for column in columns:
        encoded = array_kernel("dictionary_encode", column, null_encoding="encode")
        assert isinstance(encoded, pa.DictionaryArray)
        codes = encoded.indices.cast(pa.int64())
        if combined is not None:
            width = pa.scalar(len(encoded.dictionary), pa.int64())
            merged = array_kernel("add", array_kernel("multiply", combined, width), codes)
            encoded = array_kernel("dictionary_encode", merged)
            assert isinstance(encoded, pa.DictionaryArray)
            codes = encoded.indices.cast(pa.int64())
        combined = codes
    assert combined is not None
    return combined


def _runs(values: pa.Array) -> list[tuple[str, int, int]]:
    """Each run of equal consecutive `values`: its value, first row and row count."""
    encoded = array_kernel("run_end_encode", values)
    assert isinstance(encoded, pa.RunEndEncodedArray)
    ends = cast("list[int]", encoded.run_ends.to_pylist())
    starts = [0, *ends[:-1]] if ends else []
    return [
        (value, start, end - start)
        for value, start, end in zip(
            cast("list[str]", encoded.values.to_pylist()),
            starts,
            ends,
            strict=True,
        )
    ]


def _rate_omissions(component: ComponentResult) -> tuple[RateOmission, ...]:
    """The rows `component`'s conversions left out for a missing exchange rate, by member and
    year."""
    return tuple(
        omission
        for record in component.result.member_conversion_records.values()
        if record is not None
        for omission in record.rate_omitted
    )


def _refuse_rate_gaps(
    components: Sequence[ComponentResult], *, kept: Mapping[ComponentRole, frozenset[int]]
) -> None:
    """Raise `RateCoverageGapError`, naming each `currency@year` the rate table lacks, when a
    component left out a row in a year it serves (`kept`), so no served year lacks a row."""
    keys = {
        key
        for component in components
        for omission in _rate_omissions(component)
        if omission.year in kept[component.role]
        for key in omission.keys
    }
    if keys:
        raise RateCoverageGapError(
            f"conversion refuses: rate_missing for {len(keys)} entity-year key(s)",
            cause="rate_missing",
            entities=tuple(sorted(keys)),
        )


def _plan(components: Sequence[ComponentResult], *, composite: CompositeDeclaration) -> _Plan:
    """The first pass: each component's years, the composite's years, the cells of those
    years, each zero-filling member's cells and template row, and the units of its zero
    rows. A year whose rows a missing exchange rate left out counts as held, and refuses where
    the composite serves it (`_refuse_rate_gaps`). The rows are read as `_cell_rows` columns
    and their cells coded, so each per-cell fact is a grouping of codes."""
    templates: dict[str, pa.Table] = {}
    component_templates: dict[ComponentRole, dict[object, pa.Table]] = {}
    sample: pa.Table | None = None
    roles = _role_columns(components)
    units: list[object] = []
    parts: list[pa.Table] = []
    for index, component in enumerate(components):
        for frame in component.result.frame_chunks():
            table = frame.table
            if table.num_rows == 0:
                continue
            if sample is None:
                sample = table.take([0])
            parts.append(_cell_rows(table, roles=roles, component=index, units=units))
            if component.recipe.zero_absent:
                _note_templates(
                    table, templates, component_templates.setdefault(component.role, {})
                )
    rows = pa.concat_tables(parts) if parts else _cell_schema(roles).empty_table()
    cell_columns = [*(_role_name(position) for position in range(len(roles))), _PERIOD]
    cells = (
        _codes([_flat(rows[column]) for column in cell_columns])
        if rows.num_rows
        else pa.array([], pa.int64())
    )
    rows = rows.append_column(_CELL, cells).append_column(
        _ROW, pa.array(range(rows.num_rows), pa.int64())
    )

    held: dict[ComponentRole, set[int]] = {component.role: set() for component in components}
    component_years = rows.group_by([_COMPONENT, _YEAR], use_threads=False).aggregate([])
    for index, year in zip(
        cast("list[int]", component_years[_COMPONENT].to_pylist()),
        cast("list[int]", component_years[_YEAR].to_pylist()),
        strict=True,
    ):
        held[components[index].role].add(year)
    for component in components:
        held[component.role].update(omission.year for omission in _rate_omissions(component))
    if composite.kind == "stacked":
        shared = stacked_years(_stacked_component_years(components, held=held))
        kept = {component.role: shared for component in components}
    else:
        kept = {
            component.role: frozenset(
                year
                for year in held[component.role]
                if component.recipe.periods is None or component.recipe.periods.holds(year)
            )
            for component in components
        }
    _refuse_rate_gaps(components, kept=kept)
    # One row per cell, its cell code its position, then those of the kept years.
    first_rows = (
        rows.group_by(_CELL, use_threads=False)
        .aggregate([(_ROW, "min")])
        .sort_by(_CELL)[f"{_ROW}_min"]
    )
    by_cell = rows.select([_CELL, *cell_columns, _YEAR]).take(first_rows)
    kept_years = sorted(frozenset().union(*kept.values()))
    covered = by_cell.filter(
        array_kernel("is_in", _flat(by_cell[_YEAR]), value_set=pa.array(kept_years, pa.int64()))
    ).select([_CELL, *cell_columns])
    # Row sort order places a null role cell first, as `_zero_rows` sorts a member's rows.
    covered = covered.take(
        pc.sort_indices(
            covered,
            sort_keys=[(column, "ascending") for column in cell_columns],
            null_placement="at_start",
        )
    )

    zero_fill = [
        index for index, component in enumerate(components) if component.recipe.zero_absent
    ]
    member_cells = _member_cells(
        rows.filter(
            array_kernel(
                "is_in", _flat(rows[_COMPONENT]), value_set=pa.array(zero_fill, pa.int64())
            )
        )
    )
    zero_members: dict[ComponentRole, tuple[str, ...]] = {}
    for component in components:
        if not component.recipe.zero_absent:
            continue
        left_out = frozenset(component.result.unserved_members)
        members = tuple(
            sorted(
                request.stat_var
                for request in component.requests
                if request.stat_var not in left_out
            )
        )
        zero_members[component.role] = members
        by_method = component_templates.get(component.role, {})
        if not by_method and sample is not None:
            by_method = {None: _borrowed_template(component, sample)}
        for member in members:
            if member in templates or not covered.num_rows:
                continue
            if len(by_method) != 1:
                raise MaterialisationUsageError(
                    f"component {component.role!r} member {member!r} holds no row, and its "
                    f"rows state {len(by_method)} measurement methods, so its zero rows have "
                    "no method"
                )
            templates[member] = next(iter(by_method.values()))
    role_codes = pa.array(
        [list(held).index(component.role) for component in components], type=pa.int64()
    )
    cell_units = (
        pa.table(
            {
                _CELL: rows[_CELL],
                _COMPONENT: array_kernel("take", role_codes, _flat(rows[_COMPONENT])),
                _UNIT_CODE: rows[_UNIT_CODE],
            }
        )
        .group_by([_CELL, _COMPONENT, _UNIT_CODE], use_threads=False)
        .aggregate([])
    )
    return _Plan(
        kept_years=kept,
        held_years={role: frozenset(years) for role, years in held.items()},
        covered=covered,
        units=units,
        member_cells=member_cells,
        templates=templates,
        zero_members=zero_members,
        zero_units={
            role: _zero_units(
                role,
                _zero_cells(covered, members, member_cells=member_cells),
                cell_units,
                role_code=list(held).index(role),
                roles=roles,
            )
            for role, members in zero_members.items()
        },
    )


def _member_cells(rows: pa.Table) -> dict[str, pa.Array]:
    """The cell codes each member's `rows` have."""
    pairs = rows.group_by([_MEMBER, _CELL], use_threads=False).aggregate([]).sort_by(_MEMBER)
    cells = _flat(pairs[_CELL])
    return {
        member: cells.slice(start, length) for member, start, length in _runs(_flat(pairs[_MEMBER]))
    }


def _borrowed_template(component: ComponentResult, row: pa.Table) -> pa.Table:
    """`row`, another component's, as the template of zero-filling `component`'s zero rows
    when it has no row: its measurement method is the one `component`'s facet selection
    names, or none."""
    methods = {
        facet.get("ref")
        for facet in component.result.trace.facets
        if facet.get("axis") == _METHOD_AXIS
    }
    method = methods.pop() if len(methods) == 1 else None
    position = row.schema.get_field_index(_METHOD_COLUMN)
    return row.set_column(
        position, _METHOD_COLUMN, pa.array([method], type=row.schema.field(position).type)
    )


def _zero_cells(
    covered: pa.Table, members: Sequence[str], *, member_cells: Mapping[str, pa.Array]
) -> pa.Table:
    """The cells of `covered` some one of `members` has no row in, so a zero row fills,
    in `covered`'s order."""
    held = [member_cells[member] for member in members if member in member_cells]
    covered_cells = _flat(covered[_CELL])
    if not held:
        holders = pa.repeat(pa.scalar(0, pa.int64()), len(covered_cells))
    else:
        counted = (
            pa.table({_CELL: pa.concat_arrays(held)})
            .group_by(_CELL, use_threads=False)
            .aggregate([(_CELL, "count")])
        )
        holders = _at(counted, f"{_CELL}_count", covered_cells, missing=0)
    return covered.filter(array_kernel("less", holders, pa.scalar(len(members), pa.int64())))


def _at(table: pa.Table, column: str, cells: pa.Array, *, missing: int | None) -> pa.Array:
    """`table`'s `column` at each of `cells`, a cell code of `table`'s `_CELL` column, or
    `missing` where `table` lacks the cell."""
    found = array_kernel(
        "take",
        _flat(table[column]),
        array_kernel("index_in", cells, value_set=_flat(table[_CELL])),
    )
    if missing is None:
        return found
    return array_kernel("fill_null", found, pa.scalar(missing, pa.int64()))


def _zero_units(
    role: ComponentRole,
    cells: pa.Table,
    cell_units: pa.Table,
    *,
    role_code: int,
    roles: Sequence[str],
) -> pa.Table:
    """Each of `cells`, by `_CELL`, with the unit code of component `role`'s zero rows
    there (`_UNIT_CODE`): the unit its rows state in the cell, else the unit every
    other component's rows state there. `cell_units` has each distinct (cell, role code,
    unit code) of the rows. Every covered cell has a row of some component, and each
    component is converted to the unit its request settles for the cell before it is
    composed, so a zero converts to that unit. Raises `MaterialisationUsageError` for the
    first of `cells` whose rows state more than one unit."""

    def stated(units: pa.Table) -> pa.Table:
        return units.group_by(_CELL, use_threads=False).aggregate(
            [(_UNIT_CODE, "count_distinct"), (_UNIT_CODE, "min")]
        )

    own = stated(
        cell_units.filter(
            array_kernel("equal", _flat(cell_units[_COMPONENT]), pa.scalar(role_code, pa.int64()))
        )
    )
    every = stated(cell_units.select([_CELL, _UNIT_CODE]))
    cell_codes = _flat(cells[_CELL])
    own_count = _at(own, f"{_UNIT_CODE}_count_distinct", cell_codes, missing=0)
    owned = array_kernel("greater", own_count, pa.scalar(0, pa.int64()))
    count = array_kernel(
        "if_else",
        owned,
        own_count,
        _at(every, f"{_UNIT_CODE}_count_distinct", cell_codes, missing=None),
    )
    unit = array_kernel(
        "if_else",
        owned,
        _at(own, f"{_UNIT_CODE}_min", cell_codes, missing=None),
        _at(every, f"{_UNIT_CODE}_min", cell_codes, missing=None),
    )
    refused = cast(
        "list[int]",
        array_kernel(
            "indices_nonzero", array_kernel("not_equal", count, pa.scalar(1, pa.int64()))
        ).to_pylist(),
    )
    if refused:
        (row,) = cells.slice(refused[0], 1).to_pylist()
        cell = (tuple(row[_role_name(index)] for index in range(len(roles))), row[_PERIOD])
        unit_count = count[refused[0]].as_py()
        raise ZeroRowUnitError(
            f"the cell {cell!r} states {unit_count} units, so component "
            f"{role!r}'s zero rows there have no unit",
            cell=cell,
            unit_count=unit_count,
        )
    return pa.table({_CELL: cell_codes, _UNIT_CODE: unit})


def _note_templates(
    table: pa.Table,
    templates: dict[str, pa.Table],
    by_method: dict[object, pa.Table],
) -> None:
    """Record each member's last row in `table` as its template, and a row of each distinct
    measurement method of the component."""
    for member, start, length in _runs(_flat(table[STAT_VAR_COLUMN])):
        templates[member] = table.take([start + length - 1])
    methods = array_kernel(
        "dictionary_encode", _flat(table[_METHOD_COLUMN]), null_encoding="encode"
    )
    assert isinstance(methods, pa.DictionaryArray)
    first_rows = (
        pa.table(
            {
                "method": methods.indices.cast(pa.int64()),
                _ROW: pa.array(range(table.num_rows), pa.int64()),
            }
        )
        .group_by("method", use_threads=False)
        .aggregate([(_ROW, "min")])
        .sort_by("method")[f"{_ROW}_min"]
        .to_pylist()
    )
    distinct = cast("list[str | None]", methods.dictionary.to_pylist())
    for method, row in zip(distinct, cast("list[int]", first_rows), strict=True):
        if method not in by_method:
            by_method[method] = table.take([row])


def _composed_chunks(
    components: Sequence[ComponentResult],
    *,
    plan: _Plan,
    composite: CompositeDeclaration,
    role_columns: tuple[str, ...],
    zero_rows: dict[ComponentRole, int],
) -> Iterator[Frame]:
    """The composed frame in `stat_var` order, whole members joined into chunks of up to
    `COMPOSED_CHUNK_TARGET_ROWS` rows, counting each component's zero rows into
    `zero_rows`. Yields one empty chunk when no row is served."""
    streams = [
        _component_runs(component, plan=plan, role_columns=role_columns, zero_rows=zero_rows)
        for component in components
    ]
    pending: list[pa.Table] = []
    pending_rows = 0
    for _stat_var, table in heapq.merge(*streams, key=lambda run: run[0]):
        if table.num_rows == 0:
            continue
        table = widen_frame_table(table, recipe=True)
        table = table.set_column(
            table.schema.get_field_index(PROVENANCE_COLUMN),
            PROVENANCE_COLUMN,
            pa.repeat(pa.scalar(composite.provenance, pa.string()), table.num_rows),
        )
        table = table.drop_columns([STATUS_COLUMN])
        if pending and pending_rows + table.num_rows > COMPOSED_CHUNK_TARGET_ROWS:
            yield build_frame_from_arrow(pa.concat_tables(pending), role_keys=role_columns)
            pending, pending_rows = [], 0
        pending.append(table)
        pending_rows += table.num_rows
    if pending:
        yield build_frame_from_arrow(pa.concat_tables(pending), role_keys=role_columns)
    else:
        yield build_frame(role_keys=role_columns, rows=())


def _component_runs(
    component: ComponentResult,
    *,
    plan: _Plan,
    role_columns: tuple[str, ...],
    zero_rows: dict[ComponentRole, int],
) -> Iterator[tuple[str, pa.Table]]:
    """`component`'s rows in its kept years, one member at a time in `stat_var` order, each
    member of a zero-filling component with its zero rows, including members with no row.
    The zero rows written are counted into `zero_rows`."""
    kept = plan.kept_years[component.role]
    runs = _member_runs(component.result.frame_chunks, kept=kept)
    if not component.recipe.zero_absent:
        yield from runs
        return
    members = plan.zero_members[component.role]
    real = dict.fromkeys(members, False)
    for stat_var, table in heapq.merge(
        runs, ((member, None) for member in members), key=lambda run: run[0]
    ):
        if table is None and real.get(stat_var, False):
            continue
        if table is not None:
            real[stat_var] = True
        composed, written = _zero_rows(
            stat_var,
            table,
            plan=plan,
            units=plan.zero_units[component.role],
            role_columns=role_columns,
        )
        if written:
            zero_rows[component.role] = zero_rows.get(component.role, 0) + written
        yield stat_var, composed


def _member_runs(
    frame_chunks: Callable[[], Iterator[Frame]], *, kept: frozenset[int]
) -> Iterator[tuple[str, pa.Table]]:
    """Each member's rows in `kept` years, one table per member in `stat_var` order. A
    member's rows may span chunks, and they are joined before it is yielded."""
    pending: str | None = None
    parts: list[pa.Table] = []
    kept_years = pa.array(sorted(kept), pa.int64())
    for frame in frame_chunks():
        table = frame.table
        if table.num_rows == 0:
            continue
        table = table.filter(array_kernel("is_in", _years(table), value_set=kept_years))
        for stat_var, part in _stat_var_slices(table):
            if stat_var != pending and parts:
                yield cast(str, pending), pa.concat_tables(parts)
                parts = []
            pending = stat_var
            parts.append(part)
    if parts:
        yield cast(str, pending), pa.concat_tables(parts)


def _stat_var_slices(table: pa.Table) -> Iterator[tuple[str, pa.Table]]:
    """`table`, sorted by `stat_var`, sliced into one table per `stat_var`."""
    if table.num_rows == 0:
        return
    for stat_var, start, length in _runs(_flat(table[STAT_VAR_COLUMN])):
        yield stat_var, table.slice(start, length)


def _zero_rows(
    stat_var: str,
    table: pa.Table | None,
    *,
    plan: _Plan,
    units: pa.Table,
    role_columns: tuple[str, ...],
) -> tuple[pa.Table, int]:
    """`table`, the member's rows in its kept years, with a zero row for every covered cell
    the member has no row in, in row sort order, and the number of zero rows. Each zero
    row states its cell's unit, the unit `units` codes for the cell, and copies the member's template
    row's method. Zero cells differ from the member's cells in their roles or period,
    so a stable sort on those keeps the order of the member's rows."""
    held = plan.member_cells.get(stat_var)
    covered = plan.covered
    missing = (
        covered
        if held is None
        else covered.filter(
            array_kernel("invert", array_kernel("is_in", _flat(covered[_CELL]), value_set=held))
        )
    ).combine_chunks()
    if not missing.num_rows:
        return (table if table is not None else _EMPTY_RUN), 0
    count = missing.num_rows
    template = plan.templates[stat_var]
    zeros = template.take(pa.repeat(pa.scalar(0, pa.int64()), count))
    zeros = zeros.set_column(
        zeros.schema.get_field_index(STAT_VAR_COLUMN),
        STAT_VAR_COLUMN,
        pa.repeat(pa.scalar(stat_var, pa.string()), count),
    )
    for position, role in enumerate(role_columns):
        zeros = zeros.set_column(
            zeros.schema.get_field_index(role), role, missing[_role_name(position)]
        )
    zeros = zeros.set_column(
        zeros.schema.get_field_index(TIME_PERIOD_COLUMN), TIME_PERIOD_COLUMN, missing[_PERIOD]
    )
    zeros = zeros.set_column(
        zeros.schema.get_field_index(VALUE_COLUMN),
        VALUE_COLUMN,
        pa.repeat(pa.scalar(0.0, pa.float64()), count),
    )
    cell_units = _at(units, _UNIT_CODE, _flat(missing[_CELL]), missing=None)
    assert cell_units.null_count == 0  # every missing cell is one of the role's zero cells
    used = array_kernel("unique", cell_units)
    unit_index = zeros.schema.get_field_index(_UNIT_COLUMN)
    used_units = pa.array(
        [plan.units[cast("int", code)] for code in used.to_pylist()],
        type=zeros.schema.field(unit_index).type,
    )
    zeros = zeros.set_column(
        unit_index,
        _UNIT_COLUMN,
        array_kernel("take", used_units, array_kernel("index_in", cell_units, value_set=used)),
    )
    if table is None:
        return zeros, count
    joined = pa.concat_tables([table, zeros.cast(table.schema)])
    order = pc.sort_indices(
        joined,
        sort_keys=[(column, "ascending") for column in (*role_columns, TIME_PERIOD_COLUMN)],
        null_placement="at_start",
    )
    return joined.take(order), count


def _years(table: pa.Table) -> pa.Array:
    """Each row's leading year, as `int64`: a frame period starts with its four-digit year."""
    periods = _flat(table[TIME_PERIOD_COLUMN])
    return array_kernel("utf8_slice_codeunits", periods, start=0, stop=4).cast(pa.int64())


def _role_columns(components: Sequence[ComponentResult]) -> tuple[str, ...]:
    return components[0].requests[0].declared_roles


def _fold(
    fold: _Fold,
    frame: Frame,
    *,
    owner: Mapping[str, ComponentRole],
    role_columns: tuple[str, ...],
) -> None:
    """Count `frame`'s rows into `fold`: per member, per component the years and the
    entities served on each role, and the frame's distinct role values and years. `owner`
    names each member's component. Each count reads the distinct (member, value) pairs."""
    table = frame.table
    if table.num_rows == 0:
        return
    fold.rows += table.num_rows
    encoded = array_kernel("dictionary_encode", _flat(table[STAT_VAR_COLUMN]))
    assert isinstance(encoded, pa.DictionaryArray)
    members = cast("list[str]", encoded.dictionary.to_pylist())
    roles = [owner[member] for member in members]
    codes = encoded.indices.cast(pa.int64())
    counted = pc.value_counts(table[STAT_VAR_COLUMN])
    for member, count in zip(
        cast("list[str]", counted.field("values").to_pylist()),
        cast("list[int]", counted.field("counts").to_pylist()),
        strict=True,
    ):
        fold.by_stat_var[member] = fold.by_stat_var.get(member, 0) + count

    def distinct(values: pa.Array) -> Iterator[tuple[ComponentRole, object]]:
        pairs = (
            pa.table({_MEMBER: codes, "value": values})
            .group_by([_MEMBER, "value"], use_threads=False)
            .aggregate([])
        )
        for code, value in zip(
            cast("list[int]", pairs[_MEMBER].to_pylist()), pairs["value"].to_pylist(), strict=True
        ):
            yield roles[code], value

    for role, year in distinct(_years(table)):
        fold.years.setdefault(role, set()).add(cast(int, year))
        fold.all_years.add(cast(int, year))
    for column in role_columns:
        for role, value in distinct(_flat(table[column])):
            fold.served.setdefault(role, {}).setdefault(column, set()).add(cast(str, value))
            fold.role_values.setdefault(column, set()).add(cast(str, value))


def _component_provenance(component: ComponentResult) -> str | None:
    """The provenance `component` was served from: its trace's provenance selection, else
    its recipe's."""
    return next(
        (
            cast("str | None", facet.get("ref"))
            for facet in component.result.trace.facets
            if facet.get("axis") == _PROVENANCE_AXIS
        ),
        component.recipe.provenance,
    )


def _summary(component: ComponentResult, *, plan: _Plan, fold: _Fold) -> ComponentSummary:
    facets = tuple(component.result.trace.facets)
    provenance = _component_provenance(component)
    served_years = fold.years.get(component.role, set())
    return ComponentSummary(
        role=component.role,
        provenance=provenance,
        content_version=component.result.content_version,
        periods=spans(served_years),
        dropped_years=tuple(
            sorted(plan.held_years[component.role] - plan.kept_years[component.role])
        ),
        stat_vars=tuple(sorted(request.stat_var for request in component.requests)),
        rows=sum(fold.by_stat_var.get(request.stat_var, 0) for request in component.requests),
        zero_rows=fold.zero_rows.get(component.role, 0),
        warnings=tuple(dict.fromkeys(warning["code"] for warning in component.result.warnings)),
        facets=facets,
        rate_omitted=_rate_omissions(component),
    )


def spans(years: Iterable[int]) -> tuple[tuple[int, int], ...]:
    """`years` as closed spans of consecutive years, in order, as the mint's component
    summaries and Search's composite answers state them."""
    spans: list[list[int]] = []
    for year in sorted(set(years)):
        if spans and year == spans[-1][1] + 1:
            spans[-1][1] = year
        else:
            spans.append([year, year])
    return tuple((first, last) for first, last in spans)


def _composite_facets(
    traces: Sequence[ManifestTrace], *, composite: CompositeDeclaration
) -> tuple[dict[str, object], ...]:
    """The composite's provenance as its one provenance selection, then each distinct unit
    and method selection of its components, in component order."""
    entries: list[dict[str, object]] = [
        {
            "axis": _PROVENANCE_AXIS,
            "ref": composite.provenance,
            "basis": "bound",
            "default_policy": None,
            "default_policy_version": None,
            "selection_reason": f"the composite {composite.label}",
            "dispatch_facet_id": composite.provenance,
        }
    ]
    seen: set[tuple[object, object]] = set()
    for trace in traces:
        for facet in trace.facets:
            key = (facet.get("axis"), facet.get("ref"))
            if facet.get("axis") in (_UNIT_AXIS, _METHOD_AXIS) and key not in seen:
                seen.add(key)
                entries.append(dict(facet))
    return tuple(entries)


def _continuations(
    components: Sequence[ComponentResult], *, composite: CompositeDeclaration
) -> tuple[ContinuedSeries, ...]:
    """The continuations of every component's observation group, scoped to the composite provenance its
    rows include in the composed frame."""
    return tuple(
        dict.fromkeys(
            replace(series, provenance=composite.provenance)
            if series.provenance is not None
            else series
            for component in components
            for series in continued_series_of_trace(
                {
                    "facets": component.result.trace.facets,
                    "continuations": component.result.trace.continuations,
                }
            )
        )
    )


def _union_entries(groups: Iterable[Iterable[dict[str, object]]]) -> tuple[dict[str, object], ...]:
    """Every distinct entry of `groups`, in first-seen order."""
    seen: list[dict[str, object]] = []
    for group in groups:
        for entry in group:
            if entry not in seen:
                seen.append(entry)
    return tuple(seen)


def dependencies(
    components: Sequence[ComponentResult],
    *,
    composite: CompositeDeclaration,
    requests: Sequence[MaterialisationRequest],
    digest: str,
) -> Dependencies:
    """Every component's fingerprint as one: its members over every component, and each
    source, conversion source, recipe and latest year any component recorded. The window
    is the first component's, as `dependencies.refreshed_dependencies` reads the first
    request's. `imported_data` is the components' when every one records the same key, and
    `None` when any records none or another. `composites` has `composite`'s provenance and
    `digest`, the digest of the declaration it was composed by. `donor_membership` is the one
    any component records, and `stated_units` has each unit any component's members state,
    as `dependencies.refreshed_dependencies` reads them from the component requests.
    `scope_unsettled` is true when any component's is."""
    fingerprints = [component.result.dependencies for component in components]
    imported = {fingerprint.imported_data for fingerprint in fingerprints}

    def merged(name: str) -> tuple[tuple[str, object], ...]:
        pairs: dict[str, object] = {}
        for fingerprint in fingerprints:
            pairs.update(getattr(fingerprint, name))
        return tuple(sorted(pairs.items()))

    return Dependencies(
        members=members_digest(request.stat_var for request in requests),
        sources=cast("tuple[tuple[str, str | None], ...]", merged("sources")),
        conversion_sources=cast("tuple[tuple[str, str | None], ...]", merged("conversion_sources")),
        recipes=cast("tuple[tuple[str, str | None], ...]", merged("recipes")),
        window=fingerprints[0].window,
        latest_years=cast("tuple", merged("latest_years")),
        imported_data=imported.pop() if len(imported) == 1 else None,
        composites=((composite.provenance, digest),),
        donor_membership=next(
            (f.donor_membership for f in fingerprints if f.donor_membership is not None), None
        ),
        stated_units=cast("tuple[tuple[str, str], ...]", merged("stated_units")),
        scope_unsettled=any(f.scope_unsettled for f in fingerprints),
    )


def _warnings(
    components: Sequence[ComponentResult],
    *,
    fold: _Fold,
    window: RequestedWindow,
    applied: AppliedWindow | None,
) -> tuple[MaterialisationWarning, ...]:
    """The composed frame's warnings, each code once (`compose_components`)."""
    warnings: list[MaterialisationWarning] = []
    if fold.rows == 0:
        warnings.append(code_warning("empty_result"))
    unserved_by_role: dict[ComponentRole, list[str]] = {}
    for component in components:
        bound = plain_role_bindings(component.requests[0].role_bindings)
        served = fold.served.get(component.role, {})
        unserved_by_role[component.role] = sorted(
            {
                entity
                for role, entities in bound.items()
                for entity in entities
                if entity not in served.get(role, set())
            }
        )
    unserved = sorted({entity for entities in unserved_by_role.values() for entity in entities})
    off_cadence, out_of_window, unserved_members, member_count = _member_warnings(components)
    clamped = clamped_years(window, applied)
    countries_fallback = fold.rows > 0 and any(
        component.result.countries_fallback for component in components
    )
    if fold.rows and (
        unserved
        or off_cadence
        or out_of_window
        or unserved_members
        or clamped
        or countries_fallback
    ):
        warning = coverage_below_scope_warning(
            unserved,
            countries_fallback=countries_fallback,
            off_cadence=off_cadence,
            out_of_window=out_of_window,
            unserved_members=unserved_members,
            member_count=member_count,
            years=clamped,
        )
        if unserved:
            counts = ", ".join(
                f"the {role} component leaves out {len(entities)}"
                for role, entities in unserved_by_role.items()
            )
            warning = cast(
                MaterialisationWarning,
                {**warning, "message": f"{warning['message']} Of these, {counts}."},
            )
        warnings.append(warning)
    omitted = {
        entity
        for component in components
        for record in component.result.member_conversion_records.values()
        if record is not None
        for entity in record.omitted_entities
    }
    if omitted:
        warnings.append(currency_unmapped_omitted_warning(omitted))
    deflated = [
        (entity, year)
        for component in components
        for record in component.result.member_conversion_records.values()
        if record is not None
        for entity, years in record.deflator_omitted
        for year in years
    ]
    if deflated:
        warnings.append(deflator_missing_omitted_warning(deflated))
    seen = {(warning["code"], warning["message"]) for warning in warnings}
    for component in components:
        for warning in component.result.warnings:
            key = (warning["code"], warning["message"])
            if warning["code"] in _RESTATED_CODES or key in seen:
                continue
            seen.add(key)
            warnings.append(warning)
    return tuple(warnings)


def _member_warnings(
    components: Sequence[ComponentResult],
) -> tuple[list[str], list[str], list[str], int]:
    """The members any component's `coverage_below_scope` counts as off cadence, out of the
    requested years, or left out of its elected facet group, from the refs each names, and
    the members those counts are out of."""
    counted: dict[str, list[str]] = {
        "off_cadence_members": [],
        "out_of_window_members": [],
        "unserved_members": [],
    }
    member_count = 0
    for component in components:
        for warning in component.result.warnings:
            if warning["code"] != "coverage_below_scope":
                continue
            fields = cast("Mapping[str, object]", warning)
            found = {
                key: cast("Mapping[str, object]", fields[key]) for key in counted if key in fields
            }
            if found:
                member_count += cast(int, fields.get("member_count", 0))
            for key, refs in found.items():
                counted[key].extend(_counted_refs(refs))
    return (
        counted["off_cadence_members"],
        counted["out_of_window_members"],
        counted["unserved_members"],
        member_count,
    )


def _counted_refs(counted: Mapping[str, object]) -> list[str]:
    """The refs a counted field includes, followed by an empty ref for each member it counts
    and does not name, so the merged count stays exact. A field identifies its first five
    members, and a count past five is the only one padded, so the five refs the merged
    warning names (`finish._counted`) come first."""
    refs = list(cast("Sequence[str]", counted.get("refs", ())))
    count = cast(int, counted.get("count", len(refs)))
    return refs + [""] * (count - len(refs))
