from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.results import observation_schema
from dfo_data_tools.materialise.conversion.convert import ConversionRecord, merged_record
from dfo_data_tools.materialise.conversion.member_conversion import (
    MemberConversionPlan,
    apply_member_conversion,
)
from dfo_data_tools.materialise.facets.candidates import MemberProbe, fetch_role_bindings
from dfo_data_tools.materialise.facets.facets import probe_from_candidates
from dfo_data_tools.materialise.facets.selection import FacetSelection, joint_dispatch_facet_ids
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.facet_collapse import FacetRank
from dfo_data_tools.materialise.frames.frame_build import build_frame_from_table, names_reporters
from dfo_data_tools.materialise.frames.observation_rows import stream_observation_batches
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import EntityCurrencies
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import NO_DEFAULT_SCOPE, DefaultPlaceScope
from dfo_data_tools.materialise.run.generation import (
    log_no_joint_facet_match,
    plan_conversion,
    probe_member,
    servable_rows,
    surviving_tables,
)
from dfo_data_tools.materialise.run.served_rows import (
    RAW_FETCH_ROWS_GUARD_MULTIPLIER,
    ElectedRead,
    Election,
    Grains,
    YearRead,
    admitted,
    admitted_series_rows,
    bare_stat_var_ref,
    check_role_divergence,
    dispatch_entities_and_roles,
    elected_entities,
    elected_latest_year,
    flatten_bound_entities,
    most_recent_rows,
    national_currency_probe,
    select_member_facets,
    split_by_roles,
    stated_units,
    time_period_for_window,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    RequestedWindow,
    compute_applied_window,
    latest_period,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest


@dataclass(frozen=True)
class PreviewOutcome:
    """`total_rows`, coverage and served entities describe every survivor; `frame` is limited.
    `full_frame` is set only with `mint_full_frame`.
    """

    frame: Frame
    full_frame: Frame | None
    served_entities_by_role: dict[str, set[str]]
    selections: dict[str, FacetSelection]
    coverage: Coverage
    applied_window: AppliedWindow | None
    total_rows: int
    truncated: bool
    conversion_record: ConversionRecord | None
    conversion_recipe_id: str | None
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    series_conversion_records: dict[tuple[str, ...], ConversionRecord] = field(default_factory=dict)
    series_total_rows: dict[tuple[str, ...], int] = field(default_factory=dict)


@dataclass(frozen=True)
class SpanRead:
    """The span of years a caller serves inside the request's window.

    Rows are elected and masked under the whole window, as a mint does, and then cut to `served`.
    `fetched` is the years the SDMX read asks for (`None` for all); a facet a method may continue
    fetches to the window's end. `ranks` are facet collapse ranks over the whole window, as part of
    it can omit rows needed to rank contested facets.
    """

    served: RequestedWindow
    fetched: RequestedWindow | None = None
    ranks: Mapping[tuple[str, ...], Mapping[str | None, FacetRank]] | None = None

    def check(self, window: RequestedWindow) -> None:
        if window.kind == "latest":
            raise MaterialisationUsageError("a span read reads a range or every date")
        if self.fetched is not None:
            _check_inside(self.fetched, window, name="fetched")
        _check_inside(self.served, self.fetched or window, name="served")

    @property
    def fetched_periods(self) -> tuple[str, ...] | None:
        if self.fetched is None:
            return None
        assert self.fetched.start_year is not None and self.fetched.end_year is not None
        return tuple(
            str(year) for year in range(self.fetched.start_year, self.fetched.end_year + 1)
        )


def _check_inside(years: RequestedWindow, window: RequestedWindow, *, name: str) -> None:
    first, last = years.start_year, years.end_year
    if years.kind != "range" or first is None or last is None:
        raise MaterialisationUsageError(f"a span read's {name} years are a closed range")
    if (window.start_year is not None and first < window.start_year) or (
        window.end_year is not None and last > window.end_year
    ):
        raise MaterialisationUsageError(
            f"a span read's {name} years {first}-{last} lie outside "
            f"{window.start_year}-{window.end_year}"
        )


@dataclass(frozen=True)
class PreparedPreviewState:
    """A preview before arithmetic, so Search can choose one latest period across several reads."""

    request: MaterialisationRequest
    probe: MemberProbe
    selections: Mapping[str, FacetSelection]
    conversion_plan: MemberConversionPlan | None
    table: pa.Table
    currencies: EntityCurrencies | None
    series_currencies: Mapping[tuple[str, ...], EntityCurrencies | None]
    limit: int
    ceiling: int
    mint_full_frame: bool
    series_roles: tuple[str, ...]
    series_limit: int | None
    year: int | None = None

    @property
    def latest_period(self) -> str | None:
        if not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist())

    @property
    def elected_period(self) -> str | None:
        """`None` when no year was elected or no row is in it."""
        if self.year is None or not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist(), year=self.year)


def prepare_preview_member(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    limit: int,
    ceiling: int,
    rate_cache: RateTableCache | None = None,
    # `coverage_index`, as this function already binds `coverage` to a `Coverage`.
    coverage_index: CoverageIndex | None = None,
    deadline: float | None = None,
    mint_full_frame: bool = False,
    precomputed: Sequence[Facet] | None = None,
    series_roles: Sequence[str] = (),
    series_limit: int | None = None,
    allowed_series_keys: frozenset[tuple[str, ...]] | None = None,
    elect: Election | None = None,
    span: SpanRead | None = None,
) -> PreparedPreviewState:
    """Select, fetch and admit as a mint does, so a preview cannot diverge from it.

    Unit plans are made before the fetch, and refusals apply to the full survivor table before
    truncation, which keeps the most recent rows. `elect` replaces the latest year election for a
    caller reading one `StatVar` over several previews. `precomputed` candidates skip the probe.
    With `series_roles`, each observation group is reduced and converted apart, and a gap in any
    refuses the whole read.
    """
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    probe, _ = national_currency_probe(
        request,
        (
            probe_from_candidates(
                precomputed,
                declared_roles=request.declared_roles,
                bound_entities=flatten_bound_entities(request.role_bindings),
            )
            if precomputed is not None
            else probe_member(
                request,
                graph=graph,
                availability=sdmx,
                coverage=coverage_index,
                deadline=deadline,
            )
        ),
        graph=graph,
        deadline=deadline,
    )
    probe = admitted(probe, request)
    election = select_member_facets(
        request,
        probe.candidates,
        graph=graph,
        breadth=probe.breadth_in(request.window),
        variable_breadth=probe.variable_breadth,
    )
    selections = election.selections
    conversion_plan = plan_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )

    dispatch_ids = joint_dispatch_facet_ids(probe.candidates, election, member=0)
    read_year: YearRead | None = None
    counted: Callable[[str], Sequence[str]] | None = None

    if dispatch_ids:
        raw_guard = RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
        entities, _ = dispatch_entities_and_roles(
            role_bindings=fetch_role_bindings(
                request.role_bindings, request.declared_roles, places=probe.places
            ),
            declared_roles=request.declared_roles,
            bare_stat_vars=(bare_stat_var,),
            coverage=coverage_index,
        )
        stream = partial(
            stream_observation_batches,
            sdmx=sdmx,
            graph=graph,
            variables=[bare_stat_var],
            entities=entities,
            facet_ids=dispatch_ids,
            max_rows=raw_guard,
            deadline=deadline,
            stated_units=stated_units([request]),
        )
        fetched = span.fetched if span is not None else None
        periods = span.fetched_periods if span is not None else None
        with stream(
            time_period=periods if periods is not None else time_period_for_window(request.window)
        ) as (roles, sdmx_batches):
            check_role_divergence(roles, request)
            schema = observation_schema(roles)
            if request.window.kind == "latest":
                # The latest reduction is a global maximum over the member, so buffer every batch
                # first.
                batches = list(sdmx_batches)
            else:
                batches = [
                    batch
                    for table in surviving_tables(
                        sdmx_batches,
                        schema=schema,
                        window=fetched if fetched is not None else request.window,
                        selections=selections,
                        admission=probe.admission,
                    )
                    for batch in table.to_batches()
                ]

        def read_year(year: int, grains: Grains) -> pa.Table:
            with stream(
                time_period=time_period_for_window(request.window, year=year, grains=grains)
            ) as (
                _roles,
                year_batches,
            ):
                return admitted_series_rows(
                    pa.Table.from_batches(list(year_batches), schema=schema),
                    series_roles,
                    allowed_series_keys,
                )

        if elect is None and not series_roles:
            elect = partial(
                elected_latest_year, request, coverage=coverage_index, facet_ids=dispatch_ids
            )
            counted = partial(
                elected_entities, request, coverage=coverage_index, facet_ids=dispatch_ids
            )
    else:
        log_no_joint_facet_match(request.stat_var, selections)
        schema = observation_schema(request.declared_roles)
        batches = []

    table = admitted_series_rows(
        pa.Table.from_batches(batches, schema=schema), series_roles, allowed_series_keys
    )
    # Resolve omissions before choosing latest; conversion must see only the chosen period.
    currencies: EntityCurrencies | None = None
    series_currencies: dict[tuple[str, ...], EntityCurrencies | None] = {}
    year: int | None = None
    if series_roles and table.num_rows:
        none = table.slice(0, 0)

        @cache
        def series_rows_at(year: int, grains: Grains) -> dict[tuple[str, ...], pa.Table]:
            """One read of the member however many observation groups end after `year`."""
            assert read_year is not None  # a table with rows was fetched
            return dict(split_by_roles(read_year(year, grains), series_roles))

        prepared_tables: list[pa.Table] = []
        for key, rows in split_by_roles(table, series_roles):
            rows, series_currencies[key], year, _omitted = servable_rows(
                rows,
                window=request.window,
                selections=selections,
                admission=probe.admission,
                conversion_plan=conversion_plan,
                elected=(
                    ElectedRead(
                        elect=elect,
                        read=lambda at, grains, key=key: series_rows_at(at, grains).get(key, none),
                    )
                    if elect is not None
                    else None
                ),
            )
            prepared_tables.append(rows)
        table = pa.concat_tables(prepared_tables)
    else:
        table, currencies, year, _omitted = servable_rows(
            table,
            window=request.window,
            selections=selections,
            admission=probe.admission,
            conversion_plan=conversion_plan,
            elected=(
                ElectedRead(elect=elect, read=read_year, counted=counted)
                if elect is not None and read_year is not None
                else None
            ),
        )
    return PreparedPreviewState(
        request=request,
        probe=probe,
        selections=selections,
        conversion_plan=conversion_plan,
        table=table,
        currencies=currencies,
        series_currencies=series_currencies,
        limit=limit,
        ceiling=ceiling,
        mint_full_frame=mint_full_frame,
        series_roles=tuple(series_roles),
        series_limit=series_limit,
        year=year,
    )


def finish_preview_member(
    prepared: PreparedPreviewState,
    *,
    time_period: str | None = None,
    span: SpanRead | None = None,
) -> PreviewOutcome:
    """Convert prepared rows at `time_period`, else at the period a mint would serve."""
    ranks = span.ranks if span is not None and span.ranks is not None else {}
    request = prepared.request
    table = prepared.table
    if time_period is not None:
        table = table.filter(pc.equal(table["TIME_PERIOD"], pa.scalar(time_period)))
    else:
        table = columnar.elected_rows(table, year=prepared.year)
    conversion_plan = prepared.conversion_plan
    series_conversion_records: dict[tuple[str, ...], ConversionRecord] = {}
    if prepared.series_roles and (table.num_rows or prepared.series_currencies):
        series_tables = dict(split_by_roles(table, prepared.series_roles))
        empty = table.slice(0, 0)
        converted: list[pa.Table] = []
        for key in dict.fromkeys([*prepared.series_currencies, *series_tables]):
            rows = series_tables.get(key, empty)
            series_table, series_record = apply_member_conversion(
                conversion_plan,
                rows,
                declared_roles=request.declared_roles,
                currencies=prepared.series_currencies.get(key),
                ranks=ranks.get(key),
            )
            converted.append(series_table)
            if series_record is not None and (rows.num_rows or series_record.omitted_entities):
                series_conversion_records[key] = series_record
        table = pa.concat_tables(converted)
        conversion_record = merged_record(list(series_conversion_records.values()))
    else:
        table, conversion_record = apply_member_conversion(
            conversion_plan,
            table,
            declared_roles=request.declared_roles,
            currencies=prepared.currencies,
            ranks=ranks.get(()),
        )
    conversion_recipe_id = (
        conversion_plan.recipe.recipe_id
        if conversion_plan is not None and conversion_plan.recipe is not None
        else None
    )
    if span is not None:
        table = table.filter(columnar.range_window_mask(table, window=span.served))

    applied_window = compute_applied_window(request.window, columnar.served_year_bounds(table))
    coverage = columnar.coverage(
        table, declared_roles=request.declared_roles, applied_window=applied_window
    )

    # Read before truncation, so the delivered frame takes the full frame's columns. The content
    # version hashes every survivor, as a mint does.
    reporting_organisation = names_reporters(table)
    full_frame = (
        build_frame_from_table(
            table,
            role_keys=request.declared_roles,
            stat_var=request.stat_var,
            reporting_organisation=reporting_organisation,
        )
        if prepared.mint_full_frame
        else None
    )

    total_rows = table.num_rows
    series_total_rows: dict[tuple[str, ...], int] = {}
    if prepared.series_roles and table.num_rows:
        assert prepared.series_limit is not None
        series_tables = split_by_roles(table, prepared.series_roles)
        series_total_rows = {key: rows.num_rows for key, rows in series_tables}
        truncated = any(rows > prepared.series_limit for rows in series_total_rows.values())
        delivered_table = (
            pa.concat_tables(
                [most_recent_rows(rows, prepared.series_limit) for _key, rows in series_tables]
            )
            if truncated
            else table
        )
    else:
        truncated = total_rows > prepared.limit
        delivered_table = most_recent_rows(table, prepared.limit)

    served_entities_by_role = columnar.served_entities_by_role(table, roles=request.declared_roles)

    frame = build_frame_from_table(
        delivered_table,
        role_keys=request.declared_roles,
        stat_var=request.stat_var,
        reporting_organisation=reporting_organisation,
    )
    return PreviewOutcome(
        frame=frame,
        full_frame=full_frame,
        served_entities_by_role=served_entities_by_role,
        selections=dict(prepared.selections),
        coverage=coverage,
        applied_window=applied_window,
        total_rows=total_rows,
        truncated=truncated,
        conversion_record=conversion_record,
        conversion_recipe_id=conversion_recipe_id,
        default_scope=prepared.probe.scope,
        series_conversion_records=series_conversion_records,
        series_total_rows=series_total_rows,
    )
