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
    _log_no_joint_facet_match,
    _plan_conversion,
    _probe_member,
    _servable_rows,
    _surviving_tables,
)
from dfo_data_tools.materialise.run.served_rows import (
    _RAW_FETCH_ROWS_GUARD_MULTIPLIER,
    Grains,
    _admitted,
    _admitted_series_rows,
    _check_role_divergence,
    _dispatch_entities_and_roles,
    _ElectedRead,
    _Election,
    _flatten_bound_entities,
    _most_recent_rows,
    _national_currency_probe,
    _select_member_facets,
    _split_by_roles,
    _stated_units,
    _time_period_for_window,
    _YearRead,
    bare_stat_var_ref,
    elected_entities,
    elected_latest_year,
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
class _PreviewOutcome:
    """Preview result with a limited frame and full-survivor summary.

    `total_rows`, coverage, and served entities describe every survivor.
    `frame` includes at most `limit` rows, or for a read with `series_roles`
    at most `series_limit` rows of each observation group the read returned.
    `series_total_rows` has each observation group's survivors for a read with
    `series_roles`, keyed by the observation group's dcids on those roles, and is empty
    otherwise. `conversion_record` is `None` when
    no arithmetic ran. `conversion_recipe_id` is `None` for ref/unbound or
    native-satisfied units.

    `full_frame` contains all survivors only when `mint_full_frame=True`, for
    hashing a preview's content version. Otherwise it is `None` to avoid a
    second frame build. `default_scope` is `_MemberOutcome.default_scope`.

    `series_conversion_records` has one record per observation group of a preview read
    with `series_roles`, keyed by the observation group's dcids on those roles, when
    conversion ran arithmetic. It is empty otherwise.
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
    """How a preview reads the span of years its caller serves inside the request's window,
    as a mint of the request elects, masks and collapses its rows under the whole window and
    keeps the span afterwards (`dfo_data_tools.materialise.run.composite.compose_components`).

    `served`, a closed range, is the span. The preview keeps the rows in it alone once they
    are masked, collapsed and converted, before it counts, truncates or builds them.
    `fetched`, a closed range inside the request's window with `served`, is the years the
    SDMX read asks for, each by its four digits, the period a yearly facet dates it by; None
    asks for every period of the window. An observation group's continuation mask
    (`columnar.continuation_mask`) reads every selected row at or after the span's first year,
    so a read whose facets a method may continue fetches to the window's end.

    `ranks` has each observation group's facet collapse ranks over the whole window
    (`facet_collapse.facet_rank`), keyed by the observation group's dcids on the read's `series_roles`, or
    `()` for a read leaving no role open. A read fetching part of the window ranks the facets
    two contest by them, because part of the window can omit rows it needs to rank the facets. An observation group
    `ranks` lacks, or one with a facet its ranks lack, ranks every facet by its rows
    (`facet_collapse.collapse_duplicate_identity_facets_table`)."""

    served: RequestedWindow
    fetched: RequestedWindow | None = None
    ranks: Mapping[tuple[str, ...], Mapping[str | None, FacetRank]] | None = None

    def check(self, window: RequestedWindow) -> None:
        """Raise `MaterialisationUsageError` unless `served` is a closed range inside
        `fetched`, and `fetched` a closed range inside `window`, a range or every date."""
        if window.kind == "latest":
            raise MaterialisationUsageError("a span read reads a range or every date")
        if self.fetched is not None:
            _check_inside(self.fetched, window, name="fetched")
        _check_inside(self.served, self.fetched or window, name="served")

    @property
    def fetched_periods(self) -> tuple[str, ...] | None:
        """The periods the SDMX read asks for: each year of `fetched`, or None for every one."""
        if self.fetched is None:
            return None
        assert self.fetched.start_year is not None and self.fetched.end_year is not None
        return tuple(
            str(year) for year in range(self.fetched.start_year, self.fetched.end_year + 1)
        )


def _check_inside(years: RequestedWindow, window: RequestedWindow, *, name: str) -> None:
    """Raise `MaterialisationUsageError` unless `years` is a closed range inside `window`."""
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
class _PreparedPreview:
    """A preview after selection, admission and latest reduction, before arithmetic.

    Search uses this short-lived state to choose one actual latest period across
    several reads.  It is deliberately kept internal: ``pipeline`` exposes only
    the periods needed for that coordination and finalises it into a PreviewResult.
    `year` is the year a `latest` read elected, None when it elected none. `table` then
    has the rows in that year beside each observation group's latest (`columnar.latest_rows`).
    """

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
        """The greatest retained period after admission and currency omissions."""
        if not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist())

    @property
    def elected_period(self) -> str | None:
        """The newest retained period in the year the read elected. None when it elected
        none or retains no row in that year."""
        if self.year is None or not self.table.num_rows:
            return None
        return latest_period(pc.unique(self.table["TIME_PERIOD"]).to_pylist(), year=self.year)


def _prepare_preview_member(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    limit: int,
    ceiling: int,
    rate_cache: RateTableCache | None = None,
    # Named `coverage_index`, not `coverage`, for the same reason
    # `_generate_group`'s parameter is: this function's tail binds
    # the local name `coverage` to a `dfo_data_tools.materialise.vocabulary.window.Coverage`
    # (`_PreviewOutcome.coverage`'s field), a different type sharing
    # the more natural name.
    coverage_index: CoverageIndex | None = None,
    deadline: float | None = None,
    mint_full_frame: bool = False,
    precomputed: Sequence[Facet] | None = None,
    series_roles: Sequence[str] = (),
    series_limit: int | None = None,
    allowed_series_keys: frozenset[tuple[str, ...]] | None = None,
    elect: _Election | None = None,
    span: SpanRead | None = None,
) -> _PreparedPreview:
    """Runs the exact facet-selection/dispatch machinery `_generate_member`
    runs for the same `MaterialisationRequest`: `_probe_member`,
    `_select_member_facets`, `joint_dispatch_facet_ids`,
    `stream_observation_batches` under the same raw-fetch guard, 20 times
    `ceiling`. A preview's facet selection therefore cannot diverge
    from what a real `materialise_spec` call would choose for the same
    identity. A raw read past the guard raises `SdmxCapExceededError`.

    Once `selections` is resolved, a request-form unit binding is
    planned right away (`_plan_conversion`, before any fetch), the same
    splice `_generate_member` runs. `rate_cache=None` with a request-form
    binding raises `MaterialisationUsageError` before any fetch, mirroring
    `_generate_member`'s rule. A ref or unbound unit binding plans
    nothing and passes through unconverted. The plan is applied
    (`member_conversion.apply_member_conversion`, which folds in
    `facet_collapse.collapse_duplicate_identity_facets_table` first) to the
    full survivor table before truncation, so `total_rows`/`coverage` and
    the delivered `frame` alike see converted values, and a preview shows
    only rows that clear all refusal checks. The member's
    `convert.ConversionRecord`, when conversion ran arithmetic, is
    recorded in `_PreviewOutcome.conversion_record`.

    `limit` only ever bounds what's delivered (`frame`), never what's read
    or counted (`total_rows`). Every survivor is kept, and `ceiling` sizes
    only the raw-fetch guard. A `"latest"` window fetches with
    `time_period="LATEST"` (`_time_period_for_window`, as `_generate_member`
    does), which narrows the read server-side to one row per matched observation group.
    `_servable_rows` then buffers every batch under the raw-fetch guard and
    filters afterwards, since the client-side reduction that picks the single
    latest period across the member is a global max over the whole member,
    not decidable per batch. It gets the same true-count-then-truncate
    treatment.

    A `"latest"` read elects its year as a mint of the request does
    (`elected_latest_year`) and reads it the same way (`_servable_rows`), one more request
    under the same guard when an observation group ends after that year. `elect`, when given, is the
    election in its place, for a caller reading one `StatVar` over several previews that
    elected over all of them. The prepared rows have the elected year's period beside the newest one
    (`_PreparedPreview.year`), and `_finish_preview_member` serves the first when a row
    has it. A read with `series_roles` and no `elect` elects no year.

    `mint_full_frame`, when true, also builds `_PreviewOutcome.full_frame`
    over every survivor row. That build is the same one a mint's
    `_finish_member_table` runs, so it is what a caller needs to mint a
    preview's `content_version`. A caller reporting no version (`False`,
    the default) skips it, since the frame is never read.

    Truncation, when `total_rows > limit`, keeps the `limit` most recent
    rows (`_most_recent_rows`).

    `coverage`, when given, is forwarded to `_probe_member` (real facet counts for a
    role-bearing request) -- the same instance a mint reads, so a preview's facet selection can
    never diverge from a real mint's on this account either. A role-bearing request reaching
    `probe_facets` with `coverage=None` raises `MaterialisationUsageError` before any fetch. A
    request that binds no entity previews the scope a mint fetches: the places
    `place_scope.read_default_presence` returns for a subject-only `StatVar`, and coverage's
    exhaustive filter for a role-bearing one. `precomputed` candidates skip the probe, admitting
    rows as the probe would (`facets.probe_from_candidates`). The preview does not send any explicit
    roles and keeps SDMX's header pre-scan.

    `series_roles` names roles the request leaves open whose every dcid is a
    separate observation group. `_servable_rows` processes each group's rows independently, so a
    `"latest"` window keeps each observation group's latest period, which a caller reading the
    `StatVar`'s observation group over several previews reduces to the `StatVar`'s one latest period
    (`window.latest_period`) once they all return, and conversion runs per observation group, so
    `_PreviewOutcome.series_conversion_records` has each observation group's record and
    `conversion_record` their sum (`convert.merged_record`). A gap in any
    observation group refuses the whole read, as it does without `series_roles`. Each
    observation group keeps its most recent `series_limit` rows, so a long observation group
    cannot crowd out a short or older one, and
    `_PreviewOutcome.series_total_rows` counts each observation group's survivors before
    that cut. `ceiling` still sizes the raw-fetch guard.

    `span`, where its `fetched` years are set, asks SDMX for those years alone and keeps
    the rows in them, while the facets are elected under the request's window (`SpanRead`).
    """
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    probe, _ = _national_currency_probe(
        request,
        (
            probe_from_candidates(
                precomputed,
                declared_roles=request.declared_roles,
                bound_entities=_flatten_bound_entities(request.role_bindings),
            )
            if precomputed is not None
            else _probe_member(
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
    probe = _admitted(probe, request)
    election = _select_member_facets(
        request,
        probe.candidates,
        graph=graph,
        breadth=probe.breadth_in(request.window),
        variable_breadth=probe.variable_breadth,
    )
    selections = election.selections
    conversion_plan = _plan_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )

    dispatch_ids = joint_dispatch_facet_ids(probe.candidates, election, member=0)
    read_year: _YearRead | None = None
    counted: Callable[[str], Sequence[str]] | None = None

    if dispatch_ids:
        raw_guard = _RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
        # The entity filter a mint's fetch sends (`_fetch_member_batches`).
        entities, _ = _dispatch_entities_and_roles(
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
            stated_units=_stated_units([request]),
        )
        fetched = span.fetched if span is not None else None
        periods = span.fetched_periods if span is not None else None
        with stream(
            time_period=periods if periods is not None else _time_period_for_window(request.window)
        ) as (roles, sdmx_batches):
            _check_role_divergence(roles, request)
            schema = observation_schema(roles)
            if request.window.kind == "latest":
                # The fetch above already includes `time_period="LATEST"`,
                # so `sdmx_batches` has one row per matched observation group. The
                # client-side reduction is still a global max over the
                # whole member. Buffer every batch of this (already
                # narrowed) response (still bounded by `raw_guard` above)
                # and apply the window/facet/value filters below, as a
                # separate pass over the assembled table. Other window
                # kinds fold that same filtering into the single-pass loop
                # that filters each batch as it streams.
                batches = list(sdmx_batches)
            else:
                batches = [
                    batch
                    for table in _surviving_tables(
                        sdmx_batches,
                        schema=schema,
                        # A UN read returns every period, whatever the read asks for.
                        window=fetched if fetched is not None else request.window,
                        selections=selections,
                        admission=probe.admission,
                    )
                    for batch in table.to_batches()
                ]

        def read_year(year: int, grains: Grains) -> pa.Table:
            with stream(
                time_period=_time_period_for_window(request.window, year=year, grains=grains)
            ) as (
                _roles,
                year_batches,
            ):
                return _admitted_series_rows(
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
        # Mirrors `_generate_member`'s no-dispatch-ids degrade: no
        # probed candidate jointly matches all three selected refs at once,
        # so the fetch is skipped and every survivor set below is trivially
        # empty.
        _log_no_joint_facet_match(request.stat_var, selections)
        schema = observation_schema(request.declared_roles)
        batches = []

    table = _admitted_series_rows(
        pa.Table.from_batches(batches, schema=schema), series_roles, allowed_series_keys
    )
    # Resolve role-shaped omissions before choosing latest, but defer all
    # arithmetic.  Search may select an exact global period after its reads
    # finish. Conversion must see only that period.
    currencies: EntityCurrencies | None = None
    series_currencies: dict[tuple[str, ...], EntityCurrencies | None] = {}
    year: int | None = None
    if series_roles and table.num_rows:
        none = table.slice(0, 0)

        @cache
        def series_rows_at(year: int, grains: Grains) -> dict[tuple[str, ...], pa.Table]:
            """Each observation group's rows in `year` at `grains`, from one read of the member however
            many observation groups end after it."""
            assert read_year is not None  # a table with rows was fetched
            return dict(_split_by_roles(read_year(year, grains), series_roles))

        prepared_tables: list[pa.Table] = []
        for key, rows in _split_by_roles(table, series_roles):
            rows, series_currencies[key], year, _omitted = _servable_rows(
                rows,
                window=request.window,
                selections=selections,
                admission=probe.admission,
                conversion_plan=conversion_plan,
                elected=(
                    _ElectedRead(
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
        table, currencies, year, _omitted = _servable_rows(
            table,
            window=request.window,
            selections=selections,
            admission=probe.admission,
            conversion_plan=conversion_plan,
            elected=(
                _ElectedRead(elect=elect, read=read_year, counted=counted)
                if elect is not None and read_year is not None
                else None
            ),
        )
    return _PreparedPreview(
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


def _finish_preview_member(
    prepared: _PreparedPreview,
    *,
    time_period: str | None = None,
    span: SpanRead | None = None,
) -> _PreviewOutcome:
    """Apply conversion to a prepared preview's rows at `time_period`, or with none given
    at the period a mint of the request serves (`columnar.elected_rows`). With `span`, the
    collapse ranks each observation group's facets by `SpanRead.ranks` where it has them, and the
    converted rows within `SpanRead.served` alone are kept, before anything is counted,
    truncated or built. The rows were elected and masked under the request's window,
    as a mint of it keeps them."""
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
        series_tables = dict(_split_by_roles(table, prepared.series_roles))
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

    # Built from `table` before the truncation branch below replaces the
    # name with the delivered subset. `_PreviewOutcome.full_frame` is the
    # only frame over every survivor. A caller minting `content_version`
    # over the full survivor set reads this one, since a mint of the same
    # request hashes every survivor row rather than a `limit`-bounded slice.
    # A caller reporting no `content_version` skips it.
    # The delivered frame takes the full frame's columns, even where its subset names no
    # reporter.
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
        series_tables = _split_by_roles(table, prepared.series_roles)
        series_total_rows = {key: rows.num_rows for key, rows in series_tables}
        truncated = any(rows > prepared.series_limit for rows in series_total_rows.values())
        delivered_table = (
            pa.concat_tables(
                [_most_recent_rows(rows, prepared.series_limit) for _key, rows in series_tables]
            )
            if truncated
            else table
        )
    else:
        truncated = total_rows > prepared.limit
        delivered_table = _most_recent_rows(table, prepared.limit)

    served_entities_by_role = columnar.served_entities_by_role(table, roles=request.declared_roles)

    frame = build_frame_from_table(
        delivered_table,
        role_keys=request.declared_roles,
        stat_var=request.stat_var,
        reporting_organisation=reporting_organisation,
    )
    return _PreviewOutcome(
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
