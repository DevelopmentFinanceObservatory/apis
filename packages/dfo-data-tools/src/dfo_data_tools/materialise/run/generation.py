"""Generates member, group, and preview frames.

`dfo_data_tools.materialise.run.finish` builds content versions, warnings, statistics, and traces
once generation returns.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import array_kernel, scalar_kernel

from dfo_analysis_engine.run.anchor import SharedYear
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.datacommons.sdmx.client import (
    SdmxClient,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxIncompatibleVariablesError,
    SdmxResponseError,
)
from dfo_data_tools.datacommons.sdmx.query import (
    DEFAULT_PLANNING_LANES,
    EntityFilter,
)
from dfo_data_tools.datacommons.sdmx.results import (
    observation_schema,
)
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.materialise.conversion.member_conversion import (
    MemberConversionPlan,
    conversion_graph_reader,
    omit_unmapped_rows,
    plan_member_conversion,
    without_unmapped,
)
from dfo_data_tools.materialise.facets.candidates import (
    CollectionFacetProbe,
    CoverageAdmission,
    MemberProbe,
    RowAdmission,
    fetch_role_bindings,
    probe_provenance_refresh,
    request_scope_key,
    shared_latest_year,
)
from dfo_data_tools.materialise.facets.facets import (
    probe_facets,
)
from dfo_data_tools.materialise.facets.held_runs import read_runs
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
    continuing_facet_ids,
    joint_dispatch_facet_ids,
)
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.frame_build import (
    build_frame_from_table,
    period_grains,
)
from dfo_data_tools.materialise.frames.observation_rows import stream_observation_batches
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    EntityCurrencies,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import (
    NO_DEFAULT_SCOPE,
    AvailabilityReader,
    DefaultPlaceScope,
)
from dfo_data_tools.materialise.run.served_rows import (
    RAW_FETCH_ROWS_GUARD_MULTIPLIER,
    YEAR_GRAIN,
    ElectedRead,
    Grains,
    MemberElection,
    MemberOutcome,
    RawRowBudget,
    ReadLog,
    ShareRows,
    YearRead,
    admitted,
    apply_latest_reduction,
    bare_stat_var_ref,
    check_role_divergence,
    check_servable_ceiling,
    convert_by_series,
    dispatch_entities_and_roles,
    elected_entities,
    elected_latest_year,
    flatten_bound_entities,
    holding_a_value,
    latest_years,
    national_currency_probe,
    omitted_rows,
    raw_fetch_guard_error,
    read_series,
    row_pass_mask,
    select_member_facets,
    served_series,
    share_totals,
    stated_unit_entries,
    stated_units,
    streaming_ceiling,
    time_period_for_window,
    validate_empty_member_probe,
    with_elected_year,
    without_held_back,
)
from dfo_data_tools.materialise.vocabulary.ceiling import check_ceiling
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationUsageError,
    MembersNotHeldError,
    MixedGrainError,
    OverCeilingError,
    PinnedPeriodGoneError,
)
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    ReadSeries,
    RequestedWindow,
    compute_applied_window,
    recorded_period,
    recorded_periods,
)
from dfo_data_tools.platform.telemetry.timings import record_elapsed

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

logger = logging.getLogger(__name__)


def log_no_joint_facet_match(stat_var: str, selections: Mapping[str, FacetSelection]) -> None:
    """Logs a skipped fetch when no candidate matches every selected ref.

    This DEBUG message has no wire or trace effect. `.get` handles group
    selections that omit unbound `measurementMethod` for index-sourced groups.
    """
    provenance = selections.get("provenance")
    measurement_method = selections.get("measurementMethod")
    unit = selections.get("unit")
    logger.debug(
        "no probed candidate jointly matched every selected facet ref for "
        "stat_var=%r; skipping the SDMX fetch (provenance=%r, measurementMethod=%r, "
        "unit=%r)",
        stat_var,
        provenance.ref if provenance is not None else None,
        measurement_method.ref if measurement_method is not None else None,
        unit.ref if unit is not None else None,
    )


def servable_rows(
    table: pa.Table,
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    conversion_plan: MemberConversionPlan | None,
    ceiling_check: Callable[[pa.Table], None] | None = None,
    elected: ElectedRead | None = None,
) -> tuple[pa.Table, EntityCurrencies | None, int | None, tuple[tuple[str, str], ...]]:
    """Omits the rows of entities no single currency names (`omit_unmapped_rows`), then
    reduces latest-window rows (`apply_latest_reduction`), so a member's latest period is
    one a converted row has, then keeps a continuing method's rows only past each
    observation group's last served period (`columnar.continuation_mask`). Returns the rows, the
    currencies `apply_member_conversion` converts them into, the year a `latest` read
    elected, and the `(graph role, entity)` rows the election counted without
    (`omitted_rows`).

    A `latest` read given `elected` asks it for the member's year, counted without the
    omitted entities, and reads the rows in that year a `LATEST` read lacks
    (`with_elected_year`). The returned rows then have the newest period in that year
    alongside the latest period available across the member, and the caller serves
    the first when a row has it (`columnar.elected_rows`). A member without an
    elected year keeps the latest period present in any of its observation groups.

    A latest window's rows arrive unfiltered, so currencies resolve for the rows that pass
    the facet and admission filters, whatever their value. These are each observation group's newest
    row, and so every entity the read of the elected year can add a row of. They resolve in
    the same read for the entities the election counts (`ElectedRead.counted`), and the
    election runs once, before any row's value is read, without the ones no currency names.
    The returned currencies name as unmapped only the entities a row of either read has a
    value for (`holding_a_value`), which warnings and the empty result report, and one of
    those the election did not count is logged. Other window kinds arrive filtered. When the currency read fails on a filtered window
    (a `NonCurrencyUnitError`, a graph read or the deadline), `ceiling_check` runs on the
    rows before omission, a continuing method's earlier rows left out, and its
    `OverCeilingError` wins, then the failure re-raises. Those are the rows that would serve
    had no entity been omitted. A latest window converts before its ceiling check, so its
    failure raises as it is.

    A latest window's rows, and those `elected` reads, first exclude rows cut by the window
    (`without_held_back`). Other windows' rows arrive without them
    (`columnar.selected_mask`).
    """
    if window.kind == "latest":
        table, elected = without_held_back(
            table, window=window, selections=selections, admission=admission, elected=elected
        )
    served = (
        table.filter(
            pc.and_(
                columnar.selection_mask(table, selections=selections),
                columnar.admission_mask(table, admission=admission),
            )
        )
        if window.kind == "latest"
        else table
    )
    role = conversion_plan.graph_role if conversion_plan is not None else None
    counted = (
        elected.counted(role)
        if elected is not None
        and elected.counted is not None
        and role is not None
        and window.kind == "latest"
        else ()
    )
    try:
        _, resolved = omit_unmapped_rows(conversion_plan, table, served=served, entities=counted)
    except Exception:
        if ceiling_check is not None and window.kind != "latest":
            ceiling_check(table.filter(columnar.continuation_mask(table, selections=selections)))
        raise
    currencies = holding_a_value(resolved, conversion_plan, served)
    table = without_unmapped(conversion_plan, table, currencies)
    left_out = set(counted).intersection(resolved.unmapped) if resolved is not None else set()
    year = None
    if elected is not None and window.kind == "latest":
        year = elected.elect(tuple((role, entity) for entity in sorted(left_out) if role))
        if year is not None:
            read = with_elected_year(table, year=year, admission=admission, read=elected.read)
            currencies = holding_a_value(resolved, conversion_plan, served, read)
            table = without_unmapped(conversion_plan, read, currencies)
        if elected.counted is not None and currencies is not None:
            uncounted = sorted(set(currencies.unmapped) - left_out)
            if uncounted:
                # The election counts the index's observation group, so an entity the index has no
                # observation group of changes no count. Its rows are left out as any unmapped entity's.
                logger.warning(
                    "latest read omits %d entities no currency names that the coverage "
                    "index holds no series of, so the election did not leave them out: %s",
                    len(uncounted),
                    uncounted[:10],
                )
    table = apply_latest_reduction(
        table, window=window, selections=selections, admission=admission, year=year
    )
    rows = table.filter(columnar.continuation_mask(table, selections=selections))
    return rows, currencies, year, omitted_rows(conversion_plan, currencies, also=left_out)


def shared_probe_year(
    members: Iterable[tuple[MemberElection, MemberProbe]],
) -> SharedYear | None:
    """The latest year the places a reader names share (`shared_latest_year`), over the facets each
    of `members` dispatches at each place, less the places a conversion leaves out. `None` unless
    every window asks for it (`RequestedWindow.shared`), and for a rebuild, which repeats its
    recorded year."""
    series: dict[tuple[str, str], list[Facet]] = {}
    include: frozenset[str] = frozenset()
    for (request, facet_ids, omitted), probe in members:
        window = request.window
        if not window.shared or window.recorded is not None:
            return None
        include = window.include
        without = {entity for _, entity in omitted}
        for place in probe.by_place.keys() - without:
            series[request.stat_var, place] = [
                facet for facet in probe.by_place[place] if facet.facet_id in facet_ids
            ]
    return shared_latest_year(series, include=include)


def _fetch_member_batches(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    bare_stat_var: str,
    dispatch_ids: tuple[str, ...],
    selections: Mapping[str, FacetSelection],
    probe: MemberProbe,
    ceiling: int,
    coverage: CoverageIndex | None = None,
    deadline: float | None,
    progress: RowProgress | None = None,
    streaming_ceiling: int | None,
    year: int | None = None,
    grains: Grains = YEAR_GRAIN,
    share: ShareRows | None = None,
    filled: set[str] | None = None,
) -> tuple[pa.Schema, list[pa.RecordBatch]]:
    """Fetches one member under a raw-row cap of `20 * ceiling`, each row's null `unit` cell
    in the unit `request` states, its `StatVar` joining `filled` when one was
    (`stated_unit.fill_stated_units`). With `year`, a year a
    `latest` read's member reads again, it fetches the member's rows in that year alone, at
    `grains` (`time_period_for_window`). A non-latest read's rows read only to count a
    partial year's reported share go to `share` (`collect_surviving_batches`).

    Checks header roles before consuming batches. Coverage supplies roles and
    an exhaustive entity filter for unbound role requests. A subject-only
    request that binds no entity fetches `probe.places`, and rows pass
    `probe.admission`. Non-latest batches
    are filtered as they arrive. Exceeding `streaming_ceiling` (`streaming_ceiling`) raises
    `OverCeilingError` with up to one batch of overshoot. Latest reads buffer raw rows for a
    global period reduction, then filter. The raw cap also raises
    `OverCeilingError`. Progress counts only non-latest survivors. Heartbeats
    renew the worker lease independently.
    """
    raw_guard = RAW_FETCH_ROWS_GUARD_MULTIPLIER * ceiling
    entities, dispatch_roles = dispatch_entities_and_roles(
        role_bindings=fetch_role_bindings(
            request.role_bindings, request.declared_roles, places=probe.places
        ),
        declared_roles=request.declared_roles,
        bare_stat_vars=(bare_stat_var,),
        coverage=coverage,
    )
    try:
        with stream_observation_batches(
            sdmx=sdmx,
            graph=graph,
            variables=[bare_stat_var],
            entities=entities,
            facet_ids=dispatch_ids,
            time_period=time_period_for_window(request.window, year=year, grains=grains),
            exact_periods=recorded_periods(request.window) is not None,
            roles=dispatch_roles,
            max_rows=raw_guard,
            deadline=deadline,
            stated_units=stated_units([request]),
            filled=filled,
        ) as (roles, sdmx_batches):
            check_role_divergence(roles, request)
            schema = observation_schema(roles)
            if request.window.kind == "latest":
                batches = list(sdmx_batches)
            else:
                batches = collect_surviving_batches(
                    sdmx_batches,
                    schema=schema,
                    window=request.window,
                    selections=selections,
                    admission=probe.admission,
                    ceiling=streaming_ceiling,
                    stat_var=request.stat_var,
                    progress=progress,
                    share=share,
                )
    except SdmxCapExceededError as exc:
        raise raw_fetch_guard_error(request, exc, raw_guard=raw_guard, ceiling=ceiling) from exc
    return schema, batches


def planning_graph(
    requests: Sequence[MaterialisationRequest], *, graph: GraphReader
) -> GraphReader:
    """`graph` itself unless some member binds a unit request. Then a
    `conversion_graph_reader` over every member's `StatVar`, so planning reads
    each `StatVar`'s conversion arcs in one batch and each provenance and
    currency node once, however many members share them.
    """
    if not any(
        (binding := request.facet_bindings.get("unit")) is not None and binding.state == "request"
        for request in requests
    ):
        return graph
    return conversion_graph_reader(graph, stat_vars=[request.stat_var for request in requests])


def probe_member(
    request: MaterialisationRequest,
    *,
    graph: GraphReader,
    availability: AvailabilityReader,
    coverage: CoverageIndex | None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None,
) -> MemberProbe:
    """Returns one member's probe (`facets.probe_facets`).

    `precomputed_probe` is a one-request `CollectionFacetProbe` and skips the graph read.
    """
    if precomputed_probe is not None:
        return precomputed_probe.members[0]
    return probe_facets(
        stat_var=bare_stat_var_ref(request.stat_var),
        bound_entities=flatten_bound_entities(request.role_bindings),
        graph=graph,
        availability=availability,
        settle=True,
        declared_roles=request.declared_roles,
        role_bindings=request.role_bindings,
        coverage=coverage,
        window=request.window,
        deadline=deadline,
    )


type AbsentRule = Callable[[str, str | None, int | None], bool]
"""Whether an observation dataset `d` carries no row for, on a series its member provenance
`p` files, in year `y`, adds zero to a sum, called as `rule(d, p, y)`, `y` `None` for a year
not known (`code_index.members.absent_reads_zero_in` over a code index and a coverage
index)."""


def absent_zero_members(
    selections: Mapping[str, FacetSelection],
    absent_reads_zero: AbsentRule | None,
    *,
    member_provenances: Mapping[str, AbstractSet[str | None]],
    window: AppliedWindow | None,
) -> frozenset[str]:
    """The members of `member_provenances` with no observation in the requested years
    that go unreported, since each adds zero in every year of `window`.

    `selections` must dispatch one dataset, the provenance selection's ref being the dataset's
    id (`facets.read_as_datasets`), and `absent_reads_zero` must read the member's absence as
    zero in each year from `window.start_year` to `window.end_year`, for each provenance of
    the dataset among the member's candidates in `member_provenances`, or for no provenance
    when none is. A window open at either end reads one year not known. Without
    `absent_reads_zero` every dataset reads unknown. The mint (`pipeline.materialise_group`)
    and the stored-warning backfill (`dfo_apis.maintenance.warning_backfill`) both ask this."""
    served = dispatched_provenances(selections)
    if absent_reads_zero is None or len(served) != 1:
        return frozenset()
    (dataset,) = served
    years: Sequence[int | None] = (
        range(window.start_year, window.end_year + 1)
        if window is not None and window.start_year is not None and window.end_year is not None
        else (None,)
    )
    return frozenset(
        member
        for member, provenances in member_provenances.items()
        if all(
            absent_reads_zero(dataset, provenance, year)
            for provenance in _filed_by(provenances, dataset)
            for year in years
        )
    )


def _filed_by(provenances: AbstractSet[str | None], dataset: str) -> tuple[str | None, ...]:
    """The member provenances of `dataset` among `provenances`, sorted, or one `None` when
    none is."""
    filed = sorted(p for p in provenances if p is not None and dataset_of(p) == dataset)
    return tuple(filed) or (None,)


def dispatched_provenances(selections: Mapping[str, FacetSelection]) -> list[str]:
    """The sorted provenance refs `selections` dispatch: a plain table's provenance, or a
    declared dataset's id (`facets.read_as_datasets`)."""
    return sorted(
        {
            selection.ref
            for selection in selections.values()
            if selection.axis == "provenance" and selection.ref is not None
        }
    )


def dispatch_refresh(
    selections: Mapping[str, FacetSelection],
    *,
    precomputed_probe: CollectionFacetProbe | None,
    graph: GraphReader,
) -> dict[str, ProvenanceRefresh]:
    """The refresh dates of the provenances `selections` dispatch, called before the fetch so
    a run's source tokens are never newer than its rows. Dates in `precomputed_probe`
    serve as read. The rest come from one `node_arcs_many`. A declared dataset's id takes the
    newest of its Dataset node's date and every member's (`facets._probe_provenance_refresh`)."""
    refs = dispatched_provenances(selections)
    known = precomputed_probe.provenance_refresh if precomputed_probe is not None else {}
    missing = [ref for ref in refs if ref not in known]
    read = probe_provenance_refresh(missing, graph=graph)
    return {ref: known[ref] if ref in known else read[ref] for ref in refs}


def plan_conversion(
    *,
    request: MaterialisationRequest,
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache | None,
    deadline: float | None,
) -> MemberConversionPlan | None:
    """Plans unit conversion before fetch when the selection includes a request.

    Ref or unbound units return `None` without touching `rate_cache`. A
    Request-form units need the process-wide cache, which retains tables
    across calls. A missing cache raises `MaterialisationUsageError`.
    """
    unit = selections.get("unit")
    if unit is None or unit.request is None:
        return None
    if rate_cache is None:
        raise MaterialisationUsageError(
            "a request-form unit binding needs the process-wide rate_tables."
            "RateTableCache to load its conversion tables through; none was supplied"
        )
    return plan_member_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )


def generate_member(
    request: MaterialisationRequest,
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int,
    rate_cache: RateTableCache | None,
    coverage: CoverageIndex | None = None,
    precomputed_probe: CollectionFacetProbe | None = None,
    deadline: float | None = None,
    progress: RowProgress | None = None,
) -> MemberOutcome:
    """Probes, selects facets, fetches, and builds one member inside a revision read.

    It checks response roles before consuming batches. Rows must match all
    selected refs together. SDMX facet IDs only narrow the OR-set of joint
    matches. With no joint candidate, it skips the fetch and returns empty.
    Non-latest rows filter batch by batch. Latest rows buffer for a global
    period reduction. `_finish_member_table` applies conversion, collapse,
    coverage, ceiling checks, and frame construction.

    A probe with no candidate returns the empty outcome before any selection
    or conversion plan (`MemberOutcome.probe_empty`), since the requested places have no observations for its variable.

    Conversion plans resolve before fetch. A supplied one-request
    `precomputed_probe` skips the graph probe. Otherwise the function probes
    (`probe_member`). Rows pass the probe's admission as well as the
    selection. `coverage` supplies
    probe counts and fetch filters. `deadline` is an absolute monotonic time
    passed to SDMX. `progress` tracks non-latest survivors.
    """
    bare_stat_var = bare_stat_var_ref(request.stat_var)
    probe, coverage_gaps = national_currency_probe(
        request,
        probe_member(
            request,
            graph=graph,
            availability=sdmx,
            coverage=coverage,
            precomputed_probe=precomputed_probe,
            deadline=deadline,
        ),
        graph=graph,
        deadline=deadline,
    )
    probe = admitted(probe, request)
    if not probe.candidates:
        validate_empty_member_probe(request, coverage=coverage, graph=graph)
        no_rows = pa.Table.from_batches([], schema=observation_schema(request.declared_roles))
        require_pinned_period(request, no_rows)
        empty = _finish_member_table(
            request,
            {},
            no_rows,
            ceiling=ceiling,
            conversion_plan=None,
            currencies=None,
            default_scope=probe.scope,
        )
        return replace(
            empty,
            probe_empty=True,
            coverage_gaps=coverage_gaps,
            latest_years=latest_years(
                request, elected=None, applied_window=None, read=ReadSeries()
            ),
            read_series={request.stat_var: ReadSeries()},
        )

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
    provenance_refresh = dispatch_refresh(
        selections, precomputed_probe=precomputed_probe, graph=graph
    )
    dispatch_ids = joint_dispatch_facet_ids(probe.candidates, election, member=0)

    def shared(omitted: Sequence[tuple[str, str]]) -> SharedYear | None:
        return shared_probe_year([((request, dispatch_ids, omitted), probe)])

    elected: ElectedRead | None = None
    reads: ReadLog | None = None
    share = ShareRows(cap=ceiling) if request.window.kind != "latest" else None
    filled: set[str] = set()
    if dispatch_ids:
        fetch = partial(
            _fetch_member_batches,
            request,
            filled=filled,
            sdmx=sdmx,
            graph=graph,
            bare_stat_var=bare_stat_var,
            dispatch_ids=dispatch_ids,
            selections=selections,
            probe=probe,
            ceiling=ceiling,
            coverage=coverage,
            deadline=deadline,
            progress=progress,
            streaming_ceiling=streaming_ceiling(conversion_plan, selections, ceiling),
        )
        schema, batches = fetch(share=share)
        reads = ReadLog(
            lambda year, grains: pa.Table.from_batches(
                fetch(year=year, grains=grains)[1], schema=schema
            )
        )
        elected = ElectedRead(
            elect=(
                (lambda omitted: None if (found := shared(omitted)) is None else found.year)
                if request.window.shared and request.window.recorded is None
                else partial(
                    elected_latest_year, request, coverage=coverage, facet_ids=dispatch_ids
                )
            ),
            read=reads,
            counted=partial(
                elected_entities, request, coverage=coverage, facet_ids=dispatch_ids, probe=probe
            ),
        )
    else:
        # No probed candidate's (provenance, measurementMethod, unit) jointly
        # matches all three selected refs at once, so the post-fetch per-row
        # AND-filter would keep zero rows from any fetch. This degrades to
        # empty_result (handled below/in `_finish_member`) without spending a
        # network call. Passing `dispatch_ids` through unconditionally would
        # be wrong here: `stream_observation_batches` treats a falsy
        # `facet_ids` as "no facetId filter" (fetch every facet), the
        # opposite of what an empty joint dispatch set means.
        log_no_joint_facet_match(request.stat_var, selections)
        schema = observation_schema(request.declared_roles)
        batches = []

    survivors = pa.Table.from_batches(batches, schema=schema)
    table, currencies, year, omitted = servable_rows(
        survivors,
        window=request.window,
        selections=selections,
        admission=probe.admission,
        conversion_plan=conversion_plan,
        ceiling_check=partial(
            check_servable_ceiling,
            request,
            selections=selections,
            conversion_plan=conversion_plan,
            ceiling=ceiling,
        ),
        elected=elected,
    )
    served = columnar.elected_rows(table, year=year, pinned=recorded_period(request.window))
    require_pinned_period(request, served)
    outcome = _finish_member_table(
        request,
        selections,
        served,
        ceiling=ceiling,
        conversion_plan=conversion_plan,
        currencies=currencies,
        default_scope=probe.scope,
        year_totals=share_totals(
            request,
            survivors,
            share=share,
            selections=selections,
            admission=probe.admission,
            reads=reads,
        ),
    )
    read = read_series(
        dispatch_ids, continuing_facet_ids(probe.candidates, election, member=0), omitted
    )
    return replace(
        outcome,
        provenance_refresh=provenance_refresh,
        candidate_provenances=frozenset(c.provenance_id for c in probe.candidates),
        coverage_gaps=coverage_gaps,
        latest_years=latest_years(
            request,
            elected=year,
            applied_window=outcome.applied_window,
            read=read,
            served_period=outcome.served_period,
            shared=shared(omitted),
        ),
        read_series={request.stat_var: read},
        held_runs=read_runs([(probe.candidates, frozenset(dispatch_ids))]),
        stated_units=stated_unit_entries([request], filled),
    )


def surviving_tables(
    batches: Iterator[pa.RecordBatch],
    *,
    schema: pa.Schema,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
) -> Iterator[pa.Table]:
    """Each batch filtered by window, facet, admission, and observed-value rules, as the read
    yields it."""
    for batch in batches:
        table = pa.Table.from_batches([batch], schema=schema)
        yield table.filter(
            columnar.survivor_mask(table, selections=selections, window=window, admission=admission)
        )


def collect_surviving_batches(
    batches: Iterator[pa.RecordBatch],
    *,
    schema: pa.Schema,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    admission: RowAdmission,
    ceiling: int | None,
    stat_var: str,
    progress: RowProgress | None = None,
    share: ShareRows | None = None,
) -> list[pa.RecordBatch]:
    """Keeps each batch's survivors, the rows its row pass serves (`row_pass_mask`) that
    `admission` admits.

    Raises `OverCeilingError` as soon as survivors exceed `ceiling`, with up
    to one batch of overshoot, and so stops pulling batches from the read. A `None`
    ceiling keeps every survivor (`streaming_ceiling`).
    The admitted rows read only to count a partial year's reported share go to `share`,
    and are dropped with none given. The ceiling and progress never count them.
    Progress, when supplied, counts each batch's surviving rows. Latest windows
    are reduced after buffering the response.
    """
    survivors: list[pa.RecordBatch] = []
    survivor_count = 0
    for batch in batches:
        table = pa.Table.from_batches([batch], schema=schema)
        served, share_only = row_pass_mask(table, selections=selections, window=window)
        admitted = columnar.admission_mask(table, admission=admission)
        survivor_table = table.filter(pc.and_(served, admitted))
        if share is not None and share_only is not None:
            share.add(table.filter(pc.and_(share_only, admitted)))
        survivor_count += survivor_table.num_rows
        survivors.extend(survivor_table.to_batches())
        if progress is not None:
            progress.add(survivor_table.num_rows)
        if ceiling is not None and survivor_count > ceiling:
            message, detail = _mid_stream_ceiling_message(stat_var, chunk_size=1, ceiling=ceiling)
            raise OverCeilingError(
                message, detail=detail, ceiling_kind="rows", count=survivor_count, cap=ceiling
            )
    return survivors


def require_pinned_period(request: MaterialisationRequest, served: pa.Table) -> None:
    """Refuses a `latest` member whose `served` rows, read at its recorded periods
    (`recorded_periods`), fail the recorded read's expectation (`RecordedRead.served`). A
    `StatVar` the version served needs rows at its recorded period alone, a member the probe
    or the election leaves with nothing to read included. A `StatVar` the version served
    nothing of needs zero rows. Either way a later period, or rows the version lacked, would
    make a different version. A served `StatVar` whose record holds no period is not checked:
    its version predates recorded periods and the rebuild reads the whole recorded year. An
    unserved one of such a record still needs zero rows over that year.
    Raises `PinnedPeriodGoneError`."""
    window = request.window
    recorded = window.recorded if window.kind == "latest" else None
    if recorded is None:
        return
    if not recorded.served:
        if served.num_rows > 0:
            raise PinnedPeriodGoneError(
                f"{request.stat_var} now has observations, and the recorded version served none"
            )
        return
    if not recorded.periods:
        return
    if served.num_rows == 0:
        raise PinnedPeriodGoneError(
            f"{request.stat_var} has no observation at {', '.join(recorded.periods)}, the "
            "period the recorded version served; upstream no longer holds it"
        )
    periods = {*pc.unique(served["TIME_PERIOD"]).to_pylist()}
    if periods != set(recorded.periods):
        raise PinnedPeriodGoneError(
            f"{request.stat_var} reads {sorted(map(str, periods))} where the recorded version "
            f"served only {', '.join(recorded.periods)}"
        )


def _finish_member_table(
    request: MaterialisationRequest,
    selections: dict[str, FacetSelection],
    table: pa.Table,
    *,
    ceiling: int,
    conversion_plan: MemberConversionPlan | None,
    currencies: EntityCurrencies | None,
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE,
    year_totals: Mapping[tuple[str | None, str], YearTotals] | None = None,
) -> MemberOutcome:
    """Converts an already-filtered member table (`servable_rows`) in one batched call that
    also records each observation group's conversion (`convert_by_series`), summarises it, then builds
    its `Frame`. `year_totals` has the sums a partial year's reported share is read
    from (`share_totals`), recorded as they are.

    Duplicate identity facets collapse before conversion because collapse
    reads `unit` as a string. A missing plan skips arithmetic. Coverage and
    the ceiling check use the converted rows. The grammar receives `unit`
    unchanged, whether it is a native string or converted struct. The servable rows of a
    selection a method continues, and of a role-shaped current-price member, are checked
    against the ceiling before conversion (`check_servable_ceiling`). A frame whose periods
    have more than one grain raises `MixedGrainError` (`frame_build.period_grains`).
    """
    check_servable_ceiling(
        request, table, selections=selections, conversion_plan=conversion_plan, ceiling=ceiling
    )
    table, conversion_record, series_conversions = convert_by_series(
        conversion_plan, table, request=request, currencies=currencies
    )
    conversion_recipe_id = (
        conversion_plan.recipe.recipe_id
        if conversion_plan is not None and conversion_plan.recipe is not None
        else None
    )

    applied_window = compute_applied_window(request.window, columnar.served_year_bounds(table))
    coverage = columnar.coverage(
        table, declared_roles=request.declared_roles, applied_window=applied_window
    )
    check_ceiling(coverage, ceiling=ceiling)  # over_ceiling raises before Frame.build
    served_entities_by_role = columnar.served_entities_by_role(table, roles=request.declared_roles)

    frame = build_frame_from_table(
        table, role_keys=request.declared_roles, stat_var=request.stat_var
    )
    grains = period_grains(frame)
    if len(grains) > 1:
        raise MixedGrainError(grains, stat_vars=[request.stat_var])
    return MemberOutcome(
        frame=frame,
        served_entities_by_role=served_entities_by_role,
        selections=selections,
        coverage=coverage,
        applied_window=applied_window,
        conversion_record=conversion_record,
        conversion_recipe_id=conversion_recipe_id,
        default_scope=default_scope,
        series_conversions=series_conversions,
        year_totals=dict(year_totals or {}),
        latest_served={request.stat_var: served_series(table, request.declared_roles)}
        if request.window.kind == "latest"
        else {},
        served_period=columnar.newest_period(table) if request.window.kind == "latest" else None,
    )


@dataclass(frozen=True)
class MemberFetchPlan:
    """Has one member's selections, dispatch IDs, admission, and conversion plan.

    Group plans include the group's shared selections and each member's admission.
    `continuing_ids` has the dispatch IDs of the method continuing the selected observation group
    (`continuing_facet_ids`). `unserved` marks a group member the election leaves out
    (`group_facets.GroupElection.unserved`): it dispatches no rows and plans no conversion.
    """

    selections: dict[str, FacetSelection]
    dispatch_ids: tuple[str, ...]
    admission: RowAdmission
    conversion_plan: MemberConversionPlan | None
    default_scope: DefaultPlaceScope = NO_DEFAULT_SCOPE
    continuing_ids: tuple[str, ...] = ()
    unserved: bool = False


def request_batch_key(request: MaterialisationRequest) -> tuple[object, ...]:
    """Keys a shared fetch by origin, declared roles, entity scope, and latest-window status.

    UN System Data Commons variables are read from the UN deployment and the
    rest from our SDMX service, so the two never share a fetch. A request
    includes one `TIME_PERIOD` filter, so latest and other windows cannot
    share. Admission estimates use the same key and `dispatch_lanes`. The roles
    and scope are `facets.request_scope_key`, which also groups the facet probe.
    """
    return (
        is_un_dcid(bare_stat_var_ref(request.stat_var)),
        *request_scope_key(request),
        request.window.kind == "latest",
        recorded_periods(request.window) is not None,
    )


@dataclass(frozen=True)
class ShapeChunk:
    """Groups members with matching roles, entity scope, and latest-window status.

    Each chunk has distinct bare statistical variables, so `index_by_stat_var` routes rows
    unambiguously. Member indices retain request order and respect the lane
    target. The shared filters apply to every member in the chunk.
    """

    member_indices: tuple[int, ...]
    bare_stat_vars: tuple[str, ...]
    role_bindings: Mapping[str, EntityFilter]
    index_by_stat_var: dict[str, int]


def plan_collection_chunks(
    requests: Sequence[tuple[str, MaterialisationRequest]],
    *,
    places: Sequence[Sequence[str]],
    lanes: int = DEFAULT_PLANNING_LANES,
    idle: Collection[int] = frozenset(),
) -> list[ShapeChunk]:
    """Groups requests by `request_batch_key`, then splits each group into chunks.

    Repeated bare statistical variables force a chunk boundary for unambiguous row routing.
    `lanes` defaults to 1. Dispatch callers pass their concurrency. Chunks
    retain input order so singleton fetch failures follow request order.
    `places` lists, for each request in order, the places its probe resolved
    when it is subject-only and binds no entity (`MemberProbe.places`), and is
    empty for the rest. Such requests share a chunk only when their places
    match, and the chunk includes those places as its entity filter
    (`facets.fetch_role_bindings`).

    `idle` has the positions of requests that dispatch no facet
    (`MemberFetchPlan.dispatch_ids` is empty). They form separate chunks, one per
    group and split only at a repeated `StatVar`, which `generate_chunk` answers with empty
    tables and no request, so no request names their statistical variables and the lane target spreads
    only the requests that fetch.
    """
    groups: dict[tuple[object, ...], list[int]] = {}
    for index, (_spec_id, request) in enumerate(requests):
        key = (index in idle, request_batch_key(request), tuple(places[index]))
        groups.setdefault(key, []).append(index)

    chunks: list[ShapeChunk] = []
    for (idle_group, *_), indices in groups.items():
        first = requests[indices[0]][1]
        role_bindings = fetch_role_bindings(
            first.role_bindings, first.declared_roles, places=places[indices[0]]
        )
        bare_stat_vars = [bare_stat_var_ref(requests[i][1].stat_var) for i in indices]
        group_lanes = 1 if idle_group else lanes
        for position_group in stat_var_chunk_positions(bare_stat_vars, lanes=group_lanes):
            chunk_indices = [indices[position] for position in position_group]
            chunks.append(_build_shape_chunk(chunk_indices, requests, role_bindings=role_bindings))

    chunks.sort(key=lambda chunk: chunk.member_indices[0])
    return chunks


def stat_var_chunk_positions(bare_stat_vars: Sequence[str], *, lanes: int) -> list[tuple[int, ...]]:
    """Splits ordered positions into `min(lanes, len(bare_stat_vars))` runs of consecutive
    positions whose sizes differ by at most one, and cuts a run again at a repeated bare
    `StatVar`, so each group has one occurrence of each `StatVar`.

    Admission estimates use the same rule over a superset of the members a mint fetches
    (`dfo_apis.datasets.admission.admission.sync_estimate`). Since `dispatch_lanes` never falls as members
    are added, neither does the run count, so the estimate can only overshoot the requests
    sent. Runs of `ceil(n / lanes)` positions would not have this: under the lane floor of
    four, five positions make three runs and four make four.
    """
    count = len(bare_stat_vars)
    runs = min(max(1, lanes), count)
    groups: list[tuple[int, ...]] = []
    for run in range(runs):
        current: list[int] = []
        current_stat_vars: set[str] = set()
        for position in range(run * count // runs, (run + 1) * count // runs):
            if bare_stat_vars[position] in current_stat_vars:
                groups.append(tuple(current))
                current = []
                current_stat_vars = set()
            current.append(position)
            current_stat_vars.add(bare_stat_vars[position])
        groups.append(tuple(current))
    return groups


def _build_shape_chunk(
    indices: Sequence[int],
    requests: Sequence[tuple[str, MaterialisationRequest]],
    *,
    role_bindings: Mapping[str, EntityFilter],
) -> ShapeChunk:
    member_indices = tuple(indices)
    bare_stat_vars = tuple(bare_stat_var_ref(requests[i][1].stat_var) for i in member_indices)
    index_by_stat_var = dict(zip(bare_stat_vars, member_indices, strict=True))
    return ShapeChunk(
        member_indices=member_indices,
        bare_stat_vars=bare_stat_vars,
        role_bindings=role_bindings,
        index_by_stat_var=index_by_stat_var,
    )


@dataclass(frozen=True)
class _MemberFetchResult:
    """One routed member table, using the chunk header's schema.

    Non-latest tables have survivors, and `share` the rows read only to count a partial
    year's reported share (`row_pass_mask`). Latest tables have raw rows for later
    reduction, with no `share`. Members with no rows still receive an empty, typed table.
    `read_year` reads a fetched `latest` member's rows at one year (`ElectedRead.read`), and
    is None for every other member.
    """

    table: pa.Table
    read_year: YearRead | None = None
    share: ShareRows | None = None


def _chunk_time_period(
    chunk: ShapeChunk,
    member_requests: Mapping[int, MaterialisationRequest],
    *,
    year: int | None,
    period: str | None = None,
) -> Literal["LATEST"] | list[str] | None:
    """The `TIME_PERIOD` filter of a `latest` chunk's one read. A chunk whose members repeat
    recorded reads (`request_batch_key` keeps them apart from the rest) asks for every
    member's recorded periods (`recorded_periods`) alone, so upstream returns nothing else,
    whichever `period` the group found. Each member then keeps its own
    (`columnar.family_rows`). Any other chunk reads `period` when the group found one, else
    as its first member's window does."""
    windows = [member_requests[i].window for i in chunk.member_indices]
    recorded = {period for window in windows for period in recorded_periods(window) or ()}
    if recorded:
        return sorted(recorded)
    if period is not None:
        return [period]
    return time_period_for_window(windows[0], year=year)


def generate_chunk(
    chunk: ShapeChunk,
    requests: Sequence[tuple[str, MaterialisationRequest]],
    plans: Sequence[MemberFetchPlan],
    *,
    sdmx: SdmxClient,
    graph: GraphReader,
    ceiling: int,
    raw_budget: RawRowBudget,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
    year: int | None = None,
    period: str | None = None,
    filled: set[str] | None = None,
) -> dict[int, _MemberFetchResult]:
    """Fetches a chunk's members in one SDMX request and routes rows by `StatVar`.

    Header roles are checked before batches are consumed. The shared
    `facetId` filter is the union of member dispatch IDs and only narrows
    the read. Each member's row mask enforces its selection and
    admission. An empty union skips the fetch. Every member keeps only rows
    under its dispatch IDs (`columnar.dispatched_rows`), so a member with
    none, whether its probe did not find any facet or none at the group's cadence,
    serves nothing. Under place admission a row naming no facet or no place
    still reaches the member's admission mask, which refuses it as malformed;
    a role-bearing member with no dispatch IDs is skipped outright, since its
    mask keeps every row.

    Batches are routed in runs (`BatchRouter`), each run masked once for the masks its
    members share (`batch_survivors`), and non-latest members keep the rows
    `columnar.survivor_mask` keeps. Exceeding the member's `streaming_ceiling` raises
    `OverCeilingError`, with up to one SDMX batch of overshoot; a selection a method
    continues counts its rows once the continuation filters them, and a conversion that omits
    rows after omission (`streaming_ceiling`). Latest chunks are
    homogeneous. A latest chunk given `year`, the year its read elected for every member
    (`_family_election`), asks SDMX for that year's periods alone, so one request per chunk
    reads every member at it. Without `year` SDMX returns one row per observation group at its newest
    period. The caller's `servable_rows` then reduces the rows and checks their coverage.

    `raw_budget` is shared by every group chunk. Each stream
    uses `raw_budget.total` as `max_rows`, while each batch draws from the
    shared total when `BatchRouter` routes it. A batch can overshoot that
    total before the check raises `OverCeilingError`. An SDMX cap error raises the same error. A `latest`
    member read again at the year it elected (`_MemberFetchResult.read_year`) is one more
    request naming that member alone, and its rows draw on the same total.

    SDMX rejects a chunk whose statistical variables disagree on observation properties. A
    `StatVar` with no graph node has none, so one absent member breaks the whole
    chunk. On that rejection `_absent_stat_vars` probes the chunk in `graph`:
    absent statistical variables raise `MembersNotHeldError`. A chunk with every member present, or a probe
    that fails, re-raises the SDMX error.

    `deadline` is an absolute monotonic time passed to SDMX. Its transport
    timeout or this deadline can expire first.
    """
    member_requests = {i: requests[i][1] for i in chunk.member_indices}
    chunk_facet_ids = tuple(
        sorted({fid for i in chunk.member_indices for fid in plans[i].dispatch_ids})
    )
    if not chunk_facet_ids:
        for i in chunk.member_indices:
            log_no_joint_facet_match(member_requests[i].stat_var, plans[i].selections)
        return {
            i: _MemberFetchResult(
                table=pa.Table.from_batches(
                    [], schema=observation_schema(member_requests[i].declared_roles)
                )
            )
            for i in chunk.member_indices
        }

    latest_indices = {i for i in chunk.member_indices if member_requests[i].window.kind == "latest"}
    # `plan_collection_chunks` never mixes a `"latest"` member with a
    # non-`"latest"` one in the same chunk, so `latest_indices` here is
    # always either every member in `chunk` or none of them.
    time_period = (
        _chunk_time_period(chunk, member_requests, year=year, period=period)
        if latest_indices
        else None
    )
    parts: dict[int, list[pa.RecordBatch]] = {i: [] for i in chunk.member_indices}
    shares = {i: ShareRows(cap=ceiling) for i in chunk.member_indices if i not in latest_indices}
    survivor_counts: dict[int, int] = dict.fromkeys(chunk.member_indices, 0)
    streaming_ceilings = {
        i: streaming_ceiling(plans[i].conversion_plan, plans[i].selections, ceiling)
        for i in chunk.member_indices
    }
    # Every member in `chunk` shares one `declared_roles` (`ShapeChunk`'s
    # docstring), so `dispatch_entities_and_roles` needs only the
    # first member's copy of it to speak for the whole chunk. See that
    # function's docstring for `entities`/`roles`.
    chunk_declared_roles = member_requests[chunk.member_indices[0]].declared_roles
    entities, dispatch_roles = dispatch_entities_and_roles(
        role_bindings=chunk.role_bindings,
        declared_roles=chunk_declared_roles,
        bare_stat_vars=chunk.bare_stat_vars,
        coverage=coverage,
    )

    def draw(batch: pa.RecordBatch) -> None:
        """Counts `batch` against the shared raw-row budget."""
        used = raw_budget.consume(batch.num_rows)
        if used > raw_budget.total:
            message, detail = _raw_guard_message(
                chunk,
                member_requests,
                observed=used,
                cap_kind="rows",
                raw_budget=raw_budget,
                ceiling=ceiling,
            )
            raise OverCeilingError(
                message, detail=detail, ceiling_kind="rows", count=used, cap=raw_budget.total
            )

    def over_cap(exc: SdmxCapExceededError) -> OverCeilingError:
        message, detail = _raw_guard_message(
            chunk,
            member_requests,
            observed=exc.observed,
            cap_kind=exc.cap_kind,
            raw_budget=raw_budget,
            ceiling=ceiling,
        )
        return OverCeilingError(
            message,
            detail=detail,
            ceiling_kind="bytes" if exc.cap_kind == "bytes" else "rows",
            count=exc.observed,
            cap=exc.cap,
        )

    stream = partial(
        stream_observation_batches,
        sdmx=sdmx,
        graph=graph,
        entities=entities,
        roles=dispatch_roles,
        max_rows=raw_budget.total,
        deadline=deadline,
        stated_units=stated_units(member_requests.values()),
        filled=filled,
    )

    def read_year(index: int, schema: pa.Schema, year: int, grains: Grains) -> pa.Table:
        """Member `index`'s rows in `year` at `grains`, under its dispatch ids."""
        plan = plans[index]
        try:
            with stream(
                variables=[bare_stat_var_ref(member_requests[index].stat_var)],
                facet_ids=plan.dispatch_ids,
                time_period=time_period_for_window(
                    member_requests[index].window, year=year, grains=grains
                ),
                exact_periods=recorded_periods(member_requests[index].window) is not None,
            ) as (_roles, sdmx_batches):
                batches: list[pa.RecordBatch] = []
                for batch in sdmx_batches:
                    draw(batch)
                    batches.append(
                        columnar.dispatched_rows(
                            batch, facet_ids=plan.dispatch_ids, admission=plan.admission
                        )
                    )
        except SdmxCapExceededError as exc:
            raise over_cap(exc) from exc
        return pa.Table.from_batches(batches, schema=schema)

    try:
        with stream(
            variables=list(chunk.bare_stat_vars),
            facet_ids=chunk_facet_ids,
            time_period=time_period,
            exact_periods=any(
                recorded_periods(member_requests[i].window) is not None
                for i in chunk.member_indices
            ),
        ) as (roles, sdmx_batches):
            for i in chunk.member_indices:
                check_role_divergence(roles, member_requests[i])
            schema = observation_schema(roles)

            def admit(index: int, rows: _PassedRows) -> None:
                """Adds one member's survivors and share rows, and checks its streaming
                ceiling against its survivors."""
                parts[index].extend(rows.served)
                if index in latest_indices:
                    # Raw, pre-reduction rows for a `"latest"` member:
                    # bounded by the shared `raw_budget` draw alone.
                    # The caller's `servable_rows` reduces this buffer
                    # to its single latest period and checks the
                    # resulting coverage against `ceiling` afterwards.
                    return
                for batch in rows.share:
                    shares[index].add(batch)
                survivor_counts[index] += sum(part.num_rows for part in rows.served)
                member_ceiling = streaming_ceilings[index]
                if member_ceiling is not None and survivor_counts[index] > member_ceiling:
                    message, detail = _mid_stream_ceiling_message(
                        member_requests[index].stat_var,
                        chunk_size=len(chunk.member_indices),
                        ceiling=ceiling,
                    )
                    raise OverCeilingError(
                        message,
                        detail=detail,
                        ceiling_kind="rows",
                        count=survivor_counts[index],
                        cap=ceiling,
                    )

            router = BatchRouter(
                partial(
                    batch_survivors,
                    alike=members_alike(
                        set(chunk.index_by_stat_var.values()),
                        plans=plans,
                        requests=member_requests,
                        latest=latest_indices,
                    ),
                    index_by_bare_stat_var=chunk.index_by_stat_var,
                    plans=plans,
                    requests=member_requests,
                    latest=latest_indices,
                    schema=schema,
                ),
                admit,
                ceilings=[
                    (index, member_ceiling)
                    for index, member_ceiling in streaming_ceilings.items()
                    if member_ceiling is not None and index not in latest_indices
                ],
                survivor_counts=survivor_counts,
            )
            router.route(sdmx_batches, draw=draw)
            record_elapsed("chunk_route", router.seconds)
            result = {
                i: _MemberFetchResult(
                    table=pa.Table.from_batches(parts[i], schema=schema),
                    read_year=partial(read_year, i, schema) if i in latest_indices else None,
                    share=shares.get(i),
                )
                for i in chunk.member_indices
            }
    except SdmxCapExceededError as exc:
        raise over_cap(exc) from exc
    except SdmxIncompatibleVariablesError as exc:
        try:
            absent = _absent_stat_vars(chunk.bare_stat_vars, graph=graph, deadline=deadline)
        except GraphReadError:
            # The SDMX rejection is deterministic. A retryable probe failure must not replace it.
            logger.warning(
                "could not probe the StatVars of a chunk SDMX rejected as incompatible: %s",
                list(chunk.bare_stat_vars),
                exc_info=True,
            )
            absent = []
        if absent:
            raise MembersNotHeldError(stat_vars=absent) from exc
        raise

    return result


# Rows routed together (`BatchRouter`). The SDMX parser yields one batch per 64 KiB read
# block, about 240 rows, and routing pays a fixed cost per batch for each member's masks.
ROUTE_BATCH_ROWS = 1 << 14


@dataclass(frozen=True)
class _PassedRows:
    """One member's rows of a batch its row pass keeps (`row_pass_mask`): `served`, its
    survivors, and `share`, the rows read only to count a partial year's reported share. A
    `latest` member's rows are raw, all in `served`."""

    served: list[pa.RecordBatch]
    share: list[pa.RecordBatch] = field(default_factory=list)


class BatchRouter[T]:
    """Routes a chunk's SDMX batches in runs of up to `ROUTE_BATCH_ROWS` rows, with the result
    routing each batch on arrival gives: the same survivors, draws, ceiling trip and refusal.

    `survivors` gives each member's survivors of a batch (`batch_survivors`), and `admit` adds
    one member's survivors and raises on its streaming ceiling. A run is routed as one batch
    only while its rows cannot include a member in `ceilings` past its ceiling, since a member
    survives at most a run's rows; a batch that could is routed alone, so a ceiling trips at
    the batch and count it trips at batch by batch. Each batch is drawn when its run is routed,
    so the shared budget has up to a run of rows a draw has not counted yet. A joined run's
    survivors are computed before any of its batches is drawn or admitted, so when the run
    refuses (`SdmxResponseError`), its batches are drawn and routed again one at a time and the
    refusal raised, with its counts, is the first refusing batch's, and no later batch of the
    run draws. A run with no row is routed batch by batch. A read error routes the pending
    run first, as batch-by-batch routing met that run first."""

    def __init__(
        self,
        survivors: Callable[[pa.RecordBatch], Iterable[tuple[int, T]]],
        admit: Callable[[int, T], None],
        *,
        ceilings: Sequence[tuple[int, int]],
        survivor_counts: Mapping[int, int],
    ) -> None:
        self._survivors = survivors
        self._admit = admit
        self._ceilings = ceilings
        self._survivor_counts = survivor_counts
        self._pending: list[pa.RecordBatch] = []
        self._pending_rows = 0
        self.seconds = 0.0

    def route(
        self, batches: Iterable[pa.RecordBatch], *, draw: Callable[[pa.RecordBatch], None]
    ) -> None:
        """Routes every batch of `batches`, each drawn by `draw` immediately before it is routed."""
        batch_iter = iter(batches)
        while True:
            try:
                batch = next(batch_iter, None)
            except Exception:
                self._flush(draw)
                raise
            if batch is None:
                self._flush(draw)
                return
            self._add(batch, draw)

    def _may_trip(self, rows: int) -> bool:
        return any(
            self._survivor_counts[index] + rows > ceiling for index, ceiling in self._ceilings
        )

    def _add(self, batch: pa.RecordBatch, draw: Callable[[pa.RecordBatch], None]) -> None:
        rows = self._pending_rows + batch.num_rows
        if self._pending and (rows > ROUTE_BATCH_ROWS or self._may_trip(rows)):
            self._flush(draw)
        self._pending.append(batch)
        self._pending_rows += batch.num_rows
        if self._may_trip(self._pending_rows):
            self._flush(draw)

    def _flush(self, draw: Callable[[pa.RecordBatch], None]) -> None:
        batches, rows = self._pending, self._pending_rows
        self._pending, self._pending_rows = [], 0
        started = time.perf_counter()
        try:
            if len(batches) > 1 and rows:
                (joined,) = pa.Table.from_batches(batches).combine_chunks().to_batches()
                try:
                    survivors = list(self._survivors(joined))
                except SdmxResponseError:
                    pass
                else:
                    for batch in batches:
                        draw(batch)
                    self._admit_all(survivors)
                    return
            for batch in batches:
                draw(batch)
                self._admit_all(self._survivors(batch))
        finally:
            self.seconds += time.perf_counter() - started

    def _admit_all(self, survivors: Iterable[tuple[int, T]]) -> None:
        for index, rows in survivors:
            self._admit(index, rows)


def members_alike(
    members: Iterable[int],
    *,
    plans: Sequence[MemberFetchPlan],
    requests: Mapping[int, MaterialisationRequest],
    latest: Collection[int],
) -> list[list[int]]:
    """`members` grouped by dispatch ids, admission, selections and window, so that the members
    of a group pass the same masks of a batch (`survivors_by_member`). An admission can list
    thousands of places or pairs, so a chunk compares them once for all its batches."""
    alike: list[tuple[tuple[object, ...], list[int]]] = []
    for index in members:
        plan = plans[index]
        key = (
            index in latest,
            plan.dispatch_ids,
            plan.selections,
            requests[index].window,
            plan.admission,
        )
        found = next((group for held, group in alike if held == key), None)
        if found is None:
            alike.append((key, [index]))
        else:
            found.append(index)
    return [group for _key, group in alike]


def batch_survivors(
    batch: pa.RecordBatch,
    *,
    alike: Sequence[Sequence[int]],
    index_by_bare_stat_var: Mapping[str, int],
    plans: Sequence[MemberFetchPlan],
    requests: Mapping[int, MaterialisationRequest],
    latest: Collection[int],
    schema: pa.Schema,
) -> Iterator[tuple[int, _PassedRows]]:
    """Each served member's rows of one SDMX `batch`, in `split_by_variable`'s member order:
    the rows `member_survivors` keeps. A role-bearing member dispatching no facet serves
    nothing and is skipped: its admission mask keeps every row, so a row naming no facet would
    otherwise pass on the group's shared `selections` alone.

    The masks read each row alone, so the observed-value mask, and the selection and window
    masks of each distinct selection and window, run once over the batch, and the members of
    each group of `alike` (`members_alike`) are filtered together (`survivors_by_member`). The admission
    mask, which refuses malformed rows, runs on their dispatched rows as `member_survivors`
    runs it on one member's.
    When any mask refuses, the members are masked one at a time instead, so the refusal, and
    any ceiling the caller checks between members first, is the one a member-by-member pass
    meets."""
    served = [
        index
        for index in set(index_by_bare_stat_var.values())
        if plans[index].dispatch_ids or not isinstance(plans[index].admission, CoverageAdmission)
    ]
    try:
        survivors = survivors_by_member(
            batch,
            members=served,
            alike=alike,
            index_by_bare_stat_var=index_by_bare_stat_var,
            plans=plans,
            requests=requests,
            latest=latest,
            schema=schema,
        )
    except SdmxResponseError:
        routed = columnar.split_by_variable(batch, index_by_bare_stat_var=index_by_bare_stat_var)
        for index in served:
            yield (
                index,
                member_survivors(
                    routed[index],
                    plan=plans[index],
                    request=requests[index],
                    latest=index in latest,
                    schema=schema,
                ),
            )
        return
    yield from survivors.items()


def survivors_by_member(
    batch: pa.RecordBatch,
    *,
    members: Sequence[int],
    alike: Sequence[Sequence[int]],
    index_by_bare_stat_var: Mapping[str, int],
    plans: Sequence[MemberFetchPlan],
    requests: Mapping[int, MaterialisationRequest],
    latest: Collection[int],
    schema: pa.Schema,
) -> dict[int, _PassedRows]:
    """`batch_survivors` with the batch-wide masks, `members` in order. The members of a group
    of `alike` pass the same masks, so their rows are masked and filtered together, then split
    by member (`_rows_by_member`)."""
    table = pa.Table.from_batches([batch], schema=schema)
    targets = columnar.member_indices(batch, index_by_bare_stat_var=index_by_bare_stat_var)
    served = frozenset(members)
    observed: pa.BooleanArray | None = None
    shared: list[tuple[tuple[object, ...], tuple[pa.BooleanArray, pa.BooleanArray | None]]] = []
    survivors: dict[int, _PassedRows] = {}
    for group in alike:
        # Members of a group dispatch the same facets, so all of them are served or none is.
        if group[0] not in served:
            continue
        plan, request = plans[group[0]], requests[group[0]]
        selected = pc.and_(
            array_kernel("is_in", targets, value_set=pa.array(group, pa.int64())),
            columnar.dispatched_mask(batch, facet_ids=plan.dispatch_ids, admission=plan.admission),
        )
        rows, owners = batch.filter(selected), targets.filter(selected)
        if group[0] in latest:
            raw = _rows_by_member(rows, owners, members=group)
            survivors |= {index: _PassedRows([own]) for index, own in raw.items()}
            continue
        key = (plan.selections, request.window)
        masks = next((found for shared_key, found in shared if shared_key == key), None)
        if masks is None:
            if observed is None:
                observed = columnar.observed_mask(table)
            masks = row_pass_mask(
                table, selections=plan.selections, window=request.window, observed=observed
            )
            shared.append((key, masks))
        admitted = columnar.admission_mask(
            pa.Table.from_batches([rows], schema=schema), admission=plan.admission
        )
        passed = [
            _rows_by_member(
                rows, owners, members=group, mask=pc.and_(mask.filter(selected), admitted)
            )
            for mask in masks
            if mask is not None
        ]
        for index in group:
            survivors[index] = _PassedRows(*([kept[index]] for kept in passed))
    return {index: survivors[index] for index in members}


def _rows_by_member(
    rows: pa.RecordBatch,
    owners: pa.Array,
    *,
    members: Sequence[int],
    mask: pa.BooleanArray | None = None,
) -> dict[int, pa.RecordBatch]:
    """Each of `members`' rows that `mask` keeps, every row with no mask, in the order `rows`
    has them. `owners` names each row's member."""
    if mask is not None:
        rows, owners = rows.filter(mask), owners.filter(mask)
    later, earlier = owners.slice(1), owners.slice(0, max(len(owners) - 1, 0))
    if scalar_kernel("any", array_kernel("less", later, earlier)).as_py():
        rows = rows.take(array_kernel("array_sort_indices", owners))
    counted = array_kernel("value_counts", owners)
    assert isinstance(counted, pa.StructArray)
    counts = dict(
        zip(counted.field("values").to_pylist(), counted.field("counts").to_pylist(), strict=True)
    )
    kept: dict[int, pa.RecordBatch] = {}
    start = 0
    for member in sorted(members):
        count = counts.get(member) or 0
        kept[member] = rows.slice(start, count)
        start += count
    return kept


def member_survivors(
    rows: pa.RecordBatch,
    *,
    plan: MemberFetchPlan,
    request: MaterialisationRequest,
    latest: bool,
    schema: pa.Schema,
) -> _PassedRows:
    """The rows of `rows` a member with `plan` and `request` keeps (`batch_survivors`)."""
    rows = columnar.dispatched_rows(rows, facet_ids=plan.dispatch_ids, admission=plan.admission)
    if latest:
        return _PassedRows([rows])
    table = pa.Table.from_batches([rows], schema=schema)
    served, share_only = row_pass_mask(table, selections=plan.selections, window=request.window)
    admitted = columnar.admission_mask(table, admission=plan.admission)
    return _PassedRows(
        table.filter(pc.and_(served, admitted)).to_batches(),
        table.filter(pc.and_(share_only, admitted)).to_batches() if share_only is not None else [],
    )


def _absent_stat_vars(
    bare_stat_vars: Sequence[str], *, graph: GraphReader, deadline: float | None
) -> list[str]:
    """Returns the statistical variables with no graph node.

    Probes `typeOf`, which every `StatVar` present in the graph includes. A `StatVar` in the graph may lack
    `observationProperties`. The budget is unbounded because an unprobed dcid
    reads as absent.
    """
    arcs = graph.node_arcs_many(
        bare_stat_vars, properties=("typeOf",), individual_probe_budget=None, deadline=deadline
    )
    return [stat_var for stat_var in bare_stat_vars if arcs[stat_var] is None]


def _mid_stream_ceiling_message(stat_var: str, *, chunk_size: int, ceiling: int) -> tuple[str, str]:
    """Formats a member's survivor-count refusal inside a shared chunk.

    Singleton chunks match the single-member message. Larger chunks name
    their other member count. Latest-window rows are checked after reduction.
    """
    message = (
        f"stat_var {stat_var!r} was aborted mid-stream after observing more "
        f"than {ceiling} rows, past the sync materialisation ceiling"
    )
    detail = (
        f"the SDMX upstream read for stat_var {stat_var!r} was aborted "
        f"mid-stream after observing more than {ceiling} rows. "
        f"The exact coverage was not measured"
    )
    if chunk_size > 1:
        clause = (
            f" (fetched together with {chunk_size - 1} other member(s) "
            "sharing this member's own entity scope, in one combined SDMX request)"
        )
        message += clause
        detail += clause
    return message, detail


def _raw_guard_message(
    chunk: ShapeChunk,
    member_requests: Mapping[int, MaterialisationRequest],
    *,
    observed: int,
    # Availability caps also use `"values"`. This /data path receives only
    # `"rows"` or `"bytes"`. Keep the full union to pass `exc.cap_kind` through.
    cap_kind: Literal["rows", "bytes", "values"],
    raw_budget: RawRowBudget,
    ceiling: int,
) -> tuple[str, str]:
    """Formats a shared raw-fetch refusal for group chunks.

    `observed` and `cap_kind` describe either the stream cap or the shared
    row-budget breach. Filtering has not run, so surviving coverage remains
    unknown. Multi-member errors name every member's `StatVar` because rows
    have not yet been attributed to members.
    """
    observed_unit = "bytes" if cap_kind == "bytes" else "rows"
    raw_guard = raw_budget.total
    if len(chunk.member_indices) == 1:
        stat_var = member_requests[chunk.member_indices[0]].stat_var
        return (
            f"the raw SDMX upstream response for stat_var {stat_var!r} was "
            f"too large to filter synchronously (observed {observed} "
            f"{observed_unit}, past this call's shared raw fetch guard "
            f"of {raw_guard} rows)",
            (
                f"the SDMX upstream read for stat_var {stat_var!r} was "
                f"aborted after {observed} {observed_unit}, past this "
                f"call's shared raw fetch guard of {raw_guard} rows. "
                f"This guard bounds memory and transport, across every member of "
                f"this call, on the unfiltered "
                f"upstream response only. Whether this request's actual "
                f"(post-window/facet-filter) coverage would have exceeded "
                f"the sync materialisation ceiling of {ceiling} rows was "
                f"not measured"
            ),
        )
    stat_vars = tuple(member_requests[i].stat_var for i in chunk.member_indices)
    return (
        f"the raw SDMX upstream response for {len(stat_vars)} stat_vars {stat_vars!r} "
        f"fetched together in one combined SDMX request was too large to filter "
        f"synchronously (observed {observed} {observed_unit}, past this "
        f"call's shared raw fetch guard of {raw_guard} rows)",
        (
            f"the SDMX upstream read for stat_vars {stat_vars!r}, fetched together "
            f"in one combined SDMX request sharing an identical entity scope, was "
            f"aborted after {observed} {observed_unit}, past this call's shared "
            f"raw fetch guard of {raw_guard} rows. This guard bounds "
            f"memory and transport, across every member of this call, "
            f"on the unfiltered upstream response only. Whether any one of "
            f"these stat_vars' actual (post-window/facet-filter) coverage would have "
            f"exceeded the sync materialisation ceiling of {ceiling} rows was not "
            f"measured"
        ),
    )
