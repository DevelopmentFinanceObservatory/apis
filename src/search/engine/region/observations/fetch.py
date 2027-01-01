"""Fetch and shape observation previews for standard and role-bearing queries.

A preview reads only the groups its plan serves and elects nothing the plan did not, and no bulk
branch elects a facet. `_build_observations` stays synchronous because resubmit calls it from a
worker thread with no event loop.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, Self, cast

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_NOTHING_TO_PROBE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.coverage import (
    Headline,
    HeadlineYear,
)
from dfo_apis.search.models.spec.observations import (
    ServedLatest,
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
    in_window,
    in_years,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.render.observations import (
    OBSERVATIONS_PREVIEW_TOO_LARGE,
    OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
    PreviewMode,
    SeriesRead,
    assemble_per_series,
    currency_unit_ref,
    observations_too_large,
    observations_windowed_scope,
    preview_mode,
    shared_reporter,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.plans.coverage import (
    answer_headline,
    counted_rows,
    coverage_exclusions,
    headline_from_coverage_index,
    held_rows,
    latest_election,
    latest_missing_year,
    latest_unread_at,
)
from dfo_apis.search.retrieval.plans.facet_election import ranked_facet
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    Admits,
    PlanSeries,
    PlanYears,
    opt_in,
    plan_window,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    current_year,
    read_in_years,
    served_latest,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import (
    READ_DEADLINE_ERRORS,
    UPSTREAM_READ_ERRORS,
)
from dfo_apis.search.runtime.observation_settings import (
    observation_settings,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxClientError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.indexes.series_coverage.reads.latest import LatestRead, series_keys
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.indexes.source_facts.member_folds import status_of
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion
from dfo_data_tools.materialise.facets.candidates import (
    FacetBinding,
    UnitRequest,
    merge_facets_by_series,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.frames.facet_collapse import FacetRank, FacetRankStats, facet_rank
from dfo_data_tools.materialise.frames.stated_unit import StatedUnit, stated_unit_of
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.materialise.reads.graph import (
    GraphReader,
)
from dfo_data_tools.materialise.run.pipeline import (
    finish_materialise_preview,
    materialise_preview,
    prepare_materialise_preview,
)
from dfo_data_tools.materialise.run.preview_generation import (
    SpanRead,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    PreparedPreview,
    PreviewResult,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    UpstreamResponseError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, latest_period
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN
from search.engine.region.observations.bulk_conversion import (
    BulkConversion,
    any_combination_converts,
)
from search.engine.region.observations.bulk_pair_reads import BulkPairSdmx, PlannedRead
from search.engine.region.observations.bulk_role_series import _bulk_role_series
from search.engine.region.observations.bulk_scope import BulkScope, _bulk_scope_series
from search.engine.region.observations.party_totals import (
    CoverageRead,
    KeptYears,
    LeftOutTotals,
    sampled_cut,
    without_party_totals,
)
from search.engine.region.observations.served_years import (
    no_points_in_served_years,
    year_count,
)
from search.engine.region.result import FacetAxisFilter

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)


def _elected_requires_conversion(
    sv_dcids: Sequence[str],
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> bool:
    """Whether any elected combination needs conversion, assumed when `elected` is None."""
    if elected is None:
        return True
    return any(any_combination_converts(elected.get(sv, ())) for sv in sv_dcids)


def _native_unit_refs(
    sv_dcids: Sequence[str],
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> frozenset[str] | None:
    """The elected native units a bulk read narrows its plan to, so it never mixes currencies.

    Refs come from elections, not the request string.
    """
    if elected is None:
        return None
    native_refs = frozenset(
        selection.ref
        for sv in sv_dcids
        for combo in elected.get(sv, ())
        if (selection := combo.get("unit")) is not None and selection.ref is not None
    )
    return native_refs or None


_OBS_PREVIEW_TOTAL_SEMAPHORE = threading.BoundedSemaphore(settings().obs_preview_total_concurrency)
"""Process-wide gate on in-flight per-pair preview fetches, across all `_build_observations` calls.

Tests patch the attribute, since a `BoundedSemaphore` cannot be resized.
"""


@contextmanager
def _preview_permit(deadline: float | None) -> Generator[None]:
    """Take one `_OBS_PREVIEW_TOTAL_SEMAPHORE` permit for the block.

    The wait raises `UpstreamResponseError` after `graph_timeout_s`, or `TimeoutError` at an earlier
    deadline.
    """
    timeout = settings().graph_timeout_s
    bound = bounded_deadline(deadline)
    remaining = None if bound is None else max(0.0, bound - time.monotonic())
    if remaining is not None and remaining < timeout:
        if not _OBS_PREVIEW_TOTAL_SEMAPHORE.acquire(timeout=remaining):
            raise TimeoutError(
                "observation-preview permit not acquired before the deadline "
                "(process-wide semaphore held by other in-flight preview calls)"
            )
    elif not _OBS_PREVIEW_TOTAL_SEMAPHORE.acquire(timeout=timeout):
        raise UpstreamResponseError(
            f"observation-preview permit not acquired within {timeout}s "
            "(process-wide semaphore held by other in-flight preview calls)"
        )
    try:
        yield
    finally:
        _OBS_PREVIEW_TOTAL_SEMAPHORE.release()


# Overflow of `obs_preview_max_pairs` skips the preview, since partial groups would misstate
# coverage. Bulk reads and label lookups are outside the semaphore, except the bulk SDMX request of
# a role-bearing pair preview, which the first read needing it makes under its permit.


_READ_GRAPH = "graph"
_READ_SDMX = "sdmx"
_READ_UPSTREAM_RESPONSE = "upstream response"
_EVERY_FAILING_READ_ORDER: tuple[str, ...] = (_READ_GRAPH, _READ_SDMX, _READ_UPSTREAM_RESPONSE)
"""The join order of `_every_failing_read_message`, stable unlike set iteration."""


def _read_named_by(exc: BaseException) -> str:
    """`UpstreamResponseError` names neither read."""
    if isinstance(exc, GraphReadError):
        return _READ_GRAPH
    if isinstance(exc, SdmxClientError):
        return _READ_SDMX
    return _READ_UPSTREAM_RESPONSE


def _every_failing_read_message(
    reads: set[str], hard_failed: int, dispatched: int, *, plan_mismatched: int = 0
) -> str:
    """Describe failed dispatches and the distinct reads among them.

    No reads and no plan mismatch means no pair had a dispatchable facet, not an upstream failure.
    """
    failed = (
        f"{hard_failed} of {dispatched} requested series could not be served; "
        if dispatched > hard_failed
        else f"all {dispatched} requested series could not be served; "
    )
    if plan_mismatched:
        failed += f"{plan_mismatched} dispatched a facet outside the preview's read plan; "
    if not reads and plan_mismatched:
        return f"{failed}Spec.resolved.observations was not populated."
    if not reads:
        return (
            f"{failed}no (stat_var, entity) pair had a dispatchable facet, so "
            "Spec.resolved.observations was not populated."
        )
    named = [read for read in _EVERY_FAILING_READ_ORDER if read in reads]
    joined = " and ".join(named) if len(named) == 2 else ", ".join(named)
    noun = "read" if len(named) == 1 else "reads"
    return f"{failed}the {joined} {noun} failed, so Spec.resolved.observations was not populated."


def _preview_too_large(count: int) -> tuple[SpecObservations, Warning]:
    observations = observations_too_large(count)
    message = _omission_message(observations, OBSERVATIONS_PREVIEW_TOO_LARGE)
    return observations, Warning(
        code=OBSERVATIONS_PREVIEW_TOO_LARGE, severity="warn", message=message
    )


def _series_too_large(
    count: int, sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]]
) -> tuple[SpecObservations, Warning]:
    logger.warning(
        "observations preview skipped for sv_dcids=%r entities=%r: %d "
        "(stat_var, entity) pairs with data exceeds the %d-pair ceiling",
        sv_dcids,
        obs_entities,
        count,
        observation_settings().obs_preview_max_pairs,
    )
    return _preview_too_large(count)


def _omission_message(observations: SpecObservations, code: str) -> str:
    assert observations.omitted is not None
    assert observations.omitted.reason == code
    return observations.omitted.message


class _Narrowable(Protocol):
    def narrowed(self, admits: Admits) -> Self: ...


_CONVERSION_CLIENTS_UNAVAILABLE = (
    "the observation preview was not fetched: converting it needs the unit decision and "
    "the materialise graph, SDMX client and rate cache."
)


def _bulk_unit[P: _Narrowable](
    plan: P,
    sv_dcids: Sequence[str],
    *,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    deadline: float | None,
) -> tuple[P, BulkConversion | None] | None:
    """A bulk read's plan and conversion under `unit_request`.

    A conversion without elections, clients and rate cache returns None. A natively satisfied
    request narrows the plan to the elected units.
    """
    if unit_request is None:
        return plan, None
    if not _elected_requires_conversion(sv_dcids, elected):
        if (native_refs := _native_unit_refs(sv_dcids, elected)) is not None:
            plan = plan.narrowed(lambda _sv, candidate: candidate.unit in native_refs)
        return plan, None
    if (
        elected is None
        or materialise_graph is None
        or materialise_sdmx is None
        or rate_cache is None
    ):
        return None
    # Deferred to avoid the import cycle with `convertibility`.
    from search.engine.region.convertibility import unit_request_for_materialise

    return plan, BulkConversion(
        unit_request=unit_request_for_materialise(unit_request),
        elected=elected,
        graph=materialise_graph,
        sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )


def _bulk_scope_dispatch(
    plan: PairPlan,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    scope: BulkScope,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    deadline: float | None,
) -> tuple[SpecObservations, Warning | None]:
    """Dispatch a scope-defaulted query through the one-facet bulk branch.

    A range plan is refused, since the read gives one latest point per place.
    """
    if isinstance(plan.years, TimeWindow):
        observations = observations_windowed_scope()
        message = _omission_message(observations, OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED)
        return observations, Warning(
            code=OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED, severity="warn", message=message
        )
    unit = _bulk_unit(
        plan,
        sv_dcids,
        unit_request=unit_request,
        elected=elected,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )
    if unit is None:
        return omitted_observations(
            OBSERVATIONS_CLIENTS_UNAVAILABLE, _CONVERSION_CLIENTS_UNAVAILABLE
        ), None
    plan, conversion = unit
    return _bulk_scope_series(
        plan,
        sv_dcids,
        obs_entities.get("observationAbout", ()),
        scope=scope,
        graph=graph,
        facet_filter=facet_filter,
        member_constraints=member_constraints,
        stated_units=stated_units,
        conversion=conversion,
    )


def _role_bearing_bulk_dispatch(
    plan: ReadPlan | None,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    bound_pairs: int,
    *,
    sdmx: EngineSdmxClient | None,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    deadline: float | None,
    years: frozenset[int] | None = None,
    left_out: LeftOutTotals | None = None,
    coverage: CoverageIndex | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Read a role-bearing answer in bulk, refusing rather than serving a partial preview.

    `years` apply after the unit has narrowed the plan, so the narrowing elects under the plan's
    years.
    """
    readable = (
        isinstance(plan, BulkPlan)
        and sdmx is not None
        and not (isinstance(plan.years, TimeWindow) and plan.read_years is None)
    )
    if not readable:
        # A partial group would misstate coverage, so skip the whole preview.
        logger.warning(
            "observations preview skipped for sv_dcids=%r entities=%r: %d "
            "(stat_var, entity) pairs exceeds the %d-pair ceiling",
            sv_dcids,
            obs_entities,
            bound_pairs,
            observation_settings().obs_preview_max_pairs,
        )
        return _preview_too_large(bound_pairs)
    assert isinstance(plan, BulkPlan) and sdmx is not None  # `readable`
    unit = _bulk_unit(
        plan,
        sv_dcids,
        unit_request=unit_request,
        elected=elected,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )
    if unit is None:
        return omitted_observations(
            OBSERVATIONS_CLIENTS_UNAVAILABLE, _CONVERSION_CLIENTS_UNAVAILABLE
        ), None
    plan, conversion = unit
    if years is not None:
        narrowed = read_in_years(plan, years)
        assert narrowed is not None  # `_build_observations` read the same years first
        bounded = all(_annual(ranked_facet(c, window=None)) for c in plan.candidates.values())
        if not bounded:
            # SDMX takes a year by its four digits, so a facet not annual on evidence reads the
            # whole window and the served years are kept afterwards.
            narrowed = replace(narrowed, read_years=plan.read_years)
        _log_spans(bounded=int(bounded), whole_window=int(not bounded))
        plan = narrowed
    return _bulk_role_series(
        plan,
        sv_dcids,
        sdmx=sdmx,
        graph=graph,
        facet_filter=facet_filter,
        deadline=deadline,
        member_constraints=member_constraints,
        stated_units=stated_units,
        conversion=conversion,
        left_out=left_out,
        coverage=coverage,
    )


_RoleTuple = tuple[tuple[str, str], ...]
_SeriesKey = tuple[str, _RoleTuple]


@dataclass(frozen=True)
class _Dispatch:
    """One preview read: a member at one bound role tuple and its planned groups.

    Roles not in `bound` stay open, and groups share the read. `span`, set for a narrowed plan,
    limits the kept rows while the read still elects under `years`.
    """

    stat_var: str
    bound: _RoleTuple
    series: tuple[PlanSeries, ...]
    years: PlanYears
    elected_year: int | None = None
    span: SpanRead | None = None

    @property
    def group_ids(self) -> frozenset[str]:
        return frozenset(facet_id for s in self.series for facet_id in s.group_ids)

    @property
    def open_roles(self) -> tuple[str, ...]:
        """All groups of a member bind the same roles."""
        bound = {role for role, _dcid in self.bound}
        return tuple(role for role, _dcid in self.series[0].role_tuple if role not in bound)

    def bindings(self, unit_request: UnitRequest | None) -> Mapping[str, FacetBinding]:
        """Under a unit request the unit axis in `state="request"` converts the group's rows."""
        if unit_request is None:
            return {}
        return {"unit": FacetBinding(state="request", request=unit_request)}


def _dispatches(
    series: Sequence[PlanSeries],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    elected: Mapping[str, int],
    served: TimeWindow | None = None,
    selections: Mapping[str, frozenset[str]] | None = None,
) -> list[_Dispatch]:
    """Group planned observation groups into reads, one per member and bound role tuple."""
    bound_roles = {role for role, dcids in obs_entities.items() if dcids}
    grouped: dict[tuple[str, _RoleTuple], list[PlanSeries]] = {}
    for s in series:
        bound = tuple((role, dcid) for role, dcid in s.role_tuple if role in bound_roles)
        grouped.setdefault((s.stat_var, bound), []).append(s)
    dispatches = [
        _Dispatch(
            stat_var=sv,
            bound=bound,
            series=tuple(members),
            years=years,
            elected_year=elected.get(sv) if years == "latest" else None,
        )
        for (sv, bound), members in grouped.items()
    ]
    if served is None:
        return dispatches
    return [
        replace(
            dispatch,
            span=_span_read(
                dispatch,
                served=served,
                selected=(selections or {}).get(dispatch.stat_var, frozenset()),
            ),
        )
        for dispatch in dispatches
    ]


def _span_read(dispatch: _Dispatch, *, served: TimeWindow, selected: frozenset[str]) -> SpanRead:
    """How `dispatch` reads the served span inside the window the plan elected under.

    A read is bounded to the span only where that keeps the rows a read of the whole window would:
    facets annual on evidence, and for several facets ranks from their graph dates. A window with no
    end reads to the clock's year or a facet's later last date, so a lagging graph snapshot cannot
    cut rows.
    """
    span = SpanRead(served=plan_window(served))
    group = [facet for s in dispatch.series for facet in s.group]
    if not group or not all(_annual(f) for f in group):
        return span
    if len(dispatch.group_ids) == 1:
        return replace(span, fetched=span.served)
    years = dispatch.years
    assert years != "latest"  # `read_in_years` narrows a range or every-date plan alone
    assert served.start_year is not None and served.end_year is not None  # `ServedYears.span`
    if years is not None and years.end_year is not None:
        end = years.end_year
    else:
        ends = [year_of(f.latest_date) for f in group]
        if None in ends:
            return span
        end = max(current_year(), *(year for year in ends if year is not None))
    open_roles = dispatch.open_roles
    facets = {f.facet_id: f for f in group}
    ranks: dict[tuple[str, ...], dict[str | None, FacetRank]] = {}
    for s in dispatch.series:
        held = _window_ranks(s, facets=facets, selected=selected, years=years)
        if held is None:
            return span
        role_dcids = dict(s.role_tuple)
        ranks[tuple(role_dcids[role] for role in open_roles)] = held
    fetched = TimeWindow(
        start_year=served.start_year, end_year=max(end, served.end_year), include=served.include
    )
    return replace(span, fetched=plan_window(fetched), ranks=ranks)


def _annual(facet: Facet) -> bool:
    """Whether `facet` is annual on evidence with none against it.

    Every date and bound it lists must be a bare year, so a month in an incomplete date list counts
    against it. Coverage's years and merged coverage facets are no evidence either way.
    """
    own = (*facet.dates, facet.earliest_date, facet.latest_date)
    if not all(date is None or (len(date) == 4 and date.isdigit()) for date in own):
        return False
    if facet.reads_annual:
        return True
    return facet.observation_period == "P1Y" and facet.annual_evidence is not False


def _window_ranks(
    series: PlanSeries,
    *,
    facets: Mapping[str | None, Facet],
    selected: frozenset[str],
    years: PlanYears,
) -> dict[str | None, FacetRank] | None:
    """Each facet's collapse rank over the rows a mint keeps, counted from its graph dates.

    None when a facet with observations has no complete date list. Where graph and SDMX dates
    disagree these ranks can elect another facet than the rows would, which the span read accepts.
    """
    window = years if isinstance(years, TimeWindow) else None
    held: dict[str | None, list[int]] = {facet_id: [] for facet_id in facets}
    for facet in series.group:
        if facet.obs_count > 0 and not (facet.dates and facet.dates_complete):
            return None
        held[facet.facet_id] = [
            year
            for date in facet.dates
            if in_window(date, window) and (year := year_of(date)) is not None
        ]
    last = max(
        (year for facet_id, kept in held.items() if facet_id in selected for year in kept),
        default=None,
    )
    ranks: dict[str | None, FacetRank] = {}
    for facet_id, kept in held.items():
        if facet_id not in selected and last is not None:
            kept = [year for year in kept if year > last]
        ranks[facet_id] = facet_rank(
            FacetRankStats(
                facet_id=facet_id,
                has_period=facets[facet_id].observation_period is not None,
                rows=len(kept),
                span_years=max(kept) - min(kept) if kept else -1,
            )
        )
    return ranks


@dataclass(frozen=True)
class _SeriesRead:
    """A group's points in date order and its row count before read or display limits."""

    points: list[tuple[str, float | None]]
    total_rows: int
    selections: Mapping[str, FacetSelection]
    conversion_record: ConversionRecord | None
    estimated_dates: frozenset[str] = frozenset()
    reporters: Mapping[str, object] = field(default_factory=dict)

    @property
    def reporting_organisation(self) -> str | None:
        """The member provenance that reported every point kept."""
        return shared_reporter(self.reporters.get(date) for date, _value in self.points)

    @property
    def holds_estimates(self) -> bool:
        """Follows the points kept, so cutting the estimated ones drops the flag."""
        return any(date in self.estimated_dates for date, _value in self.points)


def _split_series(dispatch: _Dispatch, result: PreviewResult) -> dict[_SeriesKey, _SeriesRead]:
    """Split rows into planned observation groups, dropping rows for role tuples outside the plan."""
    open_roles = dispatch.open_roles
    if not open_roles:
        (series,) = dispatch.series
        return {
            (series.stat_var, series.role_tuple): _SeriesRead(
                points=sorted(_frame_points(result.frame.rows, result), key=lambda p: p[0]),
                total_rows=result.total_rows,
                selections=result.selections,
                conversion_record=result.conversion_record,
                estimated_dates=_estimated_dates(result.frame.rows, columns=result.frame.columns),
                reporters=_reporters(result.frame.rows, columns=result.frame.columns),
            )
        }
    columns = result.frame.columns
    indices = [columns.index(role) for role in open_roles]
    rows_by_dcids: dict[tuple[str, ...], list[tuple[object, ...]]] = {}
    for row in result.frame.rows:
        rows_by_dcids.setdefault(tuple(cast(str, row[i]) for i in indices), []).append(row)
    reads: dict[_SeriesKey, _SeriesRead] = {}
    for s in dispatch.series:
        by_role = dict(s.role_tuple)
        dcids = tuple(by_role[role] for role in open_roles)
        rows = rows_by_dcids.get(dcids, [])
        points = sorted(_frame_points(rows, result), key=lambda p: p[0])
        reads[(s.stat_var, s.role_tuple)] = _SeriesRead(
            points=points,
            total_rows=result.series_total_rows.get(dcids, 0),
            selections=result.selections,
            conversion_record=result.series_conversion_records.get(dcids),
            estimated_dates=_estimated_dates(rows, columns=columns),
            reporters=_reporters(rows, columns=columns),
        )
    return reads


def _estimated_dates(
    rows: Sequence[tuple[object, ...]], *, columns: Sequence[str]
) -> frozenset[str]:
    """Dates of rows with a measurement method classed as estimated under the row's provenance."""
    date = columns.index("time_period")
    method, provenance = columns.index("measurementMethod"), columns.index("provenance")
    return frozenset(
        cast(str, row[date])
        for row in rows
        if status_of(cast("str | None", row[method]), cast("str | None", row[provenance]))
        == "estimated"
    )


def _reporters(rows: Sequence[tuple[object, ...]], *, columns: Sequence[str]) -> dict[str, object]:
    if REPORTING_ORGANISATION_COLUMN not in columns:
        return {}
    date, reporter = columns.index("time_period"), columns.index(REPORTING_ORGANISATION_COLUMN)
    return {cast(str, row[date]): row[reporter] for row in rows}


def _at_latest_periods(
    reads: Mapping[_SeriesKey, _SeriesRead],
) -> tuple[dict[_SeriesKey, _SeriesRead], tuple[_SeriesKey, ...]]:
    """Reduce a `latest` read's groups to one period across every read, as a mint does.

    Also returns the keys dropped for having no point there.
    """
    latest = latest_period(date for read in reads.values() for date, _v in read.points)
    kept: dict[_SeriesKey, _SeriesRead] = {}
    dropped: list[_SeriesKey] = []
    for key, read in reads.items():
        points = [point for point in read.points if point[0] == latest]
        if points:
            kept[key] = replace(read, points=points, total_rows=len(points))
        else:
            dropped.append(key)
    return kept, tuple(dropped)


def _in_years(
    reads: Mapping[_SeriesKey, _SeriesRead], years: frozenset[int]
) -> dict[_SeriesKey, _SeriesRead]:
    """Keep each read's points in `years`, before any limit cuts.

    A point with no leading year is kept, as `in_window` keeps it.
    """
    kept: dict[_SeriesKey, _SeriesRead] = {}
    for key, read in reads.items():
        points = [point for point in read.points if in_years(point[0], years)]
        if points:
            cut = len(read.points) - len(points)
            kept[key] = replace(read, points=points, total_rows=read.total_rows - cut)
    return kept


def _scope_read_in_years(years: frozenset[int]) -> tuple[SpecObservations, Warning]:
    """The refusal of a scope-defaulted preview asked for served `years`, which is a caller defect."""
    logger.error(
        "observation preview refused: a scope-defaulted read cannot read rows in the %d "
        "served years %r",
        len(years),
        sorted(years),
    )
    message = (
        "the observation preview was not fetched: a read of defaulted places serves one "
        "latest point per place and cannot read rows in the years it was asked for."
    )
    return (
        omitted_observations(OBSERVATIONS_PROBE_FAILED, message),
        Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=message),
    )


def _no_points_in_years(years: frozenset[int]) -> tuple[SpecObservations, None]:
    return (
        omitted_observations(
            OBSERVATIONS_NO_POINTS,
            f"the observation preview read no rows: the answer's years hold none of the "
            f"{year_count(years)} it previews.",
            dispatched=0,
            empty=0,
        ),
        None,
    )


def _every_row_omitted(read: _SeriesRead) -> bool:
    """Whether conversion omitted every row, for want of a currency or deflator."""
    record = read.conversion_record
    return (
        read.total_rows == 0
        and record is not None
        and bool(record.omitted_entities or record.deflator_omitted)
    )


def _frame_points(
    rows: Sequence[tuple[object, ...]], result: PreviewResult
) -> list[tuple[str, float | None]]:
    columns = result.frame.columns
    date_idx, value_idx = columns.index("time_period"), columns.index("value")
    return [(cast(str, row[date_idx]), cast("float | None", row[value_idx])) for row in rows]


def _dispatched_facet_ids(result: PreviewResult) -> frozenset[str]:
    return frozenset(
        selection.dispatch_facet_id
        for selection in result.selections.values()
        if selection.dispatch_facet_id is not None
    )


def _dispatched_selection_ids(selections: Mapping[str, FacetSelection]) -> frozenset[str]:
    return frozenset(
        selection.dispatch_facet_id
        for selection in selections.values()
        if selection.dispatch_facet_id is not None
    )


def _finish_preview_one(prepared: PreparedPreview, *, time_period: str | None) -> PreviewResult:
    """Finalise under the permit, since role-shaped conversion can lazily load tables here."""
    with _preview_permit(None):
        return finish_materialise_preview(prepared, time_period=time_period)


def _declared_roles(
    dispatch: _Dispatch, member_facts: Mapping[str, MemberFacts] | None
) -> tuple[str, ...]:
    mf = (member_facts or {}).get(dispatch.stat_var)
    if mf is not None:
        return mf.read_declared_roles()
    return tuple(role for role, _dcid in dispatch.series[0].role_tuple)


def _bulk_pair_sdmx(
    dispatches: Sequence[_Dispatch],
    *,
    inner: MaterialiseSdmxClient,
    member_facts: Mapping[str, MemberFacts] | None,
    deadline: float | None,
) -> MaterialiseSdmxClient:
    """The SDMX client that serves the reads from one bulk request per time period."""
    bulk = BulkPairSdmx(
        inner,
        [
            PlannedRead(
                variable=dispatch.stat_var,
                bound=_bound_filter(dispatch.bound),
                facet_ids=dispatch.group_ids,
                declared_roles=frozenset(_declared_roles(dispatch, member_facts)),
                latest=dispatch.years == "latest",
                elected_year=dispatch.elected_year,
                periods=dispatch.span.fetched_periods if dispatch.span is not None else None,
            )
            for dispatch in dispatches
            if not is_un_dcid(dispatch.stat_var)
        ],
        deadline=deadline,
    )
    # Materialise types its client as the concrete `SdmxClient`.
    return cast(MaterialiseSdmxClient, bulk)


def _shared_spans(
    dispatches: Sequence[_Dispatch], *, member_facts: Mapping[str, MemberFacts] | None
) -> list[_Dispatch]:
    """Make every span read of one bulk group ask for the union of years, so it is one bulk request.

    Wider years keep each read's decisions. A UN member read, which no bulk group batches, keeps its
    span.
    """
    shared: dict[tuple[frozenset[str], frozenset[str]], RequestedWindow | None] = {}
    for dispatch in dispatches:
        if dispatch.span is None or is_un_dcid(dispatch.stat_var):
            continue
        group = _bulk_group(dispatch, member_facts)
        fetched = dispatch.span.fetched
        shared[group] = _union(shared[group], fetched) if group in shared else fetched
    widened: list[_Dispatch] = []
    for dispatch in dispatches:
        span = dispatch.span
        if span is None or is_un_dcid(dispatch.stat_var):
            widened.append(dispatch)
            continue
        group = _bulk_group(dispatch, member_facts)
        if group not in shared or span.fetched == shared[group]:
            widened.append(dispatch)
            continue
        fetched = shared[group]
        ranks = span.ranks if fetched is not None else None
        widened.append(replace(dispatch, span=replace(span, fetched=fetched, ranks=ranks)))
    return widened


def _log_span_reads(dispatches: Sequence[_Dispatch], *, widened: int) -> None:
    spans = [dispatch.span for dispatch in dispatches if dispatch.span is not None]
    if not spans:
        return
    bounded = sum(span.fetched is not None for span in spans)
    _log_spans(bounded=bounded, whole_window=len(spans) - bounded, widened=widened)


def _log_spans(*, bounded: int, whole_window: int, widened: int = 0) -> None:
    """Operators count the `json_fields` of this line in Cloud Logging."""
    logger.info(
        "span reads: %d bounded, %d whole window, %d widened",
        bounded,
        whole_window,
        widened,
        extra={
            JSON_FIELDS_ATTR: {
                "span_reads_bounded": bounded,
                "span_reads_whole_window": whole_window,
                "span_reads_widened": widened,
            }
        },
    )


def _union(a: RequestedWindow | None, b: RequestedWindow | None) -> RequestedWindow | None:
    """None means every period, on either side or in the result."""
    if a is None or b is None:
        return None
    assert None not in (a.start_year, a.end_year, b.start_year, b.end_year)  # `SpanRead.check`
    return replace(
        a,
        start_year=min(year for year in (a.start_year, b.start_year) if year is not None),
        end_year=max(year for year in (a.end_year, b.end_year) if year is not None),
    )


def _bulk_group(
    dispatch: _Dispatch, member_facts: Mapping[str, MemberFacts] | None
) -> tuple[frozenset[str], frozenset[str]]:
    return (
        frozenset(_declared_roles(dispatch, member_facts)),
        frozenset(role for role, _dcid in dispatch.bound),
    )


def _bound_filter(bound: _RoleTuple) -> tuple[tuple[str, tuple[str, ...]], ...]:
    by_role: dict[str, list[str]] = {}
    for role, dcid in bound:
        by_role.setdefault(role, []).append(dcid)
    return tuple((role, tuple(dcids)) for role, dcids in by_role.items())


def _stated_unit(
    stat_var: str, member_facts: Mapping[str, MemberFacts] | None
) -> StatedUnit | None:
    """The unit of `stat_var`'s unitless rows, as a mint states it from `statType`."""
    facts = (member_facts or {}).get(stat_var)
    return stated_unit_of(None if facts is None else facts.read_five_tuple().stat_type)


def _stated_units(
    sv_dcids: Iterable[str], member_facts: Mapping[str, MemberFacts] | None
) -> dict[str, str]:
    stated: dict[str, str] = {}
    for sv in sv_dcids:
        bare = sv.removeprefix("dcid:")
        unit = _stated_unit(bare, member_facts)
        if unit is not None:
            stated[bare] = unit.unit
    return stated


def _preview_one(
    dispatch: _Dispatch,
    *,
    unit_request: UnitRequest | None,
    materialise_sdmx: MaterialiseSdmxClient,
    materialise_graph: GraphReader,
    deadline: float | None,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    prepare_only: bool = False,
) -> PreviewResult | PreparedPreview:
    """Build and dispatch one materialisation request on a pool worker.

    Materialise reads the plan's candidates instead of probing, so it elects nothing the plan did
    not. Shared inputs are passed explicitly, and only the permit wait reads the bound request
    deadline. `materialise_preview` is resolved at call time so tests can patch the module global. A
    conversion that omitted every row returns empty: whether to refuse is the bound-unit gate's
    decision.
    """
    sv = dispatch.stat_var
    role_bindings = {role: list(dcids) for role, dcids in _bound_filter(dispatch.bound)}
    declared_roles = _declared_roles(dispatch, member_facts)
    group_ids = dispatch.group_ids
    by_series = {"|".join(s.key): s.candidates for s in dispatch.series}
    request = MaterialisationRequest(
        stat_var=f"dcid:{sv}",
        role_bindings=role_bindings,
        declared_roles=declared_roles,
        facet_bindings=dispatch.bindings(unit_request),
        window=plan_window(dispatch.years),
        candidate_filter=lambda facet: facet.facet_id in group_ids,
        # An answer may state that its facet names no source.
        requires_provenance=False,
        stated_unit=_stated_unit(sv, member_facts),
    )
    with _preview_permit(deadline):
        if prepare_only:
            return prepare_materialise_preview(
                request,
                sdmx=materialise_sdmx,
                graph=materialise_graph,
                limit=settings().obs_preview_max_rows * len(dispatch.series),
                ceiling=settings().obs_preview_max_rows * len(dispatch.series),
                series_limit=settings().obs_preview_max_rows,
                rate_cache=rate_cache,
                coverage=coverage_index,
                deadline=deadline,
                precomputed=merge_facets_by_series(by_series, list(by_series)),
                series_roles=dispatch.open_roles,
                allowed_series_keys=(
                    frozenset(
                        tuple(dict(series.role_tuple)[role] for role in dispatch.open_roles)
                        for series in dispatch.series
                    )
                    if dispatch.open_roles
                    else None
                ),
                elected_year=dispatch.elected_year,
            )
        return materialise_preview(
            request,
            sdmx=materialise_sdmx,
            graph=materialise_graph,
            limit=settings().obs_preview_max_rows * len(dispatch.series),
            ceiling=settings().obs_preview_max_rows * len(dispatch.series),
            series_limit=settings().obs_preview_max_rows,
            rate_cache=rate_cache,
            coverage=coverage_index,
            deadline=deadline,
            precomputed=merge_facets_by_series(by_series, list(by_series)),
            series_roles=dispatch.open_roles,
            refuse_when_every_row_omitted=False,
            span=dispatch.span,
        )


@dataclass(frozen=True)
class _PairFetchOutcome:
    pair_results: dict[_SeriesKey, _SeriesRead]
    hard_failed_pairs: int
    hard_failed_reads: frozenset[str]
    timed_out_pairs: int
    facet_rejected_pairs: int
    conversion_rejected_pairs: int
    conversion_rejected_cause: str | None
    unfiltered_empty_pairs: int
    plan_mismatched_pairs: int = 0
    # Coverage and SDMX disagree, so these groups are not served.
    short_of_latest_pairs: int = 0
    # A group outside this set was not read: its dispatch failed, timed out or was refused.
    read_series: frozenset[_SeriesKey] = frozenset()


def _collect_pair_results(
    pool: ThreadPoolExecutor,
    dispatches: list[_Dispatch],
    *,
    unit_request: UnitRequest | None,
    materialise_sdmx: MaterialiseSdmxClient,
    materialise_graph: GraphReader,
    deadline: float | None,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> _PairFetchOutcome:
    """Run every read and return the groups and failure counts, in dispatch order.

    One failed dispatch counts once per group and does not stop the others. `RateTableInvalidError`,
    `UpstreamVersionChangedError` (both invalidate shared recipe tables) and
    `MaterialisationUsageError` propagate. A result with a facet outside its planned group is
    counted failed and never served. Groups a conversion omitted entirely are not counted, since a
    warning already names them. Under `latest` all reads are prepared before any is finalised, at
    one period.
    """
    pair_results: dict[_SeriesKey, _SeriesRead] = {}
    hard_failed_pairs = 0
    hard_failed_reads: set[str] = set()
    timed_out_pairs = 0
    facet_rejected_pairs = 0
    conversion_rejected_pairs = 0
    conversion_rejected_cause: str | None = None
    unfiltered_empty_pairs = 0
    plan_mismatched_pairs = 0
    read_series: set[_SeriesKey] = set()
    prepared_reads: list[tuple[_Dispatch, PreparedPreview]] = []

    futures = [
        submit_with_context(
            pool,
            _preview_one,
            dispatch,
            unit_request=unit_request,
            materialise_sdmx=materialise_sdmx,
            materialise_graph=materialise_graph,
            deadline=deadline,
            rate_cache=rate_cache,
            coverage_index=coverage_index,
            member_facts=member_facts,
            prepare_only=dispatch.years == "latest",
        )
        for dispatch in dispatches
    ]
    for dispatch, future in zip(dispatches, futures, strict=True):
        sv, bound, count = dispatch.stat_var, dispatch.bound, len(dispatch.series)
        try:
            result = future.result()
        except FacetNotAvailableError:
            if facet_filter or unit_request is not None:
                facet_rejected_pairs += count
            else:
                unfiltered_empty_pairs += count
            continue
        except DefaultFacetUndefinedError:
            if unit_request is not None:
                facet_rejected_pairs += count
            else:
                logger.warning(
                    "observation preview read sv=%r role_tuple=%r found no "
                    "dispatchable facet axis (no bound axis and no declared "
                    "default)",
                    sv,
                    bound,
                    exc_info=True,
                )
                hard_failed_pairs += count
            continue
        except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
            conversion_rejected_pairs += count
            conversion_rejected_cause = cause_from_recipe_error(exc).code
            logger.warning(
                "observation preview read sv=%r role_tuple=%r refused the "
                "requested currency conversion (cause=%r)",
                sv,
                bound,
                conversion_rejected_cause,
            )
            continue
        except NonCurrencyUnitError as exc:
            conversion_rejected_pairs += count
            conversion_rejected_cause = f"facet_binding_unsupported:{exc.unit}"
            logger.warning(
                "observation preview read sv=%r role_tuple=%r refused the "
                "requested currency conversion (unit %r is not a CurrencyUnit)",
                sv,
                bound,
                exc.unit,
            )
            continue
        except READ_DEADLINE_ERRORS:
            logger.warning(
                "observation preview read sv=%r role_tuple=%r crossed the request deadline",
                sv,
                bound,
                exc_info=True,
            )
            timed_out_pairs += count
            continue
        except UPSTREAM_READ_ERRORS as exc:
            logger.warning(
                "observation preview read sv=%r role_tuple=%r failed",
                sv,
                bound,
                exc_info=True,
            )
            hard_failed_pairs += count
            hard_failed_reads.add(_read_named_by(exc))
            continue
        if dispatch.years == "latest":
            assert isinstance(result, PreparedPreview)
            if not _dispatched_selection_ids(result.selections) <= dispatch.group_ids:
                plan_mismatched_pairs += count
                logger.warning(
                    "observation preview read sv=%r role_tuple=%r dispatched facets %r outside "
                    "its planned group %r; not served",
                    sv,
                    bound,
                    sorted(_dispatched_selection_ids(result.selections)),
                    sorted(dispatch.group_ids),
                )
                continue
            prepared_reads.append((dispatch, result))
            continue
        assert isinstance(result, PreviewResult)
        if not _dispatched_facet_ids(result) <= dispatch.group_ids:
            plan_mismatched_pairs += count
            logger.warning(
                "observation preview read sv=%r role_tuple=%r dispatched facets %r outside "
                "its planned group %r; not served (%d plan mismatches in this preview)",
                sv,
                bound,
                sorted(_dispatched_facet_ids(result)),
                sorted(dispatch.group_ids),
                plan_mismatched_pairs,
            )
            continue
        read_series.update((s.stat_var, s.role_tuple) for s in dispatch.series)
        pair_results.update(
            (key, read)
            for key, read in _split_series(dispatch, result).items()
            if not _every_row_omitted(read)
        )

    if prepared_reads:
        newest = latest_period(prepared.latest_period for _dispatch, prepared in prepared_reads)
        elected = latest_period(prepared.elected_period for _dispatch, prepared in prepared_reads)
        fell_back = sorted(
            {
                dispatch.stat_var
                for dispatch, _prepared in prepared_reads
                if dispatch.elected_year is not None
            }
        )
        if elected is None and newest is not None and fell_back:
            logger.warning(
                "coverage index and the observations read disagree: %r returned no row in "
                "the year coverage elects; serving the newest period of the read",
                fell_back,
            )
        period = elected if elected is not None else newest
        finish_futures = [
            submit_with_context(pool, _finish_preview_one, prepared, time_period=period)
            for _dispatch, prepared in prepared_reads
        ]
        for (dispatch, _prepared), future in zip(prepared_reads, finish_futures, strict=True):
            count = len(dispatch.series)
            try:
                result = future.result()
            except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
                conversion_rejected_pairs += count
                conversion_rejected_cause = cause_from_recipe_error(exc).code
                continue
            except NonCurrencyUnitError as exc:
                conversion_rejected_pairs += count
                conversion_rejected_cause = f"facet_binding_unsupported:{exc.unit}"
                continue
            except READ_DEADLINE_ERRORS:
                timed_out_pairs += count
                continue
            except UPSTREAM_READ_ERRORS:
                hard_failed_pairs += count
                hard_failed_reads.add(_READ_UPSTREAM_RESPONSE)
                continue
            if not _dispatched_facet_ids(result) <= dispatch.group_ids:
                plan_mismatched_pairs += count
                continue
            read_series.update((s.stat_var, s.role_tuple) for s in dispatch.series)
            pair_results.update(
                (key, read)
                for key, read in _split_series(dispatch, result).items()
                if not _every_row_omitted(read)
            )

    return _PairFetchOutcome(
        pair_results=pair_results,
        hard_failed_pairs=hard_failed_pairs + plan_mismatched_pairs,
        hard_failed_reads=frozenset(hard_failed_reads),
        timed_out_pairs=timed_out_pairs,
        facet_rejected_pairs=facet_rejected_pairs,
        conversion_rejected_pairs=conversion_rejected_pairs,
        conversion_rejected_cause=conversion_rejected_cause,
        unfiltered_empty_pairs=unfiltered_empty_pairs,
        plan_mismatched_pairs=plan_mismatched_pairs,
        read_series=frozenset(read_series),
    )


def _run_pair_fetch_pool(
    series: Sequence[PlanSeries],
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    elected: Mapping[str, int],
    served: TimeWindow | None,
    selections: Mapping[str, frozenset[str]],
    unit_request: UnitRequest | None,
    materialise_graph: GraphReader,
    deadline: float | None,
    materialise_sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache | None,
    coverage_index: CoverageIndex,
    member_facts: Mapping[str, MemberFacts] | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
) -> _PairFetchOutcome | tuple[SpecObservations, Warning]:
    """Dispatch reads for the planned groups and manage the worker pool.

    Overflow of `obs_preview_max_pairs` omits the whole preview. No fetch outlives this call.
    """
    if len(series) > observation_settings().obs_preview_max_pairs:
        return _series_too_large(len(series), sv_dcids, obs_entities)
    dispatches = _dispatches(
        series, obs_entities, years=years, elected=elected, served=served, selections=selections
    )
    widened = 0
    if (
        "observationAbout" not in obs_entities
        and len(dispatches) > settings().obs_preview_concurrency
    ):
        shared = _shared_spans(dispatches, member_facts=member_facts)
        widened = sum(after is not before for before, after in zip(dispatches, shared, strict=True))
        dispatches = shared
        materialise_sdmx = _bulk_pair_sdmx(
            dispatches, inner=materialise_sdmx, member_facts=member_facts, deadline=deadline
        )
    _log_span_reads(dispatches, widened=widened)
    with ThreadPoolExecutor(
        max_workers=max(1, min(settings().obs_preview_concurrency, len(dispatches))),
        thread_name_prefix="obs-preview",
    ) as pool:
        try:
            return _collect_pair_results(
                pool,
                dispatches,
                unit_request=unit_request,
                materialise_sdmx=materialise_sdmx,
                materialise_graph=materialise_graph,
                deadline=deadline,
                rate_cache=rate_cache,
                coverage_index=coverage_index,
                member_facts=member_facts,
                facet_filter=facet_filter,
            )
        finally:
            # Cancel queued reads and wait for active ones, even if a fetch raises.
            pool.shutdown(wait=True, cancel_futures=True)


def _no_pairs_succeeded_omission(
    requested: int,
    outcome: _PairFetchOutcome,
    *,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    elected_mode: bool,
    served_years: frozenset[int] | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Classify a round with no successful pair, hard failures ahead of timeouts."""
    if not requested:
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: no (stat_var, "
                "entity) pair confirmed a candidate to dispatch.",
            ),
            None,
        )
    if outcome.hard_failed_pairs:
        _message = _every_failing_read_message(
            set(outcome.hard_failed_reads),
            outcome.hard_failed_pairs,
            requested,
            plan_mismatched=outcome.plan_mismatched_pairs,
        )
        return (
            omitted_observations(
                OBSERVATIONS_PROBE_FAILED,
                _message,
                dispatched=requested,
                hard_failed=outcome.hard_failed_pairs,
            ),
            Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=_message),
        )
    if outcome.timed_out_pairs:
        _message = (
            "the observation fetch did not finish before the request deadline; "
            "coverage stands, series were not populated."
        )
        return (
            omitted_observations(OBSERVATIONS_TIMED_OUT, _message, dispatched=requested),
            Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=_message),
        )
    if (facet_filter or elected_mode) and (
        outcome.facet_rejected_pairs or outcome.conversion_rejected_pairs
    ):
        message = "no observations available from the requested source(s)."
        if outcome.conversion_rejected_pairs:
            message += (
                f" {outcome.conversion_rejected_pairs} pair(s) refused the requested "
                f"currency conversion (cause={outcome.conversion_rejected_cause})."
            )
        return (
            omitted_observations(
                OBSERVATIONS_NO_MATCHING_SOURCE,
                message,
                dispatched=requested,
                facet_rejected=outcome.facet_rejected_pairs + outcome.conversion_rejected_pairs,
            ),
            Warning(code=OBSERVATIONS_NO_MATCHING_SOURCE, severity="warn", message=message),
        )
    if served_years is not None:
        return (
            no_points_in_served_years(
                served_years,
                dispatched=requested,
                empty=outcome.unfiltered_empty_pairs,
                hard_failed=0,
                facet_rejected=0,
            ),
            None,
        )
    return (
        omitted_observations(
            OBSERVATIONS_NO_POINTS,
            f"{requested} requested series were fetched; none carried an "
            "observation on their own selected facet.",
            dispatched=requested,
            empty=outcome.unfiltered_empty_pairs,
            hard_failed=0,
            facet_rejected=0,
        ),
        None,
    )


def _series_read(read: _SeriesRead) -> SeriesRead:
    return SeriesRead(
        points=read.points,
        total_rows=read.total_rows,
        facets={
            axis: selection.ref
            for axis, selection in read.selections.items()
            if selection.ref is not None
        },
        conversion=(
            SeriesConversion.from_record(read.conversion_record)
            if read.conversion_record is not None
            else None
        ),
        holds_estimates=read.holds_estimates,
        reporting_organisation=read.reporting_organisation,
    )


def _assemble_pair_series(
    outcome: _PairFetchOutcome,
    requested: int,
    *,
    member_constraints: Mapping[str, Mapping[str, str]],
    graph: EngineGraphClient,
    target_currency_ref: str | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    elected_mode: bool,
    left_out: LeftOutTotals | None = None,
    kept: KeptYears | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Assemble observation groups from successful pairs and any partial-result warning.

    A lost label read leaves the figures under their dcids. Warning priority is hard failure,
    timeout, then rejection.
    """
    pair_results = outcome.pair_results
    reads = {key: _series_read(read) for key, read in pair_results.items()}
    if left_out is not None and (cut := left_out.cut([key[1] for key in reads])) is not None:
        whole = all(len(read.points) >= read.total_rows for read in reads.values())
        if whole or kept is None:
            reads = without_party_totals(reads, cut, whole=whole)
        else:
            reads = {
                key: replace(
                    read, points=points, total_rows=max(read.total_rows - kept.lost(*key), 0)
                )
                for key, read in reads.items()
                if (points := kept.points(*key, read.points)) is not None
            }
    observations = assemble_per_series(
        reads,
        label_source=graph,
        on_names_unread=partial(note_lost_read, "preview names", beside=True),
        index=get_index(),
        member_constraints=member_constraints,
        target_currency_ref=target_currency_ref,
    )

    if unserved := outcome.hard_failed_pairs + outcome.short_of_latest_pairs:
        # Covers upstream failures, undispatchable pairs and groups short of the `latest` period.
        warn = Warning(
            code=OBSERVATIONS_PROBE_FAILED,
            severity="warn",
            message=(
                f"{len(pair_results)} of {requested} requested series are "
                f"included; {unserved} could not be served."
            ),
        )
    elif outcome.timed_out_pairs:
        warn = Warning(
            code=OBSERVATIONS_TIMED_OUT,
            severity="warn",
            message=(
                f"{len(pair_results)} of {requested} requested series are "
                f"included; {outcome.timed_out_pairs} crossed the request deadline."
            ),
        )
    elif (facet_filter or elected_mode) and (
        outcome.facet_rejected_pairs or outcome.conversion_rejected_pairs
    ):
        # Reuse the no-matching-source code for partial filter and conversion rejects.
        rejected_total = outcome.facet_rejected_pairs + outcome.conversion_rejected_pairs
        message = (
            f"{rejected_total} of {requested} requested series had "
            "no observations available from the requested source(s)."
        )
        if outcome.conversion_rejected_pairs:
            message += (
                f" {outcome.conversion_rejected_pairs} refused the requested currency "
                f"conversion (cause={outcome.conversion_rejected_cause})."
            )
        warn = Warning(
            code=OBSERVATIONS_NO_MATCHING_SOURCE,
            severity="warn",
            message=message,
        )
    else:
        warn = None
    return observations, warn


def _dispatched_series(plan: PairPlan, sv_dcids: Sequence[str]) -> list[PlanSeries]:
    """Dispatchable groups from `plan.held` under `latest`, else `plan.served`.

    `latest` takes the larger set because the index's predicted year or winner can be stale.
    """
    members = set(sv_dcids)
    return [
        s for s in (plan.held if plan.years == "latest" else plan.served) if s.stat_var in members
    ]


def _places_defaulted(plan: ReadPlan | None, scope: BulkScope | None) -> bool:
    """Whether the answer reads a plural default scope through its bulk scope read."""
    return isinstance(plan, PairPlan) and plan.scope and scope is not None


def _preview_mode(
    plan: ReadPlan | None,
    sv_dcids: Sequence[str],
    *,
    role_bearing: bool,
    scope: BulkScope | None,
    bound_pairs: int,
) -> PreviewMode:
    """The preview mode of `plan`.

    A role-bearing plan's mode was decided over the coverage index's group count, which this read
    does not have, so it is taken from the plan's type.
    """
    if role_bearing and plan is not None:
        return PreviewMode.ROLE_BULK if isinstance(plan, BulkPlan) else PreviewMode.PER_SERIES
    return preview_mode(
        role_bearing=role_bearing,
        places_defaulted=_places_defaulted(plan, scope),
        bound_pairs=bound_pairs,
        series_count=lambda: (
            len(_dispatched_series(plan, sv_dcids)) if isinstance(plan, PairPlan) else 0
        ),
    )


def _pair_kept(
    plan: PairPlan, coverage: CoverageIndex, left_out: LeftOutTotals
) -> KeptYears | None:
    """The cut a build makes of the plan's population, read from coverage.

    None for a `latest` read, whose one period per group the coverage window does not state.
    """
    if plan.roles is None:
        return None
    if plan.years == "latest":
        logger.info(
            "party totals of a latest pair preview of %s drop whole: coverage states no latest "
            "period",
            sorted({s.stat_var for s in plan.series}),
        )
        return None
    window = plan.years if isinstance(plan.years, TimeWindow) else None
    facets: dict[str, set[str]] = {}
    for series in plan.series:
        facets.setdefault(series.stat_var, set()).update(series.group_ids)
    return sampled_cut(
        coverage,
        {
            sv: CoverageRead(
                facets=frozenset(found),
                first_year=None if window is None else window.start_year,
                last_year=None if window is None else window.end_year,
            )
            for sv, found in sorted(facets.items())
        },
        bound=plan.roles.bound,
        role_names=plan.roles.role_names,
        left_out=left_out,
        include=opt_in(plan.years),
    )


def _fetch_pair_observations(
    plan: PairPlan,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader,
    materialise_sdmx: MaterialiseSdmxClient,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    deadline: float | None,
    member_facts: Mapping[str, MemberFacts] | None,
    rate_cache: RateTableCache | None,
    unit_request: IdentityUnitRequest | None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
    coverage: CoverageSnapshot,
    member_constraints: Mapping[str, Mapping[str, str]],
    left_out: LeftOutTotals | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Fetch each group `plan` serves, one read per member and role tuple, and assemble them.

    A narrowed plan elects under `election_years` and keeps only served years. A group with no
    candidate after the facet filter counts as rejected, one with no dispatchable facet as failed,
    neither read. With a unit request, the caller has already narrowed `plan` to the elected units.
    """
    elected_mode = unit_request is not None and elected is not None
    translated_unit_request = None
    if unit_request is not None and elected is not None:
        # Deferred to avoid the import cycle with `convertibility`.
        from search.engine.region.convertibility import unit_request_for_materialise

        translated_unit_request = unit_request_for_materialise(unit_request)
    target_currency_ref = currency_unit_ref(
        translated_unit_request.currency if translated_unit_request is not None else None
    )

    members = set(sv_dcids)
    planned = [s for s in plan.series if s.stat_var in members]
    series = _dispatched_series(plan, sv_dcids)
    # A narrowed plan still lists groups whose candidates the filter removed.
    filter_rejected = sum(1 for s in planned if not s.candidates)
    undispatchable = sum(1 for s in plan.unservable if s.stat_var in members)
    if not series and not undispatchable and any(s.group for s in planned):
        return SpecObservations(series=[], total_obs=0, truncated=False), None

    pool_result = _run_pair_fetch_pool(
        series,
        sv_dcids,
        obs_entities,
        years=plan.election_years,
        elected=plan.elected_years or {},
        served=None if plan.served_years is None else plan.served_years.span,
        selections=plan.selections,
        unit_request=translated_unit_request,
        materialise_graph=materialise_graph,
        deadline=deadline,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        coverage_index=coverage.index,
        member_facts=member_facts,
        facet_filter=facet_filter,
    )
    if not isinstance(pool_result, _PairFetchOutcome):
        return pool_result
    pair_results, short_of_latest = pool_result.pair_results, ()
    expected = {(s.stat_var, s.role_tuple) for s in plan.served if s.stat_var in members}
    if plan.years == "latest":
        pair_results, short_of_latest = _at_latest_periods(pair_results)
        # Groups coverage already knew were older are read to find the winner, and are not failures.
        short_of_latest = tuple(key for key in short_of_latest if key in expected)
        if short_of_latest:
            logger.warning(
                "coverage index and the observations read disagree: %d planned series "
                "held no point at the read's latest period and are not served: %r",
                len(short_of_latest),
                sorted(short_of_latest),
            )
    served_empty = 0
    if plan.served_years is not None:
        # A group can have no point in the served years once cut under the election window. It is
        # served empty.
        in_years = _in_years(pair_results, plan.served_years.years)
        served_empty = len(pair_results) - len(in_years)
        pair_results = in_years
    outcome = replace(
        pool_result,
        pair_results=pair_results,
        unfiltered_empty_pairs=pool_result.unfiltered_empty_pairs + served_empty,
        facet_rejected_pairs=pool_result.facet_rejected_pairs + filter_rejected,
        hard_failed_pairs=pool_result.hard_failed_pairs + undispatchable,
        short_of_latest_pairs=len(short_of_latest),
    )
    requested = (
        max(
            len(series),
            len(pair_results) + len(short_of_latest),
        )
        + filter_rejected
        + undispatchable
    )

    if not outcome.pair_results:
        return _no_pairs_succeeded_omission(
            requested,
            outcome,
            facet_filter=facet_filter,
            elected_mode=elected_mode,
            served_years=None if plan.served_years is None else plan.served_years.years,
        )
    observations, warning = _assemble_pair_series(
        outcome,
        requested,
        member_constraints=member_constraints,
        graph=graph,
        target_currency_ref=target_currency_ref,
        facet_filter=facet_filter,
        elected_mode=elected_mode,
        left_out=left_out,
        kept=(
            _pair_kept(plan, coverage.index, left_out)
            if left_out is not None and not elected_mode
            else None
        ),
    )
    read_series = outcome.read_series
    counted = served_latest(
        plan,
        {key: read.points for key, read in outcome.pair_results.items()},
        read=read_series,
        as_planned=outcome.pair_results.keys() == expected & read_series,
    )
    if counted is not None:
        observations = observations.stating_served_latest(counted)
    return observations, warning


def _build_observations(
    plan: ReadPlan | None,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None = None,
    scope: BulkScope | None = None,
    sdmx: EngineSdmxClient | None = None,
    deadline: float | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    rate_cache: RateTableCache | None = None,
    unit_request: IdentityUnitRequest | None = None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None,
    coverage: CoverageSnapshot,
    years: frozenset[int] | None = None,
    party_totals: LeftOutTotals | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """The preview with the headline restated when its `latest` read fell back."""
    observations, warning = _read_observations(
        plan,
        sv_dcids,
        obs_entities,
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        facet_filter=facet_filter,
        scope=scope,
        sdmx=sdmx,
        deadline=deadline,
        member_facts=member_facts,
        rate_cache=rate_cache,
        unit_request=unit_request,
        elected=elected,
        coverage=coverage,
        years=years,
        party_totals=party_totals,
    )
    served = observations.served_latest
    if (
        plan is not None
        and served is not None
        and (restated := _restated_headline(plan, served, coverage.index)) is not None
    ):
        observations = observations.stating_headline(restated)
    return observations, warning


def _restated_headline(
    plan: ReadPlan, served: ServedLatest, coverage_index: CoverageIndex
) -> Headline | None:
    """The headline of a `latest` read restated for what it served, or None where the plan's stands.

    A group the read did not read keeps the index's dating.
    """
    assert plan.roles is not None
    coverage_role = {graph: role for role, graph in plan.roles.role_names.items()}

    def key(stat_var: str, role_tuple: tuple[tuple[str, str], ...]) -> tuple[str, str, str]:
        by_role = {coverage_role.get(role): dcid for role, dcid in role_tuple}
        return (
            stat_var,
            by_role.get("recipient", ABSENT_ENTITY),
            by_role.get("donor", ABSENT_ENTITY),
        )

    latest_read = LatestRead(
        served=series_keys(key(*series) for series in served.served),
        read=None if served.read is None else series_keys(key(*series) for series in served.read),
    )
    counted_by = partial(
        headline_from_coverage_index,
        coverage_index,
        variables=plan.members,
        bound=plan.roles.bound,
        role_dcid_by_coverage_role=plan.roles.role_names,
        date_request=None,
        excluded=coverage_exclusions(plan),
    )
    planned = answer_headline(plan, coverage_index, date_request=None)
    missing = latest_missing_year(plan, coverage_index, year=served.year, latest_read=latest_read)
    if planned is not None and planned.year == served.year:
        elected = latest_election(plan, plan.years)
        restated = counted_by(
            served=counted_rows(plan, elected), elected=elected, latest_read=latest_read
        )
        if restated is not None:
            restated = restated.model_copy(update={"missing_year": missing})
            return None if restated == planned else restated
    recent: list[HeadlineYear] = []
    for year in range(served.year, served.year - 3, -1):
        at_year = counted_by(served=held_rows(plan), first_year=year, last_year=year)
        if at_year is not None and at_year.recent_years[0].year == year:
            recent.append(at_year.recent_years[0])
        else:
            recent.append(HeadlineYear(year=year, observations=0, series=0, role_counts={}))
    unread = latest_unread_at(plan, coverage_index, year=served.year, latest_read=latest_read)
    role_counts = dict(served.role_counts)
    if unread:
        graph_roles = set(plan.roles.role_names.values())
        by_role: dict[str, set[str]] = {}
        for _stat_var, role_tuple in served.served:
            for role, dcid in role_tuple:
                if role in graph_roles and dcid != ABSENT_ENTITY:
                    by_role.setdefault(role, set()).add(dcid)
        for _variable, *dcids in unread:
            for index_role, dcid in zip(("recipient", "donor"), dcids, strict=True):
                role = plan.roles.role_names.get(index_role)
                if role is not None and dcid != ABSENT_ENTITY:
                    by_role.setdefault(role, set()).add(dcid)
        role_counts = {role: len(dcids) for role, dcids in by_role.items()}
    return Headline(
        year=served.year,
        year_named=False,
        observations=served.series + len(unread),
        series=served.series + len(unread),
        role_counts=role_counts,
        recent_years=recent,
        missing_year=missing,
    )


def _read_observations(
    plan: ReadPlan | None,
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None = None,
    scope: BulkScope | None = None,
    sdmx: EngineSdmxClient | None = None,
    deadline: float | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    rate_cache: RateTableCache | None = None,
    unit_request: IdentityUnitRequest | None = None,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None,
    coverage: CoverageSnapshot,
    years: frozenset[int] | None = None,
    party_totals: LeftOutTotals | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Fetch a resolved query's observation preview from its read plan.

    Every path returns `SpecObservations`, and an omission's reason code matches its warning. A read
    past `deadline` raises `TimeoutError`. The preview elects nothing the plan did not. `years`
    narrow what is kept while elections keep the plan's window, and counts are exact only when they
    are contiguous. With `party_totals`, both role-bearing reads drop open-role group totals before
    they rank, sample or count.
    """
    if not sv_dcids or not obs_entities:
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: no confirmed "
                "StatVar or no entity was resolved to observe.",
            ),
            None,
        )
    role_bearing = "observationAbout" not in obs_entities
    member_constraints: Mapping[str, Mapping[str, str]] = {
        sv: mf.read_constraints() for sv, mf in (member_facts or {}).items()
    }
    stated_units = _stated_units(sv_dcids, member_facts)
    # An answer without a plan names the members its resolver elected.
    if plan is not None:
        requested = set(sv_dcids)
        sv_dcids = [sv for sv in plan.members if sv in requested]
    bound = obs_entities.values() if role_bearing else [obs_entities["observationAbout"]]
    bound_pairs = len(sv_dcids) * math.prod(len(dcids) for dcids in bound)
    if not bound_pairs:
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: no (stat_var, "
                "entity) pair could be built from the resolved members and "
                "entities.",
            ),
            None,
        )
    if years is not None and not role_bearing and _places_defaulted(plan, scope):
        return _scope_read_in_years(years)
    narrowed = plan
    if years is not None and plan is not None:
        narrowed = read_in_years(plan, years)
        if narrowed is None:
            return _no_points_in_years(years)
        if isinstance(narrowed, PairPlan) and not narrowed.series:
            assert narrowed.served_years is not None  # `read_in_years`
            return no_points_in_served_years(
                narrowed.served_years.years, dispatched=0, empty=0
            ), None
    mode = _preview_mode(
        narrowed, sv_dcids, role_bearing=role_bearing, scope=scope, bound_pairs=bound_pairs
    )
    left_out = party_totals if role_bearing else None
    if mode is PreviewMode.SCOPE_BULK:
        assert isinstance(plan, PairPlan) and scope is not None  # `_preview_mode`
        return _bulk_scope_dispatch(
            plan,
            sv_dcids,
            obs_entities,
            scope=scope,
            graph=graph,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            facet_filter=facet_filter,
            unit_request=unit_request,
            elected=elected,
            member_constraints=member_constraints,
            stated_units=stated_units,
            deadline=deadline,
        )
    if mode is PreviewMode.ROLE_BULK:
        return _role_bearing_bulk_dispatch(
            plan,
            sv_dcids,
            obs_entities,
            bound_pairs,
            sdmx=sdmx,
            graph=graph,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            facet_filter=facet_filter,
            unit_request=unit_request,
            elected=elected,
            member_constraints=member_constraints,
            stated_units=stated_units,
            deadline=deadline,
            years=years,
            left_out=left_out,
            coverage=coverage.index,
        )
    plan = narrowed
    if not isinstance(plan, PairPlan):
        # Every resolver that reads facets plans its read, so no plan means none was read.
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: the answer read no facets "
                "to plan its series from.",
            ),
            None,
        )
    if materialise_graph is None or materialise_sdmx is None:
        # Missing clients are not an upstream failure, so raise no probe-failed warning.
        logger.info(
            "observations fetch skipped for sv_dcids=%r entities=%r: no materialise "
            "graph/sdmx client was supplied; returning no observations",
            sv_dcids,
            obs_entities,
        )
        return (
            omitted_observations(
                OBSERVATIONS_CLIENTS_UNAVAILABLE,
                "the observation preview was not fetched: no materialise "
                "graph/sdmx client was supplied.",
            ),
            None,
        )
    if mode is PreviewMode.TOO_LARGE:
        return _series_too_large(len(_dispatched_series(plan, sv_dcids)), sv_dcids, obs_entities)
    return _fetch_pair_observations(
        plan,
        sv_dcids,
        obs_entities,
        graph=graph,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        facet_filter=facet_filter,
        deadline=deadline,
        member_facts=member_facts,
        rate_cache=rate_cache,
        unit_request=unit_request,
        elected=elected,
        coverage=coverage,
        member_constraints=member_constraints,
        left_out=left_out,
    )
