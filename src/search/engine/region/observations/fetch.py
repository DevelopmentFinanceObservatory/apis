"""Fetch and shape observation previews for standard and role-bearing queries.

A pair preview reads the groups served by `plan_kinds.PairPlan.served`, each keyed by
variable and role tuple. Materialise can elect only from the plan's candidates for each
group. Group reads by member and bound role tuple (`_Dispatch`). Read open roles unfiltered
and split the rows by role dcid. Under `latest`, use SDMX `LATEST` and read the elected year
if a group extends past it (`dfo_data_tools.materialise.run.pipeline.prepare_materialise_preview`). Prepare rows without
arithmetic. Choose the newest period returned in any member's elected year. If no read
returns such a period, use the newest overall. Finalise and convert each read for it. With
no elected year this can serve a period newer than the coverage index. A read that returns
facets outside its planned group is a plan mismatch. Log it and count its groups as failed.

Run pair reads in a bounded thread pool under a process-wide semaphore. Enforce
`observation_settings().obs_preview_max_pairs` over role products, served groups and
dispatched reads. When a role-bearing preview has more reads than workers, stream SDMX
rows from one bulk request per time period (`bulk_pair_reads.BulkPairSdmx`). Each read takes
the rows its request would return. Scope-defaulted queries read the scope plan's one facet
(`PairPlan.scope_facet_id`). Role-bearing queries over the pair cap use the bulk plan's
elected candidate and year list (`plan_kinds.BulkPlan`). A native unit request narrows the
plan before either read. A converting request converts the returned points
(`bulk_conversion`). Neither bulk branch elects a facet.

`_build_observations` stays synchronous because resubmit calls it from a worker thread with
no event loop. Its per-pair fan-out uses `ThreadPoolExecutor`.
"""

from __future__ import annotations

import itertools
import logging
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
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import (
    READ_DEADLINE_ERRORS,
    UPSTREAM_READ_ERRORS,
    GraphInfraError,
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


def _standard_pairs(
    sv_dcids: list[str], entity_dcids: Sequence[str]
) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Build the per-pair input required by materialise's single-facet request design."""
    return [(sv, (("observationAbout", entity),)) for sv in sv_dcids for entity in entity_dcids]


def _role_bearing_pairs(
    sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]]
) -> list[tuple[str, tuple[tuple[str, str], ...]]]:
    """Build the `StatVar`-by-role-tuple product.

    Incomplete role tuples produce no pairs.
    """
    role_names = list(obs_entities.keys())
    role_dcid_lists = [list(obs_entities[role]) for role in role_names]
    if not role_names or any(not dcids for dcids in role_dcid_lists):
        return []
    return [
        (sv, tuple(zip(role_names, combo, strict=True)))
        for sv in sv_dcids
        for combo in itertools.product(*role_dcid_lists)
    ]


def _elected_requires_conversion(
    sv_dcids: Sequence[str],
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> bool:
    """Whether any elected combination requires conversion, which a bulk read performs on
    its points (`bulk_conversion`).

    Assume conversion if `elected` is `None`. Otherwise skip variables missing from the
    mapping and check each present variable's combinations for arithmetic conversion
    (`bulk_conversion.any_combination_converts`).
    """
    if elected is None:
        return True
    return any(any_combination_converts(elected.get(sv, ())) for sv in sv_dcids)


def _native_unit_refs(
    sv_dcids: Sequence[str],
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> frozenset[str] | None:
    """The native unit refs the elections chose, once conversion has been ruled out, which a
    bulk read narrows its plan to so it never mixes currencies. None when elections or
    native refs are absent. Refs come from elections, not the request string."""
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
"""Process-wide gate on in-flight per-pair preview fetches, sized by
settings().obs_preview_total_concurrency. Each pair's `materialise_preview` dispatch in
`_preview_one` holds a permit for the call's duration (`_preview_permit`), however many
`_build_observations` calls fan out at once. settings().obs_preview_concurrency bounds one
call's pool; this bounds the sum across calls. Bulk reads and label lookups are outside it.
Tests that need a different bound patch this attribute directly, since
`threading.BoundedSemaphore` cannot be resized.
"""


@contextmanager
def _preview_permit(deadline: float | None) -> Generator[None]:
    """Have one `_OBS_PREVIEW_TOTAL_SEMAPHORE` permit for the block. The wait ends after
    `graph_timeout_s`, which raises `UpstreamResponseError`, or at `deadline` narrowed by the
    bound request deadline (`bounded_deadline`) when that comes first, which raises
    `TimeoutError`, as a read past the deadline does."""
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


# `obs_preview_max_pairs` caps role products, served groups, and dispatched reads. Overflow
# skips the preview because partial groups would misstate coverage.
#
# Reads run in a pool of at most `obs_preview_concurrency` workers (about 0.2 s per
# `materialise_preview` call) under the process-wide semaphore. Permit waits end after
# `graph_timeout_s` or at the deadline (`_preview_permit`). Bulk reads and label lookups
# are outside this gate, except the bulk SDMX request of a role-bearing pair preview
# (`_bulk_pair_sdmx`), which the first read needing it makes under its permit.


_READ_GRAPH = "graph"
_READ_SDMX = "sdmx"
_READ_UPSTREAM_RESPONSE = "upstream response"
_EVERY_FAILING_READ_ORDER: tuple[str, ...] = (_READ_GRAPH, _READ_SDMX, _READ_UPSTREAM_RESPONSE)
"""The three reads a per-pair hard failure resolves to, gathered in the one
order _every_failing_read_message joins them -- a stable order that is a
property of this tuple, not of the set iteration behind `hard_failed_reads`."""


def _read_named_by(exc: BaseException) -> str:
    """Name the failing read by exception type.

    `UpstreamResponseError` names neither read.
    """
    if isinstance(exc, GraphReadError):
        return _READ_GRAPH
    if isinstance(exc, SdmxClientError):
        return _READ_SDMX
    return _READ_UPSTREAM_RESPONSE


def _every_failing_read_message(
    reads: set[str], hard_failed: int, dispatched: int, *, plan_mismatched: int = 0
) -> str:
    """Describe failed dispatches and list distinct reads in `_EVERY_FAILING_READ_ORDER`.

    `plan_mismatched` of the failures dispatched a facet outside their planned group. An
    empty read set with no mismatch means no pair had a dispatchable facet, not an upstream
    read failure.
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
    """The too-large omission (`dfo_apis.search.render.observations.observations_too_large`) of a preview
    including `count` groups or pairs, and its warning."""
    observations = observations_too_large(count)
    message = _omission_message(observations, OBSERVATIONS_PREVIEW_TOO_LARGE)
    return observations, Warning(
        code=OBSERVATIONS_PREVIEW_TOO_LARGE, severity="warn", message=message
    )


def _series_too_large(
    count: int, sv_dcids: list[str], obs_entities: Mapping[str, Sequence[str]]
) -> tuple[SpecObservations, Warning]:
    """`_preview_too_large` for a per-group read with `count` groups, logged."""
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
    """The message of an omitted preview whose reason is `code`, for the warning that repeats
    it. Each caller names its code constant at its `Warning(code=...)` site."""
    assert observations.omitted is not None
    assert observations.omitted.reason == code
    return observations.omitted.message


class _Narrowable(Protocol):
    """A bulk read's plan, which a native unit request narrows (`PairPlan`, `BulkPlan`)."""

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
    """A bulk read's plan and conversion under `unit_request`. A request that needs
    conversion (`_elected_requires_conversion`) converts the read's points
    (`bulk_conversion`), which needs the elections, the materialise clients and the rate
    cache, else None. A natively satisfied request narrows the plan to the elected units, so
    the read never mixes currencies. No request returns the plan as it is."""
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
    """Dispatch a scope-defaulted standard query through the one-facet bulk branch, serving
    the facet `plan` elected.

    A range plan returns `OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED`. `latest` and dateless
    plans supply one latest point per place. A unit request converts those points or narrows
    the plan to the native units (`_bulk_unit`). A conversion without its inputs returns
    `OBSERVATIONS_CLIENTS_UNAVAILABLE` before any read.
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
    pairs: list[tuple[str, tuple[tuple[str, str], ...]]],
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
    """Read a role-bearing answer in bulk (`PreviewMode.ROLE_BULK`).

    Only a bulk plan (`plan_kinds.BulkPlan`) reads. Without one, as for an answer with no plan
    whose pair product passes `obs_preview_max_pairs`, it returns
    `OBSERVATIONS_PREVIEW_TOO_LARGE`. A bulk read needs `sdmx`, and a range plan needs its
    year list (`BulkPlan.read_years`). Otherwise it returns `OBSERVATIONS_PREVIEW_TOO_LARGE`
    rather than a partial preview. A unit request converts the read's points or narrows the
    plan to the native units (`_bulk_unit`). A conversion without its inputs returns
    `OBSERVATIONS_CLIENTS_UNAVAILABLE`. A `latest` read serves every member the read's one
    period (`_bulk_role_series`). `years`, where set, are the years the read takes rows in
    (`read_plan.read_in_years`), applied once the unit has narrowed the plan, so the
    narrowing elects under the plan's years. `_build_observations` has already checked
    that the plan's years have one of them.
    """
    readable = (
        isinstance(plan, BulkPlan)
        and sdmx is not None
        and not (isinstance(plan.years, TimeWindow) and plan.read_years is None)
    )
    if not readable:
        # Skip the whole preview. A partial group would misstate coverage.
        logger.warning(
            "observations preview skipped for sv_dcids=%r entities=%r: %d "
            "(stat_var, entity) pairs exceeds the %d-pair ceiling",
            sv_dcids,
            obs_entities,
            len(pairs),
            observation_settings().obs_preview_max_pairs,
        )
        return _preview_too_large(len(pairs))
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
            # SDMX takes a year by its four digits, so a facet not annual on evidence reads
            # the whole window and the read keeps the served years afterwards.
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
    """One preview read serves a member at one bound role tuple and its planned groups. `bound`
    has the roles named by the answer's entities. Any other role bound by a group stays
    open on the read. Groups with one bound tuple share the read, each taking rows matching
    its dcid on the open role (`_split_series`). A fully bound tuple takes one read.
    `years` is the window the read elects and takes its
    rows in, and `elected_year` the year the member elected under `latest`, None when it
    elected none. `span`, set for a plan `read_in_years` narrowed, reads the span of the
    years it serves (`_span_read`). The read elects under `years`, the window the plan
    elected under, and keeps its rows in the span alone (`dfo_data_tools.materialise.run.preview_generation.SpanRead`)."""

    stat_var: str
    bound: _RoleTuple
    series: tuple[PlanSeries, ...]
    years: PlanYears
    elected_year: int | None = None
    span: SpanRead | None = None

    @property
    def group_ids(self) -> frozenset[str]:
        """Facet IDs from every planned group of this dispatch."""
        return frozenset(facet_id for s in self.series for facet_id in s.group_ids)

    @property
    def open_roles(self) -> tuple[str, ...]:
        """The roles a group binds beyond `bound`. All groups of a member bind the same roles."""
        bound = {role for role, _dcid in self.bound}
        return tuple(role for role, _dcid in self.series[0].role_tuple if role not in bound)

    def bindings(self, unit_request: UnitRequest | None) -> Mapping[str, FacetBinding]:
        """The bindings that dispatch the planned group: none, or under a unit request the
        unit axis in `state="request"`, which converts the group's rows."""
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
    """Group planned observation groups into reads: one per member and tuple of the roles
    `obs_entities` names, in group order, each over `years`, reading the span `served`
    where set (`_Dispatch.span`, `_span_read`) under each member's selected facet ids
    (`PairPlan.selections`).

    Under `latest` materialise asks SDMX for `LATEST` rows, and for the rows in the year
    the plan elected (`elected`, from `PairPlan.elected_years`) when an observation group ends after
    it, as a mint does. The caller later finalises the read's one period across every
    prepared read, before it converts."""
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
    """How `dispatch` reads `served`, the span of the years its narrowed plan serves inside
    `dispatch.years`, the window the plan elected under, reading as few rows outside the span
    as the read's decisions allow (`dfo_data_tools.materialise.run.preview_generation.SpanRead`).

    Rows before the span never change one inside it. The member's selected facets
    (`selected`) keep every row, and a facet continuing them keeps its rows after the last
    selected one in the observation group (`dfo_data_tools.materialise.frames.columnar.continuation_mask`), so only the
    selected rows from the span's first year on decide which continuing rows the span keeps.
    A collapse ranks competing facets over the window
    (`dfo_data_tools.materialise.frames.facet_collapse.facet_rank`).

    A read is bounded only where it provably keeps the rows a read of the whole window
    keeps in the span. Otherwise it asks for the whole window and keeps the span afterwards.
    SDMX takes a year by its four digits, so every facet must be annual on evidence with no
    date against it (`_annual`). A read of one facet then asks SDMX for the span's years
    alone. A read of several asks for the span's first year to the window's end and ranks
    each observation group's facets from their dates in the window (`_window_ranks`), as bulk ranks from
    coverage (`bulk_role_series._series_ranks`), so it needs every facet's last date where
    the window has no end, and a complete date list of every facet with observations.
    A window with no end reads to the clock's year, or to a facet's later last date, so a
    graph snapshot that lags SDMX cannot cut rows a mint of the window reads. Each observation group's
    ranks name every facet the read dispatches (`_Dispatch.group_ids`), so the collapse
    ranks every facet of the read over the window and none by its rows."""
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
    """Whether `facet` is annual on evidence with none against it. It is annual when both conditions are true:

    - every date it lists and each bound it knows is a bare year, so a month in an
      incomplete date list inside bare-year bounds counts against it.
    - its dates read annual (`Facet.reads_annual`), or it includes a `P1Y` observation
      period and no merged facet's dates read otherwise (`Facet.annual_evidence` is not
      False). Coverage's years (`Facet.dates_coarsened`) and a merge of coverage facets
      alone (`dfo_data_tools.materialise.facets.candidates.merge_facets`) state no evidence either way."""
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
    """Each facet of the read, `facets` by id, with its collapse rank over the rows a mint
    of the member keeps of it at `series` in `years`, counted from its dates there: a
    selected facet its rows, a facet continuing the selection those after the selected
    facets' last year (`dfo_data_tools.materialise.frames.columnar.continuation_mask`). The bulk ranking omits facet `series` groups with no rows at a tuple. It also omits coverage
    facets with no row for that tuple (`bulk_role_series._series_keep_mask`). A coverage facet dates one row a year, as
    bulk counts coverage (`bulk_role_series._series_ranks`). None when a facet with
    observations has no complete date list.

    The ranks read the graph's dates, and a collapse of the rows reads SDMX's. Where the two
    disagree, as when a snapshot lags SDMX or lists dates absent from SDMX, these ranks
    can elect another facet than the whole window's rows would. The span read accepts that
    for the rows it leaves unread, as bulk does when it ranks from coverage."""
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
    """A group's points in date order and its row count before read or display limits.

    Include its selected facets, conversion record, dates with estimated rows
    (`_estimated_dates`), and reporting organisation by date (`_reporters`)."""

    points: list[tuple[str, float | None]]
    total_rows: int
    selections: Mapping[str, FacetSelection]
    conversion_record: ConversionRecord | None
    estimated_dates: frozenset[str] = frozenset()
    reporters: Mapping[str, object] = field(default_factory=dict)

    @property
    def reporting_organisation(self) -> str | None:
        """The member provenance that reported every point the read keeps
        (`dfo_apis.search.render.observations.shared_reporter`), so a cut of its points keeps the member of
        the points it keeps."""
        return shared_reporter(self.reporters.get(date) for date, _value in self.points)

    @property
    def holds_estimates(self) -> bool:
        """Whether a point the read keeps is dated where a row includes an estimated method,
        so a cut of its points (`_at_latest_periods`, `_in_years`) drops the flag with the
        estimated points it drops."""
        return any(date in self.estimated_dates for date, _value in self.points)


def _split_series(dispatch: _Dispatch, result: PreviewResult) -> dict[_SeriesKey, _SeriesRead]:
    """Split rows into planned observation groups. If no role is open, one group takes all
    rows. Otherwise match each group's dcids on the open roles and keep its latest period,
    row count before limits, and conversion record (`materialise_preview`'s `series_roles`).
    Drop rows for role tuples outside the plan."""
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
    """The dates of the rows of `rows` including a measurement method the measurement-method
    classification classes estimated under the row's provenance
    (`dfo_data_tools.indexes.source_facts.member_folds.status_of`), as the rows of a continuation
    (`dfo_data_tools.materialise.facets.selection.FacetSelection.continued_by`) do."""
    date = columns.index("time_period")
    method, provenance = columns.index("measurementMethod"), columns.index("provenance")
    return frozenset(
        cast(str, row[date])
        for row in rows
        if status_of(cast("str | None", row[method]), cast("str | None", row[provenance]))
        == "estimated"
    )


def _reporters(rows: Sequence[tuple[object, ...]], *, columns: Sequence[str]) -> dict[str, object]:
    """Each row's `reporting_organisation` cell by its date, none for a frame without the
    column (`dfo_data_tools.materialise.frames.frame_build.names_reporters`)."""
    if REPORTING_ORGANISATION_COLUMN not in columns:
        return {}
    date, reporter = columns.index("time_period"), columns.index(REPORTING_ORGANISATION_COLUMN)
    return {cast(str, row[date]): row[reporter] for row in rows}


def _at_latest_periods(
    reads: Mapping[_SeriesKey, _SeriesRead],
) -> tuple[dict[_SeriesKey, _SeriesRead], tuple[_SeriesKey, ...]]:
    """`reads` under a `latest` window, reduced to the read's one period across every read
    (`dfo_data_tools.materialise.vocabulary.window.latest_period` over their points' dates), as a mint of the answer's
    Spec keeps every member's rows at that period alone
    (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`). The reads arrive finalised at one period
    (`_collect_pair_results`), the one in the elected year when a read contains it. Keep
    points at that period and return the resulting reads and the keys dropped for having
    no point there."""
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
    """`reads` with each read's points in `years`, its `total_rows` less the points it lost,
    and a read left with no point dropped. A read over the span of a composite's served years
    (`read_plan.read_in_years`) includes points from years inside that span the composite does
    not serve, and these leave them out before any limit cuts. A point with no leading year
    is kept, as `dfo_apis.search.models.terms.grammar.in_window` keeps it."""
    kept: dict[_SeriesKey, _SeriesRead] = {}
    for key, read in reads.items():
        points = [point for point in read.points if in_years(point[0], years)]
        if points:
            cut = len(read.points) - len(points)
            kept[key] = replace(read, points=points, total_rows=read.total_rows - cut)
    return kept


def _scope_read_in_years(years: frozenset[int]) -> tuple[SpecObservations, Warning]:
    """The refusal of a scope-defaulted preview asked to read rows in `years`. Its read
    serves one latest point per place (`_bulk_scope_dispatch`), which served years cannot
    narrow, and a composite's components, the one caller passing years, read flow families
    on their roles. Reaching here is a caller defect, logged as an error."""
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
    """The omission of a preview whose plan's years contain none of `years`, the years it
    reads rows in (`read_plan.read_in_years`). No read is dispatched."""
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
    """Whether a conversion left out every row returned by `read`, because no single currency names
    its entity (`ConversionRecord.omitted_entities`) or the deflator table lacks its values
    (`ConversionRecord.deflator_omitted`)."""
    record = read.conversion_record
    return (
        read.total_rows == 0
        and record is not None
        and bool(record.omitted_entities or record.deflator_omitted)
    )


def _frame_points(
    rows: Sequence[tuple[object, ...]], result: PreviewResult
) -> list[tuple[str, float | None]]:
    """(time_period, value) pairs off `rows` of `result.frame`, already window-filtered and
    value-valid (materialise's `columnar.observed_mask` gate)."""
    columns = result.frame.columns
    date_idx, value_idx = columns.index("time_period"), columns.index("value")
    return [(cast(str, row[date_idx]), cast("float | None", row[value_idx])) for row in rows]


def _dispatched_facet_ids(result: PreviewResult) -> frozenset[str]:
    """The facet ids materialise's selections dispatched."""
    return frozenset(
        selection.dispatch_facet_id
        for selection in result.selections.values()
        if selection.dispatch_facet_id is not None
    )


def _dispatched_selection_ids(selections: Mapping[str, FacetSelection]) -> frozenset[str]:
    """Dispatch facet ids from a prepared or finished materialise selection."""
    return frozenset(
        selection.dispatch_facet_id
        for selection in selections.values()
        if selection.dispatch_facet_id is not None
    )


def _finish_preview_one(prepared: PreparedPreview, *, time_period: str | None) -> PreviewResult:
    """Finalise under the same process-wide permit as preparation.

    Role-shaped conversion can lazily load its tables during finalisation.
    """
    with _preview_permit(None):
        return finish_materialise_preview(prepared, time_period=time_period)


def _declared_roles(
    dispatch: _Dispatch, member_facts: Mapping[str, MemberFacts] | None
) -> tuple[str, ...]:
    """Return the roles from the member facts or, if absent, the dispatch's first group."""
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
    """The SDMX client `dispatches` read through. It serves every SDMX read of theirs from one
    bulk request per time period (`bulk_pair_reads.BulkPairSdmx`). A UN variable reads the
    graph and does not make any SDMX read."""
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
    # Materialise types its client as the concrete `SdmxClient`. `BulkPairSdmx` serves the
    # one method a preview read streams by and hands every other call to `inner`.
    return cast(MaterialiseSdmxClient, bulk)


def _shared_spans(
    dispatches: Sequence[_Dispatch], *, member_facts: Mapping[str, MemberFacts] | None
) -> list[_Dispatch]:
    """`dispatches` with every span read of one bulk group (`PlannedRead.group`) asking SDMX
    for the union of the group's fetched years, so the group makes one bulk request
    (`BulkPairSdmx`) where it would make one per distinct year list. A span read that asks
    for every period makes the group's reads ask for every period and rank by their rows, as
    a read of the whole window does. Wider years keep a read's decisions: a read of one
    facet keeps its span, and a read of several ranks by its window ranks
    (`SpanRead.ranks`). An individual UN member read, which no bulk group batches, keeps its
    span."""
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
    """Log the span reads of `dispatches` (`_log_spans`): how many asked SDMX for bounded
    years and how many for the whole window, with `widened`, the reads `_shared_spans` made
    ask for their bulk group's union of years. A read with no span counts nothing. A bulk
    role read of a narrowed plan counts as one read, bounded when every candidate facet is
    annual on evidence (`_annual`)."""
    spans = [dispatch.span for dispatch in dispatches if dispatch.span is not None]
    if not spans:
        return
    bounded = sum(span.fetched is not None for span in spans)
    _log_spans(bounded=bounded, whole_window=len(spans) - bounded, widened=widened)


def _log_spans(*, bounded: int, whole_window: int, widened: int = 0) -> None:
    """Log one INFO line for an observations read pool that read at least one span, with
    its `span_reads_bounded`, `span_reads_whole_window` and `span_reads_widened` counts as
    `json_fields`, where an operator counts them in Cloud Logging."""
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
    """The closed range covering `a` and `b`, or None, every period, when either is."""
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
    """The bulk group `dispatch` reads in (`PlannedRead.group`)."""
    return (
        frozenset(_declared_roles(dispatch, member_facts)),
        frozenset(role for role, _dcid in dispatch.bound),
    )


def _bound_filter(bound: _RoleTuple) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The entity filter a read at `bound` sends (`_preview_one`): each role's dcids in
    order."""
    by_role: dict[str, list[str]] = {}
    for role, dcid in bound:
        by_role.setdefault(role, []).append(dcid)
    return tuple((role, tuple(dcids)) for role, dcids in by_role.items())


def _stated_unit(
    stat_var: str, member_facts: Mapping[str, MemberFacts] | None
) -> StatedUnit | None:
    """The unit the rows of `stat_var` (a bare dcid) with none are in, as a mint of the answer
    states it (`dfo_data_tools.materialise.frames.stated_unit.stated_unit_of`): from the `statType` its graph facts
    read."""
    facts = (member_facts or {}).get(stat_var)
    return stated_unit_of(None if facts is None else facts.read_five_tuple().stat_type)


def _stated_units(
    sv_dcids: Iterable[str], member_facts: Mapping[str, MemberFacts] | None
) -> dict[str, str]:
    """The unit each of `sv_dcids` states for its rows with none (`_stated_unit`), by bare
    dcid, for the preview assemblers (`dfo_apis.search.render.observations.assemble_per_series`). A member
    whose `statType` fixes no unit has no entry."""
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

    Materialise reads the plan's candidates for the requested groups instead of probing,
    merged by facet id and narrowed to the member's planned group, so it elects nothing the
    plan did not. The request binds the read's bound roles and leaves any other role open,
    naming it in `series_roles` so that materialise keeps each observation group's separate conversion record.
    It reads the dispatch's `years`. Under `latest` it prepares SDMX `LATEST` rows, and the
    rows in the dispatch's `elected_year` when an observation group ends after it, which the caller
    finalises at the read's one period before converting. Each observation group the read
    returns keeps its most recent `obs_preview_max_rows` rows (`series_limit`), and the read's
    `limit` and `ceiling`, which sizes its raw fetch, are that many per planned group. Shared
    inputs are passed explicitly. Only the permit wait reads the bound request deadline. Resolve
    `materialise_preview` at call time so tests can patch this module global. The process-wide
    permit covers only the upstream call (`_preview_permit`), and a wait that runs out fails
    this read, while other reads continue. A read whose conversion
    omitted every row returns them empty, with the omitted entities on its conversion records:
    whether the request refuses is the bound-unit gate's decision
    (`convertibility.unit_coverage`).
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
    """Reads and rejection counts from one dispatch round, counted per group."""

    pair_results: dict[_SeriesKey, _SeriesRead]
    hard_failed_pairs: int
    hard_failed_reads: frozenset[str]
    timed_out_pairs: int
    facet_rejected_pairs: int
    conversion_rejected_pairs: int
    conversion_rejected_cause: str | None
    unfiltered_empty_pairs: int
    plan_mismatched_pairs: int = 0
    # Planned groups for which a `latest` read returned zero points at their `StatVar`'s latest period
    # (`_at_latest_periods`): coverage and SDMX disagree, so they are not served.
    short_of_latest_pairs: int = 0
    # The groups of every dispatch that read and succeeded, served or not. A group outside
    # it was not read: its dispatch failed, timed out, was refused or mismatched its plan.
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
    """Run every read and return the observation groups and their failure counts.

    Futures are read in dispatch order for deterministic results. One failure does not stop
    other reads. Count a failed dispatch once per group it would have served.

    - `FacetNotAvailableError` is a facet rejection with a filter or a unit request.
      Otherwise it is an unfiltered empty read. `DefaultFacetUndefinedError` means no
      candidate is viable: a rejection under a unit request, which can empty the pool, and
      otherwise a hard failure. Materialise prefers it when both errors arise.
    - `RecipeNotDeclaredError`, `RateCoverageGapError`, and `NonCurrencyUnitError` are
      conversion rejections. Report recipe causes or the unsupported unit. The aggregate
      warning keeps the last rejection cause. `RateTableInvalidError` and
      `UpstreamVersionChangedError` propagate because they invalidate shared recipe tables.
      `MaterialisationUsageError` propagates as a code error.
    - `UPSTREAM_READ_ERRORS` (`GraphReadError`, `SdmxClientError`, `UpstreamResponseError`)
      count as hard failures and identify the failing read. `TimeoutError` and
      `GraphDeadlineExceededError`, the `GraphReadError` of a read that ran out of time,
      have a separate count for upstream deadline expiry. Engine checkpoints occur outside
      the worker and propagate.

    Materialise elects among the member's planned group alone, with or without a unit
    request. A result whose selections dispatched a facet outside that group is a plan
    mismatch: logged at WARNING, counted as failed groups (`plan_mismatched_pairs`), and
    never served. An observation group whose rows a conversion into each entity's currency all
    omitted is left out uncounted, since the answer's `currency_unmapped_omitted` warning
    already names its entities, and so is one whose rows a missing deflator all omitted,
    which the answer's `deflator_missing_omitted` warning names (`_every_row_omitted`).

    Under `latest` every read is prepared first, then every read is finalised at the read's
    one period, as a mint of the answer's Spec serves it
    (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`): the newest period returned in any member's
    elected year (`PreparedPreview.elected_period`) or, if none match, the newest overall
    (`PreparedPreview.latest_period`).
    The second case, for a read that elected, means coverage states a year SDMX has no
    row in, and is logged.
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

    The pool has at most `obs_preview_concurrency` workers. Check the planned group
    count against `obs_preview_max_pairs` before grouping them into reads (`_dispatches`).
    This count includes groups retained in `plan.held` for a
    `latest` read. Overflow omits the whole preview and returns
    `OBSERVATIONS_PREVIEW_TOO_LARGE` without partial results. A role-bearing preview with more reads than
    `obs_preview_concurrency` reads their SDMX rows through `_bulk_pair_sdmx`. Shutdown
    cancels queued work and waits for active reads, whose permit wait is bounded by
    `graph_timeout_s`, so no fetch outlives this call.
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


def _timed_out_omission(*, dispatched: int | None = None) -> tuple[SpecObservations, Warning]:
    """The omitted preview, and its matching warning, of a fetch that crossed its deadline."""
    message = (
        "the observation fetch did not finish before the request deadline; "
        "coverage stands, series were not populated."
    )
    return (
        omitted_observations(OBSERVATIONS_TIMED_OUT, message, dispatched=dispatched),
        Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=message),
    )


def _no_pairs_succeeded_omission(
    requested: int,
    outcome: _PairFetchOutcome,
    *,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    elected_mode: bool,
    served_years: frozenset[int] | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Classify a round with no successful pair, prioritising hard failures over timeouts.

    No requested group returns `OBSERVATIONS_NOTHING_TO_PROBE` without a warning. Hard
    failures return `OBSERVATIONS_PROBE_FAILED` and name failed reads. Otherwise timeouts
    return `OBSERVATIONS_TIMED_OUT`. Active filters or elected conversions with rejected
    pairs return `OBSERVATIONS_NO_MATCHING_SOURCE`, including any conversion cause.
    Remaining empty fetches return `OBSERVATIONS_NO_POINTS` without a warning, stating
    the groups have no point in `served_years`, the years a narrowed plan serves, when set
    (`served_years.no_points_in_served_years`): every read of such a plan keeps its points
    in them alone (`_in_years`), so an observation group SDMX returned empty and one whose rows the
    years cut alike contain none there.
    """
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
        return _timed_out_omission(dispatched=requested)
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
    """`read` as the assembly's `SeriesRead`: its selections' refs per axis and its
    conversion record narrowed to the group (`SeriesConversion.from_record`)."""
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
    sv_dcids: list[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    member_constraints: Mapping[str, Mapping[str, str]],
    graph: EngineGraphClient,
    target_currency_ref: str | None,
    facet_filter: Mapping[str, FacetAxisFilter] | None,
    elected_mode: bool,
    left_out: LeftOutTotals | None = None,
    kept: KeptYears | None = None,
) -> tuple[SpecObservations, Warning | None]:
    """Build observation groups from successful pairs (`dfo_apis.search.render.observations.assemble_per_series`) and
    add any partial-result warning.

    A label batch that crosses the deadline returns `OBSERVATIONS_TIMED_OUT`, and any other
    `GraphInfraError` from it `OBSERVATIONS_PROBE_FAILED`, rather than failing the resolved
    answer. Warning priority is hard failure, timeout, then rejected
    filter/conversion when other pairs succeeded. `left_out` leaves the group totals of the
    read's open party roles out of the groups before they are assembled
    (`party_totals.without_party_totals`), cutting their frame when every group has all its
    rows. When a row limit cut one, it keeps the years the build's cut keeps where coverage
    decided them (`kept`), and counts its rows less those the cut leaves out, else drops every
    declared total.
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
    try:
        observations = assemble_per_series(
            reads,
            label_source=graph,
            on_names_unread=partial(note_degraded_read, "provenance names"),
            index=get_index(),
            member_constraints=member_constraints,
            target_currency_ref=target_currency_ref,
        )
    except READ_DEADLINE_ERRORS:
        logger.warning(
            "the label read of the observations for sv_dcids=%r entities=%r crossed the request "
            "deadline; returning no observations",
            sv_dcids,
            obs_entities,
            exc_info=True,
        )
        return _timed_out_omission()
    except GraphInfraError:
        logger.warning(
            "observations fetch failed for sv_dcids=%r entities=%r; returning no observations",
            sv_dcids,
            obs_entities,
            exc_info=True,
        )
        _message = "observations fetch failed; Spec.resolved.observations was not populated."
        return (
            omitted_observations(OBSERVATIONS_PROBE_FAILED, _message),
            Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=_message),
        )

    if unserved := outcome.hard_failed_pairs + outcome.short_of_latest_pairs:
        # Covers upstream failures, pairs with no dispatchable facet and groups a
        # `latest` read found short of their `StatVar`'s latest period.
        warn = Warning(
            code=OBSERVATIONS_PROBE_FAILED,
            severity="warn",
            message=(
                f"{len(pair_results)} of {requested} requested series are "
                f"included; {unserved} could not be served."
            ),
        )
    elif outcome.timed_out_pairs:
        # Some pairs succeeded. Report the rest that crossed the deadline.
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
    """Return dispatchable groups for `sv_dcids` from `plan.held` for `latest` and
    `plan.served` otherwise. For `latest`, use the larger set because the coverage index's
    predicted year or winner can be stale. Determine the period SDMX reports before converting."""
    members = set(sv_dcids)
    return [
        s for s in (plan.held if plan.years == "latest" else plan.served) if s.stat_var in members
    ]


def _places_defaulted(plan: ReadPlan | None, scope: BulkScope | None) -> bool:
    """Whether `plan`, a standard answer's, reads a plural default scope (`PairPlan.scope`)
    that `scope`, the answer's bulk scope read (`bulk_scope_for`), serves: the answers
    `_preview_mode` reads in `PreviewMode.SCOPE_BULK`."""
    return isinstance(plan, PairPlan) and plan.scope and scope is not None


def _preview_mode(
    plan: ReadPlan | None,
    sv_dcids: Sequence[str],
    *,
    role_bearing: bool,
    scope: BulkScope | None,
    bound_pairs: int,
) -> PreviewMode:
    """The mode `_build_observations` previews `plan` in (`dfo_apis.search.render.observations.preview_mode`).

    A role-bearing plan includes its mode. `read_plan.plan_role_read` decided it through
    `preview_mode` over the coverage index's observation group count, which this read does not include, and
    recorded `ROLE_BULK` as a `BulkPlan` and `PER_SERIES` as a `PairPlan`. Any other answer
    decides here. Its places are defaulted when its plan reads a plural default scope
    (`PairPlan.scope`) and the answer has a bulk scope read (`bulk_scope_for`). Count the
    groups a pair read dispatches (`_dispatched_series`).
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
    """The cut a build makes of the population `plan`'s roles bind in its years, over the
    facets its groups elect and the withheld-period cut its years opt in to (`party_totals.
    sampled_cut`). It is read from coverage as a count reads it. None for a
    `latest` read, whose one period per group the coverage window does not state, or where the
    cut is not decided."""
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
    """Fetch each observation group `plan` serves over the plan's years, one read per member and bound
    role tuple (`_dispatches`), reduce a `latest` read's groups to its one period
    (`_at_latest_periods`), keep only the points in the years a plan
    `read_in_years` narrowed serves (`_in_years`), then assemble the result. A planned
    group that reduction drops is logged and counted in the partial-result warning.

    A narrowed plan's reads elect, mask and collapse under the window it elected under
    (`PairPlan.election_years`) and keep their rows in the span of the years it serves
    (`_Dispatch.span`), so the row limit and `total_rows` read that span. `_in_years`
    then leaves out the points of a year inside the span the plan does not serve. An observation group
    left with no point in the served years counts as fetched and empty, as one whose read
    has no row.

    Each `materialise_preview` call elects from the planned candidates, keeping at most
    `obs_preview_max_rows` rows per group. The bulk `role_series` row cap and `obs_inline_max`
    display limit apply separately. If a facet filter removes all candidates, count the group
    as rejected without reading it. Count a group with data but no dispatchable facet
    (`PlanSeries.unservable`) as failed without reading it. When the planned groups
    have no point in the plan's years the preview is complete and empty.

    With both `unit_request` and `elected`, every read binds `unit` in `state="request"`
    and converts the planned group's rows. The caller narrows `plan` to the elected units
    first (`region.facets.FacetAdmission`), so a `StatVar` with no election does not keep any
    candidate and its groups count as rejected.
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
    # Coverage counts a group with data but no dispatchable facet as failed without a read.
    undispatchable = sum(1 for s in plan.unservable if s.stat_var in members)
    if not series and not undispatchable and any(s.group for s in planned):
        # The planned groups have no point in the plan's years: a complete, empty preview.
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
        # Groups that coverage already knew were older are intentionally
        # fetched to find the actual winner, but are not partial failures.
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
        # An observation group `read_in_years` keeps can have no point in the served years once the
        # reads cut its rows under the window it elected under, as a continuation's mask
        # cuts estimates the selection's later years supersede. It is served empty.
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
        sv_dcids,
        obs_entities,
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
    # Restate the headline if the read falls back or finds that a group has no data in the year.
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
    """The preview `_read_observations` reads, with the headline it restates when its plan's
    `latest` read fell back to the newest period across the read (`_restated_headline`).
    `party_totals`, for an answer whose definition leaves party totals out, reads it as a
    build of that definition reads its frame (`party_totals`)."""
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
    """The headline of a `latest` read of `plan` restated for what it served, `served`, or
    None where the headline its plan counted (`retrieval.coverage.answer_headline`) already
    describes it. Its `missing_year` counts the groups the plan reads against what the read
    observed (`ServedLatest.served`, `ServedLatest.read`), dated by the index
    (`retrieval.coverage.latest_missing_year`), as a mint of the Spec states it. A group
    the read did not read keeps the index's dating.

    A read serving its plan's year states the coverage index's headline of that year
    (`retrieval.coverage.headline_from_coverage_index`) without the groups it read and did
    not serve there, which the year's counts leave out.

    A read that served another year, the newest period across the read in place of the
    year its plan elected, states that year and its served groups and role counts, as a
    mint of the Spec serves them, with each unread group that the index dates in
    that year (`retrieval.coverage.latest_unread_at`). Its `recent_years` are the coverage index's counts of that
    year and the two before it."""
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
    # An observation group the read did not read has the served year as the index dates it there.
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
    """Fetch a resolved query's observation preview from its read plan. Every path returns
    `SpecObservations`; omissions include a reason code, which matches any accompanying
    warning.

    `plan` is resolve's read plan (`retrieval.read_plan`): the antichain-minimal members the
    preview reads, the years it reads, and the facets it serves per group or in bulk. The
    preview reads `plan.members` among `sv_dcids`, and elects nothing the plan did not. The
    preview mode rule picks the read (`_preview_mode`). A scope-defaulted plan with `scope`
    reads one facet across every place (`_bulk_scope_dispatch`). A bulk role plan reads its facet across every pair
    (`_role_bearing_bulk_dispatch`, which needs `sdmx`). A pair plan reads each observation group
    it serves (`_fetch_pair_observations`, which needs the materialise clients and returns
    `OBSERVATIONS_CLIENTS_UNAVAILABLE` without a warning when they are missing). An answer
    without a plan read no facets: its preview returns `OBSERVATIONS_NOTHING_TO_PROBE`, or for
    a role-bearing product over the pair cap `OBSERVATIONS_PREVIEW_TOO_LARGE`.

    `obs_entities` maps declared roles to confirmed entity dcids. Missing statistical variables or
    entities return `OBSERVATIONS_NOTHING_TO_PROBE` without a warning. `facet_filter` tests
    provenance, measurement method, or unit; the plan is already narrowed to it, and it
    classifies empty reads as no matching source. `deadline` is passed to upstream reads. A
    read past it raises `TimeoutError`. `member_facts` supplies row labels, declared
    roles and each member's `statType`, for the unit a row with none is in
    (`_stated_units`). `rate_cache` shares conversion tables across pair reads.

    `unit_request` and `elected` convert the plan's groups on the pair path, whose
    plan the caller narrows to the elected units, and the read's points on both bulk paths
    (`_bulk_unit`), which narrow the plan to the elected native units when nothing needs
    converting.
    `coverage` supplies the index role-bearing materialisation reads.

    `years`, where set, are the years the preview reads rows in, a composite component's
    served years (`scope.composite.component_preview`). The plan reads a range or every
    date, and `read_plan.read_in_years` narrows it to the span of those years while every
    election keeps the window it elected under (`plan_series.ServedYears`). A pair read
    elects and collapses each observation group under that window, keeps its rows in the span, and
    keeps its points in the years (`_fetch_pair_observations`). A bulk role read narrows
    its plan once `_bulk_unit` has elected under the plan's years, lists the years
    alone to SDMX, and ranks and cuts its facets over coverage in the window
    (`bulk_role_series._served_pairs`). The counts follow the span of the served years and
    are exact when the served years are contiguous: a bulk read's population and unread row
    counts and its fixed-order pair choice, and a pair read's `total_rows`, also count
    rows of the span's other years. After the nothing-to-probe checks, a plan whose years
    contain none of them, or a pair plan with no group that has a point in them,
    returns `OBSERVATIONS_NO_POINTS` with no read. A scope-defaulted read serves one latest
    point per place, which served years cannot narrow, so it refuses
    `OBSERVATIONS_PROBE_FAILED` with a warning and an error log (`_scope_read_in_years`).
    None reads the plan's years.

    With `party_totals`, both role-bearing reads leave the group totals of their open
    party roles out of the groups they read before they rank, sample or count them
    (`party_totals.without_party_totals`). A build of a definition that leaves party totals
    out cuts its frame the same way.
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
    # A planned read names the members it reads. An answer without a plan names the members
    # its resolver elected.
    if plan is not None:
        requested = set(sv_dcids)
        sv_dcids = [sv for sv in plan.members if sv in requested]
    pairs = (
        _role_bearing_pairs(sv_dcids, obs_entities)
        if role_bearing
        else _standard_pairs(sv_dcids, obs_entities.get("observationAbout", ()))
    )
    if not pairs:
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
        narrowed, sv_dcids, role_bearing=role_bearing, scope=scope, bound_pairs=len(pairs)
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
            pairs,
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
        # Every resolver that reads facets plans its read. An answer without a plan read none.
        return (
            omitted_observations(
                OBSERVATIONS_NOTHING_TO_PROBE,
                "the observation preview has nothing to fetch: the answer read no facets "
                "to plan its series from.",
            ),
            None,
        )
    if materialise_graph is None or materialise_sdmx is None:
        # Missing clients are not an upstream failure. Avoid a false probe-failed warning.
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
