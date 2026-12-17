from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol, Self, cast

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_NOTHING_TO_PROBE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.terms.grammar import TimeWindow, in_window, in_years
from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.render.observations import (
    OBSERVATIONS_PREVIEW_TOO_LARGE,
    OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
    SeriesRead,
    observations_too_large,
    observations_windowed_scope,
    shared_reporter,
)
from dfo_apis.search.resolve.grounding.observations.bulk_conversion import (
    BulkConversion,
    any_combination_converts,
)
from dfo_apis.search.resolve.grounding.observations.bulk_pair_reads import BulkPairSdmx, PlannedRead
from dfo_apis.search.resolve.grounding.observations.bulk_role_series import _bulk_role_series
from dfo_apis.search.resolve.grounding.observations.bulk_scope import BulkScope, _bulk_scope_series
from dfo_apis.search.resolve.grounding.observations.served_years import (
    no_points_in_served_years,
    year_count,
)
from dfo_apis.search.resolve.records.result import FacetAxisFilter
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.plans.facet_election import ranked_facet
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan, PairPlan, ReadPlan
from dfo_apis.search.retrieval.plans.plan_series import (
    Admits,
    PlanSeries,
    PlanYears,
    plan_window,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import current_year, read_in_years
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxClientError
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.indexes.source_facts.member_folds import status_of
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion
from dfo_data_tools.materialise.facets.candidates import FacetBinding, UnitRequest
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.frames.facet_collapse import FacetRank, FacetRankStats, facet_rank
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.pipeline import finish_materialise_preview
from dfo_data_tools.materialise.run.preview_generation import SpanRead
from dfo_data_tools.materialise.run.request import PreparedPreview, PreviewResult
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, latest_period
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts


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
    from dfo_apis.search.resolve.facets.convertibility import unit_request_for_materialise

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
        _message = (
            "the observation fetch did not finish before the request deadline; "
            "coverage stands, series were not populated."
        )
        return (
            omitted_observations(
                OBSERVATIONS_TIMED_OUT,
                _message,
                dispatched=requested,
                hard_failed=outcome.hard_failed_pairs or None,
            ),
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
