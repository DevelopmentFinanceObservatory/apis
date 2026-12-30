"""Dispatch previews as buffered Spec data or trailing SSE events.

Shared helpers attach warnings, resolved facets, and coverage evidence to buffered results.

A preview reads the plan resolve recorded (`plan`, see `retrieval.read_plan`). Under
`latest` the read serves one period for every `StatVar`, on every route, and serves only observation groups with data
in that period, as a mint of the same Spec does: in the year a role-bearing plan elected over
the pooled observation groups of every member (`ReadPlan.elected_years`), or without one the newest
period any of its served observation groups include (`dfo_data_tools.materialise.vocabulary.window.latest_period`). Coverage dates
each route the same way (`retrieval.coverage`):

- Named observation groups within the pair cap fetch their latest rows with SDMX `LATEST`, and the
  rows in the elected year when an observation group ends after it. Once admission and currency
  omissions have run, Search selects the read's one period across its reads, the newest in
  the elected year when a read has a row there and else the newest period with a row in any read, and
  converts the rows for that period. Coverage dates remain index-derived, and returned points
  outside those dates are logged (`_served_outside_planned_years`).
- A bulk role preview, a population above the cap, serves every member the read's one year
  alone (`BulkPlan.member_year`), read in that year when it was elected and with SDMX
  `LATEST` otherwise. The headline names that year and counts the observation groups with data in it. A
  pair whose read has no point in the year is dropped and logged.

A scope-defaulted bulk preview (`bulk_scope`) reads each place's latest point of its one
facet and serves each variable the places with data in that period, so coverage names the span
those periods fall in, as the per-pair route does.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import DEFLATOR_PROJECTED
from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    in_window,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.runtime.budgets.concurrency import create_owned_task
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import recording_un_blocked_places
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.finish import (
    deflator_projected_examples,
    deflator_projected_warning,
)
from search.engine.events import ObservationsEvent
from search.engine.region.observations.bulk_scope import BulkScope
from search.engine.region.observations.fetch import (
    _build_observations,
)
from search.engine.region.observations.party_totals import LeftOutTotals
from search.engine.region.probe_results import _ObsProbeResult
from search.engine.region.result import FacetAxisFilter
from search.engine.region.un_system import un_unavailable_warning

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)


def _observations_events(
    spec_id: str,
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
    plan: ReadPlan | None = None,
    variable_labels: Mapping[str, str],
    years: frozenset[int] | None = None,
    party_totals: LeftOutTotals | None = None,
) -> _ObsProbeResult:
    """Build one trailing event. `_build_observations` encodes empty previews in its payload.

    Fetch options pass unchanged to `_build_observations`. Missing optional inputs disable
    their branches. The event runs after the answer's warnings are built, so places the
    UN front door refused during this read include their `un_system_unavailable` warning,
    its variables named from `variable_labels`, the names of the Spec's members. The event
    states whether the read swallowed a read (`ObservationsEvent.degraded`).
    """
    # The task runs once answer resolution has ended, so it records the reads captured
    # during this task.
    with recording_un_blocked_places() as un_blocked, recording_degraded_reads() as lost:
        observations, warn = _build_observations(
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
    # Empty previews include an omission reason in the payload. The event fires.
    event = ObservationsEvent(
        spec_id=spec_id, observations=observations, headline=observations.headline
    )
    events = (event.stating_degraded(lost.degraded),)
    warns: list[Warning] = []
    if warn is not None:
        warns.append(warn.model_copy(update={"spec_id": spec_id}))
    # Use the same projected-conversion warning as the buffered path.
    extra = _deflator_projected_warning(spec_id, observations)
    if extra is not None:
        warns.append(extra)
    refused = un_unavailable_warning(un_blocked, labels=variable_labels)
    if refused is not None:
        warns.append(refused.model_copy(update={"spec_id": spec_id}))
    return events, tuple(warns)


def _launch_observations_task(
    spec_id: str,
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
    plan: ReadPlan | None = None,
    variable_labels: Mapping[str, str],
    years: frozenset[int] | None = None,
    party_totals: LeftOutTotals | None = None,
) -> asyncio.Task[_ObsProbeResult]:
    """Schedule `_observations_events` in a worker thread and return its owned task."""
    return create_owned_task(
        asyncio.to_thread(
            _observations_events,
            spec_id,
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
            plan=plan,
            variable_labels=variable_labels,
            years=years,
            party_totals=party_totals,
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreviewRead:
    """What one answer's observation preview reads, apart from the request's clients.

    Every input of `_build_observations` but the clients, the coverage snapshot and the
    deadline: the served members `sv_dcids`, the entities they are read at by role
    (`obs_entities`), the read plan, the facet filter, the places a scope-defaulted bulk read
    names (`bulk_places`, None for any other read), the members' facts, which give each
    observation group its declared roles and `axes` (`fetch._build_observations`), the posted
    request-form unit, the elected unit selections and the years the preview reads rows in
    (`years`, None for the plan's years; `fetch._build_observations`), and the cut of an
    answer whose definition leaves party totals out (`party_totals`, None for one that keeps
    them), which the read applies to the groups it reads (`party_totals.LeftOutTotals`). Every field is
    required, so a path that builds one cannot leave an input out. A fresh answer builds it once
    (`phase_answer._start_assemble_definite`), a resubmit once (`promote_finalize`), and the
    part memo stores it with the region (`RegionResult.preview_read`). `PreviewReader`
    binds it to one request's clients."""

    sv_dcids: tuple[str, ...]
    obs_entities: Mapping[str, Sequence[str]]
    plan: ReadPlan | None
    facet_filter: Mapping[str, FacetAxisFilter] | None
    bulk_places: tuple[str, ...] | None
    member_facts: Mapping[str, MemberFacts] | None
    unit_request: IdentityUnitRequest | None
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None
    years: frozenset[int] | None
    party_totals: LeftOutTotals | None


class PreviewBindings(Protocol):
    """The request inputs needed to bind a preview read."""

    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    coverage: CoverageSnapshot


def bind_preview_reader(state: PreviewBindings, read: PreviewRead) -> PreviewReader:
    """Bind a resolve or resubmit preview to its request inputs."""
    return PreviewReader(
        read=read,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        deadline=state.deadline,
        coverage=state.coverage,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreviewReader:
    """`read` bound to one request's clients, coverage snapshot, conversion memo and
    deadline. A buffered answer reads it in a worker thread (`observations`), and a
    streamed one launches it as a trailing task (`launch`, `relaunch`), so both read the
    same inputs and preview the same."""

    read: PreviewRead
    graph: EngineGraphClient
    sdmx: EngineSdmxClient | None
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    coverage: CoverageSnapshot

    def observations(self) -> tuple[SpecObservations, Warning | None]:
        """The preview, read in the calling thread, with the read's warning."""
        read = self.read
        return _build_observations(
            read.plan,
            list(read.sv_dcids),
            read.obs_entities,
            graph=self.graph,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            facet_filter=read.facet_filter,
            scope=self._scope(),
            sdmx=self.sdmx,
            deadline=self.deadline,
            member_facts=read.member_facts,
            rate_cache=self.rate_cache,
            unit_request=read.unit_request,
            elected=read.elected,
            coverage=self.coverage,
            years=read.years,
            party_totals=read.party_totals,
        )

    def launch(
        self, spec_id: str, *, variable_labels: Mapping[str, str]
    ) -> asyncio.Task[_ObsProbeResult]:
        """The preview as a request-owned trailing task under `spec_id`
        (`_observations_events`), naming the UN variables of a refused read from
        `variable_labels`. Only the event loop's thread may call it."""
        read = self.read
        return _launch_observations_task(
            spec_id,
            list(read.sv_dcids),
            read.obs_entities,
            graph=self.graph,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            facet_filter=read.facet_filter,
            scope=self._scope(),
            sdmx=self.sdmx,
            deadline=self.deadline,
            member_facts=read.member_facts,
            rate_cache=self.rate_cache,
            unit_request=read.unit_request,
            elected=read.elected,
            coverage=self.coverage,
            plan=read.plan,
            variable_labels=variable_labels,
            years=read.years,
            party_totals=read.party_totals,
        )

    def relaunch(
        self, variable_labels: Mapping[str, str]
    ) -> Callable[[str], asyncio.Task[_ObsProbeResult]]:
        """`launch` for any spec_id, a merged one included (`RegionResult.observations_relaunch`).
        The labels name the Spec's members, which a fresh answer knows only once its Spec is
        built, after its buffered read starts, so they bind here, outside `PreviewRead`."""
        return functools.partial(self.launch, variable_labels=variable_labels)

    def _scope(self) -> BulkScope | None:
        if self.read.bulk_places is None:
            return None
        assert self.sdmx is not None, "a scope-defaulted bulk preview reads through SDMX"
        return BulkScope(places=self.read.bulk_places, sdmx=self.sdmx)


def _deflator_projected_warning(spec_id: str, observations: SpecObservations) -> Warning | None:
    """Return a warning when any converted observation group has projected points."""
    projected = [
        series.conversion
        for series in observations.series
        if series.conversion is not None and series.conversion.projected_count > 0
    ]
    if not projected:
        return None
    rows = sum(record.projected_count for record in projected)
    built = deflator_projected_warning(rows)
    return Warning(
        code=DEFLATOR_PROJECTED,
        severity=built["severity"],
        message=built["message"],
        spec_id=spec_id,
        params={"count": rows, "examples": deflator_projected_examples(projected)},
    )


def _served_outside_planned_years(spec: Spec, observations: SpecObservations) -> int:
    """How many delivered points fall outside the years coverage states.

    Coverage dates a `latest` answer from coverage-index dates (`plan_series.series_dates`),
    and the per-observation-group preview serves each `StatVar`'s actual latest period from SDMX.
    The two agree while the index matches SDMX. A point earlier or later than the index
    states counts here."""
    window = spec.resolved.coverage.window
    if window is None:
        return 0
    return sum(
        1
        for series in observations.series
        for point in series.points
        if not in_window(point.date, window)
    )


def _attach_observations(
    spec: Spec,
    result: tuple[SpecObservations, Warning | None],
    warnings: list[Warning],
    *,
    include_points: bool = True,
) -> Spec:
    """Attach observations and warnings to a Spec.

    `resolved.facets` stays as grounding built it from the read plan
    (`facets.answer_facets`), so the preview never changes it. With `include_points=False`,
    attach warnings only and omit the projected-conversion warning. Restamp
    `CoverageExact.evidence` as `observed` only when points are included and at least one
    observation group was delivered. Failed or empty previews leave coverage unchanged. A `latest`
    preview that did not find any row in the year its plan elected, and served the newest period
    across the read, restates the headline at that period (`SpecObservations.headline`), as
    the streamed path's trailing event does (`ObservationsEvent.headline`).
    """
    observations, warn = result
    if warn is not None:
        warnings.append(warn.model_copy(update={"spec_id": spec.spec_id}))
    if include_points and (outside := _served_outside_planned_years(spec, observations)):
        logger.warning(
            "spec %s delivered %d point(s) outside its coverage window %r: the coverage "
            "index and the observations read disagree",
            spec.spec_id,
            outside,
            spec.resolved.coverage.window,
        )
    if include_points:
        extra = _deflator_projected_warning(spec.spec_id, observations)
        if extra is not None:
            warnings.append(extra)
    # Observations belongs to ResolvedSpec. model_copy(update=...) does not validate field names.
    # `_build_observations` always returns a payload, including for empty previews.
    update: dict[str, object] = {}
    # Coverage is observed only when this payload includes at least one observation group.
    ships_observations = include_points
    if ships_observations:
        update["observations"] = observations
    if observations.headline is not None and (planned := spec.resolved.headline) is not None:
        # No read included the year the plan elected, so the preview served the newest period
        # across the read, as a mint of the Spec does, and the headline states that period.
        # The planned counts of the years beside it leave out the rows a unit conversion drops,
        # which the read restating it does not know. A read serving another year than the
        # planned one found the planned one empty, and every year after the one it serves.
        restated = observations.headline
        parties = planned.recent_parties
        if parties is not None and restated.year != planned.year:
            parties = {
                year: counts
                for year, counts in parties.items()
                if year <= restated.year and year != planned.year
            }
        update["headline"] = restated.model_copy(update={"recent_parties": parties})
    if (
        ships_observations
        and observations.series
        and isinstance(spec.resolved.coverage, CoverageExact)
    ):
        update["coverage"] = spec.resolved.coverage.model_copy(update={"evidence": "observed"})
    spec = spec.model_copy(update={"resolved": spec.resolved.model_copy(update=update)})
    return spec
