"""The observation preview of a composite answer, read per component as the Datasets mint
reads a composite.

A composite answer is minted as the composite (`spec_build.build_spec(composite=)`,
`scope.composite.CompositeMint`) over the read its elected reading names, so the one table that
read resolved previews nothing of the composite. Its preview reads each component identity
(`dfo_data_tools.indexes.code_index.model.composites.component_identities`) with `resolve_spec_resubmit`, which elects
its members as the mint does and scopes its reads to the provenance it binds, in worker threads
that run together. Each component read embeds its preview
(`include_observations`), elects under the component's window and reads rows in the
years the component serves (`scope.composite.component_preview`), and reads no slot or place
options, and on a dataset_resubmit it goes through the part memo under its key and
those years. A component previewing no year of the composite
(`ServedComponent.preview_years`) is not read. It reads through the request's catalogue narrowed to
its pin alone (`ComponentReads.catalogue`), as the mint reads a component
(`dfo_apis.datasets.serving.reads.serve`), whatever source scope the part's reads ran under. The previews are
composed under the composite's rules (`scope.composite.compose_observations`).

Before any preview is read, the answer states the excluded runs its components' read
plans state (`with_composite_plans`): a component that reads the table the answer read
takes the answer's plan, and each other resolves its plan with no row read, as its preview's
resolve elects it. Every path states the same runs from that one step. A streamed request
then reads the preview in a trailing task (`CompositeRelaunch`), so the `response` event
waits on the plan resolves and on no preview read. A buffered request reads it inline
(`with_composite_observations`), whose continuation (`modelled_values`) is then the reads'
(`SpecObservations.continued`). A request reading no preview states the continuation the
plans serve in the years each component serves and drops the closure (`settled_composite`).

A buffered answer that leaves the unshown out reads its preview only where its part shows it
or states something from it (`unshown_reads.composite_reads_early`,
`unshown_reads.shows_composite_preview`). One certain to read it resolves each component
once, with its preview, and takes the plan's facts from that resolve
(`read_composite_preview_and_plans`). Any other settles its plans first, and reads the
preview after them only where a plan asks for it.

A same-shape merged answer previews the read of its merged identity
(`same_shape._with_merged_preview`). A merge of composite answers is minted as the
composite over that identity and reads its components (`CompositeRelaunch`). Any other merge
whose read plan the merge rebuilds in memory reads that plan (`PlanPreview`), so its preview and
its download come from one plan, and the rest take one resubmit of the merged identity
(`IdentityPreview`). A component read and a resubmitted
merged read are both `_resubmit_preview`, so they elect, cap and fail alike.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Coroutine, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_CLIENTS_UNAVAILABLE,
    OBSERVATIONS_NO_DISPATCHABLE_FACET,
    OBSERVATIONS_NO_MATCHING_SOURCE,
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_NOTHING_TO_PROBE,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_SCOPE_PARTIAL,
    OBSERVATIONS_SERIES_TRUNCATED,
    OBSERVATIONS_TIMED_OUT,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.spec.coverage import (
    HeldBack,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.spec.spec import (
    ResolvedSpec,
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.render.observations import (
    OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
    OBSERVATIONS_PREVIEW_TOO_LARGE,
    OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.download import composite_facts
from dfo_apis.search.retrieval.plans.held_back import window_held_back
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.answer_profile import answering
from dfo_apis.search.runtime.budgets.concurrency import (
    bounded_semaphore,
    create_owned_task,
)
from dfo_apis.search.runtime.degraded_reads import (
    LOST_READ_ERRORS,
    note_degraded_read,
    note_lost_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import READ_DEADLINE_ERRORS, EngineInputError
from dfo_apis.search.scope.axes.region import region_groups
from dfo_apis.search.scope.composite import (
    ServedComponent,
    component_preview,
    component_spec_id,
    compose_observations,
    elected_components,
)
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, recording_un_blocked_places
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.held_runs import HeldRun, merged_runs
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from search.engine.envelope import now_ms
from search.engine.events import ObservationsEvent
from search.engine.region.observations.dispatch import (
    PreviewRead,
    PreviewReader,
    _attach_observations,
    _deflator_projected_warning,
)
from search.engine.region.probe_results import (
    _ObsProbeResult,
)
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.result import (
    RegionResult,
)
from search.engine.region.state import EngineOptions
from search.engine.region.un_system import un_unavailable_warning
from search.engine.region.unshown_reads import composite_reads_early, shows_composite_preview
from search.engine.response_cache_keys import is_region_storable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
    from search.engine.response_cache_flow import PartMemoScope

logger = logging.getLogger(__name__)

PREVIEW_WARNING_CODES = frozenset(
    {
        OBSERVATIONS_BULK_FETCH_FAILED,
        OBSERVATIONS_CLIENTS_UNAVAILABLE,
        OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
        OBSERVATIONS_NO_DISPATCHABLE_FACET,
        OBSERVATIONS_NO_MATCHING_SOURCE,
        OBSERVATIONS_NO_POINTS,
        OBSERVATIONS_NOTHING_TO_PROBE,
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_SCOPE_PARTIAL,
        OBSERVATIONS_SERIES_TRUNCATED,
        OBSERVATIONS_TIMED_OUT,
        OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
        UN_SYSTEM_UNAVAILABLE,
    }
)
"""The codes a component's preview read warns under, which the composite's preview carries.
A component answer's other warnings describe its own resolve, which the composite's answer
states through its table identity's. A converted preview's `deflator_projected` warning is
stated once over the composed preview (`dispatch._deflator_projected_warning`)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentReads:
    """The request's clients, coverage snapshot, catalogue and deadline that every resubmit
    preview runs on (`_resubmit_preview`), a composite's component read and a merged
    answer's read alike, and the dataset_resubmit's part memo (None on a fresh search). Each
    door builds them once for its request and passes them to `conjoin.combine_collapsed` for a
    merge's read. No memoised result contains them.

    `catalogue` is the request's catalogue before any part narrows it to its source scope
    (`dfo_data_tools.indexes.binding.catalogue.scoped_reads`). The composite's served years (`composite_served`) and
    its component reads read through it, so a component's pin
    (`resubmit_request.pinned_provenance_scope`) is the only scope its reads take."""

    identity_version: IdentityVersion
    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    coverage: CoverageSnapshot
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    catalogue: Catalogue
    memo: PartMemoScope | None = None

    @property
    def options(self) -> EngineOptions:
        """The options a component resolves under: its preview embedded, no slot or place
        options."""
        return EngineOptions(
            include_observations=True,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            rate_cache=self.rate_cache,
            deadline=self.deadline,
        )


def composite_served(identity: BaseIdentity, *, reads: ComponentReads) -> list[ServedComponent]:
    """Each component of composite `identity` with the years it serves
    (`scope.composite.elected_components`), read through `reads.catalogue` and the component's facts, outside any source scope on the part. The answer the
    composite is minted as (`scope.composite.CompositeMint`) and its preview read these same
    components."""
    facts = composite_facts(
        reads.coverage,
        identity_version=reads.identity_version,
        catalogue=current_conversion_catalogue(),
    )
    with bound_catalogue(reads.catalogue):
        return elected_components(identity, facts=facts)


async def read_composite_preview(
    *,
    served: Sequence[ServedComponent],
    entity_groups: Mapping[str, EntityGroup] | None,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
) -> tuple[SpecObservations, tuple[Warning, ...]]:
    """The preview of the composite whose components are `served` (`composite_served`),
    composed from one read of each component serving a year, each posting `entity_groups`,
    the groups the composite's answer names, as a resubmit of that answer would, and the
    warnings those reads raised under `PREVIEW_WARNING_CODES`, in component order. A
    component previewing no year (`ServedComponent.preview_years`) is not read and raises
    nothing.

    The reads run together, each using a permit from `semaphore` when one is given.
    Cancelling the caller cancels every read still running. A component whose read is lost
    (`_resubmit_preview`) leaves its years out (`compose_observations`) and raises a warning
    naming its role (`_read_component`), as a single answer's preview read turns a failed
    read into an omission (`observations.fetch`). A component whose answer stands on less
    than a later request may read (`RegionResult.degraded`) notes a degraded read. Any other
    error of a read propagates and cancels the others."""
    # A Spec keys its groups by the role keys a resubmit posts them under.
    groups = cast("Mapping[EntityRoleKey, EntityGroup] | None", entity_groups)
    results = await _together(
        _read_component(item, groups, reads=reads, semaphore=semaphore)
        for item in served
        if item.preview_years
    )
    return _composed(served, results)


type _ComponentPreview = tuple[SpecObservations | None, tuple[Warning, ...]]
"""One component's preview, None where its read was lost, and the warnings it raised."""


def _composed(
    served: Sequence[ServedComponent], results: Sequence[_ComponentPreview]
) -> tuple[SpecObservations, tuple[Warning, ...]]:
    """The preview composed from `results`, those of each of `served` previewing a year, in
    order, and their warnings."""
    read = iter(results)
    previews = [next(read)[0] if item.preview_years else None for item in served]
    composed = compose_observations(served, previews)
    return composed, tuple(warning for _, raised in results for warning in raised)


async def _together[T](reads: Iterable[Coroutine[object, object, T]]) -> list[T]:
    """The results of `reads`, run together, in order. An error of one, or cancelling the
    caller, cancels every one still running."""
    tasks = [asyncio.create_task(read) for read in reads]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()


async def _read_component(
    item: ServedComponent,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
) -> _ComponentPreview:
    """The preview `item`'s component answer embeds and its preview warnings
    (`_resubmit_preview`), elected under the identity and read in the years
    `component_preview` names, or None and a warning naming the component's role when its
    read was lost (`_missing`)."""
    document, years = component_preview(item)
    read = await _resubmit_preview(
        BaseIdentity.model_validate(document),
        groups,
        reads=reads,
        semaphore=semaphore,
        about=f"component {item.component.role}",
        populations=item.component.populations,
        years=years,
    )
    if isinstance(read, _LostRead):
        return None, (_missing(item, read),)
    return read


@dataclass(frozen=True, slots=True)
class ComponentPlans:
    """What a composite's components' read plans settle with no preview read
    (`read_composite_plans`): whether the composite serves a continuation, None where no plan
    serves one and some resolve states none, the excluded runs the plans state, each
    component's runs as its answer states them (`ResolvedSpec.coverage.held_back`), and what
    the preview of each component previewing a year reads, None where its resolve was lost or
    where the caller names no read for a component taking the answer's plan."""

    continued: bool | None
    runs: tuple[HeldRun, ...]
    previews: tuple[PreviewRead | None, ...]


async def read_composite_plans(
    *,
    served: Sequence[ServedComponent],
    resolved: ResolvedSpec,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
    answer_read: PreviewRead | None = None,
) -> ComponentPlans:
    """What the read plans of the composite whose components are `served` and whose answer
    states `resolved` settle, with no preview read (`ComponentPlans`).

    A component previewing a year (`ServedComponent.preview_years`) whose preview resolves
    the table the answer read states the continuation the answer's plan serves in those
    years (`ResolvedSpec.component_continued`) and the runs that plan states
    (`ResolvedSpec.component_held_back`). Each other one resolves its read plan as its
    preview's resolve elects it (`_component_plan`), so its runs are those of the facets its
    election dispatches, as a mint of the component states them. The composite serves a
    continuation when any plan narrowed to its component's years does
    (`read_plan.serves_continuation`), none when every plan serves none, and states nothing
    (None) when no plan serves one and a component's resolve states none, as
    `compose_observations` settles it from the reads. A resolve that was lost marks the
    answer degraded, so no cache stores it. A resolve that refused the identity or answered
    no definite Spec states no claim and no run and leaves the answer cacheable
    (`_component_plan`). `answer_read` is what the preview of a component taking the
    answer's plan reads, which only a caller reading `ComponentPlans.previews` names.

    The resolves run together; each uses a permit from `semaphore` when one is given, and
    read no row. Cancelling the caller cancels every resolve still running."""
    groups = cast("Mapping[EntityRoleKey, EntityGroup] | None", resolved.entity_groups)
    previewing = [item for item in served if item.preview_years]
    stated, resolving = await _stated_plans(previewing, resolved, answer_read)
    settled = await _together(
        _component_plan(item, groups, reads=reads, semaphore=semaphore) for item in resolving
    )
    return _settled_plans([*stated, *settled])


async def read_composite_preview_and_plans(
    *,
    served: Sequence[ServedComponent],
    resolved: ResolvedSpec,
    reads: ComponentReads,
    plans_semaphore: asyncio.Semaphore | None,
    preview_semaphore: asyncio.Semaphore | None,
) -> tuple[SpecObservations, tuple[Warning, ...], ComponentPlans]:
    """The composed preview and its warnings, as `read_composite_preview` reads them, and what
    the components' plans settle, as `read_composite_plans` states them, from one resolve per
    component under `preview_semaphore`. A component whose read is lost resolves its plan
    with no preview, under `plans_semaphore` (`_component_plan`), logged under the
    component's spec_id (`_log_plans`). One whose read crossed the deadline has no time left
    for that, so the answer lacks its runs."""
    groups = cast("Mapping[EntityRoleKey, EntityGroup] | None", resolved.entity_groups)
    previewing = [item for item in served if item.preview_years]
    stated, resolving = await _stated_plans(previewing, resolved, None)
    unstated = {id(item) for item in resolving}

    async def one(item: ServedComponent) -> tuple[_ComponentPreview, _PlanFacts | None]:
        document, years = component_preview(item)
        region = await _resubmit(
            BaseIdentity.model_validate(document),
            groups,
            reads=reads,
            semaphore=preview_semaphore,
            about=f"component {item.component.role}",
            populations=item.component.populations,
            years=years,
            observations=True,
        )
        read = _embedded_preview(region, years)
        preview = (None, (_missing(item, read),)) if isinstance(read, _LostRead) else read
        if id(item) not in unstated:
            return preview, None
        if isinstance(region, _LostRead):
            started = now_ms()
            plan = await _component_plan(item, groups, reads=reads, semaphore=plans_semaphore)
            _log_plans(started, spec_id=component_spec_id(item))
            return preview, plan
        return preview, _plan_facts(region)

    results = await _together(one(item) for item in previewing)
    observations, raised = _composed(served, [preview for preview, _ in results])
    plans = _settled_plans([*stated, *(facts for _, facts in results if facts is not None)])
    return observations, raised, plans


@dataclass(frozen=True, slots=True)
class _PlanFacts:
    """One component plan's continuation, the held-back runs its answer states, and what its
    preview reads, None where its resolve was lost."""

    continued: bool | None
    held: tuple[HeldBack, ...]
    preview: PreviewRead | None


def _plan_facts(region: RegionResult) -> _PlanFacts:
    """The facts of the plan `region`, a component's definite answer, was built from."""
    resolved = region.spec.resolved
    return _PlanFacts(
        continued=resolved.continued,
        held=tuple(resolved.coverage.held_back or ()),
        preview=region.preview_read,
    )


def _settled_plans(facts: Sequence[_PlanFacts]) -> ComponentPlans:
    """What the plans of a composite's components, whose `facts` these are, settle."""
    continuations = [one.continued for one in facts]
    return ComponentPlans(
        continued=(
            True
            if any(continuations)
            else False
            if all(one is False for one in continuations)
            else None
        ),
        runs=merged_runs(_run_of(held) for one in facts for held in one.held),
        previews=tuple(one.preview for one in facts),
    )


async def _stated_plans(
    previewing: Sequence[ServedComponent],
    resolved: ResolvedSpec,
    answer_read: PreviewRead | None,
) -> tuple[list[_PlanFacts], Sequence[ServedComponent]]:
    """`_held_plans`, off the event loop, since it hashes each component's identity."""
    if not resolved.states_component_continued:
        return [], previewing
    return await asyncio.to_thread(_held_plans, previewing, resolved, answer_read)


def _run_of(held: HeldBack) -> HeldRun:
    """The run `held` states, whatever window served it."""
    return HeldRun(
        kind=held.kind, source=held.source, start_year=held.start_year, end_year=held.end_year
    )


def _held_plans(
    previewing: Sequence[ServedComponent],
    resolved: ResolvedSpec,
    answer_read: PreviewRead | None,
) -> tuple[list[_PlanFacts], list[ServedComponent]]:
    """The continuation and the runs `resolved` states for each of `previewing` whose
    preview resolves the table the answer read (`ResolvedSpec.component_continued`,
    `ResolvedSpec.component_held_back`), and the others, which are resolved. Each stated one
    previews by `answer_read`."""
    stated: list[_PlanFacts] = []
    resolving: list[ServedComponent] = []
    for item in previewing:
        spec_id = component_spec_id(item)
        continued = resolved.component_continued(spec_id, item.preview_years)
        if continued is None:
            resolving.append(item)
        else:
            stated.append(
                _PlanFacts(
                    continued=continued,
                    held=resolved.component_held_back(spec_id) or (),
                    preview=answer_read,
                )
            )
    return stated, resolving


def component_facets(item: ServedComponent) -> dict[str, IdentityFacetBinding] | None:
    """The facet bindings the resolve of `item`'s component reads under
    (`_resolve_component`)."""
    document, _years = component_preview(item)
    return legacy_read_identity(BaseIdentity.model_validate(document)).facets


async def _component_plan(
    item: ServedComponent,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
) -> _PlanFacts:
    """Whether `item`'s component answer, resolved with no preview over the identity and
    years `component_preview` names (`_resubmit`), serves a continuation in those years
    (`ResolvedSpec.continued`), None when its resolve states none, and the excluded runs it
    states (`Coverage.held_back`), none when its resolve states none.

    A resolve lost to `degraded_reads.LOST_READ_ERRORS` is transient. `_resubmit` notes and
    logs it at WARNING, so the answer is degraded and no cache stores it and no INFO line
    repeats it. A resolve that refuses the
    identity (`EngineInputError`) or answers no definite Spec is deterministic, so it states
    no continuation and leaves the answer cacheable. Each of these is logged at INFO with the
    component's role, its spec_id and the cause, so a component whose resolve keeps
    refusing shows in the logs while its answers lose their modelled-value claims. Any other
    error is a code fault and propagates, as on the preview path."""
    document, years = component_preview(item)
    region = await _resubmit(
        BaseIdentity.model_validate(document),
        groups,
        reads=reads,
        semaphore=semaphore,
        about=f"component {item.component.role} plan",
        populations=item.component.populations,
        years=years,
        observations=False,
    )
    if isinstance(region, _LostRead):
        if not region.warned:
            logger.info(
                "composite continuation: component %s states none: %s",
                item.component.role,
                region.cause,
                extra={
                    JSON_FIELDS_ATTR: {
                        "component_role": item.component.role,
                        "component_spec_id": component_spec_id(item),
                        "continuation_cause": region.cause,
                    }
                },
            )
        return _PlanFacts(continued=None, held=(), preview=None)
    return _plan_facts(region)


@dataclass(frozen=True, slots=True)
class _LostRead:
    """A resubmit preview that read nothing, `timed_out` when the read crossed its deadline,
    with `cause` saying why. `warned` is set where `_resubmit` already logged the loss at
    WARNING."""

    timed_out: bool
    cause: str
    warned: bool = False

    def warning(self, message: str) -> Warning:
        """The warning stating `message` under `observations_timed_out` for a read that
        crossed its deadline, else `observations_probe_failed`."""
        if self.timed_out:
            return Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=message)
        return Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=message)

    def omission(self, message: str) -> tuple[SpecObservations, tuple[Warning, ...]]:
        """The preview omitted for the lost read, stating `message`, and its warning."""
        reason = OBSERVATIONS_TIMED_OUT if self.timed_out else OBSERVATIONS_PROBE_FAILED
        return omitted_observations(reason, message), (self.warning(message),)


async def _resubmit_preview(
    identity: BaseIdentity,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
    about: str,
    populations: Mapping[str, RolePopulation] | None = None,
    years: frozenset[int] | None = None,
) -> tuple[SpecObservations, tuple[Warning, ...]] | _LostRead:
    """The preview a resubmit of `identity` posting `groups` embeds (`_resubmit`) and the
    answer's warnings under `PREVIEW_WARNING_CODES`. The preview reads rows in `years`, its
    members elected under `identity`'s window (`EngineOptions.preview_years`), and in
    the years its read plan elected under where None. A preview read in `years`, a
    composite component's, states whether the answer serves a continuation in them
    (`SpecObservations.continued`), which the composite's Spec cannot state. An answer
    that embeds no preview is lost `observations_probe_failed`."""
    region = await _resubmit(
        identity,
        groups,
        reads=reads,
        semaphore=semaphore,
        about=about,
        populations=populations,
        years=years,
        observations=True,
    )
    return _embedded_preview(region, years)


def _embedded_preview(
    region: RegionResult | _LostRead, years: frozenset[int] | None
) -> tuple[SpecObservations, tuple[Warning, ...]] | _LostRead:
    """The preview `region`, an answer read in `years`, embeds and its preview warnings
    (`_resubmit_preview`)."""
    if isinstance(region, _LostRead):
        return region
    observations = region.spec.resolved.observations
    if observations is None:
        return _LostRead(timed_out=False, cause="embedded no preview")
    if years is not None:
        # The answer's Spec states the continuation its plan serves in `years` alone
        # (`spec_build.build_spec`'s `preview_years`), which the composite answer states.
        observations = observations.stating_continued(region.spec.resolved.continued)
    raised = tuple(warning for warning in region.warnings if warning.code in PREVIEW_WARNING_CODES)
    return observations, raised


async def _resubmit(
    identity: BaseIdentity,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
    about: str,
    populations: Mapping[str, RolePopulation] | None,
    years: frozenset[int] | None,
    observations: bool,
) -> RegionResult | _LostRead:
    """The definite answer a resubmit of `identity` posting `groups` resolves, built, keyed
    and read with `resolve_spec_resubmit` in a worker thread (`_resolve_component`) through
    `reads.catalogue` under `reads.options`, embedding its preview where `observations` is set and reading no row
    otherwise, using a permit from `semaphore` when one is given. Its Spec states the
    continuation its read plan serves in `years` (`EngineOptions.preview_years`) where set.
    A part memo hit reads nothing, and a miss stores the answer. Each role `populations`
    lists, the roles a component binds to a population (`ComponentIdentity.populations`),
    reads as open within it (`ResubmitIdentityPayload.populations`).

    A read lost to `degraded_reads.LOST_READ_ERRORS` is noted (`note_lost_read`, so a read cut
    by its enclosing budget is noted as cut and leaves the request unstorable), logged under
    `about`, and is lost `observations_timed_out` when it crossed the deadline
    (`READ_DEADLINE_ERRORS`), else `observations_probe_failed`. A
    resolve that refuses `identity` (`EngineInputError`) or answers no definite Spec is lost
    `observations_probe_failed`. An answer the response cache would not store
    (`is_region_storable` under the request catalogue's refused places), degraded or including
    a warning such as `members_absent_from_graph`, notes a degraded read
    (`note_degraded_read`), so no cache stores what it states. Any other error propagates."""
    options = dataclasses.replace(
        reads.options, include_observations=observations, preview_years=years
    )
    async with semaphore if semaphore is not None else nullcontext():
        try:
            # The worker thread copies this context, so the resolve reads through the
            # request's catalogue, which only `identity`'s pin narrows.
            # The composite's preview is built from its component's, so the component reads its
            # own whatever the composite's answer shows.
            with (
                bound_catalogue(reads.catalogue),
                answering(
                    replace(
                        answer_profile.current(),
                        unshown_left_out=answer_profile.current().unshown_left_out
                        and not observations,
                    )
                ),
            ):
                region, stored, key = await asyncio.to_thread(
                    _resolve_component,
                    identity,
                    groups,
                    populations=populations,
                    reads=reads,
                    options=options,
                )
        except EngineInputError:
            return _LostRead(timed_out=False, cause="refused its identity")
        except LOST_READ_ERRORS as exc:
            note_lost_read(f"resubmit preview: {about}", exc, beside=True)
            timed_out = isinstance(exc, READ_DEADLINE_ERRORS)
            logger.warning(
                "resubmit preview: %s spec_id=%s %s",
                about,
                identity_spec_id(identity),
                "crossed the request deadline" if timed_out else "failed",
                exc_info=True,
            )
            if timed_out:
                return _LostRead(timed_out=True, cause="read crossed its deadline", warned=True)
            return _LostRead(timed_out=False, cause="read failed", warned=True)
    if reads.memo is not None and key is not None and not stored:
        reads.memo.store(key, region)
    if not is_region_storable(region, refused_at_build=reads.catalogue.un_blocked_places):
        note_degraded_read(f"resubmit preview: {about}")
    if region.status != "definite":
        return _LostRead(timed_out=False, cause=f"answered {region.status}")
    return region


def _missing(item: ServedComponent, lost: _LostRead) -> Warning:
    """The warning that `item`'s component, whose read was `lost`, left its years out of the
    composite's preview, under the lost read's code."""
    return lost.warning(
        f"the composite's {item.component.role} component {lost.cause}; its years are missing "
        "from the preview."
    )


def _resolve_component(
    identity: BaseIdentity,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    populations: Mapping[str, RolePopulation] | None,
    reads: ComponentReads,
    options: EngineOptions,
) -> tuple[RegionResult, bool, str | None]:
    """The resubmit of `identity` posting `groups` (`_resubmit`): the active part memo's
    region for it, else a fresh resolve, whether the memo contains it, and its memo key, None
    without an active memo. It runs in a worker thread, so building and hashing the payload
    keeps off the event loop."""
    identity = legacy_read_identity(identity)
    payload = ResubmitIdentityPayload(
        identity=identity,
        entity_groups=None
        if groups is None
        else region_groups(groups, identity, index=get_index()),
        populations=dict(populations or {}),
    )
    memo = reads.memo if reads.memo is not None and reads.memo.active else None
    key = memo.key(payload, options) if memo is not None else None
    stored = memo.lookup(key) if memo is not None and key is not None else None
    if stored is not None:
        return stored, True, key
    region = resolve_spec_resubmit(
        identity_version=reads.identity_version,
        inp=payload,
        graph=reads.graph,
        sdmx=reads.sdmx,
        coverage=reads.coverage,
        options=options,
    )
    return region, False, key


@dataclass(frozen=True, slots=True, kw_only=True)
class CompositeRelaunch:
    """The relaunch closure of composite `spec`'s preview (`RegionResult.observations_relaunch`):
    called with a spec_id, it launches `read_composite_preview` as a request-owned task on the
    event loop, under the request semaphore. The task's result is one `ObservationsEvent`
    under that spec_id and the component reads' warnings, with `deflator_projected` for the
    composed preview, each keyed to it.

    It reads `spec`'s identity and entity groups alone, so an answer stored in the part memo
    builds it as a fresh resolve does. `served` has the components the answer was minted
    over (`composite_served`), so the preview filters by the years the answer states. With
    `served` None the preview reads `spec`'s components itself."""

    spec: Spec
    reads: ComponentReads
    served: Sequence[ServedComponent] | None = None

    def __call__(self, spec_id: str) -> asyncio.Task[_ObsProbeResult]:
        return create_owned_task(_preview_events(self, spec_id))

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
        """The composed preview and its warnings (`read_composite_preview`)."""
        return await read_composite_preview(
            served=await self.components(),
            entity_groups=self.spec.resolved.entity_groups,
            reads=self.reads,
            semaphore=semaphore,
        )

    async def plans(
        self, *, semaphore: asyncio.Semaphore | None, answer_read: PreviewRead | None
    ) -> ComponentPlans:
        """What the composite's components' read plans settle with no preview read
        (`read_composite_plans`)."""
        return await read_composite_plans(
            served=await self.components(),
            resolved=self.spec.resolved,
            reads=self.reads,
            semaphore=semaphore,
            answer_read=answer_read,
        )

    async def components(self) -> Sequence[ServedComponent]:
        """The composite's components: `served`, else those of `spec`'s identity."""
        if self.served is not None:
            return self.served
        return await asyncio.to_thread(
            composite_served, self.spec.definition.identity, reads=self.reads
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class IdentityPreview:
    """The relaunch closure of single-table `spec`'s preview (`RegionResult.observations_relaunch`),
    read as a resubmit of its identity and entity groups (`_resubmit_preview`). Called with a
    spec_id, it launches the read as a request-owned task on the event loop, under the
    request semaphore. The task's result is one `ObservationsEvent` under that spec_id and
    the read's warnings, with `deflator_projected` for the preview, each keyed to it, as
    `CompositeRelaunch` returns. A lost read previews its omission under the lost read's code
    and warns under it."""

    spec: Spec
    reads: ComponentReads

    def __call__(self, spec_id: str) -> asyncio.Task[_ObsProbeResult]:
        return create_owned_task(_preview_events(self, spec_id))

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
        """The preview a resubmit of the Spec's identity embeds and its warnings."""
        groups = cast(
            "Mapping[EntityRoleKey, EntityGroup] | None", self.spec.resolved.entity_groups
        )
        read = await _resubmit_preview(
            self.spec.definition.identity,
            groups,
            reads=self.reads,
            semaphore=semaphore,
            about="merged answer",
        )
        if not isinstance(read, _LostRead):
            return read
        return read.omission(f"the merged answer's preview {read.cause}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanPreview:
    """The relaunch closure of a single-table merged answer's preview
    (`RegionResult.observations_relaunch`): `preview`, what a read of the merged answer's
    read plan reads (`same_shape._merged_preview_read`), read as one answer's preview is
    (`dispatch.PreviewReader`) over `reads`, the request's clients, with no resolve. Called
    with a spec_id, it launches the read as a request-owned task on the event loop, under the
    request semaphore, with the result `IdentityPreview` returns. Warnings come from `fetch._build_observations`. For refused UN places, add
    `un_system_unavailable` with names from `variable_labels`. A read lost to
    `degraded_reads.LOST_READ_ERRORS` is noted and previews its omission under the lost read's
    code, as `IdentityPreview`'s does."""

    preview: PreviewRead
    reads: ComponentReads
    variable_labels: Mapping[str, str]

    def __call__(self, spec_id: str) -> asyncio.Task[_ObsProbeResult]:
        return create_owned_task(_preview_events(self, spec_id))

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
        """The preview the plan reads and its warnings, read in a worker thread with a
        permit of `semaphore` when one is given."""
        reads = self.reads
        reader = PreviewReader(
            read=self.preview,
            graph=reads.graph,
            sdmx=reads.sdmx,
            materialise_graph=reads.materialise_graph,
            materialise_sdmx=reads.materialise_sdmx,
            rate_cache=reads.rate_cache,
            deadline=reads.deadline,
            coverage=reads.coverage,
        )
        async with semaphore if semaphore is not None else nullcontext():
            try:
                # The worker thread copies this context, so the read goes through the
                # request's catalogue and records the UN places it is refused.
                with (
                    bound_catalogue(reads.catalogue),
                    recording_un_blocked_places() as un_blocked,
                ):
                    observations, warning = await asyncio.to_thread(reader.observations)
            except LOST_READ_ERRORS as exc:
                note_lost_read("merged preview", exc, beside=True)
                timed_out = isinstance(exc, READ_DEADLINE_ERRORS)
                logger.warning(
                    "merged preview: plan read %s",
                    "crossed the request deadline" if timed_out else "failed",
                    exc_info=True,
                )
                lost = _LostRead(
                    timed_out=timed_out,
                    cause="read crossed its deadline" if timed_out else "read failed",
                )
                return lost.omission(f"the merged answer's preview {lost.cause}.")
        refused = un_unavailable_warning(un_blocked, labels=self.variable_labels)
        return observations, tuple(w for w in (warning, refused) if w is not None)


def cut_merged_preview() -> tuple[SpecObservations, tuple[Warning, ...]]:
    """The preview of a merged answer whose read was cut at its deadline
    (`same_shape._read_merged_previews`): omitted `observations_timed_out`, with its warning."""
    return _LostRead(timed_out=True, cause="ran past its deadline").omission(
        "the merged answer's preview ran past its deadline."
    )


async def _preview_events(
    relaunch: CompositeRelaunch | IdentityPreview | PlanPreview, spec_id: str
) -> _ObsProbeResult:
    """The trailing preview `relaunch` reads, as one event under `spec_id` with its warnings
    keyed to it and `deflator_projected` for the preview. The event states whether the read
    swallowed a read (`ObservationsEvent.degraded`), which the task's record collects,
    since the request's resolutions have ended by the time it runs."""
    with recording_degraded_reads() as lost:
        observations, raised = await relaunch.read(semaphore=bounded_semaphore())
    warnings = _keyed(raised, spec_id)
    projected = _deflator_projected_warning(spec_id, observations)
    if projected is not None:
        warnings.append(projected)
    event = ObservationsEvent(
        spec_id=spec_id, observations=observations, headline=observations.headline
    )
    return (event.stating_degraded(lost.degraded),), tuple(warnings)


async def with_composite_observations(
    region: RegionResult, *, semaphore: asyncio.Semaphore | None
) -> RegionResult:
    """`region`, a composite answer, embedding the preview its relaunch closure reads
    (`CompositeRelaunch.read`) as a buffered answer embeds one
    (`dispatch._attach_observations`), with the component reads' warnings keyed to its
    spec_id and its relaunch closure dropped. A read the preview swallowed
    (`note_degraded_read`) marks it `degraded`, so no cache stores it. The read is timed as
    the `composite_preview` step."""
    started = now_ms()
    relaunch = region.observations_relaunch
    assert isinstance(relaunch, CompositeRelaunch)
    with recording_degraded_reads() as lost:
        observations, raised = await relaunch.read(semaphore=semaphore)
    return _embedding(region, observations, raised, degraded=lost.degraded, started=started)


def _embedding(
    region: RegionResult,
    observations: SpecObservations,
    raised: Sequence[Warning],
    *,
    degraded: bool,
    started: int,
) -> RegionResult:
    """`region`, a composite answer, embedding the composed preview `observations`, whose
    reads began at `started`, raised `raised` and are `degraded` where one swallowed a read
    (`with_composite_observations`)."""
    spec = region.spec
    warnings = list(region.warnings)
    warnings.extend(warning for warning in _keyed(raised, spec.spec_id) if warning not in warnings)
    spec = _attach_observations(spec, (observations, None), warnings)
    return dataclasses.replace(
        region,
        specs=(spec, *region.specs[1:]),
        warnings=tuple(warnings),
        degraded=region.degraded or degraded,
        observations_relaunch=None,
        timing_by_step={**region.timing_by_step, "composite_preview": now_ms() - started},
    )


async def with_composite_plans(
    region: RegionResult, *, semaphore: asyncio.Semaphore | None, continuation: bool
) -> RegionResult:
    """`region`, a composite answer, stating the excluded runs its components include
    (`Coverage.held_back`) and, with `continuation`, whether it serves a continuation
    (`ResolvedSpec.continued`), as its components' read plans settle them
    (`CompositeRelaunch.plans`): the answer's plan for a component whose preview
    resolves the read the answer made, a resolve with no preview for each other one. The
    runs are merged per kind and source as the mint of the composite merges its components'
    runs (`dfo_data_tools.materialise.run.composite.compose_components`), each served as the composite's window
    serves it (`held_back.window_held_back`). Its relaunch closure is kept, so a streamed or
    embedded preview reads after it and every path states the same runs. A path reading a
    preview passes no `continuation`, since the preview's reads state it
    (`SpecObservations.continued`), streamed in the late departures. A composite whose
    plans settle nothing states none. A resolve that was lost or swallowed a read
    (`note_degraded_read`) marks it `degraded`, so no cache stores it.

    The resolves are timed as the `composite_plans` step and logged at INFO with
    `composite_plans_ms`, the time they add before a streamed answer's `response` event."""
    read, plans = await _with_plans_read(region, semaphore=semaphore, started=now_ms())
    return _stating_plans(read, plans, continuation=continuation)


def _log_plans(started: int, *, spec_id: str) -> int:
    """The milliseconds since `started` the plans of the answer `spec_id` took to settle,
    logged at INFO as `composite_plans_ms`."""
    elapsed = now_ms() - started
    logger.info(
        "composite plans: settled in %d ms",
        elapsed,
        extra={JSON_FIELDS_ATTR: {"spec_id": spec_id, "composite_plans_ms": elapsed}},
    )
    return elapsed


async def _with_plans_read(
    region: RegionResult,
    *,
    semaphore: asyncio.Semaphore | None,
    started: int,
    answer_read: PreviewRead | None = None,
) -> tuple[RegionResult, ComponentPlans]:
    """`region`, a composite answer, and its components' plans (`with_composite_plans`). The
    region states nothing of the plans yet. It is marked `degraded` where a plan's resolve was
    lost, and its timings include the plans' time from `started`. A component taking the
    answer's plan previews by `answer_read`."""
    relaunch = region.observations_relaunch
    assert isinstance(relaunch, CompositeRelaunch)
    with recording_degraded_reads() as lost:
        plans = await relaunch.plans(semaphore=semaphore, answer_read=answer_read)
    elapsed = _log_plans(started, spec_id=region.spec.spec_id)
    read = dataclasses.replace(
        region,
        degraded=region.degraded or lost.degraded,
        timing_by_step={**region.timing_by_step, "composite_plans": elapsed},
    )
    return read, plans


def _stating_plans(
    region: RegionResult, plans: ComponentPlans, *, continuation: bool
) -> RegionResult:
    """`region`, a composite answer, stating the excluded runs of `plans` and, with
    `continuation`, whether they serve one (`with_composite_plans`)."""
    relaunch = region.observations_relaunch
    assert isinstance(relaunch, CompositeRelaunch)
    spec = region.spec
    resolved = spec.resolved
    if continuation:
        resolved = resolved.stating_continued(plans.continued is True)
    with bound_catalogue(relaunch.reads.catalogue):
        stated = window_held_back(spec.definition.identity.requested_window, plans.runs)
    if stated:
        resolved = resolved.model_copy(
            update={"coverage": resolved.coverage.model_copy(update={"held_back": stated})}
        )
    spec = spec.model_copy(update={"resolved": resolved})
    return dataclasses.replace(region, specs=(spec, *region.specs[1:]))


async def _with_shown_preview(
    region: RegionResult,
    *,
    plans_semaphore: asyncio.Semaphore | None,
    preview_semaphore: asyncio.Semaphore | None,
) -> RegionResult:
    """`region`, a buffered composite answer that leaves the unshown out, stating what its
    components' plans settle and embedding its preview only where the part shows it or states
    something from it.

    One certain to read it (`unshown_reads.composite_reads_early`) resolves each component
    once (`read_composite_preview_and_plans`), timed as the `composite_preview` step. Any
    other settles its plans (`_with_plans_read`), then reads the preview where one of them
    asks for it (`unshown_reads.shows_composite_preview`) and otherwise states the
    continuation the plans serve and drops its closure. The step read first, the preview or
    the plans, is timed with the read of the components before it."""
    started = now_ms()
    relaunch = region.observations_relaunch
    assert isinstance(relaunch, CompositeRelaunch)
    served = await relaunch.components()
    relaunch = replace(relaunch, served=served)
    region = replace(region, observations_relaunch=relaunch)
    # Reading a version 2 identity's bindings is CPU work, kept off the event loop.
    facets = await asyncio.to_thread(
        lambda: [component_facets(item) for item in served if item.preview_years]
    )
    if composite_reads_early(region.spec, facets):
        with recording_degraded_reads() as lost:
            observations, raised, plans = await read_composite_preview_and_plans(
                served=served,
                resolved=relaunch.spec.resolved,
                reads=relaunch.reads,
                plans_semaphore=plans_semaphore,
                preview_semaphore=preview_semaphore,
            )
        stated = _stating_plans(region, plans, continuation=False)
        return _embedding(stated, observations, raised, degraded=lost.degraded, started=started)
    # No component of a composite left undecided filters its facets (`composite_reads_early`).
    answer_read = region.preview_read and replace(region.preview_read, facet_filter=None)
    read, plans = await _with_plans_read(
        region, semaphore=plans_semaphore, started=started, answer_read=answer_read
    )
    if shows_composite_preview(plans.previews):
        stated = _stating_plans(read, plans, continuation=False)
        return await with_composite_observations(stated, semaphore=preview_semaphore)
    return replace(_stating_plans(read, plans, continuation=True), observations_relaunch=None)


async def settled_composite(
    region: RegionResult,
    *,
    stream: bool,
    embed: bool,
    plans_semaphore: asyncio.Semaphore | None,
    preview_semaphore: asyncio.Semaphore | None,
) -> RegionResult:
    """`region`, a composite answer, with its component plans' runs settled
    (`with_composite_plans`, under `plans_semaphore`), then: with `stream`, including its
    relaunch closure for the caller to launch after the `response` event; with `embed`,
    embedding the preview read inline under `preview_semaphore`
    (`with_composite_observations`), except that an answer leaving the unshown out embeds
    only a preview it shows or states something from (`_with_shown_preview`). Else with its
    closure dropped. Every door that answers a composite branches here, so each path states
    the runs the plans state."""
    if embed and not stream and answer_profile.current().unshown_left_out:
        return await _with_shown_preview(
            region, plans_semaphore=plans_semaphore, preview_semaphore=preview_semaphore
        )
    settled = await with_composite_plans(
        region, semaphore=plans_semaphore, continuation=not (stream or embed)
    )
    if stream:
        return settled
    if embed:
        return await with_composite_observations(settled, semaphore=preview_semaphore)
    return dataclasses.replace(settled, observations_relaunch=None)


def _keyed(warnings: Sequence[Warning], spec_id: str) -> list[Warning]:
    """`warnings` keyed to `spec_id`, each once."""
    keyed: list[Warning] = []
    for warning in warnings:
        restated = warning.model_copy(update={"spec_id": spec_id})
        if restated not in keyed:
            keyed.append(restated)
    return keyed
