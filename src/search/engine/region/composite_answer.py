"""The observation preview of a composite answer, read per component as the Datasets mint reads it.

The table the answer's read resolved previews nothing of the composite. Each component identity
resolves narrowed to its pin alone, whatever source scope the part had, and the previews are
composed under the composite's rules. The excluded runs are settled from the component read plans
before any preview is read, so every path states the same runs. A same-shape merged answer previews
its merged identity through the same types, so all reads elect, cap and fail alike.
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
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.observations.dispatch import (
    PreviewRead,
    PreviewReader,
    _attach_observations,
)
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
"""Warning codes of a component's preview read that the composite's preview includes."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentReads:
    """What every resubmit preview of a request reads with. `catalogue` is the one before any part
    narrows it, so a component's pin is its only scope.
    """

    identity_version: IdentityVersion
    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    coverage: CoverageSnapshot
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    catalogue: Catalogue

    @property
    def options(self) -> EngineOptions:
        return EngineOptions(
            include_observations=True,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            rate_cache=self.rate_cache,
            deadline=self.deadline,
        )


def composite_served(identity: BaseIdentity, *, reads: ComponentReads) -> list[ServedComponent]:
    """Each component of the composite with the years it serves, outside any source scope on the
    part.
    """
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
    """The composite's preview composed from one read per component that serves a year, with their
    preview warnings.

    A lost read leaves its years out and warns. Any other error propagates and cancels the rest.
    """
    groups = cast("Mapping[EntityRoleKey, EntityGroup] | None", entity_groups)
    results = await _together(
        _read_component(item, groups, reads=reads, semaphore=semaphore)
        for item in served
        if item.preview_years
    )
    return _composed(served, results)


type _ComponentPreview = tuple[SpecObservations | None, tuple[Warning, ...]]
"""One component's preview, None where its read was lost, and its warnings."""


def _composed(
    served: Sequence[ServedComponent], results: Sequence[_ComponentPreview]
) -> tuple[SpecObservations, tuple[Warning, ...]]:
    read = iter(results)
    previews = [next(read)[0] if item.preview_years else None for item in served]
    composed = compose_observations(served, previews)
    return composed, tuple(warning for _, raised in results for warning in raised)


async def _together[T](reads: Iterable[Coroutine[object, object, T]]) -> list[T]:
    """Run `reads` together. An error or cancellation cancels every one still running."""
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
    document, years = component_preview(item)
    read = await _definition_preview(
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
    """What a composite's component read plans settle with no preview read. `previews` is None for a
    component whose resolve was lost or where the caller names no read.
    """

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
    """What the component read plans settle, with no preview read.

    A component resolving the table the answer read takes the answer's plan, and each other resolves
    its plan and reads no row. A lost resolve marks the answer degraded. A refused one states no
    claim and leaves it cacheable.
    """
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
    """The composed preview and what the component plans settle, from one resolve per component. A
    component whose read crossed the deadline has no time left to resolve its plan, so the answer
    lacks its runs.
    """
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
    continued: bool | None
    held: tuple[HeldBack, ...]
    preview: PreviewRead | None


def _plan_facts(region: RegionResult) -> _PlanFacts:
    resolved = region.spec.resolved
    return _PlanFacts(
        continued=resolved.continued,
        held=tuple(resolved.coverage.held_back or ()),
        preview=region.preview_read,
    )


def _settled_plans(facts: Sequence[_PlanFacts]) -> ComponentPlans:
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
    """Off the event loop, since it hashes each component's identity."""
    if not resolved.states_component_continued:
        return [], previewing
    return await asyncio.to_thread(_held_plans, previewing, resolved, answer_read)


def _run_of(held: HeldBack) -> HeldRun:
    return HeldRun(
        kind=held.kind, source=held.source, start_year=held.start_year, end_year=held.end_year
    )


def _held_plans(
    previewing: Sequence[ServedComponent],
    resolved: ResolvedSpec,
    answer_read: PreviewRead | None,
) -> tuple[list[_PlanFacts], list[ServedComponent]]:
    """The plan facts the answer states for components that resolve its table, and the components
    still to resolve.
    """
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
    document, _years = component_preview(item)
    return legacy_read_identity(BaseIdentity.model_validate(document)).facets


async def _component_plan(
    item: ServedComponent,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
) -> _PlanFacts:
    """Whether `item`'s component serves a continuation and the excluded runs it states, from a
    resolve with no preview.

    A lost resolve is noted, so no cache stores the answer. A refused one is deterministic and
    leaves it cacheable, and is logged at INFO so a component that keeps refusing shows. Any other
    error propagates.
    """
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
    """A resubmit preview that read nothing. `warned` is set where the loss is already logged at
    WARNING.
    """

    timed_out: bool
    cause: str
    warned: bool = False

    def warning(self, message: str) -> Warning:
        if self.timed_out:
            return Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=message)
        return Warning(code=OBSERVATIONS_PROBE_FAILED, severity="warn", message=message)

    def omission(self, message: str) -> tuple[SpecObservations, tuple[Warning, ...]]:
        reason = OBSERVATIONS_TIMED_OUT if self.timed_out else OBSERVATIONS_PROBE_FAILED
        return omitted_observations(reason, message), (self.warning(message),)


async def _definition_preview(
    identity: BaseIdentity,
    groups: Mapping[EntityRoleKey, EntityGroup] | None,
    *,
    reads: ComponentReads,
    semaphore: asyncio.Semaphore | None,
    about: str,
    populations: Mapping[str, RolePopulation] | None = None,
    years: frozenset[int] | None = None,
) -> tuple[SpecObservations, tuple[Warning, ...]] | _LostRead:
    """The preview a resubmit of `identity` embeds and its preview warnings. Rows are read in
    `years`, else in the years the read plan elected.
    """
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
    if isinstance(region, _LostRead):
        return region
    observations = region.spec.resolved.observations
    if observations is None:
        return _LostRead(timed_out=False, cause="embedded no preview")
    if years is not None:
        # The answer's Spec states the continuation its plan serves in `years` alone, which the
        # composite states.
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
    """The definite answer a resubmit of `identity` resolves, in a worker thread.

    A lost read is noted and returned as `_LostRead`, as is a refused or indefinite resolve. An
    answer the response cache would not store notes a degraded read. Other errors propagate.
    """
    options = dataclasses.replace(
        reads.options, include_observations=observations, preview_years=years
    )
    async with semaphore if semaphore is not None else nullcontext():
        try:
            # The worker thread copies this context, so the resolve reads through the request's
            # catalogue. The composite's preview is built from its components', so each reads its
            # preview whatever the answer shows.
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
                region = await asyncio.to_thread(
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
    if not is_region_storable(region, refused_at_build=reads.catalogue.un_blocked_places):
        note_degraded_read(f"resubmit preview: {about}")
    if region.status != "definite":
        return _LostRead(timed_out=False, cause=f"answered {region.status}")
    return region


def _missing(item: ServedComponent, lost: _LostRead) -> Warning:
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
) -> RegionResult:
    """Runs in a worker thread, so building the payload stays off the event loop."""
    identity = legacy_read_identity(identity)
    payload = DefinitionPayload(
        identity=identity,
        entity_groups=None
        if groups is None
        else region_groups(groups, identity, index=get_index()),
        populations=dict(populations or {}),
    )
    return resolve_definition(
        identity_version=reads.identity_version,
        inp=payload,
        graph=reads.graph,
        sdmx=reads.sdmx,
        coverage=reads.coverage,
        options=options,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CompositePreview:
    """A composite's preview still to be read, over `served`, the components the answer was minted
    over, else read from the Spec.
    """

    spec: Spec
    reads: ComponentReads
    served: Sequence[ServedComponent] | None = None

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
        return await read_composite_preview(
            served=await self.components(),
            entity_groups=self.spec.resolved.entity_groups,
            reads=self.reads,
            semaphore=semaphore,
        )

    async def plans(
        self, *, semaphore: asyncio.Semaphore | None, answer_read: PreviewRead | None
    ) -> ComponentPlans:
        return await read_composite_plans(
            served=await self.components(),
            resolved=self.spec.resolved,
            reads=self.reads,
            semaphore=semaphore,
            answer_read=answer_read,
        )

    async def components(self) -> Sequence[ServedComponent]:
        if self.served is not None:
            return self.served
        return await asyncio.to_thread(
            composite_served, self.spec.definition.identity, reads=self.reads
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class IdentityPreview:
    """A single-table Spec's preview still to be read as a resubmit of its identity and entity
    groups.
    """

    spec: Spec
    reads: ComponentReads

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
        groups = cast(
            "Mapping[EntityRoleKey, EntityGroup] | None", self.spec.resolved.entity_groups
        )
        read = await _definition_preview(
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
    """A single-table merged answer's preview still to be read from its rebuilt read plan, with no
    resolve.
    """

    preview: PreviewRead
    reads: ComponentReads
    variable_labels: Mapping[str, str]

    async def read(
        self, *, semaphore: asyncio.Semaphore | None
    ) -> tuple[SpecObservations, tuple[Warning, ...]]:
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
                # The worker thread copies this context, so the read uses the request's catalogue
                # and records refused UN places.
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


type PendingPreview = CompositePreview | IdentityPreview | PlanPreview


def cut_merged_preview() -> tuple[SpecObservations, tuple[Warning, ...]]:
    """The preview of a merged answer whose read was cut at its deadline."""
    return _LostRead(timed_out=True, cause="ran past its deadline").omission(
        "the merged answer's preview ran past its deadline."
    )


async def with_composite_observations(
    region: RegionResult, *, semaphore: asyncio.Semaphore | None
) -> RegionResult:
    """`region` embedding its pending preview. A swallowed read marks it `degraded`, so no cache
    stores it.
    """
    started = now_ms()
    pending = region.pending_preview
    assert isinstance(pending, CompositePreview)
    with recording_degraded_reads() as lost:
        observations, raised = await pending.read(semaphore=semaphore)
    return _embedding(region, observations, raised, degraded=lost.degraded, started=started)


def _embedding(
    region: RegionResult,
    observations: SpecObservations,
    raised: Sequence[Warning],
    *,
    degraded: bool,
    started: int,
) -> RegionResult:
    spec = region.spec
    warnings = list(region.warnings)
    warnings.extend(warning for warning in _keyed(raised, spec.spec_id) if warning not in warnings)
    spec = _attach_observations(spec, (observations, None), warnings)
    return dataclasses.replace(
        region,
        specs=(spec, *region.specs[1:]),
        warnings=tuple(warnings),
        degraded=region.degraded or degraded,
        pending_preview=None,
        timing_by_step={**region.timing_by_step, "composite_preview": now_ms() - started},
    )


async def with_composite_plans(
    region: RegionResult, *, semaphore: asyncio.Semaphore | None, continuation: bool
) -> RegionResult:
    """`region` stating the excluded runs its components include and, with `continuation`, whether
    it serves one.

    The pending preview is kept. A path that reads a preview passes no `continuation`, since the
    preview's reads state it. A lost or swallowed resolve marks it `degraded`.
    """
    read, plans = await _with_plans_read(region, semaphore=semaphore, started=now_ms())
    return _stating_plans(read, plans, continuation=continuation)


def _log_plans(started: int, *, spec_id: str) -> int:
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
    """`region` and its component plans, marked `degraded` where a plan's resolve was lost."""
    pending = region.pending_preview
    assert isinstance(pending, CompositePreview)
    with recording_degraded_reads() as lost:
        plans = await pending.plans(semaphore=semaphore, answer_read=answer_read)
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
    pending = region.pending_preview
    assert isinstance(pending, CompositePreview)
    spec = region.spec
    resolved = spec.resolved
    if continuation:
        resolved = resolved.stating_continued(plans.continued is True)
    with bound_catalogue(pending.reads.catalogue):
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
    """`region`, which leaves the unshown out, with its preview embedded only where the part shows
    it or states something from it.
    """
    started = now_ms()
    pending = region.pending_preview
    assert isinstance(pending, CompositePreview)
    served = await pending.components()
    pending = replace(pending, served=served)
    region = replace(region, pending_preview=pending)
    # Reading a version 2 identity's bindings is CPU work.
    facets = await asyncio.to_thread(
        lambda: [component_facets(item) for item in served if item.preview_years]
    )
    if composite_reads_early(region.spec, facets):
        with recording_degraded_reads() as lost:
            observations, raised, plans = await read_composite_preview_and_plans(
                served=served,
                resolved=pending.spec.resolved,
                reads=pending.reads,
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
    return replace(_stating_plans(read, plans, continuation=True), pending_preview=None)


async def settled_composite(
    region: RegionResult,
    *,
    embed: bool,
    plans_semaphore: asyncio.Semaphore | None,
    preview_semaphore: asyncio.Semaphore | None,
) -> RegionResult:
    """`region` with its component plan runs settled and, with `embed`, its preview embedded. Every
    door that answers a composite goes through here.
    """
    if embed and answer_profile.current().unshown_left_out:
        return await _with_shown_preview(
            region, plans_semaphore=plans_semaphore, preview_semaphore=preview_semaphore
        )
    settled = await with_composite_plans(region, semaphore=plans_semaphore, continuation=not embed)
    if embed:
        return await with_composite_observations(settled, semaphore=preview_semaphore)
    return dataclasses.replace(settled, pending_preview=None)


def _keyed(warnings: Sequence[Warning], spec_id: str) -> list[Warning]:
    keyed: list[Warning] = []
    for warning in warnings:
        restated = warning.model_copy(update={"spec_id": spec_id})
        if restated not in keyed:
            keyed.append(restated)
    return keyed
