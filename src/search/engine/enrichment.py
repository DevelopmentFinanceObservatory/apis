"""Stream trailing enrichment and reconcile its tasks after region collapse.

A streamed definite part ships before its observations are read, so when the read changes
its departures, its complete list (`late_departures`) travels on `done` beside the trailing
warnings. A folded part shares its representative's Spec and read, but its list is rebuilt
from its inputs, so each part's late list follows the rules its buffered list did.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_TIMED_OUT,
    OPTION_COVERAGE_TIMED_OUT,
)
from dfo_apis.search.models.response import DefinitePart, Resolution
from dfo_apis.search.models.spec.observations import omitted_observations
from dfo_apis.search.models.spec.options import FacetOptions
from dfo_apis.search.models.spec.spec_id import held_offers, note_offers
from dfo_apis.search.retrieval.units.departures import NO_ENTITY_WORDS, surviving_facts
from dfo_apis.search.runtime.budgets.deadline import await_read
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.assemble import closest_shown, definite_departures
from search.engine.conjoin import BINDING_FOLDED
from search.engine.events import (
    Event,
    FacetOptionsEvent,
    LateDepartures,
    ObservationsEvent,
    PartSources,
    PlaceOptionsEvent,
    SlotOptionsEvent,
)
from search.engine.region.probe_results import (
    _ObsProbeResult,
    _OptionProbeResult,
)
from search.engine.region.result import (
    RegionResult,
)
from search.engine.region.scope import stated_menus
from search.engine.region.un_system import refused_places, refused_places_fact
from search.engine.sources.wire import SOURCES_STEP, part_readings, sources_of

logger = logging.getLogger(__name__)

PLACE_OPTIONS_BUDGET_S: float = 1.0
"""Maximum time to await place-options work after trailing streaming starts.

The budget is independent of the request deadline. Cold population-memo reads take
2.6 to 5.3 s (3.5 s in a delayed-reader test). Warm reads take about 0.12 s against
the 0.5 s `/options` target. At 1.0 s, a task still running is cancelled and its results
dropped silently. A task that has finished is sent, however late the stream gets to it. Running executor work continues to fill the memo and the options
cache. Later stages are skipped. Clients can fetch options on demand if this event does
not arrive. A response cache hit streams place options under the same budget
(`stream_place_options`), since its bundle holds none.
"""


def _place_options_task_kind_deadlines(
    regions: Sequence[RegionResult],
    *,
    deadline: float,
    place_options_budget_s: float,
) -> tuple[dict[asyncio.Task, str], dict[asyncio.Task, float]]:
    """Map place-options tasks to the earlier of the request deadline and local budget."""
    own_deadline = min(deadline, time.monotonic() + place_options_budget_s)
    kind: dict[asyncio.Task, str] = {}
    task_deadline: dict[asyncio.Task, float] = {}
    for task in (r.place_options_task for r in regions if r.place_options_task is not None):
        kind[task] = "place_options"
        task_deadline[task] = own_deadline
    return kind, task_deadline


def _launch_trailing_tasks(
    region: RegionResult,
    *,
    launch_slot_options: bool,
    launch_observations: bool,
) -> RegionResult:
    """Launch available trailing tasks on the event loop, preserving live handles.

    Resubmit regions defer task creation because resolution runs in a worker
    thread. Parsed regions may include live tasks. Reuse their handles and launch
    only missing tasks. Place-options use the slot-options coverage gate.
    """
    if (
        launch_slot_options
        and region.slot_options_relaunch is not None
        and region.slot_options_task is None
    ):
        region = dataclasses.replace(
            region,
            slot_options_task=region.slot_options_relaunch(
                region.spec.spec_id, region.spec.resolved.slot_options, region.facet_probe
            ),
        )
    if (
        launch_slot_options
        and region.place_options_relaunch is not None
        and region.place_options_task is None
    ):
        region = dataclasses.replace(
            region,
            place_options_task=region.place_options_relaunch(region.spec),
        )
    if (
        launch_observations
        and region.observations_relaunch is not None
        and region.observations_task is None
    ):
        region = dataclasses.replace(
            region,
            observations_task=region.observations_relaunch(region.spec.spec_id),
        )
    return region


async def _stream_slot_options(
    regions: list[RegionResult],
    *,
    identity_version: IdentityVersion,
    deadline: float,
    warnings_out: list[Warning],
    late_departures_out: list[LateDepartures],
    incomplete_out: list[str],
    response: Resolution | None,
    answered: Sequence[RegionResult],
    place_options_budget_s: float = PLACE_OPTIONS_BUDGET_S,
    coverage: CoverageSnapshot | None = None,
) -> AsyncGenerator[Event]:
    """Stream trailing enrichment events as slot, observation, or place tasks finish.

    Slot and observation tasks share the request's monotonic deadline. Place tasks
    use the earlier of that deadline and `place_options_budget_s`. Tasks still running
    at their deadline are cancelled and stop blocking siblings. A finished task is read
    whatever the clock says. Slot and observation timeouts add warnings, while
    place timeouts drop without one. The request's `done.timed_out` still reflects
    only the primary fan-out.

    Every slot-options or observations task whose result did not reach the stream in full,
    through a timeout or a graph failure, or whose preview swallowed a read
    (`ObservationsEvent.degraded`), appends its kind to `incomplete_out`. The caller
    reports it to the response cache, which then stores no bundle. A place-options task
    appends nothing, since the bundle has no place options. The list stays inside the
    process.

    The `finally` cancels and awaits unfinished tasks, including on client disconnect.
    Executor work already running may continue, but its events are dropped. Probe
    warnings are appended to `warnings_out`, and the complete departures of each definite
    part of `response` a finished observations read changes (`late_departures`) to
    `late_departures_out`, for the caller to include in `done`. `answered` has the
    region each part of `response` was built from, in part order; a `None` response
    (a caller with no parts to restate) collects no late departures. A provenance
    facet_options event includes the complete `sources` of each part answering with its Spec,
    minted against `coverage`, the request's snapshot (`_with_part_sources`).
    """
    task_kind, task_deadline = _place_options_task_kind_deadlines(
        regions,
        deadline=deadline,
        place_options_budget_s=place_options_budget_s,
    )
    # Map observation tasks to Spec ids for timeout events. Synthetic test regions
    # may lack specs. Omit their event but retain the aggregate timeout warning.
    obs_task_spec_id: dict[asyncio.Task, str] = {}
    unsettled = {
        spec.spec_id
        for r in regions
        for spec in r.specs
        if (scope := spec.resolved.scope) is not None and scope.unsettled
    }
    sources = part_sources(response, answered=answered, streaming=regions)
    obs_task_parts: dict[asyncio.Task, list[PartSource]] = {}
    for r in regions:
        if r.slot_options_task is not None:
            task_kind[r.slot_options_task] = "slot_options"
            task_deadline[r.slot_options_task] = deadline
        if r.observations_task is not None:
            task_kind[r.observations_task] = "observations"
            task_deadline[r.observations_task] = deadline
            if r.specs:
                obs_task_spec_id[r.observations_task] = r.spec.spec_id
            if parts := [src for src in sources if src.representative is r]:
                obs_task_parts[r.observations_task] = parts
    pending = set(task_kind)
    if not pending:
        return
    all_tasks = set(pending)
    try:
        while pending:
            now = time.monotonic()
            # Expire only due tasks still running: a sibling step can hold the stream past
            # the deadline of a task that has finished. Later deadlines keep running.
            expired = {t for t in pending if task_deadline[t] <= now and not t.done()}
            if expired:
                pending -= expired
                for t in expired:
                    if task_kind[t] != "place_options":
                        incomplete_out.append(task_kind[t])
                    if not t.done():
                        t.cancel()
                n_slot = sum(1 for t in expired if task_kind[t] == "slot_options")
                obs_pending = [t for t in expired if task_kind[t] == "observations"]
                if n_slot:
                    warnings_out.append(
                        Warning(
                            code=OPTION_COVERAGE_TIMED_OUT,
                            severity="warn",
                            message=(
                                f"{n_slot} option-coverage probe(s) did not finish before "
                                "the request deadline; cancelled without streaming their events."
                            ),
                        )
                    )
                if obs_pending:
                    # Emit a timeout omission per task before the aggregate warning.
                    # Clients treat a missing observations event as a protocol error.
                    _obs_timeout_message = (
                        "the observation preview did not finish before the request deadline."
                    )
                    for t in obs_pending:
                        _spec_id = obs_task_spec_id.get(t)
                        if _spec_id is None:
                            # Without a Spec id, only the aggregate warning can name this timeout.
                            continue
                        yield ObservationsEvent(
                            spec_id=_spec_id,
                            observations=omitted_observations(
                                OBSERVATIONS_TIMED_OUT, _obs_timeout_message
                            ),
                        )
                    warnings_out.append(
                        Warning(
                            code=OBSERVATIONS_TIMED_OUT,
                            severity="warn",
                            message=(
                                f"{len(obs_pending)} observations fetch(es) did not finish "
                                "before the request deadline; cancelled without streaming "
                                "their events."
                            ),
                        )
                    )
                continue
            remaining = max(0.0, min(task_deadline[t] for t in pending) - now)
            done, pending = await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
            for t in done:
                if task_kind[t] == "place_options":
                    # Probe-builder refusals are handled internally. Unexpected errors reach the route.
                    for ev in t.result():
                        yield ev
                    continue
                try:
                    events, warns = t.result()
                except GraphInfraError:
                    # A graph failure drops this probe. Unexpected errors propagate
                    # to the route as a terminal failure. The drop is reported through
                    # `incomplete_out`, so the response cache stores no bundle without it.
                    logger.warning("trailing enrichment probe task failed", exc_info=True)
                    incomplete_out.append(task_kind[t])
                    continue
                if any(isinstance(ev, ObservationsEvent) and ev.degraded for ev in events):
                    # The preview stands on a read it swallowed, so no bundle stores it.
                    incomplete_out.append(task_kind[t])
                warnings_out.extend(warns)
                late_departures_out.extend(
                    late
                    for source in obs_task_parts.get(t, ())
                    if (late := late_departures(source, events=events, warnings=warns)) is not None
                )
                for ev in events:
                    if isinstance(ev, SlotOptionsEvent):
                        (ev,) = stated_menus((ev,), unsettled=ev.spec_id in unsettled)
                    if isinstance(ev, FacetOptionsEvent) and ev.axis == "provenance":
                        ev = await _bounded_part_sources(
                            ev,
                            identity_version=identity_version,
                            response=response,
                            answered=answered,
                            coverage=coverage,
                            deadline=deadline,
                        )
                    yield ev
    finally:
        for t in all_tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)


async def stream_place_options(
    tasks: Sequence[asyncio.Task[list[PlaceOptionsEvent]]],
    *,
    deadline: float,
    place_options_budget_s: float = PLACE_OPTIONS_BUDGET_S,
) -> AsyncGenerator[PlaceOptionsEvent]:
    """Stream the events of place-options `tasks` as each finishes, as `_stream_slot_options`
    streams a fresh run's, until the earlier of `deadline` and `place_options_budget_s`
    from now. Tasks still running then are dropped silently, a finished one is sent however
    late, and the `finally` cancels and awaits every unfinished task, including on client disconnect."""
    own_deadline = min(deadline, time.monotonic() + place_options_budget_s)
    pending = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(
                pending,
                timeout=max(0.0, own_deadline - time.monotonic()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            for t in done:
                for ev in t.result():
                    yield ev
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _bounded_part_sources(
    event: FacetOptionsEvent,
    *,
    identity_version: IdentityVersion,
    response: Resolution | None,
    answered: Sequence[RegionResult],
    coverage: CoverageSnapshot | None,
    deadline: float,
) -> FacetOptionsEvent:
    """`event` with its parts' sources (`_with_part_sources`), rebuilt off the event loop
    and bounded by `deadline`, the request's monotonic deadline. Unchanged once the deadline
    has passed, where the rebuild runs past it, and where it raises, which is logged, so the
    stream goes on. The offers the rebuild minted are noted for the run
    (`spec_id.note_offers`) only when its event is the one sent (`spec_id.held_offers`)."""
    if time.monotonic() >= deadline:
        return event
    try:
        rebuilt, offered = await await_read(
            lambda: held_offers(
                _with_part_sources,
                event,
                identity_version=identity_version,
                response=response,
                answered=answered,
                coverage=coverage,
            ),
            deadline=deadline,
        )
    except TimeoutError:
        logger.warning("the sources of %s ran past the deadline", event.spec_id)
    except Exception:
        logger.exception("the sources of %s failed to rebuild", event.spec_id)
    else:
        note_offers(offered)
        return rebuilt
    return event


def _with_part_sources(
    event: FacetOptionsEvent,
    *,
    identity_version: IdentityVersion,
    response: Resolution | None,
    answered: Sequence[RegionResult],
    coverage: CoverageSnapshot | None,
) -> FacetOptionsEvent:
    """`event`, a provenance facet_options event, including the complete `sources` of each
    definite part of `response` answering with its Spec, rebuilt with the event's options on
    that Spec (`sources.wire.sources_of`) from what each part's region gives
    (`sources.wire.part_readings`), each read with the streamed options, so a part that is
    its origin includes them as its origin's publishers. Unchanged without a response
    or coverage, and where no
    part answers with the Spec. The time the rebuild took is logged under `sources`."""
    if response is None or coverage is None or len(answered) != len(response.parts):
        return event
    parts = list(response.parts)
    indices = [
        index
        for index, part in enumerate(parts)
        if isinstance(part, DefinitePart) and part.spec.spec_id == event.spec_id
    ]
    if not indices:
        return event
    streamed = FacetOptions(
        axis=event.axis, options=event.options, truncated=event.truncated, source="observed"
    )
    for index in indices:
        part = cast("DefinitePart", parts[index])
        resolved = part.spec.resolved
        facet_options = [*(o for o in resolved.facet_options if o.axis != event.axis), streamed]
        spec = part.spec.model_copy(
            update={"resolved": resolved.model_copy(update={"facet_options": facet_options})}
        )
        parts[index] = part.model_copy(update={"spec": spec})
    started = time.monotonic()
    readings = part_readings(answered, parts)
    sources = [
        PartSources(
            part_index=index,
            sources=sources_of(
                parts,
                readings,
                index,
                identity_version=identity_version,
                echo=response.query_echo,
                coverage=coverage,
            ),
        )
        for index in indices
    ]
    logger.info(
        "%s of %d part(s) rebuilt for the provenance options of %s in %.0f ms",
        SOURCES_STEP,
        len(indices),
        event.spec_id,
        (time.monotonic() - started) * 1000,
    )
    return event.model_copy(update={"sources": sources})


@dataclass(frozen=True)
class PartSource:
    """A definite part of a response with the inputs its departures were built from that
    the part does not include: the region it was built from (`region`, its raised facts
    and entity words), the region whose Spec it answers with (`representative`, whose
    observations task reads it, and whose raised facts join the part's as
    `conjoin._build_part` joins them) and the response's envelope warnings."""

    index: int
    part: DefinitePart
    region: RegionResult
    representative: RegionResult
    envelope_warnings: Sequence[Warning]


def part_sources(
    response: Resolution | None,
    *,
    answered: Sequence[RegionResult],
    streaming: Sequence[RegionResult],
) -> list[PartSource]:
    """The definite parts of `response`, each with its source regions.

    `answered[i]` is the region part `i` was built from. Its representative is the
    streaming region that took its index, or, for a part folded into an earlier one, the
    streaming region that answers with the part's Spec."""
    if response is None:
        return []
    by_index = {r.earliest_index: r for r in streaming if r.status == "definite"}
    by_spec_id = {r.spec.spec_id: r for r in streaming if r.status == "definite" and r.specs}
    sources: list[PartSource] = []
    for index, (part, region) in enumerate(zip(response.parts, answered, strict=True)):
        if not isinstance(part, DefinitePart):
            continue
        representative = by_index.get(index) or by_spec_id.get(part.spec.spec_id)
        if representative is None:
            continue
        sources.append(
            PartSource(
                index=index,
                part=part,
                region=region,
                representative=representative,
                envelope_warnings=response.diagnostics.warnings,
            )
        )
    return sources


def late_departures(
    source: PartSource,
    *,
    events: Sequence[Event],
    warnings: Sequence[Warning],
) -> LateDepartures | None:
    """The complete `departures` of the definite part `source` once its streamed
    observations read is known, the `events` and `warnings` its representative's task
    returned, or `None` when they equal the list the part shipped.

    Rebuild the part's list with `assemble.definite_departures`, using its heading,
    operations and warnings, facts raised with part, envelope or unapplied qualifier
    warnings, and facts without warnings (`RegionResult.inferred_facts`,
    `unpublished_whole_facts`). Folded parts retain their folded context.
    Add the streamed observations to the Spec so `modelled_values` can see projections
    and modelled data. Merge UN-refused places into the part's `entity_unavailable` facts,
    one per role (`un_system.refused_places_fact`). The client replaces the list."""
    part = source.part
    spec = part.spec
    observed = next(
        (
            event.observations
            for event in events
            if isinstance(event, ObservationsEvent) and event.spec_id == spec.spec_id
        ),
        None,
    )
    late_warnings = [warning for warning in warnings if warning.spec_id == spec.spec_id]
    entity_words = source.region.entity_words
    words = entity_words if entity_words is not None else NO_ENTITY_WORDS
    refused = [
        fact
        for warning in late_warnings
        if (
            fact := refused_places_fact(
                (spec,), refused=refused_places(warning), entity_words=words
            )
        )
        is not None
    ]
    if observed is None and not refused:
        return None
    raised = surviving_facts(
        {**source.region.departure_facts, **source.representative.departure_facts},
        [
            *part.warnings,
            *source.region.unapplied_qualifier_warnings,
            *source.envelope_warnings,
        ],
    )
    # The departures no warning discloses join the list as `conjoin._build_part` joins them,
    # on every part but a folded one.
    unwarned = (
        ()
        if any(warning.code == BINDING_FOLDED for warning in part.warnings)
        else (
            *source.representative.inferred_facts,
            *source.representative.unpublished_whole_facts.get(spec.spec_id, ()),
        )
    )
    read = (
        spec
        if observed is None
        else spec.model_copy(
            update={"resolved": spec.resolved.model_copy(update={"observations": observed})}
        )
    )
    learned = definite_departures(
        read,
        variable_text=part.variable_text,
        raised=[*raised, *unwarned, *refused],
        operations=part.operations,
        entity_words=entity_words,
        members_in_words=source.region.members_in_words,
        named_sides=source.region.named_sides,
        closest_only=closest_shown(source.region, source.representative),
    )
    if learned == part.departures:
        return None
    return LateDepartures(part_index=source.index, spec_id=spec.spec_id, departures=learned)


def _reconcile_after_collapse(
    original: list[RegionResult],
    effective: list[RegionResult],
) -> tuple[list[RegionResult], list[asyncio.Task]]:
    """Replace stale probe tasks after region merges or drops.

    Untouched regions retain identity. Merges create a new `RegionResult`. The
    combiner clears slot- and place-options tasks on merged regions, so their
    surviving relaunch closures signal a merge. Object identity signals when to
    relaunch observation tasks: a merged region's preview, a read of its merged plan or of
    its identity (`same_shape._with_merged_preview`), is launched here, and its members'
    preview tasks are stale. Return effective regions with fresh tasks and old tasks the caller must cancel.
    """
    original_ids = {id(r) for r in original}
    kept = {id(r) for r in effective}
    stale_tasks: list[
        asyncio.Task[_OptionProbeResult | _ObsProbeResult | list[PlaceOptionsEvent]]
    ] = [
        r.slot_options_task
        for r in original
        if r.slot_options_task is not None and id(r) not in kept
    ]
    stale_tasks.extend(
        r.observations_task
        for r in original
        if r.observations_task is not None and id(r) not in kept
    )
    stale_tasks.extend(
        r.place_options_task
        for r in original
        if r.place_options_task is not None and id(r) not in kept
    )

    streaming_regions: list[RegionResult] = []
    for r in effective:
        updates: dict = {}
        if r.slot_options_task is None and r.slot_options_relaunch is not None:
            updates["slot_options_task"] = r.slot_options_relaunch(
                r.spec.spec_id, r.spec.resolved.slot_options, r.facet_probe
            )
        if r.place_options_task is None and r.place_options_relaunch is not None:
            updates["place_options_task"] = r.place_options_relaunch(r.spec)
        if id(r) not in original_ids and r.observations_relaunch is not None:
            updates["observations_task"] = r.observations_relaunch(r.spec.spec_id)
        streaming_regions.append(dataclasses.replace(r, **updates) if updates else r)

    return streaming_regions, stale_tasks
