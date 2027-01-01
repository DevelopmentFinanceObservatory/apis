"""Shared N>=2 entry-path combine and trailing-enrichment stream."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from collections.abc import AsyncGenerator
from contextlib import aclosing

from dfo_apis.search.models.parts.envelope import QueryEcho, Warning
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.budgets.deadline import await_bounded, cancel_and_await
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from search.engine.answer_check import unconfirmed_facts
from search.engine.conjoin import combine_collapsed
from search.engine.enrichment import _reconcile_after_collapse, _stream_slot_options
from search.engine.entry.params import EntryParams
from search.engine.envelope import now_ms
from search.engine.events import DoneEvent, DoneTelemetry, Event, LateDepartures
from search.engine.region.composite_answer import ComponentReads
from search.engine.region.decisions import detect_set_ref
from search.engine.region.option_coverage import _maybe_build_facet_options
from search.engine.region.pipeline import merged_scope_choices
from search.engine.region.result import RegionResult, any_degraded
from search.engine.region.sentence_events import answer_events
from search.engine.response_cache_flow import CacheScope
from search.engine.same_shape import collapse_same_shape
from search.engine.sources.wire import listed_sources


async def _stream_combined_regions(
    regions: list[RegionResult],
    *,
    initial_llm_usage: dict | None,
    query: str,
    extra_warnings: list[Warning],
    echo: QueryEcho | None,
    timed_out: bool,
    graph: EngineGraphClient,
    start_ms: int,
    params: EntryParams,
    preview_reads: ComponentReads,
    scope: CacheScope | None = None,
    asked: str | None = None,
) -> AsyncGenerator[Event]:
    """Combine regions and stream trailing enrichment.

    `timed_out` and the regions' health (`any_degraded`) are the request's cache health.
    `scope` records it, and the `DoneEvent` includes `degraded_leg` to the buffered route's
    header. `is_storable` decides cache eligibility from this report and the response. A
    same-shape merge reads its preview through `preview_reads`, the request's clients, and a
    buffered merge's read that leaves its region degraded (`RegionResult.degraded`) marks the
    leg degraded. The merged reads run to `params.deadline`, the bound the combine and the
    trailing stream run under, whatever deadline `preview_reads` was built with, so a door
    that extends its deadline after building them (dataset_resubmit after a full read)
    extends theirs too.

    `asked` is the question a reader read, which the combined answer is checked against
    (`unconfirmed_facts`). The first part states what the check finds.
    """
    degraded_leg = any_degraded(regions)
    if scope is not None:
        scope.note_health(timed_out=timed_out, degraded_leg=degraded_leg)
    regions = [dataclasses.replace(region, earliest_index=i) for i, region in enumerate(regions)]
    preview_reads = dataclasses.replace(preview_reads, deadline=params.deadline)
    streaming_regions = regions
    try:
        total_usage = initial_llm_usage
        for region in regions:
            total_usage = sum_usage(total_usage, region.llm_usage)

        collapse_call = asyncio.to_thread(
            collapse_same_shape,
            [region for region in regions if region.status == "definite"],
            identity_version=params.identity_version,
            set_ref_for=lambda dcids: detect_set_ref(value_dcids=dcids, graph=graph),
            facet_options_for=functools.partial(
                _maybe_build_facet_options,
                graph=graph,
                coverage=params.coverage.index,
                deadline=params.deadline,
            ),
            scope_for=functools.partial(
                merged_scope_choices,
                coverage=params.coverage,
                identity_version=params.identity_version,
            ),
            preview_reads=preview_reads,
        )
        # A timed-out fan-out still combines completed regions into its partial answer.
        if timed_out:
            collapsed, residual_texts = await collapse_call
        else:
            collapsed, residual_texts = await await_bounded(collapse_call, deadline=params.deadline)
        combine = functools.partial(
            combine_collapsed,
            residual_texts=residual_texts,
            query=query,
            extra_warnings=extra_warnings,
            start_ms=start_ms,
            engine_build=build_commit(),
            max_candidates=params.max_candidates,
            include_observations=params.include_observations,
            include_skills=params.include_skills,
            skills_index=params.skills_index,
            llm_usage=total_usage,
            echo=echo,
        )
        response, effective = await asyncio.to_thread(combine, regions, collapsed)
        if asked is not None and (
            unconfirmed := await unconfirmed_facts(
                asked, response, binder=params.binder, deadline=params.deadline
            )
        ):
            # The same object stands in both lists for a region no merge took in.
            stating = {
                id(region): dataclasses.replace(
                    region, inferred_facts=(*region.inferred_facts, *unconfirmed)
                )
                for region in (regions[0], *collapsed)
                if region.earliest_index == 0
            }
            regions = [stating.get(id(region), region) for region in regions]
            collapsed = [stating.get(id(region), region) for region in collapsed]
            streaming_regions = regions
            response, effective = await asyncio.to_thread(combine, regions, collapsed)
        response = await listed_sources(
            response,
            regions,
            identity_version=params.identity_version,
            coverage=params.coverage,
            deadline=params.deadline,
            timed_out=timed_out,
        )

        # A merged region is new, and a buffered one read its preview in the combine.
        answered_ids = {id(region) for region in regions}
        if any_degraded(r for r in effective if id(r) not in answered_ids):
            degraded_leg = True
            if scope is not None:
                scope.note_health(degraded_leg=True)

        streaming_regions, stale_tasks = _reconcile_after_collapse(regions, effective)
        await asyncio.gather(
            *(cancel_and_await(task) for task in stale_tasks), return_exceptions=True
        )

        for event in answer_events(response):
            yield event
        warnings: list[Warning] = []
        late_departures: list[LateDepartures] = []
        incomplete: list[str] = []
        async with aclosing(
            _stream_slot_options(
                streaming_regions,
                identity_version=params.identity_version,
                deadline=params.deadline,
                warnings_out=warnings,
                late_departures_out=late_departures,
                incomplete_out=incomplete,
                response=response,
                answered=regions,
                coverage=params.coverage,
            )
        ) as events:
            async for event in events:
                yield event
        if scope is not None:
            scope.note_health(trailing_incomplete=bool(incomplete))
        yield DoneEvent(
            elapsed_ms=now_ms() - start_ms,
            timed_out=timed_out,
            degraded_leg=degraded_leg,
            trace_id=get_trace_id(),
            telemetry=DoneTelemetry(llm_usage=total_usage),
            warnings=warnings,
            late_departures=late_departures,
        )
    finally:
        await asyncio.gather(
            *(cancel_and_await(region.slot_options_task) for region in streaming_regions),
            *(cancel_and_await(region.place_options_task) for region in streaming_regions),
            *(cancel_and_await(region.observations_task) for region in streaming_regions),
            return_exceptions=True,
        )
