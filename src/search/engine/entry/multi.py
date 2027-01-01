"""Combine the regions of a request of several parts into its answer, for every door."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from collections.abc import AsyncGenerator

from dfo_apis.search.models.parts.envelope import QueryEcho, Warning
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_data_tools.platform.runtime.build import build_commit
from search.engine.answer_check import unconfirmed_facts
from search.engine.conjoin import combine_collapsed
from search.engine.entry.params import EntryParams
from search.engine.envelope import _terminal_events
from search.engine.events import Event
from search.engine.region.composite_answer import ComponentReads
from search.engine.region.decisions import detect_set_ref
from search.engine.region.option_coverage import _maybe_build_facet_options
from search.engine.region.pipeline import merged_scope_choices
from search.engine.region.result import RegionResult, any_degraded
from search.engine.response_cache_flow import CacheScope
from search.engine.same_shape import collapse_same_shape
from search.engine.sources.wire import listed_sources


async def combined_answer_events(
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
    """Combine regions into the response, then report the request's health.

    `timed_out` and the regions' health (`any_degraded`) are the request's cache health.
    `scope` records it, and the `DoneEvent` includes it. `is_storable` decides cache
    eligibility from this report and the response. A same-shape merge reads its preview through `preview_reads`, the request's clients, and a
    merge's read that leaves its region degraded (`RegionResult.degraded`) marks the
    leg degraded.

    `asked` is the question a reader read, which the combined answer is checked against
    (`unconfirmed_facts`). The first part states what the check finds.
    """
    degraded_leg = any_degraded(regions)
    if scope is not None:
        scope.note_health(timed_out=timed_out, degraded_leg=degraded_leg)
    regions = [dataclasses.replace(region, earliest_index=i) for i, region in enumerate(regions)]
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
        response, effective = await asyncio.to_thread(combine, regions, collapsed)
    response = await listed_sources(
        response,
        regions,
        identity_version=params.identity_version,
        coverage=params.coverage,
        deadline=params.deadline,
        timed_out=timed_out,
    )

    # A merged region is new, and read its preview in the combine.
    answered_ids = {id(region) for region in regions}
    if any_degraded(r for r in effective if id(r) not in answered_ids):
        degraded_leg = True
        if scope is not None:
            scope.note_health(degraded_leg=True)

    for event in _terminal_events(response, timed_out=timed_out, degraded_leg=degraded_leg):
        yield event
