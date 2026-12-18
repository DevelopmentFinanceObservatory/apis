"""Entry point for ResolveInput.kind == "raw_text": the free-text query door.

The parser service reads the query, or the Gemini fallback on the parser's contract when it
cannot (`parser_read.read_query`), and the parsed door answers the request the reading maps
to (`parsed.handle`). A blank query, or a reading the parsed door refuses, answers
`variable_not_resolved` without any part read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncGenerator
from contextlib import aclosing

from dfo_apis.search.models.doors.request import ParsedInput, RawTextInput
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime import durable_memo
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from search.engine.assemble import build_no_data_part, skills_index_unavailable_warning
from search.engine.entry import parsed
from search.engine.entry.interpreted import ReaderContext
from search.engine.entry.params import EntryParams
from search.engine.entry.parser_read import ReaderNote, read_query
from search.engine.entry.studio_routing import RouteRecord
from search.engine.envelope import (
    _terminal_events,
    make_diagnostics,
    make_query_echo,
    make_response,
    now_ms,
)
from search.engine.events import Event, RouteEvent, StepEvent
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.response_cache_flow import CacheScope
from search.engine.sources.wire import with_entry


async def _empty_query_response(
    query: str, *, start_ms: int, params: EntryParams
) -> AsyncGenerator[Event]:
    """Return `variable_not_resolved` directly for a blank query."""
    echo = make_query_echo(query, extract_skipped=True)
    skills_warnings = [
        w
        for w in (
            skills_index_unavailable_warning(
                include_skills=params.include_skills, skills_index=params.skills_index
            ),
        )
        if w is not None
    ]
    diag = make_diagnostics(build_commit(), skills_warnings, {}, now_ms() - start_ms)
    part = with_entry(
        build_no_data_part(
            "variable_not_resolved",
            variable_text=None,
            warnings=[],
            include_skills=params.include_skills,
            skills_index=params.skills_index,
        ),
        None,
    )
    response = make_response(
        echo,
        diag,
        [part],
        include_skills=params.include_skills,
        skills_index=params.skills_index,
    )
    for ev in _terminal_events(response, start_ms=start_ms, degraded_leg=False):
        yield ev


async def _no_variables_response(
    query: str,
    *,
    start_ms: int,
    params: EntryParams,
    extract_usage: dict | None,
    timing: dict[str, int],
) -> AsyncGenerator[Event]:
    """Terminal response when the read ran but yielded no request the parsed door answers:
    reports variable_not_resolved with the query's stripped text.
    """
    echo = make_query_echo(query, extract_skipped=False)
    skills_warnings = [
        w
        for w in (
            skills_index_unavailable_warning(
                include_skills=params.include_skills, skills_index=params.skills_index
            ),
        )
        if w is not None
    ]
    diag = make_diagnostics(
        build_commit(),
        skills_warnings,
        timing,
        now_ms() - start_ms,
        llm_usage=extract_usage,
    )
    part = with_entry(
        build_no_data_part(
            "variable_not_resolved",
            variable_text=query.strip(),
            warnings=[],
            include_skills=params.include_skills,
            skills_index=params.skills_index,
        ),
        None,
    )
    response = make_response(
        echo,
        diag,
        [part],
        include_skills=params.include_skills,
        skills_index=params.skills_index,
    )
    for ev in _terminal_events(
        response, start_ms=start_ms, degraded_leg=False, llm_usage=extract_usage
    ):
        yield ev


def _reads_a_date(request: ParsedInput | None) -> bool:
    """Whether `request` names a date or a forecast's target year, which are read against
    today, so the shared memo stores its answer for the day only."""
    return request is not None and any(
        part.dates
        or part.time_text
        or any(operation.target_year is not None for operation in part.operations)
        for part in request.parts
    )


async def handle(
    inp: RawTextInput,
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    scope: CacheScope | None = None,
    route_record: RouteRecord | None = None,
    reader_note: ReaderNote | None = None,
) -> AsyncGenerator[Event]:
    """The raw_text door's events for `inp`.

    The parser service reads the query, or the Gemini fallback on the parser's contract when
    it cannot (`parser_read.read_query`), and the parsed door answers the request the
    reading maps to (`parsed.handle`), its route read from the reading's analysis. A route
    that offers Studio streams its `route` event right after the extract step. A
    fallback reading the parsed door refuses answers as a query naming no measure. The
    reader is noted in `reader_note`, for the request's log line, and in `scope`, which
    stores layer 1 only under the reader it was looked up for (`CacheScope.note_reader`).
    """
    query: str = inp.query

    if not query.strip():
        async with aclosing(
            _empty_query_response(query, start_ms=start_ms, params=params)
        ) as events:
            async for ev in events:
                yield ev
        return

    read = await read_query(
        query,
        llm=llm,
        deadline=params.deadline,
        routing=params.studio_routing,
        route_record=route_record,
    )
    if reader_note is not None:
        reader_note.reader, reader_note.fallback_reason = read.by.reader, read.fallback_reason
    if scope is not None:
        await scope.note_reader(read.by.reader)
    if (memo := durable_memo.current()) is not None:
        memo.dated = _reads_a_date(read.request)
    if read.request is None:
        durable_memo.note_sample_refused()
    yield StepEvent(variable_index=None, step="extract", ran=True, ms=read.by.ms)
    route = parsed.studio_route(read.request) if read.request is not None else None
    if route is not None and route.mode == "offer":
        yield RouteEvent.of(route, trace_id=get_trace_id())
    if read.request is None:
        async with aclosing(
            _no_variables_response(
                query,
                start_ms=start_ms,
                params=params,
                extract_usage=read.by.usage,
                timing={"extract": read.by.ms, read.by.step: read.by.ms},
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    async with aclosing(
        parsed.handle(
            read.request,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            start_ms=start_ms,
            params=dataclasses.replace(params, read_by=read.by),
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            scope=scope,
            reader=ReaderContext(query=query, reader=read.by.reader),
        )
    ) as events:
        async for ev in events:
            yield ev
