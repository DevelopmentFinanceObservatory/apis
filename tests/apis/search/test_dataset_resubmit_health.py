"""The reads after a describe's promote and its `DoneEvent` follow its part.

Those reads keep the request deadline unless the promote's member walk ran the full read, and a
part whose answer stands on less than a later request may read marks the `DoneEvent`
`degraded_leg`, as the parsed door does. `resolve_spec_resubmit` and `listed_sources` are
patched at their call sites.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import GraphInfraError
from search.engine.core import resolve_async
from search.engine.entry import dataset_resubmit
from search.engine.entry.params import EntryParams
from search.engine.events import DoneEvent
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.test_entry_rate_cache import gdp_identity, stub_region
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _run(region: RegionResult, *, deadline: float) -> tuple[list[float], list[DoneEvent]]:
    """Describe one dataset whose promote answers `region`. Returns the deadlines the sources
    were listed under and the `DoneEvent`s."""
    listed: list[float] = []

    async def _fake_listed_sources(response, regions, *, deadline, **kwargs):
        listed.append(deadline)
        return response

    graph = FakeGraph()
    params = EntryParams(
        identity_version="spec1",
        deadline=deadline,
        max_candidates=5,
        pac=False,
        include_option_coverage=False,
        include_observations=False,
        include_skills=False,
        skills_index=None,
        coverage=empty_coverage_snapshot(),
        binder=GeminiBinder(),
    )

    async def _drain() -> list[DoneEvent]:
        async with scoped_concurrency():
            events = dataset_resubmit.handle(
                describe_request(gdp_identity()).input,
                graph=graph,
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params,
            )
            return [event async for event in events if isinstance(event, DoneEvent)]

    with (
        patch.object(dataset_resubmit, "resolve_spec_resubmit", lambda **_: region),
        patch.object(dataset_resubmit, "listed_sources", _fake_listed_sources),
    ):
        done = asyncio.run(_drain())
    return listed, done


@pytest.mark.parametrize("full_read", [False, True], ids=["first_page", "full_read"])
def test_the_sources_are_listed_to_the_full_read_bound_only_after_a_full_read(full_read: bool):
    deadline = time.monotonic() + 30
    extended = deadline + settings().resubmit_full_read_timeout_s - settings().request_timeout_s
    region = dataclasses.replace(
        stub_region(None), reads_deadline=extended if full_read else deadline
    )

    listed, _done = _run(region, deadline=deadline)

    assert listed == [extended if full_read else deadline]


@pytest.mark.parametrize("degraded", [False, True], ids=["settled", "degraded"])
def test_a_degraded_part_marks_the_done_event_degraded_leg(degraded: bool):
    region = dataclasses.replace(stub_region(None), degraded=degraded)

    _listed, done = _run(region, deadline=time.monotonic() + 30)

    assert [event.degraded_leg for event in done] == [degraded]


def _stall_the_promote_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    async def timed_out(coro, *, deadline):
        coro.close()
        raise TimeoutError("promote gather exceeded the pipeline deadline")

    monkeypatch.setattr(dataset_resubmit, "await_bounded", timed_out)


def _fail_the_second_parsed_leg(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing(variable, *args, **kwargs):
        if variable == "GDP growth":
            raise GraphInfraError("simulated graph transport failure")
        return await resolve_variable(variable, *args, **kwargs)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", failing)


_OPTIONS = ResolveOptions(include_option_coverage=True, include_observations=True)
_PARSED_REQUEST = ResolveRequest(
    input=ParsedInput(
        parts=[
            ParsedPart(variable_text=text, entities=[ParsedEntity(text="Kenya")])
            for text in ("fertility rate", "GDP growth")
        ]
    ),
    response_options=_OPTIONS,
)


@pytest.mark.parametrize(
    ("fail", "request_", "error"),
    [
        pytest.param(
            _stall_the_promote_gather,
            describe_request(gdp_identity(), _OPTIONS),
            TimeoutError,
            id="promote-timeout",
        ),
        pytest.param(
            _fail_the_second_parsed_leg, _PARSED_REQUEST, GraphInfraError, id="parsed-leg-infra"
        ),
    ],
)
def test_a_failing_request_raises_and_leaves_no_task_running(monkeypatch, fail, request_, error):
    """A describe fails at its promote, and a parsed request in one of its legs while the
    other resolves."""
    fail(monkeypatch)

    async def resolve() -> set[asyncio.Task]:
        graph = FakeGraph()
        with pytest.raises(error):
            await resolve_async(
                request_,
                identity_version="spec1",
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
                materialise_graph=member_walk_reader(graph),
            )
        return {task for task in asyncio.all_tasks() if task is not asyncio.current_task()}

    assert asyncio.run(resolve()) == set()
