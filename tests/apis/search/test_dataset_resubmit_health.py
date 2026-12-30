"""The reads after a dataset resubmit's promotes and its `DoneEvent` follow its parts.

Those reads keep the request deadline unless a promote's member walk ran the full read, and a
part whose answer stands on less than a later request may read marks the `DoneEvent`
`degraded_leg`, as the parsed door does. `resolve_spec_resubmit` and `listed_sources` are
patched at their call sites.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from search.engine.core import resolve_async
from search.engine.entry import dataset_resubmit
from search.engine.entry.dataset_entries import _build_candidates_region
from search.engine.entry.params import EntryParams
from search.engine.events import DoneEvent
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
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


def _run(
    regions, *, deadline: float, candidates: bool = False
) -> tuple[list[float], list[DoneEvent]]:
    """Resubmit one identity entry per region in `regions`, each resolving to its region, or
    with `candidates` one candidates entry promoting one candidate to each. Returns the
    deadlines the sources were listed under and the `DoneEvent`s."""
    pending = list(regions)
    listed: list[float] = []

    def _fake_resolve_spec_resubmit(**kwargs):
        return pending.pop(0)

    async def _fake_listed_sources(response, regions, *, deadline, **kwargs):
        listed.append(deadline)
        return response

    graph = FakeGraph()
    entries = [
        ResubmitIdentityEntry(variable_text=f"GDP {i}", identity=gdp_identity())
        for i in range(len(regions))
    ]
    if candidates:
        entries = [
            ResubmitCandidatesEntry(
                variable_text="GDP",
                ordering="broadest_first",
                truncated=False,
                candidates=[
                    ResubmitCandidate(identity=gdp_identity(), entity_groups={}) for _ in regions
                ],
            )
        ]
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
                DatasetResubmitInput(entries=entries),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params,
            )
            return [event async for event in events if isinstance(event, DoneEvent)]

    with (
        patch(
            "search.engine.entry.dataset_resubmit.resolve_spec_resubmit",
            _fake_resolve_spec_resubmit,
        ),
        patch(
            "search.engine.entry.dataset_entries.resolve_spec_resubmit",
            _fake_resolve_spec_resubmit,
        ),
        patch("search.engine.entry.dataset_resubmit.listed_sources", _fake_listed_sources),
        patch("search.engine.entry.multi.listed_sources", _fake_listed_sources),
    ):
        done = asyncio.run(_drain())
    return listed, done


@pytest.mark.parametrize("parts", [1, 2], ids=["one_part", "combined"])
@pytest.mark.parametrize("full_read", [False, True], ids=["first_page", "full_read"])
def test_the_sources_are_listed_to_the_full_read_bound_only_after_a_full_read(
    parts: int, full_read: bool
):
    deadline = time.monotonic() + 30
    extended = deadline + settings().resubmit_full_read_timeout_s - settings().request_timeout_s
    regions = [
        dataclasses.replace(stub_region(None), reads_deadline=deadline) for _ in range(parts)
    ]
    if full_read:
        regions[-1] = dataclasses.replace(regions[-1], reads_deadline=extended)

    listed, _done = _run(regions, deadline=deadline)

    assert listed == [extended if full_read else deadline]


@pytest.mark.parametrize("parts", [1, 2], ids=["one_part", "combined"])
@pytest.mark.parametrize("degraded", [False, True], ids=["settled", "degraded"])
def test_a_degraded_part_marks_the_done_event_degraded_leg(parts: int, degraded: bool):
    regions = [stub_region(None) for _ in range(parts)]
    regions[0] = dataclasses.replace(regions[0], degraded=degraded)

    _listed, done = _run(regions, deadline=time.monotonic() + 30)

    assert [event.degraded_leg for event in done] == [degraded]


def test_a_degraded_candidate_marks_the_done_event_degraded_leg():
    regions = [stub_region(None), dataclasses.replace(stub_region(None), degraded=True)]

    _listed, done = _run(regions, deadline=time.monotonic() + 30, candidates=True)

    assert [event.degraded_leg for event in done] == [True]


def _promote(status: str, spec_id: str = "") -> RegionResult:
    if status == "no_data":
        return stub_region(None)
    spec = SimpleNamespace(spec_id=spec_id)
    return dataclasses.replace(stub_region(None), status=status, specs=(spec,), no_data_reason=None)


@pytest.mark.parametrize("survivors", [0, 1, 2])
def test_a_candidates_part_keeps_the_read_health_of_a_discarded_promote(survivors: int):
    """Each branch of `_build_candidates_region` keeps it: rebuilding a set, collapsing to a
    survivor and collapsing to no_data."""
    promoted = [
        *(_promote("definite", f"spec-{i}") for i in range(survivors)),
        dataclasses.replace(_promote("no_data"), degraded=True),
    ]
    entry = SimpleNamespace(
        variable_text="GDP",
        candidates=[SimpleNamespace(assumptions=None, asked=None) for _ in promoted],
        ordering="broadest_first",
        truncated=False,
        separate=False,
    )

    region = _build_candidates_region(entry, promoted, index=0)

    assert region.degraded is True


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


def _fail_a_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(dataset_resubmit, "_placeholder_region", boom)


@pytest.mark.parametrize(
    ("fail", "error"),
    [
        pytest.param(_stall_the_promote_gather, TimeoutError, id="promote-timeout"),
        pytest.param(_fail_the_second_parsed_leg, GraphInfraError, id="parsed-leg-infra"),
        pytest.param(_fail_a_placeholder, RuntimeError, id="region-assembly"),
    ],
)
def test_a_failing_request_raises_and_leaves_no_task_running(monkeypatch, fail, error):
    """The parsed entries resolve beside the promoted one, and the request fails at the
    promote gather, in a parsed leg or as a placeholder is assembled."""
    fail(monkeypatch)
    entries = [
        ResubmitIdentityEntry(variable_text="GDP", identity=gdp_identity()),
        *(
            ResubmitParsedEntry(
                part=ParsedPart(variable_text=text, entities=[ParsedEntity(text="Kenya")])
            )
            for text in ("fertility rate", "GDP growth")
        ),
        ResubmitPlaceholderEntry(
            variable_text="unemployment rate", status="no_data", reason="no_observations"
        ),
    ]
    request = ResolveRequest(
        input=DatasetResubmitInput(entries=entries),
        response_options=ResolveOptions(include_option_coverage=True, include_observations=True),
    )

    async def resolve() -> set[asyncio.Task]:
        graph = FakeGraph()
        with pytest.raises(error):
            await resolve_async(
                request,
                identity_version="spec1",
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
                materialise_graph=member_walk_reader(graph),
            )
        return {task for task in asyncio.all_tasks() if task is not asyncio.current_task()}

    assert asyncio.run(resolve()) == set()
