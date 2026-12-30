"""Tests a run's deadlines, branch failures and cancellation."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Coroutine
from typing import Any

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.models.parts.warning_codes import (
    PLACE_SCOPE_DEFAULTED,
    QUERY_QUALIFIER_DROPPED,
)
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
)
from dfo_apis.search.runtime.errors import (
    GraphInfraError,
)
from dfo_data_tools.indexes.entity_resolution.types import NotFound
from search.engine.core import resolve_async, resolve_events
from search.engine.events import (
    DoneEvent,
    InterpretationEvent,
    ResponseEvent,
)
from search.engine.region.result import RegionResult
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._harness import (
    DEADLINE_TIMEOUT_S,
    EMPTY_SDMX,
    frozen_monotonic_clock,
    make_request,
)
from tests.apis.search.support._reading import ReadingLLM, patch_reading, target
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _run(coro: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(coro)


async def _slow_resolver_resolve(
    self, texts: list[str], *, near_matches: bool = False
) -> list[NotFound]:
    """Stand-in for EntityResolver.resolve that blocks past the shared
    deadline, for the entity pre-resolution deadline tests below.
    fanout._resolve_entities_bounded calls resolver.resolve() to resolve a
    fan-out's named entities. It does not call graph.resolve_entity, so this
    patches EntityResolver.resolve itself. Matches _await_bounded's own
    docstring: dispatches its blocking work to a thread via
    asyncio.to_thread, so cancelling the outer await on timeout detaches
    from it without stopping the underlying thread."""
    await asyncio.to_thread(time.sleep, 0.3)
    return [NotFound() for _ in texts]  # pragma: no cover -- deadline fires first


def _no_data_region(variable: str) -> RegionResult:
    return RegionResult(
        variable_text=variable,
        status="no_data",
        specs=(),
        no_data_reason="variable_not_resolved",
        warnings=(),
        timing_by_step={},
    )


def _reading_of(variables: list[str]) -> dict:
    """A reading of `variables` naming no place."""
    return target(measures=variables)


def test_a_dropped_qualifier_is_noted_on_the_definite_answer(monkeypatch):
    """A definite answer whose place defaulted warns of the qualifier it did not apply."""
    query = "total population for top 10 countries by population"
    qualifier = "top 10 countries by population"

    patch_reading(
        monkeypatch,
        target(measures=[{"measure": "total population", "qualifiers": [qualifier]}]),
    )

    class _SelectFirstShapeLLM(FakeLLM):
        async def generate_structured(self, *, prompt, system, schema):
            if issubclass(schema, _UniversalBindOutput):
                return (
                    elected_reply(0, also_plausible=None),
                    None,
                )
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    async def _body():
        events = await _collect(
            resolve_events(
                ResolveRequest(
                    input=RawTextInput(query=query),
                    response_options=ResolveOptions(),
                ),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=_SelectFirstShapeLLM(),
                sdmx=EMPTY_SDMX,
            )
        )
        response = next(event.response for event in events if isinstance(event, ResponseEvent))
        part = response.parts[0]
        assert isinstance(part, DefinitePart)
        interpretation = part.spec
        assert interpretation.resolved.scope is not None
        assert interpretation.resolved.scope.axis == "observationAbout"
        assert PLACE_SCOPE_DEFAULTED in {item.code for item in part.warnings}
        warning = next(item for item in part.warnings if item.code == QUERY_QUALIFIER_DROPPED)
        assert warning.severity == "degraded"
        assert warning.message == f'The requested qualifier "{qualifier}" was not applied.'

    _run(_body())


async def _collect(gen):
    return [ev async for ev in gen]


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_type, data_dict), ...], skipping `: ping` comments."""
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


def _assert_no_orphaned_tasks(exclude: set) -> None:
    pending = {t for t in asyncio.all_tasks() if t not in exclude and not t.done()}
    assert not pending, f"Orphaned tasks remain: {pending}"


# ---------------------------------------------------------------------------
# Soft-deadline partials
# ---------------------------------------------------------------------------


def test_soft_deadline_yields_partial_response_with_timed_out_done(monkeypatch, search_settings):
    """A slow leg yields one partial response and `done(timed_out=True)`. The fake clock passes
    the deadline once the fast leg has finished, so no stage of the request races it."""
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)
    patch_reading(monkeypatch, _reading_of(["fast", "slow"]))

    cancelled: list[str] = []
    fast_done = asyncio.Event()

    async def _stub(variable, **kwargs):
        try:
            if variable == "slow":
                await fast_done.wait()
                clock.pass_by(DEADLINE_TIMEOUT_S * 10)
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(variable)
            raise
        fast_done.set()
        return _no_data_region(variable)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        events = await _collect(
            resolve_events(
                make_request("test soft deadline"),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
            )
        )

        responses = [e for e in events if isinstance(e, ResponseEvent)]
        dones = [e for e in events if isinstance(e, DoneEvent)]
        assert len(responses) == 1
        assert len(dones) == 1
        assert dones[0].timed_out is True

        await asyncio.sleep(0.1)  # let the cancelled "slow" leg finalize
        assert "slow" in cancelled
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


def test_soft_deadline_single_variable_n1_path(monkeypatch, search_settings):
    """A hung single leg ends with a timed-out response and done event. The fake clock passes
    the deadline once the leg has started."""
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)
    patch_reading(monkeypatch, _reading_of(["only"]))

    async def _stub(variable, **kwargs):
        clock.pass_by(DEADLINE_TIMEOUT_S * 10)
        await asyncio.Event().wait()
        return _no_data_region(variable)  # pragma: no cover — never reached

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        events = await _collect(
            resolve_events(
                make_request("test n1 soft deadline"),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
            )
        )

        dones = [e for e in events if isinstance(e, DoneEvent)]
        assert len(dones) == 1
        assert dones[0].timed_out is True
        await asyncio.sleep(0.1)
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


def test_resolve_async_surfaces_timed_out_in_diagnostics(monkeypatch, search_settings):
    """Responses expose the run's timeout state in diagnostics, and the part
    the deadline cut short carries the reason `timed_out`. The fake clock passes the
    deadline once the fast leg has finished."""
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)
    patch_reading(monkeypatch, _reading_of(["fast", "slow"]))

    fast_done = asyncio.Event()

    async def _stub(variable, **kwargs):
        if variable == "slow":
            await fast_done.wait()
            clock.pass_by(DEADLINE_TIMEOUT_S * 10)
            await asyncio.Event().wait()
        fast_done.set()
        return _no_data_region(variable)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        result = await resolve_async(
            make_request("test buffered soft deadline"),
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=EMPTY_SDMX,
        )
        assert result.diagnostics.timed_out is True
        assert [part.no_data.reason for part in result.parts] == [
            "variable_not_resolved",
            "timed_out",
        ]
        assert result.parts[1].no_data.category == "unresolved"

        await asyncio.sleep(0.1)  # let the cancelled "slow" leg finalize
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


def test_resolve_async_timed_out_false_on_normal_completion():
    """The counterpart to the above: a request that completes within the
    deadline must report timed_out=False, not just leave it unset.
    """

    async def _body():
        result = await resolve_async(
            make_request("total population India"),
            identity_version="spec1",
            graph=FakeGraph(),
            llm=ReadingLLM(target(measures=["total population"], entities=["India"])),
            sdmx=EMPTY_SDMX,
        )
        assert result.diagnostics.timed_out is False

    _run(_body())


# ---------------------------------------------------------------------------
# Per-branch failure isolation
# ---------------------------------------------------------------------------


def test_per_branch_non_infra_failure_degrades_without_failing_the_request(monkeypatch):
    """A plain exception degrades one N>=2 leg to no data."""
    patch_reading(monkeypatch, _reading_of(["good", "bad"]))

    async def _stub(variable, **kwargs):
        if variable == "bad":
            raise RuntimeError("simulated branch failure")
        return _no_data_region(variable)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        events = await _collect(
            resolve_events(
                make_request("test per-branch failure"),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
            )
        )

        responses = [e for e in events if isinstance(e, ResponseEvent)]
        dones = [e for e in events if isinstance(e, DoneEvent)]
        assert len(responses) == 1
        assert len(dones) == 1
        assert dones[0].timed_out is False
        # Both variable texts appear in the response after one leg fails.
        body = responses[0].response
        assert [part.variable_text for part in body.parts] == ["good", "bad"]

    _run(_body())


def test_infra_failure_fails_loud_after_all_branches_finish(monkeypatch):
    """An `EngineInfraError` propagates after every sibling leg finishes."""
    patch_reading(monkeypatch, _reading_of(["good", "bad"]))
    good_finished = asyncio.Event()

    async def _stub(variable, **kwargs):
        if variable == "bad":
            raise GraphInfraError("simulated infra failure")
        await asyncio.sleep(0.02)
        good_finished.set()
        return _no_data_region(variable)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        with pytest.raises(GraphInfraError):
            await _collect(
                resolve_events(
                    make_request("test infra failure"),
                    identity_version="spec1",
                    graph=FakeGraph(),
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                )
            )
        assert good_finished.is_set(), "the infra failure must not short-circuit sibling legs"

    _run(_body())


def test_n1_any_exception_fails_loud(monkeypatch):
    """A non-infrastructure exception on the N=1 path propagates."""
    patch_reading(monkeypatch, _reading_of(["only"]))

    async def _stub(variable, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        with pytest.raises(RuntimeError, match="simulated failure"):
            await _collect(
                resolve_events(
                    make_request("test n1 failure"),
                    identity_version="spec1",
                    graph=FakeGraph(),
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                )
            )

    _run(_body())


# ---------------------------------------------------------------------------
# Disconnect cancels fan-out; no orphaned tasks
# ---------------------------------------------------------------------------


def test_disconnect_cancels_fanout_no_orphaned_tasks(monkeypatch):
    """Cancelling the consumer cancels pending fan-out legs."""
    patch_reading(monkeypatch, _reading_of(["fast", "slow"]))
    cancelled: list[str] = []

    async def _stub(variable, **kwargs):
        try:
            if variable == "slow":
                await asyncio.sleep(10)
            else:
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            cancelled.append(variable)
            raise
        return _no_data_region(variable)

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stub)

    async def _body():
        interpretation_seen = asyncio.Event()
        collected = []

        async def _consume():
            async for ev in resolve_events(
                make_request("test disconnect"),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
            ):
                collected.append(ev)
                if isinstance(ev, InterpretationEvent):
                    interpretation_seen.set()

        task = asyncio.create_task(_consume())
        await asyncio.wait_for(asyncio.shield(interpretation_seen.wait()), timeout=5.0)
        await asyncio.sleep(0.02)  # let the fast leg get underway too

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(0.1)  # let cancelled tasks finalize

        assert "slow" in cancelled, "The slow branch should have seen CancelledError when cancelled"
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


# ---------------------------------------------------------------------------
# Extract and resubmit stages enforce the shared deadline before fan-out.
# ---------------------------------------------------------------------------


def _slow_two_part_parsed_request() -> ResolveRequest:
    """Build a parsed request that runs entity pre-resolution."""
    return ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(variable_text="v0", entities=[ParsedEntity(text="E0")]),
                ParsedPart(variable_text="v1", entities=[ParsedEntity(text="E1")]),
            ]
        )
    )


def _reading_with_entities(variables: list[str], entities: list[str]) -> dict:
    """A reading of `variables` naming `entities`, for pre-resolution."""
    return target(measures=variables, entities=entities)


def test_parsed_door_entity_pre_resolution_deadline_leaves_no_orphaned_tasks(
    monkeypatch, search_settings
):
    """Deadline cancellation awaits every asyncio task created for pre-resolution. The frozen
    clock keeps the request from reaching the deadline before the stand-in resolver starts."""
    frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=0.02)

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    request = _slow_two_part_parsed_request()

    async def _body():
        with pytest.raises(asyncio.TimeoutError):
            await _collect(
                resolve_events(
                    request,
                    identity_version="spec1",
                    graph=fake_graph,
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                )
            )
        await asyncio.sleep(0.4)  # let the background resolve_entity thread return
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


def test_raw_text_single_variable_entity_resolution_deadline_times_out_softly(
    monkeypatch, search_settings
):
    """A single-variable raw-text request resolves its entities inside its leg, beside
    recall, so a resolver that outlasts the deadline ends in `done(timed_out=True)`. The
    hung resolver makes the test wait out the 0.2 s deadline."""
    search_settings(request_timeout_s=0.2)
    patch_reading(
        monkeypatch,
        _reading_with_entities(["v0"], ["E0"]),
    )

    async def _hung_resolve(self, texts, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve", _hung_resolve
    )

    async def _body():
        events = await _collect(
            resolve_events(
                make_request("test raw_text single variable entity deadline"),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
            )
        )
        dones = [e for e in events if isinstance(e, DoneEvent)]
        assert len(dones) == 1
        assert dones[0].timed_out is True
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())


def test_raw_text_entity_pre_resolution_deadline_leaves_no_orphaned_tasks(
    monkeypatch, search_settings
):
    """Raw-text deadline cancellation awaits every asyncio pre-resolution task. The frozen
    clock keeps the request from reaching the deadline before the stand-in resolver starts."""
    frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=0.02)
    patch_reading(
        monkeypatch,
        _reading_with_entities(["v0", "v1"], ["E0", "E1"]),
    )

    fake_graph = FakeGraph()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.entity_resolution.resolver.EntityResolver.resolve",
        _slow_resolver_resolve,
    )

    request = make_request("test raw_text entity deadline orphaned tasks")

    async def _body():
        with pytest.raises(asyncio.TimeoutError):
            await _collect(
                resolve_events(
                    request,
                    identity_version="spec1",
                    graph=fake_graph,
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                )
            )
        await asyncio.sleep(0.4)  # let the background resolve_entity thread return
        _assert_no_orphaned_tasks({asyncio.current_task()})

    _run(_body())
