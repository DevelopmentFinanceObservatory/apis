"""Checks that no fan-out leg outlives a cancelled request or a sibling's infra error."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Coroutine
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from search.engine.fanout import FanOutDeps, FanOutResult, RunPolicy, run_parts
from search.engine.region.result import RegionResult
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._interpreted import interpreted_part, interpreted_request
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _no_data_region(variable: str) -> RegionResult:
    return RegionResult(
        variable_text=variable,
        status="no_data",
        specs=(),
        no_data_reason="variable_not_resolved",
        warnings=(),
        timing_by_step={},
    )


def _two_legs() -> Coroutine[None, None, FanOutResult]:
    """`run_parts` over "v0" and "v1" with an hour to run."""
    graph = FakeGraph()
    return run_parts(
        interpreted_request(
            interpreted_part("v0"), interpreted_part("v1", pointer="/input/parts/1")
        ),
        deps=FanOutDeps(
            identity_version="spec1",
            graph=graph,
            resolver=make_resolver(graph),
            admission=Admission(graph=graph),
            llm=FakeLLM(responses={}),
            binder=GeminiBinder(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        ),
        policy=RunPolicy(
            deadline=time.monotonic() + 3600,
            degrade_on_error=True,
            use_semaphore=False,
        ),
    )


def test_a_cancelled_fan_out_ends_its_running_leg_first():
    """The caller is cancelled with leg 0 landed and leg 1 running. Leg 1 has ended by the time
    the cancellation reaches the caller."""

    async def _scenario() -> None:
        running, ended = asyncio.Event(), asyncio.Event()

        async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
            if kwargs["variable_index"] == 0:
                return _no_data_region(variable)
            running.set()
            try:
                await asyncio.Event().wait()
            finally:
                ended.set()
            raise AssertionError("unreachable")

        with patch("search.engine.fanout.resolve_variable", new=_stub_resolve_variable):
            driver = asyncio.create_task(_two_legs())
            await running.wait()
            driver.cancel()
            with pytest.raises(asyncio.CancelledError):
                await driver

        assert ended.is_set(), "leg 1 outlived the cancelled request"
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(_scenario())


def test_an_infra_error_leaves_no_leg_running():
    """Leg 1's infra error surfaces once leg 0 has landed, and no leg's task is left."""

    async def _scenario() -> None:
        async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
            if kwargs["variable_index"] == 0:
                return _no_data_region(variable)
            raise GraphInfraError("simulated graph transport failure")

        with (
            patch("search.engine.fanout.resolve_variable", new=_stub_resolve_variable),
            pytest.raises(GraphInfraError),
        ):
            await _two_legs()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(_scenario())
