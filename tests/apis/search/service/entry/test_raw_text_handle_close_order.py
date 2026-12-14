"""For N>=2, closing `raw_text.handle` runs the combiner's cleanup before `aclose()` returns."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.doors.request import RawTextInput
from dfo_apis.search.reading.model_reads.extract import Extraction, ExtractionResult
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.service.entry import raw_text
from dfo_apis.search.service.entry.params import EntryParams
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_MARKER = object()


def params() -> EntryParams:
    return EntryParams(
        deadline=time.monotonic() + 30,
        max_candidates=5,
        pac=True,
        stream_option_coverage=False,
        include_option_coverage=False,
        stream_observations=False,
        include_observations=False,
        include_skills=False,
        skills_index=None,
        coverage=empty_coverage_snapshot(),
        binder=GeminiBinder(),
    )


def stub_region(variable_text: str | None) -> RegionResult:
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason="variable_not_resolved",
        warnings=(),
        timing_by_step={},
    )


async def _fake_extract(query, *, llm):
    return (
        ExtractionResult(
            extraction=Extraction(kind="resolution", variables=["gdp", "population"]), qualifiers={}
        ),
        None,
    )


async def _fake_resolve_variable(variable, **kwargs):
    return stub_region(variable)


def fake_combined_regions(log: list[str]):
    async def _combiner(*args, **kwargs):
        try:
            yield _MARKER
            yield _MARKER
        finally:
            log.append("combiner-finally")

    return _combiner


def _drive(log: list[str]) -> None:
    graph = FakeGraph()

    async def _run() -> None:
        async with scoped_concurrency():
            gen = raw_text.handle(
                RawTextInput(query="gdp and population"),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params(),
            )
            async for ev in gen:
                if ev is _MARKER:
                    break
            await gen.aclose()
            log.append("aclose returned")
            # Let any deferred async-generator finalizer run before checking order.
            await asyncio.sleep(0)
            await asyncio.sleep(0)

    asyncio.run(_run())


def test_handle_close_finishes_combiner_cleanup_before_aclose_returns():
    log: list[str] = []
    with (
        patch("dfo_apis.search.service.entry.raw_text.extract", _fake_extract),
        patch("dfo_apis.search.service.fanout.resolve_variable", _fake_resolve_variable),
        patch(
            "dfo_apis.search.service.entry.raw_text._stream_combined_regions",
            fake_combined_regions(log),
        ),
    ):
        _drive(log)

    assert log == ["combiner-finally", "aclose returned"], log
