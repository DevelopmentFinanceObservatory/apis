"""Test place-options event launches, resubmit wiring, and task deadlines.

Fixtures resolve fertility rate in Kenya and provide data-bearing Country
peers. The raw-text and dataset-resubmit paths use separate launch sites.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI

from dfo_apis.search.models.request import ResubmitIdentityEntry
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from search.engine import enrichment
from search.engine.app import search_surface
from search.engine.enrichment import (
    PLACE_OPTIONS_BUDGET_S,
    _stream_slot_options,
    stream_place_options,
)
from search.engine.events import PlaceOptionsEvent
from search.engine.options.options_response_cache import OptionsResponseCache
from search.engine.region.result import RegionResult
from tests.apis.search.retrieval.materialise.test_option_coverage import fertility_kenya_materialise
from tests.apis.search.support._base_identity import make_identity, subject_entity
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = "fertility rate in Kenya"
_KENYA = "country/KEN"
_FERTILITY_SV = "FertilityRate_Person_Female"
# _fertility_kenya_materialise()'s own FakeGraphReader only carries
# graph_obs.json's own facets (built for the observations/coverage-probe
# tests it was written for) -- no node_subjects/node_arcs_many rows, so
# options.population.options_population's own graph branch (through
# dfo_data_tools.indexes.statvar_members.enumerate.enumerate_members) would find no population at all for
# this shape. Reusing that same facets mapping (grounding/coverage keep
# working unchanged) plus a self-authored arcs/subjects pair for
# FertilityRate_Person_Female -- mirroring test_place_options_event.py's own
# convention for a shape the fixture code index does not carry -- gives
# build_place_options_events' own resolve_options_target call something real
# to enumerate, without touching the query's own definite resolution at all.
_FERTILITY_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    _FERTILITY_SV: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("fertilityRate",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "gender": ("Female",),
        "observationProperties": (),
    },
}
_FERTILITY_SUBJECTS = {
    ("fertilityRate", "measuredProperty"): SubjectPage(dcids=(_FERTILITY_SV,), truncated=False)
}


def fertility_kenya_materialise_with_population():
    """Add the arcs and subjects needed to derive the option population."""
    obs_graph, materialise_sdmx = fertility_kenya_materialise()
    combined = FakeGraphReader(
        facets=obs_graph._facets,
        arcs=_FERTILITY_ARCS,
        subjects=_FERTILITY_SUBJECTS,
    )
    return combined, materialise_sdmx


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    event_type = None
    for line in text.split("\n"):
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            import json

            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


def _pinned_date_patch():
    p = patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime)
    return p


_FERTILITY_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "fertilityRate",
    "stat_type": "measuredValue",
}


_GENDER_SLOT = value_slot("how", "gender", "gender", "Female", "Female")


def _fertility_resubmit_entry() -> ResubmitIdentityEntry:
    """A standard-promote resubmit of FertilityRate_Person_Female|country/KEN
    -- the same definite answer _fertility_kenya_materialise_with_population's
    own raw_text fixture above resolves, reached instead through
    dataset_resubmit's identity entry path. Re-posts the shape's own gender
    slot at the value it is already bound to (a promote, not an edit)."""
    entities = [subject_entity(_KENYA)]
    return ResubmitIdentityEntry(
        variable_text="fertility rate",
        identity=make_identity(_FERTILITY_SHAPE, [_GENDER_SLOT], entities=entities),
    )


def _resubmit_sse_body(entry: ResubmitIdentityEntry, *, include_option_coverage: bool) -> dict:
    return {
        "input": {
            "kind": "dataset_resubmit",
            "entries": [entry.model_dump(mode="json")],
        },
        "response_options": {"include_option_coverage": include_option_coverage},
    }


class TestPlaceOptionsBudget:
    def test_a_slow_place_options_task_is_cancelled_without_blocking_done(self):
        """A task past its 0.05-second budget is cancelled without delaying `done`."""

        async def _never_finishes() -> list[PlaceOptionsEvent]:
            await asyncio.sleep(10)
            return [  # pragma: no cover -- the budget must fire first
                PlaceOptionsEvent(
                    spec_id="spec-1",
                    role="observationAbout",
                    scope="peers",
                    anchor_ref=_KENYA,
                    options=[],
                    truncated=False,
                )
            ]

        async def _body():
            task = asyncio.create_task(_never_finishes())
            region = RegionResult(
                variable_text=None,
                status="definite",
                specs=(),
                no_data_reason=None,
                warnings=(),
                timing_by_step={},
                place_options_task=task,
            )
            warnings_out: list = []
            incomplete: list[str] = []
            t0 = time.monotonic()
            events = [
                ev
                async for ev in _stream_slot_options(
                    [region],
                    identity_version="spec1",
                    deadline=time.monotonic() + 30.0,  # generous shared deadline
                    warnings_out=warnings_out,
                    late_departures_out=[],
                    incomplete_out=incomplete,
                    response=None,
                    answered=(),
                    place_options_budget_s=0.05,
                )
            ]
            elapsed = time.monotonic() - t0

            assert events == [], "a budget-expired place_options task must drop silently"
            assert warnings_out == [], "no warning for a place_options timeout (fail-open, no code)"
            assert incomplete == [], "the bundle holds no place options, so none is missing"
            assert elapsed < 1.0, (
                f"awaiting the place_options task took {elapsed:.2f}s -- "
                "the short budget failed to cut it off"
            )
            assert task.cancelled() or task.done()

            await asyncio.sleep(0)  # let the cancellation finalize
            current = asyncio.current_task()
            pending = {t for t in asyncio.all_tasks() if t is not current and not t.done()}
            assert not pending, f"orphaned tasks remain: {pending}"

        asyncio.run(_body())

    def test_a_shared_deadline_nearer_than_the_budget_ends_the_wait_at_the_shared_deadline(
        self,
    ):
        """The earlier shared deadline ends the wait before the 5-second task budget."""

        async def _never_finishes() -> list[PlaceOptionsEvent]:
            await asyncio.sleep(10)
            return [  # pragma: no cover -- the shared deadline must fire first
                PlaceOptionsEvent(
                    spec_id="spec-1",
                    role="observationAbout",
                    scope="peers",
                    anchor_ref=_KENYA,
                    options=[],
                    truncated=False,
                )
            ]

        async def _body():
            task = asyncio.create_task(_never_finishes())
            region = RegionResult(
                variable_text=None,
                status="definite",
                specs=(),
                no_data_reason=None,
                warnings=(),
                timing_by_step={},
                place_options_task=task,
            )
            warnings_out: list = []
            incomplete: list[str] = []
            t0 = time.monotonic()
            events = [
                ev
                async for ev in _stream_slot_options(
                    [region],
                    identity_version="spec1",
                    deadline=time.monotonic() + 0.05,  # near shared deadline
                    warnings_out=warnings_out,
                    late_departures_out=[],
                    incomplete_out=incomplete,
                    response=None,
                    answered=(),
                    place_options_budget_s=5.0,  # generous own budget
                )
            ]
            elapsed = time.monotonic() - t0

            assert events == [], "a deadline-expired place_options task must drop silently"
            assert warnings_out == [], "no warning for a place_options timeout (fail-open, no code)"
            assert incomplete == [], "the bundle holds no place options, so none is missing"
            assert elapsed < 1.0, (
                f"awaiting the place_options task took {elapsed:.2f}s -- "
                "the near shared deadline failed to cut it off before the own budget"
            )
            assert task.cancelled() or task.done()

            await asyncio.sleep(0)  # let the cancellation finalize
            current = asyncio.current_task()
            pending = {t for t in asyncio.all_tasks() if t is not current and not t.done()}
            assert not pending, f"orphaned tasks remain: {pending}"

        asyncio.run(_body())

    @pytest.mark.parametrize("stream", ["fresh", "replayed"])
    def test_a_finished_task_is_sent_after_its_budget_passed(self, monkeypatch, stream):
        """A consumer can hold the stream past the budget, as a slow sibling step does.
        Place options computed by then are still sent."""
        now = [0.0]
        monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=lambda: now[0]))

        def _event(scope: str) -> PlaceOptionsEvent:
            return PlaceOptionsEvent(
                spec_id="spec-1",
                role="observationAbout",
                scope=scope,
                anchor_ref=_KENYA,
                options=[],
                truncated=False,
            )

        first_read = asyncio.Event()

        async def _first() -> list[PlaceOptionsEvent]:
            return [_event("peers")]

        async def _second() -> list[PlaceOptionsEvent]:
            await first_read.wait()
            return [_event("children")]

        async def _body():
            tasks = [asyncio.create_task(_first()), asyncio.create_task(_second())]
            if stream == "replayed":
                events = stream_place_options(tasks, deadline=30.0)
            else:
                regions = [
                    RegionResult(
                        variable_text=None,
                        status="definite",
                        specs=(),
                        no_data_reason=None,
                        warnings=(),
                        timing_by_step={},
                        place_options_task=task,
                    )
                    for task in tasks
                ]
                events = _stream_slot_options(
                    regions,
                    identity_version="spec1",
                    deadline=30.0,
                    warnings_out=[],
                    late_departures_out=[],
                    incomplete_out=[],
                    response=None,
                    answered=(),
                )
            sent = [(await anext(events)).scope]
            first_read.set()
            await asyncio.wait(tasks)
            now[0] = 3600.0
            sent += [event.scope async for event in events]
            assert sorted(sent) == ["children", "peers"]

        asyncio.run(_body())

    def test_default_budget_is_a_module_constant(self):
        """The task budget is positive and shorter than the request deadline."""
        assert 0 < PLACE_OPTIONS_BUDGET_S < 10


class TestPlaceOptionsPoolShutdown:
    def test_lifespan_shutdown_calls_shutdown_on_the_built_pool(self, monkeypatch):
        """The lifespan builds a default pool carrying the options route's cache, and shuts
        it down exactly once."""
        built: list[_RecordingPool] = []

        class _RecordingPoolFactory:
            @classmethod
            def build(
                cls, *, max_workers: int, options_cache: OptionsResponseCache | None = None
            ) -> _RecordingPool:
                pool = _RecordingPool(max_workers, options_cache=options_cache)
                built.append(pool)
                return pool

        monkeypatch.setattr("search.engine.app.PlaceOptionsPool", _RecordingPoolFactory)

        options_cache = OptionsResponseCache(enabled=True, max_entries=1)
        surface = search_surface(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=FakeGraphReader(),
            options_response_cache=options_cache,
        )

        lifespan = surface.lifespan
        assert lifespan is not None  # search_surface() always sets one

        async def _body() -> None:
            async with lifespan(FastAPI()):
                assert len(built) == 1, "expected exactly one PlaceOptionsPool built at startup"
                assert built[0].options_cache is options_cache
                assert built[0].shutdown_calls == 0
            assert built[0].shutdown_calls == 1

        asyncio.run(_body())

    def test_an_injected_pool_is_never_shut_down_by_lifespan(self, monkeypatch):
        """An injected pool remains owned by its caller."""
        built: list[_RecordingPool] = []

        class _RecordingPoolFactory:
            @classmethod
            def build(
                cls, *, max_workers: int, options_cache: OptionsResponseCache | None = None
            ) -> _RecordingPool:
                pool = _RecordingPool(max_workers, options_cache=options_cache)
                built.append(pool)
                return pool

        monkeypatch.setattr("search.engine.app.PlaceOptionsPool", _RecordingPoolFactory)

        injected = _RecordingPool(max_workers=1)
        surface = search_surface(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=FakeGraphReader(),
            place_options_pool=injected,  # ty: ignore[invalid-argument-type]
        )

        lifespan = surface.lifespan
        assert lifespan is not None  # search_surface() always sets one

        async def _body() -> None:
            async with lifespan(FastAPI()):
                assert built == [], "an injected pool must never be rebuilt"
            assert injected.shutdown_calls == 0

        asyncio.run(_body())


class _RecordingPool:
    """A pool stand-in that records shutdown calls."""

    def __init__(
        self, max_workers: int, *, options_cache: OptionsResponseCache | None = None
    ) -> None:
        self.max_workers = max_workers
        self.options_cache = options_cache
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1
