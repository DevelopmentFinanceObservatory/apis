"""Inputs of the replay legs that read the graph, the SDMX API and the model.

Both trees answer from one recording of the base tree's exchanges,
`transport.recording_path(data, leg)`. Each tree's app reads the environment file's offline
graph base; in replay every request is answered from the recording, and a request it
cannot answer fails the tree's dump through `transport.raise_for_misses`.

The Graph surface reads the DCP API root under the graph base, `<SEARCH_GRAPH_BASE>/core/api`,
as production configures it, so both clients' reads of one node share one URL and one
recorded exchange.

A recording run (`scripts/v1_wire_gate.py record <base-tree> <leg> --credentials <file>`)
goes through `transport.leg_recording`.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

from v1_wire_gate_legs import transport

GRAPH_BASE = "SEARCH_GRAPH_BASE"
LIVE_GRAPH_BASE = "V1_WIRE_GATE_RECORD_GRAPH_BASE"
# The Graph surface's DCP API root, as production derives it from the graph base.
DCP_ROOT = "/core/api"


@contextlib.contextmanager
def dcp_settings(*, recording: bool) -> Iterator[None]:
    """Point the Graph surface at the DCP API root under the graph base, with the graph
    token when recording. The token travels as a header, which no recording keeps."""
    values = {"GRAPH_DCP_BASE_URL": os.environ[GRAPH_BASE].rstrip("/") + DCP_ROOT}
    if recording and os.environ.get("SEARCH_GRAPH_TOKEN"):
        values["GRAPH_DCP_TOKEN"] = os.environ["SEARCH_GRAPH_TOKEN"]
    with patch.dict(os.environ, values):
        yield


# Search settings that bound a read, a walk or a request by time, raised while recording
# so each recorded walk and read runs to its end. Replay keeps the code defaults: its answers
# are instant, so no deadline fires on either tree.
RECORD_BOUNDS = {
    "SEARCH_FAIL_OPEN_READ_BUDGET_S": "120",
    "SEARCH_NEAREST_REAL_BUDGET_S": "120",
    "SEARCH_GRAPH_TIMEOUT_S": "300",
    "SEARCH_LLM_TIMEOUT_S": "300",
    "SEARCH_REQUEST_TIMEOUT_S": "900",
    "SEARCH_RESUBMIT_FULL_READ_TIMEOUT_S": "900",
    "SEARCH_UN_RESOLVE_TIMEOUT_S": "120",
    "SEARCH_RELATED_MEASURES_TIMEOUT_S": "120",
}
# The Graph surface's schema warm deadline, a code constant, raised the same way.
RECORD_SCHEMA_WARM_SECONDS = 900.0
# Modules whose lifespans acquire the shared Skills index.
SKILLS_ACQUIRERS = ("dfo_apis.skills.app", "search.engine.app")


@contextlib.contextmanager
def first_skills_build_awaited() -> Iterator[None]:
    """Have each lifespan that acquires the shared Skills index wait for its first build.
    Served, the build runs beside the first requests, so how far its graph walk gets before
    the leg's app closes depends on how long the leg runs; waiting makes the walk run whole
    before the first request, in recording and replay alike."""
    with contextlib.ExitStack() as stack:
        for name in SKILLS_ACQUIRERS:
            module = importlib.import_module(name)
            acquire = module.acquire_shared_index

            async def waiting(*args: object, _acquire=acquire, **kwargs: object) -> object:
                return await _acquire(*args, **{**kwargs, "wait_for_first_build": True})

            stack.enter_context(patch.object(module, "acquire_shared_index", waiting))
        yield


@contextlib.contextmanager
def record_bounds_lifted(*, recording: bool) -> Iterator[None]:
    if not recording:
        yield
        return
    with patch.dict(os.environ, RECORD_BOUNDS):
        # Search reads its settings once at import, so the raised bounds take a fresh copy.
        config = importlib.import_module("dfo_apis.search.runtime.config")
        graph_app = importlib.import_module("dfo_apis.graph.app")
        with (
            patch.object(config, "SETTINGS", config.SearchSettings()),
            patch.object(graph_app, "SCHEMA_WARM_TIMEOUT_SECONDS", RECORD_SCHEMA_WARM_SECONDS),
        ):
            yield


@contextlib.contextmanager
def recorded_inputs(data: Path, leg: str, *, recording: bool) -> Iterator[None]:
    with (
        dcp_settings(recording=recording),
        record_bounds_lifted(recording=recording),
        first_skills_build_awaited(),
        transport.leg_recording(data, leg, recording=recording),
    ):
        yield
