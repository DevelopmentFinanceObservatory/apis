"""What a v1 Search request costs and reports with every `DFO_V2_*` setting at its default:
the bytes the response cache stores, the work a cache hit does, the wait its menu count leaves
out, and the options door's timing. A process that mounts `/v2` shares one response cache between
both versions, whose entries then hold what route 4 reads."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import search.engine.v1.routes as search_app_module
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.deps import SearchDepsCell
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._options_fixtures import (
    KENYA_DCID,
    options_request,
    place_graph,
    place_materialise_graph,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_response_cache_flow import _new_cache
from tests.apis.v2.answer.conftest import unchecked_edits  # noqa: F401  # fixture
from tests.fixtures import FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_ANSWER_FIXTURES = ("_coverage", "_extender_release", "listing", "unchecked_edits")


def _row_identities(response: ResolveResponse) -> list[Any]:
    return [row.identity for part in response.parts for row in part.sources]


def _cache_shared_with_v2() -> ResponseCache:
    """The response cache of a process that mounts `/v2`, whose cell holds it."""
    cache = _new_cache()
    deps: Any = SimpleNamespace(response_cache=cache)
    SearchDepsCell().set(deps, request_scope=nullcontext)
    return cache


def test_the_v1_options_timing_total_leaves_out_the_generation_refresh(
    monkeypatch: pytest.MonkeyPatch,
):
    clock = [0]
    monkeypatch.setattr(search_app_module, "now_ms", lambda: clock[0])

    class _StaleGeneration(FakeGeneration):
        """A stamp stale at the first refresh, which waits 5 s, and fresh after it."""

        stale = True

        async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
            if self.stale:
                self.stale = False
                clock[0] += 5_000

    graph = place_graph()
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}),
            materialise_graph=place_materialise_graph(),
            generation=_StaleGeneration(),
        ),
        raise_server_exceptions=False,
    )
    body = options_request(entities={"observationAbout": [KENYA_DCID]}).model_dump(
        by_alias=True, mode="json"
    )

    resp = client.post("/api/search/options", json=body)

    assert resp.status_code == 200, resp.text
    assert clock[0] == 5_000
    assert resp.json()["diagnostics"]["timing_ms"]["total"] < 5_000
