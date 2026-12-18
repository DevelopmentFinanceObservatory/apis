"""What a v1 Search request costs and reports with every `DFO_V2_*` setting at its default:
the bytes the response cache stores, the work a cache hit does, and the options door's timing."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import search.engine.app as search_app_module
from dfo_apis.search.models.terms.dataset_ref import offered_refs
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import response_cache_flow
from search.engine.envelope import now_ms
from search.engine.response_cache_keys import to_entry
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import observe_answer
from tests.apis.search.support._options_fixtures import (
    KENYA_DCID,
    options_request,
    place_graph,
    place_materialise_graph,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_iati_dataset import (
    DAC2A_NET_ODA,
    IATI_DISBURSEMENTS,
    DefaultSeatLLM,
    resolve,
)
from tests.apis.search.test_minted_sources import (
    IN_2024,
    TO_KENYA,
    _coverage,  # noqa: F401  # fixture
    _extender_release,  # noqa: F401  # fixture
    listing,  # noqa: F401  # fixture
    minted_graph,
)
from tests.apis.search.test_response_cache_flow import _new_cache, make_scope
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


def _oda_to_kenya():
    """A v1 answer whose part lists source rows that offer other datasets."""
    return resolve(
        "ODA to Kenya",
        DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
    )


@pytest.mark.xfail(
    strict=True,
    reason="response_cache_keys.to_entry stores every source row's identity, which no v1 "
    "reader reads.",
)
@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_a_cached_v1_answer_stores_the_bytes_of_its_wire_response():
    response = _oda_to_kenya()
    assert offered_refs(response)

    encoded, size = to_entry(response)

    assert encoded == response.model_dump_json().encode("utf-8")
    assert size == len(encoded)


@pytest.mark.xfail(
    strict=True,
    reason="CacheScope.hit_events walks every replayed event for offered ids while no "
    "collecting_offers block is open.",
)
@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_a_v1_cache_hit_walks_no_event_for_offered_ids(monkeypatch: pytest.MonkeyPatch):
    response = _oda_to_kenya()
    walked: list[object] = []

    def counted(value: object) -> set[str]:
        walked.append(value)
        return offered_refs(value)

    monkeypatch.setattr(response_cache_flow, "offered_refs", counted)

    async def hit() -> None:
        cache = _new_cache()
        leader = make_scope(cache)
        assert await leader.lookup_raw("ODA to Kenya") is None
        await observe_answer(leader, response)
        replay = make_scope(cache)
        found = await replay.lookup_raw("ODA to Kenya")
        assert found is not None
        async for _ in replay.hit_events(found, start_ms=now_ms()):
            pass

    asyncio.run(hit())

    assert walked == []


@pytest.mark.xfail(
    strict=True,
    reason="search.engine.app.list_options starts its clock before role_options waits for "
    "the generation refresh.",
)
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
