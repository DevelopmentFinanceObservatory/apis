"""What a v1 Search request costs and reports with every `DFO_V2_*` setting at its default:
the bytes the response cache stores, the work a cache hit does, the wait its menu count leaves
out, and the options door's timing. A process that mounts `/v2` shares one response cache between
both versions, whose entries then hold what route 4 reads."""

from __future__ import annotations

import asyncio
import zlib
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import search.engine.app as search_app_module
from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER, ResolveResponse
from dfo_apis.search.models.spec.spec_id import collecting_offers
from dfo_apis.search.models.terms.dataset_ref import offered_refs
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import response_cache_flow
from search.engine.deps import SearchDepsCell
from search.engine.envelope import now_ms
from search.engine.events import ResponseEvent
from search.engine.region import phase_answer
from search.engine.response_cache_keys import to_bundle, to_entry
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, observe_answer, offline_events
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
)
from tests.apis.search.test_minted_sources import (
    IN_2024,
    TO_KENYA,
    _coverage,  # noqa: F401  # fixture
    _extender_release,  # noqa: F401  # fixture
    listing,  # noqa: F401  # fixture
    minted_graph,
)
from tests.apis.search.test_part_sources import _source_alternatives
from tests.apis.search.test_response_cache_flow import READER, _new_cache, make_scope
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


def _oda_to_kenya(cache: ResponseCache | None = None) -> ResolveResponse:
    """A v1 answer whose part lists source rows that offer other datasets."""
    events = offline_events(
        make_request("ODA to Kenya"),
        graph=minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        response_cache=cache,
    )
    (event,) = [event for event in events if isinstance(event, ResponseEvent)]
    return event.response


def _row_identities(response: ResolveResponse) -> list[Any]:
    return [row.identity for part in response.parts for row in part.sources]


def _cache_shared_with_v2() -> ResponseCache:
    """The response cache of a process that mounts `/v2`, whose cell holds it."""
    cache = _new_cache()
    deps: Any = SimpleNamespace(response_cache=cache)
    SearchDepsCell().set(deps, request_scope=nullcontext)
    return cache


@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_a_cached_v1_answer_stores_the_bytes_of_its_wire_response():
    response = _oda_to_kenya()
    assert offered_refs(response)

    encoded, size = to_entry(response)

    assert encoded.split(b"\n")[0] == response.model_dump_json().encode("utf-8")
    assert size == len(encoded)
    events = response_cache_flow._terminal_events(response, start_ms=now_ms(), degraded_leg=False)
    assert to_bundle(events)[1] < to_bundle(events, row_identities=True)[1]
    cache = _new_cache()
    _oda_to_kenya(cache)
    stored = {entry.value for entry in cache._store.values()}
    assert len(stored) == 1
    body = zlib.decompress(stored.pop()).split(b"\n")[0]
    restored = RESOLVE_RESPONSE_ADAPTER.validate_json(body)
    assert not any(_row_identities(restored))


@pytest.mark.parametrize("first", ["v1", "v2"])
@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_v1_and_v2_share_an_entry_that_keeps_what_route_4_reads(first: str):
    """Either version may store the entry the other is served. Route 4 gets every row's
    identity, the source alternatives it projects from them, and the offered ids it confirms.
    The v1 wire is the same either way."""
    fresh = _oda_to_kenya()
    assert any(_row_identities(fresh))
    cache = _cache_shared_with_v2()
    if first == "v1":
        v1 = _oda_to_kenya(cache)
    with collecting_offers() as listed:
        v2 = _oda_to_kenya(cache)
    if first == "v2":
        v1 = _oda_to_kenya(cache)

    assert cache.stats().hits == 1
    assert _row_identities(v2) == _row_identities(fresh)
    assert _source_alternatives(v2) == _source_alternatives(fresh) != []
    assert listed >= offered_refs(fresh)
    for served, alone in zip(v1.parts, fresh.parts, strict=True):
        untimed = {"timing_ms"}
        assert served.model_dump(exclude=untimed) == alone.model_dump(exclude=untimed)


@pytest.mark.parametrize("first", ["v1", "v2"])
@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_route_4_and_v1_read_the_row_identities_in_either_order(first: str):
    """Route 4's answers leave party totals out, so it and v1 key apart in one process, and
    whichever comes second still reads every row's identity."""
    cache = _cache_shared_with_v2()

    def route_4() -> ResolveResponse:
        with answering(AnswerProfile(party_totals_left_out=True)), collecting_offers() as listed:
            answer = _oda_to_kenya(cache)
        assert listed >= offered_refs(answer) != set()
        return answer

    runs = [_oda_to_kenya, route_4] if first == "v1" else [route_4, _oda_to_kenya]
    for run in (*runs, *runs):
        answer = run(cache) if run is _oda_to_kenya else run()
        assert any(_row_identities(answer))
    assert cache.stats().hits == 2


def test_an_entry_stored_without_row_identities_never_serves_a_process_that_mounts_v2():
    """The scope both layers and the durable memo key on names the stored identities, and only
    where the entry keeps them, so a process without `/v2` keys as it would without the member."""
    alone, shared = make_scope(_new_cache()), make_scope(_cache_shared_with_v2())
    assert alone._scope is not None
    assert shared._scope == alone._scope | {"row_identities": True}


def test_a_v1_menu_count_does_not_wait_for_the_scope_decision(monkeypatch: pytest.MonkeyPatch):
    """Only a definition that leaves party totals out cuts the count by the identity its scope
    is decided over."""
    monkeypatch.setattr(phase_answer, "counted_conversion", lambda *_a, **_k: None)
    monkeypatch.setattr(
        phase_answer, "counted_slot_options", lambda *_a, **kwargs: kwargs["served_filter"]
    )
    served_filter = object()
    state: Any = SimpleNamespace(
        slot_options=[], slots=[], shape_draft=None, bindings=[], elected_plan=None
    )
    setup: Any = SimpleNamespace(
        served_filter=served_filter, counts_pinned=False, facet_bindings=None
    )
    materialised: Any = SimpleNamespace(member_facts={}, sv_dcids=[])

    async def run() -> None:
        undecided = asyncio.get_running_loop().create_future()
        count: Any = phase_answer._count_minted_options(state, materialised, setup, undecided)
        assert await asyncio.wait_for(count, timeout=10) is served_filter
        with answering(AnswerProfile(party_totals_left_out=True)):
            waiting = asyncio.create_task(
                phase_answer._count_minted_options(state, materialised, setup, undecided)
            )
        await asyncio.sleep(0)
        assert undecided._callbacks  # the count waits on the decision
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)

    asyncio.run(run())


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
        assert await leader.lookup_raw("ODA to Kenya", reader=READER) is None
        await observe_answer(leader, response)
        replay = make_scope(cache)
        found = await replay.lookup_raw("ODA to Kenya", reader=READER)
        assert found is not None
        async for _ in replay.hit_events(found, start_ms=now_ms()):
            pass

    asyncio.run(hit())

    assert walked == []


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
