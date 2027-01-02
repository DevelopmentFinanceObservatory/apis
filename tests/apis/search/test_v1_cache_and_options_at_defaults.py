"""At default `DFO_V2_*` settings. A process mounting `/v2` shares one response cache between
versions.
"""

from __future__ import annotations

import asyncio
import zlib
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER, ResolveResponse
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.response_cache import ResponseCache
from search.engine.deps import SearchDepsCell
from search.engine.region import phase_answer
from search.engine.response_cache_keys import to_entry
from tests.apis.search.support._oda_answer import oda_to_kenya as _oda_to_kenya
from tests.apis.search.test_minted_sources import (
    _coverage,  # noqa: F401  # fixture
    _extender_release,  # noqa: F401  # fixture
    listing,  # noqa: F401  # fixture
)
from tests.apis.search.test_part_sources import _source_alternatives
from tests.apis.search.test_response_cache_flow import _new_cache, make_scope
from tests.apis.v2.answer.conftest import unchecked_edits  # noqa: F401  # fixture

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
    cache = _new_cache()
    deps: Any = SimpleNamespace(response_cache=cache)
    SearchDepsCell().set(deps, request_scope=nullcontext)
    return cache


@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_a_cached_v1_answer_stores_the_bytes_of_its_wire_response():
    response = _oda_to_kenya()

    encoded, size = to_entry(response)

    assert encoded.split(b"\n")[0] == response.model_dump_json().encode("utf-8")
    assert size == len(encoded)
    assert size < to_entry(response, row_identities=True)[1]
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
    fresh = _oda_to_kenya()
    assert any(_row_identities(fresh))
    cache = _cache_shared_with_v2()
    if first == "v1":
        v1 = _oda_to_kenya(cache)
    v2 = _oda_to_kenya(cache)
    if first == "v2":
        v1 = _oda_to_kenya(cache)

    assert cache.stats().hits == 1
    assert _row_identities(v2) == _row_identities(fresh)
    assert _source_alternatives(v2) == _source_alternatives(fresh) != []
    for served, alone in zip(v1.parts, fresh.parts, strict=True):
        untimed = {"timing_ms"}
        assert served.model_dump(exclude=untimed) == alone.model_dump(exclude=untimed)


@pytest.mark.parametrize("first", ["v1", "v2"])
@pytest.mark.usefixtures(*_ANSWER_FIXTURES)
def test_route_4_and_v1_read_the_row_identities_in_either_order(first: str):
    """Route 4 leaves party totals out, so it and v1 key apart."""
    cache = _cache_shared_with_v2()

    def route_4() -> ResolveResponse:
        with answering(AnswerProfile(party_totals_left_out=True)):
            return _oda_to_kenya(cache)

    runs = [_oda_to_kenya, route_4] if first == "v1" else [route_4, _oda_to_kenya]
    for run in (*runs, *runs):
        answer = run(cache) if run is _oda_to_kenya else run()
        assert any(_row_identities(answer))
    assert cache.stats().hits == 2


def test_an_entry_stored_without_row_identities_never_serves_a_process_that_mounts_v2():
    """The cache scope names stored identities only where kept, so a process without `/v2` keys as
    before.
    """
    alone, shared = make_scope(_new_cache()), make_scope(_cache_shared_with_v2())
    assert alone._scope is not None
    assert shared._scope == alone._scope | {"row_identities": True}


def test_a_v1_menu_count_does_not_wait_for_the_scope_decision(monkeypatch: pytest.MonkeyPatch):
    """Only a definition leaving party totals out waits for the scope decision."""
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
