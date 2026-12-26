"""Pins `CacheScope` key lookup, publication, lease handling, and health tracking."""

from __future__ import annotations

import asyncio
import contextlib
import time
import zlib
from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.search.binding.binder_choice import configured_binder
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import Fallbacks
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitParsedEntry,
)
from dfo_apis.search.models.response import (
    ResolveResponse,
)
from dfo_apis.search.reading.matches.stated_scope import part_scope_intakes
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.fake import (
    FakeGeneration,
)
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from search.engine import response_cache_flow
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import DoneEvent
from search.engine.response_cache_flow import CacheScope
from search.engine.response_cache_keys import is_bundle_storable, is_storable, to_entry
from tests.apis.search.support._binders import KeyedBinder
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._harness import (
    make_request,
    member_walk_reader,
    observe_answer,
    offline_resolve,
    wire_parts,
)
from tests.apis.search.support._reading import ReadingLLM, target
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

# The reader every raw_text lookup here is keyed on (`CacheScope.lookup_raw`).
READER = "parser:test-model"

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_BUILD_COMMIT = "test-build"
_MODEL = "test-model"
_SEED = 1
_TODAY = "2026-06-23"
_MAX_CANDIDATES = 6
_SEAM_DEFAULT = True


def _base_response() -> ResolveResponse:
    return offline_resolve(
        make_request("total population India"),
        llm=ReadingLLM(target(measures=["total population"], entities=["India"])),
        materialise_graph=member_walk_reader(),
    )


def _new_cache() -> ResponseCache:
    return ResponseCache(max_bytes=10_000_000, max_entry_bytes=10_000_000, ttl_s=60)


_DEADLINE_HORIZON_S = 60.0  # generous: only the deadline-specific tests below need a tight one


_COVERAGE_SNAPSHOT = empty_coverage_snapshot()


def make_scope(
    cache: ResponseCache | None,
    *,
    request: ResolveRequest | None = None,
    identity_version: IdentityVersion = "spec1",
    deadline: float | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    coverage: CoverageSnapshot = _COVERAGE_SNAPSHOT,
    trailing: bool = False,
    binder: Binder | None = None,
    fallbacks: Fallbacks | None = None,
    request_reads: DegradedReads | None = None,
) -> CacheScope:
    return CacheScope(
        cache,
        identity_version=identity_version,
        request=request or ResolveRequest(input=RawTextInput(query="placeholder")),
        start_ms=now_ms(),
        deadline=deadline if deadline is not None else time.monotonic() + _DEADLINE_HORIZON_S,
        build_commit=_BUILD_COMMIT,
        binder=binder if binder is not None else KeyedBinder(model=_MODEL),
        fallbacks=fallbacks if fallbacks is not None else Fallbacks(),
        request_reads=request_reads if request_reads is not None else DegradedReads(),
        seed=_SEED,
        today=_TODAY,
        max_candidates=_MAX_CANDIDATES,
        seam_default=_SEAM_DEFAULT,
        generation=generation,
        coverage=coverage,
        trailing=trailing,
        skills_index_incomplete=False,
        mixer_verified=True,
    )


async def _assert_inactive_noop(scope: CacheScope, base: ResolveResponse) -> None:
    assert scope.active is False
    assert await scope.lookup_raw("q", reader=READER) is None
    assert await scope.lookup_parsed_input(_READING) is None
    scope.note_health(timed_out=True, degraded_leg=True)
    await observe_answer(scope, base)
    await scope.release()


async def _test_inactive_when_cache_is_none(base: ResolveResponse):
    await _assert_inactive_noop(make_scope(None), base)


async def _test_inactive_for_a_dataset_resubmit(base: ResolveResponse):
    resubmit_request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[ResubmitParsedEntry(part=ParsedPart(variable_text="gdp"))]
        )
    )
    await _assert_inactive_noop(make_scope(_new_cache(), request=resubmit_request), base)


async def _test_a_transport_with_trailing_events_never_reads_a_response_entry(
    base: ResolveResponse,
):
    cache = _new_cache()
    options = ResolveOptions(include_observations=True)
    request = ResolveRequest(input=RawTextInput(query="q"), response_options=options)
    stored = make_scope(cache, request=request)
    assert await stored.lookup_raw("q", reader=READER) is None
    await observe_answer(stored, base)
    assert cache.stats().entries == 1

    streaming = make_scope(cache, request=request, trailing=True)
    assert streaming.active
    assert await streaming.lookup_raw("q", reader=READER) is None
    await streaming.release()


async def _test_full_miss_then_store_then_layer1_hit_carries_the_new_wording(base: ResolveResponse):
    cache = _new_cache()
    query_1 = "total population india"
    scope_1 = make_scope(cache)
    assert await scope_1.lookup_raw(query_1, reader=READER) is None
    await observe_answer(scope_1, base)

    query_2 = "total  population   india"  # same normalised key (whitespace only), different literal wording
    scope_2 = make_scope(cache)
    restored = await scope_2.lookup_raw(query_2, reader=READER)

    assert restored is not None
    assert restored.query_echo.raw_query == query_2
    assert restored.query_echo.extract_skipped is True


async def _test_layer2_hit_does_not_reset_the_shared_entrys_ttl(base: ResolveResponse):
    """A layer-2 hit does not refresh its entry's TTL, even when `observe_answer` runs."""
    cache = _new_cache()

    query_1 = "total population india"
    scope_1 = make_scope(cache)
    assert await scope_1.lookup_raw(query_1, reader=READER) is None
    assert await scope_1.lookup_parsed_input(_READING) is None
    await observe_answer(scope_1, base)

    (layer2_key,) = [key for key in cache._store if key.startswith("l2_")]
    expires_at_after_first_store = cache._store[layer2_key].expires_at

    query_2 = "how many people live in india"
    scope_2 = make_scope(cache)
    assert await scope_2.lookup_raw(query_2, reader=READER) is None
    hit = await scope_2.lookup_parsed_input(_READING)
    assert hit is not None
    await observe_answer(scope_2, hit)  # the hit path publishing, as core.py drives it

    assert cache._store[layer2_key].expires_at == expires_at_after_first_store
    # The layer-1 write for query_2's own literal wording still happens: a
    # request answered from layer 2 is a legitimate first write for its own
    # wording, and a repeat of that same wording now hits layer 1 instead.
    assert await _new_scope_hits_layer1(cache, query_2)


async def _new_scope_hits_layer1(cache: ResponseCache, query: str) -> bool:
    scope = make_scope(cache)
    return await scope.lookup_raw(query, reader=READER) is not None


_READING = ParsedInput(
    raw_query="total population india",
    parts=[ParsedPart(variable_text="population", entities=[ParsedEntity(text="India")])],
)
"""A parsed request, keyed on layer 2 by its posted input (`parsed_key`)."""


async def _woken_layer2_follower(
    cache: ResponseCache, *, query_1: str, query_2: str
) -> tuple[CacheScope, CacheScope, ResolveResponse]:
    """Starts a layer-2 leader and registers a differently worded follower before publication."""
    leader = make_scope(cache)
    assert await leader.lookup_raw(query_1, reader=READER) is None
    assert await leader.lookup_parsed_input(_READING) is None

    follower = make_scope(cache)
    assert (
        await follower.lookup_raw(query_2, reader=READER) is None
    )  # its own, distinct layer-1 key
    follower_task = asyncio.ensure_future(follower.lookup_parsed_input(_READING))
    await asyncio.sleep(0)  # let the follower register as a non-leader layer-2 lease
    return leader, follower, follower_task


async def _done_of_hit(scope: CacheScope, response: ResolveResponse) -> DoneEvent:
    [*_, done] = [event async for event in scope.hit_events(response, start_ms=now_ms())]
    assert isinstance(done, DoneEvent)
    return done


async def _test_layer2_follower_of_a_timed_out_leader_gets_no_layer1_entry(base: ResolveResponse):
    cache = _new_cache()
    query_1, query_2 = "total population india", "how many people live in india"

    leader, follower, follower_task = await _woken_layer2_follower(
        cache, query_1=query_1, query_2=query_2
    )
    leader.note_health(timed_out=True, degraded_leg=False)
    await observe_answer(leader, base)

    result = await follower_task
    assert result is not None
    assert (await _done_of_hit(follower, result)).timed_out is True
    assert follower.outcome == "hit layer2"
    await observe_answer(
        follower, result
    )  # the ResponseEvent branch core.py drives on every response

    # Neither wording's own layer-1 entry persists: the leader's result was
    # unstorable, and the publish's served-verdict check inherits that rather
    # than caching a truncated answer as if it were complete.
    assert await _new_scope_hits_layer1(cache, query_1) is False
    assert await _new_scope_hits_layer1(cache, query_2) is False


async def _test_layer2_follower_of_a_degraded_leader_gets_no_layer1_entry(base: ResolveResponse):
    """A follower preserves the leader's degraded verdict when caching its own wording."""
    cache = _new_cache()
    query_1, query_2 = "total population india", "how many people live in india"

    leader, follower, follower_task = await _woken_layer2_follower(
        cache, query_1=query_1, query_2=query_2
    )
    leader.note_health(timed_out=False, degraded_leg=True)
    await observe_answer(leader, base)

    result = await follower_task
    assert result is not None
    assert follower.outcome == "hit layer2"
    assert (await _done_of_hit(follower, result)).degraded_leg is True
    # A follower that publishes passes the verdict on to its own followers.
    second = make_scope(cache)
    second_task = asyncio.ensure_future(second.lookup_raw(query_2, reader=READER))
    await asyncio.sleep(0)
    await observe_answer(follower, result)
    second_result = await second_task
    assert second_result is not None
    assert (await _done_of_hit(second, second_result)).degraded_leg is True

    assert await _new_scope_hits_layer1(cache, query_1) is False
    assert await _new_scope_hits_layer1(cache, query_2) is False


async def _test_layer2_follower_of_a_healthy_leader_gets_its_own_layer1_entry(
    base: ResolveResponse,
):
    """Control for the two tests above: a leader with nothing to report to
    `note_health` produces a genuinely storable answer, and its woken
    follower's own literal wording DOES get a layer-1 entry.
    """
    cache = _new_cache()
    query_1, query_2 = "total population india", "how many people live in india"

    leader, follower, follower_task = await _woken_layer2_follower(
        cache, query_1=query_1, query_2=query_2
    )
    await observe_answer(leader, base)  # healthy: no note_health call at all

    result = await follower_task
    assert result is not None
    assert follower.outcome == "hit layer2"
    await observe_answer(follower, result)

    assert await _new_scope_hits_layer1(cache, query_1)
    assert await _new_scope_hits_layer1(cache, query_2)


async def _test_an_answer_stored_without_definition_rows_is_not_served_with_them(
    base: ResolveResponse, monkeypatch: pytest.MonkeyPatch
):
    cache = _new_cache()
    query = "total population india"
    monkeypatch.delenv("DFO_V2_DEFINITION_ROWS", raising=False)
    stored = make_scope(cache)
    assert await stored.lookup_raw(query, reader=READER) is None
    await observe_answer(stored, base)
    assert await _new_scope_hits_layer1(cache, query)

    monkeypatch.setenv("DFO_V2_DEFINITION_ROWS", "true")
    assert not await _new_scope_hits_layer1(cache, query)


async def _test_layer2_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time(
    base: ResolveResponse,
):
    cache = _new_cache()

    query_1 = "total population india"
    leader = make_scope(cache, deadline=time.monotonic() + 60)
    assert await leader.lookup_raw(query_1, reader=READER) is None
    assert await leader.lookup_parsed_input(_READING) is None

    query_2 = "how many people live in india"
    follower = make_scope(cache, deadline=time.monotonic() + 0.05)
    assert await follower.lookup_raw(query_2, reader=READER) is None
    started = time.monotonic()
    result = await follower.lookup_parsed_input(_READING)
    elapsed = time.monotonic() - started

    assert result is None
    assert follower._layer2_lease is None  # gave up, and never bid for the key either
    assert elapsed < 1.0  # bounded by the follower's own ~0.05s deadline, not left hanging

    # The leader is still free to finish afterward, unaffected by the
    # follower having given up on it.
    await observe_answer(leader, base)
    assert await _new_scope_hits_layer1(cache, query_1)


async def _test_store_publishes_both_leases_when_this_request_holds_both(base: ResolveResponse):
    """Both layers store the answer, and a layer-1 waiter receives it."""
    cache = _new_cache()
    query = "total population india"
    scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    assert await scope.lookup_parsed_input(_READING) is None
    assert scope._layer1_lease is not None
    assert scope._layer2_lease is not None
    waiter = make_scope(cache)
    waiting = asyncio.ensure_future(waiter.lookup_raw(query, reader=READER))
    await asyncio.sleep(0)

    await observe_answer(scope, base)

    assert await waiting is not None
    assert scope._layer1_lease is None
    assert scope._layer2_lease is None
    assert await _new_scope_hits_layer1(cache, query)

    other = make_scope(cache)
    hit = await other.lookup_parsed_input(_READING)
    await other.release()
    assert hit is not None  # the layer-2 write from the same observed answer also landed


async def _test_release_abandons_both_leases_when_this_request_holds_both():
    cache = _new_cache()
    query = "q-release-both-layers"
    scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    assert await scope.lookup_parsed_input(_READING) is None
    assert scope._layer1_lease is not None
    assert scope._layer2_lease is not None

    await scope.release()

    assert scope._layer1_lease is None
    assert scope._layer2_lease is None

    layer1_successor = make_scope(cache)
    assert await layer1_successor.lookup_raw(query, reader=READER) is None
    assert layer1_successor._layer1_lease is not None and layer1_successor._layer1_lease.is_leader

    layer2_successor = make_scope(cache)
    assert await layer2_successor.lookup_parsed_input(_READING) is None
    assert layer2_successor._layer2_lease is not None and layer2_successor._layer2_lease.is_leader

    await layer1_successor.release()
    await layer2_successor.release()


async def _test_store_does_not_persist_when_timed_out_was_noted(base: ResolveResponse):
    cache = _new_cache()
    query = "q-timed-out"
    scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    scope.note_health(timed_out=True, degraded_leg=False)
    await observe_answer(scope, base)

    scope_2 = make_scope(cache)
    assert await scope_2.lookup_raw(query, reader=READER) is None


async def _test_store_does_not_persist_when_a_leg_degraded(base: ResolveResponse):
    cache = _new_cache()
    query = "q-degraded"
    scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    scope.note_health(timed_out=False, degraded_leg=True)
    await observe_answer(scope, base)

    scope_2 = make_scope(cache)
    assert await scope_2.lookup_raw(query, reader=READER) is None


async def _test_note_health_true_sticks_even_after_a_later_false_report(base: ResolveResponse):
    cache = _new_cache()
    query = "q-sticky"
    scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    scope.note_health(timed_out=True, degraded_leg=False)
    scope.note_health(timed_out=False, degraded_leg=False)
    await observe_answer(scope, base)

    scope_2 = make_scope(cache)
    assert await scope_2.lookup_raw(query, reader=READER) is None


async def _test_store_wakes_a_waiter_with_the_response_when_unstorable(base: ResolveResponse):
    """An unstorable response reaches current waiters but is absent from later lookups."""
    cache = _new_cache()
    query = "q-unstorable-wakes-waiter"
    leader = make_scope(cache)
    assert await leader.lookup_raw(query, reader=READER) is None

    waiter = make_scope(cache)
    waiter_task = asyncio.ensure_future(waiter.lookup_raw(query, reader=READER))
    await asyncio.sleep(0)  # let the waiter register as a non-leader lease

    leader.note_health(timed_out=True, degraded_leg=False)
    await observe_answer(leader, base)

    result = await waiter_task
    assert result is not None
    assert result.query_echo.raw_query == query
    assert (await _done_of_hit(waiter, result)).timed_out is True

    later = make_scope(cache)
    assert (
        await later.lookup_raw(query, reader=READER) is None
    )  # nothing was ever stored under the key


async def _test_waiter_becomes_the_new_leader_when_its_leader_abandons():
    cache = _new_cache()
    query = "q-waiter"
    leader = make_scope(cache)
    assert await leader.lookup_raw(query, reader=READER) is None

    waiter = make_scope(cache)
    waiter_task = asyncio.ensure_future(waiter.lookup_raw(query, reader=READER))
    await asyncio.sleep(
        0
    )  # let the waiter register as a non-leader lease before the leader releases

    await leader.release()
    result = await waiter_task

    # No stored value and no fresh error either: the waiter re-acquired the
    # key when the leader's release() woke it with nothing, and won. It is
    # the new leader now, not a plain unleased miss.
    assert result is None
    assert waiter._layer1_lease is not None and waiter._layer1_lease.is_leader


async def _test_a_cancelled_leaders_finally_still_releases_the_lease():
    """Cancellation runs the leader's `finally`, releases its lease, and lets the waiter lead."""
    cache = _new_cache()
    query = "q-cancelled"
    leader = make_scope(cache)

    async def _leader_body() -> None:
        try:
            assert await leader.lookup_raw(query, reader=READER) is None
            await asyncio.sleep(3600)  # stands in for the pipeline run; never reached
        finally:
            await leader.release()

    leader_task = asyncio.ensure_future(_leader_body())
    await asyncio.sleep(0)  # let the leader claim the lease and reach its sleep

    waiter = make_scope(cache)
    waiter_task = asyncio.ensure_future(waiter.lookup_raw(query, reader=READER))
    await asyncio.sleep(0)  # let the waiter register as a non-leader lease

    leader_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await leader_task

    result = await asyncio.wait_for(waiter_task, timeout=1)

    assert result is None
    assert waiter._layer1_lease is not None and waiter._layer1_lease.is_leader
    await waiter.release()
    assert cache._inflight == {}


async def _test_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time(
    base: ResolveResponse,
):
    """A follower's bounded wait races its OWN deadline, computed once per
    request in `core.py` before the layer-1 lookup, not the leader's. A
    follower whose deadline is much sooner than the leader's actual run time
    stops waiting right on schedule and proceeds as a plain, unleased miss,
    rather than hanging until the leader eventually publishes or the leader
    itself abandons.
    """
    cache = _new_cache()
    query = "q-short-deadline-follower"
    leader = make_scope(cache, deadline=time.monotonic() + 60)
    assert await leader.lookup_raw(query, reader=READER) is None

    follower = make_scope(cache, deadline=time.monotonic() + 0.05)
    started = time.monotonic()
    result = await follower.lookup_raw(query, reader=READER)
    elapsed = time.monotonic() - started

    assert result is None
    assert follower._layer1_lease is None  # gave up, and never bid for the key either
    assert elapsed < 1.0  # bounded by the follower's own ~0.05s deadline, not left hanging

    # The leader is still free to finish afterward, unaffected by the
    # follower having given up on it.
    await observe_answer(leader, base)
    assert await _new_scope_hits_layer1(cache, query)


class _RaisingOnPublishCache(ResponseCache):
    async def publish(self, *args, **kwargs):
        raise RuntimeError("boom")


async def _test_store_swallows_a_publish_failure(base: ResolveResponse):
    cache = _RaisingOnPublishCache(max_bytes=10_000_000, max_entry_bytes=10_000_000, ttl_s=60)
    scope = make_scope(cache)
    assert await scope.lookup_raw("q-raises", reader=READER) is None

    await observe_answer(scope, base)  # must not propagate the RuntimeError


async def _test_release_after_a_miss_frees_the_key_for_a_new_leader():
    cache = _new_cache()
    query = "q-release"
    scope_1 = make_scope(cache)
    assert await scope_1.lookup_raw(query, reader=READER) is None
    assert scope_1._layer1_lease is not None and scope_1._layer1_lease.is_leader
    await scope_1.release()

    scope_2 = make_scope(cache)
    assert await scope_2.lookup_raw(query, reader=READER) is None
    assert scope_2._layer1_lease is not None and scope_2._layer1_lease.is_leader


async def _test_outcome_is_inactive_when_the_scope_never_activates():
    scope = make_scope(None)
    assert scope.outcome == "inactive"
    assert await scope.lookup_raw("q", reader=READER) is None
    assert scope.outcome == "inactive"


async def _test_outcome_is_miss_for_a_plain_leader():
    cache = _new_cache()
    scope = make_scope(cache)
    assert await scope.lookup_raw("q-outcome-miss", reader=READER) is None
    assert scope.outcome == "miss"
    await scope.release()


async def _test_outcome_is_hit_layer1_after_a_layer1_hit(base: ResolveResponse):
    cache = _new_cache()
    query = "q-outcome-layer1"
    writer = make_scope(cache)
    assert await writer.lookup_raw(query, reader=READER) is None
    await observe_answer(writer, base)

    reader = make_scope(cache)
    assert await reader.lookup_raw(query, reader=READER) is not None
    assert reader.outcome == "hit layer1"


async def _test_outcome_is_hit_layer2_after_a_layer2_hit(base: ResolveResponse):
    cache = _new_cache()
    query_1 = "total population india"
    writer = make_scope(cache)
    assert await writer.lookup_raw(query_1, reader=READER) is None
    assert await writer.lookup_parsed_input(_READING) is None
    await observe_answer(writer, base)

    query_2 = "how many people live in india"
    reader = make_scope(cache)
    assert await reader.lookup_raw(query_2, reader=READER) is None
    hit = await reader.lookup_parsed_input(_READING)
    await reader.release()  # the layer-1 lease reader claimed above is never filled

    assert hit is not None
    assert reader.outcome == "hit layer2"


def test_inactive_when_cache_is_none():
    asyncio.run(_test_inactive_when_cache_is_none(_base_response()))


def test_inactive_for_a_dataset_resubmit():
    asyncio.run(_test_inactive_for_a_dataset_resubmit(_base_response()))


def test_a_transport_with_trailing_events_never_reads_a_response_entry():
    asyncio.run(
        _test_a_transport_with_trailing_events_never_reads_a_response_entry(_base_response())
    )


def test_full_miss_then_store_then_layer1_hit_carries_the_new_wording():
    asyncio.run(
        _test_full_miss_then_store_then_layer1_hit_carries_the_new_wording(_base_response())
    )


def test_layer2_hit_does_not_reset_the_shared_entrys_ttl():
    asyncio.run(_test_layer2_hit_does_not_reset_the_shared_entrys_ttl(_base_response()))


def test_layer2_follower_of_a_timed_out_leader_gets_no_layer1_entry():
    asyncio.run(_test_layer2_follower_of_a_timed_out_leader_gets_no_layer1_entry(_base_response()))


def test_layer2_follower_of_a_degraded_leader_gets_no_layer1_entry():
    asyncio.run(_test_layer2_follower_of_a_degraded_leader_gets_no_layer1_entry(_base_response()))


def test_layer2_follower_of_a_healthy_leader_gets_its_own_layer1_entry():
    asyncio.run(
        _test_layer2_follower_of_a_healthy_leader_gets_its_own_layer1_entry(_base_response())
    )


def test_an_answer_stored_without_definition_rows_is_not_served_with_them(monkeypatch):
    asyncio.run(
        _test_an_answer_stored_without_definition_rows_is_not_served_with_them(
            _base_response(), monkeypatch
        )
    )


def test_layer2_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time():
    asyncio.run(
        _test_layer2_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time(
            _base_response()
        )
    )


def test_store_publishes_both_leases_when_this_request_holds_both():
    asyncio.run(_test_store_publishes_both_leases_when_this_request_holds_both(_base_response()))


@pytest.mark.parametrize(
    ("bundle", "layer2_lease"),
    [
        pytest.param(False, True, id="unstreamed"),
        pytest.param(False, False, id="unstreamed-without-a-layer-2-lease"),
        pytest.param(True, True, id="bundle"),
    ],
)
def test_both_layers_share_the_verdict_taken_at_response(
    monkeypatch, bundle: bool, layer2_lease: bool
):
    """A request judges its entry storable once, where its bytes are final, and every layer
    it publishes to receives that one verdict with its timeout and degraded-leg status. A
    timeout noted between `response` and `done` comes after an unstreamed answer's verdict,
    and before a bundle's."""
    judged: list[object] = []

    def counting(check: Callable[..., bool]) -> Callable[..., bool]:
        def judge(entry: object, **flags: Any) -> bool:
            judged.append(entry)
            return check(entry, **flags)

        return judge

    monkeypatch.setattr(response_cache_flow, "is_storable", counting(is_storable))
    monkeypatch.setattr(response_cache_flow, "is_bundle_storable", counting(is_bundle_storable))
    published: list[tuple[bool, bool, bool]] = []
    publish = ResponseCache.publish

    async def recording(self, lease, value, size, **flags: Any) -> None:
        published.append((flags["storable"], flags["timed_out"], flags["degraded_leg"]))
        await publish(self, lease, value, size, **flags)

    monkeypatch.setattr(ResponseCache, "publish", recording)
    base = _base_response()
    options = ResolveOptions(include_observations=True) if bundle else None
    request = ResolveRequest(input=RawTextInput(query="q"), response_options=options)

    async def run() -> None:
        query = "total population india"
        scope = make_scope(_new_cache(), request=request, trailing=bundle)
        assert await scope.lookup_raw(query, reader=READER) is None
        if layer2_lease:
            assert await scope.lookup_parsed_input(_READING) is None
        response, done = _terminal_events(base, start_ms=now_ms(), degraded_leg=False)
        await scope.observe(response)
        scope.note_health(timed_out=True)
        await scope.observe(done)

    asyncio.run(run())

    verdict = (False, True, False) if bundle else (True, False, False)
    assert published == [verdict] * (2 if layer2_lease else 1)
    assert len(judged) == 1


@pytest.mark.parametrize(
    ("bundle", "layer2_lease", "layer1_stored"),
    [
        pytest.param(False, True, True, id="unstreamed"),
        pytest.param(False, False, True, id="unstreamed-without-a-layer-2-lease"),
        pytest.param(True, True, False, id="bundle"),
    ],
)
def test_the_verdict_is_taken_where_the_entrys_bytes_are_final(
    bundle: bool, layer2_lease: bool, layer1_stored: bool
):
    """A read cut recorded between `response` and `done` comes after an unstreamed
    answer's bytes were final at `response`, where its verdict was taken, so layer 1 still
    stores it, with or without a layer-2 lease to publish at `response`. A bundle's bytes
    are final only at `done`, so the cut keeps it from storing."""
    base = _base_response()
    options = ResolveOptions(include_observations=True) if bundle else None
    request = ResolveRequest(input=RawTextInput(query="q"), response_options=options)

    async def run() -> bool:
        cache = _new_cache()
        query = "total population india"
        reads = DegradedReads()
        scope = make_scope(cache, request=request, trailing=bundle, request_reads=reads)
        assert await scope.lookup_raw(query, reader=READER) is None
        if layer2_lease:
            assert await scope.lookup_parsed_input(_READING) is None
        response, done = _terminal_events(base, start_ms=now_ms(), degraded_leg=False)
        await scope.observe(response)
        reads.cut.append("place options")
        await scope.observe(done)
        other = make_scope(cache, request=request, trailing=bundle)
        stored = await other.lookup_raw(query, reader=READER) is not None
        await other.release()
        return stored

    assert asyncio.run(run()) is layer1_stored


def test_an_unstreamed_response_is_encoded_once_for_both_layers(monkeypatch):
    """A request holding both leases publishes layer 2 at `response` and layer 1 at `done`
    from one encoding of its response. The cache keeps it compressed, and charges the
    compressed bytes once for both keys."""
    encoded: list[ResolveResponse] = []

    def counting(response: ResolveResponse, **flags: bool) -> tuple[bytes, int]:
        encoded.append(response)
        return to_entry(response, **flags)

    monkeypatch.setattr(response_cache_flow, "to_entry", counting)
    base = _base_response()

    async def run() -> tuple[bool, bool]:
        cache = _new_cache()
        query = "total population india"
        scope = make_scope(cache)
        assert await scope.lookup_raw(query, reader=READER) is None
        assert await scope.lookup_parsed_input(_READING) is None
        await observe_answer(scope, base)
        plain, plain_size = to_entry(encoded[0])
        entries = [entry.value for entry in cache._store.values()]
        assert [zlib.decompress(entry) for entry in entries] == [plain] * 2
        assert cache.stats().total_bytes == len(entries[0]) < plain_size
        return scope._layer1_lease is None, scope._layer2_lease is None

    assert asyncio.run(run()) == (True, True)
    assert len(encoded) == 1


def _padded(base: ResolveResponse, size: int) -> ResolveResponse:
    """`base` with a warning that brings its plain entry to at least `size` bytes."""
    padding = Warning(code="shape_collapsed", severity="info", message="x" * size)
    diagnostics = base.diagnostics.model_copy(
        update={"warnings": [*base.diagnostics.warnings, padding]}
    )
    return base.model_copy(update={"diagnostics": diagnostics})


@pytest.mark.parametrize("bundle", [False, True], ids=["unstreamed", "bundle"])
@pytest.mark.parametrize(
    ("plain_size", "max_entry_bytes", "stored"),
    [
        pytest.param(3 * 1024 * 1024, None, True, id="over-the-entry-cap-plain"),
        pytest.param(response_cache_flow.MAX_PLAIN_ENTRY_BYTES, None, False, id="over-the-bound"),
        pytest.param(0, 100, False, id="over-the-entry-cap-compressed"),
    ],
)
def test_the_entry_cap_counts_compressed_bytes_and_a_constant_bounds_the_plain_ones(
    plain_size: int, max_entry_bytes: int | None, stored: bool, bundle: bool
):
    """An answer over 2 MiB plain is stored and served at the default caps, one over
    `MAX_PLAIN_ENTRY_BYTES` is not, and neither is one whose compressed bytes are over the
    entry cap. A follower gets the leader's answer, and its verdict, either way."""
    answer = _padded(_base_response(), plain_size)
    options = ResolveOptions(include_observations=True) if bundle else None
    request = ResolveRequest(input=RawTextInput(query="q"), response_options=options)

    async def run() -> None:
        cache = ResponseCache(max_entry_bytes=max_entry_bytes)
        leader, follower, later = (
            make_scope(cache, request=request, trailing=bundle) for _ in range(3)
        )
        assert await leader.lookup_raw("q", reader=READER) is None
        waiting = asyncio.ensure_future(follower.lookup_raw("q", reader=READER))
        await asyncio.sleep(0)
        await observe_answer(leader, answer)
        shared = await waiting
        hit = await later.lookup_raw("q", reader=READER)
        await later.release()

        assert shared is not None and wire_parts(shared) == wire_parts(answer)
        assert shared.diagnostics.warnings == answer.diagnostics.warnings
        assert not follower.served_unstored
        assert (hit is not None) is stored
        assert leader.not_stored == (None if stored else "size")
        assert (later.not_stored, follower.not_stored) == (None, None)
        if hit is not None:
            untimed = {"diagnostics"}
            assert hit.model_dump_json(exclude=untimed) == shared.model_dump_json(exclude=untimed)
            assert hit.diagnostics.warnings == answer.diagnostics.warnings

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reason", "ends"),
    [
        *[
            pytest.param(reason, "done", id=str(reason))
            for reason in ("timed_out", "degraded_leg", "read_cut", "not_cacheable", None)
        ],
        pytest.param("timed_out", "unleased", id="timed_out-after-waiting-for-a-leader"),
        pytest.param(None, "response", id="ended-before-done"),
    ],
)
def test_a_miss_says_why_its_answer_was_not_stored(reason: str | None, ends: str):
    """The request's `resolve` line logs `not_stored`, the answer's own verdict whether or not
    the request holds a lease. An unstorable warning reads `not_cacheable`. An answer that
    passed its checks reads None when the request ends before it can store it."""
    base = _base_response()
    if reason == "not_cacheable":
        base.diagnostics.warnings.append(
            Warning(code="membership_unverified", severity="warn", message="x")
        )

    async def run() -> str | None:
        reads = DegradedReads()
        if reason == "read_cut":
            reads.cut.append("place options")
        cache = _new_cache()
        leader = make_scope(cache)
        if ends == "unleased":
            assert await leader.lookup_raw("q", reader=READER) is None
        deadline = time.monotonic() + 0.05 if ends == "unleased" else None
        scope = make_scope(cache, request_reads=reads, deadline=deadline)
        assert await scope.lookup_raw("q", reader=READER) is None
        assert (scope._layer1_lease is None) == (ends == "unleased")
        scope.note_health(
            timed_out=reason == "timed_out", degraded_leg=reason in ("timed_out", "degraded_leg")
        )
        assert scope.not_stored is None
        if ends == "response":
            await scope.observe(_terminal_events(base, start_ms=now_ms(), degraded_leg=False)[0])
        else:
            await observe_answer(scope, base)
        await scope.release()
        await leader.release()
        return scope.not_stored

    assert asyncio.run(run()) == reason


@pytest.mark.parametrize("rows", [False, True], ids=["rows-off", "rows-on"])
def test_an_unstreamed_response_publishes_layer2_before_layer1(rows, monkeypatch):
    """A request without trailing events publishes layer 2, keyed on the reading, at
    `response`, so a request of the same reading is served before this one's `done`. One that
    stores definition rows publishes it at `done`: `resolve_events` observes `done` once its
    consumer took the `response` and stored the rows it names, so a follower never replays an
    answer whose rows are not yet stored. Layer 1 publishes at `done`."""
    if rows:
        monkeypatch.setenv("DFO_V2_DEFINITION_ROWS", "true")
    else:
        monkeypatch.delenv("DFO_V2_DEFINITION_ROWS", raising=False)
    base = _base_response()

    async def run() -> tuple[bool, bool, bool, bool, bool]:
        cache = _new_cache()
        query = "total population india"
        scope = make_scope(cache)
        assert await scope.lookup_raw(query, reader=READER) is None
        assert await scope.lookup_parsed_input(_READING) is None
        response, done = _terminal_events(base, start_ms=now_ms(), degraded_leg=False)
        await scope.observe(response)
        other = make_scope(cache)
        follower = asyncio.ensure_future(other.lookup_parsed_input(_READING))
        await asyncio.sleep(0.05)
        served_before_done = follower.done()
        layer1_held = scope._layer1_lease is not None
        await scope.observe(done)
        layer2 = await asyncio.wait_for(follower, timeout=5) is not None
        await other.release()
        return (
            served_before_done,
            layer2,
            layer1_held,
            scope._layer1_lease is None,
            await _new_scope_hits_layer1(cache, query),
        )

    assert asyncio.run(run()) == (not rows, True, True, True, True)


def test_release_abandons_both_leases_when_this_request_holds_both():
    asyncio.run(_test_release_abandons_both_leases_when_this_request_holds_both())


def test_store_does_not_persist_when_timed_out_was_noted():
    asyncio.run(_test_store_does_not_persist_when_timed_out_was_noted(_base_response()))


def test_store_does_not_persist_when_a_leg_degraded():
    asyncio.run(_test_store_does_not_persist_when_a_leg_degraded(_base_response()))


def test_note_health_true_sticks_even_after_a_later_false_report():
    asyncio.run(_test_note_health_true_sticks_even_after_a_later_false_report(_base_response()))


def test_store_wakes_a_waiter_with_the_response_when_unstorable():
    asyncio.run(_test_store_wakes_a_waiter_with_the_response_when_unstorable(_base_response()))


def test_waiter_becomes_the_new_leader_when_its_leader_abandons():
    asyncio.run(_test_waiter_becomes_the_new_leader_when_its_leader_abandons())


def test_a_cancelled_leaders_finally_still_releases_the_lease():
    asyncio.run(_test_a_cancelled_leaders_finally_still_releases_the_lease())


def test_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time():
    asyncio.run(
        _test_follower_deadline_shorter_than_leaders_run_proceeds_unleased_on_time(_base_response())
    )


def test_store_swallows_a_publish_failure():
    asyncio.run(_test_store_swallows_a_publish_failure(_base_response()))


def test_release_after_a_miss_frees_the_key_for_a_new_leader():
    asyncio.run(_test_release_after_a_miss_frees_the_key_for_a_new_leader())


def test_outcome_is_inactive_when_the_scope_never_activates():
    asyncio.run(_test_outcome_is_inactive_when_the_scope_never_activates())


def test_outcome_is_miss_for_a_plain_leader():
    asyncio.run(_test_outcome_is_miss_for_a_plain_leader())


def test_outcome_is_hit_layer1_after_a_layer1_hit():
    asyncio.run(_test_outcome_is_hit_layer1_after_a_layer1_hit(_base_response()))


def test_outcome_is_hit_layer2_after_a_layer2_hit():
    asyncio.run(_test_outcome_is_hit_layer2_after_a_layer2_hit(_base_response()))


async def _test_a_new_stamp_does_not_join_a_lease_opened_under_the_old_stamp():
    """The single-flight registry is keyed by the full cache key
    (response_cache_keys.scope_document folds `stamp.key` into the shared
    scope), so a caller building its scope under a newer stamp never joins a
    lease a caller under an OLDER stamp already opened for the identical
    query. It becomes a leader on its own key instead, the same way a
    differently-worded query would. `scope_1`'s own leader lease is left
    unresolved (no observe_answer/release()) for the whole test, so a scope_2 that
    joined it would report `is_leader=False` here. It does not.
    """
    cache = _new_cache()
    query = "gdp kenya"

    scope_1 = make_scope(cache, generation=FakeGeneration(token="gen-a"))
    assert await scope_1.lookup_raw(query, reader=READER) is None
    assert scope_1._layer1_lease is not None
    assert scope_1._layer1_lease.is_leader is True

    scope_2 = make_scope(cache, generation=FakeGeneration(token="gen-b"))
    assert await scope_2.lookup_raw(query, reader=READER) is None
    assert scope_2._layer1_lease is not None
    assert scope_2._layer1_lease.is_leader is True  # its own lease, never a follower

    assert scope_1._layer1_lease.key != scope_2._layer1_lease.key


async def _test_unknown_and_known_stamps_never_share_a_lease_either():
    """The companion case. `UNKNOWN_GENERATION` (a never-configured
    provider) and a `FakeGeneration` reporting a real token must not share a
    lease for the identical query, the same way two distinct known tokens
    do not above."""
    cache = _new_cache()
    query = "gdp kenya"

    unknown_scope = make_scope(cache)  # generation defaults to UNKNOWN_GENERATION
    assert await unknown_scope.lookup_raw(query, reader=READER) is None
    assert unknown_scope._layer1_lease is not None
    assert unknown_scope._layer1_lease.is_leader is True

    known_scope = make_scope(cache, generation=FakeGeneration(token="gen-a"))
    assert await known_scope.lookup_raw(query, reader=READER) is None
    assert known_scope._layer1_lease is not None
    assert known_scope._layer1_lease.is_leader is True

    assert unknown_scope._layer1_lease.key != known_scope._layer1_lease.key


async def _test_entry_lifetime_equals_the_stamp_max_age_captured_at_construction(
    base: ResolveResponse,
):
    """`observe_answer` writes with `max_age_s=self._stamp.max_age_s`, the stamp
    `__init__` captured once, before the generation could move on, not
    whatever `generation.stamp()` would report by the time `observe_answer` runs.
    """
    cache = _new_cache()
    generation = FakeGeneration(token="gen-a")
    scope = make_scope(cache, generation=generation)
    query = "gdp kenya"
    assert await scope.lookup_raw(query, reader=READER) is None
    lease_key = scope._layer1_lease.key

    # The real generation moves on mid-request (an ingestion lands while this
    # request's own fan-out is still running). This scope's own stamp does
    # not move with it, since __init__ already captured it.
    generation.advance("gen-b")

    before = time.monotonic()
    await observe_answer(scope, base)
    expected_max_age = FakeGeneration(token="gen-a").stamp().max_age_s

    entry = cache._store[lease_key]
    assert abs(entry.expires_at - (before + expected_max_age)) < 5.0


def test_a_new_stamp_does_not_join_a_lease_opened_under_the_old_stamp():
    asyncio.run(_test_a_new_stamp_does_not_join_a_lease_opened_under_the_old_stamp())


def test_unknown_and_known_stamps_never_share_a_lease_either():
    asyncio.run(_test_unknown_and_known_stamps_never_share_a_lease_either())


def test_entry_lifetime_equals_the_stamp_max_age_captured_at_construction():
    asyncio.run(
        _test_entry_lifetime_equals_the_stamp_max_age_captured_at_construction(_base_response())
    )


def _conversion_catalogue(default_base_year: int) -> ConversionCatalogue:
    return ConversionCatalogue(
        recipes={}, tables={}, national_currencies={}, default_base_year=default_base_year
    )


async def _test_an_answer_is_served_only_under_the_catalogue_it_was_computed_from(
    base: ResolveResponse, live_base_year: int
) -> ResolveResponse | None:
    cache = _new_cache()
    generation = FakeGeneration(token="gen-a")
    query = "gdp kenya"
    with bound_conversion_catalogue(_conversion_catalogue(2024)):
        scope = make_scope(cache, generation=generation)
    assert await scope.lookup_raw(query, reader=READER) is None
    await observe_answer(scope, base)

    with bound_conversion_catalogue(_conversion_catalogue(live_base_year)):
        return await make_scope(cache, generation=generation).lookup_raw(query, reader=READER)


@pytest.mark.parametrize(
    ("live_base_year", "served"),
    [
        pytest.param(2024, True, id="same-catalogue-facts"),
        pytest.param(2025, False, id="reloaded-catalogue"),
    ],
)
def test_an_answer_is_served_only_under_the_catalogue_it_was_computed_from(
    live_base_year: int, served: bool
):
    """A catalogue reload keeps the graph generation, so the revision of the catalogue a
    request bound keys its answer: one computed with default base year 2024 is not served
    once a catalogue declaring 2025 is live, and a reload holding the same facts still
    serves it."""
    restored = asyncio.run(
        _test_an_answer_is_served_only_under_the_catalogue_it_was_computed_from(
            _base_response(), live_base_year
        )
    )

    assert (restored is not None) is served


async def _test_an_answer_is_served_only_under_the_origin_catalogue_it_was_admitted_by(
    base: ResolveResponse, live: FakeCatalogue
) -> ResolveResponse | None:
    cache = _new_cache()
    generation = FakeGeneration(token="gen-a")
    query = "gdp kenya"
    with bound_catalogue(FakeCatalogue()):
        scope = make_scope(cache, generation=generation)
    assert await scope.lookup_raw(query, reader=READER) is None
    await observe_answer(scope, base)

    with bound_catalogue(live):
        return await make_scope(cache, generation=generation).lookup_raw(query, reader=READER)


@pytest.mark.parametrize(
    ("live", "served"),
    [
        pytest.param(FakeCatalogue(), True, id="same-catalogue"),
        pytest.param(FakeCatalogue(build_id="build-b"), False, id="new-build"),
        pytest.param(FakeCatalogue(un_system_enabled=False), False, id="un-system-off"),
    ],
)
def test_an_answer_is_served_only_under_the_origin_catalogue_it_was_admitted_by(
    live: FakeCatalogue, served: bool
):
    """The origin catalogue reloads by its build id without a new graph generation, and its
    build and UN System setting decide what an answer admits, so both key the answer."""
    restored = asyncio.run(
        _test_an_answer_is_served_only_under_the_origin_catalogue_it_was_admitted_by(
            _base_response(), live
        )
    )

    assert (restored is not None) is served


async def _test_a_un_refusal_is_stored_only_under_a_build_that_refuses_the_place(
    base: ResolveResponse, build_refuses: frozenset[str]
) -> ResolveResponse | None:
    cache = _new_cache()
    query = "inflation ghana"
    refusal = Warning(
        code="un_system_unavailable",
        severity="warn",
        message="m",
        params={"places": ["country/ESH"], "variables": [], "variable_labels": []},
    )
    diagnostics = base.diagnostics.model_copy(
        update={"warnings": [*base.diagnostics.warnings, refusal]}
    )
    refused = base.model_copy(update={"diagnostics": diagnostics})
    catalogue = FakeCatalogue(un_blocked_places=build_refuses)
    with bound_catalogue(catalogue):
        scope = make_scope(cache)
    assert await scope.lookup_raw(query, reader=READER) is None
    await observe_answer(scope, refused)

    with bound_catalogue(catalogue):
        return await make_scope(cache).lookup_raw(query, reader=READER)


@pytest.mark.parametrize(
    ("build_refuses", "stored"),
    [
        pytest.param(frozenset({"country/ESH"}), True, id="refused-by-the-build"),
        pytest.param(frozenset(), False, id="refused-while-serving"),
    ],
)
def test_a_un_refusal_is_stored_only_under_a_build_that_refuses_the_place(
    build_refuses: frozenset[str], stored: bool
):
    """A place the origin catalogue build found refused is a fact of that build, which the
    key names. A place refused only while serving may be a stray refusal, so the answer
    naming it is not stored."""
    restored = asyncio.run(
        _test_a_un_refusal_is_stored_only_under_a_build_that_refuses_the_place(
            _base_response(), build_refuses
        )
    )
    assert (restored is not None) is stored


def test_a_request_whose_binder_fell_back_stores_nothing():
    """An answer a fallback served is not the one its binder's key names, so neither
    layer keeps it."""

    base = _base_response()

    async def run() -> tuple[bool, ResolveResponse | None]:
        cache = _new_cache()
        scope = make_scope(cache, fallbacks=Fallbacks(reasons=["timeout"]))
        assert await scope.lookup_raw("total population india", reader=READER) is None
        assert await scope.lookup_parsed_input(_READING) is None
        await observe_answer(scope, base)

        later = make_scope(cache)
        layer1 = await later.lookup_raw("total population india", reader=READER) is not None
        layer2 = await later.lookup_parsed_input(_READING)
        await later.release()
        return layer1, layer2

    layer1, layer2 = asyncio.run(run())

    assert not layer1
    assert layer2 is None


def test_the_gemini_route_keys_on_the_gemini_binder_and_the_engine_model(search_settings):
    """Under `binder="gemini"` the key names the Gemini binder, and both its model and the
    engine model are `engine_model`."""
    search_settings(binder="gemini")
    scope = make_scope(_new_cache(), binder=configured_binder("total population india"))
    engine_model = config.settings().engine_model

    assert scope._scope is not None
    assert {k: scope._scope[k] for k in ("binder", "model", "engine_model")} == {
        "binder": "gemini",
        "model": engine_model,
        "engine_model": engine_model,
    }


def test_an_answer_that_read_words_its_key_lacks_serves_no_other_wording():
    """A raw-text request of several parts keys layer 2 on its extraction alone. One whose
    answer asked a model about a part's own text (`degraded_reads.note_words_read`, the
    house move's questions) abandons its layer-2 lease: a follower of another wording
    waiting on it gets no answer and leads its own run, and a later wording finds nothing
    on layer 2. Layer 1 stores the answer under its own wording."""

    base = _base_response()

    async def run() -> None:
        cache = _new_cache()
        query_1, query_2 = "total population india", "how many people live in india"
        leader = make_scope(cache, request_reads=DegradedReads(words=[query_1]))
        assert await leader.lookup_raw(query_1, reader=READER) is None
        assert await leader.lookup_parsed_input(_READING) is None
        follower = make_scope(cache)
        assert await follower.lookup_raw(query_2, reader=READER) is None
        waiting = asyncio.ensure_future(follower.lookup_parsed_input(_READING))
        await asyncio.sleep(0)  # the follower waits on the leader's layer-2 lease

        await observe_answer(leader, base)

        assert await waiting is None
        assert follower.outcome == "miss"
        await follower.release()
        later = make_scope(cache)
        assert await later.lookup_raw("people living in india", reader=READER) is None
        assert await later.lookup_parsed_input(_READING) is None
        await later.release()
        assert await _new_scope_hits_layer1(cache, query_1) is True

    asyncio.run(run())


_PARSED_GDP = ParsedInput(parts=[ParsedPart(variable_text="gdp of india")])
_PARSED_ODA = ParsedInput(
    parts=[ParsedPart(variable_text="ODA to Kenya")],
    user_message="ODA to Kenya including imputed multilateral",
)
_PARSED_ODA_SCOPED = ParsedInput(
    parts=[ParsedPart(variable_text="ODA to Kenya including imputed multilateral")]
)

_PARSED_ODA_BY_DONOR = ParsedInput(
    parts=[ParsedPart(variable_text="ODA to Kenya", open_roles=["donor"])]
)


async def _parsed_lookup(
    scope: CacheScope, parsed: ParsedInput = _PARSED_GDP
) -> ResolveResponse | None:
    return await scope.lookup_parsed_input(
        parsed,
        stated_scopes=part_scope_intakes(
            message=parsed.user_message,
            part_texts=[part.variable_text for part in parsed.parts],
            carried=(),
        ),
    )


@pytest.mark.parametrize(
    ("door", "read", "kept"),
    [
        pytest.param("parsed", "gdp  of india", True, id="a-parsed-part-s-role-query"),
        pytest.param("parsed-sides", "ODA to Kenya by donor", True, id="a-part-s-bind-query"),
        pytest.param("parsed", "gdp of india in 2020", False, id="a-text-no-parsed-part-holds"),
        pytest.param(
            "parsed-message",
            "ODA to Kenya including imputed multilateral",
            False,
            id="the-user-s-message",
        ),
        pytest.param("parsed-message", "ODA to Kenya", True, id="a-part-beside-its-message"),
        pytest.param("parsed-scoped", "ODA to Kenya", True, id="a-part-less-its-scope-phrase"),
    ],
)
def test_layer_2_keeps_an_answer_that_read_only_words_its_key_holds(
    door: str, read: str, kept: bool
) -> None:
    """Each layer-2 key records the request texts it holds as it is built, each part's role
    and bind queries as posted and less the provider phrases its stated scope reads
    (`CacheScope._unkeyed_words`). A parsed request's key leaves out the user's message,
    which states only the scope it keys. An answer whose model calls read only words its
    key holds is stored, so an exact repeat hits layer 2; one that read a text its key
    lacks is not."""
    base = _base_response()
    parsed = {
        "parsed-message": _PARSED_ODA,
        "parsed-scoped": _PARSED_ODA_SCOPED,
        "parsed-sides": _PARSED_ODA_BY_DONOR,
    }.get(door, _PARSED_GDP)
    request = ResolveRequest(input=parsed)

    async def lookup(scope: CacheScope) -> ResolveResponse | None:
        return await _parsed_lookup(scope, parsed)

    async def run() -> ResolveResponse | None:
        cache = _new_cache()
        leader = make_scope(cache, request=request, request_reads=DegradedReads(words=[read]))
        assert await lookup(leader) is None
        await observe_answer(leader, base)
        repeat = make_scope(cache, request=request)
        hit = await lookup(repeat)
        await repeat.release()
        return hit

    assert (asyncio.run(run()) is not None) is kept


@pytest.mark.parametrize("door", ["raw", "parsed"])
def test_identical_requests_that_read_their_words_run_the_pipeline_once(door: str) -> None:
    """Three identical requests arrive together, and the answer reads the request's own
    words. A raw-text request whose reading's layer-2 key lacks them joins its leader on
    layer 1, which it looks up first. A parsed request's key holds its part's
    role query, so its followers take the leader's layer-2 answer. Either way the pipeline runs
    once."""
    base = _base_response()
    query = "total population india"
    request = (
        ResolveRequest(input=_PARSED_GDP)
        if door == "parsed"
        else ResolveRequest(input=RawTextInput(query=query))
    )

    async def run() -> int:
        cache = _new_cache()
        runs = 0

        async def one() -> None:
            nonlocal runs
            read = "gdp of india" if door == "parsed" else query
            scope = make_scope(cache, request=request, request_reads=DegradedReads(words=[read]))
            if door == "parsed":
                hit = await _parsed_lookup(scope)
            else:
                hit = await scope.lookup_raw(query, reader=READER)
                if hit is None:
                    hit = await scope.lookup_parsed_input(_READING)
            if hit is None:
                runs += 1
                await asyncio.sleep(0.01)
                await observe_answer(scope, base)
            await scope.release()

        await asyncio.gather(one(), one(), one())
        return runs

    assert asyncio.run(run()) == 1


def test_cache_separates_explicit_versions_even_under_one_ambient_version():
    base = _base_response()

    async def run():
        cache = _new_cache()
        with admitting("spec1"):
            first = make_scope(cache, identity_version="spec1")
            assert await first.lookup_raw("q", reader=READER) is None
            await observe_answer(first, base)
            second = make_scope(cache, identity_version=2)
            assert await second.lookup_raw("q", reader=READER) is None
            await second.release()
            same = make_scope(cache, identity_version="spec1")
            assert await same.lookup_raw("q", reader=READER) is not None
            await same.release()

    asyncio.run(run())
