"""Catalogue scans must not block other requests or publish a cancelled part's decisions."""

import asyncio
import threading
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.search.runtime.durable_memo import Memo, MemoRequest, active_request
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_data_tools.indexes.binding.release import bound_release, bound_release_or_none
from dfo_data_tools.release.serving.service import Release
from search.engine.region.index_reads import read_index, read_part_index
from search.engine.region.state import ResolveState
from search.eval.bank_memo import ReplayStore


def test_without_memo_reads_stay_on_the_calling_thread():
    async def run():
        assert await read_index(threading.get_ident) == threading.get_ident()
        state = cast(ResolveState, SimpleNamespace())
        assert await read_part_index(lambda part: part, state) is state

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [True, False])
def test_part_scan_is_bound_and_only_applied_on_success(cancel):
    state = SimpleNamespace(scope_selection=ScopeState(), shape_held_codes={})
    region = AxisRecord(
        axis="region", rule="example", active="region:members", provenance="default"
    )
    release = cast(Release, SimpleNamespace(release_id="a"))
    request = MemoRequest(Memo(ReplayStore()), {}, "question", "2026-01-01")
    resume = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        caller = threading.get_ident()

        def scan(part):
            loop.call_soon_threadsafe(entered.set)
            assert threading.get_ident() != caller
            assert resume.wait(5)
            assert bound_release_or_none() is release
            assert active_request.get() is request
            part.scope_selection.write(region)
            part.shape_held_codes[1] = "result"
            return "finished"

        token = active_request.set(request)
        try:
            with bound_release(release):
                assert await read_index(bound_release_or_none) is release
                task = asyncio.create_task(read_part_index(scan, cast(ResolveState, state)))
            await asyncio.wait_for(entered.wait(), 5)
            assert not state.scope_selection.records
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                resume.set()
                assert await task == "finished"
        finally:
            resume.set()
            active_request.reset(token)

    # asyncio.run drains the worker even when the awaiting task was cancelled.
    asyncio.run(run())
    assert state.scope_selection.records == ({} if cancel else {"region": region})
    assert state.shape_held_codes == ({} if cancel else {1: "result"})


def test_parsed_scan_yields_to_raw_lookup_on_memo_app():
    from search.engine.region.index_reads import scheduling_index_reads

    async def run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        resume = threading.Event()
        caller = threading.get_ident()

        def scan():
            loop.call_soon_threadsafe(entered.set)
            assert active_request.get() is None
            assert threading.get_ident() != caller
            assert resume.wait(5)

        with scheduling_index_reads(shared_loop=True):
            task = asyncio.create_task(read_index(scan))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            store = ReplayStore()
            store.begin()
            request = MemoRequest(Memo(store), {}, "question", "2026-01-01")
            assert await request.load() is None
            assert not request.failed
            assert not task.done()
        finally:
            resume.set()
            await task
        assert await read_index(threading.get_ident) == caller

    asyncio.run(run())


def test_local_publication_timeout_does_not_disable_healthy_memo(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    async def stalled(fn, *args):
        assert fn is durable_memo._answer_datasets
        await asyncio.Event().wait()

    async def run():
        store = ReplayStore()
        store.begin()
        memo = Memo(store, timeout=0.01)
        writer = MemoRequest(memo, {}, "question", "2026-01-01")
        monkeypatch.setattr(asyncio, "to_thread", stalled)
        await writer.publish(b"{}")
        assert memo.failures == 1
        assert not store.stored()
        reader = MemoRequest(memo, {}, "another", "2026-01-01")
        assert await reader.load() is None
        assert reader.generation == 0
        assert not reader.unavailable

    asyncio.run(run())


def test_expiry_while_encoding_header_never_starts_storage_or_backoff(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    now = 0.0
    key = MemoRequest._key

    def slow_key(self, *args):
        nonlocal now
        now = 2.0
        return key(self, *args)

    async def run():
        store = ReplayStore()
        store.begin()
        memo = Memo(store, timeout=1.0)
        writer = MemoRequest(memo, {}, "question", "2026-01-01")
        monkeypatch.setattr(durable_memo, "monotonic", lambda: now)
        monkeypatch.setattr(MemoRequest, "_key", slow_key)
        await writer.publish(b"{}")
        assert not store.stored()
        assert memo.failures == 1
        assert memo.outage() is None

    asyncio.run(run())
