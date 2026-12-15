"""Cold processes share only the adapter, never local caches or model clients."""

import asyncio
from functools import partial

import pytest

from dfo_apis.search.runtime.durable_memo import Memo, MemoRequest
from dfo_apis.search.runtime.extraction_store import MemoryExtractionStore
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import (
    GenerationReadResult,
    GenerationSourceError,
)
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from tests.apis.search.test_response_cache_e2e import QUERY_A, _SeededLLM, make_request
from tests.apis.search.test_response_cache_e2e import _run as run_resolve

_run = partial(run_resolve, generation=FakeGeneration(token="gen-a"))


class Rows:
    def __init__(self):
        self.rows = {}
        self.writes = []
        self.generation = 1

        self.versions = {}

    async def observe(self, versions, *, expected):
        self.versions.update(versions)
        return True

    async def candidates(self, keys, *, models=()):
        return (
            [self.rows[k] for k in keys if k in self.rows],
            self.generation,
            self.versions.copy(),
        )

    async def put(self, key, payload, **meta):
        self.rows[key] = payload
        self.writes.append(meta)


def resolve(rows, *, query=QUERY_A, disagreeing=None):
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = _SeededLLM(disagreeing=disagreeing, store=MemoryExtractionStore(max_bytes=1000000))
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        result = _run(make_request(query), llm=llm, cache=cache)
    finally:
        current_metrics.reset(token)
    return result, metrics.fields, llm


@pytest.mark.usefixtures("_reset_trace_id")
def test_cross_instance_memo() -> None:
    rows = Rows()
    first, miss, live = resolve(rows)
    assert miss["memo_result"] == "miss"
    assert len(live.extraction_seeds) == 2
    assert {write["kind"] for write in rows.writes} == {"answer", "extraction"}
    query = QUERY_A.replace(" ", "   ")
    second, hit, other = resolve(rows, query=query)
    assert hit["memo_result"] == "hit"
    assert not other.extraction_seeds
    assert second.query_echo.raw_query == query
    assert second.parts == first.parts
    assert second.diagnostics.trace_id != first.diagnostics.trace_id
    assert second.diagnostics.llm_usage["input_tokens"] == 0
    assert "memo_lookup_ms" in hit


def test_disagreement_skips_answer() -> None:
    rows = Rows()
    resolve(rows, disagreeing="birth rate")
    assert not any(w["kind"] == "answer" for w in rows.writes)


@pytest.mark.parametrize("failure", ["error", "stall", "bad_row"])
def test_failed_lookup_serves_model(failure: str) -> None:
    class Broken(Rows):
        async def candidates(self, keys, *, models=()):
            if failure == "bad_row":
                return [b"broken"], 1, {}
            if failure == "stall":
                await asyncio.sleep(30)
            raise OSError

    answer, metrics, llm = resolve(Broken())
    assert metrics["memo_result"] == "fault"
    assert len(llm.extraction_seeds) == 2
    assert answer.status == "definite"


def test_date_and_returned_version() -> None:
    async def run():
        rows = Rows()
        req = MemoRequest(Memo(rows), {}, QUERY_A, "2026-12-13")
        req.note_model("model", "v1")
        await req.publish(b"{}")
        other = MemoRequest(Memo(rows), {}, QUERY_A, "2026-12-14")
        assert await other.load() is None
        req.dated = False
        await req.publish(b"{}")
        assert await other.load() == b"{}"
        observer = MemoRequest(Memo(rows), {}, "other question", "2026-12-14")
        assert await observer.load() is None
        observer.note_model("model", "v2")
        await observer.publish(None)
        assert rows.versions == {"model": "v2"}
        changed = MemoRequest(Memo(rows), {}, QUERY_A, "2026-12-14")
        assert await changed.load() is None

    asyncio.run(run())


def test_purge_invalidates_local_layers() -> None:
    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    rows.rows.clear()
    rows.generation += 1
    result = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert len(llm.extraction_seeds) == 4
    assert not result.query_echo.extract_skipped
    assert rows.writes[-1]["generation"] == 2


def test_cut_read_cannot_publish_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.apis.search.test_response_cache_e2e import _buffered, _cut_withheld_re_read

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows, offline=True)
    fired = _cut_withheld_re_read(monkeypatch)
    _buffered(cache)
    assert fired == ["withheld re-read"]
    assert not any(w["kind"] == "answer" for w in rows.writes)


def test_stream_replays_only_after_done() -> None:
    from dfo_apis.search.models.doors.request import ResolveOptions
    from tests.apis.search.support._harness import member_walk_reader, offline_events
    from tests.apis.search.test_response_cache_sse_bundle import _from_response, _replays
    from tests.fixtures import FakeGraph

    rows = Rows()
    request = make_request(QUERY_A)
    request.response_options = ResolveOptions(include_observations=True)

    def stream(close_after=None, *, graph=None):
        cache = ResponseCache()
        cache.durable = Memo(rows, offline=True)
        return offline_events(
            request,
            response_cache=cache,
            stream_slot_options=True,
            close_after=close_after,
            materialise_graph=graph,
        )

    stream("response")
    assert not rows.rows
    unverified = stream()
    assert any(
        w.code == "membership_unverified"
        for e in unverified
        if e.kind == "response"
        for part in e.response.parts
        for w in part.warnings
    )
    assert not any(w["kind"] == "answer" for w in rows.writes)
    reader = member_walk_reader(FakeGraph())
    first = stream(graph=reader)
    assert any(w["kind"] == "answer" for w in rows.writes)
    second = stream(graph=reader)
    assert _replays(_from_response(first), _from_response(second))
    assert len(second) < len(first)


def test_store_error_preserves_the_computed_answer() -> None:
    class Broken(Rows):
        async def put(self, key, payload, **meta):
            raise OSError

    answer, metrics, _ = resolve(Broken())
    assert answer.status == "definite"
    assert metrics["memo_write"] == "fault"


def test_discovery_invalidates_unversioned_rows() -> None:
    async def run():
        memo = Memo(Rows())
        scope = {"model": "alias"}
        await MemoRequest(memo, scope, QUERY_A, "2026-12-13").publish(b"{}")
        memo.versions["other-binder"] = "v1"
        assert await MemoRequest(memo, scope, QUERY_A, "2026-12-13").load() == b"{}"
        memo.versions["alias"] = "v2"
        assert await MemoRequest(memo, scope, QUERY_A, "2026-12-13").load() is None

    asyncio.run(run())


def test_live_revision_change_cannot_reuse_old_layer_two() -> None:
    from dfo_apis.search.reading.model_reads.extract import Extraction
    from dfo_apis.search.runtime.config import settings
    from dfo_apis.search.runtime.durable_memo import current

    model = settings().engine_model
    cache = ResponseCache()
    cache.durable = Memo(Rows(), {model: "old"})

    class Changed(_SeededLLM):
        async def generate_structured(self, *, prompt, system, schema):
            if schema is Extraction:
                request = current()
                assert request is not None
                request.note_model(model, "new")
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    store = MemoryExtractionStore(max_bytes=1000000)
    _run(make_request(QUERY_A), llm=_SeededLLM(disagreeing="birth rate", store=store), cache=cache)
    assert cache.stats().entries == 1
    _run(make_request(QUERY_A), llm=Changed(disagreeing=None, store=store), cache=cache)
    assert cache.stats().hits == 0
    assert cache.durable.versions[model] == "new"


def test_repeated_faults_do_not_share_local_answers_across_purge() -> None:
    class Broken(Rows):
        async def candidates(self, keys, *, models=()):
            raise OSError

    rows = Broken()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    rows.generation += 1
    result = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert not result.query_echo.extract_skipped
    assert len(llm.extraction_seeds) == 4
    assert not rows.writes


def test_new_dated_answer_survives_old_undated_revision() -> None:
    async def run():
        rows = Rows()

        def request():
            return MemoRequest(Memo(rows), {"model": "engine"}, QUERY_A, "2026-12-13")

        old = request()
        old.dated = False
        old.note_model("engine", "v1")
        await old.publish(b"{}")
        rows.versions["engine"] = "v2"
        fresh = request()
        assert await fresh.load() is None
        await fresh.publish(b'{"new":true}')
        assert await request().load() == b'{"new":true}'

    asyncio.run(run())


def test_shadow_finishing_before_publication_cannot_change_answer_key() -> None:
    from dfo_apis.search.binding.binders.shadow import _detach
    from dfo_apis.search.runtime.durable_memo import active_request, current

    async def comparison():
        if (request := current()) is not None:
            request.note_model("shadow", "jev-revision")

    async def run():
        rows = Rows()
        scope = {"model": "served"}
        served = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-13")
        token = active_request.set(served)
        try:
            await _detach(comparison())
            assert current() is served
            served.note_model("served", "gemini-revision")
            await served.publish(b"{}")
        finally:
            active_request.reset(token)
        assert rows.versions == {"served": "gemini-revision"}
        peer = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-13")
        assert await peer.load() == b"{}"

    asyncio.run(run())


def test_mixer_refresh_or_unknown_stamp_never_reuses_previous_answer():
    rows = Rows()
    generation = FakeGeneration(token="a")

    def calls():
        cache = ResponseCache()
        cache.durable = Memo(rows)
        llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
        run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        return len(llm.extraction_seeds)

    assert calls() == 2
    assert calls() == 0
    generation.advance("b")
    assert calls() == 2
    assert calls() == 0
    before = len(rows.writes)
    generation.set_unknown()
    assert calls() == calls() == 2
    generation.advance("b+c")
    assert calls() == calls() == 2
    assert len(rows.writes) == before


def test_overlapping_resolve_cannot_relabel_an_old_reading():
    async def run():
        rows = Rows()
        app = Memo(rows)

        def request():
            return MemoRequest(app, {"model": "engine"}, QUERY_A, "2026-12-13")

        seed = request()
        seed.note_model("engine", "v1")
        seed.stage_reading("extract", b"v1")
        await seed.publish(None)
        slow = request()
        assert await slow.reading("extract") == b"v1"
        fast = request()
        assert await fast.load() is None
        fast.note_model("engine", "v2")
        await fast.publish(None)
        assert app.versions == rows.versions == {"engine": "v2"}
        slow.note_model("engine", "v2")
        slow.stage_reading("another", b"mixed")
        await slow.publish(b"{}")
        assert slow.mixed and slow.versions == {"engine": "v1"}
        assert len(rows.writes) == 1
        assert await request().load() is None

    asyncio.run(run())


def test_latest_memberships_read_the_pinned_day_even_for_undated_extraction():
    from datetime import date

    from dfo_apis.search.runtime.durable_memo import active_request
    from dfo_apis.search.scope.axes.provider import IdentityWindowLatest, window_days

    async def run():
        rows = Rows()
        req = MemoRequest(Memo(rows), {}, QUERY_A, "2026-12-30", dated=False)
        token = active_request.set(req)
        try:
            assert window_days(IdentityWindowLatest()) == (date(2026, 12, 30),) * 2
        finally:
            active_request.reset(token)
        await req.publish(b"{}")
        assert await req.load() == b"{}"
        assert await MemoRequest(Memo(rows), {}, QUERY_A, "2026-12-31").load() is None

    asyncio.run(run())


def test_lookup_while_new_revision_is_pending_cannot_restore_previous_version():
    async def run():
        rows = Rows()
        app = Memo(rows)

        def request():
            return MemoRequest(app, {"model": "engine"}, QUERY_A, "2026-12-13")

        seed = request()
        seed.note_model("engine", "v1")
        await seed.publish(b'{"answer":"old"}')
        observer = request()
        assert await observer.reading("unused") is None
        observer.note_model("engine", "v2")
        assert await request().load() is None
        assert app.versions == {"engine": "v2"}
        await observer.publish(None)
        assert await request().load() is None
        assert rows.versions == app.versions

    asyncio.run(run())


def test_un_answers_expire_daily_even_when_extract_is_undated():
    async def run():
        app = Memo(Rows())
        scope = {"un_system_enabled": True}
        req = MemoRequest(app, scope, QUERY_A, "2026-12-13", dated=False)
        req.stage_reading("extract", b"reading")
        await req.publish(b'{"answer":"today"}')
        assert await MemoRequest(app, scope, QUERY_A, req.today).load() == b'{"answer":"today"}'
        tomorrow = MemoRequest(app, scope, QUERY_A, "2026-12-14")
        assert await tomorrow.load() is None
        assert await tomorrow.reading("extract") == b"reading"

    asyncio.run(run())


def test_read_plan_uses_request_year():
    from dfo_apis.search.retrieval.plans.read_plan import current_year
    from dfo_apis.search.runtime.durable_memo import active_request

    req = MemoRequest(Memo(Rows()), {}, QUERY_A, "2040-12-31")
    token = active_request.set(req)
    try:
        assert current_year() == 2040
    finally:
        active_request.reset(token)


def test_mixer_advance_during_resolve_prevents_publication():
    generation = FakeGeneration(token="first")

    class Advancing(_SeededLLM):
        async def generate_structured(self, *, prompt, system, schema):
            generation.advance("second")
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = Advancing(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
    result = run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    assert result.status == "definite"
    assert not rows.writes and not cache.stats().entries


def test_recovery_rechecks_a_revision_observed_while_postgres_was_down(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)

    async def run():
        nonlocal now
        rows = Rows()
        app = Memo(rows)

        def request():
            return MemoRequest(app, {"model": "engine"}, QUERY_A, "2026-12-13")

        seed = request()
        seed.note_model("engine", "v1")
        await seed.publish(b"{}")
        assert await request().load() == b"{}"
        app.back_off()
        live = request()
        assert await live.load() is None
        live.note_model("engine", "v2")
        await live.publish(None)
        now += 2
        recovered = request()
        assert await recovered.load() is None
        recovered.note_model("engine", "v2")
        await recovered.publish(None)
        assert rows.versions == {"engine": "v2"}
        assert await request().load() is None

    asyncio.run(run())


def test_delayed_old_reply_cannot_clear_an_outage_revision_change(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)

    async def run():
        nonlocal now
        app = Memo(Rows())

        def request():
            return MemoRequest(app, {"model": "engine"}, QUERY_A, "2026-12-13")

        seed = request()
        seed.note_model("engine", "v1")
        await seed.publish(b"{}")
        assert await request().load() == b"{}"
        app.back_off()
        slow, fast = request(), request()
        assert await slow.load() is None
        assert await fast.load() is None
        fast.note_model("engine", "v2")
        slow.note_model("engine", "v1")
        now += 2
        recovered = request()
        assert await recovered.load() is None
        recovered.note_model("engine", "v2")
        await recovered.publish(None)
        assert not app.unconfirmed
        assert app.versions == {"engine": "v2"}
        assert await request().load() is None

    asyncio.run(run())


def test_outage_observation_invalidates_already_started_resolves(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)

    async def run():
        nonlocal now
        rows = Rows()
        app = Memo(rows)

        def request():
            return MemoRequest(app, {"model": "engine"}, QUERY_A, "2026-12-13")

        seed = request()
        seed.note_model("engine", "v1")
        seed.stage_reading("extract", b"v1")
        await seed.publish(None)
        reader, writer = request(), request()
        assert await reader.load() is None
        assert await writer.reading("extract") == b"v1"
        app.back_off()
        live = request()
        assert await live.load() is None
        live.note_model("engine", "v2")
        now += 2
        assert await reader.reading("extract") is None
        await writer.publish(b"{}")
        assert not writer.can_share
        assert len(rows.writes) == 1

    asyncio.run(run())


def test_cancelled_lookup_is_not_a_completed_miss():
    async def run():
        started = asyncio.Event()

        class Blocked(Rows):
            async def candidates(self, keys, *, models=()):
                started.set()
                await asyncio.Event().wait()

        metrics = RequestMetrics()
        token = current_metrics.set(metrics)
        try:
            request = MemoRequest(Memo(Blocked()), {}, QUERY_A, "2026-12-13")
            task = asyncio.create_task(request.load())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert metrics.fields["memo_result"] == "fault"
        finally:
            current_metrics.reset(token)

    asyncio.run(run())


class _Release:
    """A release pointer that stays on `rev-a`."""

    def request_revision(self) -> str:
        return "rev-a"

    def before_serve(self, callback):
        return lambda: None

    def on_swap(self, callback):
        return lambda: None


class _Mixer:
    def __init__(self, token: str | None) -> None:
        self.token = token

    def read(self) -> GenerationReadResult:
        if self.token is None:
            raise GenerationSourceError("unreachable")
        return GenerationReadResult(token=self.token)


def _following_release(mixer: _Mixer) -> GraphGeneration:
    generation = GraphGeneration(source=mixer, release=_Release(), clock=lambda: 0.0)
    generation.refresh_now()
    return generation


@pytest.mark.parametrize(
    ("live", "admitted"),
    [("rev-a", True), ("rev-a+rev-b", False), ("rev-b", False), (None, False)],
    ids=["matched", "split", "changed", "unknown"],
)
def test_a_stamp_following_the_release_admits_the_memo_only_while_the_mixer_serves_it(
    live, admitted
):
    rows = Rows()
    generation = _following_release(_Mixer(live))
    assert generation.stamp().token == "rev-a"

    def calls():
        cache = ResponseCache()
        cache.durable = Memo(rows)
        llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
        metrics = RequestMetrics()
        token = current_metrics.set(metrics)
        try:
            run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        finally:
            current_metrics.reset(token)
        return len(llm.extraction_seeds), metrics.fields.get("memo_result")

    if admitted:
        assert calls() == (2, "miss")
        assert rows.writes
        assert calls() == (0, "hit")
    else:
        # A refused admission looks nothing up.
        assert calls() == calls() == (2, None)
        assert not rows.writes


def test_a_mixer_read_older_than_one_poll_interval_admits_the_memo_after_an_awaited_poll():
    """Requests more than a poll interval apart find an old read; the check polls the mixer and
    waits for it."""
    mixer = _Mixer("rev-a")
    now = [0.0]
    generation = GraphGeneration(source=mixer, release=_Release(), clock=lambda: now[0])
    generation.refresh_now()
    now[0] = 61.0
    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    finally:
        current_metrics.reset(token)

    assert metrics.fields.get("memo_result") == "miss"
    assert rows.writes


def test_a_mixer_change_under_an_unchanged_release_prevents_publication():
    mixer = _Mixer("rev-a")
    generation = _following_release(mixer)

    class Advancing(_SeededLLM):
        async def generate_structured(self, *, prompt, system, schema):
            mixer.token = "rev-b"
            generation.refresh_now()
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = Advancing(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
    result = run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    assert result.status == "definite"
    assert generation.stamp().token == "rev-a"
    assert not rows.writes and not cache.stats().entries


def test_a_mixer_change_after_lookup_refuses_the_stored_answer():
    mixer = _Mixer("rev-a")
    generation = _following_release(mixer)
    rows = Rows()

    def calls(memo):
        cache = ResponseCache()
        cache.durable = memo
        llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
        run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        return len(llm.extraction_seeds)

    assert calls(Memo(rows)) == 2

    class Moving(Rows):
        async def candidates(self, keys, *, models=()):
            mixer.token = "rev-b"
            generation.refresh_now()
            return await rows.candidates(keys, models=models)

    moving = Moving()
    moving.put = rows.put
    assert calls(Memo(moving)) == 2
