"""Cold processes share only the adapter, never local caches or model clients."""

import asyncio
from datetime import timedelta
from functools import partial

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.binding.stated_words_read import StatedWord, StatedWordsOutput
from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.durable_memo import Memo, MemoRequest
from dfo_apis.search.runtime.errors import LLMOutputRefused
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import (
    GenerationReadResult,
    GenerationSourceError,
)
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from search.engine import core, response_cache_flow
from search.engine.core import resolve_async
from search.engine.response_cache_keys import layer1_key
from tests.apis.search import test_pool_election as pool_election
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    member_walk_reader,
    observe_answer,
    wire_parts,
)
from tests.apis.search.support._reading import ReadingLLM, entity, target
from tests.apis.search.test_response_cache_e2e import QUERY_A, PinnedReader, make_request
from tests.apis.search.test_response_cache_e2e import _run as run_resolve
from tests.apis.search.test_response_cache_flow import _READING, READER, make_scope
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("_related_reads_inline")

_run = partial(run_resolve, generation=FakeGeneration(token="gen-a"))


class Rows:
    def __init__(self):
        self.rows = {}
        self.writes = []
        self.generation = 1

    async def candidates(self, keys):
        return [self.rows[k] for k in keys if k in self.rows], self.generation

    async def put(self, key, payload, **meta):
        self.rows[key] = payload
        self.writes.append(meta)


def resolve(rows, *, query=QUERY_A, llm=None, cache=None):
    cache = cache or ResponseCache()
    cache.durable = cache.durable or Memo(rows)
    llm = llm or PinnedReader()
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
    assert live.queries == [QUERY_A]
    (write,) = rows.writes
    (part,) = first.parts
    named = {part.spec.spec_id}
    # A purge by dataset finds the row through these ids.
    assert named <= set(write["datasets"])
    query = QUERY_A.replace(" ", "   ")
    second, hit, other = resolve(rows, query=query)
    assert hit["memo_result"] == "hit"
    assert not other.queries
    assert second.query_echo.raw_query == query
    assert wire_parts(second) == wire_parts(first)
    assert second.diagnostics.trace_id != first.diagnostics.trace_id
    assert second.diagnostics.llm_usage["input_tokens"] == 0
    assert "memo_lookup_ms" in hit


class _RefusedBinder(PinnedReader):
    """Reads every query as `PinnedReader` does, and gets bind replies the schema refuses."""

    async def generate_structured(self, *, prompt, system, schema):
        if issubclass(schema, _UniversalBindOutput):
            raise LLMOutputRefused("a binding that names no value")
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


class _RefusedReader(PinnedReader):
    """Reads every query as `reading`, or as one the contract refuses when it is None."""

    def __init__(self, reading=None) -> None:
        super().__init__()
        self._answers = ReadingLLM(reading or {})
        self._refuses = reading is None

    async def generate_structured(self, *, prompt, system, schema):
        if self._refuses and schema is Target:
            self.queries.append(QUERY_A)
            raise LLMOutputRefused("a reading the contract refuses")
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.parametrize(
    ("refusing", "warned"),
    [
        (_RefusedReader, False),
        # Past the door's 128-character cap on an entity's text.
        (
            partial(
                _RefusedReader,
                target(measures=["aid"], entities=[entity("European Union " * 10, "origin")]),
            ),
            False,
        ),
        (_RefusedBinder, True),
    ],
    ids=["reading_by_the_contract", "reading_by_the_parsed_door", "bind_by_the_schema"],
)
def test_an_answer_on_a_refused_sample_stays_in_its_instance(refusing, warned) -> None:
    """One sample the contract, the door or the bind schema refuses says nothing of the next,
    so a second instance asks the model for itself. The instance that asked keeps its answer."""
    rows, cache = Rows(), ResponseCache()
    refused, _, reader = resolve(rows, llm=refusing(), cache=cache)
    (part,) = refused.parts
    assert part.no_data.reason == "variable_not_resolved"
    assert ("degenerate_binding_detected" in [w.code for w in part.warnings]) is warned
    assert reader.queries == [QUERY_A]
    assert not rows.writes
    repeated, _, local = resolve(rows, cache=cache)
    assert (repeated.parts, local.queries) == (refused.parts, [])

    answer, metrics, other = resolve(rows)
    assert metrics["memo_result"] == "miss"
    assert (answer.status, other.queries) == ("definite", [QUERY_A])
    assert len(rows.writes) == 1


class _LiteracyModel(LLM):
    """Reads "literacy rate in Kenya" and elects the UN variable where a menu lists it. With
    `refuses_un_pass`, the bind schema refuses its reply to each menu that lists no variable
    of ours: the UN pass, which runs when our variable has no data."""

    def __init__(self, *, refuses_un_pass: bool) -> None:
        super().__init__(seed=1)
        self._elects = pool_election.ElectLLM(pool_election._UN)
        self._refuses_un_pass = refuses_un_pass
        # A list, which the copies `uncached` makes share.
        self.binds = []

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            reading = target(measures=["literacy rate"], entities=["Kenya"])
            return Target.model_validate(reading), {}
        if schema is StatedWordsOutput:
            # An unrated word marks the answer degraded, which no cache stores.
            return StatedWordsOutput(words=[StatedWord(index=i, stated=True) for i in range(4)]), {}
        if issubclass(schema, _UniversalBindOutput):
            self.binds.append(schema)
            ours = any(pool_election.OURS in block for block in pool_election.menu_blocks(prompt))
            if self._refuses_un_pass and not ours:
                raise LLMOutputRefused("a binding that names no value")
        return await self._elects.generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)
@pytest.mark.parametrize("refused", [True, False], ids=["un_pass_refused", "every_bind_accepted"])
def test_an_answer_whose_second_pass_was_refused_stays_in_its_instance(refused, monkeypatch):
    """The answer keeps our pass's `no_observations` and warns of no refused bind, since the UN
    pass that was refused does not stand. Neither it nor a repeat in the same instance, with
    the layer-1 entry and the memo row gone, reaches the shared memo. With every bind accepted
    the one run writes one row, and layer 2 serves the repeat."""
    layer1_keys = set()

    def noting(**kwargs):
        key = layer1_key(**kwargs)
        layer1_keys.add(key)
        return key

    monkeypatch.setattr(response_cache_flow, "layer1_key", noting)
    rows, cache = Rows(), ResponseCache()
    cache.durable = Memo(rows)
    llm = _LiteracyModel(refuses_un_pass=refused)

    def ask():
        (part,) = _run(
            make_request("literacy rate in Kenya"),
            llm=llm,
            cache=cache,
            graph=pool_election._graph(),
            sdmx=EMPTY_SDMX,
        ).parts
        return part

    part = ask()
    assert len(llm.binds) == 2
    if refused:
        assert part.no_data.reason == "no_observations"
        assert part.warnings == []
    else:
        assert part.status == "definite"
    assert len(rows.writes) == (0 if refused else 1)

    rows.rows.clear()
    for key in layer1_keys & set(cache._store):
        del cache._store[key]
    assert ask().status == part.status
    assert len(llm.binds) == (4 if refused else 2)
    assert len(rows.writes) == (0 if refused else 2)


class _BreachingBinder(GeminiBinder):
    """Runs the house policies, then raises for a reply the bind schema refuses."""

    async def bind(self, request, *, llm):
        request.apply_policies(PolicyPool(measuring=(0,)))
        raise LLMOutputRefused("a binding that names no value")


def test_a_refused_bind_that_breaks_the_policy_contract_stays_in_its_instance(monkeypatch):
    """The part refuses for the breach, with no warning of the refused reply."""
    monkeypatch.setattr(core, "configured_binder", lambda _text: _BreachingBinder())
    rows = Rows()
    answer, _, _ = resolve(rows)
    (part,) = answer.parts
    assert part.no_data.reason == "variable_not_resolved"
    assert part.warnings == []
    assert not rows.writes


@pytest.mark.parametrize("refused", [True, False])
def test_a_follower_of_a_refused_run_writes_no_memo_row(refused) -> None:
    """A request waiting on layer 2 takes the leader's answer. It writes the memo under its own
    query only where the leader had no sample refused."""
    answer, _, _ = resolve(Rows())

    async def run() -> Rows:
        rows, cache = Rows(), ResponseCache()
        cache.durable = Memo(rows)
        generation = FakeGeneration(token="gen-a")
        leader, follower = (make_scope(cache, generation=generation) for _ in range(2))
        for scope, query in ((leader, "one wording"), (follower, "another wording")):
            assert await scope.lookup_raw(query, reader=READER) is None
            await scope.note_reader(READER)
        assert await leader.lookup_parsed_input(_READING) is None
        waiting = asyncio.create_task(follower.lookup_parsed_input(_READING))
        await asyncio.sleep(0)
        assert not waiting.done()
        leader.durable.sample_refused = refused
        await observe_answer(leader, answer)
        served = await waiting
        assert served is not None
        await observe_answer(follower, served)
        return rows

    assert len(asyncio.run(run()).writes) == (0 if refused else 2)


@pytest.mark.parametrize("dated", [True, False])
def test_only_an_answer_whose_reading_states_a_date_expires_at_midnight(dated) -> None:
    """With the UN deployment off, since an answer that may read it is kept for its day."""
    from unittest.mock import patch

    from dfo_apis.search.runtime import durable_memo
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from tests.apis.search.support._reading import date as stated_date
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
    from tests.fixtures import PINNED_DATE, datetime_on

    class Reader(PinnedReader):
        def __init__(self) -> None:
            super().__init__()
            dates = [stated_date("latest")] if dated else []
            reading = target(measures=["fertility rate"], entities=["Kenya"], dates=dates)
            self._answers = ReadingLLM(reading)

        async def generate_structured(self, *, prompt, system, schema):
            if issubclass(schema, _UniversalBindOutput):
                return schema(chosen_shape_index=0), None
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    rows = Rows()

    def read_on(day) -> int:
        cache = ResponseCache()
        cache.durable = Memo(rows)
        llm = Reader()
        on_day = datetime_on(day)
        with (
            bound_catalogue(FakeCatalogue(un_system_enabled=False)),
            patch.object(durable_memo, "datetime", on_day),
            patch.object(core, "datetime", on_day),
        ):
            asyncio.run(
                resolve_async(
                    make_request(QUERY_A),
                    graph=FakeGraph(),
                    llm=llm,
                    sdmx=EMPTY_SDMX,
                    response_cache=cache,
                    generation=FakeGeneration(token="gen-a"),
                    materialise_graph=member_walk_reader(FakeGraph()),
                )
            )
        return len(llm.queries)

    tomorrow = PINNED_DATE + timedelta(days=1)
    assert [read_on(PINNED_DATE), read_on(PINNED_DATE)] == [1, 0]
    assert read_on(tomorrow) == (1 if dated else 0)


def test_fallback_answer_is_not_stored_for_the_parser_service(monkeypatch) -> None:
    """With a parser service configured the memo is keyed on it, so an answer whose query
    the Gemini fallback read after the service failed stays out of the memo."""
    from dfo_apis.search.runtime.clients import parser_service
    from dfo_apis.search.runtime.config import settings

    async def failing(*args, **kwargs):
        raise parser_service.ParserUnavailable("server", status=503)

    monkeypatch.setattr(settings(), "parser_service_url", "https://parser.example")
    monkeypatch.setattr(parser_service, "parse", failing)
    rows = Rows()
    answer, metrics, llm = resolve(rows)
    assert answer.status == "definite"
    assert metrics["memo_result"] == "miss"
    assert llm.queries == [QUERY_A]
    assert not rows.writes


@pytest.mark.parametrize("failure", ["error", "stall", "bad_row"])
def test_failed_lookup_serves_model(failure: str) -> None:
    class Broken(Rows):
        async def candidates(self, keys):
            if failure == "bad_row":
                return [b"broken"], 1
            if failure == "stall":
                await asyncio.sleep(30)
            raise OSError

    answer, metrics, llm = resolve(Broken())
    assert metrics["memo_result"] == "fault"
    assert len(llm.queries) == 1
    assert answer.status == "definite"


def test_date_and_configured_model() -> None:
    async def run():
        rows = Rows()
        scope = {"model": "v1"}
        req = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-13")
        await req.publish(b"{}")
        other = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-14")
        assert await other.load() is None
        req.dated = False
        await req.publish(b"{}")
        assert await other.load() == b"{}"
        changed = MemoRequest(Memo(rows), {"model": "v2"}, QUERY_A, "2026-12-14")
        assert await changed.load() is None

    asyncio.run(run())


def test_purge_invalidates_local_layers() -> None:
    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = PinnedReader()
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    rows.rows.clear()
    rows.generation += 1
    result = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert len(llm.queries) == 2
    assert not result.query_echo.extract_skipped
    assert rows.writes[-1]["generation"] == 2


@pytest.fixture
def pinned_recording(monkeypatch):
    from tests.fixtures import FakeLLM

    monkeypatch.setattr(FakeLLM, "model_name", "fixture-model", raising=False)


@pytest.mark.usefixtures("pinned_recording")
def test_cut_read_cannot_publish_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.apis.search.test_response_cache_e2e import _buffered, _cut_withheld_re_read

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows, offline=True)
    fired = _cut_withheld_re_read(monkeypatch)
    _buffered(cache)
    assert fired == ["withheld re-read"]
    assert not rows.writes


@pytest.mark.usefixtures("pinned_recording")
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
    assert not rows.writes
    reader = member_walk_reader(FakeGraph())
    first = stream(graph=reader)
    assert rows.writes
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


def test_foreign_payload_cannot_be_served_under_a_new_pin():
    async def run():
        rows = Rows()
        old = MemoRequest(Memo(rows), {"model": "old"}, QUERY_A, "2026-12-13")
        new = MemoRequest(Memo(rows), {"model": "new"}, QUERY_A, "2026-12-13")
        await old.publish(b"{}")
        rows.rows[new._key(new.today)] = next(iter(rows.rows.values()))
        assert await new.load() is None
        assert not new.failed

    asyncio.run(run())


def test_changed_pin_cannot_reuse_old_layer_two(monkeypatch) -> None:
    from dfo_apis.search.runtime.config import settings

    cache = ResponseCache()
    cache.durable = Memo(Rows())
    _run(make_request(QUERY_A), llm=PinnedReader(), cache=cache)
    assert cache.stats().entries == 2
    monkeypatch.setattr(settings(), "engine_model", "new-pin")
    _run(make_request(QUERY_A), llm=PinnedReader(), cache=cache)
    assert cache.stats().hits == 0


def test_repeated_faults_do_not_share_local_answers_across_purge() -> None:
    class Broken(Rows):
        async def candidates(self, keys):
            raise OSError

    rows = Broken()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = PinnedReader()
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    rows.generation += 1
    result = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert not result.query_echo.extract_skipped
    assert len(llm.queries) == 2
    assert not rows.writes


def test_new_dated_answer_survives_old_undated_revision() -> None:
    async def run():
        rows = Rows()

        def request(model):
            return MemoRequest(Memo(rows), {"model": model}, QUERY_A, "2026-12-13")

        old = request("v1")
        old.dated = False
        await old.publish(b"{}")
        fresh = request("v2")
        assert await fresh.load() is None
        await fresh.publish(b'{"new":true}')
        assert await request("v2").load() == b'{"new":true}'

    asyncio.run(run())


def test_shadow_finishing_before_publication_cannot_change_answer_key() -> None:
    from dfo_apis.search.binding.binders.shadow import _detach
    from dfo_apis.search.runtime.durable_memo import active_request, current

    async def comparison():
        assert current() is None

    async def run():
        rows = Rows()
        scope = {"model": "served"}
        served = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-13")
        token = active_request.set(served)
        try:
            await _detach(comparison())
            assert current() is served
            await served.publish(b"{}")
        finally:
            active_request.reset(token)
        peer = MemoRequest(Memo(rows), scope, QUERY_A, "2026-12-13")
        assert await peer.load() == b"{}"

    asyncio.run(run())


def test_mixer_refresh_or_unknown_stamp_never_reuses_previous_answer():
    rows = Rows()
    generation = FakeGeneration(token="a")

    def calls():
        cache = ResponseCache()
        cache.durable = Memo(rows)
        llm = PinnedReader()
        run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        return len(llm.queries)

    assert calls() == 1
    assert calls() == 0
    generation.advance("b")
    assert calls() == 1
    assert calls() == 0
    before = len(rows.writes)
    generation.set_unknown()
    assert calls() == calls() == 1
    generation.advance("b+c")
    assert calls() == calls() == 1
    assert len(rows.writes) == before


def test_overlapping_deployments_cannot_relabel_an_old_answer():
    async def run():
        rows = Rows()

        def request(pin):
            return MemoRequest(Memo(rows), {"model": pin}, QUERY_A, "2026-12-13")

        slow, fast = request("v1"), request("v2")
        assert await slow.load() is None
        assert await fast.load() is None
        await fast.publish(b'{"new":true}')
        await slow.publish(b'{"old":true}')
        assert await request("v2").load() == b'{"new":true}'
        assert await request("v1").load() == b'{"old":true}'

    asyncio.run(run())


def test_latest_memberships_read_the_pinned_day_even_for_undated_reading():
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


def test_un_answers_expire_daily_even_when_the_reading_is_undated():
    async def run():
        app = Memo(Rows())
        scope = {"un_system_enabled": True}
        req = MemoRequest(app, scope, QUERY_A, "2026-12-13", dated=False)
        await req.publish(b'{"answer":"today"}')
        assert await MemoRequest(app, scope, QUERY_A, req.today).load() == b'{"answer":"today"}'
        tomorrow = MemoRequest(app, scope, QUERY_A, "2026-12-14")
        assert await tomorrow.load() is None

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


@pytest.mark.parametrize("zone", ["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def test_latest_memberships_read_the_utc_day_on_a_host_far_from_utc(monkeypatch, zone):
    """Without a memo, today is the request's day, else the UTC day now
    (`durable_memo.today`). Hosts at UTC+14 and UTC-11, whose local days differ at every
    hour, read the same day."""
    import time
    from datetime import UTC, date, datetime

    from dfo_apis.search.runtime.durable_memo import request_day
    from dfo_apis.search.scope.axes.provider import IdentityWindowLatest, window_days

    with monkeypatch.context() as zoned:
        zoned.setenv("TZ", zone)
        time.tzset()
        before = datetime.now(UTC).date()
        first, last = window_days(IdentityWindowLatest())
        after = datetime.now(UTC).date()
        token = request_day.set(date(2040, 2, 29))
        try:
            held = window_days(IdentityWindowLatest())
        finally:
            request_day.reset(token)
    time.tzset()
    assert first == last
    assert first in {before, after}
    assert held == (date(2040, 2, 29),) * 2


def test_mixer_advance_during_resolve_prevents_publication():
    generation = FakeGeneration(token="first")

    class Advancing(PinnedReader):
        async def generate_structured(self, *, prompt, system, schema):
            generation.advance("second")
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = Advancing()
    result = run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    assert result.status == "definite"
    assert not rows.writes and not cache.stats().entries


def test_recovery_preserves_model_isolation_and_rejects_delayed_outage_writes(monkeypatch):
    from dfo_apis.search.runtime import durable_memo

    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)

    async def run():
        nonlocal now
        rows = Rows()
        app = Memo(rows)

        def request(pin):
            return MemoRequest(app, {"model": pin}, QUERY_A, "2026-12-13")

        await request("v1").publish(b"{}")
        assert await request("v1").load() == b"{}"
        app.back_off()
        slow, fast = request("v1"), request("v2")
        assert await slow.load() is None and slow.unavailable
        assert await fast.load() is None and fast.unavailable
        now += 2
        recovered = request("v2")
        assert await recovered.load() is None and not recovered.failed
        await recovered.publish(b'{"new":true}')
        await slow.publish(b"delayed")
        await fast.publish(b"delayed")
        assert len(rows.writes) == 2
        assert await request("v2").load() == b'{"new":true}'
        assert await request("v1").load() == b"{}"

    asyncio.run(run())


def test_cancelled_lookup_is_not_a_completed_miss():
    async def run():
        started = asyncio.Event()

        class Blocked(Rows):
            async def candidates(self, keys):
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
        llm = PinnedReader()
        metrics = RequestMetrics()
        token = current_metrics.set(metrics)
        try:
            run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        finally:
            current_metrics.reset(token)
        return len(llm.queries), metrics.fields.get("memo_result")

    if admitted:
        assert calls() == (1, "miss")
        assert rows.writes
        assert calls() == (0, "hit")
    else:
        # A refused admission looks nothing up.
        assert calls() == calls() == (1, None)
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
    llm = PinnedReader()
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

    class Advancing(PinnedReader):
        async def generate_structured(self, *, prompt, system, schema):
            mixer.token = "rev-b"
            generation.refresh_now()
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)

    rows = Rows()
    cache = ResponseCache()
    cache.durable = Memo(rows)
    llm = Advancing()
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
        llm = PinnedReader()
        run_resolve(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
        return len(llm.queries)

    assert calls(Memo(rows)) == 1

    class Moving(Rows):
        async def candidates(self, keys):
            mixer.token = "rev-b"
            generation.refresh_now()
            return await rows.candidates(keys)

    moving = Moving()
    moving.put = rows.put
    assert calls(Memo(moving)) == 1


def test_injected_engine_pin_controls_answers():
    rows = Rows()

    def serve(model, cache):
        cache.durable = Memo(rows)
        llm = PinnedReader()
        llm._model = model
        _run(make_request(QUERY_A), llm=llm, cache=cache)
        return len(llm.queries)

    assert serve("pin-one", ResponseCache()) == 1
    assert serve("pin-two", ResponseCache()) == 1
    assert serve("pin-one", ResponseCache()) == 0
    assert serve("pin-two", ResponseCache()) == 0
    local = ResponseCache()
    before = len(rows.writes)
    assert serve("gemini-flash-lite-latest", local) == 1
    rows.generation += 1
    assert serve("gemini-flash-lite-latest", local) == 1
    assert len(rows.writes) == before
    assert local.stats().entries == 0


def test_injected_client_without_pin_cannot_consume_or_publish_answers():
    rows = Rows()
    resolve(rows)
    before = len(rows.writes)
    cache = ResponseCache()
    cache.durable = Memo(rows)
    client = PinnedReader()

    class Wrapper:
        async def generate_structured(self, **kwargs):
            return await client.generate_structured(**kwargs)

    for _ in range(2):
        result = _run(make_request(QUERY_A), llm=Wrapper(), cache=cache)
        assert not result.query_echo.extract_skipped
    assert len(client.queries) == 2
    assert len(rows.writes) == before
    assert not cache.stats().entries


def test_injected_gemini_uses_the_serving_pin_and_thinking_level(monkeypatch):
    from dfo_apis.search.runtime.config import settings

    monkeypatch.setattr(settings(), "engine_model", "gemini-flash-lite-latest")
    rows = Rows()

    def serve(level):
        cache = ResponseCache()
        cache.durable = Memo(rows)
        llm = PinnedReader()
        llm._model = "serving-pin"
        llm._thinking_level = level
        _run(make_request(QUERY_A), llm=llm, cache=cache)
        return len(llm.queries)

    assert serve("low") == 1
    assert serve("low") == 0
    assert serve("high") == 1
    assert serve("high") == 0
