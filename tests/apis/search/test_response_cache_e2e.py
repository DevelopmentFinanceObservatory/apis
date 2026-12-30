"""Pins both response-cache layers through the offline request path."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest

from dfo_apis.search.binding import binder_choice
from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.runtime.clients import jev_client, parser_service
from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, note_degraded_read
from dfo_apis.search.runtime.errors import GraphInfraError, LLMOutputRefused
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.platform.generation.fake import (
    FakeGeneration,
)
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from search.engine import core, response_cache_flow
from search.engine.core import ResolveRecord, resolve_async, resolve_events
from search.engine.events import DoneEvent, ResponseEvent
from search.engine.response_cache_keys import interpreted_key
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._binders import FakeAsk, elected_reply
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    make_request,
    member_walk_reader,
    offline_events,
    wire_parts,
)
from tests.apis.search.support._reading import ReadingLLM, entity, target
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


QUERY_A = "fertility rate in Kenya"
QUERY_B = "fertility rate for Kenya"


class CountingLLM:
    """Count schema calls and assign distinct usage totals to each call."""

    def __init__(self, inner: FakeLLM) -> None:
        self._inner = inner
        self.calls: list[str] = []

    async def generate_structured(self, *, prompt: str, system: str, schema):
        self.calls.append(schema.__name__)
        parsed, _usage = await self._inner.generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        usage = {"input_tokens": 1000 + len(self.calls), "output_tokens": 0, "cached_tokens": 0}
        return parsed, usage


# The reading of each raw-text query the tests post; bind answers from the recorded bank.
READINGS = {
    QUERY_A: target(measures=["fertility rate"], entities=["Kenya"]),
    QUERY_B: target(measures=["fertility rate"], entities=["Kenya"]),
    "population of Kenya": target(measures=["population"], entities=["Kenya"]),
    "total population India": target(measures=["total population"], entities=["India"]),
}


def reader() -> ReadingLLM:
    """Reads each query of `READINGS` as its reading, and answers the rest from the bank."""
    return ReadingLLM(READINGS, per_query=True)


class PinnedReader(LLM):
    """The readings of `reader()` and the recorded bank under this client's own model.
    `queries` lists each query it read."""

    def __init__(self) -> None:
        super().__init__(seed=1)
        self._answers = reader()

    @property
    def queries(self) -> list[str]:
        return self._answers.queries

    async def generate_structured(self, *, prompt: str, system: str, schema):
        return await self._answers.generate_structured(prompt=prompt, system=system, schema=schema)


class AliasedLLM(ReadingLLM):
    """Reads an alias query as the canonical query's reading."""

    def __init__(self, *, alias_query: str, canonical_query: str) -> None:
        reading = READINGS[canonical_query]
        super().__init__({alias_query: reading, canonical_query: reading}, per_query=True)


def _run(
    request: ResolveRequest,
    *,
    llm,
    cache: ResponseCache | None,
    graph: FakeGraph | None = None,
    sdmx=EMPTY_SDMX,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    materialise_graph: FakeMintGraphReader | None = None,
    record: ResolveRecord | None = None,
):
    """Run `resolve_async` with offline fakes and a pinned date. The mint's member walk reads
    `graph` unless `materialise_graph` replaces it."""
    graph = graph if graph is not None else FakeGraph()
    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        return asyncio.run(
            resolve_async(
                request,
                identity_version="spec1",
                graph=graph,
                llm=llm,
                sdmx=sdmx,
                response_cache=cache,
                generation=generation,
                record=record,
                materialise_graph=(
                    materialise_graph
                    if materialise_graph is not None
                    else member_walk_reader(graph)
                ),
            )
        )


def test_identical_requests_share_one_warm_cache():
    """Two identical requests cost two LLM calls in total, not four: one reading and one
    bind on the first, none on the second."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"]
    assert r1.status == "definite"
    assert r2.status == "definite"
    assert wire_parts(r2) == wire_parts(r1)


def test_a_fallback_answer_is_not_stored_for_the_parser_service(monkeypatch, search_settings):
    """With a parser service configured layer 1 is keyed on it, so an answer whose query the
    Gemini fallback read after the service failed is not stored there: a repeat asks the
    service again."""
    asked = []

    async def failing(*args, **kwargs):
        asked.append(QUERY_A)
        raise parser_service.ParserUnavailable("server", status=503)

    search_settings(parser_service_url="https://parser.example")
    monkeypatch.setattr(parser_service, "parse", failing)
    llm, cache = PinnedReader(), ResponseCache()
    first = _run(make_request(QUERY_A), llm=llm, cache=cache)
    second = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert first.status == second.status == "definite"
    assert not second.query_echo.extract_skipped
    assert len(asked) == len(llm.queries) == 2


class _RefusedBinder(PinnedReader):
    """Reads every query as `PinnedReader` does, and gets bind replies the schema refuses."""

    async def generate_structured(self, *, prompt: str, system: str, schema):
        if issubclass(schema, _UniversalBindOutput):
            raise LLMOutputRefused("a binding that names no value")
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


class _RefusedReader(PinnedReader):
    """Reads every query as one the parsed door refuses: past its 128-character cap on an
    entity's text."""

    def __init__(self) -> None:
        super().__init__()
        self._answers = ReadingLLM(
            target(measures=["aid"], entities=[entity("European Union " * 10, "origin")])
        )


@pytest.mark.parametrize(
    ("refusing", "warned"),
    [(_RefusedReader, False), (_RefusedBinder, True)],
    ids=["reading_by_the_parsed_door", "bind_by_the_schema"],
)
def test_an_answer_on_a_refused_sample_is_served_again_from_the_cache(refusing, warned):
    cache = ResponseCache()
    refused = _run(make_request(QUERY_A), llm=refusing(), cache=cache)
    (part,) = refused.parts
    assert part.no_data.reason == "variable_not_resolved"
    assert ("degenerate_binding_detected" in [w.code for w in part.warnings]) is warned
    other = PinnedReader()
    assert _run(make_request(QUERY_A), llm=other, cache=cache).parts == refused.parts
    assert other.queries == []


class _BreachingBinder(GeminiBinder):
    """Runs the house policies, then raises for a reply the bind schema refuses."""

    async def bind(self, request, *, llm):
        request.apply_policies(PolicyPool(measuring=(0,)))
        raise LLMOutputRefused("a binding that names no value")


def test_a_refused_bind_that_breaks_the_policy_contract_refuses_for_the_breach(monkeypatch):
    """The part warns of no refused reply."""
    monkeypatch.setattr(core, "configured_binder", lambda _text: _BreachingBinder())
    (part,) = _run(make_request(QUERY_A), llm=PinnedReader(), cache=None).parts
    assert part.no_data.reason == "variable_not_resolved"
    assert part.warnings == []


def test_differently_worded_single_variable_queries_keep_separate_results():
    """The full query grounds graph values, so matching readings can answer differently."""
    llm = CountingLLM(AliasedLLM(alias_query=QUERY_B, canonical_query=QUERY_A))
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    r2 = _run(make_request(QUERY_B), llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2

    # Each response retains its request's wording.
    assert r2.query_echo.raw_query == QUERY_B
    assert r1.query_echo.raw_query == QUERY_A

    # Diagnostics report this request's trace and LLM usage.
    assert r2.diagnostics.trace_id != r1.diagnostics.trace_id
    assert r2.diagnostics.llm_usage != r1.diagnostics.llm_usage
    assert r2.diagnostics.llm_usage is not None and r1.diagnostics.llm_usage is not None
    assert r1.status == r2.status == "definite"
    assert r1.rendered_sentence == r2.rendered_sentence


def test_buffered_include_observations_is_cached():
    """A buffered request carries its observations in the response it stores, so two
    identical requests cost one reading and one bind, and the hit equals
    the fresh answer except for its timing."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    request = ResolveRequest(
        input=RawTextInput(query=QUERY_A),
        response_options=ResolveOptions(include_observations=True),
    )
    r1 = _run(request, llm=llm, cache=cache)
    r2 = _run(request, llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"]
    assert r1.status == "definite"
    assert wire_parts(r2) == wire_parts(r1)
    assert set(r2.diagnostics.timing_ms.by_step or {}) == {"coverage", "response_cache_layer1"}


def test_a_transport_with_trailing_events_replays_its_bundle():
    """Over SSE, observations stream after the response event. The scope stores the whole
    event bundle at `done`, and an identical streamed request replays it without a model
    call, trailing events included."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    request = ResolveRequest(
        input=RawTextInput(query=QUERY_A),
        response_options=ResolveOptions(include_observations=True),
    )

    async def _drain() -> list[str]:
        return [
            event.kind
            async for event in resolve_events(
                request,
                identity_version="spec1",
                graph=FakeGraph(),
                llm=llm,
                sdmx=EMPTY_SDMX,
                response_cache=cache,
                stream_slot_options=True,
                materialise_graph=member_walk_reader(FakeGraph()),
            )
        ]

    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        first = asyncio.run(_drain())
        second = asyncio.run(_drain())
    assert "observations" in first
    assert llm.calls == ["Target", "_UniversalBindOutput"]
    assert second == first[first.index("response") :]
    assert cache.stats().hits == 1


def _lose_withheld_re_read(monkeypatch) -> ReadingLLM:
    from search.engine.region import pipeline

    async def _lost_re_read(result, graph, *, deadline):
        note_degraded_read("withheld re-read")
        return result

    monkeypatch.setattr(pipeline, "with_withheld_warning", _lost_re_read)
    return reader()


def test_a_first_answer_that_swallowed_a_read_is_not_stored(monkeypatch):
    """A read the pipeline swallows with no warning, the withheld-registry re-read, marks
    the part degraded, so neither layer stores the answer and the same request runs the
    pipeline again. Without the lost read the second request is a hit."""
    llm = CountingLLM(_lose_withheld_re_read(monkeypatch))
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert r1.status == r2.status == "definite"
    assert r1.diagnostics.warnings == r2.diagnostics.warnings == []
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    assert cache.stats().entries == 0


def _cut_withheld_re_read(monkeypatch) -> list[str]:
    """Run the withheld re-read as a read its own fail-open budget cuts. Returns the list it
    notes each cut in."""
    from search.engine.region import pipeline

    fired: list[str] = []

    async def _cut_re_read(result, graph, *, deadline):
        with fail_open_reads("withheld re-read", budget_s=0.0):
            fired.append("withheld re-read")
            raise TimeoutError("the re-read ran past its budget")
        return result

    monkeypatch.setattr(pipeline, "with_withheld_warning", _cut_re_read)
    return fired


# Whole answers compare equal only when each has its related measures, and a read past its
# deadline is dropped with no flag. A loaded runner can spend over the default second on it.
_RELATED_DEADLINE_S = 30.0


def _buffered(cache: ResponseCache | None) -> tuple[dict, DoneEvent]:
    """The buffered answer to `_QUERY_A`, less what describes one run, and its `done`."""
    graph = FakeGraph()
    events = offline_events(
        make_request(QUERY_A),
        graph=graph,
        llm=reader(),
        materialise_graph=member_walk_reader(graph),
        response_cache=cache,
    )
    response = next(e.response for e in events if isinstance(e, ResponseEvent))
    document = response.model_dump(mode="json")
    for key in ("trace_id", "timing_ms", "llm_usage"):
        document["diagnostics"].pop(key, None)
    for part in document.get("parts", []):
        part.pop("timing_ms", None)
    done = events[-1]
    assert isinstance(done, DoneEvent)
    return document, done


def test_a_first_answer_whose_read_its_budget_cut_is_served_whole_and_not_stored(
    monkeypatch, search_settings
):
    """A read cut by its own fail-open budget changes nothing the answer sends: the body, its
    warnings and the `done` flags (`degraded_leg` sets the buffered route's header) equal a
    run whose read answered. Neither layer stores it."""
    search_settings(related_measures_timeout_s=_RELATED_DEADLINE_S)
    clean, clean_done = _buffered(None)
    fired = _cut_withheld_re_read(monkeypatch)
    cache = ResponseCache()

    cut, cut_done = _buffered(cache)

    assert fired == ["withheld re-read"]
    assert cut == clean
    assert (
        (cut_done.degraded_leg, cut_done.timed_out, cut_done.warnings)
        == (
            clean_done.degraded_leg,
            clean_done.timed_out,
            clean_done.warnings,
        )
        == (False, False, [])
    )
    assert cache.stats().entries == 0


class _FailingRelatedSubjects(FakeGraph):
    """The related-measures read's reverse read of the group fails."""

    def node_subjects_many(self, *args, **kwargs):
        raise GraphInfraError("the reverse read failed")


@pytest.mark.parametrize(
    ("graph_type", "entries"),
    [(FakeGraph, 2), (_FailingRelatedSubjects, 0)],
    ids=["related-read", "related-read-failed"],
)
def test_a_first_answer_whose_related_read_failed_is_not_stored(
    graph_type, entries, search_settings
):
    """A failed related-measures read leaves the answer without related measures and no
    warning, so it marks the part degraded and neither layer stores it."""
    search_settings(related_measures_timeout_s=_RELATED_DEADLINE_S)
    cache = ResponseCache()
    response = _run(
        make_request("population of Kenya"),
        llm=reader(),
        cache=cache,
        graph=graph_type(),
    )
    assert response.status == "definite"
    assert (response.parts[0].spec.resolved.related_group is None) is (entries == 0)
    assert cache.stats().entries == entries


def test_cache_disabled_by_config_behaves_as_uncached(search_settings):
    """SEARCH_RESPONSE_CACHE_ENABLED=False behaves exactly as if the cache
    did not exist, even with a real ResponseCache instance handed in: two
    identical requests still cost four LLM calls."""
    # Patched on the module object response_cache_flow.CacheScope actually
    # reads from, rather than by dotted string path: this suite's full run
    # has more than one "dfo_apis.search.runtime.config" module object in play (a
    # pre-existing property of this monorepo/worktree's import setup, not
    # something this test can fix), and a string-path monkeypatch resolves
    # via its own fresh import, which is not guaranteed to land on the same
    # object CacheScope's own `config` name is bound to.
    search_settings(response_cache_enabled=False)
    llm = CountingLLM(reader())
    cache = ResponseCache()
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    stats = cache.stats()
    assert stats.hits == 0
    assert stats.misses == 0
    assert stats.entries == 0


@pytest.mark.parametrize("layers", ["all", "reduced"])
def test_identical_parsed_requests_hit_layer2(monkeypatch, layers):
    """A parsed request keys layer 2 on its whole input: the second identical request
    reads no model, keeps the parsed echo and equals the first. Reduced cache layers keep
    this parsed-input lookup."""
    monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", layers)
    cache = ResponseCache()
    llm = CountingLLM(reader())
    request = ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
            ],
            raw_query="fertility rate in Kenya",
        )
    )
    r1 = _run(request, llm=llm, cache=cache)
    calls_after_first = list(llm.calls)
    r2 = _run(request, llm=llm, cache=cache)
    assert r1.status == "definite"
    assert llm.calls == calls_after_first
    assert wire_parts(r2) == wire_parts(r1)
    assert r2.query_echo == r1.query_echo
    assert r2.query_echo.entry_path == "parsed"
    assert set(r2.diagnostics.timing_ms.by_step or {}) == {"coverage", "response_cache_layer2"}
    stats = cache.stats()
    assert (stats.hits, stats.entries) == (1, 1)


@pytest.mark.parametrize(("layers", "layer2_keys"), [("all", 1), ("reduced", 0)])
def test_reduced_cache_layers_skip_the_reading_keyed_layer2(monkeypatch, layers, layer2_keys):
    """Reduced cache layers build no layer-2 key from a reading, so a raw-text request stores
    only its layer-1 entry, and layer 1 still serves the identical repeat with no model call."""
    monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", layers)
    built = _interpreted_keys(monkeypatch)
    llm = CountingLLM(reader())
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"]
    assert len(built) == layer2_keys
    assert cache.stats().entries == 1 + layer2_keys
    assert "response_cache_layer1" in (r2.diagnostics.timing_ms.by_step or {})
    assert wire_parts(r2) == wire_parts(r1)


def test_a_cache_keeps_the_cache_layers_it_was_built_under(monkeypatch):
    """The setting is read once, when the cache is built: a cache built under `reduced`
    keeps skipping the reading-keyed layer 2 after the environment says `all`."""
    monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", "reduced")
    cache = ResponseCache()
    monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", "all")
    built = _interpreted_keys(monkeypatch)
    _run(make_request(QUERY_A), llm=CountingLLM(reader()), cache=cache)
    assert built == []


def _interpreted_keys(monkeypatch) -> list[str]:
    """Each layer-2 key built from a reading, in order."""
    built: list[str] = []

    def recording_key(**kwargs):
        built.append(key := interpreted_key(**kwargs))
        return key

    monkeypatch.setattr(response_cache_flow, "interpreted_key", recording_key)
    return built


def test_a_cache_layers_value_outside_all_and_reduced_is_refused(monkeypatch):
    monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", "Reduced")
    with pytest.raises(ValueError, match="DFO_SEARCH_CACHE_LAYERS"):
        ResponseCache()


def _streamed_kinds_and_response(request: ResolveRequest, *, cache: ResponseCache):
    """Stream `request` over a transport with no trailing events; its event kinds and the
    response event's response."""

    async def _drain():
        return [
            event
            async for event in resolve_events(
                request,
                identity_version="spec1",
                graph=FakeGraph(),
                llm=reader(),
                sdmx=EMPTY_SDMX,
                response_cache=cache,
                stream_slot_options=True,
                materialise_graph=member_walk_reader(FakeGraph()),
            )
        ]

    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        events = asyncio.run(_drain())
    [response] = [event.response for event in events if event.kind == "response"]
    return [event.kind for event in events], response


@pytest.mark.parametrize(
    "request_input",
    [
        RawTextInput(query=QUERY_A),
        ParsedInput(
            parts=[
                ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
            ],
            raw_query=QUERY_A,
        ),
    ],
    ids=["raw_text", "parsed"],
)
def test_a_streamed_hit_emits_the_answer_without_progress_events(request_input):
    """A streamed hit sends the stored response and `done`, as a raw-text layer-1 hit
    always has: the progress events (`interpretation`, `step`, `sentence`) describe a
    resolution that did not run. The response carries every part, with its sentence plan,
    as the fresh run's does, which is what a client renders the answer from."""
    cache = ResponseCache()
    request = ResolveRequest(input=request_input)

    fresh_kinds, fresh = _streamed_kinds_and_response(request, cache=cache)
    hit_kinds, hit = _streamed_kinds_and_response(request, cache=cache)

    assert {"step", "sentence"} <= set(fresh_kinds)
    assert hit_kinds == ["response", "done"]
    assert wire_parts(hit) == wire_parts(fresh)
    assert hit.sentence_plan == fresh.sentence_plan
    assert cache.stats().hits == 1


def test_parsed_requests_differing_in_one_field_miss_layer2():
    """Two parsed requests that differ only in a part's unit text keep separate entries."""
    cache = ResponseCache()

    def _request(unit_text: str | None) -> ResolveRequest:
        return ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="fertility rate",
                        entities=[ParsedEntity(text="Kenya")],
                        unit_text=unit_text,
                    )
                ]
            )
        )

    _run(_request(None), llm=reader(), cache=cache)
    _run(_request("percent"), llm=reader(), cache=cache)
    stats = cache.stats()
    assert (stats.hits, stats.entries) == (0, 2)


# ---------------------------------------------------------------------------
# role_text.contradicts: a raw-text signal the reading alone does not carry
# ---------------------------------------------------------------------------

_ROLE_SV_DCID = "TESTFIXTURE/ResponseCacheE2E/Aid"
_KEN = "country/KEN"


class _FixedReadingLLM:
    """Ignores the prompt for both LLM stages: the fallback's reading always names one
    role-bearing entity (Kenya, the destination) on "aid", and the bind stage always elects
    the sole candidate shape with no constraint bindings. The reading, and everything
    derived from it, is byte-identical on every call. The only thing that can differ
    between two calls is the door's own reading of the raw query text against it
    (`parser_parts.read_parser_parts`), which this double never touches.
    """

    reading: dict = {  # noqa: RUF012  # a class-level constant the subclasses replace
        "kind": "resolution",
        "parts": [{"measure": "aid"}],
        "entities": [{"text": "Kenya", "role": "destination"}],
    }

    def target(self, prompt: str) -> Target:
        return Target.model_validate(self.reading)

    async def generate_structured(self, *, prompt: str, system: str, schema):
        if schema is Target:
            return self.target(prompt), None
        assert issubclass(schema, _UniversalBindOutput)
        return elected_reply(0), None


def _role_bearing_graph() -> FakeGraph:
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _ROLE_SV_DCID: {
                "label": "Test aid flow",
                "arcs": {
                    "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                    "measuredProperty": {"nodes": [{"dcid": "amount"}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                    "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
                },
            },
        },
        detect={"aid": {"svs": [_ROLE_SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN},
        obs={},
    )


def _role_bearing_member_graph() -> FakeMintGraphReader:
    """The member walk the mint runs, over the one role-bearing StatVar."""
    return FakeMintGraphReader(
        arcs={
            _ROLE_SV_DCID: {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("EconomicActivity",),
                "measuredProperty": ("amount",),
                "statType": ("measuredValue",),
                "observationProperties": ("creditor", "debtor"),
            }
        }
    )


# The coverage row the destination-bound confirmation reads for both tests
# below: _ROLE_SV_DCID's own observationProperties, "creditor"/"debtor",
# mapped onto this deployment's fixed origin/destination axis labels.
_ROLE_NAMES = {_ROLE_SV_DCID: RoleNames(donor="creditor", recipient="debtor")}
_ROLE_COVERAGE_ROWS = [(_ROLE_SV_DCID, "f1", "country/FRA", _KEN, [2020])]


def _run_role_bearing(query: str, *, llm, cache: ResponseCache | None):
    return _run(
        make_request(query),
        llm=llm,
        cache=cache,
        graph=_role_bearing_graph(),
        sdmx=FakeSdmxClient(observations={}),
        materialise_graph=_role_bearing_member_graph(),
    )


def test_role_direction_contradiction_is_not_masked_by_a_shared_reading(monkeypatch):
    """The same reading under opposing role words must not share a layer-2 result: each
    wording runs its own bind, and answers as it does uncached. The door takes a reader's
    stated role as read, so both wordings answer the reading's direction."""
    patch_coverage(monkeypatch, _ROLE_COVERAGE_ROWS, role_names=_ROLE_NAMES)
    queries = ("aid to Kenya", "aid from Kenya")
    cold = {q: _run_role_bearing(q, llm=_FixedReadingLLM(), cache=None) for q in queries}
    llm = CountingLLM(_FixedReadingLLM())
    cache = ResponseCache()
    r1, r2 = (_run_role_bearing(q, llm=llm, cache=cache) for q in queries)
    assert r1.status == "definite", r1
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    assert (r2.status, r2.rendered_sentence) == (
        cold["aid from Kenya"].status,
        cold["aid from Kenya"].rendered_sentence,
    )


def test_role_direction_agreement_keeps_distinct_query_sources_separate(monkeypatch):
    """A shared role verdict leaves each query's graph-value grounding independent."""
    patch_coverage(monkeypatch, _ROLE_COVERAGE_ROWS, role_names=_ROLE_NAMES)
    llm = CountingLLM(_FixedReadingLLM())
    cache = ResponseCache()
    r1 = _run_role_bearing("aid to Kenya", llm=llm, cache=cache)
    r2 = _run_role_bearing("please show the aid to Kenya", llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    assert r1.status == "definite", r1
    assert r2.status == "definite", r2
    assert r1.rendered_sentence == r2.rendered_sentence


class _CuedRecipientLLM(_FixedReadingLLM):
    """`_FixedReadingLLM` reading two measures, aid with Kenya as its destination and GDP
    with Uganda. "aid to Kenya" states Kenya's direction; "Kenya aid" does not, so its
    role is read off the measure (`role_text.states_direction`)."""

    reading = {  # noqa: RUF012
        "kind": "resolution",
        "parts": [
            {"measure": "aid", "entities": [{"text": "Kenya", "role": "destination"}]},
            {"measure": "GDP", "entities": [{"text": "Uganda"}]},
        ],
    }


_UGA = "country/UGA"
_PLAIN_ARCS = {
    "populationType": {"nodes": [{"dcid": "Person"}]},
    "measuredProperty": {"nodes": [{"dcid": "count"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
}


def _subject_graph() -> FakeGraph:
    """Two subject-only series, aid holding Kenya and GDP Uganda, so a stated direction is
    discarded."""
    facet = [{"earliestDate": "2015", "latestDate": "2020", "obsCount": 6}]
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _UGA: {"label": "Uganda", "type": "Country"},
            "Count_Aid": {"label": "Test aid count", "arcs": _PLAIN_ARCS},
            "Count_GDP": {"label": "Test GDP count", "arcs": _PLAIN_ARCS},
        },
        detect={
            "aid": {"svs": ["Count_Aid"], "cosine_scores": [0.9]},
            "GDP": {"svs": ["Count_GDP"], "cosine_scores": [0.9]},
        },
        resolve={"Kenya": _KEN, "Uganda": _UGA},
        obs={f"Count_Aid|{_KEN}": facet, f"Count_GDP|{_UGA}": facet},
    )


@pytest.mark.parametrize(
    "queries",
    [
        ("aid to Kenya and GDP of Uganda", "Kenya aid and GDP of Uganda"),
        ("Kenya aid and GDP of Uganda", "aid to Kenya and GDP of Uganda"),
    ],
)
def test_a_stated_direction_keeps_its_own_layer2_entry(queries):
    """One reading whose direction one wording states and the other does not shares no
    layer-2 entry: the sentence discloses only the stated direction as discarded, so each
    warm answer reads as its cold one, in either order."""

    def run(query: str, cache: ResponseCache | None) -> str:
        response = _run(
            make_request(query), llm=_CuedRecipientLLM(), cache=cache, graph=_subject_graph()
        )
        return response.rendered_sentence

    cold = {query: run(query, None) for query in queries}
    assert "You named Kenya as a recipient" in cold["aid to Kenya and GDP of Uganda"], cold
    assert "You named" not in cold["Kenya aid and GDP of Uganda"], cold
    cache = ResponseCache()
    assert {query: run(query, cache) for query in queries} == cold


class _ReadingLLM(_FixedReadingLLM):
    """Reads each query as the reading `readings` holds for it; the bind stage elects
    the sole candidate."""

    def __init__(self, readings: dict[str, dict]) -> None:
        self._readings = readings

    def target(self, prompt: str) -> Target:
        (query,) = (query for query in self._readings if f'"{query}"' in prompt)
        return Target.model_validate(self._readings[query])


def _repeated_measure_reading(measures: list[str]) -> dict:
    """Kenya, the destination, on the measure at position 1 of `measures`, and Uganda on
    the one at position 2."""
    return {
        "kind": "resolution",
        "parts": [
            {"measure": measures[0], "entities": [{"text": "Senegal"}]},
            {"measure": measures[1], "entities": [{"text": "Kenya", "role": "destination"}]},
            {"measure": measures[2], "entities": [{"text": "Uganda"}]},
        ],
    }


@pytest.mark.parametrize(
    ("second", "same_key"),
    [
        pytest.param(["ODA", "ODA", "GDP"], True, id="same-scoping"),
        # Kenya scopes ODA in the first reading and GDP in the second.
        pytest.param(["ODA", "GDP", "GDP"], False, id="other-scoping"),
    ],
)
def test_the_layer2_key_states_the_parts_each_place_scopes(monkeypatch, second, same_key):
    """Two readings of one query with the same distinct measures and the same entities,
    whose repeated measure moves Kenya onto another part, key apart; the same reading
    shares its key."""
    keys: list[str] = []

    def recording_key(**kwargs):
        keys.append(interpreted_key(**kwargs))
        return keys[-1]

    monkeypatch.setattr(response_cache_flow, "interpreted_key", recording_key)
    query = "ODA to Senegal and Kenya and GDP of Uganda"
    for measures in (["ODA", "ODA", "GDP"], second):
        llm = _ReadingLLM({query: _repeated_measure_reading(measures)})
        _run(make_request(query), llm=llm, cache=ResponseCache())

    first, other = keys
    assert (first == other) is same_key


class _RecentDateLLM(_FixedReadingLLM):
    """`_FixedReadingLLM`, adding a recent date to a query holding the word "lately"."""

    def target(self, prompt: str) -> Target:
        reading = dict(self.reading)
        if "lately" in prompt:
            reading["dates"] = [{"kind": "recent"}]
        return Target.model_validate(reading)


def _warning_codes(response) -> list[str]:
    return [warning.code for warning in response.diagnostics.warnings] + [
        warning.code for part in response.parts for warning in part.warnings
    ]


@pytest.mark.parametrize(
    "first, second",
    [("aid to Kenya", "aid to Kenya lately"), ("aid to Kenya lately", "aid to Kenya")],
    ids=["dateless-first", "dated-first"],
)
def test_a_reading_with_a_date_keeps_its_own_layer2_entry(monkeypatch, first, second):
    """Two wordings whose readings differ only in a recent date run their own binds, and
    each warm answer, its warnings included, reads as its cold one, in either order."""
    patch_coverage(monkeypatch, _ROLE_COVERAGE_ROWS, role_names=_ROLE_NAMES)

    def seen(response) -> tuple[str, str | None, list[str]]:
        return response.status, response.rendered_sentence, _warning_codes(response)

    cold = {
        q: seen(_run_role_bearing(q, llm=_RecentDateLLM(), cache=None)) for q in (first, second)
    }
    llm = CountingLLM(_RecentDateLLM())
    cache = ResponseCache()
    warm = {q: seen(_run_role_bearing(q, llm=llm, cache=cache)) for q in (first, second)}

    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    assert warm == cold
    assert all(status == "definite" for status, _, _ in warm.values()), warm


# ---------------------------------------------------------------------------
# graph generation: a `GenerationProvider`'s stamp keys and ages both layers
# ---------------------------------------------------------------------------


def test_same_query_under_the_same_token_still_hits():
    """Identical requests under one generation token reuse both cache layers."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    generation = FakeGeneration(token="gen-a")
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    assert llm.calls == ["Target", "_UniversalBindOutput"]
    assert wire_parts(r1) == wire_parts(r2)


def test_advancing_the_token_between_requests_misses_both_layers():
    """Advancing the generation token changes both keys and reruns the pipeline."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    generation = FakeGeneration(token="gen-a")
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)

    generation.advance("gen-b")
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)

    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    # Per-run timing differs; compare stable spec IDs.
    assert [p.spec.spec_id for p in r1.parts] == [p.spec.spec_id for p in r2.parts]
    # Both requests retain separate layer-1 and layer-2 entries.
    assert cache.stats().entries == 4


def test_unknown_and_known_stamps_never_share_an_entry():
    """Unknown and known generation stamps produce separate cache entries."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)  # generation defaults to unknown
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=FakeGeneration(token="gen-a"))
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    # Per-run timing differs; compare stable spec IDs.
    assert [p.spec.spec_id for p in r1.parts] == [p.spec.spec_id for p in r2.parts]


def test_written_entry_lifetime_matches_the_known_generations_max_age():
    """A write made under a known token's stamp lives for
    `GRAPH_CACHE_MAX_AGE_SECONDS`, not the store's own constructor `ttl_s`
    default (unknown-generation, much shorter): `CacheScope.store` always
    passes `max_age_s=stamp.max_age_s`."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    generation = FakeGeneration(token="gen-a")
    before = time.monotonic()
    _run(make_request(QUERY_A), llm=llm, cache=cache, generation=generation)
    after = time.monotonic()

    expected_max_age = FakeGeneration(token="gen-a").stamp().max_age_s
    entries = list(cache._store.values())
    assert entries  # the request stored at least one entry
    for entry in entries:
        assert before <= entry.expires_at - expected_max_age <= after


@pytest.fixture
def jev_routed(search_settings, monkeypatch):
    """Every request routes to Jev (`binder="jev"`), with a fresh circuit breaker. Jev has
    no key, so each Jev call falls back to Gemini."""
    search_settings(binder="jev")
    monkeypatch.setattr(jev_client, "BREAKER", jev_client.CircuitBreaker())


def test_a_request_whose_jev_calls_fell_back_is_not_cached(jev_routed):
    """With no TypeSafe key every Jev call falls back to Gemini, so the answer is not the
    Jev binder's its key names: the repeat runs the whole pipeline again."""
    llm = CountingLLM(reader())
    cache = ResponseCache()
    r1 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    r2 = _run(make_request(QUERY_A), llm=llm, cache=cache)
    assert llm.calls == ["Target", "_UniversalBindOutput"] * 2
    assert r1.status == r2.status == "definite"


def test_a_repeated_query_under_jev_hits_layer1_and_never_a_gemini_entry(
    search_settings, monkeypatch
):
    """A Jev answer is stored under the Jev binder's key: its repeat is a layer-1 hit that
    asks Jev nothing, and an answer the Gemini binder stored for the same query is not
    served for it."""
    monkeypatch.setattr(jev_client, "BREAKER", jev_client.CircuitBreaker())
    ask = FakeAsk()
    monkeypatch.setattr(binder_choice, "JevBinder", lambda: JevBinder(ask=ask))
    llm = CountingLLM(reader())
    cache = ResponseCache()
    _run(make_request(QUERY_A), llm=llm, cache=cache)
    search_settings(binder="jev")
    gemini_calls = len(llm.calls)

    first = _run(make_request(QUERY_A), llm=llm, cache=cache)
    jev_requests = len(ask.requests)
    second = _run(make_request(QUERY_A), llm=llm, cache=cache)

    assert llm.calls[gemini_calls:] == ["Target"]
    # The bind: a reading's part makes no quantity read.
    assert jev_requests == 1
    assert len(ask.requests) == jev_requests
    assert set(second.diagnostics.timing_ms.by_step or {}) == {"coverage", "response_cache_layer1"}
    assert wire_parts(second) == wire_parts(first)
