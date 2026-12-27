"""Legacy HTTP assertions retained for rollback."""

import asyncio
import re

import pytest
from fastapi.testclient import TestClient

import tests.apis.search.test_dataset_resubmit as shared
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedPart,
    ResubmitIdentityEntry,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
    WholeRequest,
)
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope import rules as scope_rules
from search.engine.events import StepEvent
from tests.apis.search.support._axis_doubles import (
    TOTAL_POPULATION_INDIA_FAMILY,
    axis_confirming_reader,
)
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    destination_entity,
    make_identity,
    origin_entity,
    subject_entity,
)
from tests.apis.search.support._binders import BIRTH_RATE_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    DEADLINE_TIMEOUT_S,
    frozen_monotonic_clock,
    make_request,
    offline_resolve,
    resolve_log_lines,
    with_member_arcs,
)
from tests.apis.search.support._refusal_detail import assert_names_plainly
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_dataset_resubmit import (
    _ACTIVITY_SOURCE_SLOT,
    _FERTILITY_RATE,
    _INDIA,
    _SOURCE_A,
    _SOURCE_B,
    _activity_source_rule,
    _candidates_entry_from_part,
    _parse_sse,
    _record_parsed_boundary_raise,
    _scope_entry,
    _scoped_entry,
    _spec_with_sv,
    _wire_request,
    gdp_entry,
    identity_entry_from_spec,
)
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark
_listed_catalogue = shared._listed_catalogue


def test_promoting_a_candidate_hoists_shared_qualifiers_once_both_parts_agree():
    """Promoting Ethiopia's fertility-rate candidate makes both parts definite.
    The shared source token has no part index in buffered and SSE responses. The two
    windows differ (population runs to 2024, fertility rate to 2023), so each part keeps
    its own place and time tokens.
    """
    ethiopia = offline_resolve(
        make_request("population and birth rate in Ethiopia"),
        llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES),
    )
    population, birth_rate_candidates = ethiopia.parts
    assert population.status == "definite"
    assert birth_rate_candidates.status == "candidates"
    promoted_birth_rate = _spec_with_sv(birth_rate_candidates, _FERTILITY_RATE)

    request = _wire_request(
        [
            identity_entry_from_spec(population.spec, "population"),
            identity_entry_from_spec(promoted_birth_rate, "birth rate"),
        ]
    )
    client = _client(materialise_graph=axis_confirming_reader(*TOTAL_POPULATION_INDIA_FAMILY))
    buffered = client.post("/api/search/resolve", json=request)
    assert buffered.status_code == 200
    sse = client.post("/api/search/resolve", json=request, headers={"Accept": "text/event-stream"})
    assert sse.status_code == 200
    sse_response = next(d for ev, d in _parse_sse(sse.text) if ev == "response")["response"]

    for body in (buffered.json(), sse_response):
        assert body["status"] == "definite"
        assert [p["status"] for p in body["parts"]] == ["definite", "definite"]
        rendered = body["rendered_sentence"]
        assert "Ethiopia" in rendered
        # The unit phrase's price basis is the only parenthetical. A part never attaches one.
        unattached = rendered.replace(" (current prices)", "")
        assert "(" not in unattached and ")" not in unattached
        plan = body["sentence_plan"]
        where_tokens = [t for t in plan if t.get("axis") == "where"]
        when_tokens = [t for t in plan if t.get("axis") == "when"]
        source_tokens = [t for t in plan if t.get("axis") == "source"]
        assert len(source_tokens) == 1
        # Hoisted: the shared source carries no part_index at all (the wire drops a None
        # field entirely -- see conjoin/render's own SentenceToken serialization,
        # exercised the same way by test_envelope_composed_sentence.py's agree/disagree
        # goldens).
        assert "part_index" not in source_tokens[0]
        # The windows differ, so each part keeps its own possessive lead and time token.
        assert [(t["text"], t["part_index"]) for t in where_tokens] == [
            ("Ethiopia", 0),
            ("Ethiopia", 1),
        ]
        assert [(t["text"], t["part_index"]) for t in when_tokens] == [
            ("1960 to 2024", 0),
            ("1960 to 2023", 1),
        ]


def test_placeholder_entry_unrecognised_code_names_the_code_on_the_wire():
    """A placeholder entry's posted `code` absent from this deployment's
    registry must fail the whole request with a `detail` naming the bogus
    code, distinct from the generic per-code catalogue default every other
    `request_invalid` raise site shares. Without it, a client engineer
    holding only a "Bad request" response cannot tell which field was
    wrong, what value it held, or that codes are even registry-checked."""
    entry = ResubmitPlaceholderEntry(
        variable_text="GDP in PPP dollars", status="unsupported", code="not_a_real_code"
    )
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request([entry]))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == "/input/entries/0/code"
    assert body["detail"] != "Bad request"
    assert "not_a_real_code" in body["detail"]


def test_malformed_entry_fails_whole_request_with_repointed_pointer_and_missing_refs_detail():
    """Unresolvable posted entities on entry index 1 raise invalid_role_ref
    from resolve_spec_resubmit with pointer /input/identity/entities/...;
    this door re-points it onto /input/entries/1/... and fails the WHOLE
    request 4xx -- a malformed entry is a client bug, not a per-part outcome,
    so no partial `parts` list is ever returned alongside it. The wire
    detail names the missing dcids of the one rejected role."""
    missing_dcids = ["country/ZZZ_NOT_A_PLACE", "country/ZZZ_ALSO_NOT_A_PLACE"]
    entities = [subject_entity(dcid) for dcid in missing_dcids]
    invalid_entry = ResubmitIdentityEntry(
        variable_text="GDP2",
        identity=make_identity(GDP_SHAPE, [_ACTIVITY_SOURCE_SLOT], entities=entities),
    )
    entries = [gdp_entry(_INDIA, "GDP1"), invalid_entry]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["code"] == "invalid_role_ref"
    assert body["pointer"] == "/input/entries/1/identity/entities/observationAbout"
    assert_names_plainly(body["detail"], sorted(missing_dcids))
    assert "parts" not in body


@pytest.mark.parametrize(
    ("counts", "pointer", "named"),
    [
        pytest.param(
            {"observationAbout": 300},
            "/input/entries/0/identity/entities/observationAbout",
            {300, 256},
            id="one-role-of-300",
        ),
        pytest.param(
            {"destination": 200, "origin": 100},
            "/input/entries/0/identity/entities",
            {300, 2, 256},
            id="200-and-100-across-two-roles",
        ),
    ],
)
def test_an_identity_over_the_place_bound_refuses_request_invalid_on_the_wire(
    counts, pointer, named
):
    """An identity binding more than 256 places answers 400 `request_invalid` at the role's
    path when one role exceeds alone, and at the entity map when only the sum of two roles does.
    The detail names the count and the bound."""
    build = {
        "observationAbout": subject_entity,
        "destination": destination_entity,
        "origin": origin_entity,
    }
    entities = [
        build[role](f"country/{role}{i}") for role, count in counts.items() for i in range(count)
    ]
    entry = ResubmitIdentityEntry(
        variable_text="GDP",
        identity=make_identity(GDP_SHAPE, [_ACTIVITY_SOURCE_SLOT], entities=entities),
    )
    resp = _client().post("/api/search/resolve", json=_wire_request([entry]))
    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == pointer
    assert {int(number) for number in re.findall(r"\d+", body["detail"])} == named
    assert "parts" not in body


def test_a_composite_identity_its_components_cannot_serve_refuses_request_invalid_on_the_wire():
    """A composite whose imputed component's rows declare no co-operation modality cannot
    serve a bound modality, so a resubmit posting one refuses at the bound slot before any
    read."""
    document = education_aid_identity(source="provenance/ONEBilateralAndImputedMultilateral")
    document["slots"][0]["binding"] = {"state": "value", "ref": "CRSCooperationModalityA01"}
    identity = BaseIdentity.model_validate(document)
    entry = ResubmitIdentityEntry(variable_text="education aid", identity=identity)
    resp = _client().post("/api/search/resolve", json=_wire_request([entry]))
    assert resp.status_code == 400
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == "/input/entries/0/identity/slots/0"
    assert "parts" not in body


def test_candidates_entry_beyond_search_max_candidates_refuses_request_invalid():
    """A candidates entry posting more candidates than this deployment's own
    SEARCH_MAX_CANDIDATES ceiling refuses request_invalid, naming the entry:
    the engine enforces its own real ceiling here rather than trusting a
    client-posted count checked only against itself."""
    ethiopia = offline_resolve(
        make_request("population and birth rate in Ethiopia"),
        llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES),
    )
    birth_rate_part = ethiopia.parts[1]
    oversized = list(birth_rate_part.candidates.specs) * 4  # 8 candidates
    entry = _candidates_entry_from_part(
        birth_rate_part, candidates=oversized, variable_text="birth rate"
    )
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request([entry]))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == "/input/entries/0/candidates"


@pytest.mark.unrecorded_requests
def test_timeout_mid_request_fails_the_whole_request_with_no_partial_parts(
    monkeypatch, search_settings
):
    """A parsed leg advances the fake clock and blocks until cancelled.
    The GDP sibling must not leak as a partial response.
    """
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)
    parsed_raises = _record_parsed_boundary_raise(monkeypatch)

    cancelled: list[str] = []

    async def _stall_past_deadline(*args, **kwargs):
        clock.now += DEADLINE_TIMEOUT_S * 10
        emit = kwargs.get("emit")
        if emit is not None:
            # Wake the fan-out loop, whose own wait is bounded by the same
            # clock, without waiting for anything real.
            await emit(StepEvent(step="materialise", ran=True))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append("parsed leg")
            raise
        raise AssertionError("unreachable -- the deadline cancels this task")  # pragma: no cover

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stall_past_deadline)

    entries = [
        gdp_entry(_INDIA, "GDP"),
        ResubmitParsedEntry(
            part=ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
        ),
    ]
    client = _client()
    with resolve_log_lines() as lines:
        resp = client.post(
            "/api/search/resolve",
            json=_wire_request(entries),
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert event_types == ["error"], f"Expected only an error event, got {event_types}"
    assert frames[0][1]["detail"] == "Request timed out"
    [logged] = lines
    assert (logged["error_code"], logged["timed_out"]) == ("timeout", True)
    assert parsed_raises == ["dataset_resubmit: a parsed entry exceeded the pipeline deadline"], (
        "the parsed fan-out itself must be what raised"
    )
    assert cancelled == ["parsed leg"], "the still-pending sibling leg must be cancelled"


@pytest.mark.unrecorded_requests
def test_a_parsed_entry_whose_error_was_swallowed_marks_the_answer_degraded(monkeypatch):
    """The placeholder reads as a real miss, so only the leg's own flag reaches the door's
    `done` event, the buffered header and the log line."""

    async def _failing_leg(*_args, **_kwargs):
        raise ValueError("simulated leg failure")

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _failing_leg)
    entry = ResubmitParsedEntry(
        part=ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
    )
    with resolve_log_lines() as lines:
        resp = _client().post("/api/search/resolve", json=_wire_request([entry]))

    assert resp.status_code == 200, resp.text
    assert resp.headers["X-Search-Degraded-Leg"] == "1"
    [logged] = lines
    assert logged["no_data_reasons"] == ["variable_not_resolved"]
    assert logged["degraded_leg"] is True


@pytest.mark.unrecorded_requests
def test_parsed_timeout_with_completed_identity_refusal_surfaces_4xx_not_504(
    monkeypatch, search_settings
):
    """A completed identity refusal takes precedence over a parsed-leg timeout.
    The fake clock advances only after the refusal completes; the response names entry 0.
    """
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)

    async def _stall_until_promote_settles(*args, **kwargs):
        # The refusal has to be COMPLETED, not merely underway, for
        # `_first_completed_refusal` to prefer it: yield to the loop until no
        # promote task is left, then take the deadline.
        spins = 0
        while True:
            me = asyncio.current_task()
            pending = [
                t
                for t in asyncio.all_tasks()
                if t is not me and not t.done() and "._resolve_one" in t.get_coro().__qualname__
            ]
            if not pending:
                break
            spins += 1
            assert spins < 100_000, "the malformed entry's promote task never completed"
            await asyncio.sleep(0)
        clock.now += DEADLINE_TIMEOUT_S * 10
        emit = kwargs.get("emit")
        if emit is not None:
            await emit(StepEvent(step="materialise", ran=True))
        await asyncio.Event().wait()

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stall_until_promote_settles)

    entries = [
        gdp_entry("country/ZZZ_NOT_A_PLACE", "GDP2"),
        ResubmitParsedEntry(
            part=ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
        ),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code // 100 == 4, f"expected a 4xx, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["code"] == "invalid_role_ref"
    assert body["pointer"] == "/input/entries/0/identity/entities/observationAbout"


@pytest.mark.unrecorded_requests
def test_parsed_timeout_without_completed_refusal_still_yields_504(monkeypatch, search_settings):
    """Without a completed refusal, the parsed-leg timeout returns 504."""
    clock = frozen_monotonic_clock(monkeypatch)
    search_settings(request_timeout_s=DEADLINE_TIMEOUT_S)
    parsed_raises = _record_parsed_boundary_raise(monkeypatch)

    async def _stall_past_deadline(*args, **kwargs):
        clock.now += DEADLINE_TIMEOUT_S * 10
        emit = kwargs.get("emit")
        if emit is not None:
            await emit(StepEvent(step="materialise", ran=True))
        await asyncio.Event().wait()

    monkeypatch.setattr("search.engine.fanout.resolve_variable", _stall_past_deadline)

    entries = [
        gdp_entry(_INDIA, "GDP"),
        ResubmitParsedEntry(
            part=ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")])
        ),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code == 504
    assert resp.json()["code"] == "timeout"
    assert parsed_raises == ["dataset_resubmit: a parsed entry exceeded the pipeline deadline"], (
        "the parsed fan-out itself must be what raised, not a later stage"
    )


def test_static_placeholder_code_check_outranks_a_lower_index_dynamic_refusal():
    """Entry 0 is the same malformed identity
    test_malformed_entry_fails_whole_request_with_repointed_pointer pins --
    an unresolvable posted entity, discoverable only after
    resolve_spec_resubmit's own graph I/O. Entry 1 is a placeholder whose
    code is absent from CODE_CATALOG, discoverable with a plain dictionary
    lookup and no I/O at all. Static beats dynamic as a class regardless of
    index: the response must name entry 1's code refusal, not entry 0's
    identity refusal, even though entry 0 sits at the lower index."""
    entries = [
        gdp_entry("country/ZZZ_NOT_A_PLACE", "GDP"),
        ResubmitPlaceholderEntry(
            variable_text="GDP in PPP dollars", status="unsupported", code="not_a_real_code"
        ),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == "/input/entries/1/code"
    assert "not_a_real_code" in body["detail"]


def test_static_placeholder_code_check_picks_the_lowest_index_within_its_own_class():
    """Two placeholder entries, both with a bad code: within the static
    class, the lowest entry index wins -- the plain `enumerate` loop ahead
    of task creation checks entries in posted order and raises on the
    first bad one it finds."""
    entries = [
        ResubmitPlaceholderEntry(variable_text="a", status="unsupported", code="not_a_real_code_0"),
        ResubmitPlaceholderEntry(variable_text="b", status="unsupported", code="not_a_real_code_1"),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["pointer"] == "/input/entries/0/code"
    assert "not_a_real_code_0" in body["detail"]


def test_static_candidates_ceiling_check_outranks_a_lower_index_dynamic_refusal(monkeypatch):
    """Entry 0 is the same malformed identity
    test_malformed_entry_fails_whole_request_with_repointed_pointer pins --
    an unresolvable posted entity, discoverable only after
    resolve_spec_resubmit's own graph I/O. Entry 1 is a candidates entry
    posting more candidates than SEARCH_MAX_CANDIDATES, discoverable with a
    plain length check and no I/O at all -- the same static class the
    placeholder code check above belongs to
    (dataset_entries.check_candidates_ceiling, called from handle's own
    static validation pass, ahead of every entry kind's own task creation).
    Static beats dynamic as a class regardless of index: the response must
    name entry 1's candidates refusal, not entry 0's identity refusal, even
    though entry 0 sits at the lower index.

    `asyncio.to_thread` is patched to run its wrapped call inline rather
    than handing it to a real thread-pool executor: unpatched, ANY refusal
    reached only via `resolve_spec_resubmit` needs at least one real
    executor round trip to surface, so entry 0's task can never finish
    within the same event-loop tick as entry 1's check, which would leave
    this test unable to prove the precedence rule it pins. Inlined, entry
    0's task raises synchronously, which is what puts the two checks on a
    genuine race: `asyncio.create_task` schedules entry 0's task before
    entry 1's (posted order), so entry 0's synchronous raise would complete
    first absent the static-check ordering. Entry 1's check instead runs
    in handle's own plain `for` loop before either task is ever created, so
    it wins regardless of scheduling."""

    async def _inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr("asyncio.to_thread", _inline_to_thread)

    ethiopia = offline_resolve(
        make_request("population and birth rate in Ethiopia"),
        llm=KeyedBindReplyLLM(BIRTH_RATE_CANDIDATES),
    )
    birth_rate_part = ethiopia.parts[1]
    oversized = list(birth_rate_part.candidates.specs) * 4  # 8 candidates
    entries = [
        gdp_entry("country/ZZZ_NOT_A_PLACE", "GDP"),
        _candidates_entry_from_part(
            birth_rate_part, candidates=oversized, variable_text="birth rate"
        ),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["code"] == "request_invalid"
    assert body["pointer"] == "/input/entries/1/candidates"


def test_dynamic_refusal_picks_lowest_index_even_when_it_finishes_last(monkeypatch):
    """Both entries fail dynamic validation -- the same unresolvable-entity
    refusal test_malformed_entry_fails_whole_request_with_repointed_pointer
    pins, discoverable only after resolve_spec_resubmit's own graph I/O --
    but entry 1's own promote task is made to finish before entry 0's. The
    response must still name entry 0: among the promote tasks' own
    completed EngineInputErrors, the lowest entry index wins, regardless of
    which one's own I/O landed first.

    `asyncio.to_thread` is patched to control completion order directly,
    unlike the inline patch the static-vs-dynamic tests above use: the
    first call into it (entry 0's, since asyncio.create_task schedules the
    promote tasks in posted order) sleeps past the second call (entry 1's)
    before running the real resolve_spec_resubmit, so entry 1's own
    EngineInputError is the one asyncio.gather's default
    (return_exceptions=False) would propagate first -- the exact race this
    test pins.
    """
    call_order: list[int] = []
    completion_order: list[int] = []

    async def _to_thread_ordered(func, /, *args, **kwargs):
        call_index = len(call_order)
        call_order.append(call_index)
        if call_index == 0:
            await asyncio.sleep(0.02)
        try:
            return func(*args, **kwargs)
        finally:
            # Both entries refuse, so `func` leaves by raising: recording the
            # order in a `finally` is what makes a raising promote count as
            # finished here.
            completion_order.append(call_index)

    monkeypatch.setattr("asyncio.to_thread", _to_thread_ordered)

    entries = [
        gdp_entry("country/ZZZ_NOT_A_PLACE_0", "GDP0"),
        gdp_entry("country/ZZZ_NOT_A_PLACE_1", "GDP1"),
    ]
    client = _client()
    resp = client.post("/api/search/resolve", json=_wire_request(entries))
    # Fails closed: the assertion below only discriminates while entry 1's
    # promote finishes first, so a change to the order create_task schedules
    # them in must break this test rather than let it pass vacuously.
    assert completion_order == [1, 0], (
        f"entry 0's promote was meant to finish last, got {completion_order}"
    )
    assert resp.status_code // 100 == 4
    body = resp.json()
    assert body["pointer"] == "/input/entries/0/identity/entities/observationAbout"


@pytest.mark.parametrize(
    ("live_axis", "scope_entries", "code", "pointer"),
    [
        pytest.param(
            False,
            None,
            "requested_option_unavailable",
            "/input/entries/0/whole",
            id="whole-on-no-provider-axis",
        ),
        pytest.param(
            False,
            [_scope_entry("sector:120+130")],
            "requested_option_unavailable",
            "/input/entries/0/scope_entries/0",
            id="axis-not-settled",
        ),
        pytest.param(
            True,
            [_scope_entry("sector:3")],
            "requested_option_unavailable",
            "/input/entries/0/scope_entries/0",
            id="option-not-offered",
        ),
        pytest.param(
            True,
            [_scope_entry(_SOURCE_A), _scope_entry(_SOURCE_B)],
            "conflicting_requested_options",
            "/input/entries/0/scope_entries/1",
            id="two-options-on-one-axis",
        ),
    ],
)
def test_scope_entries_a_part_cannot_take_refuse_422_at_the_entry(
    live_axis, scope_entries, code, pointer, monkeypatch
):
    """A scope entry the part cannot take refuses at the entry, and a whole the part has
    none of (GDP has no provider axis) at `whole`."""
    if live_axis:
        monkeypatch.setattr(scope_rules, "AXIS_RULES", {"sector": _activity_source_rule})
    identity = gdp_entry(_INDIA, "GDP").identity
    entry = _scoped_entry(identity, scope_entries)
    if scope_entries is None:
        entry = entry.model_copy(update={"whole": WholeRequest(axis="provider")})

    resp = _client().post("/api/search/resolve", json=_wire_request([entry]))

    body = resp.json()
    assert (resp.status_code, body["code"], body["pointer"]) == (422, code, pointer)
    assert "parts" not in body
    if scope_entries is None:
        assert body["cause"]["code"] == "axis_absent"


def _client(*, materialise_graph=None) -> TestClient:
    """A Search app over the shared fixture graph, whose resubmits walk the mint's member
    enumeration over that graph, through `materialise_graph` when given."""
    graph = FakeGraph()
    return TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=with_member_arcs(materialise_graph, graph),
        ),
        raise_server_exceptions=True,
    )
