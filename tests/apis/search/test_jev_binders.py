"""The Jev binder, the fallback to Gemini, the shadow binder and the routing between them,
over an injected `ask` that makes no network call."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import json
import logging
import random
import string

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binder_choice import configured_binder, routes_to_jev
from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    PolicyContractError,
    QuantityRequest,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.fallback import FallbackBinder, recording_fallbacks
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.binding.binders.jev import (
    assemble as jev_assemble,
)
from dfo_apis.search.binding.binders.jev import binder as jev_module
from dfo_apis.search.binding.binders.jev.assemble import (
    Confidence,
    JevAnswers,
    assemble,
    assemble_quantity,
    bind_result,
    frame_stated_form,
    span_round,
)
from dfo_apis.search.binding.binders.jev.binder import (
    JevBinder,
    JevCall,
    member_population,
    member_populations,
)
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from dfo_apis.search.binding.binders.jev.request import (
    bind_request,
    move_questions,
    quantity_request,
    restated_request,
)
from dfo_apis.search.binding.binders.part_log import DirectBinder
from dfo_apis.search.binding.binders.shadow import ShadowBinder
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.reading.model_reads.quantity_read import (
    _QUANTITY_SYSTEM_PROMPT,
    QuantityOutput,
    build_quantity_prompt,
)
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import llm as llm_client
from dfo_apis.search.runtime.clients import llm_clients
from dfo_apis.search.runtime.clients.jev_client import JevError
from dfo_apis.search.runtime.clients.jev_split import RequestTooLarge
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE, UNMETERED
from dfo_apis.search.runtime.degraded_reads import note_degraded_read, recording_degraded_reads
from dfo_apis.search.runtime.errors import LLMInfraError
from search.engine import core
from tests.apis.search.binding.test_stated_words_read import COMPLETION, FEMALE, LIFE_EXPECTANCY
from tests.apis.search.support._binders import FakeAsk, FixedBinder, answer_all, keep_the_pick
from tests.apis.search.support._builders import sv_arcs
from tests.apis.search.support._jev_golden import GOLDEN, GoldenItem, golden_paths, load_item
from tests.data_tools.indexes.statvar_members.role_grid import synthetic_index
from tests.data_tools.release.support import serving_index

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_GOLDEN = load_item(golden_paths()[0])
_DENOMINATORS = [GraphRef(ref="Amount_EconomicActivity_GrossDomesticProduction", label="GDP")]
_QUANTITY = QuantityRequest(
    variable="debt to GDP",
    denominators=_DENOMINATORS,
    bind_variable="debt to GDP Kenya",
    query_text="debt to GDP in Kenya since 2010",
)
_GEMINI_QUANTITY = QuantityOutput(stated_form="rate")
_GEMINI_USAGE = {"input_tokens": 7, "output_tokens": 3, "cached_tokens": 0}


class _GeminiDouble(FixedBinder):
    """Gemini answering `_GEMINI_QUANTITY` and electing `output`, counting its calls."""

    def __init__(self, output: _UniversalBindOutput, *, delay: float = 0.0) -> None:
        super().__init__(output, usage=_GEMINI_USAGE, name="gemini")
        self.quantity_calls = 0
        self.delay = delay

    async def read_quantity(self, request, *, llm):
        self.quantity_calls += 1
        await asyncio.sleep(self.delay)
        return _GEMINI_QUANTITY, _GEMINI_USAGE

    async def bind(self, request, *, llm):
        await asyncio.sleep(self.delay)
        return await super().bind(request, llm=llm)


class _CountingStep:
    """A house-policy step keeping the binder's pick, counting its calls and keeping the
    ratings each was passed."""

    def __init__(self) -> None:
        self.calls = 0
        self.ratings: list[object] = []

    def __call__(self, pool, *, ratings=None, holds=None, drafts=None):
        self.calls += 1
        self.ratings.append(ratings)
        return keep_the_pick(pool)


def _golden_request(step: _CountingStep, golden=_GOLDEN) -> BindRequest:
    request = golden.request
    return BindRequest(
        variable=request.variable,
        shapes=request.shapes,
        admitted_qualifiers=request.admitted_qualifiers,
        admitted_ties=request.admitted_ties,
        withheld_measure_axes=request.withheld_measure_axes,
        dropped_qualifier_phrases=request.dropped_qualifier_phrases,
        candidate_menus=request.candidate_menus,
        frame=request.frame,
        refused=request.refused,
        availability=request.availability,
        query_text=request.query_text,
        apply_policies=step,
        policy_chooses_on=request.policy_chooses_on,
    )


def _with_settings(monkeypatch: pytest.MonkeyPatch, **update: object) -> None:
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))


def _binder_parts(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("binder_part")]


def _fields(line: str) -> dict[str, str]:
    """The ``key=value`` fields of a ``binder_part`` line."""
    return dict(field.split("=", 1) for field in line.split(" ")[1:])


# -- routing -----------------------------------------------------------------------------


def test_a_query_keeps_its_binder_across_spellings_the_normalisation_folds():
    picked = [q for q in (f"aid to Kenya {n}" for n in range(200)) if routes_to_jev(q, 30)]

    assert picked
    for query in picked:
        assert routes_to_jev(f"  {query.replace(' ', '   ')}\t", 30)


@pytest.mark.parametrize("percent", [5, 25, 50])
def test_the_share_routed_to_jev_matches_the_percentage(percent: int):
    rng = random.Random(7)
    queries = ["".join(rng.choices(string.ascii_lowercase + " ", k=24)) for _ in range(20_000)]

    share = sum(routes_to_jev(q, percent) for q in queries) / len(queries)

    assert abs(share - percent / 100) < 0.01


def test_no_share_routes_nothing_and_a_full_share_everything():
    assert not routes_to_jev("gdp kenya", 0)
    assert routes_to_jev("gdp kenya", 100)
    assert routes_to_jev(None, 100)
    assert not routes_to_jev(None, 50)


@pytest.mark.parametrize(
    ("setting", "percent", "expected"),
    [
        ("gemini", 100, DirectBinder),
        ("jev", 100, FallbackBinder),
        ("jev", 0, DirectBinder),
        ("shadow", 0, ShadowBinder),
    ],
)
def test_the_setting_routes_to_its_binder(monkeypatch, setting, percent, expected):
    _with_settings(monkeypatch, binder=setting, jev_traffic_pct=percent)

    binder = configured_binder("gdp kenya")

    assert type(binder) is expected
    assert (binder.name, binder.model) == (
        ("jev", "jev-1.13.0")
        if expected is FallbackBinder
        else ("gemini", config.settings().engine_model)
    )


def test_the_jev_setting_alone_routes_every_query_to_jev(monkeypatch):
    monkeypatch.setenv("SEARCH_BINDER", "jev")
    monkeypatch.delenv("SEARCH_JEV_TRAFFIC_PCT", raising=False)
    monkeypatch.setattr(config, "SETTINGS", config.SearchSettings())

    routed = {type(configured_binder(f"aid to Kenya {n}")) for n in range(200)}

    assert routed == {FallbackBinder}
    assert type(configured_binder(None)) is FallbackBinder


def _routed_input(n: int) -> DatasetResubmitInput:
    """A request the models accept holding a lone surrogate: the code a resubmitted
    placeholder restates (a raw query and a parsed request's text fields refuse one)."""
    entry = ResubmitPlaceholderEntry(
        variable_text=f"aid to Kenya {n}", status="unsupported", code="code\ud800"
    )
    return DatasetResubmitInput(entries=[entry])


def test_a_request_with_a_lone_surrogate_routes_at_a_partial_share(monkeypatch):
    """A lone surrogate in an accepted request routes by its hash as any other text, the
    same way on every call."""
    _with_settings(monkeypatch, binder="jev", jev_traffic_pct=50)
    texts = [core._routing_text(_routed_input(n)) for n in range(200)]

    routed = [type(configured_binder(text)) for text in texts]

    assert routed == [type(configured_binder(text)) for text in texts]
    assert set(routed) == {FallbackBinder, DirectBinder}


# -- the Jev binder ----------------------------------------------------------------------


def test_the_jev_bind_call_sends_the_bind_request_and_assembles_its_answers():
    """The bind call asks `bind_request` over the menu, and its result is `bind_result` on
    the answers with the frame's stated form. The house policies run once."""
    step = _CountingStep()
    request = _golden_request(step)
    ask = FakeAsk(_GOLDEN.stored)

    result, usage = asyncio.run(JevBinder(ask=ask).bind(request, llm=None))

    ((state, questions),) = ask.requests
    assert (state, questions) == bind_request(jev_menu(request))
    expected, _conf = bind_result(
        jev_menu(_golden_request(_CountingStep())),
        _GOLDEN.answers,
        stated_form=frame_stated_form(request.frame),
    )
    assert result.output == expected.output
    assert result.binder == "jev"
    assert step.calls == (0 if result.output.ask else 1)
    assert usage == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "jev_input_tokens": 120,
        "jev_output_tokens": 4,
    }


def test_the_bind_rates_each_nominated_word_in_its_own_request():
    """A nominated word adds one ``unread|i|k`` noul to the bind request, by its menu
    index and its place among the shape's words, so a word holding a space or a bar keeps
    a clean id, and a request nominating none asks none. Jev's answers fill
    `BindResult.stated_words`, and a word Jev left unanswered stays unrated."""
    plain = _golden_request(_CountingStep())
    request = dataclasses.replace(
        plain, nominated_words=[("official",), ("development assistance", "a|b")]
    )
    ask = FakeAsk(_GOLDEN.stored, stated={"official": 0.2, "development assistance": 0.7})

    result, _usage = asyncio.run(JevBinder(ask=ask).bind(request, llm=None))

    ((_state, questions),) = ask.requests
    _plain_state, plain_questions = bind_request(jev_menu(plain))
    assert sorted(questions.keys() - plain_questions.keys()) == [
        "unread|0|0",
        "unread|1|0",
        "unread|1|1",
    ]
    assert plain_questions.keys() <= questions.keys()
    assert not [qid for qid in plain_questions if qid.startswith("unread|")]
    assert result.stated_words == {(0, "official"): 0.2, (1, "development assistance"): 0.7}


# A golden menu of two DAC1 shapes, with no shape of another house default dataset, and
# its bind request as the builder wrote it before the move questions existed.
_FIRST_REQUEST_ITEM = GOLDEN / "corpus-106c737765_p0.json"
_FIRST_REQUEST_BASE = GOLDEN.parent / "first_request_corpus-106c737765_p0.json"


def test_a_bind_sends_the_request_it_sent_before_the_house_move_questions():
    """The house move asks its questions in a request of their own after the election
    (`phase_rank_bind._judge_move`), so a bind's request, here over two DAC1 shapes, is
    byte for byte the one the builder wrote before the move questions."""
    state, questions = bind_request(jev_menu(load_item(_FIRST_REQUEST_ITEM).request))

    sent = json.dumps({"state": state, "questions": questions}, indent=1) + "\n"
    assert sent == _FIRST_REQUEST_BASE.read_text()


_GEMINI_FIRST_REQUEST_BASE = GOLDEN.parent / "gemini_first_request_corpus-106c737765_p0.json"


class _StopAtPrompt(Exception):
    pass


class _PromptRecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def generate_structured(self, *, prompt, system, schema):
        self.calls.append(
            {"prompt": prompt, "system": system, "schema": schema.model_json_schema()}
        )
        raise _StopAtPrompt


def test_the_gemini_bind_sends_the_request_it_sent_before_the_move_questions():
    """The Gemini binder's bind call, over the two DAC1 shapes the Jev check reads, sends
    byte for byte the prompt, system instruction and schema it sent before the move
    questions: the Gemini route asks them of the decision model in a call of its own
    (`gemini_decision`)."""
    request = load_item(_FIRST_REQUEST_ITEM).request
    llm = _PromptRecordingLLM()

    with pytest.raises(_StopAtPrompt):
        asyncio.run(GeminiBinder().bind(request, llm=llm))

    sent = json.dumps(llm.calls[0], indent=1) + "\n"
    assert sent == _GEMINI_FIRST_REQUEST_BASE.read_text()


def test_the_move_questions_ask_a_split_and_a_narrow_noul_on_each_slot():
    """Each slot the elected shape keys by and the house rule's table lacks takes a
    ``split|P`` and a ``narrow|P`` noul over the state field named, both quoting the house
    rule's table and its reading (`jev_request.move_questions`)."""
    context = {
        "house_table": "'Financial flow disbursements, OECD DAC2a'",
        "house_reading": "aid type 'official development assistance'",
    }

    questions = move_questions(
        (("crsPurpose", "sector"), ("crsTypeOfFlow", "flow")), field="query", context=context
    )

    assert sorted(questions) == [
        "narrow|crsPurpose",
        "narrow|crsTypeOfFlow",
        "split|crsPurpose",
        "split|crsTypeOfFlow",
    ]
    assert all(question["type"] == "noul" for question in questions.values())
    assert "`query`" in questions["split|crsPurpose"]["instructions"]
    for qid in ("split|crsPurpose", "narrow|crsPurpose"):
        assert context["house_table"] in questions[qid]["instructions"]
        assert context["house_reading"] in questions[qid]["instructions"]


# "lower secondary completion rate for girls in rural Nigeria" on a completion rate the
# bind restricted to Sex=Female, after rating "girls" as unread on it unrestricted.
_RESTATED_VARIABLE = "lower secondary completion rate for girls in rural"
_RESTATED_UNBOUND = SlotBindingDraft(axis="how", property_dcid="undataAge", kind="unbound")


def _restated_request(
    bindings: tuple[SlotBindingDraft, ...], rated: dict[str, float], served: tuple[str, ...] = ()
) -> StatedWordsRequest:
    decision = BindResult(
        output=_ELECTS_FIRST,
        binder="jev",
        stated_words={(0, word): rating for word, rating in rated.items()},
    )
    return StatedWordsRequest(
        variable=_RESTATED_VARIABLE,
        shape=COMPLETION,
        shape_index=0,
        words=("girls", "rural"),
        bindings=bindings,
        decision=decision,
        served=served,
    )


@pytest.mark.parametrize(
    ("bindings", "rated", "asked", "ratings"),
    [
        ((FEMALE, _RESTATED_UNBOUND), {"girls": 0.1, "rural": 0.8}, ("girls",), {"girls": 0.9}),
        ((FEMALE,), {"girls": 0.1, "rural": 0.2}, ("girls", "rural"), {"girls": 0.9}),
        ((_RESTATED_UNBOUND,), {"girls": 0.1, "rural": 0.8}, (), {"girls": 0.1}),
        ((FEMALE,), {"girls": 0.6, "rural": 0.8}, (), {"girls": 0.6}),
    ],
    ids=["bound-value", "unanswered-word", "no-bound-value", "above-the-bar"],
)
def test_jev_rates_its_unread_words_again_on_the_bound_values(bindings, rated, asked, ratings):
    """A word the bind rated below `stated_word_bar` is asked again in one request of its
    own once the bindings restrict the shape to a value, quoting the shape as restricted to
    that value with its slot no longer selectable, and that answer decides; a word it
    leaves unanswered is unrated. A word at or above the bar, and a shape with no bound
    value, keep the bind's rating and send no request."""
    ask = FakeAsk({}, stated={"girls": 0.9})
    request = _restated_request(bindings, rated)

    got, usage = asyncio.run(JevBinder(ask=ask).rate_words_stated(request, llm=None))

    kept = {word: rating for word, rating in rated.items() if word not in asked}
    assert got == kept | {word: ratings[word] for word in asked if word in ratings}
    if not asked:
        assert (ask.requests, usage) == ([], None)
        return
    ((state, questions),) = ask.requests
    assert (state, questions) == restated_request(
        _RESTATED_VARIABLE, COMPLETION, 0, asked, bindings=bindings
    )
    assert list(questions) == [f"unread|0|{k}" for k in range(len(asked))]
    quoted = questions["unread|0|0"]["instructions"]
    assert "restricted to Female" in quoted
    assert "parts selectable by Age" in quoted
    assert "Sex" not in quoted
    assert usage == JevCall(ms=0, input_tokens=120, output_tokens=4).usage


@pytest.mark.parametrize(
    ("served", "asked", "quoted"),
    [
        ((), (), None),
        (("School completion rate",), (), None),
        (("Primary completion rate",), ("girls", "rural"), "the series 'Primary completion rate'"),
        (
            ("School completion rate", "Primary completion rate"),
            ("girls", "rural"),
            "each of these series: 'School completion rate'; 'Primary completion rate'",
        ),
    ],
    ids=["none", "the-label", "one-other", "several"],
)
def test_jev_rates_its_words_again_on_the_served_series(served, asked, quoted):
    """The bind rated the words on the shape's label, so where the answer serves other
    series, one as several, every word it rated is asked again quoting them. An answer
    serving the label's series alone keeps the bind's ratings and sends no request."""
    ask = FakeAsk({}, stated={"girls": 0.1, "rural": 0.2})
    request = _restated_request((_RESTATED_UNBOUND,), {"girls": 0.9, "rural": 0.8}, served)

    got, _usage = asyncio.run(JevBinder(ask=ask).rate_words_stated(request, llm=None))

    if not asked:
        assert (ask.requests, got) == ([], {"girls": 0.9, "rural": 0.8})
        return
    ((state, questions),) = ask.requests
    assert (state, questions) == restated_request(
        _RESTATED_VARIABLE, COMPLETION, 0, asked, bindings=(_RESTATED_UNBOUND,), served=served
    )
    assert f"served as {quoted}" in questions["unread|0|0"]["instructions"]
    assert got == {"girls": 0.1, "rural": 0.2}


_AGE_60 = SlotBindingDraft(axis="how", property_dcid="age", kind="value", value_dcids=["Years60"])
_AGE_OPENED = SlotBindingDraft(
    axis="how",
    property_dcid="age",
    kind="unbound",
    evidence="requested_all",
    requested_all_phrase="by age",
)


@pytest.mark.parametrize(
    ("bindings", "asked"),
    [
        ((), ()),
        ((_RESTATED_UNBOUND,), ()),
        ((_AGE_60,), ("birth", "female")),
        ((_AGE_OPENED,), ("birth", "female")),
    ],
    ids=["no-binding", "other-slot-open", "bound-elsewhere", "opened"],
)
def test_jev_rates_its_words_again_once_the_bindings_override_the_definition(bindings, asked):
    """The bind quoted life expectancy as its definition fixes it, Age=years 0, so a word it
    rated at the bar or above rests on that value. Bindings that restrict or open age
    override it, so every word the bind rated is asked again on the bindings; a word it
    did not rate stays unrated."""
    ask = FakeAsk({}, stated={"birth": 0.1, "female": 0.2})
    decision = BindResult(
        output=_ELECTS_FIRST,
        binder="jev",
        stated_words={(0, "birth"): 1.0, (0, "female"): 0.9},
    )
    request = StatedWordsRequest(
        variable="female life expectancy at birth in years",
        shape=LIFE_EXPECTANCY,
        shape_index=0,
        words=("birth", "female", "years"),
        bindings=bindings,
        decision=decision,
    )

    got, _usage = asyncio.run(JevBinder(ask=ask).rate_words_stated(request, llm=None))

    if not asked:
        assert (ask.requests, got) == ([], {"birth": 1.0, "female": 0.9})
        return
    ((state, questions),) = ask.requests
    assert (state, questions) == restated_request(
        request.variable, LIFE_EXPECTANCY, 0, asked, bindings=bindings
    )
    assert got == {"birth": 0.1, "female": 0.2}


@pytest.mark.parametrize(
    ("bindings", "quoted", "absent"),
    [
        ((), "its definition fixes Age=years 0", "restricted to"),
        ((_AGE_60,), "restricted to Years 60", "its definition fixes"),
        ((_AGE_OPENED,), "parts selectable by Age", "its definition fixes"),
    ],
    ids=["unbound", "bound-elsewhere", "opened"],
)
def test_the_stated_word_questions_quote_what_the_measure_definition_fixes(
    bindings, quoted, absent
):
    """The ``unread|`` questions of the bind and of the restated request quote the values the
    measure's definition fixes on properties the bindings leave unrestricted, as Gemini's
    prompt does (`stated_words_read.implied_values`). The bind's other questions describe
    the shape without them."""
    request = BindRequest(
        variable="life expectancy at birth",
        shapes=[LIFE_EXPECTANCY],
        nominated_words=[("birth",)],
        query_text=None,
        apply_policies=keep_the_pick,
    )
    _state, asked = bind_request(jev_menu(request))
    _state, restated = restated_request(
        request.variable, LIFE_EXPECTANCY, 0, ("birth",), bindings=bindings
    )

    assert "its definition fixes Age=years 0" in asked["unread|0|0"]["instructions"]
    assert quoted in restated["unread|0|0"]["instructions"]
    assert absent not in restated["unread|0|0"]["instructions"]
    assert "definition" not in asked["m|0"]["instructions"]


class _RatingGemini(_GeminiDouble):
    """Gemini rating "girls" stated at 0.5."""

    async def rate_words_stated(self, request, *, llm):
        return {"girls": 0.5}, None


@pytest.mark.parametrize(
    ("binder", "rated", "ratings"),
    [
        ("jev", {"girls": 0.1, "rural": 0.8}, {"girls": 0.9, "rural": 0.8}),
        ("code", {}, {}),
        ("gemini", {}, {"girls": 0.5}),
    ],
    ids=["jev", "code-pinned", "gemini"],
)
def test_the_fallback_binder_rates_words_through_the_primary_unless_the_fallback_bound(
    binder, rated, ratings
):
    """Behind the fallback binder, a bind Jev answered or no model answered
    (`code_pinned.CODE_PINNED_BINDER`) has its words rated by Jev (`JevBinder.restated`),
    and one Gemini answered by Gemini."""
    request = _restated_request((FEMALE,), rated)
    assert request.decision is not None
    request = dataclasses.replace(
        request, decision=dataclasses.replace(request.decision, binder=binder)
    )
    fallback = FallbackBinder(
        primary=JevBinder(ask=FakeAsk(stated={"girls": 0.9})),
        fallback=_RatingGemini(_ELECTS_FIRST),
    )

    got, _usage = asyncio.run(fallback.rate_words_stated(request, llm=None))

    assert got == ratings


def test_a_failed_restated_request_rates_no_word_and_logs_its_own_line(caplog):
    """Behind the fallback binder, the request asking the words again logs a ``call=stated``
    ``binder_part`` line. A failed one falls back on nothing: Gemini is not asked, its line
    names no fallback, and it raises `LLMInfraError`, so the caller rates no word and notes
    the read as lost."""
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")
    request = _restated_request((FEMALE,), {"girls": 0.1, "rural": 0.8})
    gemini = _GeminiDouble(_ELECTS_FIRST)

    answered = FallbackBinder(
        primary=JevBinder(ask=FakeAsk(stated={"girls": 0.9})), fallback=gemini
    )
    ratings, _usage = asyncio.run(answered.rate_words_stated(request, llm=None))
    failing = FallbackBinder(
        primary=JevBinder(ask=FakeAsk(fail=JevError(None, "timeout"))), fallback=gemini
    )
    with pytest.raises(LLMInfraError):
        asyncio.run(failing.rate_words_stated(request, llm=None))

    assert ratings == {"girls": 0.9, "rural": 0.8}
    assert gemini.requests == []
    answer, failure = (_fields(line) for line in _binder_parts(caplog))
    assert {k: answer[k] for k in ("call", "served_by", "fallback", "jev_error", "questions")} == {
        "call": "stated",
        "served_by": "jev",
        "fallback": "-",
        "jev_error": "-",
        "questions": "1",
    }
    assert {k: failure[k] for k in ("call", "served_by", "fallback", "jev_error")} == {
        "call": "stated",
        "served_by": "-",
        "fallback": "-",
        "jev_error": "timeout",
    }


def test_the_jev_quantity_read_is_its_own_request():
    ask = FakeAsk(_GOLDEN.stored)
    request = QuantityRequest(
        variable=_GOLDEN.quantity_variable,
        denominators=_GOLDEN.denominators,
        bind_variable=_GOLDEN.request.variable,
        query_text=_GOLDEN.request.query_text,
    )

    output, _usage = asyncio.run(JevBinder(ask=ask).read_quantity(request, llm=None))

    ((state, questions),) = ask.requests
    assert (state, questions) == quantity_request(
        request.variable,
        request.denominators,
        bind_variable=request.bind_variable,
        query=request.query_text,
    )
    assert output == assemble_quantity(_GOLDEN.answers, _GOLDEN.denominators)


_PART_QUANTITY = dataclasses.replace(_QUANTITY, part=0, pool="ours")


def _quantity_sent(request: QuantityRequest) -> tuple[object, dict]:
    """The Jev request `request` sends, as `FakeAsk` records it."""
    state, questions = quantity_request(
        request.variable,
        request.denominators,
        bind_variable=request.bind_variable,
        query=request.query_text,
    )
    return state, dict(questions)


class _FirstRequestAsk(FakeAsk):
    """`FakeAsk` whose first request answers, times out, or waits until it is cancelled,
    as `first` says, and that answers every later request."""

    def __init__(self, first: str) -> None:
        super().__init__()
        self.first = first
        self.cancelled = False

    async def __call__(self, state, questions, *, settings):
        if not self.requests and self.first == "fails":
            self.requests.append((state, dict(questions)))
            raise JevError(None, "timeout")
        if not self.requests and self.first == "hangs":
            self.requests.append((state, dict(questions)))
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().__call__(state, questions, settings=settings)


_OTHER_QUANTITY = dataclasses.replace(_PART_QUANTITY, denominators=[])


@pytest.mark.parametrize(
    ("early", "first", "outcome", "booked"),
    [
        (_PART_QUANTITY, "answers", "served", 1),
        (_OTHER_QUANTITY, "answers", "differs", 2),
        (_OTHER_QUANTITY, "hangs", "differs", 1),
        (_OTHER_QUANTITY, "fails", "failed", 1),
    ],
    ids=["equal", "differs-answered", "differs-running", "differs-failed"],
)
def test_an_early_quantity_read_serves_only_an_equal_request(early, first, outcome, booked, caplog):
    """A part's own quantity read takes the answer of its early read
    (`FallbackBinder.start_quantity`) when it asks an equal request, and sends no request of
    its own. An early read of another request is discarded. One Jev answered books its
    usage with the part's read, so each request Jev answered is booked once, one
    running is cancelled and awaited, and one that failed logs ``failed``. The part's
    ``binder_part`` line reports the request that answered."""
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")
    ask = _FirstRequestAsk(first)
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=gemini)

    async def read():
        binder.start_quantity(early)
        task = binder._early[0].task
        for _ in range(100):
            if ask.requests:
                break
            await asyncio.sleep(0)
        answer = await binder.read_quantity(_PART_QUANTITY, llm=None)
        return answer, task.done()

    (_output, usage), settled = asyncio.run(read())

    served = outcome == "served"
    sent = [_quantity_sent(early)] + ([] if served else [_quantity_sent(_PART_QUANTITY)])
    assert ask.requests == sent
    assert (gemini.quantity_calls, ask.cancelled, settled) == (0, first == "hangs", True)
    one = JevCall(ms=0, input_tokens=120, output_tokens=4).usage
    assert usage == {key: count * booked for key, count in one.items()}
    (line,) = _binder_parts(caplog)
    assert (_fields(line)["served_by"], _fields(line)["fallback"]) == ("jev", "-")
    (early_line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("early")]
    assert _fields(early_line)["outcome"] == outcome


def test_a_failed_early_quantity_read_falls_back_without_a_second_jev_request(caplog):
    """An early read of the part's own request that failed is the part's failed Jev call:
    the part's read falls back to Gemini on its failure without another Jev request, and
    later calls of the part inherit it."""
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")
    ask = _FirstRequestAsk("fails")
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=gemini)

    async def read():
        binder.start_quantity(_PART_QUANTITY)
        return await binder.read_quantity(_PART_QUANTITY, llm=None)

    with recording_fallbacks() as fallbacks:
        answer = asyncio.run(read())

    assert answer == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    assert (len(ask.requests), gemini.quantity_calls) == (1, 1)
    assert fallbacks.reasons == ["timeout"]
    (line,) = _binder_parts(caplog)
    assert {k: _fields(line)[k] for k in ("served_by", "jev_error")} == {
        "served_by": "gemini",
        "jev_error": "timeout",
    }
    (early_line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("early")]
    assert _fields(early_line)["outcome"] == "failed"


def test_an_answered_early_read_a_raising_read_meets_books_into_the_record():
    """A part's read that raises after its early read of another request was answered
    books the early read's usage once, in the enclosing `recording_llm_usage` record."""

    class _AnswersOnceAsk(FakeAsk):
        async def __call__(self, state, questions, *, settings):
            if self.requests:
                raise JevError(None, "timeout")
            return await super().__call__(state, questions, settings=settings)

    class _RaisingGemini(_GeminiDouble):
        async def read_quantity(self, request, *, llm):
            raise LLMInfraError("gemini down")

    binder = FallbackBinder(
        primary=JevBinder(ask=_AnswersOnceAsk()), fallback=_RaisingGemini(_ELECTS_FIRST)
    )

    async def read():
        binder.start_quantity(_OTHER_QUANTITY)
        await binder._early[0].task
        with pytest.raises(LLMInfraError):
            await binder.read_quantity(_PART_QUANTITY, llm=None)

    with llm_clients.recording_llm_usage() as spent:
        asyncio.run(read())

    assert spent.calls == [JevCall(ms=0, input_tokens=120, output_tokens=4).usage]


def test_an_early_quantity_read_no_read_takes_is_cancelled():
    """An early read its part never takes is cancelled when the part drops it
    (`FallbackBinder.drop_quantity`)."""
    ask = _FirstRequestAsk("hangs")
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=_GeminiDouble(_ELECTS_FIRST))

    async def drop():
        binder.start_quantity(_PART_QUANTITY)
        for _ in range(100):
            if ask.requests:
                break
            await asyncio.sleep(0)
        await binder.drop_quantity(0)

    asyncio.run(drop())

    assert (len(ask.requests), ask.cancelled) == (1, True)


def _electing(item: GoldenItem) -> GoldenItem:
    """`item` with no ``none`` share in ``electq``, so a part whose stored share declines
    (`jev_assemble._declines`) elects."""
    electq = item.stored["electq"]
    probabilities = {k: p for k, p in electq["probabilities"].items() if k != "none"}
    choice = max(probabilities, key=probabilities.__getitem__)
    stored = {**item.stored, "electq": {**electq, "choice": choice, "probabilities": probabilities}}
    return dataclasses.replace(item, stored=stored)


# "World Bank loans", electing: its first answers draft a CRS purpose and a type of
# finance, so its bind asks a span round.
_SPANNED = _electing(load_item(GOLDEN / "synthetic-74b382efc5_p0.json"))


def _spanned_answers() -> dict[str, dict]:
    """The item's stored answers, with every span question of its second round answered
    (`answer_all`)."""
    menu = jev_menu(_SPANNED.request)
    spans = span_round(
        menu, _SPANNED.answers, stated_form=frame_stated_form(_SPANNED.request.frame)
    )
    asked = {qid: dict(question) for qid, question in spans.questions.items()}
    return {**answer_all(asked), **_SPANNED.stored}


class _FailsSecondRequest(FakeAsk):
    """`FakeAsk` timing out on its second request alone."""

    async def __call__(self, state, questions, *, settings):
        if self.requests:
            self.requests.append((state, dict(questions)))
            raise JevError(None, "timeout")
        return await super().__call__(state, questions, settings=settings)


def test_a_bind_whose_answers_name_two_slots_asks_a_span_round(caplog):
    """The second request asks the span round of the first's answers over the same state,
    and the bind assembles both rounds' answers. The ``binder_part`` line reports both
    requests, the span round's questions and the values the span rule left unbound."""
    stored = _spanned_answers()
    ask = FakeAsk(stored)
    request = _golden_request(_CountingStep(), _SPANNED)
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=_GeminiDouble(_ELECTS_FIRST))
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")

    result, usage = asyncio.run(binder.bind(request, llm=None))

    (first_state, first), (second_state, second) = ask.requests
    menu = jev_menu(request)
    form = frame_stated_form(request.frame)
    assert (first_state, first) == bind_request(menu)
    spans = span_round(menu, _SPANNED.answers, stated_form=form)
    assert second_state == first_state
    assert second == spans.questions
    assert spans.questions
    merged = JevAnswers(
        nouls={k: v["noul"] for k, v in stored.items() if v["type"] == "noul"},
        choices={k: v["probabilities"] for k, v in stored.items() if v["type"] == "choice"},
    )
    expected, conf = bind_result(
        jev_menu(_golden_request(_CountingStep(), _SPANNED)),
        merged,
        stated_form=form,
        populations=member_populations(request.shapes, spans.shapes),
    )
    assert result.output == expected.output
    assert usage is not None
    assert (usage["jev_input_tokens"], usage["jev_output_tokens"]) == (240, 8)
    (line,) = _binder_parts(caplog)
    fields = _fields(line)
    inferred = [
        f"{pid.partition(':')[2]}={value}"
        for pid, values in conf.inferred.items()
        for value in values
    ]
    assert inferred
    assert (fields["questions"], fields["span_questions"]) == (
        str(len(first) + len(second)),
        str(len(second)),
    )
    assert fields["inferred"].split(",") == inferred


def test_a_failed_span_round_falls_back_to_gemini(caplog):
    """A span round that gives no answer serves the bind from Gemini, and the
    ``binder_part`` line counts both requests' questions."""
    gemini = _GeminiDouble(_ELECTS_FIRST)
    ask = _FailsSecondRequest(_spanned_answers())
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=gemini)
    step = _CountingStep()
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")

    with recording_fallbacks() as record:
        result, _usage = asyncio.run(binder.bind(_golden_request(step, _SPANNED), llm=None))

    assert result.binder == "gemini"
    assert record.reasons == ["timeout"]
    assert step.calls == 1
    (_first, first), (_second, second) = ask.requests
    fields = _fields(*_binder_parts(caplog))
    assert (fields["questions"], fields["span_questions"], fields["inferred"]) == (
        str(len(first) + len(second)),
        str(len(second)),
        "-",
    )


def test_a_span_rule_past_its_search_budget_falls_back_to_gemini(monkeypatch, caplog):
    """A span rule that passes `SPAN_SEARCH_BUDGET` serves the bind from Gemini under
    ``span_budget``, before Jev's house policies run, so the policies run once, on
    Gemini's election."""
    monkeypatch.setattr(jev_assemble, "SPAN_SEARCH_BUDGET", 1)
    ask = FakeAsk(_spanned_answers())
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=_GeminiDouble(_ELECTS_FIRST))
    step = _CountingStep()
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")

    with recording_fallbacks() as record:
        result, _usage = asyncio.run(binder.bind(_golden_request(step, _SPANNED), llm=None))

    assert result.binder == "gemini"
    assert record.reasons == ["span_budget"]
    assert step.calls == 1
    assert len(ask.requests) == 2
    fields = _fields(*_binder_parts(caplog))
    assert (fields["fallback"], fields["jev_error"]) == ("span_budget", "span_budget")


def _unicorns(*, complete: bool) -> ShapeDraft:
    arcs = sv_arcs(
        pop_type="Unicorn", meas_prop="count", stat_type="measuredValue", label="", gender="Female"
    )
    return ShapeDraft(
        shape_id="unicorns",
        label="Unicorns",
        pop_type_dcid="Unicorn",
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="gender", label="gender"),),
        sv_arc_facts={"sv1": arcs},
        sv_arc_facts_complete=complete,
    )


@pytest.mark.parametrize(
    ("complete", "population"),
    [
        pytest.param(True, ({"gender": "Female"},), id="exact-set"),
        pytest.param(False, None, id="recall-sample"),
    ],
)
def test_a_member_population_is_read_only_where_it_is_complete(complete, population):
    """An exact elected set is the population. A recall sample of a five-tuple the index
    and the catalogue do not hold is none, so no draft is dropped over it."""
    assert member_population(_unicorns(complete=complete)) == population


def _flows() -> ShapeDraft:
    """A flow shape over the role grid's totals with untwinned two-role rows, whose public
    arrears row belongs to the two-role class an unbound query does not elect."""
    return ShapeDraft(
        shape_id="flows",
        label="Flows",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(
            SlotKeyDraft(axis="how", property_dcid="flowType", label="flow type"),
            SlotKeyDraft(axis="how", property_dcid="guarantee", label="guarantee"),
        ),
        slot_taxonomy={
            "how:flowType": ["Service", "Disbursement", "Arrears"],
            "how:guarantee": ["Public", "Private"],
        },
        sv_arc_facts_complete=False,
    )


def test_a_member_population_holds_every_role_class_a_later_binding_can_elect():
    """Binding public arrears elects the two-role row; the population read before any
    binding holds it, and the bind keeps both values the phrase names."""
    shape = _flows()
    menu_request = BindRequest(
        variable="public arrears",
        shapes=[shape],
        query_text="public arrears",
        apply_policies=keep_the_pick,
    )
    answers = JevAnswers(
        nouls={"m|0": 0.95, "n|how:flowType|2": 0.95, "n|how:guarantee|0": 0.95},
        choices={
            "elect": {"Shape 0": 1.0},
            "span|how:flowType|Arrears": {"arrears": 1.0},
            "span|how:guarantee|Public": {"public": 1.0},
            "span|measure": {"public arrears": 1.0},
        },
    )

    with serving_index(synthetic_index("totals with untwinned two-role rows")):
        population = member_population(shape)
        output, _conf = assemble(
            jev_menu(menu_request),
            answers,
            stated_form=None,
            populations={0: population} if population is not None else None,
        )

    assert population is not None
    assert {"flowType": "Arrears", "guarantee": "Public"} in population
    bound = {b.property_dcid: b.value_dcids for b in output.bindings if b.kind == "value"}
    assert bound == {"flowType": ["Arrears"], "guarantee": ["Public"]}


# -- the fallback ------------------------------------------------------------------------

_ELECTS_FIRST = _UniversalBindOutput(chosen_shape_index=0)


@pytest.mark.parametrize(
    ("fail", "reason"),
    [
        (JevError(None, "timeout"), "timeout"),
        (JevError(408, "request_timeout"), "timeout"),
        (JevError(429, "rate_limited"), "429"),
        (JevError(503, "server"), "5xx"),
        (JevError(402, "payment_required"), "402"),
        (JevError(None, "breaker_open"), "breaker_open"),
        (RequestTooLarge("a Jev state exceeds the request budget"), "too_large"),
        (JevError(401, "auth"), "error"),
        (JevError(None, "unanswered"), "error"),
        (RuntimeError("a defect on the Jev path"), "error"),
        (ValueError("a defect that is not an oversized request"), "error"),
    ],
)
def test_a_failed_jev_call_falls_back_to_gemini(caplog, fail, reason):
    """Each failure serves both calls from Gemini, records why in the request's fallback
    record, logs it on the ``binder_part`` line, and runs the house policies once."""
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=FakeAsk(fail=fail)), fallback=gemini)
    step = _CountingStep()
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")

    async def run() -> tuple[tuple, tuple]:
        quantity = await binder.read_quantity(_QUANTITY, llm=None)
        bound = await binder.bind(_golden_request(step), llm=None)
        return quantity, bound

    with recording_fallbacks() as record:
        quantity, (result, usage) = asyncio.run(run())

    assert quantity == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    assert (result.binder, usage) == ("gemini", _GEMINI_USAGE)
    assert result.output.chosen_shape_index == 0
    assert step.calls == 1
    assert record.reasons == [reason, reason]
    lines = _binder_parts(caplog)
    assert [line.split(" ")[1:5] for line in lines] == [
        ["call=quantity", "binder=jev", "served_by=gemini", f"fallback={reason}"],
        ["call=bind", "binder=jev", "served_by=gemini", f"fallback={reason}"],
    ]
    defects = [r for r in caplog.records if r.levelno == logging.ERROR]
    if isinstance(fail, JevError | RequestTooLarge):
        assert defects == []
    else:
        assert [(r.exc_info or (None,))[0] for r in defects] == [type(fail)] * 2


def test_a_defect_after_the_house_policies_ran_breaks_the_contract_not_bound_twice(monkeypatch):
    """A Jev bind that raises once the house policies chose on its election raises
    `PolicyContractError` from it, so no Gemini election runs them a second time and the
    part refuses."""

    def assemble_then_fail(menu, answers, *, stated_form, **_kwargs):
        menu.request.apply_policies(PolicyPool(measuring=(0,)))
        raise RuntimeError("a defect after the policies ran")

    monkeypatch.setattr(jev_module, "bind_result", assemble_then_fail)
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=FakeAsk(_GOLDEN.stored)), fallback=gemini)
    step = _CountingStep()

    with pytest.raises(PolicyContractError) as raised:
        asyncio.run(binder.bind(_golden_request(step), llm=None))
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert (step.calls, gemini.requests) == (1, [])


def test_a_part_whose_jev_call_fell_back_sends_its_later_calls_to_gemini_alone(caplog):
    """The quantity read of part 0 pays Jev's ceiling once. Its bind call goes straight to
    Gemini under the same cause, while part 1 still asks Jev. Only the failed request logs
    a ``jev_error`` and its Jev counts; the call that inherits the failure logs
    ``fallback=inherited`` and no counts."""
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")
    ask = FakeAsk(fail=JevError(None, "timeout"))
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=ask), fallback=gemini)

    async def run() -> tuple[BindResult, BindResult]:
        await binder.read_quantity(dataclasses.replace(_QUANTITY, part=0), llm=None)
        first, _usage = await binder.bind(
            dataclasses.replace(_golden_request(_CountingStep()), part=0), llm=None
        )
        other, _usage = await binder.bind(
            dataclasses.replace(_golden_request(_CountingStep()), part=1), llm=None
        )
        return first, other

    with recording_fallbacks() as record:
        first, other = asyncio.run(run())

    assert len(ask.requests) == 2
    assert (first.binder, other.binder) == ("gemini", "gemini")
    assert record.reasons == ["timeout"] * 3
    assert [line.split(" ")[1:6] for line in _binder_parts(caplog)] == [
        [
            "call=quantity",
            "binder=jev",
            "served_by=gemini",
            "fallback=timeout",
            "jev_error=timeout",
        ],
        ["call=bind", "binder=jev", "served_by=gemini", "fallback=inherited", "jev_error=-"],
        ["call=bind", "binder=jev", "served_by=gemini", "fallback=timeout", "jev_error=timeout"],
    ]
    failed, inherited, _other = (line.split(" ")[7:] for line in _binder_parts(caplog))
    assert failed[0] != "jev_ms=-"
    assert inherited == [
        "jev_ms=-",
        "questions=-",
        "chunks=-",
        "jev_input_tokens=-",
        "jev_output_tokens=-",
        "span_questions=-",
        "inferred=-",
    ]


def test_the_fallback_hands_the_jev_binder_a_policy_step_that_takes_ratings(monkeypatch):
    ratings = {0: 0.8}

    def assemble_with_ratings(menu, answers, *, stated_form, **_kwargs):
        choice = menu.request.apply_policies(PolicyPool(measuring=(0,)), ratings=ratings)
        return BindResult(output=_ELECTS_FIRST, binder="jev", policy_choice=choice), Confidence()

    monkeypatch.setattr(jev_module, "bind_result", assemble_with_ratings)
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=FakeAsk(_GOLDEN.stored)), fallback=gemini)
    step = _CountingStep()

    result, _usage = asyncio.run(binder.bind(_golden_request(step), llm=None))

    assert result.binder == "jev"
    assert step.ratings == [ratings]


def test_a_cancelled_jev_call_is_not_served_by_the_fallback():
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(
        primary=JevBinder(ask=FakeAsk(fail=asyncio.CancelledError())), fallback=gemini
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(binder.read_quantity(_QUANTITY, llm=None))
    assert gemini.quantity_calls == 0


def test_a_jev_answer_is_served_without_the_fallback(caplog):
    gemini = _GeminiDouble(_ELECTS_FIRST)
    binder = FallbackBinder(primary=JevBinder(ask=FakeAsk(_GOLDEN.stored)), fallback=gemini)
    step = _CountingStep()
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders.part_log")

    with recording_fallbacks() as record:
        result, _usage = asyncio.run(binder.bind(_golden_request(step), llm=None))

    assert result.binder == "jev"
    assert gemini.requests == []
    assert record.reasons == []
    assert step.calls == (0 if result.output.ask else 1)
    (line,) = _binder_parts(caplog)
    assert "served_by=jev fallback=- " in line
    assert "jev_input_tokens=120 jev_output_tokens=4" in line
    assert (_fields(line)["span_questions"], _fields(line)["inferred"]) == ("-", "-")


# -- the shadow --------------------------------------------------------------------------


def _shadow_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    prefix = "binder_shadow "
    return [
        json.loads(r.getMessage().removeprefix(prefix))
        for r in caplog.records
        if r.getMessage().startswith(prefix)
    ]


def _draws(*values: float):
    """A `draw` returning `values` in turn."""
    it = iter(values)
    return lambda: next(it)


def test_the_shadow_answers_with_gemini_without_waiting_for_jev(caplog):
    """A sampled call returns Gemini's answer while Jev is still held, so Jev is not on the
    answer's path. The Jev call runs its policies on its own step, and once Jev answers
    the comparison is logged with the part's join keys and Jev's request, and the
    ``binder_part`` line with Jev's tokens."""
    gemini = _GeminiDouble(_ELECTS_FIRST)
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")
    request = dataclasses.replace(_golden_request(_CountingStep()), part=2, pool="ours")

    async def run() -> tuple[tuple[BindResult, dict | None], int, bool, int]:
        gate = asyncio.Event()
        ask = FakeAsk(_GOLDEN.stored, gate=gate)
        binder = ShadowBinder(
            served=gemini, shadow=JevBinder(ask=ask), sample=0.5, draw=_draws(0.0, 0.5)
        )
        step = _CountingStep()
        answer = await binder.bind(dataclasses.replace(request, apply_policies=step), llm=None)
        held = len(ask.requests) == 1 and not gate.is_set()
        calls_at_answer = step.calls
        lines_at_answer = len(_shadow_lines(caplog)) + len(_binder_parts(caplog))
        gate.set()
        for _ in range(5):
            await asyncio.sleep(0)
        return answer, calls_at_answer, held, lines_at_answer

    (result, usage), calls, held, lines_at_answer = asyncio.run(run())

    assert held
    assert lines_at_answer == 0
    assert (result.binder, usage, calls) == ("gemini", _GEMINI_USAGE, 1)
    assert result.output.chosen_shape_index == 0
    (line,) = _shadow_lines(caplog)
    menu = [shape.shape_id for shape in request.shapes]
    assert {k: line[k] for k in ("call", "part", "pass", "control", "shadow_binder")} == {
        "call": "bind",
        "part": 2,
        "pass": "ours",
        "control": False,
        "shadow_binder": "jev",
    }
    assert (line["phrase"], line["menu"], line["failure"]) == (request.variable, menu, None)
    assert line["served"]["shape"] == menu[0]
    assert isinstance(line["agree"], bool)
    assert (line["input_tokens"], line["output_tokens"], line["chunks"]) == (120, 4, 1)
    assert line["questions"] == len(bind_request(jev_menu(request))[1])
    (part,) = _binder_parts(caplog)
    assert "binder=shadow served_by=gemini fallback=- " in part
    assert "jev_input_tokens=120 jev_output_tokens=4" in part


def test_an_unsampled_call_sends_nothing_to_jev(caplog):
    gemini = _GeminiDouble(_ELECTS_FIRST)
    ask = FakeAsk(_GOLDEN.stored)
    binder = ShadowBinder(served=gemini, shadow=JevBinder(ask=ask), sample=0.2, draw=lambda: 0.2)
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")

    answer = asyncio.run(binder.read_quantity(_QUANTITY, llm=None))

    assert answer == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    assert ask.requests == []
    assert _shadow_lines(caplog) == []
    (part,) = _binder_parts(caplog)
    assert "binder=shadow served_by=gemini" in part
    assert "jev_input_tokens=- " in part


def test_a_sampled_call_over_the_in_flight_cap_goes_unshadowed(monkeypatch):
    """With one shadow call allowed in flight, a call sampled while a held Jev shadow runs
    sends nothing to Jev, and once that shadow ends the next sampled call is shadowed."""
    _with_settings(monkeypatch, jev_shadow_max_inflight=1)

    async def run() -> list[int]:
        gate = asyncio.Event()
        ask = FakeAsk(_GOLDEN.stored, gate=gate)
        binder = ShadowBinder(
            served=_GeminiDouble(_ELECTS_FIRST),
            shadow=JevBinder(ask=ask),
            sample=1.0,
            draw=_draws(0.0, 0.5, 0.0, 0.5, 0.0, 0.5),
        )
        asked = []
        for _ in range(2):
            await binder.bind(_golden_request(_CountingStep()), llm=None)
            await asyncio.sleep(0)
            asked.append(len(ask.requests))
        gate.set()
        for _ in range(5):
            await asyncio.sleep(0)
        await binder.bind(_golden_request(_CountingStep()), llm=None)
        await asyncio.sleep(0)
        asked.append(len(ask.requests))
        return asked

    assert asyncio.run(run()) == [1, 1, 2]


def test_a_failed_shadow_call_leaves_the_answer_as_gemini_gives_it(caplog):
    gemini = _GeminiDouble(_ELECTS_FIRST, delay=0.01)
    ask = FakeAsk(fail=JevError(503, "server"))
    binder = ShadowBinder(
        served=gemini, shadow=JevBinder(ask=ask), sample=1.0, draw=_draws(0.0, 0.5)
    )
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")
    request = dataclasses.replace(_QUANTITY, part=0, pool="un_system")

    answer = asyncio.run(binder.read_quantity(request, llm=None))

    assert answer == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    (line,) = _shadow_lines(caplog)
    assert (line["call"], line["part"], line["pass"]) == ("quantity", 0, "un_system")
    assert (line["agree"], line["failure"], line["shadow"]) == (None, "5xx", None)
    assert line["denominators"] == [ref.ref for ref in _DENOMINATORS]
    assert (line["phrase"], line["bind_phrase"]) == (_QUANTITY.variable, _QUANTITY.bind_variable)
    (part,) = _binder_parts(caplog)
    assert "fallback=- jev_error=- " in part


class _FailsSecondQuantityRead:
    """An LLM answering the first quantity read and failing every later one."""

    def __init__(self) -> None:
        self.calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        self.calls += 1
        if self.calls > 1:
            raise LLMInfraError("control read failed")
        return QuantityOutput(stated_form="rate"), _GEMINI_USAGE


def test_a_failed_control_read_leaves_the_served_part_whole():
    """The control's quantity read fails and notes a degraded read inside its own task.
    The served part's record, which the task's context copy still points at, stays empty."""
    llm = _FailsSecondQuantityRead()
    binder = ShadowBinder(
        served=GeminiBinder(),
        shadow=JevBinder(ask=FakeAsk()),
        sample=1.0,
        control=1.0,
        draw=_draws(0.0, 0.0),
    )

    async def run():
        with recording_degraded_reads() as served:
            answer = await binder.read_quantity(_QUANTITY, llm=llm)
            for _ in range(5):
                await asyncio.sleep(0)
        return answer, served.reads

    (output, _usage), reads = asyncio.run(run())

    assert llm.calls == 2
    assert output.stated_form == "rate"
    assert reads == []


def test_a_failed_jev_shadow_call_leaves_the_served_part_whole():
    async def fail_with_a_lost_read(state, questions, *, settings):
        note_degraded_read("jev read")
        raise JevError(503, "server")

    binder = ShadowBinder(
        served=_GeminiDouble(_ELECTS_FIRST),
        shadow=JevBinder(ask=fail_with_a_lost_read),
        sample=1.0,
        draw=_draws(0.0, 0.5),
    )

    async def run():
        with recording_degraded_reads() as served:
            answer = await binder.read_quantity(_QUANTITY, llm=None)
            for _ in range(5):
                await asyncio.sleep(0)
        return answer, served.reads

    answer, reads = asyncio.run(run())

    assert answer == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    assert reads == []


class _ServiceScope:
    """A request spend scope double whose `for_service` scope is `service`."""

    def __init__(self) -> None:
        self.service = object()

    def for_service(self) -> object:
        return self.service


@pytest.mark.parametrize("request_scope", ["metered", "unmetered", "none"])
def test_a_shadow_call_reserves_as_the_service_and_never_clears_the_scope(request_scope):
    """The Jev shadow call runs in the request scope's `for_service` scope, the first-party
    tier's, while the served Gemini call keeps the request's. An `UNMETERED` request's shadow
    is unmetered too, and a request with no scope runs no shadow call."""
    scope = {"metered": _ServiceScope(), "unmetered": UNMETERED, "none": None}[request_scope]
    seen: dict[str, object] = {}

    async def ask(state, questions, *, settings):
        seen["shadow"] = SPEND_SCOPE.get()
        raise JevError(503, "server")

    class _ScopedGemini(_GeminiDouble):
        async def read_quantity(self, request, *, llm):
            seen["served"] = SPEND_SCOPE.get(None)
            return await super().read_quantity(request, llm=llm)

    binder = ShadowBinder(
        served=_ScopedGemini(_ELECTS_FIRST),
        shadow=JevBinder(ask=ask),
        sample=1.0,
        draw=_draws(0.0, 0.5),
    )

    async def run():
        token = SPEND_SCOPE.set(scope) if scope is not None else None  # type: ignore[arg-type]
        try:
            answer = await binder.read_quantity(_QUANTITY, llm=None)
            for _ in range(5):
                await asyncio.sleep(0)
            return answer
        finally:
            if token is not None:
                SPEND_SCOPE.reset(token)

    answer = contextvars.Context().run(asyncio.run, run())

    assert answer == (_GEMINI_QUANTITY, _GEMINI_USAGE)
    assert seen["served"] is scope
    if request_scope == "metered":
        assert isinstance(scope, _ServiceScope)
        assert seen["shadow"] is scope.service
    elif request_scope == "unmetered":
        assert seen["shadow"] is UNMETERED
    else:
        assert "shadow" not in seen


class _TwiceGemini(_GeminiDouble):
    """Gemini electing `outputs` in turn, spending its usage into the request's record
    (`recording_llm_usage`) on every call, and keeping the LLM each call was given."""

    def __init__(self, *outputs: _UniversalBindOutput) -> None:
        super().__init__(outputs[0])
        self._outputs = list(outputs)
        self.llms: list[object] = []

    async def bind(self, request, *, llm):
        self.llms.append(llm)
        output = self._outputs.pop(0)
        llm_clients.note_spent_usage(_GEMINI_USAGE)
        await asyncio.sleep(0)
        # `FixedBinder.bind` reads `_output` without awaiting, so the two calls never mix.
        self._output = output
        return await FixedBinder.bind(self, request, llm=llm)


def test_the_control_asks_gemini_again_and_never_jev_or_the_answer(caplog):
    """On the control share the second call is Gemini's, on an LLM without the memo, and
    it changes neither the answer, its usage, nor the served call's policy step. The line
    judges the shape, the bindings and the alternates apiece: the control's open slot
    binds nothing, so the bindings agree, and its alternate does not."""
    open_slot = SlotBindingDraft(axis="how", property_dcid="dac2aAidType", kind="unbound")
    control_output = _UniversalBindOutput(
        chosen_shape_index=1, bindings=[open_slot], also_plausible=[0]
    )
    gemini = _TwiceGemini(_ELECTS_FIRST, control_output)
    ask = FakeAsk(_GOLDEN.stored)
    binder = ShadowBinder(
        served=gemini,
        shadow=JevBinder(ask=ask),
        sample=0.5,
        control=0.05,
        draw=_draws(0.0, 0.04),
    )
    caplog.set_level(logging.INFO, logger="dfo_apis.search.binding.binders")
    step = _CountingStep()
    llm = llm_client.LLM(memo=object())

    async def run():
        with llm_clients.recording_llm_usage() as spent:
            answer = await binder.bind(_golden_request(step), llm=llm)
            for _ in range(5):
                await asyncio.sleep(0)
        return answer, spent.calls

    (result, usage), spent = asyncio.run(run())

    assert ask.requests == []
    assert (result.binder, result.output.chosen_shape_index, usage) == ("gemini", 0, _GEMINI_USAGE)
    assert step.calls == 1
    assert spent == [_GEMINI_USAGE]
    assert [type(x) for x in gemini.llms] == [llm_client.LLM, llm_client.LLM]
    served_llm, control_llm = gemini.llms
    assert served_llm is llm and control_llm._memo is None
    (line,) = _shadow_lines(caplog)
    assert (line["control"], line["shadow_binder"], line["agree"]) == (True, "gemini", False)
    assert (line["agree_bindings"], line["agree_also_plausible"]) == (True, False)
    assert line["served"]["shape"] == line["menu"][0]
    assert line["shadow"]["shape"] == line["menu"][1]
    assert (line["input_tokens"], line["questions"], line["chunks"]) == (7, None, None)
    (part,) = _binder_parts(caplog)
    assert "jev_ms=- " in part


# -- the Gemini binder's quantity read ---------------------------------------------------


class _QuantityRecordingLLM:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, type]] = []

    async def generate_structured(self, *, prompt, system, schema):
        self.requests.append((prompt, system, schema))
        return QuantityOutput(), None


def test_the_gemini_quantity_read_sends_what_it_sent_before_the_request_type():
    """The Gemini binder reads the request's phrase and denominators alone: its prompt,
    system text and schema are the ones `read_stated_quantity` sends for them."""
    llm = _QuantityRecordingLLM()

    asyncio.run(GeminiBinder().read_quantity(_QUANTITY, llm=llm))

    assert llm.requests == [
        (
            build_quantity_prompt("debt to GDP", _DENOMINATORS),
            _QUANTITY_SYSTEM_PROMPT,
            QuantityOutput,
        )
    ]


# -- usage -------------------------------------------------------------------------------


def test_gemini_usage_sums_to_the_same_three_keys():
    total = sum_usage(_GEMINI_USAGE, {"input_tokens": 5, "output_tokens": 1, "cached_tokens": 2})

    assert json.dumps(total) == ('{"input_tokens": 12, "output_tokens": 4, "cached_tokens": 2}')


def test_jev_tokens_survive_a_sum_with_a_gemini_read():
    """A part whose quantity read Gemini served and whose bind Jev served reports both,
    Jev's under its own keys."""
    jev = JevCall(ms=200, questions=40, chunks=1, input_tokens=120, output_tokens=4).usage

    assert sum_usage(_GEMINI_USAGE, jev) == {
        "input_tokens": 7,
        "output_tokens": 3,
        "cached_tokens": 0,
        "jev_input_tokens": 120,
        "jev_output_tokens": 4,
    }
    assert sum_usage(sum_usage(jev, _GEMINI_USAGE), jev)["jev_input_tokens"] == 240
