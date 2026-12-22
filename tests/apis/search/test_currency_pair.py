"""A question about an exchange rate answers on the currencies it names, in either order, in the
one direction the source publishes, and refuses on a currency the answer would lack."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers, DecisionFailure
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.retrieval.clients.graph import DetectedSV
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.retrieval.materialise.standard_members import (
    AdmittedStandardMembers,
    admit_standard_members,
)
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_data_tools.indexes.statvar_members.role_elections import confirm_member
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from search.engine.region import currency_pair, phase_intake
from search.engine.region.currency_pair import currency_families
from search.engine.region.phase_election import _settle_reply
from search.engine.region.phase_intake import _phase_read_currencies
from search.engine.region.pipeline import _admitted_phrases, _stating_currency_direction
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.test_qualifier_guard import qualifier_state

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

# The names FAO's standardized family gives its members.
_NAMES = {
    "USD": "US Dollar (USD)",
    "EUR": "Euro (EUR)",
    "JPY": "Yen (JPY)",
    "KES": "Kenyan Shilling (KES)",
    "TWD": "New Taiwan Dollar (TWD)",
    "BRL": "Brazilian Real (BRL)",
    "GHS": "Ghana Cedi (GHS)",
    "CNY": "Yuan Renminbi (CNY)",
    "ILS": "New Israeli Sheqel (ILS)",
}
_FROM = SlotKeyDraft(axis="how", property_dcid="fromCurrency", label="from currency")
_TO = SlotKeyDraft(axis="how", property_dcid="toCurrency", label="to currency")


def _nodes(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def _dcid(code: str) -> str:
    return f"StandardizedCurrency_ExchangeRate_Currency_FromCurrency_USD_ToCurrency_{code}"


_MEMBERS = {
    "ExchangeRate_Currency_Standardized": {
        "name": {"nodes": [{"value": "Exchange Rate, Standardized"}]}
    }
} | {
    _dcid(code): {
        "name": {
            "nodes": [
                {"value": f"Standardized currency exchange rate from US Dollar (USD) to {name}"}
            ]
        },
        "constraintProperties": _nodes("fromCurrency", "toCurrency"),
        "fromCurrency": _nodes("USD"),
        "toCurrency": _nodes(code),
    }
    for code, name in _NAMES.items()
}
_SHAPE = ShapeDraft(
    shape_id="standardized",
    label="Standardized currency exchange rate",
    pop_type_dcid="Currency",
    meas_prop_dcid="exchangeRate",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="StandardizedCurrency",
    meas_denom_dcid=None,
    slot_keys=(_FROM, _TO),
    sv_arc_facts=_MEMBERS,
    slot_taxonomy={"how:fromCurrency": ["USD"], "how:toCurrency": list(_NAMES)},
    value_labels={code: code for code in _NAMES},
)
_FAMILIES = currency_families([_MEMBERS])


def _draft(slot: SlotKeyDraft, value: str | None) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis=slot.axis,
        property_dcid=slot.property_dcid,
        kind="unbound" if value is None else "value",
        value_dcids=[] if value is None else [value],
    )


def _resolve(
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    yes: set[str],
    *,
    entities: tuple[str, ...] = (),
    phrases: tuple[str, ...] = (),
    unit: str | None = None,
    door: str = "raw_text",
) -> tuple[ResolveState, RegionResult | None]:
    """The state of a part asking `query` once its currencies are read, by a decision model
    that answers yes to the question ids in `yes` and no to every other."""

    async def decide(_state, questions, *, settings, deadline=None) -> DecisionAnswers:
        assert yes <= questions.keys()
        nouls = {qid: 0.97 if qid in yes else 0.03 for qid in questions}
        return DecisionAnswers(nouls=nouls, input_tokens=10, ms=1)

    async def families(_hits):
        return _FAMILIES

    monkeypatch.setattr(currency_pair, "decide", decide)
    monkeypatch.setattr(phase_intake, "read_recalled_families", families)
    state = qualifier_state(
        variable="exchange rate",
        shape_draft=_SHAPE,
        bindings=[],
        unplaced=[],
        query_text=query,
        entities=entities,
    )
    state.door = door  # ty: ignore[invalid-assignment]
    state.unit_text, state.unit_text_best_effort = unit, unit is not None
    state.dropped_qualifier_phrases = list(phrases)
    total = DetectedSV(
        dcid="ExchangeRate_Currency_Standardized", score=0.58, type_of=None, sentence=None
    )
    state.rcl = Recall(candidates=[total], resolutions={})
    return state, asyncio.run(_phase_read_currencies(state))


def _bound(state: ResolveState, *drafts: SlotBindingDraft) -> dict[str | None, list[str]]:
    state.bindings = _settle_reply(state, _SHAPE, drafts).bindings
    return {draft.property_dcid: draft.value_dcids for draft in state.bindings}


def _answer(text: str) -> RegionResult:
    return RegionResult(
        variable_text=text,
        status="definite",
        specs=(),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
    )


def test_a_currency_is_named_by_what_its_member_adds_to_the_family_name() -> None:
    assert _FAMILIES is not None
    assert (_FAMILIES.fixed, dict(_FAMILIES.names)) == ("USD", _NAMES)
    assert _FAMILIES.members == {code: _dcid(code) for code in _NAMES}


@pytest.mark.parametrize(
    "drafts",
    [
        [_draft(_FROM, "USD"), _draft(_TO, "USD")],
        [_draft(_FROM, None), _draft(_TO, "USD")],
        [_draft(_FROM, None), _draft(_TO, None)],
        [],
    ],
    ids=["dollar-on-both", "dollar-as-target", "both-open", "nothing"],
)
@pytest.mark.parametrize(
    ("query", "yes", "to", "warned"),
    [
        ("exchange rate of the euro to the dollar", {"USD", "EUR"}, ["EUR"], ["EUR"]),
        ("exchange rate from US dollar to euro", {"USD", "EUR"}, ["EUR"], ["EUR"]),
        ("exchange rate cedi to dollar", {"USD", "GHS"}, ["GHS"], ["GHS"]),
        ("shekel to dollar", {"USD", "ILS"}, ["ILS"], ["ILS"]),
        ("Brazilian real to US dollar exchange rate", {"USD", "BRL"}, ["BRL"], ["BRL"]),
        ("euro and yen to the dollar", {"USD", "EUR", "JPY"}, ["EUR", "JPY"], ["EUR", "JPY"]),
        ("yuan exchange rate", {"CNY"}, ["CNY"], None),
        ("Kenyan shilling exchange rate", {"KES"}, ["KES"], None),
        ("Taiwan dollar exchange rate", {"TWD"}, ["TWD"], None),
        ("dollar exchange rate Kenya", {"USD"}, [], None),
        ("exchange rate United States", set(), [], None),
    ],
)
def test_the_named_currencies_decide_the_slots_whatever_the_reply_drafts(
    monkeypatch, drafts, query, yes, to, warned
) -> None:
    state, refused = _resolve(monkeypatch, query, {f"currency|{code}" for code in yes})
    assert refused is None
    bound = _bound(state, *drafts)
    assert bound["toCurrency"] == to
    if to:
        assert bound["fromCurrency"] == ["USD"]
        # The member of each named currency clears the score floor the family's total misses.
        assert state.rcl is not None
        assert [sv.dcid for sv in state.rcl.candidates[: len(to)]] == [_dcid(c) for c in to]
        assert state.rcl.candidates[0].score == 0.65
    answer = _answer(query)
    params = [w.params for w in _stating_currency_direction(answer, state).warnings]
    assert params == (
        [
            {
                "from_currency": "USD",
                "from_label": _NAMES["USD"],
                "to_currencies": warned,
                "to_labels": [_NAMES[code] for code in warned],
            }
        ]
        if warned
        else []
    )
    refusal = dataclasses.replace(answer, status="no_data", no_data_reason="no_observations")
    assert not _stating_currency_direction(refusal, state).warnings


def test_the_dollar_to_itself_answers_only_a_question_naming_it_twice(monkeypatch) -> None:
    twice, _ = _resolve(monkeypatch, "US dollar to US dollar", {"currency|USD", "both"})
    assert _bound(twice)["toCurrency"] == ["USD"]
    unread, _ = _resolve(monkeypatch, "exchange rate", set())
    unread.currency_reading = None
    assert _bound(unread, _draft(_FROM, "USD"), _draft(_TO, "USD"))["toCurrency"] == []


@pytest.mark.parametrize(
    ("query", "yes", "terms"),
    [
        (
            "euro to the yen",
            {"currency|EUR", "currency|JPY", "cross"},
            [("Euro (EUR)", "unbound"), ("Yen (JPY)", "unbound")],
        ),
        (
            "bitcoin to dollar",
            {"currency|USD", "unheld", "missing|0"},
            [("bitcoin", "no_vocabulary")],
        ),
    ],
)
def test_a_currency_the_answer_would_lack_refuses_by_name(monkeypatch, query, yes, terms) -> None:
    state, refused = _resolve(monkeypatch, query, yes)
    assert refused is not None
    assert (refused.status, refused.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert [(q.text, q.disposition) for q in refused.unbound_qualifiers] == terms
    assert state.var_usage == {"decision_input_tokens": 10, "decision_output_tokens": 0}


def test_words_read_from_a_currency_name_leave_the_part(monkeypatch) -> None:
    yes = {"currency|USD", "currency|KES", "place|0", "phrase|0"}
    state, _ = _resolve(
        monkeypatch,
        "Kenya shilling to US dollar",
        yes,
        entities=("US", "Kenya"),
        phrases=("shilling to US dollar", "monthly average"),
        unit="US dollars",
    )
    assert (state.entities, state.unit_text) == (["Kenya"], None)
    assert [place.name for place in state.frame.places] == ["Kenya"]
    assert state.frame.unit is None
    answer = _answer("exchange rate")
    admitted = _admitted_phrases(state, answer, {})
    assert "shilling to us dollar" in admitted
    assert "monthly average" not in admitted

    # A parsed request states its entities and its unit itself.
    parsed, _ = _resolve(
        monkeypatch,
        "Kenya shilling",
        {"currency|KES"},
        entities=("US", "Kenya"),
        unit="US dollars",
        door="parsed",
    )
    assert (parsed.entities, parsed.unit_text) == (["US", "Kenya"], "US dollars")


def test_unread_currencies_fail_the_part(monkeypatch) -> None:
    async def fail(*_args, **_kwargs):
        raise DecisionFailure("TimeoutError", sent=True)

    monkeypatch.setattr(currency_pair, "decide", fail)
    assert _FAMILIES is not None
    with pytest.raises(LLMInfraError):
        asyncio.run(
            currency_pair.read_currencies(
                "euro to dollar",
                _FAMILIES,
                places=[],
                phrases=[],
                binder=qualifier_state(
                    variable="x", shape_draft=_SHAPE, bindings=[], unplaced=[]
                ).binder,
                deadline=None,
            )
        )


@pytest.mark.parametrize(("target", "held"), [(None, False), ("USD", True)])
def test_the_identity_rate_is_a_member_only_where_the_target_is_bound(target, held) -> None:
    admitted = admit_standard_members(_SHAPE, [_draft(_FROM, "USD"), _draft(_TO, target)], ())
    assert isinstance(admitted, AdmittedStandardMembers)
    assert (_dcid("USD") in admitted.member_facts) is held

    minted = confirm_member(
        _dcid("USD"),
        {
            "populationType": ("Currency",),
            "measuredProperty": ("exchangeRate",),
            "statType": ("measuredValue",),
            "constraintProperties": ("fromCurrency", "toCurrency"),
            "fromCurrency": ("USD",),
            "toCurrency": ("USD",),
        },
        five_tuple=FiveTuple(
            population_type="Currency",
            measured_property="exchangeRate",
            stat_type="measuredValue",
            measurement_qualifier=None,
            measurement_denominator=None,
        ),
        slots={
            "fromCurrency": ("value", "USD"),
            "toCurrency": ("unbound",) if target is None else ("value", target),
        },
    )
    assert (minted.member is not None) is held
