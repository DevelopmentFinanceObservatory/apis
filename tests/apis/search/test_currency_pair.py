"""A question about an exchange rate answers on the currencies it names, in either order, in the
one direction the source publishes, offers one candidate per currency where it names several,
and refuses on a currency the answer would lack. The reading leaves the members of a stored
definition alone."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import cast

import pytest

from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers, DecisionFailure
from dfo_apis.search.families.series.facts import read_constraints, read_five_tuple
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import matches_query_slots
from dfo_apis.search.retrieval.clients.graph import DetectedSV
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.retrieval.materialise.standard_members import (
    AdmittedStandardMembers,
    admit_standard_members,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import table_arcs
from dfo_data_tools.indexes.statvar_members.enumerate import group_of_arcs
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from scripts.stage_origin_catalogue_fixture import stage_fixture
from search.engine.region import currency_pair, phase_intake
from search.engine.region.availability import reading_key
from search.engine.region.currency_pair import currency_families
from search.engine.region.phase_election import _settle_reply
from search.engine.region.phase_intake import _phase_read_currencies
from search.engine.region.phase_place_materialise import _offer_currencies
from search.engine.region.pipeline import _admitted_phrases, _stating_currencies
from search.engine.region.place_set import PlaceSet
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.test_qualifier_guard import qualifier_state
from tests.data_tools.indexes.origin_catalogue.support import JobTables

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
    "INR": "Indian Rupee (INR)",
    "PKR": "Pakistan Rupee (PKR)",
    "XAF": "CFA Franc BEAC (XAF)",
    "XOF": "CFA Franc BCEAO (XOF)",
    "CHF": "Swiss Franc (CHF)",
    "AUD": "Australian Dollar (AUD)",
    "UGX": "Uganda Shilling (UGX)",
    "ZAR": "Rand (ZAR)",
    "SSP": "South Sudanese Pound (SSP)",
    "KRW": "South Korean Won (KRW)",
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


@dataclasses.dataclass
class _Model:
    """A decision model that names the currencies `named`, finds a currency's words in
    `words`, joins the pairs of words in `joined`, and answers yes to the question ids in
    `yes` and no to every other. It keeps the ids of each call and the text it read."""

    named: set[str]
    words: set[str]
    yes: set[str] = dataclasses.field(default_factory=set)
    joined: set[str] = dataclasses.field(default_factory=set)
    calls: list[set[str]] = dataclasses.field(default_factory=list)
    texts: list[str] = dataclasses.field(default_factory=list)

    async def decide(self, state, questions, *, settings, deadline=None) -> DecisionAnswers:
        self.calls.append(set(questions))
        self.texts.append(state["query"])
        words = list(dict.fromkeys(currency_pair._words(state["query"])))

        def holds(qid: str) -> bool:
            kind, _, name = qid.partition("|")
            if kind == "currency":
                return name in self.named
            if kind == "word":
                return words[int(name)] in self.words
            if kind == "joined":
                return any(
                    questions[qid]["instructions"].startswith(f"In `query`, are {pair} parts")
                    for pair in (
                        "'{}' and '{}'".format(*pair.casefold().split()) for pair in self.joined
                    )
                )
            return qid in self.yes

        nouls = {qid: 0.97 if holds(qid) else 0.03 for qid in questions}
        return DecisionAnswers(nouls=nouls, input_tokens=10, ms=1)


def _resolve(
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    model: _Model,
    *,
    entities: tuple[str, ...] = (),
    phrases: tuple[str, ...] = (),
    unit: str | None = None,
    door: str = "raw_text",
    alone: bool = True,
) -> tuple[ResolveState, RegionResult | None]:
    """The state of a part once `model` reads its currencies: a raw-text request's one part
    asking `query` when `alone`, and otherwise a part whose variable is `query`."""

    async def families(_hits):
        return _FAMILIES

    monkeypatch.setattr(currency_pair, "decide", model.decide)
    monkeypatch.setattr(phase_intake, "read_recalled_families", families)
    state = qualifier_state(
        variable="exchange rate" if alone else query,
        shape_draft=_SHAPE,
        bindings=[],
        unplaced=[],
        query_text=query if alone else None,
        entities=entities,
    )
    state.door = door  # ty: ignore[invalid-assignment]
    state.unit_text, state.unit_text_best_effort = unit, unit is not None
    state.dropped_qualifier_phrases = list(phrases)
    hits = [
        DetectedSV(dcid=dcid, score=score, type_of=None, sentence=None)
        for dcid, score in (("ExchangeRate_Currency_Standardized", 0.58), (_dcid("USD"), 0.5))
    ]
    state.rcl = Recall(candidates=hits, resolutions={})
    return state, asyncio.run(_phase_read_currencies(state))


def _codes(state: ResolveState) -> list[str]:
    """The currencies of the recalled members, in order, the family's total aside."""
    assert state.rcl is not None
    return [sv.dcid[-3:] for sv in state.rcl.candidates if sv.dcid.startswith("Standard")]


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


def test_a_member_named_for_another_currency_goes_by_its_code() -> None:
    leone = {**_MEMBERS[_dcid("INR")], "toCurrency": _nodes("SLE")}
    families = currency_families([{**_MEMBERS, _dcid("SLE"): leone}])
    assert families is not None
    assert (families.names["INR"], families.names["SLE"]) == (_NAMES["INR"], "SLE")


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
    ("query", "named", "words", "to", "warned"),
    [
        ("exchange rate of the euro to the dollar", "USD EUR", "euro dollar", "EUR", True),
        ("exchange rate from US dollar to euro", "USD EUR", "US dollar euro", "EUR", True),
        ("exchange rate cedi to dollar", "USD GHS", "cedi dollar", "GHS", True),
        ("shekel to dollar", "USD ILS", "shekel dollar", "ILS", True),
        ("Brazilian real to US dollar", "USD BRL", "Brazilian real US dollar", "BRL", True),
        ("euro and yen to the dollar", "USD EUR JPY", "euro yen dollar", "EUR JPY", True),
        ("euro and yen exchange rates", "EUR JPY", "euro yen", "EUR JPY", True),
        ("yuan exchange rate", "CNY", "yuan", "CNY", False),
        ("Kenyan shilling exchange rate", "KES", "Kenyan shilling", "KES", False),
        ("Taiwan dollar exchange rate", "TWD", "Taiwan dollar", "TWD", False),
        ("dollar exchange rate Kenya", "USD", "dollar", "", False),
        ("exchange rate United States", "", "", "", False),
    ],
)
def test_the_named_currencies_decide_the_slots_whatever_the_reply_drafts(
    monkeypatch, drafts, query, named, words, to, warned
) -> None:
    codes = to.split()
    state, refused = _resolve(
        monkeypatch, query, _Model(named=set(named.split()), words=set(words.split()))
    )
    assert refused is None
    bound = _bound(state, *drafts)
    # An answer has one unit, so it binds one currency, and each other is a candidate.
    assert bound["toCurrency"] == codes[:1]
    _offer_currencies(state)
    rivals = [{d.property_dcid: d.value_dcids for d in b} for b in state.breakdown_rivals.values()]
    assert [rival["toCurrency"] for rival in rivals] == [[code] for code in codes[1:]]
    # The member of each named currency clears the score floor the family's total misses, and
    # the dollar's rate to itself is no evidence of what the question asks.
    assert _codes(state) == codes
    if to:
        assert bound["fromCurrency"] == ["USD"]
        assert state.rcl is not None
        assert state.rcl.candidates[0].score == 0.65
    answer = _answer(query)
    stated = _stating_currencies(answer, state).warnings
    assert [w.code for w in stated] == (["exchange_rate_direction"] if warned else [])
    for warning in stated:
        assert warning.params == {
            "from_currency": "USD",
            "from_label": _NAMES["USD"],
            "to_currencies": codes,
            "to_labels": [_NAMES[code] for code in codes],
        }
    refusal = dataclasses.replace(answer, status="no_data", no_data_reason="no_observations")
    assert not _stating_currencies(refusal, state).warnings


def test_the_dollar_to_itself_answers_only_a_question_naming_it_twice(monkeypatch) -> None:
    model = _Model(named={"USD"}, words={"US", "dollar"}, yes={"both"})
    twice, _ = _resolve(monkeypatch, "US dollar to US dollar", model)
    assert _bound(twice)["toCurrency"] == ["USD"]
    assert _codes(twice) == ["USD"]
    unread, _ = _resolve(monkeypatch, "exchange rate", _Model(named=set(), words=set()))
    unread.currency_reading = None
    assert _bound(unread, _draft(_FROM, "USD"), _draft(_TO, "USD"))["toCurrency"] == []


def test_a_question_naming_no_currency_keeps_the_binders_draft(monkeypatch) -> None:
    state, _ = _resolve(monkeypatch, "exchange rate", _Model(named=set(), words=set()))
    bound = _bound(state, _draft(_FROM, "USD"), _draft(_TO, "KES"))
    assert bound == {"fromCurrency": ["USD"], "toCurrency": ["KES"]}


@pytest.mark.parametrize(
    ("places", "source"), [(("Ecuador",), ["USD"]), (("Ecuador", "Kenya"), []), ((), [])]
)
def test_an_open_rate_at_one_place_reads_the_places_own_series(monkeypatch, places, source) -> None:
    state, _ = _resolve(
        monkeypatch, "exchange rate", _Model(named=set(), words=set()), entities=places
    )
    state.place_sets = {name: PlaceSet(name=name, kind="place", node=None) for name in places}
    assert _bound(state) == {"fromCurrency": source, "toCurrency": []}
    if source:
        # Ecuador's one series converts the dollar to itself, and the open answer admits it.
        admitted = admit_standard_members(_SHAPE, state.bindings, ())
        assert isinstance(admitted, AdmittedStandardMembers)
        assert _dcid("USD") in admitted.member_facts


@pytest.mark.parametrize(
    ("query", "named", "words", "yes", "bound", "text"),
    [
        ("rupee to dollar", "USD PKR", "rupee dollar", "", ["PKR", "INR"], "rupee"),
        ("rupee exchange rate", "", "rupee", "", ["INR", "PKR"], "rupee"),
        ("rupees exchange rate", "", "rupees", "", ["INR", "PKR"], "rupees"),
        ("CFA franc rate", "XOF", "CFA franc", "which|franc", ["XOF", "XAF"], "CFA franc"),
        ("rupee rate Pakistan", "PKR", "rupee", "which|rupee", ["PKR"], None),
        ("Swiss franc rate", "CHF", "Swiss franc", "which|franc", ["CHF"], None),
    ],
)
def test_a_word_several_currencies_share_offers_each_unless_the_question_settles_it(
    monkeypatch, query, named, words, yes, bound, text
) -> None:
    model = _Model(named=set(named.split()), words=set(words.split()), yes=set(yes.split()))
    state, refused = _resolve(monkeypatch, query, model)
    assert refused is None
    # The likeliest is the elected reading.
    assert _bound(state)["toCurrency"] == bound[:1]
    _offer_currencies(state)
    assert len(state.breakdown_rivals) == len(bound) - 1
    reading = state.currency_reading
    assert reading is not None
    # The record of the word stays, and names every currency it can mean.
    (record,) = reading.records()
    assert [ref.ref for ref in record.named] == bound
    unsettled = [
        w.params
        for w in _stating_currencies(_answer(query), state).warnings
        if w.code == "exchange_rate_currency_unsettled"
    ]
    assert unsettled == (
        [
            {
                "cause": "several_fit",
                "words": text,
                "currencies": bound,
                "currency_labels": [_NAMES[code] for code in bound],
            }
        ]
        if text
        else []
    )


def test_a_currency_word_no_currency_answers_keeps_its_record(monkeypatch) -> None:
    model = _Model(named=set(), words={"florin"})
    state, refused = _resolve(monkeypatch, "florin exchange rate", model, phrases=("florin",))
    assert refused is None
    assert state.currency_reading is not None
    assert not state.currency_reading.states("florin")


def test_the_copies_of_one_shape_are_told_apart_and_capped(monkeypatch) -> None:
    codes = {"EUR", "JPY", "KES", "TWD", "BRL", "GHS", "CNY"}
    words = {"euro", "yen", "Kenyan", "Taiwan", "Brazilian", "cedi", "yuan"}
    state, _ = _resolve(monkeypatch, " ".join(sorted(words)), _Model(named=codes, words=words))
    _bound(state)
    _offer_currencies(state)
    readings = [state.bindings, *state.breakdown_rivals.values()]
    assert len({reading_key(_SHAPE, bindings) for bindings in readings}) == len(readings)
    assert len(readings) == settings().max_candidates < len(codes)
    assert state.breakdown_truncated


@pytest.mark.parametrize(
    ("query", "model", "terms"),
    [
        (
            "euro to the yen",
            _Model(named={"EUR", "JPY"}, words={"euro", "yen"}, yes={"cross"}),
            [("Euro (EUR)", "unbound"), ("Yen (JPY)", "unbound")],
        ),
        (
            "German mark to dollar",
            _Model(named={"USD"}, words={"German", "mark", "dollar"}, yes={"unheld"}),
            [("German mark", "no_vocabulary")],
        ),
    ],
)
def test_a_currency_the_answer_would_lack_refuses_by_name(monkeypatch, query, model, terms) -> None:
    state, refused = _resolve(monkeypatch, query, model)
    assert refused is not None
    assert (refused.status, refused.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert [(q.text, q.disposition) for q in refused.unbound_qualifiers] == terms
    assert state.var_usage == {
        "decision_input_tokens": 10 * len(model.calls),
        "decision_output_tokens": 0,
    }


def test_only_the_currencies_sharing_a_word_are_asked_about_first(monkeypatch) -> None:
    def asked(model: _Model) -> list[set[str]]:
        return [{q[-3:] for q in call if q.startswith("currency|")} for call in model.calls]

    held = _Model(named={"EUR"}, words={"euro"})
    _resolve(monkeypatch, "euro exchange rate", held)
    assert asked(held) == [{"EUR"}]
    # "shekel" is a currency's word that no name holds, so the rest are asked about too.
    spelt = _Model(named={"USD", "ILS"}, words={"shekel", "dollar"})
    _resolve(monkeypatch, "shekel to dollar", spelt)
    dollars = {"USD", "TWD", "AUD"}
    assert asked(spelt) == [dollars, _NAMES.keys() - dollars]


@pytest.mark.parametrize(
    ("query", "named", "words", "joined", "calls", "codes"),
    [
        ("Japanese yen rate", "JPY", "Japanese yen", {"Japanese yen"}, 1, "JPY"),
        ("New Israeli shekel rate", "ILS", "New Israeli shekel", {"Israeli shekel"}, 1, "ILS"),
        (
            "Kenyan shilling to the Ugandan shilling",
            "KES UGX",
            "Kenyan shilling Ugandan",
            {"Ugandan shilling"},
            1,
            "KES UGX",
        ),
        ("Australian dollar to the euro", "AUD EUR", "Australian dollar euro", set(), 1, "EUR AUD"),
        # Two currencies side by side are two names, so the word no name holds is asked about.
        ("shekel dollar rate", "USD ILS", "shekel dollar", set(), 2, "ILS"),
        (
            "Japanese yen to shekel",
            "JPY ILS",
            "Japanese yen shekel",
            {"Japanese yen"},
            2,
            "JPY ILS",
        ),
    ],
)
def test_a_nationality_beside_a_named_currency_needs_no_second_call(
    monkeypatch, query, named, words, joined, calls, codes
) -> None:
    model = _Model(
        named=set(named.split()),
        words=set(words.split()),
        yes={"which|shilling", "cross"} if "shilling" in query else set(),
        joined=joined,
    )
    state, _ = _resolve(monkeypatch, query, model)
    assert len(model.calls) == calls
    assert state.currency_reading is not None
    assert set(state.currency_reading.targets) == set(codes.split())


def test_a_word_of_a_named_currency_offers_no_other_currency_sharing_it(monkeypatch) -> None:
    model = _Model(
        named={"ZAR"},
        words={"South", "African", "rand"},
        joined={"South African", "African rand"},
    )
    state, _ = _resolve(monkeypatch, "South African rand rate", model)
    assert state.currency_reading is not None
    assert state.currency_reading.targets == ("ZAR",)


def test_a_currency_named_outright_is_elected_before_a_shared_word(monkeypatch) -> None:
    model = _Model(named={"EUR"}, words={"rupee", "euro"})
    state, _ = _resolve(monkeypatch, "rupee and euro rates", model)
    assert state.currency_reading is not None
    assert state.currency_reading.targets == ("EUR", "INR", "PKR")


@pytest.mark.parametrize("door", ["parsed", "raw_text"])
def test_the_reading_sees_the_qualifiers_of_a_part(monkeypatch, door) -> None:
    model = _Model(named={"KES"}, words={"Kenyan", "shilling"}, yes={"phrase|0"})
    state, _ = _resolve(
        monkeypatch,
        "exchange rate",
        model,
        phrases=("Kenyan shilling",),
        entities=("Kenya",),
        door=door,
        alone=False,
    )
    assert model.texts == ["exchange rate, Kenyan shilling, Kenya"]
    assert _bound(state)["toCurrency"] == ["KES"]
    assert "kenyan shilling" in _admitted_phrases(state, _answer("exchange rate"), {})
    assert state.entities == ["Kenya"]


@pytest.mark.parametrize(
    ("query", "named", "entity", "kept"),
    [
        ("exchange rate from US dollar to euro", "USD EUR", "euro", False),
        ("Kenyan shilling exchange rate", "KES", "Kenya", False),
        ("Kenyan shilling to the US dollar in Kenya", "USD KES", "Kenya", True),
        ("US dollar to euro exchange rate in the US", "USD EUR", "US", True),
        ("US dollar to euro exchange rate", "USD EUR", "US", False),
        # The model names no currency, so nothing was read in the place's stead.
        ("euro exchange rate", "", "euro", True),
    ],
)
def test_an_entity_leaves_only_where_its_words_were_read_as_a_currency(
    monkeypatch, query, named, entity, kept
) -> None:
    words = {"US", "dollar", "euro", "Kenyan", "shilling"}
    model = _Model(named=set(named.split()), words=words, yes={"place|0", "which|shilling"})
    state, _ = _resolve(monkeypatch, query, model, entities=(entity,))
    assert state.entities == ([entity] if kept else [])
    assert [place.name for place in state.frame.places] == state.entities


def test_the_unit_read_from_a_currency_leaves_a_raw_text_part_alone(monkeypatch) -> None:
    for door, unit in (("raw_text", None), ("parsed", "US dollars")):
        model = _Model(named={"KES"}, words={"Kenyan", "shilling"}, yes={"which|shilling"})
        state, _ = _resolve(monkeypatch, "Kenyan shilling", model, unit="US dollars", door=door)
        assert state.unit_text == unit


def test_unread_currencies_keep_the_draft_and_say_so(monkeypatch) -> None:
    class _Failing(_Model):
        async def decide(self, state, questions, *, settings, deadline=None):
            raise DecisionFailure("TimeoutError", sent=True)

    with recording_degraded_reads() as lost:
        state, refused = _resolve(monkeypatch, "euro to dollar", _Failing(named=set(), words=set()))
    assert refused is None
    assert not lost.storable
    assert _bound(state, _draft(_FROM, "USD"), _draft(_TO, "EUR"))["toCurrency"] == ["EUR"]
    (warning,) = _stating_currencies(_answer("euro to dollar"), state).warnings
    assert warning.code == "exchange_rate_currency_unsettled"
    assert warning.params == {"cause": "unread"}
    assert _bound(state, _draft(_FROM, "USD"), _draft(_TO, "USD"))["toCurrency"] == []


def test_a_stored_definition_with_an_open_target_keeps_every_member(tmp_path) -> None:
    """The dev graph's family holds 151 rates from the dollar, its own among them, which is
    the one rate Ecuador has. The mint, a refresh and a resubmit resolve all of them."""
    root = Path(__file__).resolve().parents[2] / "fixtures" / "origin_catalogue_eval"
    tables = load_catalogue(stage_fixture(root, tmp_path / "eval"))
    catalogue = cast(Catalogue, JobTables(tables))
    arcs = {
        dcid: found
        for dcid in tables.tables.base_variables
        if "ExchangeRate_Currency_FromCurrency_USD" in dcid
        and isinstance(found := table_arcs(catalogue, dcid), dict)
    }
    (family,) = {
        five
        for a in arcs.values()
        if (five := read_five_tuple(a)).measurement_qualifier == "StandardizedCurrency"
    }
    members = {dcid: a for dcid, a in arcs.items() if read_five_tuple(a) == family}
    slots: dict[str, SlotBinding] = {"fromCurrency": ("value", "USD"), "toCurrency": ("unbound",)}
    group = group_of_arcs(
        family,
        {
            dcid: {
                prop: tuple(node.get("dcid") or node["value"] for node in entry["nodes"])
                for prop, entry in a.items()
            }
            for dcid, a in members.items()
        },
        slots=slots,
    )
    minted = {member.stat_var for member in group.members}
    assert len(minted) == 151
    assert minted == {
        dcid for dcid, a in members.items() if matches_query_slots(ArcsMemberFacts(arcs=a), slots)
    }
    ecuador = [d for d in minted if "country/ECU" in (tables.base_places(d) or ())]
    assert [read_constraints(members[d]) for d in ecuador] == [
        {"fromCurrency": "USD", "toCurrency": "USD"}
    ]
