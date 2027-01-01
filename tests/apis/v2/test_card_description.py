"""What a card of `/v2` states of its version beside the version's record: the unit of its rows, the
warnings of the version, and what nobody counted."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from typing import get_args

import pytest

from dfo_apis.contract import caveat_severity
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.presentation.components.card_description import CardDescriber
from dfo_apis.stores.database.stored_facts import BuildFacts, FindingFacts, FindingKind, ZeroFacts
from dfo_data_tools.assembler.mint.provenance import WARNINGS_AS_CAVEATS
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.description.records.facts import SCHEMA_VERSION, CaveatFact, LabelEvidence
from dfo_data_tools.description.records.steps import (
    ComposedUnit,
    LeftOut,
    SimpleUnit,
    Step,
    VariableSide,
)
from dfo_data_tools.description.text.compose import describe_card
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import contract, facts_of
from tests.data_tools.description.text.test_accept_compose import (
    GNI,
    ODA,
    computed_record,
    dataset_record,
    drawn_series,
    retrieve,
    selection_facts,
    todays_words,
    variable_facts,
)

_VARIABLE, _KENYA = "SV_drawn", "country/KEN"


def _card(
    *steps,
    unit=None,
    units=(),
    caveats=(),
    warnings=(),
    trace=None,
    opening=(),
    marked=(),
    made=(),
    zeros=None,
):
    """The description of a card of one series in `unit`, which its rows call `units`. `steps` make
    it a card of a calculation, and `made` are those of a dataset."""
    record = (
        computed_record([retrieve("s0", ODA), *steps], list(caveats), [ODA])
        if steps
        else dataset_record(
            variables=variable_facts([]),
            steps=list(made),
            caveats=list(caveats),
            schema_version=SCHEMA_VERSION,
        )
    )
    findings = tuple(FindingFacts(kind=FindingKind.YEARS_LACKING, as_zero=zeros) for _ in warnings)
    describer = CardDescriber(
        reads=None,
        component_id="",
        revision=1,
        version=version_stand_in(
            facts=facts_of(warnings=list(warnings), build=BuildFacts(findings=findings)),
            manifest={"trace": trace or {}},
            inputs={},
            dataset_id="spec_0",
        ),
        warnings=warnings,
        severity=caveat_severity,
        frame=lambda: None,
    )
    series = drawn_series("a", {"stat_var": _VARIABLE, "observationAbout": _KENYA})
    return describe_card(
        record,
        selection_facts(
            series.model_copy(update={"unit": unit}), entity_columns=["observationAbout"]
        ),
        todays_words(),
        component_id="comp_1",
        revision=1,
        retrieved=record.evidence.prepared,
        warnings=opening,
        marked=marked,
        card=replace(describer._facts(record, rows=[], names={}), units=set(units)),
    )


def _warning(code, **params):
    return {"code": code, "detail": f"It is {code}.", "severity": "told", "params": params}


def _stated(code):
    return {"kind": code, "text": f"It is {code}.", "severity": "told"}


_ODD = SimpleUnit(ref="OddUnit")
_DOLLARS = SimpleUnit(ref="USDollar", label="US dollars")
_PEOPLE = VariableSide(stat_var="Count_Odd")
_PER_HEAD = ComposedUnit(numerator=_DOLLARS, denominator=_PEOPLE)
_USD, _PPP = "Current US dollars", "Current PPP international dollars"


@pytest.mark.parametrize(
    ("units", "label", "unknown"),
    [
        ([UnitWords("Current oddities")], "Current oddities", []),
        ([None], "OddUnit", ["about.unit.label"]),
        ([UnitWords("Current oddities"), UnitWords("Current euros")], None, ["about.unit"]),
    ],
    ids=["named", "no-words", "two-names"],
)
def test_a_description_names_the_unit_of_the_rows(units, label, unknown):
    made = _card(unit=_ODD, units=units)

    assert (made["about"]["unit"] or {}).get("label") == label
    assert [gap for gap in made["gaps"] if gap.startswith("about.unit")] == unknown


@pytest.mark.parametrize(
    ("words", "said", "unknown"),
    [
        (
            UnitWords("Deaths per 1,000 per birth", sides=("Deaths per 1,000", "birth")),
            ("Deaths per 1,000", "birth"),
            False,
        ),
        (UnitWords("Ratio", ratio=True), ("US dollars", "US dollars"), False),
        (UnitWords("In current prices"), ("US dollars", "Count_Odd"), True),
    ],
    ids=["sides", "ratio", "sides-not-named"],
)
def test_a_quotient_has_the_unit_of_its_rows_on_the_card_and_on_its_last_step(words, said, unknown):
    quotient = Step(id="s1", op="quotient", inputs={"numerator": "s0", "denominator": "s0"})

    made = _card(
        quotient.model_copy(update={"unit": _PER_HEAD, "kept": {}}), unit=_PER_HEAD, units=[words]
    )

    unit = made["about"]["unit"]
    assert tuple(side["label"] for side in unit.values()) == said
    # A client shows one unit on both sides as a ratio.
    assert (unit["numerator"] == unit["denominator"]) == words.ratio
    [step] = [step["unit"] for step in made["steps"] if step["op"] == "quotient"]
    assert (step == unit) != unknown
    assert any(gap.startswith("about.unit") for gap in made["gaps"]) == unknown


def _made(step_id, op, unit=_DOLLARS, **read):
    return Step(id=step_id, op=op, unit=unit, kept={}, **read)


_AID, _GDP = _made("s1", "filter", input="s0"), _made("s2", "filter", input="s0")
_BOTH = {"left": "s1", "right": "s2"}
_OVER = ComposedUnit(numerator=_DOLLARS, denominator=_DOLLARS)
_USD_PER_PPP = UnitWords(f"{_USD} per {_PPP}", sides=(_USD, _PPP))


@pytest.mark.parametrize(
    ("steps", "words", "said"),
    [
        ([_AID, _GDP, _made("s3", "join", inputs=_BOTH)], UnitWords(_PPP), {}),
        (
            [_AID, _GDP, _made("s3", "join", inputs=_BOTH), _made("s4", "rank", input="s3")],
            UnitWords(_PPP),
            {},
        ),
        ([_AID, _GDP, _made("s3", "rank", input="s2")], UnitWords(_PPP), {"s2": _PPP, "s3": _PPP}),
        ([_AID, _GDP, _made("s3", "sum", inputs=_BOTH)], UnitWords(_USD), {"s3": _USD}),
        (
            [
                _AID,
                _GDP,
                _made("s3", "quotient", _OVER, inputs={"numerator": "s1", "denominator": "s2"}),
            ],
            _USD_PER_PPP,
            {"s1": _USD, "s2": _PPP},
        ),
        (
            [
                _AID,
                _made("s3", "quotient", _OVER, inputs={"numerator": "s1", "denominator": "s1"}),
            ],
            _USD_PER_PPP,
            {},
        ),
        ([_AID, _made("s2", "convert", input="s1")], UnitWords(_USD), {"s2": _USD}),
    ],
    ids=["join", "over-a-join", "one-input", "sum", "quotient", "one-step-two-names", "convert"],
)
def test_the_steps_that_the_figures_came_through_name_the_unit_of_the_card(steps, words, said):
    """Aid in US dollars and GDP in purchasing-power ones have one ref. A step of the one never has
    the words of the other."""
    made = _card(*steps, unit=steps[-1].unit, units=[words])["steps"]

    # The steps of the version follow the dataset that they read, `s1`.
    served = dict(zip([step.id for step in steps], made[1:], strict=False))
    found = {at: step["unit"].get("label") for at, step in served.items()}
    plain = {step.id: None if step.unit is _OVER else "US dollars" for step in steps}
    assert found == plain | said


def test_what_nobody_counted_is_named_as_unknown():
    made = _card(
        Step(id="s1", op="aggregate", input="s0"),
        Step(id="s2", op="rank", input="s1", kept={}),
        marked=None,
    )

    ids = {step["op"]: step["id"] for step in made["steps"]}
    unknown = {gap for gap in made["gaps"] if gap.startswith(("steps.", "freshness.partial"))}
    assert unknown == {
        "freshness.partial_periods",
        f"steps.{ids['aggregate']}.kept",
        f"steps.{ids['aggregate']}.left_out",
        f"steps.{ids['aggregate']}.unit",
        f"steps.{ids['retrieve']}.summed",
    }


@pytest.mark.parametrize(
    ("kind", "severity"),
    [
        ("coverage_gap", "warn"),
        ("change_left_out", "info"),
        ("places_or_donors_overlap", "warn"),
        ("official_donors_read", "info"),
    ],
)
def test_a_caveat_says_whether_it_concerns_the_figures(kind, severity):
    """Composed at the read, whatever the version stores."""
    opening = [{"kind": kind, "text": "Mine."}] if kind in WARNINGS_AS_CAVEATS else []
    caveats = [] if opening else [CaveatFact(kind=kind, periods=["2015"])]

    [caveat] = _card(caveats=caveats, opening=opening)["caveats"]

    assert (caveat["kind"], caveat["severity"]) == (kind, severity)


def test_the_contract_declares_a_severity_for_each_kind_of_caveat():
    declared = contract()["x-warning-codes"].keys() | contract()["x-caveat-kinds"].keys()
    caveat = contract()["components"]["schemas"]["Description"]["properties"]["caveats"]["items"]
    listed = {*caveat["properties"]["kind"]["anyOf"][0]["enum"]}
    composed = {*get_args(CaveatFact.model_fields["kind"].annotation), *WARNINGS_AS_CAVEATS}

    assert composed <= listed <= declared


_GAP = CaveatFact(kind="coverage_gap", entities=[_KENYA])
_WITHHELD = CaveatFact(kind="coverage_gap", entities=[_KENYA], series=[_VARIABLE])
_BREAK = CaveatFact(kind="break_in_series", series=[_VARIABLE])
_PLACES = {"entities": [f"dcid:{_KENYA}"]}
_ALL = ["currency_unmapped_omitted", "deflator_missing_omitted", "withheld_by_registry"]
_ALL += ["un_system_unavailable", "deflator_projected", "reporters_combined"]


def _converted(*reasons):
    left_out = [LeftOut(reason=reason, count=1, of="entity_periods") for reason in reasons]
    return Step(id="p1", op="convert", policy="p", left_out=left_out)


@pytest.mark.parametrize(
    ("caveat", "code", "made", "trace"),
    [
        (CaveatFact(kind="reporters_combined", count=2), "reporters_combined", [], {}),
        (CaveatFact(kind="estimated", step="p1"), "deflator_projected", [_converted()], {}),
        (
            CaveatFact(kind="coverage_gap", step="p1"),
            "deflator_missing_omitted",
            [_converted("deflator_missing")],
            {},
        ),
        (
            CaveatFact(kind="coverage_gap", step="p1"),
            "currency_unmapped_omitted",
            [_converted()],
            {},
        ),
        (_WITHHELD, "withheld_by_registry", [], {}),
        (
            _GAP,
            "un_system_unavailable",
            [],
            {
                "coverage_gaps": [_PLACES],
                "origin_gaps": [{"code": "un_system_unavailable", **_PLACES}],
            },
        ),
        (_GAP, None, [], {"coverage_gaps": [_PLACES]}),
        (
            CaveatFact(kind="coverage_gap", step="p1"),
            None,
            [Step(id="p1", op="aggregate", policy="p")],
            {},
        ),
    ],
    ids=[
        "same-name",
        "estimate",
        "conversion",
        "conversion-of-unknown-cause",
        "withheld",
        "origin",
        "gap-no-warning-states",
        "gap-of-another-step",
    ],
)
def test_a_caveat_that_a_warning_states_too_is_stated_once_by_the_warning(
    caveat, code, made, trace
):
    """Whatever other warnings the version has, a caveat has the one of its own cause."""
    served = _card(
        caveats=[caveat, caveat, _BREAK], warnings=list(map(_warning, _ALL)), trace=trace, made=made
    )

    kinds = [each["kind"] for each in served["caveats"]]
    if code is None:
        assert kinds == ["coverage_gap", "coverage_gap", "break_in_series"]
    else:
        assert served["caveats"][0] == _stated(code) and kinds == [code, "break_in_series"]
        assert "caveats.1.series.0.label" in served["gaps"]
    unrelated = _card(caveats=[caveat], warnings=[_warning("not_kept")], trace=trace, made=made)
    assert unrelated == _card(caveats=[caveat], trace=trace, made=made)


@pytest.mark.parametrize("code", ["unit_not_as_stated", "unit_conversion_unavailable"])
def test_a_wrong_unit_is_the_first_caveat_beside_the_unit_the_description_names(code):
    opening = [{"kind": "official_donors_read", "text": "Mine."}]

    made = _card(caveats=[_BREAK] * 50, warnings=[_warning(code)] * 2, opening=opening)

    kinds = [caveat["kind"] for caveat in made["caveats"]]
    assert made["caveats"][0] == _stated(code)
    assert kinds == [code, "official_donors_read", *["break_in_series"] * 48]
    named = [gap for gap in made["gaps"] if gap.startswith("caveats.")]
    assert named == [f"caveats.{at}.series.0.label" for at in range(2, 50)]


@pytest.mark.parametrize(
    ("zeros", "silent"),
    [
        (None, set()),
        (ZeroFacts(step="total"), {"aggregate", "share", "quotient"}),
        (ZeroFacts(step="change", one_year=True), {"aggregate"}),
    ],
    ids=["left-out", "in-a-total", "at-an-end-of-a-change"],
)
def test_no_step_says_that_it_leaves_out_a_year_that_counts_as_zero(zeros, silent):
    """A share of a total has a value where one side has no figure. A sum of two series has not."""
    sides = {"numerator": "s1", "denominator": "gni"}
    steps = _card(
        retrieve("gni", GNI),
        Step(id="s1", op="aggregate", input="s0"),
        *(Step(id=f"s{n}", op=op, inputs=sides) for n, op in ((2, "share"), (3, "quotient"))),
        Step(id="s4", op="sum", inputs={"left": "s1", "right": "s1"}),
        warnings=[_warning("date_coverage_partial")],
        zeros=zeros,
    )["steps"]

    says = {step["op"] for step in steps if "both report" in step["text"]}
    says |= {step["op"] for step in steps if "skipping absent" in step["text"]}
    assert says == {"aggregate", "share", "quotient", "sum"} - silent


def test_a_card_names_a_member_that_its_version_stored_no_name_for():
    """An earlier build stored the names of the graph alone."""
    listed = [party for party in get_index().parties.values() if party.label][:3]
    members = [*(party.dcid for party in listed), "a caller's"]
    out = [{"column": "provider", "values": members}]
    record = computed_record(
        [
            retrieve("s0", ODA),
            Step(id="s1", op="aggregate", input="s0", params={"leave_out": out}),
        ],
        [],
        [ODA],
    )
    stored = LabelEvidence(ref=listed[0].dcid, label="Of the graph", read=date(2024, 1, 1))
    evidence = record.evidence.model_copy(update={"labels": [stored]})
    held = StoredDescription(record.model_copy(update={"evidence": evidence}))
    describer = CardDescriber(
        reads=SimpleNamespace(code_index=get_index()),
        component_id="",
        revision=1,
        version=SimpleNamespace(),
        warnings=(),
        severity=caveat_severity,
        frame=lambda: None,
    )

    # A label that repeats its id is no name.
    labels = {listed[1].dcid: "Of the frame", listed[2].dcid: listed[2].dcid}
    known = describer._known(held, labels=labels)

    assert known == {listed[2].dcid: listed[2].label}
