"""A code the question names is required of every shape whose slots have its property.

An answer that does not apply one refuses `qualifier_not_bound` with the answer as its flagged
match. A price basis, a qualifier no one slot clears and a code on a property the shape lacks depart
instead.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import cast

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.statvar import StatVar
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MemberConflict,
)
from dfo_apis.search.retrieval.units.conversion import bound_prices, served_prices
from dfo_apis.search.retrieval.units.departures import (
    measure_not_applied,
    price_basis_not_applied,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from search.engine.region.phase_answer import _assemble_carve_outs
from search.engine.region.requirements import (
    answer_terms,
    judge,
    record_reading,
    refusal_terms,
    settle_answer,
    settle_candidate_set,
    with_requirement_departures,
)
from search.engine.region.result import RegionResult
from search.engine.region.state import (
    MeasureRule,
    Requirement,
    ResolveState,
    code_requirement,
    qualifier_dropped_warning,
    unapplied_departure,
    with_requirement,
)
from search.engine.region.unrealisable import unbind_unrealisable
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.conftest import minimal_spec
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "worldBank/SE_XPD_TOTL_GD_ZS"
_ASKED = "health expenditure"
_HEALTH = QualifierMatch(
    code_system="expenditureType",
    code_dcid="HealthcareExpenditure",
    label="Healthcare expenditure",
    source="label",
    matched_text=_ASKED,
)
_CLOSEST = DepartureFact(
    code="closest_match",
    binding_ref=None,
    asked="Current health expenditure as share of GDP",
    shown="percent of nominal GDP spent on education",
)
_CLOSEST_WARNING = Warning(
    code="elected_shape_no_data", severity="degraded", message="closest reading"
)


def _education_share() -> ShapeDraft:
    return ShapeDraft(
        shape_id="education_share_of_gdp",
        label="percent of nominal GDP spent on education",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid="Amount_EconomicActivity_GrossDomesticProduction_Nominal",
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="expenditureType", label="type"),),
    )


def _state(
    *unapplied: tuple[str, str | None], departed: tuple[tuple[Warning, DepartureFact], ...] = ()
) -> ResolveState:
    state = ResolveState(
        identity_version="spec1",
        variable="Current health expenditure as share of GDP",
        entities=[],
        date_request=None,
        detect_query="Current health expenditure as share of GDP",
        role_query="Current health expenditure as share of GDP",
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        shape_draft=_education_share(),
        mat_result=_materialised(),
        coverage=empty_coverage_snapshot(),
    )
    state.measure_query_matches = (_HEALTH,)
    state.stat_vars = [
        StatVar(
            ref=GraphRef(ref=_SV, label="education share"),
            shape_id="education_share_of_gdp",
            slot_values=[],
            constraint_properties=[],
        )
    ]
    for warning, fact in departed:
        state.depart(warning, fact)
    for asked, prop in unapplied:
        state.require_unapplied(asked, asked=asked, property_dcid=prop, origin="bind")
    return state


def _materialised() -> Materialised:
    return Materialised(sv_dcids=[_SV], has_data=True, coverage=CoverageBare(has_data=True))


def _carve_out(state: ResolveState, spec: Spec) -> RegionResult | None:
    result = asyncio.run(_assemble_carve_outs(state, _materialised(), spec, decision=None))
    if result is None:
        return None
    return with_requirement_departures(result, state.requirements, state.judgement)


def _departed(state: ResolveState) -> list[DepartureFact]:
    assert state.judgement is not None
    return [
        *state.departure_facts.values(),
        *(fact for _warning, fact in state.judgement.departures()),
    ]


def test_education_share_refuses_the_health_code_it_cannot_bind():
    state = _state((_ASKED, "expenditureType"), departed=((_CLOSEST_WARNING, _CLOSEST),))
    spec = Spec.model_validate(minimal_spec())

    result = _carve_out(state, spec)

    assert result is not None
    assert result.no_data_reason == "qualifier_not_bound"
    assert result.flagged_match == (spec,)
    assert result.unbound_qualifiers == (
        ResolvedQualifier(
            text=_ASKED,
            named=[GraphRef(ref="HealthcareExpenditure", label="Healthcare expenditure")],
            slot="expenditureType",
            disposition="unbound",
        ),
    )
    assert list(result.departure_facts.values()) == [_CLOSEST]
    assert [w.code for w in result.warnings] == ["elected_shape_no_data"]


@pytest.mark.parametrize(
    ("unapplied", "departed", "fact"),
    [
        (
            ("bilateral", "crsChannel"),
            (),
            measure_not_applied(asked="bilateral", property_dcid="crsChannel"),
        ),
        (
            None,
            (
                (
                    qualifier_dropped_warning("constant prices"),
                    price_basis_not_applied(asked="constant prices", shown="current US dollars"),
                ),
            ),
            price_basis_not_applied(asked="constant prices", shown="current US dollars"),
        ),
        (
            ("fragile states", None),
            (),
            measure_not_applied(asked="fragile states", property_dcid=None),
        ),
    ],
    ids=["property-not-held", "unit-basis", "no-slot"],
)
def test_departure_the_shape_cannot_hold_stays_definite(unapplied, departed, fact):
    state = _state(*([unapplied] if unapplied else []), departed=departed)

    assert _carve_out(state, Spec.model_validate(minimal_spec())) is None
    assert _departed(state) == [fact]


_HEALTH_RECORD = ResolvedQualifier(
    text=_ASKED,
    named=[GraphRef(ref="HealthcareExpenditure", label="Healthcare expenditure")],
    disposition="unbound",
)


def test_unrealisable_term_refuses_once_and_candidate_sets_depart_it_once():
    state = _state()
    state.measure_query_matches = ()
    departure = (
        qualifier_dropped_warning(_ASKED),
        measure_not_applied(asked=_ASKED, property_dcid="expenditureType"),
    )
    state.requirements = with_requirement(
        state.requirements,
        code_requirement(
            property_dcid="expenditureType",
            codes=("HealthcareExpenditure",),
            asked=_ASKED,
            named=_HEALTH_RECORD.named,
            departure=departure,
            origin="unbinding",
        ),
    )
    record_reading(state, [_HEALTH_RECORD])

    assert [r.origin for r in state.requirements] == ["unbinding"]
    assert refusal_terms(state, state.shape_draft, state.bindings) == (
        _HEALTH_RECORD.model_copy(update={"slot": "expenditureType"}),
    )
    settle_candidate_set(state, [(state.shape_draft, state.bindings)])
    assert state.judgement is not None
    assert state.judgement.departures() == (departure,)


def _health_share(property_dcid: str) -> ShapeDraft:
    return ShapeDraft(
        shape_id=f"health_share_{property_dcid}",
        label="health expenditure as a share of GDP",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid="Amount_EconomicActivity_GrossDomesticProduction_Nominal",
        slot_keys=(SlotKeyDraft(axis="how", property_dcid=property_dcid, label="type"),),
    )


@pytest.mark.parametrize(
    ("survivor", "bound", "refuses"),
    [
        (_health_share("expenditureType"), "HealthcareExpenditure", False),
        (_health_share("expenditureType"), "EducationExpenditure", True),
        (_health_share("sector"), "HealthcareExpenditure", False),
    ],
    ids=["binds-the-code", "binds-another-code", "lacks-the-property"],
)
def test_an_alternate_survivor_is_judged_on_its_own_shape_and_bindings(survivor, bound, refuses):
    state = _state((_ASKED, "expenditureType"))
    prop = survivor.slot_keys[0].property_dcid
    bindings = [SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[bound])]

    assert bool(refusal_terms(state, survivor, bindings)) is refuses
    assert refusal_terms(state, state.shape_draft, state.bindings)


_EDUCATION_ASKED = "education expenditure"
_EDUCATION = QualifierMatch(
    code_system="expenditureType",
    code_dcid="EducationExpenditure",
    label="Education expenditure",
    source="label",
    matched_text=_EDUCATION_ASKED,
)


def _binding(*codes: str) -> list[SlotBindingDraft]:
    return [
        SlotBindingDraft(
            axis="how", property_dcid="expenditureType", kind="set", value_dcids=list(codes)
        )
    ]


def _dropped_state() -> ResolveState:
    return _state((_ASKED, "expenditureType"))


def _tied_state() -> ResolveState:
    state = _dropped_state()
    record_reading(state, [_HEALTH_RECORD])
    return state


def _named_terms_state() -> ResolveState:
    state = _state()
    state.measure_query_matches = (_HEALTH, _EDUCATION)
    for asked in (_ASKED, _EDUCATION_ASKED):
        state.require_unapplied(asked, asked=asked, property_dcid="expenditureType", origin="bind")
    return state


def _bound_without_terms_state() -> ResolveState:
    state = _state()
    state.variable = "Healthcare expenditure and Education expenditure as share of GDP"
    state.measure_query_matches = ()
    state.graph = cast(
        EngineGraphClient,
        FakeGraph(
            nodes={
                "HealthcareExpenditure": {"label": "Healthcare expenditure", "type": "Thing"},
                "EducationExpenditure": {"label": "Education expenditure", "type": "Thing"},
            },
            obs={},
            detect={},
            resolve={},
        ),
    )
    state.bindings = _binding("HealthcareExpenditure", "EducationExpenditure")
    state.bind_result = _UniversalBindOutput(
        chosen_shape_index=0, bindings=[], also_plausible=None, ask=None
    )
    unbind_unrealisable(
        state,
        BoundValuesUnrealisable(
            conflicts=(MemberConflict(properties=frozenset({"expenditureType"}), fully_bound=True),)
        ),
    )
    return state


_BOTH_ASKED = "Healthcare expenditure and Education expenditure"


@pytest.mark.parametrize(
    ("requested", "other", "departed"),
    [
        (_dropped_state, "HealthcareExpenditure", []),
        (_dropped_state, "EducationExpenditure", [_ASKED]),
        (_tied_state, "HealthcareExpenditure", []),
        # Healthcare is met by both answers and Education is not: their shared departure would
        # disclose Healthcare too.
        (_bound_without_terms_state, "HealthcareExpenditure", ["Education expenditure"]),
        (_bound_without_terms_state, "DefenceExpenditure", [_BOTH_ASKED]),
    ],
    ids=[
        "every-answer-binds-the-code",
        "one-answer-binds-another-code",
        "tie-every-answer-binds-the-code",
        "shared-departure-one-value-unmet",
        "shared-departure-both-values-unmet",
    ],
)
def test_a_candidate_set_keeps_a_code_departure_one_answer_leaves_unmet(requested, other, departed):
    state = requested()
    survivor = _health_share("expenditureType")

    settle_candidate_set(
        state,
        [
            (survivor, _binding("HealthcareExpenditure", "EducationExpenditure")),
            (replace(survivor, shape_id="health_share_other"), _binding(other)),
        ],
    )

    assert [(f.code, f.asked) for f in _departed(state)] == [
        ("measure_not_applied", asked) for asked in departed
    ]


@pytest.mark.parametrize(
    ("requested", "bound", "unbound"),
    [
        (_named_terms_state, ("HealthcareExpenditure",), [_EDUCATION_ASKED]),
        (_named_terms_state, ("EducationExpenditure",), [_ASKED]),
        (_named_terms_state, ("HealthcareExpenditure", "EducationExpenditure"), []),
        (_bound_without_terms_state, ("HealthcareExpenditure",), ["Education expenditure"]),
    ],
    ids=["binds-health-only", "binds-education-only", "binds-both", "unnamed-binds-health-only"],
)
def test_each_requested_code_is_judged_alone(requested, bound, unbound):
    state = requested()

    terms = refusal_terms(state, _health_share("expenditureType"), _binding(*bound))

    assert [t.text for t in terms] == unbound


@pytest.mark.parametrize(
    ("bound", "unbound"),
    [
        ("EducationExpenditure", [("expenditureType", _ASKED)]),
        ("HealthcareExpenditure", []),
    ],
    ids=["stand-in-binds-another-code", "stand-in-binds-the-code"],
)
def test_a_stand_in_is_judged_on_the_code_the_request_named(bound, unbound):
    """Definite assembly judges the shape and bindings of the stand-in
    (`candidate_collapse._assemble_definite`).
    """
    state = _state((_ASKED, "expenditureType"))
    stand_in = _education_share()

    refused = settle_answer(state, stand_in, _binding(bound))

    assert [(t.slot, t.text) for t in refused] == unbound
    assert _departed(state) == []


_CONSTANT = "constant"


def _price_basis_requirement(code: str) -> Requirement:
    return code_requirement(
        property_dcid="measurementQualifier",
        codes=(code,),
        asked=_CONSTANT,
        named=[GraphRef(ref=code, label=code)],
        departure=unapplied_departure(
            _CONSTANT, asked=_CONSTANT, property_dcid="measurementQualifier"
        ),
        origin="bind",
    )


def _nominal_flow() -> ShapeDraft:
    return replace(_education_share(), shape_id="flow_nominal", meas_qual_dcid="Nominal")


def _measure_price_basis_requirement(code: str) -> Requirement:
    state = _state()
    match = QualifierMatch(
        code_system="measurementQualifier",
        code_dcid=code,
        label=code,
        source="synonym",
        matched_text=_CONSTANT,
    )
    state.measure_query_matches = (match,)
    state.require_measure(_CONSTANT, match, discloses=True)
    (requirement,) = state.requirements
    assert isinstance(requirement.rule, MeasureRule)
    return requirement


@pytest.mark.parametrize(
    ("served", "code", "departs", "build"),
    [
        ("constant", "RealValue", False, _price_basis_requirement),
        ("constant", "InflationAdjusted", False, _price_basis_requirement),
        ("current", "RealValue", True, _price_basis_requirement),
        (None, "RealValue", True, _price_basis_requirement),
        ("constant", "PurchasingPowerParity", True, _price_basis_requirement),
        ("current", "Nominal", False, _price_basis_requirement),
        ("constant", "RealValue", False, _measure_price_basis_requirement),
        ("current", "RealValue", True, _measure_price_basis_requirement),
    ],
)
def test_a_price_basis_is_met_by_the_served_unit_request(served, code, departs, build):
    judgement = judge([build(code)], [(_nominal_flow(), [])], served=(served,))

    assert bool(judgement.departures()) is departs


def _unit_spec(prices: str | None) -> Spec:
    spec = minimal_spec()
    if prices is not None:
        request = {"currency": "EUR", "prices": prices}
        if prices == "constant":
            request["base_year"] = 2022
        spec["definition"]["identity"]["facets"] = {"unit": {"state": "value", "request": request}}
    return Spec.model_validate(spec)


@pytest.mark.parametrize(("prices", "departs"), [("constant", False), ("current", True)])
def test_the_definite_answer_is_judged_under_its_spec_unit_request(prices, departs):
    state = _state()
    state.shape_draft = _nominal_flow()
    state.measure_query_matches = (
        QualifierMatch(
            code_system="measurementQualifier",
            code_dcid="RealValue",
            label="Real value",
            source="synonym",
            matched_text=_CONSTANT,
        ),
    )
    state.require_unapplied(
        _CONSTANT, asked=_CONSTANT, property_dcid="measurementQualifier", origin="bind"
    )

    assert _carve_out(state, _unit_spec(prices)) is None
    assert bool(_departed(state)) is departs


@pytest.mark.parametrize(("prices", "unbound"), [("constant", []), ("current", [_CONSTANT])])
def test_the_trace_judges_a_price_basis_slot_under_the_served_unit_request(prices, unbound):
    state = _state()
    state.shape_draft = replace(
        _education_share(),
        shape_id="flow_price_slot",
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="measurementQualifier", label="prices"),),
    )
    state.measure_query_matches = (
        QualifierMatch(
            code_system="measurementQualifier",
            code_dcid="RealValue",
            label="Real value",
            source="synonym",
            matched_text=_CONSTANT,
        ),
    )
    state.require_unapplied(
        _CONSTANT, asked=_CONSTANT, property_dcid="measurementQualifier", origin="bind"
    )
    state.bindings = [
        SlotBindingDraft(
            axis="how", property_dcid="measurementQualifier", kind="value", value_dcids=["Nominal"]
        )
    ]
    spec = _unit_spec(prices)

    trace = answer_terms(
        state,
        state.shape_draft,
        state.bindings,
        served=bound_prices(spec.definition.identity.facets),
    )
    refused = settle_answer(state, state.shape_draft, state.bindings, served=served_prices(spec))

    assert [q.text for q in trace if q.disposition != "bound"] == unbound
    assert [q.text for q in refused] == unbound
