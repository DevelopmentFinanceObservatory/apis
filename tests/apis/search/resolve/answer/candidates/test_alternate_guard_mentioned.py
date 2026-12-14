"""Test the constraint-property axes: an alternate whose members hold another concept value
than the elected reading, or a value on a property the elected reading leaves open, is
refused.

Unit cases build shapes from member arcs. The pipeline pair runs the GDP and GNI per
capita shapes of gdp-per-capita-vietnam-2023 through ``resolve_variable``, once with the
activitySource binding marked ``mentioned`` and once marked ``sole_option``; both refuse GNI.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import RoleKeys
from dfo_apis.search.families.values.slot_drafts import DraftBindingEvidence, SlotBindingDraft
from dfo_apis.search.reading.matches.quantity import quantity_requirement
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import _named_properties
from dfo_apis.search.resolve.election.alternate_guard import (
    AlternateJudge,
    DerivedReading,
    inadmissible_alternates,
    query_pins,
)
from dfo_apis.search.resolve.election.phase_election import BindingProvenance
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.scope.sources import SourceScope
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_GDP_PC = "Amount_EconomicActivity_GrossDomesticProduction_Nominal_PerCapita"
_GNI_PPP_PC = "Amount_EconomicActivity_GrossNationalIncome_PurchasingPowerParity_PerCapita"


def _constraint_arcs(constraints: dict[str, str]) -> dict:
    arcs: dict = {
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in constraints]},
    }
    for prop, value in constraints.items():
        arcs[prop] = {"nodes": [{"dcid": value}]}
    return arcs


def _shape(label: str, qual: str, members: dict[str, dict[str, str]]) -> ShapeDraft:
    return ShapeDraft(
        shape_id=label,
        label=label,
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=qual,
        meas_denom_dcid=None,
        slot_keys=(),
        meas_denom_unresolved=True,
        sv_arc_facts={sv: _constraint_arcs(c) for sv, c in members.items()},
    )


def _binding(
    prop: str, values: list[str], *, evidence: DraftBindingEvidence = "mentioned"
) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how",
        property_dcid=prop,
        kind="value" if len(values) == 1 else "set",
        value_dcids=values,
        evidence=evidence,
    )


_ELECTED = _shape(
    "Nominal gross domestic product per capita",
    "Nominal",
    {_GDP_PC: {"activitySource": "GrossDomesticProduction"}},
)
_GNI_ALTERNATE = _shape(
    "Gross National Income Based on Purchasing Power Parity Per Capita",
    "PurchasingPowerParity",
    {_GNI_PPP_PC: {"activitySource": "GrossNationalIncome"}},
)
_GDP_MENTIONED = [_binding("activitySource", ["GrossDomesticProduction"])]


def _code(reason: str) -> str:
    return reason.partition(": ")[0]


@pytest.mark.parametrize(
    "variable,elected,alternate,bindings",
    [
        pytest.param(
            "GDP per capita",
            _ELECTED,
            _GNI_ALTERNATE,
            _GDP_MENTIONED,
            id="gdp-elected/gdp-per-capita-vietnam-2023/std-denom-01/02/gdp-per-capita-nominal",
        ),
        pytest.param(
            "GNI per capita PPP",
            _GNI_ALTERNATE,
            _ELECTED,
            [_binding("activitySource", ["GrossNationalIncome"])],
            id="gni-elected/gni-per-capita-ppp-ethiopia",
        ),
    ],
)
def test_alternate_contradicting_the_elected_concept_is_refused(
    variable, elected, alternate, bindings
):
    """GDP and GNI per capita hold different activitySource values, so each is another
    concept beside the other, whether or not the query's words bound activitySource.

    Normalisation cannot separate the pair: both carry the per-capita denominator and
    differ only in qualifier and activitySource.
    """
    for pins in (
        query_pins(variable, quantity=quantity_requirement([variable])),
        query_pins(variable, quantity=quantity_requirement([variable]), bindings=bindings),
    ):
        result = inadmissible_alternates(pins, elected, [(1, alternate)])
        assert result.keys() == {1}
        assert _code(result[1]) == "concept:activitySource", result


def test_alternate_holding_the_mentioned_value_is_kept():
    """A PPP reading of GDP itself shares the mentioned value and stays a reading of the query."""
    gdp_ppp = _shape(
        "Gross domestic product based on purchasing power parity per capita",
        "PurchasingPowerParity",
        {"Amount_GDP_PPP_PerCapita": {"activitySource": "GrossDomesticProduction"}},
    )
    assert (
        inadmissible_alternates(
            query_pins(
                "GDP per capita",
                quantity=quantity_requirement(["GDP per capita"]),
                bindings=_GDP_MENTIONED,
            ),
            _ELECTED,
            [(1, gdp_ppp)],
        )
        == {}
    )


def test_alternate_holding_a_property_the_elected_reading_leaves_open_is_refused():
    """A value on a property neither the query nor the elected reading names specialises
    the reading, since GDP of manufacturing is not GDP."""
    gdp_by_sector = _shape(
        "Gross domestic product per capita, manufacturing",
        "PurchasingPowerParity",
        {
            "Amount_GDP_Manufacturing_PerCapita": {
                "activitySource": "GrossDomesticProduction",
                "naics": "NAICS/31-33",
            }
        },
    )
    result = inadmissible_alternates(
        query_pins(
            "GDP per capita",
            quantity=quantity_requirement(["GDP per capita"]),
            bindings=_GDP_MENTIONED,
        ),
        _ELECTED,
        [(1, gdp_by_sector)],
    )
    assert _code(result[1]) == "specialisation:naics", result


@pytest.mark.parametrize("evidence", ["mentioned", "sole_option"])
def test_alternate_refused_on_member_values_whatever_the_binding_evidence(evidence):
    """The elected reading's member values decide, so a sole-option binding refuses GNI
    as a mentioned one does."""
    pins = query_pins(
        "GDP per capita",
        quantity=quantity_requirement(["GDP per capita"]),
        bindings=[_binding("activitySource", ["GrossDomesticProduction"], evidence=evidence)],
    )
    result = inadmissible_alternates(pins, _ELECTED, [(1, _GNI_ALTERNATE)])
    assert _code(result[1]) == "concept:activitySource", result


def test_alternate_with_a_member_silent_on_the_mentioned_property_is_kept():
    """One member that asserts no activitySource leaves the alternate a possible reading."""
    mixed = _shape(
        "Gross national income per capita",
        "PurchasingPowerParity",
        {
            _GNI_PPP_PC: {"activitySource": "GrossNationalIncome"},
            "Amount_EconomicActivity_PurchasingPowerParity_PerCapita": {},
        },
    )
    assert (
        inadmissible_alternates(
            query_pins(
                "GDP per capita",
                quantity=quantity_requirement(["GDP per capita"]),
                bindings=_GDP_MENTIONED,
            ),
            _ELECTED,
            [(1, mixed)],
        )
        == {}
    )


_GDP_BY_GENDER = _shape(
    "Gross domestic product per capita, women",
    "Nominal",
    {
        "Amount_GDP_Female_PerCapita": {
            "activitySource": "GrossDomesticProduction",
            "gender": "Female",
        }
    },
)


@pytest.mark.parametrize(
    "binding,engine_authored,refused",
    [
        pytest.param(_binding("gender", ["Female"]), frozenset(), False, id="mentioned-value"),
        pytest.param(
            _binding("gender", ["Female", "Male"]), frozenset(), False, id="mentioned-set"
        ),
        pytest.param(
            SlotBindingDraft(
                axis="how", property_dcid="gender", kind="unbound", evidence="requested_all"
            ),
            frozenset(),
            False,
            id="requested-all",
        ),
        pytest.param(
            _binding("gender", ["Female"], evidence="sole_option"),
            frozenset(),
            True,
            id="sole-option",
        ),
        pytest.param(
            SlotBindingDraft(axis="how", property_dcid="gender", kind="unbound"),
            frozenset(),
            True,
            id="unbound",
        ),
        pytest.param(
            _binding("gender", ["Female"]), frozenset({"gender"}), True, id="engine-authored"
        ),
    ],
)
def test_a_property_named_by_the_query_admits_its_specialisation(binding, engine_authored, refused):
    """A mentioned value or set, or a request for every value, names a property.
    A sole-option or unbound draft and a property the engine authored (a measure election or
    a declared default) name nothing, so a member holding it specialises the reading."""
    pins = query_pins(
        "GDP per capita",
        quantity=quantity_requirement(["GDP per capita"]),
        bindings=[binding],
        engine_authored=engine_authored,
    )
    result = inadmissible_alternates(pins, _ELECTED, [(1, _GDP_BY_GENDER)])
    assert (_code(result[1]) if result else None) == ("specialisation:gender" if refused else None)


# The dataset the gender-specific alternate is served from, for the scope rows.
_GENDER_DATASET = "dc/d/GenderSpecificGdp"
_GDP_BY_GENDER_SERVED = dataclasses.replace(_GDP_BY_GENDER, datasets=(_GENDER_DATASET,))
_FEMALE = _binding("gender", ["Female"])
_EVERY_GENDER = SlotBindingDraft(
    axis="how", property_dcid="gender", kind="unbound", evidence="requested_all"
)


def _judged_on_its_own_reading(
    elected_bindings: list[SlotBindingDraft],
    alternate: ShapeDraft,
    bindings: list[SlotBindingDraft],
    provenance: dict[str, BindingProvenance],
    scope: SourceScope | None = None,
) -> AlternateJudge:
    """A judge of `alternate` beside `_ELECTED` under `elected_bindings`, deriving
    `alternate`'s reading from `bindings` with each property named as `provenance` gives it
    under `scope` (`phase_place_materialise._named_properties`)."""
    reading = DerivedReading(
        shape=alternate,
        bindings=tuple(bindings),
        role_keys=RoleKeys(),
        named=_named_properties(scope, alternate, provenance),
    )
    pins = query_pins(
        "GDP per capita",
        quantity=quantity_requirement(["GDP per capita"]),
        bindings=elected_bindings,
    )
    return AlternateJudge(
        pins, _ELECTED, derive=lambda shape: reading if shape is alternate else None
    )


@pytest.mark.parametrize(
    ("elected_bindings", "bindings", "provenance", "scope", "refused"),
    [
        pytest.param(
            [], [_EVERY_GENDER], {"gender": "requested_all"}, None, False, id="by-every-value"
        ),
        pytest.param([], [_EVERY_GENDER], {}, None, True, id="a-qualifier-tie-names-nothing"),
        pytest.param(
            [_FEMALE], [], {}, None, True, id="the-elected-reading-names-it-and-the-alternate-not"
        ),
        pytest.param([], [_FEMALE], {"gender": "mentioned"}, None, False, id="mentioned"),
        pytest.param([], [_FEMALE], {"gender": "when_named"}, None, False, id="when-named"),
        pytest.param([], [_FEMALE], {"gender": "sole_option"}, None, True, id="sole-option"),
        pytest.param([], [_FEMALE], {"gender": "pin"}, None, True, id="pin"),
        pytest.param(
            [],
            [_FEMALE],
            {"gender": "when_open"},
            SourceScope(allowed=frozenset({_GENDER_DATASET}), named=True),
            False,
            id="when-open-the-scope-names-its-dataset",
        ),
        pytest.param(
            [], [_FEMALE], {"gender": "when_open"}, None, True, id="when-open-no-scope-named"
        ),
        pytest.param(
            [],
            [_FEMALE],
            {"gender": "when_open"},
            SourceScope(allowed=frozenset({_GENDER_DATASET}), named=False),
            True,
            id="when-open-the-scope-excludes-only",
        ),
    ],
)
def test_an_alternates_own_bindings_decide_what_it_names(
    elected_bindings, bindings, provenance, scope, refused
):
    """A property the elected reading leaves open is named on an alternate where its own
    binding came from the question: the reply's mention, a request for every value ("GDP
    per capita by gender"), a default its words fire, or a default fired on the open slot
    where the part's sources name the alternate's dataset. A tie that leaves the slot open,
    a sole option, a pin and a default the scope does not name leave it unnamed, so the
    gender-specific member specialises the reading, whatever the elected reading's own
    bindings name."""
    judge = _judged_on_its_own_reading(
        elected_bindings, _GDP_BY_GENDER_SERVED, bindings, provenance, scope
    )

    reason = judge.verdict(_GDP_BY_GENDER_SERVED).reason

    assert (_code(reason) if reason else None) == ("specialisation:gender" if refused else None)


def test_an_alternate_is_judged_on_the_members_its_own_bindings_select():
    """The elected reading holds Female. An alternate of a female and a male member whose
    own bindings bind Male serves the male member alone, as a question electing it does, so
    it is another concept; judged on every member, its female member would pass it."""
    elected = _shape(
        "GDP per capita, women",
        "Nominal",
        {"Amount_GDP_Female": {"activitySource": "GrossDomesticProduction", "gender": "Female"}},
    )
    alternate = _shape(
        "GDP per capita by gender, PPP",
        "PurchasingPowerParity",
        {
            "Amount_GDP_Female_PPP": {
                "activitySource": "GrossDomesticProduction",
                "gender": "Female",
            },
            "Amount_GDP_Male_PPP": {"activitySource": "GrossDomesticProduction", "gender": "Male"},
        },
    )
    reading = DerivedReading(
        shape=alternate,
        bindings=(_binding("gender", ["Male"]),),
        role_keys=RoleKeys(),
        named=frozenset({"gender"}),
    )
    pins = query_pins("GDP per capita", quantity=quantity_requirement(["GDP per capita"]))

    derived = AlternateJudge(pins, elected, derive=lambda _shape: reading).verdict(alternate)
    whole = AlternateJudge(pins, elected).verdict(alternate)

    assert derived.reason is not None and _code(derived.reason) == "concept:gender"
    assert (whole.reason, [m.dcid for m in whole.passing]) == (None, ["Amount_GDP_Female_PPP"])


_FEMALE_GDP = _shape(
    "GDP per capita, women",
    "Nominal",
    {"Amount_GDP_Female": {"activitySource": "GrossDomesticProduction", "gender": "Female"}},
)
_GDP_PPP_BY_GENDER = _shape(
    "GDP per capita by gender, PPP",
    "PurchasingPowerParity",
    {
        "Amount_GDP_Female_PPP": {"activitySource": "GrossDomesticProduction", "gender": "Female"},
        "Amount_GDP_Male_PPP": {"activitySource": "GrossDomesticProduction", "gender": "Male"},
    },
)


@pytest.mark.parametrize(
    ("binding", "complete", "code", "passing"),
    [
        pytest.param(_binding("gender", ["Male"]), False, "concept:gender", [], id="its-own-value"),
        pytest.param(
            SlotBindingDraft(
                axis="how",
                property_dcid="gender",
                kind="value",
                value_dcids=["Male"],
                evidence="sole_option",
                drafted_by="reply",
                sampled=True,
            ),
            False,
            None,
            ["Amount_GDP_Female_PPP"],
            id="a-claim-resting-on-a-recall-sample-reads-open",
        ),
        pytest.param(
            _binding("gender", ["NonBinary"]),
            True,
            "pin:gender",
            [],
            id="a-value-no-member-holds",
        ),
        pytest.param(
            _binding("gender", ["NonBinary"]),
            False,
            None,
            ["Amount_GDP_Female_PPP"],
            id="a-value-no-sampled-member-holds-reads-open",
        ),
    ],
)
def test_an_alternates_own_bindings_select_the_members_judged(binding, complete, code, passing):
    """Beside a reading of women's GDP, an alternate of a female and a male member is judged
    on the members its own bindings select. A claim resting on a recall sample selects none
    until the walk confirms it, so the female member passes. Bindings that select no member
    of the whole family leave the alternate nothing to offer, and it is refused. On a recall
    sample a value no sampled member holds reads open, as a member the sample missed may
    hold it, so the walk decides and the female member passes."""
    shape = dataclasses.replace(_GDP_PPP_BY_GENDER, sv_arc_facts_complete=complete)
    reading = DerivedReading(
        shape=shape,
        bindings=(binding,),
        role_keys=RoleKeys(),
        named=frozenset({"gender"}),
    )
    pins = query_pins("GDP per capita", quantity=quantity_requirement(["GDP per capita"]))

    verdict = AlternateJudge(pins, _FEMALE_GDP, derive=lambda _shape: reading).verdict(shape)

    assert (_code(verdict.reason) if verdict.reason else None) == code
    assert [m.dcid for m in verdict.passing] == passing


def test_offering_an_alternate_that_is_no_twin_derives_nothing():
    """An alternate that is no registry twin of the elected reading is offered whole, and
    offering it derives no reading (`AlternateJudge.offered`), since a derivation settles
    the reply on the alternate's shape."""
    derived: list[ShapeDraft] = []

    def derive(shape: ShapeDraft) -> DerivedReading | None:
        derived.append(shape)
        return None

    pins = query_pins("GDP per capita", quantity=quantity_requirement(["GDP per capita"]))
    judge = AlternateJudge(pins, _FEMALE_GDP, derive=derive)

    assert judge.offered(_GDP_PPP_BY_GENDER) is _GDP_PPP_BY_GENDER
    assert derived == []


def test_elected_values_widen_to_code_index_descendants():
    """A CRS sector admits an alternate whose members hold one of its sub-sectors."""
    basic_health = _shape(
        "Aid to basic health",
        "Nominal",
        {"Amount_Aid_BasicHealth": {"crsPurposeCode": "CRSPurposeCode122"}},
    )
    health = _shape(
        "Aid to health", "Nominal", {"Amount_Aid_Health": {"crsPurposeCode": "CRSPurposeCode120"}}
    )
    pins = query_pins(
        "health aid",
        quantity=quantity_requirement(["health aid"]),
        bindings=[_binding("crsPurposeCode", ["CRSPurposeCode120"])],
    )
    assert inadmissible_alternates(pins, health, [(1, basic_health)]) == {}
    assert (
        inadmissible_alternates(
            query_pins("health aid", quantity=quantity_requirement(["health aid"])),
            health,
            [(1, basic_health)],
        )
        == {}
    )


# The pipeline pair runs the recorded bind output of gdp-per-capita-vietnam-2023.

_VNM = "country/VNM"


def _node(name: str, qual: str, activity_source: str) -> dict:
    return {
        "label": name,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": name}]},
            "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "measurementQualifier": {"nodes": [{"dcid": qual}]},
            "measurementDenominator": {
                "nodes": [{"types": ["ProvisionalNode"], "provenanceId": "dc/base/Schema"}]
            },
            **_constraint_arcs({"activitySource": activity_source}),
        },
    }


class _GdpBindLLM:
    """Elect the GDP shape, bind activitySource with the given evidence, nominate GNI."""

    def __init__(self, evidence: DraftBindingEvidence):
        self._evidence = evidence

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                _binding("activitySource", ["GrossDomesticProduction"], evidence=self._evidence)
            ],
            also_plausible=[1],
        ), None


def _resolve_gdp_per_capita(evidence: DraftBindingEvidence):
    query = "GDP per capita of Vietnam"
    facet = {"earliestDate": "2015", "latestDate": "2023", "obsCount": 9}
    graph = FakeGraph(
        nodes={
            _VNM: {"label": "Vietnam", "type": "Country"},
            _GDP_PC: _node(
                "Nominal gross domestic product per capita", "Nominal", "GrossDomesticProduction"
            ),
            _GNI_PPP_PC: _node(
                "Gross National Income Based on Purchasing Power Parity Per Capita",
                "PurchasingPowerParity",
                "GrossNationalIncome",
            ),
        },
        detect={query: {"svs": [_GDP_PC, _GNI_PPP_PC], "cosine_scores": [0.889, 0.829]}},
        resolve={"Vietnam": _VNM},
        obs={f"{_GDP_PC}|{_VNM}": [facet], f"{_GNI_PPP_PC}|{_VNM}": [facet]},
    )
    return asyncio.run(
        resolve_variable(
            query,
            entities=["Vietnam"],
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_GdpBindLLM(evidence),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def _served(result) -> list[set[str]]:
    return [{sv.ref.ref for sv in spec.resolved.members} for spec in result.specs]


def test_pipeline_mentioned_gdp_refuses_the_gni_nomination():
    result = _resolve_gdp_per_capita("mentioned")
    assert result.status == "definite"
    assert _served(result) == [{_GDP_PC}]


def test_pipeline_sole_option_gdp_refuses_the_gni_nomination():
    """The elected reading's member values decide, so a sole-option binding refuses GNI as
    a mentioned one does."""
    result = _resolve_gdp_per_capita("sole_option")
    assert result.status == "definite"
    assert _served(result) == [{_GDP_PC}]


def test_a_registry_twin_in_another_vocabulary_survives_a_mentioned_value():
    """The registry pairs vocabularies, and the constraint axes compare value dcids. The
    under-five mortality twins bind age as `age: YearsUpto4` and
    `undataAge: undata/AGE-Y0T4`, so a twin passes the guard whole."""
    elected = _shape(
        "Under-five mortality rate",
        "Nominal",
        {
            "MortalityRate_Person_Upto4Years_AsFractionOf_Count_BirthEvent_LiveBirth": {
                "age": "YearsUpto4"
            }
        },
    )
    twin = _shape(
        "Under-five mortality rate (SDG)",
        "Nominal",
        {"undata/sdg/SH_DYN_MORT.AGE--Y0T4": {"undataAge": "undata/AGE-Y0T4"}},
    )

    pins = query_pins(
        "under-five mortality",
        quantity=quantity_requirement(["under-five mortality"]),
        bindings=[_binding("age", ["YearsUpto4"])],
    )
    assert inadmissible_alternates(pins, elected, [(1, twin)]) == {}
