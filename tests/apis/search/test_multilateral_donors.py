"""Search marks multilateral donors and states whether a donor population can include one, so a
caller can tell their outflows, which spend core contributions, from a donor's total that counts
those contributions.

Bloomberg Philanthropies, a private donor, reports no ODA, as in the CRS itself.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_data_tools.indexes.code_index.model.multilaterals import (
    PartyFacts,
    is_multilateral,
    party_facts,
)
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


_USA = "country/USA"
_FRA = "country/FRA"
_KEN = "country/KEN"
_IDA = "InternationalDevelopmentAssociation"
_BLOOMBERG = "BloombergPhilanthropies"
_AFRICA_UNALLOCATED = "DACAfricaUnallocated"
_DAC_COUNTRIES = "DACCountriesTotal"
_YEARS = list(range(2005, 2025))
# Private development finance (type of flow 30) keeps every donor; ODA's donor side leaves private
# ones out.
_PRIVATE_FLOW_MEMBER = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow30_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode12110_Nominal"
)


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    donor_only = RoleNames(donor="financingProvider", recipient=None)
    flow = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            *(
                (dcid, "dac1", donor, ABSENT_ENTITY, _YEARS)
                for dcid in basis._DAC1_MEMBERS
                for donor in (_USA, _DAC_COUNTRIES)
            ),
            *(
                (dcid, "crs", donor, _KEN, _YEARS)
                for dcid in basis._CRS_MEMBERS
                for donor in (_USA, _FRA, _IDA)
            ),
            *((dcid, "crs", _USA, _AFRICA_UNALLOCATED, _YEARS) for dcid in basis._CRS_MEMBERS),
            (_PRIVATE_FLOW_MEMBER, "crs", _BLOOMBERG, _KEN, _YEARS),
        ],
        role_names={
            **dict.fromkeys(basis._DAC1_MEMBERS, donor_only),
            **dict.fromkeys((*basis._CRS_MEMBERS, _PRIVATE_FLOW_MEMBER), flow),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=basis._DAC1, unit="USD"),
            "crs": FacetMetadata(provenance_id=basis._CRS, unit="USD"),
        },
    )


def _part(
    request: ResolveRequest,
    variable: str,
    members: tuple[str, ...] = (*basis._DAC1_MEMBERS, *basis._CRS_MEMBERS),
):
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _IDA: {"label": "International Development Association", "type": "Organization"},
            _BLOOMBERG: {"label": "Bloomberg Philanthropies", "type": "Organization"},
            _AFRICA_UNALLOCATED: {
                "label": "Africa, unallocated by country (DAC)",
                "type": "Organization",
            },
            _DAC_COUNTRIES: {"label": "DAC countries, total", "type": "Organization"},
            **{dcid: basis._member_node(dcid) for dcid in members},
        },
        detect={variable: {"svs": list(members), "cosine_scores": [0.9] * len(members)}},
        resolve={
            "United States": _USA,
            "Kenya": _KEN,
            "IDA": _IDA,
            "Bloomberg Philanthropies": _BLOOMBERG,
        },
    )
    response = offline_resolve(
        request,
        graph=graph,
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    return part


def _spec(request: ResolveRequest, variable: str) -> Spec:
    part = _part(request, variable)
    assert isinstance(part, DefinitePart), part
    return part.spec


def _health_request(
    donor: str, recipient: ParsedEntity | None = None, variable: str = "health aid"
) -> ResolveRequest:
    entities = [
        ParsedEntity(text=donor, role_text="from"),
        recipient or ParsedEntity(text="Kenya", role_text="to"),
    ]
    return ResolveRequest(
        input=ParsedInput(
            parts=[ParsedPart(variable_text=variable, entities=entities, time_text="2019")]
        )
    )


def _health_aid(donor: str, recipient: ParsedEntity | None = None) -> Spec:
    return _spec(_health_request(donor, recipient), "health aid")


def _facts(spec: Spec) -> dict[tuple[str, str], tuple[bool | None, str | None, str | None]]:
    return {
        (entity.role, entity.ref): (entity.multilateral, entity.party_kind, entity.party_class)
        for entity in spec.resolved.entities
    }


_KENYA = ("destination", _KEN), (None, "party", "official")
_TO_AFRICA_UNALLOCATED = ParsedEntity(
    text="Africa, unallocated", role_text="to", dcid=_AFRICA_UNALLOCATED
)


@pytest.mark.parametrize(
    ("donor", "recipient", "facts"),
    [
        pytest.param(
            "IDA", None, [(("origin", _IDA), (True, "party", "official")), _KENYA], id="ida"
        ),
        pytest.param(
            "United States",
            None,
            [(("origin", _USA), (False, "party", "official")), _KENYA],
            id="united-states",
        ),
        pytest.param(
            "United States",
            _TO_AFRICA_UNALLOCATED,
            [
                (("origin", _USA), (False, "party", "official")),
                (("destination", _AFRICA_UNALLOCATED), (None, "residual", "residual")),
            ],
            id="residual-recipient",
        ),
    ],
)
def test_each_bound_party_states_its_kind_class_and_whether_it_is_multilateral(
    donor: str, recipient: ParsedEntity | None, facts: list
):
    assert _facts(_health_aid(donor, recipient)) == dict(facts)


def test_a_private_donor_of_private_development_finance_states_its_kind_and_class():
    variable = "health"
    part = _part(
        _health_request("Bloomberg Philanthropies", variable=variable),
        variable,
        members=(_PRIVATE_FLOW_MEMBER,),
    )

    assert isinstance(part, DefinitePart), part
    assert _facts(part.spec) == dict(
        [(("origin", _BLOOMBERG), (False, "party", "private")), _KENYA]
    )


def test_a_private_donor_has_no_oda():
    part = _part(_health_request("Bloomberg Philanthropies"), "health aid")

    assert isinstance(part, NoDataPart), part
    assert [(d.code, d.asked) for d in part.departures if d.code == "official_donors_read"] == [
        ("official_donors_read", "Bloomberg Philanthropies")
    ]


def test_a_private_donor_s_missing_oda_suggests_the_flows_it_reports():
    members = (*basis._DAC1_MEMBERS, *basis._CRS_MEMBERS, _PRIVATE_FLOW_MEMBER)
    part = _part(_health_request("Bloomberg Philanthropies"), "health aid", members=members)

    assert isinstance(part, NoDataPart), part
    (suggested,) = part.no_data.nearest_real
    identity = suggested.definition.identity
    flow = next(slot for slot in identity.slots if slot.property == "crsTypeOfFlow")
    assert flow.binding.state == "unbound"
    assert identity.entities["origin"] == [_BLOOMBERG]


def test_a_party_the_datasets_give_different_kinds_states_no_facts():
    row = PartyRow(
        dcid="IMFConcessionalTrustFunds",
        kind="party",
        party_class="official",
        published=(("A", "origin"), ("B", "origin")),
        dataset_kinds=(("B", "total"),),
    )

    assert party_facts(row, axis="origin", parties={}, datasets=("A", "B")) == PartyFacts(
        None, None, None
    )
    assert not is_multilateral(row, parties={}, datasets=("A", "B"))


def test_a_kind_on_the_other_axis_leaves_the_donor_s_facts_alone():
    row = PartyRow(
        dcid="IMFConcessionalTrustFunds",
        kind="party",
        party_class="official",
        published=(("A", "origin"), ("B", "destination")),
        dataset_kinds=(("B", "total"),),
    )

    assert party_facts(row, axis="origin", parties={}, datasets=("A", "B")).kind == "party"
    assert party_facts(row, axis="destination", parties={}, datasets=("A", "B")).kind == "total"


def test_a_party_has_no_facts_where_no_read_dataset_publishes_it_on_the_axis():
    row = PartyRow(
        dcid="IMFConcessionalTrustFunds",
        kind="party",
        party_class="official",
        published=(("A", "origin"), ("B", "destination")),
        dataset_kinds=(("B", "total"),),
        types=("Organization",),
    )

    assert party_facts(row, axis="origin", parties={}, datasets=("B",)) == PartyFacts(
        None, None, None
    )
    assert party_facts(row, axis="origin", parties={}, datasets=("A",)).multilateral is True


def _organisation(dcid: str, *, parent: str | None = None) -> PartyRow:
    return PartyRow(
        dcid=dcid,
        kind="party",
        party_class="official",
        published=(("A", "origin"),),
        types=("Organization",),
        parent=parent,
    )


@pytest.mark.parametrize(
    ("chain", "multilateral"),
    [
        pytest.param(("Sida", "country/SWE"), False, id="agency-under-a-country"),
        pytest.param(("Agency", "Ministry", "country/SWE"), False, id="agency-under-a-ministry"),
        pytest.param(("IDA", "WorldBankGroup"), True, id="fund-under-an-organisation"),
        pytest.param(("IDA",), True, id="no-parent"),
    ],
)
def test_an_organisation_under_a_country_is_a_bilateral_agency(
    chain: tuple[str, ...], multilateral: bool
):
    country = PartyRow(dcid="country/SWE", kind="party", party_class="official", types=("Country",))
    rows = [
        _organisation(dcid, parent=parent)
        for dcid, parent in zip(chain, (*chain[1:], None), strict=True)
    ]
    parties = {row.dcid: row for row in rows if row.dcid != country.dcid} | {country.dcid: country}

    facts = party_facts(parties[chain[0]], axis="origin", parties=parties, datasets=("A",))

    assert facts.multilateral is multilateral
    assert is_multilateral(parties[chain[0]], parties=parties, datasets=("A",)) is multilateral


def test_a_field_ignoring_consumer_reads_the_entities_as_before():
    spec = _health_aid("United States")

    entities = [
        {
            key: value
            for key, value in entity.items()
            if key not in {"party_kind", "party_class"} and (key, value) != ("multilateral", False)
        }
        for entity in spec.model_dump(mode="json")["resolved"]["entities"]
    ]
    assert entities == [
        {
            "ref": _KEN,
            "label": "Kenya",
            "entity_type": "Country",
            "role": "destination",
            "confidence": None,
        },
        {
            "ref": _USA,
            "label": "United States",
            "entity_type": "Country",
            "role": "origin",
            "confidence": None,
        },
    ]


def test_dac_countries_total_holds_no_multilateral():
    variable = "aid"
    spec = _spec(
        ResolveRequest(
            input=ParsedInput(parts=[ParsedPart(variable_text=variable, time_text="2019")])
        ),
        variable,
    )

    group = (spec.resolved.entity_groups or {})["origin"]
    assert (group.total, group.holds_multilaterals) == (_DAC_COUNTRIES, False)
    assert _facts(spec) == {("origin", _DAC_COUNTRIES): (False, "total", None)}


def test_an_open_crs_donor_role_may_hold_a_multilateral():
    part = _health_aid("United States")
    identity = part.definition.identity
    entities = {role: refs for role, refs in identity.entities.items() if role != "origin"}

    whole = _spec(
        describe_request(identity.model_copy(update={"entities": entities})),
        "health aid",
    )

    facts = whole.resolved.role_axis_facts or []
    assert [(fact.role, fact.holds_multilaterals) for fact in facts] == [("origin", True)]
