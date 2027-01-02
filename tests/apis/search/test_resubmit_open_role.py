"""A flow side a question leaves open: a donor-less DAC1 answer binds the DAC countries' total, and
a dataset whose identity drops a flow role reads that side as a fresh search does.

The CRS publishes no total of either side, so it reads every party there with group totals left out.
DAC1 binds the containing total its declaration names (`CONTAINING_TOTALS`).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_apis.search.binding.binders.base import BindRequest
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.retrieval.units.departures import served_datasets
from dfo_data_tools.indexes.code_index.model.declarations import CONTAINING_TOTALS, DAC1
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine import core as search_core
from search.engine.entry.describe import DescribeRequest
from search.engine.region import phase_rank_bind, scope_decision, whole_totals
from search.engine.region.whole_totals import containing_reading, with_containing_total
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.support._described import describe_request, edited_scope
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
# A donor outside the DAC.
_ARE = "country/ARE"
# A residual row.
_EAST_AFRICA_UNALLOCATED = "DACEasternAfricaUnallocated"
_EAST_AFRICA = "DACEasternAfrica"
_DAC_COUNTRIES = "DACCountriesTotal"
_MULTILATERALS = "DACMultilaterals"
_DAC_GROUP = "groups/OECD.DAC"
_BILATERAL_ODA = "DAC1AidType1015"
_DAC1_BILATERAL_MEMBERS = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1015_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1015_Nominal",
)
_DAC1_MEMBERS = (*basis._DAC1_MEMBERS, *_DAC1_BILATERAL_MEMBERS)
_MEMBERS = (*basis._ALL_MEMBERS, *_DAC1_BILATERAL_MEMBERS)
_YEARS = list(range(2005, 2025))


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> CoverageIndex:
    donor_only = RoleNames(donor="financingProvider", recipient=None)
    flow = RoleNames(donor="financingProvider", recipient="financingRecipient")
    return patch_coverage(
        monkeypatch,
        [
            *(
                (dcid, "dac1", donor, ABSENT_ENTITY, _YEARS)
                for dcid in _DAC1_MEMBERS
                for donor in (_USA, _FRA, _ARE, _DAC_COUNTRIES, _MULTILATERALS)
            ),
            *(
                (dcid, "crs", donor, recipient, _YEARS)
                for dcid in basis._CRS_MEMBERS
                for donor, recipient in (
                    (_USA, _KEN),
                    (_USA, _EAST_AFRICA_UNALLOCATED),
                    (_USA, _EAST_AFRICA),
                    (_FRA, _KEN),
                )
            ),
        ],
        role_names={
            **dict.fromkeys(_DAC1_MEMBERS, donor_only),
            **dict.fromkeys(basis._CRS_MEMBERS, flow),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=basis._DAC1, unit="USD"),
            "crs": FacetMetadata(provenance_id=basis._CRS, unit="USD"),
        },
    )


def _graph(variable: str, members: tuple[str, ...] = _MEMBERS) -> FakeGraph:
    return FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _DAC_COUNTRIES: {"label": "DAC countries, total", "type": "Organization"},
            **{dcid: basis._member_node(dcid) for dcid in members},
        },
        detect={variable: {"svs": list(members), "cosine_scores": [0.9] * len(members)}},
        resolve={"United States": _USA, "Kenya": _KEN, "DAC donor countries": _DAC_COUNTRIES},
    )


def _answer(
    request: ResolveRequest | DescribeRequest, variable: str, members: tuple[str, ...] = _MEMBERS
) -> DefinitePart:
    response = offline_resolve(
        request,
        graph=_graph(variable, members),
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def test_the_bind_of_a_posted_part_reads_the_word_for_the_side_it_opens(monkeypatch) -> None:
    """A posted part has no query, so its election would else read the measure alone."""
    read: list[str | None] = []

    def spy(**fields):
        read.append(fields["query_text"])
        return BindRequest(**fields)

    monkeypatch.setattr(phase_rank_bind, "BindRequest", spy)
    part = ParsedPart(variable_text="health aid", open_roles=["donor"])
    offline_resolve(
        ResolveRequest(input=ParsedInput(parts=[part])),
        graph=_graph("health aid"),
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert set(read) == {"health aid by donor"}


def _edited(identity: BaseIdentity, entries: list[Entry], variable: str) -> Spec:
    coverage = search_core.get_coverage_service().snapshot()
    edited = edited_scope(with_containing_total(identity, coverage=coverage.index), entries)
    assert isinstance(edited, PartScope), edited
    return _answer(describe_request(edited.compiled.identity), variable).spec


def _entries(spec: Spec) -> list[Entry]:
    scope = spec.resolved.scope_choices
    return [] if scope is None else list(scope.entries)


def _without(spec: Spec, role: RoleAxis, variable: str) -> Spec:
    identity = spec.definition.identity
    entities = {key: refs for key, refs in identity.entities.items() if key != role}
    entries = [
        entry for entry in _entries(spec) if not (role == "destination" and entry.axis == "region")
    ]
    return _edited(identity.model_copy(update={"entities": entities}), entries, variable)


def _choices(spec: Spec) -> list[tuple[str, str]]:
    scope = spec.resolved.scope_choices
    return [] if scope is None else [(choice.axis, choice.active) for choice in scope.choices]


def _aid_type(spec: Spec) -> str | None:
    binding = next(
        (s.binding for s in spec.definition.identity.slots if s.property == "dac1AidType"), None
    )
    return binding.ref if isinstance(binding, IdentityBindingValue) else None


def _assert_dac_countries(spec: Spec) -> None:
    assert spec.definition.identity.entities["origin"] == [_DAC_COUNTRIES]
    group = (spec.resolved.entity_groups or {})["origin"]
    assert (group.total, group.group_id, group.whole_of) == (_DAC_COUNTRIES, _DAC_GROUP, None)
    assert group.members is not None
    assert _USA in group.members
    assert _ARE not in group.members
    assert all(member.startswith("country/") for member in group.members)


@pytest.mark.parametrize(
    ("cell", "role", "population"),
    [
        pytest.param("sector", "origin", 2, id="crs-donor-whole"),
        pytest.param("sector", "destination", 2, id="crs-recipient-whole"),
    ],
)
def test_a_crs_resubmit_dropping_a_role_reads_every_party_of_its_side(
    cell: str, role: RoleAxis, population: int
):
    """The population counts every party the CRS has there with the group totals left out."""
    row = basis._CELLS[cell]
    part = basis._ask(row.variable, time=row.time, recipient=row.recipient)

    whole = _without(part, role, row.variable)

    identity = whole.definition.identity
    assert served_datasets(whole) == served_datasets(part) == {row.basis.dataset}
    assert role not in identity.entities
    assert role not in (identity.open_roles or [])
    assert role not in (whole.resolved.entity_groups or {})
    assert _choices(whole) == _choices(part)
    assert [(fact.role, fact.member_count) for fact in whole.resolved.role_axis_facts or []] == [
        (role, population)
    ]


@pytest.mark.parametrize(
    "donors",
    [
        pytest.param(None, id="no-donor"),
        pytest.param("DAC donor countries", id="named-dac-countries"),
    ],
)
def test_aid_in_2019_from_no_donor_or_dac_countries_reads_dac_countries_total(
    donors: str | None,
):
    variable = "aid"
    entities = None if donors is None else [ParsedEntity(text=donors, role_text="from")]
    fresh = _answer(
        ResolveRequest(
            input=ParsedInput(
                parts=[ParsedPart(variable_text=variable, time_text="2019", entities=entities)]
            )
        ),
        variable,
    ).spec

    _assert_dac_countries(fresh)
    assert served_datasets(fresh) == {basis._DAC1}
    assert _choices(fresh) == [
        ("measure_basis", "measure_basis:grant_equivalent"),
        ("provider", "provider:contributions"),
    ]
    again = _answer(describe_request(fresh.definition.identity), variable).spec
    assert again.spec_id == fresh.spec_id
    assert again.resolved.entity_groups == fresh.resolved.entity_groups


def test_a_stated_basis_a_donor_less_answer_serves_is_applied():
    """No binder settles an axis, so the basis choice is what applies the stated "net"."""
    variable = "net aid"
    fresh = _answer(
        ResolveRequest(
            input=ParsedInput(
                parts=[ParsedPart(variable_text=variable, time_text="2019")],
                user_message="net aid in 2019",
            )
        ),
        variable,
        basis._DAC1_MEMBERS[:2],
    ).spec
    scope = fresh.resolved.scope_choices
    assert scope is not None

    assert basis._basis_choice(fresh) == ("measure_basis:net", "explicit", "net")
    assert scope.dropped_entries == []
    again = _answer(describe_request(fresh.definition.identity), variable).spec
    assert again.spec_id == fresh.spec_id
    assert basis._basis_choice(again)[0] == "measure_basis:net"


def test_a_dac1_donor_whole_is_dac_countries_total_on_the_parts_aid_type():
    row = basis._CELLS["donor-only-2019"]
    part = basis._ask(row.variable, time=row.time, recipient=False)
    scope = part.resolved.scope_choices
    assert scope is not None
    (provider,) = (c for c in scope.choices if c.axis == "provider")
    bilateral = _edited(
        part.definition.identity,
        [
            Entry(
                axis="provider",
                option_id="provider:bilateral",
                provenance="explicit",
                origin=ChoiceOrigin(choice_id=provider.id),
            )
        ],
        row.variable,
    )

    whole = _without(part, "origin", row.variable)
    bilateral_whole = _without(bilateral, "origin", row.variable)

    _assert_dac_countries(whole)
    assert _choices(whole) == _choices(part)
    assert _aid_type(whole) == _aid_type(part) == "DAC1AidType1010"
    _assert_dac_countries(bilateral_whole)
    assert _aid_type(bilateral) == _aid_type(bilateral_whole) == _BILATERAL_ODA
    assert _choices(bilateral_whole) == _choices(bilateral)


def test_a_donor_bound_under_a_role_name_keeps_the_containing_total_off_its_side(
    _coverage: CoverageIndex,
):
    """Entity keys keep the caller's spelling, so a donor bound under `creditor` binds that side."""
    row = basis._CELLS["donor-only-2019"]
    identity = basis._ask(row.variable, time=row.time, recipient=False).definition.identity
    donor = identity.entities["origin"]
    others = {key: refs for key, refs in identity.entities.items() if key != "origin"}
    creditor = identity.model_copy(update={"entities": {**others, "creditor": donor}})
    open_side = identity.model_copy(update={"entities": others})

    assert with_containing_total(creditor, coverage=_coverage) is creditor
    assert with_containing_total(open_side, coverage=_coverage).entities == {
        **others,
        "origin": [_DAC_COUNTRIES],
    }


@pytest.mark.parametrize(
    ("members", "dataset"),
    [
        pytest.param(basis._CRS_MEMBERS, basis._CRS, id="crs"),
        pytest.param(basis._DAC2A_MEMBERS, basis._DAC2A, id="dac2a"),
    ],
)
def test_a_part_naming_no_place_answers_as_it_did_before_its_scope_was_read(
    monkeypatch: pytest.MonkeyPatch, members: tuple[str, ...], dataset: str
):
    """A part's scope is read only where `basis.basis_dataset` applies the measure-basis axis to it."""
    flow = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [(dcid, "flows", _USA, _KEN, _YEARS) for dcid in members],
        role_names=dict.fromkeys(members, flow),
        facet_metadata={"flows": FacetMetadata(provenance_id=dataset, unit="USD")},
    )
    request = ResolveRequest(
        input=ParsedInput(parts=[ParsedPart(variable_text="aid", time_text="2019")])
    )

    read = _answer(request, "aid", members)
    with monkeypatch.context() as unread:
        unread.setattr(scope_decision, "basis_dataset", lambda *_: None)
        before = _answer(request, "aid", members)

    assert served_datasets(read.spec) == {dataset}
    assert read.spec.definition.identity.entities == {}
    assert read.spec.resolved.scope_choices is None
    assert read.model_dump(mode="json", exclude={"timing_ms"}) == before.model_dump(
        mode="json", exclude={"timing_ms"}
    )


_OTHER_DAC = "provenance/OtherDAC"


@pytest.mark.parametrize(
    ("published", "reads"),
    [
        pytest.param(((DAC1, "origin"), (_OTHER_DAC, "origin")), True, id="both-as-donor"),
        pytest.param(((DAC1, "destination"), (_OTHER_DAC, "destination")), False, id="recipient"),
        pytest.param(((DAC1, "origin"),), False, id="one-dataset-as-donor"),
    ],
)
def test_a_containing_total_reads_only_where_the_index_publishes_it_on_that_axis(
    monkeypatch: pytest.MonkeyPatch, published: tuple[tuple[str, RoleAxis], ...], reads: bool
) -> None:
    """A total published as a recipient, or as a donor in only one declaring dataset, means
    declaration and graph disagree, so it gives no reading.
    """
    row = PartyRow(dcid=_DAC_COUNTRIES, kind="total", published=published)
    held = CONTAINING_TOTALS[DAC1, "origin"]
    monkeypatch.setattr(
        whole_totals,
        "CONTAINING_TOTALS",
        {(DAC1, "origin"): held, (_OTHER_DAC, "origin"): held},
    )
    monkeypatch.setattr(
        whole_totals, "get_index", lambda: SimpleNamespace(parties={_DAC_COUNTRIES: row})
    )

    reading = containing_reading(_DAC_COUNTRIES, datasets=(DAC1, _OTHER_DAC))

    assert (reading.axis if reading is not None else None) == ("origin" if reads else None)
