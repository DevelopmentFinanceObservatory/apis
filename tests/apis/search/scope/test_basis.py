"""The measure-basis axis: declared conventions, not the words or the menu shape picked, set the
basis a part is counted on, unless the request states one.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, NamedTuple

import httpx
import pytest
from dfo_frame_grammar import DeflationBasis

from dfo_apis.search.binding.binders.base import Binder, StatedWordsRequest
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.binding.stated_words_read import WORDS_HEADER, StatedWord, StatedWordsOutput
from dfo_apis.search.families.series.facts import FiveTuple
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import (
    MEMBERSHIP_UNVERIFIED,
    ROLE_DECLARATION_UNVERIFIED,
    ROLE_SCOPE_DEFAULTED,
)
from dfo_apis.search.models.request import (
    Operation,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
    UnitConversion,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.grammar import (
    ProvenanceRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetValueRequest,
    IdentityShapeSchema,
    IdentityWindow,
    IdentityWindowAll,
    IdentityWindowLatest,
    IdentityWindowRange,
)
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.retrieval.units.conversion import with_unit_conversion
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_apis.search.retrieval.units.departures import served_datasets, spec_departure_facts
from dfo_apis.search.scope.axes.basis import (
    applicable_convention,
    basis_binding,
    basis_label,
    basis_rule,
    deflation_phrase,
    identity_basis_record,
    window_class,
    with_deflation_basis,
)
from dfo_apis.search.scope.edits import apply_binding
from dfo_apis.search.scope.stored_scope import read_stored_scope
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.declarations import DAC1
from dfo_data_tools.indexes.code_index.model.scope_conventions import BASIS_MEASURES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine import core as search_core
from search.engine.assemble import with_scope_choices
from search.engine.entry.describe import DescribeRequest
from search.engine.region import candidate_collapse, candidate_grounding, pipeline
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.support._binders import (
    FakeAsk,
    FixedBinder,
    MenuRecordingBinder,
    elected_reply,
)
from tests.apis.search.support._described import describe_request, edited_scope, scope_facts
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    build_materialise_double,
    csv_header,
    offline_resolve,
)
from tests.apis.search.support._replies import NO_RATING
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph

_USA = "country/USA"
_G7 = "GroupOfSeven"
_KEN = "country/KEN"
_DAC1 = "provenance/OECDDAC1"
_DAC2A = "provenance/OECDDAC2A"
_CRS = "provenance/OECDCreditorReportingSystem"
_HEADLINE = "provenance/ONEOECDHeadlineODA"
_ODA = "CRSTypeOfFlow10"

_DAC1_MEMBERS = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal",
)
_DAC1_BILATERAL = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1015_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1015_Nominal",
)
_TOTAL_ODA = "DAC1AidType1010"
_BILATERAL_ODA = "DAC1AidType1015"
_DAC2A_MEMBERS = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal",
)


def _crs_member(
    code: str, *, measured_property: str, netting: str | None, flow: str, modality: str
) -> str:
    index = get_index()
    return next(
        row.dcid
        for row in index.statvars
        if (row.population_type, row.measured_property, row.measurement_qualifier)
        == ("FinancialFlow", measured_property, "Nominal")
        and row.constraint_properties.get("nettingBasis") == netting
        and row.constraint_properties.get("crsTypeOfFlow") == flow
        and row.constraint_properties.get("crsCooperationModality") == modality
        and row.constraint_properties.get("crsPurpose") in index.descendants(code)
    )


# Only these modalities have both health codes in the fixture index, and the private sector
# instruments of flow 60 only CRS 120.
_CRS_MEMBERS = (
    *(
        _crs_member(
            code,
            measured_property="amount",
            netting=netting,
            flow=_ODA,
            modality="CRSCooperationModalityA01",
        )
        for code in ("CRSPurposeCode120", "CRSPurposeCode130")
        for netting in ("Gross", "Net")
    ),
    *(
        _crs_member(
            code,
            measured_property="grantEquivalent",
            netting=None,
            flow=flow,
            modality="CRSCooperationModalityC01",
        )
        for code, flow in (
            ("CRSPurposeCode120", _ODA),
            ("CRSPurposeCode130", _ODA),
            ("CRSPurposeCode120", "CRSTypeOfFlow60"),
        )
    ),
)
_YEARS = list(range(2005, 2025))


def _nodes(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def _member_node(dcid: str) -> dict:
    row = get_index().statvar_by_dcid(dcid)
    assert row is not None
    return {
        "label": dcid,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": dcid}]},
            "populationType": _nodes(row.population_type),
            "measuredProperty": _nodes(row.measured_property),
            "statType": _nodes(row.stat_type),
            "measurementQualifier": _nodes(row.measurement_qualifier),
            "observationProperties": _nodes(*row.observation_properties),
            "constraintProperties": _nodes(*row.constraint_properties),
            **{p: _nodes(v) for p, v in row.constraint_properties.items()},
        },
    }


def _graph(variable: str, members: tuple[str, ...]) -> FakeGraph:
    return FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            _G7: {"label": "Group of Seven", "type": "Place"},
            **{dcid: _member_node(dcid) for dcid in members},
        },
        detect={variable: {"svs": list(members), "cosine_scores": [0.9] * len(members)}},
        resolve={"United States": _USA, "Kenya": _KEN, "G7": _G7},
    )


_MENU_SIZE = re.compile(r"CANDIDATE SHAPES \((\d+) total\)")
_WORD_LINE = re.compile(r"^  (\d+): ", re.MULTILINE)


class _PickingLLM:
    """Picks menu shape `pick` and nominates every other, so the house policies, not the pick,
    elect.
    """

    def __init__(
        self,
        pick: int = 0,
        bindings: Sequence[SlotBindingDraft] = (),
        *,
        unstated: bool = False,
    ) -> None:
        self.pick = pick
        self.bindings = bindings
        self.unstated = unstated

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            if not self.unstated:
                return NO_RATING
            words = _WORD_LINE.findall(prompt.split(WORDS_HEADER)[-1])
            return StatedWordsOutput(
                words=[StatedWord(index=int(number), stated=False) for number in words]
            ), None
        match = _MENU_SIZE.search(prompt)
        assert match is not None, prompt[:400]
        size = int(match.group(1))
        pick = min(self.pick, size - 1)
        nominees = [i for i in range(size) if i != pick]
        return elected_reply(pick, bindings=self.bindings, also_plausible=nominees), None


@pytest.fixture(autouse=True)
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    _cover(monkeypatch, _DAC1_MEMBERS)


def _cover(
    monkeypatch: pytest.MonkeyPatch,
    dac1: tuple[str, ...],
    *,
    unit: str = "USD",
    donors: tuple[str, ...] = (_USA,),
) -> None:
    donor_only = RoleNames(donor="financingProvider", recipient=None)
    flow = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [
            *((dcid, "dac1", donor, ABSENT_ENTITY, _YEARS) for dcid in dac1 for donor in donors),
            *((dcid, "dac2a", _USA, _KEN, _YEARS) for dcid in _DAC2A_MEMBERS),
            *((dcid, "crs", _USA, _KEN, _YEARS) for dcid in _CRS_MEMBERS),
        ],
        role_names={
            **dict.fromkeys((*_DAC1_MEMBERS, *dac1), donor_only),
            **dict.fromkeys((*_DAC2A_MEMBERS, *_CRS_MEMBERS), flow),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=_DAC1, unit=unit),
            "dac2a": FacetMetadata(provenance_id=_DAC2A, unit=unit),
            "crs": FacetMetadata(provenance_id=_CRS, unit=unit),
        },
    )


_ALL_MEMBERS = (*_DAC1_MEMBERS, *_DAC2A_MEMBERS, *_CRS_MEMBERS)


def _resolve_part(
    request: ResolveRequest,
    variable: str,
    *,
    identity_version: IdentityVersion = "spec1",
    pick: int = 0,
    members: tuple[str, ...] = _ALL_MEMBERS,
    llm: _PickingLLM | None = None,
) -> DefinitePart:
    response = offline_resolve(
        request,
        identity_version=identity_version,
        graph=_graph(variable, members),
        llm=_PickingLLM(pick) if llm is None else llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _resolve(
    request: ResolveRequest,
    variable: str,
    *,
    identity_version: IdentityVersion = "spec1",
    pick: int = 0,
    members: tuple[str, ...] = _ALL_MEMBERS,
) -> Spec:
    return _resolve_part(
        request, variable, identity_version=identity_version, pick=pick, members=members
    ).spec


def _ask(
    variable: str,
    *,
    time: str,
    recipient: bool,
    identity_version: IdentityVersion = "spec1",
    pick: int = 0,
    message: str | None = None,
    carried: list[Entry] | None = None,
    members: tuple[str, ...] = _ALL_MEMBERS,
) -> Spec:
    entities = [ParsedEntity(text="United States", role_text="from")]
    if recipient:
        entities.append(ParsedEntity(text="Kenya", role_text="to"))
    return _resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[ParsedPart(variable_text=variable, entities=entities, time_text=time)],
                user_message=message,
                carried_entries=carried,
            )
        ),
        variable,
        identity_version=identity_version,
        pick=pick,
        members=members,
    )


class _Basis(NamedTuple):
    measured_property: str
    netting: str | None
    dataset: str


def _served_basis(spec: Spec) -> _Basis:
    identity = spec.definition.identity
    assert isinstance(identity.shape, IdentityShapeSchema)
    netting = next(
        (
            slot.binding.ref
            for slot in identity.slots
            if slot.property == "nettingBasis" and isinstance(slot.binding, IdentityBindingValue)
        ),
        None,
    )
    (dataset,) = served_datasets(spec)
    assert identity.shape.measured_property is not None
    return _Basis(identity.shape.measured_property, netting, dataset)


def _basis_choice(spec: Spec) -> tuple[str, str, str | None]:
    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    entry = next((e for e in scope.entries if e.axis == "measure_basis"), None)
    text = getattr(entry.origin, "text", None) if entry is not None else None
    return choice.active, choice.provenance, text


_GE_DAC1 = _Basis("grantEquivalent", None, _DAC1)
_NET_DAC1 = _Basis("amount", "Net", _DAC1)
_NET_DAC2A = _Basis("amount", "Net", _DAC2A)
_GROSS_CRS = _Basis("amount", "Gross", _CRS)


class _Cell(NamedTuple):
    variable: str
    time: str
    recipient: bool
    basis: _Basis
    option: str


_CELLS = {
    "donor-only-2019": _Cell("aid", "2019", False, _GE_DAC1, "measure_basis:grant_equivalent"),
    "donor-only-2016": _Cell("aid", "2016", False, _NET_DAC1, "measure_basis:net"),
    "donor-only-2010-2024": _Cell(
        "aid", "2010-2024", False, _NET_DAC1, "measure_basis:oecd_headline"
    ),
    "recipient-all-sectors": _Cell("aid", "2019", True, _NET_DAC2A, "measure_basis:net"),
    "sector": _Cell("health aid", "2019", True, _GROSS_CRS, "measure_basis:gross"),
}


@pytest.mark.parametrize("cell", list(_CELLS))
def test_the_conventions_elect_the_basis_by_shape_and_window(cell: str):
    row = _CELLS[cell]

    spec = _ask(row.variable, time=row.time, recipient=row.recipient)

    assert _served_basis(spec) == row.basis
    assert _basis_choice(spec) == (row.option, "default", None)


_DONOR_WORDINGS = ("aid", "ODA", "official development assistance", "assistance", "total aid")
_SECTOR_WORDINGS = (
    "health aid",
    "ODA for health",
    "health ODA",
    "health assistance",
    "health disbursements",
    "total health aid",
)


@pytest.mark.parametrize(
    ("cell", "wordings"),
    [
        pytest.param("donor-only-2019", _DONOR_WORDINGS, id="donor-only-2019"),
        pytest.param("recipient-all-sectors", _DONOR_WORDINGS, id="recipient-all-sectors"),
        pytest.param("sector", _SECTOR_WORDINGS, id="sector"),
    ],
)
def test_neither_the_wording_nor_the_binders_pick_moves_the_basis(
    cell: str, wordings: tuple[str, ...], search_settings
):
    row = _CELLS[cell]
    # The scripted binder rates no word, so a word no code reads ("assistance") is logged, not
    # refused.
    search_settings(qualifier_coverage="log")

    served = {
        (variable, pick): _served_basis(
            _ask(variable, time=row.time, recipient=row.recipient, pick=pick)
        )
        for variable in wordings
        for pick in (0, 1, 2)
    }

    assert set(served.values()) == {row.basis}, served


_GE_DEFAULT = ("measure_basis:grant_equivalent", "default", None)
_AMOUNTS = tuple(m for m in _DAC1_MEMBERS if m.startswith("Amount_"))
_TOTAL = "DAC1AidType1010"
_TOTAL_READ = (_TOTAL, "text_recognized")
_TOTAL_DEFAULTED = (_TOTAL, "declared_default")
_BILATERAL_ODA = "DAC1AidType1015"
_BILATERAL = (
    "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1015_Nominal",
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1015_Nominal",
)


def _drafted(prop: str, value: str) -> tuple[SlotBindingDraft, ...]:
    return (
        SlotBindingDraft(
            axis="how", property_dcid=prop, kind="value", value_dcids=[value], evidence="mentioned"
        ),
    )


def _bound(spec: Spec, prop: str) -> tuple[str, str] | None:
    return next(
        (
            (ref.ref, slot_filter.provenance)
            for slot_filter in spec.resolved.trace.slot_filters
            if slot_filter.key.property is not None
            and slot_filter.key.property.ref == prop
            and slot_filter.binding_kind == "value"
            for ref in slot_filter.refs
        ),
        None,
    )


@pytest.mark.parametrize(
    ("variable", "time", "message", "recalled", "drafts", "basis", "choice", "aid_type"),
    [
        pytest.param(
            "ODA", "2019", None, _AMOUNTS, (), _GE_DAC1, _GE_DEFAULT, _TOTAL_READ, id="oda-2019"
        ),
        pytest.param(
            "Total ODA",
            "2019",
            None,
            _AMOUNTS,
            (),
            _GE_DAC1,
            _GE_DEFAULT,
            _TOTAL_READ,
            id="total-oda",
        ),
        pytest.param(
            "official development assistance",
            "2019",
            None,
            _AMOUNTS,
            (),
            _GE_DAC1,
            _GE_DEFAULT,
            _TOTAL_READ,
            id="words",
        ),
        pytest.param(
            "aid", "2019", None, _AMOUNTS, (), _GE_DAC1, _GE_DEFAULT, _TOTAL_DEFAULTED, id="aid"
        ),
        pytest.param(
            "net ODA",
            "2022",
            "net ODA from the United States in 2022",
            _AMOUNTS,
            (),
            _NET_DAC1,
            ("measure_basis:net", "explicit", "net"),
            _TOTAL_READ,
            id="net-oda-2022",
        ),
        pytest.param(
            "bilateral ODA",
            "2019",
            None,
            _BILATERAL,
            _drafted("dac1AidType", _BILATERAL_ODA),
            _GE_DAC1,
            _GE_DEFAULT,
            (_BILATERAL_ODA, "text_recognized"),
            id="bilateral-oda-2019",
        ),
        pytest.param(
            "ODA",
            "2019",
            None,
            _AMOUNTS,
            _drafted("nettingBasis", "Gross"),
            _Basis("amount", "Gross", _DAC1),
            ("measure_basis:gross", "default", None),
            _TOTAL_READ,
            id="a-drafted-value-the-sibling-lacks",
        ),
    ],
)
def test_a_donor_total_recalling_only_amounts_is_counted_on_the_convention_basis(
    variable: str,
    time: str,
    message: str | None,
    recalled: tuple[str, ...],
    drafts: tuple[SlotBindingDraft, ...],
    basis: _Basis,
    choice: tuple[str, str, str | None],
    aid_type: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
):
    search_settings(qualifier_coverage="log")
    members = (
        *_DAC1_MEMBERS,
        *_BILATERAL,
        "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1015_Nominal",
    )
    _cover(monkeypatch, members)
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            **{dcid: _member_node(dcid) for dcid in members},
        },
        detect={variable: {"svs": list(recalled), "cosine_scores": [0.9] * len(recalled)}},
        resolve={"United States": _USA},
    )
    binder = MenuRecordingBinder()
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=[ParsedEntity(text="United States", role_text="from")],
                        time_text=time,
                    )
                ],
                user_message=message,
            )
        ),
        graph=graph,
        llm=_PickingLLM(0, drafts),
        binder=binder,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part

    assert _served_basis(part.spec) == basis
    assert _basis_choice(part.spec) == choice
    assert _bound(part.spec, "dac1AidType") == aid_type
    assert binder.menus
    assert not any(
        member.startswith("GrantEquivalent_")
        for menu in binder.menus
        for shape in menu
        for member in shape
    )


class _JevRatingBinder(MenuRecordingBinder):
    def __init__(self, ask: FakeAsk) -> None:
        super().__init__()
        self.jev = JevBinder(ask=ask)
        self.stated: list[tuple[StatedWordsRequest, dict[str, float]]] = []

    async def bind(self, request, *, llm):
        result, usage = await super().bind(request, llm=llm)
        rated = {(i, w): 0.95 for i, words in enumerate(request.nominated_words) for w in words}
        return dataclasses.replace(result, stated_words=rated), usage

    async def rate_words_stated(self, request, *, llm):
        ratings, usage = await self.jev.rate_words_stated(request, llm=llm)
        self.stated.append((request, dict(ratings)))
        return ratings, usage


def test_jev_rates_the_words_afresh_on_a_basis_sibling_the_policies_move_to(
    monkeypatch: pytest.MonkeyPatch, search_settings
):
    """The amounts' rating does not carry over to the grant equivalents the policies elect."""
    search_settings(qualifier_coverage="log")
    variable = "foreign assistance"
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            **{dcid: _member_node(dcid) for dcid in _DAC1_MEMBERS},
        },
        detect={variable: {"svs": list(_AMOUNTS), "cosine_scores": [0.9] * len(_AMOUNTS)}},
        resolve={"United States": _USA},
    )
    ask = FakeAsk({}, stated={"foreign": 0.3})
    binder = _JevRatingBinder(ask)
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=[ParsedEntity(text="United States", role_text="from")],
                        time_text="2019",
                    )
                ]
            )
        ),
        graph=graph,
        llm=_PickingLLM(),
        binder=binder,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part

    assert _served_basis(part.spec) == _GE_DAC1
    (menu,) = binder.menus
    ((request, ratings),) = binder.stated
    assert request.shape_index == len(menu)
    members = request.shape.sv_arc_facts or ()
    assert members and all(m.startswith("GrantEquivalent_") for m in members)
    assert [list(questions) for _state, questions in ask.requests] == [[f"unread|{len(menu)}|0"]]
    assert ratings == {"foreign": 0.3}


def _emissions_node(dcid: str) -> dict:
    return {
        "label": "Annual Amount Of Emissions: Greenhouse Gas",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": "Annual Amount Of Emissions: Greenhouse Gas"}]},
            "populationType": _nodes("Emissions"),
            "measuredProperty": _nodes("amount"),
            "statType": _nodes("measuredValue"),
            "measurementQualifier": _nodes("Annual"),
            "constraintProperties": _nodes("emittedThing"),
            "emittedThing": _nodes("GreenhouseGas"),
        },
    }


def test_a_low_scoring_dac1_hit_puts_no_grant_equivalent_family_on_the_bind_menu():
    emissions = "Annual_Emissions_GreenhouseGas"
    variable = "greenhouse gas emissions"
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            emissions: _emissions_node(emissions),
            **{dcid: _member_node(dcid) for dcid in _DAC1_MEMBERS},
        },
        detect={
            variable: {
                "svs": [emissions, *_AMOUNTS],
                "cosine_scores": [0.9, *[0.586] * len(_AMOUNTS)],
            }
        },
        resolve={"United States": _USA},
    )
    binder = MenuRecordingBinder()
    offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable, entities=[ParsedEntity(text="United States")]
                    )
                ]
            )
        ),
        graph=graph,
        llm=_PickingLLM(0),
        binder=binder,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    (menu,) = binder.menus
    assert [set(shape) for shape in menu] == [{emissions}, set(_AMOUNTS)]


@pytest.mark.parametrize(
    ("cell", "message", "basis", "option", "text"),
    [
        pytest.param(
            "donor-only-2019",
            "gross ODA from the United States in 2019",
            _Basis("amount", "Gross", _DAC1),
            "measure_basis:gross",
            "gross",
            id="gross-over-grant-equivalents",
        ),
        pytest.param(
            "donor-only-2019",
            "net ODA from the United States in 2019",
            _NET_DAC1,
            "measure_basis:net",
            "net",
            id="net-over-grant-equivalents",
        ),
        pytest.param(
            "donor-only-2016",
            "ODA grant equivalents from the United States in 2016",
            _Basis("grantEquivalent", None, _DAC1),
            "measure_basis:grant_equivalent",
            "grant equivalents",
            id="grant-equivalents-over-net",
        ),
        pytest.param(
            "sector",
            "net health aid from the United States to Kenya in 2019",
            _Basis("amount", "Net", _CRS),
            "measure_basis:net",
            "net",
            id="net-over-gross",
        ),
    ],
)
def test_an_explicit_basis_wins_over_the_convention(
    cell: str, message: str, basis: _Basis, option: str, text: str
):
    row = _CELLS[cell]

    spec = _ask(row.variable, time=row.time, recipient=row.recipient, message=message)

    assert _served_basis(spec) == basis
    assert _basis_choice(spec) == (option, "explicit", text)


def test_a_basis_the_message_states_in_another_language_wins_over_the_convention():
    message = "APD nette des États-Unis en 2019"

    spec = _ask("net ODA", time="2019", recipient=False, message=message)

    assert _served_basis(spec) == _NET_DAC1
    assert _basis_choice(spec) == ("measure_basis:net", "explicit", "net")


def test_a_stated_grant_equivalent_for_a_recipient_elects_the_crs_that_publishes_it():
    spec = _ask(
        "aid",
        time="2019",
        recipient=True,
        message="grant equivalent aid from the United States to Kenya in 2019",
    )

    assert _served_basis(spec) == _Basis("grantEquivalent", None, _CRS)
    assert _basis_choice(spec) == (
        "measure_basis:grant_equivalent",
        "explicit",
        "grant equivalent",
    )
    (flow,) = (s for s in spec.definition.identity.slots if s.property == "crsTypeOfFlow")
    assert flow.binding == IdentityBindingSet(refs=["CRSTypeOfFlow10", "CRSTypeOfFlow60"])


def test_a_carried_basis_wins_over_the_convention():
    carried = Entry(
        axis="measure_basis",
        option_id="measure_basis:gross",
        provenance="carried",
        origin=ChoiceOrigin(choice_id="earlier:measure_basis"),
    )

    spec = _ask("aid", time="2019", recipient=True, carried=[carried])

    assert _served_basis(spec) == _Basis("amount", "Gross", _DAC2A)
    assert _basis_choice(spec) == ("measure_basis:gross", "carried", None)


_CRS_COMMITMENTS = (
    "Amount_FinancialObligation_Commitment_CRSTypeOfFlow10_CRSTypeOfFinance110"
    "_CRSPurposeCode11110_Nominal"
)
_DAC1_COMMITMENTS = "Amount_FinancialObligation_Commitment_DAC1AidType1010_Nominal"


@pytest.mark.parametrize(
    "recalled",
    [_DAC2A_MEMBERS, (*_DAC2A_MEMBERS, _DAC1_COMMITMENTS)],
    ids=["dac2a", "dac2a-and-dac1-commitments"],
)
def test_a_carried_basis_no_recalled_family_serves_brings_in_the_one_that_does(
    recalled: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
):
    patch_coverage(
        monkeypatch,
        [
            *((dcid, "dac2a", _USA, _KEN, _YEARS) for dcid in _DAC2A_MEMBERS),
            (_CRS_COMMITMENTS, "crs", _USA, _KEN, _YEARS),
            (_DAC1_COMMITMENTS, "dac1", _USA, ABSENT_ENTITY, _YEARS),
        ],
        role_names={
            **dict.fromkeys(
                (*_DAC2A_MEMBERS, _CRS_COMMITMENTS),
                RoleNames(donor="financingProvider", recipient="financingRecipient"),
            ),
            _DAC1_COMMITMENTS: RoleNames(donor="financingProvider", recipient=None),
        },
        facet_metadata={
            "dac1": FacetMetadata(provenance_id=_DAC1, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=_DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=_CRS, unit="USD"),
        },
    )
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            **{
                dcid: _member_node(dcid)
                for dcid in (*_DAC2A_MEMBERS, _CRS_COMMITMENTS, _DAC1_COMMITMENTS)
            },
        },
        detect={"aid": {"svs": list(recalled), "cosine_scores": [0.9] * len(recalled)}},
        resolve={"United States": _USA, "Kenya": _KEN},
    )
    carried = Entry(
        axis="measure_basis",
        option_id="measure_basis:commitments",
        provenance="carried",
        origin=ChoiceOrigin(choice_id="earlier:measure_basis"),
    )
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid",
                        entities=[
                            ParsedEntity(text="United States", role_text="from"),
                            ParsedEntity(text="Kenya", role_text="to"),
                        ],
                        time_text="2019",
                    )
                ],
                carried_entries=[carried],
            )
        ),
        graph=graph,
        llm=_PickingLLM(0),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part

    identity = part.spec.definition.identity
    assert isinstance(identity.shape, IdentityShapeSchema)
    assert identity.shape.population_type == "FinancialObligation"
    assert _served_basis(part.spec) == _Basis("amount", None, _CRS)
    assert _basis_choice(part.spec) == ("measure_basis:commitments", "carried", None)
    scope = part.spec.resolved.scope_choices
    assert scope is not None
    assert scope.dropped_entries == []


def test_the_options_are_the_bases_the_parts_dataset_publishes():
    scope = _ask("aid", time="2019", recipient=True).resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")

    assert [
        (o.option_id, o.label, o.availability.status, o.availability.code) for o in choice.options
    ] == [
        ("measure_basis:gross", "gross disbursements, current USD", "available", None),
        ("measure_basis:net", "net disbursements, current USD", "available", None),
        (
            "measure_basis:grant_equivalent",
            "grant equivalents, current USD",
            "unavailable",
            "basis_not_published",
        ),
        (
            "measure_basis:commitments",
            "commitments, current USD",
            "unavailable",
            "basis_not_published",
        ),
    ]
    assert choice.options[2].availability.detail == {"dataset": _DAC2A}


def _net_identity(
    qualifier: str | None, unit: dict | None, *, denominator: str | None = None
) -> BaseIdentity:
    shape = {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
    }
    if qualifier is not None:
        shape["measurement_qualifier"] = qualifier
    if denominator is not None:
        shape["measurement_denominator"] = {"ref": denominator}
    document: dict = {
        "identity_version": "spec1",
        "shape": shape,
        "slots": [{"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}}],
        "entities": {"origin": [_USA]},
        "requested_window": {"kind": "range", "start_year": 2019, "end_year": 2019},
    }
    if unit is not None:
        document["facets"] = {"unit": {"state": "value", **unit}}
    return BaseIdentity.model_validate(document)


@pytest.mark.parametrize(
    ("qualifier", "unit", "denominator", "expected"),
    [
        pytest.param("Nominal", None, None, "net disbursements, current USD", id="qualifier"),
        pytest.param("Nominal", None, "GNI", "net disbursements", id="ratio"),
        pytest.param(
            "Nominal", None, "Count_Person", "net disbursements, current USD", id="per-head"
        ),
        pytest.param(
            "Nominal",
            {"request": {"currency": "USD", "prices": "current"}},
            "GNI",
            "net disbursements",
            id="ratio-with-unit-request",
        ),
        pytest.param(None, None, None, "net disbursements", id="no-price-basis"),
        pytest.param(
            "Nominal",
            {"request": {"currency": "USD", "prices": "constant", "base_year": 2024}},
            None,
            "net disbursements, constant 2024 USD",
            id="constant-request",
        ),
        pytest.param(
            "Nominal",
            {"request": {"currency": "EUR", "prices": "current"}},
            None,
            "net disbursements, current EUR",
            id="currency-request",
        ),
        pytest.param(
            "Nominal",
            {"request": {"currency": {"role": "origin"}, "prices": "constant", "base_year": 2023}},
            None,
            "net disbursements, constant 2023 donor currency",
            id="role-currency-request",
        ),
        pytest.param(
            "Nominal",
            {"national_currency": {"role": "observationAbout"}},
            None,
            "net disbursements, current national currency",
            id="national-currency",
        ),
    ],
)
def test_a_basis_label_states_the_prices_and_currency_the_part_is_served_in(
    qualifier: str | None, unit: dict | None, denominator: str | None, expected: str
):
    net = next(row for row in BASIS_MEASURES if row.basis == "net")

    assert basis_label(net, _net_identity(qualifier, unit, denominator=denominator)) == expected


def _tables() -> RecipeTables:
    years = frozenset(range(2000, 2027))
    return RecipeTables(
        rate_years={"NGN": years, "USD": years},
        deflator_years={"DACCountriesTotal": years, _USA: years},
        base_year_min=2000,
        base_year_max=2025,
    )


_IMF_SERVED = "provenance/IMF_WEO"


def _ngn_answer(datasets: tuple[str, ...], prices: dict) -> Spec:
    spec = _ask("aid", time="2016", recipient=False)
    facets = {
        **spec.resolved.facets,
        "unit": ResolvedFacet(basis="fallback", ref="CurrencyUSD", currency="USD"),
    }
    sources = [ProvenanceRef(ref=dataset, label=dataset) for dataset in datasets]
    resolved = spec.resolved.model_copy(
        update={
            "facets": {key: value for key, value in facets.items() if key != "provenance"},
            "trace": spec.resolved.trace.model_copy(update={"resolved_sources": sources}),
            "unit_conversion": None,
        }
    )
    five = FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal", None)
    member = SimpleNamespace(
        read_five_tuple=lambda: five, read_declared_roles=lambda: ("financingProvider",)
    )
    spec = with_unit_conversion(
        spec.model_copy(update={"resolved": resolved}), members=[member], plans=()
    )
    unit = IdentityFacetValueRequest.model_validate(
        {"state": "value", "request": {"currency": "NGN", **prices}}
    )
    identity = spec.definition.identity
    identity = identity.model_copy(update={"facets": {**(identity.facets or {}), "unit": unit}})
    return spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": identity})}
    )


_CONSTANT_2024 = {"prices": "constant", "base_year": 2024}


@pytest.mark.parametrize(
    ("recipes", "datasets", "prices", "expected"),
    [
        pytest.param(
            {DAC1: "ConversionRecipeDAC"},
            (DAC1,),
            _CONSTANT_2024,
            "net disbursements, constant 2024 NGN, donor prices",
            id="constant-names-the-basis",
        ),
        pytest.param(
            {DAC1: "ConversionRecipeDAC"},
            (DAC1,),
            {"prices": "current"},
            "net disbursements, current NGN",
            id="current-names-none",
        ),
        pytest.param(
            {DAC1: "ConversionRecipeDAC", _IMF_SERVED: "ConversionRecipeIMF"},
            (DAC1, _IMF_SERVED),
            _CONSTANT_2024,
            "net disbursements, constant 2024 NGN",
            id="datasets-naming-two-recipes",
        ),
    ],
)
def test_the_basis_labels_name_the_basis_the_answers_conversion_states(
    recipes: dict[str, str], datasets: tuple[str, ...], prices: dict, expected: str
):
    catalogue = ConversionCatalogue(
        recipes=recipes,
        tables={"ConversionRecipeDAC": _tables(), "ConversionRecipeIMF": _tables()},
        national_currencies={},
        default_base_year=2024,
    )
    with bound_conversion_catalogue(catalogue):
        spec = _ngn_answer(datasets, prices)
    scope = spec.resolved.scope_choices
    assert scope is not None

    base = scope.base.model_copy(update={"identity": spec.definition.identity})

    stated = with_scope_choices(spec, scope.model_copy(update={"base": base}))

    assert _net_label(stated) == expected
    (unit,) = [token.text for token in render_sentence_plan(stated) if token.axis == "unit"]
    assert unit.endswith(", donor prices") == expected.endswith(", donor prices")


@pytest.mark.parametrize(
    ("stale", "deflated_by", "expected"),
    [
        ("recipient", "donor", "net disbursements, constant 2024 NGN, donor prices"),
        ("donor", None, "net disbursements, constant 2024 NGN"),
    ],
    ids=["another-basis", "no-basis"],
)
def test_restating_the_basis_replaces_a_stale_label(
    stale: DeflationBasis, deflated_by: DeflationBasis | None, expected: str
):
    catalogue = ConversionCatalogue(
        recipes={DAC1: "ConversionRecipeDAC"},
        tables={"ConversionRecipeDAC": _tables()},
        national_currencies={},
        default_base_year=2024,
    )
    with bound_conversion_catalogue(catalogue):
        spec = _ngn_answer((DAC1,), _CONSTANT_2024)
    scope = spec.resolved.scope_choices
    assert scope is not None
    base = scope.base.model_copy(update={"identity": spec.definition.identity})
    labelled = with_deflation_basis(scope.model_copy(update={"base": base}), stale)
    assert _scope_net_label(labelled).endswith(deflation_phrase(stale))

    restated = with_deflation_basis(labelled, deflated_by)

    assert _scope_net_label(restated) == expected


def _scope_net_label(scope: PartScope) -> str:
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    return next(o.label for o in choice.options if o.option_id == "measure_basis:net")


def _net_label(spec: Spec) -> str:
    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    return next(o.label for o in choice.options if o.option_id == "measure_basis:net")


_RIVAL = "Test_RivalAidSeries"


def _rival_node() -> dict:
    return {
        "label": "Rival aid series",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": "Rival aid series"}]},
            "populationType": _nodes("FinancialFlow"),
            "measuredProperty": _nodes("amountRival"),
            "statType": _nodes("measuredValue"),
            "measurementQualifier": _nodes("Nominal"),
            "observationProperties": _nodes("financingProvider"),
        },
    }


def _materialise(
    years: range, *, rival_in_dollars: bool = False
) -> tuple[FakeGraphReader, MaterialiseSdmxClient]:
    fixture = ObsFacetFixture(
        facet_id="dac1",
        points=tuple((str(year), 1.0) for year in years),
        provenance_id=_DAC1,
        unit="CurrencyUSD",
    )
    rival = ObsFacetFixture(
        facet_id="rival",
        points=tuple((str(year), 2.0) for year in years),
        provenance_id=_DAC1 if rival_in_dollars else "dc/base/Rival",
        unit="CurrencyUSD" if rival_in_dollars else "CurrencyEUR",
    )
    graph, _, _ = build_materialise_double(
        {
            **{(sv, (("financingProvider", _USA),)): [fixture] for sv in _DAC1_MEMBERS},
            (_RIVAL, (("financingProvider", _USA),)): [rival],
        }
    )
    graph._arcs = {
        **{
            sv: dict(CONVERTIBLE_STAT_VAR_ARCS)
            for sv in (*_DAC1_MEMBERS, *((_RIVAL,) if rival_in_dollars else ()))
        },
        **conversion_arcs(
            recipe_id="ConversionRecipeDAC", provenance_id=_DAC1, currencies=["CurrencyUSD"]
        ),
        "CurrencyEUR": {"typeOf": ("CurrencyUnit",)},
    }
    served = range(2000, 2027)

    def no_rows(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=csv_header(["financingProvider"]),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    tables = RateTableServer(
        recipe_table_bodies(
            "ConversionRecipeDAC",
            rates={"CurrencyUSD": dict.fromkeys(served, 1.0)},
            deflators={_USA: dict.fromkeys(served, 100.0)},
        ),
        fallback=no_rows,
    )
    return graph, tables.client(base_url=MATERIALISE_BASE_URL)


def _resolved(
    request: ResolveRequest,
    years: range,
    *,
    binder: Binder | None = None,
    rival_in_dollars: bool = False,
) -> Resolution:
    catalogue = ConversionCatalogue(
        recipes={_DAC1: "ConversionRecipeDAC"},
        tables={"ConversionRecipeDAC": _tables()},
        national_currencies={},
        default_base_year=2024,
    )
    graph = FakeGraph(
        nodes={
            _USA: {"label": "United States", "type": "Country"},
            **{dcid: _member_node(dcid) for dcid in _DAC1_MEMBERS},
            _RIVAL: _rival_node(),
        },
        detect={
            words: {"svs": [*_DAC1_MEMBERS, _RIVAL], "cosine_scores": [0.9] * 4}
            for words in ("aid", "net aid", "gross aid")
        },
        resolve={"United States": _USA},
    )
    materialise_graph, materialise_sdmx = _materialise(years, rival_in_dollars=rival_in_dollars)
    with bound_conversion_catalogue(catalogue):
        response = offline_resolve(
            request,
            graph=graph,
            llm=_PickingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
            binder=binder,
        )
    assert isinstance(response, Resolution), response
    return response


def _converted(
    request: ResolveRequest, years: range, *, binder: Binder | None = None
) -> tuple[DefinitePart, str]:
    response = _resolved(request, years, binder=binder)
    part = response.parts[0]
    assert isinstance(part, DefinitePart), part
    assert {p.spec.spec_id for p in response.parts if isinstance(p, DefinitePart)} == {
        part.spec.spec_id
    }
    (unit,) = {
        token.text for token in part.spec.resolved.sentence_plan or () if token.axis == "unit"
    }
    return part, unit


def _asked(time: str, *, words: tuple[str, ...] = ("aid",)) -> ResolveRequest:
    return ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(
                    variable_text=variable,
                    entities=[ParsedEntity(text="United States", role_text="from")],
                    time_text=time,
                    unit_text="constant 2024 US dollars",
                )
                for variable in words
            ]
        )
    )


def _switched_request(fresh: Spec) -> DescribeRequest:
    scope = fresh.resolved.scope_choices
    assert scope is not None
    switch = Entry(
        axis="measure_basis",
        option_id="measure_basis:net",
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{scope.id}:measure_basis"),
    )
    edited = edited_scope(scope.base.identity, [*scope.entries, switch])
    assert isinstance(edited, PartScope)
    return describe_request(edited.compiled.identity)


@pytest.mark.parametrize(
    "door", ["fresh", "described", "candidates", "candidates-merged", "composite"]
)
def test_one_answer_states_one_deflation_basis(monkeypatch: pytest.MonkeyPatch, door: str):
    """Every door's answer in constant prices takes one `UnitConversion.deflation_basis`, which its
    measure-basis labels and byline both read.
    """
    # The bound-unit decision reads the coverage's facets in the graph's unit dcids.
    _cover(monkeypatch, _DAC1_MEMBERS, unit="CurrencyUSD")
    fresh, fresh_unit = _converted(_asked("2016"), range(2016, 2017))
    match door:
        case "fresh":
            part, unit = fresh, fresh_unit
        case "described":
            part, unit = _converted(_switched_request(fresh.spec), range(2016, 2017))
        case "candidates":
            nominated = FixedBinder(elected_reply(0, also_plausible=[1]))
            part, unit = _converted(_asked("2016"), range(2016, 2017), binder=nominated)
        case "candidates-merged":
            nominated = FixedBinder(elected_reply(0, also_plausible=[1]))
            part, unit = _converted(
                _asked("2016", words=("net aid", "gross aid")),
                range(2016, 2017),
                binder=nominated,
            )
            assert [w.code for w in part.warnings] == ["slot_defaulted"]
            netting = next(
                slot
                for slot in part.spec.definition.identity.slots
                if slot.property == "nettingBasis"
            )
            assert isinstance(netting.binding, IdentityBindingSet), netting
        case _:
            part, unit = _converted(_asked("2015-2020"), range(2015, 2021))
            assert _basis_choice(part.spec)[0] == "measure_basis:oecd_headline"
            assert part.spec.resolved.facets["provenance"].ref == _HEADLINE

    conversion = part.spec.resolved.unit_conversion
    assert conversion is not None
    assert conversion.deflation_basis == "donor"
    assert unit == "Constant 2024 US dollars, donor prices"
    if door == "candidates-merged":
        scope = part.spec.resolved.scope_choices
        assert scope is None or all(c.axis != "measure_basis" for c in scope.choices)
        return
    assert _net_label(part.spec).endswith(", donor prices")
    if door == "resubmit":
        assert _net_label(part.spec) == _net_label(fresh.spec)


def test_each_spec_of_a_constant_price_candidate_set_names_its_deflation_basis(
    monkeypatch: pytest.MonkeyPatch,
):
    _cover(monkeypatch, (*_DAC1_MEMBERS, _RIVAL), unit="CurrencyUSD")
    nominated = FixedBinder(elected_reply(0, also_plausible=[1]))

    response = _resolved(_asked("2016"), range(2016, 2017), binder=nominated, rival_in_dollars=True)

    (part,) = response.parts
    assert isinstance(part, CandidatesPart), part
    specs = part.candidates.specs
    assert len(specs) == 2
    for spec in specs:
        conversion = spec.resolved.unit_conversion
        assert conversion is not None
        assert conversion.deflation_basis == "donor"
        (unit,) = [
            token.text for token in spec.resolved.sentence_plan or () if token.axis == "unit"
        ]
        assert unit.endswith(", donor prices"), unit


class _Roleless:
    def __init__(self, facts: Any) -> None:
        self._facts = facts

    def __getattr__(self, name: str) -> Any:
        return getattr(self._facts, name)

    def read_declared_roles(self) -> tuple[str, ...]:
        return ()


@pytest.mark.parametrize(
    ("flag", "code"),
    [
        ({"role_declaration_unverified": True}, ROLE_DECLARATION_UNVERIFIED),
        ({"membership_unverified": True}, MEMBERSHIP_UNVERIFIED),
        ({"open_origin_dcids": ["country/USA"]}, ROLE_SCOPE_DEFAULTED),
    ],
    ids=["role_declaration_unverified", "membership_unverified", "open_origin_defaulted"],
)
def test_candidates_sharing_a_spec_id_offer_the_conversion_of_the_kept_one(
    monkeypatch: pytest.MonkeyPatch, flag: dict[str, Any], code: str
):
    """A second candidate grounding to the survivor's Spec is not assembled, so the answer's
    conversion stays the first one's, whose donor role names the deflation basis. Its reads still
    raise warnings.
    """
    _cover(monkeypatch, _DAC1_MEMBERS, unit="CurrencyUSD")
    ground = candidate_grounding.ground_candidates
    finish = candidate_grounding._finish_candidate
    finished: list[int] = []

    def counted(state: ResolveState, cand_index: int, *args: Any, **kwargs: Any) -> Any:
        finished.append(cand_index)
        return finish(state, cand_index, *args, **kwargs)

    def sharing(state: ResolveState, candidates: list[Any]) -> Any:
        first = candidates[0]
        roleless = {
            dcid: _Roleless(facts) for dcid, facts in (first.mat.member_facts or {}).items()
        }
        twin = dataclasses.replace(
            first,
            mat=dataclasses.replace(first.mat, member_facts=roleless, **flag),
        )
        return ground(state, [*candidates, twin])

    offers: list[tuple[tuple[str, ...], UnitConversion | None, UnitConversion | None]] = []
    stated = pipeline._with_scope_choices

    def captured(result: RegionResult) -> RegionResult:
        assert result.status == "definite", result.status
        bare = result.spec.resolved.model_copy(update={"unit_conversion": None})
        restated = with_unit_conversion(
            result.spec.model_copy(update={"resolved": bare}),
            members=result.served_members,
            plans=result.served_plans,
        )
        offers.append(
            (
                tuple(
                    role
                    for member in result.served_members
                    for role in member.read_declared_roles()
                ),
                result.spec.resolved.unit_conversion,
                restated.resolved.unit_conversion,
            )
        )
        return stated(result)

    monkeypatch.setattr(candidate_collapse, "ground_candidates", sharing)
    monkeypatch.setattr(candidate_grounding, "_finish_candidate", counted)
    monkeypatch.setattr(pipeline, "_with_scope_choices", captured)
    nominated = FixedBinder(elected_reply(0, also_plausible=[1]))

    part, _ = _converted(_asked("2016"), range(2016, 2017), binder=nominated)

    assert finished == [0]
    assert code in {w.code for w in part.warnings}
    ((roles, shown, restated),) = offers
    assert roles == ("financingProvider",)
    assert shown is not None
    assert shown.deflation_basis == "donor"
    assert restated == shown


@pytest.mark.parametrize("cell", ["sector", "donor-only-2016"])
def test_a_convention_settled_part_offers_no_basis_sibling_as_an_alternative_measure(cell: str):
    row = _CELLS[cell]

    spec = _ask(row.variable, time=row.time, recipient=row.recipient)

    for alternative in spec.resolved.alternative_measures or []:
        assert _served_basis_of(alternative.definition.identity) == (
            row.basis.measured_property,
            row.basis.netting,
        )


def _served_basis_of(identity: BaseIdentity) -> tuple[str | None, str | None]:
    assert isinstance(identity.shape, IdentityShapeSchema)
    netting = next(
        (
            slot.binding.ref
            for slot in identity.slots
            if slot.property == "nettingBasis" and isinstance(slot.binding, IdentityBindingValue)
        ),
        None,
    )
    return identity.shape.measured_property, netting


def _switched_scope(identity: BaseIdentity, option_id: str, choice_id: str) -> PartScope:
    entry = Entry(
        axis="measure_basis",
        option_id=option_id,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=choice_id),
    )
    edited = edited_scope(identity, [entry])
    assert isinstance(edited, PartScope), edited
    return edited


def _switch(
    identity: BaseIdentity,
    option_id: str,
    choice_id: str,
    *,
    members: tuple[str, ...] = _ALL_MEMBERS,
) -> Spec:
    edited = _switched_scope(identity, option_id, choice_id)
    return _resolve(describe_request(edited.compiled.identity), "aid", members=members)


@pytest.mark.parametrize(
    ("cell", "option", "switched"),
    [
        pytest.param(
            "donor-only-2019", "measure_basis:net", _NET_DAC1, id="grant-equivalents-to-net"
        ),
        pytest.param(
            "sector",
            "measure_basis:grant_equivalent",
            _Basis("grantEquivalent", None, _CRS),
            id="gross-to-grant-equivalents",
        ),
    ],
)
def test_a_switch_moves_the_basis_and_back_to_the_first_spec_id(
    cell: str, option: str, switched: _Basis
):
    row = _CELLS[cell]
    first = _ask(row.variable, time=row.time, recipient=row.recipient)
    scope = first.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")

    moved = _switch(scope.base.identity, option, choice.id)
    restored = _switch(scope.base.identity, row.option, choice.id)

    assert _served_basis(moved) == switched
    assert _basis_choice(moved)[0] == option
    edited = _switched_scope(scope.base.identity, option, choice.id)
    (switch,) = (c for c in edited.choices if c.axis == "measure_basis")
    assert (switch.active, switch.provenance) == (option, "explicit")
    assert edited.compiled.spec_id == moved.spec_id
    assert edited.base.spec_id == first.spec_id
    assert restored.spec_id == first.spec_id


def test_a_donor_window_crossing_2018_is_counted_on_the_oecd_headline_per_year():
    spec = _ask("aid", time="2015-2020", recipient=False)
    scope = spec.resolved.scope_choices
    assert scope is not None

    assert _basis_choice(spec) == ("measure_basis:oecd_headline", "default", None)
    binding = (spec.definition.identity.facets or {})["provenance"]
    assert binding == IdentityBindingValue(ref=_HEADLINE)
    assert spec.resolved.facets["provenance"].ref == _HEADLINE
    declaration = get_index().composite(_HEADLINE)
    assert declaration is not None
    assert spec.resolved.measure_label == declaration.measure_noun
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [_DAC1]
    assert [(c.role, c.provenance, c.periods) for c in scope.compiled.components] == [
        ("headline_net", _DAC1, [(2015, 2017)]),
        ("headline_ge", _DAC1, [(2018, 2020)]),
    ]
    measures = [
        (c.identity.shape.measured_property, c.identity.requested_window.model_dump())
        for c in scope.compiled.components
        if isinstance(c.identity.shape, IdentityShapeSchema)
    ]
    assert measures == [
        ("amount", {"kind": "range", "start_year": 2015, "end_year": 2017}),
        ("grantEquivalent", {"kind": "range", "start_year": 2018, "end_year": 2020}),
    ]
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")

    net = _switch(scope.base.identity, "measure_basis:net", choice.id)

    assert "provenance" not in (net.definition.identity.facets or {})
    assert _served_basis(net) == _NET_DAC1
    back = _switch(scope.base.identity, "measure_basis:oecd_headline", choice.id)
    assert back.spec_id == spec.spec_id


@pytest.mark.parametrize(
    "mention",
    [SourceMention(ref=_DAC1), SourceMention(text="DAC")],
    ids=["dac1", "dac-collection"],
)
def test_a_donor_window_crossing_2018_from_dac1_is_counted_on_the_headline_it_splices(
    bind_catalogue, mention: SourceMention
):
    bind_catalogue(
        FakeCatalogue(provenances={ref: provenance_row(ref, BASE) for ref in (_DAC1, _DAC2A)})
    )
    part = _resolve_part(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text="aid",
                        entities=[ParsedEntity(text="United States", role_text="from")],
                        time_text="2015-2020",
                        sources=[mention],
                    )
                ]
            )
        ),
        "aid",
    )
    spec = part.spec

    assert "query_qualifier_dropped" not in {warning.code for warning in part.warnings}
    assert _basis_choice(spec) == ("measure_basis:oecd_headline", "default", None)
    assert (spec.definition.identity.facets or {})["provenance"] == IdentityBindingValue(
        ref=_HEADLINE
    )
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [_DAC1]


def test_a_donor_with_no_grant_equivalent_series_keeps_net_flows(monkeypatch):
    _cover(monkeypatch, tuple(m for m in _DAC1_MEMBERS if not m.startswith("GrantEquivalent")))

    spec = _ask("aid", time="2015-2020", recipient=False)

    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    assert (choice.active, choice.rule) == ("measure_basis:net", "served_differs_from_convention")
    (headline,) = (o for o in choice.options if o.option_id == "measure_basis:oecd_headline")
    assert headline.availability.status == "unavailable"
    assert headline.availability.detail["basis"] == "grant_equivalent"
    assert "provenance" not in (spec.definition.identity.facets or {})
    assert _served_basis(spec) == _NET_DAC1
    assert scope.compiled.spec_id == spec.spec_id == scope.base.spec_id


@pytest.mark.parametrize(
    ("donor", "covered"),
    [
        pytest.param("United States", (_USA,), id="country"),
        pytest.param("G7", (_G7,), id="group-total"),
    ],
)
@pytest.mark.parametrize(
    ("carried", "option", "provenance"),
    [
        pytest.param(None, "measure_basis:oecd_headline", "default", id="convention"),
        pytest.param("measure_basis:net", "measure_basis:net", "carried", id="carried-net"),
    ],
)
@pytest.mark.parametrize(
    ("variable", "quantity", "aid_type"),
    [
        pytest.param("share of aid", None, _TOTAL_ODA, id="worded-share"),
        pytest.param("share of bilateral ODA", None, _BILATERAL_ODA, id="planner-payload"),
        # A posted base quoting the measure, or a word of it, leaves it the measure.
        pytest.param(
            "share of bilateral ODA",
            ParsedQuantity(form="share", base="bilateral ODA"),
            _BILATERAL_ODA,
            id="measure-quoted-as-base",
        ),
        pytest.param(
            "share of bilateral ODA",
            ParsedQuantity(form="share", base="ODA"),
            _BILATERAL_ODA,
            id="measure-noun-quoted-as-base",
        ),
        pytest.param(
            "aid in total aid",
            ParsedQuantity(form="share", base="total aid"),
            _TOTAL_ODA,
            id="stated-share-on-a-base",
        ),
        pytest.param(
            "aid in total aid",
            ParsedQuantity(form="share"),
            _TOTAL_ODA,
            id="stated-share",
        ),
    ],
)
def test_a_share_of_a_donor_total_is_counted_on_the_basis_of_the_total(
    monkeypatch: pytest.MonkeyPatch,
    donor: str,
    covered: tuple[str, ...],
    carried: str | None,
    option: str,
    provenance: str,
    variable: str,
    quantity: ParsedQuantity | None,
    aid_type: str,
):
    """A `share_of` whose phrase is the whole variable reads it as the numerator measure, so the
    part's series is a level and no shape is refused for lacking a share.
    """
    _cover(monkeypatch, (*_DAC1_MEMBERS, *_DAC1_BILATERAL), donors=covered)
    entries = (
        [
            Entry(
                axis="measure_basis",
                option_id=carried,
                provenance="carried",
                origin=ChoiceOrigin(choice_id="earlier:measure_basis"),
            )
        ]
        if carried is not None
        else None
    )
    operations = [Operation(verb="share_of", phrase=variable)]

    part = _resolve_part(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=[ParsedEntity(text=donor, role_text="from")],
                        time_text="2015-2023",
                        operations=operations,
                        quantity=quantity,
                    )
                ],
                carried_entries=entries,
            )
        ),
        variable,
        members=(*_ALL_MEMBERS, *_DAC1_BILATERAL),
        llm=_PickingLLM(unstated=True),
    )

    spec = part.spec
    assert _basis_choice(spec)[:2] == (option, provenance)
    assert _served_basis(spec) == _NET_DAC1
    assert [e.ref for e in spec.resolved.entities] == list(covered)
    (served_aid_type,) = (
        s.binding for s in spec.definition.identity.slots if s.property == "dac1AidType"
    )
    assert served_aid_type == IdentityBindingValue(ref=aid_type)
    assert "query_qualifier_dropped" not in {warning.code for warning in part.warnings}
    assert [fact.code for fact in spec_departure_facts(spec, operations=operations)] == [
        "operation_not_applied"
    ]


def test_a_share_of_spanning_a_variable_that_names_its_source_reads_the_measure(
    monkeypatch: pytest.MonkeyPatch, bind_catalogue
):
    """The `share_of` phrase quotes the source's words, which the leg's variable leaves out."""
    bind_catalogue(
        FakeCatalogue(provenances={ref: provenance_row(ref, BASE) for ref in (_DAC1, _DAC2A)})
    )
    _cover(monkeypatch, (*_DAC1_MEMBERS, *_DAC1_BILATERAL), donors=(_USA,))
    variable = "share of bilateral ODA in DAC1"
    operations = [Operation(verb="share_of", phrase=variable)]

    part = _resolve_part(
        ResolveRequest(
            input=ParsedInput(
                parts=[
                    ParsedPart(
                        variable_text=variable,
                        entities=[ParsedEntity(text="United States", role_text="from")],
                        time_text="2015-2023",
                        sources=[SourceMention(text="DAC1")],
                        operations=operations,
                        quantity=ParsedQuantity(form="share"),
                    )
                ]
            )
        ),
        "share of bilateral ODA in",
        members=(*_ALL_MEMBERS, *_DAC1_BILATERAL),
        llm=_PickingLLM(unstated=True),
    )

    spec = part.spec
    assert [source.ref for source in spec.resolved.trace.resolved_sources] == [_DAC1]
    (served_aid_type,) = (
        s.binding for s in spec.definition.identity.slots if s.property == "dac1AidType"
    )
    assert served_aid_type == IdentityBindingValue(ref=_BILATERAL_ODA)


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        pytest.param("latest", "from_2018", id="latest"),
        pytest.param("all", "crossing_2018", id="every-year"),
    ],
)
def test_the_window_class_of_a_window_with_no_years(window, expected):
    assert window_class(window) == expected


def test_a_commitments_edit_moves_the_population_and_flow_type_and_back():
    base = _ask("health aid", time="2019", recipient=True).definition.identity
    bindings = [basis_binding(row) for row in BASIS_MEASURES]
    commitments, gross = (
        basis_binding(next(row for row in BASIS_MEASURES if row.basis == basis))
        for basis in ("commitments", "gross")
    )

    committed = apply_binding(base, commitments, bindings, identity_version="spec1")
    restored = apply_binding(committed, gross, bindings, identity_version="spec1")

    assert isinstance(committed.shape, IdentityShapeSchema)
    assert committed.shape.population_type == "FinancialObligation"
    assert {s.property: s.binding for s in committed.slots}.get("financialObligationType") == (
        IdentityBindingValue(ref="Commitment")
    )
    assert not {"nettingBasis", "financialFlowType"} & {s.property for s in committed.slots}
    assert identity_spec_id(restored) == identity_spec_id(base)


def test_a_stated_basis_the_dataset_does_not_publish_is_reported_as_not_applied():
    spec = _ask(
        "aid", time="2019", recipient=True, message="aid commitments from the US to Kenya in 2019"
    )

    assert _served_basis(spec) == _NET_DAC2A
    scope = spec.resolved.scope_choices
    assert scope is not None
    assert [(d.entry.option_id, d.code, d.cause) for d in scope.dropped_entries] == [
        ("measure_basis:commitments", "stated_choice_not_applied", "basis_not_published")
    ]
    assert _basis_choice(spec) == ("measure_basis:net", "default", None)


_CRS_GROSS_AND_NET = _CRS_MEMBERS[:4]
_CRS_GRANT_EQUIVALENTS = _CRS_MEMBERS[4:]


def _flows(spec: Spec) -> object:
    (flow,) = (s for s in spec.definition.identity.slots if s.property == "crsTypeOfFlow")
    return flow.binding


def test_a_part_served_on_grant_equivalents_unelected_binds_what_a_switch_binds():
    """The convention for health is gross disbursements, so serving grant equivalents must read
    flows 10 and 60, as a switch does, or switching back and forth changes the spec_id.
    """
    first = _ask("health aid", time="2019", recipient=True, members=_CRS_GRANT_EQUIVALENTS)
    described = _resolve(describe_request(first.definition.identity), "aid", members=_CRS_MEMBERS)
    rules = []
    for spec in (first, described):
        scope = spec.resolved.scope_choices
        assert scope is not None
        (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
        rules.append((choice.active, choice.provenance, choice.rule))
    assert (
        rules
        == [("measure_basis:grant_equivalent", "default", "served_differs_from_convention")] * 2
    )
    assert _flows(first) == IdentityBindingSet(refs=["CRSTypeOfFlow10", "CRSTypeOfFlow60"])

    ids = []
    identity = first.definition.identity
    for option in ("measure_basis:gross", "measure_basis:grant_equivalent") * 2:
        edited = _switched_scope(identity, option, choice.id)
        (switched,) = (c for c in edited.choices if c.axis == "measure_basis")
        assert switched.rule == "measure_basis_convention"
        spec = _switch(identity, option, choice.id, members=_CRS_MEMBERS)
        assert spec.spec_id == edited.compiled.spec_id
        ids.append(spec.spec_id)
        identity = spec.definition.identity

    assert ids[1] == ids[3] == first.spec_id
    assert ids[0] == ids[2] != first.spec_id


def test_a_stated_basis_the_pool_cannot_serve_is_reported_and_not_stated_as_served():
    spec = _ask(
        "health aid",
        time="2019",
        recipient=True,
        message="grant equivalent health aid from the US to Kenya in 2019",
        members=_CRS_GROSS_AND_NET,
    )

    assert _served_basis(spec) == _GROSS_CRS
    assert _basis_choice(spec) == ("measure_basis:gross", "default", None)
    scope = spec.resolved.scope_choices
    assert scope is not None
    assert [(d.entry.option_id, d.code, d.cause) for d in scope.dropped_entries] == [
        ("measure_basis:grant_equivalent", "stated_choice_not_applied", "not_served")
    ]


@pytest.mark.parametrize(
    ("window", "entries", "expected"),
    [
        pytest.param(2019, [], "served_differs_from_convention", id="net-after-2018"),
        pytest.param(2015, [], None, id="net-before-2018"),
        pytest.param(
            2019,
            [
                Entry(
                    axis="measure_basis",
                    option_id="measure_basis:net",
                    provenance="explicit",
                    origin=ChoiceOrigin(choice_id="earlier:measure_basis"),
                )
            ],
            None,
            id="net-asked-for",
        ),
    ],
)
def test_an_identity_reads_the_basis_rule_its_search_recorded(
    window: int, entries: list[Entry], expected: str | None
):
    """A merge or resubmit runs no binder, so the rule is read from the identity."""
    identity = _net_identity("Nominal", None).model_copy(
        update={
            "requested_window": IdentityWindowRange(start_year=window, end_year=window),
        }
    )

    record = identity_basis_record(identity, get_index(), entries)

    assert (None if record is None else (record.rule, record.active)) == (
        None if expected is None else (expected, "measure_basis:net")
    )


@pytest.mark.parametrize(
    "datasets",
    [
        pytest.param(("provenance/OECDDAC1",), id="dac1"),
        pytest.param(("provenance/ONEOECDHeadlineODA",), id="headline-composite"),
    ],
)
def test_a_donor_window_crossing_2018_reads_the_headline_from_dac1_or_its_composite(datasets):
    row = applicable_convention("donor_only", "crossing_2018", datasets)

    assert row is not None
    assert (row.basis, row.dataset) == ("oecd_headline", "provenance/OECDDAC1")


_WINDOWS: dict[str, IdentityWindow] = {
    "from-2018": IdentityWindowRange(start_year=2021, end_year=2025),
    "open-end-from-2018": IdentityWindowRange(start_year=2018, end_year=None),
    "latest": IdentityWindowLatest(),
    "before-2018": IdentityWindowRange(start_year=2010, end_year=2017),
    "open-start-before-2018": IdentityWindowRange(start_year=None, end_year=2017),
    "crossing-2018": IdentityWindowRange(start_year=2000, end_year=2025),
    "open-start-crossing-2018": IdentityWindowRange(start_year=None, end_year=2025),
    "open-end-crossing-2018": IdentityWindowRange(start_year=2010, end_year=None),
    "all": IdentityWindowAll(),
}
_HEADLINE_HELD_AS = {
    "from-2018": "measure_basis:grant_equivalent",
    "open-end-from-2018": "measure_basis:grant_equivalent",
    "latest": "measure_basis:grant_equivalent",
    "before-2018": "measure_basis:net",
    "open-start-before-2018": "measure_basis:net",
}


def _stored(identity: BaseIdentity) -> PartScope:
    coverage = search_core.get_coverage_service().snapshot()
    scope = read_stored_scope(identity, identity_version="spec1", coverage=coverage).compile()
    assert isinstance(scope, PartScope), scope
    return scope


@pytest.mark.parametrize("window", list(_WINDOWS))
@pytest.mark.parametrize(
    ("cell", "headline"),
    [("donor-only-2010-2024", True), ("recipient-all-sectors", False), ("sector", False)],
    ids=["donor-only", "recipient-all-sectors", "sector"],
)
def test_a_part_lists_the_basis_it_holds_over_every_window(cell: str, headline: bool, window: str):
    row = _CELLS[cell]
    asked = _ask(row.variable, time=row.time, recipient=row.recipient).resolved.scope_choices
    assert asked is not None
    (offered,) = (c for c in asked.choices if c.axis == "measure_basis")
    assert ("measure_basis:oecd_headline" in {o.option_id for o in offered.options}) is headline
    bindings = [option.binding for option in offered.options]

    for option in offered.options:
        if option.availability.status != "available":
            continue
        held = apply_binding(
            asked.base.identity, option.binding, bindings, identity_version="spec1"
        )
        held = held.model_copy(update={"requested_window": _WINDOWS[window]})

        scope = _stored(held)

        (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
        listed = {o.option_id: o for o in choice.options}
        expected = option.option_id
        if expected == "measure_basis:oecd_headline":
            expected = _HEADLINE_HELD_AS.get(window, expected)
        assert choice.active == expected
        assert listed[choice.active].availability.status == "available"
        assert len({o.label for o in choice.options}) == len(choice.options) == len(listed)
        assert scope.compiled.spec_id == identity_spec_id(held)


def test_the_headline_of_recent_years_is_counted_on_grant_equivalents():
    crossing = _ask("aid", time="2000-2025", recipient=False).resolved.scope_choices
    fresh = _ask("aid", time="2021-2025", recipient=False).resolved.scope_choices
    assert crossing is not None and fresh is not None
    cut = crossing.base.identity.model_copy(
        update={"requested_window": fresh.base.identity.requested_window}
    )

    scope = _stored(cut)

    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    (asked,) = (c for c in fresh.choices if c.axis == "measure_basis")
    assert (choice.active, choice.rule) == (asked.active, asked.rule)
    assert choice.active == "measure_basis:grant_equivalent"
    assert [(o.option_id, o.label, o.availability) for o in choice.options] == [
        (o.option_id, o.label, o.availability)
        for o in _stored(fresh.base.identity).choices[0].options
    ]
    assert (scope.compiled.identity.facets or {})["provenance"].ref == _HEADLINE
    net = _switch(cut, "measure_basis:net", choice.id)
    assert "provenance" not in (net.definition.identity.facets or {})
    assert _served_basis(net) == _NET_DAC1


def test_an_excluded_source_withholds_the_headline_of_recent_years():
    base = _ask("aid", time="2000-2025", recipient=False).resolved.scope_choices
    assert base is not None
    for name, window in _WINDOWS.items():
        cut = base.base.identity.model_copy(update={"requested_window": window})
        facts = scope_facts(cut, excluded={_DAC1})
        table = basis_rule(cut, None, facts)
        assert table is not None
        held = table.option(table.held)
        assert held is not None and held.availability.code == "source_excluded", name
