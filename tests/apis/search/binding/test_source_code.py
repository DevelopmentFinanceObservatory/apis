"""Test a part's publisher series code (`ParsedPart.source_code`): its StatVars replace
recall's embedding resolve, the open roles choose among them, and a code Search cannot serve
alone refuses with a typed no_data reason.

The codes and StatVars are the fixture code index's: DT.TDS.DEGG.CD names the World Bank
IDS general-government debt service aggregate and its by-creditor twin."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.search.binding.bind import (
    CandidateMenu,
    ShapeRating,
    _UniversalBindOutput,
)
from dfo_apis.search.binding.binders.base import Binder, BindRequest, BindResult
from dfo_apis.search.binding.binders.code_pinned import binds_on_code, code_pinned_bind
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.binding.binders.jev import (
    assemble as jev_assemble,
)
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.binding.source_code import (
    SeriesCodeMembers,
    SourceCodeRefusal,
    compile_part_code,
    not_held,
    stands_for_code,
    without_code_words,
)
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.series.facts import read_five_tuple
from dfo_apis.search.families.shape import role_class
from dfo_apis.search.families.values.bound_values import (
    on_ratio_class,
    served_members,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_families import (
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    bind_member_values,
    ratio_twins_of,
    shape_ratio_twins,
)
from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    RawTextInput,
    ResolveRequest,
    ResubmitIdentityEntry,
    SourceMention,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
)
from dfo_apis.search.reading.interpretation import Interpretation
from dfo_apis.search.reading.matches.qualifier_match import QualifierTie
from dfo_apis.search.reading.matches.quantity import (
    NamedDenominator,
    check_denominator,
)
from dfo_apis.search.retrieval.graph_reads import interpret
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.materialise.results import NoDataDraft
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.config import SEARCH_MAX_CODE_PARTS, settings
from dfo_apis.search.scope.sources import SourceReference, SourceScope
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.description.words.world_bank import WDI_PROVENANCE, WORLD_BANK_PROVENANCE
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model import shared as code_index_shared
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    IndexStamp,
    NationalCurrency,
    SourceCodeRow,
    StatVarRow,
)
from dfo_data_tools.indexes.code_index.views.ratio_twins import ratio_twins
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CatalogueSnapshot,
    DatasetRef,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import admit_facets
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from search.engine import fanout
from search.engine.core import resolve_async
from search.engine.entry import parsed as parsed_entry
from search.engine.region import phase_place_materialise, phase_rank_bind, pipeline
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_roles import PlaceAssignment
from search.engine.region.state import ResolveState
from search.engine.spec_build import build_shape_model
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._binders import FakeAsk, RatingBinder
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._reading import entity, target
from tests.apis.search.support._replies import NO_RATING
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    restrictive_catalogue,
)
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_IDS = "provenance/WorldBankInternationalDebtStatistics"
_CRS = "provenance/OECDCreditorReportingSystem"
_DEGG = "DT.TDS.DEGG.CD"
_AGGREGATE = "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_Nominal"
_BY_CREDITOR = "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeGG_ByCreditor_Nominal"
# DT.TDS.DECT.CD's StatVars: total debt service over every debtor, which a DT.TDS.DEGG.CD
# identity leaving the debtor type open would elect.
_TOTAL = "Amount_FinancialFlow_ServicingPayment_Nominal"
_TOTAL_BY_CREDITOR = "Amount_FinancialFlow_ServicingPayment_ByCreditor_Nominal"
# The one StatVar IDS files under both DT.NFL.MIDA.CD and DT.NFL.IMFC.CD.
_NET_FLOW = (
    "Amount_FinancialFlow_Net_Disbursement_PrincipalRepayment_DebtInstrument_"
    "IDSConcessional_Nominal"
)
_CONCESSIONAL_NET = {
    "financialFlowType": "Disbursement",
    "financingResource": "DebtInstrument",
    "idsConcessionality": "IDSConcessional",
    "netOf": "PrincipalRepayment",
    "nettingBasis": "Net",
}
_KEN = "country/KEN"
_BRA = "country/BRA"
_GHA = "country/GHA"
_CHN = "country/CHN"
_YEARS = [2020, 2021, 2022]
_GG = {
    "financialFlowType": "ServicingPayment",
    "idsDebtorType": "IDSDebtorTypeGG",
}
_ALL_DEBTORS = {"financialFlowType": "ServicingPayment"}
# DT.TDS.DECB.CD's aggregate, the central bank's debt service beside the general government's.
_CENTRAL_BANK = "Amount_FinancialFlow_ServicingPayment_IDSDebtorTypeCB_Nominal"
_CB = {"financialFlowType": "ServicingPayment", "idsDebtorType": "IDSDebtorTypeCB"}
# Two debtor types, each with its own code, so a mint serves a StatVar of each.
_TWO_DEBTOR_TYPES = {**_ALL_DEBTORS, "idsDebtorType": ["IDSDebtorTypeGG", "IDSDebtorTypeCB"]}
# DT.DOD.DPPG.CD's StatVars: the public or publicly guaranteed debt stock and its by-creditor
# twin. DT.DOD.VPPG.CD's variable-rate PPG stock declares the interest rate variability
# beside them, so a PPG stock identity leaves that slot open, and its family holds the
# variable-rate stock while the mint serves the aggregate, which dominates it, alone.
_DPPG = "DT.DOD.DPPG.CD"
_PPG_STOCK = "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_Nominal"
_PPG_STOCK_BY_CREDITOR = (
    "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_ByCreditor_Nominal"
)
_VARIABLE_PPG_STOCK = (
    "Amount_FinancialPosition_AmountOutstanding_VariableInterestRate_PublicOrPubliclyGuaranteed_"
    "Nominal"
)
_PPG = {
    "financialPositionType": "AmountOutstanding",
    "guaranteeStatus": "PublicOrPubliclyGuaranteed",
}
# DT.CUR.USDL.ZS's StatVars: the US-dollar share of the PPG stock and its by-creditor twin,
# which divides by the by-creditor PPG stock, so the two differ in their denominators too.
_USDL = "DT.CUR.USDL.ZS"
_USD_SHARE = (
    "Amount_FinancialPosition_AmountOutstanding_CurrencyUSD_AsAFractionOf_"
    "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_Nominal"
)
_USD_SHARE_BY_CREDITOR = (
    "Amount_FinancialPosition_AmountOutstanding_CurrencyUSD_ByCreditor_AsAFractionOf_"
    "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_ByCreditor_Nominal"
)
_USD = {"currencyOfDenomination": "CurrencyUSD", "financialPositionType": "AmountOutstanding"}


def _arcs(
    name: str,
    roles: list[str],
    constraints: dict[str, str],
    code: str,
    population: str = "FinancialFlow",
    denominator: str | None = None,
) -> dict:
    """A StatVar's arcs: a ratio of the stock `denominator` when it names one, else a
    nominal amount."""
    return {
        "name": {"nodes": [{"value": name}]},
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": population}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        **(
            {"measurementDenominator": {"nodes": [{"dcid": denominator}]}}
            if denominator
            else {"measurementQualifier": {"nodes": [{"dcid": "Nominal"}]}}
        ),
        "constraintProperties": {"nodes": [{"dcid": p} for p in constraints]},
        "sourceIndicatorCode": {"nodes": [{"value": code}]},
        "observationProperties": {"nodes": [{"dcid": r} for r in roles]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in constraints.items()},
    }


_RECIPIENT = ["financingRecipient"]
_PROVIDER_RECIPIENT = ["financingProvider", "financingRecipient"]


def _graph(
    recalled: Sequence[str] = (),
    unobserved: Collection[str] = (),
    nodes: Mapping[str, dict] | None = None,
) -> FakeGraph:
    """A graph whose embedding resolve recalls `recalled` for "debt service", so only a code
    supplies candidates when it recalls nothing, that holds no observations of
    `unobserved`, and that holds `nodes` over its own. It holds DT.TDS.DECT.CD's StatVars beside
    DT.TDS.DEGG.CD's, so an identity that leaves the code's shared values open elects the
    total over every debtor, and DT.DOD.DPPG.CD's debt stocks."""
    facet = {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}
    return FakeGraph(
        nodes={
            _AGGREGATE: {
                "label": "GG debt service",
                "arcs": _arcs("GG debt service", _RECIPIENT, _GG, _DEGG),
            },
            _BY_CREDITOR: {
                "label": "GG debt service by creditor",
                "arcs": _arcs("GG debt service by creditor", _PROVIDER_RECIPIENT, _GG, _DEGG),
            },
            _TOTAL: {
                "label": "Debt service",
                "arcs": _arcs("Debt service", _RECIPIENT, _ALL_DEBTORS, "DT.TDS.DECT.CD"),
            },
            _TOTAL_BY_CREDITOR: {
                "label": "Debt service by creditor",
                "arcs": _arcs(
                    "Debt service by creditor", _PROVIDER_RECIPIENT, _ALL_DEBTORS, "DT.TDS.DECT.CD"
                ),
            },
            _CENTRAL_BANK: {
                "label": "Central bank debt service",
                "arcs": _arcs("Central bank debt service", _RECIPIENT, _CB, "DT.TDS.DECB.CD"),
            },
            _PPG_STOCK: {
                "label": "PPG debt stock",
                "arcs": _arcs("PPG debt stock", _RECIPIENT, _PPG, _DPPG, "FinancialPosition"),
            },
            _PPG_STOCK_BY_CREDITOR: {
                "label": "PPG debt stock by creditor",
                "arcs": _arcs(
                    "PPG debt stock by creditor",
                    _PROVIDER_RECIPIENT,
                    _PPG,
                    _DPPG,
                    "FinancialPosition",
                ),
            },
            _VARIABLE_PPG_STOCK: {
                "label": "Variable-rate PPG debt stock",
                "arcs": _arcs(
                    "Variable-rate PPG debt stock",
                    _RECIPIENT,
                    {**_PPG, "interestRateVariability": "VariableInterestRate"},
                    "DT.DOD.VPPG.CD",
                    "FinancialPosition",
                ),
            },
            _USD_SHARE: {
                "label": "US dollar share of PPG debt",
                "arcs": _arcs(
                    "US dollar share of PPG debt",
                    _RECIPIENT,
                    _USD,
                    _USDL,
                    "FinancialPosition",
                    denominator=_PPG_STOCK,
                ),
            },
            _USD_SHARE_BY_CREDITOR: {
                "label": "US dollar share of PPG debt by creditor",
                "arcs": _arcs(
                    "US dollar share of PPG debt by creditor",
                    _PROVIDER_RECIPIENT,
                    _USD,
                    _USDL,
                    "FinancialPosition",
                    denominator=_PPG_STOCK_BY_CREDITOR,
                ),
            },
            _NET_FLOW: {
                "label": "Concessional net flows",
                "arcs": _arcs(
                    "Concessional net flows",
                    _PROVIDER_RECIPIENT,
                    _CONCESSIONAL_NET,
                    "DT.NFL.MIDA.CD",
                ),
            },
            _KEN: {"label": "Kenya", "type": "Country"},
            _BRA: {"label": "Brazil", "type": "Country"},
            _GHA: {"label": "Ghana", "type": "Country"},
            _CHN: {"label": "China", "type": "Country"},
            **(nodes or {}),
        },
        obs={f"{sv}|{_KEN}": [facet] for sv in _ROLE_NAMES if sv not in unobserved},
        detect={"debt service": {"svs": list(recalled)}} if recalled else {},
        resolve={"Kenya": _KEN, "Brazil": _BRA, "Ghana": _GHA, "China": _CHN},
    )


_COVERAGE_ROWS = [
    (_AGGREGATE, "f_agg", "", _KEN, _YEARS),
    (_BY_CREDITOR, "f_cr", "country/CHN", _KEN, _YEARS),
    (_TOTAL, "f_tot", "", _KEN, _YEARS),
    (_TOTAL_BY_CREDITOR, "f_tot_cr", "country/CHN", _KEN, _YEARS),
    (_NET_FLOW, "f_net", "country/CHN", _KEN, _YEARS),
    (_CENTRAL_BANK, "f_cb", "", _KEN, _YEARS),
    (_PPG_STOCK, "f_ppg", "", _KEN, _YEARS),
    (_PPG_STOCK_BY_CREDITOR, "f_ppg_cr", "country/CHN", _KEN, _YEARS),
    (_VARIABLE_PPG_STOCK, "f_vppg", "", _KEN, _YEARS),
    (_USD_SHARE, "f_usd", "", _KEN, _YEARS),
    (_USD_SHARE_BY_CREDITOR, "f_usd_cr", "country/CHN", _KEN, _YEARS),
]
_ROLE_NAMES = {
    _AGGREGATE: RoleNames(donor=None, recipient="financingRecipient"),
    _BY_CREDITOR: RoleNames(donor="financingProvider", recipient="financingRecipient"),
    _TOTAL: RoleNames(donor=None, recipient="financingRecipient"),
    _TOTAL_BY_CREDITOR: RoleNames(donor="financingProvider", recipient="financingRecipient"),
    _NET_FLOW: RoleNames(donor="financingProvider", recipient="financingRecipient"),
    _CENTRAL_BANK: RoleNames(donor=None, recipient="financingRecipient"),
    _PPG_STOCK: RoleNames(donor=None, recipient="financingRecipient"),
    _PPG_STOCK_BY_CREDITOR: RoleNames(donor="financingProvider", recipient="financingRecipient"),
    _VARIABLE_PPG_STOCK: RoleNames(donor=None, recipient="financingRecipient"),
    _USD_SHARE: RoleNames(donor=None, recipient="financingRecipient"),
    _USD_SHARE_BY_CREDITOR: RoleNames(donor="financingProvider", recipient="financingRecipient"),
}


def _coverage():
    """Coverage holding `_COVERAGE_ROWS` under IDS, as the graph holds them."""
    metadata = {
        facet_id: FacetMetadata(provenance_id=_IDS, observation_period="P1Y")
        for _, facet_id, *_ in _COVERAGE_ROWS
    }
    return FakeCoverageService(
        build_coverage_index(_COVERAGE_ROWS, role_names=_ROLE_NAMES, facet_metadata=metadata)
    ).snapshot()


def _respond(
    part: ParsedPart | RawTextInput | DatasetResubmitInput,
    monkeypatch: pytest.MonkeyPatch,
    llm: _BindLLM | None = None,
    *,
    recalled: Sequence[str] = (),
    read: str = _IDS,
    binder: Binder | None = None,
    unobserved: Collection[str] = (),
    walked: bool = False,
    nodes: Mapping[str, dict] | None = None,
):
    """The response to `part` through the parsed door, to a query through the raw-text
    door, or to a posted identity through the resubmit door, over a graph recalling
    `recalled` and coverage holding the observations of every StatVar but `unobserved` under
    the provenance `read`, IDS as the graph holds them, bound by `binder`, the configured
    one by default. The resubmit door walks the mint's members over the graph, and so does
    any door when `walked` is set, as the deployed app does. The graph holds `nodes` beside
    its own."""
    rows = [row for row in _COVERAGE_ROWS if row[0] not in unobserved]
    metadata = {
        facet_id: FacetMetadata(provenance_id=read, observation_period="P1Y")
        for _, facet_id, *_ in rows
    }
    patch_coverage(monkeypatch, rows, role_names=_ROLE_NAMES, facet_metadata=metadata)
    graph = _graph(recalled, unobserved, nodes)
    return asyncio.run(
        resolve_async(
            ResolveRequest(
                input=part
                if isinstance(part, RawTextInput | DatasetResubmitInput)
                else ParsedInput(parts=[part])
            ),
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or _BindLLM(),
            sdmx=FakeSdmxClient(observations={}),
            materialise_graph=member_walk_reader(graph)
            if walked or isinstance(part, DatasetResubmitInput)
            else None,
            binder=binder,
        )
    )


def _answer(
    part: ParsedPart | RawTextInput | DatasetResubmitInput,
    monkeypatch: pytest.MonkeyPatch,
    llm: _BindLLM | None = None,
    *,
    recalled: Sequence[str] = (),
    read: str = _IDS,
    binder: Binder | None = None,
    unobserved: Collection[str] = (),
    walked: bool = False,
    nodes: Mapping[str, dict] | None = None,
):
    """The one part answer of `_respond`."""
    (answer,) = _respond(
        part,
        monkeypatch,
        llm,
        recalled=recalled,
        read=read,
        binder=binder,
        unobserved=unobserved,
        walked=walked,
        nodes=nodes,
    ).parts
    return answer


def _minted_members(spec) -> set[str]:
    """The StatVars the Datasets mint resolves `spec`'s identity to over the fixture index,
    as the orchestrator's fetch by its spec_id reads them."""
    identity = spec.definition.identity.model_dump(mode="json", exclude_none=True)
    resolved = resolve_definition_members(
        identity,
        spec_id=spec.spec_id,
        graph=FakeMintGraphReader(arcs={}),
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    return {shape.stat_var.removeprefix("dcid:") for shape in resolved.shapes}


class _BindLLM:
    """Elects shape 0 with `bindings`, standing in for the bind model, or asks with `ask`.
    It records each bind prompt."""

    def __init__(
        self,
        ask: str | None = None,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> None:
        self.ask = ask
        self.bindings = list(bindings)
        self.prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        self.prompts.append(prompt)
        return _UniversalBindOutput(
            chosen_shape_index=0,
            bindings=self.bindings,
            ask=self.ask,
            measuring=[ShapeRating(index=0, rating=1.0)],
        ), None


class _ExtractLLM(_BindLLM):
    """Reads the measure `variable`, with the publisher code `code` when given, and the place
    `place` from a raw-text query, then binds as `_BindLLM` does."""

    def __init__(self, variable: str, place: str, *, code: str | None = None) -> None:
        super().__init__()
        part = {"measure": variable} if code is None else {"measure": variable, "code": code}
        self.reading = Target.model_validate(target(measures=[part], entities=[entity(place)]))

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return self.reading, None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


_STAMP = IndexStamp(
    graph_endpoint="https://fake.example",
    code_counts={},
    statvar_shape_counts={},
    content_hash="",
)


def _index(rows: list[SourceCodeRow]) -> CodeIndex:
    return CodeIndex(stamp=_STAMP, declarations=(), codes=(), statvars=(), source_codes=rows)


_ROLES = {
    frozenset(): ["financingRecipient"],
    frozenset({"origin"}): ["financingProvider", "financingRecipient"],
}


@pytest.mark.parametrize("open_axes", list(_ROLES), ids=["aggregate", "by-creditor"])
def test_a_codes_statvars_are_the_recall_and_the_open_role_elects_among_them(open_axes):
    members = compile_part_code(_DEGG, scope=None, index=get_index())
    assert members == SeriesCodeMembers(
        code=_DEGG, provenance=_IDS, dcids=tuple(sorted((_AGGREGATE, _BY_CREDITOR)))
    )
    graph = _graph()

    result = asyncio.run(
        resolve_variable(
            "debt service",
            entities=["Kenya"],
            date_request=None,
            detect_query="debt service",
            role_query="debt service",
            open_axes=open_axes,
            source_code=members,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=_coverage(),
        )
    )

    assert result.status == "definite", result.no_data_reason
    (member,) = result.served_members
    assert [n["dcid"] for n in member.arcs["observationProperties"]["nodes"]] == _ROLES[open_axes]


@pytest.mark.parametrize(
    ("source_code", "open_roles", "reason", "roles"),
    [
        (_DEGG, None, None, _ROLES[frozenset()]),
        ("dt.tds.degg.cd ", ["creditor"], None, _ROLES[frozenset({"origin"})]),
        (None, None, "variable_not_resolved", None),
        ("NGDP", None, "source_code_not_held", None),
        ("DT.NFL.MIDA.CD", None, "source_code_shares_variable", None),
    ],
    ids=["aggregate", "by-creditor", "no-code", "not-held", "shares-variable"],
)
def test_the_parsed_door_answers_a_code_from_its_statvars(
    source_code, open_roles, reason, roles, monkeypatch
):
    part = ParsedPart(
        variable_text="debt service",
        entities=[ParsedEntity(text="Kenya")],
        source_code=source_code,
        open_roles=open_roles,
    )

    answer = _answer(part, monkeypatch)

    if reason is None:
        assert answer.status == "definite", answer
        assert answer.restatement.source_code == _DEGG
        assert answer.spec.definition.identity.open_roles == (["origin"] if open_roles else None)
        assert _minted_members(answer.spec) == {_BY_CREDITOR if open_roles else _AGGREGATE}
        return
    assert answer.no_data.reason == reason
    assert answer.no_data.category == "unresolved"
    if source_code is not None:
        assert answer.no_data.source_terms == [source_code]


@pytest.mark.parametrize(
    ("query", "variable", "place", "code"),
    [
        ("NY.GDP.MKTP.KD for Brazil", "NY.GDP.MKTP.KD", "Brazil", "NY.GDP.MKTP.KD"),
        ("SH.DYN.NMRT for Ghana", "SH.DYN.NMRT", "Ghana", "SH.DYN.NMRT"),
        ("neonatal mortality in Ghana, sh.dyn.nmrt", "neonatal mortality", "Ghana", "SH.DYN.NMRT"),
        ("DT.TDS.DEGG.CD for Kenya", _DEGG, "Kenya", None),
    ],
    ids=["unheld-gdp", "unheld-neonatal", "unheld-beside-words", "held"],
)
def test_the_raw_text_door_refuses_a_code_shaped_token_the_index_does_not_hold(
    query, variable, place, code, monkeypatch
):
    """A query whose reader posts a World Bank code the index does not hold refuses naming
    it, where the rest of the phrase would otherwise answer without it. A held code still
    answers."""
    llm = _ExtractLLM(variable, place, code=code or _DEGG)
    answer = _answer(RawTextInput(query=query), monkeypatch, llm)

    if code is None:
        assert answer.status == "definite", answer
        assert answer.restatement.source_code == _DEGG
        return
    assert (answer.no_data.reason, answer.no_data.source_terms) == ("source_code_not_held", [code])
    assert code in answer.no_data.message


def _mentioned(values: dict[str, str | list[str]]) -> list[SlotBindingDraft]:
    """The bind model's drafts naming `values`: a value for a string, a set for a list."""
    return [
        SlotBindingDraft(
            axis="how",
            property_dcid=prop,
            kind="set" if isinstance(value, list) else "value",
            value_dcids=value if isinstance(value, list) else [value],
            evidence="mentioned",
        )
        for prop, value in values.items()
    ]


@pytest.mark.parametrize(
    ("source_code", "recalled", "bound", "open_roles", "exact", "unread"),
    [
        (_DEGG, (), {}, None, {_DEGG: True}, ()),
        (None, (_AGGREGATE, _BY_CREDITOR), _GG, None, {_DEGG: True}, ()),
        (None, (_AGGREGATE, _TOTAL), _ALL_DEBTORS, None, {"DT.TDS.DECT.CD": True}, ()),
        (_DPPG, (), {}, None, {_DPPG: True}, ("service",)),
        (
            None,
            (_AGGREGATE, _CENTRAL_BANK),
            _TWO_DEBTOR_TYPES,
            None,
            {_DEGG: False, "DT.TDS.DECB.CD": False},
            (),
        ),
        (
            None,
            (_NET_FLOW,),
            _CONCESSIONAL_NET,
            ["creditor"],
            {"DT.NFL.IMFC.CD": False, "DT.NFL.MIDA.CD": False},
            ("service",),
        ),
    ],
    ids=[
        "code-search",
        "one-unshared-code",
        "total-over-every-debtor",
        "family-wider-than-the-served-members",
        "served-across-two-codes",
        "shared-variable",
    ],
)
def test_a_served_code_is_exact_where_a_search_for_it_accepts_the_spec(
    source_code, recalled, bound, open_roles, exact, unread, monkeypatch, bind_catalogue
):
    """A Spec lists the codes of the StatVars it serves, and marks one exact only where a
    part naming that code answers with the same Spec: the members a Datasets mint of its
    identity serves sit within the code's StatVars, and no other code names them. The total
    over every debtor, found by its words, leaves the debtor type open, and its total
    dominates each debtor type's series, so the mint serves DT.TDS.DECT.CD's StatVar alone.
    DT.DOD.DPPG.CD's family holds a variable-rate PPG stock outside the code, which its
    aggregate dominates, so the code part answers. Two debtor types, each its own code,
    serve a StatVar of each, so neither code is exact. Neither the PPG debt stock nor the
    concessional net flows state "service", as the binder rates them, so those parts refuse
    on it and the Spec each flags lists its codes alike."""
    # The catalogue holds the PPG stock family, as the deployed one does, so a PPG stock
    # shape declares every slot of its family and its identity leaves the variable rate open.
    stocks = (_PPG_STOCK, _PPG_STOCK_BY_CREDITOR, _VARIABLE_PPG_STOCK)
    held = {dcid: _graph().node_arcs(dcid) for dcid in stocks}
    bind_catalogue(FakeCatalogue(arcs=build_arc_tables(dfo={}, base=held, schema={})))
    part = ParsedPart(
        variable_text="debt service",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        source_code=source_code,
        open_roles=open_roles,
    )

    answer = _answer(
        part,
        monkeypatch,
        _BindLLM(bindings=_mentioned(bound)),
        recalled=recalled,
        binder=RatingBinder(GeminiBinder(), {"debt": 0.0, "service": 0.0}),
    )

    if unread:
        assert answer.no_data.reason == "qualifier_not_bound"
        assert [(q.text, q.disposition, q.evidence) for q in answer.no_data.unbound_qualifiers] == [
            (word, "no_vocabulary", "uncovered") for word in unread
        ]
        spec = answer.no_data.flagged_match
    else:
        assert answer.status == "definite", answer
        spec = answer.spec
    assert served_members(spec.definition.identity) == _minted_members(spec)
    resolved = spec.resolved
    assert resolved.facets["provenance"].ref == _IDS
    assert {(c.provenance, c.code): c.exact for c in resolved.stat_vars.source_codes} == {
        (_IDS, code): flag for code, flag in exact.items()
    }
    wire = spec.model_dump(mode="json", exclude_none=True)["resolved"]["stat_vars"]
    assert ["exact" in entry for entry in wire["source_codes"]] == list(exact.values())


def test_a_code_part_never_answers_from_another_provenance(monkeypatch):
    """A code part reads only the provenance that files its code, so the code's StatVars
    observed under another provenance alone give it no data."""
    part = ParsedPart(
        variable_text="debt service", entities=[ParsedEntity(text="Kenya")], source_code=_DEGG
    )
    answer = _answer(part, monkeypatch, read="dc/base/OtherSource")

    assert answer.status == "no_data", answer
    assert answer.no_data.reason == "no_observations"


@pytest.mark.parametrize(
    ("refs", "refused"),
    [([_IDS], False), ([], True)],
    ids=["binds-the-codes-provenance", "binds-no-ref"],
)
def test_a_spec_whose_provenance_binding_holds_no_ref_is_not_within_the_code(
    refs, refused, monkeypatch
):
    monkeypatch.setattr(pipeline, "elects_within", lambda _identity, _dcids: True)
    binding = IdentityBindingSet.model_construct(state="set", refs=refs)
    spec = SimpleNamespace(
        spec_id="spec",
        definition=SimpleNamespace(identity=SimpleNamespace(facets={"provenance": binding})),
    )
    code = SeriesCodeMembers(code=_DEGG, provenance=_IDS, dcids=("sv/a",))
    refusal = object()
    state = SimpleNamespace(
        source_code=code, no_data=lambda reason, llm_usage=None: (refusal, reason)
    )
    result = SimpleNamespace(specs=[spec], llm_usage=None)

    assert (
        pipeline._within_source_code(cast(Any, result), cast(Any, state)) is not result
    ) is refused


@pytest.mark.parametrize(
    ("source_code", "recalled", "bound", "served", "exact"),
    [
        (_DEGG, (), {}, (_AGGREGATE,), True),
        (_DEGG, (), {}, (_AGGREGATE, _TOTAL), False),
        (None, (_AGGREGATE, _CENTRAL_BANK), _TWO_DEBTOR_TYPES, (_AGGREGATE,), False),
    ],
    ids=["the-codes-statvars", "a-statvar-outside-the-code", "a-mint-serving-another-code"],
)
def test_a_code_is_not_exact_for_a_spec_serving_a_statvar_outside_it(
    source_code, recalled, bound, served, exact, monkeypatch
):
    """The last identity binds two debtor types, so a mint of it serves DT.TDS.DECB.CD's
    aggregate beside DT.TDS.DEGG.CD's, and the code is not exact even for served StatVars
    that are all its own (`bound_values.elects_within`)."""
    part = ParsedPart(
        variable_text="debt service",
        entities=[ParsedEntity(text="Kenya", role_text="to")],
        source_code=source_code,
    )
    llm = _BindLLM(bindings=_mentioned(bound))
    identity = _answer(part, monkeypatch, llm, recalled=recalled).spec.definition.identity

    stands = stands_for_code(
        _DEGG, provenance=_IDS, identity=identity, served=served, read=_IDS, index=get_index()
    )

    assert stands is exact


@pytest.mark.parametrize("open_roles", [None, ["creditor"]], ids=["aggregate", "by-creditor"])
def test_a_part_naming_its_series_by_the_code_alone_answers_as_one_naming_its_words(
    open_roles, monkeypatch
):
    """A caller that has only the code posts it as the variable text too. Once the code
    resolves, the part answers the spec, warnings and departures the measure's words give."""

    def answer(variable_text: str):
        part = ParsedPart(
            variable_text=variable_text,
            entities=[ParsedEntity(text="Kenya")],
            source_code=_DEGG,
            open_roles=open_roles,
        )
        return _answer(part, monkeypatch)

    words, code = answer("debt service"), answer(_DEGG)

    assert code.status == words.status == "definite"
    assert code.spec.spec_id == words.spec.spec_id
    assert [w.code for w in code.warnings] == [w.code for w in words.warnings]
    assert [d.code for d in code.departures] == [d.code for d in words.departures]


def test_a_code_part_the_bind_model_cannot_place_refuses_not_held(monkeypatch):
    """A bind model that asks leaves the part unanswered, and the code fixes its variable,
    so it refuses `source_code_not_held` caused `unanswerable`."""
    llm = _BindLLM(ask="Variable does not match any candidate shape.")
    part = ParsedPart(
        variable_text="debt service", entities=[ParsedEntity(text="Kenya")], source_code=_DEGG
    )

    answer = _answer(part, monkeypatch, llm)

    assert (answer.no_data.reason, answer.no_data.source_terms) == (
        "source_code_not_held",
        [_DEGG],
    )
    (prompt,) = llm.prompts
    assert prompt.split("Variable phrase: ", 1)[1].split("\n", 1)[0] == "debt service"


@pytest.mark.parametrize("open_roles", [None, ["creditor"]], ids=["aggregate", "by-creditor"])
def test_a_part_naming_only_its_code_answers_on_its_statvars_without_a_model_call(
    open_roles, monkeypatch
):
    """A part whose variable text is only a code with one shape reads no quantity and
    binds with no model call (`binders.code_pinned`), so a bind model that would ask is
    never reached, Jev answers no question and the response counts no Jev token. The part
    answers on the code's StatVars, the open role electing between them."""
    ask = FakeAsk()
    llm = _BindLLM(ask="Variable does not match any candidate shape.")
    part = ParsedPart(
        variable_text=_DEGG,
        entities=[ParsedEntity(text="Kenya")],
        source_code=_DEGG,
        open_roles=open_roles,
    )

    response = _respond(
        part,
        monkeypatch,
        llm,
        binder=FallbackBinder(primary=JevBinder(ask=ask), fallback=GeminiBinder()),
    )

    (answer,) = response.parts
    assert answer.status == "definite", answer
    assert _minted_members(answer.spec) == {_BY_CREDITOR if open_roles else _AGGREGATE}
    assert (ask.requests, llm.prompts) == ([], [])
    usage = response.diagnostics.llm_usage or {}
    assert (usage.get("jev_input_tokens", 0), usage.get("jev_output_tokens", 0)) == (0, 0)


def _code_part(variable_text: str, source_code: str) -> ParsedPart:
    return ParsedPart(
        variable_text=variable_text, entities=[ParsedEntity(text="Kenya")], source_code=source_code
    )


def test_a_code_part_the_model_has_a_choice_on_still_asks_jev(monkeypatch):
    """Words beside the code leave the bind a choice, so the part asks Jev."""
    # Jev reads no stated quantity, so no form refuses a shape before the bind, and
    # measures and elects the first shape.
    ask = FakeAsk(
        {
            "q|gate": {"type": "noul", "noul": 0.0},
            "m|0": {"type": "noul", "noul": 0.9},
            "electq": {"type": "choice", "probabilities": {"Shape 0": 1.0}},
        }
    )
    _respond(
        _code_part(f"debt service {_DEGG}", _DEGG),
        monkeypatch,
        None,
        binder=FallbackBinder(primary=JevBinder(ask=ask), fallback=GeminiBinder()),
    )

    (bind_state,) = [state for state, questions in ask.requests if "electq" in questions]
    assert bind_state["variable_phrase"] == "debt service"


def test_a_code_pinned_bind_drafts_as_jev_and_states_no_model_artefact(monkeypatch):
    """Under the Gemini binder, the bind a code alone names (`code_pinned.code_pinned_bind`)
    reaches none of Jev's assembly and states no election score of its own: its pool holds
    the one shape with no `election`. Its drafts and the house policies' choice equal those
    of Jev's bind on answers electing that shape, the policies running once in each."""
    requests: list[BindRequest] = []
    results: list[BindResult] = []
    jev_calls: list[object] = []
    jev_assemble_answers = jev_assemble.assemble

    def counted(*args, **kwargs):
        jev_calls.append(args)
        return jev_assemble_answers(*args, **kwargs)

    def recorded(request: BindRequest) -> BindResult:
        result = code_pinned_bind(request)
        requests.append(request)
        # Later phases judge the drafts in place, so the record keeps them as bound.
        results.append(replace(result, output=result.output.model_copy(deep=True)))
        return result

    monkeypatch.setattr(jev_assemble, "assemble", counted)
    monkeypatch.setattr(phase_rank_bind, "code_pinned_bind", recorded)
    llm = _BindLLM()
    part = ParsedPart(variable_text=_DEGG, entities=[ParsedEntity(text="Kenya")], source_code=_DEGG)
    assert _answer(part, monkeypatch, llm, binder=GeminiBinder()).status == "definite"
    (request,), (fast,) = requests, results
    assert fast.binder == "code"
    assert fast.policy_pool == PolicyPool(measuring=(0,))
    assert (len(jev_calls), llm.prompts) == (0, [])
    assert (fast.scores, fast.stated_words, fast.none_first) == ({}, {}, False)

    electing = FakeAsk(
        {
            "m|0": {"type": "noul", "noul": 1.0},
            "electq": {"type": "choice", "probabilities": {"Shape 0": 1.0}},
        }
    )
    jev, _usage = asyncio.run(JevBinder(ask=electing).bind(request, llm=None))

    assert fast.output == jev.output
    assert fast.policy_choice == jev.policy_choice


@pytest.mark.parametrize(
    ("after_policies", "status", "prompts"),
    [(False, "definite", 1), (True, "no_data", 0)],
    ids=["before-the-policies", "after-the-policies"],
)
def test_a_code_pinned_bind_that_raises_falls_back_to_the_binder(
    after_policies, status, prompts, monkeypatch
):
    """A code-pinned bind that raises before the house policies run hands the request to
    the part's binder, as `FallbackBinder` hands a raising Jev call to its fallback. One
    that raises after they ran breaks the house-policy contract, and the part refuses as a
    code part whose variable does not resolve does (`source_code_not_held`)."""

    def raising(request: BindRequest) -> BindResult:
        if after_policies:
            code_pinned_bind(request)
        raise KeyError("slot")

    monkeypatch.setattr(phase_rank_bind, "code_pinned_bind", raising)
    llm = _BindLLM()
    part = ParsedPart(variable_text=_DEGG, entities=[ParsedEntity(text="Kenya")], source_code=_DEGG)

    answer = _answer(part, monkeypatch, llm, binder=GeminiBinder())

    assert answer.status == status, answer
    if status == "no_data":
        assert answer.no_data.reason == "source_code_not_held"
    assert len(llm.prompts) == prompts


def _code_pinned_request(monkeypatch: pytest.MonkeyPatch) -> BindRequest:
    """The bind request of the DT.TDS.DEGG.CD part at Kenya, which binds on its code."""
    requests: list[BindRequest] = []

    def recorded(request: BindRequest) -> BindResult:
        requests.append(request)
        return code_pinned_bind(request)

    monkeypatch.setattr(phase_rank_bind, "code_pinned_bind", recorded)
    part = ParsedPart(variable_text=_DEGG, entities=[ParsedEntity(text="Kenya")], source_code=_DEGG)
    assert _answer(part, monkeypatch).status == "definite"
    (request,) = requests
    return request


_GG_TIE = QualifierTie(matched_text="general government", rows=())
_DEBTOR_MENU = CandidateMenu(text="general government", start=0, end=18, candidates=())


@pytest.mark.parametrize(
    ("change", "members", "binds"),
    [
        ({}, (_AGGREGATE, _BY_CREDITOR), True),
        ({"refused": "the one shape"}, (_AGGREGATE, _BY_CREDITOR), False),
        ({"admitted_ties": [(_GG_TIE,)]}, (_AGGREGATE, _BY_CREDITOR), False),
        ({"candidate_menus": [(_DEBTOR_MENU,)]}, (_AGGREGATE, _BY_CREDITOR), False),
        ({"nominated_words": [("government",)]}, (_AGGREGATE, _BY_CREDITOR), False),
        (
            {"dropped_qualifier_phrases": ("across all debtor types",)},
            (_AGGREGATE, _BY_CREDITOR),
            False,
        ),
        ({}, (_AGGREGATE, _TOTAL), False),
        ({}, (_TOTAL,), True),
        ({}, (_AGGREGATE, "sv_the_index_lacks"), False),
        ({"shapes": "the one shape twice"}, (_AGGREGATE, _BY_CREDITOR), False),
    ],
    ids=[
        "passes",
        "refused",
        "ties",
        "candidate-menus",
        "nominated-words",
        "dropped-qualifier-phrases",
        "members-disagreeing",
        "members-silent-on-a-slot",
        "member-the-index-lacks",
        "two-shapes",
    ],
)
def test_a_code_part_binds_on_its_code_only_when_the_model_has_nothing_to_decide(
    change, members, binds, monkeypatch
):
    """Each premise of `code_pinned.binds_on_code` alone keeps the part on the model: a
    refused reading, a tie, a candidate menu or a nominated word Jev answers on, a dropped
    qualifier phrase Jev reads as a request for every value of a slot, members that differ
    on a constraint value, a member the index lacks, and more than one shape. Members that
    agree in leaving a slot open bind on the code, as DT.TDS.DECT.CD's one StatVar leaves
    the debtor type open. The code names the series over every debtor type."""
    request = _code_pinned_request(monkeypatch)
    (shape,) = request.shapes
    if change.get("refused"):
        change = {"refused": (Interpretation(shape=shape, reason="variable_not_resolved"),)}
    if change.get("shapes"):
        change = {"shapes": [shape, shape]}

    assert binds_on_code(replace(request, **change), members=members) is binds


def test_a_code_part_with_a_basis_sibling_beside_its_menu_asks_the_model(monkeypatch):
    """A basis sibling joins the house policies' pool (`phase_rank_bind._answer_on_basis_sibling`),
    which could move the election, so a code part with one beside its menu calls the bind
    model."""
    seat = phase_rank_bind._seat_menu_and_siblings

    def with_sibling(shapes, seats):
        menu, siblings = seat(shapes, seats)
        return menu, [*siblings, *(replace(s, shape_id=f"{s.shape_id}-basis") for s in menu)]

    monkeypatch.setattr(phase_rank_bind, "_seat_menu_and_siblings", with_sibling)
    llm = _BindLLM()
    part = ParsedPart(variable_text=_DEGG, entities=[ParsedEntity(text="Kenya")], source_code=_DEGG)

    _answer(part, monkeypatch, llm)

    assert len(llm.prompts) == 1


def test_a_code_part_materialise_finds_no_variable_for_refuses_not_held(monkeypatch):
    """Materialise ends a part with `variable_not_resolved` when its members cannot be
    admitted. The part's variable is the code's, so that exit refuses as every other does."""

    async def no_variable(state):
        state.mat_result = NoDataDraft("variable_not_resolved")
        return state.mat_result

    monkeypatch.setattr(phase_place_materialise, "_run_materialise_task", no_variable)
    part = ParsedPart(
        variable_text="debt service", entities=[ParsedEntity(text="Kenya")], source_code=_DEGG
    )

    answer = _answer(part, monkeypatch)

    assert (answer.no_data.reason, answer.no_data.source_terms) == ("source_code_not_held", [_DEGG])


def test_a_restated_code_part_posts_back_to_the_same_spec(monkeypatch):
    part = ParsedPart(
        variable_text="debt service DT.TDS.DEGG.CD",
        entities=[ParsedEntity(text="Kenya")],
        source_code=_DEGG,
    )

    first = _answer(part, monkeypatch)

    assert first.restatement.variable_text == "debt service"
    assert _answer(first.restatement, monkeypatch).spec.spec_id == first.spec.spec_id


def test_a_request_of_more_code_parts_than_concurrent_legs_queues_every_leg(monkeypatch):
    """A parsed request of `SEARCH_MAX_CODE_PARTS` code parts runs every leg, at most
    `max_variable_concurrency` at once, the rest waiting for a permit."""
    running = 0
    peak = 0
    legs: list[str] = []
    resolve = fanout.resolve_variable

    async def counted(variable_text, **kwargs):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        legs.append(variable_text)
        try:
            # Yields, so every leg holding a permit is in flight before any finishes.
            await asyncio.sleep(0)
            return await resolve(variable_text, **kwargs)
        finally:
            running -= 1

    monkeypatch.setattr(fanout, "resolve_variable", counted)
    patch_coverage(monkeypatch, _COVERAGE_ROWS, role_names=_ROLE_NAMES)
    graph = _graph()
    parts = [
        ParsedPart(
            variable_text=f"debt service {i}",
            entities=[ParsedEntity(text="Kenya")],
            source_code=_DEGG,
        )
        for i in range(SEARCH_MAX_CODE_PARTS)
    ]

    response = asyncio.run(
        resolve_async(
            ResolveRequest(input=ParsedInput(parts=parts)),
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(),
            sdmx=FakeSdmxClient(observations={}),
        )
    )

    assert response.kind == "resolution"
    assert sorted(legs) == sorted(part.variable_text for part in parts)
    assert peak == settings().max_variable_concurrency < SEARCH_MAX_CODE_PARTS


def test_a_code_none_of_whose_statvars_the_graph_confirms_refuses_not_held():
    members = SeriesCodeMembers(code=_DEGG, provenance=_IDS, dcids=("Absent_StatVar",))
    graph = _graph()

    result = asyncio.run(
        resolve_variable(
            "debt service",
            entities=["Kenya"],
            date_request=None,
            detect_query="debt service",
            role_query="debt service",
            source_code=members,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=_coverage(),
        )
    )

    assert result.no_data_reason == "source_code_not_held"
    assert result.source_terms == (_DEGG,)
    assert result.source_code_refusal is not None
    assert (
        result.source_code_refusal.cause,
        [s.ref for s in result.source_code_refusal.sources],
    ) == ("not_served", [_IDS])


def test_a_code_part_starts_no_un_leg_and_gets_no_un_pass(monkeypatch):
    """A code part answers from its code's StatVars alone, so its refusal stands: it starts
    no UN System Data Commons derivation and the UN pass is skipped."""
    states: list[ResolveState] = []
    skips: list[str | None] = []
    un_pass_skip = pipeline._un_pass_skip

    def record(result, first):
        states.append(first)
        skips.append(un_pass_skip(result, first))
        return skips[-1]

    monkeypatch.setattr(pipeline, "_un_pass_skip", record)
    llm = _BindLLM(ask="Variable does not match any candidate shape.")
    part = ParsedPart(
        variable_text="debt service", entities=[ParsedEntity(text="Kenya")], source_code=_DEGG
    )

    answer = _answer(part, monkeypatch, llm)

    assert answer.no_data.reason == "source_code_not_held"
    assert skips == ["source_code"]
    assert [state.un_leg for state in states] == [None]


_ALL_DEBTORS_PHRASE = "across all debtor types"


def _asked_in_full(property_dcid: str) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how",
        property_dcid=property_dcid,
        kind="unbound",
        value_dcids=[],
        evidence="requested_all",
        requested_all_phrase=_ALL_DEBTORS_PHRASE,
    )


def _resolve_degg(
    bindings: Sequence[SlotBindingDraft] = (),
    *,
    ask: str | None = None,
    scope: SourceScope | None = None,
    variable: str = "debt service",
):
    """The DT.TDS.DEGG.CD part's result, its variable text `variable`, under the source
    scope `scope` when the bind model drafts `bindings`, or asks with `ask`."""
    members = compile_part_code(_DEGG, scope=scope, index=get_index())
    assert isinstance(members, SeriesCodeMembers)
    graph = _graph()
    return asyncio.run(
        resolve_variable(
            variable,
            entities=["Kenya"],
            date_request=None,
            detect_query="debt service",
            role_query="debt service",
            dropped_qualifier_phrases=[_ALL_DEBTORS_PHRASE],
            source_code=members,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(ask, bindings),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=_coverage(),
            source_scope=scope,
        )
    )


def test_a_code_part_under_an_exclusion_refuses_not_held_as_one_under_no_scope_does(
    monkeypatch,
):
    """A part naming DT.TDS.DEGG.CD excludes the CRS, which holds none of the code's
    StatVars. The bind model declines its menu, and the part refuses `source_code_not_held`
    as the same part under no scope does: the exclusion is not what the refusal names, the
    scope settles nothing, and the UN pass is skipped for the code alone."""
    excluding = SourceScope(
        allowed=(frozenset(get_index().datasets) | {_IDS}) - {_CRS},
        named=False,
        mentions=(SourceMention(text="CRS", ref=_CRS, polarity="exclude"),),
        references=(SourceReference(ref=_CRS, label="CRS", kind="provenance"),),
        expansions=(frozenset({_CRS}),),
    )

    states: list[ResolveState] = []
    skips: list[str | None] = []
    un_pass_skip = pipeline._un_pass_skip

    def record(result, first):
        states.append(first)
        skips.append(un_pass_skip(result, first))
        return skips[-1]

    monkeypatch.setattr(pipeline, "_un_pass_skip", record)

    plain, excluded = (_resolve_degg(ask="Which series?", scope=s) for s in (None, excluding))

    assert plain.no_data_reason == excluded.no_data_reason == "source_code_not_held"
    assert excluded.source_code_refusal == plain.source_code_refusal
    assert not excluded.unbound_sources
    assert [state.scope_settled for state in states] == [False, False]
    assert skips == ["source_code", "source_code"]


@pytest.mark.parametrize("variable", ["debt service", _DEGG], ids=["words", "code-only"])
def test_a_code_part_asking_every_value_of_a_slot_its_code_fixes_refuses_not_held(variable):
    """Every StatVar of DT.TDS.DEGG.CD is general government debt, so the code cannot answer
    a part that asks for all debtor types, whether its variable text is words or only the
    code. The dropped phrase keeps the bind on the model."""
    result = _resolve_degg([_asked_in_full("idsDebtorType")], variable=variable)

    assert result.no_data_reason == "source_code_not_held"
    assert result.source_code_refusal is not None
    assert result.source_code_refusal.cause == "unanswerable"


_CODE_MEMBERS = (_AGGREGATE, _BY_CREDITOR)
_GG_BOUND = {prop: ("value", [value], "sole_option") for prop, value in _GG.items()}
_OPEN_IN_FULL = ("unbound", [], "requested_all")


@pytest.mark.parametrize(
    ("members", "drafted", "bound", "refused"),
    [
        (
            _CODE_MEMBERS,
            _asked_in_full("idsDebtorType"),
            {"idsDebtorType": _OPEN_IN_FULL},
            True,
        ),
        (
            (_AGGREGATE, _TOTAL),
            _asked_in_full("idsDebtorType"),
            {
                "idsDebtorType": _OPEN_IN_FULL,
                "financialFlowType": _GG_BOUND["financialFlowType"],
            },
            False,
        ),
        (
            _CODE_MEMBERS,
            SlotBindingDraft(
                axis="how",
                property_dcid="idsDebtorType",
                kind="value",
                value_dcids=["IDSDebtorTypeCB"],
                evidence="mentioned",
            ),
            _GG_BOUND,
            False,
        ),
    ],
    ids=["asked-in-full-and-fixed", "asked-in-full-and-varying", "mentioned-and-fixed"],
)
def test_member_values_bind_over_a_named_value_and_leave_a_slot_asked_in_full(
    members, drafted, bound, refused
):
    """The debtor type is one value over DT.TDS.DEGG.CD's StatVars and varies between one of
    them and the total over every debtor."""
    graph = _graph()
    (shape,) = derive_shapes(confirmed_svs=list(_CODE_MEMBERS), graph=graph)

    bindings, asked_in_full = bind_member_values(shape, [drafted], members)

    assert {b.property_dcid: (b.kind, b.value_dcids, b.evidence) for b in bindings} == bound
    assert asked_in_full == ([drafted] if refused else [])


def test_compile_names_what_each_refusal_offers():
    index = get_index()

    not_held = compile_part_code("NGDP", scope=None, index=index)
    assert isinstance(not_held, SourceCodeRefusal)
    assert (not_held.reason, not_held.cause, [s.ref for s in not_held.sources]) == (
        "source_code_not_held",
        "unknown",
        sorted(index.source_code_provenances),
    )

    shares = compile_part_code("DT.NFL.MIDA.CD", scope=None, index=index)
    assert isinstance(shares, SourceCodeRefusal)
    assert (shares.reason, shares.shared_codes) == (
        "source_code_shares_variable",
        ("DT.NFL.IMFC.CD",),
    )

    outside = compile_part_code(
        _DEGG, scope=SourceScope(allowed=frozenset({"dc/base/Other"}), named=True), index=index
    )
    assert isinstance(outside, SourceCodeRefusal)
    assert (outside.reason, outside.cause, [s.ref for s in outside.sources]) == (
        "source_code_not_held",
        "excluded",
        [_IDS],
    )


@pytest.mark.parametrize(
    ("allowed", "outcome"),
    [
        (None, "source_code_ambiguous"),
        (frozenset({"dc/base/A"}), ("dc/base/A", ("sv/a",))),
    ],
    ids=["two-sources", "one-named"],
)
def test_a_code_two_sources_hold_needs_one_named(allowed, outcome):
    index = _index(
        [
            SourceCodeRow(provenance="dc/base/A", code="X.CODE", dcids=("sv/a",)),
            SourceCodeRow(provenance="dc/base/B", code="X.CODE", dcids=("sv/b",)),
        ]
    )
    scope = None if allowed is None else SourceScope(allowed=allowed, named=True)

    compiled = compile_part_code("X.CODE", scope=scope, index=index)

    if isinstance(compiled, SourceCodeRefusal):
        assert compiled.reason == outcome
        assert [s.ref for s in compiled.sources] == ["dc/base/A", "dc/base/B"]
    else:
        assert (compiled.provenance, compiled.dcids) == outcome


def _ledger_code_index(rows: list[SourceCodeRow]) -> CodeIndex:
    """`_index` of `rows` declaring the Ledger dataset of its two member provenances
    (`tests.data_tools.materialise._ledger`)."""
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, ledger_index

    return CodeIndex(
        stamp=_STAMP,
        declarations=(),
        codes=(),
        statvars=(),
        source_codes=rows,
        datasets=tuple(ledger_index().datasets.values()),
        dataset_members={LEDGER: (NORTH, SOUTH)},
    )


def test_a_code_both_members_of_a_dataset_hold_is_one_holder_under_the_dataset(monkeypatch):
    """Both Ledger members file `LEDGER.CD`, so the code compiles under the dataset's id
    with both members' StatVars, the wire names the dataset as its holder, and a Spec
    reading the dataset stands for it. A StatVar one member gives another code shares it."""
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, PLAIN, SOUTH

    index = _ledger_code_index(
        [
            SourceCodeRow(provenance=NORTH, code="LEDGER.CD", dcids=("sv/north",)),
            SourceCodeRow(provenance=SOUTH, code="LEDGER.CD", dcids=("sv/south",)),
        ]
    )
    expected = SeriesCodeMembers(
        code="LEDGER.CD", provenance=LEDGER, dcids=("sv/north", "sv/south")
    )
    named = SourceScope(allowed=frozenset({LEDGER}), named=True)
    monkeypatch.setattr(
        "dfo_apis.search.binding.source_code.elects_within", lambda _identity, _dcids: True
    )

    def stands(read: str) -> bool:
        return stands_for_code(
            "LEDGER.CD",
            provenance=LEDGER,
            identity=cast(BaseIdentity, SimpleNamespace(facets=None)),
            served={"sv/north", "sv/south"},
            read=read,
            index=index,
        )

    assert compile_part_code("LEDGER.CD", scope=None, index=index) == expected
    assert compile_part_code("LEDGER.CD", scope=named, index=index) == expected
    assert index.source_codes_of("sv/north") == ((LEDGER, "LEDGER.CD"),)
    assert (stands(LEDGER), stands(NORTH), stands(PLAIN)) == (True, True, False)

    shared = _ledger_code_index(
        [
            SourceCodeRow(provenance=NORTH, code="LEDGER.CD", dcids=("sv/north",)),
            SourceCodeRow(provenance=SOUTH, code="LEDGER.ALT", dcids=("sv/north",)),
        ]
    )
    compiled = compile_part_code("LEDGER.CD", scope=None, index=shared)
    assert isinstance(compiled, SourceCodeRefusal)
    assert (compiled.reason, compiled.shared_codes) == (
        "source_code_shares_variable",
        ("LEDGER.ALT",),
    )


@pytest.mark.parametrize(
    ("variable", "expected"),
    [
        ("debt service DT.TDS.DEGG.CD", "debt service"),
        ("dt.tds.degg.cd debt service", "debt service"),
        (_DEGG, _DEGG),
    ],
)
def test_a_codes_words_leave_the_variable_text(variable, expected):
    assert without_code_words(variable, _DEGG) == expected


class _TwoHolderIndex:
    """The packaged index, with DT.TDS.DEGG.CD's StatVars also filed under the CRS, so
    two provenances hold the code."""

    def __init__(self, index: CodeIndex) -> None:
        self._index = index

    def __getattr__(self, name: str):
        return getattr(self._index, name)

    def source_code_members(self, code: str):
        members = self._index.source_code_members(code)
        return {**members, _CRS: members[_IDS]} if code.upper() == _DEGG else members


def test_a_code_two_named_sources_hold_offers_each_as_the_only_included_source(
    monkeypatch, bind_catalogue
):
    """Both holders are named, and included sources union, so the code is ambiguous between
    them. Each option names one holder as the part's only included source and keeps the
    exclusion; posted back, neither refuses source_code_ambiguous again."""
    rows = [
        ProvenanceRow(
            id=ref,
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{label}", label=label),
            name=label,
            url="https://example.org",
        )
        for ref, label in ((_IDS, "IDS"), (_CRS, "CRS"), ("dc/base/Other", "Other"))
    ]
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))
    monkeypatch.setattr(parsed_entry, "get_index", lambda: _TwoHolderIndex(get_index()))
    excluded = SourceMention(ref="dc/base/Other", polarity="exclude")
    part = ParsedPart(
        variable_text="debt service",
        entities=[ParsedEntity(text="Kenya")],
        source_code=_DEGG,
        sources=[SourceMention(ref=_IDS), SourceMention(ref=_CRS), excluded],
    )

    answer = _answer(part, monkeypatch)

    assert answer.no_data.reason == "source_code_ambiguous"
    options = answer.no_data.options
    assert [(o.mentions, o.data_query.parts[0].sources) for o in options] == [
        ([_DEGG], [excluded, SourceMention(ref=ref)]) for ref in (_IDS, _CRS)
    ]
    # The coverage holds the code's observations under IDS alone, so the CRS option reads
    # none and refuses on its data, with the choice settled.
    ids, crs = (_answer(o.data_query.parts[0], monkeypatch) for o in options)
    assert ids.status == "definite"
    assert crs.status == "no_data"
    assert crs.no_data.reason != "source_code_ambiguous"


class _NoModel:
    """A binder and model that refuse every call, counting them."""

    name = "none"
    model = "none"
    reads_query_text = False

    def __init__(self) -> None:
        self.calls = 0

    def _refuse(self) -> AssertionError:
        self.calls += 1
        return AssertionError("a model call while restating a placeholder")

    async def bind(self, request, *, llm):
        raise self._refuse()

    async def rate_words_stated(self, request, *, llm):
        raise self._refuse()

    async def generate_structured(self, *, prompt, system, schema):
        raise self._refuse()


@pytest.mark.parametrize("door", ["parsed", "raw_text"])
def test_an_ambiguous_codes_entry_rebuilds_it_with_no_model_call(door, monkeypatch, bind_catalogue):
    """A source_code_ambiguous part's entry, posted verbatim, resolves its form again with
    no model call and rebuilds the part exactly, its options and entry included, whether
    the part was asked on the parsed door, both holders named, or on the raw-text door,
    the code alone."""
    rows = [
        ProvenanceRow(
            id=ref,
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{label}", label=label),
            name=label,
            url="https://example.org",
        )
        for ref, label in ((_IDS, "IDS"), (_CRS, "CRS"))
    ]
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))

    def two_holders():
        return _TwoHolderIndex(get_index())

    # Each door reads the index for the code it compiles.
    monkeypatch.setattr(parsed_entry, "get_index", two_holders)
    if door == "parsed":
        answer = _answer(
            ParsedPart(
                variable_text="debt service",
                entities=[ParsedEntity(text="Kenya")],
                source_code=_DEGG,
                sources=[SourceMention(ref=_IDS), SourceMention(ref=_CRS)],
            ),
            monkeypatch,
        )
    else:
        answer = _answer(
            RawTextInput(query=f"{_DEGG} for Kenya"),
            monkeypatch,
            _ExtractLLM(_DEGG, "Kenya", code=_DEGG),
        )
    assert answer.no_data.reason == "source_code_ambiguous"
    assert answer.no_data.options
    assert answer.entry is not None and answer.entry.form is not None

    model = _NoModel()
    rebuilt = _answer(
        DatasetResubmitInput(entries=[answer.entry]),
        monkeypatch,
        cast("_BindLLM", model),
        binder=cast("Binder", model),
    )

    assert model.calls == 0
    assert rebuilt.model_dump(exclude={"timing_ms"}) == answer.model_dump(exclude={"timing_ms"})


@pytest.mark.parametrize(
    ("open_roles", "elected", "denominator"),
    [
        (None, _USD_SHARE, _PPG_STOCK),
        (["creditor"], _USD_SHARE_BY_CREDITOR, _PPG_STOCK_BY_CREDITOR),
    ],
    ids=["aggregate", "by-creditor"],
)
def test_a_ratio_code_elects_its_aggregate_unless_the_creditor_is_open(
    open_roles, elected, denominator, monkeypatch
):
    """DT.CUR.USDL.ZS's by-creditor share divides by the by-creditor PPG stock, its
    denominator's role twin, so its two StatVars derive one shape. That shape leaves the
    bind nothing to decide, so the part binds on its code with no model call
    (`binders.code_pinned`): Jev answers no question and a bind model that would ask is
    never reached. No open role elects the share of the aggregate stock and the open
    creditor the share by creditor, and the identity names the elected share's own
    denominator, so a resubmit of it answers the same spec and members."""
    ask = FakeAsk()
    llm = _BindLLM(ask="Variable does not match any candidate shape.")
    part = ParsedPart(
        variable_text=_USDL,
        entities=[ParsedEntity(text="Kenya")],
        source_code=_USDL,
        open_roles=open_roles,
    )

    answer = _answer(
        part,
        monkeypatch,
        llm,
        binder=FallbackBinder(primary=JevBinder(ask=ask), fallback=GeminiBinder()),
    )

    assert answer.status == "definite", answer
    assert _minted_members(answer.spec) == {elected}
    assert (ask.requests, llm.prompts) == ([], [])
    identity = answer.spec.definition.identity
    assert identity.shape.measurement_denominator.ref == denominator
    resubmitted = _answer(
        DatasetResubmitInput(
            entries=[ResubmitIdentityEntry(variable_text=_USDL, identity=identity)]
        ),
        monkeypatch,
    )
    assert resubmitted.status == "definite", resubmitted
    assert resubmitted.spec.spec_id == answer.spec.spec_id
    assert _minted_members(resubmitted.spec) == {elected}


def _holding(*dcids: str, graph: FakeGraph | None = None) -> FakeCatalogue:
    """A catalogue whose tables hold `dcids` with `graph`'s arcs, the fake graph's by
    default, so each of their families is held."""
    graph = graph or _graph()
    return FakeCatalogue(
        arcs=build_arc_tables(
            dfo={}, base={dcid: graph.node_arcs(dcid) for dcid in dcids}, schema={}
        )
    )


_STOCKS_AND_SHARES = (_PPG_STOCK, _PPG_STOCK_BY_CREDITOR, _USD_SHARE, _USD_SHARE_BY_CREDITOR)


@pytest.mark.parametrize(
    "held",
    [_STOCKS_AND_SHARES, (_PPG_STOCK, _PPG_STOCK_BY_CREDITOR, _USD_SHARE)],
    ids=["catalogue-holds-twin", "catalogue-lacks-twin"],
)
@pytest.mark.parametrize(
    "recalled",
    [(_USD_SHARE, _USD_SHARE_BY_CREDITOR), (_USD_SHARE,), (_USD_SHARE_BY_CREDITOR,)],
    ids=["recall-both", "recall-aggregate", "recall-twin"],
)
def test_a_ratio_family_elects_one_class_whatever_recall_and_the_catalogue_hold(
    recalled, held, bind_catalogue, monkeypatch
):
    """With the creditor open, DT.CUR.USDL.ZS elects the share by creditor over the index
    rows of its ratio family (`walked_members.elected_ratio_class`), so the identity names
    the by-creditor PPG stock and the mint serves the share by creditor whichever of the
    code's shares recall returned and whether or not the catalogue holds the by-creditor
    class's family."""
    bind_catalogue(_holding(*held))
    member_detection = interpret.member_detection
    monkeypatch.setattr(
        interpret,
        "member_detection",
        lambda members: member_detection([sv for sv in members if sv in recalled]),
    )
    part = ParsedPart(
        variable_text=_USDL,
        entities=[ParsedEntity(text="Kenya")],
        source_code=_USDL,
        open_roles=["creditor"],
    )

    answer = _answer(part, monkeypatch, walked=True)

    assert answer.status == "definite", answer
    identity = answer.spec.definition.identity
    assert identity.shape.measurement_denominator.ref == _PPG_STOCK_BY_CREDITOR
    assert _minted_members(answer.spec) == {_USD_SHARE_BY_CREDITOR}


@pytest.mark.parametrize(
    ("held", "recalled"),
    [
        (_STOCKS_AND_SHARES, (_USD_SHARE,)),
        (_STOCKS_AND_SHARES, (_USD_SHARE, _USD_SHARE_BY_CREDITOR)),
        ((_PPG_STOCK, _PPG_STOCK_BY_CREDITOR, _USD_SHARE), (_USD_SHARE, _USD_SHARE_BY_CREDITOR)),
    ],
    ids=["catalogue-names-twin", "recall-names-twin", "recall-names-unheld-twin"],
)
def test_a_ratio_familys_by_creditor_class_reads_as_its_own_member(held, recalled, bind_catalogue):
    """DT.CUR.USDL.ZS's shape put on its by-creditor class (`bound_values.on_ratio_class`)
    reads as the share by creditor, named by its recalled member, else by the member the
    catalogue holds for the class, so a by-creditor answer never carries the aggregate
    share's name."""
    bind_catalogue(_holding(*held))
    (shape,) = derive_shapes(confirmed_svs=list(recalled), graph=_graph())
    (by_creditor,) = (
        c for c in shape_ratio_twins(shape).classes if c.denominator == _PPG_STOCK_BY_CREDITOR
    )

    assert on_ratio_class(shape, by_creditor).label == "US dollar share of PPG debt by creditor"


@pytest.mark.parametrize(
    ("open_axes", "denominator", "members"),
    [
        (frozenset(), _PPG_STOCK, {_USD_SHARE}),
        (frozenset({"origin"}), _PPG_STOCK_BY_CREDITOR, {_USD_SHARE_BY_CREDITOR}),
    ],
    ids=["aggregate", "by-creditor"],
)
def test_a_re_election_sibling_spanning_a_ratio_family_stands_on_its_elected_class(
    open_axes, denominator, members, bind_catalogue
):
    """A re-election sibling deriving from both of DT.CUR.USDL.ZS's shares is put on the
    class its own place assignment elects before its members are narrowed
    (`phase_place_materialise._sibling_shapes_of`), so it divides by that class's stock and
    stands for that class's share alone, and its walk reads one five-tuple."""
    bind_catalogue(_holding(*_STOCKS_AND_SHARES))
    (shape,) = derive_shapes(confirmed_svs=[_USD_SHARE, _USD_SHARE_BY_CREDITOR], graph=_graph())
    state = SimpleNamespace(
        bindings=[],
        capped_shapes=[shape],
        reelection_siblings=[0],
        alternate_place_roles={0: PlaceAssignment(open_axes=open_axes)},
    )

    (sibling,) = phase_place_materialise._sibling_shapes_of(cast("ResolveState", state)).values()

    assert sibling.meas_denom_dcid == denominator
    assert sibling.twin_families == ()
    assert set(shape_population_arcs(sibling)) == members


@pytest.mark.parametrize(
    ("recalled", "population", "twin_denominators"),
    [
        (
            (_USD_SHARE, _USD_SHARE_BY_CREDITOR),
            {_USD_SHARE, _USD_SHARE_BY_CREDITOR},
            [_PPG_STOCK_BY_CREDITOR],
        ),
        ((_USD_SHARE,), {_USD_SHARE, _USD_SHARE_BY_CREDITOR}, [_PPG_STOCK_BY_CREDITOR]),
        ((_USD_SHARE_BY_CREDITOR,), {_USD_SHARE_BY_CREDITOR, _USD_SHARE}, [_PPG_STOCK_BY_CREDITOR]),
        ((_PPG_STOCK, _PPG_STOCK_BY_CREDITOR), {_PPG_STOCK, _PPG_STOCK_BY_CREDITOR}, []),
    ],
    ids=["ratio-pair", "ratio-aggregate", "ratio-twin", "stock-pair"],
)
def test_a_ratio_and_its_denominator_twin_derive_one_shape_as_a_stock_does(
    recalled, population, twin_denominators, bind_catalogue
):
    """DT.CUR.USDL.ZS's by-creditor share divides by the by-creditor PPG stock, the role twin
    of the aggregate share's denominator, so the two derive one shape with the aggregate's
    denominator, both roles and the creditor optional, as DT.DOD.DPPG.CD's stock and its
    by-creditor twin do. It stands for both families however many recall returned."""
    bind_catalogue(_holding(*_STOCKS_AND_SHARES))

    (shape,) = derive_shapes(confirmed_svs=list(recalled), graph=_graph())

    five_tuple = shape_five_tuple(shape)
    assert five_tuple.meas_denom_dcid == (_PPG_STOCK if twin_denominators else None)
    assert role_class(shape) == frozenset(_PROVIDER_RECIPIENT)
    assert shape.optional_roles == frozenset({"financingProvider"})
    assert shape.held_family == FamilyKey(*five_tuple, True)
    assert shape.twin_families == tuple(
        FamilyKey(*five_tuple._replace(meas_denom_dcid=twin), True) for twin in twin_denominators
    )
    assert set(shape_population_arcs(shape)) == population


def _serving_index(monkeypatch: pytest.MonkeyPatch, index: CodeIndex) -> None:
    """Serve `index` as the release's code index to every module that reads one."""
    packaged = code_index_shared.get_index
    for module in list(sys.modules.values()):
        if vars(module).get("get_index") is packaged:
            monkeypatch.setattr(module, "get_index", lambda: index)


def _share(roles: list[str], denominator: str) -> dict:
    """A node of DT.CUR.USDL.ZS's US-dollar share declaring `roles` and dividing by
    `denominator`."""
    name = f"US dollar share of {denominator}"
    return {
        "label": name,
        "arcs": _arcs(name, roles, _USD, _USDL, "FinancialPosition", denominator=denominator),
    }


def _listing(*dcids_or_rows: str | StatVarRow) -> CodeIndex:
    """An index listing the packaged rows of each dcid and each row given, built by the
    constructor so every view it derives, the ratio families among them, reads them."""
    packaged = code_index_shared.get_index()
    rows = [
        item if isinstance(item, StatVarRow) else packaged.statvar_by_dcid(item)
        for item in dcids_or_rows
    ]
    assert None not in rows
    return CodeIndex(stamp=_STAMP, declarations=(), codes=(), statvars=(), listed_statvars=rows)


def _row(packaged_dcid: str, **changes) -> StatVarRow:
    """The packaged row of `packaged_dcid` with `changes`."""
    row = code_index_shared.get_index().statvar_by_dcid(packaged_dcid)
    assert row is not None
    return replace(row, **changes)


# Each recall of a ratio and its by-creditor twin: both, the aggregate alone, the twin alone.
_RATIO_RECALLS = pytest.mark.parametrize(
    "recalled",
    [(_USD_SHARE, _USD_SHARE_BY_CREDITOR), (_USD_SHARE,), (_USD_SHARE_BY_CREDITOR,)],
    ids=["both", "aggregate", "twin"],
)


@_RATIO_RECALLS
@pytest.mark.parametrize("split", ["index-lacks-twin", "roles-order-unlike"])
def test_ratios_of_no_family_derive_a_shape_per_denominator_whatever_recall_returns(
    split, recalled, bind_catalogue, monkeypatch
):
    """The shares form no ratio family when the index holds no row of the by-creditor PPG
    stock, and when the share dividing by the by-creditor stock declares fewer roles than
    the one dividing by the stock, so the classes order unlike their denominators. Each
    derives its own shape on its own denominator, standing for no member of the other,
    whichever of them recall returned, while the catalogue holds both."""
    nodes = None
    if split == "index-lacks-twin":
        index = _listing(_PPG_STOCK, _USD_SHARE, _USD_SHARE_BY_CREDITOR)
    else:
        index = _listing(
            _PPG_STOCK,
            _PPG_STOCK_BY_CREDITOR,
            _row(_USD_SHARE, observation_properties=tuple(_PROVIDER_RECIPIENT)),
            _row(_USD_SHARE_BY_CREDITOR, observation_properties=tuple(_RECIPIENT)),
        )
        nodes = {
            _USD_SHARE: _share(_PROVIDER_RECIPIENT, _PPG_STOCK),
            _USD_SHARE_BY_CREDITOR: _share(_RECIPIENT, _PPG_STOCK_BY_CREDITOR),
        }
    _serving_index(monkeypatch, index)
    graph = _graph(nodes=nodes)
    bind_catalogue(_holding(*_STOCKS_AND_SHARES, graph=graph))

    shapes = derive_shapes(confirmed_svs=list(recalled), graph=graph)

    assert sorted(shape.meas_denom_dcid for shape in shapes) == sorted(
        _PPG_STOCK if sv == _USD_SHARE else _PPG_STOCK_BY_CREDITOR for sv in recalled
    )
    for shape in shapes:
        assert shape.twin_families == ()
        assert {
            read_five_tuple(arcs).meas_denom_dcid for arcs in shape_population_arcs(shape).values()
        } == {shape.meas_denom_dcid}


_EUR_SHARE_BY_CREDITOR = _USD_SHARE_BY_CREDITOR.replace("CurrencyUSD", "CurrencyEUR")


@_RATIO_RECALLS
def test_a_ratio_family_offers_the_same_slots_and_roles_whatever_recall_returns(
    recalled, bind_catalogue, monkeypatch
):
    """DT.CUR.USDL.ZS's by-creditor class holds a creditor-type property and a euro share
    the aggregate share lacks. The shape the family derives offers both, with the same slot
    keys, taxonomy, roles, id and twin families, whichever share recall returned and with
    no family held in the catalogue."""
    by_creditor = _row(
        _USD_SHARE_BY_CREDITOR, constraint_properties={**_USD, "creditorType": "Official"}
    )
    euro = _row(
        _USD_SHARE_BY_CREDITOR,
        dcid=_EUR_SHARE_BY_CREDITOR,
        constraint_properties={**_USD, "currencyOfDenomination": "CurrencyEUR"},
    )
    _serving_index(
        monkeypatch,
        _listing(_PPG_STOCK, _PPG_STOCK_BY_CREDITOR, _USD_SHARE, by_creditor, euro),
    )
    graph = _graph(
        nodes={
            row.dcid: {"label": row.dcid, "arcs": _row_arcs(row)}
            for row in (_row(_USD_SHARE), by_creditor)
        }
    )
    bind_catalogue(_holding())

    def offered(svs: Sequence[str]) -> tuple[object, ...]:
        (shape,) = derive_shapes(confirmed_svs=list(svs), graph=graph)
        return (
            shape.slot_keys,
            shape.slot_taxonomy,
            shape.declared_roles,
            shape.optional_roles,
            shape.shape_id,
            shape.twin_families,
        )

    slot_keys, taxonomy, *_ = both = offered((_USD_SHARE, _USD_SHARE_BY_CREDITOR))

    assert offered(recalled) == both
    assert "creditorType" in {slot.property_dcid for slot in slot_keys}
    assert "CurrencyEUR" in {value for values in taxonomy.values() for value in values}


# A share by creditor and channel: a third role set over the by-creditor share's, dividing
# by the PPG stock broken down by creditor and channel.
_CHANNEL = "financingChannel"
_PPG_STOCK_BY_CHANNEL = "Amount_FinancialPosition_AmountOutstanding_PPG_ByCreditorByChannel_Nominal"
_USD_SHARE_BY_CHANNEL = f"Amount_FinancialPosition_AmountOutstanding_CurrencyUSD_ByChannel_AsAFractionOf_{_PPG_STOCK_BY_CHANNEL}"


def test_a_ratio_over_a_chain_of_three_role_sets_derives_one_shape(bind_catalogue, monkeypatch):
    """Three shares whose denominators are the PPG stock, its breakdown by creditor and its
    breakdown by creditor and channel, nested role sets of one five-tuple and constraint
    map, are one ratio family and derive one shape over the stock with every role and the
    two extra ones optional, standing for the other two classes."""
    packaged = code_index_shared.get_index()
    by_creditor = packaged.statvar_by_dcid(_PPG_STOCK_BY_CREDITOR)
    assert by_creditor is not None
    _serving_index(
        monkeypatch,
        _listing(
            _PPG_STOCK,
            _PPG_STOCK_BY_CREDITOR,
            _USD_SHARE,
            _USD_SHARE_BY_CREDITOR,
            replace(
                by_creditor,
                dcid=_PPG_STOCK_BY_CHANNEL,
                observation_properties=(*by_creditor.observation_properties, _CHANNEL),
            ),
            _row(
                _USD_SHARE_BY_CREDITOR,
                dcid=_USD_SHARE_BY_CHANNEL,
                measurement_denominator=_PPG_STOCK_BY_CHANNEL,
                observation_properties=(*_PROVIDER_RECIPIENT, _CHANNEL),
            ),
        ),
    )
    nodes = {_USD_SHARE_BY_CHANNEL: _share([*_PROVIDER_RECIPIENT, _CHANNEL], _PPG_STOCK_BY_CHANNEL)}
    bind_catalogue(_holding(*_STOCKS_AND_SHARES))

    (shape,) = derive_shapes(
        confirmed_svs=[_USD_SHARE, _USD_SHARE_BY_CREDITOR, _USD_SHARE_BY_CHANNEL],
        graph=_graph(nodes=nodes),
    )

    assert shape.meas_denom_dcid == _PPG_STOCK
    assert role_class(shape) == frozenset({*_PROVIDER_RECIPIENT, _CHANNEL})
    assert shape.optional_roles == frozenset({"financingProvider", _CHANNEL})
    assert [key.measurement_denominator for key in shape.twin_families] == [
        _PPG_STOCK_BY_CREDITOR,
        _PPG_STOCK_BY_CHANNEL,
    ]


# DAC2a's net ODA disbursements to a recipient as a share of its GNI: a role-bearing ratio
# over a subject-only denominator.
_GNI = "PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal"
_DAC2A_SHARE = f"Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal_AsAFractionOf_{_GNI}"


def test_a_ratio_over_a_subject_only_denominator_keeps_its_own(bind_catalogue):
    """DAC2a's share of the recipient's GNI divides by a denominator that declares no
    roles, so its share is of no ratio family (`walked_members.ratio_twins_of`): it derives
    its own shape over GNI with no twin families."""
    nodes = {
        _DAC2A_SHARE: {
            "label": "Net ODA as a share of GNI",
            "arcs": _arcs(
                "Net ODA as a share of GNI",
                _PROVIDER_RECIPIENT,
                {"dac2aAidType": "DAC2aAidType206"},
                "DAC2A",
                denominator=_GNI,
            ),
        }
    }
    bind_catalogue(_holding())

    (shape,) = derive_shapes(confirmed_svs=[_DAC2A_SHARE], graph=_graph(nodes=nodes))

    assert ratio_twins_of(shape_five_tuple(shape)) is None
    assert shape.meas_denom_dcid == _GNI
    assert shape.twin_families == ()
    assert role_class(shape) == frozenset(_PROVIDER_RECIPIENT)
    assert shape.optional_roles == frozenset()


def _row_arcs(row: StatVarRow) -> dict:
    """An index row as the graph states its StatVar's arcs."""
    return {
        "name": {"nodes": [{"value": row.dcid}]},
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": row.population_type}]},
        "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
        "statType": {"nodes": [{"dcid": row.stat_type}]},
        **{
            prop: {"nodes": [{"dcid": value}]}
            for prop, value in (
                ("measurementQualifier", row.measurement_qualifier),
                ("measurementDenominator", row.measurement_denominator),
            )
            if value is not None
        },
        "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
        "observationProperties": {"nodes": [{"dcid": r} for r in row.observation_properties]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in row.constraint_properties.items()},
    }


def _family_id(families: Mapping, row: StatVarRow | None) -> int | None:
    """The identity of the ratio family holding `row`'s five-tuple, None for none."""
    family = families.get(row_five_tuple(row)) if row is not None else None
    return id(family) if family is not None else None


def test_every_code_over_role_twin_denominators_derives_one_shape(bind_catalogue):
    """Every source code of the packaged index whose StatVars are classes of one ratio
    family (`dfo_data_tools.indexes.code_index.views.ratio_twins`: IDS's currency and creditor-type shares of the PPG and
    total debt stocks) derives one shape, as a stock code and its by-creditor StatVar do."""
    index = load_index(INDEX_FIXTURE)
    families = ratio_twins(index)
    codes = {
        source.code: rows
        for source in index.source_codes
        if None not in (rows := [index.statvar_by_dcid(dcid) for dcid in source.dcids])
        and len({_family_id(families, row) for row in rows}) == 1
        and _family_id(families, rows[0]) is not None
        and len({row.measurement_denominator for row in rows}) > 1
    }
    assert len(codes) >= 13
    bind_catalogue(_holding())

    split = {}
    for code, rows in codes.items():
        graph = FakeGraph(
            nodes={row.dcid: {"label": row.dcid, "arcs": _row_arcs(row)} for row in rows}
        )
        shapes = derive_shapes(confirmed_svs=[row.dcid for row in rows], graph=graph)
        if len(shapes) != 1:
            split[code] = len(shapes)

    assert split == {}


def test_a_shape_spanning_ratio_twins_builds_no_identity(bind_catalogue):
    """A shape spanning DT.CUR.USDL.ZS's two denominators names neither, so building an
    answer's shape from it fails, while the pre-bind shape event, which names no members,
    builds."""
    bind_catalogue(_holding(*_STOCKS_AND_SHARES))
    (shape,) = derive_shapes(confirmed_svs=[_USD_SHARE, _USD_SHARE_BY_CREDITOR], graph=_graph())

    assert build_shape_model(shape, [], {}, 2, members=None).shape_id == shape.shape_id
    with pytest.raises(AssertionError, match="spans ratio twins"):
        build_shape_model(shape, [], {}, 2, members=[_USD_SHARE, _USD_SHARE_BY_CREDITOR])


@pytest.mark.parametrize("open_roles", [None, ["creditor"]], ids=["aggregate", "by-creditor"])
def test_a_ratio_answer_rates_its_unread_words_on_its_menu_reading(open_roles, monkeypatch):
    """The binder rates the words the coverage rule leaves unread on DT.CUR.USDL.ZS's
    answer at its place on the bind menu, the one shape the ratio and its twin derive,
    whichever denominator the election resolves it to."""
    binder = RatingBinder(GeminiBinder())
    part = ParsedPart(
        variable_text="lending share",
        entities=[ParsedEntity(text="Kenya")],
        source_code=_USDL,
        open_roles=open_roles,
    )

    answer = _answer(part, monkeypatch, binder=binder)

    assert answer.status == "definite", answer
    assert [request.shape_index for request in binder.requests] == [0]


# Each code's aggregate and by-creditor StatVar: DT.DOD.DPPG.CD's stocks and
# DT.CUR.USDL.ZS's shares of them.
_CODE_PAIRS = {
    _DPPG: (_PPG_STOCK, _PPG_STOCK_BY_CREDITOR),
    _USDL: (_USD_SHARE, _USD_SHARE_BY_CREDITOR),
}


def _parity_outcome(
    answer,
) -> tuple[str, str | None, frozenset[frozenset[str]] | None, tuple[str, ...]]:
    """An answer's status, its no_data reason, the role sets of the members it mints, and the
    places its identity binds as creditors (the origin)."""
    if answer.status == "no_data":
        return answer.status, answer.no_data.reason, None, ()
    reason = None
    roles = frozenset(
        frozenset(
            name
            for name in (_ROLE_NAMES[member].donor, _ROLE_NAMES[member].recipient)
            if name is not None
        )
        for member in _minted_members(answer.spec)
    )
    origin = tuple(answer.spec.definition.identity.entities.get("origin", ()))
    return answer.status, reason, roles, origin


_DEBTOR = frozenset({frozenset(_RECIPIENT)})
_CREDITOR_AND_DEBTOR = frozenset({frozenset(_PROVIDER_RECIPIENT)})
# Which of a code's two StatVars (`_CODE_PAIRS`) the coverage holds no observations of.
_AGGREGATE_UNOBSERVED = (0,)
_BY_CREDITOR_UNOBSERVED = (1,)


@pytest.mark.parametrize(
    ("entities", "open_roles", "unobserved", "outcome"),
    [
        ([("Kenya", "to")], None, (), ("definite", None, _DEBTOR, ())),
        ([("Kenya", "to")], ["creditor"], (), ("definite", None, _CREDITOR_AND_DEBTOR, ())),
        (
            [("Kenya", "to"), ("China", "from")],
            None,
            (),
            ("definite", None, _CREDITOR_AND_DEBTOR, (_CHN,)),
        ),
        (
            [("Kenya", "to"), ("China", None)],
            None,
            (),
            ("definite", None, _CREDITOR_AND_DEBTOR, (_CHN,)),
        ),
        (
            [("Kenya", "to"), ("China", None)],
            None,
            _BY_CREDITOR_UNOBSERVED,
            ("no_data", "role_not_resolved", None, ()),
        ),
        ([("Kenya", None)], None, (), ("definite", None, _DEBTOR, ())),
        ([("Kenya", "to")], None, _AGGREGATE_UNOBSERVED, ("no_data", "no_observations", None, ())),
    ],
    ids=[
        "no-open-role",
        "open-creditor",
        "directed-creditor",
        "undirected-creditor",
        "undirected-creditor-unobserved",
        "undirected-place",
        "aggregate-unobserved",
    ],
)
def test_a_ratio_code_answers_as_the_stock_code_it_divides_by(
    entities, open_roles, unobserved, outcome, monkeypatch
):
    """DT.CUR.USDL.ZS's shares divide by DT.DOD.DPPG.CD's stocks, and its by-creditor share
    by the by-creditor stock. Asked alike, the ratio code answers as the stock code does: the
    same status, no_data reason, role set of the members it mints and creditors it binds.
    The stock is the oracle; `outcome` pins what it answers.

    China named without a direction beside Kenya as debtor takes the creditor side the
    debtor leaves free where the coverage holds a by-creditor series with China there (the
    `complement` rule of `undirected.settle_undirected_axis`). Without that series no rule
    settles China's side and no reading holds data on it, so the part refuses
    `role_not_resolved`."""

    def answered(code: str):
        part = ParsedPart(
            variable_text=code,
            entities=[ParsedEntity(text=text, role_text=role) for text, role in entities],
            source_code=code,
            open_roles=open_roles,
        )
        dark = tuple(_CODE_PAIRS[code][i] for i in unobserved)
        return _parity_outcome(_answer(part, monkeypatch, unobserved=dark))

    stock = answered(_DPPG)

    assert stock == outcome
    assert answered(_USDL) == stock


@pytest.mark.parametrize("open_roles", [None, ["creditor"]], ids=["aggregate", "by-creditor"])
def test_a_ratio_code_answers_the_base_its_words_name(open_roles, monkeypatch):
    """A question naming the PPG debt stock as the base of DT.CUR.USDL.ZS answers the share
    the roles elect: the share by creditor divides by the by-creditor stock, whose role
    total is the stock named (`quantity.check_denominator`)."""
    base = "PPG debt stock"
    part = ParsedPart(
        variable_text=f"US dollar share of {base}",
        entities=[ParsedEntity(text="Kenya")],
        source_code=_USDL,
        open_roles=open_roles,
        quantity=ParsedQuantity(form="share", base=base),
    )

    answer = _answer(part, monkeypatch, _BindLLM())

    assert answer.status == "definite", answer
    assert _minted_members(answer.spec) == {_USD_SHARE_BY_CREDITOR if open_roles else _USD_SHARE}
    assert "denominator_unverified" not in {warning.code for warning in answer.warnings}


def _named(denominator: str) -> NamedDenominator:
    return NamedDenominator(ref=GraphRef(ref=denominator, label=denominator), base_words="debt")


@pytest.mark.parametrize(
    ("family", "denominator", "named", "expected"),
    [
        (True, _PPG_STOCK, _PPG_STOCK, "matches"),
        (True, _PPG_STOCK_BY_CREDITOR, _PPG_STOCK, "matches"),
        (True, _PPG_STOCK, _PPG_STOCK_BY_CREDITOR, "refused"),
        (True, None, _PPG_STOCK_BY_CREDITOR, "matches"),
        (False, _PPG_STOCK, _PPG_STOCK, "matches"),
        (False, _PPG_STOCK, _PPG_STOCK_BY_CREDITOR, "refused"),
        (False, _PPG_STOCK_BY_CREDITOR, _PPG_STOCK_BY_CREDITOR, "matches"),
        (False, _PPG_STOCK_BY_CREDITOR, _PPG_STOCK, "refused"),
    ],
    ids=[
        "family-aggregate-names-base",
        "family-by-creditor-names-base",
        "family-aggregate-names-by-creditor-stock",
        "family-unresolved-names-by-creditor-stock",
        "pair-aggregate-names-its-own",
        "pair-aggregate-names-by-creditor-stock",
        "pair-by-creditor-names-its-own",
        "pair-by-creditor-names-stock",
    ],
)
def test_a_named_denominator_holds_each_ratio_class_to_its_base(
    family, denominator, named, expected, bind_catalogue, monkeypatch
):
    """DT.CUR.USDL.ZS's shares as one ratio family (`dfo_data_tools.indexes.code_index.views.ratio_twins`) divide by one
    base, the PPG stock, so that stock named matches either class once the election resolves
    it (`bound_values.on_ratio_class`), and the by-creditor stock named refuses the
    aggregate share, matching only the shape still spanning both classes. An index holding
    no row of the by-creditor stock keeps the shares apart as two bases, each matching its
    own denominator alone (`quantity.check_denominator`)."""
    if not family:
        _serving_index(monkeypatch, _listing(_PPG_STOCK, _USD_SHARE, _USD_SHARE_BY_CREDITOR))
    bind_catalogue(_holding())
    shapes = derive_shapes(confirmed_svs=[_USD_SHARE, _USD_SHARE_BY_CREDITOR], graph=_graph())
    if family:
        (shape,) = shapes
        if denominator is not None:
            ratio = shape_ratio_twins(shape)
            (ratio_class,) = (c for c in ratio.classes if c.denominator == denominator)
            shape = on_ratio_class(shape, ratio_class)
    else:
        (shape,) = (s for s in shapes if s.meas_denom_dcid == denominator)

    assert shape.meas_denom_dcid == (denominator or _PPG_STOCK)
    assert check_denominator(shape, _named(named)) == expected


# A share of another quantity over the by-creditor PPG stock: no class of DT.CUR.USDL.ZS's
# ratio family, so it puts the by-creditor stock on the quantity read's list.
_FLOW_SHARE_BY_CREDITOR = (
    f"Amount_FinancialFlow_Disbursement_ByCreditor_AsAFractionOf_{_PPG_STOCK_BY_CREDITOR}"
)


@pytest.mark.parametrize("beside", [True, False], ids=["flow-share-beside", "ratio-shape-alone"])
@pytest.mark.parametrize(
    ("named", "open_roles", "elected"),
    [
        (_PPG_STOCK_BY_CREDITOR, None, None),
        (_PPG_STOCK_BY_CREDITOR, ["creditor"], _USD_SHARE_BY_CREDITOR),
        (_PPG_STOCK, None, _USD_SHARE),
    ],
    ids=["by-creditor-stock-aggregate-elected", "by-creditor-stock-creditor-open", "stock"],
)
def test_a_ratio_code_refuses_a_by_creditor_base_its_roles_do_not_elect(
    named, open_roles, elected, beside, monkeypatch
):
    """A question naming the by-creditor PPG stock as the base of DT.CUR.USDL.ZS refuses
    denominator_not_available when no open role elects the aggregate share, which divides by
    the PPG stock: an aggregate never answers for a named by-creditor stock. With the
    creditor open the share by creditor answers it, and the PPG stock named answers the
    aggregate, neither warning `denominator_unverified`. The quantity read matches the
    by-creditor stock whether another share on the menu divides by it or the ratio's one
    shape is the menu, which divides by each class's denominator, its base's first
    (`quantity.statvar_denominators`)."""
    if beside:
        member_detection = interpret.member_detection
        monkeypatch.setattr(
            interpret,
            "member_detection",
            lambda members: member_detection([*members, _FLOW_SHARE_BY_CREDITOR]),
        )
    nodes = {
        _FLOW_SHARE_BY_CREDITOR: {
            "label": "Disbursements as a share of PPG debt by creditor",
            "arcs": _arcs(
                "Disbursements as a share of PPG debt by creditor",
                _PROVIDER_RECIPIENT,
                {"financialFlowType": "Disbursement"},
                "OTHER.CODE",
                denominator=_PPG_STOCK_BY_CREDITOR,
            ),
        }
    }
    base = {_PPG_STOCK: "PPG debt stock", _PPG_STOCK_BY_CREDITOR: "PPG debt stock by creditor"}[
        named
    ]
    part = ParsedPart(
        variable_text=f"US dollar share of {base}",
        entities=[ParsedEntity(text="Kenya")],
        source_code=_USDL,
        open_roles=open_roles,
        quantity=ParsedQuantity(form="share", base=base),
    )

    answer = _answer(part, monkeypatch, _BindLLM(), nodes=nodes)

    if elected is None:
        assert answer.status == "no_data", answer
        assert answer.no_data.reason == "denominator_not_available"
    else:
        assert answer.status == "definite", answer
        assert _minted_members(answer.spec) == {elected}
        assert "denominator_unverified" not in {warning.code for warning in answer.warnings}


# WEO files its GDP StatVar under two codes: NGDPD in US dollars and NGDP in each place's
# national currency (`dfo_data_tools.indexes.code_index.model.declarations.SOURCE_CODE_UNITS`). WEO publishes GDP in US
# dollars everywhere and in national currency where it has one; the graph names Panama's
# currency the balboa, which WEO does not publish, and no currency names World. Ghana's GDP
# here is held only in cedis.
_WEO = "provenance/IMFWorldEconomicOutlook"
_WEO_GDP = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_WEO_PLACES = {
    "Kenya": "country/KEN",
    "United States": "country/USA",
    "France": "country/FRA",
    "Panama": "country/PAN",
    "Ghana": "country/GHA",
    "World": "Earth",
}
_WEO_UNITS = {
    "country/KEN": ("CurrencyUSD", "CurrencyKES"),
    "country/USA": ("CurrencyUSD",),
    "country/FRA": ("CurrencyUSD", "CurrencyEUR"),
    "country/PAN": ("CurrencyUSD",),
    "country/GHA": ("CurrencyGHS",),
    "Earth": ("CurrencyUSD",),
}
_NATIONAL_CURRENCIES = {
    "country/KEN": "KES",
    "country/USA": "USD",
    "country/FRA": "EUR",
    "country/PAN": "PAB",
    "country/GHA": "GHS",
}
_WEO_CODES = [
    SourceCodeRow(
        provenance=_WEO,
        code="NGDP",
        dcids=(_WEO_GDP,),
        unit=NationalCurrency(role="observationAbout"),
    ),
    SourceCodeRow(provenance=_WEO, code="NGDPD", dcids=(_WEO_GDP,), unit="CurrencyUSD"),
]


def _weo_index() -> CodeIndex:
    """An index listing WEO's GDP StatVar under WEO, which files it under `_WEO_CODES`, as
    the release lists WEO."""
    return CodeIndex(
        stamp=_STAMP,
        declarations=(),
        codes=(),
        statvars=(),
        listed_statvars=[
            StatVarRow(
                dcid=_WEO_GDP,
                population_type="EconomicActivity",
                measured_property="amount",
                stat_type="measuredValue",
                measurement_qualifier="Nominal",
                measurement_denominator=None,
                observation_properties=(),
                constraint_properties={"activitySource": "GrossDomesticProduction"},
                datasets=(_WEO,),
            )
        ],
        source_codes=_WEO_CODES,
    )


class _AdmittingGraph(FakeGraph):
    """A `FakeGraph` whose facet reads admit only the facets the bound catalogue admits
    (`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.admit_facets`), as the deployment's graph client does, so a
    read under `scoped_reads` sees only its scope's provenances."""

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        facets = super().observation_facets(
            stat_var=stat_var, entity=entity, needs_dates=needs_dates
        )
        return admit_facets(current_catalogue(), facets, stat_var=stat_var, entity=entity)


def _weo_graph(
    others: Mapping[str, Sequence[tuple[str, str]]] = MappingProxyType({}),
    years: Mapping[str, range] = MappingProxyType({}),
) -> FakeGraph:
    """WEO's GDP StatVar, carrying both codes, with a facet per unit `_WEO_UNITS` names at
    each place, over the years `years` gives its unit, 2020 to 2022 by default, and at each
    place of `others` a facet of each (provenance, unit) it lists, with more observations
    than WEO's, so an election by coverage prefers it."""
    arcs = {
        "name": {"nodes": [{"value": "Gross domestic product"}]},
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "constraintProperties": {"nodes": [{"dcid": "activitySource"}]},
        "activitySource": {"nodes": [{"dcid": "GrossDomesticProduction"}]},
        "sourceIndicatorCode": {"nodes": [{"value": "NGDP"}, {"value": "NGDPD"}]},
    }
    return _AdmittingGraph(
        nodes={
            _WEO_GDP: {"label": "Gross domestic product", "arcs": arcs},
            **{dcid: {"label": name, "type": "Country"} for name, dcid in _WEO_PLACES.items()},
        },
        obs={
            f"{_WEO_GDP}|{place}": [
                {
                    "earliestDate": str(span[0]),
                    "latestDate": str(span[-1]),
                    "obsCount": len(span),
                    "dates": [str(year) for year in span],
                    "values": [float(year) for year in span],
                    "provenanceId": _WEO,
                    "unit": unit,
                    "facetId": f"weo-{unit}",
                }
                for unit in units
                for span in [years.get(unit, range(2020, 2023))]
            ]
            + [
                {
                    "earliestDate": "2010",
                    "latestDate": "2023",
                    "obsCount": 14,
                    "dates": [str(year) for year in range(2010, 2024)],
                    "values": [9.0] * 14,
                    "provenanceId": provenance,
                    "unit": unit,
                    "facetId": f"other-{unit}",
                }
                for provenance, unit in others.get(place, ())
            ]
            for place, units in _WEO_UNITS.items()
        },
        resolve=_WEO_PLACES,
    )


def _weo_answer(
    code: str,
    places: Sequence[str],
    monkeypatch: pytest.MonkeyPatch,
    unit_text: str | None = None,
    others: Mapping[str, Sequence[tuple[str, str]]] = MappingProxyType({}),
    *,
    years: Mapping[str, range] = MappingProxyType({}),
    time_text: str | None = None,
):
    """The answer to GDP under `code` at `places`, stating `unit_text` and `time_text`,
    through the parsed door, with each place's national currency loaded and the facets of
    other provenances `others` names beside WEO's, over `years` (`_weo_graph`)."""
    from dfo_apis.search.retrieval.units.conversion_catalogue import (
        ConversionCatalogue,
        bound_conversion_catalogue,
    )

    _serving_index(monkeypatch, _weo_index())
    graph = _weo_graph(others, years)
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType(_NATIONAL_CURRENCIES),
        default_base_year=2024,
    )
    part = ParsedPart(
        variable_text="GDP",
        entities=[ParsedEntity(text=place) for place in places],
        source_code=code,
        unit_text=unit_text,
        time_text=time_text,
    )
    with bound_conversion_catalogue(catalogue):
        response = asyncio.run(
            resolve_async(
                ResolveRequest(input=ParsedInput(parts=[part])),
                graph=graph,
                resolver=make_resolver(graph),
                llm=_BindLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=member_walk_reader(graph),
            )
        )
    (answer,) = response.parts
    return answer


@pytest.mark.parametrize(
    ("code", "places", "unit_text", "binding", "served", "gaps"),
    [
        (
            "NGDPD",
            ["Kenya"],
            None,
            {"state": "value", "ref": "CurrencyUSD"},
            "CurrencyUSD",
            [],
        ),
        (
            "NGDPD",
            ["Kenya"],
            "US dollars",
            {"state": "value", "ref": "CurrencyUSD"},
            "CurrencyUSD",
            [],
        ),
        (
            "NGDP",
            ["Kenya"],
            None,
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyKES",
            [],
        ),
        (
            "NGDP",
            ["United States"],
            None,
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyUSD",
            [],
        ),
        (
            "NGDP",
            ["Kenya", "World"],
            None,
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyKES",
            ["World"],
        ),
        (
            "NGDP",
            ["Kenya"],
            "current prices",
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyKES",
            [],
        ),
        (
            "NGDP",
            ["Kenya"],
            "Kenyan shillings",
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyKES",
            [],
        ),
        (
            "NGDP",
            ["United States"],
            "US dollars",
            {"state": "value", "national_currency": {"role": "observationAbout"}},
            "CurrencyUSD",
            [],
        ),
        (
            "NGDPD",
            ["Kenya", "Ghana"],
            None,
            {"state": "value", "ref": "CurrencyUSD"},
            "CurrencyUSD",
            ["Ghana"],
        ),
        (
            "NGDPD",
            ["United States"],
            "local currency",
            {"state": "value", "ref": "CurrencyUSD"},
            "CurrencyUSD",
            [],
        ),
    ],
    ids=[
        "ngdpd",
        "ngdpd-in-us-dollars",
        "ngdp",
        "ngdp-usa",
        "ngdp-with-a-gap",
        "ngdp-at-current-prices",
        "ngdp-kenya-in-shillings",
        "ngdp-usa-in-us-dollars",
        "ngdpd-with-a-gap",
        "ngdpd-usa-in-local-currency",
    ],
)
def test_a_code_pinning_a_unit_answers_in_it_and_stands_for_its_series(
    code, places, unit_text, binding, served, gaps, monkeypatch
):
    """WEO's GDP StatVar carries NGDP and NGDPD, so neither shares its variable in the unit
    it pins: the part binds the unit facet to the pin, serves each place in it unconverted,
    and its Spec marks the code exact. A place with no facet in its own currency is left
    out, and the answer departs `entity_unavailable` naming it."""
    answer = _weo_answer(code, places, monkeypatch, unit_text)

    assert answer.status == "definite", answer
    spec = answer.spec
    identity = spec.model_dump(mode="json", exclude_none=True)["definition"]["identity"]
    assert identity["facets"] == {"unit": binding, "provenance": {"state": "value", "ref": _WEO}}
    assert spec.resolved.facets["unit"].ref == served
    assert {(c.code, c.exact) for c in spec.resolved.stat_vars.source_codes} == {
        ("NGDP", code == "NGDP"),
        ("NGDPD", code == "NGDPD"),
    }
    assert [d.asked for d in answer.departures if d.code == "entity_unavailable"] == gaps


@pytest.mark.parametrize(
    ("code", "places", "unit_text", "reason", "unit_words"),
    [
        ("NGDP", ["World"], None, "facet_not_available", None),
        ("NGDPD", ["France"], "euros", "source_code_not_held", "in US dollars"),
        ("NGDP", ["Kenya"], "US dollars", "source_code_not_held", "in each place's own currency"),
        (
            "NGDP",
            ["Kenya", "United States"],
            "US dollars",
            "source_code_not_held",
            "in each place's own currency",
        ),
        ("NGDPD", ["Kenya"], "constant 2015 US dollars", "source_code_not_held", "in US dollars"),
        ("NGDPD", ["Ghana"], None, "facet_not_available", None),
        ("NGDPD", ["Kenya"], "local currency", "source_code_not_held", "in US dollars"),
        ("NGDPD", ["Kenya"], "constant prices", "source_code_not_held", "in US dollars"),
    ],
    ids=[
        "ngdp-world-alone",
        "ngdpd-in-euros",
        "ngdp-in-us-dollars",
        "ngdp-kenya-and-usa-in-us-dollars",
        "ngdpd-in-constant-us-dollars",
        "ngdpd-ghana-alone",
        "ngdpd-kenya-in-local-currency",
        "ngdpd-at-constant-prices-with-no-base-year-read",
    ],
)
def test_a_code_pinning_a_unit_refuses_another_unit_or_no_place_in_it(
    code, places, unit_text, reason, unit_words, monkeypatch
):
    """A stated unit naming another currency than the code's pin refuses, naming the
    code's unit, and never converts. A code whose places hold no facet in its pinned unit
    refuses as no data in that unit. A pinned part never reads the default base year."""
    import search.engine.region.phase_place_materialise as phase

    def _unread(*args, **kwargs):
        raise AssertionError("a pinned part read the default base year")

    monkeypatch.setattr(phase, "declared_base_year", _unread)
    answer = _weo_answer(code, places, monkeypatch, unit_text)

    assert answer.status == "no_data", answer
    assert answer.no_data.reason == reason
    if unit_words is not None:
        assert answer.no_data.source_terms == [code]
        assert f'"{code}" of "{_WEO}" names its values {unit_words}' in answer.no_data.message


@pytest.mark.parametrize("asked", ["2020", "2016"])
def test_a_code_pin_states_its_own_unit_s_years_for_a_window_outside_them(asked, monkeypatch):
    """Kenya's GDP runs 2017 to 2019 in US dollars and 2020 to 2022 in shillings. NGDPD
    reads only the US dollar series, so a year outside it answers the window gap, naming
    the years it runs, whether the shilling series holds that year or not."""
    years = {"CurrencyUSD": range(2017, 2020), "CurrencyKES": range(2020, 2023)}
    answer = _weo_answer("NGDPD", ["Kenya"], monkeypatch, years=years, time_text=asked)

    assert answer.status == "no_data", answer
    assert answer.no_data.reason == "no_observations"
    (departure,) = answer.departures
    assert (departure.code, departure.asked) == ("year_unavailable", asked)
    assert "2017 to 2019" in departure.text, departure.text


_DAC1 = "provenance/OECDDAC1"


@pytest.mark.parametrize("place", ["country/KEN", "country/USA", "Earth"])
def test_a_national_currency_pin_reads_the_facets_a_mint_of_its_binding_serves(place):
    """NGDP's pin holds Search's facet reads to each place's national currency
    (`pipeline._unit_hold`, `admit_facets`), and a Datasets mint of the identity's
    national-currency binding narrows its probe (`narrow_to_currencies`): at Kenya, the
    United States and World the two keep the same facets, which are none at World."""
    from dfo_apis.search.binding.source_code import SeriesCodeMembers
    from dfo_apis.search.retrieval.units.conversion_catalogue import (
        ConversionCatalogue,
        bound_conversion_catalogue,
    )
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, unit_held_reads
    from dfo_data_tools.materialise.facets.candidates import (
        NationalCurrency as MintNationalCurrency,
    )
    from dfo_data_tools.materialise.facets.facets import subject_probe
    from dfo_data_tools.materialise.facets.national_currency import narrow_to_currencies
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

    graph = _weo_graph(others={place: [(_DAC1, "CurrencyKES"), (_DAC1, "CurrencyUSD")]})
    published = FakeGraph.observation_facets(graph, stat_var=_WEO_GDP, entity=place)
    code = SeriesCodeMembers(
        code="NGDP",
        provenance=_WEO,
        dcids=(_WEO_GDP,),
        unit=NationalCurrency(role="observationAbout"),
    )
    conversion = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType(_NATIONAL_CURRENCIES),
        default_base_year=2024,
    )
    with (
        bound_conversion_catalogue(conversion),
        bound_catalogue(FakeCatalogue()),
        unit_held_reads(pipeline._unit_hold(code)),
    ):
        searched = graph.observation_facets(stat_var=_WEO_GDP, entity=place)
    minted, _gaps = narrow_to_currencies(
        subject_probe({place: published}, [place]),
        MintNationalCurrency(role="observationAbout"),
        codes={p: frozenset({iso}) for p, iso in _NATIONAL_CURRENCIES.items()},
    )

    served = [facet.facet_id for facet in searched]
    assert served == [facet.facet_id for facet in minted.by_place.get(place, ())]
    assert bool(served) == (place != "Earth")
    assert len(published) > len(served)


@pytest.mark.parametrize("code", ["NGDPD", "NGDP"])
def test_a_code_part_reads_only_its_own_source(code, monkeypatch):
    """A part naming a code and no source reads only the provenance that files the code, as
    one naming that source does, and its identity binds that provenance: another source's
    facet of the code's StatVar, in the pinned unit and with more data, never serves it."""
    others = {"country/KEN": [(_DAC1, "CurrencyUSD"), (_DAC1, "CurrencyKES")]}
    answer = _weo_answer(code, ["Kenya"], monkeypatch, others=others)

    assert answer.status == "definite", answer
    spec = answer.spec
    assert spec.resolved.facets["provenance"].ref == _WEO
    assert spec.definition.identity.facets["provenance"].ref == _WEO


def test_a_code_pin_answers_unit_text_whose_currency_the_deployment_default_fills(monkeypatch):
    """Unit text stating only a price basis leaves its currency to the deployment default,
    which states nothing against the pin: "NGDPD at current prices" answers in US dollars
    on a deployment whose default currency is the euro."""
    import dfo_apis.search.runtime.config as config

    monkeypatch.setattr(
        config, "SETTINGS", config.settings().model_copy(update={"unit_default_currency": "EUR"})
    )
    answer = _weo_answer("NGDPD", ["Kenya"], monkeypatch, "current prices")

    assert answer.status == "definite", answer
    assert answer.spec.resolved.facets["unit"].ref == "CurrencyUSD"


def test_a_national_currency_pin_on_another_role_binds_no_hold():
    """A national-currency pin naming a role other than the subject's binds no hold, and so
    reads no conversion catalogue, of which none is loaded here: the shape phase refuses it
    (`pipeline._phase_unit_hold_shape`)."""
    code = SeriesCodeMembers(
        code="NGDP",
        provenance=_WEO,
        dcids=(_WEO_GDP,),
        unit=NationalCurrency(role="destination"),
    )

    assert pipeline._unit_hold(code) is None


@pytest.mark.parametrize(
    ("members", "held", "scope", "roles", "failed"),
    [
        (("A", "B"), ("A", "B"), False, None, ["reads 2 variables"]),
        # A mint counts the resolved members, so one holding no facet still counts.
        (("A", "B"), ("A",), False, None, ["reads 2 variables"]),
        (("A",), ("A",), True, None, ["reads over a default place scope"]),
        (("A",), ("A",), False, SimpleNamespace(), ["binds roles beyond observationAbout"]),
        (("A",), ("A",), False, None, []),
    ],
    ids=["several-variables", "several-variables-one-held", "default-scope", "roles", "served"],
)
def test_a_national_currency_refusal_states_only_the_conditions_its_plan_fails(
    members, held, scope, roles, failed
):
    """`facets.national_currency_unservable` names each condition the plan fails and no
    other, so a scope-defaulted read of one variable never reads "reads 1 variables". The
    detail is the one place the conditions are stated. `held` are the members holding a
    facet in the read."""
    from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
    from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
    from dfo_apis.search.retrieval.plans.plan_series import PlanSeries
    from search.engine.region.facets import national_currency_unservable

    plan = PairPlan(
        members=members,
        years=None,
        series=tuple(
            PlanSeries(
                stat_var=member,
                role_tuple=(("observationAbout", "country/KEN"),),
                candidates=(
                    Facet(
                        obs_count=1,
                        earliest_date="2020",
                        latest_date="2020",
                        facet_id=f"f-{member}",
                        unit="CurrencyKES",
                    ),
                ),
            )
            for member in held
        ),
        scope=scope,
        roles=cast(Any, roles),
        declared=NO_DECLARED_POLICIES,
    )

    refusal = national_currency_unservable(plan)

    if not failed:
        assert refusal is None
        return
    assert refusal is not None
    assert refusal.code == "facet_binding_unsupported"
    stated = (refusal.detail or str(refusal)).split("; this answer ", 1)[1]
    assert stated == " and ".join(failed)


@pytest.mark.parametrize(
    ("unit", "declared_roles", "refused"),
    [
        ("CurrencyUSD", ("observationAbout",), False),
        (NationalCurrency(role="observationAbout"), ("observationAbout",), False),
        ("CurrencyUSD", ("donor", "recipient"), True),
        (NationalCurrency(role="observationAbout"), ("donor", "recipient"), True),
        (NationalCurrency(role="recipient"), ("observationAbout",), True),
    ],
    ids=[
        "unit-subject",
        "national-subject",
        "unit-role-bearing",
        "national-role-bearing",
        "national-other-role",
    ],
)
def test_a_unit_pin_refuses_a_shape_its_hold_does_not_reach(
    unit, declared_roles, refused, monkeypatch
):
    """A hold admits facets by place, which a role-bearing read does not reach through, so a
    part whose code pins a unit refuses `facet_binding_unsupported` on a role-bearing shape,
    or under a national-currency pin naming a role other than the subject's
    (`pipeline._phase_unit_hold_shape`). A subject-only shape under either pin reads on."""
    calls: list[tuple[str, str]] = []

    def _record(_state, code, *, pointer, **_kwargs):
        calls.append((code, pointer))
        return "refused"

    monkeypatch.setattr(pipeline, "_unsupported", _record)
    state = SimpleNamespace(
        source_code=SeriesCodeMembers(code="NGDP", provenance=_WEO, dcids=(_WEO_GDP,), unit=unit),
        shape_draft=SimpleNamespace(declared_roles=declared_roles),
        code_unit=None,
        var_usage=None,
    )

    result = asyncio.run(pipeline._phase_unit_hold_shape(cast(ResolveState, state)))

    assert (result is not None) == refused
    assert calls == ([("facet_binding_unsupported", "/identity/facets/unit")] if refused else [])


@pytest.mark.parametrize(
    ("candidate_places", "emptied"),
    [(None, False), (["country/GHA"], True), (["country/GHA", "country/KEN"], False)],
    ids=["elected-places", "candidate-places-emptied", "candidate-place-kept"],
)
def test_a_unit_pin_judges_emptied_places_by_the_candidate_it_answers_for(
    candidate_places, emptied
):
    """A part whose code pins a unit refuses `facet_not_available` when the pin emptied
    every place it reads (`ResolveState.emptied_by_unit_pin`), and for a candidate those are
    the candidate's places: the hold emptied Ghana and kept Kenya, the elected shape reads
    Kenya, and a candidate reading Ghana alone was emptied."""
    from dfo_data_tools.indexes.binding.catalogue import (
        bound_catalogue,
        note_unit_emptied,
        unit_held_reads,
    )
    from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitRefHold
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

    def _place(dcids):
        return SimpleNamespace(
            roles=SimpleNamespace(roles=tuple((dcid, "observationAbout") for dcid in dcids))
        )

    state = SimpleNamespace(
        source_code=SeriesCodeMembers(
            code="NGDPD", provenance=_WEO, dcids=(_WEO_GDP,), unit="CurrencyUSD"
        ),
        place=_place(["country/KEN"]),
    )
    candidate = (
        None if candidate_places is None else SimpleNamespace(place=_place(candidate_places))
    )
    with (
        bound_catalogue(FakeCatalogue()),
        unit_held_reads(
            UnitRefHold(units=frozenset({"CurrencyUSD"}), stat_vars=frozenset({_WEO_GDP}))
        ),
    ):
        note_unit_emptied(_WEO_GDP, "country/GHA")
        judged = ResolveState.emptied_by_unit_pin(cast(ResolveState, state), cast(Any, candidate))

    assert judged is emptied


_FERTILITY = "SP.DYN.TFRT.IN"
_FERTILITY_VARIABLE = "worldBank/SP_DYN_TFRT_IN"
_POVERTY_VARIABLE = "worldBank/5_51_01_01_poverty"
_WDI_ROW = ProvenanceRow(
    id=WORLD_BANK_PROVENANCE,
    data_commons=BASE,
    source=SourceRef(ref="dc/s/WorldBank", label="World Bank"),
    name="World Bank Datasets",
    url="https://datacatalog.worldbank.org",
)
_CENSUS_ROW = replace(_WDI_ROW, id="dc/base/Census", name="Census")
# The provenance "WDI" names, which lists none of the `worldBank/` variables.
_NAMED_WDI_ROW = replace(
    _WDI_ROW,
    id=WDI_PROVENANCE,
    name="World Development Indicators",
    dataset=DatasetRef(ref="dc/d/WDI", label="World Development Indicators"),
)


def _wdi_catalogue(**changes: Any) -> CatalogueSnapshot:
    """A catalogue of two World Bank variables, one of which a census publishes too, and a
    third that only the census publishes."""
    held: dict[str, Any] = {
        "provenances": [_WDI_ROW, _CENSUS_ROW, _NAMED_WDI_ROW],
        "base_variables": {
            _FERTILITY_VARIABLE: ([_CENSUS_ROW.id, WORLD_BANK_PROVENANCE], [_KEN]),
            _POVERTY_VARIABLE: ([WORLD_BANK_PROVENANCE], [_KEN]),
            "worldBank/SP_ONLY_CENSUS": ([_CENSUS_ROW.id], [_KEN]),
        },
        "scan_places": [_KEN],
    }
    return restrictive_catalogue(**(held | changes))


def _wdi_answer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_code: str | None = _FERTILITY,
    variable: str = _FERTILITY_VARIABLE,
    sources: Sequence[SourceMention] = (),
    llm: _BindLLM | None = None,
):
    """The answer to a part naming `_FERTILITY` for Kenya, whose variable the graph describes
    as the World Bank import does: it measures a property of its own dcid."""
    facet = {
        "earliestDate": "2020",
        "latestDate": "2022",
        "obsCount": 3,
        "provenanceId": WORLD_BANK_PROVENANCE,
    }
    graph = FakeGraph(
        nodes={
            variable: {
                "label": "Fertility rate, total (births per woman)",
                "arcs": {
                    "name": {"nodes": [{"value": "Fertility rate, total (births per woman)"}]},
                    "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                    "populationType": {"nodes": [{"dcid": "Person"}]},
                    "measuredProperty": {"nodes": [{"dcid": variable}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                },
            },
            _KEN: {"label": "Kenya", "type": "Country"},
        },
        obs={f"{variable}|{_KEN}": [facet]},
        resolve={"Kenya": _KEN},
        detect={_FERTILITY: {"svs": [variable]}},
    )
    patch_coverage(monkeypatch, [], role_names={}, facet_metadata={})
    response = asyncio.run(
        resolve_async(
            ResolveRequest(
                input=ParsedInput(
                    parts=[
                        ParsedPart(
                            variable_text=source_code or _FERTILITY,
                            entities=[ParsedEntity(text="Kenya")],
                            source_code=source_code,
                            sources=list(sources),
                        )
                    ]
                )
            ),
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or _BindLLM(),
            sdmx=FakeSdmxClient(observations={}),
        )
    )
    (answer,) = response.parts
    return answer


def test_a_world_bank_code_answers_from_its_variable_without_a_model_call(
    monkeypatch, search_settings, bind_catalogue
):
    """With `world_bank_series_codes` on, a WDI code answers from the variable whose dcid
    writes it, reads the World Bank alone, and needs no model to choose."""
    search_settings(world_bank_series_codes=True)
    bind_catalogue(_wdi_catalogue())
    llm = _BindLLM(ask="Variable does not match any candidate shape.")

    answer = _wdi_answer(monkeypatch, llm=llm)

    assert answer.status == "definite", answer.no_data
    identity = answer.spec.definition.identity
    assert identity.shape.measured_property == _FERTILITY_VARIABLE
    assert identity.facets["provenance"].ref == WORLD_BANK_PROVENANCE
    assert llm.prompts == []
    assert [d.code for d in answer.departures if d.code == "closest_match"] == []


def test_a_world_bank_code_refuses_while_the_setting_is_off(monkeypatch, bind_catalogue):
    bind_catalogue(_wdi_catalogue())

    answer = _wdi_answer(monkeypatch)

    assert (answer.status, answer.no_data.reason) == ("no_data", "source_code_not_held")


@pytest.mark.parametrize("words", ["WDI", "World Development Indicators"])
def test_wdi_beside_a_world_bank_code_means_the_provenance_listing_its_variable(
    monkeypatch, search_settings, bind_catalogue, words
):
    search_settings(world_bank_series_codes=True)
    bind_catalogue(_wdi_catalogue())

    named = _wdi_answer(monkeypatch, sources=[SourceMention(text=words)])
    left_out = _wdi_answer(monkeypatch, sources=[SourceMention(text=words, polarity="exclude")])

    assert named.status == "definite", named.no_data
    assert named.spec.definition.identity.facets["provenance"].ref == WORLD_BANK_PROVENANCE
    assert (left_out.status, left_out.no_data.reason) == ("no_data", "source_code_not_held")


@pytest.mark.parametrize(
    ("included", "excluded", "reason"),
    [
        ("WDI", "World Bank Datasets", "source_code_not_held"),
        # The exclusion leaves the part no source at all.
        ("World Bank Datasets", "WDI", "qualifier_not_bound"),
    ],
)
def test_a_code_left_no_source_by_two_wdi_names_refuses_its_part(
    monkeypatch, search_settings, bind_catalogue, included, excluded, reason
):
    """The catalogue lists the two names as separate sources, so naming one and excluding
    the other refuses the part and not the request."""
    search_settings(world_bank_series_codes=True)
    bind_catalogue(_wdi_catalogue())

    answer = _wdi_answer(
        monkeypatch,
        sources=[SourceMention(text=included), SourceMention(text=excluded, polarity="exclude")],
    )

    assert (answer.status, answer.no_data.reason) == ("no_data", reason)


def test_an_exclusion_that_moves_a_code_to_the_world_bank_is_applied(
    monkeypatch, search_settings, bind_catalogue
):
    """IDS and the World Bank list `_DEGG` here. Excluding IDS changes the variable that
    answers, so no warning says that the exclusion was not applied."""
    search_settings(world_bank_series_codes=True)
    ids_row = replace(_WDI_ROW, id=_IDS, data_commons=DFO, name="IDS")
    variable = "worldBank/DT_TDS_DEGG_CD"
    bind_catalogue(
        _wdi_catalogue(
            provenances=[_WDI_ROW, _NAMED_WDI_ROW, ids_row],
            base_variables={variable: ([WORLD_BANK_PROVENANCE], [_KEN])},
        )
    )

    answer = _wdi_answer(
        monkeypatch,
        source_code=_DEGG,
        variable=variable,
        sources=[SourceMention(ref=_IDS, polarity="exclude")],
    )

    assert answer.status == "definite", answer.no_data
    assert answer.spec.definition.identity.shape.measured_property == variable
    assert "query_qualifier_dropped" not in [w.code for w in answer.warnings]


@pytest.mark.parametrize("read", [False, True])
def test_a_world_bank_code_left_in_the_words_is_no_closest_match_only_where_codes_are_read(
    monkeypatch, search_settings, bind_catalogue, read
):
    """A part whose words are the code, with no `source_code`, recalls the variable by them."""
    search_settings(world_bank_series_codes=read)
    bind_catalogue(_wdi_catalogue())

    answer = _wdi_answer(monkeypatch, source_code=None)

    assert answer.status == "definite", answer.no_data
    assert ("closest_match" in [d.code for d in answer.departures]) is not read


@pytest.mark.parametrize(
    ("code", "allowed", "outcome"),
    [
        pytest.param(_FERTILITY, None, _FERTILITY_VARIABLE, id="held"),
        pytest.param("sp.dyn.tfrt.in", None, _FERTILITY_VARIABLE, id="any-case"),
        pytest.param("5.51.01.01.poverty", None, _POVERTY_VARIABLE, id="lower-case-dcid"),
        pytest.param("SP_DYN_TFRT_IN", None, _FERTILITY_VARIABLE, id="written-as-the-dcid"),
        pytest.param(_FERTILITY, {WORLD_BANK_PROVENANCE}, _FERTILITY_VARIABLE, id="named"),
        pytest.param(_FERTILITY, {_CENSUS_ROW.id}, "excluded", id="its-source-left-out"),
        pytest.param("SP.DYN.TFRT", None, "unknown", id="a-part-of-a-code"),
        pytest.param("SP.ONLY.CENSUS", None, "unknown", id="not-published-by-the-world-bank"),
        pytest.param(_DEGG, None, _AGGREGATE, id="the-index-holds-it"),
    ],
)
def test_a_world_bank_code_compiles_to_the_variable_its_dcid_writes(code, allowed, outcome):
    scope = None if allowed is None else SourceScope(allowed=frozenset(allowed), named=True)

    compiled = compile_part_code(
        code, scope=scope, index=get_index(), base_catalogue=_wdi_catalogue()
    )

    if isinstance(compiled, SourceCodeRefusal):
        assert compiled.cause == outcome
        # Both refusals tell the reader that the World Bank's codes are read.
        assert WORLD_BANK_PROVENANCE in [source.ref for source in compiled.sources]
    else:
        assert outcome in compiled.dcids


def test_a_refusal_of_a_world_bank_variable_names_the_world_bank_alone():
    """The index lists `_DEGG` under IDS too, which a part reading the World Bank did not read."""
    refusal = not_held(_DEGG, cause="not_served", index=get_index(), holder=WORLD_BANK_PROVENANCE)

    assert [source.ref for source in refusal.sources] == [WORLD_BANK_PROVENANCE]
