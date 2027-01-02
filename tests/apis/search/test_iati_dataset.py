"""Search elects IATI, an opt-in dataset of many publisher provenances, from the fixture index.

The dev graph's IATI StatVars declare `financingExtender` on the origin axis where the CRS declares
`financingProvider`. The recorded index holds the earlier import, so every test reads it under
`_extender_release`.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import functools
import gzip
import json
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from dfo_apis.search.binding.bind import ShapeRating
from dfo_apis.search.families.values.measure_election import expand_values
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_NO_POINTS
from dfo_apis.search.models.request import (
    ParsedInput,
    ParsedPart,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    ResolveResponse,
)
from dfo_apis.search.models.spec.observations import (
    omitted_observations,
)
from dfo_apis.search.models.spec.spec import NearestRealSpec, Relaxation
from dfo_apis.search.reading.matches.exclusion_admission import ExcludedItem, SourceRequest
from dfo_apis.search.reading.matches.source_scan import find_source_hits
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.render.tokens import plan_words
from dfo_apis.search.retrieval.clients.graph import (
    DetectedSV,
    late_families_of,
    with_rival_families,
)
from dfo_apis.search.retrieval.units.departures import (
    dataset_defaulted,
    measure_not_applied,
    spec_departure_facts,
)
from dfo_apis.search.runtime.degraded_reads import (
    note_degraded_read,
    note_lost_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import DefaultScopeIndexSourcedError, GraphInfraError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.sources import (
    SourceReference,
    SourceScope,
    build_source_dictionary,
    match_source_words,
    source_label,
)
from dfo_apis.v2.answer.projection import project, projection_context
from dfo_data_tools.indexes.binding.catalogue import (
    bound_catalogue,
    current_catalogue,
)
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.exchange.loader_checks import content_hash
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyWord, summable_axes
from dfo_data_tools.indexes.code_index.views.members import absent_member_reads_zero
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    DatasetRef,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
)
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.reshape import (
    ExpectedPopulation,
    RollupNotSummableError,
    Table,
    classify_columns,
    groupby_sum,
)
from dfo_data_tools.platform.vocabulary.columns import plural_noun, role_noun
from search.engine.conjoin import assemble_region
from search.engine.core import ResolveRecord
from search.engine.events import ResponseEvent
from search.engine.options.population import _widen_hierarchical_slots
from search.engine.region import phase_intake, phase_rank_bind, place_roles
from search.engine.region import pipeline as pipeline_module
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState, UnPool
from tests.apis.search.support._alternate_replay import assert_stand_in_replays
from tests.apis.search.support._binders import ReplyBinder
from tests.apis.search.support._builders import conjoin_spec, shape_five_tuple
from tests.apis.search.support._fake_coverage import CoverageRow, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_events, offline_resolve
from tests.apis.search.support._reading import date, entity
from tests.apis.search.support._source_scopes import part_scope
from tests.apis.search.test_aid_dataset_bind_e2e import (
    IMPUTED_LABEL,
    IMPUTED_LINES,
    ScriptedLLM,
    arcs,
    bound_slots,
    imputed_lines_coverage,
    name_dataset,
    resolve_scripted,
    response_specs,
    spec_sources,
)
from tests.apis.search.test_aid_dataset_bind_e2e import aid_graph as _aid_graph
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
)


IATI = "dataset/InternationalAidTransparencyInitiative"
CRS = "provenance/OECDCreditorReportingSystem"
FCDO = "provenance/IATIUKForeignCommonwealthAndDevelopmentOffice"
_SIDA = "provenance/IATISwedenThroughSwedishInternationalDevelopmentCooperationAgency"
_UNFPA_PROVENANCE = "provenance/IATIUnitedNationsPopulationFund"
_UNFPA = "UnitedNationsPopulationFund"
FCDO_PARTY = "ForeignCommonwealthAndDevelopmentOffice"
_SIDA_PARTY = "SwedishInternationalDevelopmentCooperationAgency"
KEN = "country/KEN"
UGA = "country/UGA"
GBR = "country/GBR"
_DISBURSEMENT = "IATITransactionType3"
_EXPENDITURE = "IATITransactionType4"
_DISBURSEMENTS_ALL = "IATITransactionTypeDisbursements"
_TRANSACTION_TYPE = "iatiTransactionType"
_SHARED = "CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModalityB01_CRSPurposeCode12240"
IATI_DISBURSEMENTS = f"Amount_FinancialFlow_Gross_Disbursement_{_DISBURSEMENT}_{_SHARED}_Nominal"
_IATI_EXPENDITURE = f"Amount_FinancialFlow_Gross_Disbursement_{_EXPENDITURE}_{_SHARED}_Nominal"
CRS_DISBURSEMENTS = f"Amount_FinancialFlow_Gross_Disbursement_{_SHARED}_Nominal"
DAC2A = "provenance/OECDDAC2A"
DAC2A_NET_ODA = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_YEARS = [2022, 2023, 2024]
# The coverage gives 2025 as the last year the CRS and DAC2a have and 2026 as IATI's.
_CRS_YEARS = [*_YEARS, 2025]
_IATI_YEARS = [*_CRS_YEARS, 2026]
_LIVE_DATASET = DatasetRef(ref=IATI, label="IATI data")
_LIVE_SOURCE = SourceRef(
    ref="dc/s/InternationalAidTransparencyInitiative",
    label="International Aid Transparency Initiative (IATI)",
)
_CRS_TO_KENYA: CoverageRow = (CRS_DISBURSEMENTS, "crs", GBR, KEN, _CRS_YEARS)


_INDEX_FIXTURE = Path(__file__).parents[2] / "fixtures" / "code_index" / "index.json.gz"
_PROVIDER = RoleNames(donor="financingProvider", recipient="financingRecipient")
_EXTENDER = RoleNames(donor="financingExtender", recipient="financingRecipient")


_PARENTS = {FCDO_PARTY: GBR, _SIDA_PARTY: "country/SWE"}


@functools.cache
def _extender_index(parents: tuple[tuple[str, str], ...] = tuple(_PARENTS.items())) -> CodeIndex:
    parent_of = dict(parents)
    with gzip.open(_INDEX_FIXTURE) as handle:
        document = json.load(handle)
    for party in document["parties"]:
        if party["dcid"] in parent_of:
            party["parent"] = parent_of[party["dcid"]]
    for row in document["statvars"]:
        if IATI in row["datasets"]:
            row["observation_properties"] = [
                _EXTENDER.donor if role == _PROVIDER.donor else role
                for role in row["observation_properties"]
            ]
    document["stamp"]["content_hash"] = content_hash(
        {key: value for key, value in document.items() if key != "stamp"}
    )
    return parse_index(document, source=_INDEX_FIXTURE)


@pytest.fixture
def _extender_release() -> Iterator[None]:
    release = current_release()
    views = dataclasses.replace(release.views, code_index=_extender_index())
    with bound_release(dataclasses.replace(release, views=views)):
        yield


def role_names(members: Sequence[str]) -> dict[str, RoleNames]:
    families = get_index().family_by_dcid
    return {dcid: _EXTENDER if IATI in families[dcid].datasets else _PROVIDER for dcid in members}


@pytest.fixture
def _coverage(_extender_release: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_coverage(monkeypatch)


def _patch_coverage(
    monkeypatch: pytest.MonkeyPatch,
    crs: Sequence[CoverageRow] = (_CRS_TO_KENYA,),
    iati: Sequence[CoverageRow] = (),
) -> None:
    members = (
        IATI_DISBURSEMENTS,
        _IATI_EXPENDITURE,
        CRS_DISBURSEMENTS,
        DAC2A_NET_ODA,
        *(row[0] for row in iati),
    )
    patch_coverage(
        monkeypatch,
        [
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS),
            (IATI_DISBURSEMENTS, "sida", _SIDA_PARTY, KEN, _IATI_YEARS),
            *iati,
            (_IATI_EXPENDITURE, "unfpa", _UNFPA, KEN, _IATI_YEARS),
            *crs,
            (DAC2A_NET_ODA, "dac2a", GBR, KEN, _CRS_YEARS),
        ],
        role_names=role_names(members),
        facet_metadata={
            "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
            "sida": FacetMetadata(provenance_id=_SIDA, unit="USD"),
            "unfpa": FacetMetadata(provenance_id=_UNFPA_PROVENANCE, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )


def iati_graph(variable: str, *members: str, recalled: int | None = None) -> FakeGraph:
    svs = list(members[:recalled])
    return FakeGraph(
        nodes={
            KEN: {"label": "Kenya", "type": "Country"},
            UGA: {"label": "Uganda", "type": "Country"},
            GBR: {"label": "United Kingdom", "type": "Country"},
            _UNFPA: {"label": "United Nations Population Fund", "type": "Organization"},
            CRS: {"label": "OECD Creditor Reporting System (CRS)"},
            IATI: {"label": "IATI"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": arcs(dcid)}
                for dcid in members
            },
        },
        detect={
            variable: {
                "svs": svs,
                "cosine_scores": [0.9 - 0.05 * rank for rank in range(len(svs))],
            }
        },
        resolve={"Kenya": KEN, "Uganda": UGA, "the UK": GBR, "UNFPA": _UNFPA},
    )


def resolve(query: str, llm: ScriptedLLM, graph: FakeGraph):
    return offline_resolve(
        make_request(query),
        graph=graph,
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )


_TO_KENYA = entity("Kenya", "destination")


def _binds(code: str) -> tuple[SlotBindingDraft, ...]:
    return (
        SlotBindingDraft(
            axis="how", property_dcid=_TRANSACTION_TYPE, kind="value", value_dcids=[code]
        ),
    )


def test_a_question_naming_iati_answers_from_the_dataset_across_its_publishers(
    monkeypatch: pytest.MonkeyPatch,
):
    name_dataset(monkeypatch, IATI)
    llm = ScriptedLLM("disbursements", entities=(_TO_KENYA,))

    response = resolve(
        "IATI disbursements to Kenya in 2024",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
    assert bound_slots(part.spec)["source"] == IATI
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    assert part.spec.resolved.measure_label == "disbursements"
    assert "slot_defaulted" not in {warning.code for warning in part.warnings}
    # The publishers file type 3 disbursements alone, the figures the parent's name means.
    assert _codes_summed(part) == []


def _codes_summed(part: DefinitePart) -> list[tuple[str | None, str | None, str]]:
    return [
        (departure.binding_ref, departure.shown, departure.text)
        for departure in part.departures
        if departure.code == "codes_summed"
    ]


_FROM_THE_UK = entity("the UK", "origin")


def _origins(spec) -> set[str]:
    return {entity.ref for entity in spec.resolved.entities if entity.role == "origin"}


@pytest.mark.parametrize(
    ("second_filer", "grouped"),
    [
        pytest.param(None, True, id="one-publisher"),
        pytest.param(("sida", _IATI_YEARS), False, id="two-publishers"),
        pytest.param(("sida", [2022]), True, id="a-second-publisher-outside-the-window"),
        pytest.param(("dac2a", _IATI_YEARS), True, id="a-second-filer-outside-the-dataset"),
    ],
)
def test_uk_aid_named_on_iati_answers_from_the_fcdos_rows(
    monkeypatch: pytest.MonkeyPatch, second_filer: tuple[str, list[int]] | None, grouped: bool
):
    name_dataset(monkeypatch, IATI)
    if second_filer is not None:
        facet, years = second_filer
        _patch_coverage(monkeypatch, iati=[(IATI_DISBURSEMENTS, facet, FCDO_PARTY, KEN, years)])
    llm = _DatedLLM(
        "disbursements",
        date=date("point", "2024"),
        entities=(_FROM_THE_UK, _TO_KENYA),
    )

    response = resolve(
        "IATI disbursements from the UK to Kenya in 2024",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
    assert _origins(part.spec) == {FCDO_PARTY}
    groups = part.spec.resolved.entity_groups or {}
    assert {role: group.ref for role, group in groups.items()} == (
        {"origin": GBR} if grouped else {}
    )
    assert _closure_departures(part) == (
        [("origin:", (_party_label(FCDO_PARTY),), ("IATI",), "agency")] if grouped else []
    )
    resolved = part.spec.resolved
    assert [(role, group.ref, members) for role, group, members in resolved.named_sets] == [
        ("origin", GBR, {FCDO_PARTY})
    ]
    unserved = part.spec.model_copy(
        update={"resolved": resolved.stating_unserved((("origin", FCDO_PARTY),))}
    )
    (absent,) = (
        fact
        for fact in spec_departure_facts(unserved, operations=())
        if fact.code == "entity_unavailable"
    )
    if grouped:
        assert (absent.group_dcid, absent.group_size, absent.party_noun) == (GBR, 1, "agency")
    else:
        assert absent.entities == ()
        assert [(held.dcid, held.size, held.noun) for held in absent.sets] == [(GBR, 1, "agency")]


def _party_label(dcid: str) -> str:
    return get_index().parties[dcid].label or dcid


def _closure_departures(part: DefinitePart) -> list[tuple]:
    facts = {
        fact.binding_ref: fact
        for fact in spec_departure_facts(part.spec, operations=())
        if fact.code == "group_read_as_members"
    }
    closures = []
    for departure in part.departures:
        if departure.code != "group_read_as_members":
            continue
        fact = facts[departure.binding_ref]
        assert departure.shown == fact.shown
        closures.append((departure.binding_ref, fact.parties, fact.sources, fact.party_noun))
    return closures


_OTHER_AGENCIES = (
    "GlobalAffairsCanada",
    "BelgianDevelopmentCooperation",
    "IrelandDepartmentOfForeignAffairs",
)


@pytest.mark.parametrize("others", [1, 3], ids=["two-agencies", "four-agencies"])
def test_uk_aid_filed_under_several_agencies(monkeypatch: pytest.MonkeyPatch, others: int):
    agencies = (FCDO_PARTY, *_OTHER_AGENCIES[:others])
    release = current_release()
    index = _extender_index(tuple((agency, GBR) for agency in agencies))
    views = dataclasses.replace(release.views, code_index=index)
    name_dataset(monkeypatch, IATI)
    _patch_coverage(
        monkeypatch,
        iati=[(IATI_DISBURSEMENTS, "fcdo", agency, KEN, _IATI_YEARS) for agency in agencies[1:]],
    )
    llm = _DatedLLM(
        "disbursements",
        date=date("point", "2024"),
        entities=(_FROM_THE_UK, _TO_KENYA),
    )

    with bound_release(dataclasses.replace(release, views=views)):
        response = resolve(
            "IATI disbursements from the UK to Kenya in 2024",
            llm,
            iati_graph("disbursements", IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
        )
        (part,) = response.parts
        assert isinstance(part, DefinitePart), part
        assert _origins(part.spec) == set(agencies)
        labels = tuple(
            _party_label(entity.ref)
            for entity in part.spec.resolved.entities
            if entity.role == "origin"
        )
        assert _closure_departures(part) == [("origin:", labels, ("IATI",), "agency")]
        (origin,) = (t for t in part.spec.resolved.sentence_plan or () if t.role == "origin")
        assert sorted(origin.entity_refs) == sorted(agencies)
        group = (part.spec.resolved.entity_groups or {})["origin"]
        assert group.ref == GBR
        if len(agencies) > 3:
            assert origin.text == f"{len(agencies)} {plural_noun(role_noun(_EXTENDER.donor))}"
        else:
            assert group.label not in origin.text


def test_uk_aid_on_the_crs_binds_the_uk_alone():
    llm = ScriptedLLM("disbursements", entities=(_FROM_THE_UK, _TO_KENYA))

    response = resolve(
        "disbursements from the UK to Kenya in 2024",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [CRS]
    assert _origins(part.spec) == {GBR}


def test_disbursements_bind_the_parent_over_the_binders_expenditure(
    monkeypatch: pytest.MonkeyPatch,
):
    name_dataset(monkeypatch, IATI)
    llm = ScriptedLLM("disbursements", entities=(_TO_KENYA,), drafted=_binds(_EXPENDITURE))

    response = resolve(
        "IATI disbursements to Kenya in 2024",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, _IATI_EXPENDITURE),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    index = get_index()
    assert [w.message for w in part.warnings if w.code == "slot_defaulted"] == [
        f"The answer covers {index.code_by_dcid(_DISBURSEMENTS_ALL).label}, the transaction type"
        f" the question's words name, in place of {index.code_by_dcid(_EXPENDITURE).label}."
    ]


def _row(provenance: str, name: str, *, dataset: DatasetRef | None = None) -> ProvenanceRow:
    return ProvenanceRow(
        id=provenance,
        data_commons=DFO,
        source=_LIVE_SOURCE if dataset is not None else SourceRef(ref=f"dc/s/{name}", label=name),
        name=name,
        url="https://example.org",
        dataset=dataset,
    )


def test_a_parsed_part_naming_iati_answers_when_recall_returns_only_the_crs_family(
    monkeypatch: pytest.MonkeyPatch, bind_catalogue: Callable[[Catalogue], None]
):
    iati = _LIVE_DATASET
    rows = (
        _row(CRS, "CRS"),
        _row(FCDO, "IATI FCDO", dataset=iati),
        _row(_SIDA, "IATI Sida", dataset=iati),
        _row(_UNFPA_PROVENANCE, "IATI UNFPA", dataset=iati),
    )
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))
    broadest = min(
        (row for row in get_index().statvars if f"_{_DISBURSEMENT}_" in row.dcid),
        key=lambda row: len(row.constraint_properties),
    ).dcid
    patch_coverage(
        monkeypatch,
        [
            (broadest, "fcdo", FCDO_PARTY, KEN, _YEARS),
            (CRS_DISBURSEMENTS, "crs", GBR, KEN, _YEARS),
        ],
        role_names=role_names((broadest, CRS_DISBURSEMENTS)),
        facet_metadata={
            "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS, unit="USD"),
        },
    )
    part = ParsedPart(
        variable_text="disbursements",
        entities=[{"text": "Kenya", "role_text": "to"}],
        time_text="2024",
        provenance=IATI,
    )

    response = offline_resolve(
        ResolveRequest(input=ParsedInput(parts=[part])),
        graph=iati_graph("disbursements", CRS_DISBURSEMENTS, broadest, recalled=1),
        llm=ScriptedLLM("disbursements"),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    (answered,) = response.parts
    assert isinstance(answered, DefinitePart), answered
    assert spec_sources(answered.spec) == [IATI]


def test_a_part_naming_iati_and_no_transaction_type_counts_disbursements(
    monkeypatch: pytest.MonkeyPatch,
):
    name_dataset(monkeypatch, IATI)
    llm = ScriptedLLM("funding", entities=(_TO_KENYA,))

    response = resolve(
        "IATI funding to Kenya in 2024",
        llm,
        iati_graph("funding", IATI_DISBURSEMENTS, _IATI_EXPENDITURE),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    assert part.spec.resolved.measure_label == "disbursements"
    note = get_index().declarations[_TRANSACTION_TYPE].defaults[-1].note
    assert [w.message for w in part.warnings if w.code == "slot_defaulted"] == [note]
    assert _codes_summed(part) == []


def test_a_sum_over_several_transaction_types_names_them(monkeypatch: pytest.MonkeyPatch):
    name_dataset(monkeypatch, IATI)
    _patch_coverage(monkeypatch, iati=[(_IATI_EXPENDITURE, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS)])

    response = resolve(
        "IATI funding to Kenya in 2024",
        ScriptedLLM("funding", entities=(_TO_KENYA,)),
        iati_graph("funding", IATI_DISBURSEMENTS, _IATI_EXPENDITURE),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    assert _codes_summed(part) == [
        (
            f"how:{_TRANSACTION_TYPE}",
            "type 3 disbursements and expenditure",
            "These figures add type 3 disbursements and expenditure (transaction types 3 and 4).",
        )
    ]


_BY_UNFPA = entity("UNFPA", "origin")


def test_unfpas_spending_and_disbursements_answer_from_its_expenditure(
    monkeypatch: pytest.MonkeyPatch,
):
    name_dataset(monkeypatch, IATI)
    spending, disbursements = (
        resolve(
            f"IATI {variable} by UNFPA in 2024",
            ScriptedLLM(variable, entities=(_BY_UNFPA,)),
            iati_graph(variable, IATI_DISBURSEMENTS, _IATI_EXPENDITURE),
        )
        for variable in ("spending", "disbursements")
    )

    (part,) = spending.parts
    assert isinstance(part, DefinitePart), part
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    (part,) = disbursements.parts
    assert isinstance(part, DefinitePart), part
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _DISBURSEMENTS_ALL
    for response in (spending, disbursements):
        (part,) = response.parts
        assert isinstance(part, DefinitePart), part
        assert _codes_summed(part) == [
            (
                f"how:{_TRANSACTION_TYPE}",
                "expenditure",
                "These figures are expenditure (transaction type 4) alone,"
                " with no type 3 disbursements.",
            )
        ]


@pytest.mark.parametrize(
    "variable",
    [
        "disbursements",
        "basic nutrition aid",
        "aid spending on health",
        "aid spend on health",
        "health expenditure",
    ],
)
def test_a_question_naming_no_dataset_leaves_the_opt_in_iati_out(variable: str):
    llm = ScriptedLLM(variable, entities=(_TO_KENYA,))

    response = resolve(
        f"{variable} to Kenya in 2023",
        llm,
        iati_graph(variable, IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
    )

    (prompt,) = llm.bind_prompts
    assert ", IATI\n" not in prompt
    (spec,) = response_specs(response)
    assert spec_sources(spec) == [CRS]
    assert _TRANSACTION_TYPE not in bound_slots(spec)
    assert spec.resolved.measure_label == "gross disbursements"


class _DatedLLM(ScriptedLLM):
    def __init__(self, *variables: str, date: dict, **kwargs) -> None:
        super().__init__(*variables, **kwargs)
        self._reading["dates"] = [date]


def _exclude_dataset(monkeypatch: pytest.MonkeyPatch, dataset: str) -> None:
    prune_and_rank = phase_rank_bind._phase_prune_and_rank

    async def excluding(state: ResolveState):
        state.scope = part_scope(excluded=[dataset])
        return await prune_and_rank(state)

    monkeypatch.setattr(
        pipeline_module,
        "_PHASES",
        tuple(excluding if phase is prune_and_rank else phase for phase in pipeline_module._PHASES),
    )


_IN_2026 = date("point", "2026")


_SEAT_LABEL = re.compile(r"^Shape \d+:\n  label: (.*)$", re.MULTILINE)
_TABLE_LABELS = {", IATI": IATI, "(CRS)": CRS}


def _offered(prompt: str) -> list[str]:
    return [
        next((ref for tail, ref in _TABLE_LABELS.items() if label.endswith(tail)), label)
        for label in _SEAT_LABEL.findall(prompt)
    ]


class DefaultSeatLLM(_DatedLLM):
    async def generate_structured(self, *, prompt, system, schema):
        reply = await super().generate_structured(prompt=prompt, system=system, schema=schema)
        output, usage = reply
        seats = _offered(prompt) if hasattr(output, "chosen_shape_index") else []
        seat = next((i for i, table in enumerate(seats) if table != IATI), None)
        if seat is None:
            return reply
        elected = output.model_copy(
            update={"chosen_shape_index": seat, "measuring": [ShapeRating(index=seat, rating=1.0)]}
        )
        return elected, usage


_TO_UGANDA = entity("Uganda", "destination")


def _no_observations(response) -> None:
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"


_LISTING = FakeCatalogue(
    provenances={
        CRS: provenance_row(CRS, BASE, name="OECD Creditor Reporting System (CRS)"),
        DAC2A: provenance_row(DAC2A, BASE, name="OECD DAC2a"),
        **{
            member: _row(member, member, dataset=_LIVE_DATASET)
            for member in (FCDO, _SIDA, _UNFPA_PROVENANCE)
        },
    }
)


def test_iati_and_its_full_name_name_the_dataset_inside_the_measure_words():
    """The live catalogue labels the Dataset "IATI data" and its Source with the full name, so the
    alias keys both names to the Dataset: a hit on the Source alone is dropped inside the measure
    "IATI disbursements".
    """
    dictionary = build_source_dictionary(tuple(_LISTING.provenance_rows()))

    for query, mention in (
        ("IATI disbursements to Kenya in 2024", "IATI"),
        (
            "International Aid Transparency Initiative disbursements to Kenya in 2024",
            "International Aid Transparency Initiative",
        ),
    ):
        hits = find_source_hits(
            query,
            dictionary=dictionary,
            entity_spans=["Kenya"],
            measures=[query.split(" to ")[0]],
            index=get_index(),
            requests=[
                SourceRequest(
                    phrase=mention,
                    items=[ExcludedItem(span=mention, text=mention, kind="source", publisher=True)],
                )
            ],
        )

        assert [hit.text for hit in hits] == [mention]
        assert match_source_words(dictionary, mention) == (dictionary.references[IATI],)


@pytest.fixture
def listing() -> Iterator[None]:
    with bound_catalogue(_LISTING):
        yield


def _recalls(monkeypatch: pytest.MonkeyPatch) -> list[SourceScope | None]:
    scopes: list[SourceScope | None] = []
    recall = pipeline_module._phase_recall

    async def counting(state: ResolveState) -> None:
        scopes.append(state.scope)
        await recall(state)

    monkeypatch.setattr(pipeline_module, "_phase_recall", counting)
    return scopes


_DEFAULTED = "OECD Creditor Reporting System (CRS) publishes data up to 2025, so this shows IATI."
_DAC2A_DEFAULTED = "OECD DAC2a publishes data up to 2025, so this shows IATI."
_IN_2025 = date("point", "2025")
_IN_2027 = date("point", "2027")


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("query", "date", "entities", "source"),
    [
        ("disbursements to Kenya in 2026", _IN_2026, (_TO_KENYA,), IATI),
        ("disbursements in 2026", _IN_2026, (), IATI),
        ("disbursements to Kenya in 2025", _IN_2025, (_TO_KENYA,), CRS),
        ("disbursements in 2025", _IN_2025, (), CRS),
        (
            "disbursements to Kenya from 2025 to 2026",
            date("range", "2025", "2026"),
            (_TO_KENYA,),
            CRS,
        ),
        (
            "disbursements to Kenya in the latest year",
            date("latest"),
            (_TO_KENYA,),
            CRS,
        ),
        ("disbursements to Kenya in 2027", _IN_2027, (_TO_KENYA,), None),
        ("disbursements in 2027", _IN_2027, (), None),
    ],
)
def test_iati_answers_after_the_crs_years_when_the_crs_finds_no_data(
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    date: dict,
    entities: tuple[dict, ...],
    source: str | None,
):
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM("disbursements", date=date, entities=entities)

    response = resolve(
        query, llm, iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)
    )

    assert _offered(llm.bind_prompts[0]) == [CRS]
    if source != IATI:
        # A year after today's that no source projects is read again as a forecast.
        assert recalls == [None] * (2 if source is None else 1)
    (part,) = response.parts
    if source is None:
        assert isinstance(part, DefinitePart), part
        assert spec_sources(part.spec) == [CRS]
        assert [d.code for d in part.departures] == ["year_unavailable"]
        return
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [source]
    defaulted = [d for d in part.departures if d.code == "dataset_defaulted"]
    if source == CRS:
        assert not defaulted
        return
    (departure,) = defaulted
    assert (departure.binding_ref, departure.shown) == ("source:", "IATI")
    assert departure.text == _DEFAULTED
    (_ours, theirs) = recalls
    assert theirs is not None
    assert theirs.allowed == {IATI}


def _iati_broadest_disbursements() -> str:
    """IATI's broadest row takes recall, and the CRS row brought in takes its score."""
    return min(
        (row for row in get_index().statvars if f"_{_DISBURSEMENT}_" in row.dcid),
        key=lambda row: len(row.constraint_properties),
    ).dcid


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    "variable", ["disbursements", "gross disbursements", "basic nutrition disbursements"]
)
def test_iati_answers_after_the_crs_years_when_recall_finds_no_iati_shape(
    monkeypatch: pytest.MonkeyPatch, variable: str
):
    broadest = _iati_broadest_disbursements()
    _patch_coverage(monkeypatch, iati=[(broadest, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS)])
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM(variable, date=_IN_2026, entities=(_TO_KENYA,))

    response = resolve(
        f"{variable} to Kenya in 2026",
        llm,
        iati_graph(variable, CRS_DISBURSEMENTS, IATI_DISBURSEMENTS, broadest, recalled=1),
    )

    assert _offered(llm.bind_prompts[0]) == [CRS]
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
    assert "dataset_defaulted" in [departure.code for departure in part.departures]
    (_ours, theirs) = recalls
    assert theirs is not None
    assert theirs.allowed == {IATI}


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_the_defaulted_answer_is_the_answer_to_the_question_naming_iati():
    graph = iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)

    def spec_id(query: str) -> str:
        llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))
        (spec,) = response_specs(resolve(query, llm, graph))
        return spec.spec_id

    assert spec_id("disbursements to Kenya in 2026") == spec_id(
        "IATI disbursements to Kenya in 2026"
    )


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("crs", "skipped"),
    [
        ([_CRS_TO_KENYA, (CRS_DISBURSEMENTS, "crs", GBR, UGA, [2026])], "default_holds_window"),
        ([], "default_years_unknown"),
    ],
    ids=["crs-reaches-2026-elsewhere", "crs-holds-no-year"],
)
def test_no_second_pass_while_the_crs_series_reach_the_window_anywhere(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    crs: list[CoverageRow],
    skipped: str,
):
    _patch_coverage(monkeypatch, crs)
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    with caplog.at_level(logging.DEBUG, logger=pipeline_module.__name__):
        response = resolve(
            "disbursements to Kenya in 2026",
            llm,
            iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        )

    assert recalls == [None]
    _no_observations(response)
    (line,) = [m for m in caplog.messages if m.startswith("default_after_others ")]
    assert f" outcome=skipped:{skipped} " in line


def _no_defaulted(response) -> None:
    _no_observations(response)
    (part,) = response.parts
    assert "dataset_defaulted" not in [departure.code for departure in part.departures]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_place_iati_holds_nothing_at_in_the_window_keeps_the_crs_no_data(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_coverage(
        monkeypatch,
        crs=[_CRS_TO_KENYA, (CRS_DISBURSEMENTS, "crs", GBR, UGA, _CRS_YEARS)],
        iati=[(IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, [2023, 2024, 2025])],
    )
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_UGANDA,))

    response = resolve(
        "disbursements to Uganda in 2026",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, CRS_DISBURSEMENTS),
    )

    assert len(recalls) == 2
    _no_defaulted(response)
    (part,) = response.parts
    assert [departure.text for departure in part.departures] == [
        "You asked for 2026. The data covers only 2022 to 2025."
    ]


_CRS_TOBACCO_CONTROL = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110"
    "_CRSCooperationModalityB01_CRSPurposeCode12320_Nominal"
)


_NO_PLACE: tuple[dict, ...] = ()


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("variable", "members", "entities"),
    [
        pytest.param(
            "tobacco use control disbursements",
            (IATI_DISBURSEMENTS, _CRS_TOBACCO_CONTROL),
            (_TO_KENYA,),
            id="tobacco-to-kenya",
        ),
        pytest.param(
            "tobacco use control disbursements",
            (IATI_DISBURSEMENTS, _CRS_TOBACCO_CONTROL),
            _NO_PLACE,
            id="tobacco-no-place",
        ),
        *(
            pytest.param("net ODA", members, entities, id=f"net-oda-{first}-{place}")
            for members, first in (
                ((DAC2A_NET_ODA, IATI_DISBURSEMENTS), "dac2a-first"),
                ((IATI_DISBURSEMENTS, DAC2A_NET_ODA), "iati-first"),
            )
            for entities, place in (((_TO_KENYA,), "to-kenya"), (_NO_PLACE, "no-place"))
        ),
    ],
)
def test_a_second_pass_on_another_reading_leaves_the_default_no_data_standing(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    members: tuple[str, ...],
    entities: tuple[dict, ...],
):
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM(variable, date=_IN_2026, entities=entities)
    place = " to Kenya" if entities else ""

    response = resolve(f"{variable}{place} in 2026", llm, iati_graph(variable, *members))

    assert len(recalls) == 2
    assert IATI not in _offered(llm.bind_prompts[0])
    _no_defaulted(response)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("members", "recalled"),
    [
        ((DAC2A_NET_ODA, IATI_DISBURSEMENTS), None),
        ((IATI_DISBURSEMENTS, DAC2A_NET_ODA), None),
        ((DAC2A_NET_ODA, IATI_DISBURSEMENTS), 1),
    ],
    ids=["dac2a-first", "iati-first", "dac2a-alone"],
)
def test_oda_to_kenya_after_the_default_years_answers_iatis_gross_disbursements(
    monkeypatch: pytest.MonkeyPatch, members: tuple[str, ...], recalled: int | None
):
    broadest = _iati_broadest_disbursements()
    _patch_coverage(monkeypatch, iati=[(broadest, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS)])
    llm = DefaultSeatLLM("ODA", date=_IN_2026, entities=(_TO_KENYA,))
    graph = iati_graph("ODA", *members, broadest, recalled=recalled or len(members))

    response = resolve("ODA to Kenya in 2026", llm, graph)

    assert _offered(llm.bind_prompts[0]) == ["FinancialFlow disbursements, OECD DAC2a"]
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
    assert [(d.code, d.binding_ref, d.shown, d.text) for d in part.departures] == [
        (
            "measure_not_applied",
            None,
            "gross disbursements",
            "This shows gross disbursements, not net disbursements.",
        ),
        ("dataset_defaulted", "source:", "IATI", _DAC2A_DEFAULTED),
    ]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_excluding_iati_after_the_crs_years_runs_no_second_pass(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _exclude_dataset(monkeypatch, IATI)
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    with caplog.at_level(logging.INFO, logger=pipeline_module.__name__):
        response = resolve(
            "disbursements to Kenya in 2026",
            llm,
            iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        )

    assert recalls == [None]
    _no_defaulted(response)
    (line,) = [m for m in caplog.messages if m.startswith("default_after_others ")]
    assert " outcome=skipped:scope_empty " in line


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_first_pass_refusing_on_another_reason_runs_no_second_pass(
    monkeypatch: pytest.MonkeyPatch,
):
    within_source_code = pipeline_module._within_source_code

    def refused(result, state):
        return dataclasses.replace(
            within_source_code(result, state), no_data_reason="qualifier_not_bound"
        )

    monkeypatch.setattr(pipeline_module, "_within_source_code", refused)
    recalls = _recalls(monkeypatch)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    response = resolve(
        "disbursements to Kenya in 2026",
        llm,
        iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
    )

    assert recalls == [None]
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "qualifier_not_bound"


def test_a_read_with_no_points_keeps_the_dataset_defaulted_departure():
    fact = dataset_defaulted(
        shown="IATI", defaulted_from=["OECD Creditor Reporting System (CRS)"], last_year=2025
    )
    spec = conjoin_spec(shape_five_tuple("FinancialFlow", "amount"), "disbursements")
    read = omitted_observations(OBSERVATIONS_NO_POINTS, "no points")
    spec = spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"observations": read})}
    )
    region = RegionResult(
        variable_text="disbursements",
        status="definite",
        specs=(spec,),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        inferred_facts=(fact,),
    )
    response = assemble_region(
        region,
        extra_warnings=[],
        start_ms=0,
        engine_build="test",
        max_candidates=5,
        include_observations=True,
    )
    (part,) = response.parts
    assert [departure.code for departure in part.departures] == ["dataset_defaulted"]


def _unknown_measure(_shape, _bindings) -> None:
    return None


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_an_answer_whose_measure_values_are_unknown_leaves_the_crs_no_data(
    monkeypatch: pytest.MonkeyPatch,
):
    """The measure guard fails closed."""
    monkeypatch.setattr(pipeline_module, "elected_measure_values", _unknown_measure)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    response = resolve(
        "disbursements to Kenya in 2026",
        llm,
        iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
    )

    _no_defaulted(response)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("failure", "nearby", "reason", "noted"),
    [
        (GraphInfraError("graph down", upstream_status=503), False, "timed_out", "reads"),
        (TimeoutError(), False, "timed_out", "reads"),
        (TimeoutError(), True, "no_observations", "reads"),
        (GraphInfraError("refused", upstream_status=403), False, "no_observations", "reads"),
        (
            DefaultScopeIndexSourcedError("index-sourced shape under a default scope"),
            False,
            "no_observations",
            None,
        ),
        (RuntimeError("defect"), False, "no_observations", "cut"),
    ],
    ids=[
        "upstream",
        "timeout",
        "timeout-beside-a-nearby-reading",
        "front-door-refusal",
        "request-refusal",
        "defect",
    ],
)
def test_a_second_pass_that_fails_leaves_no_answer_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    nearby: bool,
    reason: str,
    noted: str | None,
):
    run_phases = pipeline_module._run_phases
    spec = conjoin_spec(shape_five_tuple("FinancialFlow", "amount"), "disbursements")
    reading = NearestRealSpec(
        spec_id=spec.spec_id,
        definition=spec.definition,
        resolved=spec.resolved,
        relaxation=Relaxation(axis="what", dropped_value_dcids=["Disbursements"]),
    )

    async def failing(state: ResolveState, **kwargs):
        if state.scope is not None and state.scope.named:
            raise failure
        first = await run_phases(state, **kwargs)
        return dataclasses.replace(first, nearest_real=(reading,)) if nearby else first

    monkeypatch.setattr(pipeline_module, "_run_phases", failing)
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    with recording_degraded_reads(detached=True) as lost:
        response = resolve(
            "disbursements to Kenya in 2026",
            llm,
            iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        )

    (part,) = response.parts
    assert isinstance(part, NoDataPart) and part.no_data.reason == reason
    assert "dataset_defaulted" not in [departure.code for departure in part.departures]
    for kind in ("reads", "cut"):
        assert getattr(lost, kind) == (["default-after-others pass"] if kind == noted else [])
    stated = [departure.code for departure in part.departures]
    assert ("year_unavailable" in stated) is (reason == "no_observations")
    context = projection_context(
        release="r", as_of=datetime.date(2026, 1, 1), question="disbursements to Kenya in 2026"
    )
    (projected,) = project(response, context=context)["parts"]
    assert "No other dataset serves this." not in projected["refusal"]["detail"]
    assert projected.get("partial", False) is (reason == "timed_out" or nearby)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize("status", [503, 403])
def test_a_second_pass_that_finds_nothing_on_a_lost_read_did_not_finish(
    monkeypatch: pytest.MonkeyPatch, status: int
):
    run_phases = pipeline_module._run_phases

    async def losing(state: ResolveState, **kwargs):
        if state.scope is None or not state.scope.named:
            return await run_phases(state, **kwargs)
        note_lost_read("availability", GraphInfraError("lost", upstream_status=status))
        return RegionResult(
            variable_text="disbursements",
            status="no_data",
            specs=(),
            no_data_reason="no_observations",
            warnings=(),
            timing_by_step={},
        )

    monkeypatch.setattr(pipeline_module, "_run_phases", losing)
    response = resolve(
        "disbursements to Kenya in 2026",
        DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,)),
        iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
    )

    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.reason == ("timed_out" if status == 503 else "no_observations")


def _kenya_2026(**kwargs):
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))
    return offline_resolve(
        make_request("disbursements to Kenya in 2026"),
        graph=iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        **kwargs,
    )


def _on_the_second_pass(monkeypatch: pytest.MonkeyPatch, after) -> None:
    run_phases = pipeline_module._run_phases

    async def running(state: ResolveState, **kwargs):
        result = await run_phases(state, **kwargs)
        if state.scope is not None and state.scope.named:
            after(state)
        return result

    monkeypatch.setattr(pipeline_module, "_run_phases", running)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_the_un_pass_runs_before_iati_answers_and_its_warning_stays(
    monkeypatch: pytest.MonkeyPatch,
):
    waits: list[float | None] = []

    async def missed(_leg, *, bound):
        waits.append(bound)
        return UnPool(shapes=[], missed="the UN System Data Commons did not answer")

    monkeypatch.setattr(pipeline_module, "un_pool_shapes", missed)

    response = _kenya_2026()

    assert len(waits) == 1
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert "dataset_defaulted" in [departure.code for departure in part.departures]
    assert "un_system_unavailable" in [warning.code for warning in part.warnings]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_doubted_iati_answer_leaves_the_crs_no_data_standing(monkeypatch: pytest.MonkeyPatch):
    def doubted(state: ResolveState) -> None:
        assert state.bind_decision is not None
        state.bind_decision = dataclasses.replace(state.bind_decision, none_first=True)

    _on_the_second_pass(monkeypatch, doubted)

    _no_defaulted(_kenya_2026())


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_an_iati_answer_dropping_the_purpose_leaves_the_crs_no_data_standing(
    monkeypatch: pytest.MonkeyPatch,
):
    run_phases = pipeline_module._run_phases
    second: list[RegionResult] = []

    async def dropping(state: ResolveState, **kwargs):
        if state.scope is not None and state.scope.named:
            # The pass reads the part without its purpose words.
            state.variable = state.detect_query = "disbursements"
            state.query_text, state.qualifiers = None, None
            state.dropped_qualifier_phrases = []
            second.append(await run_phases(state, **kwargs))
            return second[-1]
        return await run_phases(state, **kwargs)

    monkeypatch.setattr(pipeline_module, "_run_phases", dropping)
    variable = "tobacco use control disbursements"
    llm = DefaultSeatLLM(variable, date=_IN_2026, entities=(_TO_KENYA,))

    response = resolve(
        f"{variable} to Kenya in 2026",
        llm,
        iati_graph(variable, IATI_DISBURSEMENTS, _CRS_TOBACCO_CONTROL),
    )

    assert [result.status for result in second] == ["definite"]
    _no_defaulted(response)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize(
    ("drafted_by", "evidence", "outcome"),
    [
        ("reply", "sole_option", "answered"),
        ("engine", "sole_option", "answered"),
        ("reply", "mentioned", "kept:binding_dropped"),
    ],
    ids=["reply-sole-option", "engine-sole-option", "reply-mentioned"],
)
def test_only_a_binding_the_question_named_holds_the_crs_no_data(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    drafted_by: str,
    evidence: str,
    outcome: str,
):
    run_phases = pipeline_module._run_phases
    purpose = SlotBindingDraft(
        axis="how",
        property_dcid="crsPurpose",
        kind="value",
        value_dcids=["CRSPurposeCode12320"],
        evidence=evidence,
        drafted_by=drafted_by,
    )

    async def binding_a_purpose(state: ResolveState, **kwargs):
        result = await run_phases(state, **kwargs)
        if state.scope is None:
            kept = [b for b in state.bindings if b.property_dcid != purpose.property_dcid]
            state.bindings = [*kept, purpose]
        return result

    monkeypatch.setattr(pipeline_module, "_run_phases", binding_a_purpose)

    with caplog.at_level(logging.INFO, logger=pipeline_module.__name__):
        response = _kenya_2026()

    (line,) = [m for m in caplog.messages if m.startswith("default_after_others ")]
    assert f" outcome={outcome} " in line
    (part,) = response.parts
    assert isinstance(part, DefinitePart if outcome == "answered" else NoDataPart), part


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_an_iati_answer_departing_from_the_question_leaves_the_crs_no_data_standing(
    monkeypatch: pytest.MonkeyPatch,
):
    run_phases = pipeline_module._run_phases
    fact = measure_not_applied(asked="tobacco use control", property_dcid="crsPurpose")

    async def departing(state: ResolveState, **kwargs):
        result = await run_phases(state, **kwargs)
        if state.scope is None or not state.scope.named:
            return result
        assert result.status == "definite", result
        raised = {**result.departure_facts, ("query_qualifier_dropped", fact.asked): fact}
        return dataclasses.replace(result, departure_facts=raised)

    monkeypatch.setattr(pipeline_module, "_run_phases", departing)

    _no_defaulted(_kenya_2026())


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_withdrawn_party_reading_leaves_the_crs_no_data_standing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    fcdo = PartyWord(word="fcdo", measured_property="amount", axis="origin", party=FCDO_PARTY)
    for module in (pipeline_module, phase_intake, place_roles):
        monkeypatch.setattr(
            module, "stated_party_words", lambda state: () if state.party_words_off else (fcdo,)
        )
    recalls = _recalls(monkeypatch)
    graph = iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS)
    graph._nodes[FCDO_PARTY] = {"label": "FCDO", "type": "GovernmentAgency"}
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))

    with caplog.at_level(logging.DEBUG, logger=pipeline_module.__name__):
        response = resolve("disbursements to Kenya in 2026", llm, graph)

    assert recalls == [None, None]
    (line,) = [m for m in caplog.messages if m.startswith("default_after_others ")]
    assert " outcome=skipped:party_withdrawn " in line
    _no_observations(response)
    # Nobody searched the later dataset, so the answer may not say that none serves this.
    assert response.parts[0].no_data.source_unsearched


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_party_reading_runs_the_parts_one_second_pass(monkeypatch: pytest.MonkeyPatch):
    fcdo = PartyWord(word="fcdo", measured_property="amount", axis="origin", party=FCDO_PARTY)
    monkeypatch.setattr(pipeline_module, "stated_party_words", lambda state: (fcdo,))
    recalls = _recalls(monkeypatch)
    run_phases = pipeline_module._run_phases
    readings: list[bool] = []

    async def reading(state: ResolveState, **kwargs):
        if state.scope is not None and state.scope.named:
            readings.append(state.party_words_off)
        return await run_phases(state, **kwargs)

    monkeypatch.setattr(pipeline_module, "_run_phases", reading)

    response = _kenya_2026()

    assert [scope.allowed for scope in recalls if scope is not None] == [{IATI}]
    assert readings == [False]
    _no_observations(response)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
@pytest.mark.parametrize("stands", [True, False], ids=["stands", "dropped"])
def test_a_second_pass_lost_read_degrades_the_part_only_when_its_answer_stands(
    monkeypatch: pytest.MonkeyPatch, stands: bool
):
    _on_the_second_pass(monkeypatch, lambda _state: note_degraded_read("a second-pass read"))
    if not stands:
        monkeypatch.setattr(pipeline_module, "elected_measure_values", _unknown_measure)
    record = ResolveRecord()

    response = _kenya_2026(record=record)

    (part,) = response.parts
    assert isinstance(part, DefinitePart) is stands, part
    assert record.done is not None
    assert record.done.degraded_leg is stands


def test_an_opt_in_table_declaring_no_late_default_stays_out_after_the_default_years(
    monkeypatch: pytest.MonkeyPatch,
):
    imputed_lines_coverage(monkeypatch)
    variable = "imputed multilateral ODA"
    llm = _DatedLLM(variable, date=_IN_2026)

    resolve_scripted(
        f"{variable} to Kenya in 2026", llm, graph=_aid_graph(variable, members=IMPUTED_LINES)
    )

    assert llm.bind_prompts
    assert not any(IMPUTED_LABEL in prompt for prompt in llm.bind_prompts)


def test_the_late_family_reads_no_quantity_declaration():
    index = get_index()
    crs = index.family_by_dcid[CRS_DISBURSEMENTS]
    assert [family.datasets for family in late_families_of(crs, index=index)] == [(IATI,)]

    with gzip.open(_INDEX_FIXTURE) as handle:
        undeclared = parse_index(json.load(handle), source="fixture", quantities=())
    assert undeclared.quantities == ()
    crs = undeclared.family_by_dcid[CRS_DISBURSEMENTS]
    assert [family.datasets for family in late_families_of(crs, index=undeclared)] == [(IATI,)]


def test_iatis_expenditure_answers_under_its_transaction_type(monkeypatch: pytest.MonkeyPatch):
    name_dataset(monkeypatch, IATI)
    llm = ScriptedLLM(
        "expenditure",
        entities=(entity("UNFPA", "origin"),),
        drafted=_binds(_EXPENDITURE),
    )

    response = resolve(
        "IATI expenditure by UNFPA in 2024", llm, iati_graph("expenditure", _IATI_EXPENDITURE)
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
    assert bound_slots(part.spec)[_TRANSACTION_TYPE] == _EXPENDITURE
    assert part.spec.resolved.measure_label == "expenditure"
    assert part.spec.resolved.measure_label_named_values == ((_TRANSACTION_TYPE, _EXPENDITURE),)
    words = plan_words(heading_for(part.spec))
    assert "expenditure" in words
    assert "disbursements" not in words


def test_disbursements_and_expenditure_bind_the_parent_beside_type_4(
    monkeypatch: pytest.MonkeyPatch,
):
    name_dataset(monkeypatch, IATI)
    variable = "disbursements and expenditure"
    llm = ScriptedLLM(variable, entities=(_BY_UNFPA,), drafted=_binds(_EXPENDITURE))

    response = resolve(
        f"IATI {variable} by UNFPA in 2024",
        llm,
        iati_graph(variable, IATI_DISBURSEMENTS, _IATI_EXPENDITURE),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    (slot,) = [
        slot
        for slot in part.spec.resolved.slots
        if slot.key.property is not None and slot.key.property.ref == _TRANSACTION_TYPE
    ]
    assert slot.binding.kind == "set"
    assert {value.ref.ref for value in slot.binding.values if value.ref is not None} == {
        _DISBURSEMENTS_ALL,
        _EXPENDITURE,
    }
    assert "slot_defaulted" not in {warning.code for warning in part.warnings}


@pytest.mark.parametrize(
    "first", [DAC2A_NET_ODA, IATI_DISBURSEMENTS], ids=["dac2a-first", "iati-first"]
)
def test_oda_named_in_a_default_tables_codes_leaves_the_opt_in_iati_out(
    monkeypatch: pytest.MonkeyPatch, first: str
):
    patch_coverage(
        monkeypatch,
        [
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, [*_YEARS, 2025, 2026]),
            (DAC2A_NET_ODA, "dac2a", GBR, KEN, [*_YEARS, 2025]),
        ],
        role_names=role_names((IATI_DISBURSEMENTS, DAC2A_NET_ODA)),
        facet_metadata={
            "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )
    members = (first, *({DAC2A_NET_ODA, IATI_DISBURSEMENTS} - {first}))
    llm = _DatedLLM("ODA", date=date("point", "2026"), entities=(_TO_KENYA,))

    response = resolve("ODA to Kenya in 2026", llm, iati_graph("ODA", *members))

    assert llm.bind_prompts
    assert not any(", IATI\n" in prompt for prompt in llm.bind_prompts)
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"


_IATI_EQUITY = (
    "Amount_FinancialFlow_Gross_Disbursement_EquityInstrument_IATITransactionType8_"
    "CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModalityC01_CRSPurposeCode21010_Nominal"
)


def _recalled_alone(member: str) -> tuple[str, ...]:
    """`member`, an IATI row recalled alone, with the rows recall adds beside it."""
    hit = DetectedSV(dcid=member, score=0.9, type_of="StatisticalVariable", sentence=None)
    hits = with_rival_families([hit], catalogue=current_catalogue(), index=get_index())
    return tuple(h.dcid for h in hits)


_DAC1_GROSS_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal"


@pytest.mark.parametrize("beside", [(), (_DAC1_GROSS_ODA,)], ids=["alone", "beside-dac1"])
def test_iati_rows_gain_the_crs_family_at_their_own_score(beside: tuple[str, ...]):
    index = get_index()
    hits = [
        DetectedSV(dcid=dcid, score=score, type_of="StatisticalVariable", sentence=None)
        for dcid, score in ((IATI_DISBURSEMENTS, 0.8), *((dcid, 0.9) for dcid in beside))
    ]

    pool = with_rival_families(hits, catalogue=current_catalogue(), index=index)

    added = [hit for hit in pool if hit.rival]
    families = {index.family_by_dcid[hit.dcid].datasets: hit.score for hit in added}
    assert families[(CRS,)] == 0.8
    assert all(IATI not in datasets for datasets in families)


_DAC1 = "provenance/OECDDAC1"


@functools.cache
def _donor_totals_index() -> CodeIndex:
    with gzip.open(_INDEX_FIXTURE) as handle:
        document = json.load(handle)
    flows = ("FinancialFlow", "amount", "measuredValue", "Nominal", None)
    for row in document["statvars"]:
        roles = row["observation_properties"]
        if IATI in row["datasets"]:
            row["observation_properties"] = [
                _EXTENDER.donor if role == _PROVIDER.donor else role for role in roles
            ]
        five_tuple = tuple(
            row[key]
            for key in (
                "population_type",
                "measured_property",
                "stat_type",
                "measurement_qualifier",
                "measurement_denominator",
            )
        )
        if row["datasets"] == [_DAC1] and five_tuple == flows:
            row["observation_properties"] = [role for role in roles if role == _PROVIDER.donor]
            if "nettingBasis" in row["constraint_properties"]:
                row["constraint_properties"]["nettingBasis"] = "Net"
    document["stamp"]["content_hash"] = content_hash(
        {key: value for key, value in document.items() if key != "stamp"}
    )
    return parse_index(document, source=_INDEX_FIXTURE)


def _reordered(index: CodeIndex, order: Callable[[list], list]) -> CodeIndex:
    reordered = copy.copy(index)
    reordered.families_by_five_tuple = {
        five_tuple: tuple(order(list(families)))
        for five_tuple, families in index.families_by_five_tuple.items()
    }
    return reordered


@pytest.mark.parametrize("dac1_first", [False, True], ids=["dac1-last", "dac1-first"])
def test_the_rows_iati_brings_in_do_not_turn_on_family_order(dac1_first: bool):
    index = _reordered(
        _donor_totals_index(),
        lambda families: sorted(families, key=lambda f: (f.datasets == (_DAC1,)) != dac1_first),
    )
    hit = DetectedSV(
        dcid=IATI_DISBURSEMENTS, score=0.8, type_of="StatisticalVariable", sentence=None
    )

    pool = with_rival_families([hit], catalogue=current_catalogue(), index=index)

    datasets = {index.family_by_dcid[h.dcid].datasets for h in pool}
    assert (CRS,) in datasets
    assert (_DAC1,) not in datasets


@pytest.mark.parametrize(
    "date",
    [date("point", "2025"), date("latest")],
    ids=["2025", "latest"],
)
def test_disbursements_to_uganda_with_iati_recalled_alone_name_no_iati_source(
    monkeypatch: pytest.MonkeyPatch, date: dict
):
    members = _recalled_alone(IATI_DISBURSEMENTS)
    patch_coverage(
        monkeypatch,
        [
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, [*_YEARS, 2025, 2026]),
            *((dcid, "crs", GBR, UGA, _YEARS) for dcid in members[1:]),
            (DAC2A_NET_ODA, "dac2a", GBR, UGA, _YEARS),
        ],
        role_names=role_names((*members, DAC2A_NET_ODA)),
        facet_metadata={
            "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS, unit="USD"),
            "dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD"),
        },
    )
    llm = _DatedLLM("disbursements", date=date, entities=(_TO_UGANDA,))
    query = (
        "latest disbursements to Uganda"
        if date["kind"] == "latest"
        else ("disbursements to Uganda in 2025")
    )

    response = resolve(query, llm, iati_graph("disbursements", *members, DAC2A_NET_ODA, recalled=1))

    assert llm.bind_prompts
    assert not any(", IATI\n" in prompt for prompt in llm.bind_prompts)
    (part,) = response.parts
    if date["kind"] == "latest":
        assert isinstance(part, DefinitePart), part
        assert spec_sources(part.spec) == [DAC2A]
    else:
        assert isinstance(part, NoDataPart), part
        assert part.no_data.reason == "no_observations"


_DAC1_COMMITMENTS = "Amount_FinancialObligation_Commitment_DAC1AidType1010_Nominal"


@pytest.mark.parametrize(
    ("beside", "reason"),
    [
        ((), "variable_not_resolved"),
        ((_DAC1_GROSS_ODA,), "role_incompatible"),
        ((_DAC1_COMMITMENTS,), "variable_not_resolved"),
    ],
    ids=["alone", "beside-dac1", "beside-another-five-tuple"],
)
def test_iati_leaves_an_unnamed_part_whatever_joined_the_menu(
    monkeypatch: pytest.MonkeyPatch, beside: tuple[str, ...], reason: str
):
    frame_codes: list[set[str]] = []
    refuse = phase_rank_bind._refuse_without_a_menu

    async def recording(state: ResolveState, refused, pinned_part_read):
        frame_codes.append(
            {m.code_dcid for matches in pinned_part_read.matches.values() for m in matches}
        )
        return await refuse(state, refused, pinned_part_read)

    monkeypatch.setattr(phase_rank_bind, "_refuse_without_a_menu", recording)
    patch_coverage(
        monkeypatch,
        [(IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, UGA, [*_YEARS, 2025])],
        role_names=role_names((IATI_DISBURSEMENTS,)),
        facet_metadata={"fcdo": FacetMetadata(provenance_id=FCDO, unit="USD")},
    )
    llm = _DatedLLM("disbursements", date=date("point", "2025"), entities=(_TO_UGANDA,))

    response = resolve(
        "disbursements to Uganda in 2025",
        llm,
        iati_graph("disbursements", IATI_DISBURSEMENTS, *beside),
    )

    assert not llm.bind_prompts
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == reason
    assert all(not codes for codes in frame_codes), frame_codes


def test_oda_to_kenya_recalling_iati_beside_dac1_answers_the_recipient_default(
    monkeypatch: pytest.MonkeyPatch,
):
    """IATI's rows bring in the CRS family, and the house rule moves the part to DAC2a."""
    hits = [
        DetectedSV(dcid=dcid, score=0.9, type_of="StatisticalVariable", sentence=None)
        for dcid in (IATI_DISBURSEMENTS, _DAC1_GROSS_ODA)
    ]
    index = get_index()
    members = tuple(
        h.dcid for h in with_rival_families(hits, catalogue=current_catalogue(), index=index)
    )
    crs = [dcid for dcid in members if index.family_by_dcid[dcid].datasets == (CRS,)]
    _patch_coverage(monkeypatch, crs=[(dcid, "crs", GBR, KEN, _CRS_YEARS) for dcid in crs])
    llm = ScriptedLLM("ODA", entities=(_TO_KENYA,))

    response = resolve("ODA to Kenya", llm, iati_graph("ODA", *members, DAC2A_NET_ODA, recalled=2))

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [DAC2A]


def test_oda_to_kenya_in_a_year_no_default_table_holds_moves_to_dac2a(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Neither the CRS nor DAC2a has a 2026 series, so coverage cannot set DAC2a below the CRS."""
    hits = [
        DetectedSV(dcid=dcid, score=0.9, type_of="StatisticalVariable", sentence=None)
        for dcid in (IATI_DISBURSEMENTS, _DAC1_GROSS_ODA)
    ]
    index = get_index()
    members = tuple(
        h.dcid for h in with_rival_families(hits, catalogue=current_catalogue(), index=index)
    )
    crs = [dcid for dcid in members if index.family_by_dcid[dcid].datasets == (CRS,)]
    broadest = _iati_broadest_disbursements()
    _patch_coverage(
        monkeypatch,
        crs=[(dcid, "crs", GBR, KEN, _CRS_YEARS) for dcid in crs],
        iati=[(broadest, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS)],
    )
    llm = _DatedLLM("ODA", date=_IN_2026, entities=(_TO_KENYA,))
    graph = iati_graph("ODA", *members, DAC2A_NET_ODA, broadest, recalled=2)
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")

    response = resolve("ODA to Kenya in 2026", llm, graph)

    seats = [
        json.loads(message.removeprefix("house_dataset_seat "))
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert [seat["moved"] for seat in seats] == [True]

    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"
    assert [d.code for d in part.departures] == ["year_unavailable"]


def test_purchase_of_equity_with_iati_recalled_alone_keeps_iati(
    monkeypatch: pytest.MonkeyPatch,
):
    members = _recalled_alone(_IATI_EQUITY)
    patch_coverage(
        monkeypatch,
        [
            (_IATI_EQUITY, "fcdo", FCDO_PARTY, KEN, _YEARS),
            *((dcid, "crs", GBR, KEN, _YEARS) for dcid in members[1:]),
        ],
        role_names=role_names(members),
        facet_metadata={
            "fcdo": FacetMetadata(provenance_id=FCDO, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS, unit="USD"),
        },
    )
    llm = ScriptedLLM(
        "purchase of equity", entities=(_TO_KENYA,), drafted=_binds("IATITransactionType8")
    )
    graph = iati_graph("purchase of equity", *members, recalled=1)

    response = resolve("purchase of equity in Kenya in 2024", llm, graph)

    assert any(", IATI\n" in prompt for prompt in llm.bind_prompts)
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]


_CRS_PROPERTIES = ("crsTypeOfFlow", "crsTypeOfFinance", "crsCooperationModality", "crsPurpose")


def _scoped_to_the_crs_and_iati(monkeypatch: pytest.MonkeyPatch) -> None:
    scope = SourceScope(
        allowed=frozenset({CRS, IATI}),
        named=True,
        mentions=(SourceMention(ref=CRS), SourceMention(ref=IATI)),
        references=tuple(
            SourceReference(ref=ref, label=source_label(ref), kind="provenance")
            for ref in (CRS, IATI)
        ),
        expansions=(frozenset({CRS}), frozenset({IATI})),
    )

    async def scoped(state: ResolveState):
        state.scope = scope
        return await phase_rank_bind._phase_prune_and_rank(state)

    phases = pipeline_module._PHASES
    monkeypatch.setattr(
        pipeline_module,
        "_PHASES",
        tuple(
            scoped if phase is phase_rank_bind._phase_prune_and_rank else phase for phase in phases
        ),
    )
    _patch_coverage(monkeypatch, crs=())


def _beside_the_crs(
    variable: str, drafted: tuple[SlotBindingDraft, ...] = ()
) -> Callable[[], ResolveResponse]:
    return lambda: offline_resolve(
        make_request(f"{variable} to Kenya"),
        graph=iati_graph(variable, CRS_DISBURSEMENTS, _IATI_EXPENDITURE, IATI_DISBURSEMENTS),
        llm=ScriptedLLM(variable, entities=(_TO_KENYA,), drafted=drafted, also_plausible=[1]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=ReplyBinder(),
    )


@pytest.mark.parametrize(
    ("variable", "drafted", "transaction_type"),
    [
        pytest.param("disbursements", (), _DISBURSEMENTS_ALL, id="disbursements"),
        pytest.param(
            "disbursements",
            _binds(_EXPENDITURE),
            _DISBURSEMENTS_ALL,
            id="disbursements-with-expenditure-drafted",
        ),
        pytest.param("funding", (), _DISBURSEMENTS_ALL, id="funding-with-iati-named-in-scope"),
    ],
)
def test_iati_answering_beside_the_crs_binds_what_electing_iati_binds(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    drafted: tuple[SlotBindingDraft, ...],
    transaction_type: str,
):
    _scoped_to_the_crs_and_iati(monkeypatch)

    spec = assert_stand_in_replays(monkeypatch, _beside_the_crs(variable, drafted))

    bound = bound_slots(spec)
    assert spec_sources(spec) == [IATI]
    assert bound[_TRANSACTION_TYPE] == transaction_type
    assert not set(_CRS_PROPERTIES) & set(bound), bound


_OTHER_OFFICIAL_FLOW = "CRSTypeOfFlow21"
_CRS_OOF_DISBURSEMENTS = (
    f"Amount_FinancialFlow_Gross_Disbursement_{_OTHER_OFFICIAL_FLOW}"
    "_CRSTypeOfFinance1100_CRSCooperationModalityC01_CRSPurposeCode23110_Nominal"
)
_IATI_OOF_DISBURSEMENTS = (
    f"Amount_FinancialFlow_Gross_Disbursement_{_DISBURSEMENT}_{_OTHER_OFFICIAL_FLOW}"
    "_CRSTypeOfFinance110_CRSCooperationModalityB01_CRSPurposeCode99810_Nominal"
)


def test_a_flow_the_reply_drafts_on_an_aid_question_reaches_the_stand_in(
    monkeypatch: pytest.MonkeyPatch,
):
    _scoped_to_the_crs_and_iati(monkeypatch)
    _patch_coverage(
        monkeypatch, iati=[(_IATI_OOF_DISBURSEMENTS, "fcdo", FCDO_PARTY, KEN, _IATI_YEARS)]
    )
    variable = "aid disbursements"
    drafted = (
        SlotBindingDraft(
            axis="what",
            property_dcid="crsTypeOfFlow",
            kind="value",
            value_dcids=[_OTHER_OFFICIAL_FLOW],
        ),
    )
    members = (
        _CRS_OOF_DISBURSEMENTS,
        CRS_DISBURSEMENTS,
        _IATI_EXPENDITURE,
        IATI_DISBURSEMENTS,
        _IATI_OOF_DISBURSEMENTS,
    )

    spec = assert_stand_in_replays(
        monkeypatch,
        lambda: offline_resolve(
            make_request(f"{variable} to Kenya"),
            graph=iati_graph(variable, *members),
            llm=ScriptedLLM(variable, entities=(_TO_KENYA,), drafted=drafted, also_plausible=[1]),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            binder=ReplyBinder(),
        ),
    )

    bound = bound_slots(spec)
    assert spec_sources(spec) == [IATI]
    assert (bound["crsTypeOfFlow"], bound[_TRANSACTION_TYPE]) == (
        _OTHER_OFFICIAL_FLOW,
        _DISBURSEMENTS_ALL,
    )


_AFRICA_MEMBERS = shared_membership_policy().places("africa")
_AFRICA_RESIDUALS = get_index().totals_by_group["africa"].residuals
_TO_AFRICA = entity("Africa", "destination")


def test_a_stand_in_for_a_recipient_region_states_the_region_choice(
    monkeypatch: pytest.MonkeyPatch,
):
    """The region record is written by the elected shape's install, before the stand-in takes its
    place.
    """
    _scoped_to_the_crs_and_iati(monkeypatch)
    _patch_coverage(
        monkeypatch,
        crs=(),
        iati=[
            (IATI_DISBURSEMENTS, "fcdo", FCDO_PARTY, recipient, _IATI_YEARS)
            for recipient in (*_AFRICA_MEMBERS, *_AFRICA_RESIDUALS)
            if recipient != KEN
        ],
    )
    variable = "disbursements"

    def resolve() -> ResolveResponse:
        graph = iati_graph(variable, CRS_DISBURSEMENTS, _IATI_EXPENDITURE, IATI_DISBURSEMENTS)
        graph._nodes["africa"] = {"label": "Africa", "type": "Continent"}
        for member in _AFRICA_MEMBERS:
            graph._nodes.setdefault(member, {"label": member, "type": "Country"})
        for residual in _AFRICA_RESIDUALS:
            graph._nodes[residual] = {
                "label": get_index().parties[residual].label,
                "type": "Organization",
            }
        graph._resolve["Africa"] = "africa"
        return offline_resolve(
            make_request(f"{variable} to Africa"),
            graph=graph,
            llm=ScriptedLLM(variable, entities=(_TO_AFRICA,), also_plausible=[1]),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            binder=ReplyBinder(),
        )

    spec = assert_stand_in_replays(monkeypatch, resolve)

    assert spec_sources(spec) == [IATI]
    scope = spec.resolved.scope_choices
    assert scope is not None and [c.axis for c in scope.choices] == ["region"]


_COLUMNS = (
    _TRANSACTION_TYPE,
    _EXTENDER.donor,
    "time_period",
    "value",
    "unit",
    "measurementMethod",
    "provenance",
    "status",
)


def _cell(transaction_type: str, provider: str, value: float) -> tuple:
    return (transaction_type, provider, "2024", value, "USD", None, IATI, None)


def _spending(dataset: str) -> Table:
    index = get_index()
    table = Table(
        columns=_COLUMNS,
        rows=(
            _cell(_EXPENDITURE, _UNFPA, 40.0),
            _cell(_DISBURSEMENT, "UnitedNationsHighCommissionerForRefugees", 10.0),
            _cell(_EXPENDITURE, "UnitedNationsHighCommissionerForRefugees", 5.0),
        ),
    )
    return groupby_sum(
        table,
        axis=_TRANSACTION_TYPE,
        classification=classify_columns(table.columns),
        summable_axes=summable_axes(index.declarations),
        missing_declared_as_zero=absent_member_reads_zero(index, dataset),
        expected_population=ExpectedPopulation(
            columns=(_TRANSACTION_TYPE, _EXTENDER.donor),
            members=frozenset(
                (code, provider)
                for code in (_DISBURSEMENT, _EXPENDITURE)
                for provider in (_UNFPA, "UnitedNationsHighCommissionerForRefugees")
            ),
        ),
    )


def test_a_sum_over_transaction_types_counts_a_type_a_publisher_omits_as_zero():
    totals = {row[0]: row[2] for row in _spending(IATI).rows}

    assert totals == {_UNFPA: 40.0, "UnitedNationsHighCommissionerForRefugees": 15.0}


def test_the_same_sum_under_a_table_reading_absence_as_unknown_refuses():
    """The control: DAC2a reads a missing row as unknown."""
    with pytest.raises(RollupNotSummableError) as refused:
        _spending("provenance/OECDDAC2A")

    assert refused.value.precondition == "missing_members"


def test_the_disbursements_parent_widens_to_the_transaction_types_it_sums():
    index = get_index()
    parents = [
        row.dcid
        for row in index.codes
        if row.code_system == _TRANSACTION_TYPE
        and {_DISBURSEMENT, _EXPENDITURE} <= set(index.expansion(row.dcid))
    ]

    assert parents == [_DISBURSEMENTS_ALL]
    assert set(index.expansion(_DISBURSEMENTS_ALL)) == {
        _DISBURSEMENTS_ALL,
        _DISBURSEMENT,
        _EXPENDITURE,
        "IATITransactionType7",
        "IATITransactionType8",
    }


def test_the_parent_and_type_3_carry_distinct_names():
    """Both are disbursements, so shared names would not say which sum the answer covers."""
    index = get_index()
    parent = index.code_by_dcid(_DISBURSEMENTS_ALL)
    type_3 = index.code_by_dcid(_DISBURSEMENT)

    assert parent is not None and type_3 is not None
    assert parent.short_name == "disbursements"
    assert type_3.short_name != parent.short_name
    assert parent.label != type_3.label


def test_a_set_of_the_parent_and_type_4_widens_to_each_type_once():
    index = get_index()
    expected = {
        _DISBURSEMENTS_ALL,
        _DISBURSEMENT,
        _EXPENDITURE,
        "IATITransactionType7",
        "IATITransactionType8",
    }

    searched = expand_values(index, [_EXPENDITURE, _DISBURSEMENTS_ALL])
    widened = _widen_hierarchical_slots(
        {_TRANSACTION_TYPE: ("set", (_EXPENDITURE, _DISBURSEMENTS_ALL))}
    )[_TRANSACTION_TYPE]
    assert widened[0] == "set"
    optioned = widened[1]

    assert sorted(searched) == sorted(expected)
    assert sorted(optioned) == sorted(expected)


def _kenya_2026_cached(cache: ResponseCache):
    llm = DefaultSeatLLM("disbursements", date=_IN_2026, entities=(_TO_KENYA,))
    events = offline_events(
        make_request("disbursements to Kenya in 2026"),
        graph=iati_graph("disbursements", CRS_DISBURSEMENTS, IATI_DISBURSEMENTS),
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        response_cache=cache,
    )
    (event,) = [e for e in events if isinstance(e, ResponseEvent)]
    return event.response


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)
def test_a_late_pass_the_deadline_prevents_says_the_search_did_not_finish(
    monkeypatch: pytest.MonkeyPatch,
):
    cache = ResponseCache()
    with monkeypatch.context() as short:
        short.setattr(pipeline_module, "_UN_PASS_RESERVE_S", 1e9)
        with recording_degraded_reads(detached=True) as reads:
            response = _kenya_2026_cached(cache)
    (part,) = response.parts
    assert isinstance(part, NoDataPart) and part.no_data.reason == "timed_out"
    assert reads.cut == ["default-after-others pass"]
    assert cache.stats().entries == 0

    response = _kenya_2026_cached(cache)

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert spec_sources(part.spec) == [IATI]
