"""Recall adds a row of each family of a recalled five-tuple that reads a code of the
variable no recalled family of that five-tuple reads (`clients.graph.with_reading_families`,
applied by `interpret.detect`).

The index is built here: the committed fixture index holds no climate code. It mirrors the
dev graph's aid tables on two five-tuples. On the FinancialFlow amount the CRS rows hold
health and agriculture sectors and ONE's climate finance rows the climate total and its
adaptation and mitigation parts; on the FinancialObligation amount DAC1 holds an ODA
commitments total by donor and ONE's climate finance rows the same objectives by donor and
recipient. A World Bank series and
an SDG series stand outside the index.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from dfo_apis.search.reading.matches import qualifier_lookup, qualifier_match
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.retrieval.clients.graph import DetectedSV, with_reading_families
from dfo_apis.search.retrieval.graph_reads.interpret import code_phrases, recall
from dfo_data_tools.indexes.code_index.model.declared_words import CODE_SYNONYMS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    DatasetDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from tests.apis.search.support._binders import MenuRecordingBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.release.support import serving_index
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


CRS = "provenance/OECDCreditorReportingSystem"
DAC1 = "provenance/OECDDAC1"
CLIMATE = "provenance/ONEClimateFinance"

TOTAL = "ClimateChangePolicyObjective"
ADAPTATION = "AdaptationOnlyClimateChangePolicyObjective"
_MITIGATION = "MitigationOnlyClimateChangePolicyObjective"

DEU = "country/DEU"
KEN = "country/KEN"
_ROLES = ("financingProvider", "financingRecipient")


def _row(
    dcid: str,
    population_type: str,
    roles: tuple[str, ...],
    constraints: dict[str, str],
    provenance: str,
) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type=population_type,
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier="Nominal",
        measurement_denominator=None,
        observation_properties=roles,
        constraint_properties=constraints,
        datasets=(provenance,),
    )


def flow(dcid: str, constraint: dict[str, str], provenance: str) -> StatVarRow:
    return _row(
        dcid,
        "FinancialFlow",
        _ROLES,
        {"financialFlowType": "Disbursement", "nettingBasis": "Gross", **constraint},
        provenance,
    )


def obligation(
    dcid: str, constraint: dict[str, str], provenance: str, roles: tuple[str, ...] = _ROLES
) -> StatVarRow:
    return _row(
        dcid,
        "FinancialObligation",
        roles,
        {"financialObligationType": "Commitment", **constraint},
        provenance,
    )


CRS_HEALTH = flow("TESTFIXTURE/Closure/CrsHealth", {"crsPurpose": "CRSPurposeCode120"}, CRS)
_CRS_AGRICULTURE = flow(
    "TESTFIXTURE/Closure/CrsAgriculture", {"crsPurpose": "CRSPurposeCode311"}, CRS
)
CLIMATE_TOTAL = flow("TESTFIXTURE/Closure/ClimateTotal", {"climatePolicyObjective": TOTAL}, CLIMATE)
CLIMATE_ADAPTATION = flow(
    "TESTFIXTURE/Closure/ClimateAdaptation", {"climatePolicyObjective": ADAPTATION}, CLIMATE
)
_CLIMATE_MITIGATION = flow(
    "TESTFIXTURE/Closure/ClimateMitigation", {"climatePolicyObjective": _MITIGATION}, CLIMATE
)
DAC1_COMMITMENTS = obligation(
    "TESTFIXTURE/Closure/Dac1OdaCommitments",
    {"dac1AidType": "DAC1AidType1010"},
    DAC1,
    roles=("financingProvider",),
)
CLIMATE_TOTAL_COMMITMENTS = obligation(
    "TESTFIXTURE/Closure/ClimateTotalCommitments", {"climatePolicyObjective": TOTAL}, CLIMATE
)
_CLIMATE_ADAPTATION_COMMITMENTS = obligation(
    "TESTFIXTURE/Closure/ClimateAdaptationCommitments",
    {"climatePolicyObjective": ADAPTATION},
    CLIMATE,
)
_CLIMATE_MITIGATION_COMMITMENTS = obligation(
    "TESTFIXTURE/Closure/ClimateMitigationCommitments",
    {"climatePolicyObjective": _MITIGATION},
    CLIMATE,
)
ROWS = (
    CRS_HEALTH,
    _CRS_AGRICULTURE,
    CLIMATE_TOTAL,
    CLIMATE_ADAPTATION,
    _CLIMATE_MITIGATION,
    DAC1_COMMITMENTS,
    CLIMATE_TOTAL_COMMITMENTS,
    _CLIMATE_ADAPTATION_COMMITMENTS,
    _CLIMATE_MITIGATION_COMMITMENTS,
)
_SDG_CLIMATE = "undata/sdg/series-dc_fin_climt_value_measuredvalue"
_WB_AGRICULTURE = "TESTFIXTURE/Closure/AgricultureValueAdded"


def code(
    dcid: str, system: str, label: str, parent: str | None = None, code: str | None = None
) -> CodeRow:
    return CodeRow(
        dcid=dcid,
        code_system=system,
        code=code,
        label=label,
        synonyms=CODE_SYNONYMS.get(dcid, ()),
        parent=parent,
    )


CODES = (
    code(TOTAL, "climatePolicyObjective", "climate change policy objective"),
    code(
        ADAPTATION,
        "climatePolicyObjective",
        "adaptation-only climate change policy objective",
        TOTAL,
    ),
    code(
        _MITIGATION,
        "climatePolicyObjective",
        "mitigation-only climate change policy objective",
        TOTAL,
    ),
    code("CRSPurposeCode120", "crsPurpose", "health", code="120"),
    code("CRSPurposeCode311", "crsPurpose", "agriculture", code="311"),
    code("DAC1AidType1010", "dac1AidType", "official development assistance", code="1010"),
)
SYSTEMS = {
    "climatePolicyObjective": (True, "climate objective"),
    "crsPurpose": (False, "sector"),
    "dac1AidType": (False, "aid type"),
}


_LABELS = {
    CRS: "OECD Creditor Reporting System",
    DAC1: "OECD DAC1",
    CLIMATE: "ONE Data Climate Finance",
}


def dataset(provenance: str, rank: int) -> DatasetDeclaration:
    return DatasetDeclaration(
        id=provenance,
        label=_LABELS[provenance],
        description="A test table.",
        opt_in=False,
        absent_observation="unknown",
        account="provider",
        rank=rank,
        invariants={},
    )


def families_index(
    codes: tuple[CodeRow, ...] = CODES,
    datasets: tuple[DatasetDeclaration, ...] | None = None,
    *,
    rows: tuple[StatVarRow, ...] = ROWS,
    systems: dict[str, tuple[bool, str]] = SYSTEMS,
) -> CodeIndex:
    """The test index, holding `codes` of `systems` and `rows`, and `datasets` in place of
    the three test tables."""
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={
                system: sum(code.code_system == system for code in codes) for system in systems
            },
            statvar_shape_counts={},
            content_hash="recall-reading-families",
        ),
        declarations=tuple(
            CodeSystemDeclaration(
                code_system=system,
                hierarchical=hierarchical,
                disjoint_from_children=not hierarchical,
                summable=not hierarchical,
                absent_reading="not_declared",
                plain_name=plain_name,
            )
            for system, (hierarchical, plain_name) in systems.items()
        ),
        codes=codes,
        statvars=rows,
        datasets=datasets or (dataset(CRS, 0), dataset(DAC1, 1), dataset(CLIMATE, 2)),
    )


def families_graph(
    query: str,
    recalled: tuple[tuple[str, float], ...],
    series: dict[str, str] | None = None,
    *,
    rows: tuple[StatVarRow, ...] = ROWS,
) -> FakeGraph:
    """The test graph of index `rows`, recalling `recalled` for `query`, with `series`
    (dcid to label) as further series outside the index."""
    return FakeGraph(
        nodes={
            **{row.dcid: _row_node(row) for row in rows},
            _SDG_CLIMATE: _series_node("Climate-specific financial support provided"),
            _WB_AGRICULTURE: _series_node("Agriculture, value added (% of GDP)"),
            **{dcid: _series_node(label) for dcid, label in (series or {}).items()},
            DEU: {"label": "Germany", "type": "Country"},
            KEN: {"label": "Kenya", "type": "Country"},
        },
        detect={
            query: {
                "svs": [sv for sv, _score in recalled],
                "cosine_scores": [score for _sv, score in recalled],
            }
        },
        resolve={"Germany": DEU, "Kenya": KEN},
        obs={},
    )


def _row_node(row: StatVarRow) -> dict:
    """The graph node of index row `row`, with the roles and constraints it declares."""
    return {
        "label": row.dcid,
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "populationType": {"nodes": [{"dcid": row.population_type}]},
            "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
            "statType": {"nodes": [{"dcid": row.stat_type}]},
            "measurementQualifier": {"nodes": [{"dcid": row.measurement_qualifier}]},
            "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
            **{p: {"nodes": [{"dcid": v}]} for p, v in row.constraint_properties.items()},
            "observationProperties": {"nodes": [{"dcid": r} for r in row.observation_properties]},
        },
    }


def _series_node(label: str) -> dict:
    return {
        "label": label,
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
            "measuredProperty": {"nodes": [{"dcid": "value"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    }


@pytest.mark.parametrize(
    ("variable", "recalled", "joined"),
    [
        pytest.param(
            "adaptation finance disbursements",
            ((CRS_HEALTH.dcid, 0.8),),
            {CLIMATE_TOTAL.dcid},
            id="adaptation-finance-beside-crs",
        ),
        pytest.param(
            "adaptation disbursements",
            ((CRS_HEALTH.dcid, 0.8),),
            set(),
            id="bare-adaptation-beside-crs",
        ),
        pytest.param(
            "climate finance",
            ((DAC1_COMMITMENTS.dcid, 0.8), (_SDG_CLIMATE, 0.7)),
            {CLIMATE_TOTAL_COMMITMENTS.dcid},
            id="climate-finance-beside-dac1-and-sdg",
        ),
        pytest.param("health aid", ((CRS_HEALTH.dcid, 0.8),), set(), id="health-read-by-crs"),
        pytest.param(
            "agriculture value added",
            ((_WB_AGRICULTURE, 0.8),),
            set(),
            id="agriculture-beside-a-series-outside-the-index",
        ),
    ],
)
def test_a_family_reading_an_unread_code_of_a_recalled_five_tuple_joins_the_pool(
    variable, recalled, joined
):
    """The climate row joins as a rival row at the best score of its five-tuple; the
    controls add nothing, since bare "adaptation" names the objective only on a climate
    shape (`declarations.CODE_SYNONYMS_WITHIN_VOCABULARY`), the CRS reads "health" itself
    and the World Bank series belongs to no five-tuple of the index."""
    graph = families_graph(variable, recalled)
    with serving_index(families_index()):
        result = asyncio.run(
            recall(variable, [], graph=graph, resolver=make_resolver(graph), raw_query=variable)
        )

    recalled_dcids = {dcid for dcid, _score in recalled}
    assert result.hits is not None
    added = {hit.dcid: hit for hit in result.hits if hit.dcid not in recalled_dcids}
    assert set(added) == joined
    assert all(hit.rival and hit.score == recalled[0][1] for hit in added.values())
    assert {c.dcid for c in result.candidates} == recalled_dcids | joined


_DISASTER_RISK_REDUCTION = code(
    "CRSPurposeCode43060", "crsPurpose", "disaster risk reduction", code="43060"
)
_CRS_DISASTER_RISK = flow(
    "TESTFIXTURE/Closure/CrsDisasterRisk", {"crsPurpose": _DISASTER_RISK_REDUCTION.dcid}, CRS
)


@pytest.mark.parametrize(
    ("variable", "joined"),
    [
        pytest.param("disaster risk mitigation aid", set(), id="bare-mitigation"),
        pytest.param("aid for disaster risk mitigation", set(), id="bare-mitigation-trailing"),
        pytest.param(
            "climate mitigation aid for disaster risk",
            {CLIMATE_TOTAL.dcid},
            id="climate-mitigation",
        ),
        pytest.param(
            "climate finance for disaster risk", {CLIMATE_TOTAL.dcid}, id="climate-finance"
        ),
    ],
)
def test_a_bare_climate_word_brings_no_climate_family_beside_another_code_system(variable, joined):
    """No CRS code reads "disaster risk mitigation", and the CRS disaster risk reduction
    row recalled for it gains no climate family through bare "mitigation", which names the
    objective only on a climate shape. "Climate mitigation" and "climate finance" name it
    in every code system and bring the family in."""
    rows = (*ROWS, _CRS_DISASTER_RISK)
    graph = families_graph(variable, ((_CRS_DISASTER_RISK.dcid, 0.8),), rows=rows)
    with serving_index(families_index((*CODES, _DISASTER_RISK_REDUCTION), rows=rows)):
        result = asyncio.run(
            recall(variable, [], graph=graph, resolver=make_resolver(graph), raw_query=variable)
        )

    assert result.hits is not None
    assert {hit.dcid for hit in result.hits} - {_CRS_DISASTER_RISK.dcid} == joined


_DAC1_DISBURSEMENTS = _row(
    "TESTFIXTURE/Closure/Dac1OdaDisbursements",
    "FinancialFlow",
    ("financingProvider",),
    {
        "financialFlowType": "Disbursement",
        "nettingBasis": "Gross",
        "dac1AidType": "DAC1AidType1010",
    },
    DAC1,
)


@pytest.mark.parametrize(
    ("recalled", "joined"),
    [
        pytest.param(
            (DAC1_COMMITMENTS, CLIMATE_TOTAL_COMMITMENTS),
            set(),
            id="read-on-the-recalled-five-tuple",
        ),
        pytest.param(
            (DAC1_COMMITMENTS,),
            {CLIMATE_TOTAL.dcid, CLIMATE_TOTAL_COMMITMENTS.dcid},
            id="read-on-neither",
        ),
    ],
)
def test_a_five_tuple_only_a_basis_row_holds_reads_what_its_recalled_five_tuple_reads(
    recalled, joined
):
    """DAC1's disbursements join as a basis row of its recalled commitments. Where a
    recalled family of the commitments' five-tuple reads "climate", the disbursements'
    five-tuple gains no family, as "humanitarian aid" read on DAC2a's amounts keeps the CRS
    grant equivalents out; where none does, the climate finance families of both five-tuples
    join."""
    hits = [
        *(
            DetectedSV(dcid=row.dcid, score=0.8, type_of="StatisticalVariable", sentence=None)
            for row in recalled
        ),
        DetectedSV(
            dcid=_DAC1_DISBURSEMENTS.dcid,
            score=0.8,
            type_of="StatisticalVariable",
            sentence=None,
            rival=True,
            basis_of=frozenset({DAC1_COMMITMENTS.dcid}),
        ),
    ]
    index = families_index(rows=(*ROWS, _DAC1_DISBURSEMENTS))
    widened = with_reading_families(
        hits,
        phrases=code_phrases("climate finance", index),
        catalogue=FakeCatalogue(),
        index=index,
    )

    assert {sv.dcid for sv in widened} - {hit.dcid for hit in hits} == joined


def families_coverage(rows: tuple[StatVarRow, ...] = ROWS) -> FakeCoverageService:
    """Each of index `rows`' series from Germany, to Kenya where the row declares a
    recipient, in 2021 and 2022, one facet per dataset."""
    return FakeCoverageService(
        build_coverage_index(
            [
                (
                    row.dcid,
                    row.datasets[0],
                    DEU,
                    KEN if "financingRecipient" in row.observation_properties else ABSENT_ENTITY,
                    [2021, 2022],
                )
                for row in rows
            ],
            role_names={
                row.dcid: RoleNames(
                    donor="financingProvider",
                    recipient="financingRecipient"
                    if "financingRecipient" in row.observation_properties
                    else None,
                )
                for row in rows
            },
        )
    )


class _ElectFirst:
    """Elects the first shape on the menu with no bindings."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


@pytest.mark.parametrize(
    ("query", "variable", "recalled", "climate", "objective"),
    [
        pytest.param(
            "germany adaptation finance disbursements 2022",
            "adaptation finance disbursements",
            ((CRS_HEALTH.dcid, 0.8),),
            CLIMATE_TOTAL,
            ADAPTATION,
            id="adaptation-finance-disbursements",
        ),
        pytest.param(
            "climate finance from Germany in 2022",
            "climate finance",
            ((DAC1_COMMITMENTS.dcid, 0.8), (_SDG_CLIMATE, 0.7)),
            CLIMATE_TOTAL_COMMITMENTS,
            TOTAL,
            id="climate-finance",
        ),
    ],
)
def test_the_injected_climate_family_is_elected_with_the_objective_the_query_reads(
    query, variable, recalled, climate, objective, caplog
):
    """The injected family is logged as a closure row, displaces the recalled family of its
    five-tuple that reads none of the query (`elect_five_tuple_family`), and answers with
    the objective the variable names."""
    binder = MenuRecordingBinder()
    graph = families_graph(query, recalled)
    with serving_index(families_index()), caplog.at_level(logging.INFO):
        coverage = families_coverage()
        result = asyncio.run(
            resolve_variable(
                variable,
                entities=["Germany"],
                date_request=None,
                detect_query=query,
                role_query=query,
                entity_roles=door_roles_for_test_query(query, ["Germany"]),
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_ElectFirst(),
                binder=binder,
                sdmx=FakeSdmxClient(observations={}),
                base_timing={},
                coverage=coverage.snapshot(),
            )
        )

    (pool_log,) = [r for r in caplog.records if r.getMessage().startswith("shape pool")]
    assert len(pool_log.pool_origins["closure"]) == 1, pool_log.pool_origins
    assert pool_log.pool_origins["injected"] == [], pool_log.pool_origins
    assert len(binder.menus) == 1
    menu = binder.menus[0]
    assert climate.dcid in menu[0], menu
    assert all(recalled[0][0] not in shape for shape in menu), menu
    assert result.status == "definite", result
    identity = result.specs[0].definition.identity
    slots = {slot.property: slot.binding for slot in identity.slots}
    assert slots["climatePolicyObjective"].ref == objective, identity


def test_a_part_scans_its_variable_in_every_system_once(monkeypatch):
    """Recall's closure reads the variable in every code system, and the bind phase's readers
    take that scan (`qualifier_lookup.scan_everywhere`) without scanning it again."""
    scans: list[str] = []
    scan = qualifier_lookup.recognise_raw

    def counting(text, lexicon, vocabulary, datasets=()):
        if vocabulary is None and text == "adaptation finance disbursements":
            scans.append(text)
        return scan(text, lexicon, vocabulary, datasets)

    monkeypatch.setattr(qualifier_lookup, "recognise_raw", counting)
    monkeypatch.setattr(qualifier_match, "recognise_raw", counting)
    query = "germany adaptation finance disbursements 2022"
    graph = families_graph(query, ((CRS_HEALTH.dcid, 0.8),))
    with serving_index(families_index()):
        coverage = families_coverage()
        result = asyncio.run(
            resolve_variable(
                "adaptation finance disbursements",
                entities=["Germany"],
                date_request=None,
                detect_query=query,
                role_query=query,
                entity_roles=door_roles_for_test_query(query, ["Germany"]),
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_ElectFirst(),
                binder=MenuRecordingBinder(),
                sdmx=FakeSdmxClient(observations={}),
                base_timing={},
                coverage=coverage.snapshot(),
            )
        )

    assert result.status == "definite", result
    assert scans == ["adaptation finance disbursements"]
