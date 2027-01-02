"""`trace.resolved_sources`, the sentence's source and coverage's source count all read the facets
the answer's read plan serves, on every route.
"""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass

import httpx
import pytest

import search.engine.region.candidate_grounding as candidate_grounding
import search.engine.region.definition_ground as definition_ground
import search.engine.region.phase_answer as phase_answer
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.plan import render_sentence, render_sentence_plan
from dfo_apis.search.retrieval.plans.coverage import citable_source_ids
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan, PairPlan, ReadPlan
from dfo_apis.search.retrieval.plans.read_plan import facets_served
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search import test_parsed_pipeline as parsed
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    CoverageRow,
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    SDMX_CSV_CONTENT_TYPE,
    ObsFacetFixture,
    csv_header,
    csv_row,
    door_roles_for_test_query,
    materialise_double_from_obs,
    walk_options,
    with_member_arcs,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


FLOW = "TESTFIXTURE/CitedSources/Flow"
ALT_FLOW = "TESTFIXTURE/CitedSources/FlowAlt"
ALAND, BLAND, CREDITOR = "country/AAA", "country/BBB", "country/CRA"
_PLACES = {"Aland": ALAND, "Bland": BLAND}
IDS, ALT, _PROJ = "dc/base/Ids", "dc/base/Alt", "dc/base/Proj"
LABELS = {IDS: "IDS", ALT: "Alternative", _PROJ: "Projections"}
_ROLE_NAMES = RoleNames(donor="creditor", recipient="debtor")
CLOSED = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)

ROUTES = pytest.mark.parametrize(
    ("discovered", "bulk"),
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["named-per_pair", "named-bulk", "discovered-per_pair", "discovered-bulk"],
)


def _flow_arcs(measured_property: str = "amount") -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": measured_property}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        # The qualifier a unit request converts, as materialise reads it (`_UNIT_ARCS`).
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
    }


def nodes() -> dict:
    return {
        **{dcid: {"label": name, "type": "Country"} for name, dcid in _PLACES.items()},
        FLOW: {"label": "Test flow", "arcs": _flow_arcs()},
        ALT_FLOW: {"label": "Alternate flow", "arcs": _flow_arcs("amountAlt")},
        **{dcid: {"label": label} for dcid, label in LABELS.items()},
    }


def two_source_rows(flow: str = FLOW, unserved_years: range = range(2016, 2019)) -> list:
    """`f9` is a shorter series the election ranks below `f1`, so the plan serves no point of it."""
    return [
        (flow, "f1", CREDITOR, ALAND, list(range(2010, 2021))),
        (flow, "f1", CREDITOR, BLAND, list(range(2010, 2021))),
        (flow, "f9", CREDITOR, ALAND, list(unserved_years)),
    ]


TWO_SOURCES = {"f1": FacetMetadata(provenance_id=IDS), "f9": FacetMetadata(provenance_id=ALT)}


class BindLLM:
    def __init__(self, also_plausible: tuple[int, ...] = ()) -> None:
        self._also_plausible = list(also_plausible)

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(0, bindings=[], also_plausible=self._also_plausible),
            None,
        )


def spy_plans(monkeypatch, module) -> list[ReadPlan | None]:
    plans: list[ReadPlan | None] = []
    real = module.filter_answer

    def _filter_answer(*args, **kwargs):
        filtered = real(*args, **kwargs)
        plans.append(filtered.plan)
        return filtered

    monkeypatch.setattr(module, "filter_answer", _filter_answer)
    return plans


def role_answer(
    monkeypatch,
    search_settings,
    *,
    discovered: bool,
    bulk: bool,
    rows: list[CoverageRow],
    metadata: dict[str, FacetMetadata],
    flows: tuple[str, ...] = (FLOW,),
    date_request: DateRequest | None = CLOSED,
    llm: BindLLM | None = None,
    sdmx: FakeSdmxClient | None = None,
    unit_text: str | None = None,
    options: EngineOptions | None = None,
):
    """With `discovered`, the destinations are on the open axis; with `bulk`, they are read in one
    read.
    """
    search_settings(obs_preview_max_pairs=1 if bulk else 120)
    index = patch_coverage(
        monkeypatch,
        rows,
        role_names=dict.fromkeys(flows, _ROLE_NAMES),
        facet_metadata=metadata,
    )
    entities = [] if discovered else list(_PLACES)
    query = "debt flows" if discovered else "debt flows to Aland and Bland"
    graph = FakeGraph(
        nodes=nodes(),
        detect={
            query: {
                "svs": list(flows),
                "cosine_scores": [0.9 - 0.05 * i for i in range(len(flows))],
            }
        },
        resolve=_PLACES,
        obs={},
    )
    result = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=entities,
            date_request=date_request,
            detect_query=query,
            role_query=query,
            entity_roles=door_roles_for_test_query(query, entities),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or BindLLM(),
            sdmx=sdmx or FakeSdmxClient(observations={}, availability={}),
            base_timing={},
            unit_text=unit_text,
            coverage=FakeCoverageService(index).snapshot(),
            options=options or EngineOptions(),
        )
    )
    return result, index


def resubmit(
    spec: Spec,
    index,
    *,
    facets: dict | None = None,
    sdmx: FakeSdmxClient | None = None,
    options: EngineOptions | None = None,
):
    identity = spec.definition.identity
    if facets is not None:
        identity = BaseIdentity.model_validate(
            {**identity.model_dump(mode="python"), "facets": facets}
        )
    graph = FakeGraph(nodes=nodes(), detect={}, resolve={}, obs={})
    options = options or EngineOptions()
    return resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity),
        graph=graph,
        sdmx=sdmx or FakeSdmxClient(observations={}, availability={}),
        coverage=FakeCoverageService(index).snapshot(),
        options=dataclasses.replace(
            options, materialise_graph=with_member_arcs(options.materialise_graph, graph)
        ),
    )


def _stated_sources(spec: Spec) -> tuple[list[str], int | None, str]:
    resolved = spec.resolved
    dims = {d.label: d.count for d in resolved.coverage.dimensions or []}
    return (
        [ref.ref for ref in resolved.trace.resolved_sources],
        dims.get("sources"),
        render_sentence(spec),
    )


def _assert_cites(spec: Spec, plan: ReadPlan | None, expected: list[str]) -> str:
    assert plan is not None
    assert citable_source_ids(facets_served(plan)) == expected
    sources, count, sentence = _stated_sources(spec)
    assert sources == expected
    assert count == len(expected)
    for dcid, label in LABELS.items():
        assert (label in sentence) == (dcid in expected), sentence
    return sentence


@ROUTES
def test_an_unchanged_role_resubmit_states_the_sources_its_first_answer_did(
    monkeypatch, search_settings, discovered: bool, bulk: bool
) -> None:
    first, index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=two_source_rows(),
        metadata=TWO_SOURCES,
    )
    assert first.status == "definite", (first.status, first.no_data_reason)
    plans = spy_plans(monkeypatch, definition_ground)

    again = resubmit(first.specs[0], index)

    assert again.status == "definite", (again.status, again.no_data_reason)
    assert again.specs[0].spec_id == first.specs[0].spec_id
    (plan,) = plans
    assert isinstance(plan, BulkPlan if bulk else PairPlan)
    _assert_cites(again.specs[0], plan, [IDS])
    assert _stated_sources(again.specs[0]) == _stated_sources(first.specs[0])


USD = "CurrencyUSD"
_UNIT_ARCS = {
    FLOW: {"measurementQualifier": ("Nominal",)},
    ALT_FLOW: {"measurementQualifier": ("Nominal",)},
    USD: {"typeOf": ("CurrencyUnit",), "rateEntity": ("dc/base/UsRate",)},
}


@dataclass(frozen=True)
class _DollarCase:
    metadata: dict[str, FacetMetadata]
    facet_id: str
    source: str
    places: tuple[str, ...]
    years: range


DOLLAR_CASES = {
    # Both report dollars, and the plan elects the longer IDS series.
    "both_sources": _DollarCase(
        metadata={
            "f1": FacetMetadata(provenance_id=IDS, unit=USD),
            "f9": FacetMetadata(provenance_id=ALT, unit=USD),
        },
        facet_id="f1",
        source=IDS,
        places=(ALAND, BLAND),
        years=range(2015, 2021),
    ),
    # IDS reports no unit, so the plan serves Alternative at Aland.
    "runner_up_alone": _DollarCase(
        metadata={
            "f1": FacetMetadata(provenance_id=IDS),
            "f9": FacetMetadata(provenance_id=ALT, unit=USD),
        },
        facet_id="f9",
        source=ALT,
        places=(ALAND,),
        years=range(2016, 2019),
    ),
}
_DOLLARS = pytest.mark.parametrize("dollars", list(DOLLAR_CASES))


def dollar_options(case: _DollarCase, flows: tuple[str, ...] = (FLOW,)) -> EngineOptions:
    fixture = ObsFacetFixture(facet_id=case.facet_id, provenance_id=case.source, unit=USD)
    bodies = {
        flow: csv_header(["creditor", "debtor"])
        + "".join(
            csv_row(
                stat_var=flow,
                role_dcids=[CREDITOR, place],
                fixture=fixture,
                date_str=str(case.years[-1]),
                value=1.0,
            )
            for place in case.places
        )
        for flow in flows
    }

    def handler(request: httpx.Request) -> httpx.Response:
        flow = request.url.params.get("c[variableMeasured]", "")
        return httpx.Response(
            200, text=bodies[flow], headers={"content-type": SDMX_CSV_CONTENT_TYPE}
        )

    return EngineOptions(
        materialise_graph=FakeGraphReader(arcs=_UNIT_ARCS),
        materialise_sdmx=MaterialiseSdmxClient(
            base_url=MATERIALISE_BASE_URL, transport=httpx.MockTransport(handler)
        ),
        rate_cache=RateTableCache(),
    )


def dollar_series(case: _DollarCase, flows: tuple[str, ...] = (FLOW,)) -> FakeSdmxClient:
    years = [str(y) for y in case.years]
    facet = Facet(
        facet_id=case.facet_id,
        earliest_date=years[0],
        latest_date=years[-1],
        obs_count=len(years),
        dates=years,
        values=[1.0] * len(years),
        provenance_id=case.source,
        unit=USD,
    )
    return FakeSdmxClient(
        observations={
            flow: {(("creditor", CREDITOR), ("debtor", place)): [facet] for place in case.places}
            for flow in flows
        },
        availability={},
    )


@ROUTES
@_DOLLARS
def test_a_unit_request_cites_the_sources_its_plan_serves(
    monkeypatch, search_settings, discovered: bool, bulk: bool, dollars: str
) -> None:
    case = DOLLAR_CASES[dollars]
    plans = spy_plans(monkeypatch, phase_answer)

    result, _index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=two_source_rows(),
        metadata=case.metadata,
        unit_text="USD",
        sdmx=dollar_series(case),
        options=dollar_options(case),
    )

    assert result.status == "definite", (result.status, result.no_data_reason)
    (plan,) = plans
    assert isinstance(plan, BulkPlan if bulk else PairPlan)
    _assert_cites(result.specs[0], plan, [case.source])


@ROUTES
def test_a_unit_filter_cites_the_sources_the_narrowed_plan_serves(
    monkeypatch, search_settings, discovered: bool, bulk: bool
) -> None:
    first, index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=two_source_rows(),
        metadata={
            "f1": FacetMetadata(provenance_id=IDS, unit="USD"),
            "f9": FacetMetadata(provenance_id=ALT, unit="EUR"),
        },
    )
    assert first.status == "definite", (first.status, first.no_data_reason)
    assert _stated_sources(first.specs[0])[0] == [IDS]
    plans = spy_plans(monkeypatch, definition_ground)

    again = resubmit(first.specs[0], index, facets={"unit": IdentityBindingValue(ref="EUR")})

    assert again.status == "definite", (again.status, again.no_data_reason)
    (plan,) = plans
    _assert_cites(again.specs[0], plan, [ALT])


def candidate_rows() -> list[CoverageRow]:
    return [*two_source_rows(FLOW), *two_source_rows(ALT_FLOW)]


@ROUTES
def test_an_also_plausible_candidate_cites_the_sources_its_plan_serves(
    monkeypatch, search_settings, discovered: bool, bulk: bool
) -> None:
    flows = (FLOW, ALT_FLOW)
    plans = spy_plans(monkeypatch, candidate_grounding)

    result, _index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=candidate_rows(),
        metadata=TWO_SOURCES,
        flows=flows,
        llm=BindLLM(also_plausible=(1,)),
    )

    assert result.status == "candidates", (result.status, result.no_data_reason)
    assert len(result.specs) == len(plans) == 2
    for spec, plan in zip(result.specs, plans, strict=True):
        assert isinstance(plan, BulkPlan if bulk else PairPlan)
        _assert_cites(spec, plan, [IDS])


@ROUTES
@_DOLLARS
def test_an_also_plausible_candidate_under_a_unit_request_cites_its_plan(
    monkeypatch, search_settings, discovered: bool, bulk: bool, dollars: str
) -> None:
    case = DOLLAR_CASES[dollars]
    flows = (FLOW, ALT_FLOW)
    plans = spy_plans(monkeypatch, candidate_grounding)

    result, _index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=candidate_rows(),
        metadata=case.metadata,
        flows=flows,
        llm=BindLLM(also_plausible=(1,)),
        unit_text="USD",
        sdmx=dollar_series(case, flows),
        options=dollar_options(case, flows),
    )

    assert result.status == "candidates", (result.status, result.no_data_reason)
    assert len(result.specs) == len(plans) == 2
    for spec, plan in zip(result.specs, plans, strict=True):
        _assert_cites(spec, plan, [case.source])


@ROUTES
@pytest.mark.parametrize("second_source", [False, True], ids=["one_facet", "sourced_runner_up"])
def test_a_plan_serving_no_provenance_cites_nothing(
    monkeypatch, search_settings, discovered: bool, bulk: bool, second_source: bool
) -> None:
    """With `second_source` the role index lists a source no plan elects, which must not be cited."""
    plans = spy_plans(monkeypatch, phase_answer)

    result, _index = role_answer(
        monkeypatch,
        search_settings,
        discovered=discovered,
        bulk=bulk,
        rows=two_source_rows() if second_source else two_source_rows()[:2],
        metadata={
            "f1": FacetMetadata(provenance_id=None),
            "f9": FacetMetadata(provenance_id=ALT),
        },
    )

    assert result.status == "definite", (result.status, result.no_data_reason)
    (plan,) = plans
    _assert_cites(result.specs[0], plan, [])
    assert not any(
        token.axis == "source" and token.text for token in render_sentence_plan(result.specs[0])
    )


USD_SOURCE, EUR_SOURCE = "dc/base/UsdSource", "dc/base/EurSource"
_STANDARD_LABELS = {USD_SOURCE: "USD Source", EUR_SOURCE: "EUR Source"}


def fertility(monkeypatch, *, time_text: str | None = None) -> tuple[Spec, ReadPlan | None]:
    plans = spy_plans(monkeypatch, phase_answer)
    result = parsed.resolve_parsed(
        [parsed.fertility_kenya_part(time_text=time_text)],
        graph=parsed.graph_with_two_unit_facets_on_fertility_kenya(),
    )
    assert result.status == "definite", result
    (plan,) = plans
    return result.parts[0].spec, plan


def _assert_cites_standard(spec: Spec, plan: ReadPlan | None, expected: list[str]) -> None:
    assert plan is not None
    assert citable_source_ids(facets_served(plan)) == expected
    sources, count, sentence = _stated_sources(spec)
    assert sources == expected
    assert count == len(expected)
    for dcid, label in _STANDARD_LABELS.items():
        assert (label in sentence) == (dcid in expected), sentence


@pytest.mark.parametrize("time_text", ["latest", "2018 to 2020", None], ids=str)
def test_a_standard_answer_cites_the_sources_its_plan_serves(monkeypatch, time_text) -> None:
    """EUR Source has no point the plan serves under these date requests."""
    spec, plan = fertility(monkeypatch, time_text=time_text)

    _assert_cites_standard(spec, plan, [USD_SOURCE])


def resubmit_fertility(monkeypatch, spec: Spec, *, facets: dict | None = None):
    plans = spy_plans(monkeypatch, definition_ground)
    identity = spec.definition.identity
    if facets is not None:
        identity = BaseIdentity.model_validate(
            {**identity.model_dump(mode="python"), "facets": facets}
        )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(parsed.two_unit_facets_obs())
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=identity,
        ),
        graph=parsed.graph_with_two_unit_facets_on_fertility_kenya(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            parsed.graph_with_two_unit_facets_on_fertility_kenya(),
            EngineOptions(
                materialise_graph=with_member_arcs(
                    materialise_graph, parsed.graph_with_two_unit_facets_on_fertility_kenya()
                ),
                materialise_sdmx=materialise_sdmx,
            ),
        ),
    )
    assert region.status == "definite", (region.status, region.no_data_reason)
    (plan,) = plans
    return region.specs[0], plan


def test_an_unchanged_standard_resubmit_states_the_sources_its_first_answer_did(
    monkeypatch,
) -> None:
    first, _plan = fertility(monkeypatch)

    again, plan = resubmit_fertility(monkeypatch, first)

    assert again.spec_id == first.spec_id
    _assert_cites_standard(again, plan, [USD_SOURCE])
    assert _stated_sources(again) == _stated_sources(first)


def test_a_standard_unit_filter_cites_the_sources_the_narrowed_plan_serves(monkeypatch) -> None:
    first, _plan = fertility(monkeypatch)

    again, plan = resubmit_fertility(
        monkeypatch, first, facets={"unit": IdentityBindingValue(ref="CurrencyEUR")}
    )

    _assert_cites_standard(again, plan, [EUR_SOURCE])


_POPULATION = "Count_Person"
_ZETA, _YPSILON = "country/ZZZ", "country/YYY"
_WDI, _UN_DATA, _PROJECTIONS = "dc/base/Wdi", "dc/base/UnData", "dc/base/Projections"
_PLACE_SOURCE_LABELS = {_WDI: "WDI", _UN_DATA: "UN data", _PROJECTIONS: "Projections"}


def _facet(facet_id: str, provenance: str, years: list[int]) -> dict:
    dates = [str(y) for y in years]
    return {
        "facetId": facet_id,
        "provenanceId": provenance,
        "earliestDate": dates[0],
        "latestDate": dates[-1],
        "obsCount": len(dates),
        "dates": dates,
        "values": [1.0] * len(dates),
    }


def _two_place_graph(obs: dict) -> FakeGraph:
    return FakeGraph(
        nodes={
            _POPULATION: {
                "label": "Population",
                "type": "StatisticalVariable",
                "arcs": {
                    "populationType": {"nodes": [{"dcid": "Person"}]},
                    "measuredProperty": {"nodes": [{"dcid": "count"}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                },
            },
            _ZETA: {"label": "Zeta", "type": "Country"},
            _YPSILON: {"label": "Ypsilon", "type": "Country"},
            **{dcid: {"label": label} for dcid, label in _PLACE_SOURCE_LABELS.items()},
        },
        obs=obs,
        detect={"population": {"svs": [_POPULATION]}},
        resolve={"Zeta": _ZETA, "Ypsilon": _YPSILON},
    )


def _two_place_answer(obs: dict, places: tuple[str, ...], date_request: DateRequest | None):
    graph = _two_place_graph(obs)
    query = "population of " + " and ".join(places)
    return asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=list(places),
            date_request=date_request,
            detect_query="population",
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=BindLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(),
        )
    )


def _two_place_resubmit(spec: Spec, obs: dict, *, facets: dict | None = None):
    payload = spec.definition.identity.model_dump(mode="python")
    if facets is not None:
        payload["facets"] = facets
    return resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(
            identity=BaseIdentity.model_validate(payload),
        ),
        graph=_two_place_graph(obs),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_two_place_graph(obs), EngineOptions()),
    )


# WDI covers both places, so it is the variable's one source, and Projections serves nothing.
_PROJECTION_AT_ZETA = {
    f"{_POPULATION}|{_ZETA}": [
        _facet("fw", _WDI, [*range(2010, 2015), *range(2018, 2021)]),
        _facet("fp", _PROJECTIONS, list(range(2021, 2031))),
    ],
    f"{_POPULATION}|{_YPSILON}": [_facet("fw", _WDI, list(range(2010, 2021)))],
}


@pytest.mark.parametrize("places", [("Zeta", "Ypsilon"), ("Ypsilon", "Zeta")], ids="-".join)
def test_a_two_place_resubmit_cites_the_source_its_first_answer_cites(monkeypatch, places) -> None:
    plans = spy_plans(monkeypatch, phase_answer)
    first = _two_place_answer(_PROJECTION_AT_ZETA, places, None)
    assert first.status == "definite", (first.status, first.no_data_reason)
    assert plans and plans[0] is not None
    assert citable_source_ids(facets_served(plans[0])) == [_WDI]

    again = _two_place_resubmit(first.specs[0], _PROJECTION_AT_ZETA)

    assert again.status == "definite", (again.status, again.no_data_reason)
    for result in (first, again):
        spec = result.specs[0]
        assert [ref.ref for ref in spec.resolved.trace.resolved_sources] == [_WDI]
        assert render_sentence(spec).endswith(", 2010 to 2020. WDI.")


# Zeta has WDI for 2000 to 2018 and UN data for 2019 to 2022; Ypsilon WDI alone.
_UN_RECENT_AT_ZETA = {
    f"{_POPULATION}|{_ZETA}": [
        _facet("fw", _WDI, list(range(2000, 2019))),
        _facet("fu", _UN_DATA, list(range(2019, 2023))),
    ],
    f"{_POPULATION}|{_YPSILON}": [_facet("fw", _WDI, list(range(2005, 2021)))],
}


@pytest.mark.parametrize("places", [("Zeta",), ("Zeta", "Ypsilon")], ids="-".join)
def test_a_pinned_source_with_no_point_in_the_years_names_the_span_it_runs(places) -> None:
    until_2012 = DateRequest(window=TimeWindow(start_year=None, end_year=2012), latest=False)
    first = _two_place_answer(_UN_RECENT_AT_ZETA, places, until_2012)
    assert first.status == "definite", (first.status, first.no_data_reason)

    pinned = _two_place_resubmit(
        first.specs[0],
        _UN_RECENT_AT_ZETA,
        facets={"provenance": IdentityBindingValue(ref=_UN_DATA)},
    )

    assert (pinned.status, pinned.no_data_reason) == ("no_data", "no_observations")
    assert pinned.window_gap_fact is not None
    assert (pinned.window_gap_fact.asked, pinned.window_gap_fact.data_years) == (
        "2012 or earlier",
        (2019, 2022),
    )


@pytest.mark.parametrize("places", [("Zeta", "Ypsilon"), ("Ypsilon", "Zeta")], ids="-".join)
def test_a_two_place_answer_and_its_resubmit_name_their_places_in_one_order(places) -> None:
    first = _two_place_answer(_PROJECTION_AT_ZETA, places, None)
    again = _two_place_resubmit(first.specs[0], _PROJECTION_AT_ZETA)

    for result in (first, again):
        assert result.status == "definite", (result.status, result.no_data_reason)
        spec = result.specs[0]
        (where,) = [s for s in spec.resolved.slots if s.key.axis == "where"]
        assert [v.ref.ref for v in where.binding.values] == [_YPSILON, _ZETA]
        assert [e.ref for e in spec.resolved.entities] == [_YPSILON, _ZETA]
        assert render_sentence(spec).startswith("Population in Ypsilon and Zeta, ")
    assert render_sentence(first.specs[0]) == render_sentence(again.specs[0])
