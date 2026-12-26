"""A constant-price question that names no base year takes the declared one, or, on route 4
of `/v2`, the nearest its currency has a rate for (`phase_shared.own_base_year`). A base
year the words name is refused with the nearest that work."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.reading.words.unit_text import BoundUnitRequest
from dfo_apis.search.render.parts.assumptions import assumptions_for
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.search.runtime.errors import RateGap
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region import candidate_grounding
from search.engine.region.candidate_grounding import _CandidateConversion
from search.engine.region.candidate_unit_election import CandidateUnitElections
from search.engine.region.candidates import _Candidate
from search.engine.region.convertibility import UnitCoverage, rate_gap
from search.engine.region.facets import FilteredAnswer
from search.engine.region.phase_shared import candidate_unit, own_base_year
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions, ResolveState
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    conversion_table_nodes,
    csv_header,
    csv_row,
    facet_from_fixture,
)
from tests.apis.search.test_currency_unmapped_omitted_gate import fresh_state
from tests.apis.search.test_unit_request_period import _CRS, _ROLES, _SV, _elected, _plan, _tables
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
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

_KEN = "country/KEN"
_OUTPUT = "TESTFIXTURE/BaseYearDefault/Output"
_PROVENANCE = "dc/base/BaseYearDefault"
_RECIPE = "ConversionRecipeDAC"
_QUERY = "base year default output"
_FACET = ObsFacetFixture(
    facet_id="native",
    points=(("2021", 100.0), ("2022", 110.0)),
    provenance_id=_PROVENANCE,
    unit="CurrencyUSD",
)
_ARCS = {
    "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
    "name": {"nodes": [{"value": "Base year default output"}]},
    "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
    "measuredProperty": {"nodes": [{"dcid": "testBaseYearAmount"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
    "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
}


class _FirstShape:
    async def generate_structured(self, *, prompt, system, schema):
        return elected_reply(0), None


_YEARS = tuple(range(2020, 2026))


def _ask(
    unit_text: str,
    *,
    riyal_years: tuple[int, ...] = _YEARS,
    deflator_years: tuple[int, ...] = _YEARS,
    settles: bool = True,
):
    """The answer to Kenya's output in `unit_text`, where the tables hold the riyal's rate in
    `riyal_years`, Kenya's deflator in `deflator_years` and dollars from 2020 to 2025, and
    declare 2024."""
    rows = csv_header(["observationAbout"]) + "".join(
        csv_row(stat_var=_OUTPUT, role_dcids=[_KEN], fixture=_FACET, date_str=date, value=value)
        for date, value in _FACET.points
    )
    server = RateTableServer(
        recipe_table_bodies(
            _RECIPE,
            rates={
                "CurrencyUSD": dict.fromkeys(_YEARS, 1.0),
                "CurrencySAR": dict.fromkeys(riyal_years, 3.75),
            },
            deflators={_KEN: dict.fromkeys(deflator_years, 100.0)},
        ),
        fallback=lambda _request: httpx.Response(
            200,
            text=rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        ),
    )
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _OUTPUT: {"label": "Base year default output", "arcs": _ARCS},
            **conversion_table_nodes(),
        },
        detect={_QUERY: {"svs": [_OUTPUT], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN},
        obs={
            f"{_OUTPUT}|{_KEN}": [
                {
                    "facetId": _FACET.facet_id,
                    "earliestDate": "2021",
                    "latestDate": "2022",
                    "obsCount": 2,
                    "provenanceId": _PROVENANCE,
                    "unit": "CurrencyUSD",
                    "dates": ["2021", "2022"],
                    "values": [100.0, 110.0],
                }
            ]
        },
    )
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({_PROVENANCE: _RECIPE}),
        tables=MappingProxyType(
            {
                _RECIPE: RecipeTables(
                    rate_years={"USD": frozenset(_YEARS), "SAR": frozenset(riyal_years)},
                    deflator_years={_KEN: frozenset(deflator_years)},
                    base_year_min=2020,
                    base_year_max=2025,
                )
            }
        ),
        national_currencies=MappingProxyType({}),
        default_base_year=2024,
    )
    with (
        bound_conversion_catalogue(catalogue),
        answering(AnswerProfile(base_years_settled=True)) if settles else nullcontext(),
    ):
        return asyncio.run(
            resolve_variable(
                _QUERY,
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=_QUERY,
                role_query=_QUERY,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_FirstShape(),
                sdmx=FakeSdmxClient(),
                base_timing={},
                unit_text=unit_text,
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(
                    materialise_graph=FakeGraphReader(
                        facets={(_OUTPUT, _KEN): [facet_from_fixture(_FACET)]},
                        arcs={
                            _OUTPUT: dict(CONVERTIBLE_STAT_VAR_ARCS),
                            **conversion_arcs(
                                recipe_id=_RECIPE,
                                provenance_id=_PROVENANCE,
                                currencies={"CurrencyUSD": (), "CurrencySAR": ()},
                            ),
                        },
                    ),
                    materialise_sdmx=server.client(base_url=MATERIALISE_BASE_URL),
                    rate_cache=RateTableCache(),
                ),
            )
        )


@pytest.mark.parametrize(
    ("riyal_years", "taken"),
    [
        ((2020, 2021, 2022, 2023, 2025), 2023),
        ((2025,), 2025),
        ((2020, 2021), 2021),
        ((2020, 2021, 2022, 2023, 2024, 2025), 2024),
    ],
    ids=["middle", "start", "end", "none"],
)
def test_an_unnamed_base_year_is_one_the_currency_has_a_rate_for(riyal_years, taken) -> None:
    """The answer states the year it took and why, unless it is the declared one."""
    result = _ask("constant SAR", riyal_years=riyal_years)

    assert result.status == "definite", result
    (spec,) = result.specs
    unit = spec.definition.identity.facets["unit"].request
    assert (unit.prices, unit.base_year) == ("constant", taken)
    stated = [(a.refs, a.text) for a in assumptions_for(spec) if a.binding_ref == "unit:"]
    assert stated == (
        [([str(taken)], f"constant {taken} prices, since 2024 has no exchange rate")]
        if taken != 2024
        else []
    )


@pytest.mark.parametrize(
    ("unit_text", "settles"),
    [("constant 2024 SAR", True), ("constant SAR", False)],
    ids=["named", "outside-the-switch"],
)
def test_a_base_year_is_replaced_only_where_unnamed_and_asked_to(unit_text, settles) -> None:
    result = _ask(unit_text, riyal_years=(2020, 2021, 2022, 2023, 2025), settles=settles)

    assert (result.status, result.no_data_reason) == ("no_data", "rate_coverage_gap")
    assert result.cause.code == "rate_missing"
    assert result.rate_gap == RateGap(
        unrated={"SAR": (2024,)}, asked=2024, accepted=(2020, 2021, 2022, 2023, 2025)
    )


def test_a_base_year_with_no_deflator_is_the_reason_stated() -> None:
    (spec,) = _ask("constant SAR", deflator_years=(2020, 2021, 2022, 2023)).specs

    assert spec.definition.identity.facets["unit"].request.base_year == 2023
    assert "constant 2023 prices, since 2024 has no deflator" in [
        a.text for a in assumptions_for(spec)
    ]


def test_a_currency_no_base_year_converts_refuses_and_says_so() -> None:
    result = _ask("constant SAR", riyal_years=())

    assert result.no_data_reason == "rate_coverage_gap"
    assert result.rate_gap.accepted == ()


def _flow_state(tables: RecipeTables) -> tuple[ResolveState, ConversionCatalogue]:
    """A part that asks for constant quetzales and names no base year, under `tables`."""
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({_CRS: _RECIPE}),
        tables=MappingProxyType({_RECIPE: tables}),
        national_currencies=MappingProxyType({}),
        default_base_year=2024,
    )
    state = fresh_state()
    state.unit_request = _IN_QUETZALES
    state.bound_unit_outcome = BoundUnitRequest(
        currency="GTQ",
        prices="constant",
        base_year=2024,
        request_basis={"currency": "bound", "prices": "bound", "base_year": "declared_default"},
        lexicon_version="test",
        request_hash="named-2024",
    )
    return state, catalogue


_IN_QUETZALES = IdentityUnitRequest(currency="GTQ", prices="constant", base_year=2024)


def _flow(plan: PairPlan) -> Materialised:
    return Materialised(
        sv_dcids=[_SV],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=plan,
        member_facts={
            _SV: ArcsMemberFacts(
                arcs={"observationProperties": {"nodes": [{"dcid": role} for role in _ROLES]}}
            )
        },
    )


def _given_by(plan: PairPlan, donor: str) -> PairPlan:
    """`plan` with `donor` for the German provider."""
    (series,) = plan.series
    roles = tuple(
        (role, donor if role == "financingProvider" else dcid) for role, dcid in series.role_tuple
    )
    return replace(plan, series=(replace(series, role_tuple=roles),))


def _german_deflators_to(last: int) -> RecipeTables:
    tables = _tables()
    held = {
        "country/DEU": frozenset(range(1960, last + 1)),
        "country/FRA": frozenset(range(1960, 2026)),
    }
    return replace(tables, deflator_years=held)


def test_the_base_year_of_a_flow_is_settled_on_its_donors_deflators() -> None:
    """German aid to Guatemala deflates by Germany's prices, which end in 2022 here, so the
    request takes 2022 although quetzales have a rate in every year."""
    state, catalogue = _flow_state(_german_deflators_to(2022))
    mat = _flow(_plan(2015, 2020))
    with bound_conversion_catalogue(catalogue), answering(AnswerProfile(base_years_settled=True)):
        own = own_base_year(state, mat, _elected(_IN_QUETZALES))

    assert own is not None
    assert (own.base_year, own.request_hash != "named-2024") == (2022, True)


def test_each_candidate_takes_its_own_base_year(monkeypatch: pytest.MonkeyPatch) -> None:
    """French prices reach the declared year and German ones end in 2022. The French reading
    stays at 2024 whichever is elected, and only the German one moves."""
    state, catalogue = _flow_state(_german_deflators_to(2022))
    state.materialise_graph = state.materialise_sdmx = cast(Any, object())
    german = _plan(2015, 2020)
    asked: list[int | None] = []

    def elections(_dcids, *, unit_request, **_kwargs):
        asked.append(unit_request.base_year)
        return CandidateUnitElections(elected=_elected(unit_request), refusals={})

    monkeypatch.setattr(candidate_grounding, "_candidate_unit_elections", elections)
    monkeypatch.setattr(
        candidate_grounding, "_candidate_observation_entities", lambda _cand: ({}, None)
    )
    monkeypatch.setattr(candidate_grounding, "fetch_scope_members", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(
        candidate_grounding,
        "_candidate_conversions",
        lambda _state, _candidates, filtered, *_rest: [
            _CandidateConversion(answer, UnitCoverage(), None) for answer in filtered
        ],
    )
    monkeypatch.setattr(
        candidate_grounding,
        "filter_answer",
        lambda mat, *_a, date_request, **_k: FilteredAnswer(
            mat.coverage, None, mat.read_plan, date_request
        ),
    )
    shape = cast(
        Any, SimpleNamespace(pop_type_dcid="DevelopmentFinanceFlow", meas_prop_dcid="amount")
    )
    candidates = [
        _Candidate(shape, [], _flow(plan), cast(Any, None), None, None, reading=None)
        for plan in (german, _given_by(german, "country/FRA"))
    ]
    with bound_conversion_catalogue(catalogue), answering(AnswerProfile(base_years_settled=True)):
        prep = candidate_grounding._prepare_candidate_context(state, candidates)

    taken = [candidate_unit(state, cand) for cand in prep.candidates]
    assert [unit.base_year for unit in taken if unit] == [2022, 2024]
    assert asked == [2024, 2022, 2024]


@pytest.mark.parametrize(
    ("asked", "window_base_year"),
    [(2023, None), (2024, 2023)],
    ids=["base-year-converts", "both-lack-a-rate"],
)
def test_a_stored_dataset_over_years_without_a_rate_names_the_window(
    asked: int, window_base_year: int | None
) -> None:
    """Dollars have a rate from 1980 and none in 1990, and the dataset runs from 1960. No base
    year adds a rate to those years, so the refusal lists none and names the years that
    convert. The same request on a fresh question reads those years alone."""
    dollars = frozenset(range(1980, 2032)) - {1990}
    tables = _tables()
    rates = {**tables.rate_years, "USD": dollars, "GTQ": frozenset(range(1980, 2032)) - {2024}}
    _state, catalogue = _flow_state(replace(tables, rate_years=rates))
    request = _IN_QUETZALES.model_copy(update={"base_year": asked})
    mat = _flow(_plan(1960, 2020))
    with bound_conversion_catalogue(catalogue):
        stored = rate_gap(mat, request, _elected(request), whole=True)
        fresh = rate_gap(mat, request, _elected(request))

    assert stored is not None and fresh is not None
    assert (stored.accepted, stored.window, stored.window_base_year) == (
        (),
        (1991, 2020),
        window_base_year,
    )
    assert stored.unrated["USD"] == (*range(1960, 1980), 1990)
    assert (2022 in fresh.accepted, fresh.window) == (True, None)
    assert "USD" not in fresh.unrated


def test_a_stored_dataset_at_current_prices_names_the_window_that_converts() -> None:
    _state, catalogue = _flow_state(_tables())
    request = IdentityUnitRequest(currency="GTQ", prices="current")
    with bound_conversion_catalogue(catalogue):
        gap = rate_gap(_flow(_plan(1970, 2020)), request, _elected(request), whole=True)

    assert gap == RateGap(unrated={"GTQ": tuple(range(1970, 1980))}, window=(1980, 2020))
