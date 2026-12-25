"""A constant-price question that names no base year takes the declared one, or, on route 4
of `/v2`, the nearest its currency has a rate for (`phase_shared.settle_base_year`). A base
year the words name is refused with the nearest that work."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import MappingProxyType

import httpx
import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.reading.words.unit_text import BoundUnitRequest
from dfo_apis.search.render.parts.assumptions import assumptions_for
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_apis.search.runtime.errors import ConvertibleBaseYears
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region.base_year_default import settling_base_years
from search.engine.region.phase_shared import settle_base_year
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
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
        settling_base_years() if settles else nullcontext(),
    ):
        return asyncio.run(
            resolve_variable(
                _QUERY,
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
    assert result.convertible_base_years == ConvertibleBaseYears(
        asked=2024, accepted=(2020, 2021, 2022, 2023, 2025)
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
    assert result.convertible_base_years.accepted == ()


def test_the_base_year_of_a_flow_is_settled_on_its_donors_deflators() -> None:
    """German aid to Guatemala deflates by Germany's prices, which end in 2022 here, so the
    request takes 2022 although quetzales have a rate in every year."""
    tables = _tables()
    held = {**tables.deflator_years, "country/DEU": frozenset(range(1960, 2023))}
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({_CRS: _RECIPE}),
        tables=MappingProxyType(
            {
                _RECIPE: RecipeTables(
                    rate_years=tables.rate_years,
                    deflator_years=held,
                    base_year_min=1960,
                    base_year_max=2025,
                )
            }
        ),
        national_currencies=MappingProxyType({}),
        default_base_year=2024,
    )
    request = IdentityUnitRequest(currency="GTQ", prices="constant", base_year=2024)
    state = fresh_state()
    state.unit_request = request
    state.bound_unit_outcome = BoundUnitRequest(
        currency="GTQ",
        prices="constant",
        base_year=2024,
        request_basis={"currency": "bound", "prices": "bound", "base_year": "declared_default"},
        lexicon_version="test",
        request_hash="named-2024",
    )
    mat = Materialised(
        sv_dcids=[_SV],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=_plan(2015, 2020),
        member_facts={
            _SV: ArcsMemberFacts(
                arcs={"observationProperties": {"nodes": [{"dcid": role} for role in _ROLES]}}
            )
        },
    )
    with bound_conversion_catalogue(catalogue), settling_base_years():
        assert settle_base_year(state, [(mat, _elected(request))])
        assert not settle_base_year(state, [(mat, _elected(request))])

    assert state.unit_request.base_year == 2022
    assert state.bound_unit_outcome.request_hash != "named-2024"
