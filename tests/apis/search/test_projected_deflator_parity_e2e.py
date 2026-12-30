"""An answer reports projected exchange rates, as a warning and as the `modelled_values`
departure. The EUR rate fixture uses the IMFProjection method."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from dfo_apis.search.models.parts.warning_codes import DEFLATOR_PROJECTED
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.conjoin import assemble_region
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    csv_header,
    csv_row,
    facet_from_fixture,
)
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


_SDMX_CSV_CONTENT_TYPE = "application/vnd.sdmx.data+csv;version=2.0.0"

_SV = "TESTFIXTURE/StreamedDeflatorProjected/Amount"
_KEN = "country/KEN"
_QUERY = "streamed deflator projected amount"

_PROVENANCE = "dc/base/StreamedDeflatorProjectedSrc"
_RECIPE = "ConversionRecipeDAC"
_EUR = "CurrencyEUR"

_STD_ARCS = {
    "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
    "name": {"nodes": [{"value": "Streamed deflator projected amount"}]},
    "populationType": {"nodes": [{"dcid": "TestStreamedDeflatorProjectedActivity"}]},
    "measuredProperty": {"nodes": [{"dcid": "testStreamedDeflatorProjectedAmount"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
}

_USD_FIXTURE = ObsFacetFixture(
    facet_id="native", points=(("2022", 100.0),), provenance_id=_PROVENANCE, unit="CurrencyUSD"
)


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def _materialise_sdmx() -> MaterialiseSdmxClient:
    main_body = csv_header(["observationAbout"]) + csv_row(
        stat_var=_SV, role_dcids=[_KEN], fixture=_USD_FIXTURE, date_str="2022", value=100.0
    )
    bodies = {_SV: main_body}

    def observations(request: httpx.Request) -> httpx.Response:
        sv = request.url.params.get("c[variableMeasured]", "")
        body = bodies.get(sv, csv_header(["observationAbout"]))
        return httpx.Response(200, text=body, headers={"content-type": _SDMX_CSV_CONTENT_TYPE})

    # The EUR rate is served as an `IMFProjection` row.
    server = RateTableServer(
        recipe_table_bodies(
            _RECIPE,
            rates={"CurrencyUSD": {2022: 1.0}, _EUR: {2022: 0.9}},
            projected={(_EUR, 2022)},
        ),
        fallback=observations,
    )
    return server.client(base_url=MATERIALISE_BASE_URL)


def _materialise_graph() -> FakeGraphReader:
    return FakeGraphReader(
        arcs={
            _SV: dict(CONVERTIBLE_STAT_VAR_ARCS),
            **conversion_arcs(
                recipe_id=_RECIPE, provenance_id=_PROVENANCE, currencies=["CurrencyUSD", _EUR]
            ),
        },
        facets={(_SV, _KEN): [facet_from_fixture(_USD_FIXTURE)]},
    )


def _graph() -> FakeGraph:
    return FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _SV: {"label": "Streamed deflator projected amount", "arcs": _STD_ARCS},
            _PROVENANCE: {"label": "Streamed Deflator Projected Source"},
        },
        detect={_QUERY: {"svs": [_SV], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN},
        obs={
            f"{_SV}|{_KEN}": [
                {
                    "facetId": "native",
                    "earliestDate": "2022",
                    "latestDate": "2022",
                    "obsCount": 1,
                    "provenanceId": _PROVENANCE,
                    "unit": "CurrencyUSD",
                    "dates": ["2022"],
                    "values": [100.0],
                }
            ]
        },
    )


def _answered():
    return asyncio.run(
        resolve_variable(
            "amount",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=_graph(),
            resolver=make_resolver(_graph()),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            unit_text="EUR",
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(
                include_observations=True,
                materialise_graph=_materialise_graph(),
                materialise_sdmx=_materialise_sdmx(),
                rate_cache=RateTableCache(),
            ),
        )
    )


def test_an_answer_carries_one_deflator_projected_warning():
    """A `{EUR, current}` request whose exchange rate at the observation year has no actual
    row for the target currency, only a projected (IMFProjection) one."""
    answered = _answered()
    assert answered.status == "definite", answered
    matches = [w for w in answered.warnings if w.code == DEFLATOR_PROJECTED]
    assert len(matches) == 1, answered.warnings


def test_an_answer_states_projected_values_as_modelled():
    """Projected rates make some converted points estimates."""
    (part,) = assemble_region(
        _answered(),
        extra_warnings=[],
        start_ms=0,
        engine_build="test",
        max_candidates=5,
        include_observations=True,
    ).parts
    modelled = [d for d in part.departures if d.code == "modelled_values"]
    assert [d.text for d in modelled] == ["Some of these values are modelled estimates."]
