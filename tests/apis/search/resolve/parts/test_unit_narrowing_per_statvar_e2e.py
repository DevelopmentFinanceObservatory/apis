"""End-to-end guard that unit narrowing admits only the units the Spec's one group elects.

Two role-bearing StatVars share FRA and DEU. SV_A holds native USD at FRA and GBP at DEU; SV_B
holds native GBP at DEU. A USD request serves SV_A's dollars alone, and the 2020 and 2023 dates
show which facets the narrowed answer admits.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._conjoin_fixtures import member_departures
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    csv_header,
    csv_row,
    facet_from_fixture,
)
from tests.apis.search.support._quantity import NO_QUANTITY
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

_SV_A = "TESTFIXTURE/UnitNarrowPerSv/FlowA"
_SV_B = "TESTFIXTURE/UnitNarrowPerSv/FlowB"
_FRA = "country/FRA"
_DEU = "country/DEU"
_QUERY = "aid disbursed by source"

_PROV_A = "dc/base/UnitNarrowPerSvSrcA"
_PROV_B = "dc/base/UnitNarrowPerSvSrcB"
_RECIPE = "ConversionRecipeDAC"

# An origin-only role-bearing signature (declares only the "creditor" role,
# no destination at all) -- the same shape retrieval/role_scope.py's
# discover_role_scope opens for discovery when no entity is named, mirroring
# test_role_scope_narrowing_e2e.py's own origin-only fixture.
_FIVE_TUPLE_ARCS = {
    "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
    "measuredProperty": {"nodes": [{"dcid": "amount"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
    "observationProperties": {"nodes": [{"dcid": "creditor"}]},
}


def _sv_arcs(*, label: str, source: str) -> dict:
    return {
        **_FIVE_TUPLE_ARCS,
        "name": {"nodes": [{"value": label}]},
        "constraintProperties": {"nodes": [{"dcid": "financingSource"}]},
        "financingSource": {"nodes": [{"dcid": source}]},
    }


_NODES = {
    _FRA: {"label": "France", "type": "Country"},
    _DEU: {"label": "Germany", "type": "Country"},
    _SV_A: {"label": "Flow A", "arcs": _sv_arcs(label="Aid flow A", source="SourceA")},
    _SV_B: {"label": "Flow B", "arcs": _sv_arcs(label="Aid flow B", source="SourceB")},
}


def _facet(*, facet_id: str, unit: str, latest_date: str) -> Facet:
    return Facet(
        earliest_date="2015",
        latest_date=latest_date,
        obs_count=1,
        dates=[latest_date],
        values=[0.0],
        facet_id=facet_id,
        unit=unit,
        provenance_id=f"source/{facet_id}",
    )


class _FixedBindLLM:
    """Elect shape 0 without narrowing either StatVar."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


_USD_FIXTURE_A = ObsFacetFixture(
    facet_id="pv_a", points=(("2020", 100.0),), provenance_id=_PROV_A, unit="CurrencyUSD"
)
_GBP_FIXTURE_B = ObsFacetFixture(
    facet_id="pv_b", points=(("2023", 50.0),), provenance_id=_PROV_B, unit="CurrencyGBP"
)
# SV_A's GBP facet at DEU, which serves only when a pooled election admits GBP for SV_A.
_PROV_A_OTHER = "dc/base/UnitNarrowPerSvSrcAOther"
_GBP_FIXTURE_A = ObsFacetFixture(
    facet_id="a_deu", points=(("2023", 80.0),), provenance_id=_PROV_A_OTHER, unit="CurrencyGBP"
)


def _decision_and_fetch_sdmx() -> MaterialiseSdmxClient:
    """Routes combined currency probes and per-entity fetches through one SDMX transport.

    Single-entity reads return that pair's data; combined probes use the same fixture per StatVar.
    Exchange-rate reads return the full table, including its `CurrencyUSD` anchor rows.
    """
    fetch_bodies = {
        (_SV_A, _FRA): csv_header(["creditor"])
        + csv_row(
            stat_var=_SV_A, role_dcids=[_FRA], fixture=_USD_FIXTURE_A, date_str="2020", value=100.0
        ),
        (_SV_B, _DEU): csv_header(["creditor"])
        + csv_row(
            stat_var=_SV_B, role_dcids=[_DEU], fixture=_GBP_FIXTURE_B, date_str="2023", value=50.0
        ),
        (_SV_A, _DEU): csv_header(["creditor"])
        + csv_row(
            stat_var=_SV_A, role_dcids=[_DEU], fixture=_GBP_FIXTURE_A, date_str="2023", value=80.0
        ),
    }
    decision_bodies = {_SV_A: fetch_bodies[(_SV_A, _FRA)], _SV_B: fetch_bodies[(_SV_B, _DEU)]}

    def observations(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        sv = params.get("c[variableMeasured]", "")
        creditor_param = params.get("c[creditor]", "")
        creditor_dcids = creditor_param.split(",") if creditor_param else []
        if len(creditor_dcids) == 1:
            body = fetch_bodies.get((sv, creditor_dcids[0]), csv_header(["creditor"]))
        else:
            body = decision_bodies.get(sv, csv_header(["creditor"]))
        return httpx.Response(200, text=body, headers={"content-type": _SDMX_CSV_CONTENT_TYPE})

    # load_table (dfo_data_tools.materialise.rates.rate_tables) reads the exchange-rate variable
    # unfiltered by entity, where the main stat_vars' own fetch makes one
    # call per pair. Both currencies' own rows always
    # ship together here.
    server = RateTableServer(
        recipe_table_bodies(
            _RECIPE,
            rates={
                "CurrencyUSD": {2020: 1.0, 2023: 1.0},
                "CurrencyGBP": {2020: 0.8, 2023: 0.8},
            },
        ),
        fallback=observations,
    )
    return server.client(base_url=MATERIALISE_BASE_URL)


def _run(monkeypatch):
    _unbound_recipient = "TESTFIXTURE/UnitNarrowPerSv/UnboundRecipient"
    # Only SV_A has a USD coverage candidate; SV_B's native GBP candidate is at DEU.
    # SV_A's USD facet at FRA is its native election. Its GBP facet at DEU holds more years,
    # so it leads SV_A's one group only when another StatVar's elected unit admits it.
    rows = [
        (_SV_A, "a_fra", _FRA, _unbound_recipient, [2018, 2019, 2020]),
        (_SV_A, "a_deu", _DEU, _unbound_recipient, [2020, 2021, 2022, 2023]),
        (_SV_B, "b_deu", _DEU, _unbound_recipient, [2023]),
    ]
    role_names = {sv: RoleNames(donor="creditor", recipient="debtor") for sv in (_SV_A, _SV_B)}
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        rows,
        role_names=role_names,
        facet_metadata={
            "a_fra": FacetMetadata(provenance_id=_PROV_A, unit="CurrencyUSD"),
            "a_deu": FacetMetadata(provenance_id=_PROV_A_OTHER, unit="CurrencyGBP"),
            "b_deu": FacetMetadata(provenance_id=_PROV_B, unit="CurrencyGBP"),
        },
    )
    # Both StatVars see both currencies at both members, so pooling would retain both places.
    observations = {
        _SV_A: {
            (("creditor", _FRA),): [
                _facet(facet_id="a_fra", unit="CurrencyUSD", latest_date="2020")
            ],
            (("creditor", _DEU),): [
                _facet(facet_id="a_deu", unit="CurrencyGBP", latest_date="2023")
            ],
        },
        _SV_B: {
            (("creditor", _FRA),): [
                _facet(facet_id="b_fra", unit="CurrencyUSD", latest_date="2020")
            ],
            (("creditor", _DEU),): [
                _facet(facet_id="b_deu", unit="CurrencyGBP", latest_date="2023")
            ],
        },
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})
    graph = FakeGraph(
        nodes=_NODES,
        detect={_QUERY: {"svs": [_SV_A, _SV_B], "cosine_scores": [0.9, 0.85]}},
        resolve={},
        obs={},
    )
    materialise_graph = FakeGraphReader(
        facets={
            (_SV_A, _FRA): [facet_from_fixture(_USD_FIXTURE_A)],
            (_SV_B, _DEU): [facet_from_fixture(_GBP_FIXTURE_B)],
        }
    )
    materialise_graph._arcs = {
        _SV_A: dict(CONVERTIBLE_STAT_VAR_ARCS),
        _SV_B: dict(CONVERTIBLE_STAT_VAR_ARCS),
        **conversion_arcs(
            recipe_id=_RECIPE, provenance_id=_PROV_B, currencies=["CurrencyUSD", "CurrencyGBP"]
        ),
        _PROV_A_OTHER: {"conversionRecipe": (_RECIPE,)},
    }
    materialise_sdmx = _decision_and_fetch_sdmx()
    return asyncio.run(
        resolve_variable(
            "aid",
            entities=[],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            unit_text="USD",
            coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
            options=EngineOptions(
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=RateTableCache(),
            ),
        )
    )


def _date_range_ends(result) -> dict[str, str | None]:
    spec = result.specs[0]
    return {
        sv.ref.ref: (sv.data_date_range.end if sv.data_date_range is not None else None)
        for sv in spec.resolved.members
    }


def test_a_dollar_request_serves_the_dollar_member_alone(monkeypatch):
    """A dollar request elects one group across the two StatVars: SV_A's native dollar
    facet, which ends in 2020. SV_B holds only pounds, so the group leaves it unserved and
    it states no date range, and SV_A's pound facet at DEU, which holds later years, is not
    admitted beside the elected dollars. The part names SV_B as left out of SV_A's source;
    no slot binds the source or a set of the members, so no binding edit clears it."""
    result = _run(monkeypatch)
    assert result.status == "definite", result
    assert _date_range_ends(result) == {_SV_A: "2020", _SV_B: None}
    assert member_departures(result) == [(None, "Flow B", _PROV_A)]
