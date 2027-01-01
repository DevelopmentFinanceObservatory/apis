"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    DAC2A_INCLUSIVE,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.indexes.code_index.aid_identity import (
    CRS_PROVENANCE,
    IMPUTED_PROVENANCE,
    education_aid_identity,
)
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)

_STACKED = DECLARED_COMPOSITES[CRS_INCLUSIVE]


_PROVIDER = "country/FRA"


_RECIPIENT = "country/KEN"


_CRS_FACET = "facet_crs"


_IMPUTED_FACET = "facet_imputed"


_CRS_YEARS = (2019, 2020, 2021)


_IMPUTED_YEARS = (2020, 2021)


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,financingProvider,financingRecipient,unit,"
    "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
    "facetId\r\n"
)


def _identity() -> dict:
    return education_aid_identity(source=_STACKED.provenance)


def _members() -> dict[str, list[str]]:
    """The fixture index's members of each component, by role, as the mint resolves them."""
    resolved = resolve_definition_members(
        MemberQuery(_identity()),
        spec_id="spec_test",
        graph=FakeMintGraphReader(),
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=mint_bounds(),
    )
    members: dict[str, list[str]] = {}
    for shape in resolved.shapes:
        assert shape.component is not None
        members.setdefault(shape.component.role, []).append(shape.stat_var)
    return members


def _populated() -> dict[str, tuple[str, int, tuple[int, ...]]]:
    """Two CRS members and one imputed member holding rows: each one's facet, value and
    years, by bare dcid."""
    members = _members()
    crs = [member.removeprefix("dcid:") for member in members["bilateral"][:2]]
    imputed = members["imputed"][0].removeprefix("dcid:")
    return {
        crs[0]: (_CRS_FACET, 100, _CRS_YEARS),
        crs[1]: (_CRS_FACET, 50, _CRS_YEARS),
        imputed: (_IMPUTED_FACET, 7, _IMPUTED_YEARS),
    }


_DAC2A_FACET = "facet_dac2a"


_DAC2A = "provenance/OECDDAC2A"


_SDMX_PROVENANCE = {
    _CRS_FACET: CRS_PROVENANCE,
    _IMPUTED_FACET: IMPUTED_PROVENANCE,
    _DAC2A_FACET: _DAC2A,
}


def _sdmx_response(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]], request: httpx.Request
) -> httpx.Response:
    """The rows `populated` holds for the members `request` names, as SDMX CSV."""
    provenance = _SDMX_PROVENANCE
    named = str(request.url.params.get("c[variableMeasured]", "")).split(",")
    body = _CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{dcid},{_PROVIDER},{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,{provenance[facet]},{year},{value},,{facet}\r\n"
        for dcid, (facet, value, years) in populated.items()
        if dcid in named
        for year in years
    )
    return httpx.Response(
        200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
    )


def _sdmx_transport(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]],
) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: _sdmx_response(populated, request))


def _coverage(
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]], *, unit: str = "USD"
) -> FakeCoverageService:
    index = build_coverage_index(
        [
            (dcid, facet, _PROVIDER, _RECIPIENT, list(years))
            for dcid, (facet, _value, years) in populated.items()
        ],
        role_names={
            dcid: RoleNames(donor="financingProvider", recipient="financingRecipient")
            for dcid in populated
        },
        facet_metadata={
            facet: FacetMetadata(
                provenance_id=provenance, measurement_method="GrantEquivalent", unit=unit
            )
            for facet, provenance in _SDMX_PROVENANCE.items()
        },
    )
    return FakeCoverageService(index)


def riyal_identity() -> dict:
    """The composite in current riyals."""
    identity = _identity()
    identity["facets"]["unit"] = {
        "state": "value",
        "request": {"currency": "SAR", "prices": "current"},
    }
    return identity


def riyal_reads(
    rate_years: tuple[int, ...],
    *,
    populated: Mapping[str, tuple[str, int, tuple[int, ...]]] | None = None,
    deflators: Mapping[str, Mapping[int, float]] | None = None,
) -> tuple[FakeMintGraphReader, httpx.MockTransport, FakeCoverageService]:
    """The graph, SDMX feed and coverage of the composite's rows in dollars (`_populated`
    unless given), whose riyal rate table has `rate_years` alone and whose price table has
    `deflators`."""
    populated = _populated() if populated is None else populated
    recipe = "ConversionRecipeDAC"
    rates = {
        "CurrencyUSD": dict.fromkeys(_CRS_YEARS, 1.0),
        "CurrencySAR": dict.fromkeys(rate_years, 3.75),
    }

    def in_dollars(request: httpx.Request) -> httpx.Response:
        served = _sdmx_response(populated, request)
        return httpx.Response(
            200,
            text=served.text.replace(",USD,", ",CurrencyUSD,"),
            headers={"content-type": served.headers["content-type"]},
        )

    arcs = {
        **{
            member.removeprefix("dcid:"): CONVERTIBLE_STAT_VAR_ARCS
            for member in {m for members in _members().values() for m in members} | set(populated)
        },
        **conversion_arcs(recipe_id=recipe, provenance_id=CRS_PROVENANCE, currencies=list(rates)),
        **conversion_arcs(
            recipe_id=recipe, provenance_id=IMPUTED_PROVENANCE, currencies=list(rates)
        ),
        **conversion_arcs(recipe_id=recipe, provenance_id=_DAC2A, currencies=list(rates)),
    }
    bodies = recipe_table_bodies(recipe, rates=rates, deflators=deflators)
    return (
        FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}, arcs=arcs),
        RateTableServer(bodies, fallback=in_dollars).transport(),
        _coverage(populated, unit="CurrencyUSD"),
    )


_DAC2A_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"


def _dac2a_oda_identity(netting: str) -> dict:
    """DAC2a ODA from France to Kenya on the `netting` basis, including imputed multilateral
    ODA (`DAC2A_INCLUSIVE`)."""
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": "dac2aAidType", "binding": {"state": "value", "ref": "DAC2aAidType206"}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}},
        ],
        "entities": {"origin": [_PROVIDER], "destination": [_RECIPIENT]},
        "requested_window": {"kind": "all"},
        "facets": {"provenance": {"state": "value", "ref": DAC2A_INCLUSIVE}},
    }
