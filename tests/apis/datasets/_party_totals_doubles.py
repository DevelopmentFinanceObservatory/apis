"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import httpx

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, PartyRow, StatVarRow
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_MEMBER = "FlowMember"


_FRANCE = "country/FRA"


_DAC_TOTAL = "DACTotal"


_KENYA = "country/KEN"


_FACET_ID = "facet1"


_PROVENANCE = "OECD_DAC2A"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,provider,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


_CSV_BODY = _CSV_HEADER + "".join(
    f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER},{provider},{_KENYA},USD,GrantEquivalent,"
    f"NotApplicable,{_PROVENANCE},2020,{value},,{_FACET_ID}\r\n"
    for provider, value in ((_DAC_TOTAL, 900), (_FRANCE, 100))
)


_IDENTITY = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "DevelopmentFinance",
        "measured_property": "amount",
    },
    "slots": [],
    "entities": {"recipient": [_KENYA]},
    "open_roles": ["origin"],
    "requested_window": {"kind": "all"},
}


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _MEMBER: {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("DevelopmentFinance",),
                "measuredProperty": ("amount",),
                "observationProperties": ("provider", "recipient"),
            }
        },
        labels={_PROVENANCE: "OECD DAC2a", _KENYA: "Kenya", _FRANCE: "France"},
    )


def _sdmx_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def _coverage_service(ended: Mapping[str, int] = MappingProxyType({})) -> FakeCoverageService:
    """The coverage of the rows, and of the providers `ended`, each with one year before them."""
    years = {_DAC_TOTAL: 2020, _FRANCE: 2020, **ended}
    return FakeCoverageService(
        build_coverage_index(
            [(_MEMBER, _FACET_ID, provider, _KENYA, [year]) for provider, year in years.items()],
            role_names={_MEMBER: RoleNames(donor="provider", recipient="recipient")},
            facet_metadata={
                _FACET_ID: FacetMetadata(
                    provenance_id=_PROVENANCE, measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def _code_index(*, parties: tuple[PartyRow, ...] = ()) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fixture.example.org",
            code_counts={},
            statvar_shape_counts={},
            content_hash="sha256:fixture",
        ),
        declarations=(),
        codes=(),
        statvars=(
            StatVarRow(
                dcid=_MEMBER,
                population_type="DevelopmentFinance",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("provider", "recipient"),
                constraint_properties={},
                datasets=(_PROVENANCE,),
            ),
        ),
        parties=(
            PartyRow(dcid=_DAC_TOTAL, kind="total", published=((_PROVENANCE, "origin"),)),
            PartyRow(dcid=_FRANCE, kind="party", published=((_PROVENANCE, "origin"),)),
            PartyRow(dcid=_KENYA, kind="party", published=((_PROVENANCE, "destination"),)),
            *parties,
        ),
    )
