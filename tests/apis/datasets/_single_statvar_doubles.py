"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

import httpx

from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._statvar_feed import (
    _CSV_HEADER as _CSV_HEADER,
)
from tests.apis.datasets._statvar_feed import (
    _FACET as _FACET,
)
from tests.apis.datasets._statvar_feed import (
    _STAT_VAR as _STAT_VAR,
)
from tests.apis.datasets._statvar_feed import (
    _STAT_VAR_REF as _STAT_VAR_REF,
)
from tests.apis.datasets._statvar_feed import (
    _csv_row as _csv_row,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_BASE_URL = "https://datacommons.one.org/core/api"


_CSV_BODY = (
    _CSV_HEADER
    + _csv_row(recipient="country/KEN", year="2015", value="1000")
    + _csv_row(recipient="country/KEN", year="2016", value="2000")
)


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            # Distinguishes `role_incompatible` from `invalid_role_ref`.
            "provider": {"typeOf": ("Property",)},
        },
        facets={(_STAT_VAR, "country/KEN"): [_FACET]},
        labels={"OECD_DAC2A": "OECD DAC2a", "country/KEN": "Kenya"},
    )


def _sdmx_transport(requests: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


_HAPPY_PATH_BODY = {
    "schema_version": 1,
    "input": {
        "kind": "statvar_set",
        "statvars": [_STAT_VAR_REF],
        "scope": {
            "entities": {"recipient": ["country/KEN"]},
            "facets": {
                "provenance": {"ref": "OECD_DAC2A"},
                "measurementMethod": {"ref": "GrantEquivalent"},
                "unit": {"ref": "USD"},
            },
        },
    },
    "options": {"bundle": False},
}


def _coverage_service() -> FakeCoverageService:
    """Builds `_STAT_VAR` coverage for the 2015 and 2016 CSV rows."""
    index = build_coverage_index(
        [(_STAT_VAR, "facet1", ABSENT_ENTITY, "country/KEN", [2015, 2016])],
        role_names={_STAT_VAR: RoleNames(donor=None, recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)
