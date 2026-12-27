"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

import httpx

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    CoverageManifest,
    FacetMetadata,
    RoleNames,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._identity_builders import (
    pinned_identity,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.materialise._rate_table_support import (
    RateTableServer,
    recipe_table_bodies,
)

_BASE_URL = "https://datacommons.one.org/core/api"


_RECIPIENT = "country/KEN"


_STAT_VAR = "MalariaGrantDisbursements"


_STAT_VAR_REF = f"dcid:{_STAT_VAR}"


_DAC_RECIPE = "ConversionRecipeDAC"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


_CSV_BODY = (
    _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_STAT_VAR},{_RECIPIENT},USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
)


_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2020",
    latest_date="2020",
)


_SCOPE = {
    "entities": {"recipient": [_RECIPIENT]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}


def _graph(*, generation: FakeGeneration | None = None) -> FakeMintGraphReader:
    arcs: dict[str, tuple[str, ...]] = {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    }
    return FakeMintGraphReader(
        arcs={_STAT_VAR: arcs},
        # The graph facet probe keys on the bare dcid.
        facets={(_STAT_VAR, _RECIPIENT): [_FACET]},
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
        generation=generation,
    )


def _coverage_service(
    *,
    stat_vars: tuple[str, ...] = (_STAT_VAR,),
    donor_role: str | None = None,
    donor: str | None = None,
    recipient: str = _RECIPIENT,
    recipient_role: str = "recipient",
    facet_id: str = "facet1",
    provenance: str = "OECD_DAC2A",
    measurement_method: str = "GrantEquivalent",
    unit: str = "USD",
    years: tuple[int, ...] = (2020,),
) -> FakeCoverageService:
    """Builds a coverage facet per StatVar, matching the fixture's metadata and year range."""
    coverage_donor = "country/USA" if donor is None and donor_role is not None else donor
    coverage_donor = ABSENT_ENTITY if coverage_donor is None else coverage_donor
    index = build_coverage_index(
        [(stat_var, facet_id, coverage_donor, recipient, list(years)) for stat_var in stat_vars],
        role_names={
            stat_var: RoleNames(donor=donor_role, recipient=recipient_role)
            for stat_var in stat_vars
        },
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=provenance, measurement_method=measurement_method, unit=unit
            )
        },
    )
    return FakeCoverageService(index)


class _MutableCoverageService:
    """Allows tests to replace coverage between facet probes."""

    def __init__(self, index: CoverageIndex, *, stamp: str = "test-coverage-stamp") -> None:
        self._index = index
        self.stamp = stamp

    def current(self) -> CoverageIndex:
        return self._index

    def replace(self, index: CoverageIndex) -> None:
        self._index = index

    def snapshot(self) -> CoverageSnapshot:
        return CoverageSnapshot(
            index=self._index,
            manifest=CoverageManifest(
                stamp=self.stamp,
                build_id=f"{self.stamp}-build",
                built_at="t",
                horizon=self._index.horizon,
            ),
            stamp=self.stamp,
        )


def _sdmx_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


class _MutableSdmxTransport:
    """Returns a mutable SDMX response body so tests can vary later fetch results."""

    def __init__(self, body: str = _CSV_BODY) -> None:
        self.body = body

    def __call__(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=self.body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )


def _multi_stat_var_sdmx_transport(
    csv_by_ref: dict[str, str], *, probe_only_rows_by_ref: dict[str, str] | None = None
) -> httpx.MockTransport:
    """Returns rows for each bare StatVar named in the combined request. Optional
    probe-only rows let tests model a StatVar with a facet but no observations."""
    probe_only_rows_by_ref = probe_only_rows_by_ref or {}

    def handler(request: httpx.Request) -> httpx.Response:
        variable_param = request.url.params.get("c[variableMeasured]", "")
        requested = variable_param.split(",")
        is_latest_probe = request.url.params.get("c[TIME_PERIOD]") == "LATEST"
        rows = "".join(
            probe_only_rows_by_ref[ref]
            if is_latest_probe and ref in probe_only_rows_by_ref
            else csv_by_ref[ref].removeprefix(_CSV_HEADER)
            for ref in requested
            if ref in csv_by_ref
        )
        body = _CSV_HEADER + rows
        return httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    return httpx.MockTransport(handler)


def _currency_facet(unit: str) -> Facet:
    return Facet(
        facet_id="facet1",
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit=unit,
        obs_count=1,
        earliest_date="2020",
        latest_date="2020",
    )


def _currency_graph(*, unit: str, extra_arcs: dict | None = None) -> FakeMintGraphReader:
    """Mirrors `test_mint_error_classification.TestConversionRefusalsMapTo
    422ThroughTheRealMintDoor`'s own currency-graph fixture: the shape arcs
    a request-form unit binding needs, plus whatever `extra_arcs` names the
    native unit's own `CurrencyUnit` facts.
    """
    arcs: dict[str, tuple[str, ...]] = {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    }
    return FakeMintGraphReader(
        arcs={_STAT_VAR: arcs, **(extra_arcs or {})},
        facets={(_STAT_VAR, _RECIPIENT): [_currency_facet(unit)]},
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def _currency_sdmx_transport(
    unit: str, *, rates: dict[str, dict[int, float]] | None = None
) -> httpx.MockTransport:
    """Serves one observation row in `unit`. `rates` adds the DAC exchange-rate table a
    converting request loads."""
    row = (
        f"dataflow,DC:DF_OBS(1.0.0),I,{_STAT_VAR},{_RECIPIENT},{unit},GrantEquivalent,"
        "NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    )

    def observations(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=_CSV_HEADER + row,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    bodies = recipe_table_bodies(_DAC_RECIPE, rates=rates) if rates is not None else {}
    return RateTableServer(bodies, fallback=observations).transport()


def _unit_request_identity(request: dict) -> dict:
    return pinned_identity(
        stat_var=_STAT_VAR,
        entities={"recipient": [_RECIPIENT]},
        facets={"unit": {"state": "value", "request": request}},
    )
