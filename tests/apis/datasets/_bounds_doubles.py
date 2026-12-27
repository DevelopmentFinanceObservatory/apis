"""Recorded graph and SDMX responses for request admission tests."""

from __future__ import annotations

import httpx

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import FacetBinding
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_BASE_URL = "https://datacommons.one.org/core/api"
_RECIPIENT = "country/KEN"

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)

_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2000",
    latest_date="2099",
)

_SCOPE = {
    "entities": {"recipient": [_RECIPIENT]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}


def _csv_row(*, stat_var: str, year: str) -> str:
    """Writes the bare dcid to `variableMeasured`, matching SDMX queries and response values."""
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var.removeprefix('dcid:')},{_RECIPIENT},USD,"
        f"GrantEquivalent,NotApplicable,OECD_DAC2A,{year},1000,,facet1\r\n"
    )


def _csv_body(*, stat_var: str, num_rows: int) -> str:
    rows = "".join(_csv_row(stat_var=stat_var, year=str(2000 + i)) for i in range(num_rows))
    return _CSV_HEADER + rows


def _graph_for(stat_vars: list[str]) -> FakeMintGraphReader:
    arcs = {
        stat_var.removeprefix("dcid:"): {
            "typeOf": ("StatisticalVariable",),
            "observationProperties": ("recipient",),
            "measuredProperty": ("amount",),
        }
        for stat_var in stat_vars
    }
    # The graph facet probe keys on the bare dcid, same as `arcs` above.
    facets = {(stat_var.removeprefix("dcid:"), _RECIPIENT): [_FACET] for stat_var in stat_vars}
    return FakeMintGraphReader(
        arcs=arcs, facets=facets, labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"}
    )


def _sdmx_transport(
    bodies_by_stat_var: dict[str, str], requests: list[httpx.Request]
) -> httpx.MockTransport:
    """`bodies_by_stat_var` is keyed on the bare dcid. `sdmx.data` sends
    `c[variableMeasured]` bare, so that is what a real request's own query
    value matches against. `c[variableMeasured]` may name more than one
    stat_var at once (`dfo_data_tools.materialise.run.generation.generate_chunk`'s combined
    SDMX request for a group whose members share an identical entity
    scope, `_SCOPE` below). Each requested stat_var's own data rows are
    concatenated under one header, splitting the combined query value back
    into its individual stat_vars first.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        requested_vars = str(request.url.params.get("c[variableMeasured]")).split(",")
        rows = "".join(
            bodies_by_stat_var[stat_var].removeprefix(_CSV_HEADER)
            for stat_var in requested_vars
            if stat_var in bodies_by_stat_var
        )
        return httpx.Response(
            200,
            text=_CSV_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


def _aggregate_ceiling_request(*, stat_var: str, recipient: str) -> MaterialisationRequest:
    """Builds a pinned request bound to `recipient`."""
    return MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"recipient": [recipient]},
        declared_roles=("recipient",),
        facet_bindings={
            "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
            "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
            "unit": FacetBinding(state="bound", ref="USD"),
        },
        window=RequestedWindow(kind="all"),
    )


def _mint_body(*, statvars: list[str]) -> dict:
    return {
        "schema_version": 1,
        "input": {"kind": "statvar_set", "statvars": statvars, "scope": _SCOPE},
        "options": {"bundle": False},
    }


def _coverage_index(members: list[tuple[str, str]]) -> CoverageIndex:
    """Builds a one-facet-per-member index matching `_FACET` for each StatVar and recipient.

    One in-range year supplies each candidate and confirms the bound facet refs.
    """
    bare = [(stat_var.removeprefix("dcid:"), recipient) for stat_var, recipient in members]
    return build_coverage_index(
        [(stat_var, "facet1", ABSENT_ENTITY, recipient, [2020]) for stat_var, recipient in bare],
        role_names={stat_var: RoleNames(donor=None, recipient="recipient") for stat_var, _ in bare},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )


def _coverage_service(members: list[tuple[str, str]]) -> FakeCoverageService:
    return FakeCoverageService(_coverage_index(members))
