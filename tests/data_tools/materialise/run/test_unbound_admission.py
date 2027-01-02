"""A request binding no entity is fetched at the probe's places, and a row serves only where the
probe admitted its facet for that `StatVar`.
"""

from __future__ import annotations

import httpx
import pyarrow as pa
import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.materialise.run.pipeline import (
    materialise_group,
    materialise_preview,
    materialise_spec,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.data_tools.materialise._group_support import (
    BARE_B,
    BARE_C,
    BOUND_FACETS,
    SHARED_FACET,
)
from tests.data_tools.materialise.conftest import FakeGraphReader

_ABOUT = "observationAbout"
_KEN = "country/KEN"
_TGO = "country/TGO"
_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,observationAbout,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)
_SERVICE = {"materialiser_build": "build-123", "capability_version": "cap-v1"}

_OTHER_FACET = Facet(
    facet_id="facetOther",
    provenance_id="PROV2",
    measurement_method="METH1",
    unit="UNIT1",
    obs_count=1,
    earliest_date="2015",
    latest_date="2020",
)

_ADMITTED = {
    (BARE_B, _KEN): [SHARED_FACET],
    (BARE_B, _TGO): [_OTHER_FACET],
    (BARE_C, _TGO): [SHARED_FACET],
}

# The read also returns a 2020 row of `_SHARED_FACET` for `_BARE_B` at Togo, where it was not
# admitted.
_SERVED = {(BARE_B, _KEN): "2015", (BARE_B, _TGO): "2020", (BARE_C, _TGO): "2015"}


def _graph() -> FakeGraphReader:
    return FakeGraphReader(facets=_ADMITTED, child_places={("Earth", "Country"): [_KEN, _TGO]})


def _unbound(bare_stat_var: str, *, window: str = "all") -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var=f"dcid:{bare_stat_var}",
        role_bindings={},
        declared_roles=(_ABOUT,),
        facet_bindings=BOUND_FACETS,
        window=RequestedWindow(kind=window),
    )


def _sdmx() -> tuple[SdmxClient, list[httpx.Request]]:
    recorded: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if (response := _graph().scope_availability().respond(request)) is not None:
            return response
        recorded.append(request)
        named = str(request.url.params["c[variableMeasured]"]).split(",")
        places = str(request.url.params[f"c[{_ABOUT}]"]).split(",")
        assert request.url.params["c[facetId]"] == "facet1"
        text = _HEADER + "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{bare},{place},UNIT1,METH1,NotApplicable,PROV1,"
            f"{_SERVED[(bare, place)]},10,,facet1\r\n"
            for bare in named
            for place in places
            if (bare, place) in _SERVED
        )
        return httpx.Response(
            200, text=text, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    return SdmxClient(
        base_url="https://datacommons.one.org/core/api", transport=httpx.MockTransport(handler)
    ), recorded


def _fetched(recorded: list[httpx.Request]) -> dict[str, str]:
    return {
        bare: str(r.url.params[f"c[{_ABOUT}]"])
        for r in recorded
        for bare in str(r.url.params["c[variableMeasured]"]).split(",")
    }


def _rows(frames) -> list[tuple[str, str, str]]:
    table = pa.concat_tables([frame.table for frame in frames])
    return sorted(
        zip(
            [ref.removeprefix("dcid:") for ref in table["stat_var"].to_pylist()],
            table[_ABOUT].to_pylist(),
            table["time_period"].to_pylist(),
            strict=True,
        )
    )


@pytest.mark.parametrize("window", ["all", "latest"])
def test_a_member_binding_no_entity_serves_a_facet_only_at_the_default_places_admitting_it(window):
    sdmx, recorded = _sdmx()

    result = materialise_spec(
        _unbound(BARE_B, window=window),
        sdmx=sdmx,
        graph=_graph(),
        parties={},
        **_SERVICE,
    )

    # Togo's row is withheld, and under a latest window its later period must not displace Kenya's.
    assert _fetched(recorded) == {BARE_B: f"{_KEN},{_TGO}"}
    assert _rows(result.frame_chunks()) == [(BARE_B, _KEN, "2015")]


def test_a_preview_binding_no_entity_counts_a_facet_only_at_the_default_places_admitting_it():
    sdmx, recorded = _sdmx()

    preview = materialise_preview(_unbound(BARE_B), sdmx=sdmx, graph=_graph(), limit=10)

    assert _fetched(recorded) == {BARE_B: f"{_KEN},{_TGO}"}
    assert preview.total_rows == 1
    assert _rows([preview.frame]) == [(BARE_B, _KEN, "2015")]


@pytest.mark.parametrize("window", ["all", "latest"])
def test_group_members_each_serve_at_their_own_places_under_their_own_admission(
    window,
):
    graph = _graph()
    requests = [_unbound(BARE_B, window=window), _unbound(BARE_C, window=window)]
    sdmx, recorded = _sdmx()

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        **_SERVICE,
    )

    assert _fetched(recorded) == {BARE_B: f"{_KEN},{_TGO}", BARE_C: _TGO}
    assert _rows(result.frame_chunks()) == [(BARE_B, _KEN, "2015"), (BARE_C, _TGO, "2015")]
