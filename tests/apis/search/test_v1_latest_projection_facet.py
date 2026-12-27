"""Check that a `latest` request serves the recorded facet's latest point when a projection
facet runs past it, and that the answer names the served point before any observation is
read, so a streamed `response` event and a buffered response agree.

Kenya's fertility rate holds recorded values to 2024 and an `Estimated` facet to 2032, both
from one provenance. Ethiopia's recorded values end in 2019. The SDMX double honours
`c[facetId]` and `c[TIME_PERIOD]=LATEST` as the service does, returning one latest row per
dispatched facet.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    parse_sse,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_latest_projection_facet import (
    _clients,
    _latest_request,
    _yearly,
)
from tests.fixtures import FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "FertilityRate_Person_Female"
_KEN = "country/KEN"
_ETH = "country/ETH"
_PROVENANCE = "dc/base/WorldBankIDS"


_FIXTURES: dict[str, tuple[ObsFacetFixture, ...]] = {
    _KEN: (
        _yearly("recorded", range(1970, 2025)),
        _yearly("estimated", range(2025, 2033), method="Estimated"),
    ),
    _ETH: (_yearly("recorded", range(1970, 2020)),),
}


def test_sse_response_event_names_the_recorded_year_before_the_points_arrive():
    """The `response` event ships before the observation read, and already names 2024; the
    trailing `observations` event then delivers the 2024 point."""
    graph, materialise_graph, materialise_sdmx = _clients()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    response = TestClient(app, raise_server_exceptions=False).post(
        "/api/search/resolve",
        json=_latest_request("Kenya").model_dump(mode="json", exclude_none=True),
        headers={"Accept": "text/event-stream"},
    )
    assert response.status_code == 200
    frames = parse_sse(response.text)
    events = [event for event, _ in frames]

    part = frames[events.index("response")][1]["response"]["parts"][0]
    resolved = part["spec"]["resolved"]
    served_year = {"start_year": 2024, "end_year": 2024}
    assert resolved["coverage"]["window"] == served_year
    when_slot = next(slot for slot in resolved["slots"] if slot["key"]["axis"] == "when")
    assert when_slot["binding"]["value"]["time_window"] == served_year
    assert "in 2024" in resolved["rendered_sentence"]
    assert "2032" not in resolved["rendered_sentence"]

    trailing = frames[events.index("observations")][1]["observations"]
    assert [[p["date"] for p in s["points"]] for s in trailing["series"]] == [["2024"]]


# The door parses no open-start phrasing; `test_read_plan_invariants` covers one.
@pytest.mark.parametrize(
    "time_text", ["latest", "2015 to 2020", "since 2018", "2026 to 2030", None]
)
def test_a_streamed_answer_counts_the_points_its_trailing_event_serves(time_text):
    """Coverage ships in the `response` event before the preview runs; the trailing
    `observations` event then serves exactly the points it counted, over the span it
    states. A dateless answer states no span."""
    graph, materialise_graph, materialise_sdmx = _clients()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    request = _latest_request("Kenya", "Ethiopia", time_text=time_text)
    response = TestClient(app, raise_server_exceptions=False).post(
        "/api/search/resolve",
        json=request.model_dump(mode="json", exclude_none=True),
        headers={"Accept": "text/event-stream"},
    )
    assert response.status_code == 200
    frames = parse_sse(response.text)
    events = [event for event, _ in frames]
    coverage = frames[events.index("response")][1]["response"]["parts"][0]["spec"]["resolved"][
        "coverage"
    ]
    trailing = frames[events.index("observations")][1]["observations"]
    years = [int(p["date"][:4]) for s in trailing["series"] for p in s["points"]]

    assert coverage["observation_count"] == len(years)
    assert years, trailing
    if time_text is None:
        assert "window" not in coverage
    else:
        assert coverage["window"]["start_year"] <= min(years)
        assert coverage["window"]["end_year"] == max(years)
