"""The v1 stream and v2 picker agree on the same fixtures."""

from fastapi.testclient import TestClient

import tests.apis.search.test_v2_dataset_options as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_v2_dataset_options import (
    _MODALITY,
    _PURPOSE,
    GERMANY_TO_GUATEMALA,
    Rig,
    _options,
    _page,
    _parse_sse,
)
from tests.fixtures import FakeLLM, make_resolver

pytestmark = shared.pytestmark
rig = shared.rig


def test_a_route_7_picker_shows_the_rows_and_parents_the_v1_stream_prefetches(rig: Rig):
    entry = {
        "entry_kind": "identity",
        "variable_text": GERMANY_TO_GUATEMALA.spec_id,
        "identity": dict(GERMANY_TO_GUATEMALA.identity),
    }
    streamed = v1(rig).post(
        "/api/search/resolve",
        json={
            "input": {"kind": "dataset_resubmit", "entries": [entry]},
            "response_options": {"include_option_coverage": True},
        },
        headers={"Accept": "text/event-stream"},
    )
    assert streamed.status_code == 200, streamed.text
    prefetched = {
        frame["key"]["property"]["ref"]: [
            (
                o["value"]["ref"]["ref"],
                o.get("served_rows"),
                o.get("served_rows_exact"),
                o.get("parent"),
            )
            for o in frame["options"]
        ]
        for event, frame in _parse_sse(streamed.text)
        if event == "slot_options" and frame["key"].get("property")
    }
    # Every option the fixture's menus list is counted, and purpose has parents.
    assert set(prefetched) >= {_PURPOSE, _MODALITY}
    assert all(rows is not None for menu in prefetched.values() for _, rows, _, _ in menu)
    assert {parent for *_, parent in prefetched[_PURPOSE]} == {None, "CRSPurposeCode100"}

    with rig.v2() as v2:
        for prop, options in prefetched.items():
            items = _page(_options(v2, GERMANY_TO_GUATEMALA, prop))
            shown = [(i["id"], i.get("rows"), i.get("rows_exact"), i.get("parent")) for i in items]
            assert shown == options, prop
    assert rig.llm.calls == []


def v1(rig) -> TestClient:
    return TestClient(
        search_app(
            graph=rig.graph,
            resolver=make_resolver(rig.graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=rig.materialise_graph,
        ),
        raise_server_exceptions=True,
    )
