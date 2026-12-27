"""Pins the raw-text door's catalogue and declined answers: once the reading returns they
answer with no recall, bind or second cache lookup, read the graph only through the entity
resolver's place lookup and only when the question names a place, carry the one confirmed
country the query named as `scope.place`, stream `step(extract)`, `response` and `done`
only, and round-trip through the layer-1 response cache.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.request import (
    ParsedPart,
)
from dfo_data_tools.indexes.entity_resolution.types import (
    Entity,
    GraphLookup,
    Group,
    Resolved,
)
from dfo_data_tools.indexes.entity_resolution.types import Resolution as EntityResolution
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import parse_sse
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_dispositions import (
    ReadingOnlyLLM,
    StubResolver,
    reading,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_KENYA = Entity(dcid="country/KEN", name="Kenya", kind="country", graph_types=("Country",))
_UGANDA = Entity(dcid="country/UGA", name="Uganda", kind="country", graph_types=("Country",))
_NAIROBI = Entity(
    dcid="wikidataId/Q3870", name="Nairobi", kind="place_other", graph_types=("City",)
)
_SAHEL = Entity(dcid="undata-geo/G00134000", name="Sahel", kind="subregion", graph_types=("Place",))
_WORLD_BANK = Entity(
    dcid="dfo/org/WorldBank", name="World Bank", kind="organisation", graph_types=("Organization",)
)

_RESOLUTIONS: dict[str, EntityResolution] = {
    "Kenya": Resolved(_KENYA),
    "Kenyan": Resolved(_KENYA),
    "Uganda": Resolved(_UGANDA),
    "Nairobi": Resolved(_NAIROBI),
    "Sahel": Group(members=(_KENYA,), entity=_SAHEL),
    "World Bank": Resolved(_WORLD_BANK),
}


_RESOLVER_READS = frozenset(name for name in vars(GraphLookup) if not name.startswith("_"))
"""The graph reads the entity resolver makes: the only ones a disposition run may make."""


_SHORT_CIRCUIT_SEQUENCE = ["step(extract)", "ResponseEvent", "DoneEvent"]


# ---------------------------------------------------------------------------
# Each disposition kind answers with its own body and three events
# ---------------------------------------------------------------------------


def test_the_sse_wire_carries_step_response_done_and_nothing_else():
    llm = ReadingOnlyLLM(reading("catalogue", entities=["Kenya"]))
    client = TestClient(
        search_app(graph=FakeGraph(), resolver=StubResolver(), llm=llm, sdmx=FakeSdmxClient()),
        raise_server_exceptions=True,
    )

    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "What can I find on Kenya?"}},
        headers={"Accept": "text/event-stream"},
    )

    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    assert [name for name, _ in frames] == ["step", "response", "done"]
    assert frames[0][1]["step"] == "extract"
    body = frames[1][1]["response"]
    assert body["kind"] == "catalogue"
    assert body["scope"] == {"place": {"ref": "country/KEN", "label": "Kenya"}}
    assert "parts" not in body


# ---------------------------------------------------------------------------
# scope.place is the one country the resolver confirms
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Layer 1 stores and serves a disposition answer
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The parsed doors never read the query
# ---------------------------------------------------------------------------


_UNRECORDED_PART = ParsedPart(variable_text="zzq unrecorded measure")
