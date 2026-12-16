"""A catalogue or declined question naming many places answers with its kind, never a 400.
Past `max_entities` distinct places extract clears its entities, so it makes no resolver
call for its `scope.place`."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.response import CatalogueAnswer
from dfo_apis.search.runtime.config import settings
from tests.apis.search.service.test_dispositions import (
    ExtractOnlyLLM,
    StubResolver,
    extraction,
    raw_text_events,
    response_of,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _places(count: int) -> list[str]:
    return [f"Place {i}" for i in range(count)]


def _post(kind: str, entities: list[str], resolver: StubResolver):
    llm = ExtractOnlyLLM(extraction(kind, entities=entities))
    client = TestClient(
        search_app(graph=FakeGraph(), resolver=resolver, llm=llm, sdmx=FakeSdmxClient()),
        raise_server_exceptions=True,
    )
    return client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "What about all of these places?"}},
    )


@pytest.mark.parametrize(
    ("kind", "wire_kind"), [("out_of_scope", "declined"), ("catalogue", "catalogue")]
)
def test_a_question_past_the_place_cap_answers_200_with_no_place_and_no_resolver_call(
    kind: str, wire_kind: str
):
    resolver = StubResolver()

    resp = _post(kind, _places(settings().max_entities + 1), resolver)

    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == wire_kind
    assert body["scope"].get("place") is None
    assert resolver.calls == []


def test_a_question_at_the_place_cap_still_sends_its_places_to_the_resolver():
    resolver = StubResolver()
    places = _places(settings().max_entities)

    resp = _post("out_of_scope", places, resolver)

    assert resp.status_code == 200
    assert resolver.calls == [places]


def test_a_catalogue_question_naming_two_countries_has_no_place():
    llm = ExtractOnlyLLM(extraction("catalogue", entities=["Kenya", "Uganda"]))

    response = response_of(
        raw_text_events("What data do you have on Kenya and Uganda?", llm, StubResolver())
    )

    assert isinstance(response, CatalogueAnswer)
    assert response.scope.place is None
