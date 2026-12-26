"""Pins `POST /api/search/stated-scope`: reading order, shape and the size caps."""

from __future__ import annotations

import inspect
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from dfo_apis.app import _publish_admits
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.search.models.stated_scope import STATED_SCOPE_MAX_TEXTS
from dfo_apis.search.runtime.config import SEARCH_MAX_STATED_SCOPE_TEXTS, settings
from dfo_apis.v2.problems import problem_body
from dfo_data_tools.platform.web.app import create_app as platform_create_app
from search.engine.app import (
    STATED_SCOPE_FIRST_PARTY_PATH,
    create_app,
    search_surface,
)
from search.engine.v1.routes import read_stated_scopes
from tests.apis.search.support._harness import EMPTY_SDMX
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ROUTE = "/api/search/stated-scope"


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_each_text_reads_in_order(client: TestClient) -> None:
    resp = client.post(
        _ROUTE,
        json={
            "texts": [
                "total US ODA",
                "US bilateral aid to Kenya as a share of US ODA to Kenya including imputed "
                "multilateral",
                "net bilateral ODA",
            ]
        },
    )

    assert resp.status_code == 200, resp.text
    readings = resp.json()["readings"]
    assert [(r["total"], r["mentions"]) for r in readings] == [
        (True, []),
        (False, ["provider:bilateral", "provider:inclusive"]),
        (False, ["provider:bilateral"]),
    ]
    assert [r["sums_providers"] for r in readings] == [False, False, False]
    assert readings[1]["entries"] == []
    assert readings[2]["entries"] == [
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:net",
            "origin": {"kind": "text", "text": "net", "start": 0, "end": 3},
        },
        {
            "axis": "provider",
            "option_id": "provider:bilateral",
            "origin": {"kind": "text", "text": "bilateral", "start": 4, "end": 13},
        },
    ]


@pytest.mark.parametrize(
    "texts",
    [
        ["x"] * (STATED_SCOPE_MAX_TEXTS + 1),
        ["x" * (settings().max_query_chars + 1)],
    ],
    ids=["too_many_texts", "text_too_long"],
)
def test_oversize_input_is_refused(client: TestClient, texts: list[str]) -> None:
    resp = client.post(_ROUTE, json={"texts": texts})

    assert resp.status_code == 400, resp.text
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.json()["code"] == "request_invalid"


def test_the_text_cap_is_the_raw_text_query_limit(client: TestClient) -> None:
    at_limit = client.post(_ROUTE, json={"texts": ["x" * settings().max_query_chars]})

    assert at_limit.status_code == 200, at_limit.text


def test_the_text_count_literal_matches_the_config_cap() -> None:
    assert STATED_SCOPE_MAX_TEXTS == SEARCH_MAX_STATED_SCOPE_TEXTS


def test_a_text_is_read_normalised(client: TestClient) -> None:
    resp = client.post(
        _ROUTE,
        json={
            "texts": [
                "US  aid,  including   imputed  multilateral",
                "\uff42\uff49\uff4c\uff41\uff54\uff45\uff52\uff41\uff4c aid",
                "aid including" + " " * 300 + "imputed multilateral",
            ]
        },
    )

    assert resp.status_code == 200, resp.text
    first, second, third = (r["entries"][0] for r in resp.json()["readings"])
    # Offsets index the single-spaced text: "US aid, including imputed multilateral".
    assert first["origin"] == {
        "kind": "text",
        "text": "including imputed multilateral",
        "start": 8,
        "end": 38,
    }
    assert second["option_id"] == "provider:bilateral"
    assert second["origin"]["text"] == "bilateral"
    assert third["option_id"] == "provider:inclusive"


def test_a_scope_phrase_too_long_to_quote_is_refused(client: TestClient) -> None:
    resp = client.post(_ROUTE, json={"texts": ["fine", "not " + "m" * 300 + " multilateral aid"]})

    assert resp.status_code == 400, resp.text
    assert resp.json()["code"] == "request_invalid"


def test_summed_provider_words_are_marked(client: TestClient) -> None:
    resp = client.post(_ROUTE, json={"texts": ["bilateral plus multilateral ODA"]})

    assert resp.json()["readings"][0]["sums_providers"] is True


def test_the_read_runs_off_the_event_loop() -> None:
    assert not inspect.iscoroutinefunction(read_stated_scopes)


def test_the_projection_chip_prompt_reads_as_a_projection_over_its_years(
    client: TestClient,
) -> None:
    resp = client.post(
        _ROUTE, json={"texts": ["Show projected external debt service for 2026 to 2030"]}
    )

    assert resp.status_code == 200, resp.text
    (reading,) = resp.json()["readings"]
    assert (reading["named_years"], reading["projection"]) == ([2026, 2030], True)


_FIRST_PARTY_ROUTE = STATED_SCOPE_FIRST_PARTY_PATH
_AI = {"x-dfo-principal": "ai-secret"}


@pytest.fixture
def first_party_client() -> Iterator[TestClient]:
    app = platform_create_app(
        [
            search_surface(
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=EMPTY_SDMX,
                stated_scope_admits=_publish_admits(
                    DatasetsBuildSettings(first_party_principal="ai-secret")
                ),
            )
        ]
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_the_first_party_read_matches_the_v1_route(first_party_client: TestClient) -> None:
    body = {
        "texts": [
            "total US ODA",
            "net bilateral ODA",
            "US  aid,  including   imputed  multilateral",
            "x" * settings().max_query_chars,
        ]
    }

    first_party = first_party_client.post(_FIRST_PARTY_ROUTE, json=body, headers=_AI)

    assert first_party.status_code == 200, first_party.text
    assert first_party.json() == first_party_client.post(_ROUTE, json=body).json()
    assert first_party.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "texts",
    [
        ["x"] * (STATED_SCOPE_MAX_TEXTS + 1),
        ["x" * (settings().max_query_chars + 1)],
    ],
    ids=["too_many_texts", "text_too_long"],
)
def test_the_first_party_read_keeps_the_caps(
    first_party_client: TestClient, texts: list[str]
) -> None:
    resp = first_party_client.post(_FIRST_PARTY_ROUTE, json={"texts": texts}, headers=_AI)

    assert resp.status_code == 400, resp.text
    assert resp.json()["code"] == "request_invalid"


@pytest.mark.parametrize(
    "headers",
    [{}, {"x-dfo-principal": "someone-else"}],
    ids=["no_principal", "other_principal"],
)
def test_the_first_party_read_refuses_other_callers(
    first_party_client: TestClient, headers: dict[str, str]
) -> None:
    resp = first_party_client.post(
        _FIRST_PARTY_ROUTE, json={"texts": ["total ODA"]}, headers=headers
    )

    assert resp.status_code == 403, resp.text
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    assert body["code"] == "forbidden"
    assert body["status"] == 403
    assert body["action"] == problem_body("forbidden")["action"]


def test_the_first_party_read_is_out_of_the_openapi_document(
    first_party_client: TestClient,
) -> None:
    assert _FIRST_PARTY_ROUTE not in first_party_client.get("/openapi.json").json()["paths"]


def test_the_first_party_read_is_not_registered_by_default() -> None:
    app = platform_create_app([search_surface(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)])
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(_FIRST_PARTY_ROUTE, json={"texts": ["total ODA"]}, headers=_AI)

    assert resp.status_code == 404, resp.text
