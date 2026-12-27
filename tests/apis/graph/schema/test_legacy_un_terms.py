"""The public UN terms route retains its caching and refusal contract."""

from __future__ import annotations

import logging

import pytest

from dfo_apis.graph.schema import un_terms as un_terms_module
from dfo_data_tools.datacommons.graph.wire.records import ArcSubject
from tests.apis.graph.conftest import FakeGraphNodeReader, FakeUnGraph
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.schema.test_un_terms import (
    _BASE,
    _IDENTITY,
    _PAGES,
    _UN,
    _UN_LISTINGS,
    _rate_limited,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


_ROUTE = "/api/graph/schema/terms/un_system"


def test_the_route_serves_only_the_terms_the_un_origin_declares(
    serve_catalogue, caplog: pytest.LogCaptureFixture
):
    serve_catalogue(FakeCatalogue())
    caplog.set_level(logging.DEBUG, logger="dfo_apis.graph.reads.deps")
    un = FakeUnGraph(_UN_LISTINGS)

    with make_client(un_graph=un) as client:
        response = client.get(_ROUTE, headers=_IDENTITY)
        reads = list(un.requests)
        gzipped = client.get(_ROUTE, headers={"Accept-Encoding": "gzip"})
        not_modified = client.get(
            _ROUTE, headers={**_IDENTITY, "If-None-Match": response.headers["ETag"]}
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "generation": None,
        "terms": [
            {
                "ref": "Dataset",
                "label": None,
                "types": ["Class"],
                "provenances": [_UN],
                "declared_by": "un_system",
            },
            {
                "ref": "other/Sex",
                "label": "Sex",
                "types": ["Property"],
                "provenances": ["dc/other/X"],
                "declared_by": "un_system",
            },
            {
                "ref": "unCode",
                "label": "UN Data source code",
                "types": ["Property"],
                "provenances": [_UN],
                "declared_by": "un_system",
            },
            {
                "ref": "undata/AGE",
                "label": "Age",
                "types": ["Class", "Property"],
                "provenances": [_UN],
                "declared_by": "un_system",
            },
            {
                "ref": "unit",
                "label": None,
                "types": ["Property"],
                "provenances": [_BASE, _UN],
                "declared_by": "un_system",
            },
        ],
    }
    assert response.headers["Cache-Control"] == "public, max-age=300"
    assert gzipped.headers["Content-Encoding"] == "gzip"
    assert gzipped.json() == response.json()
    assert not_modified.status_code == 304
    assert reads == _PAGES
    assert un.requests == reads
    # The build runs on the UN terms executor, so no DCP-pool queue wait is logged for it.
    assert [record for record in caplog.records if record.name == "dfo_apis.graph.reads.deps"] == []


@pytest.mark.parametrize(
    "property_listing",
    [
        (),
        ((ArcSubject(dcid="name", names=("name",), provenances=(_BASE,)),),),
    ],
    ids=["empty", "base-only"],
)
def test_a_listing_with_no_un_term_answers_503_and_is_kept(
    serve_catalogue, property_listing: tuple[tuple[ArcSubject, ...], ...]
):
    serve_catalogue(FakeCatalogue())
    un = FakeUnGraph({"Class": _UN_LISTINGS["Class"], "Property": property_listing or ((),)})

    with make_client(un_graph=un) as client:
        response = client.get(_ROUTE)
        reads = len(un.requests)
        again = client.get(_ROUTE)

    assert response.status_code == again.status_code == 503, response.text
    body = response.json()
    assert (body["retryable"], body["cause"]["code"]) == (True, "listing_incomplete")
    assert 1 <= int(again.headers["Retry-After"]) <= 60
    assert len(un.requests) == reads


@pytest.mark.parametrize(
    ("retry_after", "reads", "header"),
    [(None, 3, (1, 60)), (120.0, 1, (61, 120))],
    ids=["no-retry-after", "upstream-retry-after"],
)
def test_a_rate_limited_build_answers_503_with_retry_after_and_is_kept(
    serve_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    retry_after: float | None,
    reads: int,
    header: tuple[int, int],
):
    serve_catalogue(FakeCatalogue())
    monkeypatch.setattr(un_terms_module, "UN_TERMS_RATE_LIMIT_WAITS_SECONDS", (0.0, 0.0))
    un = FakeUnGraph(
        _UN_LISTINGS,
        faults={index: _rate_limited(retry_after=retry_after) for index in range(6)},
    )

    with make_client(un_graph=un) as client:
        response = client.get(_ROUTE)
        again = client.get(_ROUTE)

    assert response.status_code == again.status_code == 503, response.text
    body = again.json()
    assert (body["retryable"], body["cause"]["code"]) == (True, "upstream_rate_limited")
    assert header[0] <= int(again.headers["Retry-After"]) <= header[1]
    assert len(un.requests) == reads


@pytest.mark.parametrize("un_graph", [True, False], ids=["un-off", "no-un-reader"])
def test_the_route_refuses_with_no_read_where_the_un_origin_is_not_served(
    serve_catalogue, un_graph: bool
):
    serve_catalogue(FakeCatalogue(un_system_enabled=not un_graph))
    un = FakeUnGraph(_UN_LISTINGS)
    graph = FakeGraphNodeReader()

    with make_client(graph=graph, un_graph=un if un_graph else None) as client:
        response = client.get(_ROUTE)

    assert response.status_code == 404, response.text
    body = response.json()
    assert (body["code"], body["retryable"], body["cause"]["code"]) == (
        "not_found",
        False,
        "origin_not_served",
    )
    assert response.headers["Cache-Control"] == "no-store"
    assert un.requests == []
    assert sum(graph.calls.values()) == 0


def test_a_truncated_listing_answers_500_and_is_kept(
    serve_catalogue, monkeypatch: pytest.MonkeyPatch
):
    serve_catalogue(FakeCatalogue())
    monkeypatch.setattr(un_terms_module, "TERM_LISTING_CAP", 3)
    un = FakeUnGraph(_UN_LISTINGS)

    with make_client(un_graph=un) as client:
        response = client.get(_ROUTE)
        reads = len(un.requests)
        again = client.get(_ROUTE)

    assert response.status_code == again.status_code == 500, response.text
    assert response.json()["retryable"] is False
    assert len(un.requests) == reads
