"""The public origin usage routes retain their metadata, caching, and refusal contract."""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest

from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
)
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.schema.test_origin_usage import (
    _IDENTITY,
    _UN_WHO,
    _WHO,
    _catalogue,
    _Counted,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
)

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


@pytest.mark.parametrize(("origin", "ref"), [("base", _WHO), ("un_system", _UN_WHO)])
def test_each_route_answers_its_origin_once_per_catalogue_build_with_an_etag(
    origin: str,
    ref: str,
    serve_catalogue: Callable[[Catalogue], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builds = _Counted()
    builds.install(monkeypatch)
    route = f"/api/graph/schema/usage/{origin}"
    serve_catalogue(_catalogue(build_id="build-a"))

    with make_client() as client:
        first = client.get(route, headers=_IDENTITY)
        etag = first.headers["ETag"]
        again = client.get(route, headers={**_IDENTITY, "If-None-Match": etag})
        gzipped = client.get(route, headers={"Accept-Encoding": "gzip"})

    assert first.status_code == 200, first.text
    assert first.headers["Cache-Control"] == "public, max-age=300"
    assert again.status_code == 304
    assert gzipped.headers["Content-Encoding"] == "gzip"
    assert gzipped.json() == first.json()
    assert ref in [entry["ref"] for entry in first.json()["provenances"]]
    assert builds.origins == [origin]


@pytest.mark.parametrize("origin", ["base", "un_system"])
def test_a_catalogue_with_no_tables_serves_no_origin_usage(
    origin: str, serve_catalogue: Callable[[Catalogue], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = _Counted()
    builds.install(monkeypatch)
    serve_catalogue(FakeCatalogue())

    with make_client() as client:
        refused = client.get(f"/api/graph/schema/usage/{origin}", headers=_IDENTITY)

    assert refused.status_code == 404, refused.text
    body = refused.json()
    assert (body["code"], body["retryable"], body["cause"]["code"]) == (
        "not_found",
        False,
        "origin_not_served",
    )
    assert builds.origins == []


def test_every_schema_path_a_usage_description_names_is_served() -> None:
    with make_client() as client:
        spec = client.get("/openapi.json").json()

    named = set(re.findall(r"`(/schema/[^`]*)`", str(spec["components"]["schemas"])))

    assert named
    assert {f"/api/graph{path}" for path in named} <= set(spec["paths"])


def test_the_un_route_with_the_un_origin_off_refuses_and_builds_nothing(
    serve_catalogue: Callable[[Catalogue], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = _Counted()
    builds.install(monkeypatch)
    serve_catalogue(_catalogue(un_system_enabled=False))

    with make_client() as client:
        refused = client.get("/api/graph/schema/usage/un_system", headers=_IDENTITY)
        base = client.get("/api/graph/schema/usage/base", headers=_IDENTITY)

    assert refused.status_code == 404, refused.text
    body = refused.json()
    assert (body["code"], body["retryable"], body["cause"]["code"]) == (
        "not_found",
        False,
        "origin_not_served",
    )
    assert refused.headers["Cache-Control"] == "no-store"
    assert base.status_code == 200, base.text
    assert builds.origins == ["base"]
