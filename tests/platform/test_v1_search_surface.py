"""Legacy Search HTTP composition beside another platform surface."""

from fastapi.testclient import TestClient

from dfo_apis.search.runtime.config import settings
from dfo_data_tools.platform.web.app import create_app
from search.engine.app import search_surface
from tests.apis.search.support._search_deps import set_search_deps
from tests.platform.test_search_surface import _Dummy, _foreign_surface


def _make_client() -> TestClient:
    app = create_app([search_surface(graph=_Dummy(), llm=_Dummy()), _foreign_surface()])
    set_search_deps(app, graph=_Dummy(), resolver=_Dummy(), llm=_Dummy(), sdmx=_Dummy())
    return TestClient(app, raise_server_exceptions=False)


def test_searchs_own_routes_still_answer_beside_a_foreign_surface():
    client = _make_client()
    resp = client.get("/api/search/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_each_surfaces_refusal_carries_its_own_capability_version():
    client = _make_client()

    # search's own refusal -- an over-long raw_text query, which resolve
    # rejects before any LLM or graph call, so the (dummy) clients stay
    # untouched.
    search_resp = client.post(
        "/api/search/resolve",
        json={
            "schema_version": 1,
            "input": {"kind": "raw_text", "query": "x" * (settings().max_query_chars + 1)},
        },
    )
    assert search_resp.status_code == 422
    search_body = search_resp.json()
    assert search_body["code"] == "query_too_long"
    assert search_body["capability_version"] == settings().capability_version

    foreign_resp = client.get("/api/foreign/boom")
    assert foreign_resp.status_code == 400
    foreign_body = foreign_resp.json()
    assert foreign_body["code"] == "foreign_code"
    assert foreign_body["capability_version"] == "vforeign"


def test_every_route_in_searchs_own_router_starts_with_its_prefix():
    surface = search_surface(graph=_Dummy(), llm=_Dummy())
    assert surface.prefix == "/api/search"
    for route in surface.router.routes:
        assert route.path.startswith("/api/search")


def test_search_surface_builds_with_zero_arguments():
    # A standalone Search app and every existing caller that omits
    # `rate_cache` must keep building -- construction only, no lifespan
    # (which would need live GEMINI_API_KEY/graph credentials).
    surface = search_surface()
    assert surface.name == "search"
