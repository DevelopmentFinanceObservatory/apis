"""Public routes registered by the v1 adapter."""

from fastapi import APIRouter

from search.engine.v1 import routes


def test_v1_registers_all_public_search_doors() -> None:
    router = APIRouter()
    routes.add_routes(router)
    assert {route.path for route in router.routes} == {
        "/api/search/resolve",
        "/api/search/options",
        "/api/search/stated-scope",
        "/api/search/healthz",
        "/api/search/json-schema",
        "/api/search/capabilities",
        "/api/search/catalogue",
    }
