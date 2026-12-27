"""Checks Search and an independent sibling surface in the shared platform app."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.testclient import TestClient

from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.wire.problem import ProblemSpec
from search.engine.app import search_surface
from tests.apis.search.support._search_deps import set_search_deps


class _Dummy:
    """Stands in for the graph/llm clients; search_surface's lifespan skips
    building live ones when both are injected, and this test never exercises
    a route that reaches either client.
    """

    def __getattr__(self, name):
        raise AssertionError(f"this test must not reach the {name!r} client")


class _ForeignError(Exception):
    """A surface-specific exception type belonging to the foreign surface
    below, not to search -- proves per-surface exception routing picks the
    right handler with search mounted alongside it.
    """


def _foreign_surface() -> Surface:
    """A surface independent of search.*, mounted beside search's own
    surface below to exercise composition against an arbitrary sibling API
    rather than only the real search surface.
    """
    router = APIRouter()

    @router.get("/api/foreign/ping")
    async def ping():
        return {"surface": "foreign"}

    @router.get("/api/foreign/boom")
    async def boom():
        raise _ForeignError("foreign boom")

    catalogue = {"foreign_code": ("Foreign Title", "foreign default detail")}

    def classify(exc: BaseException) -> ProblemSpec | None:
        if isinstance(exc, _ForeignError):
            return ProblemSpec(status=400, code="foreign_code", retryable=False)
        return None

    return Surface(
        name="foreign",
        prefix="/api/foreign",
        router=router,
        capability_version="vforeign",
        codes=catalogue,
        classify=classify,
        exception_types=(_ForeignError,),
    )


def _shared_search_surface(**kwargs):
    surface = search_surface(with_doors=False, **kwargs)
    assert not surface.router.routes
    return surface


def _make_client() -> TestClient:
    app = create_app([_shared_search_surface(graph=_Dummy(), llm=_Dummy()), _foreign_surface()])
    set_search_deps(app, graph=_Dummy(), resolver=_Dummy(), llm=_Dummy(), sdmx=_Dummy())
    return TestClient(app, raise_server_exceptions=False)


def test_foreign_surfaces_routes_answer_too():
    client = _make_client()
    resp = client.get("/api/foreign/ping")
    assert resp.status_code == 200
    assert resp.json() == {"surface": "foreign"}


def test_foreign_refusal_keeps_its_own_capability_version():
    response = _make_client().get("/api/foreign/boom")
    assert response.status_code == 400
    assert response.json()["code"] == "foreign_code"
    assert response.json()["capability_version"] == "vforeign"


def test_search_surface_builds_without_legacy_doors():
    surface = _shared_search_surface()
    assert surface.name == "search"
    assert not surface.router.routes
