"""Checks the HSTS and `noindex` headers on success, redirect, refusal, 500, preflight, and
cacheable static responses."""

from __future__ import annotations

import httpx
import pytest
from fastapi import APIRouter
from fastapi.responses import RedirectResponse
from fastapi.testclient import TestClient

from dfo_data_tools.platform.web.app import (
    HSTS_HEADER,
    HSTS_VALUE,
    ROBOTS_HEADER,
    ROBOTS_VALUE,
    Surface,
    create_app,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec


def _assert_stamped(response: httpx.Response) -> None:
    assert response.headers[HSTS_HEADER] == HSTS_VALUE
    assert response.headers[ROBOTS_HEADER] == ROBOTS_VALUE


class _RefusedError(Exception):
    """A surface-classified exception type, dispatched via ExceptionMiddleware."""


def _make_app(*, cors_origins: tuple[str, ...] = ()) -> object:
    router = APIRouter()

    @router.get("/api/t/ping")
    async def ping():
        return {"ok": True}

    @router.get("/api/t/moved")
    async def moved():
        return RedirectResponse("https://files.example.com/f", status_code=302)

    @router.get("/api/t/boom")
    async def boom():
        raise RuntimeError("unhandled")

    @router.get("/api/t/refuse")
    async def refuse():
        raise _RefusedError("handled")

    def classify(exc: BaseException) -> ProblemSpec | None:
        if isinstance(exc, _RefusedError):
            return ProblemSpec(status=409, code="refused", retryable=False)
        return None

    surface = Surface(
        name="t",
        prefix="/api/t",
        router=router,
        capability_version="v-t",
        codes={"refused": ("Refused", "detail")},
        classify=classify,
        exception_types=(_RefusedError,),
    )
    return create_app([surface], cors_origins=list(cors_origins))


def test_success_response_carries_the_stamped_headers():
    client = TestClient(_make_app())

    resp = client.get("/api/t/ping")

    assert resp.status_code == 200
    _assert_stamped(resp)


def test_redirect_carries_the_stamped_headers():
    resp = TestClient(_make_app()).get("/api/t/moved", follow_redirects=False)

    assert resp.status_code == 302
    _assert_stamped(resp)


def test_surface_classified_refusal_carries_the_stamped_headers():
    client = TestClient(_make_app(), raise_server_exceptions=False)

    resp = client.get("/api/t/refuse")

    assert resp.status_code == 409
    _assert_stamped(resp)


def test_catchall_500_carries_the_stamped_headers():
    client = TestClient(_make_app(), raise_server_exceptions=False)

    resp = client.get("/api/t/boom")

    assert resp.status_code == 500
    _assert_stamped(resp)


def test_cors_preflight_carries_the_stamped_headers():
    client = TestClient(_make_app(cors_origins=("https://app.example.com",)))

    resp = client.options(
        "/api/t/ping",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert resp.status_code == 200
    _assert_stamped(resp)


@pytest.fixture
def _static_route_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    monkeypatch.delenv("DFO_GRAPH_SURFACE", raising=False)
    monkeypatch.delenv("DFO_PRESENTATION_SURFACE", raising=False)
    from dfo_apis.app import create_v2_app as create_deployed_app
    from tests.apis.search.support._search_deps import with_fake_search_deps

    return TestClient(with_fake_search_deps(create_deployed_app()), raise_server_exceptions=False)


def test_shared_cacheable_static_route_still_carries_the_stamped_headers(_static_route_client):
    resp = _static_route_client.get("/v2", headers={"accept-encoding": "identity"})

    assert resp.status_code == 200
    assert resp.headers.get("cache-control", "").find("public") != -1
    _assert_stamped(resp)
