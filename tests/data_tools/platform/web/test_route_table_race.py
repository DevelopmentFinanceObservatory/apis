"""Concurrent first requests must each reach their route.

Before FastAPI 0.139.2 a router's route table was built without a lock, so a request on another
thread could find it empty and answer 404.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from dfo_data_tools.platform.web.app import Surface, create_app

# With the unlocked build about one app in four answered a 404, so 40 passing by chance is about 1
# in 10^5.
_APPS = 40
_REQUESTS = 8


@pytest.fixture
def fast_thread_switches() -> Iterator[None]:
    """Switches threads every 10 microseconds so they interleave inside the table build."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


def _fresh_client() -> TestClient:
    """The requested route is first of six. A short build opens the window most often, and response
    models would lengthen it until the failure disappears.
    """
    router = APIRouter()
    for name in ("ok", "a", "b", "c", "d", "e"):
        router.add_api_route(f"/api/t/{name}", _ok, methods=["GET"])
    surface = Surface(name="t", prefix="/api/t", router=router, capability_version="v-t", codes={})
    return TestClient(create_app([surface]), raise_server_exceptions=False)


async def _ok():  # No return annotation, so the route has no response model.
    return {"ok": True}


@pytest.mark.usefixtures("fast_thread_switches")
def test_concurrent_first_requests_to_a_fresh_app_all_reach_their_route():
    statuses: Counter[int] = Counter()
    for _ in range(_APPS):
        client = _fresh_client()
        with ThreadPoolExecutor(_REQUESTS) as pool:
            responses = list(pool.map(client.get, ["/api/t/ok"] * _REQUESTS))
        statuses.update(response.status_code for response in responses)

    assert statuses == {200: _APPS * _REQUESTS}
