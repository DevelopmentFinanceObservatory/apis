"""Concurrent first requests to a fresh app each reach their route.

FastAPI builds an included router's route table on the first request that matches against
it. Before 0.139.2 the build ran without a lock: a thread that passed the "not built yet"
check could empty the table after another thread had marked it built, so a request matching
in that window found no route and answered 404 `not_found`. The event loop builds the table
without yielding, so only requests matched on separate threads can meet. `TestClient` runs
each request on its own thread and event loop, as parallel test threads do.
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

# 40 fresh apps of 8 concurrent first requests take about two seconds. With the unlocked
# build about one app in four answered a 404, so all 40 passing by chance is about 1 in 10^5.
_APPS = 40
_REQUESTS = 8


@pytest.fixture
def fast_thread_switches() -> Iterator[None]:
    """Switch threads every 10 microseconds, against the default 5 ms, so threads interleave
    inside the table build instead of one thread finishing it within its time slice."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


def _fresh_client() -> TestClient:
    """An app whose one surface router holds six routes, the requested one first.

    A short build opens the window most often: a thread passes the check as another
    finishes. A response model on each route lengthens the build so every thread starts
    it before any finishes, and the failure rate falls to near zero.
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
