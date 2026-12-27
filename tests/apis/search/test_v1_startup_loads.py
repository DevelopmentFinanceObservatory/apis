"""Legacy HTTP assertions retained for rollback."""

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import search.engine.app as app_module
import tests.apis.search.test_startup_loads as shared
from search.engine.deps import SearchDepsCell
from tests.apis.search.test_startup_loads import (
    _app,
    _first_search_lines,
)

pytestmark = shared.pytestmark


@pytest.mark.parametrize(
    ("outcome", "error"),
    [
        ("answers", None),
        ("fails", "RuntimeError"),
        ("is cancelled inside", "CancelledError"),
        ("outlasts the limit", "TimeoutError"),
    ],
)
def test_startup_asks_one_search_and_serves_whatever_its_outcome(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    outcome: str,
    error: str | None,
) -> None:
    asked: list[object] = []

    async def resolve(body: object, **_deps: object) -> None:
        asked.append(body)
        if outcome == "fails":
            raise RuntimeError("the graph is down")
        if outcome == "is cancelled inside":
            raise asyncio.CancelledError
        if outcome == "outlasts the limit":
            await asyncio.Event().wait()

    monkeypatch.setattr(app_module, "resolve_async", resolve)
    if outcome == "outlasts the limit":
        monkeypatch.setattr(app_module, "_FIRST_SEARCH_TIMEOUT_S", 0.05)

    with caplog.at_level(logging.INFO, logger=app_module.__name__), TestClient(_app()) as client:
        assert len(asked) == 1
        assert client.get("/api/search/healthz").status_code == 200

    assert len(asked) == 1
    assert _first_search_lines(caplog) == [
        (logging.INFO, "search_startup_stage", None)
        if error is None
        else (logging.WARNING, "search_startup_stage_failed", error)
    ]


@pytest.mark.usefixtures("common_readings")
def test_the_first_search_stores_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup leaves the response cache, the part memo and the definition rows untouched,
    and the same question from a caller then misses the cache and stores its answer."""
    question = "health ODA grants from USA to Ethiopia"
    monkeypatch.setattr(app_module, "_FIRST_SEARCH", question)
    asked = AsyncMock(wraps=app_module.resolve_async)
    monkeypatch.setattr(app_module, "resolve_async", asked)
    cell = SearchDepsCell()

    with TestClient(_app(deps_cell=cell)) as client:
        asked.assert_awaited_once()
        deps = cell.get()
        assert deps.response_cache is not None
        assert deps.part_memo is not None
        before = deps.response_cache.stats()
        assert (before.entries, before.hits, before.misses) == (0, 0, 0)
        assert deps.part_memo.stats()["entries"] == 0
        assert asked.await_args.kwargs.get("definition_rows") is None

        body = {"input": {"kind": "raw_text", "query": question}}
        assert client.post("/api/search/resolve", json=body).status_code == 200
        after = deps.response_cache.stats()
        assert after.entries > 0
        assert after.hits == 0
