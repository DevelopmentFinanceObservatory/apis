"""The event loop the suite's tests run on, which `DFO_TEST_LOOP` chooses
(`tests/conftest.py`)."""

import ast
import asyncio
import os
from pathlib import Path

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


async def _loop_module() -> str:
    return type(asyncio.get_running_loop()).__module__.partition(".")[0]


def _through_the_test_client() -> str:
    app = FastAPI()
    app.add_api_route("/loop", _loop_module)
    with TestClient(app) as client:
        return client.get("/loop").json()


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda: asyncio.run(_loop_module()), id="asyncio_run"),
        pytest.param(lambda: anyio.run(_loop_module), id="anyio_run"),
        pytest.param(_through_the_test_client, id="test_client"),
    ],
)
def test_every_way_a_test_starts_a_loop_starts_the_chosen_one(run) -> None:
    assert run() == os.environ.get("DFO_TEST_LOOP", "uvloop")


def _inherits_its_loop(call: ast.Call) -> bool:
    """Whether `call` starts a loop of whatever kind the process's policy gives."""
    named = ast.unparse(call.func)
    if named in ("asyncio.run", "asyncio.Runner"):
        return all(keyword.arg != "loop_factory" for keyword in call.keywords)
    return named == "asyncio.new_event_loop"


def test_every_loop_the_service_opens_itself_names_its_kind() -> None:
    """uvicorn gives uvloop to the server's loop alone, so a loop the service opens beside it
    is asyncio's. One that inherited the policy would run on uvloop in the tests only. The
    eval tools (`search.eval`) serve nothing."""
    root = Path(__file__).parents[1]
    trees = [root / "src/dfo_apis", root / "src/search", *root.glob("packages/*/src")]
    sources = {
        path: text
        for tree in trees
        for path in tree.rglob("*.py")
        if "asyncio" in (text := path.read_text()) and "src/search/eval" not in path.as_posix()
    }
    calls = [
        (path, node)
        for path, text in sources.items()
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call)
    ]
    assert any("loop_factory" in {k.arg for k in call.keywords} for _path, call in calls)
    inherited = [
        f"{path.relative_to(root)}:{call.lineno}"
        for path, call in calls
        if _inherits_its_loop(call)
    ]
    assert inherited == []
