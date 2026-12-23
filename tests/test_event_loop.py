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


# Calls that open a loop, by the module that has them. `new_event_loop` is refused on any object.
_OPENERS = {"asyncio": {"run", "Runner"}, "anyio": {"run"}}
_NEVER = {"new_event_loop", "start_blocking_portal", "BlockingPortalProvider"}


def _loops_of_no_named_kind(source: str) -> list[int]:
    """The lines of `source` that mention a way to open a loop, except a call of `asyncio.run`
    or `asyncio.Runner` with a `loop_factory`. An import that renames one is a mention too."""
    nodes = list(ast.walk(ast.parse(source)))
    named = {
        id(node.func)
        for node in nodes
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "loop_factory" and ast.unparse(keyword.value) != "None"
    }

    def mentions(node: ast.AST) -> bool:
        match node:
            case ast.Import(names=names):
                return any(name.name in _OPENERS and name.asname for name in names)
            case ast.ImportFrom(module=str(module), names=names):
                refused = _NEVER | _OPENERS.get(module.partition(".")[0], set())
                return any(name.name in refused for name in names)
            case ast.Attribute(value=owner, attr=attr):
                opens = attr in _OPENERS.get(ast.unparse(owner).partition(".")[0], ())
                return attr in _NEVER or (opens and id(node) not in named)
        return False

    return sorted(node.lineno for node in nodes if mentions(node))


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        ("asyncio.run(x(), loop_factory=asyncio.SelectorEventLoop)", False),
        ("asyncio.get_running_loop().run_in_executor(None, x)", False),
        ("asyncio.run(x())", True),
        ("asyncio.run(x(), loop_factory=None)", True),
        ("asyncio.run(x(), loop_factory=asyncio.new_event_loop)", True),
        ("pool.submit(asyncio.run, x())", True),
        ("asyncio.get_event_loop_policy().new_event_loop()", True),
        ("from asyncio import run", True),
        ("import asyncio as aio", True),
        ("anyio.run(x)", True),
        ("from anyio.from_thread import start_blocking_portal", True),
    ],
)
def test_the_sweep_refuses_a_loop_of_no_named_kind(source: str, refused: bool) -> None:
    assert bool(_loops_of_no_named_kind(source)) is refused


def test_every_loop_the_service_opens_itself_names_its_kind() -> None:
    """uvicorn gives uvloop to the server's loop alone, so a loop the service opens beside it
    is asyncio's. One that inherited the policy would run on uvloop in the tests only. The
    sweep leaves out the eval tools (`search.eval`), and cannot see a loop a library opens
    or a name reached through `getattr`."""
    root = Path(__file__).parents[1]
    trees = [root / "src/dfo_apis", root / "src/search", *root.glob("packages/*/src")]
    sources = {
        path: text
        for tree in trees
        for path in tree.rglob("*.py")
        if "src/search/eval" not in path.as_posix()
        and ("asyncio" in (text := path.read_text()) or "anyio" in text)
    }
    assert any("loop_factory=" in text for text in sources.values())
    refused = [
        f"{path.relative_to(root)}:{line}"
        for path, text in sources.items()
        for line in _loops_of_no_named_kind(text)
    ]
    assert refused == []
