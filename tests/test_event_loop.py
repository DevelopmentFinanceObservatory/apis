"""The event loop the suite's tests run on, which `DFO_TEST_LOOP` chooses
(`tests/conftest.py`)."""

import asyncio
import os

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
    assert run() == os.environ.get("DFO_TEST_LOOP", "asyncio")
