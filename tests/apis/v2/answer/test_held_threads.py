"""Each worker thread an answer's reads start outside the default executor goes to the answer's
thread holder (`executor.holding_threads`), so route 4's permit stays taken until it ends: a
place-check probe, an SDMX send on its own thread and a
same-shape read on its private loop."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from typing import Any
from unittest.mock import patch

from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.platform.runtime.executor import holding_threads
from search.engine import same_shape
from tests.data_tools.datacommons.sdmx.test_hedge import (
    _BASE_URL,
    _HEDGE_AFTER,
    _StalledFirstRequest,
    _value,
)


def _held() -> tuple[list[Future[Any]], Any]:
    held: list[Future[Any]] = []
    return held, holding_threads(held.append)


def test_a_place_check_probe_is_held():
    held, holding = _held()
    with (
        patch.object(place_scope, "graph_places", return_value=frozenset({"a"})),
        holding,
    ):
        place_scope.check_lists(
            {"A": ["a"], "B": ["b"]},
            consulted=["A"],
            tolerant=True,
            graph=None,  # type: ignore[arg-type]
            key=place_scope.ChecksKey("stamp", "test"),
            deadline=None,
        )
    assert len(held) == 1


def test_an_sdmx_send_on_its_own_thread_is_held():
    transport = _StalledFirstRequest()
    client = SdmxClient(
        base_url=_BASE_URL, transport=transport, total_concurrency=2, hedge_after=_HEDGE_AFTER
    )
    held, holding = _held()
    try:
        with holding:
            assert _value(client, "V0") == "2"
    finally:
        transport.release.set()
    assert held
    for future in held:
        future.exception(timeout=5)


def test_a_same_shape_read_on_its_private_loop_is_held():
    class _Relaunch:
        async def read(self, *, semaphore: object) -> tuple[list[object], bool]:
            await asyncio.to_thread(lambda: None)
            return [], False

    held, holding = _held()
    with holding:
        (outcome,) = same_shape._run_together([_Relaunch()], deadline=None)  # type: ignore[list-item]
    assert outcome is not None
    assert len(held) == 1
