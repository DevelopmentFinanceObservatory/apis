"""Route 4's open-stream slots and its definition store: a stream gives its slot back however
it ends, and an app with no store for the definition rows refuses before any work."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest

from dfo_apis.datasets.admission import classes
from dfo_apis.datasets.admission.classes import WorkClass, current_classes
from dfo_apis.v2.answer import route
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.v2.answer.conftest import RELEASE
from tests.apis.v2.answer.test_route import (
    _PANEL,
    PRINCIPAL_HEADER,
    Definitions,
    Ledger,
    _app,
    _cell,
    _drained,
    _recorded,
    _services,
    call,
)
from tests.apis.v2.support import fake_graph_checks
from tests.class_admission import class_admission


async def _call_gone(app, body: object) -> list[dict[str, Any]]:
    """POST `body` for a stream from a client that has gone by the time the response starts:
    the server's send fails as an ASGI 2.4 server's does, so no frame is ever iterated. The
    messages the app tried to send are returned."""
    raw = json.dumps(body).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": route.PATH,
        "raw_path": route.PATH.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"accept", b"text/event-stream")],
        "client": ("203.0.113.7", 50000),
        "server": ("testserver", 80),
    }
    delivered = False
    sent: list[dict[str, Any]] = []

    async def receive() -> dict:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": raw, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)
        raise OSError("the client has gone")

    with contextlib.suppress(Exception):
        await app(scope, receive, send)
    return sent


def test_a_client_gone_before_the_first_frame_gives_its_stream_slot_back():
    services = _services(Definitions(), Ledger())

    async def run() -> list[dict[str, Any]]:
        sent = await _call_gone(_app(services), {"question": "q"})
        await _drained()
        return sent

    with _recorded({"main": _PANEL["crs-001"]}):
        sent = asyncio.run(run())
    assert [m["type"] for m in sent] == ["http.response.start"]
    assert current_classes().busy(WorkClass.stream) == 0


def test_a_request_cancelled_before_its_first_event_gives_its_stream_slot_back():
    services = _services(Definitions(), Ledger())
    gate = asyncio.Event()
    waiting = asyncio.Event()

    async def held(body: object, *_: object, **__: object):
        waiting.set()
        await gate.wait()
        yield route.AnswerEvent("accepted", {"release": RELEASE, "trace_id": None})

    async def run() -> None:
        request = asyncio.create_task(call(_app(services), {"question": "q"}, sse=True))
        await waiting.wait()
        assert current_classes().busy(WorkClass.stream) == 1
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        assert current_classes().busy(WorkClass.stream) == 0
        gate.set()
        await _drained()

    with patch.object(route, "answer_events", held):
        asyncio.run(run())
    assert current_classes().busy(WorkClass.stream) == 0


def test_an_app_with_no_store_for_definition_rows_answers_503_before_any_work():
    ledger = Ledger()
    principals = route.Principals(header=PRINCIPAL_HEADER, secrets=())
    services = AnswerServices(
        callers=AnswerCallers(principals=principals, caller=CallerSettings()),
        ledger=lambda: ledger,  # type: ignore[arg-type,return-value]
        release_id=lambda: RELEASE,
    )
    app = build_v2_app(
        [RouteGroup.SEARCH],
        search_deps=_cell(),
        search_answers=services,
        edit_checks=fake_graph_checks(),
    )

    async def run() -> tuple[Any, Any]:
        buffered = await call(app, {"question": "q"})
        streamed = await call(app, {"question": "q"}, sse=True)
        return buffered, streamed

    with _recorded({"main": _PANEL["crs-001"]}):
        replies = asyncio.run(run())
    for reply in replies:
        assert reply.status == 503
        assert reply.json()["code"] == "service_unavailable"
    assert ledger.counted == []
    assert current_classes().busy(WorkClass.stream) == 0


@pytest.fixture
def one_answer_seat(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(classes, "ANSWER_LIMIT", 1)
    with class_admission():
        yield


def test_a_buffered_answer_holds_the_instances_one_work_permit(one_answer_seat):
    """A buffered answer takes the instance's work permit, so a second answer, on either
    transport, is refused `capacity_exhausted` while the first runs."""
    services = _services(Definitions(), Ledger())
    gate = asyncio.Event()

    async def run() -> list[Any]:
        app = _app(services)
        first = asyncio.create_task(call(app, {"question": "q"}))
        while current_classes().busy(WorkClass.answer) == 0:
            await asyncio.sleep(0)
        refused = [await call(app, {"question": "q"}), await call(app, {"question": "q"}, sse=True)]
        gate.set()
        answered = await first
        await _drained()
        return [answered, *refused]

    with _recorded({"main": _PANEL["crs-001"]}, gate=gate):
        answered, *refused = asyncio.run(run())
    assert answered.status == 200
    assert [(r.status, r.json()["code"]) for r in refused] == [(503, "capacity_exhausted")] * 2
    assert current_classes().busy(WorkClass.answer) == 0
    assert current_classes().busy(WorkClass.stream) == 0


def test_a_run_left_by_its_client_keeps_its_permit_until_it_ends(one_answer_seat):
    """A stream whose client leaves after `accepted` gives its socket slot back at once, and
    its run keeps the work permit until it has finished."""
    services = _services(Definitions(), Ledger())
    gate = asyncio.Event()

    async def run() -> tuple[int, int, Any]:
        app = _app(services)
        await call(app, {"question": "q"}, sse=True, leave_after="accepted")
        held = (current_classes().busy(WorkClass.stream), current_classes().busy(WorkClass.answer))
        refused = await call(app, {"question": "q"})
        gate.set()
        await _drained()
        return *held, refused

    with _recorded({"main": _PANEL["crs-001"]}, gate=gate):
        open_streams, active, refused = asyncio.run(run())
    assert (open_streams, active) == (0, 1)
    assert (refused.status, refused.json()["code"]) == (503, "capacity_exhausted")
    assert current_classes().busy(WorkClass.answer) == 0
