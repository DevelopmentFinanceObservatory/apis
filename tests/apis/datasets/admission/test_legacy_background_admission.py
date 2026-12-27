"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import contextvars
import threading
import time

import httpx
import pytest

import dfo_apis.datasets.render.reshape as render_module
from dfo_apis.datasets.admission.background_admission import BACKGROUND_HEADER
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from tests.apis.datasets._deps_doubles import (
    closable_ledgers,
    settings_with,
)
from tests.apis.datasets._groupby_doubles import _CSV_BODY as _GROUPBY_CSV_BODY
from tests.apis.datasets._groupby_doubles import _code_index as _groupby_code_index
from tests.apis.datasets._groupby_doubles import _coverage_service as _groupby_coverage_service
from tests.apis.datasets._groupby_doubles import _graph as _groupby_graph
from tests.apis.datasets._groupby_doubles import _spec_id_and_sidecar
from tests.apis.datasets._single_statvar_doubles import _HAPPY_PATH_BODY
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.admission.test_background_admission import (
    _operation_store,
)
from tests.apis.datasets.doors.minting.test_definition_door import _client as _head_client
from tests.apis.datasets.doors.minting.test_mint_concurrency import (
    _BODY,
    _client,
    _coverage_service,
    _default_graph,
    _sdmx_transport,
)
from tests.apis.datasets.serving.operations.test_legacy_operation_submit_door import (
    _client as _operations_client,
)
from tests.apis.datasets.serving.operations.test_legacy_operation_submit_door import (
    _force_mint_over_budget,
)

_BACKGROUND = {BACKGROUND_HEADER: "background"}


@pytest.mark.parametrize(
    ("background", "status"),
    [(True, 503), (False, 200)],
)
def test_a_work_executor_with_no_background_seat_refuses_a_background_mint(background, status):
    """A work executor with no background seat refuses a background mint 503 with the
    background constraint at once, and serves a foreground mint."""
    settings = settings_with(
        DatasetsBuildSettings(mint_timeout_seconds=30),
        update={"work_background_max_concurrency": 0},
    )
    client = _client(graph=_default_graph(), work_max_concurrency=2, settings=settings)
    response = client.post("/api/datasets", json=_BODY, headers=_BACKGROUND if background else None)

    assert response.status_code == status, response.text
    if background:
        problem = response.json()
        assert problem["code"] == "service_unavailable"
        assert problem["constraint_id"] == "mint_background_declined"
        assert problem["retryable"] is True
        assert response.headers["retry-after"] == "1"


def test_a_background_mint_declined_at_the_ledger_is_served_from_the_head_a_foreground_wrote(
    monkeypatch: pytest.MonkeyPatch,
):
    """While the ledger grants nothing, a background mint holds its work seat but cannot
    reserve at once, so it is declined. Once a foreground mint wrote the head, the same
    background mint is answered from the head, which reserves nothing."""
    ledgers = closable_ledgers(monkeypatch)
    version_store = FakeVersionRecordDatasetStore()
    client = _head_client(
        graph=_default_graph(),
        sdmx_transport=_sdmx_transport(),
        coverage=_coverage_service(),
        version_store=version_store,
        head_writer=LiveHeadStore(store=version_store),
        settings=DatasetsBuildSettings(work_max_concurrency=2),
    )
    [ledger] = ledgers

    ledger.closed = True
    declined = client.post("/api/datasets", json=_BODY, headers=_BACKGROUND)
    assert declined.status_code == 503, declined.text
    assert declined.json()["constraint_id"] == "mint_background_declined"

    ledger.closed = False
    foreground = client.post("/api/datasets", json=_BODY)
    assert foreground.status_code == 200, foreground.text

    ledger.closed = True
    served = client.post("/api/datasets", json=_BODY, headers=_BACKGROUND)
    assert served.status_code == 200, served.text
    assert served.json()["trace"]["served_from"] == "head"


def test_an_over_budget_background_mint_records_an_operation_only_with_a_backlog_place_to_spare(
    monkeypatch: pytest.MonkeyPatch,
):
    """With a backlog of one, an over-budget background mint is declined with nothing recorded
    or enqueued. A foreground mint records the operation, and the same background mint then
    joins it under the same operation id."""
    _force_mint_over_budget(monkeypatch)
    task_client = FakeTaskClient()
    client = _operations_client(
        operation_store=_operation_store(backlog_max=1), task_client=task_client
    )

    declined = client.post("/api/datasets", json=_HAPPY_PATH_BODY, headers=_BACKGROUND)
    assert declined.status_code == 503, declined.text
    assert declined.json()["constraint_id"] == "mint_background_declined"
    assert task_client.enqueued == []

    foreground = client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert foreground.status_code == 202, foreground.text
    joined = client.post("/api/datasets", json=_HAPPY_PATH_BODY, headers=_BACKGROUND)
    assert joined.status_code == 202, joined.text
    assert (
        joined.json()["operation"]["operation_id"] == foreground.json()["operation"]["operation_id"]
    )


class _GatedTransport(httpx.MockTransport):
    """Answers `_GROUPBY_CSV_BODY`, counting requests. With `gate`, the first request signals
    `entered` and waits for `gate` before it answers."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.requests = 0
        self.entered = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests += 1
            if gate is not None and not self.entered.is_set():
                self.entered.set()
                assert gate.wait(timeout=10)
            return httpx.Response(
                200,
                text=_GROUPBY_CSV_BODY,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )

        super().__init__(handler)


class _HeldFold:
    """The first groupby collapse, held at its start until `release`, which signals `entered`
    when it reaches the fold."""

    def __init__(self, collapse) -> None:
        self.entered = threading.Event()
        self._gate = threading.Event()
        self._collapse = collapse

    def __call__(self, *args, **kwargs):
        if not self.entered.is_set():
            self.entered.set()
            assert self._gate.wait(timeout=10), "the test never released the held fold"
        return self._collapse(*args, **kwargs)

    def release(self) -> None:
        self._gate.set()


def _groupby_client(transport: _GatedTransport):
    version_store = FakeVersionRecordDatasetStore()
    return _head_client(
        graph=_groupby_graph(),
        sdmx_transport=transport,
        version_store=version_store,
        head_writer=LiveHeadStore(store=version_store),
        code_index=_groupby_code_index(),
        coverage=_groupby_coverage_service(),
    )


def _post_in_thread(client, body: dict, headers: dict | None, into: list) -> threading.Thread:
    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: into.append(client.post("/api/datasets", json=body, headers=headers)),),
    )
    thread.start()
    return thread


@pytest.mark.parametrize(
    ("held_at", "options"),
    [
        pytest.param("fetch", {"bundle": False}, id="during-the-fetch"),
        pytest.param(
            "fold",
            {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
            id="at-the-fold",
        ),
    ],
)
def test_a_foreground_mint_joins_an_admitted_background_mint_with_no_second_fetch(
    monkeypatch: pytest.MonkeyPatch, held_at, options
):
    """An admitted background mint is held during its SDMX fetch, or after it at its groupby
    fold. A foreground mint of the same subject arrives, joins its rebuild and is served the
    version it records, with the SDMX requests of one mint. The rebuild's turn ends once the head advances, and the two then
    ask for one rendering: the one that asks first renders it, and a background mint that
    asks second is declined, since the render it would wait on warms the rendering."""
    spec_id, sidecar = _spec_id_and_sidecar()
    body = {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
        "options": options,
    }
    alone = _GatedTransport()
    alone_response = _groupby_client(alone).post("/api/datasets", json=body)
    assert alone_response.status_code == 200, alone_response.text

    gate = threading.Event()
    transport = _GatedTransport(gate if held_at == "fetch" else None)
    fold = _HeldFold(render_module.reshape_groupby_collapse)
    monkeypatch.setattr(render_module, "reshape_groupby_collapse", fold)
    client = _groupby_client(transport)
    background: list = []
    foreground: list = []

    background_thread = _post_in_thread(client, body, _BACKGROUND, background)
    held = transport.entered if held_at == "fetch" else fold.entered
    assert held.wait(timeout=10), "the background mint never reached the point it is held at"
    foreground_thread = _post_in_thread(client, body, None, foreground)
    # Long enough for the foreground mint to reach the rebuild it joins.
    time.sleep(0.3)
    gate.set()
    fold.release()
    background_thread.join(timeout=10)
    foreground_thread.join(timeout=10)

    assert foreground[0].status_code == 200, foreground[0].text
    assert transport.requests == alone.requests
    assert foreground[0].json()["content_version"] == alone_response.json()["content_version"]
    if background[0].status_code == 200:
        assert background[0].json()["content_version"] == alone_response.json()["content_version"]
    else:
        assert background[0].status_code == 503, background[0].text
        assert background[0].json()["constraint_id"] == "mint_background_declined"
