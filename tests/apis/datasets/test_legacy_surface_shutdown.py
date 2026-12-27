"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.runtime.shutdown import SHUTDOWN_BUDGET_SECONDS
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.wire.records.versions import NullHeadWriter, NullVersionRecordWriter
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import provider
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets._app_factories import offline_allowances, offline_recipe_stores
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._identity_builders import pinned_identity, register_body
from tests.apis.datasets._reference_doubles import BlockingFakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    _store_and_locate,
    _version,
)
from tests.apis.datasets._store_fault_doubles import BlockingFakeDatasetStore
from tests.apis.datasets.support.fixtures import wire_definition_for
from tests.apis.datasets.test_surface_shutdown import (
    _build_fully_live_app,
    _reset_provider_singleton,  # noqa: F401 (fixture)
)

_PRINCIPAL = "first-party-key"


def test_the_surface_releases_its_one_pool_borrow_after_a_register_in_flight_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A register worker holds a pool connection while the lifespan shuts down. The pool closes
    once, after the worker's connection returns."""
    app = _build_fully_live_app(monkeypatch)
    worker_done: list[float] = []
    close_calls: list[tuple[ConnectionPool, float]] = []
    original_close_all = ConnectionPool.close_all

    def _spy_close_all(self: ConnectionPool) -> None:
        close_calls.append((self, time.monotonic()))
        original_close_all(self)

    monkeypatch.setattr(ConnectionPool, "close_all", _spy_close_all)
    worker_entered = threading.Event()

    def _register_worker(pool: ConnectionPool) -> None:
        with pool.borrow():
            worker_entered.set()
            time.sleep(0.2)
        worker_done.append(time.monotonic())

    with TestClient(app):
        pool = provider.pool
        assert pool is not None
        worker = threading.Thread(target=_register_worker, args=(pool,))
        worker.start()
        assert worker_entered.wait(timeout=5.0), "worker never borrowed its connection"
        worker.join(timeout=5.0)

    assert [closed for closed, _at in close_calls] == [pool]
    assert worker_done and close_calls[0][1] >= worker_done[0]


def test_composed_surface_shutdown_fits_the_shared_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two blocked calls on the read executor. Teardown must stay under twice the shared budget.

    The 2x allowance tolerates slow CI while distinguishing a budget per drain."""
    blocking_store = BlockingFakeDatasetStore()
    blocking_writer = BlockingFakeArtifactReferenceWriter()
    artifact_store = FakeArtifactStore()
    # Pinned tier skips retention expiry, so the reference write can block in flight.
    location = _store_and_locate(artifact_store, b"shutdown-budget-data", tier=Tier.pinned)
    snapshot_reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )
    app = create_app(
        [
            datasets_surface(
                registry=LiveSpecRegistry(store=blocking_store),
                spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
                graph=object(),
                sdmx=object(),
                artifact_store=artifact_store,
                snapshot_reader=snapshot_reader,
                reference_writer=blocking_writer,
                version_writer=NullVersionRecordWriter(),
                pin_allowed_principals=frozenset({_PRINCIPAL}),
                head_writer=NullHeadWriter(),
                operation_store=NullOperationStore(),
                task_client=FakeTaskClient(),
                allowances=offline_allowances(),
                **offline_recipe_stores(),
            )
        ]
    )

    identity = pinned_identity()
    spec_id = recompute_identity(identity).spec_id
    register_json = register_body(
        definition=wire_definition_for(spec_id=spec_id, identity=identity)
    )

    async def scenario() -> float:
        """The surface's lifespan and both requests on one event loop, as a server runs them.
        A `TestClient` serves requests sent from other threads through the portal its `with`
        block stops on exit, and a response that arrives after the stop is never read: its
        app task waits forever on the zero-buffer body stream and the portal's thread never
        joins. Here the shutdown runs with both calls in flight and each request is awaited
        after it."""
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                register = asyncio.create_task(
                    client.post("/api/datasets/register", json=register_json)
                )
                assert await asyncio.to_thread(blocking_store.entered.wait, 5.0), (
                    "the register call never reached the blocking store"
                )
                pin = asyncio.create_task(
                    client.post(
                        "/api/datasets/spec_a/cv1/pin",
                        json={"schema_version": 1, "artifact_digest": location.artifact_digest},
                        headers={"x-dfo-principal": _PRINCIPAL},
                    )
                )
                assert await asyncio.to_thread(blocking_writer.entered.wait, 5.0), (
                    "the pin call never reached the blocking reference writer"
                )
                shutdown_start = time.monotonic()
            elapsed = time.monotonic() - shutdown_start
            blocking_store.release.set()
            blocking_writer.release.set()
            await asyncio.gather(register, pin)
        return elapsed

    elapsed = asyncio.run(scenario())

    assert elapsed < 2 * SHUTDOWN_BUDGET_SECONDS, (
        f"composed teardown took {elapsed:.1f}s -- expected it to fit inside "
        f"roughly one shared {SHUTDOWN_BUDGET_SECONDS:.1f}s budget, not one per door"
    )
