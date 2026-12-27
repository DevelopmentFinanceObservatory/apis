"""Offline fixtures for the Presentation API, backed by assembler fakes and a pinned catalogue."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.class_executor import build_class_executor
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreatePool, offered_creates
from dfo_apis.datasets.serving.reads.move_facts_refill import REFILL_OFFER_JOIN_SECONDS
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.reads.newest_frames import NewestPending
from dfo_data_tools.assembler.catalogue import CatalogueRelease, load_release
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.assembler.testing.frames import (
    build_resolved_frame,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_resolved_frame,
    malaria_ethiopia_rows,
)
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.web.doors import DoorContribution
from tests.spec_kit_bundle import require_catalogue_dir


@pytest.fixture(scope="session")
def catalogue_dir() -> Path:
    """Resolve the catalogue bundle once per test session."""
    return require_catalogue_dir()


@pytest.fixture(scope="session")
def release(catalogue_dir: Path) -> CatalogueRelease:
    """Load the immutable catalogue release shared by tests."""
    return load_release(catalogue_dir=catalogue_dir)


@pytest.fixture
def frame_ref() -> FrameRef:
    return malaria_ethiopia_frame_ref()


@pytest.fixture
def frame_store(frame_ref: FrameRef) -> FakeFrameStore:
    store = FakeFrameStore()
    store.put(resolved_frame=malaria_ethiopia_resolved_frame())
    return store


@pytest.fixture
def revision_store() -> FakeRevisionStore:
    return FakeRevisionStore()


@pytest.fixture
def release_registry(release: CatalogueRelease) -> FakeReleaseRegistry:
    return FakeReleaseRegistry(release=release)


@pytest.fixture
def doors(release_registry: FakeReleaseRegistry) -> tuple[DoorContribution, ...]:
    """The doors whose routes refuse, as `presentation_surface` builds them."""
    from dfo_apis.presentation.doors.components import build_components_door
    from dfo_apis.presentation.doors.frames import build_frames_door
    from dfo_apis.presentation.doors.shares import build_shares_door

    reads = build_class_executor(1, "test-frames-bare", surface="presentation")
    return (
        build_components_door(release_registry=release_registry, bare_reads=reads),
        build_frames_door(bare_reads=reads),
        build_shares_door(release_registry=release_registry),
    )


@pytest.fixture
def door_refusals(doors: tuple[DoorContribution, ...]) -> list[tuple[str, BaseException]]:
    """Each refusal a door declares, with the endpoint whose routes raise it."""
    return [
        (endpoint, exemplar)
        for door in doors
        for endpoint, exemplars in door.endpoint_exemplars.items()
        for exemplar in exemplars
    ]


@pytest.fixture
def app(
    frame_store: FakeFrameStore,
    revision_store: FakeRevisionStore,
    release_registry: FakeReleaseRegistry,
) -> FastAPI:
    surface = presentation_surface(
        frame_store=frame_store, revision_store=revision_store, release_registry=release_registry
    )
    return create_app([surface])


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


BARE_SPEC_ID = "spec_" + "c" * 32
"""A dataset id a bare `frame_ref` names, which `FakeNewestSpecs` resolves by default to the
malaria frame under its own served id."""


class FakeNewestSpecs:
    """`NewestFrames` resolving bare dataset ids: `answer` is the frame every id resolves to, a
    `NewestPending`, or an exception to raise. Records every id asked about."""

    def __init__(self) -> None:
        self.answer: FrameRef | NewestPending | Exception = malaria_ethiopia_frame_ref()
        self.asked: list[str] = []
        self.creates: SlowCreates | None = None

    def newest(self, frame: FrameRef, *, rendering: object) -> FrameRef:
        raise AssertionError("no live share slot is checked here")

    def newest_of_spec(self, spec_id: str) -> FrameRef | NewestPending:
        self.asked.append(spec_id)
        if self.creates is not None:
            self.creates.offer()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class SlowCreates:
    """Offers a task create, as a Spec root read whose file's move facts are unread offers its
    refill queue (`move_facts_refill.offer_served_refills`), to a one-thread pool, recorded
    for the door's join. The create outlasts the read that offered it, so it has run when the
    door answers only if the door joined it."""

    def __init__(self) -> None:
        self.pool = TaskCreatePool(workers=1, capacity=4)
        self.ran = threading.Event()

    def offer(self) -> None:
        def create() -> None:
            time.sleep(REFILL_OFFER_JOIN_SECONDS / 2)
            self.ran.set()

        future = self.pool.offer(create)
        offered = offered_creates()
        assert future is not None
        if offered is not None:
            offered.add(future, timeout=REFILL_OFFER_JOIN_SECONDS)

    def close(self) -> None:
        self.pool.shutdown(ShutdownBudget(total_seconds=1.0))


@pytest.fixture
def slow_creates(newest_specs: FakeNewestSpecs) -> Iterator[SlowCreates]:
    """`SlowCreates` offered by every bare id `newest_specs` resolves."""
    newest_specs.creates = creates = SlowCreates()
    try:
        yield creates
    finally:
        creates.close()


@pytest.fixture
def newest_specs() -> FakeNewestSpecs:
    return FakeNewestSpecs()


@pytest.fixture
def newest_client(
    frame_store: FakeFrameStore,
    revision_store: FakeRevisionStore,
    release_registry: FakeReleaseRegistry,
    newest_specs: FakeNewestSpecs,
) -> Iterator[TestClient]:
    """A client of a surface that resolves bare dataset ids through `newest_specs`."""
    surface = presentation_surface(
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        newest_frames=newest_specs,
    )
    with TestClient(create_app([surface]), raise_server_exceptions=False) as test_client:
        yield test_client


def multi_provenance_frame_ref() -> FrameRef:
    return FrameRef(
        spec_id="spec_" + "a" * 32,
        content_version="cv_" + "b" * 32,
    )


def build_multi_provenance_resolved_frame():
    """Build a frame with two provenance values to trigger the unbound-facet refusal."""
    rows = tuple(malaria_ethiopia_rows())
    extra = dict(rows[0])
    extra["time_period"] = "2025"
    extra["provenance"] = "src_other"
    return build_resolved_frame(
        frame_ref=multi_provenance_frame_ref(),
        role_keys=("recipient",),
        rows=(*rows, extra),
        labels={"country/ETH": "Ethiopia"},
    )
