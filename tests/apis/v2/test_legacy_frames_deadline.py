"""A `/v2` component read of a saved legacy card (`component_render.open_legacy_frames`) borrows
each connection within the request's time left, through the saved-card store and the shared
version and spec readers."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads import live as live_module
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import read_servable_version
from dfo_apis.v2 import component_render, components
from dfo_data_tools.assembler.core.ports import FrameRef

_TIMEOUT_S = 5.0
"""Below each store's borrow timeout, and long enough that a busy machine does not end the read. No
test waits for it, since an exhausted pool refuses at once."""

_FRAME = FrameRef(spec_id="spec_" + "a" * 64, content_version="cv_" + "b" * 32)
_DATASETS_ENV = {
    "DATASETS_GRAPH_BASE_URL": "https://mixer/core/api",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.example.org",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned",
}
_CARD = SimpleNamespace(editing_state={"legacy_component_id": "cmp_x", "legacy_revision": 1})


class _ExhaustedSource:
    """Record each borrow timeout and refuse the borrow, as an exhausted pool does."""

    connect_timeout = 30.0

    def __init__(self) -> None:
        self.borrow_timeouts: list[float | None] = []

    @contextmanager
    def borrow(self, *, timeout: float | None = 30.0) -> Generator[Any]:
        self.borrow_timeouts.append(timeout)
        raise PoolTimeoutError("no connection")
        yield


@pytest.fixture
def datasets_pool(monkeypatch) -> _ExhaustedSource:
    for name, value in _DATASETS_ENV.items():
        monkeypatch.setenv(name, value)
    source = _ExhaustedSource()
    monkeypatch.setattr(live_module, "dataset_shared_pool", lambda: source)
    monkeypatch.setattr(
        live_module, "build_graph_client", lambda **_: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        live_module,
        "LiveArtifactStore",
        lambda **_: SimpleNamespace(named_copies=lambda **_: None, named_objects=lambda _: None),
    )
    monkeypatch.setattr(components, "PRESENTATION_COMPONENTS_TIMEOUT_SECONDS", _TIMEOUT_S)
    return source


@pytest.fixture
def readers(monkeypatch) -> dict[str, list[Any]]:
    """The version and spec readers each frame store is built with, by class name."""
    built: dict[str, list[Any]] = {}
    for name in ("LiveSnapshotReader", "LiveSpecReader"):
        real = getattr(live_module, name)

        def spy(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            reader = _real(*args, **kwargs)
            built.setdefault(_name, []).append(reader)
            return reader

        monkeypatch.setattr(live_module, name, spy)
    return built


def _within_the_read(read) -> None:
    """Run `read` as a `/v2` component read runs (`components.run_read`)."""

    def call() -> None:
        with pytest.raises(Exception):  # noqa: B017 - each read fails on the exhausted pool
            read()

    asyncio.run(components.run_read(call))


def _assert_within_the_request(timeouts: list[float | None]) -> None:
    assert timeouts
    assert all(timeout is not None and timeout <= _TIMEOUT_S for timeout in timeouts), timeouts


def test_a_saved_card_read_borrows_within_the_request(datasets_pool):
    presentation = _ExhaustedSource()
    frames, _ = component_render.open_legacy_frames(
        presentation=LiveDatasetStore(connections=presentation, borrow_timeout=12.5)
    )

    _within_the_read(lambda: frames.rows(_CARD, _FRAME))

    _assert_within_the_request(presentation.borrow_timeouts)


def test_a_settings_error_builds_no_frame_store(datasets_pool, monkeypatch):
    built: list[object] = []
    monkeypatch.setattr(live_module, "build_live_frame_store", lambda **kw: built.append(kw))

    def refuse() -> None:
        raise ValueError("presentation settings")

    monkeypatch.setattr(PresentationSettings, "from_env", refuse)

    with pytest.raises(ValueError, match="presentation settings"):
        component_render.open_legacy_frames(
            presentation=LiveDatasetStore(connections=_ExhaustedSource())
        )

    assert built == []


def test_a_version_read_borrows_within_the_request(datasets_pool, readers):
    component_render.open_legacy_frames(
        presentation=LiveDatasetStore(connections=_ExhaustedSource())
    )
    [snapshots] = readers["LiveSnapshotReader"]

    _within_the_read(
        lambda: read_servable_version(
            snapshots,
            subject_id=_FRAME.spec_id,
            content_version=_FRAME.content_version,
            now=utc_now(),
        )
    )

    _assert_within_the_request(datasets_pool.borrow_timeouts)


def test_a_spec_read_borrows_within_the_request(datasets_pool, readers):
    component_render.open_legacy_frames(
        presentation=LiveDatasetStore(connections=_ExhaustedSource())
    )
    [reader] = readers["LiveSpecReader"]

    _within_the_read(lambda: served_subject_ids(_FRAME.spec_id, spec_reader=reader))

    _assert_within_the_request(datasets_pool.borrow_timeouts)


def test_a_read_outside_a_request_keeps_the_configured_borrow_timeout(datasets_pool):
    """The same frame store read with no request deadline bound, as a maintenance job reads it."""
    from dfo_apis.stores.database.bounds import BORROW_TIMEOUT_SECONDS

    live = live_module.build_live_frame_store(
        settings=PresentationSettings.from_env(), allowances=None
    )

    with pytest.raises(Exception):  # noqa: B017 - the read fails on the exhausted pool
        read_servable_version(
            live.snapshot_reader,
            subject_id=_FRAME.spec_id,
            content_version=_FRAME.content_version,
            now=utc_now(),
        )

    assert datasets_pool.borrow_timeouts == [BORROW_TIMEOUT_SECONDS]
