"""Tests catalogue loading at construction, rechecks, retained snapshots, and singleton wiring."""

from __future__ import annotations

import gc
import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import dfo_data_tools.indexes.origin_catalogue.serving.service as service_module
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import (
    load_catalogue,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    CatalogueArtifactError,
    CatalogueTooLargeError,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    CatalogueUriMissingError,
    get_catalogue_service,
    reset_catalogue_service,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
from dfo_data_tools.platform.runtime.heap import freeze_heap, unfreeze_heap
from tests.data_tools.indexes.origin_catalogue.support import publish_sample


@pytest.fixture(autouse=True)
def _isolated_singleton():
    with service_module.singleton.isolated():
        yield


def _uri(tmp_path: Path) -> str:
    return f"file://{tmp_path / 'catalogue'}"


def test_service_loads_at_construction(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    service = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    assert service.snapshot().build_id == "build-a"
    assert service.snapshot().un_system_enabled


def test_service_raises_at_construction_with_no_build(tmp_path: Path) -> None:
    with pytest.raises(CatalogueArtifactError):
        CatalogueService(artifact_uri=_uri(tmp_path), recheck_seconds=0)


def test_service_refuses_a_first_build_over_budget(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    with pytest.raises(CatalogueTooLargeError):
        CatalogueService(artifact_uri=uri, recheck_seconds=0, max_resident_bytes=1)


def test_service_passes_the_un_setting_to_its_snapshots(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    service = CatalogueService(artifact_uri=uri, recheck_seconds=0, un_system_enabled=False)
    assert not service.snapshot().un_system_enabled


def test_recheck_swaps_to_a_new_build_after_the_interval(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    now = [0.0]
    service = CatalogueService(artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0])
    publish_sample(uri, build_id="build-b")
    now[0] = 5.0
    service.snapshot()
    service.close()
    assert service.snapshot().build_id == "build-a"
    now[0] = 11.0
    service.snapshot()
    service.close()
    assert service.snapshot().build_id == "build-b"


def test_recheck_of_an_unchanged_pointer_does_not_reload(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    loads: list[str] = []

    def loader(u: str) -> CatalogueSnapshot:
        loads.append(u)
        return load_catalogue(u)

    now = [0.0]
    service = CatalogueService(
        artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0], loader=loader
    )
    now[0] = 11.0
    service.snapshot()
    service.close()
    assert len(loads) == 1


def test_failed_reload_keeps_the_last_good_snapshot(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    now = [0.0]
    service = CatalogueService(
        artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0], max_resident_bytes=10**9
    )
    first = service.snapshot()
    publish_sample(uri, build_id="build-b")
    (tmp_path / "catalogue" / FORMAT_ROOT / "versions" / "build-b" / "topics.parquet").unlink()
    now[0] = 11.0
    service.snapshot()
    service.close()
    assert service.snapshot() is first
    with pytest.raises(CatalogueArtifactError):
        service.snapshot_current()
    assert service.snapshot() is first


def test_reload_over_budget_keeps_the_last_good_snapshot(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    build = publish_sample(uri)
    budget = (
        build.manifest.resident_bytes
        + build.manifest.un_mirror.resident_bytes
        + build.manifest.arc_tables.resident_bytes
        + build.manifest.families.resident_bytes
        + build.manifest.walk_pages.resident_bytes
    )
    now = [0.0]
    service = CatalogueService(
        artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0], max_resident_bytes=budget
    )
    publish_sample(uri, build_id="build-b")
    manifest = tmp_path / "catalogue" / FORMAT_ROOT / "versions" / "build-b" / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["resident_bytes"] = budget + 1
    manifest.write_text(json.dumps(payload))
    with pytest.raises(CatalogueTooLargeError):
        service.snapshot_current()
    assert service.snapshot().build_id == "build-a"


def test_snapshot_current_waits_for_a_published_build(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    service = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    publish_sample(uri, build_id="build-b")
    assert service.snapshot_current().build_id == "build-b"
    assert service.snapshot().build_id == "build-b"


def test_refresh_serves_a_due_build_on_return_and_joins_a_load_that_outlasts_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    gate = threading.Event()
    loads: list[str] = []

    def loader(u: str) -> CatalogueSnapshot:
        loads.append(u)
        if len(loads) > 1:
            assert gate.wait(10)
        return load_catalogue(u)

    now = [0.0]
    service = CatalogueService(
        artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0], loader=loader
    )
    publish_sample(uri, build_id="build-b")
    service.refresh(timeout=10)
    assert service.snapshot().build_id == "build-a"

    now[0] = 11.0
    assert service.refresh(timeout=0.01) is False
    assert service.snapshot().build_id == "build-a"
    assert [r.levelname for r in caplog.records if r.name == service_module.__name__] == ["WARNING"]

    with ThreadPoolExecutor(1) as pool:
        joined = pool.submit(service.refresh, timeout=10)
        try:
            # Still waiting while the load is held.
            with pytest.raises(TimeoutError):
                joined.result(0.2)
        finally:
            gate.set()
        assert joined.result(10) is True
    assert service.snapshot().build_id == "build-b"
    assert len(loads) == 2


def test_a_failed_reload_in_refresh_keeps_the_last_good_snapshot(tmp_path: Path) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    now = [0.0]
    service = CatalogueService(artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0])
    first = service.snapshot()
    publish_sample(uri, build_id="build-b")
    (tmp_path / "catalogue" / FORMAT_ROOT / "versions" / "build-b" / "topics.parquet").unlink()
    now[0] = 11.0
    assert service.refresh(timeout=10) is True
    assert service.snapshot() is first


@pytest.mark.parametrize("start", ["snapshot", "refresh"])
def test_a_recheck_whose_thread_cannot_start_is_left_to_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: str
) -> None:
    def no_new_thread(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    uri = _uri(tmp_path)
    publish_sample(uri)
    now = [0.0]
    service = CatalogueService(artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0])
    publish_sample(uri, build_id="build-b")
    now[0] = 11.0

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", no_new_thread)
        if start == "refresh":
            assert service.refresh(timeout=10) is True
        assert service.snapshot().build_id == "build-a"

    service.refresh(timeout=10)
    assert service.snapshot().build_id == "build-b"


@pytest.mark.parametrize(
    ("only_on_refresh", "seconds_after", "build_id"),
    [
        pytest.param(False, 29.0, "build-a", id="inside-the-hold"),
        pytest.param(False, 30.0, "build-b", id="after-the-hold"),
        pytest.param(True, 30.0, "build-a", id="only-on-refresh"),
    ],
)
def test_a_due_snapshot_leaves_the_recheck_to_refresh_until_its_hold_ends(
    tmp_path: Path, only_on_refresh: bool, seconds_after: float, build_id: str
) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    now = [0.0]
    service = CatalogueService(artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0])
    if only_on_refresh:
        service.recheck_only_on_refresh()
    now[0] = 5.0
    service.refresh(timeout=10)
    publish_sample(uri, build_id="build-b")
    now[0] = 5.0 + seconds_after
    service.snapshot()
    service.close()
    assert service.snapshot().build_id == build_id


class _CycledBuild:
    """A loaded build in a reference cycle, as a view or cache it holds may form. A
    `CatalogueSnapshot` has slots and no weak reference, so this stands in for it."""

    def __init__(self, snapshot: CatalogueSnapshot) -> None:
        self.build_id = snapshot.build_id
        self.built_at = snapshot.built_at
        self.probe_cycle = [self]


def _cycled_service(tmp_path: Path, now: list[float]) -> tuple[CatalogueService, str]:
    uri = _uri(tmp_path)
    publish_sample(uri)
    service = CatalogueService(
        artifact_uri=uri,
        recheck_seconds=10,
        clock=lambda: now[0],
        loader=lambda u: _CycledBuild(load_catalogue(u)),  # ty: ignore[invalid-argument-type]
    )
    return service, uri


def test_a_recheck_swap_collects_a_frozen_cycle_holding_the_replaced_build(
    tmp_path: Path,
) -> None:
    """Under a frozen heap (`dfo_data_tools.platform.runtime.heap.freeze_heap`), a reference cycle that holds
    the replaced build is collected by the recheck that swaps it, and the heap is frozen."""
    now = [0.0]
    service, uri = _cycled_service(tmp_path, now)
    replaced = weakref.ref(service.snapshot())
    publish_sample(uri, build_id="build-b")
    freeze_heap()
    try:
        now[0] = 11.0
        service.snapshot()
        service.close()

        assert service.snapshot().build_id == "build-b"
        assert replaced() is None
        # The frozen generation outnumbers the tracked objects the collector walks.
        assert gc.get_freeze_count() > len(gc.get_objects())
    finally:
        unfreeze_heap()


class _CachedEntry:
    """A cache entry in a reference cycle, as a member group or page may form."""

    def __init__(self) -> None:
        self.cycle = self


def test_a_recheck_swap_collects_a_frozen_cache_its_swap_callback_drops(tmp_path: Path) -> None:
    """The refreeze runs after the `on_swap` callbacks, so a cyclic cache entry a callback
    drops is collected rather than frozen again."""
    now = [0.0]
    uri = _uri(tmp_path)
    publish_sample(uri)
    service = CatalogueService(artifact_uri=uri, recheck_seconds=10, clock=lambda: now[0])
    cache = {"entry": _CachedEntry()}
    dropped = weakref.ref(cache["entry"])
    service.on_swap(cache.clear)
    publish_sample(uri, build_id="build-b")
    freeze_heap()
    try:
        now[0] = 11.0
        service.snapshot()
        service.close()

        assert service.snapshot().build_id == "build-b"
        assert dropped() is None
    finally:
        unfreeze_heap()


def test_a_swap_through_snapshot_current_leaves_the_collection_to_the_next_recheck(
    tmp_path: Path,
) -> None:
    """`snapshot_current` runs on a request path, so its swap skips the full collection,
    and the next recheck, whose pointer has not moved, runs it."""
    now = [0.0]
    service, uri = _cycled_service(tmp_path, now)
    replaced = weakref.ref(service.snapshot())
    publish_sample(uri, build_id="build-b")
    freeze_heap()
    try:
        assert service.snapshot_current().build_id == "build-b"
        assert replaced() is not None

        now[0] = 11.0
        service.snapshot()
        service.close()

        assert replaced() is None
    finally:
        unfreeze_heap()


def test_get_catalogue_service_requires_the_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORIGIN_CATALOGUE_URI", raising=False)
    with pytest.raises(CatalogueUriMissingError):
        get_catalogue_service()


def test_get_catalogue_service_reads_its_settings_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = _uri(tmp_path)
    publish_sample(uri)
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", uri)
    monkeypatch.setenv("ORIGIN_CATALOGUE_RECHECK_SECONDS", "0")
    monkeypatch.setenv("ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED", "false")
    service = get_catalogue_service()
    assert get_catalogue_service() is service
    assert not service.snapshot().un_system_enabled
    monkeypatch.setenv("ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES", "1")
    reset_catalogue_service()
    with pytest.raises(CatalogueTooLargeError):
        get_catalogue_service()
