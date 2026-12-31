"""Pins `ReleaseService`: load at start, a request-triggered recheck, the swap
inside its guards, one release per request across a swap, file cleanup after
the last holder, the memory of a refused release, the events a recheck and a swap log,
the serving views and origin view built as a release opens, the process service, the
Datasets surface and worker wiring, and the Graph, Presentation and Search surfaces'
binding under it."""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import gc
import gzip
import json
import logging
import os
import tempfile
import threading
import time
import types
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

import dfo_data_tools.release.serving.service as service_module
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.doors.worker import app as worker_app
from dfo_apis.datasets.doors.worker.app import RUN_ROUTE_PATH, build_worker_app
from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier
from dfo_apis.datasets.execution.deps import DepsOverrides, open_deps
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.versions.manifests.manifest import code_index_stamp_entry
from dfo_apis.graph.app import graph_surface
from dfo_apis.presentation.app import presentation_surface
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release, current_release
from dfo_data_tools.indexes.code_index.model.composites import (
    PopulationCheck,
    UnclassifiedDestinations,
    population_check,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.publication.uri import write_uri_bytes
from dfo_data_tools.platform.runtime.heap import FREEZE_HEAP_ENV, freeze_heap, unfreeze_heap
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.release.format import (
    LoadedRelease,
    Manifest,
    Pointer,
    ReleaseFormatError,
    manifest_uri,
    open_release,
    pointer_uri,
)
from dfo_data_tools.release.serving.origin import ReleaseOrigin, release_origin
from dfo_data_tools.release.serving.service import (
    LocalFiles,
    Release,
    ReleaseLoader,
    ReleaseService,
    ReleaseUriMissingError,
    get_release_service,
)
from dfo_data_tools.release.serving.views import ViewBuild, ViewRefused
from search.engine.app import search_documents, search_surface
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets.doors.worker.test_worker_app import _complete_run, _submit, _task_body
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.release.support import (
    build_test_release,
    build_view_release,
    sample_tables,
    view_release_parts,
)
from tests.data_tools.release.test_format import publish_file

_RECHECK = 60.0


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _unkeyed(build: Callable[[], object]) -> Callable[[LoadedRelease], ViewBuild[object]]:
    """An `origin_view_build` stand-in whose view `build` gives, keyed on nothing, so every
    release builds it."""
    return lambda _loaded: ViewBuild(build=build, arguments={}, key=None)


@pytest.fixture
def _views_stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Placeholder views and origin view for releases built from `sample_tables`, which hold no
    view parts. The load, swap and cleanup tests read neither, and a real build costs about a
    second per release."""
    monkeypatch.setattr(service_module, "build_release_views", lambda _loaded, **_: object())
    monkeypatch.setattr(service_module, "origin_view_build", _unkeyed(object))


@pytest.fixture
def root(tmp_path: Path) -> str:
    return (tmp_path / "releases").as_uri()


@pytest.fixture
def local_dir(tmp_path: Path) -> Path:
    return tmp_path / "local"


def _other_tables() -> dict[str, pa.Table]:
    """`sample_tables` with different `nodes`, so the release shares every part but one."""
    tables = sample_tables()
    nodes = tables["nodes"]
    tables["nodes"] = nodes.set_column(
        nodes.schema.get_field_index("name"), "name", pa.array([f"Other {n}" for n in range(10)])
    )
    return tables


def _service(
    root: str, local_dir: Path, *, clock: _Clock, loader: ReleaseLoader = open_release
) -> ReleaseService:
    return ReleaseService(
        uri=root, local_dir=local_dir, recheck_seconds=_RECHECK, clock=clock, loader=loader
    )


def _prepare_pack(release: object) -> None:
    """A `before_serve` callback with a stable qualified name."""


def test_repeated_before_serve_callback_names_get_an_index_suffix():
    first, second = (lambda release: None), (lambda release: None)

    names = service_module.callback_names([first, second, _prepare_pack])

    assert names[1] == f"{names[0]}#2"
    assert names[2] == f"{_prepare_pack.__module__}.{_prepare_pack.__qualname__}"


def _recheck(service: ReleaseService, clock: _Clock) -> Release:
    """Moves the clock past the interval, runs the recheck it starts, and
    returns the release served after it."""
    clock.now += _RECHECK
    service.snapshot()
    service.close()
    return service.snapshot()


def _point(root: str, release_id: str, *, epoch: int, hold: str | None = None) -> None:
    """Writes the release pointer naming `release_id` with storage epoch `epoch`, the
    modification time a local pointer gives as its generation."""
    uri = pointer_uri(root)
    write_uri_bytes(uri, Pointer(release_id=release_id, hold=hold).to_json())
    path = Path(uri.removeprefix("file://"))
    os.utime(path, ns=(epoch, epoch))


class _CachedEntry:
    """A cache entry in a reference cycle, as a member group or page may form."""

    def __init__(self) -> None:
        self.cycle = self


def _heap_frozen() -> bool:
    """Whether the heap is frozen: the frozen generation outnumbers the tracked objects the
    collector still walks. A collection moves immortal objects into the frozen generation on
    Python 3.12, so a count above zero does not tell."""
    return gc.get_freeze_count() > len(gc.get_objects())


def _files(manifest: Manifest) -> set[str]:
    return {ref.file_name for ref in manifest.parts}


@contextmanager
def _collector_off() -> Iterator[None]:
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _events(caplog: pytest.LogCaptureFixture, event: str) -> list[dict[str, object]]:
    """The JSON fields of each `event` line the service logged."""
    return [
        fields
        for record in caplog.records
        if (fields := getattr(record, "json_fields", {})).get("event") == event
    ]


def _catalogue_service() -> CatalogueService:
    return CatalogueService(
        artifact_uri="fake://origin-catalogue",
        recheck_seconds=0,
        loader=lambda _uri: FakeCatalogue(build_id="fake-catalogue"),
    )


@pytest.mark.usefixtures("_views_stubbed")
class TestService:
    def test_construction_serves_the_published_release_with_its_parts_mapped(
        self, root: str, local_dir: Path
    ):
        manifest = build_test_release(root, tables=sample_tables())

        release = _service(root, local_dir, clock=_Clock()).snapshot()

        assert release.release_id == manifest.release_id
        assert set(release.loaded.tables) == {"series", "facets", "edges", "nodes", "imports"}
        assert {path.name for path in local_dir.iterdir()} == _files(manifest)

    def test_construction_refuses_when_nothing_is_published(self, root: str, local_dir: Path):
        with pytest.raises(FileNotFoundError):
            _service(root, local_dir, clock=_Clock())

    def test_the_pointer_is_rechecked_only_once_the_interval_has_passed(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())

        clock.now += _RECHECK - 1
        service.snapshot()
        service.close()
        assert service.snapshot().release_id == first.release_id

        assert _recheck(service, clock).release_id == second.release_id

    def test_each_release_carries_the_activation_of_the_pointer_that_named_it(
        self, root: str, local_dir: Path, tmp_path: Path
    ):
        """Releases A then B, then `hold set A`: the pointer's storage epoch rises on each move,
        so A served again after the hold has a higher activation than B, though it read the
        graph earlier. A replica that served A from before B and missed both moves serves the
        same mapped A under the hold's activation after its recheck, and a release a request
        bound before keeps the activation it was bound with."""
        a = build_test_release(root, tables=sample_tables())
        _point(root, a.release_id, epoch=1_000)
        clock, lagging_clock = _Clock(), _Clock()
        service = _service(root, local_dir, clock=clock)
        lagging = _service(root, tmp_path / "lagging", clock=lagging_clock)
        bound_on_lagging = lagging.snapshot()
        b = build_test_release(root, tables=_other_tables())
        _point(root, b.release_id, epoch=2_000)
        on_b = _recheck(service, clock)
        _point(root, a.release_id, hold=a.release_id, epoch=3_000)
        held = _recheck(service, clock)
        reactivated = _recheck(lagging, lagging_clock)

        assert [(r.release_id, r.activation) for r in (on_b, held, reactivated)] == [
            (b.release_id, 2_000),
            (a.release_id, 3_000),
            (a.release_id, 3_000),
        ]
        assert bound_on_lagging.activation == 1_000
        assert reactivated.loaded is bound_on_lagging.loaded
        assert bound_on_lagging.served and reactivated.served
        assert not on_b.served

    def test_a_failed_recheck_keeps_the_served_release(self, root: str, local_dir: Path):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        calls: list[str | None] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            calls.append(release_id)
            if len(calls) > 1:
                raise OSError("bucket unreachable")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == first.release_id
        assert calls == [first.release_id, second.release_id]

    def test_a_swap_loads_then_flips_inside_every_registered_guard_then_calls_back(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        events: list[str] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            events.append("load")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        events.clear()

        @contextmanager
        def guard() -> Iterator[None]:
            events.append(f"enter serving {service._served.release.release_id[:6]}")
            yield
            events.append(f"exit serving {service._served.release.release_id[:6]}")

        unregister = service.register_swap_guard(guard)
        service.on_swap(lambda release: events.append(f"swapped to {release.release_id[:6]}"))
        service.before_serve(
            lambda release: events.append(
                f"prepare {release.release_id[:6]} serving {service._served.release.release_id[:6]}"
            )
        )
        second = build_test_release(root, tables=_other_tables())

        _recheck(service, clock)

        assert events == [
            "load",
            f"enter serving {first.release_id[:6]}",
            f"prepare {second.release_id[:6]} serving {first.release_id[:6]}",
            f"exit serving {second.release_id[:6]}",
            f"swapped to {second.release_id[:6]}",
        ]

        unregister()
        events.clear()
        third = build_test_release(root, tables=sample_tables(), dc_serving_revision="third")
        _recheck(service, clock)
        assert events == [
            "load",
            f"prepare {third.release_id[:6]} serving {second.release_id[:6]}",
            f"swapped to {third.release_id[:6]}",
        ]

    def test_a_preparer_that_raises_keeps_the_served_release_until_it_succeeds(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        failures = [RuntimeError("pack build failed")]

        def prepare(release: object) -> None:
            if failures:
                raise failures.pop()

        service.before_serve(prepare)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == first.release_id
        assert _recheck(service, clock).release_id == second.release_id

    def test_the_guard_is_free_while_the_new_release_loads(self, root: str, local_dir: Path):
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        guard_lock = threading.Lock()
        held_during_load: list[bool] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            held_during_load.append(guard_lock.locked())
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        service.register_swap_guard(lambda: guard_lock)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == second.release_id
        assert held_during_load == [False, False]

    def test_a_request_reads_one_release_across_a_swap(self, root: str, local_dir: Path):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())

        with bound_release(service.snapshot()):
            before = current_release()
            assert _recheck(service, clock).release_id == second.release_id
            after = current_release()

        assert before is after
        assert after.release_id == first.release_id

    @pytest.mark.unbound_release
    def test_unbound_current_release_raises(self):
        with pytest.raises(ReleaseNotBound):
            current_release()

    def test_a_replaced_release_unlinks_its_own_files_once_its_last_holder_drops_it(
        self, root: str, local_dir: Path
    ):
        """With the collector off, so the release dies by its reference count and no cycle
        keeps it until a collection."""
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())
        held = service.snapshot()
        replaced = weakref.ref(held)

        with _collector_off():
            _recheck(service, clock)
            on_disk = {path.name for path in local_dir.iterdir()}
            assert on_disk == _files(first) | _files(second)

            del held
            assert replaced() is None
            assert {path.name for path in local_dir.iterdir()} == _files(second)
        assert _files(first) - _files(second)

    def test_memory_is_handed_back_after_the_first_load_and_each_swap(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        handed_back: list[str] = []
        monkeypatch.setattr(
            service_module,
            "return_freed_memory",
            lambda: handed_back.append(threading.current_thread().name),
        )
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        assert handed_back == [threading.current_thread().name]

        _recheck(service, clock)
        assert len(handed_back) == 1

        build_test_release(root, tables=_other_tables())
        _recheck(service, clock)
        assert handed_back[1:] == ["graph-release-recheck"]

    def test_the_replaced_release_is_unreachable_when_memory_is_handed_back(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """With the collector off, nothing the swap keeps (`ViewReuse` included) holds the
        replaced release once the reuse decisions finish."""
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        replaced = weakref.ref(service.snapshot())
        alive_at_trim: list[bool] = []
        monkeypatch.setattr(
            service_module,
            "return_freed_memory",
            lambda: alive_at_trim.append(replaced() is not None),
        )
        build_test_release(root, tables=_other_tables())

        with _collector_off():
            _recheck(service, clock)

        assert alive_at_trim == [False]

    def test_a_swap_collects_a_frozen_cycle_holding_the_replaced_release(
        self, root: str, local_dir: Path
    ):
        """Under a frozen heap (`dfo_data_tools.platform.runtime.heap.freeze_heap`), a reference cycle that
        holds the replaced release is collected by its swap, and the new heap is frozen."""
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        served = service.snapshot()
        # A cycle through the release, as a view or cache it holds may form.
        object.__setattr__(served, "probe_cycle", [served])
        replaced = weakref.ref(served)
        del served
        build_test_release(root, tables=_other_tables())
        freeze_heap()
        try:
            _recheck(service, clock)

            assert replaced() is None
            assert _heap_frozen()
        finally:
            unfreeze_heap()

    def test_the_recheck_after_a_swap_frees_a_release_a_request_held_through_it(
        self, root: str, local_dir: Path
    ):
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        held = service.snapshot()
        object.__setattr__(held, "probe_cycle", [held])
        replaced = weakref.ref(held)
        build_test_release(root, tables=_other_tables())
        freeze_heap()
        try:
            _recheck(service, clock)
            del held
            gc.collect()
            frozen = replaced() is not None
            _recheck(service, clock)

            assert frozen
            assert replaced() is None
        finally:
            unfreeze_heap()

    def test_a_swap_collects_a_frozen_cache_its_swap_callback_drops(
        self, root: str, local_dir: Path
    ):
        """The refreeze runs after the `on_swap` callbacks, as the member enumerator's drop
        of its groups, so a cyclic entry a callback drops is collected rather than frozen
        again."""
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        cache = {"entry": _CachedEntry()}
        dropped = weakref.ref(cache["entry"])
        service.on_swap(lambda _release: cache.clear())
        build_test_release(root, tables=_other_tables())
        freeze_heap()
        try:
            _recheck(service, clock)

            assert dropped() is None
        finally:
            unfreeze_heap()

    def test_a_platform_app_serves_across_a_swap_and_refreezes_without_the_old_release(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """With the startup freeze on, a request starts the recheck that swaps the release.
        The replaced release, frozen at startup and in a reference cycle, is collected, and
        the heap is frozen again after the swap."""
        monkeypatch.setenv(FREEZE_HEAP_ENV, "true")
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        router = APIRouter()

        @router.get("/api/probe/release")
        def served() -> dict[str, str]:
            return {"release_id": service.snapshot().release_id}

        app = create_app(
            [
                Surface(
                    name="probe",
                    prefix="/api/probe",
                    router=router,
                    capability_version="v1",
                    codes={},
                )
            ]
        )
        with TestClient(app) as client:
            first = service.snapshot()
            assert client.get("/api/probe/release").json() == {"release_id": first.release_id}
            # A cycle through the release, as a view or cache it holds may form.
            object.__setattr__(first, "probe_cycle", [first])
            replaced = weakref.ref(first)
            del first
            second = build_test_release(root, tables=_other_tables())

            clock.now += _RECHECK
            assert client.get("/api/probe/release").status_code == 200
            service.close()
            assert client.get("/api/probe/release").json() == {"release_id": second.release_id}

            assert replaced() is None
            assert _heap_frozen()

    def test_a_release_never_unlinks_the_file_of_a_part_its_loader_skipped(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        unknown = publish_file(root, pa.table({"future_column": [7]}), name="future")
        with_unknown = dataclasses.replace(first, parts=(*first.parts, unknown))
        write_uri_bytes(manifest_uri(root, with_unknown.release_id), with_unknown.to_json())
        write_uri_bytes(pointer_uri(root), Pointer(with_unknown.release_id).to_json())
        local_dir.mkdir()
        (local_dir / unknown.file_name).write_bytes(b"another owner's file")
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        assert unknown.file_name not in service.snapshot().loaded.file_names
        second = build_test_release(root, tables=_other_tables())

        _recheck(service, clock)
        gc.collect()

        on_disk = {path.name for path in local_dir.iterdir()}
        assert on_disk == _files(second) | {unknown.file_name}

    def test_a_failed_load_unlinks_what_it_downloaded(self, root: str, local_dir: Path):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()

        def failing_after_download(
            root_uri: str, *, local_dir: Path, release_id: str | None = None
        ):
            loaded = open_release(root_uri, local_dir=local_dir, release_id=release_id)
            if release_id != first.release_id:
                raise OSError("refused after the download")
            return loaded

        service = _service(root, local_dir, clock=clock, loader=failing_after_download)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == first.release_id
        assert _files(second) - _files(first)
        assert {path.name for path in local_dir.iterdir()} == _files(first)

    def test_a_drop_during_a_load_unlinks_only_what_the_load_did_not_take_up(self, tmp_path: Path):
        files = LocalFiles(tmp_path)
        for name in ("shared", "old"):
            (tmp_path / name).write_bytes(b"part")
        files.hold(["shared", "old"])

        with files.loading():
            files.drop(["shared", "old"])
            assert {path.name for path in tmp_path.iterdir()} == {"shared", "old"}
            files.hold(["shared"])

        assert {path.name for path in tmp_path.iterdir()} == {"shared"}


def _no_new_thread(_thread: threading.Thread) -> None:
    raise RuntimeError("can't start new thread")


class _GatedLoader:
    """Opens releases as `open_release` does, holding each load after the first until `gate`
    is set."""

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.loading = threading.Event()
        self.loads = 0

    def __call__(
        self, root_uri: str, *, local_dir: Path, release_id: str | None = None
    ) -> LoadedRelease:
        self.loads += 1
        if self.loads > 1:
            self.loading.set()
            assert self.gate.wait(10)
        return open_release(root_uri, local_dir=local_dir, release_id=release_id)


@pytest.mark.usefixtures("_views_stubbed")
class TestRefresh:
    def test_a_due_swap_is_served_when_refresh_returns_and_not_before_it_is_due(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())

        service.refresh(timeout=10)
        assert service.snapshot().release_id == first.release_id

        clock.now += _RECHECK
        service.refresh(timeout=10)
        assert service.snapshot().release_id == second.release_id

    def test_a_timed_out_refresh_leaves_the_load_for_the_next_caller_to_join(
        self, root: str, local_dir: Path, caplog: pytest.LogCaptureFixture
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        loader = _GatedLoader()
        service = _service(root, local_dir, clock=clock, loader=loader)
        second = build_test_release(root, tables=_other_tables())
        clock.now += _RECHECK

        assert service.refresh(timeout=0.01) is False
        assert service.snapshot().release_id == first.release_id
        (timed_out,) = _events(caplog, "graph_release_refresh_timed_out")
        assert timed_out["waited_seconds"] == 0.01
        assert loader.loading.wait(10)

        with ThreadPoolExecutor(1) as pool:
            joined = pool.submit(service.refresh, timeout=10)
            try:
                # Still waiting while the load is held.
                with pytest.raises(TimeoutError):
                    joined.result(0.2)
            finally:
                loader.gate.set()
            assert joined.result(10) is True

        assert service.snapshot().release_id == second.release_id
        assert loader.loads == 2

    def test_a_failed_load_keeps_the_served_release_and_does_not_raise(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            if release_id != first.release_id:
                raise OSError("bucket unreachable")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        build_test_release(root, tables=_other_tables())
        clock.now += _RECHECK

        assert service.refresh(timeout=10) is True

        assert service.snapshot().release_id == first.release_id

    @pytest.mark.parametrize("start", ["snapshot", "refresh"])
    def test_a_recheck_whose_thread_cannot_start_is_left_to_the_next_call(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch, start: str
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())
        clock.now += _RECHECK

        with monkeypatch.context() as patched:
            patched.setattr(threading.Thread, "start", _no_new_thread)
            if start == "refresh":
                assert service.refresh(timeout=10) is True
            assert service.snapshot().release_id == first.release_id

        service.refresh(timeout=10)
        assert service.snapshot().release_id == second.release_id

    @pytest.mark.parametrize(
        ("only_on_refresh", "intervals_after", "swaps"),
        [
            pytest.param(False, 2, False, id="inside-the-hold"),
            pytest.param(False, 3, True, id="after-the-hold"),
            pytest.param(True, 3, False, id="only-on-refresh"),
        ],
    )
    def test_a_due_snapshot_leaves_the_recheck_to_refresh_until_its_hold_ends(
        self, root: str, local_dir: Path, only_on_refresh: bool, intervals_after: int, swaps: bool
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        if only_on_refresh:
            service.recheck_only_on_refresh()
        clock.now += _RECHECK / 2
        service.refresh(timeout=10)
        second = build_test_release(root, tables=_other_tables())

        clock.now += _RECHECK * (intervals_after - 1)
        served = _recheck(service, clock)

        assert served.release_id == (second if swaps else first).release_id

    def test_a_refresh_still_waiting_holds_the_recheck_however_long_it_has_run(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        build_test_release(root, tables=_other_tables())

        with service.hold_rechecks():
            clock.now += _RECHECK * 10
            assert _recheck(service, clock).release_id == first.release_id
        # The hold counts from the end of the wait.
        assert _recheck(service, clock).release_id == first.release_id


@pytest.mark.usefixtures("_views_stubbed")
class TestRefusal:
    @pytest.fixture(autouse=True)
    def _events_captured(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO, logger=service_module.__name__)

    @pytest.mark.parametrize("refusal", ["format", "views"])
    def test_a_refused_release_is_not_loaded_again_while_the_pointer_names_it(
        self,
        root: str,
        local_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        refusal: str,
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        refused: set[str] = set()
        loads: list[str | None] = []
        guard_entries: list[str] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            loads.append(release_id)
            if refusal == "format" and release_id in refused:
                raise ReleaseFormatError("part 'nodes' downloaded with SHA-256 0, manifest says 1")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        def build_views(loaded, **_) -> object:
            if loaded.manifest.release_id in refused:
                raise ViewRefused("the coverage view does not build")
            return object()

        @contextmanager
        def guard() -> Iterator[None]:
            guard_entries.append("enter")
            yield

        monkeypatch.setattr(service_module, "build_release_views", build_views)
        service = _service(root, local_dir, clock=clock, loader=loader)
        service.register_swap_guard(guard)
        second = build_test_release(root, tables=_other_tables())
        refused.add(second.release_id)

        for _ in range(3):
            assert _recheck(service, clock).release_id == first.release_id

        assert loads == [first.release_id, second.release_id]
        assert guard_entries == ([] if refusal == "format" else ["enter"])
        expected_type = "ReleaseFormatError" if refusal == "format" else "ViewRefused"
        [refused_line] = _events(caplog, "graph_release_refused")
        assert refused_line["release_id"] == second.release_id
        assert refused_line["exception_type"] == expected_type
        assert refused_line["reason"]
        failures = _events(caplog, "graph_release_recheck_failed")
        assert [
            (f["pointer_release_id"], f["exception_type"], f["deterministic"], f["skipped"])
            for f in failures
        ] == [(second.release_id, expected_type, True, skipped) for skipped in (False, True, True)]
        assert {f["served_release_id"] for f in failures} == {first.release_id}

        third = build_test_release(root, tables=sample_tables(), dc_serving_revision="third")
        assert _recheck(service, clock).release_id == third.release_id
        assert loads[-1] == third.release_id

    def test_a_transient_failure_is_loaded_again_at_the_next_recheck(
        self, root: str, local_dir: Path, caplog: pytest.LogCaptureFixture
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        loads: list[str | None] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            loads.append(release_id)
            if len(loads) in (2, 3):
                raise OSError("bucket unreachable")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == first.release_id
        assert _recheck(service, clock).release_id == first.release_id
        assert _recheck(service, clock).release_id == second.release_id

        assert loads == [first.release_id, *[second.release_id] * 3]
        assert _events(caplog, "graph_release_refused") == []
        failures = _events(caplog, "graph_release_recheck_failed")
        assert [(f["exception_type"], f["deterministic"], f["skipped"]) for f in failures] == [
            ("OSError", False, False)
        ] * 2

    def test_a_recheck_that_cannot_read_the_pointer_logs_no_pointer_id(
        self, root: str, local_dir: Path, caplog: pytest.LogCaptureFixture
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        write_uri_bytes(pointer_uri(root), b"not a pointer")

        assert _recheck(service, clock).release_id == first.release_id

        [failure] = _events(caplog, "graph_release_recheck_failed")
        assert failure["served_release_id"] == first.release_id
        assert failure["pointer_release_id"] is None
        assert failure["exception_type"] == "ReleaseFormatError"
        assert _events(caplog, "graph_release_refused") == []

    def test_a_swap_logs_its_drain_build_and_memory(
        self,
        root: str,
        local_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        monkeypatch.setattr(service_module, "DRAIN_WARNING_SECONDS", 0.05)

        @contextmanager
        def slow_drain() -> Iterator[None]:
            time.sleep(0.3)
            yield

        service.register_swap_guard(slow_drain)
        service.before_serve(_prepare_pack)
        second = build_test_release(root, tables=_other_tables())

        assert _recheck(service, clock).release_id == second.release_id

        [swapped] = _events(caplog, "graph_release_swapped")
        # Views are stubbed in this class, so the steps left are the origin view and the callback.
        build_ms = swapped["build_ms_by_view"]
        assert isinstance(build_ms, dict)
        assert set(build_ms) == {
            "origin",
            f"before_serve:{_prepare_pack.__module__}.{_prepare_pack.__qualname__}",
        }
        assert swapped["unkeyed_views"] == ["origin"]
        # A release with an unkeyed view keys its caches on its own id.
        assert swapped["content_key"] == second.release_id
        assert isinstance(swapped["build_cpu_seconds"], float)
        assert isinstance(swapped["build_thread_cpu_seconds"], float)
        assert swapped["from_release_id"] == first.release_id
        assert swapped["to_release_id"] == second.release_id
        assert isinstance(swapped["drain_seconds"], float) and swapped["drain_seconds"] >= 0.3
        assert isinstance(swapped["build_seconds"], float) and swapped["build_seconds"] >= 0
        assert isinstance(swapped["peak_rss_bytes"], int) and swapped["peak_rss_bytes"] > 0
        assert "rss_bytes" in swapped
        slow = _events(caplog, "graph_release_drain_slow")
        assert slow, "a drain past the threshold logged nothing"
        assert slow[0]["served_release_id"] == first.release_id
        assert slow[0]["pointer_release_id"] == second.release_id
        drained = [d for line in slow if isinstance(d := line["drain_seconds"], float)]
        assert len(drained) == len(slow)
        assert drained == sorted(drained) and drained[0] >= 0.05


class TestViews:
    def test_the_views_and_the_origin_view_are_built_as_a_release_opens(
        self, root: str, local_dir: Path, caplog: pytest.LogCaptureFixture
    ):
        manifest = build_view_release(root)

        caplog.set_level(logging.INFO, logger=service_module.__name__)
        release = _service(root, local_dir, clock=_Clock()).snapshot()

        [opened] = _events(caplog, "graph_release_opened")
        assert opened["release_id"] == manifest.release_id
        assert isinstance(opened["build_ms_by_view"], dict)
        assert set(opened["build_ms_by_view"]) == {
            "code_and_measure_index",
            "coverage",
            "entities",
            "population_check",
            "origin",
        }
        assert isinstance(opened["build_cpu_seconds"], float)
        assert isinstance(opened["build_thread_cpu_seconds"], float)
        assert isinstance(opened["peak_rss_bytes"], int)
        assert release.views.measure_index.axes
        assert release.views.coverage.num_rows > 0
        assert release.origin.arcs

    def test_construction_refuses_a_release_whose_views_do_not_build(
        self, root: str, local_dir: Path
    ):
        build_test_release(root, tables=sample_tables())

        with pytest.raises(ViewRefused):
            _service(root, local_dir, clock=_Clock())
        assert list(local_dir.iterdir()) == []

    def test_a_swap_builds_the_new_views_only_once_every_permit_is_held(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The views are heap that would sit beside the old release's and every frame being
        built, so a swap builds them inside the guard, after a running materialisation has
        given its permit back."""
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        permits = ByteLedger.single(1)
        loaded = threading.Event()
        # Whether a materialisation could take a permit as each release's views were built.
        permit_free: list[bool] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            opened = open_release(root_uri, local_dir=local_dir, release_id=release_id)
            loaded.set()
            return opened

        def build_views(_loaded, **_) -> object:
            held = permits.try_reserve(1, caller=CallerClass.outside)
            if held is not None:
                held.release()
            permit_free.append(held is not None)
            return object()

        monkeypatch.setattr(service_module, "build_release_views", build_views)
        monkeypatch.setattr(service_module, "origin_view_build", _unkeyed(object))
        service = _service(root, local_dir, clock=clock, loader=loader)
        service.register_swap_guard(permits.exclusive)
        loaded.clear()
        second = build_test_release(root, tables=_other_tables())

        build = permits.try_reserve(1, caller=CallerClass.outside)
        assert build is not None
        clock.now += _RECHECK
        service.snapshot()
        assert loaded.wait(5)
        time.sleep(0.2)
        assert permit_free == [True], "the new views were built while a permit was held"
        build.release()
        service.close()

        assert service.snapshot().release_id == second.release_id
        assert permit_free == [True, False]

    def test_a_recheck_keeps_the_served_release_when_the_new_views_do_not_build(
        self, root: str, local_dir: Path
    ):
        """The views fail inside the guard, which the recheck then leaves, and the new
        release's own files are unlinked."""
        first = build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        permits = ByteLedger.single(1)
        service.register_swap_guard(permits.exclusive)
        build_test_release(root, tables=sample_tables())

        served = _recheck(service, clock)

        assert served.release_id == first.release_id
        assert permits.try_reserve(1, caller=CallerClass.outside) is not None
        gc.collect()
        assert {path.name for path in local_dir.iterdir()} == _files(first)


_READ_AT = "2026-10-19T00:00:00+00:00"
"""`build_test_release`'s default read timestamp."""
_CODE = "code_and_measure_index"


def _same_parts(tables: dict[str, pa.Table], blobs: dict[str, bytes]) -> None:
    """Leaves every part as it is, so the release differs by its serving revision alone."""


def _declarations_noted(tables: dict[str, pa.Table], blobs: dict[str, bytes]) -> None:
    """A `declarations` part with other bytes and the same role axes, as most publishes make."""
    document = json.loads(blobs["declarations"])
    document["note"] = "a declaration the views do not read"
    blobs["declarations"] = json.dumps(document, sort_keys=True).encode()


def _nodes_renamed(tables: dict[str, pa.Table], blobs: dict[str, bytes]) -> None:
    """A `nodes` part with every name changed, which only the origin view reads."""
    nodes = tables["nodes"]
    names = pa.array([f"Renamed {n}" for n in range(nodes.num_rows)])
    tables["nodes"] = nodes.set_column(nodes.schema.get_field_index("name"), "name", names)


def _role_axes_changed(tables: dict[str, pa.Table], blobs: dict[str, bytes]) -> None:
    """A `declarations` part declaring one role fewer, which only the coverage view reads."""
    document = json.loads(blobs["declarations"])
    del document["role_axes"]["creditor"]
    blobs["declarations"] = json.dumps(document, sort_keys=True).encode()


def _blocks_changed(tables: dict[str, pa.Table], blobs: dict[str, bytes]) -> None:
    """A `code_index_blocks` part with other blocks (`_provenance_moved`), which only the code
    index reads."""
    _provenance_moved(blobs)


_MOVED_PROVENANCE = "provenance/WorldBankInternationalDebtStatistics"
_MOVED_INTO = "dataset/InternationalAidTransparencyInitiative"


def _provenance_moved(blobs: dict[str, bytes]) -> None:
    """A code index part that makes `_MOVED_PROVENANCE`, a plain table the coverage facets
    name, a member of the declared dataset `_MOVED_INTO`. The coverage view reads no code
    index part, so its inputs match the served release's. The provenance's source codes go too, since each
    names a variable whose row carries the provenance as its dataset, which the parse refuses
    for a member of another dataset."""
    document = json.loads(gzip.decompress(blobs["code_index_blocks"]))
    [dataset] = [held for held in document["datasets"] if held["id"] == _MOVED_INTO]
    dataset["members"].append(_MOVED_PROVENANCE)
    document["source_codes"] = [
        row for row in document["source_codes"] if row["provenance"] != _MOVED_PROVENANCE
    ]
    blobs["code_index_blocks"] = gzip.compress(json.dumps(document).encode())


def _held_datasets(release: Release) -> dict[str, str]:
    """The dataset the held-back cut of `release`'s coverage reads for each facet it judges,
    by facet id, read with `release` bound."""
    coverage = release.views.coverage
    with bound_release(release):
        held = coverage._cut.held_facets()
    facet_ids = cast("list[str]", coverage._rows.facet_ids.to_pylist())
    return {
        facet_ids[code]: held.provenances[at]
        for code, at in enumerate(held.provenance.tolist())
        if at >= 0
    }


def _coverage_reads(index: CoverageIndex) -> tuple[object, ...]:
    provenances = index.variable_provenances()
    return (
        index.num_rows,
        index.build_year,
        provenances,
        dict(index.role_names),
        dict(index.facet_metadata),
        dict(index.provenance_currencies),
        dict(index.provenance_shapes),
        index.dataset_parties({p for held in provenances.values() for p in held}),
    )


def _origin_reads(origin: ReleaseOrigin) -> tuple[object, ...]:
    return (
        dict(origin.arcs),
        dict(origin.families),
        dict(origin.reader.node_arcs_batch(sorted(origin.arcs))),
    )


def _buffer_ranges(root: object) -> list[tuple[int, int]]:
    """The address range of every Arrow and numpy buffer `root` reaches through Python
    references, leaving out modules, classes and functions."""
    ranges: list[tuple[int, int]] = []
    seen: set[int] = set()
    stack = [root]
    while stack:
        found = stack.pop()
        if id(found) in seen or isinstance(found, _NOT_WALKED):
            continue
        seen.add(id(found))
        if isinstance(found, pa.Table | pa.RecordBatch):
            stack.extend(found.columns)
        elif isinstance(found, pa.ChunkedArray):
            stack.extend(found.chunks)
        elif isinstance(found, pa.Array):
            buffers = [buffer for buffer in found.buffers() if buffer is not None and buffer.size]
            ranges += [(buffer.address, buffer.address + buffer.size) for buffer in buffers]
            if isinstance(found, pa.DictionaryArray):
                stack.append(found.dictionary)
        elif isinstance(found, pa.Buffer):
            ranges.append((found.address, found.address + found.size))
        elif isinstance(found, np.ndarray):
            start = found.__array_interface__["data"][0]
            ranges.append((start, start + found.nbytes))
        else:
            stack.extend(gc.get_referents(found))
    return ranges


_NOT_WALKED = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, str, bytes)


class TestViewReuse:
    @pytest.mark.parametrize(
        ("edit", "read_timestamp", "reused"),
        [
            (_same_parts, _READ_AT, [_CODE, "coverage", "entities", "origin"]),
            (_declarations_noted, _READ_AT, [_CODE, "coverage", "entities", "origin"]),
            (_nodes_renamed, _READ_AT, [_CODE, "coverage", "entities"]),
            (_role_axes_changed, _READ_AT, [_CODE, "entities", "origin"]),
            (_same_parts, "2027-01-04T00:00:00+00:00", [_CODE, "entities", "origin"]),
            (_blocks_changed, _READ_AT, ["coverage", "entities", "origin"]),
        ],
        ids=[
            "same",
            "declarations-noted",
            "nodes-renamed",
            "role-axes",
            "read-year",
            "blocks-changed",
        ],
    )
    def test_a_swap_takes_each_served_view_whose_inputs_are_unchanged(
        self,
        root: str,
        local_dir: Path,
        caplog: pytest.LogCaptureFixture,
        edit: Callable[[dict[str, pa.Table], dict[str, bytes]], None],
        read_timestamp: str,
        reused: list[str],
    ):
        """A view taken over answers as the view built for the new release does. The code index
        is the served index object while the `code_index_blocks` part is unchanged, so the
        memos held per index survive the swap. The two releases' content keys are equal
        exactly when every view is taken over."""
        build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        served = service.snapshot()
        tables, blobs = view_release_parts()
        edit(tables, blobs)
        second = build_test_release(
            root,
            tables=tables,
            blobs=blobs,
            dc_serving_revision="second",
            read_timestamp=read_timestamp,
        )
        caplog.set_level(logging.INFO, logger=service_module.__name__)

        swapped = _recheck(service, clock)

        assert swapped.release_id == second.release_id
        [line] = _events(caplog, "graph_release_swapped")
        assert line["reused_views"] == reused
        assert line["unkeyed_views"] == []
        assert line["content_key"] == swapped.content_key
        assert (swapped.content_key == served.content_key) == (len(reused) == 4)
        build_ms = line["build_ms_by_view"]
        assert isinstance(build_ms, dict)
        assert set(build_ms) == {
            "code_and_measure_index",
            "coverage",
            "entities",
            "population_check",
            "origin",
        }
        taken = {
            _CODE: swapped.views.code_index is served.views.code_index
            and swapped.views.measure_index is served.views.measure_index,
            "coverage": swapped.views.coverage is served.views.coverage,
            "entities": swapped.views.entities is served.views.entities,
            "origin": swapped.origin is served.origin,
        }
        assert sorted(name for name, same in taken.items() if same) == reused
        fresh = service_module.build_release_views(swapped.loaded)
        assert swapped.views.code_index.stamp == fresh.code_index.stamp
        assert swapped.views.code_index.statvars == fresh.code_index.statvars
        assert _coverage_reads(swapped.views.coverage) == _coverage_reads(fresh.coverage)
        assert swapped.views.entities == fresh.entities
        assert _origin_reads(swapped.origin) == _origin_reads(release_origin(swapped.loaded))

    def test_a_code_index_taken_over_reports_the_lineage_of_the_release_a_read_binds(
        self, root: str, local_dir: Path
    ):
        """A release with the served `code_index_blocks` part and a later read time serves the
        served code index, and a capability document read under each release names that
        release's read time, as does the code index stamp a mint's trace stores. The search
        capability document is held per index and read time, so each read names its own
        release's."""
        build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        served = service.snapshot()
        with bound_release(served):
            documents = search_documents()
        tables, blobs = view_release_parts()
        build_test_release(
            root,
            tables=tables,
            blobs=blobs,
            dc_serving_revision="second",
            read_timestamp="2026-11-02T06:30:00+00:00",
        )

        swapped = _recheck(service, clock)

        assert swapped.views.code_index is served.views.code_index
        for release, exported_at in [
            (served, "2026-10-19T00:00:00Z"),
            (swapped, "2026-11-02T06:30:00Z"),
        ]:
            assert release.exported_at == exported_at
            with bound_release(release):
                document = json.loads(documents.capabilities(get_index()).identity)
                trace_stamp = code_index_stamp_entry(get_index())
            assert document["code_index"]["exported_at"] == exported_at
            assert trace_stamp["exported_at"] == exported_at

    def test_a_coverage_view_taken_over_cuts_by_the_bound_release_s_datasets(
        self, root: str, local_dir: Path
    ):
        """The held-back cut reads each facet's dataset in the code index of the release a read
        binds, so a coverage view taken over by a release whose code index regroups a
        provenance cuts as a fresh build does, and a read bound to the replaced release
        cuts by that release's datasets."""
        build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        served = service.snapshot()
        before = _held_datasets(served)
        tables, blobs = view_release_parts()
        _provenance_moved(blobs)
        second = build_test_release(root, tables=tables, blobs=blobs, dc_serving_revision="second")

        swapped = _recheck(service, clock)

        assert swapped.release_id == second.release_id
        assert swapped.views.coverage is served.views.coverage
        moved = [facet for facet, dataset in before.items() if dataset == _MOVED_PROVENANCE]
        assert moved
        fresh = service_module.build_release_views(swapped.loaded)
        rebuilt = dataclasses.replace(swapped, views=fresh)
        assert _held_datasets(swapped) == _held_datasets(rebuilt)
        assert {_held_datasets(swapped)[facet] for facet in moved} == {_MOVED_INTO}
        assert _held_datasets(served) == before

    def test_a_view_taken_over_holds_nothing_of_the_replaced_release(
        self, root: str, local_dir: Path
    ):
        """No buffer of a view taken over lies in a part file the replaced release mapped, and
        the replaced release and its mapped parts die with their last holder."""
        build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        served = service.snapshot()
        second = build_view_release(root, dc_serving_revision="second")

        swapped = _recheck(service, clock)

        assert swapped.views.coverage is served.views.coverage
        assert swapped.origin is served.origin
        mapped = _buffer_ranges(served.loaded.tables)
        held = _buffer_ranges((swapped.views.coverage, swapped.views.entities, swapped.origin))
        assert mapped and held
        assert not [
            (start, end)
            for start, end in held
            if any(start < mapped_end and mapped_start < end for mapped_start, mapped_end in mapped)
        ]
        gone = [weakref.ref(served), weakref.ref(served.loaded)]
        del served
        gc.collect()
        assert [ref() for ref in gone] == [None, None]
        assert {path.name for path in local_dir.iterdir()} == _files(second)


class TestProcessService:
    @pytest.fixture(autouse=True)
    def _fresh_singleton(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        # Restores the session's service on exit, so later tests serve the release
        # `tests/conftest.py` bound. The shared member enumerator would otherwise follow
        # each test's service and stop caching the session's member groups; a test that
        # records the follow replaces this stub.
        monkeypatch.setattr(shared_enumerator(), "follow_swaps", lambda service: None)
        with service_module.singleton.isolated():
            yield

    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_an_unset_uri_refuses_the_service(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ):
        if value is None:
            monkeypatch.delenv("GRAPH_RELEASE_URI", raising=False)
        else:
            monkeypatch.setenv("GRAPH_RELEASE_URI", value)

        with pytest.raises(ReleaseUriMissingError):
            get_release_service()

    def test_a_set_uri_opens_its_release_once_with_its_views_and_has_the_enumerator_follow_it(
        self, root: str, monkeypatch: pytest.MonkeyPatch
    ):
        manifest = build_view_release(root)
        monkeypatch.setenv("GRAPH_RELEASE_URI", root)
        followed: list[ReleaseService] = []
        monkeypatch.setattr(shared_enumerator(), "follow_swaps", followed.append)

        service = get_release_service()

        assert service is get_release_service()
        assert service.snapshot().release_id == manifest.release_id
        assert service.snapshot().views.coverage.num_rows > 0
        assert followed == [service]

    def test_the_local_directory_goes_with_the_service_and_an_unlocked_one_is_removed(
        self, root: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        build_view_release(root)
        monkeypatch.setenv("GRAPH_RELEASE_URI", root)
        temp = tmp_path / "temp"
        temp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(temp))
        abandoned = temp / "dfo-graph-release-abandoned"
        running = temp / "dfo-graph-release-running"
        for directory in (abandoned, running):
            directory.mkdir()
            (directory / "part.arrow").write_bytes(b"part")
        held = os.open(running, os.O_RDONLY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX)

            service = get_release_service()

            (own,) = set(temp.iterdir()) - {running}
            assert any(own.iterdir())
            service_module._remove_abandoned_local_dirs()
            assert any(own.iterdir())
            service_module.release_release_service(service)
            del service
            gc.collect()
            assert list(temp.iterdir()) == [running]
        finally:
            os.close(held)

    def test_a_service_that_fails_to_open_leaves_no_local_directory(
        self, root: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GRAPH_RELEASE_URI", root)
        temp = tmp_path / "temp"
        temp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(temp))

        with pytest.raises(FileNotFoundError):
            get_release_service()

        assert list(temp.iterdir()) == []

    @pytest.mark.parametrize(
        "build_surface",
        [graph_surface, presentation_surface, search_surface],
        ids=["graph", "presentation", "search"],
    )
    def test_a_request_binds_the_served_release_beside_the_catalogue(
        self, root: str, monkeypatch: pytest.MonkeyPatch, build_surface
    ):
        manifest = build_view_release(root)
        monkeypatch.setenv("GRAPH_RELEASE_URI", root)
        surface = build_surface()

        assert surface.request_scope is not None
        with surface.request_scope():
            assert current_release().release_id == manifest.release_id
            current_catalogue()


class TestDatasetsSurface:
    def test_a_request_binds_the_served_release_beside_the_catalogue(
        self, root: str, local_dir: Path
    ):
        first = build_view_release(root)
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        surface = datasets_surface(catalogue=_catalogue_service(), release=service)
        second = build_view_release(root, dc_serving_revision="second")

        assert surface.request_scope is not None
        with surface.request_scope():
            assert current_catalogue().build_id == "fake-catalogue"
            assert current_release().release_id == first.release_id
            _recheck(service, clock)
            assert current_release().release_id == first.release_id
        with surface.request_scope():
            assert current_release().release_id == second.release_id

    @pytest.mark.usefixtures("_views_stubbed")
    def test_a_swap_waits_for_every_materialise_permit_while_the_deps_are_open(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The coverage the deps register a load guard on is the release's (`ReleaseCoverage`),
        and the swap takes the whole ledger once. A second `exclusive` on the same ledger
        would wait on the first, and the flip would never end."""
        monkeypatch.setenv("GRAPH_RELEASE_URI", root)
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        loaded = threading.Event()

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            opened = open_release(root_uri, local_dir=local_dir, release_id=release_id)
            loaded.set()
            return opened

        service = _service(root, local_dir, clock=clock, loader=loader)
        loaded.clear()
        second = build_test_release(root, tables=_other_tables())
        overrides = DepsOverrides(
            coverage=get_coverage_service(),
            rate_cache=RateTableCache(),
            code_index=get_index(),
            release=service,
            **_every_dependency_injected(),
        )

        async def swap_while_a_permit_is_held() -> None:
            async with open_deps(
                settings=DatasetsBuildSettings.from_env(), overrides=overrides, catalogue=None
            ) as deps:
                permits: ByteLedger = deps.materialise_ledger
                held = permits.try_reserve(permits.build_charge, caller=CallerClass.outside)
                assert held is not None
                clock.now += _RECHECK
                service.snapshot()
                # The new release opens while the permit is held, and the flip waits for it.
                assert loaded.wait(5)
                await asyncio.sleep(0.2)
                assert service.snapshot().release_id == first.release_id
                held.release()
                # Polled, so a flip that waits on itself fails here rather than hanging `close`.
                for _ in range(50):
                    if service.snapshot().release_id == second.release_id:
                        break
                    await asyncio.sleep(0.1)
                assert service.snapshot().release_id == second.release_id, "the flip never ended"
                await asyncio.to_thread(service.close)

        with service_module.singleton.poisoned_for_test(service):
            asyncio.run(swap_while_a_permit_is_held())


def _every_dependency_injected() -> dict[str, object]:
    """Doubles for every dependency `open_deps` would build live, so it builds nothing."""
    return {
        name: object()
        for name in (
            "registry",
            "spec_reader",
            "snapshot_reader",
            "version_writer",
            "head_store",
            "version_lister",
            "operation_store",
            "recipe_store",
            "export_store",
            "description_store",
            "reference_writer",
            "allowances",
            "graph",
            "sdmx",
            "task_client",
        )
    } | {"artifact_store": FakeArtifactStore()}


@pytest.mark.usefixtures("_views_stubbed")
class TestWorker:
    def _store_reading_at_claim[T](
        self, read: Callable[[], T]
    ) -> tuple[LiveOperationStore, list[T]]:
        """An operation store, and the list each claim appends `read()` to before it runs."""
        readings: list[T] = []

        class ReadingStore(LiveOperationStore):
            def claim(self, *args, **kwargs):
                readings.append(read())
                return super().claim(*args, **kwargs)

        return ReadingStore(store=FakeOperationDatasetStore()), readings

    def _bound_release(
        self,
        release: ReleaseService,
        *,
        catalogue: CatalogueService | None = None,
        operation_store: LiveOperationStore | None = None,
    ) -> list[str]:
        if operation_store is None:
            operation_store = LiveOperationStore(store=FakeOperationDatasetStore())
        operation_id = _submit(operation_store)
        bound: list[str] = []

        def run(*, operation, deps, operation_store, **_) -> None:
            bound.append(current_release().release_id)
            _complete_run(operation=operation, deps=deps, operation_store=operation_store)

        app = build_worker_app(
            operation_store=operation_store,
            deps=object(),  # never read: `run` stands in for the runner
            oidc_verifier=FakeOidcVerifier(),
            worker_url="https://worker.example.org",
            worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
            run_in_thread=run,
            catalogue=catalogue if catalogue is not None else _catalogue_service(),
            release=release,
        )
        response = TestClient(app).post(
            RUN_ROUTE_PATH.format(operation_id=operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t"},
        )
        assert response.status_code == 200
        return bound

    def test_an_operation_runs_on_the_release_served_when_it_is_delivered(
        self, root: str, local_dir: Path
    ):
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())
        _recheck(service, clock)

        assert self._bound_release(service) == [second.release_id]

    def test_a_delivery_swaps_the_release_and_the_catalogue_before_it_claims(
        self, root: str, local_dir: Path
    ):
        build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        second = build_test_release(root, tables=_other_tables())
        builds = iter(["loaded-build", "fake-catalogue"])
        catalogue = CatalogueService(
            artifact_uri="fake://origin-catalogue",
            recheck_seconds=_RECHECK,
            clock=clock,
            loader=lambda _uri: FakeCatalogue(build_id=next(builds)),
        )
        clock.now += _RECHECK
        operation_store, served_at_claim = self._store_reading_at_claim(
            lambda: (service._served.release.release_id, catalogue.loaded_build_id())
        )

        bound = self._bound_release(service, catalogue=catalogue, operation_store=operation_store)

        assert served_at_claim == [(second.release_id, "fake-catalogue")]
        assert bound == [second.release_id]

    def test_the_worker_leaves_both_services_rechecks_to_refresh_before_any_delivery(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        service = _service(root, local_dir, clock=clock)
        build_test_release(root, tables=_other_tables())
        builds = iter(["loaded-build", "published-build"])
        catalogue = CatalogueService(
            artifact_uri="fake://origin-catalogue",
            recheck_seconds=_RECHECK,
            clock=clock,
            loader=lambda _uri: FakeCatalogue(build_id=next(builds)),
        )

        build_worker_app(deps=object(), catalogue=catalogue, release=service)

        assert _recheck(service, clock).release_id == first.release_id
        catalogue.snapshot()
        catalogue.close()
        assert catalogue.loaded_build_id() == "loaded-build"

    def test_no_catalogue_load_starts_beside_a_release_swap_that_outlasts_the_cap(
        self, root: str, local_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(worker_app, "REFRESH_TIMEOUT_SECONDS", 0.01)
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        loader = _GatedLoader()
        service = _service(root, local_dir, clock=clock, loader=loader)
        build_test_release(root, tables=_other_tables())
        catalogue_loads: list[str] = []

        def load_catalogue(uri: str) -> FakeCatalogue:
            catalogue_loads.append(uri)
            return FakeCatalogue(build_id="fake-catalogue")

        catalogue = CatalogueService(
            artifact_uri="fake://origin-catalogue",
            recheck_seconds=_RECHECK,
            clock=clock,
            loader=load_catalogue,
        )
        clock.now += _RECHECK

        try:
            assert self._bound_release(service, catalogue=catalogue) == [first.release_id]
            catalogue.close()
            assert len(catalogue_loads) == 1
        finally:
            loader.gate.set()
            service.close()

    def test_a_delivery_runs_on_the_served_release_when_its_reload_fails(
        self, root: str, local_dir: Path
    ):
        first = build_test_release(root, tables=sample_tables())
        clock = _Clock()
        attempts: list[str | None] = []

        def loader(root_uri: str, *, local_dir: Path, release_id: str | None = None):
            if release_id != first.release_id:
                attempts.append(release_id)
                raise OSError("bucket unreachable")
            return open_release(root_uri, local_dir=local_dir, release_id=release_id)

        service = _service(root, local_dir, clock=clock, loader=loader)
        second = build_test_release(root, tables=_other_tables())
        clock.now += _RECHECK

        operation_store, attempts_at_claim = self._store_reading_at_claim(lambda: list(attempts))

        bound = self._bound_release(service, operation_store=operation_store)

        assert attempts_at_claim == [[second.release_id]]
        assert bound == [first.release_id]


def test_opening_a_release_checks_its_destination_populations_against_its_coverage(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A population missing a destination coverage serves is logged as the release opens, and
    the release still serves; the session release's own populations hold every destination."""
    loaded = current_release().loaded
    views = current_release().views
    assert population_check(views.code_index, views.coverage).unclassified == {}
    drift = UnclassifiedDestinations(
        dataset="provenance/OECDDAC2A", destinations=("SomeNewAgency",), found_in="coverage"
    )
    checked: list[tuple[object, object]] = []

    def check(index, coverage):
        checked.append((index, coverage))
        return PopulationCheck(unclassified={drift.dataset: drift})

    monkeypatch.setattr(service_module, "population_check", check)
    caplog.set_level(logging.INFO, logger=service_module.__name__)

    opened = service_module.build_release_views(loaded)

    assert checked == [(opened.code_index, opened.coverage)]
    (event,) = _events(caplog, "destination_population_unavailable")
    assert event["dataset"] == drift.dataset
    assert event["found_in"] == "coverage"
    assert event["destinations"] == ["SomeNewAgency"]
