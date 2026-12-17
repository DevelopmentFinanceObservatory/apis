"""Tests the search surface's startup loads of the origin catalogue and the graph release."""

from __future__ import annotations

import contextvars
import gc
import logging
import threading
import weakref
from pathlib import Path

import pytest

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
import dfo_data_tools.release.serving.service as release_service
from dfo_apis.search.service.surface import request_helpers
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueUriMissingError
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.release.serving.service import ReleaseService
from tests.data_tools.release.support import build_view_release

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_BOUND: contextvars.ContextVar[str | None] = contextvars.ContextVar("_BOUND", default=None)


def _events(caplog: pytest.LogCaptureFixture, event: str) -> list[tuple[int, dict]]:
    return [
        (record.levelno, fields)
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event") == event
    ]


def test_the_release_loads_beside_the_catalogue_under_the_callers_context(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each load waits at a barrier the two share, so the call returns only when they run
    at once."""
    barrier = threading.Barrier(2, timeout=5)
    seen: list[str | None] = []
    catalogue, release = object(), object()

    def load_catalogue() -> object:
        barrier.wait()
        return catalogue

    def load_release() -> object:
        seen.append(_BOUND.get())
        barrier.wait()
        return release

    monkeypatch.setattr(request_helpers, "get_catalogue_service", load_catalogue)
    monkeypatch.setattr(request_helpers, "get_release_service", load_release)
    context = contextvars.copy_context()
    context.run(_BOUND.set, "bound")

    with caplog.at_level(logging.INFO, logger=request_helpers.__name__):
        loaded = context.run(request_helpers._load_catalogue_and_release)

    assert loaded == (catalogue, release)
    assert seen == ["bound"]
    stages = _events(caplog, "search_startup_stage")
    assert sorted((level, fields["stage"]) for level, fields in stages) == [
        (logging.INFO, "graph_release"),
        (logging.INFO, "origin_catalogue"),
    ]
    assert all(isinstance(fields["duration_ms"], int) for _, fields in stages)


# A release load can take over five seconds on a loaded runner. A join that gives up early
# lets the test leave the singletons' `isolated()` before the load's callback gives back
# its service, so the release raises `RuntimeError` and the service stays alive.
_RELEASE_LOAD_JOIN_SECONDS = 120


def _join_release_load() -> None:
    """Wait for every release load thread to finish, its done-callbacks included."""
    for thread in threading.enumerate():
        if thread.name == "graph-release-load":
            thread.join(timeout=_RELEASE_LOAD_JOIN_SECONDS)
            assert not thread.is_alive(), "the release load did not finish"


@pytest.mark.parametrize("release_fails", [True, False])
def test_an_unset_catalogue_uri_raises_before_the_release_loads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, release_fails: bool
) -> None:
    """The release load waits until the catalogue's error has reached the caller. Once it
    finishes, the abandoned load gives back the service it acquired or logs its error."""
    raised = threading.Event()
    waited: list[bool] = []
    released: list[object] = []
    release_error = FileNotFoundError("no release")
    service = object()

    def load_release() -> object:
        waited.append(raised.wait(timeout=5))
        if release_fails:
            raise release_error
        return service

    monkeypatch.delenv(catalogue_service.ARTIFACT_URI_ENV_VAR, raising=False)
    monkeypatch.setattr(request_helpers, "get_release_service", load_release)
    monkeypatch.setattr(request_helpers, "release_release_service", released.append)

    with (
        catalogue_service.singleton.isolated(),
        caplog.at_level(logging.INFO, logger=request_helpers.__name__),
    ):
        with pytest.raises(CatalogueUriMissingError):
            request_helpers._load_catalogue_and_release()
        raised.set()
        _join_release_load()

    assert waited == [True]
    failed = _events(caplog, "search_startup_stage_failed")
    loaded = [fields["stage"] for _, fields in _events(caplog, "search_startup_stage")]
    if release_fails:
        assert [(level, fields["stage"], fields["error"]) for level, fields in failed] == [
            (logging.ERROR, "graph_release", "FileNotFoundError")
        ]
        record = next(r for r in caplog.records if r.getMessage() == "search_startup_stage_failed")
        assert record.exc_info is not None
        assert record.exc_info[1] is release_error
        assert (loaded, released) == ([], [])
    else:
        assert failed == []
        assert (loaded, released) == (["graph_release"], [service])


def test_an_interrupted_catalogue_load_gives_back_the_release_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `KeyboardInterrupt` in the catalogue load abandons the release load as an error
    does, so a process that stays alive and retries startup holds no stray release lease."""
    released: list[object] = []
    service = object()

    def interrupted() -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(request_helpers, "get_catalogue_service", interrupted)
    monkeypatch.setattr(request_helpers, "get_release_service", lambda: service)
    monkeypatch.setattr(request_helpers, "release_release_service", released.append)

    with pytest.raises(KeyboardInterrupt):
        request_helpers._load_catalogue_and_release()
    _join_release_load()

    assert released == [service]


@pytest.mark.unbound_release
def test_an_abandoned_release_load_frees_the_release_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release service a failed start abandoned dies once its load finishes: its last
    lease gives back the shared member enumerator's swap subscription with it."""
    root = (tmp_path / "releases").as_uri()
    build_view_release(root)
    loaded: list[weakref.ref[ReleaseService]] = []

    def load_release() -> ReleaseService:
        service = release_service.get_release_service()
        loaded.append(weakref.ref(service))
        return service

    monkeypatch.setenv("GRAPH_RELEASE_URI", root)
    monkeypatch.delenv(catalogue_service.ARTIFACT_URI_ENV_VAR, raising=False)
    monkeypatch.setattr(request_helpers, "get_release_service", load_release)
    try:
        with catalogue_service.singleton.isolated(), release_service.singleton.isolated():
            with pytest.raises(CatalogueUriMissingError):
                request_helpers._load_catalogue_and_release()
            _join_release_load()
        gc.collect()
        assert len(loaded) == 1
        assert loaded[0]() is None
    finally:
        shared_enumerator().close()


def test_a_failed_release_load_gives_back_the_catalogue_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The release's error reaches the caller, and the catalogue service the start acquired
    is given back, so the next start builds a fresh one."""
    built: list[object] = []

    def build() -> object:
        built.append(object())
        return built[-1]

    def load_release() -> object:
        raise FileNotFoundError("no release")

    monkeypatch.setattr(catalogue_service.singleton, "_build", build)
    monkeypatch.setattr(request_helpers, "get_release_service", load_release)
    with catalogue_service.singleton.isolated():
        for _ in range(2):
            with pytest.raises(FileNotFoundError):
                request_helpers._load_catalogue_and_release()

    assert len(built) == 2
