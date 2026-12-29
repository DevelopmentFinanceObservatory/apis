"""The copies of a keep (`keeping._copy_files`): side by side, all that ran ended before one failure
is raised, with a taken name ahead of the other failures."""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.stores.artifacts.named import CopyDiffers, ObjectNameTaken, SourceObjectMissing
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting

_FORMATS = ("parquet", "data", "csv", "codes", "xlsx", "bundle")
_GRANT = WriteGrant(version_id="cv_" + "a" * 32, tier="pinned", names=frozenset(_FORMATS))
_DIFFERS = CopyDiffers(bucket="working", object_name="parquet")
_TAKEN = ObjectNameTaken(bucket="pinned", object_name="data")


class _Copies:
    """Copies that call `on_copy` with a file's name, which is its format, and list the ones
    that ended."""

    def __init__(self, on_copy: Callable[[str], object]) -> None:
        self._on_copy = on_copy
        self.ended: list[str] = []

    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        try:
            self._on_copy(object_name)
        finally:
            self.ended.append(object_name)
        return True


def _copy(copies: _Copies, *formats: str):
    files = {name: RecordedFile(object_name=name, bytes=1, sha256="0" * 64) for name in formats}
    return keeping._copy_files(copies, cast("Version", SimpleNamespace(files=files)), grant=_GRANT)


def test_four_files_are_copied_at_once_and_no_more():
    # Each of the first four copies waits for the other three, so copies in turn break the barrier.
    first_four = threading.Barrier(4, timeout=5)
    lock = threading.Lock()
    running = most = started = 0

    def on_copy(_name: str) -> None:
        nonlocal running, most, started
        with lock:
            running, started = running + 1, started + 1
            most, first = max(most, running), started <= 4
        if first:
            first_four.wait()
        time.sleep(0.02)  # a fifth copy let in beside the four would overlap them
        with lock:
            running -= 1

    timings = PhaseTimings()
    with collecting(timings):
        assert _copy(_Copies(on_copy), *_FORMATS) == (6, {})

    assert most == 4
    assert timings.snapshot()["copy_files"] >= 20


def test_a_copy_runs_in_the_context_of_its_caller():
    bound = contextvars.ContextVar("bound", default="unbound")
    bound.set("the request")
    seen: list[str] = []

    _copy(_Copies(lambda _name: seen.append(bound.get())), "parquet", "csv")

    assert seen == ["the request"] * 2


@pytest.mark.parametrize(
    ("second_error", "raised"),
    [
        pytest.param(OSError("503"), _DIFFERS, id="first-in-file-order"),
        pytest.param(_TAKEN, _TAKEN, id="a-taken-name-first"),
    ],
)
def test_one_failure_is_raised_once_every_copy_ended(second_error, raised):
    all_run = threading.Barrier(3, timeout=5)
    second_failed = threading.Event()

    def on_copy(name: str) -> None:
        all_run.wait()
        if name == "data":
            second_failed.set()
            raise second_error
        # The first file fails after the second, and the last ends after both.
        assert second_failed.wait(5)
        if name == "parquet":
            raise _DIFFERS
        time.sleep(0.05)

    copies = _Copies(on_copy)
    with pytest.raises(type(raised)) as failure:
        _copy(copies, "parquet", "data", "csv")

    assert failure.value is raised
    assert sorted(copies.ended) == ["csv", "data", "parquet"]


def test_a_failed_copy_lets_none_start_after_it_and_the_prepared_files_come_last():
    """With a required file gone, a prepared one copied after it would stay in the bucket."""
    others_run = threading.Barrier(4, timeout=5)
    failed = threading.Event()

    def on_copy(name: str) -> None:
        others_run.wait()
        if name == "csv":
            failed.set()
            raise SourceObjectMissing(bucket="working", object_name=name)
        assert failed.wait(5)
        time.sleep(0.05)

    copies = _Copies(on_copy)
    with pytest.raises(SourceObjectMissing):
        _copy(copies, "xlsx", "csv", "bundle", "data", "codes", "parquet")

    assert sorted(copies.ended) == ["codes", "csv", "data", "parquet"]


@pytest.mark.parametrize(("gone", "lost"), [("xlsx", True), ("bundle", True), ("csv", False)])
def test_only_a_prepared_file_whose_source_has_gone_is_left_out(gone, lost):
    def on_copy(name: str) -> None:
        if name == gone:
            raise SourceObjectMissing(bucket="working", object_name=name)

    copies = _Copies(on_copy)
    if not lost:
        with pytest.raises(SourceObjectMissing):
            _copy(copies, *_FORMATS)
        return
    copied, left_out = _copy(copies, *_FORMATS)

    assert (copied, list(left_out)) == (5, [gone])
