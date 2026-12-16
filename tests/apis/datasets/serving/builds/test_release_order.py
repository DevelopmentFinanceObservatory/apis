"""A pointer moved later orders after the one it replaced, whatever the storage epochs say, in
the head ordering and in `release_moved`."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds.staleness import ServingRelease, release_moved
from dfo_apis.stores.database.v2_versions import Observation, VersionSource
from dfo_data_tools.platform.publication.uri import write_uri_bytes
from dfo_data_tools.release import settings as release_settings
from dfo_data_tools.release.format import Pointer, pointer_path, pointer_uri, read_activated_pointer
from dfo_data_tools.release.jobs.publish import next_activation

_READ = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _activation_order_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release_settings, "DFO_GRAPH_RELEASE_ACTIVATION_ORDER", True)


def _move_to(root: str, release_id: str, *, epoch_seconds: float) -> int:
    """Writes the pointer as the publisher does, then sets its file time, which is its storage
    epoch on `file://`. Returns the activation a reader gets."""
    write_uri_bytes(
        pointer_uri(root),
        Pointer(release_id=release_id, activation=next_activation(root)).to_json(),
    )
    os.utime(Path(root.removeprefix("file://")) / pointer_path(), (epoch_seconds,) * 2)
    read = read_activated_pointer(root)
    assert read is not None
    return read[1]


def test_a_build_under_a_later_pointer_with_a_lower_epoch_moves_the_head_and_marks_it_stale(
    tmp_path,
):
    root = (tmp_path / "releases").as_uri()
    activation_a = _move_to(root, "a", epoch_seconds=2_000.0)
    activation_b = _move_to(root, "b", epoch_seconds=1_000.0)
    head = Observation(activation_a, _READ, _READ)
    build = Observation(activation_b, _READ + timedelta(minutes=1), _READ)
    sources = [VersionSource(source="dfo/crs", revision="crs-1", known_by="release")]

    assert build.order > head.order
    assert release_moved(
        sources,
        head_activation=activation_a,
        serving=ServingRelease(activation_b, {"dfo/crs": "crs-2"}.__getitem__),
    )
