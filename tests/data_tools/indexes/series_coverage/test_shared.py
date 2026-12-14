"""Tests the bound graph release's coverage that `get_coverage_service` serves."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release, current_release
from dfo_data_tools.indexes.series_coverage.shared import ReleaseCoverage, get_coverage_service
from dfo_data_tools.release.serving.service import ReleaseService
from tests.data_tools.release.support import build_view_release


def test_the_service_serves_the_bound_releases_coverage() -> None:
    release = current_release()

    service = get_coverage_service()
    snapshot = service.snapshot()

    assert isinstance(service, ReleaseCoverage)
    assert snapshot.index is release.views.coverage
    assert snapshot.stamp == release.release_id
    assert snapshot.manifest.stamp == snapshot.manifest.build_id == release.release_id
    assert snapshot.manifest.ingestion is not None
    assert snapshot.manifest.ingestion.workflow_execution_id == (
        release.manifest.import_execution_id
    )
    assert service.current() is snapshot.index
    assert (service.stamp, service.manifest) == (snapshot.stamp, snapshot.manifest)


@pytest.mark.parametrize("coverage_taken_over", [False, True], ids=["rebuilt", "taken-over"])
def test_a_request_keeps_its_releases_coverage_across_a_swap(
    tmp_path: Path, coverage_taken_over: bool
) -> None:
    """A request reads the coverage of the release it bound after the service swaps it out,
    and the next request reads the new release's. That index carries the new release's id as
    its stamp, and is the same index when the new release took it over."""
    root = (tmp_path / "releases").as_uri()
    build_view_release(root, dc_serving_revision="first")
    now = [0.0]
    releases = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=1, clock=lambda: now[0]
    )
    service = get_coverage_service()

    with bound_release(releases.snapshot()) as first:
        held = service.snapshot()
        second = build_view_release(
            root,
            dc_serving_revision="second",
            facet_scaling=None if coverage_taken_over else "second",
        )
        now[0] += 1
        releases.snapshot()
        releases.close()
        assert releases.snapshot().release_id == second.release_id
        assert service.snapshot().index is held.index
        assert service.snapshot().stamp == first.release_id

    with bound_release(releases.snapshot()):
        assert service.snapshot().stamp == second.release_id
        assert (service.snapshot().index is held.index) is coverage_taken_over


@pytest.mark.unbound_release
def test_an_unbound_read_raises() -> None:
    with pytest.raises(ReleaseNotBound):
        get_coverage_service().snapshot()
