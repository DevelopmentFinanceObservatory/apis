"""The coverage served is the coverage view of the graph release bound to the request, so it always
agrees with that release's code index.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import CoverageManifest
from dfo_data_tools.platform.publication.jobs import Ingestion

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import Release


@dataclass(frozen=True, slots=True)
class CoverageSnapshot:
    """`content_key` is `None` for a snapshot read from no release."""

    index: CoverageIndex
    manifest: CoverageManifest
    stamp: str
    content_key: str | None = None

    @property
    def cache_key(self) -> str:
        return self.stamp if self.content_key is None else self.content_key


class ServedCoverage(Protocol):
    def current(self) -> CoverageIndex: ...

    @property
    def stamp(self) -> str: ...

    @property
    def manifest(self) -> CoverageManifest: ...

    def snapshot(self) -> CoverageSnapshot: ...


_BOUND_COVERAGE: ContextVar[CoverageSnapshot | None] = ContextVar("coverage", default=None)


@contextmanager
def bound_coverage(snapshot: CoverageSnapshot) -> Generator[CoverageSnapshot]:
    token = _BOUND_COVERAGE.set(snapshot)
    try:
        yield snapshot
    finally:
        _BOUND_COVERAGE.reset(token)


class ReleaseCoverage:
    """Reads the bound release's coverage view on every call and keeps no index, so a swapped-out
    release dies with its last request.

    Every read raises `ReleaseNotBound` when no release is bound.
    """

    def current(self) -> CoverageIndex:
        return self.snapshot().index

    @property
    def stamp(self) -> str:
        release = current_release()
        bound = _BOUND_COVERAGE.get()
        return bound.stamp if bound is not None else release.release_id

    @property
    def manifest(self) -> CoverageManifest:
        return self.snapshot().manifest

    def snapshot(self) -> CoverageSnapshot:
        release = current_release()
        bound = _BOUND_COVERAGE.get()
        return bound if bound is not None else _release_snapshot(release)


def _release_snapshot(release: Release) -> CoverageSnapshot:
    index = release.views.coverage
    manifest = release.manifest
    return CoverageSnapshot(
        index=index,
        manifest=CoverageManifest(
            stamp=release.release_id,
            build_id=release.release_id,
            built_at=manifest.read_timestamp,
            horizon=index.horizon,
            # A release records no creation time, and `artifact_pair_stale` compares execution ids.
            ingestion=Ingestion(
                workflow_execution_id=manifest.import_execution_id,
                creation_timestamp=manifest.import_completed_at,
            ),
        ),
        stamp=release.release_id,
        content_key=release.content_key,
    )


_RELEASE_COVERAGE = ReleaseCoverage()


def get_coverage_service() -> ReleaseCoverage:
    return _RELEASE_COVERAGE


__all__ = [
    "CoverageSnapshot",
    "ReleaseCoverage",
    "ServedCoverage",
    "bound_coverage",
    "get_coverage_service",
]
