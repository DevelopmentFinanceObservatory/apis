"""The coverage a surface serves: the coverage view of the graph release bound to the current
request or operation.

`get_coverage_service()` returns `ReleaseCoverage`, which reads the bound release's coverage
view (`dfo_data_tools.release.serving.service.ReleaseViews.coverage`). That release's code index comes from the same
release, so the two always agree. Its stamp and build id are the release id. A release swap
has the whole byte ledger through the release service's swap guard
(`ReleaseService.register_swap_guard`). A request still bound to the replaced release is refused
at the Datasets admission checks, since it read its code index from that release.

`bound_coverage` binds a snapshot in place of the bound release's coverage view for the body
of a `with` block: a recorded snapshot of another release's coverage, read with the bound
release's other views.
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
    """Index, manifest, and stamp read together from one release's coverage view, with the
    release's content key (`dfo_data_tools.release.serving.service.Release.content_key`), `None` for a snapshot
    read from no release."""

    index: CoverageIndex
    manifest: CoverageManifest
    stamp: str
    content_key: str | None = None

    @property
    def cache_key(self) -> str:
        """What a cache of values computed from this snapshot keys on: the release's content
        key, else the stamp."""
        return self.stamp if self.content_key is None else self.content_key


class ServedCoverage(Protocol):
    """The coverage a surface serves, as `ReleaseCoverage` serves it."""

    def current(self) -> CoverageIndex: ...

    @property
    def stamp(self) -> str: ...

    @property
    def manifest(self) -> CoverageManifest: ...

    def snapshot(self) -> CoverageSnapshot: ...


_BOUND_COVERAGE: ContextVar[CoverageSnapshot | None] = ContextVar("coverage", default=None)


@contextmanager
def bound_coverage(snapshot: CoverageSnapshot) -> Generator[CoverageSnapshot]:
    """Serve `snapshot` as the coverage of every `ReleaseCoverage` read in the `with` block,
    in place of the bound release's coverage view."""
    token = _BOUND_COVERAGE.set(snapshot)
    try:
        yield snapshot
    finally:
        _BOUND_COVERAGE.reset(token)


class ReleaseCoverage:
    """The coverage view of the graph release bound to the current context, read on every call,
    so a request serves the coverage of the release it bound and the next request after a swap
    serves the new one. Has no index, so a swapped-out release dies with the last request that
    bound it. A snapshot bound by `bound_coverage` takes the view's place.

    Every read raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` when no release is bound.
    """

    def current(self) -> CoverageIndex:
        return self.snapshot().index

    @property
    def stamp(self) -> str:
        """The bound release's id, or the bound snapshot's stamp."""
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
    """`release`'s coverage view, with a manifest naming the release as the build."""
    index = release.views.coverage
    manifest = release.manifest
    return CoverageSnapshot(
        index=index,
        manifest=CoverageManifest(
            stamp=release.release_id,
            build_id=release.release_id,
            built_at=manifest.read_timestamp,
            horizon=index.horizon,
            # The release records its import's completion time and no creation time, so the
            # `artifact_pair_stale` warning, which compares execution ids, names the former.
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
    """Returns the process's `ReleaseCoverage`, which reads the release bound to each call."""
    return _RELEASE_COVERAGE


__all__ = [
    "CoverageSnapshot",
    "ReleaseCoverage",
    "ServedCoverage",
    "bound_coverage",
    "get_coverage_service",
]
