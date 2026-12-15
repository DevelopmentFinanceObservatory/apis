"""Whether a v2 dataset's head is stale, and why: the one rule route 6's `stale`, route 8's
choice between serving the latest version and building, and publication's `Published.stale`
all read (`stale_reason`).

The rule reads only what the stores have: the dataset row's stale mark and head observation,
the source revisions the observation that established the head read
(`v2_versions.head_sources`), the revision the serving release gives each source, and the
database clock. It reads no request, so a scheduled task can ask it too.

A head is stale, checked in this order, when:

1. The dataset has a stale mark (`stale_at`), which a takedown and a publication whose
   source the serving release moved write.
2. It has no observation, or its observation recorded no source revisions: no build has
   established it, or a writer that records none moved it (`Dataset.head_sources_read_at`).
3. The serving release read the graph later than the release the head was built under
   (`Dataset.head_release_read_at`), and a source the head read as known by the release, a DFO
   source, has another revision in it (`dfo_data_tools.release.serving.service.Release.source_revision`),
   the revision of the provenances that source reads. An instance serving an older release
   judges nothing by revision, since its builds cannot move the head. An import of a provenance that shares no
   variable with them leaves the head fresh. A release without per-provenance revisions gives every source its whole import's
   digest, so the comparison holds across releases of both kinds. A caller that knows no
   serving release passes `None`, and the rule skips this comparison.
4. The head's window has passed since its build began reading (`head_read_at`): `DFO_WINDOW`
   when every source was known by the release, else `BASE_WINDOW`, the window of a base Data
   Commons or UN System source known by its refresh date or its age, and of a head that read
   no source.

The head observation decides, and the version row's own reads do not: a build under a later
release that finds the same rows keeps the row as it was and moves only the observation, with
the revisions it read (`v2_versions.observe_head`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from dfo_apis.stores.database.v2_versions import Dataset, VersionSource

DFO_WINDOW = timedelta(days=7)
BASE_WINDOW = timedelta(hours=24)


class StaleReason(StrEnum):
    """Why a dataset's head is stale, one per rule of the module docstring."""

    MARKED = "marked"
    UNOBSERVED = "unobserved"
    RELEASE = "release"
    DFO_WINDOW = "dfo_window"
    BASE_WINDOW = "base_window"


@dataclass(frozen=True)
class ServingRelease:
    """The release a process serves: when it read the graph (`build.release_read_time`) and the
    revision it gives a source (`Release.source_revision`)."""

    read_at: datetime
    revision: Callable[[str], str]


def release_moved(
    sources: Sequence[VersionSource],
    *,
    head_release_read_at: datetime,
    serving: ServingRelease | None,
) -> bool:
    """Whether the serving release is later than `head_release_read_at` and gives a source
    `sources` read as known by the release another revision. A caller that knows no serving
    release passes `None`, and nothing has moved."""
    return (
        serving is not None
        and serving.read_at > head_release_read_at
        and any(
            source.known_by == "release" and source.revision != serving.revision(source.source)
            for source in sources
        )
    )


def stale_reason(
    dataset: Dataset,
    sources: Sequence[VersionSource] | None,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> StaleReason | None:
    """Why the head of `dataset` is stale, or `None` while it is fresh, by the rules of the
    module docstring.

    Args:
        dataset: The dataset row, with its stale mark and head observation.
        sources: The source revisions the head's observation read
            (`v2_versions.head_sources`), `None` when it recorded none.
        serving: The serving release, or `None` when the caller knows none.
        now: The database clock.
    """
    if dataset.stale_at is not None:
        return StaleReason.MARKED
    if dataset.head_release_read_at is None or dataset.head_read_at is None or sources is None:
        return StaleReason.UNOBSERVED
    if release_moved(sources, head_release_read_at=dataset.head_release_read_at, serving=serving):
        return StaleReason.RELEASE
    if sources and all(source.known_by == "release" for source in sources):
        return None if now < dataset.head_read_at + DFO_WINDOW else StaleReason.DFO_WINDOW
    return None if now < dataset.head_read_at + BASE_WINDOW else StaleReason.BASE_WINDOW


__all__ = [
    "BASE_WINDOW",
    "DFO_WINDOW",
    "ServingRelease",
    "StaleReason",
    "release_moved",
    "stale_reason",
]
