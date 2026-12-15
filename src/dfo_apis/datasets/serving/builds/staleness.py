"""Whether a v2 dataset's head is stale, and why: the one rule route 6's `stale`, route 8's
choice between serving the latest version and building, and publication's `Published.stale`
all read (`stale_reason`).

The rule reads only what the stores have: the dataset row's stale mark and head observation,
the source revisions the head version recorded, when the serving release read the graph, and
the database clock. It reads no request, so a scheduled task can ask it too.

A head is stale, checked in this order, when:

1. The dataset has a stale mark (`stale_at`), which a takedown and a publication whose
   source the serving release moved write.
2. It has no observation: no build has established it.
3. A source the head version recorded as known by the release, a DFO source, was read
   under a release that read the graph before the serving release did. A caller that knows
   no serving release passes `None`, and the rule skips this comparison.
4. The head's window has passed since its build began reading (`head_read_at`): `DFO_WINDOW`
   when every source was known by the release, else `BASE_WINDOW`, the window of a base Data
   Commons or UN System source known by its refresh date or its age, and of a version that
   recorded no source.

The head observation decides, and the version row's own reads do not: a build under a later
release that finds the same rows keeps the row as it was and moves only the observation
(`v2_versions.observe_head`).
"""

from __future__ import annotations

from collections.abc import Sequence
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


def stale_reason(
    dataset: Dataset,
    sources: Sequence[VersionSource],
    *,
    serving_release_read_at: datetime | None,
    now: datetime,
) -> StaleReason | None:
    """Why the head of `dataset` is stale, or `None` while it is fresh, by the rules of the
    module docstring.

    Args:
        dataset: The dataset row, with its stale mark and head observation.
        sources: The source revisions the head version recorded.
        serving_release_read_at: When the serving release read the graph, or `None` when the
            caller knows no serving release.
        now: The database clock.
    """
    if dataset.stale_at is not None:
        return StaleReason.MARKED
    if dataset.head_release_read_at is None or dataset.head_read_at is None:
        return StaleReason.UNOBSERVED
    by_release = bool(sources) and all(source.known_by == "release" for source in sources)
    if (
        serving_release_read_at is not None
        and any(source.known_by == "release" for source in sources)
        and dataset.head_release_read_at < serving_release_read_at
    ):
        return StaleReason.RELEASE
    if by_release:
        return None if now < dataset.head_read_at + DFO_WINDOW else StaleReason.DFO_WINDOW
    return None if now < dataset.head_read_at + BASE_WINDOW else StaleReason.BASE_WINDOW


__all__ = ["BASE_WINDOW", "DFO_WINDOW", "StaleReason", "stale_reason"]
