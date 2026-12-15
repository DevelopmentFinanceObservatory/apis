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

A derived dataset's head, one that recorded input versions, is judged by its recorded inputs in
place of rules 3 and 4, since its rows depend on those versions alone (`dataset_stale_reason`).
It is stale when it is marked or unobserved, or when an input its definition names by dataset
id, which follows that dataset's latest version, has moved on or is stale itself: the input
dataset's latest version is not the `cv_` the head recorded for it, or its head is stale by
these rules, its own inputs included. An input fixed to a version never makes the head stale.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from enum import StrEnum

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Dataset, VersionSource
from dfo_apis.stores.specs.reader import read_stored_definitions

DFO_WINDOW = timedelta(days=7)
BASE_WINDOW = timedelta(hours=24)


class StaleReason(StrEnum):
    """Why a dataset's head is stale, one per rule of the module docstring."""

    MARKED = "marked"
    UNOBSERVED = "unobserved"
    RELEASE = "release"
    DFO_WINDOW = "dfo_window"
    BASE_WINDOW = "base_window"
    INPUT = "input"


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


def dataset_stale_reason(
    tx: Transaction,
    dataset: Dataset,
    *,
    serving_release_read_at: datetime | None,
    now: datetime,
) -> StaleReason | None:
    """Why the head of `dataset` is stale, or `None` while it is fresh: `stale_reason` over the
    sources its head version recorded, or for a derived head its mark, its observation, then
    `INPUT` when an input its definition names by dataset id has another latest version than
    the head recorded, or a stale head, as the module docstring describes. Reads inside
    `tx`."""
    head = (
        None
        if dataset.latest_version is None
        else v2_versions.get_version(tx, dataset.latest_version)
    )
    if head is None or not head.inputs:
        sources = [] if head is None else v2_versions.version_sources(tx, head.version_id)
        return stale_reason(
            dataset, sources, serving_release_read_at=serving_release_read_at, now=now
        )
    if dataset.stale_at is not None:
        return StaleReason.MARKED
    if dataset.head_release_read_at is None or dataset.head_read_at is None:
        return StaleReason.UNOBSERVED
    for name, dataset_id in _followed_inputs(tx, dataset.dataset_id).items():
        current = v2_versions.get_dataset(tx, dataset_id)
        if current is None or current.latest_version != head.inputs.get(name):
            return StaleReason.INPUT
        if (
            dataset_stale_reason(
                tx, current, serving_release_read_at=serving_release_read_at, now=now
            )
            is not None
        ):
            return StaleReason.INPUT
    return None


def _followed_inputs(tx: Transaction, dataset_id: str) -> dict[str, str]:
    """The inputs of the derived definition of `dataset_id` that name a dataset, by input name:
    those follow that dataset's latest version."""
    _, stored = read_stored_definitions(tx, [dataset_id])
    if dataset_id not in stored:
        return {}
    definition = json.loads(stored[dataset_id].identity_bytes)
    return {
        name: value
        for name, value in definition.get("inputs", {}).items()
        if isinstance(value, str)
    }


__all__ = [
    "BASE_WINDOW",
    "DFO_WINDOW",
    "StaleReason",
    "dataset_stale_reason",
    "stale_reason",
]
