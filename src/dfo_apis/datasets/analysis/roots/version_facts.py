from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from dfo_apis.datasets.render.renditions import servable_frame_location
from dfo_apis.datasets.render.reshape import refuse_past_fold_ceiling
from dfo_apis.datasets.versions.manifests.contributors import _counts_recorded
from dfo_apis.datasets.wire.refusals.store_errors import (
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError

__all__ = [
    "frame_stat_vars",
    "stat_vars_frame",
]


def _sum_refused(refused: RollupNotSummableError) -> dict[str, str]:
    return {"axis": refused.axis, "precondition": refused.precondition}


_DCID = "dcid:"


def _resolved_stat_vars(trace: Mapping[str, Any]) -> list[str]:
    """Every `StatVar` `trace` resolved, as bare dcids."""
    return [
        str(entry["ref"]).removeprefix(_DCID) for entry in trace.get("resolved_stat_vars") or ()
    ]


def _distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of the stored frame at `location`, or `None` when its
    bytes are gone. A canonical frame of more rows than `fold_max_rows` refuses on its Parquet
    row count before any cell is decoded. The bytes live only in this call, so a caller with
    a ledger reservation around it gives the bytes back with the frame freed.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame past `fold_max_rows`.
    """
    try:
        data = artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None
    rows = stored_frame_row_count(
        data, media_type=location.media_type, digest=location.artifact_digest
    )
    if rows is not None:
        refuse_past_fold_ceiling(rows, cap=fold_max_rows)
    return stored_frame_distinct(
        data,
        media_type=location.media_type,
        digest=location.artifact_digest,
        column=STAT_VAR_COLUMN,
    )


def _bare_stat_vars(cells: Sequence[object]) -> list[str]:
    """The distinct statistical variables of `stat_var` cells, as sorted bare dcids, the form a version's
    statistical variables are recorded in (`VersionLister.record_frame_stat_vars`)."""
    return sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})


def stat_vars_frame(
    trace: Mapping[str, Any], locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The stored frame an analysis read counts a version's statistical variables from when no read has
    recorded them (`LiveRootSource._contributing`): its servable stored frame
    (`render.servable_frame_location` of its `locations`) when its `trace` counts no
    observations, else `None`, as it then counts nothing from a frame."""
    if _counts_recorded(trace):
        return None
    return servable_frame_location(locations, now=now)


def frame_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, max_rows: int
) -> list[str] | None:
    """The statistical variables with rows in the stored frame at `location`, as an analysis read records
    them (`LiveRootSource._stored_stat_vars`): its distinct `stat_var` cells as sorted bare
    dcids, a canonical frame read for that column alone. `None` when its bytes are gone.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame of more rows than `max_rows`, on its
            Parquet row count before any cell is decoded.
    """
    cells = _distinct_stat_vars(location, artifact_store=artifact_store, fold_max_rows=max_rows)
    return None if cells is None else _bare_stat_vars(cells)
