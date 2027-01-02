"""The retention a Presentation reply states for the frame it draws.

It is advisory: a reply states `None` when it cannot be read, and answers the card as stored. A
collapse or cut states its frame's retention and never its base version's. A revocation under a
served id the ref does not name needs the spec registry, which these doors do not read, so such a
frame states retention while its load refuses `revoked`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from dfo_apis.datasets.models.manifest import RetentionModel
from dfo_apis.datasets.render.renditions import servable_frame_location, stored_frame_location
from dfo_apis.datasets.serving.builds import frame_record
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    LiveSnapshotReader,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    read_servable_version,
)
from dfo_data_tools.assembler.core.ports import FrameRef

__all__ = [
    "FrameStanding",
    "RetentionUnreadable",
    "frame_retention",
    "frame_standing",
    "stated_retention",
]

logger = logging.getLogger(__name__)


class RetentionUnreadable(Exception):
    """`taken_down` marks a revoked or withdrawn version."""

    def __init__(
        self, *, subject_id: str, content_version: str, reason: str, taken_down: bool = False
    ) -> None:
        self.taken_down = taken_down
        super().__init__(
            f"no retention for subject_id {subject_id!r} content_version {content_version!r}: "
            f"{reason}"
        )


def frame_retention(
    frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None
) -> dict[str, object] | None:
    """`None` for a door with no snapshot reader.

    Raises:
        RetentionUnreadable: The version has no record, is revoked or withdrawn, or links no frame.
        V2RecordUnreadable: The keyed v2 read after a v1 miss failed.
    """
    if snapshot_reader is None:
        return None
    now = utc_now()
    store = snapshot_reader.store if isinstance(snapshot_reader, LiveSnapshotReader) else None
    try:
        found = frame_record.resolve_frame(
            lambda: read_servable_version(
                snapshot_reader,
                subject_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                now=now,
            ),
            store,
            version_id=frame_ref.content_version,
            dataset_ids=(frame_ref.spec_id,),
        )
    except (SnapshotNotFound, SnapshotRevoked) as exc:
        raise RetentionUnreadable(
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason=str(exc),
            taken_down=isinstance(exc, SnapshotRevoked),
        ) from exc
    if isinstance(found, frame_record.V2Frame):
        return _v2_retention(frame_ref, found)
    servable = found
    frame = servable_frame_location(servable.servable, now=now) or stored_frame_location(
        servable.aged_out
    )
    if frame is None:
        raise RetentionUnreadable(
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason="it links no stored frame",
        )
    if frame.tier == Tier.pinned.value:
        retention = RetentionModel(pinned=True)
    else:
        retention = RetentionModel(
            pinned=False, held_until=frame.stored_at + WORKING_TIER_RETENTION
        )
    return retention.model_dump(mode="json")


def _v2_retention(frame_ref: FrameRef, found: frame_record.V2Frame) -> dict[str, object]:
    """Raises:
    RetentionUnreadable: The version is withdrawn.
    """
    if found.withdrawal is not None:
        raise RetentionUnreadable(
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason=f"it was withdrawn: {found.withdrawal.reason}",
            taken_down=True,
        )
    expires_at = found.version.expires_at
    retention = (
        RetentionModel(pinned=True)
        if expires_at is None
        else RetentionModel(pinned=False, held_until=expires_at)
    )
    return retention.model_dump(mode="json")


@dataclass(frozen=True, slots=True)
class FrameStanding:
    """`retention` and `taken_down` are `None` when unstated or not taken down."""

    retention: dict[str, object] | None
    taken_down: str | None = None
    known: bool = True


def stated_retention(
    frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None
) -> dict[str, object] | None:
    """Never refuses, for a reply that states a card's frame."""
    return frame_standing(frame_ref, snapshot_reader=snapshot_reader).retention


def _withdrawn_without_record(
    frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None
) -> bool:
    """A withdrawal outlives the version's row."""
    if not isinstance(snapshot_reader, LiveSnapshotReader):
        return False
    with snapshot_reader.store.transaction() as tx:
        return v2_versions.get_withdrawal(tx, frame_ref.content_version) is not None


def frame_standing(frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None) -> FrameStanding:
    """Never raises."""
    try:
        try:
            retention = frame_retention(frame_ref, snapshot_reader=snapshot_reader)
        except RetentionUnreadable as exc:
            if exc.taken_down or _withdrawn_without_record(
                frame_ref, snapshot_reader=snapshot_reader
            ):
                return FrameStanding(retention=None, taken_down=str(exc))
            return FrameStanding(retention=None)
        return FrameStanding(retention=retention, known=retention is not None)
    except Exception:
        # Retention is advisory, so a store that cannot answer leaves the reply with none.
        logger.warning(
            "retention of %s at %s could not be read",
            frame_ref.spec_id,
            frame_ref.content_version,
            exc_info=True,
        )
        return FrameStanding(retention=None, known=False)
