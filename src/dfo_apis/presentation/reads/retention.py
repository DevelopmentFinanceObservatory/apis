"""The retention a Presentation reply states for the frame it draws.

A card draws its version's stored frame, so the retention stated is that frame's, read as
`dfo_apis.presentation.frames.frame_store.LiveFrameStore.load` reads it: one `read_servable_version` transaction,
which refuses a revoked version or a revoked base version, then the version's servable stored
frame (`dfo_apis.datasets.render.renditions.servable_frame_location`). A pinned frame states `pinned`. A
working frame states `held_until`, `WORKING_TIER_RETENTION` after DFO stored it. A frame that
aged out of the working tier states the `held_until` that has passed, so the reply says when it
stopped loading. A collapse or cut version states its frame's retention and never its base
version's, since a card loads only its frame.

A frame v1 does not record, read through a live snapshot reader, states its
`datasets.v2_version` row's retention (`frame_record.resolve_frame`): a withdrawn version has none, a version with no `expires_at`, kept under a live `hold` row
or cited, states `pinned`, and any other states `held_until` its `expires_at`.

Retention is advisory on a read, a create, a render and a share history: a reply states `None`
when the version has no record, is revoked, links no stored frame, or the Datasets store cannot
answer, and answers the card as stored. A revocation under a served id the frame ref does not
name is checked through the spec registry, which these doors do not read, so retention states
such a frame while its load refuses `revoked`.

A share's slot card reads its frame's standing with the same read (`frame_standing`), because the
card's stored read loads no frame and would otherwise show the values of one taken down.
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
    """A version with no record or no stored frame, or one that was revoked or withdrawn
    (`taken_down`), so no retention can be stated."""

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
    """The wire retention of the stored frame `frame_ref` names, by the rule the module
    docstring states, or `None` for a door with no snapshot reader.

    Raises:
        RetentionUnreadable: The version has no record, is revoked or withdrawn, or links no
            stored frame.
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
    """The wire retention of a v2 version, by the rule the module docstring states.

    Raises:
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
    """What a reply states of a frame it draws without loading it: its retention, `None` when it
    cannot be stated, why the frame was taken down, `None` when it was not, and whether the
    Datasets store answered."""

    retention: dict[str, object] | None
    taken_down: str | None = None
    known: bool = True


def stated_retention(
    frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None
) -> dict[str, object] | None:
    """`frame_retention`, or `None` when it cannot be read for any reason, for a reply that
    states a card's frame rather than refusing over it."""
    return frame_standing(frame_ref, snapshot_reader=snapshot_reader).retention


def _withdrawn_without_record(
    frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None
) -> bool:
    """Whether a version with no servable record has a withdrawal, which outlives the version's
    row."""
    if not isinstance(snapshot_reader, LiveSnapshotReader):
        return False
    with snapshot_reader.store.transaction() as tx:
        return v2_versions.get_withdrawal(tx, frame_ref.content_version) is not None


def frame_standing(frame_ref: FrameRef, *, snapshot_reader: SnapshotReader | None) -> FrameStanding:
    """The standing of the stored frame `frame_ref` names, which never raises."""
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
        # Retention is advisory, so a Datasets store that cannot answer leaves the card's
        # reply standing with none, as every other failure to read it does.
        logger.warning(
            "retention of %s at %s could not be read",
            frame_ref.spec_id,
            frame_ref.content_version,
            exc_info=True,
        )
        return FrameStanding(retention=None, known=False)
