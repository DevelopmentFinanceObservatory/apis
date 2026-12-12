from __future__ import annotations

import datetime

from dfo_apis.datasets.render.renditions import servable_frame_location
from dfo_apis.stores.dataset_records.snapshot import ServableVersion, StoredArtifactLocation
from dfo_data_tools.assembler.core.ports import FrameUnavailable

__all__ = [
    "drawable_frame",
]


def drawable_frame(stored: ServableVersion, *, now: datetime.datetime) -> StoredArtifactLocation:
    """The servable stored frame of the version `stored` at `now`
    (`dfo_apis.datasets.render.renditions.servable_frame_location`), the one `LiveFrameStore.load` reads, for
    a dataset and an `ops_` version alike. The version is read already, so its revocation is
    settled.

    Raises:
        FrameUnavailable: `expired` when no location of the version is servable, as for a
            version whose working links aged out, and `missing_rendering` when no servable
            location has a canonical frame or a frame1 document.
    """
    version = stored.version
    if not stored.servable:
        raise FrameUnavailable(
            reason="expired",
            detail=(
                f"no servable artifact location for spec_id {version.subject_id!r} "
                f"content_version {version.content_version!r}"
            ),
        )
    canonical = servable_frame_location(stored.servable, now=now)
    if canonical is None:
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"no servable stored frame for spec_id {version.subject_id!r} "
                f"content_version {version.content_version!r}"
            ),
        )
    return canonical


def _revoked(*, spec_id: str, content_version: str, reason: str | None) -> FrameUnavailable:
    """Build a revoked-frame refusal using the requested IDs, including when its base was
    revoked.
    """
    detail = f"{spec_id!r} at content_version {content_version!r} was taken down"
    if reason is not None:
        detail += f": {reason}"
    return FrameUnavailable(reason="revoked", detail=detail)
