"""The retention a Manifest reports, which is how long its version can still be fetched.

Every file of a version renders from one of its serving frames
(`recorded_rendering.serving_frames`), tried in order: a raw version's frame; a derived
version's (`StoredVersion.base_content_version` set: a groupby collapse or a party-totals cut)
frame, then its base version's, or its base version's alone when the record cannot say what
its frame has. Each serving frame's retention is that of the frame `retained_frame_location`
gives, which the pin door also promotes. The version stays fetchable until its last serving frame
ages, so it reports pinned when any serving frame is pinned, else the latest of their guarantees.
A pinned frame has no expiry. A working frame is guaranteed until
`WORKING_TIER_RETENTION` after its `stored_at`. Inside retention a download signs the stored
copy and stores nothing, so `stored_at` stays. A download of the frame itself after that point,
while its bytes survive, renews it (`doors.files.renew_and_resolve`) and restarts the clock.
Past that point the frame also renews, by a server-side copy, when a render reads it
(`doors.files.render_version_from_frame`). That happens when the file selector renders a file the
version has no surviving copy of, and when a link click finds its file's bytes gone. When
the frame's bytes are gone too, both refuse `artifact_expired`. A definition GET or a mint over
an aged frame builds the data from upstream, and a build of unchanged data uploads the frame
again, which restarts its clock. The snapshot and observations routes refuse `artifact_expired`
once no listed file of the version is in retention, whatever the frame's bytes.

A version none of whose serving frames links a frame renders nothing, so it reports on that version's
listed data artefacts instead: pinned when one is pinned, else the latest of their 30-day guarantees.

Each Manifest door sets `Manifest.retention` on its response inside the executor call that
builds it: the mint, definition, snapshot and operation doors. No stored body has it, since
the field defaults to `None` and `manifest.version_document` leaves it out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import cast

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.render.recorded_rendering import serving_frames
from dfo_apis.datasets.render.renditions import (
    servable_frame_location,
    stored_frame_location,
)
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.wire.models.manifest import Manifest, RetentionModel
from dfo_apis.datasets.wire.records.artifact_delivery import LISTABLE_MEDIA_TYPES
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    SnapshotReader,
    StoredArtifactLocation,
)


class RetentionUnreadable(Exception):
    """The version a door only served has no record, or has neither a frame nor a listed data
    artefact, so no retention can be stated. A door maps it to `internal_error`. `taken_down`
    says the version was revoked or withdrawn."""

    def __init__(
        self, *, subject_id: str, content_version: str, reason: str, taken_down: bool = False
    ) -> None:
        self.subject_id = subject_id
        self.content_version = content_version
        self.taken_down = taken_down
        super().__init__(
            f"no retention for subject_id {subject_id!r} content_version {content_version!r}: "
            f"{reason}"
        )


def _retention_of(locations: Sequence[StoredArtifactLocation]) -> RetentionModel:
    if any(location.tier == Tier.pinned.value for location in locations):
        return RetentionModel(pinned=True)
    stored_at = max(location.stored_at for location in locations)
    return RetentionModel(pinned=False, held_until=stored_at + WORKING_TIER_RETENTION)


def retained_frame_location(
    locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The frame among a version's `locations` whose retention the version reports. That is its
    servable frame (`render.servable_frame_location`), so a pinned copy wins, else its stored
    frame over aged locations (`render.stored_frame_location`), the one a renewal would renew."""
    return servable_frame_location(locations, now=now) or stored_frame_location(locations)


def version_retention(
    reader: SnapshotReader, *, subject_id: str, content_version: str, now: datetime
) -> RetentionModel:
    """The retention of the version at `content_version` under `subject_id`, over its serving
    frames judged servable at `now`. One transaction reads the version and its locations, and a
    derived version's base locations take a second.

    Raises `RetentionUnreadable` when the version has no record, or links neither a frame nor
    a listed data artefact."""
    state = reader.read_version_state(subject_id, content_version)
    if state is None:
        raise RetentionUnreadable(
            subject_id=subject_id, content_version=content_version, reason="no version record"
        )
    renderings = [location.rendering for location in state.locations]
    frames: list[StoredArtifactLocation] = []
    for serving in serving_frames(state.version, renderings=renderings):
        locations = (
            state.locations
            if serving.content_version == content_version
            else reader.read_artifact_locations(subject_id, serving.content_version)
        )
        frame = retained_frame_location(locations, now=now)
        if frame is not None:
            frames.append(frame)
    if frames:
        return _retention_of(frames)

    data = [
        location
        for location in state.locations
        if location.media_type in LISTABLE_MEDIA_TYPES
        and not is_statistics_rendering(location.rendering)
    ]
    if not data:
        raise RetentionUnreadable(
            subject_id=subject_id,
            content_version=content_version,
            reason="it links no frame and no data artifact",
        )
    return _retention_of(data)


def with_retention(
    manifest: Manifest, *, subject_id: str, reader: SnapshotReader, now: datetime
) -> Manifest:
    """`manifest` with the retention of its version, recorded under `subject_id`, read under
    the `retention` timing phase."""
    with phase("retention"):
        retention = version_retention(
            reader, subject_id=subject_id, content_version=manifest.content_version, now=now
        )
    return manifest.model_copy(update={"retention": retention})


def retaining[T](fn: Callable[..., T], *, reader: SnapshotReader, now: Clock) -> Callable[..., T]:
    """`fn`, whose Manifest results include their version's retention (`with_retention`), read
    under the manifest's `definition.spec_id`, the id every version a definition build serves
    is recorded under. Other results pass through unchanged."""

    def call(*args: object, **kwargs: object) -> T:
        result = fn(*args, **kwargs)
        if not isinstance(result, Manifest):
            return result
        retained = with_retention(
            result, subject_id=result.definition.spec_id, reader=reader, now=now()
        )
        return cast(T, retained)

    return call
