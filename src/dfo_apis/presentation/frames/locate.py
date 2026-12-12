from __future__ import annotations

import datetime
from collections.abc import Sequence

from dfo_apis.datasets.render.renditions import servable_frame_location
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.presentation.frames.admission import _io_failure
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable

__all__ = [
    "canonical_location",
    "drawable_frame",
    "fetch_bytes",
    "revoked_ids",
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


def revoked_ids(deps, spec_id: str) -> tuple[str, ...]:
    """The ids whose revocation withdraws a frame ref naming `spec_id`, as for a Datasets
    request: a ref naming a served id honours revocations under it, and a ref naming a
    posted id honours revocations under the posted id and every served id the registry
    binds to it (`dfo_apis.datasets.wire.records.subject_ids.served_subject_ids`). An id no definition
    registers, such as an `ops_` op-spec, has no served id, nor does any id when the store
    has no spec reader.

    The check fails closed: a quarantined id, or a quarantined served id bound to it,
    refuses `quarantined`, and a registry that cannot answer raises
    `SpecRegistryUnavailable` or `SpecRegistryStoreError`, which the doors answer as
    retryable 503."""
    if deps.spec_reader is None:
        return ()
    try:
        return served_subject_ids(spec_id, spec_reader=deps.spec_reader)
    except SpecNotFound:
        return ()
    except IdentityQuarantined as exc:
        raise FrameUnavailable(reason="quarantined", detail=str(exc)) from None


def canonical_location(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str] | None = None
) -> tuple[ServableVersion, StoredArtifactLocation]:
    """Resolve a frame ref to its stored version and servable stored frame location in one
    `read_servable_version` transaction, the check the snapshot door makes. A missing
    `spec_` row is `unknown`. A missing `ops_` row is `ops_unsupported` until published.
    Revocation of the requested or base version yields `revoked`, under the ref's id and,
    for a ref naming a posted id, its served id too (`revoked_ids`, read here unless the
    caller passes `revoked_under`). The stored frame is the version's `drawable_frame`.
    """
    now = deps.now()
    try:
        stored = read_servable_version(
            deps.snapshots,
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            now=now,
            revoked_under=(
                revoked_ids(deps, frame_ref.spec_id) if revoked_under is None else revoked_under
            ),
        )
    except SnapshotNotFound:
        if frame_ref.spec_id.startswith("ops_"):
            raise FrameUnavailable(
                reason="ops_unsupported",
                detail=(
                    f"spec_id {frame_ref.spec_id!r} content_version "
                    f"{frame_ref.content_version!r} names an Analysis Toolkit op-spec "
                    "frame that was minted but not published to the platform"
                ),
            ) from None
        raise FrameUnavailable(
            reason="unknown",
            detail=(
                f"no stored version for spec_id {frame_ref.spec_id!r} content_version "
                f"{frame_ref.content_version!r}"
            ),
        ) from None
    except SnapshotRevoked as exc:
        raise _revoked(
            spec_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason=exc.reason,
        ) from None

    return stored, drawable_frame(stored, now=now)


def fetch_bytes(deps, canonical: StoredArtifactLocation) -> bytes:
    try:
        return deps.artifacts.get(
            artifact_digest=canonical.artifact_digest, tier=Tier(canonical.tier)
        )
    except ArtifactIntegrityError as exc:
        raise FrameUnavailable(
            reason="digest_mismatch",
            detail=f"artifact_digest {canonical.artifact_digest!r} failed integrity verification",
        ) from exc
    except ArtifactNotFoundError as exc:
        raise FrameUnavailable(
            reason="expired",
            detail=f"artifact_digest {canonical.artifact_digest!r} is no longer stored",
        ) from exc
    except Exception as exc:
        # Transport/driver failure -- see `_io_failure`.
        raise _io_failure(action="fetching", digest=canonical.artifact_digest, exc=exc) from None
