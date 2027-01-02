"""Where a frame ref's stored frame is, and its bytes, for `LiveFrameStore.load` and the pins.

v1 records are read first, and `datasets.v2_version` only on a v1 miss.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING, servable_frame_location
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.store_errors import store_answering
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.presentation.frames.admission import io_failure
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotInputsUnknown,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
)
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE

__all__ = [
    "NamedFileLocation",
    "canonical_location",
    "drawable_frame",
    "fetch_bytes",
    "resolve",
    "revoked_ids",
]

# No frame read reads it.
_V2_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NamedFileLocation(StoredArtifactLocation):
    """Read by name and checked against the SHA-256 in its version row. No artefact inventory row
    names it.
    """


def drawable_frame(stored: ServableVersion, *, now: datetime.datetime) -> StoredArtifactLocation:
    """The servable stored frame of `stored`, whose revocation the read already settled.

    Raises:
        FrameUnavailable: `expired` when no location is servable, `missing_rendering` when none has
            a canonical frame or frame1 document.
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
    """Uses the requested ids, even when the base was revoked."""
    detail = f"{spec_id!r} at content_version {content_version!r} was taken down"
    if reason is not None:
        detail += f": {reason}"
    return FrameUnavailable(reason="revoked", detail=detail)


def revoked_ids(deps, spec_id: str) -> tuple[str, ...]:
    """The ids whose revocation withdraws a ref naming `spec_id`: itself and any served ids bound to
    it.

    Fails closed: a quarantined id refuses `quarantined`, and a registry that cannot answer raises
    `SpecRegistryUnavailable` or `SpecRegistryStoreError`, both retryable 503.
    """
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
    """Resolve a frame ref to its stored version and servable frame location.

    `revoked_under` is read here unless the caller passes it.
    """
    now = deps.now()
    under = revoked_ids(deps, frame_ref.spec_id) if revoked_under is None else revoked_under
    found = resolve(deps, frame_ref, revoked_under=under, now=now)
    if isinstance(found, frame_record.V2Frame):
        kept: KeepingDeps | None = deps.keeping
        assert kept is not None, "a v2 frame is resolved only with keeping deps"
        return v2_location(
            lambda tier: kept.objects[tier].bucket,
            frame_ref,
            version=found.version,
            withdrawal=found.withdrawal,
            now=now,
        )
    return found, drawable_frame(found, now=now)


def resolve(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str], now: datetime.datetime
) -> ServableVersion | frame_record.V2Frame:
    """Raises:
    FrameUnavailable: `unknown` or `ops_unsupported` for an unrecorded ref, `revoked` for a
        revoked v1 version or base version, and `io` for a failed keyed read.
    """
    kept: KeepingDeps | None = deps.keeping
    try:
        return frame_record.resolve_frame(
            lambda: _v1_servable(deps, frame_ref, revoked_under=revoked_under, now=now),
            kept.store if kept is not None else None,
            version_id=frame_ref.content_version,
            dataset_ids=(frame_ref.spec_id,),
        )
    except SnapshotNotFound:
        raise _not_found(frame_ref) from None
    except frame_record.V2RecordUnreadable as exc:
        raise FrameUnavailable(reason="io", detail=str(exc)) from None


def _v1_servable(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str], now: datetime.datetime
) -> ServableVersion:
    """Raises `SnapshotNotFound` for no record, `revoked` for a withdrawn version, base or input,
    `unknown` for inputs that cannot be named, and `DatasetsStoreUnavailable` when the store cannot
    answer.
    """
    try:
        with store_answering("the check of a stored frame"):
            return read_servable_version(
                deps.snapshots,
                subject_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                now=now,
                revoked_under=revoked_under,
            )
    except SnapshotInputsUnknown as exc:
        raise FrameUnavailable(reason="unknown", detail=str(exc)) from None
    except SnapshotRevoked as exc:
        raise _revoked(
            spec_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reason=exc.reason,
        ) from None


def v1_location(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str]
) -> tuple[ServableVersion, StoredArtifactLocation]:
    """The v1 records alone, for the v1 frame a live share slot shows."""
    now = deps.now()
    try:
        stored = _v1_servable(deps, frame_ref, revoked_under=revoked_under, now=now)
    except SnapshotNotFound:
        raise _not_found(frame_ref) from None
    return stored, drawable_frame(stored, now=now)


def _not_found(frame_ref: FrameRef) -> FrameUnavailable:
    if frame_ref.spec_id.startswith("ops_"):
        return FrameUnavailable(
            reason="ops_unsupported",
            detail=(
                f"spec_id {frame_ref.spec_id!r} content_version "
                f"{frame_ref.content_version!r} names an Analysis Toolkit op-spec "
                "frame that was minted but not published to the platform"
            ),
        )
    return FrameUnavailable(
        reason="unknown",
        detail=(
            f"no stored version for spec_id {frame_ref.spec_id!r} content_version "
            f"{frame_ref.content_version!r}"
        ),
    )


def v2_location(
    bucket_of: Callable[[Tier], str],
    frame_ref: FrameRef,
    *,
    version: v2_versions.Version,
    withdrawal: v2_versions.Withdrawal | None,
    now: datetime.datetime,
) -> tuple[ServableVersion, NamedFileLocation]:
    """Raises:
    FrameUnavailable: `revoked` for a withdrawn or replaced version, `expired` past
        `expires_at`, and `missing_rendering` with no manifest or Parquet.
    """
    if withdrawal is not None:
        reason = withdrawal.reason
        if withdrawal.replaced_by is not None:
            reason += f"; replaced by {withdrawal.replaced_by}"
        raise _revoked(
            spec_id=frame_ref.spec_id, content_version=frame_ref.content_version, reason=reason
        )
    if version.expires_at is not None and version.expires_at <= now:
        raise FrameUnavailable(
            reason="expired",
            detail=(
                f"v2 version {version.version_id!r} of {version.dataset_id!r} expired at "
                f"{version.expires_at.isoformat()}"
            ),
        )
    recorded = version.files.get("parquet")
    if version.manifest is None or recorded is None:
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"v2 version {version.version_id!r} of {version.dataset_id!r} records no "
                "manifest or canonical Parquet"
            ),
        )
    stored = StoredVersion(
        subject_id=version.dataset_id,
        subject_kind="spec",
        content_version=version.version_id,
        schema_version=_V2_SCHEMA_VERSION,
        facts=version.record.facts(dataset_id=version.dataset_id, version_id=version.version_id),
        frame_sha256=_rows_sha256(version),
    )
    tier, object_name = keeping.file_location(version, "parquet")
    location = NamedFileLocation(
        artifact_digest=f"sha256:{recorded.sha256}",
        rendering_key=rendering_key(CANONICAL_FRAME_RENDERING),
        rendering=dict(CANONICAL_FRAME_RENDERING),
        media_type=CANONICAL_FRAME_MEDIA_TYPE,
        size_bytes=recorded.bytes,
        created_at=version.built_at,
        stored_at=version.kept_at or version.built_at,
        tier=tier.value,
        bucket=bucket_of(tier),
        object_name=object_name,
    )
    return ServableVersion(version=stored, servable=[location], aged_out=[]), location


def _rows_sha256(version: v2_versions.Version) -> str | None:
    rows_sha256 = version.facts.get("rows_sha256")
    return rows_sha256 if isinstance(rows_sha256, str) else None


def _fetch_named(deps, location: NamedFileLocation) -> bytes:
    kept: KeepingDeps | None = deps.keeping
    assert kept is not None, "a v2 location is resolved only with keeping deps"
    try:
        data = kept.objects[Tier(location.tier)].read(location.object_name)
    except ObjectMissing as exc:
        raise FrameUnavailable(
            reason="expired",
            detail=f"object {location.object_name!r} of the {location.tier} bucket is gone",
        ) from exc
    except Exception as exc:
        raise io_failure(action="fetching", digest=location.artifact_digest, exc=exc) from None
    if f"sha256:{hashlib.sha256(data).hexdigest()}" != location.artifact_digest:
        raise FrameUnavailable(
            reason="digest_mismatch",
            detail=f"object {location.object_name!r} does not hash to its recorded SHA-256",
        )
    return data


def fetch_bytes(deps, canonical: StoredArtifactLocation) -> bytes:
    if isinstance(canonical, NamedFileLocation):
        return _fetch_named(deps, canonical)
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
        raise io_failure(action="fetching", digest=canonical.artifact_digest, exc=exc) from None
