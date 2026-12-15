"""Where a frame ref's stored frame is, and its bytes, for `LiveFrameStore.load` and the pins.

A v1 ref resolves through the version record and the artefact locations linked to it
(`read_servable_version`), and its bytes are read by digest.

With the store's keeping deps set and v2 state in the dataset store
(`dfo_apis.stores.database.v2_state.v2_state_exists`), a ref whose version is a row of
`datasets.v2_version` for its `spec_id` resolves from that row, whatever `DFO_V2_KEEPING` says:
its `manifest` gives the version's facts as v1's version record stores them
(`snapshot.manifest_facts_from_document`), and its canonical Parquet, read by object name from
the bucket `keeping.file_location` gives, is its stored frame (`NamedFileLocation`). A
`withdrawal` row refuses `revoked`, and a version past its `expires_at`, or whose Parquet has
gone, refuses `expired`. Before any v2 version exists, or for any other version, every ref takes
the v1 path (`v1_location`), and before any v2 version exists no other v2 query is made.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING, servable_frame_location
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.presentation.frames.admission import io_failure
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_state, v2_versions
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    manifest_facts_from_document,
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
    "revoked_ids",
    "v1_location",
]

# The definition schema version a v2 version's `StoredVersion` states. No frame read reads it.
_V2_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NamedFileLocation(StoredArtifactLocation):
    """A v2 version's canonical Parquet, read by `object_name` from `tier`'s bucket
    (`KeepingDeps.objects`) and checked against the SHA-256 its version row records, the
    hex of `artifact_digest`. No artefact inventory row names it."""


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


def _v2_keeping(deps) -> KeepingDeps | None:
    """The store's keeping deps once any v2 version exists (`v2_state.v2_state_exists`), else
    `None`. A store that cannot answer refuses `io`."""
    kept: KeepingDeps | None = deps.keeping
    if kept is None:
        return None
    try:
        exists = v2_state.v2_state_exists(kept.store)
    except Exception as exc:
        raise FrameUnavailable(
            reason="io", detail=f"reading whether v2 state exists raised {type(exc).__name__}"
        ) from None
    return kept if exists else None


def canonical_location(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str] | None = None
) -> tuple[ServableVersion, StoredArtifactLocation]:
    """Resolve a frame ref to its stored version and servable stored frame location in one
    `read_servable_version` transaction, the check the snapshot door makes. A missing
    `spec_` row is `unknown`. A missing `ops_` row is `ops_unsupported` until published.
    Revocation of the requested or base version yields `revoked`, under the ref's id and,
    for a ref naming a posted id, its served id too (`revoked_ids`, read here unless the
    caller passes `revoked_under`). The stored frame is the version's `drawable_frame`.
    A v2 version resolves from its row instead (`v2_location`), once any v2 version exists.
    """
    if (kept := _v2_keeping(deps)) is not None and (
        found := v2_version(kept.store, frame_ref)
    ) is not None:
        return v2_location(
            lambda tier: kept.objects[tier].bucket,
            frame_ref,
            version=found[0],
            withdrawal=found[1],
            now=deps.now(),
        )
    return v1_location(deps, frame_ref, revoked_under=revoked_under)


def v1_location(
    deps, frame_ref: FrameRef, *, revoked_under: Sequence[str] | None = None
) -> tuple[ServableVersion, StoredArtifactLocation]:
    """`canonical_location` on the v1 records alone, with no v2 query: the path of a pin
    that does not keep a v2 version, as every pin while `DFO_V2_KEEPING` is off, and of a release of
    a ref no v2 version row names."""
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


def v2_version(
    store: DatasetStore, frame_ref: FrameRef
) -> tuple[v2_versions.Version, v2_versions.Withdrawal | None] | None:
    """The v2 version row of the ref's `content_version` under its `spec_id`, with its
    withdrawal, from one transaction, or `None` when there is no such row. A store that
    cannot answer refuses `io`."""
    try:
        with store.transaction() as tx:
            version = v2_versions.get_version(tx, frame_ref.content_version)
            if version is None or version.dataset_id != frame_ref.spec_id:
                return None
            return version, v2_versions.get_withdrawal(tx, version.version_id)
    except Exception as exc:
        raise FrameUnavailable(
            reason="io",
            detail=(
                f"reading v2 version {frame_ref.content_version!r} of {frame_ref.spec_id!r} "
                f"raised {type(exc).__name__}"
            ),
        ) from None


def v2_location(
    bucket_of: Callable[[Tier], str],
    frame_ref: FrameRef,
    *,
    version: v2_versions.Version,
    withdrawal: v2_versions.Withdrawal | None,
    now: datetime.datetime,
) -> tuple[ServableVersion, NamedFileLocation]:
    """The `StoredVersion` a v2 version's row gives, its facts from the row's `manifest`, and
    its canonical Parquet as its one servable location, in the bucket `bucket_of` names for the
    tier `keeping.file_location` gives.

    Raises:
        FrameUnavailable: `revoked` for a withdrawn or replaced version, `expired` for one past
            its `expires_at`, and `missing_rendering` for one whose row has no manifest or no
            Parquet file.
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
        facts=manifest_facts_from_document(
            version.manifest, subject_id=version.dataset_id, content_version=version.version_id
        ),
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
    """The bytes of a v2 version's Parquet, read by name from its tier's bucket."""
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
        # Transport/driver failure -- see `io_failure`.
        raise io_failure(action="fetching", digest=canonical.artifact_digest, exc=exc) from None
