"""A v2 version as v1's stored doors serve it: the version door
(`GET /api/datasets/{id}/{cv}`), its observations door and the download link each listed file
names (`/api/datasets/{id}/{cv}/files/{digest}`).

A door reads the v1 records first. When they have no such version (`SnapshotNotFound`, or
`SpecNotFound` for an id the registry does not know) and `datasets.v2_version` has a row of
`cv` whose `dataset_id` is the path id, the door answers from that row (`v1_or_v2`). No
setting gates it. The doors look for the row only once any v2 version exists
(`dfo_apis.datasets.doors.deps.Deps.stored_v2_files`), so before then a v1 miss does not make a v2 query
and answers its v1 refusal. The row's `manifest` gives the version's facts as
v1's version record stores them (`snapshot.manifest_facts_from_document`), and its canonical
Parquet and its CSV are the version's two servable locations (`V2FileLocation`), in the bucket
`keeping.file_location` names and listed under `sha256:<files[format].sha256>`. The Parquet is
the canonical frame (`CANONICAL_FRAME_RENDERING`). The CSV has the frame's columns and the
enrichment columns of each role (`builds.files`), so it is listed under
`{"format": "csv", "bundle": false, "layout": "frame"}`.

A withdrawn version refuses `snapshot_revoked`, and a version past its `expires_at`
`artifact_expired`, as v1 refuses a revoked and an expired version. A row with no `manifest`
cannot state its facts, so the door answers `snapshot_not_found` as it does with no row.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING, FRAME_LAYOUT, LAYOUT_KEY
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired, SpecNotFound
from dfo_apis.datasets.wire.models.manifest import RetentionModel
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    ServableVersion,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    manifest_facts_from_document,
)
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

__all__ = [
    "CSV_RENDERING",
    "V2FileLocation",
    "V2Files",
    "read_v2_file",
    "servable_v2_version",
    "v1_or_v2",
    "v2_retention",
]

# The definition schema version a v2 version's `StoredVersion` states. No door reads it.
_V2_SCHEMA_VERSION = 1

CSV_RENDERING: Mapping[str, object] = {"format": "csv", "bundle": False, LAYOUT_KEY: FRAME_LAYOUT}
"""The rendering a v2 version's CSV is listed under."""

_RENDERINGS: Mapping[v2_versions.FileFormat, tuple[Mapping[str, object], str]] = {
    "parquet": (CANONICAL_FRAME_RENDERING, CANONICAL_FRAME_MEDIA_TYPE),
    "csv": (CSV_RENDERING, "text/csv"),
}


@dataclass(frozen=True)
class V2Files:
    """What the v1 stored doors read a v2 version through: the dataset store with
    `datasets.v2_version`, and the reads by object name of each bucket
    (`LiveArtifactStore.named_objects`)."""

    store: DatasetStore
    objects: Mapping[Tier, NamedReads]


@dataclass(frozen=True)
class V2FileLocation(StoredArtifactLocation):
    """A v2 version's file, read by `object_name` from `tier`'s bucket and checked against the
    SHA-256 its version row records, the hex of `artifact_digest`. No artefact inventory row
    names it. `released` says the version was kept and every `hold` row on it has ended, so its
    `expires_at` runs although its files are still in the pinned bucket."""

    released: bool = False


def v1_or_v2[T](
    read_v1: Callable[[], T],
    read_v2: Callable[[ServableVersion], T],
    *,
    files: Callable[[], V2Files | None],
    id: str,
    content_version: str,
    now: Callable[[], datetime.datetime],
) -> T:
    """`read_v1()`, or `read_v2` of the v2 version `servable_v2_version` reads when the v1
    records have no such version. `files` and `now` are read only then. With no v2 files, or
    no v2 row either, the v1 refusal stands."""
    try:
        return read_v1()
    except (SpecNotFound, SnapshotNotFound) as exc:
        missing = exc
    v2_files = files()
    if v2_files is None:
        raise missing
    stored = servable_v2_version(v2_files, id=id, content_version=content_version, now=now())
    if stored is None:
        raise missing
    return read_v2(stored)


def servable_v2_version(
    files: V2Files, *, id: str, content_version: str, now: datetime.datetime
) -> ServableVersion | None:
    """The v2 version `content_version` of the dataset `id` as a servable v1 version, or `None`
    when `datasets.v2_version` has no such row or the row has no `manifest`.

    Raises:
        SnapshotRevoked: The version is withdrawn.
        ArtifactExpired: The version is past its `expires_at`.
        SpecRegistryUnavailable: The store had no connection free in time (retryable 503).
        SpecRegistryStoreError: The store failed (503), as the door answers a failed spec read.
    """
    failure: str | None = None
    unavailable = False
    try:
        with files.store.transaction() as tx:
            version = v2_versions.get_version(tx, content_version)
            withdrawal = (
                v2_versions.get_withdrawal(tx, content_version)
                if version is not None and version.dataset_id == id
                else None
            )
    except PoolTimeoutError as exc:
        failure = f"reading version {content_version!r} failed: {safe_diagnostics(exc)}"
        unavailable = True
    except Exception as exc:
        failure = f"reading version {content_version!r} failed: {safe_diagnostics(exc)}"
    if failure is not None:
        # As the spec registry reader answers its store failure on these doors.
        if unavailable:
            raise SpecRegistryUnavailable(failure)
        raise SpecRegistryStoreError(failure)
    if version is None or version.dataset_id != id:
        return None
    if withdrawal is not None:
        reason = withdrawal.reason
        if withdrawal.replaced_by is not None:
            reason += f"; replaced by {withdrawal.replaced_by}"
        raise SnapshotRevoked(id=id, content_version=content_version, reason=reason)
    if version.expires_at is not None and version.expires_at <= now:
        raise ArtifactExpired(id=id, content_version=content_version)
    if version.manifest is None:
        return None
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
    locations: list[StoredArtifactLocation] = [
        _location(files, version, format_, now=now)
        for format_ in _RENDERINGS
        if format_ in version.files
    ]
    return ServableVersion(version=stored, servable=locations, aged_out=[])


def _location(
    files: V2Files,
    version: v2_versions.Version,
    format_: v2_versions.FileFormat,
    *,
    now: datetime.datetime,
) -> V2FileLocation:
    recorded = version.files[format_]
    rendering, media_type = _RENDERINGS[format_]
    tier, object_name = keeping.file_location(version, format_)
    return V2FileLocation(
        artifact_digest=f"sha256:{recorded.sha256}",
        rendering_key=rendering_key(rendering),
        rendering=dict(rendering),
        media_type=media_type,
        size_bytes=recorded.bytes,
        created_at=version.built_at,
        stored_at=_retention_start(version, now=now),
        tier=tier.value,
        bucket=files.objects[tier].bucket,
        object_name=object_name,
        released=_released(version),
    )


def _released(version: v2_versions.Version) -> bool:
    """Whether the version is kept, has no `hold` row, and is not cited (so it has an expiry)."""
    return (
        version.kept_at is not None
        and version.released_at is not None
        and version.expires_at is not None
    )


def _retention_start(version: v2_versions.Version, *, now: datetime.datetime) -> datetime.datetime:
    """The `stored_at` v1's working-tier retention judges a location by, set so that it ends
    where the version's `expires_at` does. A kept version that still has a `hold` row is in the pinned
    tier, which v1 never ages, and an unkept one with no `expires_at` does not expire, so both
    start now. A released version expires like an unkept one."""
    if (version.kept_at is None or _released(version)) and version.expires_at is not None:
        return version.expires_at - WORKING_TIER_RETENTION
    return now


def _rows_sha256(version: v2_versions.Version) -> str | None:
    rows_sha256 = version.facts.get("rows_sha256")
    return rows_sha256 if isinstance(rows_sha256, str) else None


def v2_retention(stored: ServableVersion) -> RetentionModel:
    """How long the v2 version `stored` can be fetched: pinned while kept and not released, else
    until its `expires_at`, which its locations' `stored_at` encodes (`_retention_start`)."""
    if any(
        location.tier == Tier.pinned.value
        and not (isinstance(location, V2FileLocation) and location.released)
        for location in stored.servable
    ):
        return RetentionModel(pinned=True)
    if not stored.servable:
        return RetentionModel(pinned=False)
    return RetentionModel(
        pinned=False,
        held_until=max(location.stored_at for location in stored.servable) + WORKING_TIER_RETENTION,
    )


def read_v2_file(files: V2Files, location: V2FileLocation) -> bytes:
    """The bytes of a v2 version's file, read by name from its tier's bucket.

    Raises:
        ArtifactNotFoundError: The bucket has no object under the name.
        ArtifactIntegrityError: The bytes do not hash to the recorded SHA-256.
    """
    tier = Tier(location.tier)
    try:
        data = files.objects[tier].read(location.object_name)
    except ObjectMissing as exc:
        raise ArtifactNotFoundError(digest=location.artifact_digest, tier=tier) from exc
    computed = f"sha256:{hashlib.sha256(data).hexdigest()}"
    if computed != location.artifact_digest:
        raise ArtifactIntegrityError(
            digest=location.artifact_digest, tier=tier, computed_digest=computed
        )
    return data
