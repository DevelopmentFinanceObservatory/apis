"""Implements `ArtifactReferenceWriter` on `datasets.artifact_reference`.

References are unique by principal, digest, subject, version, and kind. A repeat pin leaves a live
row's `created_at` unchanged. A removed row is reactivated with a fresh timestamp. Database
failures and empty `RETURNING` results raise `DatasetsStoreUnavailable`, whose message gives the
principal as its `key_digest`, since a principal can name a component by its id.

`claim_reference_unless_revoked` checks the revocation of the version and of its base version,
under the subject id and every id in `revoked_under`, in the upsert statement, and under
`lock_version_links` checks that the version still links the digest, so a pin completes only
for a digest the version keeps. A pin naming a served id honours revocations under it, and a
pin naming a posted id passes both ids. No reference ends: the pin migration converts each to a
`hold` row (`dfo_apis.maintenance.pin_migration`), and the expiry of a v2 version reads the rows
that stand (`v2_versions.mark_expired_kept`). `holds_reference` asks whether any row, live
or removed, names a version.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import cast

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import lock_version_links
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import LIVE_SHARE_REFERENCE_KIND
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    ReferenceWrite,
    SnapshotRevoked,
    revoking_subjects_sql,
)
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

# The pin door writes `pin` to the free-text kind column.
PIN_REFERENCE_KIND = "pin"


def _revocations(
    subject_id: str, content_version: str, revoked_under: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    """The `FROM ... WHERE` clause selecting the revocations of a version and of the base
    version it collapses from, under `subject_id` and every id in `revoked_under`, and its
    parameters."""
    subjects = tuple(dict.fromkeys((subject_id, *revoked_under)))
    sql = (
        "FROM datasets.version_revocation "
        f"WHERE {revoking_subjects_sql(len(subjects))} AND (content_version = %s "
        "OR content_version = (SELECT base_content_version FROM datasets.version_record "
        "WHERE subject_id = %s AND content_version = %s))"
    )
    return sql, (*subjects, content_version, subject_id, content_version)


class LiveArtifactReferenceWriter:
    """`dfo_apis.stores.dataset_records.snapshot.ArtifactReferenceWriter` over a `DatasetStore`."""

    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def claim_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
    ) -> ReferenceWrite:
        failure: str | None = None
        revocations_sql, revocations_params = _revocations(
            subject_id, content_version, revoked_under
        )
        sqlstate: str | None = None
        row = None
        changed = False
        try:
            with self._store.transaction() as tx:
                # Under the lock, a re-render either replaced the link already, and this
                # refuses, or sees the pinned location this reference's caller wrote, and
                # keeps the link.
                lock_version_links(tx, subject_id=subject_id, content_version=content_version)
                linked = tx.fetch_one(
                    "SELECT 1 AS linked FROM datasets.version_artifact "
                    "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s "
                    "LIMIT 1",
                    (subject_id, content_version, artifact_digest),
                )
                if linked is None:
                    raise ArtifactNotFound(
                        id=subject_id,
                        content_version=content_version,
                        artifact_digest=artifact_digest,
                    )
                # Revocation check and upsert share a statement snapshot, and the check covers
                # the version and its base version. Removed rows reactivate. Live rows remain
                # unchanged and do not return any row.
                row = tx.fetch_one(
                    "INSERT INTO datasets.artifact_reference "
                    "(principal, artifact_digest, subject_id, content_version, reference_kind, "
                    "created_at) "
                    "SELECT %s, %s, %s, %s, %s, %s "
                    f"WHERE NOT EXISTS (SELECT 1 {revocations_sql}) "
                    "ON CONFLICT (principal, artifact_digest, subject_id, content_version, "
                    "reference_kind) DO UPDATE SET "
                    "created_at = excluded.created_at, removed_at = NULL "
                    "WHERE datasets.artifact_reference.removed_at IS NOT NULL "
                    "RETURNING created_at",
                    (
                        principal,
                        artifact_digest,
                        subject_id,
                        content_version,
                        reference_kind,
                        now,
                        *revocations_params,
                    ),
                )
                if row is None:
                    # The version's revocation wins over its base version's, and one under
                    # `subject_id` over one under another id.
                    revoked = tx.fetch_one(
                        f"SELECT reason {revocations_sql} "
                        "ORDER BY CASE WHEN content_version = %s THEN 0 ELSE 1 END, "
                        "CASE WHEN subject_id = %s THEN 0 ELSE 1 END LIMIT 1",
                        (*revocations_params, content_version, subject_id),
                    )
                    if revoked is not None:
                        raise SnapshotRevoked(
                            id=subject_id,
                            content_version=content_version,
                            reason=cast("str | None", revoked["reason"]),
                        )
                    row = tx.fetch_one(
                        "SELECT created_at FROM datasets.artifact_reference "
                        "WHERE principal = %s AND artifact_digest = %s AND subject_id = %s "
                        "AND content_version = %s AND reference_kind = %s "
                        "AND removed_at IS NULL",
                        (
                            principal,
                            artifact_digest,
                            subject_id,
                            content_version,
                            reference_kind,
                        ),
                    )
                else:
                    changed = True
        except (SnapshotRevoked, ArtifactNotFound):
            # Raised inside the `with` block above before any write, or after the insert
            # statement's WHERE NOT EXISTS suppressed it, so the rollback discards nothing.
            raise
        except Exception as exc:
            # Raise after leaving the handler so the wrapped error has no `__context__`.
            failure = (
                f"recording artifact_reference for pin digest {key_digest('pin', principal)} artifact_digest "
                f"{artifact_digest!r} subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            # Non-revoked writes should return a row. This typed error catches store anomalies.
            raise DatasetsStoreUnavailable(
                f"recording artifact_reference for pin digest {key_digest('pin', principal)} artifact_digest "
                f"{artifact_digest!r} subject_id {subject_id!r} content_version "
                f"{content_version!r} returned no row"
            )
        return ReferenceWrite(created_at=cast(datetime, row["created_at"]), changed=changed)

    def holds_reference(self, *, subject_id: str, content_version: str) -> bool:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT 1 FROM datasets.artifact_reference "
                    "WHERE subject_id = %s AND content_version = %s "
                    "AND reference_kind <> %s LIMIT 1",
                    (subject_id, content_version, LIVE_SHARE_REFERENCE_KIND),
                )
        except Exception as exc:
            failure = (
                f"reading artifact_reference for subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return row is not None
