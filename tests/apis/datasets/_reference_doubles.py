"""Test doubles for the Dataset artefact stores."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    ArtifactReferenceWriter,
    SnapshotRevoked,
)


@dataclass
class FakeArtifactReferenceWriter(ArtifactReferenceWriter):
    """Live references keep `created_at`; soft-deleted references reactivate with a new time.

    `record_reference_unless_revoked` reads `revoked` and `unlinked` at call time for
    copy-window tests.
    """

    records: dict[tuple[str, str, str, str, str], datetime] = field(default_factory=dict)
    removed_at: dict[tuple[str, str, str, str, str], datetime | None] = field(default_factory=dict)
    revoked: dict[tuple[str, str], str | None] = field(default_factory=dict)
    unlinked: set[tuple[str, str, str]] = field(default_factory=set)

    def record_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> datetime:
        key = (principal, artifact_digest, subject_id, content_version, reference_kind)
        if key not in self.records or self.removed_at.get(key) is not None:
            self.records[key] = now
            self.removed_at[key] = None
        return self.records[key]

    def record_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
        require_link: bool = True,
    ) -> datetime:
        for subject in (subject_id, *revoked_under):
            if (subject, content_version) in self.revoked:
                raise SnapshotRevoked(
                    id=subject_id,
                    content_version=content_version,
                    reason=self.revoked[(subject, content_version)],
                )
        if require_link and (subject_id, content_version, artifact_digest) in self.unlinked:
            raise ArtifactNotFound(
                id=subject_id, content_version=content_version, artifact_digest=artifact_digest
            )
        return self.record_reference(
            principal=principal,
            artifact_digest=artifact_digest,
            subject_id=subject_id,
            content_version=content_version,
            reference_kind=reference_kind,
            now=now,
        )

    def soft_delete(self, key: tuple[str, str, str, str, str], *, removed_at: datetime) -> None:
        self.removed_at[key] = removed_at


class AlwaysRaisingArtifactReferenceWriter(FakeArtifactReferenceWriter):
    """Raises `DatasetsStoreUnavailable` on every reference write."""

    def record_reference(self, **kwargs):
        raise DatasetsStoreUnavailable("exemplar diagnostics")


class FlakyOnceArtifactReferenceWriter(FakeArtifactReferenceWriter):
    """Fails once, then records references through the idempotent fake."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def record_reference(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise DatasetsStoreUnavailable("exemplar diagnostics")
        return super().record_reference(**kwargs)


class BlockingFakeArtifactReferenceWriter(FakeArtifactReferenceWriter):
    """Blocks reference writes on events so tests can fill the executor deterministically."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def record_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> datetime:
        self.entered.set()
        self.release.wait(timeout=5.0)
        return super().record_reference(
            principal=principal,
            artifact_digest=artifact_digest,
            subject_id=subject_id,
            content_version=content_version,
            reference_kind=reference_kind,
            now=now,
        )
