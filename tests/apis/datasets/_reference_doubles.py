"""Test double for the reference writer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from dfo_apis.stores.dataset_records.snapshot import ArtifactReferenceWriter, ReferenceWrite


@dataclass
class FakeArtifactReferenceWriter(ArtifactReferenceWriter):
    """Keeps the first write's time for each reference."""

    records: dict[tuple[str, str, str, str, str], datetime] = field(default_factory=dict)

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
        key = (principal, artifact_digest, subject_id, content_version, reference_kind)
        changed = key not in self.records
        return ReferenceWrite(created_at=self.records.setdefault(key, now), changed=changed)

    def holds_reference(self, *, subject_id: str, content_version: str) -> bool:
        return any(key[2:4] == (subject_id, content_version) for key in self.records)
