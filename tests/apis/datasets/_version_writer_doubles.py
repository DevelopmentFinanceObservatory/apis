"""An in-memory version writer that records calls and trace IDs."""

from __future__ import annotations

from datetime import datetime

from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    NullVersionRecordWriter,
    VersionRecord,
    VersionWrite,
    WrittenVersion,
)


class RecordingVersionRecordWriter:
    """Record version calls for mint-door assertions without persisting them."""

    def __init__(self) -> None:
        self.records: list[VersionRecord] = []
        self.trace_ids: list[str | None] = []

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> None:
        self.records.append(record)
        self.trace_ids.append(trace_id)

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> str:
        return artifact.artifact_digest

    def write_inventory(self, entries, *, subject_id: str, content_version: str) -> None:
        pass

    def refuse_blocked(self, subject_id: str) -> datetime:
        return NullVersionRecordWriter().refuse_blocked(subject_id)

    def withheld_rows(self, *, read_at: datetime):
        return {}

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        self.record_version(write.record, trace_id=trace_id)
        return NullVersionRecordWriter().write_version(write, trace_id=trace_id)

    def record_rendering_names(self, names) -> None:
        pass
