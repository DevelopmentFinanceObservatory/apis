"""Rows version 1 wrote, inserted as they stand for tests of what this build reads of them.

Each function is one plain insert. None checks a takedown, settles a stored row or orders itself
against another writer, since nothing in the build writes these tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from dfo_apis.datasets.models.manifest import FactsKey
from dfo_apis.datasets.versions.storage.version_store import enriched_rendering_key
from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    ArtifactRecord,
    carries_party_kind,
    link_stamp,
)
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    VERSION_FACT_COLUMNS,
    VersionFacts,
    version_fact_values,
)
from dfo_data_tools.description.records.facts import DescriptionRecord


def link_digest(rendering: Mapping[str, object], *, stamp: str | None) -> str | None:
    """The `ArtifactRecord.enrichment_digest` version 1 linked a file of `rendering` under: its
    enrichment `stamp`, else `NO_PARTY_ROLE` for a rendering that `carries_party_kind`, else
    `None`."""
    if stamp is not None:
        return stamp
    return NO_PARTY_ROLE if carries_party_kind(rendering) else None


def facts_row(*, artifact_digest: str, key: FactsKey, facts: object) -> dict[str, object]:
    """The JSON version 1 stored of a file's move facts under `key`, `facts` null for a file
    that states none."""
    return {
        "artifact_digest": artifact_digest,
        "stamp": key.stamp,
        "judged": key.judged,
        "facts": facts,
    }


@dataclass(frozen=True, kw_only=True)
class V1Version:
    """A `datasets.version_record` row with the files and description stored beside it."""

    subject_id: str
    content_version: str
    facts: VersionFacts
    artifacts: Sequence[ArtifactRecord] = ()
    subject_kind: str = "spec"
    schema_version: int = 1
    base_content_version: str | None = None
    frame_grammar_version: str | None = None
    frame_sha256: str | None = None
    frame_summed: bool | None = None
    code_index_stamp: str | None = None
    reporter_policy_key: str | None = None
    description: DescriptionRecord | None = None
    immutable_body: Mapping[str, object] = field(default_factory=dict)


_COLUMNS = (
    "subject_id",
    "subject_kind",
    "content_version",
    "schema_version",
    "immutable_body",
    "recorded_at",
    "base_content_version",
    "frame_grammar_version",
    "frame_sha256",
    "frame_summed",
    "reporter_policy_key",
    *VERSION_FACT_COLUMNS,
)


def store_version(
    store: DatasetStore, version: V1Version, *, recorded_at: datetime | None = None
) -> None:
    """Insert `version` with its files and description."""
    with store.transaction() as tx:
        store_version_in(tx, version, recorded_at=recorded_at)


def store_version_in(
    tx: Transaction, version: V1Version, *, recorded_at: datetime | None = None
) -> None:
    """`store_version` inside `tx`."""
    tx.execute(
        f"INSERT INTO datasets.version_record ({', '.join(_COLUMNS)}) "
        f"VALUES ({', '.join(['%s'] * len(_COLUMNS))})",
        (
            version.subject_id,
            version.subject_kind,
            version.content_version,
            version.schema_version,
            dict(version.immutable_body),
            recorded_at or utc_now(),
            version.base_content_version,
            version.frame_grammar_version,
            version.frame_sha256,
            version.frame_summed,
            version.reporter_policy_key,
            *version_fact_values(version.facts),
        ),
    )
    for artifact in version.artifacts:
        link_file_in(
            tx,
            subject_id=version.subject_id,
            content_version=version.content_version,
            artifact=artifact,
            linked_at=recorded_at,
            head_content_version=version.base_content_version,
            code_index_stamp=version.code_index_stamp,
        )
    if version.description is not None:
        store_description_in(tx, version.description, recorded_at=recorded_at)


def link_file(
    store: DatasetStore,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
    linked_at: datetime | None = None,
    head_content_version: str | None = None,
    code_index_stamp: str | None = None,
) -> None:
    """Link `artifact` to a stored version under its rendering key, with the move facts it
    states and the head it was rendered from. A link of that key is replaced."""
    with store.transaction() as tx:
        link_file_in(
            tx,
            subject_id=subject_id,
            content_version=content_version,
            artifact=artifact,
            linked_at=linked_at,
            head_content_version=head_content_version,
            code_index_stamp=code_index_stamp,
        )


def link_file_in(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
    linked_at: datetime | None = None,
    head_content_version: str | None = None,
    code_index_stamp: str | None = None,
) -> None:
    """`link_file` inside `tx`."""
    key = enriched_rendering_key(artifact.rendering, artifact.enrichment_digest)
    tx.execute(
        "INSERT INTO datasets.version_artifact "
        "(subject_id, content_version, artifact_digest, rendering_key, rendering, media_type) "
        "VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (subject_id, content_version, rendering_key) DO UPDATE SET "
        "artifact_digest = EXCLUDED.artifact_digest, media_type = EXCLUDED.media_type",
        (
            subject_id,
            content_version,
            artifact.artifact_digest,
            key,
            dict(artifact.rendering),
            artifact.media_type,
        ),
    )
    if artifact.move_facts is not None:
        facts = dict(artifact.move_facts)
        tx.execute(
            "INSERT INTO datasets.move_facts "
            "(subject_id, content_version, artifact_digest, stamp, judged, move_facts, "
            "written_at) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                subject_id,
                content_version,
                facts["artifact_digest"],
                facts["stamp"],
                facts["judged"],
                facts,
                linked_at or utc_now(),
            ),
        )
    if head_content_version is not None:
        tx.execute(
            "INSERT INTO datasets.version_artifact_head "
            "(subject_id, content_version, rendering_key, head_content_version, "
            "code_index_stamp) VALUES (%s, %s, %s, %s, %s)",
            (
                subject_id,
                content_version,
                key,
                head_content_version,
                None
                if code_index_stamp is None
                else link_stamp(code_index_stamp, artifact.rendering),
            ),
        )


def store_description(
    store: DatasetStore, record: DescriptionRecord, *, recorded_at: datetime | None = None
) -> None:
    """Insert `record` as the description of the version it names."""
    with store.transaction() as tx:
        store_description_in(tx, record, recorded_at=recorded_at)


def store_description_in(
    tx: Transaction, record: DescriptionRecord, *, recorded_at: datetime | None = None
) -> None:
    """`store_description` inside `tx`."""
    tx.execute(
        "INSERT INTO datasets.description_record "
        "(subject_id, content_version, schema_version, basis, record, recorded_at) "
        "VALUES (%s, %s, %s, %s, %s, %s)",
        (
            record.id,
            record.content_version,
            record.schema_version,
            record.basis,
            record.model_dump(mode="json"),
            recorded_at or utc_now(),
        ),
    )
