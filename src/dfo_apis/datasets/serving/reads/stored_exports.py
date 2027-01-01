"""The file that a version 1 export stored, and why it may not be served."""

from __future__ import annotations

from collections.abc import Container, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel

from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.stores.database.saved_frames import SavedFrameRefusal
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.saved_file_inputs import FileRefusal, version_refusal
from dfo_apis.stores.specs.reader import SpecReader

EXPORT_COLUMNS = (
    "export_id, subject_id, content_version, artifact_digest, bucket, object_name, body"
)


class _Frame(BaseModel):
    spec_id: str


class _Licence(BaseModel):
    source: str


class _Body(BaseModel):
    """What a stored export's `body` states that its download needs."""

    frame: _Frame
    licences: list[_Licence]
    media_type: str
    file_name: str


@dataclass(frozen=True)
class StoredExport:
    digest: str
    bucket: str
    object_name: str
    media_type: str
    file_name: str


def servable_export(
    row: Mapping[str, Any],
    *,
    store: DatasetStore,
    spec_reader: SpecReader,
    restricted: Container[str],
) -> StoredExport | FileRefusal | SavedFrameRefusal | Literal["licence_not_redistributable"]:
    """The file of the `datasets.export` row `row` (`EXPORT_COLUMNS`), or why it may not be served.
    `restricted` has the sources whose licence forbids it.

    Raises:
        SpecNotFound: The id the export was asked under is not registered.
        IdentityQuarantined: That id, or one it is served under, is quarantined.
        ValidationError: The row's `body` lacks what a download needs.
    """
    body = _Body.model_validate(row["body"])
    subject, asked = cast(str, row["subject_id"]), body.frame.spec_id
    served = (
        served_subject_ids(asked, spec_reader=spec_reader)
        if asked.startswith("spec_")
        else (asked,)
    )
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        refusal = version_refusal(
            tx,
            dataset_id=subject,
            version_id=cast(str, row["content_version"]),
            ids=tuple(dict.fromkeys((subject, *served))),
        )
    if refusal is not None:
        return refusal
    if any(licence.source in restricted for licence in body.licences):
        return "licence_not_redistributable"
    return StoredExport(
        digest=cast(str, row["artifact_digest"]),
        bucket=cast(str, row["bucket"]),
        object_name=cast(str, row["object_name"]),
        media_type=body.media_type,
        file_name=body.file_name,
    )
