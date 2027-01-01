"""`datasets-maintenance admin check-cited-files`: read each file that a version 1 link can name for
good, which are those a live reference pins and those an export made, and check its bytes."""

from __future__ import annotations

from collections import Counter
from functools import cache, partial
from typing import cast

from pydantic import ValidationError

from dfo_apis.datasets.execution.licences import restricted_sources
from dfo_apis.datasets.serving.reads.stored_exports import (
    EXPORT_COLUMNS,
    StoredExport,
    servable_export,
)
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactLocationDriftError,
    ArtifactNotFoundError,
)
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.saved_frames import SavedFrameRefusal
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.saved_file_inputs import FileRefusal, version_refusal
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.platform.publication.jobs import emit

_PINNED = """
SELECT subject_id, content_version, artifact_digest FROM datasets.artifact_reference
WHERE removed_at IS NULL GROUP BY subject_id, content_version, artifact_digest
ORDER BY subject_id, content_version, artifact_digest
"""
_RESULTS = (
    "served",
    "withdrawn",
    "restricted",
    "quarantined",
    "unknown",
    "missing",
    "changed",
)
_EXPECTED = {"served", "withdrawn", "restricted"}


def check_cited_files(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
    """Count the files by result, with a `cited_file_not_served` line for each that a link would not
    give as it was recorded. Exits 1 when there is one.

    - `served`: the bytes have the recorded digest.
    - `withdrawn`: a takedown or a replacement closed the version, so its links answer 410.
    - `restricted`: a licence forbids the export.
    - `quarantined` and `unknown`: the version or the export's record cannot be cleared to serve.
    - `missing` and `changed`: the object is gone or not where it is recorded, or has other bytes.

    `computed` counts the pinned results of calculations. Each has the formats stored for it alone,
    and its link in any other format answers 410."""
    with store.transaction() as tx:
        pinned = tx.fetch_all(_PINNED)
        exports = tx.fetch_all(f"SELECT {EXPORT_COLUMNS} FROM datasets.export ORDER BY export_id")
    bytes_of = cache(partial(_bytes_of, artifact_store=artifact_store))
    counts: Counter[str] = Counter()
    computed = set()
    for row in pinned:
        subject, version = cast(str, row["subject_id"]), cast(str, row["content_version"])
        digest = cast(str, row["artifact_digest"])
        with store.transaction() as tx:
            refusal = version_refusal(tx, dataset_id=subject, version_id=version, ids=(subject,))
        result = _refused(refusal) if refusal is not None else bytes_of(digest)
        if subject.startswith("ops_") and result == "served":
            computed.add((subject, version))
        _count(counts, result, source="reference", **row)
    for row in exports:
        named = {name: row[name] for name in ("export_id", "subject_id", "content_version")}
        digest = cast(str, row["artifact_digest"])
        try:
            export = servable_export(
                row,
                store=store,
                spec_reader=LiveSpecReader(store=store),
                restricted=restricted_sources(),
            )
        except IdentityQuarantined:
            result = "quarantined"
        except (SpecNotFound, ValidationError):
            result = "unknown"
        else:
            if export == "licence_not_redistributable":
                result = "restricted"
            elif isinstance(export, StoredExport):
                held = artifact_store.location(digest, tier=Tier.pinned)
                recorded = (export.bucket, export.object_name)
                in_place = held is not None and (held.bucket, held.object_name) == recorded
                result = bytes_of(digest) if in_place else "missing"
            else:
                result = _refused(export)
        _count(counts, result, source="export", artifact_digest=digest, **named)
    failed = sum(number for result, number in counts.items() if result not in _EXPECTED)
    emit(
        "cited_files_checked",
        severity="ERROR" if failed else "INFO",
        files=counts.total(),
        computed=len(computed),
        **{name: counts[name] for name in _RESULTS},
    )
    return int(failed > 0)


def _count(counts: Counter[str], result: str, **named: object) -> None:
    counts[result] += 1
    if result not in _EXPECTED:
        emit("cited_file_not_served", severity="ERROR", result=result, **named)


def _refused(refusal: FileRefusal | SavedFrameRefusal) -> str:
    code = refusal.code if isinstance(refusal, SavedFrameRefusal) else refusal.value
    return {"version_unknown": "unknown", "identity_quarantined": "quarantined"}.get(
        code, "withdrawn"
    )


def _bytes_of(digest: str, artifact_store: ArtifactStore) -> str:
    try:
        artifact_store.get(artifact_digest=digest, tier=Tier.pinned)
    except (ArtifactNotFoundError, ArtifactLocationDriftError):
        return "missing"
    except ArtifactIntegrityError:
        return "changed"
    return "served"


def check_cited_files_command() -> int:
    return run_over_artifacts("admin check-cited-files", check_cited_files)
