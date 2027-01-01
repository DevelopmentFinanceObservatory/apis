"""`datasets-maintenance admin check-cited-files`: read each file that a version 1 link can name for
good, which are those a live reference pins and those an export made, and check its bytes."""

from __future__ import annotations

from collections import Counter
from typing import cast

from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactLocationDriftError,
    ArtifactNotFoundError,
)
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.saved_file_inputs import FileRefusal, version_refusal
from dfo_data_tools.platform.publication.jobs import emit

_FILES = """
SELECT subject_id, content_version, artifact_digest, 'reference' AS source, NULL AS export_id
FROM datasets.artifact_reference WHERE removed_at IS NULL
GROUP BY subject_id, content_version, artifact_digest
UNION ALL
SELECT subject_id, content_version, artifact_digest, 'export', export_id FROM datasets.export
ORDER BY subject_id, content_version, artifact_digest, source, export_id
"""


def check_cited_files(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
    """Count the files by result, with a `cited_file_not_served` line for each that a link would not
    give as it was recorded. Exits 1 when there is one.

    - `served`: the bytes have the recorded digest.
    - `withdrawn`: a takedown or a replacement closed the version, so its links answer 410.
    - `quarantined` and `unknown`: the version cannot be cleared to serve.
    - `missing` and `changed`: the object is gone, or has other bytes.

    `computed` counts the pinned results of calculations. Each has the formats stored for it alone,
    and its link in any other format answers 410."""
    with store.transaction() as tx:
        rows = tx.fetch_all(_FILES)
    counts: Counter[str] = Counter()
    read: dict[str, str] = {}
    computed = set()
    for row in rows:
        subject, version = cast(str, row["subject_id"]), cast(str, row["content_version"])
        digest = cast(str, row["artifact_digest"])
        with store.transaction() as tx:
            refusal = version_refusal(tx, dataset_id=subject, version_id=version, ids=(subject,))
        if refusal is FileRefusal.UNKNOWN:
            result = "unknown"
        elif refusal is FileRefusal.QUARANTINED:
            result = "quarantined"
        elif refusal is not None:
            result = "withdrawn"
        else:
            result = read.get(digest) or _bytes_of(digest, artifact_store)
            read[digest] = result
        counts[result] += 1
        if subject.startswith("ops_") and row["source"] == "reference" and result == "served":
            computed.add((subject, version))
        if result not in {"served", "withdrawn"}:
            emit("cited_file_not_served", severity="ERROR", result=result, **row)
    failed = counts.total() - counts["served"] - counts["withdrawn"]
    emit(
        "cited_files_checked",
        severity="ERROR" if failed else "INFO",
        files=counts.total(),
        computed=len(computed),
        **{
            name: counts[name]
            for name in ("served", "withdrawn", "quarantined", "unknown", "missing", "changed")
        },
    )
    return int(failed > 0)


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
