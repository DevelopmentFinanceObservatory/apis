"""The daily deletes of what version 1 recorded of its reads and refused sums."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

FILE_READ_RETENTION = timedelta(days=8)


def delete_aged_file_reads(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Callable[[], datetime] = utc_now,
    batch_size: int = 1_000,
) -> int:
    """Delete the `datasets.file_read` rows last read more than `older_than` ago, and return the
    count.

    Raises:
        DatasetsStoreUnavailable: A batch failed. The batches before it stay deleted.
    """
    cutoff = now() - older_than
    sql = (
        "DELETE FROM datasets.file_read WHERE (subject_id, content_version, artifact_digest) "
        "IN (SELECT subject_id, content_version, artifact_digest FROM datasets.file_read "
        "WHERE read_at < %s LIMIT %s) AND read_at < %s RETURNING subject_id"
    )
    deleted = 0
    while True:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with store.transaction() as tx:
                batch = len(tx.fetch_all(sql, (cutoff, batch_size, cutoff)))
        except Exception as exc:
            failure = f"deleting aged file reads failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        deleted += batch
        if batch < batch_size:
            return deleted


def delete_aged_sum_refusals(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Callable[[], datetime] = utc_now,
    batch_size: int = 1_000,
) -> int:
    """Delete the `datasets.version_sum_refusal` rows older than `older_than`, and return the count.

    Raises:
        DatasetsStoreUnavailable: A batch failed. The batches before it stay deleted.
    """
    cutoff = now() - older_than
    sql = (
        "DELETE FROM datasets.version_sum_refusal WHERE (subject_id, content_version, "
        "options_sha256, rendered_under, fold_version, method_status) IN (SELECT subject_id, "
        "content_version, options_sha256, rendered_under, fold_version, method_status FROM "
        "datasets.version_sum_refusal WHERE recorded_at < %s LIMIT %s) RETURNING subject_id"
    )
    deleted = 0
    while True:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with store.transaction() as tx:
                batch = len(tx.fetch_all(sql, (cutoff, batch_size)))
        except Exception as exc:
            failure = f"deleting aged sum refusals failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        deleted += batch
        if batch < batch_size:
            return deleted
