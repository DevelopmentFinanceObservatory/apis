from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.datasets.versions.storage.version_lister import (
    ServedIdFailed,
    placeholders,
    served_ids,
)
from dfo_apis.datasets.versions.storage.version_store import (
    Clock,
    lock_for_write,
    refuse_blocked_build,
    utc_now,
)
from dfo_apis.datasets.wire.records.versions import (
    HeadFence,
    HeadFenceLost,
    MaterialisationRecord,
    StoredHeadRead,
    SubjectHead,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database import dataset_blocks
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.materialise.vocabulary.trace import (
    RecordedFamily,
    StatedFamily,
    parse_recorded_family,
    recorded_family_json,
)
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

# A head's columns with its fingerprint kept only while its run produced its version,
# whether its version's record has a profile whose labels were not read, and the record's
# coverage, whose applied window `_head` reads.
_JUDGED_HEADS = (
    "SELECT h.subject_id, h.content_version, h.confirmed_at, h.materialised_at, "
    "h.materialisation_id, "
    "CASE WHEN m.content_version = h.content_version THEN h.dependencies END AS dependencies, "
    "h.family, "
    "v.labels_incomplete IS NOT NULL AS labels_incomplete, "
    "v.coverage "
    "FROM datasets.subject_head h "
    "LEFT JOIN datasets.materialisation m ON m.id = h.materialisation_id "
    "LEFT JOIN datasets.version_record v "
    "ON v.subject_id = h.subject_id AND v.content_version = h.content_version "
)


_JUDGED_HEAD_SELECT = _JUDGED_HEADS + "WHERE h.subject_id = %s"


def _insert_materialisation(
    tx: Transaction, materialisation: MaterialisationRecord, *, now: datetime
) -> int:
    row = tx.fetch_one(
        "INSERT INTO datasets.materialisation "
        '(subject_id, content_version, materialised_at, "trigger", materialiser_build, '
        "frame_grammar_version, code_index_stamp, origin_catalogue_build_id, coverage_stamp, "
        "graph_generation, dependencies, selection, conversion, trace_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (
            materialisation.subject_id,
            materialisation.content_version,
            now,
            materialisation.trigger,
            materialisation.materialiser_build,
            materialisation.frame_grammar_version,
            materialisation.code_index_stamp,
            materialisation.origin_catalogue_build_id,
            materialisation.coverage_stamp,
            materialisation.graph_generation,
            dict(materialisation.dependencies),
            dict(materialisation.selection),
            dict(materialisation.conversion) if materialisation.conversion is not None else None,
            materialisation.trace_id,
        ),
    )
    assert row is not None  # an INSERT ... RETURNING without a conflict clause returns its row
    return cast(int, row["id"])


def _holds_fence(tx: Transaction, fence: HeadFence) -> bool:
    """Whether the fence's operation is still `running` at its attempt, with a share lock on
    the row until the transaction ends. Under READ COMMITTED a lock that waited on a claim's
    update re-checks the committed row, so a claimed row reads as lost."""
    row = tx.fetch_one(
        "SELECT 1 AS held FROM datasets.operation "
        "WHERE id = %s AND state = 'running' AND attempt_count = %s FOR SHARE",
        (fence.operation_id, fence.attempt),
    )
    return row is not None


def _judged_head(tx: Transaction, subject_id: str) -> Mapping[str, object] | None:
    """The subject's head as a head read states it (`_JUDGED_HEADS`), read in `tx` after the
    write that moved it, so a head a write returns equals the one a later read returns."""
    return tx.fetch_one(_JUDGED_HEAD_SELECT, (subject_id,))


def _head(subject_id: str, row: Mapping[str, object]) -> SubjectHead:
    """The head a `_JUDGED_HEADS` row has."""
    labels_incomplete = row.get("labels_incomplete")
    return SubjectHead(
        subject_id=subject_id,
        content_version=cast(str, row["content_version"]),
        confirmed_at=cast(datetime, row["confirmed_at"]),
        materialised_at=cast(datetime, row["materialised_at"]),
        materialisation_id=cast("int | None", row["materialisation_id"]),
        dependencies=cast("Mapping[str, object] | None", row["dependencies"]),
        family=parse_recorded_family(row["family"]),
        labels_incomplete=None if labels_incomplete is None else bool(labels_incomplete),
        mixed_latest_window=_mixed_latest_window(row.get("coverage")),
    )


def _mixed_latest_window(coverage: object) -> bool:
    """Whether a version record's `coverage` stores a `latest` applied window whose start and
    end years differ."""
    if not isinstance(coverage, Mapping):
        return False
    window = cast("Mapping[str, object]", coverage).get("window")
    return (
        isinstance(window, Mapping)
        and window.get("kind") == "latest"
        and window.get("start_year") != window.get("end_year")
    )


class LiveHeadStore:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def advance_head(
        self,
        *,
        materialisation: MaterialisationRecord,
        family: StatedFamily,
        basis: str,
        expected_materialisation_id: int | None,
        fence: HeadFence | None = None,
    ) -> SubjectHead | None:
        now = self._now()
        subject_id = materialisation.subject_id
        content_version = materialisation.content_version
        failure: str | None = None
        sqlstate: str | None = None
        fence_lost = False
        row = None
        try:
            with self._store.transaction() as tx:
                # The retention lock comes before every row lock, the fence's included
                # (`v2_versions.lock_retention`). A takedown locks job rows after it.
                lock_for_write(tx)
                refuse_blocked_build(tx, subject_id, read_at=materialisation.read_at)
                # The fence comes next, so the operation row is locked before any write and the
                # transaction writes nothing when the claim has moved on.
                fence_lost = fence is not None and not _holds_fence(tx, fence)
                if not fence_lost:
                    materialisation_id = _insert_materialisation(tx, materialisation, now=now)
                    row = tx.fetch_one(
                        "INSERT INTO datasets.subject_head "
                        "(subject_id, content_version, confirmed_at, materialised_at, "
                        "materialisation_id, dependencies, family) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (subject_id) DO UPDATE SET "
                        "content_version = EXCLUDED.content_version, "
                        "confirmed_at = EXCLUDED.confirmed_at, "
                        "materialised_at = EXCLUDED.materialised_at, "
                        "materialisation_id = EXCLUDED.materialisation_id, "
                        "dependencies = EXCLUDED.dependencies, "
                        "family = EXCLUDED.family "
                        "WHERE datasets.subject_head.materialisation_id "
                        "IS NOT DISTINCT FROM %s "
                        "RETURNING subject_id",
                        (
                            subject_id,
                            content_version,
                            now,
                            now,
                            materialisation_id,
                            dict(materialisation.dependencies),
                            recorded_family_json(
                                RecordedFamily(stated=family, confirmed_at=now, basis=basis)
                            ),
                            expected_materialisation_id,
                        ),
                    )
                    if row is not None:
                        row = _judged_head(tx, subject_id)
        except SnapshotRevoked:
            raise
        except Exception as exc:
            failure = (
                f"advancing head subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if fence is not None and fence_lost:
            raise HeadFenceLost(fence)
        if row is None:
            # The head names a run other than `expected_materialisation_id`. The caller rereads it.
            return None
        return _head(subject_id, row)

    def confirm_head(
        self, *, subject_id: str, content_version: str, family: StatedFamily, basis: str
    ) -> SubjectHead | None:
        confirmed_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "UPDATE datasets.subject_head SET confirmed_at = %s, family = %s "
                    "WHERE subject_id = %s AND content_version = %s "
                    "RETURNING subject_id",
                    (
                        confirmed_at,
                        recorded_family_json(
                            RecordedFamily(stated=family, confirmed_at=confirmed_at, basis=basis)
                        ),
                        subject_id,
                        content_version,
                    ),
                )
                if row is not None:
                    row = _judged_head(tx, subject_id)
        except Exception as exc:
            failure = (
                f"confirming head subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            # No matching head exists at this version.
            return None
        return _head(subject_id, row)

    def read_head(self, subject_id: str) -> SubjectHead | None:
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(_JUDGED_HEAD_SELECT, (subject_id,))
        except Exception as exc:
            failure = f"reading head subject_id {subject_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            return None
        return _head(subject_id, row)

    def build_blocked(self, subject_id: str) -> bool:
        failure: str | None = None
        sqlstate: str | None = None
        blocked = False
        try:
            with self._store.transaction() as tx:
                blocked = dataset_blocks.refusing_block(tx, subject_id) is not None
        except Exception as exc:
            failure = f"reading the block of {subject_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return blocked

    def read_stored_heads(
        self, spec_ids: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
    ) -> dict[str, StoredHeadRead]:
        asked = list(dict.fromkeys(spec_ids))
        if not asked:
            return {}
        failure: str | None = None
        sqlstate: str | None = None
        reads: dict[str, StoredHeadRead] = {}
        try:
            with self._store.transaction() as tx:
                reads = _stored_heads_in(tx, asked, served_id=served_id)
        except ServedIdFailed as exc:
            # Not a store failure: raise what resolving the served id raised.
            raise exc.error from None
        except Exception as exc:
            failure = f"reading stored heads of {asked!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return reads


def _stored_heads_in(
    tx: Transaction, asked: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
) -> dict[str, StoredHeadRead]:
    """`LiveHeadStore.read_stored_heads` inside `tx`, the asked ids distinct: their stored
    definitions and bindings, the quarantine of every id a stored read of them refuses on, the
    heads of their served ids, and the record and revocations of each head's version, one
    statement each over the whole batch."""
    quarantined, definitions = read_stored_definitions(tx, asked)
    registered = [spec_id for spec_id in asked if spec_id in definitions]
    if not registered:
        return {}
    bound: dict[str, set[str]] = {}
    for row in tx.fetch_all(
        "SELECT posted_spec_id, served_spec_id FROM datasets.spec_alias "
        f"WHERE posted_spec_id IN ({placeholders(len(registered))})",
        tuple(registered),
    ):
        bound.setdefault(cast(str, row["posted_spec_id"]), set()).add(
            cast(str, row["served_spec_id"])
        )
    served = served_ids(definitions, registered, served_id=served_id)
    resolved = sorted(set(served.values()) - set(registered))
    if resolved:
        quarantined |= {
            cast(str, row["subject_id"])
            for row in tx.fetch_all(
                "SELECT subject_id FROM datasets.identity_quarantine WHERE id_kind = %s "
                f"AND subject_id IN ({placeholders(len(resolved))})",
                ("spec", *resolved),
            )
        }
    readable = {
        spec_id: served_id_
        for spec_id, served_id_ in served.items()
        if quarantined.isdisjoint({spec_id, served_id_, *bound.get(spec_id, ())})
    }
    subjects = sorted(set(readable.values()))
    heads = (
        {
            cast(str, row["subject_id"]): _head(cast(str, row["subject_id"]), row)
            for row in tx.fetch_all(
                _JUDGED_HEADS + f"WHERE h.subject_id IN ({placeholders(len(subjects))})",
                tuple(subjects),
            )
        }
        if subjects
        else {}
    )
    named = sorted({(head.subject_id, head.content_version) for head in heads.values()})
    bases: dict[tuple[str, str], str | None] = {}
    revoked: set[tuple[str, str]] = set()
    if named:
        for row in tx.fetch_all(
            "SELECT subject_id, content_version, base_content_version "
            "FROM datasets.version_record WHERE "
            + " OR ".join(["(subject_id = %s AND content_version = %s)"] * len(named)),
            tuple(value for pair in named for value in pair),
        ):
            key = (cast(str, row["subject_id"]), cast(str, row["content_version"]))
            bases[key] = cast("str | None", row["base_content_version"])
        revoking = sorted({*readable, *subjects})
        versions = sorted(
            {cv for _, cv in named} | {base for base in bases.values() if base is not None}
        )
        revoked = {
            (cast(str, row["subject_id"]), cast(str, row["content_version"]))
            for row in tx.fetch_all(
                "SELECT subject_id, content_version FROM datasets.version_revocation "
                f"WHERE subject_id IN ({placeholders(len(revoking))}) "
                f"AND content_version IN ({placeholders(len(versions))})",
                (*revoking, *versions),
            )
        }
    reads: dict[str, StoredHeadRead] = {}
    for spec_id, subject_id in readable.items():
        head = heads.get(subject_id)
        if head is None:
            reads[spec_id] = StoredHeadRead(head=None)
            continue
        key = (subject_id, head.content_version)
        if key not in bases:
            reads[spec_id] = StoredHeadRead(head=head, withdrawn=True)
            continue
        withdrawing = {
            (revoker, cv)
            for revoker in (subject_id, spec_id)
            for cv in (head.content_version, bases[key])
            if cv is not None
        }
        reads[spec_id] = StoredHeadRead(head=head, withdrawn=not revoked.isdisjoint(withdrawing))
    return reads


def delete_aged_file_reads(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Callable[[], datetime] = utc_now,
    batch_size: int = 1_000,
) -> int:
    """Delete the `datasets.file_read` rows whose last read is more than `older_than` ago, so
    the table contains the reads a move facts sweep may still select
    (`operations.move_facts_sweep.FILE_READ_RETENTION`). A later listing of the file writes
    its row again (`LiveVersionLister.mark_files_read`). Each batch of at most `batch_size`
    rows commits in its transaction, and the run stops at the first short batch. The delete
    checks the read's age again on each row it locks, so a listing that writes a fresh read of
    a selected row while the batch runs keeps it. Returns the number of rows deleted.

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
    """Delete the `datasets.version_sum_refusal` rows recorded more than `older_than` ago, so
    the table has the refusals of that window alone. A read after its row is gone folds the
    sum once more and records it again (`LiveVersionLister.record_sum_refused`). Each batch of
    at most `batch_size` rows commits in its transaction, and the run stops at the first
    short batch. Returns the number of rows deleted.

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
