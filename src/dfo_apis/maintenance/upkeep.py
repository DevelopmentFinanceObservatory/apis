from __future__ import annotations

import contextlib
import hashlib
import json
import traceback
from collections.abc import Callable
from datetime import UTC, timedelta
from functools import partial
from pathlib import Path
from typing import NamedTuple, cast

from dfo_spec_kit import identity
from pydantic import Field, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.allowance import LiveAllowanceLedger
from dfo_apis.datasets.admission.retention_admission import sweep_copy_claims
from dfo_apis.datasets.analysis.builds.ops_proof import (
    PROOF_CHECKS,
    ineligible,
    recipes_identity,
)
from dfo_apis.datasets.identities.id_map import MappedId, Reduction, reduce_outcomes
from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_base, import_digest
from dfo_apis.datasets.runtime.config import (
    DEFAULT_OPERATION_DEADLINE_SECONDS,
    DatasetsConfigError,
)
from dfo_apis.datasets.serving.builds.expiry import (
    delete_marked,
    delete_orphaned_registrations,
    delete_unused_definitions,
    mark_expired,
)
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps, recover_keeps
from dfo_apis.datasets.serving.builds.share_holds import (
    holders_to_repair,
    live_slot_pass_enabled,
)
from dfo_apis.datasets.serving.builds.takedown import (
    RELIST_AFTER_PURGE,
    Completed,
    TakedownRefused,
    complete_withdrawals,
    reconcile_withdrawn,
    take_down,
    unwithdrawn_revocations,
)
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_JOBS_BATCH, recover_jobs
from dfo_apis.datasets.serving.operations.jobs import JOB_KINDS, KEEP_RETRY_AFTER, LiveJobStore
from dfo_apis.datasets.serving.operations.move_facts_sweep import FILE_READ_RETENTION
from dfo_apis.datasets.serving.operations.store import (
    Clock,
    delete_terminal_operations,
    fail_abandoned_operations,
    utc_now,
)
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClient,
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.datasets.versions.storage.head_store import (
    delete_aged_file_reads,
    delete_aged_sum_refusals,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance.reconciliation import sweep
from dfo_apis.presentation.shares.slot_pass import SlotDeps, repair_slot
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import ops_proofs, withdrawals
from dfo_apis.stores.database.answer_memo import delete_expired_memos, purge
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    HeldId,
    IdMapping,
    delete_held_id,
    get_held_id,
    get_id_mapping,
    insert_id_mapping,
    put_held_id,
    registered_identity_version,
)
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
from dfo_apis.stores.dataset_records.warning_formats import rewrite_old_formats
from dfo_apis.stores.specs.errors import IdentityCollision, IdentityQuarantined
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.registry import LiveSpecRegistry, V2Stored, store_v2_definition
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version
from dfo_apis.stores.specs.v2 import Taxonomy, prepare_definition
from dfo_data_tools.platform.memo import normalise_query
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.wire.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES
from dfo_data_tools.release.serving.service import get_release_service


class MaintenanceSettings(BaseSettings):
    """The two artifact buckets, read under the API's own `DATASETS_` names."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    artifact_bucket_working: str = Field(min_length=1)
    artifact_bucket_pinned: str = Field(min_length=1)


_REFERENCES = TypeAdapter(list[Reference])
_ALIASES = TypeAdapter(dict[str, str])

SWEEP_NAMES_PER_LEG = 20
"""The most object names, or digests, a sweep line carries for one leg."""


def run_copy_claim_sweep(
    *, store: DatasetStore, artifact_store: ArtifactStore, now: Clock = utc_now
) -> int:
    """Settle the pin claims past their lease (`retention_admission.sweep_copy_claims`), emit
    the counts and return how many failed or were left for the next run, so a backlog fails the
    task."""
    settled, failed, deferred = sweep_copy_claims(
        allowances=LiveAllowanceLedger(store=store, limits={}),
        artifacts=artifact_store,
        now=now(),
    )
    emit(
        "datasets_copy_claims_swept",
        settled_claims=settled,
        failed_claims=failed,
        deferred_claims=deferred,
    )
    return failed + deferred


def run_sweep(*, store: DatasetStore, artifact_store: ArtifactStore, now: Clock = utc_now) -> int:
    """Settle expired pin claims, then sweep both tiers whatever that did, emit one line per
    tier with each leg's count and, for each non-empty leg, its first `SWEEP_NAMES_PER_LEG`
    names in sorted order, and return how many claims failed or were left."""
    try:
        failed = run_copy_claim_sweep(store=store, artifact_store=artifact_store, now=now)
    except Exception as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="sweep", error=str(exc))
        failed = 1
    for report in sweep(store=store, artifact_store=artifact_store, now=now()):
        legs = {
            "orphaned_objects": report.orphaned_objects,
            "missing_objects": report.missing_objects,
            "unreferenced_pinned_digests": report.unreferenced_pinned_digests,
        }
        emit(
            "datasets_reconciliation_sweep",
            tier=report.tier.value,
            expired_working_locations=len(report.expired_working_locations),
            **{leg: len(names) for leg, names in legs.items()},
            **{
                f"{leg}_sample": sorted(names)[:SWEEP_NAMES_PER_LEG]
                for leg, names in legs.items()
                if names
            },
        )
    return failed


def sweep_command() -> int:
    return run_over_artifacts("sweep", run_sweep)


def sweep_copy_claims_command() -> int:
    return run_over_artifacts("sweep-export-claims", run_copy_claim_sweep)


UNPURGED_ERROR_AFTER = timedelta(hours=24)
"""How long after its `withdrawn_at` a withdrawal with no purge row stays a `WARNING` in
`recover`, before it is an `ERROR` that fails the run. Alerting only: no purge reads it."""


def run_recover(
    *,
    store: DatasetStore,
    artifact_store: ArtifactStore,
    task_client: TaskClient,
    job_store: LiveJobStore | None = None,
) -> int:
    """Finish the keeps of v2 versions whose `hold` rows have waited `KEEP_RETRY_AFTER` with no
    `kept_at` (`keeping.recover_keeps`), then recover the v2 jobs whose lease lapsed or whose
    dispatch was lost, ask the queues about the jobs left unclaimed, and restart the failed
    file jobs that may run again and insert the file jobs a live version lacks, within one
    budget (`dispatch.recover_jobs`). While `DFO_V2_LIVE_SLOT_PASS` is on, it
    then repairs each live share slot a stopped switch left with more than one `hold` row
    (`repair_slots`). It emits the counts on one line. Then it completes any takedown walk cut
    short, withdrawing each version derived from a withdrawn one that has no withdrawal
    (`takedown.complete_withdrawals`), checks the objects of withdrawn versions
    (`takedown.reconcile_withdrawn` in check mode), and checks for v1 revocations of pairs
    whose kept v2 version has no withdrawal (`takedown.unwithdrawn_revocations`). The object
    check covers each withdrawal with no purge row, and writes the row of each whose registered
    and listed names are all tombstones in both buckets, and lists again each version purged in
    the last `takedown.RELIST_AFTER_PURGE`. Return how many keeps failed again, plus how many
    jobs were left undispatched, plus one when a queue denied a lookup (`RecoveredJobs.lookups_denied`), plus
    one when the run made lookups and the queues answered none of them
    (`RecoveredJobs.lookups_unavailable`), plus how many slot repairs failed, plus how many
    objects the check found under purged versions and how many listings or reads failed, plus
    how many withdrawals are overdue, plus one when completing the withdrawals raised, plus
    how many versions the revocation check found. v1 operations are left to the reads that
    poll them and to `age-operations`.

    The maintenance identity writes no object. It writes one `datasets_withdrawals_completed`
    `WARNING` line naming each version it withdrew, its input, the datasets it marked stale and
    the v1 pairs it revoked. When completing the withdrawals raises, it writes a
    `datasets_maintenance_failed` line naming the step, with the withdrawals it wrote before
    on the completed line, and runs the later checks. It writes one
    `datasets_withdrawals_unpurged` line naming each version still without a purge row, its
    objects that are not tombstones, and as `overdue` those withdrawn more than
    `UNPURGED_ERROR_AFTER` ago on the database clock: `admin takedown` of each version
    tombstones them. The line is a `WARNING` while none is overdue, and an `ERROR` that fails
    the run once one is. An object under a purged version was written by a writer that registered nothing, an
    instance of an image older than the write grants: it goes on one
    `datasets_withdrawn_objects_found` `ERROR` line with the failed listings, and fails the
    run. It writes one `datasets_withdrawals_purged` line naming the versions it proved
    purged. The revocation check writes one `datasets_revoked_pins_unwithdrawn` `ERROR` line
    naming each version and its revoked pairs, and an `admin takedown` of each version
    withdraws it."""
    assert isinstance(artifact_store, LiveArtifactStore)
    recovered = recover_keeps(
        store, artifact_store.named_copies(source=Tier.working, target=Tier.pinned)
    )
    jobs = recover_jobs(
        job_store=job_store if job_store is not None else LiveJobStore(store=store),
        task_client=task_client,
    )
    slots = (
        repair_slots(store, artifact_store.named_copies(source=Tier.working, target=Tier.pinned))
        if live_slot_pass_enabled()
        else SlotRepairs(repaired=0, ended=0, failed=0)
    )
    emit(
        "datasets_recovered",
        finished_keeps=recovered.finished,
        expired_keeps=recovered.expired,
        failed_keeps=recovered.failed,
        dispatched_jobs=jobs.dispatched,
        failed_jobs=jobs.failed,
        undispatched_jobs=jobs.undispatched,
        retried_file_jobs=jobs.retried,
        inserted_file_jobs=jobs.inserted,
        skipped_file_jobs=jobs.skipped,
        repaired_slots=slots.repaired,
        ended_slot_holds=slots.ended,
        failed_slot_repairs=slots.failed,
        task_lookups=jobs.lookups,
        failed_task_lookups=jobs.failed_lookups,
        denied_task_lookups=jobs.denied_lookups,
        job_recovery_cut_short=jobs.cut_short,
    )
    if jobs.lookups_denied:
        emit(
            "datasets_task_lookups_denied",
            severity="ERROR",
            denied_queues=list(jobs.denied_queues),
            action=(
                "grant cloudtasks.tasks.get on both task queues to the identity that runs "
                "`recover`; until then no job left unclaimed in a refusing queue is re-dispatched"
            ),
        )
    if jobs.lookups_unavailable:
        emit(
            "datasets_task_lookups_failed",
            severity="ERROR",
            task_lookups=jobs.lookups,
            failed_task_lookups=jobs.failed_lookups,
            action="Cloud Tasks answered none of the run's lookups; check the queues' health",
        )
    completed: list[Completed] = []
    completion_failed = False
    try:
        complete_withdrawals(store, into=completed)
    except Exception as exc:
        completion_failed = True
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="recover",
            step="complete_withdrawals",
            error=str(exc),
            error_type=type(exc).__name__,
            stack_trace=traceback.format_exc(),
        )
    if completed:
        emit(
            "datasets_withdrawals_completed",
            severity="WARNING",
            versions=[entry.version_id for entry in completed],
            withdrawn_inputs=[entry.input_id for entry in completed],
            stale_datasets=sorted({dataset for entry in completed for dataset in entry.stale}),
            revoked_pairs=[
                f"{pair.subject_id}@{pair.content_version}"
                for entry in completed
                for pair in entry.revoked
            ],
            action=(
                "a takedown's walk was cut short; run `admin takedown` for each version, "
                "which tombstones its objects"
            ),
        )
    checked = reconcile_withdrawn(
        store,
        {tier: artifact_store.named_objects(tier) for tier in Tier},
        tombstone=False,
        verified_by="recover",
    )
    if checked.late or checked.failed:
        emit(
            "datasets_withdrawn_objects_found",
            severity="ERROR",
            versions=sorted({_version_of(entry) for entry in checked.late}),
            objects=checked.late,
            failed_listings=checked.failed,
            action=(
                "a writer that registered nothing wrote under a purged version: find the "
                "instance of an image older than the write grants, and rerun `admin "
                "takedown` for each version with its stored --replaced-by, which tombstones "
                "the objects; a version whose row is gone has only its objects tombstoned"
            ),
            relisted_for_hours=int(RELIST_AFTER_PURGE.total_seconds() // 3600),
        )
    if checked.purged:
        emit("datasets_withdrawals_purged", versions=checked.purged)
    overdue: list[str] = []
    if checked.unpurged:
        with store.transaction() as tx:
            overdue = withdrawals.withdrawn_before(tx, checked.unpurged, UNPURGED_ERROR_AFTER)
        emit(
            "datasets_withdrawals_unpurged",
            severity="ERROR" if overdue else "WARNING",
            versions=checked.unpurged,
            overdue=overdue,
            objects=checked.found,
            action=(
                "run `admin takedown` for each version with its stored --replaced-by, which "
                "tombstones every registered and listed name and writes the purge row"
            ),
        )
    unpaired = unwithdrawn_revocations(store)
    if unpaired:
        emit(
            "datasets_revoked_pins_unwithdrawn",
            severity="ERROR",
            versions=sorted({pair.version_id for pair in unpaired}),
            pairs=[f"{pair.subject_id}@{pair.content_version}" for pair in unpaired],
            action=(
                "run `admin takedown` for each version, so v2 withdraws the version kept from "
                "each pair v1 revoked"
            ),
        )
    return (
        recovered.failed
        + jobs.undispatched
        + int(jobs.lookups_denied)
        + int(jobs.lookups_unavailable)
        + slots.failed
        + len(checked.late)
        + len(checked.failed)
        + len(overdue)
        + int(completion_failed)
        + len({pair.version_id for pair in unpaired})
    )


def _version_of(entry: str) -> str:
    """The `cv_` of a `tier:{cv}/...` object entry."""
    return entry.split(":", 1)[1].split("/", 1)[0]


class SlotRepairs(NamedTuple):
    """What `repair_slots` did: holders repaired, `hold` rows ended, and repairs that raised."""

    repaired: int
    ended: int
    failed: int


def repair_slots(store: DatasetStore, copies: NamedCopies) -> SlotRepairs:
    """Repair up to `RECOVER_JOBS_BATCH` holders with more than one live `hold` row of kind
    `share` on one dataset, the oldest placed `KEEP_RETRY_AFTER` ago, where the dataset has no
    live pass job (`share_holds.holders_to_repair`), each by `slot_pass.repair_slot`. It opens
    the Presentation pool only when one is found. A repair that raises is logged and counted."""
    with store.transaction() as tx:
        holders = holders_to_repair(tx, older_than=KEEP_RETRY_AFTER, limit=RECOVER_JOBS_BATCH)
    if not holders:
        return SlotRepairs(repaired=0, ended=0, failed=0)
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        deps = SlotDeps.over(
            KeepingDeps(store=store, copies=copies, objects={}),
            LiveShareStore(store=presentation),
        )
        ended = failed = 0
        for holder_id in holders:
            try:
                ended += repair_slot(holder_id, deps)
            except Exception as exc:
                failed += 1
                emit(
                    "datasets_slot_repair_failed",
                    severity="ERROR",
                    holder=holder_id,
                    error=repr(exc),
                )
    finally:
        close_presentation_pool()
    return SlotRepairs(repaired=len(holders) - failed, ended=ended, failed=failed)


def recover_command() -> int:
    try:
        settings = TaskClientSettings.from_env()
    except DatasetsConfigError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="recover", error=str(exc))
        return 1
    task_client = build_live_task_client(
        queue=settings.tasks_queue,
        background_queue=settings.tasks_background_queue,
        worker_url=settings.worker_url,
        worker_invoker_service_account=settings.worker_invoker_service_account,
    )
    try:
        return run_over_artifacts("recover", partial(run_recover, task_client=task_client))
    finally:
        task_client.close()


def run_over_artifacts(task: str, run: Callable[..., int | None]) -> int:
    """Run `run` over the runtime store and both artefact buckets, closing the pool after.
    Exits 1 when `run` returns a non-zero failure count."""
    try:
        settings = MaintenanceSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        failures = run(
            store=store,
            artifact_store=LiveArtifactStore(
                buckets={
                    Tier.working: settings.artifact_bucket_working,
                    Tier.pinned: settings.artifact_bucket_pinned,
                },
                inventory=LiveArtifactInventory(store=store),
            ),
        )
    finally:
        close_shared_pool()
    return 1 if failures else 0


class OperationAgeingSettings(BaseSettings):
    """The operation deadline, read under the name the API and the worker read it by."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    operation_deadline_seconds: int = Field(default=DEFAULT_OPERATION_DEADLINE_SECONDS, ge=1)


def run_age_operations(
    *, store: DatasetStore, deadline: timedelta, now: Clock | None = None
) -> int:
    """Fail abandoned operations, delete terminal ones and recorded sum refusals past the
    published retention and file reads past `FILE_READ_RETENTION`, and emit the four counts.
    A failed refusal or read delete is logged, its count emitted as `None` beside the others,
    and returned as one failure. Operations are judged on the database's clock, which `now`
    replaces in a test."""
    failed = fail_abandoned_operations(store=store, deadline=deadline, kinds=JOB_KINDS, now=now)
    deleted = delete_terminal_operations(store=store, older_than=WORKING_TIER_RETENTION, now=now)
    refusals: int | None = None
    try:
        refusals = delete_aged_sum_refusals(
            store=store,
            older_than=WORKING_TIER_RETENTION,
            now=now if now is not None else utc_now,
        )
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step="delete_aged_sum_refusals",
            error=str(exc),
        )
    reads: int | None = None
    try:
        reads = delete_aged_file_reads(
            store=store,
            older_than=FILE_READ_RETENTION,
            now=now if now is not None else utc_now,
        )
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step="delete_aged_file_reads",
            error=str(exc),
        )
    emit(
        "datasets_operations_aged",
        failed_abandoned_operations=failed,
        deleted_operations=deleted,
        deleted_sum_refusals=refusals,
        deleted_file_reads=reads,
    )
    return 0 if refusals is not None and reads is not None else 1


DAILY_COUNT_RETENTION_DAYS = 3
"""How many UTC days before today a `datasets.daily_count` row is kept. A reservation settles
in the day it names, so a row that old takes no more writes."""


def delete_aged_daily_counts(*, store: DatasetStore, now: Clock = utc_now) -> int:
    """Delete the `datasets.daily_count` rows of days more than `DAILY_COUNT_RETENTION_DAYS`
    before the UTC day of `now`, and return how many it deleted."""
    cutoff = now().astimezone(UTC).date() - timedelta(days=DAILY_COUNT_RETENTION_DAYS)
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "DELETE FROM datasets.daily_count WHERE day < %s RETURNING 1", (cutoff,)
        )
    return len(rows)


def age_operations() -> int:
    try:
        settings = OperationAgeingSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="age-operations", error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        status = run_age_operations(
            store=store,
            deadline=timedelta(seconds=settings.operation_deadline_seconds),
        )
        # Memo maintenance is independent of the operation ledger. Keep its failure
        # visible without changing the existing task's result during a rollback.
        try:
            removed = delete_expired_memos(store)
        except Exception as exc:
            emit("datasets_memo_cleanup_failed", severity="ERROR", error=type(exc).__name__)
        else:
            emit("datasets_memo_aged", deleted_memos=removed)
        try:
            counts = delete_aged_daily_counts(store=store)
        except Exception as exc:
            emit("datasets_daily_count_cleanup_failed", severity="ERROR", error=type(exc).__name__)
        else:
            emit("datasets_daily_counts_aged", deleted_daily_counts=counts)
        # The v2 retention is independent of the operation ledger too, and acts only on v2
        # rows: its failure is logged at ERROR and leaves the task's result as it was.
        run_v2_retention(store=store)
        return status
    finally:
        close_shared_pool()


def run_v2_retention(*, store: DatasetStore) -> int:
    """Mark the expired kept v2 versions nothing keeps (`expiry.mark_expired`), delete
    the unused definitions and the expired memo definition rows
    (`expiry.delete_unused_definitions`), then the object name registrations no writer needs
    (`expiry.delete_orphaned_registrations`), and emit one `datasets_v2_retention` line with
    the counts. A database without the v2 tables is skipped. Return 1 when a step failed, after
    one `datasets_maintenance_failed` line at ERROR naming the step, with the exception's type,
    message and traceback, else 0."""
    step = "mark_expired"
    try:
        with store.transaction() as tx:
            present = tx.fetch_one("SELECT 1 WHERE to_regclass('datasets.v2_dataset') IS NOT NULL")
        if present is None:
            return 0
        marked = mark_expired(store)
        step = "delete_unused_definitions"
        deleted = delete_unused_definitions(store)
        step = "delete_orphaned_registrations"
        registrations = delete_orphaned_registrations(store)
    except Exception as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            step=step,
            error=str(exc),
            error_type=type(exc).__name__,
            stack_trace=traceback.format_exc(),
        )
        return 1
    emit(
        "datasets_v2_retention",
        marked_versions=marked,
        deleted_definitions=deleted.definitions,
        deleted_versions=deleted.versions,
        deleted_definition_rows=deleted.definition_rows,
        deleted_registrations=registrations,
    )
    return 0


def run_delete_expired_pinned(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
    """Delete the pinned objects of every v2 version marked at least a day ago and still not
    kept (`expiry.delete_marked`), write one `datasets_expired_pinned_deleted` line, and return
    how many listings or deletes failed."""
    assert isinstance(artifact_store, LiveArtifactStore)
    outcome = delete_marked(store, artifact_store.named_objects(Tier.pinned))
    emit(
        "datasets_expired_pinned_deleted",
        severity="ERROR" if outcome.failed else "INFO",
        versions=outcome.versions,
        deleted_objects=len(outcome.objects),
        failed_deletes=outcome.failed,
    )
    return len(outcome.failed)


def delete_expired_pinned_command() -> int:
    return run_over_artifacts("delete-expired-pinned", run_delete_expired_pinned)


def purge_memo(*, question: str | None, dataset: str | None) -> int:
    """Remove a wrong reading or answer without reporting its text."""
    store = LiveDatasetStore(connections=shared_pool())
    try:
        removed = purge(
            store,
            question=normalise_query(question) if question is not None else None,
            dataset=dataset,
        )
        emit("datasets_memo_purged", deleted_memos=removed)
        return 0
    finally:
        close_shared_pool()


# `admin takedown`'s exit status when every write succeeded and a version it reached is still
# `withdrawing`: its check found an object that is not a tombstone, written after the
# tombstone pass by a writer that registered nothing. A rerun tombstones it.
TAKEDOWN_WITHDRAWING = 3


def takedown_command(*, version: str, reason: str, replaced_by: str | None, by: str) -> int:
    """Withdraw `version` and every version derived from it, and tombstone their objects in both
    buckets (`builds.takedown.take_down`). Writes one `datasets_version_taken_down` line with
    the run's state: `purged` when every version it reached has a purge row, else
    `withdrawing`, naming those versions, and the pinned objects a tombstone replaced, whose
    old generation sits in soft delete until the operator removes it. Exits 1 when a listing
    or a tombstone write failed, which a second run retries, `TAKEDOWN_WITHDRAWING` while a
    version is `withdrawing`, and 0 once all are `purged`. A run the takedown refuses writes
    one `datasets_maintenance_failed` line and exits 1."""
    try:
        settings = MaintenanceSettings()
    except ValidationError as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="takedown", error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        outcome = take_down(
            store,
            {tier: artifacts.named_objects(tier) for tier in Tier},
            version_id=version,
            reason=reason,
            withdrawn_by=by,
            replaced_by=replaced_by,
        )
    except TakedownRefused as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            error=str(exc),
        )
        return 1
    finally:
        close_shared_pool()
    emit(
        "datasets_version_taken_down",
        severity="ERROR" if outcome.failed else "INFO",
        version=outcome.version_id,
        replaced_by=replaced_by,
        state="withdrawing" if outcome.withdrawing else "purged",
        withdrawing=outcome.withdrawing,
        withdrawn=outcome.withdrawn,
        already_withdrawn=outcome.already,
        stale_datasets=outcome.stale,
        revoked_pairs=[f"{pair.subject_id}@{pair.content_version}" for pair in outcome.revoked],
        tombstoned_objects=len(outcome.tombstoned),
        failed_writes=outcome.failed,
        soft_deleted_pinned=outcome.soft_deleted,
        not_covered=(
            "components and pages drawn on these versions are not withdrawn, and cached "
            "copies are not purged from the edge"
        ),
    )
    if outcome.failed:
        return 1
    return TAKEDOWN_WITHDRAWING if outcome.withdrawing else 0


class IdMapLoad(NamedTuple):
    """What one id-map load did.

    `loaded` mappings it wrote, `already_present` mappings the map had as given and
    `targets_registered` target definitions it registered. `held_loaded` set-aside records it wrote
    to `datasets.held_id`, new or in place of one made under another taxonomy, and
    `held_already_present` ones that table had with the same reason and taxonomy.
    `conflicting` mappings and set-aside records it refused: the map has another target or support,
    the old id's definition does not import to the target, the registry has other bytes under
    the target or quarantined it, the old id is mapped where it would be set aside, or it is set aside
    for another reason under the same taxonomy. `source_missing` `spec_` ids the registry
    has no version 1 definition for. `unproven` `ops_` ids no stored proof ties to their target
    (`ops_proofs.insert_proven_mapping`). `skipped_ambiguous` old ids the reduction dropped for
    naming more than one target, and `skipped_held` those it set aside with no held record
    (`Reduction.unpublishable`): a reference that is neither `publishable` nor held by the
    importer, such as an `ops_` id `admin prove-ops` held. `skipped_recipes_changed` the `ops_` ids left unmapped because their recipes are
    not the ones `admin prove-ops` proved for the report."""

    loaded: int
    already_present: int
    targets_registered: int
    held_loaded: int
    held_already_present: int
    conflicting: int
    source_missing: int
    unproven: int
    skipped_ambiguous: int
    skipped_held: int
    skipped_recipes_changed: tuple[str, ...] = ()


class Rehearsal(NamedTuple):
    """A rehearsal's reduced mappings, the frozen taxonomy and aliases it imported under, and
    the graph release `admin prove-ops` proved its `ops_` outcomes on (`graph_release`),
    `None` when the report states none."""

    reduction: Reduction
    taxonomy: Taxonomy
    aliases: dict[str, str]
    graph_release: str | None = None


class ProofChecksStale(ValueError):
    """A rehearsal report that maps an `ops_` id and states no `proof_checks`, or other ones
    than `ops_proof.PROOF_CHECKS`: its `ops_` outcomes came from other checks than the ones
    this image runs, so `admin prove-ops` must run again."""

    refusal = "proof_checks_stale"

    def __init__(self, stated: object) -> None:
        super().__init__(
            f"the report states proof_checks {stated!r}, not {PROOF_CHECKS!r}: rerun "
            "datasets-maintenance admin prove-ops on this snapshot and rehearse again"
        )


class ProofReleaseStale(ValueError):
    """A rehearsal report that maps an `ops_` id and states another graph release than the one
    the process serves, or none: its `ops_` outcomes were proved on other inputs, so
    `admin prove-ops` must run again on the served release."""

    refusal = "proof_release_stale"

    def __init__(self, stated: object, served: str) -> None:
        super().__init__(
            f"the report states graph_release {stated!r}, not the served {served!r}: rerun "
            "datasets-maintenance admin prove-ops on this snapshot and rehearse again"
        )


def _served_release() -> str:
    """The id of the graph release the process serves, the one `admin prove-ops` proves on."""
    return get_release_service().snapshot().release_id


def read_rehearsal(report: Path, snapshot: Path) -> Rehearsal:
    """The reduced bare-id mappings (`id_map.reduce_outcomes`) of the rehearsal report at
    `report` over the references of the snapshot at `snapshot`, with the snapshot's taxonomy
    and aliases. The report names the snapshot it rehearsed by the SHA-256 of its bytes
    (`snapshot_sha256`).

    Raises:
        ValueError: a file is not JSON of the rehearsal's form, the report names another
            snapshot digest, the two name different releases, or the report lacks a
            reference's outcome.
        ProofChecksStale: The report maps an `ops_` id and states no `proof_checks`, or
            other ones than `ops_proof.PROOF_CHECKS`.
    """
    try:
        outcomes = json.loads(report.read_bytes())
        snapshot_bytes = snapshot.read_bytes()
        digest = hashlib.sha256(snapshot_bytes).hexdigest()
        if not isinstance(outcomes, dict) or outcomes.get("snapshot_sha256") != digest:
            raise ValueError(f"the report rehearses no snapshot of SHA-256 {digest}")
        source = json.loads(snapshot_bytes)
        references = _REFERENCES.validate_python(source["references"])
        taxonomy = Taxonomy.model_validate(source["taxonomy"])
        aliases = _ALIASES.validate_python(source["aliases"])
        release, outcome_map = outcomes["release"], outcomes["references"]
        if release != source["release"]:
            raise ValueError(
                f"the report rehearses release {release!r} and the snapshot {source['release']!r}"
            )
        if not isinstance(outcome_map, dict):
            raise ValueError("the report's references are not an object")
        reduction = reduce_outcomes(references, outcome_map)
        if any(old.startswith("ops_") for old in reduction.mapped) and (
            outcomes.get("proof_checks") != PROOF_CHECKS
        ):
            raise ProofChecksStale(outcomes.get("proof_checks"))
        graph_release = outcomes.get("graph_release")
        return Rehearsal(
            reduction,
            taxonomy,
            aliases,
            graph_release=None if graph_release is None else str(graph_release),
        )
    except (OSError, KeyError, TypeError, ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable rehearsal: {type(exc).__name__}: {exc}") from exc


class _Refused(Exception):
    """A mapping the load refuses, raised to roll back what its transaction wrote. `collided`
    is the target's canonical bytes when the registry has other bytes under it."""

    def __init__(self, outcome: str, collided: bytes | None = None) -> None:
        super().__init__(outcome)
        self.outcome = outcome
        self.collided = collided


def _load_one(
    tx: Transaction, rehearsal: Rehearsal, old_id: str, target: MappedId
) -> tuple[str, bool]:
    """Store the target of `old_id` and write its mapping, inside `tx`. Return the outcome and
    whether this call registered the target.

    Raises:
        _Refused: the mapping is refused, as `IdMapLoad` describes.
    """
    if old_id.startswith("ops_"):
        return _load_ops(tx, old_id, target)
    mapping = IdMapping(old_id=old_id, new_id=target.new_id, kind="spec_v1", support=target.support)
    _, sources = read_stored_definitions(tx, [old_id])
    source = sources.get(old_id)
    if source is None or source.identity_version != identity.IDENTITY_VERSION:
        raise _Refused("source_missing")
    reference = Reference(key=old_id, spec_id=old_id, definition=dict(source.identity))
    try:
        imported = import_base(
            reference, rehearsal.taxonomy, rehearsal.taxonomy, dict(rehearsal.aliases)
        )
        if identity.mint_spec_id(imported) != target.new_id:
            raise _Refused("conflicting")
        _, canonical = prepare_definition(
            json.loads(imported), rules=enabled_rules(), supplied_id=target.new_id
        )
        absent = registered_identity_version(tx, target.new_id) is None
        if (
            store_v2_definition(
                tx, dataset_id=target.new_id, canonical=canonical, schema_version=SCHEMA_VERSION
            )
            is V2Stored.COLLIDED
        ):
            raise _Refused("conflicting", collided=canonical)
    except (Held, identity.IdentityError, IdentityQuarantined):
        raise _Refused("conflicting") from None
    return _write_mapping(tx, mapping), absent


def _load_ops(tx: Transaction, old_id: str, target: MappedId) -> tuple[str, bool]:
    """Write the `ops` mapping of the op-spec id `old_id`, inside `tx`, selected from the
    proofs that tie its recipes to the target (`ops_proofs.insert_proven_mapping`), with
    support `rows_equal`, in place of any set-aside record of the id. Each recipe of `old_id` is
    read under a lock and must itself be eligible for its normal form's proof
    (`ops_proof.ineligible`). The report's entry names the target and proves nothing, and the
    load registers nothing.

    The recipes read under the lock must be the ones `admin prove-ops` proved: their
    identity (`ops_proof.recipes_identity`) equals the report's (`MappedId.recipes`).

    Raises:
        _Refused: `recipes_changed` when the recipes of `old_id` are not the ones the report
            proved, `conflicting` when the map has `old_id` elsewhere, and `unproven` when a
            recipe of `old_id` is ineligible, no proof ties every recipe to the target, or the
            target is quarantined or has no dataset row.
    """
    recipes = ops_proofs.recipes_of(tx, [old_id], lock=True)
    if target.recipes is None or recipes_identity(recipes) != target.recipes:
        raise _Refused("recipes_changed")
    eligible = {recipe.content_version for recipe in recipes if ineligible(recipe) is None}
    if ops_proofs.insert_proven_mapping(tx, old_id=old_id, new_id=target.new_id, eligible=eligible):
        delete_held_id(tx, old_id)
        return "loaded", False
    held = get_id_mapping(tx, old_id)
    if held is None:
        raise _Refused("unproven")
    if held == IdMapping(old_id=old_id, new_id=target.new_id, kind="ops", support="rows_equal"):
        return "already_present", False
    raise _Refused("conflicting")


def _write_mapping(tx: Transaction, mapping: IdMapping) -> str:
    """Write `mapping` inside `tx`, in place of any set-aside record of its old id, and return
    the outcome.

    Raises:
        _Refused: `conflicting` when the id map has the old id elsewhere.
    """
    if insert_id_mapping(tx, mapping):
        delete_held_id(tx, mapping.old_id)
        return "loaded"
    if get_id_mapping(tx, mapping.old_id) == mapping:
        return "already_present"
    raise _Refused("conflicting")


def _load_held(tx: Transaction, old_id: str, held: HeldId) -> str:
    """Record inside `tx` that the importer set `old_id` aside as `held`, in place of a record made
    under another taxonomy, and return the outcome.

    Raises:
        _Refused: `conflicting` when the id map has `old_id`, or it is set aside for another reason
            under the same taxonomy.
    """
    if get_id_mapping(tx, old_id) is not None:
        raise _Refused("conflicting")
    recorded = get_held_id(tx, old_id)
    if recorded == held:
        return "held_already_present"
    if recorded is not None and recorded.taxonomy_digest == held.taxonomy_digest:
        raise _Refused("conflicting")
    put_held_id(tx, old_id, held)
    return "held_loaded"


def load_id_map(store: DatasetStore, rehearsal: Rehearsal) -> IdMapLoad:
    """For each mapping of `rehearsal`, in one transaction per mapping: for a `spec_` id, read
    its version 1 definition from the registry, import it as the rehearsal did
    (`import_v1.import_base` over the rehearsal's taxonomy and aliases), refuse it unless it
    hashes to the mapping's target, register the target (`registry.store_v2_definition`) and
    write the mapping with kind `spec_v1`; for an `ops_` id, write the mapping with kind `ops`
    only from a stored proof (`_load_ops`). A refused mapping writes nothing, so a redirect
    always reaches a stored dataset, and a mapping replaces any set-aside record of its old id.
    Each set-aside old id of the reduction is then written to `datasets.held_id` with its reason
    and the digest of the rehearsal's taxonomy and aliases (`import_v1.import_digest`), in one
    transaction per id, in place of a record made under another taxonomy, which route 5's import
    form answers. An old id is either mapped or set aside: a mapping deletes its set-aside
    record. A second load under the same taxonomy writes nothing. A target the registry has
    other bytes under is quarantined (`LiveSpecRegistry.register_definition`)."""
    counts = dict.fromkeys(
        (
            "loaded",
            "already_present",
            "held_loaded",
            "held_already_present",
            "conflicting",
            "source_missing",
            "unproven",
        ),
        0,
    )
    recipes_changed: list[str] = []
    registered = 0
    registry = LiveSpecRegistry(store=store)
    for old_id, target in sorted(rehearsal.reduction.mapped.items()):
        try:
            with store.transaction() as tx:
                outcome, stored_now = _load_one(tx, rehearsal, old_id, target)
        except _Refused as refused:
            if refused.outcome == "recipes_changed":
                recipes_changed.append(old_id)
                continue
            counts[refused.outcome] += 1
            if refused.collided is not None:
                with contextlib.suppress(IdentityCollision, IdentityQuarantined):
                    registry.register_definition(
                        identity_definition=json.loads(refused.collided),
                        schema_version=SCHEMA_VERSION,
                        supplied_spec_id=target.new_id,
                    )
            continue
        counts[outcome] += 1
        registered += stored_now
    held = rehearsal.reduction.held
    digest = import_digest(rehearsal.taxonomy, rehearsal.aliases) if held else ""
    for old_id, reason in sorted(held.items()):
        try:
            with store.transaction() as tx:
                record = HeldId(reason=reason, taxonomy_digest=digest)
                counts[_load_held(tx, old_id, record)] += 1
        except _Refused as refused:
            counts[refused.outcome] += 1
    return IdMapLoad(
        loaded=counts["loaded"],
        already_present=counts["already_present"],
        targets_registered=registered,
        held_loaded=counts["held_loaded"],
        held_already_present=counts["held_already_present"],
        conflicting=counts["conflicting"],
        source_missing=counts["source_missing"],
        unproven=counts["unproven"],
        skipped_ambiguous=len(rehearsal.reduction.ambiguous),
        skipped_held=len(rehearsal.reduction.unpublishable),
        skipped_recipes_changed=tuple(recipes_changed),
    )


def load_id_map_command(*, report: Path, snapshot: Path) -> int:
    """Load the publishable bare-id mappings of a rehearsal into the id map, storing each
    target first (`load_id_map`). Writes one `datasets_id_map_loaded` line with the counts,
    and exits 1 for a rehearsal it cannot read, a report whose `ops_` outcomes come from other
    proof checks (`ProofChecksStale`) or another graph release than the served one
    (`ProofReleaseStale`), both before the database opens, a deployment with identity version
    2 off, any refused mapping, or any `ops_` id skipped because its recipes changed after
    `admin prove-ops` ran, which a new `admin prove-ops` run settles."""
    try:
        rehearsal = read_rehearsal(report, snapshot)
        if mint_version() != 2:
            raise ValueError("identity version 2 is off, so no target can be stored")
        if any(old.startswith("ops_") for old in rehearsal.reduction.mapped) and (
            rehearsal.graph_release != (served := _served_release())
        ):
            raise ProofReleaseStale(rehearsal.graph_release, served)
    except ValueError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="load-id-map",
            error=str(exc),
            refusal=getattr(exc, "refusal", "rehearsal_unreadable"),
        )
        return 1
    try:
        outcome = load_id_map(LiveDatasetStore(connections=shared_pool()), rehearsal)
    finally:
        close_shared_pool()
    refused = (
        outcome.conflicting
        + outcome.source_missing
        + outcome.unproven
        + len(outcome.skipped_recipes_changed)
    )
    emit(
        "datasets_id_map_loaded",
        severity="ERROR" if refused else "INFO",
        **outcome._asdict(),
    )
    return 1 if refused else 0


LABELLED = "'^({})$'".format(
    "|".join(
        (
            "secret-sha256:[0-9a-f]{16}",
            *(
                f"{prefix}[0-9a-f]{{{CALLER_KEY_DIGEST_LENGTH}}}"
                for prefix in CALLER_KEY_PREFIXES.values()
            ),
        )
    )
)
"""Every principal the pin door writes, as a POSIX pattern: a `Principal.label` or a caller key
of any kind in `dfo_data_tools.platform.wire.caller.CALLER_KEY_PREFIXES` (an address's `ip:` key, a vouched
account's `user:` value or a vouched `conversation:` value), so a new caller kind is left alone
without an edit here. A pin principal it does not match is the raw secret the image before
migration 0026 stored."""


SETTLE_STATEMENTS: tuple[str, ...] = (
    "LOCK TABLE datasets.artifact_reference IN SHARE ROW EXCLUSIVE MODE",
    f"""UPDATE datasets.artifact_reference AS labelled
SET created_at = LEAST(labelled.created_at, raw.created_at),
    removed_at = CASE
        WHEN labelled.removed_at IS NULL OR raw.removed_at IS NULL THEN NULL
        ELSE GREATEST(labelled.removed_at, raw.removed_at)
    END
FROM datasets.artifact_reference AS raw
WHERE raw.reference_kind = 'pin'
  AND raw.principal !~ {LABELLED}
  AND labelled.principal
      = 'secret-sha256:' || left(encode(sha256(convert_to(raw.principal, 'UTF8')), 'hex'), 16)
  AND labelled.artifact_digest = raw.artifact_digest
  AND labelled.subject_id = raw.subject_id
  AND labelled.content_version = raw.content_version
  AND labelled.reference_kind = raw.reference_kind""",
    f"""DELETE FROM datasets.artifact_reference AS raw
USING datasets.artifact_reference AS labelled
WHERE raw.reference_kind = 'pin'
  AND raw.principal !~ {LABELLED}
  AND labelled.principal
      = 'secret-sha256:' || left(encode(sha256(convert_to(raw.principal, 'UTF8')), 'hex'), 16)
  AND labelled.artifact_digest = raw.artifact_digest
  AND labelled.subject_id = raw.subject_id
  AND labelled.content_version = raw.content_version
  AND labelled.reference_kind = raw.reference_kind""",
    f"""UPDATE datasets.artifact_reference
SET principal = 'secret-sha256:' || left(encode(sha256(convert_to(principal, 'UTF8')), 'hex'), 16)
WHERE reference_kind = 'pin'
  AND principal !~ {LABELLED}""",
)
"""The statements of `0026_artifact_reference_principal_label.sql`, which the migration
explains, matching only a principal `LABELLED` does not, so an open caller's `ip:`, `user:` or
`conversation:` key and a second run are left alone. The lock queues pins until the transaction
ends: a pin landing between
the fold and the rewrite would otherwise make the rewrite collide with its row, or leave a raw
row the count reports."""


def run_settle(*, store: DatasetStore) -> int:
    """Run `SETTLE_STATEMENTS` in one transaction, emit the pin references with a raw
    secret, the version rows with no facts and the version rows whose output profile still
    names the enrichment `kind`, at `ERROR` when any exists, and return their number."""
    with store.transaction() as tx:
        for statement in SETTLE_STATEMENTS:
            tx.execute(statement)
        factless = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.version_record "
            "WHERE prepared_at IS NULL AND input_content_versions IS NULL",
        )
        raw = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.artifact_reference "
            f"WHERE reference_kind = 'pin' AND principal !~ {LABELLED}",
        )
        legacy_party_kind = _count(
            tx,
            "SELECT count(*) AS count FROM datasets.version_record "
            "WHERE output_profile -> 'enrichments' @> '[{\"field\": \"kind\"}]' "
            "OR immutable_body -> 'output_profile' -> 'enrichments' "
            '@> \'[{"field": "kind"}]\'',
        )
    unsettled = factless + raw + legacy_party_kind
    emit(
        "datasets_settled",
        severity="ERROR" if unsettled else "INFO",
        factless_versions=factless,
        raw_pin_principals=raw,
        legacy_party_kind_profiles=legacy_party_kind,
    )
    return unsettled


def run_rewrite_warnings(*, store: DatasetStore) -> None:
    """Rewrite the stored warnings in an old format (`warning_formats.rewrite_old_formats`) and
    emit one `datasets_warnings_rewritten` line counting the rows its committed pages rewrote,
    each page's count added once it has committed. When a page raises, the line is at `ERROR`
    and counts only the committed pages, and the exception propagates."""
    rewritten = 0
    try:
        for page in rewrite_old_formats(store):
            rewritten += page
    except Exception:
        emit("datasets_warnings_rewritten", severity="ERROR", rewritten_warning_rows=rewritten)
        raise
    emit("datasets_warnings_rewritten", severity="INFO", rewritten_warning_rows=rewritten)


def _count(tx: Transaction, sql: str) -> int:
    row = tx.fetch_one(sql)
    # `count(*)` without `GROUP BY` returns exactly one row.
    assert row is not None
    return int(cast(int, row["count"]))


def settle() -> int:
    try:
        unsettled = run_settle(store=LiveDatasetStore(connections=shared_pool()))
    finally:
        close_shared_pool()
    return 1 if unsettled else 0


def rewrite_warnings() -> int:
    try:
        run_rewrite_warnings(store=LiveDatasetStore(connections=shared_pool()))
    finally:
        close_shared_pool()
    return 0
