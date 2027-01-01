from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Literal, NamedTuple, cast

from dfo_spec_kit import identity
from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.allowance import LiveAllowanceLedger
from dfo_apis.datasets.admission.principals import ACCOUNT_LABEL_PATTERN
from dfo_apis.datasets.admission.retention_admission import sweep_copy_claims
from dfo_apis.datasets.execution.build_rule import V2_BUILD_RULE
from dfo_apis.datasets.identities.dataset_ids import dataset_ids, stored_alike
from dfo_apis.datasets.identities.id_map import MappedId, Reduction, reduce_outcomes
from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_base
from dfo_apis.datasets.runtime.config import (
    DEFAULT_OPERATION_DEADLINE_SECONDS,
    DatasetsConfigError,
)
from dfo_apis.datasets.serving.builds import component_retention
from dfo_apis.datasets.serving.builds.expiry import (
    delete_marked,
    delete_orphaned_registrations,
    delete_unused_definitions,
    mark_expired,
)
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps, RecoveredKeeps, recover_keeps
from dfo_apis.datasets.serving.builds.share_holds import (
    held_datasets,
    holders_to_repair,
    live_slot_pass_enabled,
    slot_digest,
)
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    VersionReads,
    judge,
    judged_under,
    restating_reason,
    unmoved_by,
)
from dfo_apis.datasets.serving.builds.takedown import (
    API_VERSION,
    RELIST_AFTER_PURGE,
    TAKEDOWN_TIME_LIMIT,
    FiguresWithheld,
    HeldByV2,
    NotBlocked,
    NotClosed,
    Reconciled,
    RowsInForceAgain,
    Takedown,
    TakedownLockTimeout,
    TakedownRefused,
    blocked_pairs,
    left_public,
    lift_block,
    planned_api_takedown,
    planned_closure,
    planned_ids,
    reconcile_withdrawn,
    rows_in_force_again,
    take_down,
    take_down_api,
    unwithdrawn_revocations,
)
from dfo_apis.datasets.serving.operations.dispatch import (
    RECOVER_JOBS_BATCH,
    RecoveredJobs,
    dispatch_job_if_due,
    recover_jobs,
)
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_KINDS,
    KEEP_RETRY_AFTER,
    LiveJobStore,
    built_lately,
    failed_lately,
    rebuild_mode,
)
from dfo_apis.datasets.serving.operations.move_facts_sweep import FILE_READ_RETENTION
from dfo_apis.datasets.serving.operations.store import (
    Clock,
    OperationBacklogFull,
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
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.maintenance import conversation_export, overlaps
from dfo_apis.maintenance.capped_place_lists import run_recheck_place_lists
from dfo_apis.maintenance.edge import (
    EdgePurge,
    EdgePurgeFailed,
    configured_purge,
    purge_dataset_files,
)
from dfo_apis.maintenance.reconciliation import sweep
from dfo_apis.maintenance.way_back import stating_the_way_back
from dfo_apis.presentation.components.accounts import FinishedDeletions, finish_deletions
from dfo_apis.presentation.components.mapped_card import LiveCardCheck
from dfo_apis.presentation.components.mapping import (
    Mapped,
    Outcome,
    layout_counts,
    map_components,
    map_scheduled_components,
    mapping_enabled,
    outcome_counts,
    reconcile_owners,
    stated_counts,
)
from dfo_apis.presentation.components.withdraw import (
    TakedownImpact,
    pages_referencing,
    purge_tags,
    withdraw_component,
    withdraw_drawn_on,
)
from dfo_apis.presentation.components.write import (
    Recovery,
    age_component_writes,
    recover_component_writes,
)
from dfo_apis.presentation.shares.slot_pass import SlotDeps, repair_slot
from dfo_apis.presentation.shares.withdrawn_cards import (
    AffectedShares,
    Drawings,
    FramePairs,
    PublicVersions,
    affected_shares,
    find_drawings,
    old_cards,
    public_versions,
    shares_with_component,
)
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_apis.presentation.store.v2_components import (
    OPERATOR_CAUSE,
    SHOWS_LIVE,
    STILL_DRAWS,
    slots_given_card,
)
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import (
    component_live,
    dataset_blocks,
    ops_proofs,
    pinned_map,
    same_data,
    takedown_causes,
    takedown_closure,
    v2_versions,
    withdrawals,
    withheld_rows,
)
from dfo_apis.stores.database.answer_memo import delete_expired_memos, purge
from dfo_apis.stores.database.dataset_blocks import DatasetBlock, refused_among
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    HeldId,
    IdMapping,
    delete_held_id,
    get_held_id,
    get_id_mapping,
    insert_id_mapping,
    lock_old_id,
    put_held_id,
    registered_identity_version,
)
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
from dfo_apis.stores.dataset_records.warning_formats import rewrite_old_formats
from dfo_apis.stores.specs.errors import IdentityCollision, IdentityQuarantined
from dfo_apis.stores.specs.reader import LiveSpecReader, read_stored_definitions
from dfo_apis.stores.specs.registry import LiveSpecRegistry, V2Stored, store_v2_definition
from dfo_apis.stores.specs.runtime import enabled_rules, import_digest
from dfo_apis.stores.specs.v2 import Taxonomy, prepare_definition
from dfo_data_tools.indexes.binding.release import bound_release, release_uri
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.memo import normalise_query
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.job_output import (
    JobRefusal,
    failure_text,
    failure_trace,
    key_digest,
)
from dfo_data_tools.platform.wire.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES
from dfo_data_tools.release.format import read_activated_pointer
from dfo_data_tools.release.serving.service import Release, get_release_service


def revoking_ids(datasets: DatasetStore, spec_id: str) -> tuple[str, ...] | None:
    """The ids whose revocation withdraws a pair naming `spec_id`, as
    `dfo_apis.presentation.frames.frame_store.LiveFrameStore` reads them: `spec_id` and every served id the registry
    binds to it (`subject_ids.served_subject_ids`), none for an id no definition registers,
    such as an `ops_` op-spec. `None` when `spec_id` or a served id bound to it is quarantined,
    which no read of the pair answers."""
    try:
        return served_subject_ids(spec_id, spec_reader=LiveSpecReader(store=datasets))
    except SpecNotFound:
        return ()
    except IdentityQuarantined:
        return None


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
        emit("datasets_maintenance_failed", severity="ERROR", task="sweep", error=failure_text(exc))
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


def _run_step[T, F](
    *,
    task: str,
    step: str,
    run: Callable[[], T],
    fallback: F,
    failures: list[str] | None = None,
) -> T | F:
    """Run one step of `task` and return what it returns. A step that raises writes one
    `datasets_maintenance_failed` `ERROR` line naming `step`, with the exception and its
    traceback, adds `step` to `failures` when given and returns `fallback`, so the steps after
    it run."""
    try:
        return run()
    except Exception as exc:
        if failures is not None:
            failures.append(step)
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task=task,
            step=step,
            error=failure_text(exc),
            stack_trace=failure_trace(exc),
        )
        return fallback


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
    (`repair_slots`). It finishes the account deletions that were cut off
    (`accounts.finish_deletions`). Then it checks the objects of withdrawn
    versions
    (`takedown.reconcile_withdrawn` in check mode), and checks for v1 revocations of pairs
    whose kept v2 version has no withdrawal (`takedown.unwithdrawn_revocations`). The object
    check covers each withdrawal with no purge row, and writes the row of each whose registered
    and listed names are all tombstones in both buckets, and lists again each version purged in
    the last `takedown.RELIST_AFTER_PURGE`. Return how many keeps failed again, plus how many
    jobs were left undispatched, plus one when a queue denied a lookup (`RecoveredJobs.lookups_denied`), plus
    one when the run made lookups and the queues answered none of them
    (`RecoveredJobs.lookups_unavailable`), plus how many job listings the store could not
    answer (`RecoveredJobs.failed_listings`, on one `datasets_job_listings_failed` `ERROR`
    line), plus how many slot repairs and account deletions failed, plus one when the legacy
    component mapping raised
    (on one `datasets_component_mapping_failed` `ERROR` line, after which the run goes on to its
    counts and checks), plus one per other step that raised (`_run_step`, named under
    `failed_steps` on the counts line; the steps after it still run), plus how many
    objects the check found under purged versions and how many listings or reads failed, plus
    how many withdrawals are overdue, plus how many versions the revocation check found. v1 operations are left to the reads that
    poll them and to `age-operations`.

    The maintenance identity writes no object. It writes one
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
    withdraws it.

    Last, it names each takedown that left components unwithdrawn (`unfinished_takedowns`) on one
    `datasets_takedowns_unfinished` line, an `ERROR` once one is older than
    `UNPURGED_ERROR_AFTER`. That fails no run: a deployment with component takedown off cannot
    clear it."""
    assert isinstance(artifact_store, LiveArtifactStore)
    artifacts = artifact_store
    failed_steps: list[str] = []
    step = partial(_run_step, task="recover", failures=failed_steps)
    recovered = step(
        step="recover_keeps",
        run=lambda: recover_keeps(
            store, artifact_store.named_copies(source=Tier.working, target=Tier.pinned)
        ),
        fallback=RecoveredKeeps(finished=0, expired=0, failed=0),
    )
    jobs = step(
        step="recover_jobs",
        run=lambda: recover_jobs(
            job_store=job_store if job_store is not None else LiveJobStore(store=store),
            task_client=task_client,
        ),
        fallback=RecoveredJobs(dispatched=0, failed=0, undispatched=0),
    )
    no_repairs = SlotRepairs(repaired=0, ended=0, failed=0)
    slots = (
        step(
            step="repair_slots",
            run=lambda: repair_slots(
                store, artifact_store.named_copies(source=Tier.working, target=Tier.pinned)
            ),
            fallback=no_repairs,
        )
        if live_slot_pass_enabled()
        else no_repairs
    )
    # Before the write repair: the release of an account's last withdrawal would hide the account
    # from this step while its daily counts remain.
    deletions = step(
        step="finish_account_deletions",
        run=lambda: finish_account_deletions(store),
        fallback=FinishedDeletions(),
    )
    component_writes = _repair_component_writes(store)
    mapping_failed = 0
    mapped = Mapped(0, 0, None)
    if mapping_enabled():
        try:
            mapped = _map_legacy_period(store, artifact_store)
        except Exception as exc:
            mapping_failed = 1
            emit(
                "datasets_component_mapping_failed",
                severity="ERROR",
                error=failure_text(exc),
                stack_trace=failure_trace(exc),
            )
    calculation_builds, calculation_builds_failed = step(
        step="build_calculations",
        run=lambda: build_calculations(store, mapped.awaited, task_client=task_client),
        fallback=(0, 0),
    )
    if jobs.failed_listings:
        emit(
            "datasets_job_listings_failed",
            severity="ERROR",
            failed_job_listings=list(jobs.failed_listings),
            action=(
                "the store could not list these jobs; check the database's health, and the next "
                "`recover` run recovers them"
            ),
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
    checked = step(
        step="reconcile_withdrawn",
        run=lambda: reconcile_withdrawn(
            store,
            {tier: artifacts.named_objects(tier) for tier in Tier},
            tombstone=False,
            verified_by="recover",
        ),
        fallback=Reconciled(),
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
        overdue = step(step="withdrawn_before", run=lambda: _overdue(store, checked), fallback=[])
        emit(
            "datasets_withdrawals_unpurged",
            severity="ERROR" if overdue else "WARNING",
            versions=checked.unpurged,
            overdue=overdue,
            objects=checked.found,
            action=(
                "run `admin takedown` for each version with its stored --replaced-by and the "
                "commit that serves as --serving, which tombstones every registered and listed "
                "name and writes the purge row"
            ),
        )
    unpaired = step(
        step="unwithdrawn_revocations", run=lambda: unwithdrawn_revocations(store), fallback=[]
    )
    unfinished = step(
        step="unfinished_takedowns", run=lambda: unfinished_takedowns(store), fallback=None
    )
    # Last, since the first opens the graph release, and its builds go before the checks.
    live_builds, live_builds_failed = step(
        step="queue_live_builds",
        run=lambda: queue_live_builds(store, task_client=task_client),
        fallback=(0, 0),
    )
    pinned_checks, pinned_checks_failed = step(
        step="queue_pinned_checks",
        run=lambda: queue_pinned_checks(store, task_client=task_client),
        fallback=(0, 0),
    )
    if unfinished:
        emit(
            "datasets_takedowns_unfinished",
            severity="ERROR" if any(each.overdue for each in unfinished) else "WARNING",
            takedowns=[
                {
                    "version": each.version,
                    "components_not_withdrawn": each.components,
                    "overdue": each.overdue,
                    "command": each.command,
                }
                for each in unfinished
            ],
            action=(
                "with DFO_TAKEDOWN_COMPONENTS on, run each `command`, which withdraws the "
                "components, queues a failed component pass again and purges the cached copies. "
                "Let a dataset whose head was withdrawn since build again first: a live "
                "chart that waits for its next version is withdrawn for good by a run before "
                "that. `--serving` in it is the commit of the image this job ran on: give the one "
                "the apis service names in `x-dfo-commit` now. No store keeps the count given to "
                "--accept-unnamed, so the run asks for it again"
            ),
        )
    if unpaired:
        emit(
            "datasets_revoked_pins_unwithdrawn",
            severity="ERROR",
            versions=sorted({pair.version_id for pair in unpaired}),
            pairs=[f"{pair.subject_id}@{pair.content_version}" for pair in unpaired],
            action=(
                "run `admin takedown` for each version, with the commit that serves as "
                "--serving, so v2 withdraws the version kept from each pair v1 revoked"
            ),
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
        finished_account_deletions=deletions.finished,
        failed_account_deletions=deletions.failed,
        settled_component_writes=component_writes.settled,
        released_component_withdrawals=component_writes.released,
        failed_component_repair=component_writes.failed,
        mapped_legacy_components=mapped.mapped,
        deferred_legacy_components=mapped.deferred,
        legacy_component_counts=outcome_counts(mapped.outcomes),
        legacy_layout_counts=layout_counts(mapped.outcomes),
        legacy_components_left=mapped.next_after is not None,
        unfinished_takedowns="not checked" if unfinished is None else len(unfinished),
        failed_legacy_mapping=mapping_failed,
        calculation_builds=calculation_builds,
        failed_calculation_builds=calculation_builds_failed,
        live_builds=live_builds,
        failed_live_builds=live_builds_failed,
        pinned_checks=pinned_checks,
        failed_pinned_checks=pinned_checks_failed,
        task_lookups=jobs.lookups,
        failed_task_lookups=jobs.failed_lookups,
        denied_task_lookups=jobs.denied_lookups,
        timed_out_task_lookups=jobs.timed_out_lookups,
        unasked_jobs=jobs.unasked,
        failed_job_listings=list(jobs.failed_listings),
        job_recovery_cut_short=jobs.cut_short,
        failed_steps=list(failed_steps),
    )
    return (
        recovered.failed
        + jobs.undispatched
        + int(jobs.lookups_denied)
        + int(jobs.lookups_unavailable)
        + len(jobs.failed_listings)
        + slots.failed
        + deletions.failed
        + component_writes.failed
        + mapping_failed
        + calculation_builds_failed
        + live_builds_failed
        + pinned_checks_failed
        + len(checked.late)
        + len(checked.failed)
        + len(overdue)
        + len({pair.version_id for pair in unpaired})
        + len(failed_steps)
    )


@dataclass(frozen=True)
class UnfinishedTakedown:
    """A takedown of `version` that left `components` unwithdrawn, whether its withdrawal is
    `overdue`, and the `command` that finishes it."""

    version: str
    components: int
    overdue: bool
    command: str


def unfinished_takedowns(store: DatasetStore) -> list[UnfinishedTakedown] | None:
    """The takedowns whose versions, derived ones included, components not withdrawn still draw
    on, as a run with component takedown off or a failed component withdrawal leaves them. It
    leaves pages out, since a takedown withdraws none, and v1 cards with no v2 component, which
    the mapping withdraws. Nothing records an edge purge that was skipped, so a takedown with no
    component left is not here. `None` when the job has no Presentation database user, since it
    cannot read the components."""
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        return None
    with store.transaction() as tx:
        withdrawn = {
            cast(str, row["version_id"]): row
            for row in tx.fetch_all(
                "SELECT version_id, withdrawn_by, reason, replaced_by FROM datasets.withdrawal"
            )
        }
    if not withdrawn:
        return []
    drawn: dict[str, set[str]] = {}
    for row in _drawn_on(store, list(withdrawn)):
        if row["kind"] != "page":
            version = cast(str, row["version_id"])
            by = cast(str, withdrawn[version]["withdrawn_by"])
            root = by.removeprefix(v2_versions.LINEAGE_PREFIX) if _inherited(by) else version
            drawn.setdefault(root, set()).add(cast(str, row["id"]))
    with store.transaction() as tx:
        overdue = set(withdrawals.withdrawn_before(tx, list(drawn), UNPURGED_ERROR_AFTER))
    return [
        UnfinishedTakedown(
            version=root,
            components=len(components),
            overdue=root in overdue,
            command=_command_line(
                "admin",
                "takedown",
                root,
                reason=cast(str, withdrawn[root]["reason"]),
                by=cast(str, withdrawn[root]["withdrawn_by"]),
                replaced_by=cast("str | None", withdrawn[root]["replaced_by"]),
                serving="COMMIT",
            ),
        )
        for root, components in sorted(drawn.items())
        if root in withdrawn
    ]


def _inherited(withdrawn_by: str) -> bool:
    return withdrawn_by.startswith(v2_versions.LINEAGE_PREFIX)


def _overdue(store: DatasetStore, checked: Reconciled) -> list[str]:
    """The unpurged versions of `checked` withdrawn more than `UNPURGED_ERROR_AFTER` ago."""
    with store.transaction() as tx:
        return withdrawals.withdrawn_before(tx, checked.unpurged, UNPURGED_ERROR_AFTER)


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
                    holder_digest=slot_digest(holder_id),
                    error=failure_text(exc),
                )
    finally:
        close_presentation_pool()
    return SlotRepairs(repaired=len(holders) - failed, ended=ended, failed=failed)


def finish_account_deletions(store: DatasetStore) -> FinishedDeletions:
    """Run `accounts.finish_deletions`, or nothing when the job has no Presentation database user."""
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        return FinishedDeletions()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return finish_deletions(presentation=presentation, datasets=store)
    finally:
        close_presentation_pool()


def _repair_component_writes(store: DatasetStore) -> Recovery:
    # Repair also runs when the component routes are unmounted after a rollback.
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        return Recovery()
    try:
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            return recover_component_writes(presentation=presentation, datasets=store)
        finally:
            close_presentation_pool()
    except Exception as exc:
        emit("datasets_component_repair_failed", severity="ERROR", error=type(exc).__name__)
        return Recovery(failed=1)


def _map_legacy_period(store: DatasetStore, artifact_store: LiveArtifactStore) -> Mapped:
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with LiveCardCheck(store) as check:
            return map_scheduled_components(
                presentation=presentation,
                datasets=store,
                copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
                check=check,
                originals=check.originals,
            )
    finally:
        close_presentation_pool()


def _private_object(source: str) -> bytes:
    """The bytes of the local file or `gs://bucket/object` that `source` names.

    Raises:
        ExportRefused: The `gs://` object cannot be read.
    """
    if not source.startswith("gs://"):
        return Path(source).read_bytes()
    bucket, _, name = source.removeprefix("gs://").partition("/")
    with conversation_export.bucket_reads(bucket) as reads:
        return conversation_export.read_object(reads, name)


def share_owners(source: str) -> dict[str, str | None]:
    """The website account of each share id, from the JSON object at `source`
    (`_private_object`). The export links people to shares, so a refusal quotes none of it.

    Raises:
        JobRefusal: The text is no such object.
        ExportRefused: The `gs://` object cannot be read.
    """
    text = _private_object(source)
    try:
        return TypeAdapter(dict[str, str | None]).validate_json(text)
    except ValidationError:
        raise JobRefusal(f"{source} is no JSON object of share ids and their owners") from None


def _followed(source: str) -> dict[tuple[str, str], str]:
    """The `/v2` dataset of each v1 frame, from the JSON object of `ID/VERSION` names at `source`.

    Raises:
        JobRefusal: The text is no such object.
        ExportRefused: The `gs://` object cannot be read.
    """
    try:
        named = TypeAdapter(dict[str, str]).validate_json(_private_object(source))
        pairs = {tuple(name.split("/")): dataset for name, dataset in named.items()}
        return TypeAdapter(dict[tuple[str, str], str]).validate_python(pairs)
    except ValidationError:
        raise JobRefusal(f"{source} is no JSON object of v1 frames and their datasets") from None


def check_old_shares(listing: str) -> int:
    """Compare the website's old `share` rows with the shares held here. `listing` is a JSON
    object of each row's id and `created_at`. A share taken down here counts as copied.

    Exits 1 while a row is `missing` or `different`, meaning another share holds its id. The
    `old_shares_checked` line of a run that exits 0 has `checked`, the listing's SHA-256, which
    the website needs to erase the rows."""
    text = _private_object(listing)
    try:
        rows = TypeAdapter(dict[str, AwareDatetime]).validate_json(text)
    except ValidationError:
        raise JobRefusal(f"{listing} is no JSON object of share ids and their dates") from None
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            held = {
                row["id"]: row
                for row in tx.fetch_all(
                    "SELECT id, created_at, deleted_at IS NOT NULL AS taken_down "
                    "FROM presentation.share WHERE id = ANY(%s)",
                    (list(rows),),
                )
            }
    finally:
        close_presentation_pool()
    counts = {"copied": 0, "taken_down": 0, "missing": 0, "different": 0}
    for share_id, created_at in rows.items():
        share = held.get(share_id)
        if share is None:
            result = "missing"
        elif share["created_at"] != created_at:
            result = "different"
        else:
            result = "taken_down" if share["taken_down"] else "copied"
        counts[result] += 1
        if result in {"missing", "different"}:
            digest = key_digest("share", share_id)
            emit("old_share_not_copied", severity="ERROR", digest=digest, result=result)
    failed = bool(counts["missing"] or counts["different"])
    emit(
        "old_shares_checked",
        severity="ERROR" if failed else "INFO",
        shares=len(rows),
        **counts,
        checked=None if failed else hashlib.sha256(text).hexdigest(),
    )
    return int(failed)


def map_components_command(
    *,
    after: str,
    limit: int,
    owner_export: str | None,
    drain: bool,
    dry_run: bool = False,
    follow: str | None = None,
) -> int:
    """Map old components manually and optionally drain every remaining batch. Exits 1 when a
    component is deferred, or when one batch without `drain` leaves ids, which its
    `legacy_component_mapping` line states by `ids_left`.

    Each id that stays on v1, and each mapped share whose component page has a slot its own page
    never draws, has one `legacy_component_stays_on_v1` WARNING line with its
    `code` and its digest (`mapping.Outcome`), and the last line,
    `legacy_component_mapping_counts`, counts the ids of the whole run by result, code, kind and
    mode, those whose sources or warnings `/v2` states otherwise, each on its own
    `legacy_component_states_differently` line, and the mapped shares by what became of their
    arrangement, each that gave no layout on its own `legacy_component_without_layout` line. With
    `dry_run` the lines and the exit code are those of a real run, and nothing is written, the
    owner export included. A real run queues the build due of each dataset that a
    live card on a calculation waits for (`build_calculations`) and counts the builds on a
    `legacy_calculation_builds` line. `follow` names the datasets of v1 frames that no proof covers
    (`map_components`)."""

    def run(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
        assert isinstance(artifact_store, LiveArtifactStore)
        owners = {} if owner_export is None else share_owners(owner_export)
        followed = {} if follow is None else _followed(follow)
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            reconciled = 0
            if owners and not dry_run:
                named = reconcile_owners(presentation, owners)
                reconciled = named["named"]
                emit("legacy_share_owners", dry_run=False, shares=len(owners), **named)
            copies = artifact_store.named_copies(source=Tier.working, target=Tier.pinned)
            cursor = after
            outcomes: list[Outcome] = []
            awaited: set[str] = set()
            with LiveCardCheck(store) as check:
                while True:
                    result = map_components(
                        presentation=presentation,
                        datasets=store,
                        copies=copies,
                        check=check,
                        originals=check.originals,
                        limit=limit,
                        after=cursor,
                        dry_run=dry_run,
                        follow=followed,
                    )
                    outcomes.extend(result.outcomes)
                    awaited |= result.awaited
                    for outcome in result.outcomes:
                        if outcome.code is not None:
                            emit(
                                "legacy_component_stays_on_v1",
                                severity="WARNING",
                                dry_run=dry_run,
                                **outcome.named(),
                                result=outcome.result,
                                code=outcome.code,
                                detail=outcome.detail,
                            )
                        if outcome.layout not in {None, "stored"}:
                            emit(
                                "legacy_component_without_layout",
                                severity="WARNING",
                                dry_run=dry_run,
                                **outcome.named(),
                                layout=outcome.layout,
                            )
                        if outcome.stated:
                            emit(
                                "legacy_component_states_differently",
                                dry_run=dry_run,
                                **outcome.named(),
                                differences=outcome.stated,
                            )
                    emit(
                        "legacy_component_mapping",
                        dry_run=dry_run,
                        reconciled_owners=reconciled,
                        mapped=result.mapped,
                        deferred=result.deferred,
                        ids_left=result.next_after is not None,
                    )
                    if not drain or result.next_after is None:
                        break
                    cursor = result.next_after
            emit(
                "legacy_component_mapping_counts",
                dry_run=dry_run,
                counts=outcome_counts(outcomes),
                stated_differences=stated_counts(outcomes),
                layouts=layout_counts(outcomes),
            )
            if awaited and not dry_run:
                try:
                    with live_task_client() as task_client:
                        builds, failed = build_calculations(store, awaited, task_client=task_client)
                except DatasetsConfigError as exc:
                    emit(
                        "legacy_calculation_builds",
                        severity="WARNING",
                        left=len(awaited),
                        error=failure_text(exc),
                    )
                else:
                    emit("legacy_calculation_builds", builds=builds, failed=failed)
            deferred = sum(outcome.result == "deferred" for outcome in outcomes)
            return deferred or int(result.next_after is not None)
        finally:
            close_presentation_pool()

    return run_over_artifacts("admin map-components", run)


LIVE_BUILD_RETRY = timedelta(hours=1)
"""How long after a failed build of a dataset that live cards show or wait for `recover` queues the
next one. Each further failure in a row doubles it, up to `LIVE_BUILD_RETRY_LONGEST`."""

LIVE_BUILD_RETRY_LONGEST = timedelta(days=1)
"""The daily refresh tries a stale dataset as often."""


def build_calculations(
    store: DatasetStore, awaited: Collection[str], *, task_client: TaskClient
) -> tuple[int, int]:
    """Queue the build that is due of each dataset that live cards on a proven calculation wait for
    (`Mapped.awaited`), as `enqueue_live_refresh` does, so that a later run maps the card. That is
    the first version, or the next one where the latest is stale, withdrawn or expired
    (`staleness.judge`): the daily refresh reaches a dataset only once a live card follows it. A
    dataset that a block refuses gets none, nor does one whose last build failed lately
    (`LIVE_BUILD_RETRY`). A full background queue leaves the rest to a later run, which is no
    failure."""
    if not awaited:
        return 0, 0
    due: list[tuple[str, str]] = []
    with store.transaction() as tx:
        now, newest = v2_versions.database_now(tx), v2_versions.newest_activation(tx)
        for dataset_id in sorted(set(awaited) - refused_among(tx, set(awaited))):
            head = v2_versions.get_head(tx, dataset_id)
            mode: str | None = "latest"
            if head is not None and head.dataset.latest_version is not None:
                mode = judge(tx, head, serving=None, now=now, newest=newest, by_content=False).due
            if mode is not None and not _live_build_waits(tx, dataset_id, mode):
                due.append((dataset_id, mode))
    return enqueue_live_refresh(
        due,
        jobs=LiveJobStore(store=store),
        task_client=task_client,
        refusal_event="datasets_calculation_builds_left",
    )


def _live_build_waits(tx: Transaction, dataset_id: str, mode: str) -> bool:
    return failed_lately(
        tx,
        dataset=dataset_id,
        mode=mode,
        build_rule=V2_BUILD_RULE,
        within=LIVE_BUILD_RETRY,
        longest=LIVE_BUILD_RETRY_LONGEST,
    )


def live_datasets(tx: Transaction) -> set[str]:
    """The datasets that live shares and live components follow, while their passes run."""
    held = held_datasets(tx) if live_slot_pass_enabled() else []
    subscribed = component_live.datasets(tx) if component_live.scheduling_enabled() else []
    return {*held, *subscribed}


def queue_live_builds(store: DatasetStore, *, task_client: TaskClient) -> tuple[int, int]:
    """Queue the builds of `live_datasets` that are due (`stale_live_datasets`) and that the daily
    tasks left out for a full queue, or whose last one failed and has waited `LIVE_BUILD_RETRY`.
    One that is queued, or ended well in the last day, is left to those tasks: a dataset can stay
    due after a build, as one with a list of places that cannot be read does. The release is opened
    only where a build has a place and a dataset that can have one was not yet judged by the release
    the pointer names (`staleness.judged_under`)."""
    jobs = LiveJobStore(store=store)
    if jobs.upkeep_waits():
        return 0, 0

    def free(tx: Transaction, dataset_id: str, mode: str) -> bool:
        return not _live_build_waits(tx, dataset_id, mode) and not built_lately(
            tx,
            dataset=dataset_id,
            mode=mode,
            build_rule=V2_BUILD_RULE,
            within=LIVE_BUILD_RETRY_LONGEST,
        )

    with store.transaction() as tx:
        live = live_datasets(tx)
        # A release makes the `latest` build due, which a block refuses.
        open_to_builds = live - refused_among(tx, live)
        heads = [
            v2_versions.get_dataset(tx, each) for each in open_to_builds if free(tx, each, "latest")
        ]
    judged = [under for head in heads if head and (under := judged_under(head))]
    serving = served_release() if _pointer_moved_since(judged) else None
    stale = stale_live_datasets(store, lambda _: live, serving=serving, report=False)
    with store.transaction() as tx:
        due = [(dataset_id, mode) for dataset_id, mode in stale if free(tx, dataset_id, mode)]
    return enqueue_live_refresh(due, jobs=jobs, task_client=task_client)


def queue_pinned_checks(store: DatasetStore, *, task_client: TaskClient) -> tuple[int, int]:
    """Queue the checks of kept versions (`enqueue_pinned_checks`) where the daily tasks do and one
    has a place."""
    jobs = LiveJobStore(store=store)
    scheduled = live_slot_pass_enabled() or component_live.scheduling_enabled()
    if not scheduled or jobs.upkeep_waits(check=True):
        return 0, 0
    return enqueue_pinned_checks(store, jobs=jobs, task_client=task_client)


def _pointer_moved_since(activations: Collection[int]) -> bool:
    """Whether the release pointer moved after the earliest of `activations`. It reads the pointer
    alone. `True` where that cannot be read, so that `served_release` reports why."""
    if not activations:
        return False
    try:
        pointer = read_activated_pointer(release_uri() or "")
    except Exception:
        return True
    return pointer is None or pointer[1] > min(activations)


def served_release() -> ServingRelease | None:
    """The release the services serve, by which the daily refresh judges. `None`, with one `ERROR`
    line, where it cannot be read: the refresh then goes by the marks and the age of the data."""
    try:
        return ServingRelease.of(get_release_service().snapshot())
    except Exception as exc:
        emit("datasets_live_release_unread", severity="ERROR", error=failure_text(exc))
        return None


def stale_live_datasets(
    store: DatasetStore,
    discover: Callable[[Transaction], Iterable[str]],
    *,
    serving: ServingRelease | None,
    report: bool = True,
) -> list[tuple[str, str]]:
    """The stale live datasets that a build is due for (`staleness.judge`), oldest first, each
    with the mode of that build, regardless of holder kind. A dataset a block refuses, by id alone,
    has none due, and one whose next version would be refused again has the check of the version it
    keeps alone. A version that is withdrawn or expired makes no build due here by itself: the next
    request asks for it. With `report`, a `datasets_live_versions_refused` line counts and names
    every dataset whose charts keep an earlier version while the refusal of the next one stands. A
    head that `serving` leaves unchanged is recorded as held under it (`staleness.unmoved_by`), so
    that no later run reads the release for it."""
    unmoved: list[v2_versions.Dataset] = []
    stale: list[tuple[v2_versions.Dataset, str]] = []
    refused: list[str] = []
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        # Without a release, a refusal stands until a build has recorded a later one.
        newest = v2_versions.newest_activation(tx) if serving is None else None
        for dataset_id in discover(tx):
            head = v2_versions.get_head(tx, dataset_id)
            if head is None or head.dataset.latest_version is None:
                continue
            judged = judge(tx, head, serving=serving, now=now, newest=newest, by_content=False)
            if judged.refusal is not None:
                refused.append(dataset_id)
            if judged.reason is not None and judged.due is not None:
                stale.append((head.dataset, judged.due))
            if serving is not None and unmoved_by(tx, head, serving=serving, now=now):
                unmoved.append(head.dataset)
        if serving is not None and serving.activation is not None:
            v2_versions.hold_heads(tx, unmoved, activation=serving.activation)
    if refused and report:
        emit(
            "datasets_live_versions_refused",
            severity="WARNING",
            count=len(refused),
            datasets=sorted(refused),
        )
    stale.sort(key=lambda d: (d[0].head_read_at is not None, d[0].head_read_at, d[0].dataset_id))
    return [(dataset.dataset_id, mode) for dataset, mode in stale]


PINNED_CHECKS_BATCH = 100
"""The most checks of kept versions that one pass queues."""


def pinned_checks_due(store: DatasetStore) -> list[tuple[str, str]]:
    """The dataset of each calculated version that a card, a share or a citation keeps and that is
    to be stated again (`staleness.restating_reason`), with the mode of the rebuild that does so, at
    most `PINNED_CHECKS_BATCH`, the longest untried first. One whose rebuild failed waits, and takes
    no place meanwhile. The rebuild gives the version again under its id and moves no head. A
    dataset a block refuses has none due, by id alone. Every kept calculation is judged, a batch at
    a time."""
    due: list[tuple[str, str]] = []
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        for ids in batched(v2_versions.kept_calculations(tx), PINNED_CHECKS_BATCH):
            due += _to_state_again(tx, ids, now=now)
            if len(due) >= PINNED_CHECKS_BATCH:
                break
    return due[:PINNED_CHECKS_BATCH]


def _to_state_again(tx: Transaction, ids: Sequence[str], *, now: datetime) -> list[tuple[str, str]]:
    """Those of `pinned_checks_due` among the versions `ids`, whose rows are let go on return."""
    versions = VersionReads(tx, statements=True)
    kept = versions.many(ids)
    blocked = refused_among(tx, {each.dataset_id for each in kept})
    versions.read_heads({each.dataset_id for each in versions.under(kept) if each.inputs})
    return [
        (each.dataset_id, rebuild_mode(each.version_id))
        for each in kept
        if each.dataset_id not in blocked
        and restating_reason(each, versions=versions, now=now) is not None
    ]


def enqueue_pinned_checks(
    store: DatasetStore, *, jobs: LiveJobStore, task_client: TaskClient
) -> tuple[int, int]:
    """Queue the rebuilds of `pinned_checks_due` as `enqueue_live_refresh` queues builds. A caller
    runs it after the builds of the live datasets, which take all but one of the places first."""
    return enqueue_live_refresh(
        pinned_checks_due(store),
        jobs=jobs,
        task_client=task_client,
        refusal_event="datasets_pinned_checks_left",
    )


def enqueue_live_refresh(
    due: Sequence[tuple[str, str]],
    *,
    jobs: LiveJobStore,
    task_client: TaskClient,
    refusal_event: str = "datasets_live_builds_left",
) -> tuple[int, int]:
    """Join or enqueue the background build of each dataset `due`, in its mode. Stop when the
    background backlog is full, which leaves the rest to a later run and is no failure. Return how
    many builds were joined or enqueued, and how many failures there were. A build that ran out of
    memory lately answers for the next one (`LiveJobStore.create_or_join`) and is in neither count,
    as none is queued."""
    builds = failed = 0
    for index, (dataset_id, mode) in enumerate(due):
        try:
            job, _ = jobs.create_or_join(
                kind="build",
                dataset=dataset_id,
                mode=mode,
                build_rule=V2_BUILD_RULE,
                estimate=Estimate(rows=0, requests=0),
                inline=False,
                priority="background",
            )
        except OperationBacklogFull as exc:
            emit(
                refusal_event,
                severity="WARNING",
                dataset=dataset_id,
                error=failure_text(exc),
                left=len(due) - index,
            )
            return builds, failed
        if job.state == "failed":
            continue
        builds += 1
        started = dispatch_job_if_due(job, job_store=jobs, task_client=task_client)
        if started.state == "pending" and started.dispatched_at is None:
            failed += 1
    return builds, failed


def run_refresh_live_components(
    *,
    store: DatasetStore,
    task_client: TaskClient,
    serving: ServingRelease | None = None,
    job_store: LiveJobStore | None = None,
) -> tuple[int, int]:
    """Refresh subscribed components without opening Presentation or visiting v1 slots, then queue
    the checks that kept versions are due (`enqueue_pinned_checks`)."""
    if not component_live.scheduling_enabled():
        return 0, 0
    jobs = job_store if job_store is not None else LiveJobStore(store=store)
    builds, failed = enqueue_live_refresh(
        stale_live_datasets(store, component_live.datasets, serving=serving),
        jobs=jobs,
        task_client=task_client,
    )
    checks, checks_failed = enqueue_pinned_checks(store, jobs=jobs, task_client=task_client)
    return builds + checks, failed + checks_failed


@contextlib.contextmanager
def live_task_client() -> Generator[TaskClient]:
    """The client of the build queues that the job's settings name.

    Raises:
        DatasetsConfigError: The job lacks one of them.
    """
    settings = TaskClientSettings.from_env()
    task_client = build_live_task_client(
        queue=settings.tasks_queue,
        background_queue=settings.tasks_background_queue,
        worker_url=settings.worker_url,
        worker_invoker_service_account=settings.worker_invoker_service_account,
    )
    try:
        yield task_client
    finally:
        task_client.close()


def refresh_live_components_command() -> int:
    """Run the daily refresh after the v1 reconciler is retired."""
    if not component_live.scheduling_enabled():
        return 0
    settings = TaskClientSettings.from_env()
    task_client = build_live_task_client(
        queue=settings.tasks_queue,
        background_queue=settings.tasks_background_queue,
        worker_url=settings.worker_url,
        worker_invoker_service_account=settings.worker_invoker_service_account,
    )
    store = LiveDatasetStore(connections=shared_pool())
    try:
        builds, failed = run_refresh_live_components(
            store=store, task_client=task_client, serving=served_release()
        )
        emit("datasets_live_components_refreshed", builds=builds, failed=failed)
        return failed
    finally:
        try:
            task_client.close()
        finally:
            close_shared_pool()


def recover_command() -> int:
    try:
        settings = TaskClientSettings.from_env()
    except DatasetsConfigError as exc:
        emit(
            "datasets_maintenance_failed", severity="ERROR", task="recover", error=failure_text(exc)
        )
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
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=failure_text(exc))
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
    A step that raises writes its `datasets_maintenance_failed` line (`_run_step`), its count is
    emitted as `None` beside the others, the steps after it run, and the return is 1. Operations are judged on the database's clock, which `now`
    replaces in a test."""
    failures: list[str] = []
    step = partial(_run_step, task="age-operations", fallback=None, failures=failures)
    clock = now if now is not None else utc_now
    failed = step(
        step="fail_abandoned_operations",
        run=lambda: fail_abandoned_operations(
            store=store, deadline=deadline, kinds=JOB_KINDS, now=now
        ),
    )
    deleted = step(
        step="delete_terminal_operations",
        run=lambda: delete_terminal_operations(
            store=store, older_than=WORKING_TIER_RETENTION, now=now
        ),
    )
    refusals = step(
        step="delete_aged_sum_refusals",
        run=lambda: delete_aged_sum_refusals(
            store=store, older_than=WORKING_TIER_RETENTION, now=clock
        ),
    )
    reads = step(
        step="delete_aged_file_reads",
        run=lambda: delete_aged_file_reads(store=store, older_than=FILE_READ_RETENTION, now=clock),
    )
    emit(
        "datasets_operations_aged",
        failed_abandoned_operations=failed,
        deleted_operations=deleted,
        deleted_sum_refusals=refusals,
        deleted_file_reads=reads,
    )
    return 1 if failures else 0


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
    """Age the operation ledger (`run_age_operations`), then delete the expired memos, the
    aged daily counts and, with Presentation's database configured, the aged component writes,
    then run the v2 retention (`run_v2_retention`) and read again the lists of places that
    passed the cap a month ago (`capped_place_lists.run_recheck_place_lists`). Each step runs
    whatever the others did, and a step that fails writes its own `ERROR` line. Exits 1 when any
    step failed."""
    try:
        settings = OperationAgeingSettings()
    except ValidationError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="age-operations",
            error=failure_text(exc),
        )
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        status = _run_step(
            task="age-operations",
            step="run_age_operations",
            run=lambda: run_age_operations(
                store=store,
                deadline=timedelta(seconds=settings.operation_deadline_seconds),
            ),
            fallback=1,
        )
        try:
            removed = delete_expired_memos(store)
        except Exception as exc:
            status = 1
            emit("datasets_memo_cleanup_failed", severity="ERROR", error=type(exc).__name__)
        else:
            emit("datasets_memo_aged", deleted_memos=removed)
        try:
            counts = delete_aged_daily_counts(store=store)
        except Exception as exc:
            status = 1
            emit("datasets_daily_count_cleanup_failed", severity="ERROR", error=type(exc).__name__)
        else:
            emit("datasets_daily_counts_aged", deleted_daily_counts=counts)
        if os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
            try:
                presentation = LiveDatasetStore(connections=presentation_shared_pool())
                try:
                    removed = age_component_writes(presentation)
                finally:
                    close_presentation_pool()
            except Exception as exc:
                status = 1
                emit(
                    "datasets_component_write_cleanup_failed",
                    severity="ERROR",
                    error=type(exc).__name__,
                )
            else:
                emit("datasets_component_writes_aged", deleted_component_writes=removed)
        if _run_step(
            task="age-operations",
            step="run_v2_retention",
            run=lambda: run_v2_retention(store=store),
            fallback=1,
        ):
            status = 1
        # Last, since it alone reads the graph and can take ten minutes.
        unchecked: list[str] = []
        _run_step(
            task="age-operations",
            step="run_recheck_place_lists",
            run=lambda: run_recheck_place_lists(store=store),
            fallback=None,
            failures=unchecked,
        )
        return 1 if unchecked else status
    finally:
        close_shared_pool()


def run_v2_retention(*, store: DatasetStore) -> int:
    """Mark the expired kept v2 versions nothing keeps (`expiry.mark_expired`), delete
    the unused definitions and the expired memo definition rows
    (`expiry.delete_unused_definitions`), then the object name registrations no writer needs
    (`expiry.delete_orphaned_registrations`), and emit one `datasets_v2_retention` line with
    the counts. A database without the v2 tables is skipped. Return 1 when a step failed, after
    one `datasets_maintenance_failed` line at ERROR naming the step, with the `failure_text` and
    frames of the exception, else 0."""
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
            error=failure_text(exc),
            error_type=type(exc).__name__,
            stack_trace=failure_trace(exc),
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
    how many listings or deletes failed plus the number of deferred versions."""
    assert isinstance(artifact_store, LiveArtifactStore)
    outcome = delete_marked(store, artifact_store.named_objects(Tier.pinned))
    unfinished = len(outcome.failed) + len(outcome.deferred)
    emit(
        "datasets_expired_pinned_deleted",
        severity="ERROR" if outcome.failed else "WARNING" if outcome.deferred else "INFO",
        versions=outcome.versions,
        deleted_objects=len(outcome.objects),
        failed_deletes=outcome.failed,
        deferred_versions=outcome.deferred,
    )
    return unfinished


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

# `admin takedown`'s exit status when the versions are closed and something else is left, which
# `datasets_takedown_unfinished` names: a component, page or old card not withdrawn, copies at the
# edge not purged, a share or a version for a person to settle. The incident stays open until a
# run exits 0.
TAKEDOWN_AFTERMATH_NOT_RUN = 4


class _NotDone(NamedTuple):
    """Something a takedown left undone, and the exit `status` it gives the run: 1 for what failed,
    `TAKEDOWN_WITHDRAWING`, or `TAKEDOWN_AFTERMATH_NOT_RUN`."""

    said: str
    status: int = TAKEDOWN_AFTERMATH_NOT_RUN


def _exit_status(not_done: Sequence[_NotDone]) -> int:
    """The exit status of a takedown that left `not_done`. The lowest number wins: what failed, then
    a file left, then the rest."""
    return min((each.status for each in not_done), default=0)


class _ComponentTakedownSettings(BaseSettings):
    dfo_takedown_components: bool = False


_REPEAT = "repeat this command after components are on (DFO_TAKEDOWN_COMPONENTS=true)"


type _Option = str | int | Sequence[str] | None


def _command_line(*words: str, **options: _Option) -> str:
    """The `datasets-maintenance` command an operator can paste, without the options that have
    no value. One with several values is repeated, once for each value.

    The words can be passed to `gcloud run jobs execute --args`, which refuses a word that occurs
    twice. So an option and its value are one word (`_option`), which also lets a value start with a
    dash."""
    flags = [
        f"--{name.replace('_', '-')}" if value is True else _option(name, value)
        for name, values in options.items()
        for value in (dict.fromkeys(values) if isinstance(values, list | tuple) else [values])
        if value
    ]
    return shlex.join(["datasets-maintenance", *words, *flags])


def _option(name: str, value: object) -> str:
    """The option `name` with its `value`, as the one word a printed command has for it."""
    return f"--{name.replace('_', '-')}={value}"


_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class _RunImage:
    """The `commit` of the image a takedown runs on, beside `serving`, the commit the operator read
    from the apis service. `accepted` lets the two differ. `release_unread` is why the run could not
    read the served graph release, without which it compares datasets by their ids alone."""

    commit: str
    serving: str
    accepted: bool = False
    release_unread: str | None = None

    @property
    def refusal(self) -> str | None:
        if _FULL_COMMIT.fullmatch(self.serving) is None:
            return (
                f"--serving takes the full 40-character commit the apis service names in "
                f"`x-dfo-commit`, and {self.serving!r} is not one"
            )
        if _FULL_COMMIT.fullmatch(self.commit) is None:
            return (
                f"this image gives its own commit as {self.commit!r}, so it cannot be compared "
                f"with the serving commit {self.serving}: point the job at the serving image"
            )
        if self.commit != self.serving and not self.accepted:
            return (
                f"this image is commit {self.commit} and the apis service serves {self.serving}: "
                "point the job at the serving image, or run on this one with --accept-other-image"
            )
        return None

    @property
    def options(self) -> dict[str, str | bool]:
        """The options that give the next command the same answer."""
        return {"serving": self.serving, "accept_other_image": self.accepted}

    @property
    def fields(self) -> dict[str, object]:
        return {
            "image_commit": self.commit,
            "serving_commit": self.serving,
            "other_image_accepted": self.accepted,
            **({} if self.release_unread is None else {"release_unread": self.release_unread}),
        }


def _reached_versions(store: DatasetStore, root: str, closure: Iterable[str]) -> list[str]:
    """The versions a takedown of `root` reaches: its `closure`, and every version an earlier
    run withdrew under the same root."""
    versions = set(closure)
    with store.transaction() as tx:
        # Inherited withdrawals outlive their version rows. Include them on a rerun
        # even if no live metadata row still connects the descendant to this root.
        older = tx.fetch_all(
            "SELECT version_id FROM datasets.withdrawal WHERE withdrawn_by = %s",
            (v2_versions.LINEAGE_PREFIX + root,),
        )
    return sorted({*versions, *(cast(str, row["version_id"]) for row in older)})


class _NoPresentationUser(ValueError):
    """The job has no Presentation database user, so what draws on a version cannot be read."""


def _require_presentation_user() -> None:
    if not os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
        raise _NoPresentationUser(
            "PRESENTATION_STORE_RUNTIME_DB_USER is unset, so the drawn components and shares "
            "cannot be read"
        )


def drawn_components(store: DatasetStore, versions: Sequence[str]) -> int:
    """How many components and pages not yet withdrawn draw on `versions`, read from
    Presentation's database, without the live charts a queued pass will move (`_drawn_on`). With no
    v2 component table in it, none can exist and the count is 0.

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset. Every environment that takes
            a version down has a Presentation store, so the count cannot be read.
        Exception: The count could not be read.
    """
    if not versions:
        return 0
    _require_presentation_user()
    return len({row["id"] for row in _drawn_on(store, versions)})


def _drawn_on(store: DatasetStore, versions: Sequence[str]) -> list[Mapping[str, object]]:
    """The `id`, `kind` and `version_id` of each component and page not yet withdrawn that draws
    on one of `versions`, as `withdraw_drawn_on` finds them, without the live charts a queued
    component pass will move (`component_retention.moving_components`)."""
    rows = _drawn_rows(versions)
    moving = _slot_moves(store, rows, versions, job="live").moving
    return [row for row in rows if row["id"] not in moving]


def _slot_moves(
    store: DatasetStore,
    rows: Iterable[Mapping[str, object]],
    versions: Sequence[str],
    *,
    job: Literal["plan", "live"],
) -> component_retention.SlotMoves:
    slots = {cast(str, row["id"]) for row in rows if row["live"]}
    if not slots:
        return component_retention.SlotMoves()
    with store.transaction() as tx:
        return component_retention.moving_components(tx, slots, versions=versions, job=job)


# What an operator does about live charts a takedown withdraws because no component pass runs.
_UNSCHEDULED_NEXT = (
    "a takedown would withdraw these live charts for good while DFO_V2_COMPONENT_WRITES is "
    "off: turn component writes on first, so that a pass moves them to newer data, or accept it "
    "with --withdraw-live-slots"
)


_SLOTS_UNREAD = (
    "the live charts this takedown would withdraw for good could not be counted: correct the "
    "cause, or accept them uncounted with --withdraw-live-slots"
)


def _unscheduled_fields(count: int) -> dict[str, object]:
    """The count of live charts a takedown withdraws because no component pass is scheduled, with
    what to do about them when there are any."""
    fields: dict[str, object] = {"live_slots_unscheduled": count}
    return fields | ({"live_slots_unscheduled_next": _UNSCHEDULED_NEXT} if count else {})


# What an operator can do about live charts a takedown withdraws whatever the settings.
_LOST_NEXT = (
    "a takedown withdraws these live charts for good, since their dataset has no clean newer "
    "version they can move to: publish the correction first, if the incident allows the wait, and "
    "repeat the dry run"
)


def _planned_slots(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    """`_unscheduled_fields` for a takedown of `versions` that has not withdrawn components, and
    the count of the live charts it withdraws although passes are scheduled (`live_slots_lost`)."""
    _require_presentation_user()
    rows = _drawn_rows(versions)
    moves = _slot_moves(store, rows, versions, job="plan")
    lost = {row["id"] for row in rows if row["live"]} - moves.moving - moves.unscheduled
    fields = _unscheduled_fields(len(moves.unscheduled)) | {"live_slots_lost": len(lost)}
    return fields | ({"live_slots_lost_next": _LOST_NEXT} if lost else {})


# What an operator does about slots that waited for a version this takedown withdraws.
_WAITING_NEXT = (
    "an earlier takedown left these live charts to move to a version this one withdraws: "
    "correct the source, lift the dataset's block with `admin lift-block`, and let the dataset "
    "build again, which moves them, before you repeat the earlier takedown that `recover` names, "
    "since that repeat can withdraw them for good"
)


def _waiting_fields(store: DatasetStore, versions: Sequence[str]) -> dict[str, object]:
    """The ids of the live charts an earlier takedown left to move to one of `versions`
    (`component_retention.waiting_components`), with what to do about them when there are any."""
    try:
        with store.transaction() as tx:
            waiting = component_retention.waiting_components(tx, versions)
    except Exception as exc:
        return {"live_slots_waiting": None, "live_slots_waiting_unread": _unread(exc)}
    fields: dict[str, object] = {"live_slots_waiting": waiting}
    return fields | ({"live_slots_waiting_next": _WAITING_NEXT} if waiting else {})


def _unread_slots(exc: Exception) -> dict[str, object]:
    """The fields of `_planned_slots` when the slots could not be counted."""
    return {
        "live_slots_unscheduled": None,
        "live_slots_lost": None,
        "live_slots_unread": _unread(exc),
    }


def _refuses_live_slots(
    store: DatasetStore, *, version: str, reason: str, by: str, **options: _Option
) -> bool:
    """Whether a takedown of `version` must stop because it would withdraw live charts for good
    while no component pass is scheduled, or cannot count them. It writes nothing, and says so on
    one `datasets_maintenance_failed` line with the count and the command that accepts it.

    Raises:
        TakedownRefused: `take_down` would refuse the run."""
    if component_live.scheduling_enabled():
        return False
    replaced_by = cast("str | None", options["replaced_by"])
    closure = planned_closure(
        store, version_id=version, replaced_by=replaced_by, again=bool(options["again"])
    )
    try:
        slots = _planned_slots(store, _reached_versions(store, version, closure))
    except Exception as exc:
        slots = _unread_slots(exc)
        problem = _SLOTS_UNREAD
    else:
        problem = _UNSCHEDULED_NEXT
    if slots["live_slots_unscheduled"] == 0:
        return False
    emit(
        "datasets_maintenance_failed",
        severity="ERROR",
        task="takedown",
        version=version,
        error=f"nothing was written: {problem}",
        **slots,
        command=_command_line(
            "admin",
            "takedown",
            version,
            reason=reason,
            by=by,
            **options,
            withdraw_live_slots=True,
        ),
    )
    return True


def _drawn_rows(versions: Sequence[str]) -> list[Mapping[str, object]]:
    """The rows `_drawn_on` filters, with whether each is a `live` chart."""
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            present = tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"
            )
            if present is None:
                return []
            return tx.fetch_all(
                f"SELECT DISTINCT c.id, c.kind, v.version_id, {SHOWS_LIVE} AS live "
                "FROM presentation.v2_component_version v "
                "JOIN presentation.v2_component c ON c.id = v.comp_id "
                f"WHERE v.version_id = ANY(%s) AND c.withdrawn_at IS NULL AND {STILL_DRAWS}",
                (list(versions),),
            )
    finally:
        close_presentation_pool()


def old_cards_on(store: DatasetStore, versions: Set[pinned_map.VersionReference]) -> list[str]:
    """The v1 cards not withdrawn that drew on one of `versions`, read from Presentation's
    database (`withdrawn_cards.old_cards`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The cards could not be read.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        with presentation.transaction() as tx:
            return old_cards(tx, versions)
    finally:
        close_presentation_pool()


def _references_of(
    tx: Transaction, versions: Iterable[pinned_map.VersionReference]
) -> set[pinned_map.VersionReference]:
    """`versions`, and for each v2 one the v1 pairs that hold its rows."""
    named = set(versions)
    return named | takedown_closure.version_references(
        tx, [v for v in named if isinstance(v, str)], linked=dataset_ids
    )


def shares_showing(
    store: DatasetStore, versions: Iterable[pinned_map.VersionReference]
) -> AffectedShares:
    """The shares that show one of `versions`, or a v1 pair that holds the rows of a v2 one, read
    from Presentation's database (`withdrawn_cards.affected_shares`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The shares could not be read.
    """
    _require_presentation_user()
    with store.transaction() as tx:
        references = _references_of(tx, versions)

    def trace(frames: FramePairs) -> tuple[FramePairs, FramePairs]:
        with store.transaction() as tx:
            computed, untraced = ops_proofs.trace_frames(tx, frames, references)
            # A frame an operator revoked is refused, so its shares need nothing more.
            return computed, untraced - pinned_map.withdrawn_references(tx, untraced)

    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return affected_shares(presentation, references, trace=trace)
    finally:
        close_presentation_pool()


# How many share ids one `datasets_takedown_shares` line names, which keeps it far below Cloud
# Logging's 256 KiB entry limit.
_SHARE_IDS_PER_LINE = 1_000


@dataclass(frozen=True)
class _SharesReport:
    """`fields` for the takedown's own line, whether the shares were `read`, whether some are
    `owed` a person's decision, and what the last line says of them as `done` and `not_done`."""

    fields: Mapping[str, object]
    read: bool = True
    owed: bool = False
    done: Sequence[str] = ()
    not_done: Sequence[_NotDone] = ()

    @property
    def steps(self) -> list[str]:
        if not self.owed:
            return []
        return [
            "read each share named under `unnamed`, take it down with "
            "`datasets-maintenance take-down-share`, or accept their exact count with "
            "--accept-unnamed"
        ]


_SHARES_UNREAD = "the shares that show these versions could not be read, so none was checked"


@dataclass(frozen=True)
class _CardsReport:
    """`fields` for the takedown's own line, and how many v1 cards are left, `None` when they
    could not be read."""

    fields: Mapping[str, object]
    left: int | None

    @property
    def not_done(self) -> list[_NotDone]:
        if self.left is None:
            said = "the old cards (cmp_) that draw on these versions could not be read"
            return [_NotDone(said, status=1)]
        said = f"{self.left} old cards (cmp_) that draw on these versions are not withdrawn"
        return [_NotDone(said)] if self.left else []

    @property
    def steps(self) -> list[str]:
        if not self.left:
            return []
        return [
            "run `datasets-maintenance admin map-components --drain`, which withdraws each old "
            "card named that has no v2 component"
        ]


def _report_old_cards(
    store: DatasetStore, version: str, reached: Iterable[pinned_map.VersionReference]
) -> _CardsReport:
    """Name the v1 cards that draw on the versions in `reached` and are not withdrawn, on
    `datasets_takedown_old_cards` lines. One on a v1 version no map row names has no v2 component
    to withdraw, and its own read refuses a revoked version, so `old_cards_closed` counts it."""
    named = set(reached)
    v2 = [each for each in named if isinstance(each, str)]
    try:
        with store.transaction() as tx:
            found = takedown_closure.api_versions(tx, v2, linked=dataset_ids)
        drawn: set[pinned_map.VersionReference] = set(v2)
        drawn |= {ref for each in found.values() for ref in each.references(each.mapped)}
        closed = named | {ref for each in found.values() for ref in each.references(each.pairs)}
        cards = old_cards_on(store, drawn)
        refused = set(old_cards_on(store, closed - drawn)) - set(cards)
    except Exception as exc:
        return _CardsReport({"old_cards": None, "old_cards_unread": _unread(exc)}, left=None)
    for start in range(0, len(cards), _SHARE_IDS_PER_LINE):
        emit(
            "datasets_takedown_old_cards",
            severity="WARNING",
            version=version,
            component_ids=cards[start : start + _SHARE_IDS_PER_LINE],
        )
    return _CardsReport(
        {"old_cards": len(cards), "old_cards_closed": len(refused)}, left=len(cards)
    )


@dataclass(frozen=True)
class _UncoveredReport:
    """The v1 ids whose `/v2` id cannot be worked out: `fields` for the takedown's own line, those
    `owed` a person's look, and what the last line says of them as `not_done` and `steps`."""

    fields: Mapping[str, object]
    owed: Sequence[str]
    reasons: Mapping[str, str]

    @property
    def not_done(self) -> list[_NotDone]:
        count = len(self.owed)
        return [_NotDone(f"{count} ids of `uncovered_in_v2` are not accepted")] if count else []

    @property
    def steps(self) -> list[str]:
        return [_uncovered_step(spec_id, self.reasons[spec_id]) for spec_id in self.owed]


def _uncovered_step(spec_id: str, reason: str) -> str:
    """What an operator does about a v1 id that no block covers on `/v2`. The run cannot list the
    versions there itself, since the id of their dataset is what it could not work out."""
    question = (
        "No definition of it is stored, so take its question from the incident record or from what "
        "shows its version"
        if reason == "no_definition"
        else "Its stored definition has the question"
    )
    return (
        f"no block covers {spec_id} on /v2 ({reason}). {question}. Find the dataset of that question "
        "on /v2, read every version that `/v2/datasets/DATASET/versions` lists, and take down each "
        "that has the withdrawn figures. A question with no version yet publishes one when it is "
        "asked for, with those figures while the source has them, so correct the source first or "
        f"take that version down too. Then accept with `{_option('accept_uncovered', spec_id)}`"
    )


def _report_uncovered(
    version: str, uncovered: Mapping[str, str], accepted: Collection[str]
) -> _UncoveredReport:
    """Name each v1 id of `uncovered`, whose v2 id cannot be worked out, on a
    `datasets_takedown_not_covered` line. No run can work it out, so a person looks on `/v2` and
    accepts it, which puts it among the `accepted`."""
    for spec_id, reason in sorted(uncovered.items()):
        emit(
            "datasets_takedown_not_covered",
            severity="WARNING",
            version=version,
            dataset=spec_id,
            reason=reason,
            accepted=spec_id in accepted,
            detail=f"not covered on /v2: {spec_id} ({reason}). Its /v2 id cannot be worked out, so "
            "a /v2 build of the same question is not refused",
            next=None if spec_id in accepted else _uncovered_step(spec_id, reason),
        )
    return _UncoveredReport(
        {
            "uncovered_in_v2": dict(uncovered),
            "uncovered_accepted": sorted(uncovered.keys() & {*accepted}),
        },
        owed=sorted(uncovered.keys() - {*accepted}),
        reasons=uncovered,
    )


@dataclass(frozen=True)
class _IdsReport:
    """The ids of a takedown that are not closed once it ends, `left`, each with its state
    (`takedown_causes.takedown_ids`): all of them, those `accepted`, each with the option that did
    it, those `owed` a person's decision, and the `commands` that close them."""

    left: Mapping[str, takedown_causes.State]
    accepted: Mapping[str, str]
    owed: Sequence[str]
    commands: Sequence[str]

    @property
    def said(self) -> str:
        return ", ".join(f"{each} ({self.left[each]})" for each in self.owed)

    @property
    def fields(self) -> dict[str, object]:
        return {
            "not_closed": dict(self.left),
            "not_closed_accepted": dict(self.accepted),
        }

    @property
    def not_done(self) -> list[_NotDone]:
        return [_NotDone(f"not closed: {self.said}")] if self.owed else []

    @property
    def steps(self) -> list[str]:
        if not self.owed:
            return []
        planning = " and ".join(f"`{each}`" for each in self.commands)
        accepting = " ".join(_option("accept_standing", each) for each in self.owed)
        return [
            f"read each version that is not closed: {self.said}. If one has the withdrawn figures, "
            f"{planning} plans the takedown of all of them and blocks their datasets again. Accept "
            f"those that are sound with `{accepting}`"
        ]


_BY_NAME = "--accept-standing names it"
_BY_SOURCE = (
    "--source-corrected: it was closed only as made from the version taken down, so a build makes it "
    "again from the corrected source"
)


def _report_ids(
    version: str,
    ids: Mapping[str, takedown_causes.IdState],
    closes: Collection[str],
    accepted: Collection[str],
    standing: _StandingReport,
    next_run: _NextTakedown,
    options: Mapping[str, _Option],
) -> _IdsReport:
    """Name each of `ids` that is not closed, on one `datasets_takedown_not_closed` line with the
    commands that close them: this one with `--again`, and one of its own for an id that is no longer
    among those the takedown of `version` `closes`. A lift freed it or a build issued it again, and
    the run cannot tell whether that was a mistake, so its own name, and no dataset id, puts it among
    the `accepted`. `--source-corrected` accepts a freed one that was closed only as made from the
    version and that this takedown freed itself (`IdState.corrected`): the same command says that
    the source is right. It accepts none that is public already, since nobody has read it, and none
    closed for its rows. The command leaves the option out, since it would free the id again."""
    left = {each: it.state for each, it in ids.items() if it.state != "closed"}
    taken = {
        each: _BY_NAME if each in accepted else _BY_SOURCE
        for each in left
        if each in accepted
        or (options["source_corrected"] and left[each] == "freed" and ids[each].corrected)
    }
    owed = [each for each in left if each not in taken]
    commands = []
    if {*owed} & {*closes}:
        commands.append(
            _same_takedown(
                version,
                standing,
                next_run,
                options,
                dry_run=True,
                again=True,
                source_corrected=False,
            )
        )
    commands += [
        command
        for each in owed
        if each not in closes and (command := next_run.command_for(each)) is not None
    ]
    report = _IdsReport(left=left, accepted=taken, owed=owed, commands=commands)
    if left:
        emit(
            "datasets_takedown_not_closed",
            severity="WARNING" if owed else "INFO",
            version=version,
            versions=left,
            accepted=taken,
            detail="a public version is served, and the next build that finds the rows of a freed "
            "one publishes it. This run leaves both as they are",
            commands=commands,
        )
    return report


def _run_state(
    closed: str, ids: _IdsReport, not_done: Sequence[_NotDone], *, withdrawing: Collection[str]
) -> str:
    """The `state` of a takedown, from the same `not_done` as its exit status: `closed`, the word for
    one that is done, or `accepted` when the command accepted an id that is not closed, only when
    nothing is left."""
    if withdrawing:
        return "withdrawing"
    if ids.owed:
        return "public" if "public" in {ids.left[each] for each in ids.owed} else "freed"
    if not_done:
        return "unfinished"
    return "accepted" if ids.left else closed


def _id_effects(family: takedown_closure.ApiFamily, *, blocks: bool) -> dict[str, str]:
    """What a takedown of `family` does under each id the dataset has or can have in v2. It
    `blocks` those that name the dataset, and refuses the withdrawn rows alone under one of
    another family, which can be a sound dataset of another source. It leaves that one
    open when no record says what the rows are (`withdrawals.has_figures`)."""
    return {
        dataset: "blocked"
        if blocks and dataset in family.reached.ids
        else "open: the rows have no digest"
        if family.reached.rows_sha256 is None
        else "rows refused"
        if family.reached.figures
        else "open: no record says that the rows are figures of one source"
        for dataset in sorted(family.reached.possible)
    }


@dataclass(frozen=True)
class _StandingReport:
    """The versions a takedown leaves that can hold its figures, each with how
    (`takedown_closure.standing_versions`). `owed` are those not accepted. A version is accepted by its
    name, or by the id of its dataset, and only when it is `_acceptable`: when it can be sound.
    An id of the takedown that is `not_closed` is accepted by its name whatever ties it to the rows,
    as `_report_ids` accepts it.
    `accept` is what the next run is given `--accept-standing` for: the versions this run was given,
    those that a dataset id it was given stood for, and those it cleared (`overlaps.compare`).
    A dataset id is not repeated, since a later run can find a version of it that nobody read. Nor
    is one of `not_closed` that this run was not given by name, which only its name accepts."""

    fields: Mapping[str, object]
    owed: Sequence[str]
    not_done: Sequence[_NotDone]
    steps: Sequence[str]
    accept: Sequence[str]


def _acceptable(how: takedown_closure.Relation) -> bool:
    """Whether a version can be sound: nothing proves that it has the figures taken down."""
    return how not in takedown_closure.TO_BE_TAKEN_DOWN


def _is_dataset(accepted: str) -> bool:
    """Whether a value of `--accept-standing` is a dataset id."""
    return "@" not in accepted and accepted.startswith(("spec_", "ops_"))


def _standing(
    recorded: Mapping[str, takedown_closure.Standing], others: _OthersReport
) -> tuple[dict[str, takedown_closure.Standing], set[str]]:
    """The versions that stand and can hold the figures, and those the comparison of rows clears.

    The records name some (`recorded`), and the comparison others (`others.standing`). The records
    win, but a withdrawn row in a version wins over all that a person can accept, and what the
    comparison says wins over a record that only says that nothing was compared. A version is
    cleared when the comparison proves it (`overlaps.compare`) and no digest or question ties it to
    the versions taken down."""

    def tied(name: str) -> bool:
        return name in recorded and not recorded[name].relation.startswith("not_compared:")

    found = {**others.standing, **recorded}
    for name, how in others.standing.items():
        if (how.relation == "some_rows" and _acceptable(found[name].relation)) or (
            how.relation == "not_compared:sums" and not tied(name)
        ):
            found[name] = how
    cleared = {name for name in others.clean if not tied(name)}
    return {name: how for name, how in found.items() if name not in cleared}, cleared


_OTHER_VALUES = "rows for the variable, places and period of a withdrawn one, with other values"


def _standing_report(
    recorded: Mapping[str, takedown_closure.Standing],
    others: _OthersReport,
    accepted: Collection[str],
    next_run: _NextTakedown,
    ids: Mapping[str, takedown_causes.IdState],
) -> _StandingReport:
    """The report over `_standing`. The command for the next run carries the versions cleared,
    because the files that showed it are overwritten by then. `ids` are those of the takedown."""
    found, cleared = _standing(recorded, others)
    not_closed = {each for each, it in ids.items() if it.state != "closed"}
    standing = {name: how.relation for name, how in found.items()}
    # The entry that stands for versions closed asks for a search by hand, not for a reading of
    # versions, so the id of their dataset does not accept it.
    stood_for = {
        name
        for name, how in found.items()
        if _acceptable(how.relation)
        and how.relation != "not_searched:digest"
        and how.dataset in accepted
    }
    named = {each for each in accepted if not _is_dataset(each)}

    def by_name(name: str) -> bool:
        return name in not_closed or _acceptable(found[name].relation)

    taken = sorted(stood_for | {name for name in named & found.keys() if by_name(name)})
    owed = sorted(standing.keys() - set(taken))
    # What the id of each dataset would accept. An analysis has no takedown of its own, so the step of
    # each one says which versions to take down instead.
    covered: dict[str, list[str]] = {}
    for name in owed:
        dataset, how = found[name].dataset, standing[name]
        if (
            dataset
            and not dataset.startswith("ops_")
            and _acceptable(how)
            and how != "not_searched:digest"
        ):
            covered.setdefault(dataset, []).append(name)
    together = {dataset: names for dataset, names in covered.items() if len(names) > 1}

    other_values = {name: n for name in owed if (n := others.other_values.get(name))}

    def others_said(names: Sequence[str]) -> str:
        count = len(other_values.keys() & {*names})
        return f"{count} of them have {_OTHER_VALUES}. " if count else ""

    def accept_all(dataset: str, names: Sequence[str]) -> str:
        sharing = sum(standing[name] == "some_rows" for name in names)
        content = sum(standing[name] == "same_content" for name in names)
        in_doubt = sum(
            standing[name] not in ("some_rows", "same_content") and name in others.other_values
            for name in names
        )
        said = [
            f"{count} {what}"
            for count, what in (
                (
                    len(names) - sharing - content - in_doubt,
                    "that nobody compared with the withdrawn rows",
                ),
                (in_doubt, "that a comparison of rows does not settle"),
                (
                    content,
                    "with the same table in another form, such as another unit (`same_content`)",
                ),
                (sharing, "with a withdrawn row in them (`some_rows`)"),
            )
            if count
        ]
        return (
            f"`{_option('accept_standing', dataset)}` accepts the {len(names)} versions of it in "
            f"`standing_versions` that nobody has accepted: {', '.join(said)}. "
            f"{others_said(names)}The command of this line leaves it out. Read each version, take down any that has the "
            "withdrawn figures with a run of its own, and add the option after that"
        )

    def step(name: str) -> str:
        how, option = standing[name], _option("accept_standing", name)
        if how == "not_compared:dataset":
            return (
                f"no row names the dataset of {name}, so look for its /api versions by hand, then "
                f"accept that with `{option}`"
            )
        if how == "not_searched:digest":
            count = found[name].versions
            whose = name if count == 1 else f"{count} versions of its dataset, {name} among them,"
            return (
                f"no digest of the rows of {whose} is recorded, so look for other datasets with its "
                f"figures by hand, then accept that with `{option}`"
            )
        if how == "not_compared:record":
            return (
                f"no record has the rows of {name}, so read what shows it, then accept that with "
                f"`{option}`"
            )
        accept = f", or accept it with `{option}` once you have read it"
        command = next_run.command_for(name)
        if command is None:
            return (
                f"{name} is an analysis ({how}) and has no takedown of its own. "
                f"{_said_of_inputs(others.computed_from.get(name))}. Read each version named, and "
                "take down any that has the withdrawn figures: the analysis closes with it. If none "
                f"has them, accept the analysis with `{option}`"
            )
        rows = other_values.get(name)
        said = f"{how}, with {rows} {_OTHER_VALUES}" if rows else how
        if how == "same_content":
            said = (
                f"{said}: the same table of the same source under another dataset, such as one in "
                "another unit, so a figure that is wrong in the source is wrong in it too"
            )
        return f"take down {name} as well ({said}): `{command}`" + (accept if by_name(name) else "")

    return _StandingReport(
        {
            "standing_versions": standing,
            "standing_accepted": taken,
            "versions_not_searched": {
                name: how.versions
                for name, how in found.items()
                if how.relation == "not_searched:digest"
            },
            "versions_not_compared": sum(
                how.startswith("not_compared:") for how in standing.values()
            ),
            "versions_compared_clean": len(cleared),
            "versions_cleared": sorted(cleared),
            "versions_with_other_values": other_values,
        },
        owed=owed,
        not_done=[
            _NotDone(
                f"{len(owed)} entries of `standing_versions` are neither taken down nor accepted"
            )
        ]
        if owed
        else [],
        steps=[
            *(accept_all(dataset, names) for dataset, names in sorted(together.items())),
            *(step(name) for name in owed if not any(name in each for each in together.values())),
        ],
        accept=sorted(named | ((stood_for | cleared) - not_closed)),
    )


def _said_of_inputs(found: ops_proofs.ComputedFrom | None) -> str:
    """What an analysis was computed from, in words. `None` when it could not be read."""
    if found is None:
        return "What it was computed from could not be read, so repeat this command"
    named = ", ".join(found.versions)
    if found.in_full:
        return f"It was computed from {named}"
    return (
        "What it was computed from cannot be named in full, so read the analysis itself too. "
        f"The store names {named or 'no version'}"
    )


def _inputs_fields(found: ops_proofs.ComputedFrom | None) -> dict[str, object]:
    """What the line of an analysis says of the versions it was computed from. Empty for a version
    that is none."""
    if found is None:
        return {}
    return {"computed_from": found.versions, "computed_from_in_full": found.in_full}


class _Compared(NamedTuple):
    """What the comparison of rows says of the version a takedown calls `name`."""

    name: str
    dataset: str | None
    result: overlaps.Compared


def _name(candidate: overlaps.Candidate, dataset: str | None) -> str:
    """How a takedown names a version of `dataset`, and an operator accepts it."""
    version = candidate.version
    return version if candidate.v2 or dataset is None else f"{dataset}@{version}"


def _sharing_rows(
    compared: Iterable[_Compared],
) -> tuple[dict[str, takedown_closure.Standing], set[str]]:
    """The versions `compared` that have a withdrawn row or that the comparison did not clear, by
    name, and the names of those it did."""
    found: dict[str, takedown_closure.Standing] = {}
    clean: set[str] = set()
    for name, dataset, each in compared:
        if each.verdict == "none":
            clean.add(name)
            continue
        relation: takedown_closure.Relation = "not_compared:rows"
        if each.verdict == "overlaps":
            relation = "some_rows"
        elif each.candidate.dataset is None:
            relation = "not_compared:record"
        elif each.reason == overlaps.MADE_OF_OTHERS:
            relation = "not_compared:sums"
        found[name] = takedown_closure.Standing(relation, dataset)
    # Two searches can meet one version.
    return found, clean - found.keys()


# What an operator needs to know of the files a takedown leaves.
_FILES_LEFT = (
    "a file of an `/api` version stays in its bucket, since another version can have the same one. "
    "No address of ours gives it any more. A signed address given out before the run does until it "
    "expires. Delete an object by hand only when `linked_elsewhere` is false"
)


def _report_api_files(
    store: DatasetStore, version: str, pairs: Set[tuple[str, str]]
) -> tuple[dict[str, object], bool]:
    """Name the stored objects of the v1 `pairs`, which a takedown revokes and leaves in place, on
    `datasets_takedown_files_left` lines, those that a version still served links too apart.
    Return `fields` for the takedown's own line and whether the objects were read."""
    try:
        with store.transaction() as tx:
            found = withdrawals.api_objects(tx, pairs)
    except Exception as exc:
        return {"api_files_left": None, "api_files_left_unread": _unread(exc)}, False
    for elsewhere in (False, True):
        objects = [each for each, linked in found.items() if linked is elsewhere]
        for start in range(0, len(objects), _SHARE_IDS_PER_LINE):
            emit(
                "datasets_takedown_files_left",
                version=version,
                linked_elsewhere=elsewhere,
                objects=objects[start : start + _SHARE_IDS_PER_LINE],
                why=_FILES_LEFT,
            )
    return {"api_files_left": len(found)}, True


@dataclass(frozen=True)
class _NextTakedown:
    """The dry run that comes next for another version, with the `reason`, `by` and `image` of
    this run. One of `reopened` (`takedown_causes.reopened`) is refused without `--again`."""

    reason: str
    by: str
    image: _RunImage
    reopened: Set[str] = frozenset()

    def knowing_reopened(self, store: DatasetStore) -> _NextTakedown:
        with store.transaction() as tx:
            return replace(self, reopened=takedown_causes.reopened(tx))

    def command_for(self, name: str) -> str | None:
        """`command` for a version named by its `cv_` or as `DATASET@VERSION`."""
        dataset, _, version = name.rpartition("@")
        return self.command(version, dataset or None, v2=not dataset)

    def command(self, version: str, dataset: str | None, *, v2: bool) -> str | None:
        """`None` for a version with no record, and for an analysis, which has no takedown of its
        own: it closes with a version it was computed from."""
        if v2:
            name = version
        elif dataset is not None and API_VERSION.fullmatch(f"{dataset}@{version}"):
            name = f"{dataset}@{version}"
        else:
            return None
        return _command_line(
            "admin",
            "takedown",
            name,
            reason=self.reason,
            by=self.by,
            again=name in self.reopened,
            **self.image.options,
            dry_run=True,
        )


def _same_takedown(
    version: str,
    standing: _StandingReport,
    next_run: _NextTakedown,
    options: Mapping[str, _Option],
    *,
    dry_run: bool = False,
    **changed: _Option,
) -> str:
    """This takedown of `version` again, with its `options` but for those `changed`. It accepts
    `standing.accept`, so none that is not closed and that the operator did not name."""
    return _command_line(
        "admin",
        "takedown",
        version,
        reason=next_run.reason,
        by=next_run.by,
        **{**options, **changed, "accept_standing": standing.accept},
        dry_run=dry_run,
    )


def _report_shares(
    store: DatasetStore,
    version: str,
    reached: Iterable[pinned_map.VersionReference],
    accept_unnamed: int,
    left: Collection[str] = (),
) -> _SharesReport:
    """Name the shares that show the versions in `reached` on `datasets_takedown_shares` lines.
    A share that shows an analysis frame whose inputs are not recorded has a
    `datasets_takedown_share_still_public` line too, with those frames and the command that
    removes it. `unnamed` shares, those among them, are owed a decision unless `accept_unnamed`
    is their exact count: no run can clear them, and another count means the operator has not
    read them all. A share shows a version of `left`, which this run leaves public."""
    try:
        found = shares_showing(store, reached)
    except _NoPresentationUser as exc:
        fields = {"shares_affected": None, "shares_unread": failure_text(exc)}
        return _SharesReport(fields, read=False, not_done=[_NotDone(_SHARES_UNREAD, status=1)])
    except Exception as exc:
        # A driver's message can quote a row, so the line has the error's type alone.
        fields = {"shares_affected": None, "shares_unread": type(exc).__name__}
        return _SharesReport(fields, read=False, not_done=[_NotDone(_SHARES_UNREAD, status=1)])
    for shown_in, share_ids in (
        ("cards", found.cards),
        ("whole", found.whole),
        ("slots", found.slots),
        ("text", found.text),
        ("unnamed", found.unnamed),
        ("computed", found.computed),
    ):
        for start in range(0, len(share_ids), _SHARE_IDS_PER_LINE):
            emit(
                "datasets_takedown_shares",
                severity="WARNING" if shown_in == "unnamed" else "INFO",
                version=version,
                shown_in=shown_in,
                share_ids=share_ids[start : start + _SHARE_IDS_PER_LINE],
            )
    for share_id, frames in sorted(found.untraced_frames.items()):
        emit(
            "datasets_takedown_share_still_public",
            severity="WARNING",
            version=version,
            share_id=share_id,
            frames=[f"{dataset}@{frame}" for dataset, frame in frames],
            state="still public",
            why="the share shows an analysis whose inputs are not recorded, so it may repeat this data",
            command=_command_line("take-down-share", share_id),
        )
    unnamed = len(found.unnamed)
    done = [f"{len(found.affected)} shares that show these versions withhold them when read"]
    if left:
        done[0] += ", but for those issued again"
    not_done = []
    still_public = f"{unnamed} shares that have a card no takedown can withhold are still public"
    if unnamed and unnamed == accept_unnamed:
        done.append(f"{still_public}, as accepted")
    elif unnamed:
        not_done.append(_NotDone(still_public))
    return _SharesReport(
        {
            "shares_affected": len(found.affected),
            "shares_text_withheld": len(found.text),
            "shares_unnamed": unnamed,
            "shares_computed": len(found.computed),
        },
        owed=unnamed not in (0, accept_unnamed),
        done=done,
        not_done=not_done,
    )


_NO_UNDO = (
    "no command brings a version back by itself: after `admin lift-block DATASET --reissue "
    "VERSION`, the next build that finds the same rows issues the version again. Cards in shares "
    "show it again then. A chart stays withdrawn when the takedown withdrew it, which it does with "
    "DFO_TAKEDOWN_COMPONENTS on"
)

_REASON_IS_PUBLIC = (
    "`/api` quotes the reason to anyone who asks for a v1 id of a version withdrawn, so write "
    "nothing in it that must stay internal"
)

_FIGURES_HIDDEN = (
    "Search shows no figure of the datasets in figures_hidden_until_built, on /api or on /v2, until "
    "a build of each has published a version that is not withdrawn. Nothing starts that build: "
    'send POST /api/datasets with {"input": {"kind": "spec_id", "spec_id": "<the id>"}} for each'
)

_BLOCK_LIMITS = (
    "a block stops new versions of the datasets named and of those derived from them. While the "
    "graph still has the figures, a new question can reach them in another dataset, with another "
    "period or set of places. Name the wrong rows with `admin withhold-rows`, or correct the graph "
    "first, and take down each version listed that has them. A dataset with no stored version is not blocked, and neither is an old id that "
    "neither the id map nor a stored alias binds to a blocked dataset"
)

# How many `datasets_takedown_other_version` lines one run writes. Versions still drawn on come
# first, so a cut list leaves out the undrawn ones before any other.
_OTHER_VERSIONS_LISTED = 1_000


def drawings_on(versions: Set[pinned_map.VersionReference], datasets: Set[str]) -> Drawings:
    """What draws on `versions`, read from Presentation's database
    (`withdrawn_cards.find_drawings`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The shares or components could not be read.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return find_drawings(presentation, versions, datasets=datasets)
    finally:
        close_presentation_pool()


def public_now() -> PublicVersions:
    """Every version public content shows, read from Presentation's database
    (`withdrawn_cards.public_versions`).

    Raises:
        ValueError: `PRESENTATION_STORE_RUNTIME_DB_USER` is unset.
        Exception: The shares or components could not be read.
    """
    _require_presentation_user()
    presentation = LiveDatasetStore(connections=presentation_shared_pool())
    try:
        return public_versions(presentation)
    finally:
        close_presentation_pool()


@dataclass(frozen=True)
class _OthersReport:
    """`fields` for the takedown's own line, whether the search was `read` in full, whether it ran
    to its `end`, whether it found something to `check`, the versions `standing` with a withdrawn
    row in them or that the comparison did not clear, those `clean` (`_sharing_rows`), how many
    `other_values` each one has whose rows were read (`overlaps.Compared`), what each analysis was
    `computed_from`, how many were `not_reached` before a limit, and whether a search was
    `cut_short`, so that a version can be missing here."""

    fields: Mapping[str, object]
    read: bool = True
    end: bool = False
    check: bool = False
    standing: Mapping[str, takedown_closure.Standing] = field(default_factory=dict)
    clean: Set[str] = frozenset()
    other_values: Mapping[str, int] = field(default_factory=dict)
    computed_from: Mapping[str, ops_proofs.ComputedFrom] = field(default_factory=dict)
    not_reached: int = 0
    cut_short: bool = False

    @property
    def not_done(self) -> list[_NotDone]:
        left = []
        if not self.read:
            said = "the search for other versions of the data did not finish"
            left.append(_NotDone(said, status=1))
        if self.cut_short:
            left.append(
                _NotDone(
                    "a search for other versions was cut short (`other_versions_incomplete`): "
                    "repeat this command, for one that `timed_out` with a longer limit for each "
                    f"search, `--search-limit=SECONDS` "
                    f"({int(same_data.SEARCH_LIMIT.total_seconds())} when not given), and for "
                    "`ReleaseNotBound` once the graph release can be read"
                )
            )
        return left


@dataclass(frozen=True)
class _SameData:
    """What the first search `found`, `None` when it failed with `error`: the `others`, those
    drawn on first, each with the ids of what draws on it by kind, and how many are `drawn_on`.
    `known` are the references of the versions taken down and of those named here, and `computed`
    the shares that show an analysis of one named here. `unread` is the error that kept what
    draws on them from being read."""

    found: same_data.SameData | None = None
    error: str | None = None
    others: Sequence[tuple[same_data.OtherVersion, Mapping[str, list[str]]]] = ()
    drawn_on: int = 0
    known: Set[pinned_map.VersionReference] = frozenset()
    computed: Sequence[str] = ()
    unread: str | None = None


def _unread(exc: Exception) -> str:
    """How a line names an error. A driver's message can quote a row, so it has the type alone."""
    return str(exc) if isinstance(exc, _NoPresentationUser) else type(exc).__name__


_SEARCHED = (
    "versions of the same dataset, with equal rows, or derived from one of those, with their rows "
    "compared",
    "versions of another dataset that read the same content from the same source, such as the same "
    "table in another unit",
    "versions that something public shows and that have a variable in common, or that something "
    "already named shows too, with their rows compared",
)


def _live_artifacts(store: DatasetStore, settings: MaintenanceSettings) -> LiveArtifactStore:
    return LiveArtifactStore(
        buckets={
            Tier.working: settings.artifact_bucket_working,
            Tier.pinned: settings.artifact_bucket_pinned,
        },
        inventory=LiveArtifactInventory(store=store),
    )


def _report_other_versions(
    store: LiveDatasetStore,
    version: str,
    reached: Sequence[str],
    artifacts: overlaps.Artifacts | None,
    withdrawn: overlaps.WithdrawnRows,
    shares: _SharesReport,
    *,
    next_run: _NextTakedown,
    accepted: Collection[str],
    search_limit: int | None,
    recorded: Collection[str],
    api: takedown_closure.ApiFamily | None = None,
) -> _OthersReport:
    """Name the versions outside `reached`, the v2 versions a takedown reaches, or the v1 ones
    `api`, that may show the same values: those tied to it
    (`_find_same_data`), then the public ones with some of its rows (`_find_overlaps`), each
    with how many of the `withdrawn` rows it holds. `other_versions_searched` says what was
    searched and `other_versions_result` what came of it (`_search_result`). The rows of a version
    `accepted` by name are not read again. An analysis among them, or among the names `recorded`
    already, comes with the versions it was computed from. Each search of the first kind that can
    read a whole table has `search_limit` seconds."""
    taken = [*reached, *([api.root[1]] if api is not None else [])]
    for each in set(taken) - withdrawn.unread.keys() - withdrawn.read:
        withdrawn.unread[each] = "not_read"
    same = _find_same_data(store, version, reached, api, search_limit)
    public, candidates, error = PublicVersions(), overlaps.Candidates([], 0), None
    try:
        public = public_now()
        candidates = _find_overlaps(store, public, taken, withdrawn, same, api)
    except Exception as exc:
        error = _unread(exc)
    tied = [
        overlaps.Candidate(
            version=other.version,
            dataset=None if other.why == "named_by_share" else other.dataset,
            v2=other.version in other.references,
            common=None,
        )
        for other, _ in same.others
    ]
    # The limits of a comparison cut its end, so what nothing public shows comes last.
    drawn, undrawn = tied[: same.drawn_on], tied[same.drawn_on :]
    to_compare = [*drawn, *candidates.found, *undrawn]
    datasets = [
        *(other.dataset for other, _ in same.others[: len(drawn)]),
        *(each.dataset for each in candidates.found),
        *(other.dataset for other, _ in same.others[len(drawn) :]),
    ]
    names = [_name(*each) for each in zip(to_compare, datasets, strict=True)]
    taken_down: set[pinned_map.VersionReference] = {*reached}
    if same.found is not None:
        taken_down |= same.found.taken
    origins = overlaps.Origins()
    computed_from: dict[str, ops_proofs.ComputedFrom] = {}
    analyses = {
        (dataset, found)
        for dataset, _, found in (name.rpartition("@") for name in {*names, *recorded})
        if dataset.startswith("ops_")
    }
    try:
        with store.transaction() as tx:
            origins = overlaps.trace_origins(tx, to_compare, taken_down)
            if analyses:
                inputs = ops_proofs.name_inputs(tx, analyses)
                computed_from = {"@".join(frame): found for frame, found in inputs.items()}
    except Exception as exc:
        # Without it no version is cleared.
        error = _unread(exc)
    compared = overlaps.compare(
        store,
        artifacts,
        withdrawn,
        to_compare,
        origins=origins,
        accepted={each for each, name in zip(to_compare, names, strict=True) if name in accepted},
    )
    end = len(compared) - len(undrawn)
    tied_report = _report_same_data(
        version, same, [*compared[: len(drawn)], *compared[end:]], computed_from, next_run
    )
    if error is None:
        some = _report_overlaps(
            version,
            public,
            compared[len(drawn) : end],
            candidates.other_variables,
            withdrawn,
            computed_from,
            next_run,
        )
    else:
        some = _OthersReport(
            {"overlaps": None, "may_overlap": None, "overlaps_unread": error}, read=False
        )
    # An input that expired answers nobody.
    expired = {
        each
        for each, (other, _) in zip(tied, same.others, strict=True)
        if other.still_served is False
    }
    results = [
        _Compared(*each)
        for each in zip(names, datasets, compared, strict=True)
        if each[2].candidate not in expired
    ]
    standing, clean = _sharing_rows(results)
    # Its rows differ by design, so only a withdrawn row in it says more than its content does.
    of_content = {
        _name(each, other.dataset): takedown_closure.Standing("same_content", other.dataset)
        for each, (other, _) in zip(tied, same.others, strict=True)
        if other.why == "same_content"
    }
    sharing = {name: how for name, how in standing.items() if how.relation == "some_rows"}
    standing = {**standing, **of_content, **sharing}
    clean -= of_content.keys()
    return _OthersReport(
        {
            **tied_report.fields,
            **some.fields,
            "other_versions_searched": _SEARCHED,
            "other_versions_result": _search_result(tied_report, some, withdrawn, shares),
            **({} if error is None else {"overlaps_unread": error}),
        },
        read=tied_report.read and some.read and error is None,
        end=tied_report.end and some.end,
        check=tied_report.check or some.check,
        standing=standing,
        clean=clean,
        other_values={
            each.name: each.result.other_values
            for each in results
            if each.result.other_values is not None
        },
        computed_from=computed_from,
        not_reached=len(
            {
                each.name
                for each in results
                if each.result.reason in overlaps.LIMITS and each.name not in of_content
            }
        ),
        cut_short=tied_report.cut_short,
    )


_NOT_FOUND = (
    "no run finds a withdrawn figure in a dataset of another content, such as other years or "
    "places, when no share, chart or page uses that version"
)
"""The known limit of every run, whatever its exit code."""


def _search_result(
    same: _OthersReport,
    some: _OthersReport,
    withdrawn: overlaps.WithdrawnRows,
    shares: _SharesReport,
) -> str:
    """What came of both searches, in words, with what they cannot find (`_NOT_FOUND`). It says that
    they found nothing only when both ran to their end and named nothing, every withdrawn row was
    read, and every share names its versions. The same sentence counts the public versions left out
    on their record."""
    counts = [
        (same.fields.get("other_versions_found"), "of the same data"),
        (some.fields.get("overlaps"), "with withdrawn rows in them"),
        (some.fields.get("may_overlap"), "that may have some, which no comparison of rows settled"),
    ]
    found = [f"{count} {what}" for count, what in counts if count]
    doubts = []
    if not (same.end and some.end):
        doubts.append("the search did not finish")
    if withdrawn.unread:
        doubts.append(
            f"rows of {len(withdrawn.unread)} withdrawn versions could not be read, so no version "
            "was compared with them"
        )
    if not shares.read:
        doubts.append("the shares could not be read")
    elif unnamed := shares.fields.get("shares_unnamed"):
        doubts.append(
            f"{unnamed} shares have a card that names no version, so its rows were not compared"
        )
    if found:
        said = f"check each version named: {', '.join(found)}"
    else:
        said = "no version is named, which is no answer" if doubts else "the searches found nothing"
        if left_out := some.fields.get("overlaps_other_variables"):
            said += (
                f", and {left_out} public versions whose records name other variables only were "
                "not compared"
            )
    return "; ".join([said, *doubts, _NOT_FOUND])


def _input_not_cleared(compared: overlaps.Compared) -> dict[str, str] | None:
    """What a line says of the base version that keeps a version made of others on the list."""
    if compared.uncleared is None:
        return None
    version, reason = compared.uncleared
    return {"version": version, "reason": reason}


def _find_overlaps(
    store: DatasetStore,
    public: PublicVersions,
    reached: Sequence[str],
    withdrawn: overlaps.WithdrawnRows,
    same: _SameData,
    api: takedown_closure.ApiFamily | None,
) -> overlaps.Candidates:
    """The public versions to compare that the first search did not name."""
    known = same.known
    if not known:
        with store.transaction() as tx:
            known = takedown_closure.version_references(tx, reached, linked=dataset_ids)
        known |= api.reached.references() if api is not None else set()
    unrecorded: dict[str, set[str]] = {}
    for other, by_kind in same.others:
        if other.why == "named_by_share":
            shown_by = unrecorded.setdefault(other.version, set())
            shown_by.update(by_kind["shares"], by_kind["components"])
    return overlaps.find_candidates(
        store,
        public,
        versions=reached,
        known=known,
        also_listed=same.computed,
        unrecorded=unrecorded,
        withdrawn=withdrawn,
    )


def _report_overlaps(
    version: str,
    public: PublicVersions,
    compared: Sequence[overlaps.Compared],
    other_variables: int,
    withdrawn: overlaps.WithdrawnRows,
    computed_from: Mapping[str, ops_proofs.ComputedFrom],
    next_run: _NextTakedown,
) -> _OthersReport:
    """Name each version `compared` that has some of the withdrawn rows, or that the comparison did
    not clear, one `datasets_takedown_overlap` line each with the `command` that would take it down,
    or what an analysis was `computed_from`, and what shows each on
    `datasets_takedown_overlap_draws` lines (`overlaps`). It withdraws none of them."""
    counts = Counter(each.verdict for each in compared)
    named = [each for each in compared if each.verdict != "none"]
    named.sort(key=lambda each: (each.verdict != "overlaps", -(each.shared or 0)))
    listed = named[:_OTHER_VERSIONS_LISTED]
    for each in listed:
        other = each.candidate
        shown_by = {
            kind: sorted({by for name in other.names for by in place.get(name, ())})
            for kind, place in (
                ("shares", public.shares),
                ("live_slots", public.live_slots),
                ("components", public.components),
            )
        }
        emit(
            "datasets_takedown_overlap",
            severity="WARNING",
            version=version,
            other_version=other.version,
            dataset=other.dataset,
            overlap=each.verdict,
            withdrawn_rows_in_it=each.shared,
            other_values_in_it=each.other_values,
            rows=each.rows,
            not_compared=each.reason,
            input_not_cleared=_input_not_cleared(each),
            **_inputs_fields(computed_from.get(_name(other, other.dataset))),
            command=next_run.command(other.version, other.dataset, v2=other.v2),
            shown_beside=other.held,
            same_variable=other.common,
            **{kind: len(ids) for kind, ids in shown_by.items()},
        )
        for kind, ids in shown_by.items():
            _emit_draws(version, other.version, kind, ids, event="datasets_takedown_overlap_draws")
    fields = {
        "withdrawn_rows": withdrawn.count,
        "overlaps": counts["overlaps"],
        "may_overlap": counts["may_overlap"],
        "overlaps_compared": sum(each.rows is not None for each in compared),
        "overlaps_other_variables": other_variables,
        "overlaps_listed": len(listed),
        "overlaps_cut": len(listed) < len(named),
    }
    if withdrawn.unread:
        fields["withdrawn_rows_unread"] = dict(withdrawn.unread)
    # A version that was not cleared is named, so the search has its answer without them.
    return _OthersReport(fields, end=True, check=bool(named))


def _find_same_data(
    store: LiveDatasetStore,
    version: str,
    reached: Sequence[str],
    api: takedown_closure.ApiFamily | None,
    search_limit: int | None,
) -> _SameData:
    """The versions outside `reached` that may hold the same data, and what draws on each."""
    try:
        data = same_data.find_same_data(
            store,
            version,
            reached,
            linked=dataset_ids,
            alike=stored_alike,
            api=api,
            limit=None if search_limit is None else timedelta(seconds=search_limit),
        )
    except Exception as exc:
        return _SameData(error=_unread(exc))
    others = list(data.others)
    drawings, unread, computed = Drawings(), None, []
    references = {ref for other in others for ref in other.references}
    try:
        drawings = drawings_on(references, data.datasets)
        with store.transaction() as tx:
            others += _named_by_shares(tx, drawings, known=references | data.taken)
            references |= {ref for other in others for ref in other.references}
            pairs = {pair for each in drawings.analysed.values() for pair in each}
            derived, _ = ops_proofs.trace_frames(tx, pairs, references) if pairs else (set(), set())
            derived -= pinned_map.withdrawn_references(tx, derived)
        computed = sorted(share for share, each in drawings.analysed.items() if each & derived)
    except Exception as exc:
        unread = _unread(exc)

    def drawn(other: same_data.OtherVersion) -> dict[str, list[str]]:
        by_kind = {
            "shares": (drawings.named if other.why == "named_by_share" else drawings.shares),
            "live_slots": drawings.live_slots,
            "components": drawings.components,
        }
        return {
            kind: sorted({each for ref in other.references for each in found.get(ref, ())})
            for kind, found in by_kind.items()
        }

    rows = [(other, drawn(other)) for other in others]
    # No comparison of rows clears a `same_content`, so it takes its turn after those one can.
    rows.sort(
        key=lambda row: (
            not any(row[1].values()),
            row[0].why == "same_content",
            not row[0].same_rows,
        )
    )
    return _SameData(
        found=data,
        others=rows,
        drawn_on=sum(any(by_kind.values()) for _, by_kind in rows),
        known=references | data.taken,
        computed=computed,
        unread=unread,
    )


def _report_same_data(
    version: str,
    same: _SameData,
    compared: Sequence[overlaps.Compared],
    computed_from: Mapping[str, ops_proofs.ComputedFrom],
    next_run: _NextTakedown,
) -> _OthersReport:
    """Name the versions of `same`, one `datasets_takedown_other_version` line each with what its
    row of `compared` says and the `command` that would take it down, or what an analysis was
    `computed_from`, and what draws on each on `datasets_takedown_other_version_draws`
    lines. It withdraws none of them. `other_versions` is `None` unless every search ran to its
    end, so 0 means that none was found, and `other_versions_found` counts what was found either
    way. A search that only this report needs (`same_data.SEARCHES`) leaves the list incomplete
    when it fails, which is `cut_short` and no failure of the run."""
    data, unread, computed = same.found, same.unread, same.computed
    if data is None:
        fields = {"other_versions": None, "other_versions_unread": same.error}
        return _OthersReport(fields, read=False)
    rows = list(zip(same.others, compared, strict=True))
    for (other, by_kind), row in rows[:_OTHER_VERSIONS_LISTED]:
        emit(
            "datasets_takedown_other_version",
            severity="WARNING" if row.shared or any(by_kind.values()) else "INFO",
            version=version,
            other_version=other.version,
            dataset=other.dataset,
            why=other.why,
            same_rows=other.same_rows,
            still_served=other.still_served,
            withdrawn_rows_in_it=row.shared,
            other_values_in_it=row.other_values,
            rows=row.rows,
            not_compared=row.reason,
            input_not_cleared=_input_not_cleared(row),
            **_inputs_fields(computed_from.get(f"{other.dataset}@{other.version}")),
            command=None
            if other.why == "named_by_share"
            else next_run.command(
                other.version, other.dataset, v2=other.version in other.references
            ),
            **{kind: None if unread else len(ids) for kind, ids in by_kind.items()},
        )
        for kind, ids in by_kind.items():
            _emit_draws(version, other.version, kind, ids)
    _emit_draws(version, None, "computed", computed)
    listed = min(len(rows), _OTHER_VERSIONS_LISTED)
    complete = not (unread or data.incomplete or data.unsearched or data.without_digest)
    fields: dict[str, object] = {
        "other_versions": len(rows) if complete else None,
        "other_versions_found": len(rows),
        "other_versions_listed": listed,
        "other_versions_cut": listed < len(rows),
        "other_versions_drawn_on": None if unread else same.drawn_on,
        "other_versions_shares_computed": None if unread else len(computed),
    }
    if unread:
        fields["other_version_draws_unread"] = unread
    if data.incomplete:
        fields["other_versions_incomplete"] = dict(data.incomplete)
    if data.unsearched:
        fields["other_versions_unsearched"] = data.unsearched
    if data.without_digest:
        fields["other_versions_no_rows_digest"] = data.without_digest
    return _OthersReport(
        fields,
        read=unread is None,
        end=complete,
        check=bool(same.drawn_on or computed or not complete or listed < len(rows)),
        cut_short=bool(data.incomplete),
    )


def _emit_draws(
    version: str,
    other: str | None,
    drawn_by: str,
    ids: Sequence[str],
    *,
    event: str = "datasets_takedown_other_version_draws",
) -> None:
    for start in range(0, len(ids), _SHARE_IDS_PER_LINE):
        emit(
            event,
            severity="WARNING",
            version=version,
            other_version=other,
            drawn_by=drawn_by,
            ids=ids[start : start + _SHARE_IDS_PER_LINE],
        )


def _named_by_shares(
    tx: Transaction, drawings: Drawings, *, known: Set[pinned_map.VersionReference]
) -> list[same_data.OtherVersion]:
    """The versions shares name beside a searched dataset that no stored row accounts for, such
    as an expired one whose values a payload still holds, and that are not withdrawn."""
    strays = {pair for pair in drawings.named if pair not in known and pair[1] not in known}
    refused = pinned_map.withdrawn_references(tx, strays | {version for _, version in strays})
    return [
        same_data.OtherVersion(
            version=pair[1], dataset=pair[0], why="named_by_share", references={pair}
        )
        for pair in sorted(strays)
        if pair not in refused and pair[1] not in refused
    ]


def _after_dry_run(
    version: str,
    standing: _StandingReport,
    others: _OthersReport,
    next_run: _NextTakedown,
    options: Mapping[str, _Option],
) -> dict[str, object]:
    """What comes after a dry run: itself again while versions are left that it did not reach,
    since the run overwrites the withdrawn files of a v2 version and nothing can be compared with
    them after that. Then the run. Either command accepts what the dry run cleared."""
    again = others.not_reached > 0
    return {
        "versions_not_reached": others.not_reached,
        "next": f"{others.not_reached} versions are not compared yet, and after the run they may "
        "not be comparable. Repeat the dry run with `command`, and add `--accept-standing` by name "
        "for each listed version you have read and leave up, until `versions_not_reached` is 0"
        if again
        else "settle each version of `standing_versions` and `not_closed`, then run `command`, with "
        "`--accept-standing` for each that you have read and leave up",
        "command": _same_takedown(version, standing, next_run, options, dry_run=again),
    }


def _still_closed(pairs: Set[tuple[str, str]], left: Collection[str]) -> set[tuple[str, str]]:
    """The v1 `pairs` a takedown closes, without those of `left`, by name, which it leaves open."""
    return {pair for pair in pairs if "@".join(pair) not in left}


def _hidden_until_built(
    store: DatasetStore, closed: Set[tuple[str, str]], *, source_corrected: bool
) -> dict[str, object]:
    """`fields` that name the datasets behind `/api` whose current version is one of the v1 pairs
    `closed`, for a takedown that leaves them open. Search hides their figures until a build all
    the same. Empty for a run that blocks them, since the line of the lift names them
    (`_figures_fields`)."""
    if not source_corrected:
        return {}
    with store.transaction() as tx:
        latest = v2_versions.api_latest(tx, {dataset for dataset, _ in closed})
    waiting = sorted(dataset for dataset, version in latest.items() if (dataset, version) in closed)
    if not waiting:
        return {}
    return {"figures_hidden_until_built": waiting, "figures_hidden": _FIGURES_HIDDEN}


def _plan_takedown(
    *,
    version: str,
    replaced_by: str | None,
    accept_unnamed: int,
    accept_standing: Sequence[str],
    accept_uncovered: Sequence[str],
    source_corrected: bool,
    again: bool,
    components_on: bool,
    withdraw_live_slots: bool,
    search_limit: int | None,
    next_run: _NextTakedown,
    options: Mapping[str, _Option],
) -> int:
    """Write what a takedown of `version` would withdraw, the shares it would reach and the
    other versions that may hold the same data, on one `datasets_takedown_planned` line, and
    write nothing to a store. It exits as the takedown would for what these reports leave undone
    (`_left_undone`), for component takedown that is off, and for live charts that make it refuse
    (`_refuses_live_slots`), and names each in `not_done`."""
    store = LiveDatasetStore(connections=shared_pool())
    try:
        closure = planned_closure(store, version_id=version, replaced_by=replaced_by, again=again)
        next_run = next_run.knowing_reopened(store)
        with store.transaction() as tx:
            api = takedown_closure.api_versions(tx, closure, linked=dataset_ids)
            closed_now = set(closure) - (set() if again else takedown_causes.closed(tx, closure))
            to_block = blocked_pairs(tx, closure, api, closed_now=closed_now)
            would_block = (
                []
                if source_corrected
                else dataset_blocks.would_block(tx, to_block, closed_now=closed_now)
            )
            rows_again = rows_in_force_again(
                tx,
                to_block,
                closed_now=closed_now,
                source_corrected=source_corrected,
                reason=next_run.reason,
            )
            pairs = set().union(*(each.pairs for each in api.values()))
            refused_in_v2, found = takedown_closure.standing_versions(tx, api, linked=dataset_ids)
            closes = {*closure, *refused_in_v2}.union(*(each.recorded for each in api.values()))
            left = left_public(
                takedown_causes.takedown_ids(tx, version, closes), version, again=again
            )
            refused_in_v2 = [each for each in refused_in_v2 if each not in left]
            would_revoke = {
                pair
                for pair in pairs - pinned_map.revoked_pairs(tx, pairs)
                if "@".join(pair) not in left
            }
        uncovered = {spec: why for each in api.values() for spec, why in each.uncovered.items()}
        reached = _reached_versions(store, version, closure)
        artifacts, withdrawn = None, overlaps.WithdrawnRows()
        try:
            artifacts = _live_artifacts(store, MaintenanceSettings())
            withdrawn = overlaps.read_withdrawn(store, artifacts, reached)
        except Exception as exc:
            withdrawn.unread = dict.fromkeys(reached, type(exc).__name__)
        try:
            slots = _planned_slots(store, reached)
        except Exception as exc:
            slots = _unread_slots(exc)
        drawn = None
        if not components_on:
            with contextlib.suppress(Exception):
                drawn = drawn_components(store, reached)
        waiting = _waiting_fields(store, reached)
        cards = _report_old_cards(store, version, reached)
        shares = _report_shares(store, version, reached, accept_unnamed, left)
        files, files_read = _report_api_files(store, version, _still_closed(pairs, left))
        hidden = _hidden_until_built(
            store, _still_closed(pairs, left), source_corrected=source_corrected
        )
        others = _report_other_versions(
            store,
            version,
            reached,
            artifacts,
            withdrawn,
            shares,
            next_run=next_run,
            accepted=accept_standing,
            search_limit=search_limit,
            recorded=found,
        )
        with store.transaction() as tx:
            ids = planned_ids(
                tx,
                version,
                closes,
                takedown_closure.causes(api, version, name=version),
                again=again,
                source_corrected=source_corrected,
            )
    except TakedownRefused as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            error=failure_text(exc),
        )
        return 1
    finally:
        close_shared_pool()
    standing = _standing_report(found, others, accept_standing, next_run, ids)
    not_covered = _report_uncovered(version, uncovered, accept_uncovered)
    not_closed = _report_ids(version, ids, closes, accept_standing, standing, next_run, options)
    unscheduled = slots["live_slots_unscheduled"]
    not_done = [] if components_on else _components_left(drawn)
    if components_on and unscheduled is None:
        not_done.append(_NotDone(_SLOTS_UNREAD, status=1))
    elif components_on and unscheduled and not withdraw_live_slots:
        not_done.append(_NotDone(_UNSCHEDULED_NEXT, status=1))
    not_done += _left_undone(cards, files_read, others, standing, not_covered, not_closed, shares)
    status = _exit_status(not_done)
    emit(
        "datasets_takedown_planned",
        severity="ERROR"
        if status == 1
        else "WARNING"
        if not_done
        or others.check
        or unscheduled
        or slots["live_slots_lost"]
        or waiting["live_slots_waiting"] != []
        else "INFO",
        version=version,
        replaced_by=replaced_by,
        dry_run=True,
        not_done=[each.said for each in not_done],
        **next_run.image.fields,
        versions=closure,
        would_block=would_block,
        **_rows_again_fields(rows_again),
        would_revoke=sorted(f"{dataset}@{old}" for dataset, old in would_revoke),
        refused_in_v2=refused_in_v2,
        **not_closed.fields,
        **standing.fields,
        **not_covered.fields,
        block_limits=_BLOCK_LIMITS,
        **hidden,
        reason_is_public=_REASON_IS_PUBLIC,
        undo=_NO_UNDO,
        **slots,
        **waiting,
        **cards.fields,
        **shares.fields,
        **files,
        **others.fields,
        **_after_dry_run(version, standing, others, next_run, options),
    )
    return status


def _block_fields(outcome: Takedown) -> dict[str, object]:
    """`fields` for the takedown's own line: the datasets of the versions it reached that are
    blocked now, under any of their ids, those open because a block was lifted or never needed,
    the versions whose dataset no row names, for which no block could be set, the datasets whose
    earlier block got the names of their content from this run, and the named source rows it puts
    back in force."""
    blocks, blocked = outcome.blocks, outcome.blocked_datasets
    versions = {*outcome.withdrawn, *outcome.already}
    return {
        "blocked_datasets": sorted(blocked),
        "open_datasets": sorted({block.dataset_id for block in blocks} - blocked),
        "versions_without_dataset": sorted(versions - {block.version_id for block in blocks}),
        "names_added": list(outcome.names_added),
        **_rows_again_fields(outcome.rows_again),
        "block_limits": _BLOCK_LIMITS,
    }


def _figures_fields(figures: FiguresWithheld) -> dict[str, object]:
    return {
        "figures_withheld_by": dict(figures.by),
        "figures_of_other_sources": list(figures.other_sources),
        "figures_not_told": list(figures.not_told),
    }


def rows_left(tx: Transaction, lifted: Collection[DatasetBlock]) -> dict[str, dict[str, object]]:
    """The named rows that no build may read once the blocks `lifted` have ended, by the version
    they are named for: its `rows`, and `blocked`, the datasets whose own block for that version
    stands."""
    left: dict[str, dict[str, object]] = {}
    ended = {(each.dataset_id, each.version_id) for each in lifted}
    for version in sorted({each.version_id for each in lifted}):
        if not (rows := withheld_rows.of_version(tx, version)):
            continue
        standing = tx.fetch_all(
            "SELECT dataset_id FROM datasets.dataset_block "
            "WHERE version_id = %s AND lifted_at IS NULL ORDER BY dataset_id",
            (version,),
        )
        blocked = [
            each["dataset_id"] for each in standing if (each["dataset_id"], version) not in ended
        ]
        if blocked:
            left[version] = {"rows": stated_rows(rows), "blocked": blocked}
    return left


def emit_lock_timeout(exc: TakedownLockTimeout, *, task: str, version: str) -> None:
    """The failure line of a run of `task` for `version` whose transaction passed its time limit."""
    emit(
        "datasets_maintenance_failed",
        severity="ERROR",
        task=task,
        version=version,
        error=failure_text(exc),
        waited_on=exc.waited_on,
        action="the run wrote nothing; repeat this command",
    )


def _rows_again_fields(found: Sequence[RowsInForceAgain]) -> dict[str, object]:
    """`fields` that name, by the version they were named for, the source rows a takedown puts back
    in force, with the `datasets` it blocks again for that version and the `reason` the version was
    taken down for."""
    return {
        "rows_in_force_again": {
            each.version_id: {
                "datasets": list(each.datasets),
                "rows": stated_rows(each.rows),
                "reason": each.reason,
            }
            for each in found
        }
    }


def stated_rows(rows: Collection[WithheldRows]) -> list[dict[str, object]]:
    return [
        {
            "variable": each.stat_var,
            "nodes": sorted(each.nodes),
            "periods": [each.first_period, each.last_period],
            "source": each.source,
        }
        for each in sorted(rows, key=lambda each: (each.stat_var, sorted(each.nodes)))
    ]


def lift_block_command(
    *, dataset: str, reason: str, by: str, apply: bool = False, reissue: Sequence[str] = ()
) -> int:
    """Lift the block of `dataset` and those its takedowns put on datasets derived from it
    (`takedown.lift_block`). Writes one `datasets_block_lifted` line, or without `apply`
    `datasets_block_lift_planned` and nothing to the store: each block with its version, who set
    it and when, and `next_build`, what the served release says of a build now
    (`takedown.NextBuild`). `still_refused_by` names a block on a dataset it is derived from.
    `freed` lists the ids that a build may issue again, those `reissue` names among them, and
    `stays_closed` each other id the dataset's takedowns closed, with the versions that keep it
    closed and why. `blocked_by` has each freed id that no build may issue yet, with the datasets
    whose block refuses it. `rows_still_withheld` has the rows that `admin withhold-rows` named for a
    version of these blocks and that another block of it keeps in force (`rows_left`).
    `figures_withheld_by` names every dataset of the same content that keeps
    Search from showing the figures, listed by the operator or not, with what each waits for
    (`v2_versions.WithheldUntil`), `figures_of_other_sources` those of them whose block is for
    another source, and `figures_not_told` the ids whose content could not be worked
    out. The failure line of a dataset with nothing to lift has these too, so the command can be
    run again after a build.
    The line is a `WARNING` when a build would make a version again that stays closed, or is still
    refused, or when named rows stay in force. A release that cannot be read leaves `next_build`
    `not_known`, with the error in `release_unread`. A dataset with nothing to
    lift or free, or an id of `reissue` that no takedown of it keeps closed, writes one `datasets_maintenance_failed` line and exits 1."""
    fields: dict[str, object] = {}
    serving: ServingRelease | None = None
    release: Release | None = None
    try:
        release = get_release_service().snapshot()
        serving = ServingRelease.of(release)
    except Exception as exc:
        fields["release_unread"] = failure_text(exc)
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with contextlib.nullcontext() if release is None else bound_release(release):
            lifted = lift_block(
                store,
                dataset,
                lifted_by=by,
                reason=reason,
                serving=serving,
                apply=apply,
                reissue=reissue,
            )
        with store.transaction() as tx:
            rows = rows_left(tx, (*lifted.blocks, *lifted.derived))
    except (NotBlocked, NotClosed) as exc:
        if isinstance(exc, NotBlocked):
            fields |= _figures_fields(exc.figures)
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="lift-block",
            dataset=dataset,
            error=failure_text(exc),
            **fields,
        )
        return 1
    finally:
        close_shared_pool()

    def described(block: DatasetBlock) -> dict[str, object]:
        return {
            "dataset": block.dataset_id,
            "version": block.version_id,
            "reason_code": block.reason_code,
            "set_by": block.set_by,
            "set_at": block.set_at.isoformat(),
        }

    refused = lifted.still_refused_by
    made_again = {
        each for each, how in lifted.next_build.items() if how == "same_withdrawn_version"
    }
    emit(
        "datasets_block_lifted" if apply else "datasets_block_lift_planned",
        severity="WARNING"
        if refused is not None or lifted.blocked_by or rows or made_again - set(lifted.freed)
        else "INFO",
        dataset=dataset,
        dry_run=not apply,
        blocks=[
            described(block) | {"next_build": lifted.next_build[block.version_id]}
            for block in lifted.blocks
        ],
        derived_blocks=[described(block) for block in lifted.derived],
        still_refused_by=None if refused is None else described(refused),
        freed=lifted.freed,
        blocked_by=lifted.blocked_by,
        rows_still_withheld=rows,
        **_figures_fields(lifted.figures),
        stays_closed={
            each: [f"{cause.why}: {cause.root}" for cause in causes]
            for each, causes in lifted.stays_closed.items()
        },
        withdrawals="kept: a freed id answers `410` until a build issues it again. Cards in shares "
        "show it again then, and `take-down-share` removes one for good. Charts stay withdrawn when "
        "the takedown withdrew them, which it does with DFO_TAKEDOWN_COMPONENTS on. To free an id "
        "that `stays_closed` lists as `rows: VERSION`, name it with --reissue in a lift of the "
        "dataset of that VERSION",
        **fields,
    )
    return 0


def _takedown_impact(
    store: DatasetStore,
    versions: list[str],
    *,
    root: str,
    by: str,
    edge: EdgePurge | None,
    withdraw_live_slots: bool,
) -> tuple[TakedownImpact, int, bool]:
    with store.transaction() as tx:
        # The gateway caches both v2 version URLs and their v1 aliases.
        named = takedown_closure.version_references(tx, versions, linked=dataset_ids)
        file_tags = sorted({each if isinstance(each, str) else each[1] for each in named})

    impact = TakedownImpact(tuple(versions))
    failed = False
    try:
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            impact = withdraw_drawn_on(
                presentation=presentation,
                datasets=store,
                versions=versions,
                cause=f"takedown:{root}",
                by=by,
                withdraw_live_slots=withdraw_live_slots,
            )
        finally:
            close_presentation_pool()
    except Exception as exc:
        failed = True
        emit("datasets_component_takedown_failed", severity="ERROR", error=type(exc).__name__)

    purged = _purge_edge(file_tags, edge)
    return impact, purged or 0, failed or purged is None or bool(impact.failed)


def _purge_edge(content_versions: list[str], edge: EdgePurge | None) -> int | None:
    """Purge the cached files of `content_versions` and return how many tags went, 0 without an
    `edge`, or `None` when the purge failed, which a line says."""
    if edge is None:
        emit("dataset_file_purge_skipped", content_versions=content_versions)
        return 0
    try:
        return purge_dataset_files(content_versions, config=edge)
    except EdgePurgeFailed as exc:
        emit(
            "dataset_file_purge_failed",
            severity="ERROR",
            error=failure_text(exc),
            content_versions=content_versions,
        )
        return None


def _take_down_api(
    *,
    version: str,
    reason: str,
    by: str,
    dry_run: bool,
    source_corrected: bool,
    again: bool,
    accept_unnamed: int,
    accept_standing: Sequence[str],
    accept_uncovered: Sequence[str],
    time_limit: int,
    search_limit: int | None,
    next_run: _NextTakedown,
    options: Mapping[str, _Option],
) -> int:
    """`takedown_command` for the v1 `version`, `DATASET@VERSION` (`builds.takedown.take_down_api`).
    It revokes the version, every version of the dataset with the same rows, and what groups or
    cuts one, withdraws the v2 ids the rows would get, which `refused_in_v2` lists, blocks the
    dataset, and purges the edge while component takedown is on. No component
    can draw on such a version, since a card moves to v2 with a version v2 has, and the old cards
    and the shares withhold it as they are read. It writes the lines the v2 form writes, the last
    one with a `state` from `_run_state`, and names each file it leaves (`_report_api_files`). It exits 1
    when it refused, or could not read a report, purge the edge or settle a file,
    `TAKEDOWN_WITHDRAWING` while a v2 build of the rows has a file left, `TAKEDOWN_AFTERMATH_NOT_RUN`
    while anything else is left (`takedown_command`), and 0 otherwise. A version whose rows a standing v2
    version has is refused with the command that takes that one down."""
    dataset, _, content_version = version.partition("@")
    pair = (dataset, content_version)
    store = LiveDatasetStore(connections=shared_pool())
    outcome, purged, done = None, 0, []
    try:
        components_on = _ComponentTakedownSettings().dfo_takedown_components
        edge = configured_purge() if components_on else None
        artifacts = _live_artifacts(store, MaintenanceSettings())
        next_run = next_run.knowing_reopened(store)
        if dry_run:
            family = planned_api_takedown(store, pair, again=again)
        else:
            outcome = take_down_api(
                store,
                {tier: artifacts.named_objects(tier) for tier in Tier},
                pair,
                reason=reason,
                withdrawn_by=by,
                source_corrected=source_corrected,
                again=again,
                time_limit=timedelta(seconds=time_limit),
            )
            family = outcome.family
            purged = _purge_edge(sorted({old for _, old in family.reached.pairs}), edge)
            closed = _still_closed(family.reached.pairs, family.left)
            done = [f"{len(closed)} versions behind /api are revoked"]
        with store.transaction() as tx:
            would_revoke = _still_closed(
                family.reached.pairs, family.left
            ) - pinned_map.revoked_pairs(tx, family.reached.pairs)
            ids = {version for _, version in family.reached.pairs}
            closed_now = {version for _, version in would_revoke} | (
                {*ids, *family.refused_in_v2}
                if again
                else set(family.refused_in_v2) - takedown_causes.closed(tx, family.refused_in_v2)
            )
            would_block = (
                []
                if source_corrected or not dry_run
                else dataset_blocks.would_block(tx, family.blocked, closed_now=closed_now)
            )
            rows_again = (
                rows_in_force_again(
                    tx,
                    family.blocked,
                    closed_now=closed_now,
                    source_corrected=source_corrected,
                    reason=reason,
                )
                if outcome is None
                else outcome.rows_again
            )
        withdrawn = overlaps.read_withdrawn(store, artifacts, [family.root])
        cards = _report_old_cards(store, version, family.reached.references())
        shares = _report_shares(
            store, version, family.reached.references(), accept_unnamed, family.left
        )
        files, files_read = _report_api_files(
            store, version, _still_closed(family.reached.pairs, family.left)
        )
        hidden = _hidden_until_built(
            store,
            _still_closed(family.reached.pairs, family.left),
            source_corrected=source_corrected,
        )
        others = _report_other_versions(
            store,
            version,
            [],
            artifacts,
            withdrawn,
            shares,
            next_run=next_run,
            accepted=accept_standing,
            search_limit=search_limit,
            recorded=family.standing,
            api=family,
        )
        root = "@".join(family.root)
        with store.transaction() as tx:
            ids = (
                planned_ids(
                    tx,
                    root,
                    family.ids,
                    family.causes,
                    again=again,
                    source_corrected=source_corrected,
                )
                if dry_run
                else takedown_causes.takedown_ids(tx, root, family.ids)
            )
    except (ValidationError, EdgePurgeFailed, TakedownRefused) as exc:
        fields: dict[str, object] = {}
        if isinstance(exc, HeldByV2):
            fields["next"] = [next_run.command_for(each) for each in exc.versions]
        elif isinstance(exc, TakedownLockTimeout):
            fields["waited_on"] = exc.waited_on
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            error=failure_text(exc),
            **fields,
        )
        return 1
    finally:
        close_shared_pool()
    standing = _standing_report(family.standing, others, accept_standing, next_run, ids)
    not_covered = _report_uncovered(version, family.reached.uncovered, accept_uncovered)
    not_closed = _report_ids(version, ids, family.ids, accept_standing, standing, next_run, options)
    fields = {
        "version": version,
        "base_version": root,
        "base_rows_sha256": family.reached.rows_sha256,
        "reason_is_public": _REASON_IS_PUBLIC,
        "undo": _NO_UNDO,
        "block_limits": _BLOCK_LIMITS,
        **hidden,
        "refused_in_v2": family.refused_in_v2,
        **not_closed.fields,
        **standing.fields,
        "dataset_ids": _id_effects(family, blocks=not source_corrected),
        **_rows_again_fields(rows_again),
        **not_covered.fields,
        **cards.fields,
        **shares.fields,
        **files,
        **others.fields,
    }
    not_done = _left_undone(cards, files_read, others, standing, not_covered, not_closed, shares)
    if outcome is not None:
        if outcome.failed:
            said = f"{len(outcome.failed)} files could not be listed or overwritten"
            not_done.append(_NotDone(said, status=1))
        if outcome.withdrawing:
            said = "a /v2 build of the rows left a file in a bucket"
            not_done.append(_NotDone(said, status=TAKEDOWN_WITHDRAWING))
    if not components_on:
        not_done.append(_NotDone(_EDGE_NOT_PURGED))
    elif purged is None:
        not_done.append(_NotDone("purging the edge failed", status=1))
    status = _exit_status(not_done)
    check = not_done or others.check or family.reached.rows_sha256 is None
    severity = "ERROR" if status == 1 else "WARNING" if check else "INFO"
    if outcome is None:
        emit(
            "datasets_takedown_planned",
            severity=severity,
            dry_run=True,
            not_done=[each.said for each in not_done],
            **next_run.image.fields,
            would_revoke=sorted("@".join(each) for each in would_revoke),
            would_block=would_block,
            **fields,
            **_after_dry_run(version, standing, others, next_run, options),
        )
        return status
    emit(
        "datasets_version_taken_down",
        severity=severity,
        state=_run_state("revoked", not_closed, not_done, withdrawing=outcome.withdrawing),
        **next_run.image.fields,
        revoked_pairs=["@".join(each) for each in outcome.revoked],
        already_revoked=["@".join(each) for each in outcome.already],
        withdrawn=outcome.withdrawn,
        withdrawing=outcome.withdrawing,
        failed_writes=outcome.failed,
        blocked_datasets=sorted(outcome.blocked_datasets),
        open_datasets=sorted(
            {block.dataset_id for block in outcome.blocks} - outcome.blocked_datasets
        ),
        names_added=list(outcome.names_added),
        dataset_tags_purged=purged,
        **fields,
    )
    return _finish_takedown(
        version,
        versions=sorted("@".join(each) for each in closed),
        done=[*done, *shares.done],
        not_done=not_done,
        steps=[
            *([] if components_on else [_REPEAT]),
            *not_closed.steps,
            *standing.steps,
            *not_covered.steps,
            *cards.steps,
            *shares.steps,
        ],
        # The repeat finds the version closed, so a later one is not to close it again.
        command=_same_takedown(version, standing, next_run, options, again=None),
    )


_EDGE_NOT_PURGED = "copies cached at the edge are not purged"


def _components_left(drawn: int | None) -> list[_NotDone]:
    """What a takedown leaves while component takedown is off, `drawn` being the count of
    `drawn_components`, `None` when it could not be read."""
    unread = "no component was withdrawn, and how many draw on these versions could not be read"
    said = f"{drawn} components and pages that draw on these versions are not withdrawn"
    left = [_NotDone(unread if drawn is None else said)] if drawn != 0 else []
    return [*left, _NotDone(_EDGE_NOT_PURGED)]


def _left_undone(
    cards: _CardsReport,
    files_read: bool,
    others: _OthersReport,
    standing: _StandingReport,
    not_covered: _UncoveredReport,
    not_closed: _IdsReport,
    shares: _SharesReport,
) -> list[_NotDone]:
    """What the reports of a takedown leave undone. A dry run and a run write the same reports, so
    both take their exit status from this list."""
    unread = _NotDone("the files left in the buckets could not be read", status=1)
    return [
        *cards.not_done,
        *([] if files_read else [unread]),
        *others.not_done,
        *standing.not_done,
        *not_covered.not_done,
        *not_closed.not_done,
        *shares.not_done,
    ]


def _finish_takedown(
    version: str,
    *,
    versions: Sequence[str],
    done: Sequence[str],
    not_done: Sequence[_NotDone],
    steps: Sequence[str],
    command: str,
) -> int:
    """Write `datasets_takedown_unfinished` when a run left something in `not_done`, and return the
    run's exit status, which the same list gives."""
    if not_done:
        emit(
            "datasets_takedown_unfinished",
            severity="WARNING",
            version=version,
            versions=versions,
            done=done,
            not_done=[each.said for each in not_done],
            next=steps or ["correct the cause and repeat this command"],
            command=command,
        )
    return _exit_status(not_done)


def takedown_command(
    *,
    version: str,
    reason: str,
    replaced_by: str | None,
    by: str,
    serving: str,
    accept_other_image: bool = False,
    dry_run: bool = False,
    source_corrected: bool = False,
    again: bool = False,
    accept_unnamed: int = 0,
    accept_standing: Sequence[str] = (),
    accept_uncovered: Sequence[str] = (),
    withdraw_live_slots: bool = False,
    time_limit: int = int(TAKEDOWN_TIME_LIMIT.total_seconds()),
    search_limit: int | None = None,
) -> int:
    """Withdraw `version` and every version derived from it, and tombstone their objects in both
    buckets (`builds.takedown.take_down`). Writes one `datasets_version_taken_down` line with
    the run's state (`_run_state`): `purged` only when it exits 0 and every id of the takedown is
    closed, else `withdrawing`, naming the versions with no purge row, `public` or `freed` for an id
    that is not closed and that no option accepts, `unfinished`, or `accepted`. The line also names
    the pinned objects a tombstone replaced, whose old generation sits in soft delete until the
    operator removes it. Exits 1 when a listing
    or a tombstone write failed, which a second run retries, `TAKEDOWN_WITHDRAWING` while a
    version is `withdrawing`, `TAKEDOWN_AFTERMATH_NOT_RUN` once all have one while anything
    else is left (`_NotDone`): a component, page or old card that is not withdrawn, copies at the
    edge that are not purged, as in every run with component takedown off, an `unnamed` share while
    `accept_unnamed` does not name their exact count, a version of `standing_versions` that
    `accept_standing` does not name, an id of `uncovered_in_v2` that `accept_uncovered` leaves out,
    or a search that was cut short. It exits 0 when nothing is left. With component takedown off, the run counts those components and pages (`drawn_components`) and
    writes the count as `drawn_components` on the line, or `drawn_components_unread` with the
    error when it could not be read. Every run also counts and names the shares that show the
    versions it reached (`_report_shares`), and exits 1 when they could not be read. A share
    read withholds a withdrawn version by itself, so the run writes nothing to a share. Every
    run also names the other versions that may hold the same data and what draws on them
    (`_report_other_versions`), withdraws none of them, and exits 1 when they could not be read.
    One that has a withdrawn row, or that the comparison did not clear, is among `standing_versions`
    (`_sharing_rows`), and a search that was cut short counts as one that stands. What else it finds
    there does not change the exit code. Nor do the live charts that waited
    to move to a version it withdraws, which it names (`_waiting_fields`). The takedown blocks the
    dataset of each version it withdraws, unless `source_corrected` says that the source no
    longer has the figures, and the line names the datasets blocked and left open
    (`_block_fields`). The line is at least a `WARNING` when a version names no dataset, since
    nothing could be blocked for it. A version that a lift freed, or that a build issued again since
    an earlier takedown, is refused unless `again` is given, since an operator can repeat an old
    command. A run leaves any other id of the takedown that is freed or public again, and exits
    `TAKEDOWN_AFTERMATH_NOT_RUN`, with each named (`_report_ids`), unless `accept_standing` names it.
    `source_corrected` frees what is made from the version in the same run, and accepts it. With
    `dry_run` it writes nothing at all (`_plan_takedown`). A run the takedown refuses, or one
    whose transaction took longer than `time_limit` seconds, writes one
    `datasets_maintenance_failed` line, the latter naming the last lock it asked for in
    `waited_on`, and exits 1, having written nothing. Every run counts and names the v1 cards that draw on the versions
    and are not withdrawn (`_report_old_cards`), and exits 1 when they could not be read. A run
    that leaves anything undone writes `datasets_takedown_unfinished` last: what it did, what it did
    not, and the command to repeat. That line and the exit status come from one list
    (`_finish_takedown`), so a run that writes it never exits 0. While component takedown is on and no component pass is scheduled, a run that would
    withdraw live charts a pass could move stops before it writes anything and exits 1, unless
    `withdraw_live_slots` accepts it (`_refuses_live_slots`).

    A `version` that is an analysis is refused with the versions it was computed from
    (`_refuse_analysis`). Another one written `DATASET@VERSION` is behind `/api`
    (`_take_down_api`). `replaced_by` is refused for it, since a v1 revocation has no place for one.

    Deploys do not move the job this runs in, so its image can be older than the one that serves.
    `serving` is the commit the apis service names in `x-dfo-commit`. A dry run too is refused
    before a store is opened when it is not a full commit, when this image does not know its own,
    or when the two differ and `accept_other_image` is not given. The run's line has both commits
    and `other_image_accepted`. The run compares the contents of datasets under the served graph
    release. When that cannot be read it goes on by their ids alone, and the line has the error in
    `release_unread`."""
    image = _RunImage(commit=build_commit(), serving=serving, accepted=accept_other_image)
    if (refusal := image.refusal) is not None:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            **image.fields,
            error=f"nothing was written: {refusal}",
        )
        return 1
    release: Release | None = None
    try:
        release = get_release_service().snapshot()
    except Exception as exc:
        image = replace(image, release_unread=failure_text(exc))
    with contextlib.nullcontext() if release is None else bound_release(release):
        return _take_down(
            image=image,
            version=version,
            reason=reason,
            by=by,
            replaced_by=replaced_by,
            dry_run=dry_run,
            source_corrected=source_corrected,
            again=again,
            accept_unnamed=accept_unnamed,
            accept_standing=accept_standing,
            accept_uncovered=accept_uncovered,
            withdraw_live_slots=withdraw_live_slots,
            time_limit=time_limit,
            search_limit=search_limit,
        )


def _refuse_analysis(version: str, next_run: _NextTakedown) -> int:
    """Refuse the takedown of the analysis `version`, `ops_...@ocv_...`, with the versions it was
    computed from in `computed_from` and the dry run of each in `next`, or say that no such analysis
    is stored. It writes nothing to a store."""
    dataset, _, content_version = version.partition("@")
    frame = (dataset, content_version)
    store = LiveDatasetStore(connections=shared_pool())
    try:
        next_run = next_run.knowing_reopened(store)
        with store.transaction() as tx:
            found = (
                ops_proofs.name_inputs(tx, {frame})[frame]
                if ops_proofs.is_recorded(tx, frame)
                else None
            )
    finally:
        close_shared_pool()
    if found is None:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            error=f"nothing was written: no analysis is recorded as {version}",
        )
        return 1
    emit(
        "datasets_maintenance_failed",
        severity="ERROR",
        task="takedown",
        version=version,
        error=f"nothing was written: {version} is an analysis and has no takedown of its own. It "
        f"closes with a version it was computed from. {_said_of_inputs(found)}",
        **_inputs_fields(found),
        next=[next_run.command_for(each) for each in found.versions],
    )
    return 1


def _take_down(
    *,
    version: str,
    reason: str,
    by: str,
    replaced_by: str | None,
    image: _RunImage,
    dry_run: bool,
    source_corrected: bool,
    again: bool,
    accept_unnamed: int,
    accept_standing: Sequence[str],
    accept_uncovered: Sequence[str],
    withdraw_live_slots: bool,
    time_limit: int,
    search_limit: int | None,
) -> int:
    """`takedown_command` once its image is accepted, with the served graph release bound."""
    next_run = _NextTakedown(reason=reason, by=by, image=image)
    # What the next command repeats of this one.
    accepted: dict[str, _Option] = {
        "source_corrected": source_corrected,
        "again": again,
        "replaced_by": replaced_by,
        "accept_unnamed": accept_unnamed,
        "accept_standing": accept_standing,
        "accept_uncovered": accept_uncovered,
        "time_limit": None if time_limit == TAKEDOWN_TIME_LIMIT.total_seconds() else time_limit,
        "search_limit": search_limit,
        **image.options,
    }
    if version.startswith("ops_"):
        return _refuse_analysis(version, next_run)
    if "@" in version:
        if replaced_by is not None:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="takedown",
                version=version,
                error="--replaced-by names no replacement for a version behind /api, whose "
                "refusal has no link to one: run the command without it",
            )
            return 1
        return _take_down_api(
            version=version,
            reason=reason,
            by=by,
            dry_run=dry_run,
            source_corrected=source_corrected,
            again=again,
            accept_unnamed=accept_unnamed,
            accept_standing=accept_standing,
            accept_uncovered=accept_uncovered,
            time_limit=time_limit,
            search_limit=search_limit,
            next_run=next_run,
            options=accepted,
        )
    try:
        settings = MaintenanceSettings()
        components_on = _ComponentTakedownSettings().dfo_takedown_components
        edge = configured_purge() if components_on else None
    except (ValidationError, EdgePurgeFailed) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            error=failure_text(exc),
        )
        return 1
    if dry_run:
        return _plan_takedown(
            version=version,
            replaced_by=replaced_by,
            accept_unnamed=accept_unnamed,
            accept_standing=accept_standing,
            accept_uncovered=accept_uncovered,
            source_corrected=source_corrected,
            again=again,
            components_on=components_on,
            withdraw_live_slots=withdraw_live_slots,
            search_limit=search_limit,
            next_run=next_run,
            options={**accepted, "withdraw_live_slots": withdraw_live_slots},
        )
    store = LiveDatasetStore(connections=shared_pool())
    aftermath: dict[str, object] = {
        "not_covered": "components and pages drawn on these versions are not withdrawn, and cached "
        "copies are not purged from the edge"
    }
    aftermath_failed = False
    withdrawn = overlaps.WithdrawnRows()
    try:
        if (
            components_on
            and not withdraw_live_slots
            and _refuses_live_slots(store, version=version, reason=reason, by=by, **accepted)
        ):
            return 1
        artifacts = _live_artifacts(store, settings)
        next_run = next_run.knowing_reopened(store)

        def read_rows(closure: Sequence[str]) -> None:
            nonlocal withdrawn
            versions = _reached_versions(store, version, closure)
            withdrawn = overlaps.read_withdrawn(store, artifacts, versions)

        outcome = take_down(
            store,
            {tier: artifacts.named_objects(tier) for tier in Tier},
            version_id=version,
            reason=reason,
            withdrawn_by=by,
            replaced_by=replaced_by,
            source_corrected=source_corrected,
            again=again,
            before_files=read_rows,
            time_limit=timedelta(seconds=time_limit),
        )
        reached = _reached_versions(store, version, [*outcome.withdrawn, *outcome.already])
        if not components_on:
            try:
                drawn = drawn_components(store, reached)
                planned = _planned_slots(store, reached)
            except Exception as exc:
                aftermath["drawn_components"] = None
                aftermath["drawn_components_unread"] = failure_text(exc)
            else:
                aftermath["drawn_components"] = drawn
                aftermath |= planned
        if components_on:
            impact, edge_count, aftermath_failed = _takedown_impact(
                store,
                reached,
                root=version,
                by=by,
                edge=edge,
                withdraw_live_slots=withdraw_live_slots,
            )
            aftermath = {
                "components_withdrawn": impact.components,
                "components_moving": impact.moving,
                "live_slots_unscheduled": len(impact.unscheduled),
                "pages_affected": impact.pages,
                "failed_component_withdrawals": impact.failed,
                "purge_tags": impact.tags,
                "dataset_tags_purged": edge_count,
            }
        # Last, so a run cut short while it reads them has withdrawn everything it withdraws.
        waiting = _waiting_fields(store, reached)
        cards = _report_old_cards(store, version, reached)
        shares = _report_shares(store, version, reached, accept_unnamed, outcome.left)
        with store.transaction() as tx:
            api = takedown_closure.api_versions(tx, reached, linked=dataset_ids)
        pairs = set().union(*(each.pairs for each in api.values()))
        files, files_read = _report_api_files(store, version, _still_closed(pairs, outcome.left))
        hidden = _hidden_until_built(
            store, _still_closed(pairs, outcome.left), source_corrected=source_corrected
        )
        others = _report_other_versions(
            store,
            version,
            reached,
            artifacts,
            withdrawn,
            shares,
            next_run=next_run,
            accepted=accept_standing,
            search_limit=search_limit,
            recorded=outcome.standing,
        )
        with store.transaction() as tx:
            ids = takedown_causes.takedown_ids(tx, version, outcome.ids)
    except TakedownLockTimeout as exc:
        emit_lock_timeout(exc, task="takedown", version=version)
        return 1
    except TakedownRefused as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="takedown",
            version=version,
            error=failure_text(exc),
        )
        return 1
    finally:
        close_shared_pool()
    blocks = _block_fields(outcome)
    standing = _standing_report(outcome.standing, others, accept_standing, next_run, ids)
    not_covered = _report_uncovered(version, outcome.uncovered_in_v2, accept_uncovered)
    not_closed = _report_ids(
        version, ids, outcome.ids, accept_standing, standing, next_run, accepted
    )
    done = [f"{len(reached)} versions are withdrawn"]
    not_done: list[_NotDone] = []
    steps = [] if components_on else [_REPEAT]
    steps += [*not_closed.steps, *standing.steps, *not_covered.steps]
    if outcome.withdrawing:
        said = f"{len(outcome.withdrawing)} versions still have a file in a bucket"
        not_done.append(_NotDone(said, status=TAKEDOWN_WITHDRAWING))
    if outcome.failed:
        said = f"{len(outcome.failed)} files could not be listed or overwritten"
        not_done.append(_NotDone(said, status=1))
    if components_on:
        components = len(set(impact.components) - set(impact.failed))
        done.append(f"{components} components that draw on these versions are withdrawn")
        if impact.moving:
            done.append(
                f"{len(impact.moving)} live charts have a job that moves them to newer data, "
                "and answer 410 until it runs"
            )
        if impact.failed:
            said = f"{len(impact.failed)} components or pages could not be settled"
            not_done.append(_NotDone(said, status=1))
        elif aftermath_failed:
            said = "withdrawing the components or purging the edge failed"
            not_done.append(_NotDone(said, status=1))
        if impact.unscheduled and not withdraw_live_slots:
            # They became movable after the check that refuses such a run, so they were left up.
            steps.append(_UNSCHEDULED_NEXT)
    else:
        not_done += _components_left(cast("int | None", aftermath["drawn_components"]))
    not_done += _left_undone(cards, files_read, others, standing, not_covered, not_closed, shares)
    steps += [*cards.steps, *shares.steps]
    emit(
        "datasets_version_taken_down",
        severity="ERROR"
        if _exit_status(not_done) == 1
        else "WARNING"
        if not_done
        or others.check
        or blocks["versions_without_dataset"]
        or waiting["live_slots_waiting"] != []
        else "INFO",
        version=outcome.version_id,
        replaced_by=replaced_by,
        state=_run_state("purged", not_closed, not_done, withdrawing=outcome.withdrawing),
        **image.fields,
        withdrawing=outcome.withdrawing,
        withdrawn=outcome.withdrawn,
        already_withdrawn=outcome.already,
        stale_datasets=outcome.stale,
        revoked_pairs=[f"{pair.subject_id}@{pair.content_version}" for pair in outcome.revoked],
        refused_in_v2=outcome.refused_in_v2,
        **not_closed.fields,
        **standing.fields,
        **not_covered.fields,
        tombstoned_objects=len(outcome.tombstoned),
        failed_writes=outcome.failed,
        soft_deleted_pinned=outcome.soft_deleted,
        undo=_NO_UNDO,
        **blocks,
        **hidden,
        **waiting,
        **cards.fields,
        **shares.fields,
        **files,
        **others.fields,
        **aftermath,
    )
    return _finish_takedown(
        version,
        versions=reached,
        done=[*done, *shares.done],
        not_done=not_done,
        steps=steps,
        command=_same_takedown(
            version,
            standing,
            next_run,
            accepted,
            # The repeat finds the version closed, so a later one is not to close it again.
            again=None,
            withdraw_live_slots=withdraw_live_slots,
        ),
    )


def withdraw_component_command(
    *, component_id: str, reason: str, by: str, erase_text: bool = False
) -> int:
    """Withdraw one component, report the origin tags that could expand it, and name the shares
    that withhold it from then on, on `datasets_component_withdrawal_shares` lines. A share
    withholds a component an operator withdrew. When its owner or a takedown withdrew it first,
    the run takes that withdrawal over, and `earlier_cause` on its line has the cause it replaced.
    It exits 1 when the shares could not be read, with the component withdrawn. `erase_text`
    also erases what its author wrote (`presentation.erase_withdrawn_text`)."""
    if not _ComponentTakedownSettings().dfo_takedown_components:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="withdraw",
            error="DFO_TAKEDOWN_COMPONENTS must be enabled",
            hidden="nothing: wherever component pages are on, this component is served as before",
            not_done=f"component {component_id} is not withdrawn, and its cached copies are not "
            "purged; no later run reports this",
            next=_REPEAT,
            command=_command_line(
                "admin",
                "withdraw",
                component_id,
                reason=reason,
                by=by,
                erase_text=erase_text,
            ),
        )
        return 1
    if not reason.strip() or not by.strip():
        raise JobRefusal("component withdrawal needs a reason and an operator")
    store = LiveDatasetStore(connections=shared_pool())
    try:
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            with presentation.transaction() as tx:
                if (
                    tx.fetch_one(
                        "SELECT 1 FROM presentation.v2_component WHERE id = %s", (component_id,)
                    )
                    is None
                ):
                    emit(
                        "datasets_maintenance_failed",
                        severity="ERROR",
                        task="withdraw",
                        error=f"component {component_id} was not found",
                    )
                    return 1
                # The slots given its card close with it, so their copies are purged too.
                components = [component_id, *slots_given_card(tx, component_id)]
                pages = set().union(*pages_referencing(tx, components).values())
            tags = purge_tags(components=components, pages=pages)
            changed = withdraw_component(
                presentation=presentation,
                datasets=store,
                component_id=component_id,
                cause=f"{OPERATOR_CAUSE}{reason}",
                by=by,
                tags=tags,
            )
            try:
                with presentation.transaction() as tx:
                    row = tx.fetch_one(
                        "SELECT earlier_cause FROM presentation.component_withdrawal "
                        "WHERE component_id = %s",
                        (component_id,),
                    )
                shares = shares_with_component(presentation, component_id)
            except Exception as exc:
                emit(
                    "datasets_component_withdrawn",
                    severity="ERROR",
                    component_id=component_id,
                    changed=changed,
                    purge_tags=tags,
                    text_erased=False,
                    shares_affected=None,
                    # A driver's message can quote a row, so the line has the error's type alone.
                    shares_unread=type(exc).__name__,
                )
                return 1
            assert row is not None
            for shown_in, share_ids in (
                ("cards", shares.cards),
                ("slots", shares.slots),
                ("text", shares.text),
            ):
                for start in range(0, len(share_ids), _SHARE_IDS_PER_LINE):
                    emit(
                        "datasets_component_withdrawal_shares",
                        component_id=component_id,
                        shown_in=shown_in,
                        share_ids=share_ids[start : start + _SHARE_IDS_PER_LINE],
                    )
            # Last, since a share is found by the title it copied from the card.
            if erase_text:
                with presentation.transaction() as tx:
                    tx.execute("SELECT presentation.erase_withdrawn_text(%s)", (component_id,))
            emit(
                "datasets_component_withdrawn",
                component_id=component_id,
                changed=changed,
                earlier_cause=row["earlier_cause"],
                purge_tags=tags,
                text_erased=erase_text,
                shares_affected=len(shares.affected),
            )
            return 0
        finally:
            close_presentation_pool()
    finally:
        close_shared_pool()


class IdMapLoad(NamedTuple):
    """What one id-map load did.

    `loaded` mappings it wrote, `already_present` mappings the map had as given and
    `targets_registered` target definitions it registered. `held_loaded` set-aside records it wrote
    to `datasets.held_id`, new or in place of one made under another taxonomy, and
    `held_already_present` ones that table had with the same reason and taxonomy.
    `conflicting` mappings and set-aside records it refused, because the map has another target or support,
    or the old id's definition does not import to the target. The registry having other bytes under
    the target, or quarantining it, also refuses. So does mapping the old id where it would be set aside, or setting it aside
    for another reason under the same taxonomy. `source_missing` `spec_` ids the registry
    has no version 1 definition for. `unproven` `ops_` ids the map has no redirect for, which
    `admin prove-ops --map` writes. `skipped_ambiguous` old ids the reduction dropped for
    naming more than one target, and `skipped_held` those it set aside with no `held_id` record
    (`Reduction.unpublishable`). These are references whose status is neither `publishable` nor the
    importer's `held`, such as an `ops_` id to which `admin prove-ops` gave a proof reason.
    `no_bare_reference` old ids get no mapping because every reference to them has a rendering
    option or unknown options (`Reduction.no_bare_reference`)."""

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
    no_bare_reference: int


class Rehearsal(NamedTuple):
    """A rehearsal's reduced mappings, and the frozen taxonomy and aliases it imported under."""

    reduction: Reduction
    taxonomy: Taxonomy
    aliases: dict[str, str]


def read_rehearsal(report: bytes, snapshot: bytes) -> Rehearsal:
    """The reduced bare-id mappings (`id_map.reduce_outcomes`) of the rehearsal report
    `report` over the references of the snapshot `snapshot`, each the bytes of its file, with
    the snapshot's taxonomy and aliases. The report names the snapshot it rehearsed by the SHA-256 of its bytes
    (`snapshot_sha256`).

    Raises:
        ValueError: a file is not JSON of the rehearsal's form, the report names another
            snapshot digest, the two name different releases, or the report lacks a
            reference's outcome.
    """
    try:
        outcomes = json.loads(report)
        snapshot_bytes = snapshot
        digest = hashlib.sha256(snapshot_bytes).hexdigest()
        if not isinstance(outcomes, dict) or outcomes.get("snapshot_sha256") != digest:
            raise JobRefusal(f"the report rehearses no snapshot of SHA-256 {digest}")
        source = json.loads(snapshot_bytes)
        references = _REFERENCES.validate_python(source["references"])
        taxonomy = Taxonomy.model_validate(source["taxonomy"])
        aliases = _ALIASES.validate_python(source["aliases"])
        release, outcome_map = outcomes["release"], outcomes["references"]
        if release != source["release"]:
            raise JobRefusal(
                f"the report rehearses release {release!r} and the snapshot {source['release']!r}"
            )
        if not isinstance(outcome_map, dict):
            raise JobRefusal("the report's references are not an object")
        return Rehearsal(reduce_outcomes(references, outcome_map), taxonomy, aliases)
    except (KeyError, TypeError, ValidationError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise JobRefusal(f"unreadable rehearsal: {failure_text(exc)}") from exc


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
    """The outcome of the op-spec id `old_id`, inside `tx`, writing nothing: `admin prove-ops
    --map` writes an `ops` mapping in the run that proved it, and a report proves nothing.

    Raises:
        _Refused: `unproven` when the map has no mapping of `old_id`, and `conflicting` when
            it maps `old_id` elsewhere than the `ops` redirect to the target.
    """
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
    # Every read below sees what a concurrent writer of the old id committed.
    lock_old_id(tx, old_id)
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
    write the mapping with kind `spec_v1`; for an `ops_` id, write nothing and count the
    redirect `admin prove-ops --map` wrote (`_load_ops`). A refused mapping writes nothing, so
    a redirect always reaches a stored dataset, and a mapping replaces any set-aside record of
    its old id. Every set-aside old id of the reduction is then written to `datasets.held_id`
    with its reason and the import digest of the rules this process serves
    (`IdentityRules.import_digest`), in one transaction per id. It replaces a record made under
    another taxonomy, which route 5's import form answers. An old id is either mapped or set
    aside: a mapping deletes its set-aside record. A second load under the same taxonomy writes
    nothing. A target the registry has other bytes under is quarantined
    (`LiveSpecRegistry.register_canonical`).

    Raises:
        ValueError: the rehearsal imported under another cutover taxonomy or other aliases
            than the process serves (`serving_digest`), before anything is written.
    """
    digest = serving_digest(rehearsal)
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
    registered = 0
    registry = LiveSpecRegistry(store=store)
    for old_id, target in sorted(rehearsal.reduction.mapped.items()):
        try:
            with store.transaction() as tx:
                outcome, stored_now = _load_one(tx, rehearsal, old_id, target)
        except _Refused as refused:
            counts[refused.outcome] += 1
            if refused.collided is not None:
                with contextlib.suppress(IdentityCollision, IdentityQuarantined):
                    registry.register_canonical(
                        canonical=refused.collided,
                        schema_version=SCHEMA_VERSION,
                        supplied_spec_id=target.new_id,
                    )
            continue
        counts[outcome] += 1
        registered += stored_now
    for old_id, reason in sorted(rehearsal.reduction.held.items()):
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
        no_bare_reference=len(rehearsal.reduction.no_bare_reference),
    )


def serving_digest(rehearsal: Rehearsal) -> str:
    """The import digest of the identity rules this process serves (`runtime.enabled_rules`),
    which a `datasets.held_id` record of `rehearsal` states.

    Raises:
        ValueError: the rehearsal's taxonomy and aliases give another import digest
            (`runtime.import_digest`) than the served cutover taxonomy and aliases. Its `datasets.held_id`
            records would then state a taxonomy it did not import under. It is also raised where the served rules have
            no import digest.
    """
    rules = enabled_rules()
    if not rules.import_digest:
        raise JobRefusal("the identity rules this image serves carry no import digest")
    if import_digest(rehearsal.taxonomy, rehearsal.aliases) != rules.import_digest:
        raise JobRefusal(
            "the rehearsal imported under another cutover taxonomy or other aliases than "
            "this image serves"
        )
    return rules.import_digest


_LOGGED_IDS = 1000
"""The ids one log line lists, so that it stays under Cloud Logging's 256 KB an entry."""


def load_id_map_command(
    *, bucket: str, report: str, report_sha256: str, snapshot: str, snapshot_sha256: str
) -> int:
    """Load the publishable bare-id mappings of a rehearsal into the id map, storing each
    target first (`load_id_map`). The report and the snapshot are the objects `report` and
    `snapshot` of `bucket`, each verified against its SHA-256
    (`conversation_export.read_pinned_object`). Writes one `datasets_id_map_loaded` line with
    the counts, and a `datasets_way_back_ended` line once the store holds a version 2 definition
    (`way_back.stating_the_way_back`). Exits 1, before the database opens, for an object absent or
    of other bytes (`reason` `unreadable` or `digest_mismatch`), a rehearsal it cannot read, or other aliases than the image serves, and after the load
    for any refused mapping, among them an `ops_` id the report publishes and the map has no
    redirect for. An `ops_` id the rehearsal holds is set aside, which refuses nothing."""
    try:
        with conversation_export.bucket_reads(bucket) as reads:
            report_bytes = conversation_export.read_pinned_object(
                reads, report, sha256=report_sha256
            )
            snapshot_bytes = conversation_export.read_pinned_object(
                reads, snapshot, sha256=snapshot_sha256
            )
    except conversation_export.ExportRefused as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="load-id-map",
            reason=exc.reason.value,
            error=failure_text(exc),
        )
        return 1
    try:
        rehearsal = read_rehearsal(report_bytes, snapshot_bytes)
    except ValueError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="load-id-map",
            error=failure_text(exc),
            refusal="rehearsal_unreadable",
        )
        return 1
    try:
        serving_digest(rehearsal)
    except ValueError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="load-id-map",
            error=failure_text(exc),
            refusal="rehearsal_taxonomy_differs",
        )
        return 1
    try:
        store = LiveDatasetStore(connections=shared_pool())
        with stating_the_way_back(store, task="load-id-map"):
            outcome = load_id_map(store, rehearsal)
    finally:
        close_shared_pool()
    for ids in batched(sorted(rehearsal.reduction.no_bare_reference), _LOGGED_IDS):
        emit("datasets_id_map_no_bare_reference", severity="WARNING", old_ids=ids)
    refused = outcome.conflicting + outcome.source_missing + outcome.unproven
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
            ACCOUNT_LABEL_PATTERN,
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
explains, matching only a principal `LABELLED` does not, so caller keys and verified service-account
labels survive settle. The lock queues pins until the transaction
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
