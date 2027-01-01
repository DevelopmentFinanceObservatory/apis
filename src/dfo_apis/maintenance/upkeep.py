from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import batched
from pathlib import Path
from typing import NamedTuple, cast

from dfo_spec_kit import identity
from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.execution.build_rule import V2_BUILD_RULE
from dfo_apis.datasets.identities.id_map import MappedId, Reduction, reduce_outcomes
from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_base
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
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps, RecoveredKeeps, recover_keeps
from dfo_apis.datasets.serving.builds.share_holds import (
    held_datasets,
    holder_slot,
    holders_to_repair,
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
    RELIST_AFTER_PURGE,
    Reconciled,
    reconcile_withdrawn,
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
from dfo_apis.datasets.versions.storage.aged_rows import (
    FILE_READ_RETENTION,
    delete_aged_file_reads,
    delete_aged_sum_refusals,
)
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.maintenance import conversation_export
from dfo_apis.maintenance.capped_place_lists import run_recheck_place_lists
from dfo_apis.maintenance.reconciliation import sweep
from dfo_apis.maintenance.takedown_reports import (
    REPEAT,
    SHARE_IDS_PER_LINE,
    ComponentTakedownSettings,
    command_line,
    drawn_on,
)
from dfo_apis.maintenance.way_back import stating_the_way_back
from dfo_apis.presentation.components.accounts import FinishedDeletions, finish_deletions
from dfo_apis.presentation.components.mapped_card import LiveCardCheck
from dfo_apis.presentation.components.mapping import (
    Mapped,
    Outcome,
    check_follow,
    layout_counts,
    map_components,
    map_scheduled_components,
    outcome_counts,
    reconcile_owners,
    stated_counts,
)
from dfo_apis.presentation.components.withdraw import (
    pages_referencing,
    purge_tags,
    withdraw_component,
)
from dfo_apis.presentation.components.write import (
    Recovery,
    age_component_writes,
    recover_component_writes,
)
from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_slot
from dfo_apis.presentation.shares.withdrawn_cards import (
    shares_with_component,
)
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_apis.presentation.store.v2_components import (
    OPERATOR_CAUSE,
    slots_given_card,
)
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import (
    component_live,
    takedown_searches,
    v2_versions,
    withdrawals,
)
from dfo_apis.stores.database.dataset_blocks import refused_among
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
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
from dfo_apis.stores.specs.errors import IdentityCollision, IdentityQuarantined
from dfo_apis.stores.specs.reader import LiveSpecReader, read_stored_definitions
from dfo_apis.stores.specs.registry import LiveSpecRegistry, V2Stored, store_v2_definition
from dfo_apis.stores.specs.runtime import enabled_rules, import_digest
from dfo_apis.stores.specs.v2 import Taxonomy, prepare_definition
from dfo_data_tools.indexes.binding.release import release_uri
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import (
    JobRefusal,
    failure_text,
    failure_trace,
    key_digest,
)
from dfo_data_tools.release.format import read_activated_pointer
from dfo_data_tools.release.serving.service import get_release_service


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


def run_sweep(*, store: DatasetStore, artifact_store: ArtifactStore, now: Clock = utc_now) -> int:
    """Sweep both tiers and emit one line per
    tier with each leg's count and, for each non-empty leg, its first `SWEEP_NAMES_PER_LEG`
    names in sorted order. Return 0: what a sweep finds is reported and fails nothing."""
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
    return 0


def sweep_command() -> int:
    return run_over_artifacts("sweep", run_sweep)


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
    file jobs that may run again and insert the file jobs a live version lacks
    (`dispatch.recover_jobs`). It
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
    `datasets_takedowns_unfinished` line, and each whose search has not ended
    (`unfinished_searches`) on one `datasets_takedown_searches_unfinished` line, an `ERROR` once one
    is older than `UNPURGED_ERROR_AFTER`. That fails no run: a deployment with component takedown off cannot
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
    slots = step(
        step="repair_slots",
        run=lambda: repair_slots(
            store, artifact_store.named_copies(source=Tier.working, target=Tier.pinned)
        ),
        fallback=SlotRepairs(repaired=0, ended=0, failed=0),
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
    if os.environ.get("PRESENTATION_STORE_RUNTIME_DB_USER"):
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
        late = sorted({_version_of(entry) for entry in checked.late})
        emit(
            "datasets_withdrawn_objects_found",
            severity="ERROR",
            versions=late,
            takedowns=step(
                step="takedown_roots", run=lambda: takedown_roots(store, late), fallback=late
            ),
            objects=checked.late,
            failed_listings=checked.failed,
            action=(
                "a writer that registered nothing wrote under a purged version: find the "
                "instance of an image older than the write grants, and rerun `admin "
                "takedown` for each of `takedowns` with its stored --replaced-by, which tombstones "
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
            takedowns=step(
                step="takedown_roots",
                run=lambda: takedown_roots(store, checked.unpurged),
                fallback=checked.unpurged,
            ),
            overdue=overdue,
            objects=checked.found,
            action=(
                "run `admin takedown` for each of `takedowns`, the versions that operators named, "
                "with its stored --replaced-by and the commit that serves as --serving, which "
                "tombstones every registered and listed name and writes the purge row"
            ),
        )
    unpaired = step(
        step="unwithdrawn_revocations", run=lambda: unwithdrawn_revocations(store), fallback=[]
    )
    unfinished = step(
        step="unfinished_takedowns", run=lambda: unfinished_takedowns(store), fallback=None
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
    searches = step(step="unfinished_searches", run=lambda: unfinished_searches(store), fallback=[])
    if searches:
        emit(
            "datasets_takedown_searches_unfinished",
            severity="ERROR" if any(each.overdue for each in searches) else "WARNING",
            takedowns=[
                {
                    "version": each.version,
                    "since": each.since.isoformat(),
                    "command": each.command,
                }
                for each in searches
            ],
            action=(
                "other stored versions can still show the rows of these takedowns: run each "
                "`command` with COMMIT replaced by the commit the apis service names in "
                "`x-dfo-commit` now, and follow its `next` until it exits 0"
            ),
        )
    if unpaired:
        emit(
            "datasets_revoked_pins_unwithdrawn",
            severity="ERROR",
            versions=sorted({pair.version_id for pair in unpaired}),
            pairs=[f"{pair.subject_id}@{pair.content_version}" for pair in unpaired],
            action=(
                "run `admin takedown` for each version, with the wrong source rows in --rows, which "
                "the first takedown of a version needs, and the commit that serves as --serving, so v2 withdraws the version kept from each pair v1 revoked"
            ),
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
class SearchLeft:
    """The takedown of `version` whose search for other versions with its rows has not ended `since`
    its first run, whether that is `overdue`, and the `command` that finishes it."""

    version: str
    since: datetime
    overdue: bool
    command: str


def unfinished_searches(store: DatasetStore) -> list[SearchLeft]:
    """The takedowns that closed the version named and have not finished with the others that have
    its rows (`takedown_searches`), as a run that was killed leaves one, or matches nobody
    approved."""
    with store.transaction() as tx:
        left = takedown_searches.unfinished(tx)
        now = withdrawals.database_clock(tx)
    return [
        SearchLeft(
            version=each.root,
            since=each.since,
            overdue=now - each.since > UNPURGED_ERROR_AFTER,
            command=command_line(
                "admin",
                "takedown",
                each.root,
                reason=each.reason,
                by=each.set_by,
                replaced_by=each.replaced_by,
                source_corrected=each.source_corrected,
                serving="COMMIT",
            ),
        )
        for each in left
    ]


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
    versions: dict[str, set[str]] = {}
    for row in drawn_on(store, list(withdrawn)):
        if row["kind"] != "page":
            version = cast(str, row["version_id"])
            root = v2_versions.takedown_root(cast(str, withdrawn[version]["withdrawn_by"]))
            root = root or version
            drawn.setdefault(root, set()).add(cast(str, row["id"]))
            versions.setdefault(root, set()).add(version)
    with store.transaction() as tx:
        overdue = set(withdrawals.withdrawn_before(tx, list(withdrawn), UNPURGED_ERROR_AFTER))
    found: list[UnfinishedTakedown] = []
    for root, components in sorted(drawn.items()):
        # A v1 root has no withdrawal. The versions it closed have its reason.
        row = withdrawn.get(root) or withdrawn[min(versions[root])]
        by = cast(str, row["withdrawn_by"])
        found.append(
            UnfinishedTakedown(
                version=root,
                components=len(components),
                overdue=root in overdue or bool(versions[root] & overdue),
                command=command_line(
                    "admin",
                    "takedown",
                    root,
                    reason=cast(str, row["reason"]),
                    by=None if v2_versions.takedown_root(by) else by,
                    replaced_by=cast("str | None", row["replaced_by"]),
                    serving="COMMIT",
                ),
            )
        )
    return found


def takedown_roots(store: DatasetStore, versions: Sequence[str]) -> list[str]:
    """The versions that operators named in the takedowns that withdrew `versions`."""
    with store.transaction() as tx:
        closed = v2_versions.withdrawals_of(tx, versions)
    roots = {each.version_id: v2_versions.takedown_root(each.withdrawn_by) for each in closed}
    return sorted({roots.get(each) or each for each in versions})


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
    live pass job (`share_holds.holders_to_repair`), each by `slot_pass.settle_slot`. It opens
    the Presentation pool only when one is found. A repair that raises is logged and counted. A
    pass job a settle inserts is dispatched by the next run's `recover_jobs`."""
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
            if (named := holder_slot(holder_id)) is None:
                # No pass can settle it, so it does not fail every run.
                emit(
                    "datasets_slot_repair_failed",
                    severity="ERROR",
                    holder_digest=slot_digest(holder_id),
                    error="the holder names no share slot",
                )
                continue
            try:
                ended += settle_slot(*named, deps).ended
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


def _followed(source: str) -> dict[str, str]:
    """The `/v2` dataset of each slot of a live share, from the JSON object of `SHARE:SLOT` names at
    `source`. The names open the shares, so a refusal quotes none of them.

    Raises:
        JobRefusal: The text is no such object.
        ExportRefused: The `gs://` object cannot be read.
    """
    try:
        return TypeAdapter(dict[str, str]).validate_json(_private_object(source))
    except ValidationError:
        raise JobRefusal(f"{source} is no JSON object of share slots and their datasets") from None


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
    `legacy_calculation_builds` line. `follow` names the datasets of share slots that no proof covers
    (`map_components`)."""

    def run(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
        assert isinstance(artifact_store, LiveArtifactStore)
        owners = {} if owner_export is None else share_owners(owner_export)
        followed = {} if follow is None else _followed(follow)
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        try:
            check_follow(presentation, store, followed)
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
    """The datasets that live shares and live components follow."""
    return {*held_datasets(tx), *component_live.datasets(tx)}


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
    """Queue the checks of kept versions (`enqueue_pinned_checks`) where one has a place."""
    jobs = LiveJobStore(store=store)
    if jobs.upkeep_waits(check=True):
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
    """Age the operation ledger (`run_age_operations`), then delete the aged
    daily counts and, with Presentation's database configured, the aged component writes,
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
    the unused definitions and the expired rows of `datasets.memo`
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
        deleted_memo_rows=deleted.memo_rows,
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


def withdraw_component_command(
    *, component_id: str, reason: str, by: str, erase_text: bool = False
) -> int:
    """Withdraw one component, report the origin tags that could expand it, and name the shares
    that withhold it from then on, on `datasets_component_withdrawal_shares` lines. A share
    withholds a component an operator withdrew. When its owner or a takedown withdrew it first,
    the run takes that withdrawal over, and `earlier_cause` on its line has the cause it replaced.
    It exits 1 when the shares could not be read, with the component withdrawn. `erase_text`
    also erases what its author wrote (`presentation.erase_withdrawn_text`)."""
    if not ComponentTakedownSettings().dfo_takedown_components:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="withdraw",
            error="DFO_TAKEDOWN_COMPONENTS must be enabled",
            hidden="nothing: wherever component pages are on, this component is served as before",
            not_done=f"component {component_id} is not withdrawn, and its cached copies are not "
            "purged; no later run reports this",
            next=REPEAT,
            command=command_line(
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
                for start in range(0, len(share_ids), SHARE_IDS_PER_LINE):
                    emit(
                        "datasets_component_withdrawal_shares",
                        component_id=component_id,
                        shown_in=shown_in,
                        share_ids=share_ids[start : start + SHARE_IDS_PER_LINE],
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
