"""Publishing a built v2 version: one transaction on the dataset store.

`publish_version` runs, in order, inside one transaction, which first takes the retention lock
shared (`v2_versions.lock_retention`), so a takedown's closure transaction commits wholly before
it or after it:

1. The fence. It locks the job row while it is `running` at the build's attempt
   (`jobs.fence_job`). A stale attempt or a job that left `running` changes nothing
   (`Superseded`), so the files it wrote are orphans. The lock makes a claim of the next
   attempt wait for this transaction and then find the job terminal.
2. The withdrawal check. It locks the rows of the input versions the job recorded, `FOR
   SHARE` (`v2_versions.lock_input_versions`), then refuses a `cv_` with a withdrawal row and
   a version whose direct input has one (`v2_versions.get_withdrawal`) (`Refused`, the job
   failed with `410 version_withdrawn` or `410 version_replaced`, whose `next` reads the
   replacing version). Takedown writes the row of every version derived from the one it
   names in the same transaction, so a version further up the lineage was withdrawn exactly
   when the direct input was. A takedown that comes after this transaction finds this
   version's row in its closure. A base version has no inputs. A `latest` build refused for
   the `cv_` it builds read the sources as they stand and found the withdrawn bytes, so it
   observes the head as step 6 does when the `cv_` has a row in the dataset, and when the
   head moved it counts as the dataset's check: `checked_at` becomes the build's `read_at`
   and the stale mark is cleared when it was set at or before it, so a takedown's stale mark
   costs one build and route 8 then answers the `410` without building again. A newer head,
   a `cv_` whose row is gone, or a withdrawal the `cv_` inherits from an input
   (`Withdrawal.inherited_from`), leaves the head, `checked_at` and the stale mark: an
   inherited refusal says nothing about the sources the build read. When the head's own version
   is withdrawn and no block refuses its builds, the head is then recorded as kept
   (`_space_withdrawn_head`), so the next build is due a window later
   (`staleness.withdrawn_head_due`). A build registers the
   names it writes before it uploads anything (`write_grants.register`), which refuses a
   withdrawn `cv_` or input, and is refused here the same way (`refuse_withdrawn`), so that
   build writes no objects. This check stays for a takedown that commits in between.
   The block a takedown puts on the dataset (`dataset_ids.build_block`) refuses a build
   whose `cv_` is not withdrawn too, when the dataset, one it is derived from, or one that reads
   the same content under another id is blocked, or was until after the build's `read_at`. Takedown writes the block under the retention lock
   held exclusive, so a build that began before a takedown publishes before it or not at all.
   Such a refusal observes nothing: the head, `checked_at` and the stale mark stay. Under a
   block every refusal here is `410 version_withdrawn` (`blocked_build_problem`), for a
   replaced version too.
   A withdrawn `cv_` whose every cause a lift freed does not refuse a build that began reading
   after the lift and knows what its rows were made from, or whose `cv_` the lift named
   (`takedown_causes.may_end`). Its inputs, and the ids of the rows it was cut from
   (`BuiltVersion.uncut_versions`) while no lift named them, still do. A lift that names an uncut id
   frees the cut with it (`takedown_causes.uncut_withdrawal`). Step 4 then ends the withdrawal in this transaction.
3. The dataset row. It refuses a dataset whose definition `spec_registry` does not have
   (`DatasetNotRegistered`, which rolls the transaction back), and inserts the dataset row
   when there is none.
4. The version row. A new `cv_` is inserted with everything the build wrote: files, facts, release,
   reads, window, periods, inputs and the v1 manifest facts, `built_at` now by the database clock
   and `expires_at` `VERSION_LIFETIME` later, capped at `WORKING_OBJECT_LIFETIME` after the earliest
   working-tier registration of the files' names (`write_grants.earliest_registration`), which no
   object under them predates, so the row expires before the working bucket's lifecycle deletes one
   of its objects. A recorded name with no registration rolls the transaction back
   (`UnregisteredFiles`). A `cv_` that exists and has expired is rewritten whole from this build
   (`v2_versions.refresh_expired_version`). An unexpired row that no release built, one `admin
   migrate-pins` kept (`release` `None`), whose recorded objects are all there, is completed from
   this build: its release, reads, facts, window, periods, inputs and manifest become this build's,
   and it keeps its files, `kept_at`, `expires_at` and `hold` rows
   (`v2_versions.complete_unbuilt_version`), so no row names this build's objects and `admin
   write-names` alone gives the row the files with the names. An unexpired row whose recorded object
   went missing, with a release or without, when the caller names the files it found incomplete
   (`lost`, which every build checks with `keeping.lost_files`) and the row still records them,
   takes this build's files, facts, release, reads, window, periods, inputs and manifest whole, so
   an xlsx or bundle written from the old CSV goes with them, and keeps its `kept_at`, `cited_at`,
   `expires_at` and `hold` rows (`v2_versions.replace_build`). The equal `cv_` proves equal rows, so
   the file digests may differ. A kept row reads its files from the pinned bucket, so this build's
   files are copied there first (`copy_to_pinned`). A transaction that finds such a row before they
   are copied rolls back, copies them and runs again. The pinned copies are registered first
   (`write_grants.register`), and a registration or a copy refused for a withdrawal leaves the
   refusal to the transaction that follows. Any other unexpired row stays as it was, but for a
   description it lacks (`v2_versions.fill_description`). So publishing
   is idempotent on the `cv_`. A refresh and a repair fail the version's live file jobs, which read
   the replaced CSV, with `jobs.FILES_REPLACED` in the same transaction
   (`jobs.fail_live_file_jobs`), so a running attempt records nothing and step 8 inserts fresh ones.
   An existing row is locked before the rewrite, and the lock returns its withdrawal
   (`v2_versions.lock_version`), so a takedown that committed while publication waited on the lock
   refuses the version as step 2 does. A row that stays as it was takes one warning of the build, that
   its figures are not in the unit asked for, and loses one that the build does not give. A version
   issued again takes this build whole: its
   withdrawal moves to the history (`takedown_causes.end`), and an unexpired row, whose files are
   tombstones and whose facts lost their figures, is replaced as one with a lost object is.
5. `version_source`: when the row was inserted, rewritten or completed, the source revisions
   this build read, in place of any recorded before.
6. The head (`v2_versions.observe_head`): a build's observation is the activation of the
   pointer that named its release, then the build's read. The dataset's `latest_version` moves to the `cv_`, with the source
   revisions this build read, when the build's observation is later than the one that
   established the head, or equal to it with the same `cv_`. In the same statement,
   `checked_at` becomes the observation's `read_at`. So A, then B, then A again returns the
   head to A, and a slower attempt that read earlier and publishes late leaves it. A
   `rebuild:cv_...` job observes nothing, so it leaves the head, `checked_at` and the stale
   mark as they were. One that leaves the check of the head's amounts open again records that the
   head was kept (`v2_versions.keep_head`), from when the next check counts its wait.
7. When the observation moved the head: the stale mark cleared when it was set at or before
   the build's `read_at`. A new stale mark follows when a source the build knew by the release
   has another revision in the release the service now serves, and that release read the
   graph after the build's (`serving`). A derived version, one with inputs, does not take such
   a mark: its head is judged by its recorded inputs (`staleness.dataset_stale_reason`), so
   `Published.stale` says whether an input moved or went stale while it built. When a version
   of the dataset has a live `hold` row of kind `share` (`v2_versions.has_live_share_holds`),
   a pass job to the new head follows (`jobs.insert_pass_job`). The pass job's live row of
   that key, if any, starts again from the first `hold` row, since the slots behind its cursor
   may have moved to another head meanwhile. The caller dispatches it after the commit
   (`Published.pass_job`).
8. The file jobs, when this publication wrote the files of the version row, one it inserted,
   refreshed or repaired: one `pending`
   row per prepared file, xlsx and bundle (`jobs.insert_file_jobs`), which the caller
   dispatches after the commit (`Published.file_jobs`). Route 8 lists those files as
   `pending` until the worker records them in `files`. A crash between the commit and the
   dispatch leaves the rows for the `recover` task (`dispatch.recover_jobs`).
9. The job, `succeeded` with the `cv_` as its result (`jobs.complete_job`).

A `latest` build that took the countries with data because a read of the full list of places
timed out or failed (`BuiltVersion.scope_unsettled`) does not replace a head that has the full
list and that route 8 can serve. After the withdrawal check it writes no version, records that
the head was kept (`v2_versions.keep_head`) and completes the job with the head's version, so
its files are orphans. A build that raises while it repairs a head at such a scope keeps that
head the same way (`keep_after_failure`), and one that raises over a withdrawn head fails its
job and records the head as kept. No build of the dataset is then due for
`staleness.SCOPE_RETRY` (`staleness.dataset_build_reason`), and the head stays as stale as the
staleness rule finds it. Neither records anything for a blocked dataset: its build fails with
the block's problem, and route 8 serves the stored version all the same.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import NamedTuple, cast

from dfo_apis.datasets.identities.dataset_ids import build_block
from dfo_apis.datasets.serving.builds.expiry import WORKING_LIFECYCLE_AGE
from dfo_apis.datasets.serving.builds.price_basis import WRITTEN_AMOUNTS
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    dataset_stale_reason,
    release_moved,
    serves_excluded_head,
)
from dfo_apis.datasets.serving.builds.wrong_figures import FIGURES_DIFFER
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck
from dfo_apis.datasets.serving.operations.jobs import (
    FILES_REPLACED,
    REBUILD_MODE_PREFIX,
    Job,
    complete_job,
    fail_job,
    fail_live_file_jobs,
    fence_job,
    insert_file_jobs,
    insert_pass_job,
)
from dfo_apis.datasets.serving.operations.lease import RUN_DEADLINE_SECONDS
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.datasets.wire.warnings import UNIT_NOT_AS_STATED_CODES
from dfo_apis.stores.artifacts.named import NamedCopies, ObjectNameTaken
from dfo_apis.stores.database import (
    component_live,
    takedown_causes,
    v2_versions,
    write_grants,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, VersionSource
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

logger = logging.getLogger(__name__)

VERSION_LIFETIME = timedelta(days=30)

WORKING_OBJECT_LIFETIME = WORKING_LIFECYCLE_AGE - timedelta(seconds=RUN_DEADLINE_SECONDS)
"""How long after a working-tier name's registration a version read from the object under it
may serve: the working bucket's lifecycle age less one run's deadline, the margin
`expiry.delete_orphaned_registrations` keeps past the same age."""


class UnregisteredFiles(RuntimeError):
    """A file name the build recorded has no working-tier registration
    (`write_grants.register`), which every build writes before its objects. The publication
    transaction rolls back, and the job fails as any unclassified failure does."""

    def __init__(self, version_id: str, names: Sequence[str]) -> None:
        super().__init__(
            f"version {version_id!r} records files with no working-tier registration: "
            + ", ".join(names)
        )
        self.version_id = version_id
        self.names = tuple(names)


@dataclass(frozen=True)
class BuiltVersion:
    """What a v2 build hands to publication. `read_at` is when the build began reading its
    sources under `release`, the bound graph release's id, `release_read_at` when that
    release read the graph (its manifest's `read_timestamp`), and `activation` the activation
    of the pointer that named it (`Release.activation`). `window_end` and
    `resolved_periods` are what a later `rebuild=cv_` reads under. `inputs_built_at` has the
    `built_at` of each version in `inputs`, by its id, as its row had it when the build read it: the
    facts state when the data were built only while the rows still have it. `manifest` is the v1
    manifest facts the build described (`snapshot.manifest_facts_document`), which
    Presentation's v1 doors load the version from, and sits outside the `cv_` and `facts`.
    `description` is the record of how the version was made, which cards drawn from it are described
    from, and sits outside both too. It is `None` where none could be made.
    `scope_unsettled` says whether the build took the countries with data because a read of the
    full list of places timed out or failed (`Dependencies.scope_unsettled`). `uncut_versions` are
    the ids the rows had before a definition that leaves party totals out cut them, under the
    dataset that keeps them and under this one. A takedown behind `/api` withdraws the rows under
    the ids of their own dataset, which need not be the one that keeps the totals. The withdrawal
    of any refuses the build as an input's does, unless a lift named that id. `cut` says whether the cut left a row out."""

    dataset_id: str
    version_id: str
    read_at: datetime
    release: str
    release_read_at: datetime
    activation: int | None
    files: Mapping[FileFormat, RecordedFile]
    facts: Mapping[str, object]
    sources: Sequence[VersionSource]
    window_end: Mapping[str, object] | None = None
    resolved_periods: Mapping[str, object] | None = None
    inputs: Mapping[str, str] = field(default_factory=dict)
    inputs_built_at: Mapping[str, datetime] = field(default_factory=dict)
    manifest: Mapping[str, object] | None = None
    description: StoredDescription | None = None
    scope_unsettled: bool = False
    uncut_versions: tuple[str, ...] = ()
    cut: bool = False

    @property
    def build(self) -> takedown_causes.Build:
        """What decides whether this build may issue a freed `cv_` again."""
        return takedown_causes.Build(
            read_at=self.read_at, knows_source=self.cut or bool(self.inputs)
        )


@dataclass(frozen=True)
class Published:
    """The version a job published. `inserted` says whether this publication wrote its row,
    `refreshed` whether it rewrote an expired row, `completed` whether it completed a row no
    release built, `repaired` whether it replaced the files of a row whose recorded object went
    missing or whose withdrawal it ended, `latest` whether the version is the
    dataset's latest afterwards, and `stale` whether the dataset's head is stale afterwards
    (`staleness.dataset_stale_reason`), under the release the publishing process serves.
    `file_jobs` are the version's live file jobs when this publication inserted, refreshed or
    repaired the row, for the caller to dispatch, and empty otherwise. `pass_job` is the pass
    job to the version when this publication moved the head of a dataset that live share slots
    keep a version of, for the caller to dispatch too, and `None` otherwise.
    `component_pass_job` is the independent pass over live component subscribers. `kept` says
    whether the build left the head in place, and the version is then the head's, whose build
    began reading its sources `head_age` before."""

    version_id: str
    inserted: bool
    refreshed: bool
    latest: bool
    stale: bool
    job: Job
    file_jobs: tuple[Job, ...] = ()
    pass_job: Job | None = None
    component_pass_job: Job | None = None
    completed: bool = False
    repaired: bool = False
    kept: bool = False
    head_age: timedelta | None = None


@dataclass(frozen=True)
class Refused:
    """The publication check refused the version, and the job failed with `problem`."""

    version_id: str
    problem: Mapping[str, object]


@dataclass(frozen=True)
class Superseded:
    """Another attempt owns the job, or the job left `running`, so the publication changed
    nothing."""

    version_id: str


type Publication = Published | Refused | Superseded


class DatasetNotRegistered(RuntimeError):
    """The dataset's definition is not in `spec_registry`, which every v2 dataset row needs.
    A build is only started for a registered definition, so this is an internal error."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(
            f"dataset {dataset_id!r} has no spec_registry row, so no v2 version of it can be "
            "published"
        )
        self.dataset_id = dataset_id


class _Written(NamedTuple):
    """What `_write_version` did to the version row. A completed row keeps the files it has."""

    inserted: bool = False
    refreshed: bool = False
    completed: bool = False
    repaired: bool = False

    @property
    def files_written(self) -> bool:
        """Whether the row's `files` are this build's."""
        return self.inserted or self.refreshed or self.repaired


class _PinnedCopyNeeded(Exception):
    """The `cv_` has a kept row to repair, and this build's files are not yet in the pinned
    bucket."""


def publish_version(
    store: DatasetStore,
    *,
    job: Job,
    built: BuiltVersion,
    serving: ServingRelease | None,
    copies: NamedCopies | None = None,
    lost: Mapping[FileFormat, RecordedFile] | None = None,
) -> Publication:
    """Publish `built` for the attempt of `job` that built it, as the module docstring
    describes. `serving` is the release the service now serves, `None` when the caller
    knows none. `copies` copies the built files to the pinned bucket for a kept row this build
    repairs. `lost` is the files of the `cv_`'s row
    the caller found an object of missing, which this build replaces while the row still
    records them.

    Raises:
        ValueError: The `cv_` has a kept row to repair and no `copies` were given.
    """
    copied = False
    while True:
        try:
            return _publish(store, job=job, built=built, serving=serving, copied=copied, lost=lost)
        except _PinnedCopyNeeded:
            if copies is None:
                raise ValueError(
                    f"version {built.version_id} is kept and its build's files need the pinned copy"
                ) from None
            copy_to_pinned(
                store,
                copies,
                version_id=built.version_id,
                files=built.files.values(),
                inputs=built.inputs.values(),
                build=built.build,
            )
            copied = True


def began_reading_at(store: DatasetStore, job: Job) -> datetime:
    """When the attempt of `job` began reading its sources, by the database's clock, which also
    stamps a lift: the claim of the attempt. The time a lift freed a version is compared with it, so
    this host's clock does not stand in for it, and a job with no claim reads the database's."""
    if job.claimed_at is not None:
        return job.claimed_at
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        return v2_versions.database_now(tx)


def copy_to_pinned(
    store: DatasetStore,
    copies: NamedCopies,
    *,
    version_id: str,
    files: Collection[RecordedFile],
    inputs: Collection[str],
    build: takedown_causes.Build | None = None,
) -> None:
    """Register `files` of `version_id`, whose input versions are `inputs`, in the pinned tier
    and copy them there from the working bucket. A withdrawal of the version or an input, met by
    the registration or as a tombstone under a name, copies no more: the caller reads it under
    its own locks before it records a file. `build` is `write_grants.register`'s.

    Raises:
        ObjectNameTaken: A name is taken and neither the version nor an input is withdrawn.
    """
    input_ids = sorted(set(inputs))
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        grant = write_grants.register(
            tx,
            version_id,
            "pinned",
            [file.object_name for file in files],
            inputs=input_ids,
            build=build,
        )
    if isinstance(grant, v2_versions.Withdrawal):
        return
    try:
        for file in files:
            copies.copy(file.object_name, grant=grant, size=file.bytes, sha256=file.sha256)
    except ObjectNameTaken:
        if fenced_withdrawal(store, version_id, inputs=input_ids, build=build) is None:
            raise


def fenced_withdrawal(
    store: DatasetStore,
    version_id: str,
    *,
    inputs: Sequence[str] = (),
    build: takedown_causes.Build | None = None,
) -> v2_versions.Withdrawal | None:
    """The withdrawal of `version_id`, else of the first of `inputs` by id, read after a
    create-only write found its name taken (`ObjectNameTaken`): a withdrawal means a takedown's
    tombstone took it. One that `build` may end (`takedown_causes.may_end`) does not count."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        own = v2_versions.get_withdrawal(tx, version_id)
        if own is not None and not (
            build is not None and takedown_causes.may_end(tx, version_id, build)
        ):
            return own
        for withdrawal in v2_versions.withdrawals_of(tx, sorted(set(inputs) - {version_id})):
            return withdrawal
    return None


def _publish(
    store: DatasetStore,
    *,
    job: Job,
    built: BuiltVersion,
    serving: ServingRelease | None,
    copied: bool,
    lost: Mapping[FileFormat, RecordedFile] | None,
) -> Publication:
    """One transaction of `publish_version`. `copied` says whether the built files are in the
    pinned bucket.

    Raises:
        _PinnedCopyNeeded: The `cv_` has a kept row to repair and `copied` is false, which rolls
            the transaction back.
    """
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        v2_versions.lock_retention(tx)
        fenced = fence_job(tx, job_id=job.id, attempt=job.attempt_count)
        if fenced is None:
            return Superseded(version_id=built.version_id)
        observation = v2_versions.Observation(
            activation=built.activation,
            read_at=built.read_at,
            release_read_at=built.release_read_at,
            scope_unsettled=built.scope_unsettled,
        )
        problem, own = _withdrawn(
            tx, built=built, keepable=_keepable(tx, job=job, observation=observation)
        )
        if problem is not None:
            return _refuse(
                tx,
                job=job,
                dataset_id=built.dataset_id,
                version_id=built.version_id,
                observation=observation,
                sources=built.sources,
                problem=problem,
                own=own,
                serving=serving,
            )
        identity_version = v2_versions.registered_identity_version(tx, built.dataset_id)
        if identity_version is None:
            raise DatasetNotRegistered(built.dataset_id)
        v2_versions.insert_dataset(
            tx, dataset_id=built.dataset_id, identity_version=identity_version
        )
        now = v2_versions.database_now(tx)
        kept = _keep_full_head(tx, job=job, observation=observation, serving=serving)
        if kept is not None:
            return kept
        written = _write_version(tx, job=job, built=built, now=now, copied=copied, lost=lost)
        if isinstance(written, v2_versions.Withdrawal):
            return _refuse(
                tx,
                job=job,
                dataset_id=built.dataset_id,
                version_id=built.version_id,
                observation=observation,
                sources=built.sources,
                problem=job_withdrawal_problem(tx, written, subject=built.version_id),
                own=written,
                serving=serving,
            )
        file_jobs = (
            insert_file_jobs(tx, dataset=built.dataset_id, version_id=built.version_id)
            if written.files_written
            else []
        )
        if any(written):
            v2_versions.record_version_sources(tx, built.version_id, built.sources)
        observed = job.mode == "latest" and v2_versions.observe_head(
            tx,
            dataset_id=built.dataset_id,
            version_id=built.version_id,
            observation=observation,
            sources=built.sources,
        )
        pass_job = component_pass_job = None
        if observed:
            v2_versions.clear_stale(tx, dataset_id=built.dataset_id, read_at=built.read_at)
            # A derived head is judged by its recorded inputs (`staleness`), which `stale`
            # below compares.
            if not built.inputs and release_moved(
                built.sources,
                head_activation=observation.activation,
                serving=serving,
            ):
                v2_versions.mark_stale(tx, built.dataset_id)
            if v2_versions.has_live_share_holds(tx, built.dataset_id):
                pass_job = insert_pass_job(
                    tx, dataset=built.dataset_id, version_id=built.version_id
                )
            if component_live.scheduling_enabled() and component_live.has_subscribers(
                tx, built.dataset_id
            ):
                component_pass_job = insert_pass_job(
                    tx, dataset=built.dataset_id, version_id=built.version_id, kind="component_pass"
                )
        head = v2_versions.get_head(tx, built.dataset_id)
        # The dataset row was inserted above when there was none.
        assert head is not None
        if (
            not observed
            and head.dataset.latest_version == built.version_id
            and AmountsCheck.of(built.facts).tries
        ):
            # The wait for the next check of its amounts starts again (`staleness.check_due`).
            v2_versions.keep_head(tx, dataset_id=built.dataset_id)
        succeeded = complete_job(
            tx, job_id=job.id, attempt=job.attempt_count, version_id=built.version_id
        )
        # The fence locked the row at this attempt, so the completion cannot miss.
        assert succeeded is not None
        return Published(
            version_id=built.version_id,
            inserted=written.inserted,
            refreshed=written.refreshed,
            latest=head.dataset.latest_version == built.version_id,
            stale=_head_stale(tx, head, serving=serving, now=now),
            job=succeeded,
            file_jobs=tuple(file_jobs),
            pass_job=pass_job,
            component_pass_job=component_pass_job,
            completed=written.completed,
            repaired=written.repaired,
        )


def refuse_withdrawn(
    store: DatasetStore,
    *,
    job: Job,
    dataset_id: str,
    version_id: str,
    observation: v2_versions.Observation,
    sources: Sequence[VersionSource],
    inputs: Sequence[str] = (),
) -> Publication:
    """Refuse `version_id`, withdrawn itself or through one of `inputs`, for the attempt of
    `job` that computed it under `observation`, reading `sources`, as `publish_version` would,
    before the build uploads its files. A withdrawal that another build ended since the caller read
    it is read from the history. The version rows are locked after the fence and
    before `_refuse` touches the dataset row, the order `publish_version` takes, since moving
    the head locks the version row it names through the foreign key. A build at the countries
    fallback keeps a head that has the full list of places in place of refusing."""
    input_ids = sorted(set(inputs) - {version_id})
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        own = v2_versions.get_withdrawal(tx, version_id)
        withdrawal = own
        if withdrawal is None:
            withdrawal = next(iter(v2_versions.withdrawals_of(tx, input_ids)), None)
        for each in (version_id, *input_ids):
            withdrawal = withdrawal or takedown_causes.last_withdrawal(tx, each)
        assert withdrawal is not None, f"neither {version_id} nor an input was withdrawn"
        if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
            return Superseded(version_id=version_id)
        keepable = _keepable(tx, job=job, observation=observation)
        v2_versions.lock_versions(tx, [version_id, *input_ids, *keepable])
        blocked = blocked_build_problem(tx, dataset_id, read_at=observation.read_at)
        return _refuse(
            tx,
            job=job,
            dataset_id=dataset_id,
            version_id=version_id,
            observation=observation,
            sources=sources,
            problem=blocked
            or job_withdrawal_problem(
                tx,
                withdrawal,
                subject=version_id
                if withdrawal.version_id == version_id
                else f"input {withdrawal.version_id}",
            ),
            own=own,
        )


def _refuse(
    tx: Transaction,
    *,
    job: Job,
    dataset_id: str,
    version_id: str,
    observation: v2_versions.Observation,
    sources: Sequence[VersionSource],
    problem: Mapping[str, object],
    own: v2_versions.Withdrawal | None,
    serving: ServingRelease | None = None,
) -> Refused | Published:
    """Fail the job with `problem`. A `latest` build refused for the `cv_`'s own withdrawal
    `own` observes the head, and counts as the dataset's check when the head moved
    (`observe_head` sets `checked_at`), as the module docstring's step 2 describes. A
    withdrawal the `cv_` inherits from an input, or one of an input, observes nothing. The head
    can only name a version row of its dataset, so a `cv_` with no such row observes
    nothing. A `latest` build that observed nothing over a withdrawn head starts that head's
    window (`_space_withdrawn_head`). A build that keeps the head (`_keep_full_head`) refuses nothing."""
    kept = _keep_full_head(tx, job=job, observation=observation, serving=serving)
    if kept is not None:
        return kept
    observed = False
    if own is not None and own.inherited_from is None and job.mode == "latest":
        version = v2_versions.get_version(tx, version_id)
        observed = (
            version is not None
            and version.dataset_id == dataset_id
            and v2_versions.observe_head(
                tx,
                dataset_id=dataset_id,
                version_id=version_id,
                observation=observation,
                sources=sources,
            )
        )
        if observed:
            v2_versions.clear_stale(tx, dataset_id=dataset_id, read_at=observation.read_at)
    if job.mode == "latest" and not observed:
        v2_versions.lock_dataset(tx, dataset_id)
        _space_withdrawn_head(tx, dataset_id)
    fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
    return Refused(version_id=version_id, problem=problem)


def _space_withdrawn_head(tx: Transaction, dataset_id: str) -> bool:
    """Whether the latest version of `dataset_id` is withdrawn, so route 8 cannot serve it. Such
    a head is recorded as kept after a build that did not move it, unless a block refuses its
    builds, so the next one is due a window later (`staleness.withdrawn_head_due`). The caller
    holds the dataset row."""
    if not any(
        v2_versions.get_withdrawal(tx, version_id) is not None
        for version_id in _head_version(tx, dataset_id)
    ):
        return False
    if build_block(tx, dataset_id) is None:
        v2_versions.keep_head(tx, dataset_id=dataset_id)
    return True


def _keepable(
    tx: Transaction, *, job: Job, observation: v2_versions.Observation
) -> tuple[str, ...]:
    """The head version `_keep_full_head` can complete `job` with, or the version a rebuild was to
    give again, whose row the end of the job can write (`amounts_check.record_unmade_check`), for the
    caller to lock with its other version rows: the job names the first through a foreign key, and every
    transaction locks version rows in id order, before the dataset row."""
    if job.mode.startswith(REBUILD_MODE_PREFIX):
        return (job.mode.removeprefix(REBUILD_MODE_PREFIX),)
    if job.mode != "latest" or not observation.scope_unsettled:
        return ()
    return _head_version(tx, job.dataset)


def _head_version(tx: Transaction, dataset_id: str) -> tuple[str, ...]:
    dataset = v2_versions.get_dataset(tx, dataset_id)
    return () if dataset is None or dataset.latest_version is None else (dataset.latest_version,)


def _keep_full_head(
    tx: Transaction,
    *,
    job: Job,
    observation: v2_versions.Observation,
    serving: ServingRelease | None,
) -> Published | None:
    """Keep the head of `job`'s dataset and complete the job with its version, when the build
    `observation` describes took the countries with data for the full list of places and the
    head has that list and no row of a series the origin registry excludes. `None` when the
    build publishes as any other does."""
    if job.mode != "latest" or not observation.scope_unsettled:
        return None
    v2_versions.lock_dataset(tx, job.dataset)
    head = v2_versions.get_head(tx, job.dataset)
    if (
        head is None
        or head.sources is None
        or head.dataset.scope_unsettled
        or serves_excluded_head(tx, head.dataset)
    ):
        return None
    return _keep(tx, job=job, head=head, serving=serving)


def keep_after_failure(
    store: DatasetStore, *, job: Job, serving: ServingRelease | None
) -> Published | None:
    """Keep the head of `job`'s dataset and complete the job with its version, after the build
    raised, when that head is stale only because its own build took the countries for the full
    list of places (`StaleReason.SCOPE_UNSETTLED`) under `serving`. `None` when the job fails
    as any other does: a rebuild of a named version, a head stale for another reason, one route 8
    cannot serve, or a job another attempt owns. A withdrawn head is recorded as kept before its
    job fails (`_space_withdrawn_head`), so a source that does not answer is asked once a
    window."""
    if job.mode != "latest":
        return None
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        v2_versions.lock_retention(tx)
        if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
            return None
        v2_versions.lock_versions(tx, _head_version(tx, job.dataset))
        v2_versions.lock_dataset(tx, job.dataset)
        head = v2_versions.get_head(tx, job.dataset)
        if head is None or _space_withdrawn_head(tx, job.dataset):
            return None
        now = v2_versions.database_now(tx)
        reason = dataset_stale_reason(tx, head, serving=serving, now=now)
        if reason is not StaleReason.SCOPE_UNSETTLED:
            return None
        return _keep(tx, job=job, head=head, serving=serving)


def _keep(
    tx: Transaction, *, job: Job, head: v2_versions.Head, serving: ServingRelease | None
) -> Published | None:
    """Record that `head` was kept and complete the fenced `job` with its version, or `None`
    when a block refuses the build (`blocked_build_problem`), whose problem the job then fails
    with, or when route 8 cannot serve that version, since it has expired or was withdrawn. The
    caller holds the retention lock, so no takedown commits meanwhile, and the dataset row.
    `Published.stale` compares source revisions only under a `serving` release."""
    if blocked_build_problem(tx, job.dataset, read_at=job.claimed_at) is not None:
        return None
    version_id = head.dataset.latest_version
    version = None if version_id is None else v2_versions.get_version(tx, version_id)
    if version is None or v2_versions.get_withdrawal(tx, version.version_id) is not None:
        return None
    now = v2_versions.database_now(tx)
    if version.expires_at is not None and version.expires_at <= now:
        return None
    v2_versions.keep_head(tx, dataset_id=job.dataset)
    succeeded = complete_job(
        tx, job_id=job.id, attempt=job.attempt_count, version_id=version.version_id
    )
    # The fence locked the row at this attempt, so the completion cannot miss.
    assert succeeded is not None
    return Published(
        version_id=version.version_id,
        inserted=False,
        refreshed=False,
        latest=True,
        stale=_head_stale(tx, head, serving=serving, now=now),
        job=succeeded,
        kept=True,
        head_age=None if head.dataset.head_read_at is None else now - head.dataset.head_read_at,
    )


def _withdrawn(
    tx: Transaction, *, built: BuiltVersion, keepable: Sequence[str]
) -> tuple[Mapping[str, object] | None, v2_versions.Withdrawal | None]:
    """The problem of the block on the dataset, else of the version's withdrawal or an
    input's, or `None` when nothing refuses it, and the version's own withdrawal, which a
    `latest` build observes (`_refuse`). Both are read after locking the version row, those of
    the inputs and those of `keepable`. A withdrawal of the version that this build may end refuses
    nothing by itself."""
    input_ids = sorted({*built.inputs.values(), *built.uncut_versions})
    # A component can settle or release the output and its inputs in one transaction.
    # Lock them in the same order before writing the output's version row.
    v2_versions.lock_versions(tx, [built.version_id, *input_ids, *keepable])
    own = v2_versions.get_withdrawal(tx, built.version_id)
    trace = cast("Mapping[str, object] | None", (built.manifest or {}).get("trace"))
    blocked = blocked_build_problem(
        tx,
        built.dataset_id,
        read_at=built.read_at,
        sources=None if trace is None else source_refs_of(trace),
    )
    if blocked is not None:
        return blocked, own
    if own is not None and not takedown_causes.may_end(tx, built.version_id, built.build):
        return job_withdrawal_problem(tx, own, subject=built.version_id), own
    withdrawal = next(
        iter(v2_versions.withdrawals_of(tx, sorted(built.inputs.values()))), None
    ) or takedown_causes.uncut_withdrawal(tx, built.uncut_versions, read_at=built.read_at)
    if withdrawal is None:
        return None, None
    return job_withdrawal_problem(tx, withdrawal, subject=f"input {withdrawal.version_id}"), None


def blocked_build_problem(
    tx: Transaction,
    dataset_id: str,
    *,
    read_at: datetime | None,
    sources: Collection[str] | None = None,
) -> Mapping[str, object] | None:
    """The `410 version_withdrawn` a build of `dataset_id` that began reading at `read_at`
    fails with while a block refuses it (`dataset_ids.build_block`), or `None`. `sources` are the
    datasets the build read, where it has read them. It names
    the version taken down, and never a replacement: a client reads `version_replaced` from a
    build as a period the source dropped."""
    block = build_block(tx, dataset_id, read_at=read_at, sources=sources)
    if block is None:
        return None
    return {
        "status": 410,
        "code": "version_withdrawn",
        "action": "stop",
        "detail": f"Version {block.version_id} was withdrawn.",
    }


def job_withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, subject: str
) -> Mapping[str, object]:
    """The `410` a job of a withdrawn version fails with: a build (`publish_version`), a file
    job (`later_files`) and a file job takedown ends (`takedown.take_down`). A replaced
    version's `next` reads the replacing version (route 10) under the replacement's
    dataset, read from its row while it is readable (`v2_versions.readable_replacement`), as
    route 10's `410` does."""
    if withdrawal.replaced_by is None:
        return {
            "status": 410,
            "code": "version_withdrawn",
            "action": "stop",
            "detail": f"Version {subject} was withdrawn.",
        }
    problem: dict[str, object] = {
        "status": 410,
        "code": "version_replaced",
        "action": "fix",
        "detail": f"Version {subject} was replaced by {withdrawal.replaced_by}.",
    }
    replacement = v2_versions.readable_replacement(tx, withdrawal.replaced_by)
    if replacement is not None:
        problem["next"] = [
            {
                "method": "GET",
                "href": f"/v2/datasets/{replacement.dataset_id}/versions/{replacement.version_id}",
            }
        ]
    return problem


def _write_version(
    tx: Transaction,
    *,
    job: Job,
    built: BuiltVersion,
    now: datetime,
    copied: bool,
    lost: Mapping[FileFormat, RecordedFile] | None,
) -> _Written | v2_versions.Withdrawal:
    """Insert the version row, rewrite an expired one, complete an unexpired one no release
    built, or repair an unexpired one that still records `lost`. A withdrawal that `_withdrawn` let
    pass ends first, and an unexpired row then takes the build whole. Returns what it did, or the
    version's withdrawal when a takedown committed while this waited on the row lock. A
    refresh or a repair fails the version's live file jobs in the same transaction.

    Each of the four writes stores the build's description. A rewrite with none leaves the one the
    row has, since the equal `cv_` proves equal rows, but a version issued again after its
    withdrawal keeps nothing stored before it. A row that stays as it was takes the build's
    description where it has none, which counts as no write.

    Raises:
        _PinnedCopyNeeded: The row to repair is kept and `copied` is false.
    """
    issued_again = False
    if v2_versions.get_withdrawal(tx, built.version_id) is not None:
        issued_again = takedown_causes.end(tx, built.version_id, read_at=built.read_at, job=job.id)
        # Another build of the version can have ended it first.
        left = None if issued_again else v2_versions.get_withdrawal(tx, built.version_id)
        if left is not None:
            return left
    facts = built.facts
    if built.inputs_built_at:
        dates = v2_versions.oldest_built_at(tx, built.inputs_built_at).values()
        if None not in dates:
            data_built_at = min(date for date in dates if date is not None)
            facts = {**facts, v2_versions.DATA_BUILT_AT: data_built_at.isoformat()}
    version = v2_versions.Version(
        version_id=built.version_id,
        dataset_id=built.dataset_id,
        built_at=now,
        read_at=built.read_at,
        release=built.release,
        release_read_at=built.release_read_at,
        facts=facts,
        files=built.files,
        window_end=built.window_end,
        resolved_periods=built.resolved_periods,
        inputs=built.inputs,
        manifest=built.manifest,
        expires_at=_working_expiry(tx, built=built, now=now),
    )
    description = None if built.description is None else built.description.document()
    if v2_versions.insert_version(tx, version):
        if description is not None:
            v2_versions.put_description(tx, built.version_id, description)
        return _Written(inserted=True)
    row, withdrawal = v2_versions.lock_version(tx, built.version_id)
    if withdrawal is not None:
        return withdrawal
    if row is None:
        return _Written()
    unexpired = row.expires_at is None or row.expires_at > now
    if unexpired and (issued_again or (lost is not None and row.files == lost)):
        if row.kept_at is not None and not copied:
            raise _PinnedCopyNeeded
        written = _Written(repaired=v2_versions.replace_build(tx, version, expected=row.files))
        # The old files of a version issued again are tombstones.
        if written.repaired and row.kept_at is not None and not issued_again:
            log_orphaned_pinned(row, kept=built.files)
    elif unexpired and row.release is None:
        written = _Written(completed=v2_versions.complete_unbuilt_version(tx, version))
    else:
        written = _Written(refreshed=v2_versions.refresh_expired_version(tx, version))
    if written.files_written:
        fail_live_file_jobs(tx, version_id=built.version_id, problem=FILES_REPLACED)
    if not any(written):
        _state_figure_cautions(tx, row, facts=facts, periods=built.resolved_periods)
        _state_written_amounts(tx, row, facts=facts)
        if description is not None:
            v2_versions.fill_description(tx, built.version_id, description)
    elif description is not None or issued_again:
        v2_versions.put_description(tx, built.version_id, description)
    return written


def _state_written_amounts(
    tx: Transaction, row: v2_versions.Version, *, facts: Mapping[str, object]
) -> None:
    """State on the locked `row`, which keeps its own facts, what a build's `facts` say its
    computed variables are amounts in (`price_basis.WRITTEN_AMOUNTS`), where it says nothing or
    something else. The rows are the same, so what the build found holds of them."""
    now = facts.get(WRITTEN_AMOUNTS)
    if now is not None and now != row.facts.get(WRITTEN_AMOUNTS):
        v2_versions.state_facts(tx, row.version_id, {WRITTEN_AMOUNTS: now})


def _state_figure_cautions(
    tx: Transaction,
    row: v2_versions.Version,
    *,
    facts: Mapping[str, object],
    periods: Mapping[str, object] | None,
) -> None:
    """State on the locked `row`, which keeps its own facts, the warnings of a build's `facts` that its
    figures are not in the unit asked for (`other_amounts.other_amounts_caution`), not their
    publisher's (`wrong_figures.FIGURES_DIFFER`), or of an older year than some of its places have
    (`named_members.newer_year_warning`), in place of those it has, which go where the build gives
    none. The build's resolved `periods`, from which a rebuild states that year again, go with them."""
    stated = cast("list[Mapping[str, object]]", row.facts.get("warnings") or [])
    built = cast("list[Mapping[str, object]]", facts.get("warnings") or [])
    now = list(filter(_of_figures, built))
    before = list(filter(_of_figures, stated))
    if now != before and not row.inputs:
        others = [each for each in stated if each not in before]
        v2_versions.state_facts(tx, row.version_id, {"warnings": [*others, *now]})
        if periods is not None:
            v2_versions.state_periods(tx, row.version_id, periods)


def _of_figures(warning: Mapping[str, object]) -> bool:
    """Whether a build of the same rows can give `warning` anew, in other words or not at all."""
    params = cast("Mapping[str, object]", warning.get("params") or {})
    return (
        warning["code"] in UNIT_NOT_AS_STATED_CODES | {FIGURES_DIFFER} or "newer_period" in params
    )


def _working_expiry(tx: Transaction, *, built: BuiltVersion, now: datetime) -> datetime:
    """`VERSION_LIFETIME` after `now`, capped at `WORKING_OBJECT_LIFETIME` after the earliest
    working-tier registration of the names `built.files` records.

    Raises:
        UnregisteredFiles: A name has no working-tier registration, so no expiry the bucket
            honours can be given.
    """
    names = sorted({recorded.object_name for recorded in built.files.values()})
    registered = write_grants.earliest_registration(tx, built.version_id, "working", names)
    if registered is None:
        rows = tx.fetch_all(
            "SELECT object_name FROM datasets.version_write "
            "WHERE version_id = %s AND tier = 'working' AND object_name = ANY (%s::text[])",
            (built.version_id, names),
        )
        found = {row["object_name"] for row in rows}
        missing = [name for name in names if name not in found]
        logger.error(
            "publishing %s refused: no working-tier registration of %s",
            built.version_id,
            ", ".join(missing),
        )
        raise UnregisteredFiles(built.version_id, missing)
    return min(now + VERSION_LIFETIME, registered + WORKING_OBJECT_LIFETIME)


def log_orphaned_pinned(
    row: v2_versions.Version, *, kept: Mapping[FileFormat, RecordedFile]
) -> None:
    """Log at ERROR each object of the repaired kept `row` the pinned bucket may still store
    under a name its new `files` do not record. Nothing deletes them."""
    names = {recorded.object_name for recorded in kept.values()}
    for recorded in row.files.values():
        if recorded.object_name not in names:
            logger.error(
                "the repair of kept version %s leaves %s in the pinned bucket with no row naming it",
                row.version_id,
                recorded.object_name,
            )


def _head_stale(
    tx: Transaction,
    head: v2_versions.Head,
    *,
    serving: ServingRelease | None,
    now: datetime,
) -> bool:
    """Whether `head` is stale (`staleness.dataset_stale_reason`), judged on the source
    revisions its observation read (`Head.sources`), or for a derived head on its recorded
    inputs."""
    reason = dataset_stale_reason(tx, head, serving=serving, now=now)
    return reason is not None


__all__ = [
    "VERSION_LIFETIME",
    "WORKING_OBJECT_LIFETIME",
    "BuiltVersion",
    "DatasetNotRegistered",
    "Publication",
    "Published",
    "Refused",
    "Superseded",
    "UnregisteredFiles",
    "began_reading_at",
    "blocked_build_problem",
    "fenced_withdrawal",
    "job_withdrawal_problem",
    "keep_after_failure",
    "log_orphaned_pinned",
    "publish_version",
    "refuse_withdrawn",
]
