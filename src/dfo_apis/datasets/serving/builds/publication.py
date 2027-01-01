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
   the `cv_` it builds read the sources as they stand and found the withdrawn bytes. It
   therefore observes the head as step 6 does when the `cv_` has a row in the dataset. When
   the head moved, this counts as the dataset's check: `checked_at` becomes the build's
   `read_at` and the stale mark is cleared when it was set at or before it. So a takedown's
   stale mark costs one build and route 8 then answers the `410` without building again. A
   newer head, a `cv_` whose row is gone, or a withdrawal the `cv_` inherits from an input
   (`Withdrawal.inherited_from`), leaves the head, `checked_at` and the stale mark, since an
   inherited refusal says nothing about the sources the build read. When the head's own version
   is withdrawn and no block refuses its builds, the head is then recorded as kept
   (`_space_withdrawn_head`), so the next build is due a window later
   (`staleness.judge`). A build registers the
   names it writes before it uploads anything (`write_grants.register`), which refuses a
   withdrawn `cv_` or input, and is refused here the same way (`refuse_withdrawn`), so that
   build writes no objects. This check stays for a takedown that commits in between.
   The block a takedown puts on the dataset (`dataset_ids.build_block`) refuses a build
   whose `cv_` is not withdrawn too, when the dataset, one it is derived from, or one that reads
   the same content under another id is blocked, or was until after the build's `read_at`.
   Takedown writes the block under the retention lock held exclusive, so a build that began
   before a takedown publishes before it or not at all.
   Such a refusal observes nothing: the head, `checked_at` and the stale mark stay. Under a
   block every refusal here is `410 version_withdrawn`, for a replaced version too
   (`admission.build_refusal`, the rule of this whole step).
   A withdrawn `cv_` whose every cause a lift freed does not refuse a build that began reading
   after the lift and knows what its rows were made from, or whose `cv_` the lift named
   (`takedown_causes.may_end`). Its inputs, and the ids of the rows it was cut from
   (`BuiltVersion.uncut_versions`) while no lift named them, still do. A lift that names an uncut id
   frees the cut with it (`takedown_causes.uncut_withdrawal`). Step 4 then ends the withdrawal in this transaction.
   A build also compares its source rows with those that an operator named
   (`withheld.refused_rows`) and is refused here when it read one, with the `410` of the version
   taken down (`refuse_withdrawn`), also where its own `cv_` is withdrawn. One named since then refuses a build of the same variable
   (`withheld_rows.set_since`). A `latest` build that compared its rows completes its job with the
   dataset's latest version, where only newer data are due (`_keep_where_right`) and that version
   has no named row itself (`sound_head`), and the next build is due a window later. Any other fails
   its job, and the head and its times stay. A calculation always does: a head that has no named row
   was made from other versions of its inputs, so more than newer data are due. The failed job keeps
   what the build had read, so that the requests that follow do not read it again while the rows are
   in force (`refused_reads.standing_refusal`).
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
   `expires_at` and `hold` rows (`v2_versions.replace_build`). So does an unexpired row whose build
   knew the rows by other amounts or variables, since the files name the units by those
   (`stored_facts.bound_facts`). The equal `cv_` proves equal rows, so
   the file digests may differ. A kept row reads its files from the pinned bucket, so this build's
   files are copied there first (`copy_to_pinned`). A transaction that finds such a row before they
   are copied rolls back, copies them and runs again. The pinned copies are registered first
   (`write_grants.register`), and a registration or a copy refused for a withdrawal leaves the
   refusal to the transaction that follows. Any other unexpired row keeps its files, and takes what
   this build states of the rows (`v2_versions.restate`) and a description where it lacks one
   (`v2_versions.fill_description`). So publishing
   is idempotent on the `cv_`. A refresh and a repair fail the version's live file jobs, which read
   the replaced CSV, with `jobs.FILES_REPLACED` in the same transaction
   (`jobs.fail_live_file_jobs`), so a running attempt records nothing and step 8 inserts fresh ones.
   An existing row is locked before the rewrite, and the lock returns its withdrawal
   (`v2_versions.lock_version`), so a takedown that committed while publication waited on the lock
   refuses the version as step 2 does. A row that stays as it was takes what the build states of its
   figures (`v2_versions.restate`): the warnings, the digests of the cautions of its inputs that
   they were taken from, how the check of its amounts ended, with the time where it was left open,
   and the periods it resolved. The cautions that the inputs pass on are stated without those that
   say what one of the row's own does (`repeated_cautions`). Its rows,
   its files and the facts the files rest on stay. A build whose own check failed does not state it
   over a check that was settled (`_leaves_settled`), and a repair of the files keeps the settled
   one too. Either way its cautions of figures listed as wrong are stated, and so are those that its
   inputs pass on where they state others than the row was made with (`_settled_with`). A
   build that took the countries with data does not complete a row that no release built. A version
   issued again takes this build whole: its withdrawal moves to the history (`takedown_causes.end`),
   and an unexpired row, whose files are tombstones and whose facts lost their figures, is replaced
   as one with a lost object is.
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
   a mark: its head is judged by its recorded inputs (`staleness.dataset_stale_reason`). When a
   version
   of the dataset has a live `hold` row of kind `share` (`v2_versions.has_live_share_holds`),
   a pass job to the new head follows (`jobs.insert_pass_job`). The pass job's live row of
   that key, if any, starts again from the first `hold` row, since the slots behind its cursor
   may have moved to another head meanwhile. The caller dispatches it after the commit
   (`Published.pass_job`).
8. The file jobs, when this publication wrote the files of the version row, one it inserted,
   refreshed or repaired: one `pending` row per prepared file, xlsx and bundle
   (`jobs.insert_file_jobs`), which the caller dispatches after the commit (`Published.file_jobs`).
   Route 8 lists those files as `pending` until the worker records them in `files`. A crash between
   the commit and the dispatch leaves the rows for the `recover` task (`dispatch.recover_jobs`).
9. The job, `succeeded` with the `cv_` as its result (`jobs.complete_job`).

A `latest` build that took the countries with data because a read of the full list of places
timed out or failed (`BuiltVersion.scope_unsettled`) does not replace a head that has the full
list and that route 8 can serve. After the withdrawal check it writes no version, records that
the head was kept (`v2_versions.keep_head`) and completes the job with the head's version, so
its files are orphans. A build that raises while it repairs a head at such a scope, or because a
source is down while newer data are due, keeps that head the same way (`keep_after_failure`), and one that raises over a withdrawn head fails its
job and records the head as kept. No build of the dataset is then due for
`staleness.SCOPE_RETRY` (`staleness.judge`), and the head stays as stale as the
staleness rule finds it. Neither records anything for a blocked dataset: its build fails with
the block's problem, and route 8 serves the stored version all the same.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import NamedTuple, cast

from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.serving.builds.admission import (
    BuildRefusal,
    build_refusal,
    job_withdrawal_problem,
    rows_refusal,
)
from dfo_apis.datasets.serving.builds.expiry import WORKING_LIFECYCLE_AGE
from dfo_apis.datasets.serving.builds.refused_reads import RefusedRead
from dfo_apis.datasets.serving.builds.repeated_cautions import beside_own, without_repeats
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    VersionReads,
    dataset_stale_reason,
    held_by_one_under,
    lacks_only_newer_data,
    release_moved,
    restating_reason,
    serves_excluded_head,
    tried_under,
)
from dfo_apis.datasets.serving.builds.wrong_figures import FIGURES_DIFFER
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck, tried_again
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
from dfo_apis.datasets.versions.storage.withheld_inputs import bases_under, stored_row
from dfo_apis.stores.artifacts.named import NamedCopies, NamedReads, ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    component_live,
    takedown_causes,
    v2_versions,
    withheld_rows,
    write_grants,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.stored_facts import FindingKind, Statement, bound_facts
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, VersionSource
from dfo_apis.stores.database.withheld_rows import NOT_CHECKED, RowsChecked
from dfo_apis.stores.dataset_records.build_record import BuildRecord
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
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
    manifest facts the build described (`build_record.BuildRecord`), which
    Presentation's v1 doors load the version from, and sits outside the `cv_` and `facts`.
    `facts` state every caution that the inputs pass on, the repeated ones too, which publication
    leaves out (`repeated_cautions`).
    `description` is the record of how the version was made, which cards drawn from it are described
    from, and sits outside both too. It is `None` where none could be made.
    `scope_unsettled` says whether the build took the countries with data because a read of the
    full list of places timed out or failed (`Dependencies.scope_unsettled`). `uncut_versions` are
    the ids the rows had before a definition that leaves party totals out cut them, under the
    dataset that keeps them and under this one. A takedown behind `/api` withdraws the rows under
    the ids of their own dataset, which need not be the one that keeps the totals. The withdrawal
    of any refuses the build as an input's does, unless a lift named that id. `cut` says whether
    the cut left a row out. `rows_checked` is what the build compared its rows with (`withheld`)."""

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
    rows_checked: RowsChecked = NOT_CHECKED

    @property
    def build(self) -> takedown_causes.Build:
        """What decides whether this build may issue a freed `cv_` again."""
        return takedown_causes.Build(
            read_at=self.read_at, knows_source=self.cut or bool(self.inputs)
        )


@dataclass(frozen=True)
class Published:
    """The version a job published. `inserted` says whether this publication wrote its row,
    `refreshed` whether it rewrote an expired row, `completed` whether it completed a row no release
    built, `repaired` whether it replaced the files of a row whose recorded object went missing,
    whose withdrawal it ended or whose facts of its rows differ (`stored_facts.bound_facts`), and
    `latest` whether the version is the dataset's latest afterwards. `file_jobs` are the version's
    live file jobs when this publication inserted, refreshed or repaired the row, for the caller to
    dispatch, and empty otherwise. `pass_job` is the pass job to the version when this publication
    moved the head of a dataset that live share slots keep a version of, for the caller to dispatch
    too, and `None` otherwise. `component_pass_job` is the independent pass over live component
    subscribers. `kept_because` says what the build did, as a log line states it, where that left the
    head in place. The version is then the head's, whose build began reading its sources `head_age`
    before."""

    version_id: str
    inserted: bool
    refreshed: bool
    latest: bool
    job: Job
    file_jobs: tuple[Job, ...] = ()
    pass_job: Job | None = None
    component_pass_job: Job | None = None
    completed: bool = False
    repaired: bool = False
    kept_because: str | None = None
    head_age: timedelta | None = None

    @property
    def kept(self) -> bool:
        return self.kept_because is not None


@dataclass(frozen=True)
class Refused:
    """The publication check refused the version, and the job failed with `problem`. `version_id`
    is `None` for a calculation refused before it was computed."""

    version_id: str | None
    problem: Mapping[str, object]


@dataclass(frozen=True)
class Superseded:
    """Another attempt owns the job, or the job left `running`, so the publication changed
    nothing. `version_id` is `Refused`'s."""

    version_id: str | None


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
        refusal = _refusal(
            tx, built=built, keepable=_keepable(tx, job=job, observation=observation)
        )
        if refusal is not None:
            return _refuse(
                tx,
                job=job,
                dataset_id=built.dataset_id,
                version_id=built.version_id,
                observation=observation,
                sources=built.sources,
                refusal=refusal,
            )
        identity_version = v2_versions.registered_identity_version(tx, built.dataset_id)
        if identity_version is None:
            raise DatasetNotRegistered(built.dataset_id)
        v2_versions.insert_dataset(
            tx, dataset_id=built.dataset_id, identity_version=identity_version
        )
        now = v2_versions.database_now(tx)
        kept = _keep_full_head(tx, job=job, observation=observation)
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
                refusal=BuildRefusal(
                    job_withdrawal_problem(tx, written, subject=built.version_id), written
                ),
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
            # A derived head is judged by its recorded inputs (`staleness`).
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
            # The wait for the next check of its amounts starts again (`VersionReads.waits`).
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
            job=succeeded,
            file_jobs=tuple(file_jobs),
            pass_job=pass_job,
            component_pass_job=component_pass_job,
            completed=written.completed,
            repaired=written.repaired,
        )


@dataclass(frozen=True)
class SoundHead:
    """The latest version of a dataset, which has none of the source rows that an operator named.
    `rows_checked` is what its rows were compared with, and `serving` the release of the build that
    compared them."""

    version_id: str
    rows_checked: RowsChecked
    serving: ServingRelease


def sound_head(
    store: DatasetStore,
    job: Job,
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
    serving: ServingRelease,
) -> SoundHead | None:
    """The latest version of `job`'s base dataset, for a `latest` build that named rows refuse. `None`
    where it is withdrawn or has a named row, and for any other build. A check that fails is logged
    and gives `None` too, so the build is refused as it would be. The rows are read outside the
    transaction."""
    if job.mode != "latest":
        return None
    try:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            head = _head_version(tx, job.dataset)
            if not head or v2_versions.get_withdrawal(tx, head[0]) is not None:
                return None
            named = withheld_rows.refusing(tx, read_at=None)
            bases = bases_under(tx, head)
        if any(stored_row(base, named, reads=reads, index=index) for base in bases):
            return None
    except Exception:
        logger.warning(
            "Datasets job %r: the stored version of %s could not be compared with the named rows, "
            "so it is not given again",
            job.id,
            job.dataset,
            exc_info=True,
        )
        return None
    checked = checked_rows(named, [base.variables for base in bases])
    return SoundHead(head[0], checked, serving)


def refuse_withdrawn(
    store: DatasetStore,
    *,
    job: Job,
    dataset_id: str,
    version_id: str | None,
    observation: v2_versions.Observation,
    sources: Sequence[VersionSource],
    inputs: Sequence[str] = (),
    read: RefusedRead | None = None,
    sound: SoundHead | None = None,
) -> Publication:
    """Refuse `version_id`, withdrawn itself or through one of `inputs`, or read from the source rows
    that an operator named (`RefusedRead.rows`), for the attempt of
    `job` that computed it under `observation`, reading `sources`, as `publish_version` would,
    before the build uploads its files. A withdrawal that another build ended since the caller read
    it is read from the history. The version rows are locked after the fence and
    before `_refuse` touches the dataset row, the order `publish_version` takes, since moving
    the head locks the version row it names through the foreign key. `version_id` is `None` for a
    calculation that named rows refuse before it is computed. `read` is what the build had
    read, which the failed job keeps. A build refused for named rows completes its job with `sound`,
    the head it can keep (`sound_head`). Only a block on the dataset answers before the rows: a
    withdrawal of `version_id` or of an input does not, so the refusal ends with the rows. A build at the countries fallback keeps a head that has the full list of places in
    place of refusing for a withdrawal."""
    rows = None if read is None else read.rows
    input_ids = sorted(set(inputs) - {version_id})
    own_ids = [] if version_id is None else [version_id]
    sound_ids = [] if sound is None else [sound.version_id]
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if sound is not None:
            # No takedown commits and no row is named while the head is kept.
            v2_versions.lock_retention(tx)
        if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
            return Superseded(version_id=version_id)
        keepable = _keepable(tx, job=job, observation=observation)
        v2_versions.lock_versions(tx, [*own_ids, *input_ids, *keepable, *sound_ids])
        if rows is not None:
            block = build_refusal(tx, dataset_id, read_at=observation.read_at)
            refusal = block or rows_refusal(rows)
        else:
            refusal = build_refusal(
                tx,
                dataset_id,
                version_id=version_id,
                inputs=input_ids,
                read_at=observation.read_at,
                rows_sha256=None if read is None else read.rows_sha256,
            ) or _ended_refusal(tx, own_ids, input_ids)
        return _refuse(
            tx,
            job=job,
            dataset_id=dataset_id,
            version_id=version_id,
            observation=observation,
            sources=sources,
            refusal=refusal,
            read=read,
            sound=sound,
        )


def _ended_refusal(
    tx: Transaction, own_ids: Sequence[str], input_ids: Sequence[str]
) -> BuildRefusal:
    """The refusal by the last withdrawal of the version in `own_ids`, else of the first of
    `input_ids`, that another build ended since the caller met it."""
    for each in (*own_ids, *input_ids):
        if (ended := takedown_causes.last_withdrawal(tx, each)) is not None:
            subject = each if each in own_ids else f"input {each}"
            return BuildRefusal(job_withdrawal_problem(tx, ended, subject=subject))
    raise AssertionError(f"none of {[*own_ids, *input_ids]} was withdrawn")


def _refuse(
    tx: Transaction,
    *,
    job: Job,
    dataset_id: str,
    version_id: str | None,
    observation: v2_versions.Observation,
    sources: Sequence[VersionSource],
    refusal: BuildRefusal,
    read: RefusedRead | None = None,
    sound: SoundHead | None = None,
) -> Refused | Published:
    """Fail the job with the problem of `refusal`. A `latest` build refused for the `cv_`'s own
    withdrawal observes the head, and counts as the dataset's check when the head moved
    (`observe_head` sets `checked_at`), as the module docstring's step 2 describes. A
    withdrawal the `cv_` inherits from an input, or one of an input, observes nothing. The head
    can only name a version row of its dataset, so a `cv_` with no such row observes
    nothing. A `latest` build that observed nothing over a withdrawn head starts that head's
    window (`_space_withdrawn_head`). One refused for source rows starts none, since a lift ends its
    refusal: the failed job keeps `read`, which answers for the build meanwhile
    (`refused_reads.standing_refusal`). A build that keeps the head (`_keep_full_head`, or
    `_keep_sound_head` for source rows) refuses nothing."""
    if refusal.rows:
        kept = None if sound is None else _keep_sound_head(tx, job=job, sound=sound)
    else:
        kept = _keep_full_head(tx, job=job, observation=observation)
    if kept is not None:
        return kept
    own = refusal.own
    observed = False
    if (
        version_id is not None
        and own is not None
        and own.inherited_from is None
        and job.mode == "latest"
    ):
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
    if job.mode == "latest" and not observed and not refusal.rows:
        v2_versions.lock_dataset(tx, dataset_id)
        _space_withdrawn_head(tx, dataset_id)
    fail_job(
        tx,
        job_id=job.id,
        attempt=job.attempt_count,
        problem=refusal.problem,
        refused=None if read is None else read.document,
    )
    return Refused(version_id=version_id, problem=refusal.problem)


def _space_withdrawn_head(tx: Transaction, dataset_id: str) -> bool:
    """Whether the latest version of `dataset_id` is withdrawn, so route 8 cannot serve it. Such
    a head is recorded as kept after a build that did not move it, unless a block refuses its
    builds, so the next one is due a window later (`staleness.judge`). The caller
    holds the dataset row."""
    if not any(
        v2_versions.get_withdrawal(tx, version_id) is not None
        for version_id in _head_version(tx, dataset_id)
    ):
        return False
    if build_refusal(tx, dataset_id) is None:
        v2_versions.keep_head(tx, dataset_id=dataset_id)
    return True


def _keepable(
    tx: Transaction, *, job: Job, observation: v2_versions.Observation
) -> tuple[str, ...]:
    """The head version `_keep_full_head` can complete `job` with, or the version a rebuild was to
    give again, whose row the end of the job can write (`amounts_check.record_unmade_check`).

    The caller locks it with its other version rows: the job names the head version through a
    foreign key, and every transaction locks version rows in id order, before the dataset row."""
    if job.mode.startswith(REBUILD_MODE_PREFIX):
        return (job.mode.removeprefix(REBUILD_MODE_PREFIX),)
    if job.mode != "latest" or not observation.scope_unsettled:
        return ()
    return _head_version(tx, job.dataset)


def _head_version(tx: Transaction, dataset_id: str) -> tuple[str, ...]:
    dataset = v2_versions.get_dataset(tx, dataset_id)
    return () if dataset is None or dataset.latest_version is None else (dataset.latest_version,)


def _keep_full_head(
    tx: Transaction, *, job: Job, observation: v2_versions.Observation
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
    return _keep(tx, job=job, head=head, because="could not read the full list of places")


def _keep_sound_head(tx: Transaction, *, job: Job, sound: SoundHead) -> Published | None:
    """Keep the head of `job`'s dataset and complete the job with its version, where that is still
    `sound`'s, no row it can have was named since, and only newer data are due
    (`_keep_where_right`). `None` when the job fails with the refusal of its rows."""
    v2_versions.lock_dataset(tx, job.dataset)
    head = v2_versions.get_head(tx, job.dataset)
    if (
        head is None
        or head.dataset.latest_version != sound.version_id
        or withheld_rows.set_since(tx, sound.rows_checked, read_at=None) is not None
    ):
        return None
    return _keep_where_right(
        tx,
        job=job,
        head=head,
        serving=sound.serving,
        newer_unread=True,
        because="read a row that an operator named",
    )


def keep_after_failure(
    store: DatasetStore, *, job: Job, serving: ServingRelease | None, source_down: bool
) -> Published | None:
    """Keep the head of `job`'s dataset and complete the job with its version, after the build
    raised, where `_keep_where_right` allows it under `serving`. Newer data are unread where the build
    raised for a `source_down`. `None` when the job fails as any other does: a rebuild of a named
    version, a head that may not be kept, or a job another attempt owns. A withdrawn head is recorded as kept before its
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
        return _keep_where_right(
            tx, job=job, head=head, serving=serving, newer_unread=source_down, because="failed"
        )


def _keep_where_right(
    tx: Transaction,
    *,
    job: Job,
    head: v2_versions.Head,
    serving: ServingRelease | None,
    newer_unread: bool,
    because: str,
) -> Published | None:
    """Keep `head` after a build that gave no version (`_keep`), where the head's figures are right
    all the same: it is stale only because its own build took the countries for the full list of
    places (`StaleReason.SCOPE_UNSETTLED`), or, where the build left newer data unread
    (`newer_unread`), only because those are due (`staleness.lacks_only_newer_data`). `None` for a
    head stale for another reason, such as a stale mark or earlier build rules."""
    now = v2_versions.database_now(tx)
    reason = dataset_stale_reason(tx, head, serving=serving, now=now)
    if reason is not StaleReason.SCOPE_UNSETTLED and not (
        newer_unread and lacks_only_newer_data(tx, head, serving=serving, now=now)
    ):
        return None
    return _keep(tx, job=job, head=head, because=because)


def _keep(tx: Transaction, *, job: Job, head: v2_versions.Head, because: str) -> Published | None:
    """Record that `head` was kept and complete the fenced `job` with its version, or `None`
    when a block refuses the build, whose problem the job then fails with, or when route 8
    cannot serve that version, since it has expired or was withdrawn. `because` is
    `Published.kept_because`. The caller holds the
    retention lock, so no takedown commits meanwhile, and the dataset row."""
    version_id = head.dataset.latest_version
    version = None if version_id is None else v2_versions.get_version(tx, version_id)
    if version is None or build_refusal(
        tx, job.dataset, version_id=version_id, read_at=job.claimed_at
    ):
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
        job=succeeded,
        kept_because=because,
        head_age=None if head.dataset.head_read_at is None else now - head.dataset.head_read_at,
    )


def _refusal(
    tx: Transaction, *, built: BuiltVersion, keepable: Sequence[str]
) -> BuildRefusal | None:
    """Why `built` may not be published (`admission.build_refusal`, then source rows that an
    operator named since the build compared its own, `withheld_rows.set_since`), read after locking
    the version row, those of the inputs and those of `keepable`."""
    input_ids = sorted({*built.inputs.values(), *built.uncut_versions})
    # A component can settle or release the output and its inputs in one transaction.
    # Lock them in the same order before writing the output's version row.
    v2_versions.lock_versions(tx, [built.version_id, *input_ids, *keepable])
    trace = BuildRecord(built.manifest or {}).trace
    refusal = build_refusal(
        tx,
        built.dataset_id,
        version_id=built.version_id,
        inputs=built.inputs.values(),
        uncut=built.uncut_versions,
        read_at=built.read_at,
        build=built.build,
        sources=None if trace is None else source_refs_of(trace),
        rows_sha256=cast("str | None", built.facts.get("rows_sha256")),
    )
    if refusal is not None:
        return refusal
    since = withheld_rows.set_since(tx, built.rows_checked, read_at=built.read_at)
    return None if since is None else rows_refusal(since)


def _write_version(
    tx: Transaction,
    *,
    job: Job,
    built: BuiltVersion,
    now: datetime,
    copied: bool,
    lost: Mapping[FileFormat, RecordedFile] | None,
) -> _Written | v2_versions.Withdrawal:
    """Insert the version row, rewrite an expired one, complete an unexpired one no release built,
    or repair an unexpired one that still records `lost` or knows its rows by other facts
    (`stored_facts.bound_facts`). A withdrawal whose every cause a lift freed ends first
    (`takedown_causes.end`), and an unexpired row then takes the build whole. Returns what it did,
    or the version's withdrawal when a takedown committed while this waited on the row lock. A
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
    facts = without_repeats(built.facts)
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
    renamed = row.release is not None and bound_facts(row.facts) != bound_facts(facts)
    if unexpired and (issued_again or renamed or (lost is not None and row.files == lost)):
        if row.kept_at is not None and not copied:
            raise _PinnedCopyNeeded
        if not issued_again and _leaves_settled(built, row):
            version = replace(
                version,
                facts=_settled_with(row.facts, built.facts, at=now).over(facts),
                resolved_periods=row.resolved_periods or built.resolved_periods,
            )
        written = _Written(repaired=v2_versions.replace_build(tx, version, expected=row.files))
        # The old files of a version issued again are tombstones.
        if written.repaired and row.kept_at is not None and not issued_again:
            log_orphaned_pinned(row, kept=built.files)
    elif unexpired and row.release is None and not built.scope_unsettled:
        written = _Written(completed=v2_versions.complete_unbuilt_version(tx, version))
    else:
        written = _Written(refreshed=v2_versions.refresh_expired_version(tx, version))
    if written.files_written:
        fail_live_file_jobs(tx, version_id=built.version_id, problem=FILES_REPLACED)
    if not any(written):
        if _leaves_settled(built, row):
            v2_versions.restate(tx, row, _settled_with(row.facts, built.facts, at=now))
        else:
            statement, check = Statement.of(facts), AmountsCheck.of(facts)
            if check.tries:
                # The row keeps its `built_at`, from which the next check would count its wait.
                statement = replace(statement, check=replace(check, tried_at=now).stated)
            v2_versions.restate(tx, row, statement, periods=built.resolved_periods)
        if description is not None:
            v2_versions.fill_description(tx, built.version_id, description)
    elif description is not None or issued_again:
        v2_versions.put_description(tx, built.version_id, description)
    return written


def finish_as_stored(
    store: DatasetStore,
    *,
    job: Job,
    version_id: str,
    rows_checked: RowsChecked,
    read_at: datetime,
) -> Publication | None:
    """Complete `job`, the rebuild of the stored calculation `version_id` whose inputs were taken,
    with the row as it stands, where a version under it holds it (`staleness.held_by_one_under`).
    `None` where the version is to be computed: that does not hold, the row is gone, has expired or
    is one no release built, or the version is withdrawn or refused, also for a row that an operator
    named since the caller, which began reading at `read_at`, compared those under it
    (`rows_checked`, `withheld_rows.set_since`). The caller checks that no file of it is missing
    (`keeping.lost_files`).

    Where a rebuild of a version under it failed since `job` was queued, this one counts as a try of
    the cautions too (`amounts_check`), and waits before the next. So does one that leaves the
    version due: the rebuild of the version under it was answered by an earlier failure."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        v2_versions.lock_retention(tx)
        if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
            return Superseded(version_id=version_id)
        row, withdrawal = v2_versions.lock_version(tx, version_id)
        now = v2_versions.database_now(tx)
        if row is None or withdrawal is not None:
            return None
        if row.release is None or (row.expires_at is not None and row.expires_at <= now):
            return None
        versions = VersionReads(tx, (row,))
        if not held_by_one_under(row, versions=versions):
            return None
        inputs = row.inputs.values()
        if build_refusal(
            tx, job.dataset, version_id=version_id, inputs=inputs, read_at=job.claimed_at
        ):
            return None
        if withheld_rows.set_since(tx, rows_checked, read_at=read_at) is not None:
            return None
        still_due = restating_reason(row, versions=versions, now=now) is not None
        if still_due or tried_under(row, versions=versions, since=job.created_at):
            statement = Statement.of(row.facts)
            tried = tried_again(statement.cautions_tried, at=now, began=job.created_at)
            v2_versions.restate(tx, row, replace(statement, cautions_tried=tried))
        head = versions.head(row.dataset_id)
        succeeded = complete_job(
            tx, job_id=job.id, attempt=job.attempt_count, version_id=version_id
        )
        # The fence locked the row at this attempt, so the completion cannot miss.
        assert succeeded is not None
        return Published(
            version_id=version_id,
            inserted=False,
            refreshed=False,
            latest=head is not None and head.dataset.latest_version == version_id,
            job=succeeded,
        )


def _leaves_settled(built: BuiltVersion, row: v2_versions.Version) -> bool:
    """Whether what `built` states of the rows that `row` has is left out: it took the countries
    with data for the full list of places, or it left open the check of its amounts that `row` has
    settled under the same rules."""
    before, now = AmountsCheck.of(row.facts), AmountsCheck.of(built.facts)
    return built.scope_unsettled or (
        before.rules == now.rules and now.tries > 0 and not before.tries
    )


def _settled_with(
    stored: Mapping[str, object], built: Mapping[str, object], *, at: datetime
) -> Statement:
    """What the `stored` facts state, with the `rules` of the `built` ones and their cautions of
    figures listed as wrong, which come from the declared list that a build that left the rest open
    read too. The members of one year, and the cautions of them, are those of the `built` facts
    where they know them, or where the stored ones say nothing of them.

    Where the inputs state other cautions than the stored version was made with, those that the
    build passed on take the place of the stored ones, but for those that say what one of the
    version's own cautions here does. `built` has each of them, but for those that the check of the
    calculation itself covers. The build can repeat one that
    its open check would have ruled out, so no digest is recorded, and the version counts a try `at` the time, by
    which a later build corrects them (`amounts_check`)."""
    settled, now = Statement.of(stored), Statement.of(built)
    restated = settled.input_cautions != now.input_cautions
    known = any(value is not None for value in now.one_year_members.values())
    members = now if known or not settled.one_year_members else settled
    restated_kinds = {FIGURES_DIFFER} | (
        {FindingKind.ONE_YEAR_MEMBERS} if members is now else set()
    )
    own = [
        each
        for stated, again in ((settled, False), (now, True))
        for each in stated.cautions
        if not each.finding.passed_on and (each.finding.kind in restated_kinds) is again
    ]
    of_inputs = (now if restated else settled).cautions
    passed_on = [each for each in of_inputs if each.finding.passed_on]
    kept = replace(
        settled,
        cautions=[*own, *beside_own(passed_on, own)],
        rules=now.rules,
        one_year_members=members.one_year_members,
    )
    if not restated:
        return kept
    tried = tried_again(settled.cautions_tried, at=at)
    return replace(kept, input_cautions=None, cautions_tried=tried)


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
    """Log the pinned objects of the kept `row` that its new `files`, `kept`, do not name. They go
    with the version, as a takedown and an expiry each list its whole prefix."""
    left = {recorded.object_name for recorded in row.files.values()} - {
        recorded.object_name for recorded in kept.values()
    }
    if left:
        logger.info(
            "version %s has %d replaced objects in the pinned bucket: %s",
            row.version_id,
            len(left),
            ", ".join(sorted(left)),
        )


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
    "fenced_withdrawal",
    "finish_as_stored",
    "keep_after_failure",
    "log_orphaned_pinned",
    "publish_version",
    "refuse_withdrawn",
    "sound_head",
]
