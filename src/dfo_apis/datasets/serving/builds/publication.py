"""Publishing a built v2 version: one transaction on the dataset store.

The transaction takes the retention lock shared, so a takedown's closure commits wholly before or
after it. It then fences the job on the attempt, so a stale attempt changes nothing, and refuses
withdrawn, blocked or named rows before it writes. Version rows are locked in id order before the
dataset row. Publishing is idempotent on the `cv_`: equal ids prove equal rows, though file digests
may differ. The head moves only to a later observation, so a slow attempt that publishes late leaves
it.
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
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.stored_facts import FindingKind, Statement, bound_facts
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, VersionSource
from dfo_apis.stores.database.withheld_rows import NOT_CHECKED, RowsChecked
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex

logger = logging.getLogger(__name__)

VERSION_LIFETIME = timedelta(days=30)

WORKING_OBJECT_LIFETIME = WORKING_LIFECYCLE_AGE - timedelta(seconds=RUN_DEADLINE_SECONDS)
"""The bucket's lifecycle age less one run's deadline, the margin
`expiry.delete_orphaned_registrations` keeps past the same age.
"""


class UnregisteredFiles(RuntimeError):
    """A file name the build recorded has no working-tier registration, so the publication rolls
    back.
    """

    def __init__(self, version_id: str, names: Sequence[str]) -> None:
        super().__init__(
            f"version {version_id!r} records files with no working-tier registration: "
            + ", ".join(names)
        )
        self.version_id = version_id
        self.names = tuple(names)


@dataclass(frozen=True)
class BuiltVersion:
    """What a v2 build hands to publication.

    `manifest` and `description` sit outside the `cv_` and `facts`. `facts` state every caution the
    inputs pass on, repeated ones too, which publication leaves out. `inputs_built_at` is each
    input's `built_at` as the build read it. `uncut_versions` are the ids the rows had before a
    party-totals cut: a withdrawal of any refuses the build unless a lift named it.
    """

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
        return takedown_causes.Build(
            read_at=self.read_at, knows_source=self.cut or bool(self.inputs)
        )


@dataclass(frozen=True)
class Published:
    """The version a job published.

    `file_jobs`, `pass_job` and `component_pass_job` are for the caller to dispatch after the
    commit. `kept_because` says why the head was left in place, and then `head_age` is how long
    before that head's build began reading its sources.
    """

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
    version_id: str | None
    problem: Mapping[str, object]


@dataclass(frozen=True)
class Superseded:
    """Another attempt owns the job, or it left `running`, so nothing changed."""

    version_id: str | None


type Publication = Published | Refused | Superseded


class DatasetNotRegistered(RuntimeError):
    """The definition is not in `spec_registry`. A build starts only for a registered one, so this
    is an internal error.
    """

    def __init__(self, dataset_id: str) -> None:
        super().__init__(
            f"dataset {dataset_id!r} has no spec_registry row, so no v2 version of it can be "
            "published"
        )
        self.dataset_id = dataset_id


class _Written(NamedTuple):
    inserted: bool = False
    refreshed: bool = False
    completed: bool = False
    repaired: bool = False

    @property
    def files_written(self) -> bool:
        return self.inserted or self.refreshed or self.repaired


class _PinnedCopyNeeded(Exception):
    """A kept row needs repair and this build's files are not yet pinned."""


def publish_version(
    store: DatasetStore,
    *,
    job: Job,
    built: BuiltVersion,
    serving: ServingRelease | None,
    copies: NamedCopies | None = None,
    lost: Mapping[FileFormat, RecordedFile] | None = None,
) -> Publication:
    """Publish `built` for the attempt of `job`. `lost` is the files of the row in which the caller
    found an object missing.

    Raises:
        ValueError: the `cv_` has a kept row to repair and no `copies` were given.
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
    """When the attempt claimed `job`, by the database clock, which also stamps a lift. The two are
    compared, so this host's clock must not stand in.
    """
    if job.claimed_at is not None:
        return job.claimed_at
    with store.transaction() as tx:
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
    """Register `files` in the pinned tier and copy them there. A withdrawal stops the copying, and
    the caller must read it under its own locks before recording a file.

    Raises:
        ObjectNameTaken: a name is taken and nothing is withdrawn.
    """
    input_ids = sorted(set(inputs))
    with store.transaction() as tx:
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
    """The withdrawal behind an `ObjectNameTaken`, of `version_id` or of an input, as a takedown's
    tombstone takes names. One that `build` may end does not count.
    """
    with store.transaction() as tx:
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
    """One transaction of `publish_version`.

    Raises:
        _PinnedCopyNeeded: a kept row needs repair and `copied` is false, which rolls back.
    """
    with store.transaction() as tx:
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
            if component_live.has_subscribers(tx, built.dataset_id):
                component_pass_job = insert_pass_job(
                    tx, dataset=built.dataset_id, version_id=built.version_id, kind="component_pass"
                )
        head = v2_versions.get_head(tx, built.dataset_id)
        assert head is not None
        if (
            not observed
            and head.dataset.latest_version == built.version_id
            and AmountsCheck.of(built.facts).tries
        ):
            # The wait for the next check of its amounts starts again.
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
    """The latest version of a dataset, which has none of the source rows an operator named."""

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
    """The latest version a `latest` build refused for named rows can keep, else `None`. A failed
    check also gives `None`, so the build is refused. Rows are read outside the transaction.
    """
    if job.mode != "latest":
        return None
    try:
        with store.transaction() as tx:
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
    """Refuse a build as `publish_version` would, before it uploads its files. Version rows are
    locked after the fence and before the dataset row, as there.
    """
    rows = None if read is None else read.rows
    input_ids = sorted(set(inputs) - {version_id})
    own_ids = [] if version_id is None else [version_id]
    sound_ids = [] if sound is None else [sound.version_id]
    with store.transaction() as tx:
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
    """Fail the job with the problem of `refusal`.

    A `latest` build refused for the `cv_`'s withdrawal observes the head, so that a takedown's
    stale mark costs one build. An inherited withdrawal observes nothing, as it says nothing about
    the sources read.
    """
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
    """Whether the latest version is withdrawn, so route 8 cannot serve it and the next build must
    wait a window. The caller holds the dataset row.
    """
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
    """The version a job may be completed with. The caller must lock it with its other version rows,
    in id order and before the dataset row, as the job names it through a foreign key.
    """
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
    """Keep a head that has the full list of places when this build had to take the countries with
    data. `None` when the build publishes as usual.
    """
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
    """Keep the head after the build raised, where its figures are still right. `None` when the job
    fails as usual. A withdrawn head is recorded as kept first, so that a source that does not
    answer is asked once a window.
    """
    if job.mode != "latest":
        return None
    with store.transaction() as tx:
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
    """Keep `head` only where it is stale for unsettled scope alone, or for newer data alone that
    the build left unread.
    """
    now = v2_versions.database_now(tx)
    reason = dataset_stale_reason(tx, head, serving=serving, now=now)
    if reason is not StaleReason.SCOPE_UNSETTLED and not (
        newer_unread and lacks_only_newer_data(tx, head, serving=serving, now=now)
    ):
        return None
    return _keep(tx, job=job, head=head, because=because)


def _keep(tx: Transaction, *, job: Job, head: v2_versions.Head, because: str) -> Published | None:
    """Record that `head` was kept and complete the job with its version, `None` when a block
    refuses the build or route 8 cannot serve it. The caller holds the retention lock and the
    dataset row.
    """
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
    """Why `built` may not be published. Read after locking the version rows."""
    input_ids = sorted({*built.inputs.values(), *built.uncut_versions})
    # A component can settle or release the output and its inputs in one transaction, so lock them
    # in the same order before writing the output's row.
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
    """Insert, refresh, complete or repair the version row, or return the withdrawal that committed
    while this waited on the row lock.

    A version issued again after its withdrawal keeps nothing stored before it.

    Raises:
        _PinnedCopyNeeded: the row to repair is kept and `copied` is false.
    """
    issued_again = False
    if v2_versions.get_withdrawal(tx, built.version_id) is not None:
        issued_again = takedown_causes.end(tx, built.version_id, read_at=built.read_at, job=job.id)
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
    """Complete `job`, a rebuild of the stored calculation `version_id`, with the row as it stands,
    `None` where the version is to be computed. The caller must check first that no file of it is
    missing.
    """
    with store.transaction() as tx:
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
    """Whether the build's statement of the rows is left out: it fell back to the countries with
    data, or it left open a check of amounts that the row has settled.
    """
    before, now = AmountsCheck.of(row.facts), AmountsCheck.of(built.facts)
    return built.scope_unsettled or (
        before.rules == now.rules and now.tries > 0 and not before.tries
    )


def _settled_with(
    stored: Mapping[str, object], built: Mapping[str, object], *, at: datetime
) -> Statement:
    """The `stored` facts with what the `built` ones can still settle: the rules, the cautions of
    listed wrong figures, which come from a declared list, and any changed cautions of the
    inputs.
    """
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
    """`expires_at`, capped so the row expires before the bucket's lifecycle deletes an object.

    Raises:
        UnregisteredFiles: a name has no working-tier registration.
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
    """Log pinned objects that the new files do not name. They go with the version at takedown or
    expiry, which list its whole prefix.
    """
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
