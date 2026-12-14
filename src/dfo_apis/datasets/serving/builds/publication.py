"""Publishing a built v2 version: one transaction on the dataset store.

`publish_version` runs, in order, inside one transaction:

1. The fence. It locks the job row while it is `running` at the build's attempt
   (`jobs.fence_job`). A stale attempt or a job that left `running` changes nothing
   (`Superseded`), so the files it wrote are orphans. The lock makes a claim of the next
   attempt wait for this transaction and then find the job terminal.
2. The withdrawal check. It locks the rows of the input versions the job recorded, `FOR
   SHARE` (`v2_versions.lock_input_versions`), then refuses a `cv_` with a `withdrawal` row and
   a version whose input has one (`Refused`, the job failed with `410 version_withdrawn` or
   `410 version_replaced`, whose `next` reads the replacing version). A base version has no
   inputs. A `latest` build refused for its own `cv_` read the sources as they stand and found
   the withdrawn bytes, so it counts as the dataset's check: `checked_at` is set and the stale
   mark cleared when it was set at or before the build's `read_at`, so a takedown's stale mark
   costs one build and route 8 then answers the `410` without building again. A build checks
   its own `cv_` the same way before it uploads anything (`refuse_withdrawn`), so that one
   build writes no objects; this check stays for a takedown that commits in between.
3. The dataset row. It refuses a dataset whose definition `spec_registry` does not have
   (`DatasetNotRegistered`, which rolls the transaction back), and inserts the dataset row
   when there is none.
4. The version row. A new `cv_` is inserted with the attempt's files, the facts, the v1
   manifest facts, `built_at` now by the database clock and `expires_at` `VERSION_LIFETIME`
   later. A `cv_` that exists and has expired takes the attempt's object names, manifest,
   release, `release_read_at`, `read_at`, `built_at` and `expires_at`
   (`v2_versions.refresh_expired_version`). An unexpired one keeps its names, `built_at` and
   `expires_at`. So publishing is idempotent on the `cv_`. An existing row is locked before
   the refresh and its withdrawal read again, so a takedown that committed while publication
   waited on the lock refuses the version as step 2 does.
5. `version_source`: the source revisions the build read, a source already recorded keeping
   its first revision.
6. `latest_version`, forward only by `read_at` (`v2_versions.advance_latest_version`), except
   for a `rebuild:cv_...` job, which leaves the dataset's latest version, `checked_at` and its
   stale mark as they were.
7. When the version is the dataset's latest afterwards: `checked_at` now, the stale mark
   cleared when it was set at or before the build's `read_at`, then a new stale mark when a
   source the build knew by the release has another revision in the release the service now
   serves (`release_revision`).
8. The file jobs, when this publication wrote the version row or refreshed it: one `pending`
   row per prepared file, xlsx and bundle (`jobs.insert_file_jobs`), which the caller
   dispatches after the commit (`Published.file_jobs`). Route 8 lists those files as
   `pending` until the worker records them in `files`. A crash between the commit and the
   dispatch leaves the rows for the `recover` task (`dispatch.recover_jobs`).
9. The job, `succeeded` with the `cv_` as its result (`jobs.complete_job`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from dfo_apis.datasets.serving.operations.jobs import (
    Job,
    complete_job,
    fail_job,
    fence_job,
    insert_file_jobs,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, VersionSource

VERSION_LIFETIME = timedelta(days=30)


@dataclass(frozen=True)
class BuiltVersion:
    """What a v2 build hands to publication. `read_at` is when the build began reading its
    sources under `release`, the bound graph release's id, and `release_read_at` when that
    release read the graph (its manifest's `read_timestamp`). `window_end` and
    `resolved_periods` are what a later `rebuild=cv_` reads under. `manifest` is the v1
    manifest facts the build described (`snapshot.manifest_facts_document`), which
    Presentation's v1 doors load the version from, and sits outside the `cv_` and `facts`."""

    dataset_id: str
    version_id: str
    read_at: datetime
    release: str
    release_read_at: datetime
    files: Mapping[FileFormat, RecordedFile]
    facts: Mapping[str, object]
    sources: Sequence[VersionSource]
    window_end: Mapping[str, object] | None = None
    resolved_periods: Mapping[str, object] | None = None
    inputs: Mapping[str, str] = field(default_factory=dict)
    manifest: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Published:
    """The version a job published. `inserted` says whether this publication wrote its row,
    `refreshed` whether it gave an expired row its files, `latest` whether the version is the
    dataset's latest afterwards, and `stale` whether the dataset is marked stale afterwards.
    `file_jobs` are the version's live file jobs when this publication wrote or refreshed the
    row, for the caller to dispatch, and empty otherwise."""

    version_id: str
    inserted: bool
    refreshed: bool
    latest: bool
    stale: bool
    job: Job
    file_jobs: tuple[Job, ...] = ()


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


def publish_version(
    store: DatasetStore,
    *,
    job: Job,
    built: BuiltVersion,
    release_revision: str | None,
) -> Publication:
    """Publish `built` for the attempt of `job` that built it, as the module docstring
    describes. `release_revision` is the revision the release the service now serves gives a
    source known by the release, `None` when the build knew none so."""
    with store.transaction() as tx:
        fenced = fence_job(tx, job_id=job.id, attempt=job.attempt_count)
        if fenced is None:
            return Superseded(version_id=built.version_id)
        problem, own = _withdrawn(tx, built=built)
        if problem is not None:
            return _refuse(
                tx,
                job=job,
                dataset_id=built.dataset_id,
                version_id=built.version_id,
                read_at=built.read_at,
                problem=problem,
                own=own,
            )
        identity_version = v2_versions.registered_identity_version(tx, built.dataset_id)
        if identity_version is None:
            raise DatasetNotRegistered(built.dataset_id)
        v2_versions.insert_dataset(
            tx, dataset_id=built.dataset_id, identity_version=identity_version
        )
        now = v2_versions.database_now(tx)
        written = _write_version(tx, built=built, now=now)
        if isinstance(written, v2_versions.Withdrawal):
            return _refuse(
                tx,
                job=job,
                dataset_id=built.dataset_id,
                version_id=built.version_id,
                read_at=built.read_at,
                problem=_withdrawal_problem(
                    tx, written, subject=built.version_id, dataset_id=built.dataset_id
                ),
                own=True,
            )
        inserted, refreshed = written
        file_jobs = (
            insert_file_jobs(tx, dataset=built.dataset_id, version_id=built.version_id)
            if inserted or refreshed
            else []
        )
        v2_versions.record_version_sources(tx, built.version_id, built.sources)
        rebuild = job.mode != "latest"
        latest = not rebuild and v2_versions.advance_latest_version(
            tx, dataset_id=built.dataset_id, version_id=built.version_id
        )
        if latest:
            v2_versions.set_checked(tx, built.dataset_id)
            v2_versions.clear_stale(tx, dataset_id=built.dataset_id, read_at=built.read_at)
            if _release_moved(built.sources, release_revision):
                v2_versions.mark_stale(tx, built.dataset_id)
        dataset = v2_versions.get_dataset(tx, built.dataset_id)
        completed = complete_job(
            tx, job_id=job.id, attempt=job.attempt_count, version_id=built.version_id
        )
        # The fence locked the row at this attempt, so the completion cannot miss.
        assert completed is not None
        return Published(
            version_id=built.version_id,
            inserted=inserted,
            refreshed=refreshed,
            latest=latest,
            stale=dataset is not None and dataset.stale_at is not None,
            job=completed,
            file_jobs=tuple(file_jobs),
        )


def refuse_withdrawn(
    store: DatasetStore, *, job: Job, dataset_id: str, version_id: str, read_at: datetime
) -> Refused | Superseded:
    """Refuse the withdrawn `version_id` for the attempt of `job` that computed it, as
    `publish_version` would, before the build uploads its files. Withdrawal rows are kept for
    good, so the caller's earlier read of the row still holds."""
    with store.transaction() as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        assert withdrawal is not None, f"{version_id} has no withdrawal row"
        if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
            return Superseded(version_id=version_id)
        return _refuse(
            tx,
            job=job,
            dataset_id=dataset_id,
            version_id=version_id,
            read_at=read_at,
            problem=_withdrawal_problem(tx, withdrawal, subject=version_id, dataset_id=dataset_id),
            own=True,
        )


def _refuse(
    tx: Transaction,
    *,
    job: Job,
    dataset_id: str,
    version_id: str,
    read_at: datetime,
    problem: Mapping[str, object],
    own: bool,
) -> Refused:
    """Fail the job with `problem`. A `latest` build refused for its own `cv_` counts as the
    dataset's check, as the module docstring's step 2 describes."""
    if own and job.mode == "latest":
        v2_versions.set_checked(tx, dataset_id)
        v2_versions.clear_stale(tx, dataset_id=dataset_id, read_at=read_at)
    fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
    return Refused(version_id=version_id, problem=problem)


def _withdrawn(tx: Transaction, *, built: BuiltVersion) -> tuple[Mapping[str, object] | None, bool]:
    """The problem the version's withdrawal or an input's answers, after locking the input
    version rows, or `None` when neither is withdrawn, and whether the version's own `cv_` is
    the withdrawn one."""
    input_ids = sorted(set(built.inputs.values()))
    v2_versions.lock_input_versions(tx, input_ids)
    own = v2_versions.get_withdrawal(tx, built.version_id)
    if own is not None:
        return _withdrawal_problem(
            tx, own, subject=built.version_id, dataset_id=built.dataset_id
        ), True
    for withdrawal in v2_versions.withdrawals_of(tx, input_ids):
        return _withdrawal_problem(
            tx, withdrawal, subject=f"input {withdrawal.version_id}", dataset_id=None
        ), False
    return None, False


def _withdrawal_problem(
    tx: Transaction,
    withdrawal: v2_versions.Withdrawal,
    *,
    subject: str,
    dataset_id: str | None,
) -> Mapping[str, object]:
    """The stored `410` of `withdrawal`. A replaced version's `next` reads the replacing
    version (route 10) of the dataset that holds it, else of `dataset_id`; with neither known
    the problem has no `next`."""
    if withdrawal.replaced_by is not None:
        replacement = v2_versions.get_version(tx, withdrawal.replaced_by)
        holder = replacement.dataset_id if replacement is not None else dataset_id
        problem: dict[str, object] = {
            "status": 410,
            "code": "version_replaced",
            "action": "fix",
            "detail": f"Version {subject} was replaced by {withdrawal.replaced_by}.",
        }
        if holder is not None:
            problem["next"] = [
                {
                    "tool": "get_data",
                    "method": "GET",
                    "href": f"/v2/datasets/{holder}/versions/{withdrawal.replaced_by}",
                }
            ]
        return problem
    return {
        "status": 410,
        "code": "version_withdrawn",
        "action": "stop",
        "detail": f"Version {subject} was withdrawn.",
    }


def _write_version(
    tx: Transaction, *, built: BuiltVersion, now: datetime
) -> tuple[bool, bool] | v2_versions.Withdrawal:
    """Insert the version row, or refresh an expired one. Returns (inserted, refreshed), or the
    version's withdrawal when a takedown committed while this waited on the row lock."""
    expires_at = now + VERSION_LIFETIME
    inserted = v2_versions.insert_version(
        tx,
        v2_versions.Version(
            version_id=built.version_id,
            dataset_id=built.dataset_id,
            built_at=now,
            read_at=built.read_at,
            release=built.release,
            release_read_at=built.release_read_at,
            facts=built.facts,
            files=built.files,
            window_end=built.window_end,
            resolved_periods=built.resolved_periods,
            inputs=built.inputs,
            manifest=built.manifest,
            expires_at=expires_at,
        ),
    )
    if inserted:
        return True, False
    v2_versions.lock_version(tx, built.version_id)
    # Under READ COMMITTED this statement sees a takedown that held the row lock and committed.
    if (withdrawal := v2_versions.get_withdrawal(tx, built.version_id)) is not None:
        return withdrawal
    refreshed = v2_versions.refresh_expired_version(
        tx,
        version_id=built.version_id,
        files=built.files,
        manifest=built.manifest,
        release=built.release,
        release_read_at=built.release_read_at,
        read_at=built.read_at,
        built_at=now,
        expires_at=expires_at,
    )
    return False, refreshed


def _release_moved(sources: Sequence[VersionSource], release_revision: str | None) -> bool:
    return release_revision is not None and any(
        source.known_by == "release" and source.revision != release_revision for source in sources
    )


__all__ = [
    "VERSION_LIFETIME",
    "BuiltVersion",
    "DatasetNotRegistered",
    "Publication",
    "Published",
    "Refused",
    "Superseded",
    "publish_version",
    "refuse_withdrawn",
]
