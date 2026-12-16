"""Publishing a built v2 version: one transaction on the dataset store.

`publish_version` runs, in order, inside one transaction:

1. The fence. It locks the job row while it is `running` at the build's attempt
   (`jobs.fence_job`). A stale attempt or a job that left `running` changes nothing
   (`Superseded`), so the files it wrote are orphans. The lock makes a claim of the next
   attempt wait for this transaction and then find the job terminal.
2. The withdrawal check. It locks the rows of the input versions the job recorded, `FOR
   SHARE` (`v2_versions.lock_input_versions`), then refuses a `cv_` with a `withdrawal` row and
   a version whose input has one (`Refused`, the job failed with `410 version_withdrawn` or
   `410 version_replaced`). A base version has no inputs.
3. The dataset row. It refuses a dataset whose definition `spec_registry` does not have
   (`DatasetNotRegistered`, which rolls the transaction back), and inserts the dataset row
   when there is none.
4. The version row. A new `cv_` is inserted with everything the build wrote: files, facts,
   release, reads, window, periods, inputs and the v1 manifest facts, `built_at` now by the
   database clock and `expires_at` `VERSION_LIFETIME` later. A `cv_` that exists and has
   expired is rewritten whole from this build (`v2_versions.refresh_expired_version`). An
   unexpired one stays as it was. So publishing is idempotent on the `cv_`, and a row is one
   build's output. An existing row is locked before the rewrite, and the lock returns its
   withdrawal (`v2_versions.lock_version`), so a takedown that committed while publication
   waited on the lock refuses the version as step 2 does.
5. `version_source`: when the row was inserted or rewritten, the source revisions this build
   read, in place of any recorded before.
6. The head (`v2_versions.observe_head`): the dataset's `latest_version` moves to the `cv_`
   when the build's observation, its release's graph read then the build's read, is later than
   the one that established the head, or equal to it with the same `cv_`, and `checked_at`
   becomes the observation's `read_at` in the same statement. So A, then B, then
   A again returns the head to A, and a slower attempt that read earlier and publishes late
   leaves it. A `rebuild:cv_...` job observes nothing, so it leaves the head, `checked_at` and
   the stale mark as they were.
7. When the observation moved the head: the stale mark cleared when it was
   set at or before the build's `read_at`, then a new stale mark when a source the build knew
   by the release has another revision in the release the service now serves
   (`release_revision`).
8. The job, `succeeded` with the `cv_` as its result (`jobs.complete_job`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from dfo_apis.datasets.serving.operations.jobs import Job, complete_job, fail_job, fence_job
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
    `refreshed` whether it rewrote an expired row, `latest` whether the version is the
    dataset's latest afterwards, and `stale` whether the dataset is marked stale afterwards."""

    version_id: str
    inserted: bool
    refreshed: bool
    latest: bool
    stale: bool
    job: Job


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
        problem = _withdrawn(tx, version_id=built.version_id, inputs=built.inputs)
        if problem is not None:
            fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
            return Refused(version_id=built.version_id, problem=problem)
        identity_version = v2_versions.registered_identity_version(tx, built.dataset_id)
        if identity_version is None:
            raise DatasetNotRegistered(built.dataset_id)
        v2_versions.insert_dataset(
            tx, dataset_id=built.dataset_id, identity_version=identity_version
        )
        now = v2_versions.database_now(tx)
        written = _write_version(tx, built=built, now=now)
        if isinstance(written, v2_versions.Withdrawal):
            problem = _withdrawal_problem(written, subject=built.version_id)
            fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
            return Refused(version_id=built.version_id, problem=problem)
        inserted, refreshed = written
        if inserted or refreshed:
            v2_versions.record_version_sources(tx, built.version_id, built.sources)
        observed = job.mode == "latest" and v2_versions.observe_head(
            tx,
            dataset_id=built.dataset_id,
            version_id=built.version_id,
            observation=v2_versions.Observation(
                release_read_at=built.release_read_at, read_at=built.read_at
            ),
        )
        if observed:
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
            latest=dataset is not None and dataset.latest_version == built.version_id,
            stale=dataset is not None and dataset.stale_at is not None,
            job=completed,
        )


def _withdrawn(
    tx: Transaction, *, version_id: str, inputs: Mapping[str, str]
) -> Mapping[str, object] | None:
    """The problem the version's withdrawal or an input's answers, after locking the input
    version rows, or `None` when neither is withdrawn."""
    input_ids = sorted(set(inputs.values()))
    v2_versions.lock_input_versions(tx, input_ids)
    own = v2_versions.get_withdrawal(tx, version_id)
    if own is not None:
        return _withdrawal_problem(own, subject=version_id)
    for withdrawal in v2_versions.withdrawals_of(tx, input_ids):
        return _withdrawal_problem(withdrawal, subject=f"input {withdrawal.version_id}")
    return None


def _withdrawal_problem(
    withdrawal: v2_versions.Withdrawal, *, subject: str
) -> Mapping[str, object]:
    if withdrawal.replaced_by is not None:
        return {
            "status": 410,
            "code": "version_replaced",
            "action": "fix",
            "detail": f"Version {subject} was replaced by {withdrawal.replaced_by}.",
        }
    return {
        "status": 410,
        "code": "version_withdrawn",
        "action": "stop",
        "detail": f"Version {subject} was withdrawn.",
    }


def _write_version(
    tx: Transaction, *, built: BuiltVersion, now: datetime
) -> tuple[bool, bool] | v2_versions.Withdrawal:
    """Insert the version row, or rewrite an expired one. Returns (inserted, refreshed), or the
    version's withdrawal when a takedown committed while this waited on the row lock."""
    version = v2_versions.Version(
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
        expires_at=now + VERSION_LIFETIME,
    )
    if v2_versions.insert_version(tx, version):
        return True, False
    if (withdrawal := v2_versions.lock_version(tx, built.version_id).withdrawal) is not None:
        return withdrawal
    return False, v2_versions.refresh_expired_version(tx, version)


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
]
