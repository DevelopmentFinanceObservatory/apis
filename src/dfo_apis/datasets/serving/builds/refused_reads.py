"""What a build of a base dataset had read when it was refused, kept on its failed job, so that the
next request for the same build is refused before it reads the source again.

Only the rows a build has read tell that it would give a withdrawn version, or that they hold one an
operator named (`stores.database.withheld_rows`). A build that ends with a latest version in place is
spaced by the dataset's row (`staleness.judge`): one that found the withdrawn rows, and one that
named rows refused over a version that is given again (`publication.sound_head`). After any other
refusal nothing spaces the builds, so each request would read the source in full. The build of a base
dataset (`build.build_and_publish`) and that of a calculation (`analysis.builds.build.build_derived`)
therefore record a `RefusedRead` on the job they fail (`jobs.fail_job`), and `standing_refusal`
answers route 8 and the worker (`execution.v2_jobs`) with that job's problem while the refusal still
stands.

It stands while what refused the build still would: the named rows are in force, or the withdrawal
holds against a build that begins now. A lift, a `--reissue` or other named rows end it at once, and
so do a later graph release and a stale mark. A source can change with no new release, so a build is
due `staleness.SCOPE_RETRY` after the last refusal in any case, the wait of a withdrawn latest
version. The refusal of a calculation stands only while a build would read the same versions again:
each dataset that it follows, and those under them, has the latest version it had, with no `latest`
build of it due (`staleness.judge`), or with one that its own refusal stands against.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from dfo_apis.datasets.serving.builds.admission import build_refusal
from dfo_apis.datasets.serving.builds.staleness import (
    SCOPE_RETRY,
    ServingRelease,
    judge,
    withdrawn_head_due,
)
from dfo_apis.datasets.serving.operations.jobs import last_refused_job
from dfo_apis.stores.database import takedown_causes, v2_versions, withheld_rows
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows


@dataclass(frozen=True, slots=True)
class RefusedRead:
    """A build that began to read at `read_at`, by the database's clock, under the release of
    `activation`. Its rows gave `version_id`, `None` for a calculation refused before it was computed,
    and `uncut` are the ids they had before a cut. `knows_source` is `takedown_causes.Build`'s. `rows`
    are the named ones it read, `None` where a withdrawal refused it, and `rows_sha256` the digest of
    what it read where a version with the same rows did. `followed` is the version it
    read of each dataset whose latest version a calculation follows."""

    version_id: str | None
    uncut: Sequence[str]
    knows_source: bool
    rows: WithheldRows | None
    activation: int | None
    read_at: datetime
    followed: Mapping[str, str] = field(default_factory=dict)
    rows_sha256: str | None = None

    @classmethod
    def of(cls, stored: Mapping[str, Any]) -> RefusedRead:
        rows = stored["rows"]
        return cls(
            version_id=stored["version_id"],
            uncut=stored["uncut"],
            knows_source=stored["knows_source"],
            rows=None if rows is None else WithheldRows.of(rows),
            activation=stored["activation"],
            read_at=datetime.fromisoformat(stored["read_at"]),
            followed=stored.get("followed", {}),
            rows_sha256=stored.get("rows_sha256"),
        )

    @property
    def document(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "uncut": list(self.uncut),
            "knows_source": self.knows_source,
            "rows": None if self.rows is None else self.rows.document,
            "activation": self.activation,
            "read_at": self.read_at.isoformat(),
            "followed": dict(self.followed),
            "rows_sha256": self.rows_sha256,
        }

    def still_refused(
        self,
        tx: Transaction,
        dataset_id: str,
        *,
        build_rule: str,
        serving: ServingRelease,
        now: datetime,
    ) -> bool:
        """Whether a build of `dataset_id` that begins at `now` under `build_rule` and `serving` and
        reads the same is refused."""
        if self.rows is not None:
            return self.rows in withheld_rows.refusing(tx, read_at=None) and all(
                _reads_again(
                    tx, followed, version_id, build_rule=build_rule, serving=serving, now=now
                )
                for followed, version_id in self.followed.items()
            )
        refusal = build_refusal(
            tx,
            dataset_id,
            version_id=self.version_id,
            uncut=self.uncut,
            read_at=now,
            build=takedown_causes.Build(read_at=now, knows_source=self.knows_source),
            rows_sha256=self.rows_sha256,
        )
        return refusal is not None


def standing_refusal(
    tx: Transaction, dataset_id: str, *, mode: str, build_rule: str, serving: ServingRelease
) -> Mapping[str, object] | None:
    """The problem that a build of `dataset_id` in `mode` failed with, while one that begins now under
    `serving` would fail the same way (the module docstring), and `None` where a
    build is to be tried. A refusal for named rows answers whatever the latest version is, until a
    later build has moved it. One for a withdrawal does not answer for a dataset whose latest version
    can be served, and for one whose latest version is withdrawn only while its own row says that no
    build is due."""
    job = last_refused_job(
        tx, dataset=dataset_id, mode=mode, build_rule=build_rule, within=SCOPE_RETRY
    )
    if job is None or job.refused is None:
        return None
    read = RefusedRead.of(job.refused)
    activation = serving.activation
    if activation is not None and read.activation is not None and activation > read.activation:
        return None
    now = v2_versions.database_now(tx)
    dataset = v2_versions.get_dataset(tx, dataset_id)
    if dataset is not None:
        if dataset.stale_at is not None and dataset.stale_at > read.read_at:
            return None
        if read.rows is not None:
            if dataset.head_read_at is not None and dataset.head_read_at > read.read_at:
                return None
        elif not _withdrawal_answers(tx, dataset, now=now):
            return None
    stands = read.still_refused(tx, dataset_id, build_rule=build_rule, serving=serving, now=now)
    return job.problem if stands else None


def _reads_again(
    tx: Transaction,
    dataset_id: str,
    version_id: str,
    *,
    build_rule: str,
    serving: ServingRelease,
    now: datetime,
) -> bool:
    """Whether a calculation that follows `dataset_id` would read `version_id` again, or be refused
    before it reads. It asks for a build of the dataset only where a `latest` one is due
    (`execution.v2_jobs`), and that build is refused while its own refusal stands."""
    head = v2_versions.get_head(tx, dataset_id)
    if head is None or head.dataset.latest_version != version_id:
        return False
    if judge(tx, head, serving=serving, now=now).due != "latest":
        return True
    refusal = standing_refusal(
        tx, dataset_id, mode="latest", build_rule=build_rule, serving=serving
    )
    return refusal is not None


def _withdrawal_answers(tx: Transaction, dataset: v2_versions.Dataset, *, now: datetime) -> bool:
    """Whether a build of `dataset` refused for a withdrawal answers for the next one: the latest
    version cannot be served, and where it is withdrawn no build of it is due."""
    latest = dataset.latest_version
    version = None if latest is None else v2_versions.get_version(tx, latest)
    if version is None:
        return True
    if v2_versions.get_withdrawal(tx, version.version_id) is not None:
        return not withdrawn_head_due(dataset, now=now)
    return version.expires_at is not None and version.expires_at <= now


__all__ = ["RefusedRead", "standing_refusal"]
