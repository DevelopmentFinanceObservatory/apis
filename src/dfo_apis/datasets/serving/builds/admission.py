"""Whether a build may give a version of a dataset, and the problem it fails with where it may not.

`build_refusal` is the one rule. A request, a job and a maintenance run ask it to save the work of a
build that would be refused, and publication asks it again under its locks, whose answer decides.
What makes a build due is `staleness`, and a refusal that an earlier build recorded for the figures
themselves is `refusals.Refusal`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime

from dfo_apis.datasets.identities.dataset_ids import build_block
from dfo_apis.stores.database import dataset_blocks, takedown_causes, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.withdrawals import block_of_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows


@dataclass(frozen=True, slots=True)
class BuildRefusal:
    """The `problem` a refused build fails with. `own` is the withdrawal of the version it gives,
    `None` where it has none or an input is what refuses the build. `rows` says that the build read
    source rows that an operator named (`withheld_rows`), which its next one reads again."""

    problem: Mapping[str, object]
    own: v2_versions.Withdrawal | None = None
    rows: bool = False


def build_refusal(
    tx: Transaction,
    dataset_id: str,
    *,
    version_id: str | None = None,
    inputs: Collection[str] = (),
    uncut: Collection[str] = (),
    read_at: datetime | None = None,
    build: takedown_causes.Build | None = None,
    sources: Collection[str] | None = None,
    by_content: bool = True,
    rows_sha256: str | None = None,
) -> BuildRefusal | None:
    """Why no build of `dataset_id` may give a version, or `None` where one may. In this order:

    1. A block on the dataset (`dataset_ids.build_block`). It answers `version_withdrawn` for a
       replaced version too, since a client reads `version_replaced` from a build as a period the
       source dropped. Then the block of a version with the same rows, the digest
       `rows_sha256`, under any dataset (`withdrawals.block_of_rows`).
    2. The withdrawal of `version_id`, unless `build` may end it (`takedown_causes.may_end`).
    3. The withdrawal of the first of `inputs` by id, then of an id of `uncut`, those the rows had
       before a cut, that no lift named (`takedown_causes.uncut_withdrawal`).

    A caller names what it knows. `read_at` is when the build began to read, so that a block lifted
    since refuses it, and `sources` are the datasets it read. Without `by_content` the block is
    looked for by the ids that rows bind to the dataset alone, which needs no bound release.

    Raises:
        ReleaseNotBound: As `build_block`.
    """
    own = None if version_id is None else v2_versions.get_withdrawal(tx, version_id)
    block = (
        build_block(tx, dataset_id, read_at=read_at, sources=sources)
        if by_content
        else dataset_blocks.refusing_block(tx, dataset_id, read_at=read_at)
    )
    blocked = None if block is None else block.version_id
    if blocked is None and rows_sha256 is not None:
        blocked = block_of_rows(tx, rows_sha256, read_at=read_at)
    if blocked is not None:
        return BuildRefusal(_withdrawn_problem(blocked), own)
    if own is not None and not (
        build is not None and takedown_causes.may_end(tx, own.version_id, build)
    ):
        return BuildRefusal(job_withdrawal_problem(tx, own, subject=own.version_id), own)
    withdrawn = next(iter(v2_versions.withdrawals_of(tx, sorted(set(inputs)))), None)
    if withdrawn is None and uncut and read_at is not None:
        withdrawn = takedown_causes.uncut_withdrawal(tx, uncut, read_at=read_at)
    if withdrawn is None:
        return None
    return BuildRefusal(
        job_withdrawal_problem(tx, withdrawn, subject=f"input {withdrawn.version_id}")
    )


def rows_refusal(rows: WithheldRows) -> BuildRefusal:
    """The refusal of a build that read `rows`, naming the version taken down that showed them."""
    return BuildRefusal(_withdrawn_problem(rows.version_id), rows=True)


def job_withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, subject: str
) -> Mapping[str, object]:
    """The `410` a job of a withdrawn version fails with: a build (`build_refusal`), a file job
    (`later_files`) and a file job takedown ends (`takedown.take_down`). A replaced version's
    `next` reads the replacing version (route 10) under the replacement's dataset, read from its row
    while it is readable (`v2_versions.readable_replacement`), as route 10's `410` does."""
    if withdrawal.replaced_by is None:
        return _withdrawn_problem(subject)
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


def _withdrawn_problem(subject: str) -> Mapping[str, object]:
    return {
        "status": 410,
        "code": "version_withdrawn",
        "action": "stop",
        "detail": f"Version {subject} was withdrawn.",
    }


__all__ = ["BuildRefusal", "build_refusal", "job_withdrawal_problem", "rows_refusal"]
