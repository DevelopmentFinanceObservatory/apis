"""Whether a build may give a version of a dataset. `build_refusal` is the one rule: callers ask it
early to save work, and publication asks again under its locks, which decides.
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
    """`own` is the withdrawal of the version given, `None` where there is none or an input refuses.
    `rows` says the build read operator-named rows.
    """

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
    """Why no build may give a version, or `None`: a block on the dataset or on a version with the
    same rows, then the withdrawal of `version_id`, then of an input.

    A block answers `version_withdrawn` even for a replaced version, since a client reads
    `version_replaced` from a build as a dropped period. Without `by_content` no bound release is
    needed.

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
    return BuildRefusal(_withdrawn_problem(rows.version_id), rows=True)


def job_withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, subject: str
) -> Mapping[str, object]:
    """The `410` a job of a withdrawn version fails with. A replaced version's `next` reads the
    replacement while it is readable.
    """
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
