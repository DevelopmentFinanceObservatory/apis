"""Why each id was closed by a takedown, what a lift freed, and the closings that ended.

An id (`cv_`, or `DATASET@VERSION` for v1) has `rows` causes (named, or with withdrawn rows) or
`made_from` ones. A lift frees `made_from` causes once every block of the root is lifted, and other
`rows` causes only by name. A freed id stays closed until a build issues it. A closed id with no
cause counts as `rows`. Writers hold the retention lock (`v2_versions.lock_retention`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import datetime
from typing import Any, Literal, NamedTuple, cast

from dfo_apis.stores.database.dataset_blocks import SOURCE_CORRECTED
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import INHERITED, ROWS_PREFIX, Withdrawal, withdrawals_of

type Why = Literal["rows", "made_from"]
type State = Literal["closed", "freed", "public"]
"""`freed`: still withdrawn or revoked, every cause freed. `public`: neither."""


class Cause(NamedTuple):
    """Why the id `closed` is closed: the takedown of the version `root`, for its `rows` or as one
    `made_from` it."""

    closed: str
    root: str
    why: Why


class Build(NamedTuple):
    """`knows_source` says the build knows what its rows were made or cut from, and checks it
    itself.
    """

    read_at: datetime
    knows_source: bool


class IdState(NamedTuple):
    """`corrected`: only this takedown closed it and freed it, because the source dropped the
    numbers.
    """

    state: State
    reissued: bool
    corrected: bool


def pair_name(pair: tuple[str, str]) -> str:
    return "@".join(pair)


_CLOSINGS = """
    closing AS (
        SELECT n.id AS closed, COALESCE(w.withdrawn_at, x.revoked_at) AS closed_at
        FROM (SELECT DISTINCT id FROM unnest(%s::text[]) AS given(id)) n
        LEFT JOIN datasets.withdrawal w ON w.version_id = n.id
        LEFT JOIN datasets.version_revocation x ON x.subject_id = split_part(n.id, '@', 1)
            AND x.content_version = split_part(n.id, '@', 2)
        WHERE w.version_id IS NOT NULL OR x.subject_id IS NOT NULL
    )
"""


def closed(tx: Transaction, ids: Collection[str]) -> set[str]:
    rows = tx.fetch_all(f"WITH {_CLOSINGS} SELECT closed FROM closing", (sorted(ids),))
    return {cast(str, row["closed"]) for row in rows}


def _record_unrecorded(
    tx: Transaction, ids: Collection[str], *, set_by: str, named: bool = False
) -> None:
    """Write the implied `rows` cause of a closed id with none.

    With `named`, also for one with only `made_from` causes, so its freed cause says it was named.
    """
    tx.execute(
        f"WITH {_CLOSINGS} INSERT INTO datasets.takedown_cause (closed, root, why, set_by) "
        "SELECT g.closed, g.closed, 'rows', %s FROM closing g WHERE NOT EXISTS "
        "(SELECT 1 FROM datasets.takedown_cause c WHERE c.closed = g.closed "
        "AND (c.why = 'rows' OR NOT %s::boolean) "
        "AND (c.freed_at IS NULL OR c.set_at >= g.closed_at)) ORDER BY g.closed",
        (sorted(ids), set_by, named),
    )


def record(
    tx: Transaction,
    causes: Iterable[Cause],
    *,
    set_by: str,
    closed_now: Collection[str],
    again: bool = False,
) -> None:
    """Record why each closed id was closed.

    A freed cause stays freed unless this run closed the id or `again`, so a repeated takedown
    closes nothing again.
    """
    named = sorted(set(causes))
    if not named:
        return
    ids = {cause.closed for cause in named}
    _record_unrecorded(tx, ids - set(closed_now), set_by=set_by)
    closing, roots, whys = zip(*named, strict=True)
    tx.execute(
        f"WITH {_CLOSINGS} INSERT INTO datasets.takedown_cause (closed, root, why, set_by) "
        "SELECT n.closed, n.root, n.why, %s "
        "FROM unnest(%s::text[], %s::text[], %s::text[]) AS n(closed, root, why) "
        "JOIN closing g ON g.closed = n.closed "
        "WHERE n.closed = ANY(%s) OR NOT EXISTS (SELECT 1 FROM datasets.takedown_cause c "
        "WHERE c.closed = n.closed AND c.root = n.root AND c.why = n.why "
        "AND c.set_at >= g.closed_at) ORDER BY n.closed, n.root, n.why "
        "ON CONFLICT (closed, root, why) WHERE freed_at IS NULL DO NOTHING",
        (
            sorted(ids),
            set_by,
            list(closing),
            list(roots),
            list(whys),
            sorted(ids if again else closed_now),
        ),
    )


def free_unnamed(tx: Transaction, roots: Collection[str], *, freed_by: str, reason: str) -> None:
    """Free what the takedowns of `roots` closed beside them, once a root's blocks are all lifted.

    A version with the root's rows, or untellable rows, stays closed: a build would give the
    withdrawn numbers.
    """
    tx.execute(
        "UPDATE datasets.takedown_cause c SET freed_at = clock_timestamp(), freed_by = %s, "
        "free_reason = %s WHERE c.freed_at IS NULL AND c.root = ANY(%s) "
        "AND (c.why = 'made_from' OR EXISTS (SELECT 1 FROM datasets.withdrawal w "
        "JOIN datasets.v2_version v ON v.id = w.version_id WHERE w.version_id = c.closed "
        "AND w.withdrawn_by = %s || c.root AND v.facts ->> 'rows_sha256' <> COALESCE("
        "(SELECT r.facts ->> 'rows_sha256' FROM datasets.v2_version r WHERE r.id = c.root), "
        "(SELECT o.frame_sha256 FROM datasets.version_record o "
        "WHERE o.subject_id = split_part(c.root, '@', 1) "
        "AND o.content_version = split_part(c.root, '@', 2))))) "
        "AND (SELECT bool_and(b.lifted_at IS NOT NULL) FROM datasets.dataset_block b "
        "WHERE c.root IN (b.version_id, b.dataset_id || '@' || b.version_id))",
        (freed_by, reason, sorted(roots), ROWS_PREFIX),
    )


def free_rows(
    tx: Transaction, ids: Collection[str], roots: Collection[str], *, freed_by: str, reason: str
) -> None:
    """Causes from other takedowns stand."""
    _record_unrecorded(tx, ids, set_by=freed_by, named=True)
    tx.execute(
        "UPDATE datasets.takedown_cause SET freed_at = clock_timestamp(), freed_by = %s, "
        "free_reason = %s WHERE freed_at IS NULL AND why = 'rows' AND closed = ANY(%s) "
        "AND (root = closed OR root = ANY(%s))",
        (freed_by, reason, sorted(ids), sorted(roots)),
    )


def freed_at(tx: Transaction, ids: Collection[str]) -> dict[str, datetime]:
    """Ids left out may not be issued."""
    rows = tx.fetch_all(
        "SELECT id, freed_at FROM (SELECT id, datasets.takedown_freed_at(id) AS freed_at "
        "FROM unnest(%s::text[]) AS given(id)) f WHERE freed_at IS NOT NULL",
        (sorted(set(ids)),),
    )
    return {cast(str, row["id"]): cast(datetime, row["freed_at"]) for row in rows}


def may_end(tx: Transaction, closed_id: str, build: Build) -> bool:
    """Whether the causes let `build` issue `closed_id` again. Writes nothing.

    A cut can come from a source that dropped the rest, and a build that does not know its source
    cannot tell the source was withdrawn, so it needs a lift that named the id.
    """
    row = tx.fetch_one(
        f"WITH {_CLOSINGS} SELECT datasets.takedown_freed_at(g.closed) < %s::timestamptz "
        "AND NOT EXISTS (SELECT 1 FROM datasets.takedown_blocks(g.closed)) "
        "AND (%s::boolean OR EXISTS (SELECT 1 FROM datasets.takedown_cause c "
        "WHERE c.closed = g.closed AND c.why = 'rows' AND c.set_at >= g.closed_at)) AS may "
        "FROM closing g",
        ([closed_id], build.read_at, build.knows_source),
    )
    return row is not None and bool(row["may"])


def uncut_withdrawal(
    tx: Transaction, uncut: Collection[str], *, read_at: datetime
) -> Withdrawal | None:
    """The withdrawal that refuses a build of a cut with these uncut ids, or None.

    No build issues the uncut version to end it, so a lift naming the uncut id clears later cuts.
    """
    build = Build(read_at=read_at, knows_source=False)
    for withdrawal in withdrawals_of(tx, sorted(uncut)):
        if not may_end(tx, withdrawal.version_id, build):
            return withdrawal
    return None


def standing(tx: Transaction, ids: Collection[str]) -> dict[str, list[Cause]]:
    rows = tx.fetch_all(
        f"WITH {_CLOSINGS} SELECT g.closed, COALESCE(c.root, g.closed) AS root, "
        "COALESCE(c.why, 'rows') AS why FROM closing g LEFT JOIN datasets.takedown_cause c "
        "ON c.closed = g.closed AND c.freed_at IS NULL "
        "WHERE datasets.takedown_freed_at(g.closed) IS NULL ORDER BY closed, root, why",
        (sorted(ids),),
    )
    found: dict[str, list[Cause]] = {}
    for row in rows:
        cause = Cause(**cast("dict[str, Any]", dict(row)))
        found.setdefault(cause.closed, []).append(cause)
    return found


def closed_with(tx: Transaction, roots: Collection[str], datasets: Collection[str]) -> set[str]:
    """Finds ids with no cause by the single instant a takedown writes at."""
    named = sorted(roots)
    rows = tx.fetch_all(
        f"WITH {_CLOSINGS} SELECT c.closed FROM datasets.takedown_cause c WHERE c.root = ANY(%s) "
        "UNION SELECT version_id FROM datasets.withdrawal "
        "WHERE withdrawn_at IN (SELECT closed_at FROM closing) "
        "UNION SELECT subject_id || '@' || content_version FROM datasets.version_revocation "
        "WHERE subject_id = ANY(%s) OR revoked_at IN (SELECT closed_at FROM closing) "
        "UNION SELECT w.version_id FROM datasets.withdrawal w JOIN datasets.v2_version v "
        "ON v.id = w.version_id WHERE v.dataset_id = ANY(%s)",
        (named, named, sorted(datasets), sorted(datasets)),
    )
    return closed(tx, {cast(str, row["closed"]) for row in rows})


def closed_by(tx: Transaction, root: str) -> set[str]:
    rows = tx.fetch_all(
        "SELECT closed FROM datasets.takedown_cause WHERE root = %s "
        "UNION SELECT version_id FROM datasets.withdrawal WHERE withdrawn_by = ANY(%s)",
        (root, [f"{prefix}{root}" for prefix in INHERITED]),
    )
    return closed(tx, {cast(str, row["closed"]) for row in rows})


def takedown_ids(tx: Transaction, root: str, ids: Collection[str]) -> dict[str, IdState]:
    """Everything a takedown reports of its ids comes from this one read."""
    rows = tx.fetch_all(
        "SELECT n.id, CASE WHEN g.closed_at IS NULL THEN 'public' "
        "WHEN datasets.takedown_freed_at(n.id) IS NULL THEN 'closed' ELSE 'freed' END AS state, "
        "EXISTS (SELECT 1 FROM datasets.withdrawal_ended e WHERE e.closed = n.id) AS reissued, "
        "COALESCE((SELECT bool_and(c.root = %s AND COALESCE(c.free_reason = %s, false)) FROM datasets.takedown_cause c "
        "WHERE c.closed = n.id AND c.set_at >= g.closed_at), false) AS corrected "
        "FROM (SELECT unnest(%s::text[]) AS id UNION "
        "SELECT closed FROM datasets.takedown_cause WHERE root = %s) n LEFT JOIN LATERAL ("
        "SELECT w.withdrawn_at AS closed_at FROM datasets.withdrawal w WHERE w.version_id = n.id "
        "UNION ALL SELECT x.revoked_at FROM datasets.version_revocation x "
        "WHERE x.subject_id = split_part(n.id, '@', 1) "
        "AND x.content_version = split_part(n.id, '@', 2)) g ON true ORDER BY n.id",
        (root, SOURCE_CORRECTED, sorted({root, *ids}), root),
    )
    return {
        cast(str, row["id"]): IdState(
            state=cast(State, row["state"]),
            reissued=bool(row["reissued"]),
            corrected=bool(row["corrected"]),
        )
        for row in rows
    }


def reopened(tx: Transaction) -> set[str]:
    """A takedown that names one needs `--again`."""
    rows = tx.fetch_all(
        "SELECT closed FROM datasets.withdrawal_ended UNION "
        "SELECT closed FROM datasets.takedown_cause WHERE freed_at IS NOT NULL"
    )
    named = {cast(str, row["closed"]) for row in rows}
    return (named - closed(tx, named)) | freed_at(tx, named).keys()


def root_blocked(tx: Transaction, root: str) -> bool:
    row = tx.fetch_one(
        "SELECT 1 AS stands FROM datasets.dataset_block b WHERE b.lifted_at IS NULL "
        "AND %s IN (b.version_id, b.dataset_id || '@' || b.version_id) LIMIT 1",
        (root,),
    )
    return row is not None


def blocked_by(tx: Transaction, ids: Collection[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for row in tx.fetch_all(
        "SELECT given.id, b.dataset_id FROM unnest(%s::text[]) AS given(id) "
        "CROSS JOIN LATERAL datasets.takedown_blocks(given.id) AS b(dataset_id) ORDER BY 1, 2",
        (sorted(set(ids)),),
    ):
        found.setdefault(cast(str, row["id"]), []).append(cast(str, row["dataset_id"]))
    return found


def end(tx: Transaction, closed_id: str, *, read_at: datetime, job: str) -> bool:
    """End the closing for the build `job` and move it to history, if the causes and blocks allow.

    The caller has the retention lock, writes the version in this transaction, and has checked
    blocks and inputs.
    """
    row = tx.fetch_one(
        "SELECT datasets.end_withdrawal(%s, %s::timestamptz, %s) AS ended",
        (closed_id, read_at, job),
    )
    return row is not None and bool(row["ended"])


def last_withdrawal(tx: Transaction, version_id: str) -> Withdrawal | None:
    row = tx.fetch_one(
        "SELECT closed AS version_id, withdrawn_by, reason, withdrawn_at, replaced_by "
        "FROM datasets.withdrawal_ended WHERE closed = %s ORDER BY id DESC LIMIT 1",
        (version_id,),
    )
    return None if row is None else Withdrawal(**cast("dict[str, Any]", dict(row)))


__all__ = [
    "Build",
    "Cause",
    "IdState",
    "State",
    "Why",
    "blocked_by",
    "closed",
    "closed_by",
    "closed_with",
    "end",
    "free_rows",
    "free_unnamed",
    "freed_at",
    "last_withdrawal",
    "may_end",
    "pair_name",
    "record",
    "reopened",
    "root_blocked",
    "standing",
    "takedown_ids",
    "uncut_withdrawal",
]
