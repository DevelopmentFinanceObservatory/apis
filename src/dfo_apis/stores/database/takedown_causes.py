"""Rows of `datasets.takedown_cause` and `datasets.withdrawal_ended`
(`1032_v2_takedown_cause.sql`): why each id was closed by a takedown, what a lift freed, and the
closings that ended.

An id is closed by a `withdrawal` row or by a `version_revocation` row. Here it is one text: a v2
version by its `cv_`, a v1 one as `DATASET@VERSION` (`pair_name`). A takedown records a `Cause` for
each id it closes (`record`). `rows` is the version named, or one that holds a withdrawn row, and
`made_from` is one made from such a version. A lift frees the `made_from` ones once every block of
their root is lifted, with the v2 versions whose rows are not all those of the root
(`free_unnamed`). Any other `rows` one is freed only by a lift that names the id (`free_rows`).

A freed id stays closed until a build issues it again. `freed_at` gives the time of the last lift
for an id whose every cause is freed, by the database's own rule (`datasets.takedown_freed_at`),
and `end` moves the closing to the history. A closed id with no cause counts as `rows`.
`may_end` is the rule for a build: it began reading after that lift, and it knows what its rows
were made from, whose own withdrawal then refuses it, unless the lift named the id.

Every function runs inside a caller's `Transaction`, which holds the retention lock
(`v2_versions.lock_retention`) when it writes.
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
"""Where an id of a takedown stands. `closed`: withdrawn or revoked, with a cause that stands.
`freed`: withdrawn or revoked still, with every cause freed, so the next build can issue it.
`public`: neither withdrawn nor revoked."""


class Cause(NamedTuple):
    """Why the id `closed` is closed: the takedown of the version `root`, for its `rows` or as one
    `made_from` it."""

    closed: str
    root: str
    why: Why


class Build(NamedTuple):
    """What decides whether a build may issue a freed id again: when it began reading its sources,
    and whether it `knows_source`, the version its rows were made from or cut from. The build
    checks that version itself."""

    read_at: datetime
    knows_source: bool


class IdState(NamedTuple):
    """The `state` of an id that a takedown closes, whether a build `reissued` it once, and whether
    the takedown has a cause `recorded` for the closing it has now. `corrected` says that a freed id
    was closed only as one `made_from` the root, and that the takedown freed it itself, because the
    source no longer had the figures (`dataset_blocks.SOURCE_CORRECTED`)."""

    state: State
    reissued: bool
    recorded: bool
    corrected: bool


def pair_name(pair: tuple[str, str]) -> str:
    """The name of the v1 (dataset, version) `pair`."""
    return "@".join(pair)


# Each id of an array that is closed now, and since when.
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
    """Those of `ids` that are withdrawn or revoked now."""
    rows = tx.fetch_all(f"WITH {_CLOSINGS} SELECT closed FROM closing", (sorted(ids),))
    return {cast(str, row["closed"]) for row in rows}


def _record_unrecorded(
    tx: Transaction, ids: Collection[str], *, set_by: str, named: bool = False
) -> None:
    """Write the `rows` cause that a closed id of `ids` with no cause counts as having. When a lift
    `named` the ids, write it for one that has only `made_from` causes too, so that its freed
    cause says that it was named (`may_end`)."""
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
    """Record why a takedown closed each id of `causes`, leaving out an id that is not closed.
    `closed_now` are the ids whose withdrawal or revocation this run wrote. For any other, a cause
    a lift freed stays freed, so a repeated takedown closes nothing again, unless `again`. One
    that was closed before with no cause gets the `rows` one it counts as having."""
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
    """Free what the takedowns of `roots` closed beside them, for each root that has a block and
    none that stands: every id `made_from` one closed, and each v2 version that the run closed because
    it holds a withdrawn source row (`v2_versions.ROWS_PREFIX`). One of those with equal rows to the
    root's, or whose rows no digest tells, stays closed, since a build that gives it again gives the
    withdrawn figures. A root is blocked under its `cv_`, or for a v1 version under its dataset."""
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
    """Free each `rows` cause that the closed `ids` have from one of `roots` or from their own
    takedown. One from another takedown stands."""
    _record_unrecorded(tx, ids, set_by=freed_by, named=True)
    tx.execute(
        "UPDATE datasets.takedown_cause SET freed_at = clock_timestamp(), freed_by = %s, "
        "free_reason = %s WHERE freed_at IS NULL AND why = 'rows' AND closed = ANY(%s) "
        "AND (root = closed OR root = ANY(%s))",
        (freed_by, reason, sorted(ids), sorted(roots)),
    )


def freed_at(tx: Transaction, ids: Collection[str]) -> dict[str, datetime]:
    """When the last lift freed each closed id of `ids` whose every cause is freed. An id that is
    left out may not be issued: a cause stands, or it is not closed."""
    rows = tx.fetch_all(
        "SELECT id, freed_at FROM (SELECT id, datasets.takedown_freed_at(id) AS freed_at "
        "FROM unnest(%s::text[]) AS given(id)) f WHERE freed_at IS NOT NULL",
        (sorted(set(ids)),),
    )
    return {cast(str, row["id"]): cast(datetime, row["freed_at"]) for row in rows}


def may_end(tx: Transaction, closed_id: str, build: Build) -> bool:
    """Whether the causes let `build` issue the closed `closed_id` again. Rows of a cut can come from
    a source that dropped the rest, and such a build cannot tell that the version cut from is
    withdrawn. So a build that does not know its source needs a lift that named the id, which a
    freed `rows` cause says. It writes nothing, and is `False` for an id that is not closed, and
    for one with a block on its dataset or on that of a version that closed it."""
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
    """The withdrawal that refuses a build of a cut whose uncut rows have the ids `uncut`, if any.
    A dataset that leaves party totals out issues no version of its uncut rows, so no build ends
    their withdrawal under its id. One that a lift named (`may_end`), and before which the build
    did not read, refuses the cut no more. Naming the uncut id is enough, without the cut's: the
    cut was closed only because it was made from those rows, and the operator said that they are
    right. It holds for every later cut of them, until another takedown closes the id."""
    build = Build(read_at=read_at, knows_source=False)
    for withdrawal in withdrawals_of(tx, sorted(uncut)):
        if not may_end(tx, withdrawal.version_id, build):
            return withdrawal
    return None


def standing(tx: Transaction, ids: Collection[str]) -> dict[str, list[Cause]]:
    """The causes that keep each closed id of `ids` closed, by id. An id with no cause has the
    `rows` one it counts as having, and one whose every cause is freed is left out."""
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
    """Every id closed now that the takedowns of `roots` closed, or that is a version of
    `datasets`. A takedown writes all its rows at one instant, which finds those with no cause."""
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
    """Every id closed now that the takedown of `root` closed, one without a cause included."""
    rows = tx.fetch_all(
        "SELECT closed FROM datasets.takedown_cause WHERE root = %s "
        "UNION SELECT version_id FROM datasets.withdrawal WHERE withdrawn_by = ANY(%s)",
        (root, [f"{prefix}{root}" for prefix in INHERITED]),
    )
    return closed(tx, {cast(str, row["closed"]) for row in rows})


def issued_again(tx: Transaction, ids: Collection[str]) -> set[str]:
    """Those of `ids` that a build issued again after a takedown, and that are not closed now."""
    rows = tx.fetch_all(
        "SELECT DISTINCT closed FROM datasets.withdrawal_ended WHERE closed = ANY(%s)",
        (sorted(ids),),
    )
    ended = {cast(str, row["closed"]) for row in rows}
    return ended - closed(tx, ended)


def takedown_ids(tx: Transaction, root: str, ids: Collection[str]) -> dict[str, IdState]:
    """The state of every id that belongs to the takedown of `root`: `ids`, those it closes now, and
    each id with a cause from it, whenever that was written. What a takedown reports of its ids,
    its exit status and its state come from this one read."""
    rows = tx.fetch_all(
        "SELECT n.id, CASE WHEN g.closed_at IS NULL THEN 'public' "
        "WHEN datasets.takedown_freed_at(n.id) IS NULL THEN 'closed' ELSE 'freed' END AS state, "
        "EXISTS (SELECT 1 FROM datasets.withdrawal_ended e WHERE e.closed = n.id) AS reissued, "
        "EXISTS (SELECT 1 FROM datasets.takedown_cause c WHERE c.closed = n.id AND c.root = %s "
        "AND c.set_at >= g.closed_at) AS recorded, "
        "COALESCE((SELECT bool_and(c.why = 'made_from' AND c.root = %s "
        "AND COALESCE(c.free_reason = %s, false)) FROM datasets.takedown_cause c "
        "WHERE c.closed = n.id AND c.set_at >= g.closed_at), false) AS corrected "
        "FROM (SELECT unnest(%s::text[]) AS id UNION "
        "SELECT closed FROM datasets.takedown_cause WHERE root = %s) n LEFT JOIN LATERAL ("
        "SELECT w.withdrawn_at AS closed_at FROM datasets.withdrawal w WHERE w.version_id = n.id "
        "UNION ALL SELECT x.revoked_at FROM datasets.version_revocation x "
        "WHERE x.subject_id = split_part(n.id, '@', 1) "
        "AND x.content_version = split_part(n.id, '@', 2)) g ON true ORDER BY n.id",
        (root, root, SOURCE_CORRECTED, sorted({root, *ids}), root),
    )
    return {
        cast(str, row["id"]): IdState(
            state=cast(State, row["state"]),
            reissued=bool(row["reissued"]),
            recorded=bool(row["recorded"]),
            corrected=bool(row["corrected"]),
        )
        for row in rows
    }


def reopened(tx: Transaction) -> set[str]:
    """Every id that a lift freed or a build issued again and that no cause keeps closed. A takedown
    that names one needs `--again`."""
    rows = tx.fetch_all(
        "SELECT closed FROM datasets.withdrawal_ended UNION "
        "SELECT closed FROM datasets.takedown_cause WHERE freed_at IS NOT NULL"
    )
    named = {cast(str, row["closed"]) for row in rows}
    return (named - closed(tx, named)) | freed_at(tx, named).keys()


def root_blocked(tx: Transaction, root: str) -> bool:
    """Whether a block that the takedown of `root` set stands."""
    row = tx.fetch_one(
        "SELECT 1 AS stands FROM datasets.dataset_block b WHERE b.lifted_at IS NULL "
        "AND %s IN (b.version_id, b.dataset_id || '@' || b.version_id) LIMIT 1",
        (root,),
    )
    return row is not None


def blocked_by(tx: Transaction, ids: Collection[str]) -> dict[str, list[str]]:
    """The blocked datasets that keep a build from ending the closing of each of `ids`
    (`datasets.takedown_blocks`): its own, or that of a version that closed it."""
    found: dict[str, list[str]] = {}
    for row in tx.fetch_all(
        "SELECT given.id, b.dataset_id FROM unnest(%s::text[]) AS given(id) "
        "CROSS JOIN LATERAL datasets.takedown_blocks(given.id) AS b(dataset_id) ORDER BY 1, 2",
        (sorted(set(ids)),),
    ):
        found.setdefault(cast(str, row["id"]), []).append(cast(str, row["dataset_id"]))
    return found


def end(tx: Transaction, closed_id: str, *, read_at: datetime, job: str) -> bool:
    """End the withdrawal or the revocation of `closed_id` for the build `job`, which began reading
    at `read_at`, and move it to the history (`datasets.end_withdrawal`). Return `False`, with the
    id as closed as it was, unless every cause is freed, the build began after the last lift, and
    no block stands on the dataset of the id or of a version that closed it.
    The caller holds the retention lock, writes the version in the same transaction, and has
    checked the blocks and the inputs itself."""
    row = tx.fetch_one(
        "SELECT datasets.end_withdrawal(%s, %s::timestamptz, %s) AS ended",
        (closed_id, read_at, job),
    )
    return row is not None and bool(row["ended"])


def last_withdrawal(tx: Transaction, version_id: str) -> Withdrawal | None:
    """The last withdrawal of `version_id` that ended, or `None`."""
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
    "issued_again",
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
