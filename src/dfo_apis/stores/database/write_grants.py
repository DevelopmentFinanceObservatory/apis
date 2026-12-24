"""Rows of `datasets.version_write` (`1017_v2_version_write.sql`): the object names a writer
registers before it writes under a version's `{cv}/` prefix.

`register` takes the retention lock shared (`v2_versions.lock_retention`), then the advisory
lock of the version, and of each input a derived build names, in id order, reads their
withdrawals (`v2_versions.get_withdrawal`), and inserts one row per name. Takedown takes the
retention lock exclusive and the same write locks (`lock_version_writes`) before it inserts the
withdrawals of its closure, so the two serialise: a registration that commits first is one
takedown finds and tombstones, and one that comes second reads the withdrawal of the version
or of a direct input and gets it back in place of a grant. Each caller calls `register` before
any other lock in its transaction, so the order is always retention lock, write lock, then row
lock.

`WriteGrant` is what `named.NamedObjects.create` and `named.NamedCopies.copy` require: the
version, the bucket tier and the exact names registered. Only `register` constructs one in the
service. The store refuses a name or tier the grant does not list (`WriteGrant.require`).

A registration outlives its writer while the version or an input it names is withdrawn, or the
version has a row. `orphaned_versions` and `delete_orphaned` remove the rest of the working
tier's: the names of a `cv_` with no version row and no withdrawal of it or of its inputs,
registered more than the caller's age ago, once the attempt that registered each name lacks its
job's claim. The caller passes an age past which the working bucket's lifecycle rule has
deleted the objects under those names, so a takedown of an input still finds the names of a
finished derived attempt while its objects can still contain the input's data. The pinned
bucket has no age rule, so a pinned registration stays until a version row or a withdrawal
answers for it.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, cast

from dfo_apis.stores.database import takedown_causes, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import Withdrawal

type WriteTier = Literal["working", "pinned"]

# The namespace of the advisory lock key, apart from the other keyed locks.
_LOCK_PREFIX = "version-write:"


class WriteNotGranted(PermissionError):
    """A create or copy named an object, or a bucket tier, its grant does not list."""

    def __init__(self, *, version_id: str, tier: str, object_name: str) -> None:
        super().__init__(f"no write of {tier} {object_name!r} is registered for {version_id}")
        self.version_id = version_id
        self.tier = tier
        self.object_name = object_name


@dataclass(frozen=True)
class WriteGrant:
    """The names registered for writing under `version_id` in the `tier` bucket."""

    version_id: str
    tier: WriteTier
    names: frozenset[str]

    def require(self, object_name: str, *, tier: str) -> None:
        """Raise `WriteNotGranted` unless the grant lists `object_name` in `tier`."""
        if tier != self.tier or object_name not in self.names:
            raise WriteNotGranted(version_id=self.version_id, tier=tier, object_name=object_name)


@dataclass(frozen=True)
class RegisteredWrite:
    """One registered name: its version, tier and the inputs its writer named."""

    version_id: str
    tier: WriteTier
    object_name: str
    inputs: tuple[str, ...]


def lock_version_writes(tx: Transaction, version_ids: Collection[str]) -> None:
    """Take the advisory lock of each of `version_ids`, in id order, until the transaction
    ends."""
    for version_id in sorted(set(version_ids)):
        tx.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (_LOCK_PREFIX + version_id,)
        )


def register(
    tx: Transaction,
    version_id: str,
    tier: WriteTier,
    names: Collection[str],
    inputs: Collection[str] = (),
    *,
    build: takedown_causes.Build | None = None,
) -> WriteGrant | Withdrawal:
    """Register `names` for writing under `version_id` in the `tier` bucket and return the
    grant, or the withdrawal (`v2_versions.get_withdrawal`) of `version_id`, else of the first
    of `inputs` by id, when one is withdrawn, with nothing registered. It takes the retention
    lock shared (`v2_versions.lock_retention`), then the write lock of the version and of each
    input, so call it before any other lock in `tx`. A withdrawal of `version_id` that `build` may
    end (`takedown_causes.may_end`) does not refuse it. It stands until the build is published, so
    one that fails before that leaves the version withdrawn.

    Raises:
        ValueError: A name lies outside `{version_id}/`.
    """
    prefix = version_id + "/"
    for name in names:
        if not name.startswith(prefix):
            raise ValueError(f"{name!r} lies outside {prefix}")
    input_ids = sorted(set(inputs) - {version_id})
    v2_versions.lock_retention(tx)
    lock_version_writes(tx, [version_id, *input_ids])
    own = v2_versions.get_withdrawal(tx, version_id)
    if own is not None and not (
        build is not None and takedown_causes.may_end(tx, version_id, build)
    ):
        return own
    for withdrawal in v2_versions.withdrawals_of(tx, input_ids):
        return withdrawal
    ordered = sorted(set(names))
    if not ordered:
        return WriteGrant(version_id=version_id, tier=tier, names=frozenset())
    tx.execute(
        "INSERT INTO datasets.version_write (version_id, tier, object_name, inputs) "
        "SELECT %s, %s, name, %s FROM unnest(%s::text[]) AS name "
        "ON CONFLICT (version_id, tier, object_name) DO NOTHING",
        (version_id, tier, input_ids, ordered),
    )
    return WriteGrant(version_id=version_id, tier=tier, names=frozenset(ordered))


def registered_writes(tx: Transaction, version_id: str) -> list[RegisteredWrite]:
    """The names registered under `version_id`, and under every version that named it as an
    input, by version, tier and name."""
    rows = tx.fetch_all(
        "SELECT version_id, tier, object_name, inputs FROM datasets.version_write "
        "WHERE version_id = %s OR inputs @> ARRAY[%s]::text[] "
        "ORDER BY version_id, tier, object_name",
        (version_id, version_id),
    )
    return [
        RegisteredWrite(
            version_id=cast(str, row["version_id"]),
            tier=cast(WriteTier, row["tier"]),
            object_name=cast(str, row["object_name"]),
            inputs=tuple(cast(list[str], row["inputs"])),
        )
        for row in rows
    ]


def registered_since(tx: Transaction, version_id: str, since: datetime) -> set[tuple[str, str]]:
    """The (tier, name) of each name `registered_writes` gives that was registered after `since`."""
    rows = tx.fetch_all(
        "SELECT tier, object_name FROM datasets.version_write "
        "WHERE (version_id = %s OR inputs @> ARRAY[%s]::text[]) AND registered_at > %s",
        (version_id, version_id, since),
    )
    return {(cast(str, row["tier"]), cast(str, row["object_name"])) for row in rows}


def earliest_registration(
    tx: Transaction, version_id: str, tier: WriteTier, names: Collection[str]
) -> datetime | None:
    """The earliest `registered_at` of `names` under `version_id` in `tier`, or `None` when
    one of them has no registration. A writer registers a name before it creates the object,
    and `renew_stale` moves the time only once the object under the name is deleted, so every
    object under `names` was created at or after this."""
    wanted = sorted(set(names))
    row = tx.fetch_one(
        "SELECT count(*) AS registered, min(registered_at) AS earliest "
        "FROM datasets.version_write "
        "WHERE version_id = %s AND tier = %s AND object_name = ANY (%s::text[])",
        (version_id, tier, wanted),
    )
    if row is None or cast(int, row["registered"]) != len(wanted):
        return None
    return cast(datetime, row["earliest"])


def renew_stale(
    tx: Transaction,
    version_id: str,
    tier: WriteTier,
    names: Collection[str],
    *,
    older_than: timedelta,
) -> list[str]:
    """Register again, at the database clock, each of `names` under `version_id` in `tier`
    registered more than `older_than` ago, and return those names in order. Registrations are
    inserted and deleted, never updated (`1017_v2_version_write.sql` revokes UPDATE from the
    runtime role), so each stale row is deleted and inserted again with its inputs. The caller
    has taken the version's advisory lock (`register`, in the same transaction) and deletes the
    objects under the returned names before the transaction commits, so a later object under
    one is created after its new `registered_at`."""
    rows = tx.fetch_all(
        "DELETE FROM datasets.version_write "
        "WHERE version_id = %s AND tier = %s AND object_name = ANY (%s::text[]) "
        "AND registered_at <= now() - %s::interval RETURNING object_name, inputs",
        (version_id, tier, sorted(set(names)), older_than),
    )
    for row in rows:
        tx.execute(
            "INSERT INTO datasets.version_write (version_id, tier, object_name, inputs) "
            "VALUES (%s, %s, %s, %s)",
            (version_id, tier, row["object_name"], row["inputs"]),
        )
    return sorted(cast(str, row["object_name"]) for row in rows)


# A registration, as `w`, no writer needs: it is in the working tier, its version has no row,
# neither it nor an input it names is withdrawn, it was registered
# more than the statement's interval ago, and the attempt that registered it lacks its job's
# claim. A build attempt's names sit under
# `{cv}/{job_id}.{attempt}/` (`files.attempt_prefix`), and the attempt has the claim while the
# job row is `running` at that attempt, lapsed lease or not, until the job store settles it. Any
# other name, such as a kept file under `{cv}/kept/{sha}/`, has no attempt and needs a version row to
# be written.
_ORPHANED = (
    "w.tier = 'working' AND w.registered_at < now() - %s::interval "
    "AND NOT EXISTS (SELECT 1 FROM datasets.v2_version v WHERE v.id = w.version_id) "
    "AND NOT EXISTS (SELECT 1 FROM unnest(array_append(w.inputs, w.version_id)) AS r(id) "
    f"WHERE {v2_versions.withdrawn_condition('r.id')}) "
    "AND NOT EXISTS (SELECT 1 FROM datasets.operation o WHERE o.state = 'running' "
    "AND o.id = split_part(split_part(w.object_name, '/', 2), '.', 1) "
    "AND o.attempt_count::text = split_part(split_part(w.object_name, '/', 2), '.', 2))"
)


def orphaned_versions(tx: Transaction, *, older_than: timedelta, limit: int) -> list[str]:
    """Up to `limit` versions, by id, with a registration no writer needs (`_ORPHANED`),
    registered more than `older_than` ago."""
    rows = tx.fetch_all(
        "SELECT DISTINCT w.version_id FROM datasets.version_write w "
        f"WHERE {_ORPHANED} ORDER BY w.version_id LIMIT %s",
        (older_than, limit),
    )
    return [cast(str, row["version_id"]) for row in rows]


def delete_orphaned(tx: Transaction, version_id: str, *, older_than: timedelta) -> int:
    """Delete the registrations of `version_id` no writer needs (`_ORPHANED`), registered more
    than `older_than` ago, under the
    advisory lock of the version and of every input its rows name, which a registration and a
    takedown take, so a withdrawal committed first keeps them. Return how many it deleted."""
    inputs = tx.fetch_all(
        "SELECT DISTINCT unnest(inputs) AS input FROM datasets.version_write WHERE version_id = %s",
        (version_id,),
    )
    lock_version_writes(tx, [version_id, *(cast(str, row["input"]) for row in inputs)])
    deleted = tx.fetch_all(
        f"DELETE FROM datasets.version_write w WHERE w.version_id = %s AND {_ORPHANED} RETURNING 1",
        (version_id, older_than),
    )
    return len(deleted)


__all__ = [
    "RegisteredWrite",
    "WriteGrant",
    "WriteNotGranted",
    "WriteTier",
    "delete_orphaned",
    "earliest_registration",
    "lock_version_writes",
    "orphaned_versions",
    "register",
    "registered_since",
    "registered_writes",
    "renew_stale",
]
