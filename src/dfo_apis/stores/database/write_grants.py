"""Object names a writer registers before writing under a version's `{cv}/` prefix.

Registration takes the shared retention lock and the version and input write locks, and takedown the
exclusive ones, so takedown either finds a name or the writer gets the withdrawal instead of a
grant. Call `register` before any other lock: retention, then write, then row. Only `register`
builds a `WriteGrant`. Orphaned working-tier names are deleted only after the bucket's lifecycle
rule has removed their objects; pinned ones stay.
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

_LOCK_PREFIX = "version-write:"


class WriteNotGranted(PermissionError):
    def __init__(self, *, version_id: str, tier: str, object_name: str) -> None:
        super().__init__(f"no write of {tier} {object_name!r} is registered for {version_id}")
        self.version_id = version_id
        self.tier = tier
        self.object_name = object_name


@dataclass(frozen=True)
class WriteGrant:
    version_id: str
    tier: WriteTier
    names: frozenset[str]

    def require(self, object_name: str, *, tier: str) -> None:
        """Raises `WriteNotGranted`."""
        if tier != self.tier or object_name not in self.names:
            raise WriteNotGranted(version_id=self.version_id, tier=tier, object_name=object_name)


@dataclass(frozen=True)
class RegisteredWrite:
    version_id: str
    tier: WriteTier
    object_name: str
    inputs: tuple[str, ...]


def lock_version_writes(tx: Transaction, version_ids: Collection[str]) -> None:
    """Locks in id order."""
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
    """Register `names`, returning the grant, or the withdrawal of the version or an input.

    Call before any other lock in `tx`. A withdrawal `build` may end does not refuse. Raises
    `ValueError` for a name outside `{version_id}/`.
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
    """Includes versions that named it as an input."""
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
    rows = tx.fetch_all(
        "SELECT tier, object_name FROM datasets.version_write "
        "WHERE (version_id = %s OR inputs @> ARRAY[%s]::text[]) AND registered_at > %s",
        (version_id, version_id, since),
    )
    return {(cast(str, row["tier"]), cast(str, row["object_name"])) for row in rows}


def earliest_registration(
    tx: Transaction, version_id: str, tier: WriteTier, names: Collection[str]
) -> datetime | None:
    """None when a name has no registration. Every object under `names` was created at or after
    this.
    """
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
    """Re-register stale names, by delete and insert since the runtime role cannot UPDATE.

    The caller has the version's lock and deletes their objects before committing, so later objects
    are newer than the registration.
    """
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


# A working-tier registration `w` no writer needs. A build attempt keeps its claim while its job is
# `running` at that attempt, even with a lapsed lease; other names need a version row.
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
    rows = tx.fetch_all(
        "SELECT DISTINCT w.version_id FROM datasets.version_write w "
        f"WHERE {_ORPHANED} ORDER BY w.version_id LIMIT %s",
        (older_than, limit),
    )
    return [cast(str, row["version_id"]) for row in rows]


def delete_orphaned(tx: Transaction, version_id: str, *, older_than: timedelta) -> int:
    """Delete under the version and input locks, so a withdrawal committed first keeps them."""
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
