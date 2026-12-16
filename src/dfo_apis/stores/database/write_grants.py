"""Rows of `datasets.version_write` (`1017_v2_version_write.sql`): the object names a writer
registers before it writes under a version's `{cv}/` prefix.

`register` takes the advisory lock of the version, and of each input a derived build names, in
id order, reads their withdrawals, and inserts one row per name. Takedown takes the same lock
(`lock_version_writes`) before it inserts a withdrawal, so the two serialise: a registration
that commits first is one takedown finds and tombstones, and one that comes second reads the
withdrawal and gets it back in place of a grant. Each caller calls `register` before any row
lock in its transaction, so the order is always advisory lock, then row lock.

`WriteGrant` is what `named.NamedObjects.create` and `named.NamedCopies.copy` require: the
version, the bucket tier and the exact names registered. Only `register` constructs one in the
service. The store refuses a name or tier the grant does not list (`WriteGrant.require`).

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, cast

from dfo_apis.stores.database import v2_versions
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
) -> WriteGrant | Withdrawal:
    """Register `names` for writing under `version_id` in the `tier` bucket and return the
    grant, or the withdrawal of `version_id`, else of the first of `inputs` by id, when one
    is withdrawn, with nothing registered. Call it before any row lock in `tx`.

    Raises:
        ValueError: A name lies outside `{version_id}/`.
    """
    prefix = version_id + "/"
    for name in names:
        if not name.startswith(prefix):
            raise ValueError(f"{name!r} lies outside {prefix}")
    input_ids = sorted(set(inputs) - {version_id})
    lock_version_writes(tx, [version_id, *input_ids])
    own = v2_versions.get_withdrawal(tx, version_id)
    if own is not None:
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


__all__ = [
    "RegisteredWrite",
    "WriteGrant",
    "WriteNotGranted",
    "WriteTier",
    "lock_version_writes",
    "register",
    "registered_writes",
]
