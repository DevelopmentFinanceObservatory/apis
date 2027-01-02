"""The memo rows of kind `definition` that keep each dataset an answer names.

A row is keyed by `spec_` id and its payload hashes to that key. It is served only before
`expires_at` on the database clock, and every answer naming the dataset keeps that at least 12
months ahead. A write replaces a differing payload, which repairs a row stored in another form.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, cast

from dfo_apis.stores.database.errors import DeadlinePassed
from dfo_apis.stores.database.store import Transaction

KIND = "definition"
# A renewal adds this to the retention, so daily throttling never shortens it.
_RENEWAL = "1 day"
_RETENTION = "12 months"
_EXPIRY = f"now() + interval '{_RETENTION}' + interval '{_RENEWAL}'"
# Two-key advisory locks, apart from the one-key space and other modules' classes.
_DEFINITION_LOCK_CLASS = 0x4446_4446  # "DFDF" packed into an int4


def lock_key(dataset_id: str) -> int:
    return int.from_bytes(hashlib.sha256(dataset_id.encode()).digest()[:4], "big", signed=True)


def _lock_ids(tx: Transaction, dataset_ids: Collection[str]) -> None:
    """Lock every id in key order, stored or not, before any row is touched, so writers never
    deadlock.
    """
    keys = sorted({lock_key(dataset_id) for dataset_id in dataset_ids})
    if keys:
        tx.execute(
            "SELECT count(pg_advisory_xact_lock(%s, key)) FROM unnest(%s::int4[]) AS key",
            (_DEFINITION_LOCK_CLASS, keys),
        )


def bound_statement(tx: Transaction, deadline: float | None) -> None:
    """Set `statement_timeout` to what `deadline` leaves, rounded up so it never cancels early.

    Raises `DeadlinePassed`.
    """
    if deadline is None:
        return
    left = deadline - time.monotonic()
    if left <= 0:
        raise DeadlinePassed("the deadline passed before the statement")
    remaining_ms = math.ceil(left * 1000)
    tx.execute("SELECT set_config('statement_timeout', %s, true)", (f"{remaining_ms}ms",))


LAST_USED_THROTTLE = timedelta(days=1)


@dataclass(frozen=True)
class DefinitionRow:
    identity_version: str | int
    definition: Mapping[str, Any]


def write_definition_rows(
    tx: Transaction, rows: Mapping[str, DefinitionRow], *, deadline: float | None = None
) -> None:
    """Insert or update the rows, locked and in id order. Raises `DeadlinePassed`, writing nothing."""
    if not rows:
        return
    bound_statement(tx, deadline)
    _lock_ids(tx, rows)
    payloads = {
        dataset_id: {"identity_version": row.identity_version, "definition": row.definition}
        for dataset_id, row in rows.items()
    }
    tx.execute(
        f"""
        INSERT INTO datasets.memo (key_hash, kind, payload, datasets, versions_hash, expires_at)
        SELECT key, %s, convert_to(value::text, 'UTF8'), '{{}}', '',
               {_EXPIRY}
          FROM jsonb_each(%s::jsonb)
         ORDER BY key
        ON CONFLICT (key_hash) DO UPDATE
           SET expires_at = excluded.expires_at, payload = excluded.payload
         WHERE memo.kind = %s
           AND (memo.expires_at < now() + interval '{_RETENTION}'
                OR memo.payload <> excluded.payload)
        """,
        (KIND, json.dumps(payloads), KIND),
    )


def read_definition_row(tx: Transaction, dataset_id: str) -> DefinitionRow | None:
    """None for a missing or expired row."""
    row = tx.fetch_one(
        "SELECT convert_from(payload, 'UTF8') AS payload FROM datasets.memo "
        "WHERE key_hash = %s AND kind = %s AND expires_at > now()",
        (dataset_id, KIND),
    )
    if row is None:
        return None
    payload = json.loads(cast(str, row["payload"]))
    return DefinitionRow(
        identity_version=payload["identity_version"], definition=payload["definition"]
    )


Canonical = Callable[[str, object], Mapping[str, Any] | None]
"""Returns the definition a row should hold, or None when it defines no dataset."""


def _rewrite_payloads(tx: Transaction, payloads: Mapping[str, Mapping[str, Any]]) -> None:
    if not payloads:
        return
    tx.execute(
        """
        UPDATE datasets.memo SET payload = convert_to(rewritten.value::text, 'UTF8')
          FROM jsonb_each(%s::jsonb) AS rewritten(key, value)
         WHERE kind = %s AND key_hash = rewritten.key
        """,
        (json.dumps(payloads), KIND),
    )


@dataclass(frozen=True)
class RepairedRows:
    checked: int
    rewritten: int
    deleted: int
    after: str | None


def repair_definition_rows(
    tx: Transaction,
    canonical: Canonical,
    *,
    after: str,
    limit: int,
    write: bool = True,
) -> RepairedRows:
    """Rewrite or delete up to `limit` version 2 rows whose definition is not canonical.

    Locked rows are skipped, so a second run checks them. `write` false only counts.
    """
    rows = tx.fetch_all(
        """
        SELECT key_hash, convert_from(payload, 'UTF8') AS payload FROM datasets.memo
         WHERE kind = %s AND key_hash > %s
           AND convert_from(payload, 'UTF8')::jsonb ->> 'identity_version' = '2'
         ORDER BY key_hash LIMIT %s FOR UPDATE SKIP LOCKED
        """,
        (KIND, after, limit),
    )
    if not rows:
        return RepairedRows(checked=0, rewritten=0, deleted=0, after=None)
    rewrites: dict[str, dict[str, Any]] = {}
    failing: list[str] = []
    for row in rows:
        key = cast(str, row["key_hash"])
        definition = json.loads(cast(str, row["payload"]))["definition"]
        held = canonical(key, definition)
        if held is None:
            failing.append(key)
        elif held != definition:
            rewrites[key] = {"identity_version": 2, "definition": dict(held)}
    if write:
        _rewrite_payloads(tx, rewrites)
    if write and failing:
        tx.execute(
            "DELETE FROM datasets.memo WHERE kind = %s AND key_hash = ANY(%s)", (KIND, failing)
        )
    return RepairedRows(
        checked=len(rows),
        rewritten=len(rewrites),
        deleted=len(failing),
        after=cast(str, rows[-1]["key_hash"]),
    )


def derived_definitions(tx: Transaction, *, after: str, limit: int) -> list[tuple[str, list[Any]]]:
    rows = tx.fetch_all(
        f"""
        SELECT id, array_agg(document::text) AS documents FROM (
            SELECT spec_id AS id, convert_from(identity_bytes, 'UTF8')::jsonb AS document
              FROM datasets.spec_registry WHERE identity_version = '2' AND spec_id > %s
            UNION
            SELECT key_hash, convert_from(payload, 'UTF8')::jsonb -> 'definition'
              FROM datasets.memo
             WHERE kind = '{KIND}' AND key_hash > %s
               AND convert_from(payload, 'UTF8')::jsonb ->> 'identity_version' = '2'
        ) AS stored
         WHERE jsonb_typeof(document) = 'object' AND document ? 'inputs'
         GROUP BY id ORDER BY id LIMIT %s
        """,
        (after, after, limit),
    )
    return [
        (cast(str, row["id"]), [json.loads(text) for text in cast(list[str], row["documents"])])
        for row in rows
    ]


def delete_expired_rows(tx: Transaction, *, limit: int) -> int:
    """Delete expired `datasets.memo` rows of any kind, skipping locked ones."""
    rows = tx.fetch_all(
        """
        DELETE FROM datasets.memo WHERE key_hash IN (
            SELECT key_hash FROM datasets.memo
             WHERE expires_at <= now()
             ORDER BY expires_at LIMIT %s FOR UPDATE SKIP LOCKED
        ) RETURNING 1
        """,
        (limit,),
    )
    return len(rows)
