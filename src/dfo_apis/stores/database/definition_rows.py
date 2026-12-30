"""Definition rows: the memo rows of kind `definition` that keep each dataset an answer names.

A row is keyed by the dataset's `spec_` id, and its payload is `{identity_version, definition}`
as Search minted the definition. A row is served only while its `expires_at` is later than
`now()` on the database clock; an expired row stays stored, unserved. Every answer naming the
dataset leaves the expiry at least 12 months on: a write renews a
row expiring within 12 months to 12 months and a day on, so a row renewed at most daily never
lapses short of 12 months after the last answer. A row's payload is the canonical document
whose hash is its key: at identity version 2 the public form `/v2` reads. A write replaces a
stored payload that differs, so a row stored in another form is repaired the next time an answer
names its dataset. `repair_definition_rows` rewrites an identity version 2 row whose canonical
form hashes to its key to that form and deletes the rows that define no dataset. The
memo's cleanup leaves the rows alone:
`answer_memo.delete_expired_memos` skips them, and `answer_memo.purge` cannot match them,
because they have no question and name no dataset in `datasets`. The daily delete of unused
definitions removes expired rows (`delete_expired_definition_rows`) and the dataset rows of
unused definitions. A `/v2` read route serves a dataset from its row on a registry miss and
writes nothing (`dfo_apis.v2.known.known_definition`). A request that needs a registry row
promotes it (`dfo_apis.v2.builds.stored_dataset`). Route 4 writes the row of every dataset id
an event names before it sends the event (`dfo_apis.v2.naming`).

A write given a deadline runs its statement under a `statement_timeout` of the time that
deadline leaves, and is not started past it (`bound_statement`). Route 4 passes its answer's
hard deadline.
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
# Renewing a row at most daily keeps repeat answers from rewriting it on every request. A
# renewal adds this period to the retention, so a row left unrenewed for up to a day still
# lasts the retention from the last answer.
_RENEWAL = "1 day"
_RETENTION = "12 months"
_EXPIRY = f"now() + interval '{_RETENTION}' + interval '{_RENEWAL}'"
# Two-key advisory locks live apart from the one-key space and from the classes
# `version_store`, `description_store` and `v2_versions` use.
_DEFINITION_LOCK_CLASS = 0x4446_4446  # "DFDF" packed into an int4


def lock_key(dataset_id: str) -> int:
    """The second key of `dataset_id`'s advisory lock under `_DEFINITION_LOCK_CLASS`: the first
    four bytes of the SHA-256 of the id, as a signed int4."""
    return int.from_bytes(hashlib.sha256(dataset_id.encode()).digest()[:4], "big", signed=True)


def _lock_ids(tx: Transaction, dataset_ids: Collection[str]) -> None:
    """Take the advisory lock of each id of `dataset_ids` until `tx` ends, in one statement in
    key order, so every writer of definition rows serialises on an id, stored or not, before
    it locks or inserts the row, and two writers take shared keys in the same order."""
    keys = sorted({lock_key(dataset_id) for dataset_id in dataset_ids})
    if keys:
        tx.execute(
            "SELECT count(pg_advisory_xact_lock(%s, key)) FROM unnest(%s::int4[]) AS key",
            (_DEFINITION_LOCK_CLASS, keys),
        )


def bound_statement(tx: Transaction, deadline: float | None) -> None:
    """Set the transaction's `statement_timeout` to the time `deadline`, a `time.monotonic`
    instant, leaves, rounded up to a millisecond. So the server cancels no statement before
    `deadline`, and `LiveDatasetStore.transaction` reads the cancellation as the deadline's. No
    deadline sets nothing.

    Raises:
        DeadlinePassed: `deadline` has passed.
    """
    if deadline is None:
        return
    left = deadline - time.monotonic()
    if left <= 0:
        raise DeadlinePassed("the deadline passed before the statement")
    remaining_ms = math.ceil(left * 1000)
    tx.execute("SELECT set_config('statement_timeout', %s, true)", (f"{remaining_ms}ms",))


LAST_USED_THROTTLE = timedelta(days=1)
"""The least time between two writes of a dataset's `last_used_at` by a use: a route 8 request
or an answer naming the dataset."""


@dataclass(frozen=True)
class DefinitionRow:
    """A dataset's definition as Search minted it: the identity version the definition states
    (`"spec1"` or `2`) and the canonical document whose hash is the dataset's id."""

    identity_version: str | int
    definition: Mapping[str, Any]


def write_definition_rows(
    tx: Transaction, rows: Mapping[str, DefinitionRow], *, deadline: float | None = None
) -> None:
    """Insert the rows by dataset id in one statement, or update the rows that exist.

    Each id's advisory lock is taken first (`_lock_ids`), and rows are inserted in id order,
    so two writers serialise on a shared id, stored or not, in the same order. A row
    expiring within the retention, expired or not, is renewed, and a row whose payload differs
    from the written one takes the written payload and is renewed. A `spec_` id hashes exactly
    one canonical document, so replacing a payload leaves a good row as it was and repairs a row
    stored in another form.

    Under `deadline`, a `time.monotonic` instant, the statement's `statement_timeout` is the
    time it leaves (`bound_statement`).

    Raises:
        DeadlinePassed: `deadline` passed before the statement, and nothing is written.
    """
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
    """The definition row of `dataset_id`, or `None` when no row is stored or the row has
    expired on the database clock."""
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
"""The definition a version 2 row keyed by the first argument should hold, given its stored
definition: that definition when it defines the key, another to rewrite it to, or `None` when it
defines no dataset (`dfo_apis.stores.specs.identity.canonical_row`)."""


def _rewrite_payloads(tx: Transaction, payloads: Mapping[str, Mapping[str, Any]]) -> None:
    """Replace the payload of each definition row keyed in `payloads`, keeping its expiry."""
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
    """What one `repair_definition_rows` call found among the rows it checked, and the last
    key it checked, `None` once no row is left."""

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
    """Check up to `limit` identity version 2 rows keyed after `after`, in key order, expired or
    not. `canonical(key, definition)` gives the definition the row should hold: the row's own
    leaves it as it is, another one rewrites the row's payload to it, keeping its expiry, and
    `None` deletes the row. With `write` false nothing is written and the counts are what a
    write would do.

    Rows another transaction has locked are skipped, so a second run checks them."""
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
    """Up to `limit` dataset ids keyed after `after`, in id order, each with the identity
    version 2 derived definitions stored for it: its registry bytes and its definition row,
    expired or not, a document with `inputs` in either."""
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


def delete_expired_definition_rows(tx: Transaction, *, limit: int) -> int:
    """Delete up to `limit` definition rows past their `expires_at`, the earliest first, and
    return how many. Rows another transaction has locked are left for the next call."""
    rows = tx.fetch_all(
        """
        DELETE FROM datasets.memo WHERE key_hash IN (
            SELECT key_hash FROM datasets.memo
             WHERE kind = %s AND expires_at <= now()
             ORDER BY expires_at LIMIT %s FOR UPDATE SKIP LOCKED
        ) RETURNING 1
        """,
        (KIND, limit),
    )
    return len(rows)
