"""Definition rows: the memo rows of kind `definition` that keep each dataset an answer names.

A row is keyed by the dataset's `spec_` id, and its payload is `{identity_version, definition}`
as Search minted the definition. A row is served only while its `expires_at` is later than
`now()` on the database clock; an expired row stays stored, unserved. Every answer naming the
dataset leaves the expiry at least 12 months on: a write, or `confirm_definitions`, renews a
row expiring within 12 months to 12 months and a day on, so a row renewed at most daily never
lapses short of 12 months after the last answer. The memo's cleanup leaves the rows alone:
`answer_memo.delete_expired_memos` skips them, and `answer_memo.purge` cannot match them,
because they have no question and name no dataset in `datasets`. The daily delete of unused
definitions removes expired rows (`delete_expired_definition_rows`) and the dataset rows of
unused definitions. An answer naming a registered identity version 2 dataset whose dataset row
that delete removed writes the row from the registry's bytes (`confirm_definitions`), so the
id is known again. A `/v2` read route serves a dataset from its row on a registry miss and
writes nothing (`dfo_apis.v2.known.known_definition`); a request that needs a registry row
promotes it (`dfo_apis.v2.builds.stored_dataset`). Route 4 writes the row of every dataset id
an event names before it sends the event (`dfo_apis.v2.naming`).

`DFO_V2_DEFINITION_ROWS` turns the write on in Search (`search.engine.definition_rows`). It
changes production behaviour, so it is off by default.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, cast

from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction

KIND = "definition"
# Renewing a row at most daily keeps repeat answers from rewriting it on every request. A
# renewal adds this period to the retention, so a row left unrenewed for up to a day still
# lasts the retention from the last answer.
_RENEWAL = "1 day"
_RETENTION = "12 months"
_EXPIRY = f"now() + interval '{_RETENTION}' + interval '{_RENEWAL}'"


@dataclass(frozen=True)
class DefinitionRow:
    """A dataset's definition as Search minted it: the identity version the definition states
    (`"spec1"` or `2`) and the definition document."""

    identity_version: str | int
    definition: Mapping[str, Any]


def write_definition_rows(tx: Transaction, rows: Mapping[str, DefinitionRow]) -> None:
    """Insert the rows by dataset id in one statement, or renew the expiry of rows that exist.

    Rows are inserted in id order, so two writers lock shared rows in the same order. An
    existing row keeps its payload, since a `spec_` id hashes exactly one definition. A row
    expiring within the retention, expired or not, is renewed.
    """
    if not rows:
        return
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
           SET expires_at = excluded.expires_at
         WHERE memo.kind = %s
           AND memo.expires_at < now() + interval '{_RETENTION}'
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


def confirm_definitions(tx: Transaction, dataset_ids: Collection[str]) -> set[str]:
    """The ids of `dataset_ids` that have a definition: registered in `spec_registry` (an
    identity version 2 id with its dataset row), or with an unexpired row, which is renewed as
    `write_definition_rows` renews it. The daily delete removes the dataset row of an unused
    definition and leaves its registry row. An answer naming such an id is a use, so its row is
    written from the registry's bytes (`write_definition_rows`) and the id is confirmed.

    Rows are locked in id order, as `write_definition_rows` locks them.
    """
    if not dataset_ids:
        return set()
    ids = sorted(dataset_ids)
    rows = tx.fetch_all(
        f"""
        WITH renewed AS (
            UPDATE datasets.memo SET expires_at = {_EXPIRY}
             WHERE key_hash IN (
                   SELECT key_hash FROM datasets.memo
                    WHERE key_hash = ANY(%s) AND kind = %s AND expires_at > now()
                      AND expires_at < now() + interval '{_RETENTION}'
                    ORDER BY key_hash
                      FOR UPDATE)
        )
        SELECT id FROM unnest(%s::text[]) AS named(id)
         WHERE EXISTS (SELECT 1 FROM datasets.memo
                        WHERE key_hash = id AND kind = %s AND expires_at > now())
            OR EXISTS (SELECT 1 FROM datasets.spec_registry r
                        WHERE r.spec_id = id
                          AND (r.identity_version <> '2'
                               OR EXISTS (SELECT 1 FROM datasets.v2_dataset d
                                           WHERE d.dataset_id = id)))
        """,
        (ids, KIND, ids, KIND),
    )
    confirmed = {cast(str, row["id"]) for row in rows}
    if not (unconfirmed := sorted(set(ids) - confirmed)):
        return confirmed
    deleted = tx.fetch_all(
        "SELECT spec_id, identity_bytes FROM datasets.spec_registry "
        "WHERE spec_id = ANY(%s) AND identity_version = '2'",
        (unconfirmed,),
    )
    revived = {
        cast(str, row["spec_id"]): DefinitionRow(
            identity_version=2, definition=json.loads(cast(bytes, row["identity_bytes"]))
        )
        for row in deleted
    }
    write_definition_rows(tx, revived)
    return confirmed | revived.keys()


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


class DefinitionRows:
    """Search's writer, one per app. It borrows the shared Datasets pool on its first write
    and returns it on `aclose`."""

    def __init__(self) -> None:
        self._store: LiveDatasetStore | None = None
        # Writes run on worker threads, so the first ones race to borrow the pool.
        self._borrowing = threading.Lock()

    def _borrowed(self) -> LiveDatasetStore:
        with self._borrowing:
            if self._store is None:
                self._store = LiveDatasetStore(connections=shared_pool())
            return self._store

    def _write(self, rows: Mapping[str, DefinitionRow]) -> None:
        with self._borrowed().transaction() as tx:
            write_definition_rows(tx, rows)

    async def write(self, rows: Mapping[str, DefinitionRow]) -> None:
        """Write `rows`. Raises whatever the store raises."""
        await asyncio.to_thread(self._write, rows)

    def _confirm(self, dataset_ids: Collection[str]) -> set[str]:
        with self._borrowed().transaction() as tx:
            return confirm_definitions(tx, dataset_ids)

    async def confirm(self, dataset_ids: Collection[str]) -> set[str]:
        """The ids of `dataset_ids` that have a definition (`confirm_definitions`). Raises
        whatever the store raises."""
        return await asyncio.to_thread(self._confirm, dataset_ids)

    async def aclose(self) -> None:
        with self._borrowing:
            borrowed, self._store = self._store, None
        if borrowed is not None:
            await asyncio.to_thread(close_shared_pool)
