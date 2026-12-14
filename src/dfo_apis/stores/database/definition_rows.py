"""Definition rows: the memo rows of kind `definition` that keep each dataset an answer names.

A row is keyed by the dataset's `spec_` id, and its payload is `{identity_version, definition}`
as Search minted the definition. Every write sets the row's `expires_at` to 12 months on, the
retention of a definition after its last use. The memo's cleanup leaves the rows alone:
`answer_memo.delete_expired_memos` skips them, and `answer_memo.purge` cannot match them,
because they have no question and name no dataset in `datasets`. Route 8 reads a row on a
registry miss and promotes it (`dfo_apis.v2.builds`).

`DFO_V2_DEFINITION_ROWS` turns the write on in Search. It changes production behaviour, so it
is off by default.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction

KIND = "definition"
# Renewing a row at most daily keeps repeat answers from rewriting it on every request.
_RENEWAL = "1 day"
_RETENTION = "12 months"


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")
    v2_definition_rows: bool = False


def definition_rows_enabled() -> bool:
    """Whether `DFO_V2_DEFINITION_ROWS` is on, read on each call."""
    return _Settings().v2_definition_rows


@dataclass(frozen=True)
class DefinitionRow:
    """A dataset's definition as Search minted it: the identity version the definition states
    (`"spec1"` or `2`) and the definition document."""

    identity_version: str | int
    definition: Mapping[str, Any]


def write_definition_rows(tx: Transaction, rows: Mapping[str, DefinitionRow]) -> None:
    """Insert the rows by dataset id in one statement, or renew the expiry of rows that exist.

    Rows are inserted in id order, so two writers lock shared rows in the same order. An
    existing row keeps its payload, since a `spec_` id hashes exactly one definition.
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
               now() + interval '{_RETENTION}'
          FROM jsonb_each(%s::jsonb)
         ORDER BY key
        ON CONFLICT (key_hash) DO UPDATE
           SET expires_at = excluded.expires_at
         WHERE memo.kind = %s
           AND memo.expires_at < excluded.expires_at - interval '{_RENEWAL}'
        """,
        (KIND, json.dumps(payloads), KIND),
    )


def read_definition_row(tx: Transaction, dataset_id: str) -> DefinitionRow | None:
    """The definition row of `dataset_id`, or `None` when no row is stored."""
    row = tx.fetch_one(
        "SELECT convert_from(payload, 'UTF8') AS payload FROM datasets.memo "
        "WHERE key_hash = %s AND kind = %s",
        (dataset_id, KIND),
    )
    if row is None:
        return None
    payload = json.loads(cast(str, row["payload"]))
    return DefinitionRow(
        identity_version=payload["identity_version"], definition=payload["definition"]
    )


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

    async def aclose(self) -> None:
        with self._borrowing:
            borrowed, self._store = self._store, None
        if borrowed is not None:
            await asyncio.to_thread(close_shared_pool)
