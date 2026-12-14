"""Shared seven-day Search memo in the Datasets database.

Search owns the encoding and handles storage errors as misses. No connection
or Cloud SQL connector is needed to construct the adapter.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from time import monotonic
from typing import Literal

from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_data_tools.platform.memo import memo_deadline

# Also bound time spent waiting for a worker, a connection and the network.
_REQUEST_SECONDS = 0.1
_cancelled: ContextVar[threading.Event | None] = ContextVar("memo_cancelled", default=None)
_PURGE_LOCK = 0x44464F4D454D4F  # DFOMEMO
_GENERATION = "CASE WHEN is_called THEN last_value ELSE 0 END"


def _question_hash(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()


def _model_key(name: str) -> str:
    return "model:" + hashlib.sha256(name.encode()).hexdigest()


class _StaleObservation(Exception):
    """Abort the whole set when even one model moved during a resolve."""


class _MemoUnavailable(Exception):
    """Roll back a local deadline or purge conflict without discarding a healthy socket."""


def _check_budget(deadline: float) -> None:
    cancelled = _cancelled.get()
    if monotonic() >= deadline or (cancelled is not None and cancelled.is_set()):
        raise _MemoUnavailable


def _observe(tx: Transaction, versions: dict[str, str], expected: dict[str, str]) -> None:
    if not versions:
        return
    requested = json.dumps({_model_key(k): v for k, v in versions.items()})
    # Use a shared lock through publication when every revision can cover
    # a new seven-day answer. Decide for the whole set before taking any
    # locks, so a refresh never needs to upgrade a partial set of locks.
    locked = tx.fetch_all(
        """
        WITH ready AS MATERIALIZED (
            SELECT m.key_hash, m.payload, m.expires_at
              FROM jsonb_each_text(%s::jsonb) wanted
              JOIN datasets.memo m ON m.key_hash = wanted.key
             WHERE m.kind = 'model' AND m.payload = convert_to(wanted.value, 'UTF8')
               AND m.expires_at >= now() + interval '168 hours'
        )
        SELECT m.payload = ready.payload AND m.expires_at >= ready.expires_at AS valid
          FROM datasets.memo m JOIN ready USING (key_hash)
         WHERE (SELECT count(*) FROM ready) = %s
         ORDER BY m.key_hash FOR SHARE OF m
        """,
        (requested, len(versions)),
    )
    if locked:
        # A concurrent revision change can commit while FOR SHARE waits.
        if len(locked) != len(versions) or not all(row["valid"] for row in locked):
            raise _StaleObservation
        return

    # Only question-free model metadata gets a day of headroom. It needs
    # renewal at most once a day while the provider revision stays fixed.
    # Acquire row locks in the same order across overlapping model sets.
    # ON CONFLICT rechecks the winner's value after waiting for its commit.
    _check_budget(memo_deadline.get())
    changed = tx.fetch_all(
        """
        INSERT INTO datasets.memo (key_hash, kind, payload, datasets, versions_hash, expires_at)
        SELECT key, 'model', convert_to(value, 'UTF8'), '{}', '', now() + interval '192 hours'
          FROM jsonb_each_text(%s::jsonb)
         ORDER BY key
        ON CONFLICT (key_hash) DO UPDATE
           SET payload = excluded.payload,
               created_at = greatest(memo.created_at, excluded.created_at),
               expires_at = greatest(memo.expires_at, excluded.expires_at)
         WHERE memo.kind = 'model' AND (
               memo.expires_at <= now() OR memo.payload = excluded.payload OR
               memo.payload = convert_to(%s::jsonb ->> memo.key_hash, 'UTF8')
         )
        RETURNING 1
        """,
        (
            requested,
            json.dumps({_model_key(k): v for k, v in expected.items()}),
        ),
    )
    if len(changed) != len(versions):
        raise _StaleObservation


class AnswerMemo:
    """One per app. At most two workers can borrow Datasets connections at once.

    A cancelled await cannot stop pg8000. Workers retain their slots through
    rollback and check the deadline again after a cold dial.
    """

    def __init__(self) -> None:
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="answer-memo")
        self._lock = threading.Lock()
        self._store: LiveDatasetStore | None = None

    async def aclose(self) -> None:
        """Drain in-flight transactions before releasing the process pool."""
        await asyncio.to_thread(self._workers.shutdown)
        if self._store is not None:
            self._store = None
            await asyncio.to_thread(close_shared_pool)

    def _transaction[T](self, operation: Callable[[Transaction], T], deadline: float) -> T:
        with self._lock:
            if self._store is None:
                self._store = LiveDatasetStore(connections=shared_pool(), borrow_timeout=0.01)
            store = self._store
        try:
            _check_budget(deadline)
            with store.transaction(commit_guard=lambda: _check_budget(deadline)) as tx:
                _check_budget(deadline)
                # Take the lock before opening the read snapshot. Sequence changes
                # are visible before a purge commits. A constant-only statement
                # lets pg8000 take its single-round-trip path for this lock.
                lock = tx.fetch_one(
                    "SELECT set_config('statement_timeout', '50ms', true), "
                    f"pg_try_advisory_xact_lock_shared({_PURGE_LOCK}) AS locked"
                )
                if lock is None or not lock["locked"]:
                    raise _MemoUnavailable
                _check_budget(deadline)
                return operation(tx)
        except _MemoUnavailable as exc:
            # TimeoutError is an OSError. Inside the pool it signals a broken connection.
            raise TimeoutError from exc

    async def _run[T](self, operation: Callable[[Transaction], T]) -> T:
        now = monotonic()
        deadline = min(memo_deadline.get(), now + _REQUEST_SECONDS)
        if deadline <= now:
            raise TimeoutError
        cancelled = threading.Event()
        context = copy_context()
        context.run(memo_deadline.set, deadline)
        context.run(_cancelled.set, cancelled)
        async with asyncio.timeout(deadline - now):
            try:
                return await asyncio.get_running_loop().run_in_executor(
                    self._workers, context.run, self._transaction, operation, deadline
                )
            except asyncio.CancelledError:
                cancelled.set()
                raise

    async def get(self, keys: tuple[str, ...]) -> bytes | None:
        """Return the first unexpired value in key order in one read."""

        payload, _, _ = await self.lookup(keys)
        return payload

    async def lookup(
        self, keys: tuple[str, ...], *, models: tuple[str, ...] = ()
    ) -> tuple[bytes | None, int, dict[str, str]]:
        rows, generation, versions = await self.candidates(keys, models=models)
        return next(iter(rows), None), generation, versions

    async def candidates(
        self, keys: tuple[str, ...], *, models: tuple[str, ...] = ()
    ) -> tuple[list[bytes], int, dict[str, str]]:
        """Read both date variants, purge generation and model versions in one snapshot."""

        def read(tx: Transaction) -> tuple[list[bytes], int, dict[str, str]]:
            # pg8000 decodes bytea arrays one character at a time. Return scalar
            # bytes, retaining the generation and versions even on an empty lookup.
            rows = tx.fetch_all(
                f"""
                WITH candidates AS (
                    SELECT k.priority, m.payload
                      FROM unnest(%s::text[]) WITH ORDINALITY AS k(key_hash, priority)
                      JOIN datasets.memo m USING (key_hash)
                     WHERE m.kind <> 'model' AND m.expires_at > statement_timestamp()
                )
                SELECT {_GENERATION} AS generation, c.payload, (
                    SELECT jsonb_object_agg(names.value, convert_from(m.payload, 'UTF8'))
                      FROM jsonb_each_text(%s::jsonb) names
                      JOIN datasets.memo m ON m.key_hash = names.key
                     WHERE m.kind = 'model' AND m.expires_at > statement_timestamp()
                ) AS versions
                  FROM datasets.memo_purges
                  LEFT JOIN candidates c ON true
                 ORDER BY c.priority
                """,
                (list(keys), json.dumps({_model_key(model): model for model in models})),
            )
            if not rows:
                raise ValueError("missing memo generation")
            generation = rows[0]["generation"]
            if not isinstance(generation, int):
                raise ValueError("invalid memo row")
            payload = []
            for row in rows:
                item = row["payload"]
                if item is not None:
                    if not isinstance(item, bytes):
                        raise ValueError("invalid memo row")
                    payload.append(item)
            versions = rows[0]["versions"]
            if versions is not None and not isinstance(versions, dict):
                raise ValueError("invalid memo versions")
            return payload, generation, versions or {}

        return await self._run(read)

    async def observe(self, versions: dict[str, str], *, expected: dict[str, str]) -> bool:
        """Publish observed provider revisions atomically unless another writer moved one."""
        if not versions:
            return True
        try:
            await self._run(lambda tx: _observe(tx, versions, expected))
        except _StaleObservation:
            return False
        return True

    async def put(
        self,
        key: str,
        payload: bytes,
        *,
        question: str,
        datasets: tuple[str, ...],
        versions_hash: str = "",
        generation: int | None = None,
        versions: dict[str, str] | None = None,
        kind: Literal["answer", "extraction"] = "answer",
    ) -> None:
        """Keep the first complete result for a key. Pass the normalised question."""

        def write(tx: Transaction) -> None:
            # Lock the model rows until commit. Keep them at least as long
            # as the answer without changing any observed version.
            if versions:
                _observe(tx, versions, {})
                _check_budget(memo_deadline.get())
            tx.execute(
                f"""
                INSERT INTO datasets.memo (key_hash, kind, payload, question_hash, datasets, versions_hash)
                SELECT %s, %s, %s, %s, %s::text[], %s FROM datasets.memo_purges
                 WHERE %s::bigint IS NULL OR {_GENERATION} = %s
                ON CONFLICT (key_hash) DO UPDATE
                   SET versions_hash = excluded.versions_hash, kind = excluded.kind, payload = excluded.payload,
                       question_hash = excluded.question_hash, datasets = excluded.datasets,
                       created_at = excluded.created_at, expires_at = excluded.expires_at
                 WHERE memo.expires_at <= excluded.created_at
                    OR memo.versions_hash <> excluded.versions_hash
                """,
                (
                    key,
                    kind,
                    payload,
                    _question_hash(question),
                    list(datasets),
                    versions_hash,
                    generation,
                    generation,
                ),
            )

        try:
            await self._run(write)
        except _StaleObservation:
            return


def purge(store: DatasetStore, *, question: str | None, dataset: str | None) -> int:
    """Delete all memo variants of a normalised question or named dataset. Definition rows
    have no question and an empty `datasets`, so no purge matches them."""
    if (question is None) == (dataset is None):
        raise ValueError("provide either a question or a dataset")
    with store.transaction() as tx:
        tx.execute("SELECT pg_advisory_xact_lock(%s)", (_PURGE_LOCK,))
        if question is not None:
            rows = tx.fetch_all(
                "DELETE FROM datasets.memo WHERE question_hash = %s RETURNING 1",
                (_question_hash(question),),
            )
        else:
            rows = tx.fetch_all(
                """
                WITH affected AS (
                    SELECT question_hash FROM datasets.memo WHERE %s = ANY(datasets)
                )
                DELETE FROM datasets.memo
                 WHERE %s = ANY(datasets)
                    OR (kind = 'extraction' AND question_hash IN (SELECT * FROM affected))
                RETURNING 1
                """,
                (dataset, dataset),
            )
        tx.execute("SELECT nextval('datasets.memo_purges')")
    return len(rows)


def delete_expired_memos(store: DatasetStore) -> int:
    """Age rows in short batches even after lookup has been switched off. Definition rows
    stay: they keep a dataset an answer named (`definition_rows`)."""
    with store.transaction() as tx:
        if tx.fetch_one("SELECT 1 WHERE to_regclass('datasets.memo') IS NOT NULL") is None:
            return 0
    deleted = 0
    while True:
        with store.transaction() as tx:
            rows = tx.fetch_all(
                """
                DELETE FROM datasets.memo WHERE key_hash IN (
                    SELECT key_hash FROM datasets.memo
                     WHERE expires_at <= now() AND kind <> 'definition'
                     ORDER BY expires_at LIMIT 500 FOR UPDATE SKIP LOCKED
                ) RETURNING 1
                """
            )
        deleted += len(rows)
        if not rows:
            return deleted
