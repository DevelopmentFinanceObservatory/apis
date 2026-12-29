"""Shared seven-day Search memo in the Datasets database.

Search owns the encoding and handles storage errors as misses. No connection
or Cloud SQL connector is needed to construct the adapter.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from time import monotonic
from typing import Literal

from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_data_tools.platform.memo import MemoRow, memo_deadline
from dfo_data_tools.platform.runtime.executor import hold_submitted
from dfo_data_tools.platform.telemetry.timings import phase

# Also bound time spent waiting for a worker, a connection and the network.
_REQUEST_SECONDS = 0.1
_STATEMENT_TIMEOUT = "50ms"
_cancelled: ContextVar[threading.Event | None] = ContextVar("memo_cancelled", default=None)
_PURGE_LOCK = 0x44464F4D454D4F  # DFOMEMO
_GENERATION = "CASE WHEN is_called THEN last_value ELSE 0 END"


def _question_hash(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()


class _MemoUnavailable(Exception):
    """Roll back a local deadline or purge conflict without discarding a healthy socket."""


def _check_budget(deadline: float) -> None:
    cancelled = _cancelled.get()
    if monotonic() >= deadline or (cancelled is not None and cancelled.is_set()):
        raise _MemoUnavailable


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
            with (
                phase("pg_memo"),
                # A model call that several requests share stores its answer after the request
                # that started it may have ended, and the memo has its own budget.
                store.transaction(
                    deadline=None, commit_guard=lambda: _check_budget(deadline)
                ) as tx,
            ):
                _check_budget(deadline)
                # Take the lock before opening the read snapshot. Sequence changes
                # are visible before a purge commits. A constant-only statement
                # lets pg8000 take its single-round-trip path for this lock.
                lock = tx.fetch_one(
                    f"SELECT set_config('statement_timeout', '{_STATEMENT_TIMEOUT}', true), "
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
                future = self._workers.submit(context.run, self._transaction, operation, deadline)
                hold_submitted(self._workers, future)
                return await asyncio.wrap_future(future)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    async def get(self, keys: tuple[str, ...]) -> bytes | None:
        """Return the first unexpired value in key order in one read."""

        rows, _ = await self.candidates(keys)
        return next(iter(rows), None)

    async def candidates(self, keys: tuple[str, ...]) -> tuple[list[bytes], int]:
        """Read both date variants and the purge generation in one snapshot."""

        def read(tx: Transaction) -> tuple[list[bytes], int]:
            # pg8000 decodes bytea arrays one character at a time. Return scalar
            # bytes, retaining the generation even on an empty lookup.
            rows = tx.fetch_all(
                f"""
                WITH candidates AS (
                    SELECT k.priority, m.payload
                      FROM unnest(%s::text[]) WITH ORDINALITY AS k(key_hash, priority)
                      JOIN datasets.memo m USING (key_hash)
                     WHERE m.kind <> 'model' AND m.expires_at > statement_timestamp()
                )
                SELECT {_GENERATION} AS generation, c.payload
                  FROM datasets.memo_purges
                  LEFT JOIN candidates c ON true
                 ORDER BY c.priority
                """,
                (list(keys),),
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
            return payload, generation

        return await self._run(read)

    async def put(
        self,
        key: str,
        payload: bytes,
        *,
        question: str,
        datasets: tuple[str, ...],
        generation: int | None = None,
        kind: Literal["answer", "extraction"] = "answer",
    ) -> None:
        """Keep the first complete result for a key. Pass the normalised question."""

        await self.put_many(
            (MemoRow(key=key, payload=payload, datasets=datasets, kind=kind),),
            question=question,
            generation=generation,
        )

    async def put_many(
        self, rows: tuple[MemoRow, ...], *, question: str, generation: int | None
    ) -> None:
        """Publish one resolve's rows under one purge fence and commit deadline."""
        if not rows:
            return

        def write(tx: Transaction) -> None:
            # Scalar bytea parameters avoid encoding binary payloads as array text.
            # Only the number of placeholder groups varies with the request.
            values = ", ".join(["(%s::text, %s::text, %s::bytea, %s::text[])"] * len(rows))
            params: list[object] = [_question_hash(question)]
            for row in rows:
                params.extend((row.key, row.kind, row.payload, list(row.datasets)))
            params.extend((generation, generation))
            # Lock overlapping keys in a stable order. The key digest already
            # covers model pins and supplies the legacy versions_hash column.
            tx.execute(
                f"""
                INSERT INTO datasets.memo (key_hash, kind, payload, question_hash, datasets, versions_hash)
                SELECT r.key_hash, r.kind, r.payload, %s, r.datasets, r.key_hash
                  FROM datasets.memo_purges
                  CROSS JOIN (VALUES {values}) AS r(key_hash, kind, payload, datasets)
                 WHERE %s::bigint IS NULL OR {_GENERATION} = %s
                 ORDER BY r.key_hash
                ON CONFLICT (key_hash) DO UPDATE
                   SET versions_hash = excluded.versions_hash, kind = excluded.kind, payload = excluded.payload,
                       question_hash = excluded.question_hash, datasets = excluded.datasets,
                       created_at = excluded.created_at, expires_at = excluded.expires_at
                 WHERE memo.expires_at <= excluded.created_at
                """,
                params,
            )

        await self._run(write)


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
