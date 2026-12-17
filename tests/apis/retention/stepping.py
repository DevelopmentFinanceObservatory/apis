"""The stepped store and buckets the retention harness runs each operation over.

An operation is an `Actor`. Its store (`SteppedStore`) yields before each transaction opens
and after it commits, and its buckets
(`SteppedBucket`, `SteppedCopies`) yield before each write, copy, tombstone and delete: each
yield is one step. An actor parks at one step, letting another operation run to completion
before it resumes, or crashes there, raising `Crash`. A step taken while one of the actor's
transactions is open is not parkable, since another operation could wait on its locks.

`RecordedTransaction` records the row and advisory locks each transaction takes, by its SQL,
so a schedule can check the lock order of section 2 of the retention design: slot lock,
version write locks, version rows, dataset row, `hold` rows.
"""

from __future__ import annotations

import contextvars
import re
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects

# How long a parked actor waits to be resumed, and how long a schedule waits for an operation,
# before the harness reports it as blocked.
PARK_TIMEOUT_SECONDS = 60.0


class Crash(BaseException):
    """The process running the operation died at this step."""


@dataclass(frozen=True)
class Step:
    """One step of one actor: `kind` is `open`, `commit` or an object call (`create`, `copy`,
    `tombstone`, `delete`), `detail` the locks a commit took or the object name."""

    actor: str
    index: int
    kind: str
    detail: str
    parkable: bool


# Lock ranks in the order every transaction must take them.
_RANKS = {"slot": 0, "retention": 1, "write": 2, "version": 3, "dataset": 4, "hold": 5}
_ADVISORY = re.compile(r"pg_advisory_xact_lock(_shared)?\s*\(", re.IGNORECASE)
_ROW_LOCK = re.compile(r"FOR\s+(NO\s+KEY\s+UPDATE|UPDATE|SHARE|KEY\s+SHARE)", re.IGNORECASE)


def _lock_of(sql: str, params: Sequence[object]) -> str | None:
    """The lock rank a statement takes, or `None`."""
    if _ADVISORY.search(sql):
        if any(isinstance(p, str) and p.startswith("slot:") for p in params):
            return "slot"
        return "retention" if "_shared" in sql.lower() or "retention" in sql.lower() else "write"
    if not _ROW_LOCK.search(sql):
        return None
    lowered = sql.lower()
    if "skip locked" in lowered:
        return None
    for table, rank in (
        ("datasets.v2_version", "version"),
        ("datasets.v2_dataset", "dataset"),
        ("datasets.hold", "hold"),
    ):
        if f"from {table}" in lowered:
            return rank
    return None


@dataclass
class TransactionRecord:
    """The locks one transaction took, in order, and whether an object call ran inside it."""

    locks: list[str] = field(default_factory=list)
    io: list[str] = field(default_factory=list)

    def out_of_order(self) -> str | None:
        ranks = [_RANKS[lock] for lock in self.locks]
        for before, after, name in zip(ranks, ranks[1:], self.locks[1:], strict=False):
            if after < before:
                return f"{name} after {' > '.join(self.locks)}"
        return None


class RecordedTransaction:
    """A transaction that records the locks its statements take."""

    def __init__(self, inner: Any, record: TransactionRecord) -> None:
        self._inner = inner
        self.record = record

    def _note(self, sql: str, params: Sequence[object]) -> None:
        lock = _lock_of(sql, params)
        # The retention lock is one key: taking it again in the same transaction never waits.
        if lock is not None and not (lock == "retention" and lock in self.record.locks):
            self.record.locks.append(lock)

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._note(sql, params)
        self._inner.execute(sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Any:
        self._note(sql, params)
        return self._inner.fetch_one(sql, params)

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> Any:
        self._note(sql, params)
        return self._inner.fetch_all(sql, params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class Actor:
    """One operation's thread of control. Counts its steps in `log`, calls `on_step` before
    each, and parks at step `park_at`, or at the first parkable step where `park_when` of its
    steps so far is true, or raises `Crash` at step `crash_at`."""

    def __init__(
        self,
        name: str,
        log: list[Step],
        *,
        park_at: int | None = None,
        crash_at: int | None = None,
        on_step: Callable[[Actor, str, str], None] | None = None,
        park_when: Callable[[list[Step]], bool] | None = None,
    ) -> None:
        self.name = name
        self.log = log
        self.park_at = park_at
        self.crash_at = crash_at
        self.on_step = on_step
        self.park_when = park_when
        self.count = 0
        self.open: list[TransactionRecord] = []
        self.transactions: list[TransactionRecord] = []
        self.parked = threading.Event()
        self.resume = threading.Event()

    def step(self, kind: str, detail: str) -> None:
        self.count += 1
        parkable = not self.open
        self.log.append(Step(self.name, self.count, kind, detail, parkable))
        if self.count == self.crash_at:
            raise Crash(f"{self.name} crashed at step {self.count} ({kind} {detail})")
        if self.on_step is not None:
            self.on_step(self, kind, detail)
        mine = [step for step in self.log if step.actor == self.name]
        due = self.count == self.park_at or (
            self.park_when is not None and not self.parked.is_set() and self.park_when(mine)
        )
        if due and parkable:
            self.parked.set()
            if not self.resume.wait(PARK_TIMEOUT_SECONDS):
                raise TimeoutError(f"{self.name} was never resumed from step {self.count}")

    def object_call(self, kind: str, tier: str, name: str) -> None:
        for record in self.open:
            record.io.append(f"{kind} {tier}:{name}")
        self.step(kind, f"{tier}:{name}")

    def object_written(self, kind: str, tier: str, name: str) -> None:
        """Tell `on_step` an object call succeeded, as `<kind>:done`; not a step."""
        if self.on_step is not None:
            self.on_step(self, f"{kind}:done", f"{tier}:{name}")


class SteppedStore:
    """A dataset store whose every transaction is two steps of `actor`: before it opens and
    after it commits."""

    def __init__(self, inner: Any, actor: Actor) -> None:
        self._inner = inner
        self.actor = actor

    @property
    def bounds(self) -> Any:
        return self._inner.bounds

    @contextmanager
    def transaction(self, **kwargs: Any) -> Generator[RecordedTransaction]:
        record = TransactionRecord()
        self.actor.step("open", "")
        with self._inner.transaction(**kwargs) as tx:
            self.actor.open.append(record)
            try:
                yield RecordedTransaction(tx, record)
            finally:
                self.actor.open.remove(record)
        self.actor.transactions.append(record)
        self.actor.step("commit", ",".join(record.locks))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SteppedBucket:
    """A directory bucket whose writes, tombstones and deletes are steps of `actor`, each
    taken before the call. `on_mutation` sees each call first, for the claimed-write check."""

    def __init__(self, inner: DirectoryObjects, actor: Actor) -> None:
        self._inner = inner
        self.actor = actor
        self.tier = inner.tier

    @property
    def bucket(self) -> str:
        return self._inner.bucket

    @property
    def root(self) -> Any:
        return self._inner.root

    @contextmanager
    def create(self, object_name: str, *, grant: Any, content_type: str) -> Generator[BinaryIO]:
        self.actor.object_call("create", self.tier, object_name)
        with self._inner.create(object_name, grant=grant, content_type=content_type) as sink:
            yield sink
        self.actor.object_written("create", self.tier, object_name)

    def delete(self, object_name: str) -> bool:
        self.actor.object_call("delete", self.tier, object_name)
        return self._inner.delete(object_name)

    def names(self, prefix: str = "") -> list[str]:
        return self._inner.names(prefix)

    def live_names(self, prefix: str = "") -> list[str]:
        return self._inner.live_names(prefix)

    def is_tombstone(self, object_name: str) -> bool:
        return self._inner.is_tombstone(object_name)

    def exists(self, object_name: str) -> bool:
        return self._inner.exists(object_name)

    def read(self, object_name: str) -> bytes:
        return self._inner.read(object_name)

    def sha256(self, object_name: str) -> str:
        return self._inner.sha256(object_name)

    @contextmanager
    def open_reader(self, object_name: str) -> Generator[BinaryIO]:
        with self._inner.open_reader(object_name) as reader:
            yield reader

    def tombstone(self, object_name: str) -> bool:
        if self._inner.is_tombstone(object_name):
            return False
        self.actor.object_call("tombstone", self.tier, object_name)
        return self._inner.tombstone(object_name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SteppedCopies:
    """`DirectoryCopies` whose copies are steps of `actor`."""

    def __init__(self, inner: DirectoryCopies, actor: Actor) -> None:
        self._inner = inner
        self.actor = actor

    def copy(self, object_name: str, *, grant: Any, size: int, sha256: str) -> bool:
        self.actor.object_call("copy", "pinned", object_name)
        copied = self._inner.copy(object_name, grant=grant, size=size, sha256=sha256)
        if copied:
            self.actor.object_written("copy", "pinned", object_name)
        return copied

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def run_on_thread(name: str, work: Callable[[], object]) -> tuple[threading.Thread, list]:
    """Start `work` on a daemon thread in a copy of the caller's context, which binds the
    graph release; the list gets its result or the exception it raised."""
    outcome: list = []
    context = contextvars.copy_context()

    def body() -> None:
        try:
            outcome.append(context.run(work))
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=body, name=f"retention-{name}", daemon=True)
    thread.start()
    return thread, outcome
