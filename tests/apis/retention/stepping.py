"""The stepped store and buckets of the retention harness. A step comes before and after each
transaction and before each bucket write, copy, tombstone and delete; none inside a transaction
is parkable, since another operation could wait on its locks.

`RecordedTransaction` records row and advisory locks to check the lock order (`_RANKS`). Locks taken
by a trigger or a cascade, and the row ids behind any lock, go unrecorded.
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


# Every transaction takes locks in rank order. Dataset and `hold` rows share a rank because both
# orders occur; they cannot deadlock, since every transaction takes a version row before its dataset
# row and locks a `hold` row only under its version row.
_RANKS = {"slot": 0, "retention": 1, "write": 2, "version": 3, "dataset": 4, "hold": 4}
_ADVISORY = re.compile(r"pg_advisory_xact_lock(_shared)?\s*\(", re.IGNORECASE)
_ROW_LOCK = re.compile(r"FOR\s+(NO\s+KEY\s+UPDATE|UPDATE|SHARE|KEY\s+SHARE)", re.IGNORECASE)
_TABLES = {"v2_version": "version", "v2_dataset": "dataset", "hold": "hold"}
# An `INSERT` of a `hold` row counts, as it waits for a concurrent insert of the same key. One of a
# version or dataset row locks nothing another transaction can see.
_WRITTEN = re.compile(
    r"\b(?:UPDATE\s+datasets\.(v2_version|v2_dataset|hold)|DELETE\s+FROM\s+datasets\."
    r"(v2_version|v2_dataset|hold)|INSERT\s+INTO\s+datasets\.(hold))\b",
    re.IGNORECASE,
)
_SELECTED = re.compile(r"\bFROM\s+datasets\.(\w+)", re.IGNORECASE)
# Setting a foreign key to `v2_version` locks the named version row `FOR KEY SHARE`, after the row
# written. An update to the same value counts too, though Postgres then checks no key.
_UPDATE_SET = re.compile(
    r"\bUPDATE\s+(datasets\.\w+)(?:\s+(?:AS\s+)?\w+)?\s+SET\s+(.*?)"
    r"(?:\bWHERE\b|\bFROM\b|\bRETURNING\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_ASSIGNED = re.compile(r"\b(\w+)\s*=(?!=)")
_INSERT_COLUMNS = re.compile(
    r"\bINSERT\s+INTO\s+(datasets\.\w+)(?:\s+AS\s+\w+)?\s*\(([^)]*)\)", re.IGNORECASE
)
_VERSION_KEYS = """
SELECT n.nspname || '.' || r.relname AS table_name,
       array_agg(a.attname::text ORDER BY a.attname) AS columns
FROM pg_constraint c
JOIN pg_class r ON r.oid = c.conrelid
JOIN pg_namespace n ON n.oid = r.relnamespace
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY (c.conkey)
WHERE c.contype = 'f' AND c.confrelid = 'datasets.v2_version'::regclass
GROUP BY c.oid, n.nspname, r.relname
"""

type VersionKeys = dict[str, tuple[frozenset[str], ...]]
_version_keys: VersionKeys | None = None


def _version_keys_of(tx: Any) -> VersionKeys:
    global _version_keys
    if _version_keys is None:
        found: dict[str, list[frozenset[str]]] = {}
        for row in tx.fetch_all(_VERSION_KEYS):
            found.setdefault(str(row["table_name"]), []).append(frozenset(row["columns"]))
        _version_keys = {table: tuple(keys) for table, keys in found.items()}
    return _version_keys


def _sets_version_key(sql: str, keys: VersionKeys) -> bool:
    if (update := _UPDATE_SET.search(sql)) is not None:
        assigned = {name.lower() for name in _ASSIGNED.findall(update.group(2))}
        return any(key & assigned for key in keys.get(update.group(1).lower(), ()))
    if (insert := _INSERT_COLUMNS.search(sql)) is not None:
        listed = {name.strip().lower() for name in insert.group(2).split(",")}
        return any(key <= listed for key in keys.get(insert.group(1).lower(), ()))
    return False


@dataclass(frozen=True)
class _Lock:
    rank: str
    written: bool = False


def _lock_of(sql: str, params: Sequence[object]) -> _Lock | None:
    if _ADVISORY.search(sql):
        if any(isinstance(p, str) and p.startswith("slot:") for p in params):
            return _Lock("slot")
        lowered = sql.lower()
        return _Lock("retention" if "_shared" in lowered or "retention" in lowered else "write")
    if "skip locked" in sql.lower():
        return None
    selected = _SELECTED.search(sql) if _ROW_LOCK.search(sql) else None
    if selected is not None and (table := _TABLES.get(selected.group(1).lower())) is not None:
        return _Lock(table)
    if written := _WRITTEN.search(sql):
        table = next(group for group in written.groups() if group is not None)
        return _Lock(_TABLES[table.lower()], written=True)
    return None


@dataclass
class TransactionRecord:
    locks: list[str] = field(default_factory=list)
    io: list[str] = field(default_factory=list)

    def out_of_order(self) -> str | None:
        ranks = [_RANKS[lock] for lock in self.locks]
        for before, after, name in zip(ranks, ranks[1:], self.locks[1:], strict=False):
            if after < before:
                return f"{name} after {' > '.join(self.locks)}"
        if "hold" in self.locks and "version" not in self.locks[: self.locks.index("hold")]:
            return f"hold with no version lock before it in {' > '.join(self.locks)}"
        return None


class RecordedTransaction:
    def __init__(
        self, inner: Any, record: TransactionRecord, *, version_keys: VersionKeys | None = None
    ) -> None:
        self._inner = inner
        self.record = record
        self._version_keys = version_keys

    def _note(self, sql: str, params: Sequence[object]) -> None:
        locks = [lock] if (lock := _lock_of(sql, params)) is not None else []
        keys = self._version_keys
        if keys is None and re.search(r"\b(UPDATE|INSERT)\b", sql, re.IGNORECASE):
            keys = self._version_keys = _version_keys_of(self._inner)
        if keys is not None and _sets_version_key(sql, keys):
            locks.append(_Lock("version", written=True))
        for lock in locks:
            self._add(lock)

    def _add(self, lock: _Lock) -> None:
        # The retention lock is one key: taking it again in the same transaction never waits.
        if lock.rank == "retention" and lock.rank in self.record.locks:
            return
        # Each writer locks a row before it writes it, so a write to a table already locked takes no
        # new lock. With no row ids recorded, a write to another row of that table goes unseen.
        if lock.written and lock.rank in self.record.locks:
            return
        self.record.locks.append(lock.rank)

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
        if self.crash_at is not None and self.count >= self.crash_at:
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
        if self.on_step is not None:
            self.on_step(self, f"{kind}:done", f"{tier}:{name}")


class SteppedStore:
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
    def open_reader(self, object_name: str, *, size: int | None = None) -> Generator[BinaryIO]:
        with self._inner.open_reader(object_name, size=size) as reader:
            yield reader

    def tombstone(self, object_name: str) -> bool:
        if self._inner.is_tombstone(object_name):
            return False
        self.actor.object_call("tombstone", self.tier, object_name)
        return self._inner.tombstone(object_name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SteppedCopies:
    """A keep copies its files side by side; these run one at a time, so a schedule's steps have one
    order.
    """

    def __init__(self, inner: DirectoryCopies, actor: Actor) -> None:
        self._inner = inner
        self.actor = actor
        self._one_at_a_time = threading.Lock()

    def copy(self, object_name: str, *, grant: Any, size: int, sha256: str) -> bool:
        with self._one_at_a_time:
            self.actor.object_call("copy", "pinned", object_name)
            copied = self._inner.copy(object_name, grant=grant, size=size, sha256=sha256)
            if copied:
                self.actor.object_written("copy", "pinned", object_name)
            return copied

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def run_on_thread(name: str, work: Callable[[], object]) -> tuple[threading.Thread, list]:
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
