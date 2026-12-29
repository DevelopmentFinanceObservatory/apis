"""The stepped store and buckets the retention harness runs each operation over.

An operation is an `Actor`. Its store (`SteppedStore`) yields before each transaction opens
and after it commits, and its buckets
(`SteppedBucket`, `SteppedCopies`) yield before each write, copy, tombstone and delete: each
yield is one step. An actor parks at one step, letting another operation run to completion
before it resumes, or crashes there, raising `Crash`. A step taken while one of the actor's
transactions is open is not parkable, since another operation could wait on its locks.

`RecordedTransaction` records the row and advisory locks each transaction takes, by its SQL
and the schema's foreign keys to `v2_version`, so a schedule can check the lock order
(`_RANKS`): slot lock, retention lock, version write locks, version rows, then dataset and
`hold` rows, each `hold` row under its version row. Locks a trigger or a cascade takes, and
the row ids behind any lock, go unrecorded.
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


# Lock ranks in the order every transaction takes them. Dataset and `hold` rows share a rank,
# so either may come first: a release ends its `hold` rows and then starts the expiry that
# writes the dataset row (`keeping.release`, `share_holds.release_share_slots`), and takedown
# and the definition delete lock the dataset row and then the `hold` rows. The two orders
# cannot deadlock, because every transaction takes a version row before its dataset row and
# locks a `hold` row only while it holds that row's version row, so two transactions after
# the same `hold` row meet first on its version row. `TransactionRecord.out_of_order` checks
# both rules.
_RANKS = {"slot": 0, "retention": 1, "write": 2, "version": 3, "dataset": 4, "hold": 4}
_ADVISORY = re.compile(r"pg_advisory_xact_lock(_shared)?\s*\(", re.IGNORECASE)
_ROW_LOCK = re.compile(r"FOR\s+(NO\s+KEY\s+UPDATE|UPDATE|SHARE|KEY\s+SHARE)", re.IGNORECASE)
_TABLES = {"v2_version": "version", "v2_dataset": "dataset", "hold": "hold"}
# An `UPDATE` or `DELETE` of one of the three tables locks each row it changes, and a select
# with a `FOR` clause locks rows of the table its first `FROM` names. An `INSERT` of a `hold`
# row waits for a concurrent insert of the same live key, so it counts as a `hold` lock, which
# the rule requires under its version's lock. An `INSERT` of a version or dataset row counts as
# no lock: its new row is unseen by other transactions until it commits, and `ON CONFLICT DO
# NOTHING` locks no existing row.
_WRITTEN = re.compile(
    r"\b(?:UPDATE\s+datasets\.(v2_version|v2_dataset|hold)|DELETE\s+FROM\s+datasets\."
    r"(v2_version|v2_dataset|hold)|INSERT\s+INTO\s+datasets\.(hold))\b",
    re.IGNORECASE,
)
_SELECTED = re.compile(r"\bFROM\s+datasets\.(\w+)", re.IGNORECASE)
# A write that sets a foreign key to `v2_version` locks the version row it names `FOR KEY
# SHARE`, after the row it writes: an `UPDATE` that sets one of the key's columns, or an
# `INSERT` that lists all of them (a key with a column left `NULL` checks nothing). The keys
# come from the schema (`_version_keys_of`), and a statement's columns from its `SET` or
# `INSERT` list. An update that sets a key to its own value counts too, though Postgres
# checks no key then.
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

# Each table's foreign keys to `v2_version`, each as its columns.
type VersionKeys = dict[str, tuple[frozenset[str], ...]]
_version_keys: VersionKeys | None = None


def _version_keys_of(tx: Any) -> VersionKeys:
    """The foreign keys to `v2_version`, read from the schema once."""
    global _version_keys
    if _version_keys is None:
        found: dict[str, list[frozenset[str]]] = {}
        for row in tx.fetch_all(_VERSION_KEYS):
            found.setdefault(str(row["table_name"]), []).append(frozenset(row["columns"]))
        _version_keys = {table: tuple(keys) for table, keys in found.items()}
    return _version_keys


def _sets_version_key(sql: str, keys: VersionKeys) -> bool:
    """Whether the statement writes a foreign key to `v2_version`."""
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
    # Taken by a write with no `FOR` clause.
    written: bool = False


def _lock_of(sql: str, params: Sequence[object]) -> _Lock | None:
    """The lock a statement takes, or `None`. A statement with a `FOR` clause and a write
    counts once, for the explicit lock. One that skips locked rows never waits, so it counts
    as none."""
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
    """The locks one transaction took, in order, and whether an object call ran inside it."""

    locks: list[str] = field(default_factory=list)
    io: list[str] = field(default_factory=list)

    def out_of_order(self) -> str | None:
        """The first lock taken against `_RANKS`, or a `hold` row locked with no version row
        before it, or `None`. The record holds no row ids, so a version row of another version
        counts."""
        ranks = [_RANKS[lock] for lock in self.locks]
        for before, after, name in zip(ranks, ranks[1:], self.locks[1:], strict=False):
            if after < before:
                return f"{name} after {' > '.join(self.locks)}"
        if "hold" in self.locks and "version" not in self.locks[: self.locks.index("hold")]:
            return f"hold with no version lock before it in {' > '.join(self.locks)}"
        return None


class RecordedTransaction:
    """A transaction that records the locks its statements take."""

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
        # A write to a table the transaction already locked is taken to write rows it locked,
        # since each writer locks a row before it writes it, so it takes no new lock. The
        # record holds no row ids, so a write to another row of that table goes unseen, and so
        # does a foreign key's lock on a version row other than the ones the transaction holds.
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
    """One operation's thread of control. Counts its steps in `log`, calls `on_step` before
    each, and parks at step `park_at`, or at the first parkable step where `park_when` of its
    steps so far is true, or raises `Crash` at step `crash_at` and at every later one, since a
    process that died takes no more steps."""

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
    """`DirectoryCopies` whose copies are steps of `actor`. A keep copies its files side by side;
    these run one at a time, so a schedule's steps have one order and a parked copy holds back the
    ones after it."""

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
