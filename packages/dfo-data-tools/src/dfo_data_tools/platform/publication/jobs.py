"""Build and publication machinery shared by the publishing jobs."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, TextIO

from pydantic_settings import BaseSettings

from dfo_data_tools.platform.publication import POINTER_FILE, VERSIONS_PREFIX
from dfo_data_tools.platform.publication.uri import (
    ArtifactUriError,
    delete_uri_if_unchanged,
    delete_uri_prefix,
    join_uri,
    list_uri_object_times,
    read_uri_bytes,
    read_uri_bytes_and_generation,
    write_uri_bytes,
    write_uri_bytes_if_unchanged,
)

logger = logging.getLogger(__name__)

LEASE_FILE = "lease.json"


class AliasOnlySettings(BaseSettings):
    """Job settings that read each field's `alias` from the environment and
    nothing else.

    `populate_by_name` is off, so a field's bare Python name
    (`ARTIFACT_URI`) is never read from the environment. `__init__` maps a
    field-name keyword to its alias, so tests and CLI overrides can still
    construct one by field name.
    """

    def __init__(self, **data: Any) -> None:
        fields = type(self).model_fields
        aliased: dict[str, Any] = {
            (fields[key].alias or key) if key in fields else key: value
            for key, value in data.items()
        }
        super().__init__(**aliased)


class BigQueryReader(Protocol):
    """`stream` yields rows as result pages arrive, so a caller has one page at a time."""

    def query(self, sql: str) -> list[dict[str, Any]]: ...

    def stream(self, sql: str) -> Iterator[dict[str, Any]]: ...


class LiveBigQuery:
    """The client library is in `dfo-data-tools[coverage]`."""

    def __init__(self, *, project: str) -> None:
        from google.cloud import bigquery

        self._client = bigquery.Client(project=project)

    def query(self, sql: str) -> list[dict[str, Any]]:
        return list(self.stream(sql))

    def stream(self, sql: str) -> Iterator[dict[str, Any]]:
        for row in self._client.query(sql).result():
            yield dict(row)


# Shared by both readers so the key cannot drift between BigQuery and Spanner. BigQuery sorts
# outside `EXTERNAL_QUERY`, which keeps the federated statement root-partitionable.
_HISTORY_COLUMNS = (
    "WorkflowExecutionID",
    "Status",
    "IngestionFailure",
    "CreationTimestamp",
    "CompletionTimestamp",
)
_LOCK_SQL = "SELECT LockOwner FROM IngestionLock"
_HISTORY_SQL = f"SELECT {', '.join(_HISTORY_COLUMNS)} FROM IngestionHistory"
_SUCCESS_SQL = f"{_HISTORY_SQL} WHERE IngestionFailure = false AND Status = 'SUCCESS'"
_NEWEST_FIRST = "ORDER BY CreationTimestamp DESC, WorkflowExecutionID DESC LIMIT 1"


@dataclass(frozen=True, slots=True)
class Ingestion:
    """`created_at` is `str` of the UTC `datetime`, so artefacts built from one ingestion compare
    equal.
    """

    workflow_execution_id: str
    creation_timestamp: str

    def to_json(self) -> dict[str, str]:
        return {
            "workflow_execution_id": self.workflow_execution_id,
            "creation_timestamp": self.creation_timestamp,
        }

    @classmethod
    def from_json(cls, payload: Any) -> Ingestion:
        """Raises `KeyError` for a missing field and `ValueError` for a non-object or non-string
        value.
        """
        if not isinstance(payload, dict):
            raise ValueError(f"ingestion is not a JSON object: {payload!r}")
        execution, created = payload["workflow_execution_id"], payload["creation_timestamp"]
        if not isinstance(execution, str) or not isinstance(created, str):
            raise ValueError(f"ingestion fields are not strings: {payload!r}")
        return cls(workflow_execution_id=execution, creation_timestamp=created)


def _utc_iso(value: object) -> str:
    """BigQuery's `datetime` and Spanner's `DatetimeWithNanoseconds` give the same text."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"IngestionHistory timestamp is not a timezone-aware datetime: {value!r}")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class HistoryRow:
    """Normalised so either driver's row hashes alike. `completed_at` is `None` while the import
    runs.
    """

    workflow_execution_id: str
    status: str
    failed: bool
    created_at: str
    completed_at: str | None

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> HistoryRow:
        """Raises `ValueError` for a timestamp that is not timezone-aware."""
        completed = row["CompletionTimestamp"]
        return cls(
            workflow_execution_id=str(row["WorkflowExecutionID"]),
            status=str(row["Status"]),
            failed=bool(row["IngestionFailure"]),
            created_at=_utc_iso(row["CreationTimestamp"]),
            completed_at=None if completed is None else _utc_iso(completed),
        )

    @property
    def ingestion(self) -> Ingestion:
        return Ingestion(
            workflow_execution_id=self.workflow_execution_id,
            creation_timestamp=str(datetime.fromisoformat(self.created_at)),
        )


@dataclass(frozen=True, slots=True)
class ImportKey:
    """The newest and newest successful `IngestionHistory` rows and the `IngestionLock` owner.

    The lock stays out of `stamp`, so taking it does not change the key.
    """

    newest: HistoryRow
    newest_success: HistoryRow | None
    lock_owner: str | None

    @classmethod
    def from_rows(
        cls,
        lock: Mapping[str, object] | None,
        newest: Mapping[str, object],
        newest_success: Mapping[str, object] | None,
    ) -> ImportKey:
        """A missing lock row, or no `LockOwner`, is unheld."""
        owner = None if lock is None else lock.get("LockOwner")
        return cls(
            newest=HistoryRow.from_row(newest),
            newest_success=None if newest_success is None else HistoryRow.from_row(newest_success),
            lock_owner=str(owner) if owner else None,
        )

    @property
    def stamp(self) -> str:
        rows = [self.newest, self.newest_success]
        payload = json.dumps(
            [None if row is None else asdict(row) for row in rows],
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    @property
    def buildable(self) -> bool:
        """`False` while an import could have left the database partly written."""
        return self.lock_owner is None and self.newest == self.newest_success


def read_import_key_bq(bq: BigQueryReader, *, connection: str) -> ImportKey | None:
    """`None` with no history. The lock is read first, so an import starting after it shows as
    unfinished.
    """

    def first(statement: str, columns: str, order: str = "") -> Mapping[str, object] | None:
        sql = f'SELECT {columns}\nFROM EXTERNAL_QUERY("{connection}", "{statement}")'
        rows = bq.query(f"{sql}\n{order}" if order else sql)
        return rows[0] if rows else None

    history_columns = ", ".join(_HISTORY_COLUMNS)
    lock = first(_LOCK_SQL, "LockOwner")
    newest = first(_HISTORY_SQL, history_columns, _NEWEST_FIRST)
    if newest is None:
        return None
    return ImportKey.from_rows(lock, newest, first(_SUCCESS_SQL, history_columns, _NEWEST_FIRST))


class SpannerSnapshot(Protocol):
    def execute_sql(self, sql: str) -> Iterable[Sequence[object]]: ...


def read_import_key(snapshot: SpannerSnapshot) -> ImportKey | None:
    """`snapshot` must be multi-use, as this runs three statements. `None` with no history."""

    def first(sql: str, columns: Sequence[str]) -> Mapping[str, object] | None:
        for row in snapshot.execute_sql(sql):
            return dict(zip(columns, row, strict=True))
        return None

    lock = first(_LOCK_SQL, ("LockOwner",))
    newest = first(f"{_HISTORY_SQL} {_NEWEST_FIRST}", _HISTORY_COLUMNS)
    if newest is None:
        return None
    return ImportKey.from_rows(
        lock, newest, first(f"{_SUCCESS_SQL} {_NEWEST_FIRST}", _HISTORY_COLUMNS)
    )


def new_build_id() -> str:
    """The timestamp prefix sorts a listing by build start."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


def emit(event: str, file: TextIO | None = None, /, **fields: object) -> None:
    """One structured JSON line, which Cloud Logging parses into `jsonPayload`.

    A task whose stdout is its output passes `sys.stderr`. `file` is positional, so every keyword is
    a field.
    """
    payload = {"event": event, "severity": "INFO", **fields}
    print(json.dumps(payload, sort_keys=True, default=str), file=file)


def prune_versions(
    root: str,
    *,
    pointer_build_id: Callable[[bytes], str],
    grace_seconds: float,
    now: Callable[[], float] = time.time,
    pointer_prefix: str | None = None,
) -> tuple[str, ...]:
    """Delete, and return, the build ids no pointer names and that no reader can still be using.

    Every pointer and the build's newest file must be `grace_seconds`, the job's maximum runtime,
    old: a younger build may be a publish in progress and a younger pointer may have just moved.
    Pointers are read before the listing, so a later write shows as young. A missing or unreadable
    pointer deletes nothing.
    """
    pointers = [POINTER_FILE]
    if pointer_prefix is not None:
        pointers.extend(
            f"{pointer_prefix}/{name}"
            for name in list_uri_object_times(join_uri(root, pointer_prefix))
            if "/" not in name
        )
    live_build_ids: set[str] = set()
    for pointer in pointers:
        uri = join_uri(root, pointer)
        try:
            live_build_ids.add(pointer_build_id(read_uri_bytes(uri)))
        except Exception:
            logger.warning(
                "prune: the pointer at %r could not be read; pruning nothing this run rather "
                "than risk deleting the build it names",
                uri,
                exc_info=True,
            )
            return ()
    current_time = now()
    times = list_uri_object_times(root)
    listed_pointers = [POINTER_FILE]
    if pointer_prefix is not None:
        listed_pointers.extend(
            relative
            for relative in times
            if relative.startswith(f"{pointer_prefix}/") and relative.count("/") == 1
        )
    if POINTER_FILE not in times or any(
        current_time - times[pointer] < grace_seconds for pointer in listed_pointers
    ):
        return ()

    newest_by_build: dict[str, float] = {}
    for relative, written in times.items():
        parts = relative.split("/")
        if len(parts) < 3 or parts[0] != VERSIONS_PREFIX:
            continue
        build_id = parts[1]
        newest_by_build[build_id] = max(written, newest_by_build.get(build_id, written))
    to_delete = tuple(
        sorted(
            build_id
            for build_id, newest in newest_by_build.items()
            if build_id not in live_build_ids and current_time - newest >= grace_seconds
        )
    )
    for build_id in to_delete:
        delete_uri_prefix(join_uri(root, VERSIONS_PREFIX, build_id))
    return to_delete


def _read_state(uri: str) -> tuple[str, float] | None:
    """`None` when missing or malformed."""
    try:
        payload = json.loads(read_uri_bytes(uri))
        stamp, first_seen_at = payload["fingerprint_stamp"], float(payload["first_seen_at"])
    except (FileNotFoundError, ArtifactUriError, ValueError, KeyError, TypeError):
        return None
    return (stamp, first_seen_at) if isinstance(stamp, str) else None


def unpublished_seconds(root: str, *, state_file: str, stamp: str, now: float) -> float:
    """Call only while the published stamp differs from `stamp`. The first call for a stamp returns
    0.
    """
    uri = join_uri(root, state_file)
    state = _read_state(uri)
    if state is None or state[0] != stamp:
        started = {"fingerprint_stamp": stamp, "first_seen_at": now}
        write_uri_bytes(uri, json.dumps(started).encode("utf-8"))
        return 0.0
    return now - state[1]


def tracked_stamp(root: str, *, state_file: str) -> str | None:
    """For a run that cannot compute its stamp, such as one that finds an active `IngestionLock`."""
    state = _read_state(join_uri(root, state_file))
    return state[0] if state is not None else None


@dataclass(frozen=True, slots=True)
class Lease:
    build_id: str
    expires_at: float
    generation: str


def acquire_lease(
    root: str, *, build_id: str, ttl_seconds: float, now: Callable[[], float] = time.time
) -> Lease | None:
    """Take the create-only lease at `root`, or `None` when another build has it.

    An expired or unparsable lease is reclaimed by a conditional write, so only one run wins.
    `ttl_seconds` is the job's maximum runtime.
    """
    uri = join_uri(root, LEASE_FILE)
    taken_at = now()
    found = read_uri_bytes_and_generation(uri)
    expected: str | None = None
    if found is not None:
        raw, expected = found
        try:
            if float(json.loads(raw)["expires_at"]) > taken_at:
                return None
        except (ValueError, KeyError, TypeError):
            logger.warning("lease at %r does not parse; reclaiming it", uri)
    expires_at = taken_at + ttl_seconds
    payload = json.dumps({"build_id": build_id, "expires_at": expires_at}, sort_keys=True).encode(
        "utf-8"
    )
    if not write_uri_bytes_if_unchanged(uri, payload, expected_generation=expected):
        return None
    # Release needs this write's token, which the conditional write does not return.
    written = read_uri_bytes_and_generation(uri)
    if written is None or written[0] != payload:
        return None
    return Lease(build_id=build_id, expires_at=expires_at, generation=written[1])


def release_lease(root: str, lease: Lease) -> bool:
    """`False` means another run reclaimed it after it lapsed."""
    return delete_uri_if_unchanged(join_uri(root, LEASE_FILE), expected_generation=lease.generation)


__all__ = [
    "LEASE_FILE",
    "AliasOnlySettings",
    "BigQueryReader",
    "HistoryRow",
    "ImportKey",
    "Ingestion",
    "Lease",
    "LiveBigQuery",
    "SpannerSnapshot",
    "acquire_lease",
    "emit",
    "new_build_id",
    "prune_versions",
    "read_import_key",
    "read_import_key_bq",
    "release_lease",
    "tracked_stamp",
    "unpublished_seconds",
]
