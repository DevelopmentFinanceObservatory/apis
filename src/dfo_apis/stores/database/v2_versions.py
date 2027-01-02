"""Rows of the v2 dataset, version and retention tables, inside a caller's `Transaction`.

A version row is written once; a later build rewrites only an expired one, a changed one
(`replace_build`) or one no release built. The head moves only to an observation no earlier than the
current one, ordered by release activation, then read time. A kept version has no `expires_at` while
a `hold` on it is live. Written timestamps come from the database clock.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, NamedTuple, cast

from dfo_apis.stores.database import api_heads, component_live
from dfo_apis.stores.database.allowance_units import refund_units
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import BOUND_MEMBERS, BUILD, Statement, build_facts

type FileFormat = Literal["parquet", "data", "csv", "codes", "xlsx", "bundle"]
"""`parquet` is the canonical frame, `data` the named Parquet of the same rows."""
type PublicFormat = Literal["parquet", "frame", "csv", "xlsx", "bundle"]
type HolderKind = Literal["component", "component_attempt", "page", "share", "version", "pin"]
type KnownBy = Literal["release", "refresh_date", "age"]
type MappingKind = Literal["spec_v1", "ops"]
type MappingSupport = Literal["single", "bytes_equal", "rows_equal"]
type HeldReason = Literal["no_family", "placement_error", "merge_unverified", "pinned_variable"]

STORED_KEYS: Mapping[PublicFormat, FileFormat] = {
    "parquet": "data",
    "frame": "parquet",
    "csv": "csv",
    "xlsx": "xlsx",
    "bundle": "bundle",
}
"""The recorded file each public format serves. A recorded key with no public format is internal."""

# What each recorded file is written from.
_WRITTEN_FROM: Mapping[FileFormat, tuple[FileFormat, ...]] = {
    "parquet": ("parquet",),
    "data": ("parquet",),
    "csv": ("csv",),
    "codes": ("codes",),
    "xlsx": ("data",),
    "bundle": ("csv", "codes"),
}


def can_make(files: Mapping[FileFormat, object], file_format: FileFormat) -> bool:
    """Whether `files` records `file_format` or everything it is written from."""
    return file_format in files or all(
        source != file_format and can_make(files, source) for source in _WRITTEN_FROM[file_format]
    )


def names_pending(
    files: Mapping[FileFormat, object], file_format: PublicFormat | Literal["json"]
) -> bool:
    """Whether a format stating the named Parquet's rows must wait for that file to be written."""
    return file_format in ("parquet", "json", "xlsx") and "data" not in files


def can_make_sql(files: str, file_format: str) -> str:
    """SQL: whether a file job can write the format now, over the `jsonb` of recorded files."""
    written_from = " ".join(
        f"WHEN '{made}' THEN ARRAY[{', '.join(f"'{source}'" for source in sources)}]"
        for made, sources in _WRITTEN_FROM.items()
    )
    return f"({files} ? {file_format} OR {files} ?& (CASE {file_format} {written_from} END))"


@dataclass(frozen=True)
class RecordedFile:
    object_name: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Dataset:
    """A v2 dataset row; its definition is the `spec_registry` row of the same id.

    The head is `latest_version` with the observation that set it. `head_sources_read_at` or
    `head_activation_read_at` behind `head_read_at` means a writer moved the head without recording
    them.
    """

    dataset_id: str
    identity_version: str
    latest_version: str | None
    head_release_read_at: datetime | None
    head_read_at: datetime | None
    checked_at: datetime | None
    last_used_at: datetime
    stale_at: datetime | None
    created_at: datetime
    head_sources_read_at: datetime | None = None
    head_activation: int | None = None
    head_activation_read_at: datetime | None = None
    head_scope_unsettled_read_at: datetime | None = None
    head_kept_at: datetime | None = None
    head_refused: Mapping[str, object] | None = None

    @property
    def scope_unsettled(self) -> bool:
        """Whether the head took countries with data for the full place list, so rows can lack
        places.
        """
        return (
            self.head_read_at is not None and self.head_scope_unsettled_read_at == self.head_read_at
        )

    @property
    def observed_activation(self) -> int | None:
        """None also when a writer moved the head without recording it; such a head is rebuilt once."""
        if self.head_read_at is None or self.head_activation_read_at != self.head_read_at:
            return None
        return self.head_activation


@dataclass(frozen=True)
class Version:
    """A v2 version row.

    `release_read_at` and `read_at` describe the build that wrote the row and order nothing.
    `release` is None for a version kept from a v1 pin, and `manifest` is None on a calculation.
    """

    version_id: str
    dataset_id: str
    built_at: datetime
    read_at: datetime
    release: str | None
    release_read_at: datetime
    facts: Mapping[str, object]
    files: Mapping[FileFormat, RecordedFile]
    window_end: Mapping[str, object] | None = None
    resolved_periods: Mapping[str, object] | None = None
    inputs: Mapping[str, str] = field(default_factory=dict)
    manifest: Mapping[str, object] | None = None
    expires_at: datetime | None = None
    kept_at: datetime | None = None
    released_at: datetime | None = None
    cited_at: datetime | None = None
    delete_marked_at: datetime | None = None

    @property
    def record(self) -> BuildRecord:
        return BuildRecord(self.manifest or {})

    @property
    def build_token(self) -> str | None:
        """The canonical Parquet's object name. It changes with every build attempt, even one that
        writes the same bytes, and with every staging of other Parquet bytes.

        A file job compares it under the row lock. It stays when other files change.
        """
        parquet = self.files.get("parquet")
        return None if parquet is None else parquet.object_name


class Observation(NamedTuple):
    """One build's read, which orders it against another build's for the dataset's head
    (`order`): the activation of the release pointer the build read under
    (`dfo_data_tools.release.serving.service.Release.activation`), then when it began reading
    its sources. `release_read_at`, when that release read the graph, is recorded and orders
    nothing. An observation with no activation orders before every one with one.
    `scope_unsettled` says whether the build took the countries with data because a read of the
    full list of places timed out or failed. It is recorded and orders nothing."""

    activation: int | None
    read_at: datetime
    release_read_at: datetime
    scope_unsettled: bool = False

    @property
    def order(self) -> tuple[int, datetime]:
        return (0 if self.activation is None else self.activation, self.read_at)


class VersionCursor(NamedTuple):
    built_at: datetime
    version_id: str


@dataclass(frozen=True)
class AnsweredVersion(Version):
    """`set_aside` means the dataset's old id was set aside, so no route of the dataset answers."""

    set_aside: bool = field(kw_only=True)


@dataclass(frozen=True)
class HoldCharge:
    units: Mapping[str, str]
    charged_at: datetime


@dataclass(frozen=True)
class Hold:
    """`charge` is still held; units are refunded when the row ends on a version never kept."""

    hold_id: int
    version_id: str
    holder_kind: HolderKind
    holder_id: str
    created_at: datetime
    released_at: datetime | None
    charge: HoldCharge | None = None


LINEAGE_PREFIX = "lineage:"
"""Withdrawal inherited from derivation. No operator name starts with it."""

ROWS_PREFIX = "rows:"
"""Withdrawal for sharing a withdrawn source row."""

INHERITED = (LINEAGE_PREFIX, ROWS_PREFIX)


def takedown_root(withdrawn_by: str) -> str | None:
    prefix = next((each for each in INHERITED if withdrawn_by.startswith(each)), None)
    return None if prefix is None else withdrawn_by.removeprefix(prefix)


@dataclass(frozen=True)
class Withdrawal:
    version_id: str
    withdrawn_by: str
    reason: str
    withdrawn_at: datetime
    replaced_by: str | None

    @property
    def inherited_from(self) -> str | None:
        if self.withdrawn_by.startswith(LINEAGE_PREFIX):
            return self.withdrawn_by.removeprefix(LINEAGE_PREFIX)
        return None


@dataclass(frozen=True)
class VersionSource:
    source: str
    revision: str
    known_by: KnownBy


@dataclass(frozen=True)
class IdMapping:
    old_id: str
    new_id: str
    kind: MappingKind
    support: MappingSupport


_DATASET_COLUMNS = (
    "dataset_id, identity_version, latest_version, head_release_read_at, head_read_at, "
    "checked_at, last_used_at, stale_at, created_at, head_sources_read_at, head_activation, "
    "head_activation_read_at, head_scope_unsettled_read_at, head_kept_at, head_refused"
)
# An insert and an expired refresh write all of these, so a row is one build's output.
_BUILD_COLUMNS = (
    "built_at, read_at, release, release_read_at, facts, files, window_end, resolved_periods, "
    "inputs, manifest, expires_at"
)
_VERSION_COLUMNS = (
    f"id, dataset_id, {_BUILD_COLUMNS}, kept_at, released_at, cited_at, delete_marked_at"
)
_ANSWERED_COLUMNS = (
    f"{_VERSION_COLUMNS}, "
    "EXISTS (SELECT 1 FROM datasets.held_id WHERE old_id = v2_version.dataset_id) AS set_aside"
)
_HOLD_COLUMNS = (
    "id, version_id, holder_kind, holder_id, created_at, released_at, charge, charged_at"
)


def database_now(tx: Transaction) -> datetime:
    """The transaction's `now()`, shared by every write of one publication."""
    row = tx.fetch_one("SELECT now() AS now")
    assert row is not None
    return cast(datetime, row["now"])


def registered_identity_version(tx: Transaction, dataset_id: str) -> str | None:
    """None when unregistered; a dataset row's foreign key needs the definition."""
    row = tx.fetch_one(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", (dataset_id,)
    )
    return None if row is None else cast(str, row["identity_version"])


def insert_dataset(tx: Transaction, *, dataset_id: str, identity_version: str) -> bool:
    row = tx.fetch_one(
        "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, %s) "
        "ON CONFLICT (dataset_id) DO NOTHING RETURNING dataset_id",
        (dataset_id, identity_version),
    )
    return row is not None


def get_dataset(tx: Transaction, dataset_id: str) -> Dataset | None:
    row = tx.fetch_one(
        f"SELECT {_DATASET_COLUMNS} FROM datasets.v2_dataset WHERE dataset_id = %s",
        (dataset_id,),
    )
    return None if row is None else Dataset(**cast("dict[str, Any]", row))


def observe_head(
    tx: Transaction,
    *,
    dataset_id: str,
    version_id: str,
    observation: Observation,
    sources: Sequence[VersionSource],
) -> bool:
    """Record a build's observation, moving the head to `version_id` if it is no older than the
    head's.

    Returns whether it moved. The row lock is `FOR NO KEY UPDATE`, compatible with the `KEY SHARE`
    of a version insert's foreign key, so two publications do not deadlock.
    """
    row = tx.fetch_one(
        "SELECT latest_version, head_read_at, head_activation, head_activation_read_at "
        "FROM datasets.v2_dataset WHERE dataset_id = %s FOR NO KEY UPDATE",
        (dataset_id,),
    )
    if row is None:
        return False
    head_read_at = cast("datetime | None", row["head_read_at"])
    head_activation = cast("int | None", row["head_activation"])
    if (
        head_read_at is not None
        and head_activation is not None
        and row["head_activation_read_at"] == head_read_at
    ):
        head = (head_activation, head_read_at)
        if observation.order < head or (
            observation.order == head and row["latest_version"] != version_id
        ):
            return False
    recorded_at = None if observation.activation is None else observation.read_at
    moved = tx.fetch_one(
        "UPDATE datasets.v2_dataset SET latest_version = %s, head_release_read_at = %s, "
        "head_read_at = %s, head_sources_read_at = %s, checked_at = %s, head_activation = %s, "
        "head_activation_read_at = %s, head_scope_unsettled_read_at = %s, head_kept_at = NULL, "
        "head_refused = NULL "
        "WHERE dataset_id = %s RETURNING dataset_id",
        (
            version_id,
            observation.release_read_at,
            observation.read_at,
            observation.read_at,
            observation.read_at,
            observation.activation,
            recorded_at,
            observation.read_at if observation.scope_unsettled else None,
            dataset_id,
        ),
    )
    if moved is None:
        return False
    tx.execute("DELETE FROM datasets.head_source WHERE dataset_id = %s", (dataset_id,))
    for source in sources:
        tx.execute(
            "INSERT INTO datasets.head_source (dataset_id, source, revision, known_by) "
            "VALUES (%s, %s, %s, %s)",
            (dataset_id, source.source, source.revision, source.known_by),
        )
    return True


@dataclass(frozen=True)
class Head:
    """`sources` is None when no observation recorded them."""

    dataset: Dataset
    sources: tuple[VersionSource, ...] | None


_HEAD_QUERY = (
    f"SELECT {_DATASET_COLUMNS}, (SELECT coalesce(jsonb_agg(jsonb_build_object("
    "'source', s.source, 'revision', s.revision, 'known_by', s.known_by) "
    "ORDER BY s.source), '[]'::jsonb) FROM datasets.head_source s "
    "WHERE s.dataset_id = d.dataset_id) AS sources FROM datasets.v2_dataset d WHERE d.dataset_id"
)


def get_head(tx: Transaction, dataset_id: str) -> Head | None:
    """One statement, so the sources belong to the head the row names."""
    row = tx.fetch_one(f"{_HEAD_QUERY} = %s", (dataset_id,))
    return None if row is None else _head(row)


def get_heads(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, Head]:
    rows = tx.fetch_all(f"{_HEAD_QUERY} = ANY(%s)", (sorted(set(dataset_ids)),))
    return {head.dataset.dataset_id: head for head in map(_head, rows)}


def _head(row: Mapping[str, object]) -> Head:
    fields = cast("dict[str, Any]", dict(row))
    recorded = cast("list[dict[str, Any]]", fields.pop("sources"))
    dataset = Dataset(**fields)
    if dataset.head_read_at is None or dataset.head_sources_read_at != dataset.head_read_at:
        return Head(dataset=dataset, sources=None)
    return Head(dataset=dataset, sources=tuple(VersionSource(**source) for source in recorded))


def lock_dataset(tx: Transaction, dataset_id: str) -> None:
    """Lock as `observe_head` does, so the head read next stays the head."""
    tx.fetch_one(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = %s FOR NO KEY UPDATE",
        (dataset_id,),
    )


def keep_head(tx: Transaction, *, dataset_id: str) -> None:
    """A caller that also writes version rows takes the dataset lock first."""
    tx.execute(
        "UPDATE datasets.v2_dataset SET head_kept_at = now() WHERE dataset_id = %s", (dataset_id,)
    )


def refuse_head(tx: Transaction, *, dataset_id: str, refusal: Mapping[str, object]) -> None:
    """Record why the next build was refused. The caller fails the refused job in the same
    transaction.
    """
    tx.execute(
        "UPDATE datasets.v2_dataset SET head_refused = %s "
        "WHERE dataset_id = %s AND latest_version IS NOT NULL",
        (dict(refusal), dataset_id),
    )


def hold_heads(tx: Transaction, datasets: Sequence[Dataset], *, activation: int) -> None:
    """Record that the release of `activation` changes nothing these heads read. Locks in id order."""
    if not datasets:
        return
    tx.execute(
        "WITH held AS (SELECT d.dataset_id FROM datasets.v2_dataset d "
        "JOIN unnest(%s::text[], %s::timestamptz[]) AS compared (dataset_id, read_at) "
        "ON compared.dataset_id = d.dataset_id WHERE d.head_read_at = compared.read_at "
        "AND d.head_activation_read_at = d.head_read_at AND d.head_activation < %s "
        "ORDER BY d.dataset_id FOR NO KEY UPDATE OF d) "
        "UPDATE datasets.v2_dataset d SET head_activation = %s FROM held "
        "WHERE d.dataset_id = held.dataset_id",
        (
            [each.dataset_id for each in datasets],
            [each.head_read_at for each in datasets],
            activation,
            activation,
        ),
    )


def newest_activation(tx: Transaction) -> int | None:
    """Reads every dataset."""
    row = tx.fetch_one("SELECT max(head_activation) AS newest FROM datasets.v2_dataset")
    return None if row is None else cast("int | None", row["newest"])


def clear_stale(tx: Transaction, *, dataset_id: str, read_at: datetime) -> bool:
    """Clear a stale mark set at or before `read_at`; a later one stays. Returns whether none
    remains.
    """
    row = tx.fetch_one(
        "UPDATE datasets.v2_dataset SET stale_at = NULL "
        "WHERE dataset_id = %s AND (stale_at IS NULL OR stale_at <= %s) RETURNING dataset_id",
        (dataset_id, read_at),
    )
    return row is not None


_MARKED = "stale_at = clock_timestamp(), head_kept_at = NULL, head_refused = NULL"
"""A new mark moves the time, so no build or refusal from before it outlasts it. The clock is read
under the dataset lock, which builds take before reading.
"""


def mark_stale(tx: Transaction, dataset_id: str) -> bool:
    """Returns whether the dataset exists."""
    lock_dataset(tx, dataset_id)
    row = tx.fetch_one(
        f"UPDATE datasets.v2_dataset SET {_MARKED} WHERE dataset_id = %s RETURNING dataset_id",
        (dataset_id,),
    )
    return row is not None


@dataclass(frozen=True, slots=True)
class BuiltHead:
    dataset_id: str
    head_read_at: datetime | None
    stale_at: datetime | None
    sources: tuple[str, ...]
    identity_bytes: bytes
    rows: int | None
    withdrawn: bool
    traced_growth_rate: bool | None


def built_heads(tx: Transaction, *, after: str, limit: int) -> list[BuiltHead]:
    rows = tx.fetch_all(
        "SELECT d.dataset_id, d.head_read_at, d.stale_at, r.identity_bytes, "
        "CASE jsonb_typeof(v.facts #> '{coverage,rows}') WHEN 'number' "
        "THEN (v.facts #>> '{coverage,rows}')::numeric::bigint END AS rows, "
        f"{withdrawn_condition('d.latest_version')} AS withdrawn, "
        # The CASE leaves the manifest of a version with rows unread.
        "CASE WHEN (v.facts #> '{coverage,rows}') = '0'::jsonb "
        "THEN CASE WHEN v.manifest @? '$.trace.resolved_stat_vars[*].stat_type' "
        "THEN v.manifest @? '$.trace.resolved_stat_vars[*].stat_type ? (@ == \"growthRate\")' "
        "END END AS traced_growth_rate, "
        "ARRAY(SELECT s.source FROM datasets.head_source s "
        "WHERE s.dataset_id = d.dataset_id) AS sources "
        "FROM datasets.v2_dataset d JOIN datasets.spec_registry r ON r.spec_id = d.dataset_id "
        "JOIN datasets.v2_version v ON v.id = d.latest_version "
        "WHERE d.latest_version IS NOT NULL AND d.dataset_id > %s ORDER BY d.dataset_id LIMIT %s",
        (after, limit),
    )
    return [
        BuiltHead(
            dataset_id=cast(str, row["dataset_id"]),
            head_read_at=cast("datetime | None", row["head_read_at"]),
            stale_at=cast("datetime | None", row["stale_at"]),
            sources=tuple(cast("list[str]", row["sources"])),
            identity_bytes=cast(bytes, row["identity_bytes"]),
            rows=cast("int | None", row["rows"]),
            withdrawn=cast(bool, row["withdrawn"]),
            traced_growth_rate=cast("bool | None", row["traced_growth_rate"]),
        )
        for row in rows
    ]


def due_for_mark(head: BuiltHead, *, before: datetime) -> bool:
    """A head with no read time is stale without a mark."""
    return (
        head.head_read_at is not None
        and head.head_read_at < before
        and (head.stale_at is None or head.stale_at < before)
    )


class Marks(NamedTuple):
    """`skipped` heads were locked by another transaction."""

    marked: int
    locked: int


def mark_heads_stale(tx: Transaction, dataset_ids: Sequence[str], *, before: datetime) -> Marks:
    """Mark stale each head built before `before`, skipping locked rows and withdrawn versions.

    A later takedown waits for the row and marks it stale itself.
    """
    due = (
        "dataset_id = ANY(%s) AND head_read_at < %s AND (stale_at IS NULL OR stale_at < %s) "
        f"AND NOT {withdrawn_condition('latest_version')}"
    )
    rows = tx.fetch_all(
        f"SELECT dataset_id FROM datasets.v2_dataset WHERE {due} "
        "ORDER BY dataset_id FOR NO KEY UPDATE SKIP LOCKED",
        (sorted(dataset_ids), before, before),
    )
    held = [cast(str, row["dataset_id"]) for row in rows]
    left = tx.fetch_all(
        f"SELECT dataset_id FROM datasets.v2_dataset WHERE {due} AND dataset_id <> ALL(%s)",
        (sorted(dataset_ids), before, before, held),
    )
    marked = tx.fetch_all(
        f"UPDATE datasets.v2_dataset SET {_MARKED} WHERE {due} RETURNING dataset_id",
        (held, before, before),
    )
    return Marks(marked=len(marked), locked=len(left))


def insert_version(tx: Transaction, version: Version) -> bool:
    """Returns whether this call wrote it; an existing row stays."""
    values = (
        version.version_id,
        version.dataset_id,
        *_build_values(version),
        version.kept_at,
        version.released_at,
        version.cited_at,
        version.delete_marked_at,
    )
    row = tx.fetch_one(
        f"INSERT INTO datasets.v2_version ({_VERSION_COLUMNS}) "
        f"VALUES ({', '.join(['%s'] * len(values))}) "
        "ON CONFLICT (id) DO NOTHING RETURNING id",
        values,
    )
    return row is not None


def _build_values(version: Version) -> tuple[object, ...]:
    return (
        version.built_at,
        version.read_at,
        version.release,
        version.release_read_at,
        dict(version.facts),
        _files_json(version.files),
        None if version.window_end is None else dict(version.window_end),
        None if version.resolved_periods is None else dict(version.resolved_periods),
        dict(version.inputs),
        None if version.manifest is None else dict(version.manifest),
        version.expires_at,
    )


class LockedVersion(NamedTuple):
    """A locked version row and its withdrawal. A writer records nothing for a withdrawn one."""

    row: Version | None
    withdrawal: Withdrawal | None


def lock_version(tx: Transaction, version_id: str) -> LockedVersion:
    """Lock the row `FOR NO KEY UPDATE` and read its withdrawal after.

    Takedown writes withdrawals under the same locks, so neither misses the other.
    """
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s FOR NO KEY UPDATE",
        (version_id,),
    )
    return LockedVersion(
        row=None if row is None else _version(row), withdrawal=get_withdrawal(tx, version_id)
    )


@dataclass(frozen=True)
class Moved:
    """The canonical Parquet was replaced since the caller read the row."""

    row: Version
    withdrawal: Withdrawal | None


def lock_built(tx: Transaction, version_id: str, token: str | None) -> LockedVersion | Moved:
    """As `lock_version`, or `Moved` when `build_token` differs from `token`."""
    locked = lock_version(tx, version_id)
    if locked.row is not None and locked.row.build_token != token:
        return Moved(row=locked.row, withdrawal=locked.withdrawal)
    return locked


def refresh_expired_version(
    tx: Transaction, version: Version, *, expired_by: datetime | None = None
) -> bool:
    """Rewrite an expired version with the new build, unkept. Returns whether it did.

    A version kept before is marked for delete, as no row names its old pinned copies. Pass the
    database clock as `expired_by` for a v1 pin, whose `built_at` is the pin's preparation time.
    The caller replaces the sources.
    """
    values = _build_values(version)
    row = tx.fetch_one(
        f"UPDATE datasets.v2_version SET ({_BUILD_COLUMNS}) = "
        f"ROW({', '.join(['%s'] * len(values))}), "
        "kept_at = NULL, released_at = NULL, "
        "delete_marked_at = COALESCE(delete_marked_at, CASE WHEN kept_at IS NOT NULL THEN now() END) "
        "WHERE id = %s AND expires_at IS NOT NULL AND expires_at <= %s RETURNING id",
        (*values, version.version_id, version.built_at if expired_by is None else expired_by),
    )
    return row is not None


def complete_unbuilt_version(tx: Transaction, version: Version) -> bool:
    """Write a build onto a row no release built, keeping its files and retention columns.

    The caller replaces the version's sources.
    """
    columns = _BUILD_COLUMNS.removesuffix(", expires_at")
    values = _build_values(version)[:-1]
    placeholders = ["%s"] * len(values)
    placeholders[4] = "jsonb_set(%s::jsonb, '{files}', facts -> 'files')"
    placeholders[5] = "files"
    row = tx.fetch_one(
        f"UPDATE datasets.v2_version SET ({columns}) = ROW({', '.join(placeholders)}) "
        "WHERE id = %s AND release IS NULL RETURNING id",
        (*values[:5], *values[6:], version.version_id),
    )
    return row is not None


def replace_build(
    tx: Transaction,
    version: Version,
    *,
    expected: Mapping[FileFormat, RecordedFile],
) -> bool:
    """Replace the build on an unexpired row whose `files` are still `expected`.

    Retention columns stay. The caller locks the row and replaces the sources.
    """
    columns = _BUILD_COLUMNS.removesuffix(", expires_at")
    values = _build_values(version)[:-1]
    row = tx.fetch_one(
        f"UPDATE datasets.v2_version SET ({columns}) = ROW({', '.join(['%s'] * len(values))}) "
        "WHERE id = %s AND files = %s::jsonb "
        "AND (expires_at IS NULL OR expires_at > %s) RETURNING id",
        (*values, version.version_id, _files_json(expected), version.built_at),
    )
    return row is not None


def unnamed_versions(tx: Transaction, *, after: str, limit: int) -> list[Version]:
    rows = tx.fetch_all(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version "
        "WHERE id > %s AND NOT files ? 'data' AND (expires_at IS NULL OR expires_at > now()) "
        "ORDER BY id LIMIT %s",
        (after, limit),
    )
    return [_version(row) for row in rows]


def replace_files(
    tx: Transaction,
    version_id: str,
    files: Mapping[FileFormat, RecordedFile],
    *,
    facts: Mapping[str, object],
) -> None:
    """The caller locks the row and checks the replaced files first."""
    tx.execute(
        "UPDATE datasets.v2_version SET files = %s, "
        "facts = jsonb_set(facts, '{files}', %s::jsonb) WHERE id = %s",
        (_files_json(files), dict(facts), version_id),
    )


def restate(
    tx: Transaction,
    row: Version,
    statement: Statement,
    *,
    periods: Mapping[str, object] | None = None,
) -> None:
    """Change what a locked version states of its figures, building no file."""
    tx.execute(
        "UPDATE datasets.v2_version SET facts = %s, "
        "resolved_periods = COALESCE(%s::jsonb, resolved_periods) WHERE id = %s",
        (statement.over(row.facts), None if periods is None else dict(periods), row.version_id),
    )


def record_file(
    tx: Transaction, *, version_id: str, file_format: FileFormat, file: RecordedFile
) -> bool:
    """An already recorded file stays."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET files = files || %s "
        "WHERE id = %s AND files -> %s IS NULL RETURNING id",
        (_files_json({file_format: file}), version_id, file_format),
    )
    return row is not None


def forget_file(
    tx: Transaction, *, version_id: str, file_format: FileFormat, file: RecordedFile
) -> bool:
    """Remove a later-prepared file whose object was lost, so a job records it again."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET files = files - %s "
        "WHERE id = %s AND files -> %s ->> 'object' = %s RETURNING id",
        (file_format, version_id, file_format, file.object_name),
    )
    return row is not None


_RETENTION_KEY = "hashtextextended('datasets.retention', 0)"


def lock_retention(tx: Transaction, *, exclusive: bool = False) -> None:
    """The store-wide retention lock: shared by commits that assume a version is available,
    exclusive for takedown. Take it before every lock but a share slot's, and make no object call
    while holding it.
    """
    function = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    tx.execute(f"SELECT {function}({_RETENTION_KEY})")


def limit_lock_waits(tx: Transaction, timeout: timedelta) -> None:
    """A longer wait fails with `lock_not_available` and rolls back."""
    tx.execute(
        "SELECT set_config('lock_timeout', %s, true)",
        (f"{int(timeout.total_seconds() * 1000)}ms",),
    )


_TIMEOUT_STEP = timedelta(seconds=1)


class TimeLimitPassed(Exception):
    """A `TimeLimited` transaction asked for a statement past its limit."""


class TimeLimited:
    """`tx` under one overall time limit, lock waits included."""

    def __init__(self, tx: Transaction, limit: timedelta) -> None:
        self._tx = tx
        self._idle = f"{int(limit.total_seconds() * 1000)}ms"
        self._ends = time.monotonic() + limit.total_seconds()
        self._set_at: float | None = None

    def _limit(self) -> None:
        now = time.monotonic()
        if self._set_at is not None and now - self._set_at < _TIMEOUT_STEP.total_seconds():
            return
        # A timeout of 0 would turn the bound off.
        if (left_ms := int((self._ends - now) * 1000)) <= 0:
            raise TimeLimitPassed("the transaction's time limit has passed")
        self._set_at = now
        self._tx.execute(
            "SELECT set_config('statement_timeout', %s, true), "
            "set_config('idle_in_transaction_session_timeout', %s, true)",
            (f"{left_ms}ms", self._idle),
        )

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._limit()
        self._tx.execute(sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        self._limit()
        return self._tx.fetch_one(sql, params)

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self._limit()
        return self._tx.fetch_all(sql, params)


def lock_input_versions(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """`FOR SHARE` on a derived build's inputs, so takedown and publication never interleave."""
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT id FROM datasets.v2_version WHERE id = ANY(%s) ORDER BY id FOR SHARE",
        (list(version_ids),),
    )
    return [cast(str, row["id"]) for row in rows]


def derived_from(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """Every version derived from these, transitively, without them."""
    rows = tx.fetch_all(
        "WITH RECURSIVE closure(id) AS (SELECT unnest(%s::text[]) UNION "
        "SELECT v.id FROM closure c JOIN datasets.v2_version v "
        # Matches the expression indexed by `v2_version_inputs`.
        "ON jsonb_path_query_array(v.inputs, '$.*') ? c.id) "
        "SELECT id FROM closure WHERE id <> ALL(%s) ORDER BY id",
        (list(version_ids), list(version_ids)),
    )
    return [cast(str, row["id"]) for row in rows]


def input_closure(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    if not version_ids:
        return []
    rows = tx.fetch_all(
        """
        WITH RECURSIVE inputs(id) AS (
            SELECT unnest(%s::text[])
            UNION
            SELECT i.value FROM inputs JOIN datasets.v2_version v ON v.id = inputs.id
            CROSS JOIN LATERAL jsonb_each_text(v.inputs) i
        )
        SELECT id FROM inputs ORDER BY id
        """,
        (list(version_ids),),
    )
    return [cast(str, row["id"]) for row in rows]


@dataclass(frozen=True, slots=True)
class SavedFrames:
    """A frame can be kept while unexpired with nothing withdrawn in its input chain; an expired
    input does not count against it.
    """

    chains: Mapping[str, frozenset[str]]
    copyable: frozenset[str]

    @property
    def keepable(self) -> set[str]:
        return {root for root in self.chains if root in self.copyable}

    @property
    def holds(self) -> list[str]:
        return sorted(
            {version for root in self.keepable for version in self.chains[root] & self.copyable}
        )


def saved_frames(
    tx: Transaction, version_ids: Sequence[str], *, excluded: Collection[str] = ()
) -> SavedFrames:
    """`excluded` versions count as expired. Lock the chains first for a stable answer."""
    if not version_ids:
        return SavedFrames(chains={}, copyable=frozenset())
    rows = tx.fetch_all(
        """
        WITH RECURSIVE inputs(root, id) AS (
            SELECT id, id FROM unnest(%s::text[]) AS roots(id)
            UNION
            SELECT inputs.root, i.value
            FROM inputs JOIN datasets.v2_version v ON v.id = inputs.id
            CROSS JOIN LATERAL jsonb_each_text(v.inputs) i
        )
        SELECT inputs.root, inputs.id, w.version_id IS NOT NULL AS withdrawn,
               v.id IS NOT NULL AND (v.expires_at IS NULL OR v.expires_at > now()) AS copyable
        FROM inputs
        LEFT JOIN datasets.v2_version v ON v.id = inputs.id
        LEFT JOIN datasets.withdrawal w ON w.version_id = inputs.id
        """,
        (list(version_ids),),
    )
    withdrawn = {row["root"] for row in rows if row["withdrawn"]}
    chains: dict[str, set[str]] = {}
    for row in rows:
        if row["root"] not in withdrawn:
            chains.setdefault(cast(str, row["root"]), set()).add(cast(str, row["id"]))
    return SavedFrames(
        chains={root: frozenset(chain) for root, chain in chains.items()},
        copyable=frozenset(cast(str, row["id"]) for row in rows if row["copyable"]).difference(
            excluded
        ),
    )


def lock_versions(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """Locks in id order."""
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT id FROM datasets.v2_version WHERE id = ANY(%s) ORDER BY id FOR NO KEY UPDATE",
        (sorted(set(version_ids)),),
    )
    return [cast(str, row["id"]) for row in rows]


def mark_stale_where_latest(
    tx: Transaction, version_ids: Sequence[str], *, datasets: Collection[str] = ()
) -> list[str]:
    """Returns the ids. Locks in `dataset_id` order, as input locks and the daily delete do."""
    if not version_ids and not datasets:
        return []
    rows = tx.fetch_all(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE latest_version = ANY(%s) "
        "OR (dataset_id = ANY(%s) AND latest_version IS NOT NULL) "
        "ORDER BY dataset_id FOR NO KEY UPDATE",
        (sorted(set(version_ids)), sorted(set(datasets))),
    )
    dataset_ids = [cast(str, row["dataset_id"]) for row in rows]
    if dataset_ids:
        tx.execute(
            f"UPDATE datasets.v2_dataset SET {_MARKED} WHERE dataset_id = ANY(%s)",
            (dataset_ids,),
        )
    return dataset_ids


def _clean_latest(column: str) -> str:
    return f"""EXISTS (
        SELECT 1 FROM datasets.v2_dataset d
         WHERE d.dataset_id = {column} AND d.latest_version IS NOT NULL
           AND NOT EXISTS (
               SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = d.latest_version
           )
    )"""


def api_latest(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, str]:
    rows = tx.fetch_all(
        f"SELECT * FROM (SELECT n.id, {api_heads.api_latest('n.id')} AS latest "
        "FROM unnest(%s::text[]) AS n(id)) AS read WHERE latest IS NOT NULL",
        (sorted(dataset_ids),),
    )
    return {cast(str, row["id"]): cast(str, row["latest"]) for row in rows}


_BLOCKED_DATASETS = f"""
            UNION
            SELECT b.dataset_id, b.dataset_id FROM datasets.dataset_block b
             WHERE b.lifted_at IS NULL AND NOT {_clean_latest("b.dataset_id")}
            UNION
            SELECT dataset_id, dataset_id FROM ({api_heads.REVOKED_BEHIND_API}) AS revoked
"""

type WithheldUntil = Literal["lift", "build"]


@dataclass(frozen=True)
class KnownDataset:
    """A definition can be gone, and a block set by an earlier image has no names."""

    id: str
    ids: frozenset[str]
    names: frozenset[str] = frozenset()
    definitions: tuple[tuple[str, bytes], ...] = ()


@dataclass(frozen=True)
class WithdrawnDataset(KnownDataset):
    until: WithheldUntil = "build"


def read_withdrawn_datasets(tx: Transaction) -> tuple[WithdrawnDataset, ...]:
    """Every dataset whose figures Search does not show, until lifted and rebuilt clean.

    Cost grows with withdrawals and blocks, not with the number of datasets.
    """
    blocks = tx.fetch_one("SELECT to_regclass('datasets.dataset_block') IS NOT NULL AS present")
    with_blocks = blocks is not None and bool(blocks["present"])
    found: dict[str, set[str]] = {}
    waits: dict[str, WithheldUntil] = {}
    standing = (
        "EXISTS (SELECT 1 FROM datasets.dataset_block b "
        "WHERE b.dataset_id = root AND b.lifted_at IS NULL)"
        if with_blocks
        else "false"
    )
    for row in tx.fetch_all(
        f"{_withheld_walk(with_blocks=with_blocks)} "
        f"SELECT DISTINCT root, id, {standing} AS blocked FROM withdrawn ORDER BY root, id"
    ):
        root = cast(str, row["root"])
        found.setdefault(root, set()).add(cast(str, row["id"]))
        waits[root] = "lift" if row["blocked"] else "build"
    return tuple(
        WithdrawnDataset(**vars(known), until=waits[known.id])
        for known in known_datasets(tx, found, with_blocks=with_blocks)
    )


def known_datasets(
    tx: Transaction,
    ids: Mapping[str, Collection[str]],
    *,
    with_blocks: bool = True,
    blocks: Collection[tuple[str, str]] | None = None,
) -> list[KnownDataset]:
    every = sorted(set().union(*ids.values()))
    if not every:
        return []
    names: dict[str, set[str]] = {}
    if with_blocks:
        kept, params = "", [every]
        if blocks is not None:
            kept = " AND (b.dataset_id, b.version_id) IN (SELECT * FROM unnest(%s::text[], %s::text[]))"
            params += [[dataset for dataset, _ in blocks], [version for _, version in blocks]]
        # Read through `to_jsonb`, so a database without the column has no names.
        for row in tx.fetch_all(
            "SELECT b.dataset_id, to_jsonb(b) -> 'content_names' AS names "
            f"FROM datasets.dataset_block b WHERE b.dataset_id = ANY(%s){kept}",
            params,
        ):
            stored = cast("list[str] | None", row["names"]) or []
            names.setdefault(cast(str, row["dataset_id"]), set()).update(stored)
    definitions = {
        cast(str, row["spec_id"]): (
            cast(str, row["identity_version"]),
            bytes(cast(bytes, row["identity_bytes"])),
        )
        for row in tx.fetch_all(
            "SELECT spec_id, identity_version, identity_bytes FROM datasets.spec_registry "
            "WHERE spec_id = ANY(%s)",
            (every,),
        )
    }
    return [
        KnownDataset(
            id=each,
            ids=frozenset(its),
            names=frozenset().union(*(names.get(name, ()) for name in its)),
            definitions=tuple(definitions[name] for name in sorted(its) if name in definitions),
        )
        for each, its in ids.items()
    ]


def recorded_traces(
    tx: Transaction, versions: Iterable[tuple[str, str]]
) -> list[tuple[str, Mapping[str, object]]]:
    named = sorted(set(versions))
    return _traces(
        tx,
        "SELECT * FROM unnest(%s::text[], %s::text[]) AS n(dataset_id, version_id)",
        ([dataset for dataset, _ in named], [version for _, version in named]),
    )


def latest_traces(
    tx: Transaction, dataset_ids: Collection[str]
) -> list[tuple[str, Mapping[str, object]]]:
    every = sorted(dataset_ids)
    return _traces(
        tx,
        "SELECT dataset_id, latest_version AS version_id FROM datasets.v2_dataset "
        "WHERE dataset_id = ANY(%s) UNION ALL SELECT subject_id, content_version "
        "FROM datasets.subject_head WHERE subject_id = ANY(%s)",
        (every, every),
    )


def _traces(
    tx: Transaction, versions: str, params: Sequence[object]
) -> list[tuple[str, Mapping[str, object]]]:
    rows = tx.fetch_all(
        f"WITH read_as(dataset_id, version_id) AS ({versions}) "
        "SELECT v.dataset_id, v.manifest -> 'trace' AS trace FROM read_as "
        "JOIN datasets.v2_version v ON v.id = read_as.version_id "
        "AND v.dataset_id = read_as.dataset_id "
        "UNION ALL SELECT r.subject_id, r.trace FROM read_as JOIN datasets.version_record r "
        "ON r.subject_id = read_as.dataset_id AND r.content_version = read_as.version_id",
        params,
    )
    return [
        (cast(str, row["dataset_id"]), cast("Mapping[str, object]", row["trace"]))
        for row in rows
        if row["trace"] is not None
    ]


def _withheld_walk(*, with_blocks: bool) -> str:
    blocked = _BLOCKED_DATASETS if with_blocks else ""
    return f"""
        WITH RECURSIVE withdrawn(id, root) AS (
            SELECT d.dataset_id, d.dataset_id
              FROM datasets.withdrawal w
              JOIN datasets.v2_version v ON v.id = w.version_id
              JOIN datasets.v2_dataset d
                ON d.dataset_id = v.dataset_id AND d.latest_version = v.id
            {blocked}
            UNION
            SELECT other.id, withdrawn.root
              FROM withdrawn CROSS JOIN LATERAL (
                  {api_heads.OTHER_IDS.format(of="withdrawn.id")}
              ) AS other(id)
             WHERE other.id IS NOT NULL
               AND NOT {_clean_latest("other.id")}
        )"""


def withdrawals_of(tx: Transaction, version_ids: Sequence[str]) -> list[Withdrawal]:
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT version_id, withdrawn_by, reason, withdrawn_at, replaced_by "
        "FROM datasets.withdrawal WHERE version_id = ANY(%s) ORDER BY version_id",
        (sorted(set(version_ids)),),
    )
    return [Withdrawal(**cast("dict[str, Any]", row)) for row in rows]


def withdrawn_condition(column: str) -> str:
    return f"EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = {column})"


def get_version(tx: Transaction, version_id: str) -> Version | None:
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s", (version_id,)
    )
    return None if row is None else _version(row)


def get_versions(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Version]:
    rows = tx.fetch_all(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {version.version_id: version for version in map(_version, rows)}


def get_answered_version(tx: Transaction, version_id: str) -> AnsweredVersion | None:
    return get_answered_versions(tx, [version_id]).get(version_id)


def get_answered_versions(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, AnsweredVersion]:
    rows = tx.fetch_all(
        f"SELECT {_ANSWERED_COLUMNS} FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {version.version_id: version for version in map(_answered, rows)}


def get_statements(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Version]:
    """Versions with only their statements and reads: no files, manifest or periods, which are most
    of the bytes.
    """
    rows = tx.fetch_all(
        "SELECT id, dataset_id, built_at, read_at, release, release_read_at, inputs, expires_at, "
        "kept_at, released_at, cited_at, delete_marked_at, jsonb_build_object("
        "'facts_format', facts -> 'facts_format', 'warnings', facts -> 'warnings', "
        f"'{BUILD}', COALESCE(facts -> '{BUILD}', '{{}}'::jsonb) - %s::text[]) AS facts "
        "FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(BOUND_MEMBERS), list(version_ids)),
    )
    unread = {"files": {}, "window_end": None, "resolved_periods": None, "manifest": None}
    return {
        version.version_id: version for version in (_version({**row, **unread}) for row in rows)
    }


def recorded_sources(tx: Transaction, version_id: str) -> list[Mapping[str, object]]:
    """Sources cited by the version and everything under it, once by ref."""
    rows = tx.fetch_all(
        "WITH RECURSIVE under(id) AS (SELECT %s::text UNION "
        "SELECT input.id FROM under JOIN datasets.v2_version v ON v.id = under.id "
        "CROSS JOIN LATERAL jsonb_each_text(v.inputs) AS input(name, id)) "
        "SELECT v.manifest #> '{citation,sources}' AS sources "
        "FROM under JOIN datasets.v2_version v ON v.id = under.id "
        "WHERE v.manifest IS NOT NULL ORDER BY v.built_at, v.id",
        (version_id,),
    )
    in_order = [
        source
        for row in rows
        for source in cast("Sequence[Mapping[str, object]]", row["sources"] or ())
    ]
    recorded = sorted(in_order, key=lambda source: source.get("documentation") is not None)
    return list({source["ref"]: source for source in recorded}.values())


@dataclass(frozen=True)
class Lineage:
    version_id: str
    has_manifest: bool
    trace: object
    inputs: Mapping[str, str]


def has_version(tx: Transaction, dataset_id: str) -> bool:
    """Expired versions count."""
    row = tx.fetch_one(
        "SELECT 1 AS found FROM datasets.v2_version v WHERE v.dataset_id = %s "
        f"AND NOT {withdrawn_condition('v.id')} LIMIT 1",
        (dataset_id,),
    )
    return row is not None


def get_lineages(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Lineage]:
    """Reads no facts, files or whole manifest."""
    rows = tx.fetch_all(
        "SELECT id, manifest IS NOT NULL AS has_manifest, manifest -> 'trace' AS trace, inputs "
        "FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {
        cast(str, row["id"]): Lineage(
            version_id=cast(str, row["id"]),
            has_manifest=cast(bool, row["has_manifest"]),
            trace=row["trace"],
            inputs=cast("Mapping[str, str]", row["inputs"]),
        )
        for row in rows
    }


DATA_BUILT_AT = "data_built_at"
"""ISO 8601."""


def stated_data_built_at(version: Version) -> datetime | None:
    """None for a derived version whose facts do not state it."""
    if not version.inputs:
        return version.built_at
    stated = version.facts.get(DATA_BUILT_AT)
    return datetime.fromisoformat(stated) if isinstance(stated, str) else None


def data_built_at(tx: Transaction, version: Version) -> datetime | None:
    return data_built_ats(tx, [version])[version.version_id]


def data_built_ats(tx: Transaction, versions: Sequence[Version]) -> dict[str, datetime | None]:
    """For a derived version, the oldest `built_at` under it; None where rows cannot tell."""
    dates: dict[str, datetime | None] = {}
    unstated: dict[str, datetime] = {}
    for version in versions:
        if (stated := stated_data_built_at(version)) is None:
            unstated[version.version_id] = version.built_at
        else:
            dates[version.version_id] = stated
    return dates | oldest_built_at(tx, unstated)


def oldest_built_at(tx: Transaction, read: Mapping[str, datetime]) -> dict[str, datetime | None]:
    """None where a row changed since read, is missing, or was built after the version reading it,
    since the date of the build that was read is not recorded.
    """
    if not read:
        return {}
    rows = tx.fetch_all(
        "WITH RECURSIVE under(root, id, built_at, stated, inputs, known) AS ("
        "SELECT given.id, given.id, v.built_at, v.facts ->> %s, v.inputs, "
        "COALESCE(v.built_at = given.built_at, false) "
        "FROM unnest(%s::text[], %s::timestamptz[]) AS given(id, built_at) "
        "LEFT JOIN datasets.v2_version v ON v.id = given.id "
        "UNION "
        "SELECT under.root, input.id, v.built_at, v.facts ->> %s, v.inputs, "
        "COALESCE(v.built_at <= under.built_at, false) FROM under "
        "CROSS JOIN LATERAL jsonb_each_text(under.inputs) AS input(name, id) "
        "LEFT JOIN datasets.v2_version v ON v.id = input.id WHERE under.stated IS NULL) "
        "SELECT root, bool_and(known) AS known, "
        "min(COALESCE(stated::timestamptz, built_at)) AS oldest FROM under GROUP BY root",
        (DATA_BUILT_AT, list(read), list(read.values()), DATA_BUILT_AT),
    )
    return {
        cast(str, row["root"]): cast(datetime, row["oldest"]) if row["known"] else None
        for row in rows
    }


@dataclass(frozen=True)
class Naming:
    version_id: str
    dataset_id: str
    inputs: Mapping[str, str]
    title: str | None = None
    written_by: Mapping[str, str] = field(default_factory=dict)
    resolved: tuple[str, ...] = ()
    years: tuple[int, int] | None = None


def covered_years(coverage: object) -> tuple[int, int] | None:
    if not isinstance(coverage, Mapping):
        return None
    first, last = coverage.get("from"), coverage.get("to")
    return (first, last) if isinstance(first, int) and isinstance(last, int) else None


def version_title(facts: Mapping[str, object]) -> str | None:
    return _title(facts.get("title"), facts.get("sentence"))


def unit_words(unit: Mapping[str, Any] | None) -> str | None:
    if unit is None:
        return None
    if isinstance(label := unit.get("label"), str):
        return label
    sides = [unit.get(side, {}).get("label") for side in ("numerator", "denominator")]
    return " per ".join(sides) if all(sides) else None


def _title(title: object, sentence: object) -> str | None:
    """A version stored before titles has its short name in `sentence`."""
    return next((each for each in (title, sentence) if isinstance(each, str) and each), None)


def get_namings(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Naming]:
    rows = tx.fetch_all(
        "SELECT id, dataset_id, inputs, facts -> 'title' AS title, "
        "facts -> 'sentence' AS sentence, "
        "jsonb_build_object('facts_format', facts -> 'facts_format', "
        f"'{BUILD}', jsonb_strip_nulls(jsonb_build_object("
        f"'variables', facts #> '{{{BUILD},variables}}'))) AS recorded, "
        "manifest #> '{trace,resolved_stat_vars}' AS resolved, "
        "facts -> 'coverage' AS coverage "
        "FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {
        cast(str, row["id"]): Naming(
            version_id=cast(str, row["id"]),
            dataset_id=cast(str, row["dataset_id"]),
            inputs=cast("Mapping[str, str]", row["inputs"]),
            title=_title(row["title"], row["sentence"]),
            written_by=build_facts(cast("Mapping[str, object]", row["recorded"])).written_by,
            resolved=()
            if row["inputs"]
            else tuple(
                each["ref"] for each in cast("Sequence[Mapping[str, str]]", row["resolved"] or ())
            ),
            years=covered_years(row["coverage"]),
        )
        for row in rows
    }


def version_with_variable(tx: Transaction, *, dataset_id: str, ref: str) -> str | None:
    row = tx.fetch_one(
        "SELECT id FROM datasets.v2_version WHERE dataset_id = %s "
        f"AND facts #> '{{{BUILD},variables}}' ? %s ORDER BY built_at DESC, id DESC LIMIT 1",
        (dataset_id, ref),
    )
    return None if row is None else cast(str, row["id"])


def readable_replacement(tx: Transaction, version_id: str) -> Version | None:
    """None when a reader cannot follow `next`, so the `410` leaves it out."""
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s "
        "AND (expires_at IS NULL OR expires_at > now()) "
        f"AND NOT {withdrawn_condition('v2_version.id')}",
        (version_id,),
    )
    return None if row is None else _version(row)


def readable_replacements(tx: Transaction, version_ids: Collection[str]) -> dict[str, Version]:
    if not version_ids:
        return {}
    rows = tx.fetch_all(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = ANY(%s) "
        "AND (expires_at IS NULL OR expires_at > now()) "
        f"AND NOT {withdrawn_condition('v2_version.id')}",
        (sorted(set(version_ids)),),
    )
    return {version.version_id: version for version in map(_version, rows)}


def list_versions(
    tx: Transaction,
    dataset_id: str,
    *,
    limit: int,
    after: VersionCursor | None = None,
    since: VersionCursor | None = None,
) -> list[Version]:
    """Versions not withdrawn, newest `built_at` first."""
    where = ["dataset_id = %s", f"NOT {withdrawn_condition('v2_version.id')}"]
    params: list[object] = [dataset_id]
    if after is not None:
        where.append("(built_at, id) < (%s, %s)")
        params += [after.built_at, after.version_id]
    if since is not None:
        where.append("(built_at, id) > (%s, %s)")
        params += [since.built_at, since.version_id]
    rows = tx.fetch_all(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE {' AND '.join(where)} "
        "ORDER BY built_at DESC, id DESC LIMIT %s",
        (*params, limit),
    )
    return [_version(row) for row in rows]


def _files_json(files: Mapping[FileFormat, RecordedFile]) -> dict[str, object]:
    return {
        format_: {"object": f.object_name, "bytes": f.bytes, "sha256": f.sha256}
        for format_, f in files.items()
    }


def _version(row: Mapping[str, object]) -> Version:
    files = cast("Mapping[FileFormat, Mapping[str, object]]", row["files"])
    return Version(
        version_id=cast(str, row["id"]),
        dataset_id=cast(str, row["dataset_id"]),
        built_at=cast(datetime, row["built_at"]),
        read_at=cast(datetime, row["read_at"]),
        release=cast("str | None", row["release"]),
        release_read_at=cast(datetime, row["release_read_at"]),
        facts=cast("Mapping[str, object]", row["facts"]),
        files={
            format_: RecordedFile(
                object_name=cast(str, f["object"]),
                bytes=cast(int, f["bytes"]),
                sha256=cast(str, f["sha256"]),
            )
            for format_, f in files.items()
        },
        window_end=cast("Mapping[str, object] | None", row["window_end"]),
        resolved_periods=cast("Mapping[str, object] | None", row["resolved_periods"]),
        inputs=cast("Mapping[str, str]", row["inputs"]),
        manifest=cast("Mapping[str, object] | None", row["manifest"]),
        expires_at=cast("datetime | None", row["expires_at"]),
        kept_at=cast("datetime | None", row["kept_at"]),
        released_at=cast("datetime | None", row["released_at"]),
        cited_at=cast("datetime | None", row["cited_at"]),
        delete_marked_at=cast("datetime | None", row["delete_marked_at"]),
    )


def _answered(row: Mapping[str, object]) -> AnsweredVersion:
    return AnsweredVersion(**vars(_version(row)), set_aside=cast(bool, row["set_aside"]))


def put_description(
    tx: Transaction, version_id: str, document: Mapping[str, object] | None
) -> None:
    """The caller wrote the row in this transaction."""
    tx.execute(
        "UPDATE datasets.v2_version SET description = %s::jsonb WHERE id = %s",
        (None if document is None else dict(document), version_id),
    )


def fill_description(tx: Transaction, version_id: str, document: Mapping[str, object]) -> None:
    """The caller locks the row and has checked it is not withdrawn."""
    tx.execute(
        "UPDATE datasets.v2_version SET description = %s::jsonb "
        "WHERE id = %s AND description IS NULL",
        (dict(document), version_id),
    )


def get_descriptions(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, Mapping[str, object]]:
    rows = tx.fetch_all(
        "SELECT v.id, v.description FROM datasets.v2_version v WHERE v.id = ANY(%s) "
        f"AND v.description IS NOT NULL AND NOT {withdrawn_condition('v.id')}",
        (list(version_ids),),
    )
    return {cast(str, row["id"]): cast("Mapping[str, object]", row["description"]) for row in rows}


def insert_hold(
    tx: Transaction, *, version_id: str, holder_kind: HolderKind, holder_id: str
) -> bool:
    """Returns whether this call placed it."""
    row = tx.fetch_one(
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) VALUES (%s, %s, %s) "
        "ON CONFLICT (version_id, holder_kind, holder_id) WHERE released_at IS NULL "
        "DO NOTHING RETURNING id",
        (version_id, holder_kind, holder_id),
    )
    return row is not None


def charge_hold(
    tx: Transaction,
    *,
    version_id: str,
    holder_kind: HolderKind,
    holder_id: str,
    charge: HoldCharge,
) -> None:
    """Call in the transaction that inserted the `hold`, so the charge commits with it."""
    tx.execute(
        "UPDATE datasets.hold SET charge = %s, charged_at = %s "
        "WHERE version_id = %s AND holder_kind = %s AND holder_id = %s AND released_at IS NULL",
        (dict(charge.units), charge.charged_at, version_id, holder_kind, holder_id),
    )


def release_hold(
    tx: Transaction, *, version_id: str, holder_kind: HolderKind, holder_id: str
) -> bool:
    """Refunds the charge on a never-kept version. The caller locks the version row first."""
    return bool(
        _end_holds(
            tx,
            "h.version_id = %s AND h.holder_kind = %s AND h.holder_id = %s",
            (version_id, holder_kind, holder_id),
        )
    )


def live_hold_rows(
    tx: Transaction, holders: Collection[tuple[HolderKind, str]]
) -> list[tuple[int, str, HolderKind, str]]:
    if not holders:
        return []
    named = sorted(set(holders))
    rows = tx.fetch_all(
        "SELECT h.id, h.version_id, h.holder_kind, h.holder_id "
        "FROM unnest(%s::text[], %s::text[]) AS w(kind, id) "
        "JOIN datasets.hold h ON h.holder_kind = w.kind AND h.holder_id = w.id "
        "WHERE h.released_at IS NULL ORDER BY h.id",
        ([kind for kind, _ in named], [holder_id for _, holder_id in named]),
    )
    return [
        (
            cast(int, row["id"]),
            cast(str, row["version_id"]),
            cast(HolderKind, row["holder_kind"]),
            cast(str, row["holder_id"]),
        )
        for row in rows
    ]


def end_hold_rows(tx: Transaction, hold_ids: Collection[int]) -> int:
    """The caller locks the version rows first."""
    return _end_holds(tx, "h.id = ANY(%s)", (sorted(hold_ids),)) if hold_ids else 0


def _end_holds(tx: Transaction, where: str, params: tuple[object, ...]) -> int:
    """A `hold` row ends once, under its row lock, so its units come back once."""
    rows = tx.fetch_all(
        "SELECT h.id, h.charge, h.charged_at, v.kept_at IS NULL AS unkept "
        "FROM datasets.hold h JOIN datasets.v2_version v ON v.id = h.version_id "
        f"WHERE h.released_at IS NULL AND {where} ORDER BY h.id FOR UPDATE OF h",
        params,
    )
    for row in rows:
        refund = bool(row["unkept"]) and row["charge"] is not None
        tx.execute(
            "UPDATE datasets.hold SET released_at = now()"
            + (", charge = NULL, charged_at = NULL" if refund else "")
            + " WHERE id = %s",
            (row["id"],),
        )
        if refund:
            charge = cast("Mapping[str, str]", row["charge"])
            refund_units(
                tx, [(key, kind) for kind, key in charge.items()], cast(datetime, row["charged_at"])
            )
    return len(rows)


def has_live_share_holds(tx: Transaction, dataset_id: str) -> bool:
    row = tx.fetch_one(
        "SELECT EXISTS (SELECT 1 FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id WHERE v.dataset_id = %s "
        "AND h.holder_kind = 'share' AND h.released_at IS NULL) AS held",
        (dataset_id,),
    )
    return row is not None and bool(row["held"])


def serves_cited(row: Version | None, *, withdrawn: bool, held: bool, now: datetime) -> bool:
    """The one rule both the cited frames gate and backfill apply."""
    if row is None or withdrawn:
        return False
    if row.kept_at is not None and held:
        return True
    return row.expires_at is None or row.expires_at > now


def live_holds(tx: Transaction, version_id: str) -> list[Hold]:
    """Oldest first."""
    rows = tx.fetch_all(
        f"SELECT {_HOLD_COLUMNS} FROM datasets.hold "
        "WHERE version_id = %s AND released_at IS NULL ORDER BY created_at, id",
        (version_id,),
    )
    return [
        Hold(
            hold_id=cast(int, row["id"]),
            version_id=cast(str, row["version_id"]),
            holder_kind=cast(HolderKind, row["holder_kind"]),
            holder_id=cast(str, row["holder_id"]),
            created_at=cast(datetime, row["created_at"]),
            released_at=cast("datetime | None", row["released_at"]),
            charge=None
            if row["charge"] is None
            else HoldCharge(
                units=cast("Mapping[str, str]", row["charge"]),
                charged_at=cast(datetime, row["charged_at"]),
            ),
        )
        for row in rows
    ]


def insert_withdrawal(
    tx: Transaction,
    *,
    version_id: str,
    withdrawn_by: str,
    reason: str,
    replaced_by: str | None = None,
) -> bool:
    """Returns whether this call recorded it; an existing one stays."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (version_id, withdrawn_by, reason, replaced_by),
    )
    return row is not None


def drop_figures(tx: Transaction, version_ids: Sequence[str]) -> None:
    """Remove figures, and text naming datasets under it, from withdrawn versions' facts and drop
    the description.
    """
    tx.execute(
        "UPDATE datasets.v2_version SET "
        f"facts = (facts - '{{preview,series,sentence}}'::text[]) "
        f"#- '{{{BUILD},names}}' #- '{{{BUILD},units}}', "
        "description = NULL WHERE id = ANY(%s) "
        "AND (facts ?| '{preview,series,sentence}'::text[] "
        f"OR facts -> '{BUILD}' ? 'units' OR description IS NOT NULL)",
        (list(version_ids),),
    )


def get_withdrawal(tx: Transaction, version_id: str) -> Withdrawal | None:
    """A version is withdrawn from the commit of its row. Derived versions get their rows in the
    same transaction.
    """
    row = tx.fetch_one(
        "SELECT version_id, withdrawn_by, reason, withdrawn_at, replaced_by "
        "FROM datasets.withdrawal WHERE version_id = %s",
        (version_id,),
    )
    return None if row is None else Withdrawal(**cast("dict[str, Any]", row))


def record_version_sources(
    tx: Transaction, version_id: str, sources: Sequence[VersionSource]
) -> None:
    tx.execute("DELETE FROM datasets.version_source WHERE version_id = %s", (version_id,))
    for source in sources:
        tx.execute(
            "INSERT INTO datasets.version_source (version_id, source, revision, known_by) "
            "VALUES (%s, %s, %s, %s)",
            (version_id, source.source, source.revision, source.known_by),
        )


def version_sources(tx: Transaction, version_id: str) -> list[VersionSource]:
    rows = tx.fetch_all(
        "SELECT source, revision, known_by FROM datasets.version_source "
        "WHERE version_id = %s ORDER BY source",
        (version_id,),
    )
    return [VersionSource(**cast("dict[str, Any]", row)) for row in rows]


def sources_of_versions(tx: Transaction, version_ids: Sequence[str]) -> tuple[VersionSource, ...]:
    ids = list(version_ids)
    rows = tx.fetch_all(
        "SELECT DISTINCT ON (source) source, revision, known_by FROM datasets.version_source "
        "WHERE version_id = ANY(%s) ORDER BY source, array_position(%s::text[], version_id)",
        (ids, ids),
    )
    found = [VersionSource(**cast("dict[str, Any]", row)) for row in rows]
    return tuple(sorted(found, key=lambda each: each.source))


# Apart from the classes `version_store` and `definition_rows` use.
_OLD_ID_LOCK_CLASS = 0x4446_4F49  # "DFOI" packed into an int4


def lock_old_id(tx: Transaction, old_id: str) -> None:
    """Serialise writes of `old_id`, so it is in `id_map` or `held_id`, never both.

    A separate statement, so under READ COMMITTED the next one sees the previous holder's commit.
    """
    tx.execute("SELECT pg_advisory_xact_lock(%s, hashtext(%s))", (_OLD_ID_LOCK_CLASS, old_id))


def insert_id_mapping(tx: Transaction, mapping: IdMapping) -> bool:
    """Returns whether this call wrote it."""
    lock_old_id(tx, mapping.old_id)
    row = tx.fetch_one(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) VALUES (%s, %s, %s, %s) "
        "ON CONFLICT (old_id) DO NOTHING RETURNING old_id",
        (mapping.old_id, mapping.new_id, mapping.kind, mapping.support),
    )
    return row is not None


def get_id_mapping(tx: Transaction, old_id: str) -> IdMapping | None:
    row = tx.fetch_one(
        "SELECT old_id, new_id, kind, support FROM datasets.id_map WHERE old_id = %s",
        (old_id,),
    )
    return None if row is None else IdMapping(**cast("dict[str, Any]", row))


@dataclass(frozen=True, slots=True)
class HeldId:
    """An old id the importer set aside."""

    reason: HeldReason
    taxonomy_digest: str


def put_held_id(tx: Transaction, old_id: str, held: HeldId) -> bool:
    """Returns False for an old id the id map has."""
    lock_old_id(tx, old_id)
    row = tx.fetch_one(
        "INSERT INTO datasets.held_id (old_id, reason, taxonomy_digest) "
        "SELECT %s, %s, %s WHERE NOT EXISTS "
        "(SELECT 1 FROM datasets.id_map WHERE old_id = %s) "
        "ON CONFLICT (old_id) DO UPDATE SET reason = EXCLUDED.reason, "
        "taxonomy_digest = EXCLUDED.taxonomy_digest, created_at = now() RETURNING old_id",
        (old_id, held.reason, held.taxonomy_digest, old_id),
    )
    return row is not None


def get_held_id(tx: Transaction, old_id: str) -> HeldId | None:
    row = tx.fetch_one(
        "SELECT reason, taxonomy_digest FROM datasets.held_id WHERE old_id = %s", (old_id,)
    )
    return None if row is None else HeldId(**cast("dict[str, Any]", row))


def set_aside_among(tx: Transaction, dataset_ids: Collection[str]) -> set[str]:
    rows = tx.fetch_all(
        "SELECT old_id FROM datasets.held_id WHERE old_id = ANY(%s)", (sorted(dataset_ids),)
    )
    return {cast(str, row["old_id"]) for row in rows}


@dataclass(frozen=True, slots=True)
class OldId:
    """`new_id` is None for an id the importer set aside."""

    new_id: str | None


def get_old_id(tx: Transaction, old_id: str) -> OldId | None:
    row = tx.fetch_one(
        "SELECT new_id FROM datasets.id_map WHERE old_id = %s "
        "UNION ALL SELECT NULL FROM datasets.held_id WHERE old_id = %s LIMIT 1",
        (old_id, old_id),
    )
    return None if row is None else OldId(new_id=cast("str | None", row["new_id"]))


def delete_held_id(tx: Transaction, old_id: str) -> bool:
    row = tx.fetch_one("DELETE FROM datasets.held_id WHERE old_id = %s RETURNING old_id", (old_id,))
    return row is not None


_LIVE_HOLD = (
    "EXISTS (SELECT 1 FROM datasets.hold h WHERE h.version_id = v.id AND h.released_at IS NULL)"
)


def kept_calculations(tx: Transaction) -> list[str]:
    """Oldest tried first. The caller judges each."""
    tried_at = ", ".join(
        f"(v.facts #>> '{{{BUILD},{record},tried_at}}')::timestamptz"
        for record in ("check", "cautions_tried")
    )
    rows = tx.fetch_all(
        "WITH held AS (SELECT version_id AS id FROM datasets.hold WHERE released_at IS NULL "
        "UNION SELECT id FROM datasets.v2_version WHERE cited_at IS NOT NULL) "
        "SELECT v.id FROM held JOIN datasets.v2_version v ON v.id = held.id "
        "WHERE v.inputs <> '{}'::jsonb AND (v.expires_at IS NULL OR v.expires_at > now()) "
        f"AND NOT {withdrawn_condition('v.id')} "
        f"ORDER BY COALESCE(GREATEST({tried_at}), v.built_at), v.id"
    )
    return [cast(str, row["id"]) for row in rows]


def cite(tx: Transaction, version_ids: Sequence[str]) -> int:
    """Returns the newly cited bytes. The versions must be locked and available."""
    if not version_ids:
        return 0
    row = tx.fetch_one(
        """
        WITH newly_cited AS (
            UPDATE datasets.v2_version
            SET cited_at = now(), expires_at = NULL, delete_marked_at = NULL
            WHERE id = ANY(%s) AND cited_at IS NULL
            RETURNING files
        )
        SELECT COALESCE(sum((f.value ->> 'bytes')::bigint), 0)::bigint AS bytes
        FROM newly_cited CROSS JOIN LATERAL jsonb_each(files) f
        """,
        (list(version_ids),),
    )
    assert row is not None
    return cast(int, row["bytes"])


def mark_kept(tx: Transaction, version_id: str) -> bool:
    """Set `kept_at` and clear any delete mark. The caller locks the row.

    Call only after every pinned file is verified or written under a live `hold`: `kept_at` asserts
    they all exist.
    """
    row = tx.fetch_one(
        "UPDATE datasets.v2_version v SET kept_at = COALESCE(v.kept_at, now()), "
        "delete_marked_at = NULL, "
        f"expires_at = CASE WHEN {_LIVE_HOLD} THEN NULL ELSE v.expires_at END, "
        f"released_at = CASE WHEN {_LIVE_HOLD} THEN NULL ELSE v.released_at END "
        "WHERE v.id = %s RETURNING v.id",
        (version_id,),
    )
    return row is not None


def end_keep(tx: Transaction, version_id: str, *, lifetime: timedelta) -> bool:
    """Start the expiry once no live `hold` remains. The caller locks the row."""
    return end_keeps(tx, [version_id], lifetime=lifetime)


def end_keeps(tx: Transaction, version_ids: Sequence[str], *, lifetime: timedelta) -> bool:
    """The versions must be locked in id order."""
    if not version_ids:
        return False
    rows = tx.fetch_all(
        "UPDATE datasets.v2_version v SET released_at = now(), "
        "expires_at = CASE WHEN v.cited_at IS NULL THEN now() + %s::interval ELSE NULL END "
        f"WHERE v.id = ANY(%s) AND v.kept_at IS NOT NULL AND NOT {_LIVE_HOLD} "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        "RETURNING v.dataset_id",
        (lifetime, list(version_ids)),
    )
    if not rows:
        return False
    datasets = sorted({cast(str, row["dataset_id"]) for row in rows})
    tx.execute(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = ANY(%s) "
        "ORDER BY dataset_id FOR NO KEY UPDATE",
        (datasets,),
    )
    tx.execute(
        "UPDATE datasets.v2_dataset SET last_used_at = now() WHERE dataset_id = ANY(%s)",
        (datasets,),
    )
    return True


def release_unkept_holds(tx: Transaction, version_id: str) -> int:
    """The caller locks the version row first."""
    return _end_holds(tx, "h.version_id = %s AND v.kept_at IS NULL", (version_id,))


def unkept_versions(tx: Transaction, *, older_than: timedelta, limit: int) -> list[str]:
    """Versions whose keep did not finish, for `recover` to finish or end."""
    rows = tx.fetch_all(
        "SELECT h.version_id FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id "
        "WHERE h.released_at IS NULL AND v.kept_at IS NULL AND h.created_at < now() - %s::interval "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        "GROUP BY h.version_id ORDER BY min(h.created_at), h.version_id LIMIT %s",
        (older_than, limit),
    )
    return [cast(str, row["version_id"]) for row in rows]


def touch_dataset(tx: Transaction, dataset_id: str, *, throttle: timedelta) -> bool:
    """Writes at most once per `throttle`."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_dataset SET last_used_at = now() "
        "WHERE dataset_id = %s AND last_used_at <= now() - %s::interval RETURNING dataset_id",
        (dataset_id, throttle),
    )
    return row is not None


_WITHDRAWN = withdrawn_condition("v.id")

# Written by `admin backfill-cited-frames` for the v1 frame of a live share slot.
LIVE_SHARE_REFERENCE_KIND = "live_share"

# v1 still serves this pair's canonical frame, so the version stays kept. A `live_share` row does
# not count: the slot's `hold` keeps the version, and nothing ends that row.
_V1_REFERENCED = (
    "EXISTS (SELECT 1 FROM datasets.pinned_version_map m "
    "JOIN datasets.version_artifact a ON a.subject_id = m.old_dataset "
    "AND a.content_version = m.old_version "
    'AND a.rendering = \'{"format": "frame"}\'::jsonb '
    "JOIN datasets.artifact_reference r ON r.subject_id = m.old_dataset "
    "AND r.content_version = m.old_version AND r.artifact_digest = a.artifact_digest "
    f"AND r.removed_at IS NULL AND r.reference_kind <> '{LIVE_SHARE_REFERENCE_KIND}' "
    "WHERE m.new_version = v.id)"
)


def mark_expired_kept(tx: Transaction, *, limit: int) -> list[str]:
    """Mark for delete the expired, unheld, unreferenced kept versions; skips locked rows.

    Must lock `FOR UPDATE`, which conflicts with a `hold` insert's `KEY SHARE`; `FOR NO KEY UPDATE`
    would mark a version that ends the run with a live `hold`.
    """
    rows = tx.fetch_all(
        "UPDATE datasets.v2_version SET delete_marked_at = now() WHERE id IN ("
        "SELECT v.id FROM datasets.v2_version v "
        "WHERE v.expires_at <= now() AND v.kept_at IS NOT NULL AND v.delete_marked_at IS NULL "
        f"AND NOT {_LIVE_HOLD} AND NOT {_WITHDRAWN} AND NOT {_V1_REFERENCED} "
        "ORDER BY v.expires_at, v.id LIMIT %s FOR UPDATE SKIP LOCKED) RETURNING id",
        (limit,),
    )
    return sorted(cast(str, row["id"]) for row in rows)


# A marked version whose pinned objects may go, checked under the row lock before clearing `kept_at`
# and again before deleting. A withdrawal voids the mark, since deleting its tombstones would let an
# in-flight create-only write land under the withdrawn `cv_`.
_DELETABLE = (
    f"v.delete_marked_at <= now() - %s::interval AND v.cited_at IS NULL AND NOT {_LIVE_HOLD} "
    f"AND NOT {_WITHDRAWN} AND NOT {_V1_REFERENCED}"
)


def deletable_marked(tx: Transaction, *, marked_before: timedelta, limit: int) -> list[str]:
    rows = tx.fetch_all(
        f"SELECT v.id FROM datasets.v2_version v WHERE {_DELETABLE} "
        "ORDER BY v.delete_marked_at, v.id LIMIT %s",
        (marked_before, limit),
    )
    return [cast(str, row["id"]) for row in rows]


def lock_pinned_copy(tx: Transaction, version: Version, *, job_id: str, attempt: int) -> bool:
    """A delete, rebuild or new claim can win since the first check. `KEY SHARE` only, so takedown
    can still fail the job and tombstone its name. The caller fences again before recording.
    """
    row = tx.fetch_one(
        "SELECT v.id FROM datasets.v2_version v WHERE v.id = %s AND v.kept_at IS NOT NULL "
        "AND v.files -> 'parquet' ->> 'object' IS NOT DISTINCT FROM %s::text "
        "AND EXISTS (SELECT 1 FROM datasets.operation WHERE id = %s "
        "AND state = 'running' AND attempt_count = %s) "
        "FOR KEY SHARE OF v SKIP LOCKED",
        (version.version_id, version.build_token, job_id, attempt),
    )
    return row is not None


def lock_pinned_delete(tx: Transaction, version_id: str) -> bool:
    """The marking pass's `UPDATE` lock; a busy version stays marked for the next run."""
    row = tx.fetch_one(
        "SELECT id FROM datasets.v2_version WHERE id = %s FOR UPDATE SKIP LOCKED",
        (version_id,),
    )
    return row is not None


def still_deletable(tx: Transaction, version_id: str, *, marked_before: timedelta) -> bool:
    """The caller locks with `lock_pinned_delete` first."""
    row = tx.fetch_one(
        f"SELECT 1 FROM datasets.v2_version v WHERE v.id = %s AND {_DELETABLE}",
        (version_id, marked_before),
    )
    return row is not None


def unkeep_for_delete(tx: Transaction, version_id: str) -> bool:
    """Commit this before the first object delete, so a delete that dies leaves an unkept marked
    row, never a kept row over missing objects. The caller checks `_DELETABLE` under the lock.
    """
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET kept_at = NULL WHERE id = %s RETURNING id",
        (version_id,),
    )
    return row is not None


def end_pinned(tx: Transaction, version_id: str) -> bool:
    """Call once the pinned objects are deleted."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET kept_at = NULL, delete_marked_at = NULL "
        "WHERE id = %s RETURNING id",
        (version_id,),
    )
    return row is not None


# A live derived definition names the dataset `d` or one of its versions in `inputs`.
_INPUT_OF_LIVE_DERIVE = (
    "EXISTS (SELECT 1 FROM datasets.v2_dataset u "
    "JOIN datasets.spec_definition s ON s.spec_id = u.dataset_id "
    "CROSS JOIN LATERAL jsonb_each(s.definition -> 'identity' -> 'inputs') AS i(name, value) "
    "WHERE i.value = to_jsonb(d.dataset_id) OR i.value ->> 'dataset' = d.dataset_id "
    "OR i.value ->> 'version' IN "
    "(SELECT v.id FROM datasets.v2_version v WHERE v.dataset_id = d.dataset_id))"
)

# A definition that nothing keeps or names. A withdrawn version keeps it, since its row alone says
# what it was made of, which a repeated takedown needs.
_DEFINITION_UNUSED = (
    "d.last_used_at < now() - %s::interval "
    "AND NOT EXISTS (SELECT 1 FROM datasets.v2_version v WHERE v.dataset_id = d.dataset_id "
    f"AND ({_WITHDRAWN} OR v.kept_at IS NOT NULL OR v.cited_at IS NOT NULL "
    f"OR v.delete_marked_at IS NOT NULL OR {_LIVE_HOLD})) "
    "AND NOT EXISTS (SELECT 1 FROM datasets.id_map m WHERE m.new_id = d.dataset_id) "
    "AND NOT EXISTS (SELECT 1 FROM datasets.pinned_version_map p "
    "WHERE p.dataset_id = d.dataset_id) "
    "AND NOT EXISTS (SELECT 1 FROM datasets.memo m WHERE m.key_hash = d.dataset_id "
    "AND m.kind = 'definition' AND m.expires_at > now()) "
    "AND NOT EXISTS (SELECT 1 FROM datasets.operation o WHERE o.dataset = d.dataset_id "
    "AND o.fingerprint IS NOT NULL) "
    f"AND NOT {_INPUT_OF_LIVE_DERIVE}"
)


def _definition_unused(tx: Transaction) -> str:
    if not component_live.present(tx):
        return _DEFINITION_UNUSED
    return _DEFINITION_UNUSED + (
        " AND NOT EXISTS (SELECT 1 FROM datasets.component_live_subscription subscription "
        "WHERE subscription.dataset_id = d.dataset_id)"
    )


def unused_definitions(tx: Transaction, *, unused_for: str, limit: int) -> list[str]:
    rows = tx.fetch_all(
        f"SELECT d.dataset_id FROM datasets.v2_dataset d WHERE {_definition_unused(tx)} "
        "ORDER BY d.last_used_at, d.dataset_id LIMIT %s",
        (unused_for, limit),
    )
    return [cast(str, row["dataset_id"]) for row in rows]


def delete_definition(tx: Transaction, dataset_id: str, *, unused_for: str) -> int | None:
    """Delete an unused definition's dataset and versions, returning the count, or None if it stays.

    Locks versions before the dataset, the order keep, release and takedown take.
    """
    tx.fetch_all(
        "SELECT id FROM datasets.v2_version WHERE dataset_id = %s ORDER BY id FOR UPDATE",
        (dataset_id,),
    )
    tx.fetch_one(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = %s FOR UPDATE",
        (dataset_id,),
    )
    found = tx.fetch_one(
        f"SELECT d.dataset_id FROM datasets.v2_dataset d WHERE d.dataset_id = %s "
        f"AND {_definition_unused(tx)}",
        (dataset_id, unused_for),
    )
    if found is None:
        return None
    tx.execute(
        "UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s",
        (dataset_id,),
    )
    for table in ("hold", "version_source"):
        tx.execute(
            f"DELETE FROM datasets.{table} WHERE version_id IN "
            "(SELECT id FROM datasets.v2_version WHERE dataset_id = %s)",
            (dataset_id,),
        )
    deleted = tx.fetch_all(
        "DELETE FROM datasets.v2_version WHERE dataset_id = %s RETURNING id", (dataset_id,)
    )
    tx.execute("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", (dataset_id,))
    return len(deleted)
