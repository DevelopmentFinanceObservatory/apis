"""Read and write the rows of the v2 dataset, version and retention tables
(`1002_v2_versions.sql`), and the head's source revisions (`1006_v2_head_source.sql`).

Every function runs inside a caller's `Transaction`, so one publication transaction can insert a
version, record its sources and move `latest_version` together. The functions apply only the rules
the SQL states. A version row is written once, and a later build rewrites three kinds of row:

- An expired one, whole, as an unkept version.
- An unexpired one whose recorded object went missing, whose withdrawal ended or whose facts of its
  rows differ (`stored_facts.bound_facts`), from a build of the same `cv_`, whole but for its
  retention columns (`replace_build`).
- One that no release built, from a build of the same `cv_`, but for its files and its retention
  columns (`complete_unbuilt_version`).

The dataset's head moves only to an observation no earlier than the one that established it
(`observe_head`). Observations are ordered by the activation of the release pointer the build
read under, then by the build's read (`1015_v2_head_activation.sql`). A holder has one live
`hold` row on a version. A kept version has no `expires_at` while a `hold` row on it is live, and
gets one when the last ends. A withdrawal is kept until a build issues the version again after a
lift (`takedown_causes.end`). Timestamps the functions write come from the database clock, read by
`database_now` where a caller passes them.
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
"""The key a version records a file under. `parquet` is the canonical frame and `data` the named
Parquet of the same rows (`files.write_version_files`)."""
type PublicFormat = Literal["parquet", "frame", "csv", "xlsx", "bundle"]
"""The format a caller names a version's file by."""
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
"""The recorded file each public format serves: the named Parquet for `parquet` and the canonical
frame for `frame`. Every reader that takes or answers a public format goes through it. A recorded
key with no public format here (`codes`) is internal."""

# The recorded files each file is written from. A build writes the canonical Parquet, the named
# Parquet, the CSV and the codebook (`files.write_version_files`), and the named Parquet of a
# version that lacks one can be written from its canonical Parquet. A file job writes the xlsx
# from the named Parquet and the bundle from the CSV and the codebook
# (`later_files.write_later_file`).
_WRITTEN_FROM: Mapping[FileFormat, tuple[FileFormat, ...]] = {
    "parquet": ("parquet",),
    "data": ("parquet",),
    "csv": ("csv",),
    "codes": ("codes",),
    "xlsx": ("data",),
    "bundle": ("csv", "codes"),
}


def can_make(files: Mapping[FileFormat, object], file_format: FileFormat) -> bool:
    """Whether a version that records `files` can make `file_format`: it records the file, or can
    make every file it is written from. Route 10 lists a link for each public format a version can
    make, and route 11 answers `404 not_found` for any other. A version with no named Parquet can
    make that file, and so its xlsx, while `can_make_sql` waits for the named Parquet itself."""
    return file_format in files or all(
        source != file_format and can_make(files, source) for source in _WRITTEN_FROM[file_format]
    )


def names_pending(
    files: Mapping[FileFormat, object], file_format: PublicFormat | Literal["json"]
) -> bool:
    """Whether a version that records `files` has yet to write `file_format`: one of the three
    formats that state the named Parquet's rows (`parquet`, `json` and `xlsx`), while it records
    none. An xlsx prepared before the named Parquet was written has other names, so it waits with
    the other two. Route 10 lists such a format as `pending` and route 11 answers it `503` with
    cause `file_pending`."""
    return file_format in ("parquet", "json", "xlsx") and "data" not in files


def can_make_sql(files: str, file_format: str) -> str:
    """Whether a file job can write the file the text expression `file_format` names now, as an
    SQL condition over the `jsonb` expression `files`, a version's recorded files: the version
    records the file, or records every file it is written from. The publication and the `recover`
    task write a file job for no other, so a version with no named Parquet has no xlsx job until
    it records one."""
    written_from = " ".join(
        f"WHEN '{made}' THEN ARRAY[{', '.join(f"'{source}'" for source in sources)}]"
        for made, sources in _WRITTEN_FROM.items()
    )
    return f"({files} ? {file_format} OR {files} ?& (CASE {file_format} {written_from} END))"


@dataclass(frozen=True)
class RecordedFile:
    """One stored file of a version: the object name the winning attempt wrote, its size and
    its SHA-256."""

    object_name: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Dataset:
    """A v2 dataset row. Its definition is the `spec_registry` row with the same id. Its head
    is `latest_version` with the observation that established it: `head_release_read_at`,
    when the release that build read under read the graph, and `head_read_at`, when the build
    began reading its sources. `checked_at` is `head_read_at`. The four are `None` until a
    build moves the head. `head_sources_read_at` is the `head_read_at` of the observation whose
    source revisions `head_source` stores (`get_head`). It differs from `head_read_at` when a
    writer moved the head without recording them. `head_activation` is the activation of the
    latest release pointer the head is known to hold under: the one that observation's build read
    under, or a later one compared with it and found unchanged (`hold_heads`), and `head_activation_read_at` the
    `head_read_at` of the observation that recorded it (`observed_activation`).
    `head_scope_unsettled_read_at` is the `head_read_at` of an observation whose build took the
    countries with data for the full list of places (`scope_unsettled`). `head_kept_at` is when
    a build last left the head in place because it failed or fell short, or when a request last
    queued a repair of it (`keep_head`). `head_refused` is why the build of the next version was
    refused for good (`refuse_head`)."""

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
        """Whether the build that established the head took the countries with data because a
        read of the full list of places timed out or failed, so its rows can lack places."""
        return (
            self.head_read_at is not None and self.head_scope_unsettled_read_at == self.head_read_at
        )

    @property
    def observed_activation(self) -> int | None:
        """The head's activation, or `None` when no observation of this head recorded one: the
        dataset has no head, the build's release had no activation, or a writer that records
        none moved the head, which leaves `head_activation_read_at` behind `head_read_at`. A
        head with none reads as unobserved and is rebuilt once."""
        if self.head_read_at is None or self.head_activation_read_at != self.head_read_at:
            return None
        return self.head_activation


@dataclass(frozen=True)
class Version:
    """A v2 version row. `release_read_at` is when the graph release the build read under was
    read (its manifest's `read_timestamp`), and `read_at` when the build began reading its
    sources. They describe the build that wrote the row. The dataset's head has a separate
    observation, so they order nothing. `release` is the graph release the build read under,
    `None` on a version kept from a frame v1 pinned, which no release built. `manifest` is the
    stored form of `record`, `None` on a calculation."""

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
        """What the build recorded of what it read, empty on a calculation."""
        return BuildRecord(self.manifest or {})

    @property
    def build_token(self) -> str | None:
        """The object name of the canonical Parquet `files` records, `None` when it records
        none. Every build attempt writes under an attempt prefix (`files.attempt_prefix`) and
        `admin migrate-pins` under a directory of the Parquet's content hash
        (`{cv}/kept/{sha}/`), so the token follows the Parquet: it changes with every build
        attempt and every staging of other Parquet bytes, and stays when a file job adds an
        xlsx or a bundle, a staging changes only the CSV, or `admin write-names` replaces every
        file but the canonical Parquet. A file job's record compares it under the row lock
        (`lock_built`), and every rewrite of `files` fails the version's live file jobs, which
        stops the record of a job that read the old CSV. A reader that needs the same files
        compares `files`."""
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
    """The position after a versions page: the last item's `built_at` and id."""

    built_at: datetime
    version_id: str


@dataclass(frozen=True)
class AnsweredVersion(Version):
    """A version as an answer that links its dataset reads it. `set_aside` is whether the importer
    set the dataset's old id aside (`datasets.held_id`), so that no route of the dataset itself
    answers. A version that a statement locks, or that maintenance reads, is a `Version`."""

    set_aside: bool = field(kw_only=True)


@dataclass(frozen=True)
class HoldCharge:
    """The units a keep spent in the transaction that inserted its `hold` row
    (`1013_v2_hold_charge.sql`): each limit kind spent, mapped to the key it is kept under,
    and the instant whose UTC day they were spent for."""

    units: Mapping[str, str]
    charged_at: datetime


@dataclass(frozen=True)
class Hold:
    """A `hold` row. `charge` is the charge it still has: the units its keep spent, until
    the row ends on a version with no `kept_at` and they are refunded."""

    hold_id: int
    version_id: str
    holder_kind: HolderKind
    holder_id: str
    created_at: datetime
    released_at: datetime | None
    charge: HoldCharge | None = None


LINEAGE_PREFIX = "lineage:"
"""The prefix of `withdrawn_by` on a withdrawal a version inherits from the version it was
derived from: `lineage:<root cv>`, the version the takedown named. An operator's name never
starts with it (`takedown.take_down` refuses one)."""

ROWS_PREFIX = "rows:"
"""The prefix of `withdrawn_by` on the withdrawal of a version that has a source row withdrawn with
another one (`takedown.withdraw_matches`): `rows:<root>`, the version the takedown named."""

INHERITED = (LINEAGE_PREFIX, ROWS_PREFIX)
"""The prefixes of a withdrawal that the takedown of another version brought."""


def takedown_root(withdrawn_by: str) -> str | None:
    """The version whose takedown brought a withdrawal, `None` for the version it named itself."""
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
        """The `cv_` the takedown named when the version inherits this withdrawal from it,
        `None` for a version the takedown named itself."""
        if self.withdrawn_by.startswith(LINEAGE_PREFIX):
            return self.withdrawn_by.removeprefix(LINEAGE_PREFIX)
        return None


@dataclass(frozen=True)
class VersionSource:
    """A source revision a version read, and how the revision was known."""

    source: str
    revision: str
    known_by: KnownBy


@dataclass(frozen=True)
class IdMapping:
    """A publishable mapping from an old id to its v2 id."""

    old_id: str
    new_id: str
    kind: MappingKind
    support: MappingSupport


_DATASET_COLUMNS = (
    "dataset_id, identity_version, latest_version, head_release_read_at, head_read_at, "
    "checked_at, last_used_at, stale_at, created_at, head_sources_read_at, head_activation, "
    "head_activation_read_at, head_scope_unsettled_read_at, head_kept_at, head_refused"
)
# The columns one build writes. An insert writes them, and the refresh of an expired version
# rewrites all of them, so a row is always one build's output.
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
    """The database clock at the start of the transaction (`now()`), the instant every write
    of one publication shares."""
    row = tx.fetch_one("SELECT now() AS now")
    assert row is not None
    return cast(datetime, row["now"])


def registered_identity_version(tx: Transaction, dataset_id: str) -> str | None:
    """The identity version `spec_registry` records for the dataset's definition, or `None`
    when the definition is not registered, which a dataset row's foreign key needs."""
    row = tx.fetch_one(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", (dataset_id,)
    )
    return None if row is None else cast(str, row["identity_version"])


def insert_dataset(tx: Transaction, *, dataset_id: str, identity_version: str) -> bool:
    """Write the dataset row with no latest version. Return whether this call wrote it. An
    existing row stays as it was."""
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
    """Record that a build read `observation` and the source revisions `sources`, and found
    `version_id`. The dataset's head moves to the version, with the observation and with
    `sources` in place of any recorded before (`get_head`), when the dataset has no head,
    when the observation is later than the head's, or when it equals the head's and names the
    same version. A head no observation recorded an activation for (`Dataset.observed_activation`)
    counts as no head. Return whether it moved. An older observation, such as a slower attempt
    publishing late or a build under a release pointer that has since moved on, leaves the head
    as it was. A move sets the dataset's `checked_at` to the
    observation's `read_at`, in the same statement, so it is always the head's read time. The
    first statement locks the dataset row `FOR NO KEY UPDATE` until the transaction ends, so
    concurrent observations of one dataset apply in turn. The update changes no key column, and
    the mode leaves the `KEY SHARE` lock a version insert's foreign key takes on the row
    compatible, so two publications that each inserted a version before observing queue on each
    other and do not deadlock."""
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
    """A dataset row and the source revisions, by source, that the observation which established
    its head read. `get_head` reads both in one statement, so the sources belong to the head the
    row names. `sources` is `None` when no observation recorded them: the dataset has no head, or a
    writer that records none moved it (`Dataset.head_sources_read_at`)."""

    dataset: Dataset
    sources: tuple[VersionSource, ...] | None


_HEAD_QUERY = (
    f"SELECT {_DATASET_COLUMNS}, (SELECT coalesce(jsonb_agg(jsonb_build_object("
    "'source', s.source, 'revision', s.revision, 'known_by', s.known_by) "
    "ORDER BY s.source), '[]'::jsonb) FROM datasets.head_source s "
    "WHERE s.dataset_id = d.dataset_id) AS sources FROM datasets.v2_dataset d WHERE d.dataset_id"
)


def get_head(tx: Transaction, dataset_id: str) -> Head | None:
    """The dataset row with its head's source revisions (`Head`), or `None` when there is no
    row. One statement reads both, so under READ COMMITTED a publication that commits between
    a caller's statements cannot pair this head with another observation's sources."""
    row = tx.fetch_one(f"{_HEAD_QUERY} = %s", (dataset_id,))
    return None if row is None else _head(row)


def get_heads(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, Head]:
    """The `get_head` of each of `dataset_ids` that has a row, by id, in one read."""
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
    """Lock the dataset row `FOR NO KEY UPDATE` until the transaction ends, as `observe_head`
    does, so the head read next stays the head."""
    tx.fetch_one(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = %s FOR NO KEY UPDATE",
        (dataset_id,),
    )


def keep_head(tx: Transaction, *, dataset_id: str) -> None:
    """Record that the dataset's head stays in place from now, since a build ended without
    moving it or its repair was queued (`Dataset.head_kept_at`). A caller that writes the
    version rows too holds the dataset row (`lock_dataset`)."""
    tx.execute(
        "UPDATE datasets.v2_dataset SET head_kept_at = now() WHERE dataset_id = %s", (dataset_id,)
    )


def refuse_head(tx: Transaction, *, dataset_id: str, refusal: Mapping[str, object]) -> None:
    """Record why the build of the next version was refused (`Dataset.head_refused`) beside the
    head of the dataset, which stays in place. A dataset with no latest version records nothing. A
    move of the head and a stale mark clear the refusal, and one written after a mark set during
    its build does not stand (`refusals.Refusal.stands`). The caller fails the refused job in the
    same transaction."""
    tx.execute(
        "UPDATE datasets.v2_dataset SET head_refused = %s "
        "WHERE dataset_id = %s AND latest_version IS NOT NULL",
        (dict(refusal), dataset_id),
    )


def hold_heads(tx: Transaction, datasets: Sequence[Dataset], *, activation: int) -> None:
    """Record that the release of `activation` changes nothing the heads of `datasets` read, so each
    is as good as built under it (`Dataset.head_activation`) and is compared only with a later one.
    A head that moved since it was read, or that has an activation as late, stays as it is. The rows
    are locked in id order."""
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
    """The latest release activation recorded of any head (`Dataset.head_activation`),
    for a process that serves no release itself. It reads every dataset."""
    row = tx.fetch_one("SELECT max(head_activation) AS newest FROM datasets.v2_dataset")
    return None if row is None else cast("int | None", row["newest"])


def clear_stale(tx: Transaction, *, dataset_id: str, read_at: datetime) -> bool:
    """Clear the dataset's stale mark when it was set at or before `read_at`, the moment a
    build of its latest version began reading. A mark set after that read stays. Return
    whether the dataset is not stale afterwards."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_dataset SET stale_at = NULL "
        "WHERE dataset_id = %s AND (stale_at IS NULL OR stale_at <= %s) RETURNING dataset_id",
        (dataset_id, read_at),
    )
    return row is not None


_MARKED = "stale_at = clock_timestamp(), head_kept_at = NULL, head_refused = NULL"
"""What every stale mark sets. It moves the time of an earlier mark, so that neither a build that
began reading before it (`clear_stale`) nor the refusal of one (`refusals.Refusal.stands`) outlasts
it, and ends a hold of the head (`Dataset.head_kept_at`) and its refusal (`Dataset.head_refused`).
The clock is read once the caller holds the dataset row. A build of the latest version takes that
lock before it reads anything, so one that began after the mark's time reads what the mark's
transaction committed."""


def mark_stale(tx: Transaction, dataset_id: str) -> bool:
    """Mark the dataset stale now (`_MARKED`). Return whether the dataset exists."""
    lock_dataset(tx, dataset_id)
    row = tx.fetch_one(
        f"UPDATE datasets.v2_dataset SET {_MARKED} WHERE dataset_id = %s RETURNING dataset_id",
        (dataset_id,),
    )
    return row is not None


@dataclass(frozen=True, slots=True)
class BuiltHead:
    """A dataset with a latest version, the sources its head's build read, its stored
    definition's canonical bytes, how many rows the version has, `None` when its facts record
    no number, whether the version is withdrawn, and for a version with no rows whether its
    trace resolved a `growthRate` statistical variable, `None` when the trace states no
    `stat_type` or the version has rows."""

    dataset_id: str
    head_read_at: datetime | None
    stale_at: datetime | None
    sources: tuple[str, ...]
    identity_bytes: bytes
    rows: int | None
    withdrawn: bool
    traced_growth_rate: bool | None


def built_heads(tx: Transaction, *, after: str, limit: int) -> list[BuiltHead]:
    """Up to `limit` datasets with a latest version, in id order after `after`."""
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
    """Whether `mark_heads_stale` marks `head`: its build began before `before`, and it has no
    mark of `before` or later. A head with no read time is stale without a mark."""
    return (
        head.head_read_at is not None
        and head.head_read_at < before
        and (head.stale_at is None or head.stale_at < before)
    )


class Marks(NamedTuple):
    """What `mark_heads_stale` did: how many heads it marked, and how many it left because
    another transaction had their rows locked."""

    marked: int
    locked: int


def mark_heads_stale(tx: Transaction, dataset_ids: Sequence[str], *, before: datetime) -> Marks:
    """Mark stale now, in place of any mark older than `before`, each of `dataset_ids` whose
    head's build began before `before` (`due_for_mark`) and whose latest version is not
    withdrawn. A row another transaction has locked is passed over and counted, so no request
    for another dataset of the batch waits on it. Replacing the older mark keeps a build that
    began between the two from clearing it (`clear_stale`).

    The update reads withdrawals again after the rows are locked. A takedown that commits its
    withdrawal later waits for the row and marks the dataset stale itself."""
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
    """Write the version row. Return whether this call wrote it. A `cv_` has one row, and an
    existing row stays as it was."""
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
    """The values of `_BUILD_COLUMNS`, in order."""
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
    """A version row locked until the transaction ends, `None` when there is none, with the
    version's withdrawal (`get_withdrawal`), `None` when it has none. A writer records nothing
    for a withdrawn version."""

    row: Version | None
    withdrawal: Withdrawal | None


def lock_version(tx: Transaction, version_id: str) -> LockedVersion:
    """The version row, locked `FOR NO KEY UPDATE` until the transaction ends, and its
    withdrawal (`get_withdrawal`), read after the lock. Takedown writes the withdrawal of every
    version in its closure while it has the same lock on each (`lock_versions`), so under READ
    COMMITTED a caller that waited on the lock reads the withdrawal the takedown committed,
    and a takedown that comes later waits for the caller's transaction. The mode conflicts
    with `lock_input_versions`' `FOR SHARE` and with itself, and leaves compatible the `KEY
    SHARE` lock a `hold` or `version_source` insert's foreign key takes on the row, since no
    caller changes the row's key or deletes it under this lock."""
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s FOR NO KEY UPDATE",
        (version_id,),
    )
    return LockedVersion(
        row=None if row is None else _version(row), withdrawal=get_withdrawal(tx, version_id)
    )


@dataclass(frozen=True)
class Moved:
    """A version row locked by `lock_built` whose canonical Parquet another build replaced since
    the caller read it: its `build_token` is another. `withdrawal` is the version's, read after
    the lock, `None` when it has none."""

    row: Version
    withdrawal: Withdrawal | None


def lock_built(tx: Transaction, version_id: str, token: str | None) -> LockedVersion | Moved:
    """The version row locked as `lock_version` locks it, with its withdrawal, or `Moved` when
    the row's `build_token` differs from `token`, the one the caller read before it wrote
    anything. A file job's record (`later_files.record_later_file`) takes the row through it, so
    a job whose build was replaced records nothing for the new one. The other files can have
    changed under the same token (`Version.build_token`). A row that is gone is a
    `LockedVersion` with no row."""
    locked = lock_version(tx, version_id)
    if locked.row is not None and locked.row.build_token != token:
        return Moved(row=locked.row, withdrawal=locked.withdrawal)
    return locked


def refresh_expired_version(
    tx: Transaction, version: Version, *, expired_by: datetime | None = None
) -> bool:
    """Rewrite a version that expired at or before `expired_by`, by default `version.built_at`
    (`keeping.store_in_place` passes the database clock, since a build kept from a v1 pin
    carries the pin's preparation time), with every column the
    new build wrote (`_BUILD_COLUMNS`): its files, facts, release, reads, window, periods,
    inputs, manifest, `built_at` and `expires_at`, and clear its `kept_at` and `released_at`,
    since the new files are unkept working objects. A version kept before still has its old
    build's copies in the pinned bucket, which no row names any more, so it gets a
    `delete_marked_at` if it had none, and the delete of marked versions removes them unless a
    keep clears the mark first. Return whether it did. An unexpired version and a kept or
    cited one, which has no `expires_at`, stay as they were. The caller replaces the version's
    sources with the same build's (`record_version_sources`)."""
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
    """Write the build `version` onto the row of the same `cv_` that no release built
    (`release` `None`, a version `admin migrate-pins` kept): every column the build wrote
    (`_BUILD_COLUMNS`) but `files` and `expires_at`. The row keeps its files, with the sizes and
    digests its `facts` state for them, its `kept_at`, `released_at`, `cited_at`,
    `delete_marked_at`, `expires_at` and `hold` rows. Return whether it did. A row with a
    release stays as it was. The caller replaces the version's sources with the same build's
    (`record_version_sources`)."""
    columns = _BUILD_COLUMNS.removesuffix(", expires_at")
    values = _build_values(version)[:-1]
    # `facts` and `files` are the fifth and sixth columns.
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
    """Write the build `version` onto the unexpired row of the same `cv_` whose `files` are
    still `expected`, those a repair found an object of missing or a takedown overwrote: every
    column the build wrote (`_BUILD_COLUMNS`) but `expires_at`, the files whole, so an xlsx or
    bundle written from the old CSV goes with it. The row keeps its `kept_at`, `released_at`,
    `cited_at`, `delete_marked_at`, `expires_at` and `hold` rows. Return whether it did. A row whose
    `files` moved since stays as it was, and so does an expired one. The caller locks the row
    first (`lock_version`) and replaces the version's sources with the same build's
    (`record_version_sources`)."""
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
    """Up to `limit` unexpired versions whose `files` record no named Parquet (`data`), in id
    order from the first id past `after`, withdrawn ones included."""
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
    """Make `files` the whole of the version's `files`, and `facts` the sizes and digests its
    `facts` state for them (`facts.files_facts`). Every other column stays. The caller locks the
    row (`lock_version`) and checks the `files` it replaces first."""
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
    """Make `statement` what the version of the locked `row` states of its figures, and `periods`,
    where given, the `resolved_periods` that a rebuild of it reads under and a reader gets
    (`stored_facts.served_periods`). No file is built: the rows, the files and the facts bound to
    them stay (`stored_facts.Statement`). `row` is as the caller read it under its lock
    (`lock_version`)."""
    tx.execute(
        "UPDATE datasets.v2_version SET facts = %s, "
        "resolved_periods = COALESCE(%s::jsonb, resolved_periods) WHERE id = %s",
        (statement.over(row.facts), None if periods is None else dict(periods), row.version_id),
    )


def record_file(
    tx: Transaction, *, version_id: str, file_format: FileFormat, file: RecordedFile
) -> bool:
    """Add `file` to the version's `files` under `file_format`, a file prepared after
    publication. Return whether it did. A version that already records a `file_format` file
    keeps it."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET files = files || %s "
        "WHERE id = %s AND files -> %s IS NULL RETURNING id",
        (_files_json({file_format: file}), version_id, file_format),
    )
    return row is not None


def forget_file(
    tx: Transaction, *, version_id: str, file_format: FileFormat, file: RecordedFile
) -> bool:
    """Remove `file` from the version's `files` when it is still the recorded `file_format`
    file, a file prepared after publication whose object the bucket lost, so a file job
    records the file again (`record_file`). Return whether it did. A version that records
    another file under `file_format` keeps it."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET files = files - %s "
        "WHERE id = %s AND files -> %s ->> 'object' = %s RETURNING id",
        (file_format, version_id, file_format, file.object_name),
    )
    return row is not None


# The key of the retention lock (`lock_retention`), one advisory lock for the whole store.
_RETENTION_KEY = "hashtextextended('datasets.retention', 0)"


def lock_retention(tx: Transaction, *, exclusive: bool = False) -> None:
    """Take the retention lock until the transaction ends: shared by every transaction that
    commits a fact which assumes a version is available (a publication, a name registration,
    a pinned map row), exclusive by takedown, which writes the withdrawal of a version and of
    every version derived from it in one transaction. A transaction takes it before every
    other lock but a share slot's, and runs no object call while it holds it."""
    function = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    tx.execute(f"SELECT {function}({_RETENTION_KEY})")


def limit_lock_waits(tx: Transaction, timeout: timedelta) -> None:
    """Bound every lock wait of the rest of the transaction by `timeout` (`lock_timeout`): a
    statement that waits longer fails with `lock_not_available`, and the transaction rolls
    back."""
    tx.execute(
        "SELECT set_config('lock_timeout', %s, true)",
        (f"{int(timeout.total_seconds() * 1000)}ms",),
    )


_TIMEOUT_STEP = timedelta(seconds=1)


class TimeLimitPassed(Exception):
    """A `TimeLimited` transaction asked for a statement past its limit."""


class TimeLimited:
    """`tx` with one bound on the whole transaction from here, lock waits included: a statement
    runs under a `statement_timeout` of what is left of `limit`, set again once `_TIMEOUT_STEP`
    has passed, so the transaction holds and waits for its locks at most `limit` plus that step.
    A statement cut by it fails with `query_canceled`, and one that would start past it raises
    `TimeLimitPassed`. The server ends a session whose client falls silent for `limit`."""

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
    """Lock the rows of the input versions a derived build recorded, `FOR SHARE`, until the
    transaction ends, and return the ids that have a row. Takedown locks the same rows `FOR NO
    KEY UPDATE` (`lock_versions`), so a withdrawal and a publication that reads the input never
    interleave."""
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT id FROM datasets.v2_version WHERE id = ANY(%s) ORDER BY id FOR SHARE",
        (list(version_ids),),
    )
    return [cast(str, row["id"]) for row in rows]


def derived_from(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """The ids of the versions with a row derived from one of `version_ids`, directly or through
    others: each whose `inputs` name one of them or a version in the result. Sorted, without
    `version_ids`."""
    rows = tx.fetch_all(
        "WITH RECURSIVE closure(id) AS (SELECT unnest(%s::text[]) UNION "
        "SELECT v.id FROM closure c JOIN datasets.v2_version v "
        # The expression the index `v2_version_inputs` is on.
        "ON jsonb_path_query_array(v.inputs, '$.*') ? c.id) "
        "SELECT id FROM closure WHERE id <> ALL(%s) ORDER BY id",
        (list(version_ids), list(version_ids)),
    )
    return [cast(str, row["id"]) for row in rows]


def input_closure(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """The supplied ids and their transitive input ids, in id order."""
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
    """Which of the frames asked about can be kept, by one rule: a frame can be kept while it is
    itself unexpired and nothing in its input chain is withdrawn. An expired input does not
    count against it, and the frame is held with the inputs that can still be copied."""

    chains: Mapping[str, frozenset[str]]
    """Each frame with no withdrawal in its chain, by id, with the frame and its transitive
    inputs."""
    copyable: frozenset[str]
    """The versions of those chains that have a row and have not expired."""

    @property
    def keepable(self) -> set[str]:
        """The frames that can be kept."""
        return {root for root in self.chains if root in self.copyable}

    @property
    def holds(self) -> list[str]:
        """The versions to hold for `keepable`, sorted: each frame and its copyable inputs."""
        return sorted(
            {version for root in self.keepable for version in self.chains[root] & self.copyable}
        )


def saved_frames(
    tx: Transaction, version_ids: Sequence[str], *, excluded: Collection[str] = ()
) -> SavedFrames:
    """Judge `version_ids` by the rule of `SavedFrames`. A version in `excluded`, whose copy the
    caller found impossible, counts as expired. The answer holds for the rest of the
    transaction when the caller locked the chains first (`lock_input_versions`)."""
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
    """Lock the rows of `version_ids` as `lock_version` locks one, in id order, until the
    transaction ends, and return the ids that have a row."""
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
    """Mark stale now (`_MARKED`) every dataset whose `latest_version` is one of `version_ids`, and
    those of `datasets` that have a latest version, and return their ids, sorted. Their rows are locked first, in the `dataset_id` order in which route
    5's input locks and the daily delete take dataset rows."""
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
    """A SQL condition true when the dataset whose id is in `column` has a current version that
    is not withdrawn."""
    return f"""EXISTS (
        SELECT 1 FROM datasets.v2_dataset d
         WHERE d.dataset_id = {column} AND d.latest_version IS NOT NULL
           AND NOT EXISTS (
               SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = d.latest_version
           )
    )"""


def api_latest(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, str]:
    """The current version behind `/api` (`api_heads.api_latest`) of each of `dataset_ids` that
    has one."""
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
"""The datasets a takedown keeps without figures beside those of the `/v2` withdrawals, for
`read_withdrawn_datasets`: those with a standing block, and those whose current version behind
`/api` is revoked, whether their block stands or was lifted (`api_heads.REVOKED_BEHIND_API`)."""


type WithheldUntil = Literal["lift", "build"]
"""What ends the hold a dataset has on figures: the `lift` of its block, and then a `build` whose
version is not withdrawn."""


@dataclass(frozen=True)
class KnownDataset:
    """What the store has to compare the content of a dataset by: its `ids`, the `names` its
    takedowns stored of it (`dataset_block.content_names`), and the canonical `definitions` of its
    ids, each with its identity version. A definition can be gone, and a block set by an earlier
    image has no names."""

    id: str
    ids: frozenset[str]
    names: frozenset[str] = frozenset()
    definitions: tuple[tuple[str, bytes], ...] = ()


@dataclass(frozen=True)
class WithdrawnDataset(KnownDataset):
    """A dataset Search shows no figure of, and what that waits for. Its `ids` leave out one whose
    own current version is clean."""

    until: WithheldUntil = "build"


def read_withdrawn_datasets(tx: Transaction) -> tuple[WithdrawnDataset, ...]:
    """Every dataset whose current stored version is withdrawn, or whose block stands
    (`datasets.dataset_block`) with no clean latest version. The current version is
    `latest_version` for one of `/v2`, and `api_heads.api_latest` for one a takedown blocked behind
    `/api`, whose versions are in no v2 table. It is the one statement of which datasets' figures
    Search does not show. A dataset leaves the set when its block is lifted and a clean version
    becomes its latest, or on `/v2` by that version alone. For one behind `/api` that can be the
    clean version of the `/v2` dataset an id row leads to, built after the takedown, or of the id
    the dataset is served under since, when an export of the code index moved it.
    Search withholds a figure while any dataset of the set has its content
    (`search.families.dataset_content`), so the figure returns when a clean version is the latest of
    every one taken down.

    The ids of one dataset are those `id_map` pairs, and the posted and served ids `spec_alias`
    pairs. An id with a clean current version stays out, and ends the walk. The walk starts from
    the withdrawals and blocks and follows indexes, so its cost grows with those and stays clear of
    the number of datasets. A database without the table of blocks answers from the withdrawals
    alone."""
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
    """The `KnownDataset` of each dataset of `ids`, which has its ids, in two reads by key. With
    `blocks`, its `names` are those that the blocks of these (dataset, version) pairs keep, and
    otherwise those of every block of it, lifted ones too."""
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
    """The recorded `trace` of each (dataset, version) pair of `versions`, v2 or v1, with its
    dataset. None for a version with no row or no trace."""
    named = sorted(set(versions))
    return _traces(
        tx,
        "SELECT * FROM unnest(%s::text[], %s::text[]) AS n(dataset_id, version_id)",
        ([dataset for dataset, _ in named], [version for _, version in named]),
    )


def latest_traces(
    tx: Transaction, dataset_ids: Collection[str]
) -> list[tuple[str, Mapping[str, object]]]:
    """`recorded_traces` of the latest version of each dataset of `dataset_ids`."""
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
    """The `WITH` clause of `read_withdrawn_datasets`: `withdrawn` has each `id` with the `root`
    it is reached from, a dataset whose version or block withholds the figures."""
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
    """The withdrawal (`get_withdrawal`) of each of `version_ids` that has one, by `cv_`."""
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT version_id, withdrawn_by, reason, withdrawn_at, replaced_by "
        "FROM datasets.withdrawal WHERE version_id = ANY(%s) ORDER BY version_id",
        (sorted(set(version_ids)),),
    )
    return [Withdrawal(**cast("dict[str, Any]", row)) for row in rows]


def withdrawn_condition(column: str) -> str:
    """A SQL condition true when the `cv_` in `column` has a `withdrawal` row
    (`get_withdrawal`)."""
    return f"EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = {column})"


def get_version(tx: Transaction, version_id: str) -> Version | None:
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s", (version_id,)
    )
    return None if row is None else _version(row)


def get_versions(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Version]:
    """Each of `version_ids` that has a row, by id, in one read."""
    rows = tx.fetch_all(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {version.version_id: version for version in map(_version, rows)}


def get_answered_version(tx: Transaction, version_id: str) -> AnsweredVersion | None:
    """`get_version` for an answer that links the version's dataset."""
    return get_answered_versions(tx, [version_id]).get(version_id)


def get_answered_versions(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, AnsweredVersion]:
    """`get_versions` for an answer that links each version's dataset."""
    rows = tx.fetch_all(
        f"SELECT {_ANSWERED_COLUMNS} FROM datasets.v2_version WHERE id = ANY(%s)",
        (list(version_ids),),
    )
    return {version.version_id: version for version in map(_answered, rows)}


def get_statements(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Version]:
    """`get_versions` with no more of each version than what it states of its figures and what it
    read: its `facts` have the `warnings` and the members of `stored_facts.Statement` alone, and it
    has no `files`, `manifest` or periods. The rows of its preview and its manifest are most of the
    bytes of a version."""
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
    """The sources that the manifests of the version and of every version under it cite
    (`manifest.cited_source`), each once by its ref, as the version built last among those that
    read its documentation recorded it."""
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
    """What a version row records of where its rows came from: whether it has a manifest, the
    `trace` that manifest records (`None` where it records none), and the versions it read."""

    version_id: str
    has_manifest: bool
    trace: object
    inputs: Mapping[str, str]


def has_version(tx: Transaction, dataset_id: str) -> bool:
    """Whether the dataset has a version that is not withdrawn, expired ones included."""
    row = tx.fetch_one(
        "SELECT 1 AS found FROM datasets.v2_version v WHERE v.dataset_id = %s "
        f"AND NOT {withdrawn_condition('v.id')} LIMIT 1",
        (dataset_id,),
    )
    return row is not None


def get_lineages(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Lineage]:
    """The lineage of each of `version_ids` that has a row, by id, in one read of the four
    columns a lineage holds, so no facts, files or whole manifest are read or decoded."""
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
"""The member of a derived version's facts that states when its data were built, an ISO 8601
time."""


def stated_data_built_at(version: Version) -> datetime | None:
    """When the data of `version` were built, where its own row says so: `built_at` for a version
    that read no other, and what a derived one states in its facts (`DATA_BUILT_AT`)."""
    if not version.inputs:
        return version.built_at
    stated = version.facts.get(DATA_BUILT_AT)
    return datetime.fromisoformat(stated) if isinstance(stated, str) else None


def data_built_at(tx: Transaction, version: Version) -> datetime | None:
    """When the data of `version` were built, as `data_built_ats` gives it."""
    return data_built_ats(tx, [version])[version.version_id]


def data_built_ats(tx: Transaction, versions: Sequence[Version]) -> dict[str, datetime | None]:
    """When the data of each of `versions` were built, by id: `built_at` for a version that read no
    other, and for a derived one the oldest `built_at` among the versions under it, through every
    derived version between. A derived version states it in its facts (`DATA_BUILT_AT`), and only
    those that do not are read from the rows of their inputs (`oldest_built_at`), where `None` is a
    date those rows do not give."""
    dates: dict[str, datetime | None] = {}
    unstated: dict[str, datetime] = {}
    for version in versions:
        if (stated := stated_data_built_at(version)) is None:
            unstated[version.version_id] = version.built_at
        else:
            dates[version.version_id] = stated
    return dates | oldest_built_at(tx, unstated)


def oldest_built_at(tx: Transaction, read: Mapping[str, datetime]) -> dict[str, datetime | None]:
    """When the data of the versions with the ids of `read` were built, by id, from their rows
    alone. `read` has the `built_at` each row had when the caller read it. `None` where a row has
    another now, where a version under one has no row, or where one was built after the version
    that read it: it was built again since, and the date of the build that was read is not
    recorded."""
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
    """What the names of a version's variables rest on (`builds.variable_names`): the version and
    its dataset, the versions it read, its short name (`version_title`), the step they record for
    each variable it wrote, and the `dcid:` variables that the trace of a base version resolved to.
    `years` are the first and last year that its rows have, `None` where they are not known."""

    version_id: str
    dataset_id: str
    inputs: Mapping[str, str]
    title: str | None = None
    written_by: Mapping[str, str] = field(default_factory=dict)
    resolved: tuple[str, ...] = ()
    years: tuple[int, int] | None = None


def covered_years(coverage: object) -> tuple[int, int] | None:
    """The first and last year that `coverage`, a member of a version's facts, states."""
    if not isinstance(coverage, Mapping):
        return None
    first, last = coverage.get("from"), coverage.get("to")
    return (first, last) if isinstance(first, int) and isinstance(last, int) else None


def version_title(facts: Mapping[str, object]) -> str | None:
    """The short name of the version with the stored `facts`, `None` where they state none."""
    return _title(facts.get("title"), facts.get("sentence"))


def unit_words(unit: Mapping[str, Any] | None) -> str | None:
    """The words of the `unit` of a version's facts, both sides of a quotient that has no label."""
    if unit is None:
        return None
    if isinstance(label := unit.get("label"), str):
        return label
    sides = [unit.get(side, {}).get("label") for side in ("numerator", "denominator")]
    return " per ".join(sides) if all(sides) else None


def _title(title: object, sentence: object) -> str | None:
    """`title`, else the `sentence` of a version stored before builds gave a title, whose sentence is
    its short name."""
    return next((each for each in (title, sentence) if isinstance(each, str) and each), None)


def get_namings(tx: Transaction, version_ids: Sequence[str]) -> dict[str, Naming]:
    """The naming of each of `version_ids` that has a row, by id, in one read of what it holds."""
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
    """The newest version of `dataset_id` whose facts record the variable `ref`, a bare id, among
    those of a calculation's rows."""
    row = tx.fetch_one(
        "SELECT id FROM datasets.v2_version WHERE dataset_id = %s "
        f"AND facts #> '{{{BUILD},variables}}' ? %s ORDER BY built_at DESC, id DESC LIMIT 1",
        (dataset_id, ref),
    )
    return None if row is None else cast(str, row["id"])


def readable_replacement(tx: Transaction, version_id: str) -> Version | None:
    """The row of `version_id`, a replacing version, while a reader can follow a replaced
    version's `next` to it: stored, with no withdrawal record and not expired on the database
    clock. `None` otherwise, so the `410` of the replaced version leaves `next` out."""
    row = tx.fetch_one(
        f"SELECT {_VERSION_COLUMNS} FROM datasets.v2_version WHERE id = %s "
        "AND (expires_at IS NULL OR expires_at > now()) "
        f"AND NOT {withdrawn_condition('v2_version.id')}",
        (version_id,),
    )
    return None if row is None else _version(row)


def readable_replacements(tx: Transaction, version_ids: Collection[str]) -> dict[str, Version]:
    """The `readable_replacement` of each of `version_ids` that has one, by id, in one read."""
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
    """Up to `limit` of the dataset's versions with no withdrawal (`get_withdrawal`), newest
    `built_at` first, ties by id descending, starting after `after`, and only those built
    after `since`."""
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
    """Store `document` as the version's description
    (`dfo_apis.datasets.versions.manifests.stored_description`), in place of the one it has. The
    caller wrote the row in this transaction. No `Version` has it, so no route that serves one
    states it."""
    tx.execute(
        "UPDATE datasets.v2_version SET description = %s::jsonb WHERE id = %s",
        (None if document is None else dict(document), version_id),
    )


def fill_description(tx: Transaction, version_id: str, document: Mapping[str, object]) -> None:
    """Store `document` as the version's description where it has none. Every other column stays.
    The caller locks the row first and found the version not withdrawn (`lock_version`)."""
    tx.execute(
        "UPDATE datasets.v2_version SET description = %s::jsonb "
        "WHERE id = %s AND description IS NULL",
        (dict(document), version_id),
    )


def get_descriptions(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, Mapping[str, object]]:
    """The stored description of each of `version_ids` that has one and is not withdrawn, by id,
    as stored."""
    rows = tx.fetch_all(
        "SELECT v.id, v.description FROM datasets.v2_version v WHERE v.id = ANY(%s) "
        f"AND v.description IS NOT NULL AND NOT {withdrawn_condition('v.id')}",
        (list(version_ids),),
    )
    return {cast(str, row["id"]): cast("Mapping[str, object]", row["description"]) for row in rows}


def insert_hold(
    tx: Transaction, *, version_id: str, holder_kind: HolderKind, holder_id: str
) -> bool:
    """Place a live `hold` on the version. Return whether this call placed it. A second call
    for the same holder and version leaves the one live `hold`."""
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
    """Record `charge` on the holder's live `hold` on the version, in the transaction that
    inserted the row and spent the units, so the charge commits with both."""
    tx.execute(
        "UPDATE datasets.hold SET charge = %s, charged_at = %s "
        "WHERE version_id = %s AND holder_kind = %s AND holder_id = %s AND released_at IS NULL",
        (dict(charge.units), charge.charged_at, version_id, holder_kind, holder_id),
    )


def release_hold(
    tx: Transaction, *, version_id: str, holder_kind: HolderKind, holder_id: str
) -> bool:
    """End the holder's live `hold` on the version, refunding its charge when the version has
    no `kept_at` (`_end_holds`). Return whether there was one. The caller locks the version row
    first (`lock_version`)."""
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
    """The live `hold` rows of `holders`, each a kind and an id, in row id order: the row's id, its
    version, and the holder's kind and id."""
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
    """End the `hold` rows of `hold_ids` that are live, refunding as `_end_holds` does, and return
    how many. The caller locks their version rows first (`lock_versions`)."""
    return _end_holds(tx, "h.id = ANY(%s)", (sorted(hold_ids),)) if hold_ids else 0


def _end_holds(tx: Transaction, where: str, params: tuple[object, ...]) -> int:
    """End the live `hold` rows `where` selects, as `h`, and return how many. Each one on a
    version with no `kept_at` gives back its charge in this transaction and keeps none, since
    no keep it paid for stood: a `hold` row ends once, under its row lock, so its units come back
    once, whichever process ends it. A charge on a kept version's `hold` row paid for the copy that
    stands and stays recorded."""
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
    """Whether a version of `dataset_id` has a live `hold` row of kind `share`."""
    row = tx.fetch_one(
        "SELECT EXISTS (SELECT 1 FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id WHERE v.dataset_id = %s "
        "AND h.holder_kind = 'share' AND h.released_at IS NULL) AS held",
        (dataset_id,),
    )
    return row is not None and bool(row["held"])


def serves_cited(row: Version | None, *, withdrawn: bool, held: bool, now: datetime) -> bool:
    """Whether `row`, the version a cited pair maps to, serves it at `now`, its objects aside:
    the row exists with no withdrawal, and is kept with a live `hold` (`held`) or is not past
    its `expires_at`. A kept row with no live `hold` past `expires_at` is one the expiry passes
    mark and delete. The cited frames gate and backfill both judge a mapped pair by this rule."""
    if row is None or withdrawn:
        return False
    if row.kept_at is not None and held:
        return True
    return row.expires_at is None or row.expires_at > now


def live_holds(tx: Transaction, version_id: str) -> list[Hold]:
    """The version's live `hold` rows, oldest first."""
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
    """Record the `cv_` as withdrawn, or replaced by `replaced_by`. Return whether this call
    recorded it. An existing withdrawal stays as it was."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (version_id, withdrawn_by, reason, replaced_by),
    )
    return row is not None


def drop_figures(tx: Transaction, version_ids: Sequence[str]) -> None:
    """Take the figures out of the stored facts of the withdrawn `version_ids`: the preview rows,
    the first, latest, lowest and highest value of each series, the sentence, the names a
    calculation gave its variables, which state the titles of the datasets under it, and the words
    for its units, and drop the stored description whole (`put_description`). The version rows stay
    in the store, and a read answers `410` before it opens the facts."""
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
    """The version's `withdrawal` row, `None` when it has none. A version is withdrawn from the
    commit of that row alone. Takedown writes the rows of a version and of every version
    derived from it in one transaction, so a version derived from a withdrawn one has its own
    row, inherited (`Withdrawal.inherited_from`)."""
    row = tx.fetch_one(
        "SELECT version_id, withdrawn_by, reason, withdrawn_at, replaced_by "
        "FROM datasets.withdrawal WHERE version_id = %s",
        (version_id,),
    )
    return None if row is None else Withdrawal(**cast("dict[str, Any]", row))


def record_version_sources(
    tx: Transaction, version_id: str, sources: Sequence[VersionSource]
) -> None:
    """Record the source revisions the version read, in place of any recorded before, so the
    rows describe the one build that wrote the version row."""
    tx.execute("DELETE FROM datasets.version_source WHERE version_id = %s", (version_id,))
    for source in sources:
        tx.execute(
            "INSERT INTO datasets.version_source (version_id, source, revision, known_by) "
            "VALUES (%s, %s, %s, %s)",
            (version_id, source.source, source.revision, source.known_by),
        )


def version_sources(tx: Transaction, version_id: str) -> list[VersionSource]:
    """The source revisions the version read, by source."""
    rows = tx.fetch_all(
        "SELECT source, revision, known_by FROM datasets.version_source "
        "WHERE version_id = %s ORDER BY source",
        (version_id,),
    )
    return [VersionSource(**cast("dict[str, Any]", row)) for row in rows]


def sources_of_versions(tx: Transaction, version_ids: Sequence[str]) -> tuple[VersionSource, ...]:
    """Every source that `version_ids` recorded, once, sorted by source. One that several recorded
    is as the first of them did."""
    ids = list(version_ids)
    rows = tx.fetch_all(
        "SELECT DISTINCT ON (source) source, revision, known_by FROM datasets.version_source "
        "WHERE version_id = ANY(%s) ORDER BY source, array_position(%s::text[], version_id)",
        (ids, ids),
    )
    found = [VersionSource(**cast("dict[str, Any]", row)) for row in rows]
    return tuple(sorted(found, key=lambda each: each.source))


# Two-key advisory locks live apart from the classes `version_store` and
# `definition_rows` use.
_OLD_ID_LOCK_CLASS = 0x4446_4F49  # "DFOI" packed into an int4


def lock_old_id(tx: Transaction, old_id: str) -> None:
    """Serialise this transaction with every other write of `old_id` to `datasets.id_map` or
    `datasets.held_id` until it ends, so an old id is in the map or in `datasets.held_id`, not both.

    A separate statement before the guarded write: under READ COMMITTED the next statement takes
    its snapshot after the lock, so it sees what a previous holder committed in either table."""
    tx.execute("SELECT pg_advisory_xact_lock(%s, hashtext(%s))", (_OLD_ID_LOCK_CLASS, old_id))


def insert_id_mapping(tx: Transaction, mapping: IdMapping) -> bool:
    """Write the mapping, under the old id's lock (`lock_old_id`). Return whether this call
    wrote it. An old id maps to one new id, and an existing row stays as it was."""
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
    """An old id the importer set aside: its `reason`, and the digest of the taxonomy and aliases
    the import that set it aside ran under (`IdentityRules.import_digest`)."""

    reason: HeldReason
    taxonomy_digest: str


def put_held_id(tx: Transaction, old_id: str, held: HeldId) -> bool:
    """Record that the importer set `old_id` aside as `held`, in place of any record of it, under
    the old id's lock (`lock_old_id`). Return whether it is recorded: an old id the id map has
    is not."""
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
    """The record of the importer setting `old_id` aside, or `None` when it set none aside."""
    row = tx.fetch_one(
        "SELECT reason, taxonomy_digest FROM datasets.held_id WHERE old_id = %s", (old_id,)
    )
    return None if row is None else HeldId(**cast("dict[str, Any]", row))


def set_aside_among(tx: Transaction, dataset_ids: Collection[str]) -> set[str]:
    """Those of `dataset_ids` that the importer set aside (`get_held_id`), in one read."""
    rows = tx.fetch_all(
        "SELECT old_id FROM datasets.held_id WHERE old_id = ANY(%s)", (sorted(dataset_ids),)
    )
    return {cast(str, row["old_id"]) for row in rows}


@dataclass(frozen=True, slots=True)
class OldId:
    """An old id that was read for the change of identity. `new_id` is its identity version 2 id,
    or `None` for one the importer set aside."""

    new_id: str | None


def get_old_id(tx: Transaction, old_id: str) -> OldId | None:
    """What became of `old_id`, or `None` when neither the id map nor `datasets.held_id` has it."""
    row = tx.fetch_one(
        "SELECT new_id FROM datasets.id_map WHERE old_id = %s "
        "UNION ALL SELECT NULL FROM datasets.held_id WHERE old_id = %s LIMIT 1",
        (old_id, old_id),
    )
    return None if row is None else OldId(new_id=cast("str | None", row["new_id"]))


def delete_held_id(tx: Transaction, old_id: str) -> bool:
    """Remove the record of the importer setting `old_id` aside. Return whether one was removed."""
    row = tx.fetch_one("DELETE FROM datasets.held_id WHERE old_id = %s RETURNING old_id", (old_id,))
    return row is not None


_LIVE_HOLD = (
    "EXISTS (SELECT 1 FROM datasets.hold h WHERE h.version_id = v.id AND h.released_at IS NULL)"
)


def kept_calculations(tx: Transaction) -> list[str]:
    """The ids of the calculations that something kept is fixed to, by a live `hold` row or a
    citation. Those whose last try (`stored_facts.CheckFacts`, `TriedFacts`), or whose build where
    there was none, is oldest come first. A withdrawn or expired one is left out. What lies under
    one can ask for it to be stated again, so the caller judges each
    (`staleness.restating_reason`)."""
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
    """Make locked, available versions permanent and return their newly cited bytes."""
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
    """Set the version's `kept_at` to now, keeping an earlier instant, clear its
    `delete_marked_at`, since its pinned objects are wanted again, and, while the version has a
    live `hold` row, clear its `expires_at` and `released_at`. Return whether the version
    exists. The caller locks the version row first (`lock_version`), so the `hold` check reads
    after every release that committed before the lock.

    `kept_at` says every file a read needs is in the pinned bucket and no delete of the
    version's pinned prefix has started since. The caller sets it only after it verified or
    wrote each file while a live `hold` row of the version stood, which no delete passes
    (`_DELETABLE`), and the delete clears it in a transaction that commits before its first
    object delete (`unkeep_for_delete`)."""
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
    """When a kept version has no live `hold` row, set its `released_at` to now, its `expires_at`
    `lifetime` later unless it is cited, and its dataset's `last_used_at` to now. Return
    whether it did. A version never kept, or with a live `hold` row, stays as it was. The caller
    locks the version row first (`lock_version`)."""
    return end_keeps(tx, [version_id], lifetime=lifetime)


def end_keeps(tx: Transaction, version_ids: Sequence[str], *, lifetime: timedelta) -> bool:
    """Start the expiry that follows the last `hold` row, on versions already locked in id order."""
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
    """End every live `hold` row on a version with no `kept_at`, refunding each one's charge
    (`_end_holds`), and return how many. A kept version's `hold` rows stay. The caller locks
    the version row first (`lock_version`)."""
    return _end_holds(tx, "h.version_id = %s AND v.kept_at IS NULL", (version_id,))


def unkept_versions(tx: Transaction, *, older_than: timedelta, limit: int) -> list[str]:
    """Up to `limit` versions with no `kept_at` and no withdrawal that have a live `hold` row placed
    more than `older_than` ago, the oldest such `hold` row first. Every such row's files are
    working objects, so `recover` finishes the keep or ends its `hold` rows. A row past its
    `expires_at` is listed like any other, so a keep that started before the row expired is
    finished or ended."""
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
    """Set the dataset's `last_used_at` to now when it is at least `throttle` old, in one
    conditional statement, so a dataset used many times within `throttle` is written once.
    Return whether it did. A dataset with no row stays without one."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_dataset SET last_used_at = now() "
        "WHERE dataset_id = %s AND last_used_at <= now() - %s::interval RETURNING dataset_id",
        (dataset_id, throttle),
    )
    return row is not None


# The version `v` has a `withdrawal` row of its `cv_`.
_WITHDRAWN = withdrawn_condition("v.id")

# `admin backfill-cited-frames` writes `live_share` for the v1 frame a live share slot shows.
LIVE_SHARE_REFERENCE_KIND = "live_share"

# A version kept from a frame v1 pinned, as `v`, whose old pair's canonical frame a live v1
# reference still names: a `pinned_version_map` row maps a v1 pair to the version, and a live
# `artifact_reference` row of that pair has the digest the pair links under the canonical frame
# rendering. v1 still serves the pair, so the v2 version stays kept. A `live_share` row keeps the
# v1 frame alone: the slot's own `hold` row keeps the v2 version, and nothing ends the row.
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
    """Set `delete_marked_at` to now on up to `limit` versions whose pinned objects nothing
    keeps: kept once, past `expires_at`, with no live `hold`, no mark, no withdrawal and no live
    v1 reference to the canonical frame of a pair the pinned map maps to them (`_V1_REFERENCED`),
    the earliest expiry first. Return their ids. A cited version has no `expires_at`, so it is
    never marked, and takedown writes tombstones over a withdrawn version's objects
    (`takedown.reconcile_withdrawn`). Rows another
    transaction has locked are left for the next run.

    The rows are locked `FOR UPDATE`, which conflicts with the `KEY SHARE` lock a `hold`
    insert's foreign key takes on its version. A `hold` row being inserted while the mark runs is
    one this statement's snapshot cannot see, so the mark skips that version, and a `hold` row
    inserted after the mark waits for it to commit. `FOR NO KEY UPDATE` would mark a version
    that ends the run with a live `hold`."""
    rows = tx.fetch_all(
        "UPDATE datasets.v2_version SET delete_marked_at = now() WHERE id IN ("
        "SELECT v.id FROM datasets.v2_version v "
        "WHERE v.expires_at <= now() AND v.kept_at IS NOT NULL AND v.delete_marked_at IS NULL "
        f"AND NOT {_LIVE_HOLD} AND NOT {_WITHDRAWN} AND NOT {_V1_REFERENCED} "
        "ORDER BY v.expires_at, v.id LIMIT %s FOR UPDATE SKIP LOCKED) RETURNING id",
        (limit,),
    )
    return sorted(cast(str, row["id"]) for row in rows)


# A marked version whose pinned objects may go: marked at least the given interval ago, not
# cited, not withdrawn, with no live `hold` and no live v1 reference (`_V1_REFERENCED`). A keep
# clears the mark (`mark_kept`), so a keep placed after the mark wins, and a live `hold` keeps
# the prefix while a keep copies under it. The delete reads it twice under
# the version's row lock: before it clears `kept_at`, and again before its first object delete.
# A withdrawal voids a mark made before it: the pinned names of a withdrawn version have its
# tombstones, and a delete would let a create-only write still in flight land under the
# withdrawn `cv_`.
_DELETABLE = (
    f"v.delete_marked_at <= now() - %s::interval AND v.cited_at IS NULL AND NOT {_LIVE_HOLD} "
    f"AND NOT {_WITHDRAWN} AND NOT {_V1_REFERENCED}"
)


def deletable_marked(tx: Transaction, *, marked_before: timedelta, limit: int) -> list[str]:
    """Up to `limit` versions whose pinned objects may be deleted (`_DELETABLE`), marked at
    least `marked_before` ago, the oldest mark first."""
    rows = tx.fetch_all(
        f"SELECT v.id FROM datasets.v2_version v WHERE {_DELETABLE} "
        "ORDER BY v.delete_marked_at, v.id LIMIT %s",
        (marked_before, limit),
    )
    return [cast(str, row["id"]) for row in rows]


def lock_pinned_copy(tx: Transaction, version: Version, *, job_id: str, attempt: int) -> bool:
    """Start a copy only for the kept build and file attempt that requested it.
    A delete, a rebuild under the same id, or a new claim can win between the
    first check and the grant. Keep a KEY SHARE lock on the version alone during
    the copy so takedown can fail the job and tombstone its registered name.
    The caller fences the attempt and build again before recording the file."""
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
    """Take the same UPDATE lock as the marking pass. Leave a busy version marked
    for the next run, including one whose late file still has a KEY SHARE lock."""
    row = tx.fetch_one(
        "SELECT id FROM datasets.v2_version WHERE id = %s FOR UPDATE SKIP LOCKED",
        (version_id,),
    )
    return row is not None


def still_deletable(tx: Transaction, version_id: str, *, marked_before: timedelta) -> bool:
    """Whether the version's pinned objects may still be deleted (`_DELETABLE`). The caller
    locks the version row first (`lock_pinned_delete`), so a keep that committed before the lock has
    cleared the mark or placed a live `hold`, and one that comes later waits."""
    row = tx.fetch_one(
        f"SELECT 1 FROM datasets.v2_version v WHERE v.id = %s AND {_DELETABLE}",
        (version_id, marked_before),
    )
    return row is not None


def unkeep_for_delete(tx: Transaction, version_id: str) -> bool:
    """Clear the version's `kept_at` before the delete of its pinned objects starts, in a
    transaction of its own that commits first, so a delete that dies part way leaves an unkept
    marked row, which no read takes from the pinned bucket and the next run deletes, and never
    a kept row over missing objects. The mark stays. Return whether the version exists. The
    caller locks the version row first and reads `_DELETABLE` under the lock."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET kept_at = NULL WHERE id = %s RETURNING id",
        (version_id,),
    )
    return row is not None


def end_pinned(tx: Transaction, version_id: str) -> bool:
    """Record that the version's pinned objects are deleted: clear its `delete_marked_at`, so
    its row stays as an unkept version's does (`unkeep_for_delete` cleared its `kept_at`).
    Return whether the version exists. The caller locks the version row first."""
    row = tx.fetch_one(
        "UPDATE datasets.v2_version SET kept_at = NULL, delete_marked_at = NULL "
        "WHERE id = %s RETURNING id",
        (version_id,),
    )
    return row is not None


# A stored derived definition whose dataset row stands names the dataset `d` or one of its
# versions among its `inputs`: a dataset id, or a fixed input `{"dataset", "version"}`. The
# registry stores each canonical definition under `identity` in `spec_definition`.
_INPUT_OF_LIVE_DERIVE = (
    "EXISTS (SELECT 1 FROM datasets.v2_dataset u "
    "JOIN datasets.spec_definition s ON s.spec_id = u.dataset_id "
    "CROSS JOIN LATERAL jsonb_each(s.definition -> 'identity' -> 'inputs') AS i(name, value) "
    "WHERE i.value = to_jsonb(d.dataset_id) OR i.value ->> 'dataset' = d.dataset_id "
    "OR i.value ->> 'version' IN "
    "(SELECT v.id FROM datasets.v2_version v WHERE v.dataset_id = d.dataset_id))"
)

# A dataset whose definition may be deleted, with the dataset row as `d`: unused for the
# given interval, with no version that keeps it, no id map row naming it, no
# `pinned_version_map` row naming it as a legacy reference's dataset (a reference resolves
# only with its dataset), no unexpired definition row in the memo (an answer named it), no v2
# job row and no live derived definition taking it as an input (`_INPUT_OF_LIVE_DERIVE`). A
# version keeps it while it is kept, cited, marked (its pinned objects are not deleted yet),
# withdrawn or has a `hold`. A withdrawn one stays because its row alone says what it was made of,
# by which a repeat of the takedown finds what is made from it (`takedown.take_down`).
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
    """Up to `limit` datasets whose definition may be deleted (`_DEFINITION_UNUSED`), unused for
    `unused_for`, a Postgres interval, the longest unused first."""
    rows = tx.fetch_all(
        f"SELECT d.dataset_id FROM datasets.v2_dataset d WHERE {_definition_unused(tx)} "
        "ORDER BY d.last_used_at, d.dataset_id LIMIT %s",
        (unused_for, limit),
    )
    return [cast(str, row["dataset_id"]) for row in rows]


def delete_definition(tx: Transaction, dataset_id: str, *, unused_for: str) -> int | None:
    """Delete the dataset row and its version rows, with their `hold` and `version_source`
    rows, when the definition may still be deleted (`_DEFINITION_UNUSED`). Return how many
    version rows went, or `None` when it stays. The registry row stays.

    The version rows are locked before the dataset row, the order a keep, a release and
    takedown take, so a keep that commits first is found and one that comes later does not find a
    row."""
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
