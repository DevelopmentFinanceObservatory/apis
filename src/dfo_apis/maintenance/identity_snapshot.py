"""`datasets-maintenance admin collect-identity-references --ai-bucket BUCKET --out PATH`: write
the apis part of an identity snapshot (`identity_parts`).

The part lists each version 1 `spec_` id and each `ops_` id the Datasets and Presentation
databases and `ai`'s frame bucket store. The run writes to no database, and to a bucket only when
`--out` names a `gs://` object.

Each database is read in one read-only repeatable-read transaction whose statements time out
before the connection's socket does (`_snapshot`). A list is read through a cursor
`FETCH_ROWS` rows at a time, so memory does not grow with it. Presentation is read first and
Datasets second, so a definition registered while Presentation is read is still found. The
bucket is read last, since no transaction covers it.

The database replaces every id and version outside its grammar with null before a row leaves it
(`_listed_sql`), so text under a `spec_id` key that is no id is never read. Three kinds of
statement run for a source: its rows, its count, and for a JSON column the ids in its text
(`TextColumn`). The count of a JSON column counts the `"spec_id": "` members of its text, where
the rows come from a path query, so a reference one of them misses shows as a difference.

`UNREAD` states why every other table of the two databases adds no reference.
`datasets.memo` is read for its definition rows alone. Its other kinds are cached answers and
model replies, which expire after 168 hours.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, TextIO, cast

from dfo_apis.maintenance.identity_parts import (
    Header,
    IdentityV2Line,
    ReferenceLine,
    TextIds,
    Trailer,
    encode,
    options_of,
)
from dfo_apis.maintenance.references import references_out, storage_client, upload_references
from dfo_apis.stores.artifacts.named import GcsNamedObjects, ObjectMissing
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.description.records.stored import CONTENT_VERSION_PATTERN, VERSION_ID_PATTERN
from dfo_data_tools.platform.publication.jobs import emit

FETCH_ROWS = 2_000
"""The rows one `FETCH` of a cursor reads."""

BUCKET_READS = 16
"""The bucket objects read at a time."""

_ID_IN_TEXT = r"\y(spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})\y"

_NAMED = """'"spec_id": "'"""
"""The text of a `spec_id` member with a string value, as Postgres prints a `jsonb`. A quoted
copy inside a string value is printed with its quotes escaped, so it does not match."""


@dataclass(frozen=True)
class TableSource:
    """A source read from tables. `rows` selects `spec_id`, `content_version`, `rendering` and
    `definition`, one row per reference, and `count` counts them as `n` by another route."""

    name: str
    rows: str
    count: str


@dataclass(frozen=True)
class TextColumn:
    """A column whose text is searched for ids, to find one no reference of the part names."""

    table: str
    column: str

    @property
    def name(self) -> str:
        return f"{self.table}.{self.column}"


def _row(spec_id: str, version: str = "NULL::text", rendering: str = "NULL::jsonb") -> str:
    return (
        f"SELECT {spec_id} AS spec_id, {version} AS content_version, "
        f"{rendering} AS rendering, NULL::jsonb AS definition "
    )


def _objects(document: str, origin: str) -> str:
    """One row per object, at any depth of the `jsonb` expression `document` over `origin`, whose
    `spec_id` member is a string. Strict mode visits each object once."""
    return (
        _row("o ->> 'spec_id'", "o ->> 'content_version'") + f"FROM {origin}, LATERAL "
        f"jsonb_path_query({document}, 'strict $.** ? (@.spec_id.type() == \"string\")') AS o"
    )


def _named(document: str) -> str:
    """How many `spec_id` members with a string value the text of `document` has."""
    return f"(SELECT count(*) FROM regexp_matches(({document})::text, {_NAMED}, 'g'))"


def _json_count(origin: str, *documents: str) -> str:
    total = " + ".join(f"coalesce({_named(document)}, 0)" for document in documents)
    return f"SELECT coalesce(sum({total}), 0) AS n FROM {origin}"


_ROOTS = (
    "jsonb_array_elements(CASE WHEN jsonb_typeof(r.recipe -> 'roots') = 'array' "
    "THEN r.recipe -> 'roots' ELSE '[]' END) AS root"
)

DATASETS_SOURCES = (
    TableSource(
        "spec_registry",
        _row("spec_id") + "FROM datasets.spec_registry WHERE identity_version <> '2'",
        "SELECT count(*) AS n FROM datasets.spec_registry WHERE identity_version <> '2'",
    ),
    TableSource(
        "spec_definition",
        "SELECT DISTINCT ON (d.spec_id) d.spec_id, NULL::text AS content_version, "
        "NULL::jsonb AS rendering, d.definition -> 'identity' AS definition "
        "FROM datasets.spec_definition d JOIN datasets.spec_registry r USING (spec_id) "
        "WHERE r.identity_version <> '2' ORDER BY d.spec_id, d.schema_version DESC",
        "SELECT count(*) AS n FROM datasets.spec_registry r WHERE identity_version <> '2' "
        "AND EXISTS (SELECT 1 FROM datasets.spec_definition d WHERE d.spec_id = r.spec_id)",
    ),
    # An answer names a dataset before anything registers it, so this row can hold the only
    # definition of an id a conversation stores.
    TableSource(
        "definition_row",
        "SELECT m.key_hash AS spec_id, NULL::text AS content_version, NULL::jsonb AS rendering, "
        "m.body -> 'definition' AS definition FROM (SELECT key_hash, CASE WHEN kind = "
        "'definition' THEN convert_from(payload, 'UTF8')::jsonb END AS body FROM datasets.memo) m "
        "WHERE m.body ->> 'identity_version' <> '2'",
        "SELECT (SELECT count(*) FROM datasets.memo WHERE kind = 'definition') - (SELECT count(*) "
        "FROM (SELECT CASE WHEN kind = 'definition' THEN convert_from(payload, 'UTF8')::jsonb END "
        "AS body FROM datasets.memo) m WHERE m.body ->> 'identity_version' = '2') AS n",
    ),
    TableSource(
        "version_records",
        _row("subject_id", "content_version") + "FROM datasets.version_record",
        "SELECT count(*) AS n FROM datasets.version_record",
    ),
    # A reference to a rendering names it by `frame_version`, so that is the pair's version.
    TableSource(
        "rendering_name",
        _row("spec_id", "frame_version", "rendering") + "FROM datasets.rendering_name",
        "SELECT count(*) AS n FROM datasets.rendering_name",
    ),
    TableSource(
        "spec_alias",
        _row("posted_spec_id")
        + "FROM datasets.spec_alias UNION ALL "
        + _row("served_spec_id")
        + "FROM datasets.spec_alias",
        "SELECT 2 * count(*) AS n FROM datasets.spec_alias",
    ),
    # A recipe's root names its dataset beside the rendering options it was read with.
    TableSource(
        "frame_recipe",
        _row(
            "root -> 'dataset' ->> 'spec_id'",
            "root -> 'dataset' ->> 'content_version'",
            "root -> 'options'",
        )
        + f"FROM datasets.frame_recipe r, LATERAL {_ROOTS} "
        + "WHERE jsonb_typeof(root -> 'dataset' -> 'spec_id') = 'string' UNION ALL "
        + _objects("root - 'dataset'", f"datasets.frame_recipe r, LATERAL {_ROOTS}")
        + " UNION ALL "
        + _objects("r.recipe - 'roots'", "datasets.frame_recipe r"),
        _json_count("datasets.frame_recipe r", "r.recipe"),
    ),
    TableSource(
        "identity_quarantine",
        _row("subject_id") + "FROM datasets.identity_quarantine",
        "SELECT count(*) AS n FROM datasets.identity_quarantine",
    ),
)

ABSENT = MappingProxyType(
    {
        "collection_member": "0021_drop_collections.sql drops datasets.collection_member",
        "collection_registry": "0021_drop_collections.sql drops datasets.collection_registry",
    }
)
"""The Datasets sources whose table a migration dropped, by the evidence. A table found in the
database after all fails the run (`_check_absent`)."""

_FRAME_TABLES = (
    ("share_slot", "NULL::jsonb"),
    ("share_slot_check", "NULL::jsonb"),
    ("served_frame", "rendering"),
    ("v2_page_item", "NULL::jsonb"),
)
"""Every Presentation table with a `frame_spec_id` column, and its rendering."""

PRESENTATION_SOURCES = (
    TableSource(
        "frame_spec_id",
        " UNION ALL ".join(
            _row("frame_spec_id", "frame_content_version", rendering)
            + f"FROM presentation.{table} WHERE frame_spec_id IS NOT NULL"
            for table, rendering in _FRAME_TABLES
        ),
        "SELECT "
        + " + ".join(
            f"(SELECT count(frame_spec_id) FROM presentation.{table})" for table, _ in _FRAME_TABLES
        )
        + " AS n",
    ),
    TableSource(
        "component_revision",
        _row(
            "stored_intent -> 'frame_ref' ->> 'spec_id'",
            "stored_intent -> 'frame_ref' ->> 'content_version'",
            "frame_rendering",
        )
        + "FROM presentation.component_revision "
        + "WHERE jsonb_typeof(stored_intent -> 'frame_ref' -> 'spec_id') = 'string' UNION ALL "
        + _objects("c.stored_intent - 'frame_ref'", "presentation.component_revision c")
        + " UNION ALL "
        + _objects("c.resolved_payload", "presentation.component_revision c"),
        _json_count("presentation.component_revision", "stored_intent", "resolved_payload"),
    ),
    TableSource(
        "presentation_share.payload",
        _objects("s.payload", "presentation.share s"),
        _json_count("presentation.share", "payload"),
    ),
)

DATASETS_TEXT = (
    TextColumn("datasets.version_record", "immutable_body"),
    TextColumn("datasets.frame_recipe", "recipe"),
    TextColumn("datasets.frame_recipe_preimage", "recipe"),
    TextColumn("datasets.description_record", "record"),
    TextColumn("datasets.analysis_answer", "body"),
    TextColumn("datasets.export", "body"),
)
PRESENTATION_TEXT = (
    TextColumn("presentation.component_revision", "stored_intent"),
    TextColumn("presentation.component_revision", "resolved_payload"),
    TextColumn("presentation.share", "payload"),
    TextColumn("presentation.v2_component", "source_dataset"),
    TextColumn("presentation.v2_component", "fallback"),
    TextColumn("presentation.v2_component", "history"),
    TextColumn("presentation.v2_component_revision", "editing_state"),
)

_VERSION_KEY = "its subject is a foreign key to datasets.version_record, which is read"
_V2 = "it names identity version 2 datasets and versions alone"
_NO_ID = "it holds no dataset id"
_REDIRECT = "an earlier load wrote it from a snapshot's references"
_VERSION_CACHE = "it caches facts under the pair of a datasets.version_record row"
_COMPONENT = "it names components and shares, whose own rows are read"
UNREAD: Mapping[str, str] = MappingProxyType(
    {
        "datasets.artifact_inventory": _NO_ID,
        "datasets.artifact_location": _NO_ID,
        "datasets.artifact_reference": _VERSION_KEY,
        "datasets.caller_allowance": _NO_ID,
        "datasets.component_hold": _V2,
        "datasets.component_live_subscription": _V2,
        "datasets.component_settlement": _V2,
        "datasets.copy_claim": _NO_ID,
        "datasets.daily_count": _NO_ID,
        "datasets.dataset_store_schema_migrations": _NO_ID,
        "datasets.file_read": _VERSION_CACHE,
        "datasets.frame_run_warning": _VERSION_KEY,
        "datasets.head_source": _V2,
        "datasets.held_id": _REDIRECT,
        "datasets.hold": _V2,
        "datasets.id_map": _REDIRECT,
        "datasets.materialisation": _VERSION_KEY,
        "datasets.move_facts": _VERSION_CACHE,
        "datasets.operation": "a finished build's row is deleted after its retention, and its version row is read",
        "datasets.ops_proof": _V2,
        "datasets.permanent_bytes": _NO_ID,
        "datasets.pinned_version_map": _REDIRECT,
        "datasets.subject_head": _VERSION_KEY,
        "datasets.v2_dataset": _V2,
        "datasets.v2_version": _V2,
        "datasets.version_artifact": _VERSION_KEY,
        "datasets.version_artifact_head": _VERSION_KEY,
        "datasets.version_revocation": _VERSION_KEY,
        "datasets.version_source": _V2,
        "datasets.version_stat_vars": _VERSION_KEY,
        "datasets.version_sum_refusal": _VERSION_KEY,
        "datasets.version_write": _V2,
        "datasets.withdrawal": _V2,
        "datasets.withdrawal_purge": _V2,
        "presentation.component": _COMPONENT,
        "presentation.component_mapping_cursor": _NO_ID,
        "presentation.component_subject": _NO_ID,
        "presentation.component_withdrawal": _COMPONENT,
        "presentation.component_write": "a settled write is deleted after its retention, and its revision is read",
        "presentation.composition": _COMPONENT,
        "presentation.composition_revision": _COMPONENT,
        "presentation.presentation_store_schema_migrations": _NO_ID,
        "presentation.share_revision": _COMPONENT,
        "presentation.v2_component_map": _COMPONENT,
        "presentation.v2_component_version": _V2,
    }
)
"""Why each table that no source and no text column reads adds no reference. The live test
compares the three lists with the tables of a migrated database, so a migration that adds a
table fails it until the table is placed."""


class RecordObjects(Protocol):
    """The bucket reads the mint and anchor records need (`GcsNamedObjects`)."""

    def names(self, prefix: str) -> list[str]: ...

    def read(self, object_name: str) -> bytes: ...


@dataclass
class _Collected:
    """What the run has written so far, for its trailer."""

    out: TextIO
    counts: dict[str, int] = field(default_factory=dict)
    other_ids: Counter[str] = field(default_factory=Counter)
    written: Counter[str] = field(default_factory=Counter)
    named: set[str] = field(default_factory=set)
    identity_v2: set[str] = field(default_factory=set)
    found: dict[str, set[str]] = field(default_factory=dict)
    read_at: dict[str, tuple[datetime, datetime]] = field(default_factory=dict)

    def note(
        self,
        source: str,
        spec_id: object,
        content_version: object,
        *,
        rendering: Mapping[str, object] | None = None,
        definition: dict[str, Any] | None = None,
    ) -> None:
        """Write one reference, or count a row whose id is outside the grammar."""
        if spec_id is None:
            self.other_ids[source] += 1
            return
        line = ReferenceLine(
            key=secrets.token_hex(16),
            source=source,
            spec_id=cast(str, spec_id),
            content_version=cast("str | None", content_version),
            definition=definition,
            options=options_of(rendering),
        )
        self.out.write(encode(line))
        self.written[source] += 1
        self.named.add(line.spec_id)

    def note_v2(self, spec_id: str) -> None:
        self.out.write(encode(IdentityV2Line(identity_v2=spec_id)))
        self.identity_v2.add(spec_id)

    @contextmanager
    def timed(self, store: str) -> Generator[None]:
        started = datetime.now(UTC)
        yield
        self.read_at[store] = (started, datetime.now(UTC))

    def trailer(self) -> Trailer:
        accounted = self.named | self.identity_v2
        return Trailer(
            counts=self.counts,
            other_ids=dict(self.other_ids),
            absent=dict(ABSENT),
            identity_v2=len(self.identity_v2),
            text_ids={
                column: TextIds(found=len(ids), unextracted=tuple(sorted(ids - accounted)))
                for column, ids in self.found.items()
            },
            read_at=self.read_at,
        )


def _listed_sql(rows: str) -> str:
    """`rows` with each id and version outside its grammar replaced by null in the database."""
    return (
        f"SELECT CASE WHEN q.spec_id ~ '{VERSION_ID_PATTERN}' THEN q.spec_id END AS spec_id, "
        f"CASE WHEN q.content_version ~ '{CONTENT_VERSION_PATTERN}' THEN q.content_version END "
        f"AS content_version, q.rendering, q.definition FROM ({rows}) q"
    )


def _text_sql(column: TextColumn) -> str:
    return (
        f"SELECT m[1] AS id FROM {column.table} t, "
        f"LATERAL regexp_matches(t.{column.column}::text, '{_ID_IN_TEXT}', 'g') AS m"
    )


_IDENTITY_V2_SQL = (
    "SELECT spec_id AS id FROM datasets.spec_registry WHERE identity_version = '2' "
    "UNION SELECT m.key_hash FROM (SELECT key_hash, CASE WHEN kind = 'definition' "
    "THEN convert_from(payload, 'UTF8')::jsonb END AS body FROM datasets.memo) m "
    "WHERE m.body ->> 'identity_version' = '2'"
)


@contextmanager
def _snapshot(store: DatasetStore) -> Generator[Transaction]:
    """A read-only repeatable-read transaction of `store`. Each statement times out after five
    sixths of the socket's bound, so the database ends a slow one before the client gives up on
    the connection. `DATASET_STORE_CONNECT_TIMEOUT` raises the bound of the Datasets store."""
    timeout_ms = int(store.bounds.connect * 1000 * 5 / 6)
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        tx.execute(f"SET LOCAL statement_timeout = '{timeout_ms}ms'")
        yield tx


def _stream(tx: Transaction, sql: str) -> Iterator[Mapping[str, object]]:
    """The rows of `sql`, `FETCH_ROWS` at a time."""
    tx.execute(f"DECLARE identity_rows NO SCROLL CURSOR FOR {sql}")
    while rows := tx.fetch_all(f"FETCH {FETCH_ROWS} FROM identity_rows"):
        yield from rows
    tx.execute("CLOSE identity_rows")


def _collect_tables(
    tx: Transaction,
    collected: _Collected,
    *,
    sources: Sequence[TableSource],
    texts: Sequence[TextColumn],
) -> None:
    for source in sources:
        for row in _stream(tx, _listed_sql(source.rows)):
            collected.note(
                source.name,
                row["spec_id"],
                row["content_version"],
                rendering=_rendering_options(row["rendering"]),
                definition=cast("dict[str, Any] | None", row["definition"]),
            )
        counted = tx.fetch_one(source.count)
        assert counted is not None, "a count returns one row"
        collected.counts[source.name] = int(cast(int, counted["n"]))
    for column in texts:
        collected.found[column.name] = {
            cast(str, row["id"]) for row in _stream(tx, _text_sql(column))
        }


def _rendering_options(rendering: object) -> Mapping[str, object] | None:
    """The mint options of a stored `rendering`. A card revision and a served frame store the
    record `recorded_rendering.StoredRendering.to_record` writes, whose `minting` holds them. One
    recorded as plain names the plain frame, whatever else shares its version."""
    if not isinstance(rendering, Mapping):
        return None
    if "minting" not in rendering:
        return cast("Mapping[str, object]", rendering)
    if rendering.get("plain", rendering.get("ambiguous")):
        return None
    return cast("Mapping[str, object] | None", rendering["minting"])


def _check_absent(tx: Transaction) -> None:
    for source in ABSENT:
        if tx.fetch_one(f"SELECT 1 AS n WHERE to_regclass('datasets.{source}') IS NOT NULL"):
            raise ValueError(f"datasets.{source} exists, so its references must be read")


def collect_databases(
    collected: _Collected, *, datasets: DatasetStore, presentation: DatasetStore
) -> None:
    """Read both databases, each in one snapshot, Presentation first."""
    with collected.timed("presentation"), _snapshot(presentation) as tx:
        _collect_tables(tx, collected, sources=PRESENTATION_SOURCES, texts=PRESENTATION_TEXT)
    with collected.timed("datasets"), _snapshot(datasets) as tx:
        _check_absent(tx)
        for row in _stream(tx, _IDENTITY_V2_SQL):
            collected.note_v2(cast(str, row["id"]))
        _collect_tables(tx, collected, sources=DATASETS_SOURCES, texts=DATASETS_TEXT)
        collected.counts.update(dict.fromkeys(ABSENT, 0))


_VERSION_ID = re.compile(VERSION_ID_PATTERN)
_CONTENT_VERSION = re.compile(CONTENT_VERSION_PATTERN)
_NAMED_IN_RECORD = re.compile(rb'"spec_id"\s*:\s*"')


def _in_grammar(value: object, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _pairs(value: object) -> Iterator[Mapping[str, object]]:
    """Each object, at any depth of `value`, whose `spec_id` member is a string."""
    if isinstance(value, Mapping):
        if isinstance(value.get("spec_id"), str):
            yield cast("Mapping[str, object]", value)
        for member in value.values():
            yield from _pairs(member)
    elif isinstance(value, list):
        for member in value:
            yield from _pairs(member)


def collect_records(collected: _Collected, objects: RecordObjects) -> None:
    """Read `ai`'s mint records (`mints/<layout>/<spec_id>/<content_version>.json`) and anchor
    records (`anchors/<layout>/<key>.json`), of every layout version the bucket has.

    A mint record is one reference: the dataset pair it was minted from, with its options. An
    anchor record is one reference per root and per population. The count of mint records is of
    the objects listed, and that of anchors is of the `spec_id` members in the bytes read. An
    object the bucket's lifecycle rule deletes between the listing and its read is in neither.

    Raises:
        ValueError: An object is not a record of its kind. The message names the object.
    """
    with collected.timed("ai_bucket"), ThreadPoolExecutor(BUCKET_READS) as reads:
        for source, prefix in (("mint_records", "mints/"), ("anchors", "anchors/")):
            count = 0
            names = objects.names(prefix)
            for name, data in zip(
                names, reads.map(lambda name: _read(objects, name), names), strict=True
            ):
                if data is None:
                    continue
                record = _record(name, data)
                if source == "mint_records":
                    count += 1
                    dataset = record.get("dataset")
                    options = record.get("options")
                    if not isinstance(dataset, Mapping) or not isinstance(options, Mapping):
                        raise ValueError(f"{name} is no mint record")
                    found: Iterable[Mapping[str, object]] = (dataset,)
                else:
                    count += len(_NAMED_IN_RECORD.findall(data))
                    options = None
                    found = _pairs(record)
                for pair in found:
                    collected.note(
                        source,
                        _in_grammar(pair.get("spec_id"), _VERSION_ID),
                        _in_grammar(pair.get("content_version"), _CONTENT_VERSION),
                        rendering=options,
                    )
            collected.counts[source] = count


def _read(objects: RecordObjects, name: str) -> bytes | None:
    try:
        return objects.read(name)
    except ObjectMissing:
        return None


def _record(name: str, data: bytes) -> dict[str, Any]:
    try:
        record = json.loads(data)
    except ValueError:
        raise ValueError(f"{name} is not JSON") from None
    if not isinstance(record, dict):
        raise ValueError(f"{name} is not a JSON object")
    return record


def collect_part(
    out: TextIO,
    *,
    release: str,
    datasets: DatasetStore,
    presentation: DatasetStore,
    objects: RecordObjects,
) -> Trailer:
    """Write the apis part to `out` and return its trailer. `release` is the graph release of the
    cutover taxonomy.

    Raises:
        ValueError: A source's count differs from its rows, a dropped table exists, or a bucket
            object is no record. The part has no trailer then.
    """
    out.write(encode(Header(store="apis", release=release, started_at=datetime.now(UTC))))
    collected = _Collected(out)
    collect_databases(collected, datasets=datasets, presentation=presentation)
    collect_records(collected, objects)
    differing = {
        source: {"counted": count, "read": read}
        for source, count in collected.counts.items()
        if (read := collected.written[source] + collected.other_ids[source]) != count
    }
    if differing:
        raise ValueError(f"rows read differ from the counts: {differing}")
    trailer = collected.trailer()
    out.write(encode(trailer))
    return trailer


def collect_identity_references_command(*, ai_bucket: str, out: str) -> int:
    """Write the part to the new local file or new `gs://` object `out`. The part is written to a
    scratch file first, so a failed run leaves nothing at `out`. It writes one
    `datasets_identity_references_collected` line with the counts, a `WARNING` when a column's
    text holds an id no line names, and exits 0. Any failure exits 1 with one
    `datasets_maintenance_failed` line."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider

    try:
        target = references_out(out)
        if isinstance(target, Path) and target.exists():
            raise FileExistsError(f"{target} exists; name a new file")
        release = runtime_rules().baseline.release
        if release is None:
            raise ValueError("the packaged cutover taxonomy names no release")
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "part"
            datasets = LiveDatasetStore(connections=shared_pool())
            stack.callback(close_shared_pool)
            presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
            stack.callback(presentation_provider.close_shared_pool)
            client = storage_client()
            stack.callback(client.close)
            with scratch.open("x", encoding="utf-8") as lines:
                trailer = collect_part(
                    lines,
                    release=release,
                    datasets=datasets,
                    presentation=presentation,
                    objects=GcsNamedObjects(client=client, bucket=ai_bucket),
                )
            if isinstance(target, Path):
                with scratch.open("rb") as part, target.open("xb") as file:
                    try:
                        shutil.copyfileobj(part, file)
                    except BaseException:
                        target.unlink()
                        raise
            else:
                upload_references(target, scratch)
    except Exception as exc:
        emit(
            "datasets_maintenance_failed",
            sys.stderr,
            severity="ERROR",
            task="collect-identity-references",
            error=str(exc),
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(),
        )
        return 1
    unextracted = {
        column: len(ids.unextracted) for column, ids in trailer.text_ids.items() if ids.unextracted
    }
    emit(
        "datasets_identity_references_collected",
        sys.stderr,
        severity="WARNING" if unextracted else "INFO",
        release=release,
        counts=trailer.counts,
        other_ids=trailer.other_ids,
        identity_v2=trailer.identity_v2,
        unextracted=unextracted,
    )
    return 0


__all__ = [
    "ABSENT",
    "DATASETS_SOURCES",
    "DATASETS_TEXT",
    "PRESENTATION_SOURCES",
    "PRESENTATION_TEXT",
    "UNREAD",
    "RecordObjects",
    "TableSource",
    "TextColumn",
    "collect_databases",
    "collect_identity_references_command",
    "collect_part",
    "collect_records",
]
