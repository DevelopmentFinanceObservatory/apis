"""`datasets-maintenance admin collect-identity-references --ai-bucket BUCKET --out PATH`: write
the apis part of an identity snapshot (`identity_parts`).

The part lists each version 1 `spec_` id and each `ops_` id the Datasets and Presentation
databases and `ai`'s frame bucket store. The run writes to no database, and to a bucket only when
`--out` names a `gs://` object.

Each database is read in one read-only repeatable-read transaction whose statements time out
before the connection's socket does (`_snapshot`). A list is read through a cursor, `FETCH_ROWS`
or `SEARCH_ROWS` rows a statement, so neither memory nor a statement's time grows with it. Presentation is read
first and Datasets second, so a definition registered while Presentation is read is still found.
The bucket is read last, since no transaction covers it.

The database replaces every id and version outside its grammar with null before a row leaves it
(`_listed_sql`), so text under a `spec_id` key that is no id is never read. A second statement
counts each source. The count of a JSON column counts the `"spec_id": "` members of its text,
where the rows come from a path query, so a reference one of them misses shows as a difference.

The run accounts for every column of both databases (`_treatments`). It lists them from the
database's catalogue, and each one is read by a source (`TableSource.columns`), named in `UNREAD`
with a reason, or of a type that cannot hold an id. Any other column stops the run, and so does a
table outside the `datasets` and `presentation` schemas. Every read and unread column is then
searched whole for ids and versions, inside the database, which returns those alone (`search_sql`).
The run leaves out only a column of `identity_parts.UNGRANTED` that its role has no grant on. The ids of
cached answers are counted apart (`identity_parts.CACHED_COLUMNS`).

Every table of `identity_parts.EXPECTED_TABLES` must exist. A database that serves version 1 alone
lacks those that the migrations numbered from 1000 create. The run goes on without a table only when
the store's own record of applied migrations stops before the file that creates it, and the part
states the table and the file. The role then needs `SELECT` on that record (`_MIGRATIONS_TABLES`).
Any other missing table stops the run, which names it. The part names a table that is there and in
no migration (`unlisted`).
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, TextIO, cast

from dfo_apis.datasets.frames.frame_name import complete_rendering, frame_version_for
from dfo_apis.datasets.render.recorded_rendering import ordered_mintings, recorded_mintings
from dfo_apis.maintenance.identity_parts import (
    CACHED_COLUMNS,
    CAN_BE_ABSENT,
    COLLECTION_ID_PATTERN,
    CREATED_BY,
    DROPPED_BY,
    EXPECTED_TABLES,
    FRAME_OBJECTS,
    IN_TEXT,
    UNGRANTED,
    CachedIds,
    Column,
    Header,
    IdentityV2Line,
    Objects,
    ReferenceLine,
    Rendered,
    RenderedLine,
    TextIds,
    Trailer,
    UnnamedFrames,
    cannot_hold_id,
    encode,
    options_of,
    split_match,
)
from dfo_apis.maintenance.references import references_out, storage_client, upload_references
from dfo_apis.stores.artifacts.named import GcsNamedObjects, ObjectMissing
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.description.records.stored import CONTENT_VERSION_PATTERN, VERSION_ID_PATTERN
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

FETCH_ROWS = 200
"""The rows one `FETCH` of a cursor reads."""

SEARCH_ROWS = 20
"""The rows one `FETCH` searches as text. Postgres takes about 70 microseconds for each id it
finds with a version, so 20 rows with 8,000 of them each take some 12 seconds."""

BUCKET_READS = 16
"""The bucket objects read at a time."""

type Options = dict[str, Any] | None
"""The options a row states, empty for a plain rendering, or `None` when it does not say."""

_NAMED = """'"spec_id": "'"""
"""The text of a `spec_id` member with a string value, as Postgres prints a `jsonb`. A quoted
copy inside a string value is printed with its quotes escaped, so it does not match."""


class CollectionRefused(Exception):
    """The run stopped on a check. The message holds names, ids and counts alone."""


def _stated(rendering: Mapping[str, object]) -> Options:
    """The options a request states. One with none does not show that its pair is plain, since the
    pair can be a derived version."""
    return options_of(rendering) or None


def _recorded(record: Mapping[str, object]) -> Options:
    """The options of the record `recorded_rendering.StoredRendering.to_record` writes. One
    recorded as plain names the plain frame, whatever else shares its version."""
    if "minting" not in record:
        return None
    minting = record["minting"]
    if record.get("plain", record.get("ambiguous")) or minting is None:
        return {}
    return options_of(cast("Mapping[str, object]", minting)) or None


def _version(row: Mapping[str, object]) -> Options:
    """The options of a dataset version. A raw one is plain. A derived one is the first minting
    its files record, as the frame refresh reads it, or unknown when they record none."""
    if row["derived"] is not True:
        return {} if row["derived"] is False else None
    links = cast("list[Mapping[str, object]] | None", row.get("links")) or []
    mintings = ordered_mintings(recorded_mintings(links))
    if not mintings:
        return None
    groupby = mintings[0].groupby
    return options_of(
        {
            "groupby": groupby and groupby.model_dump(mode="json"),
            "without_party_totals": mintings[0].without_party_totals,
        }
    )


_MINTING = frozenset({"groupby", "without_party_totals"})
"""The options that derive a version from its base."""


def _over(own: dict[str, Any], version: Options) -> Options:
    """The options of a read of a dataset version: its `own` over those of the `version`. A read of
    `columns` alone can be of a grouped or cut version, so it is unknown when the version is."""
    if version is None:
        return own if own.keys() & _MINTING else None
    return {**version, **own}


def _file(own: dict[str, Any], version: Options) -> Options:
    """The options of a file linked under a `version`. A file records its whole minting, so one
    that states a grouping or a cut has its `own` options alone."""
    return own if own.keys() & _MINTING else _over(own, version)


def _name(row: Mapping[str, object]) -> Options:
    """The options of a named rendering. A file that records no option can be linked under a
    derived version, whose own pair it names."""
    return _file(options_of(cast("Mapping[str, object]", row["name"])), _version(row))


def _root(root: Mapping[str, object]) -> Options:
    """The options a recipe's root was read with (`_ROOT_READ`). Those of one marked
    `rendering_shared` can be another request's."""
    read = root["read"]
    if root["shared"] is True or not isinstance(read, Mapping):
        return None
    own = _stated(cast("Mapping[str, object]", read))
    return own and _over(own, _version(root))


def _roots(row: Mapping[str, object]) -> Options:
    """The options of a pair that names the recipe roots `row` lists: unknown when it names none,
    or two that were not read alike."""
    options = [
        _root(root) for root in cast("list[Mapping[str, object]] | None", row["roots"]) or ()
    ]
    return options[0] if options and all(other == options[0] for other in options) else None


@dataclass(frozen=True)
class TableSource:
    """A source read from tables. `rows` selects `spec_id`, `content_version`, `rendering` and
    `definition`, one row per reference. The rows of `count` have an `n` each, whose sum counts
    the references by another route. `columns` are the columns either reads, as `table.column`
    in the schema. `options` reads a row's `rendering` when it has one."""

    name: str
    rows: str
    count: str
    columns: tuple[str, ...]
    options: Callable[[Mapping[str, object]], Options] = _stated


def _row(spec_id: str, version: str = "NULL::text", rendering: str = "NULL::jsonb") -> str:
    return (
        f"SELECT {spec_id} AS spec_id, {version} AS content_version, "
        f"{rendering} AS rendering, NULL::jsonb AS definition "
    )


def _objects(document: str, origin: str, *, rendering: str = "NULL::jsonb") -> str:
    """One row per object `o`, at any depth of the `jsonb` expression `document` over `origin`,
    whose `spec_id` member is a string. Strict mode visits each object once."""
    return (
        _row("o ->> 'spec_id'", "o ->> 'content_version'", rendering) + f"FROM {origin}, LATERAL "
        f"jsonb_path_query({document}, 'strict $.** ? (@.spec_id.type() == \"string\")') AS o"
    )


def _named(document: str) -> str:
    """How many `spec_id` members with a string value the text of `document` has."""
    return f"(SELECT count(*) FROM regexp_matches(({document})::text, {_NAMED}, 'g'))"


def _json_count(origin: str, *documents: str) -> str:
    total = " + ".join(f"coalesce({_named(document)}, 0)" for document in documents)
    return f"SELECT {total} AS n FROM {origin}"


_DERIVED = """'derived', v.base_content_version IS NOT NULL, 'links',
CASE WHEN v.base_content_version IS NOT NULL THEN (SELECT jsonb_agg(a.rendering)
FROM datasets.version_artifact a
WHERE a.subject_id = v.subject_id AND a.content_version = v.content_version) END"""
"""Members of a JSON object for `_version`: whether the version `v` is derived, and what the files
of a derived one record."""


_ROOTS = (
    "jsonb_array_elements(CASE WHEN jsonb_typeof(r.recipe -> 'roots') = 'array' "
    "THEN r.recipe -> 'roots' ELSE '[]' END) AS root"
)
_ROOT_READ = (
    "jsonb_build_object('read', coalesce(root -> 'read_options', root -> 'options'), "
    "'shared', root -> 'rendering_shared') || "
    f"coalesce((SELECT jsonb_build_object({_DERIVED}) FROM datasets.version_record v "
    "WHERE v.subject_id = root -> 'dataset' ->> 'spec_id' "
    "AND v.content_version = root -> 'dataset' ->> 'content_version'), '{\"derived\": null}')"
)
"""What `_root` reads of a recipe's root: the options its frame was read with
(`root_options.read_options`), its mark, and the dataset version they were laid over."""

_NODE_ROOTS = (
    f"jsonb_build_object('roots', (SELECT jsonb_agg({_ROOT_READ}) FROM {_ROOTS} "
    "WHERE root -> 'frame' ->> 'spec_id' = o ->> 'spec_id' "
    "AND root -> 'frame' ->> 'content_version' = o ->> 'content_version'))"
)
"""The roots of a recipe that the pair `o` of its tree names by their frame, or null for none."""

DATASETS_SOURCES = (
    TableSource(
        "spec_registry",
        _row("spec_id") + "FROM datasets.spec_registry WHERE identity_version <> '2'",
        "SELECT count(*) AS n FROM datasets.spec_registry WHERE identity_version <> '2'",
        columns=("spec_registry.spec_id", "spec_registry.identity_version"),
    ),
    TableSource(
        "spec_definition",
        "SELECT r.spec_id, NULL::text AS content_version, NULL::jsonb AS rendering, "
        "d.definition -> 'identity' AS definition FROM datasets.spec_registry r, "
        "LATERAL (SELECT definition FROM datasets.spec_definition WHERE spec_id = r.spec_id "
        "ORDER BY schema_version DESC LIMIT 1) d WHERE r.identity_version <> '2'",
        "SELECT count(*) AS n FROM datasets.spec_registry r WHERE identity_version <> '2' "
        "AND EXISTS (SELECT 1 FROM datasets.spec_definition d WHERE d.spec_id = r.spec_id)",
        columns=("spec_definition.spec_id", "spec_definition.definition"),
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
        columns=("memo.key_hash", "memo.kind", "memo.payload"),
    ),
    TableSource(
        "version_records",
        _row("v.subject_id", "v.content_version", f"jsonb_build_object({_DERIVED})")
        + "FROM datasets.version_record v",
        "SELECT count(*) AS n FROM datasets.version_record",
        columns=(
            "version_record.subject_id",
            "version_record.content_version",
            "version_record.base_content_version",
            "version_artifact.subject_id",
            "version_artifact.content_version",
            "version_artifact.artifact_digest",
            "version_artifact.rendering",
        ),
        options=_version,
    ),
    # `/v2` builds datasets of both identity versions, so this table holds versions of both. Those
    # of version 1 are plain. Only a version 2 dataset is built from the versions in `inputs`.
    TableSource(
        "v2_version",
        _row("v.dataset_id", "v.id", "jsonb_build_object('derived', v.inputs <> '{}')")
        + "FROM datasets.v2_version v",
        "SELECT count(*) AS n FROM datasets.v2_version",
        columns=("v2_version.id", "v2_version.dataset_id", "v2_version.inputs"),
        options=_version,
    ),
    # A reference to a rendering names it by `frame_version`, so that is the pair's version.
    TableSource(
        "rendering_name",
        _row(
            "n.spec_id",
            "n.frame_version",
            "jsonb_build_object('name', n.rendering, 'dataset_version', CASE WHEN "
            f"n.content_version ~ '{CONTENT_VERSION_PATTERN}' THEN n.content_version END) || CASE WHEN v.subject_id IS NULL "
            f"THEN '{{\"derived\": null}}' ELSE jsonb_build_object({_DERIVED}) END",
        )
        + "FROM datasets.rendering_name n LEFT JOIN datasets.version_record v "
        + "ON v.subject_id = n.spec_id AND v.content_version = n.content_version",
        "SELECT count(*) AS n FROM datasets.rendering_name",
        columns=(
            "rendering_name.spec_id",
            "rendering_name.frame_version",
            "rendering_name.content_version",
            "rendering_name.rendering",
            "rendering_name.artifact_digest",
        ),
        options=_name,
    ),
    TableSource(
        "spec_alias",
        _row("posted_spec_id")
        + "FROM datasets.spec_alias UNION ALL "
        + _row("served_spec_id")
        + "FROM datasets.spec_alias",
        "SELECT 2 * count(*) AS n FROM datasets.spec_alias",
        columns=("spec_alias.posted_spec_id", "spec_alias.served_spec_id"),
    ),
    # A recipe's root names its dataset and the frame read from it, beside the options of that
    # read (`roots.rendering.resolved_root`), which can leave out those of a grouped or cut
    # dataset version. The tree names a root by its frame alone.
    TableSource(
        "frame_recipe",
        "".join(
            _row(
                f"root -> '{member}' ->> 'spec_id'",
                f"root -> '{member}' ->> 'content_version'",
                f"jsonb_build_object('roots', jsonb_build_array({_ROOT_READ}))",
            )
            + f"FROM datasets.frame_recipe r, LATERAL {_ROOTS} "
            + f"WHERE jsonb_typeof(root -> '{member}' -> 'spec_id') = 'string' UNION ALL "
            for member in ("dataset", "frame")
        )
        + _objects("root - 'dataset' - 'frame'", f"datasets.frame_recipe r, LATERAL {_ROOTS}")
        + " UNION ALL "
        + _objects("r.recipe - 'roots'", "datasets.frame_recipe r", rendering=_NODE_ROOTS),
        _json_count("datasets.frame_recipe r", "r.recipe"),
        columns=("frame_recipe.recipe",),
        options=_roots,
    ),
    TableSource(
        "identity_quarantine",
        _row("subject_id") + "FROM datasets.identity_quarantine",
        "SELECT count(*) AS n FROM datasets.identity_quarantine",
        columns=("identity_quarantine.subject_id",),
    ),
)

ABSENT = MappingProxyType(
    {source: CAN_BE_ABSENT[source][1] for source in ("collection_member", "collection_registry")}
)
"""The Datasets sources whose table a migration dropped, by the evidence. No column of either is
declared, so a database that has the table after all stops the run."""

_FRAME_TABLES = (
    ("share_slot", "NULL::jsonb"),
    ("share_slot_check", "NULL::jsonb"),
    ("served_frame", "rendering"),
    ("v2_page_item", "NULL::jsonb"),
)
"""Every Presentation table with a `frame_spec_id` column, and its rendering."""


def _frames(tables: Sequence[tuple[str, str]]) -> TableSource:
    """The source of the frames that `tables` of `_FRAME_TABLES` name."""
    return TableSource(
        "frame_spec_id",
        " UNION ALL ".join(
            _row("frame_spec_id", "frame_content_version", rendering)
            + f"FROM presentation.{table} WHERE frame_spec_id IS NOT NULL"
            for table, rendering in tables
        ),
        "SELECT "
        + " + ".join(
            f"(SELECT count(frame_spec_id) FROM presentation.{table})" for table, _ in tables
        )
        + " AS n",
        columns=(
            *(
                f"{table}.{column}"
                for table, _ in tables
                for column in ("frame_spec_id", "frame_content_version")
            ),
            "served_frame.rendering",
        ),
        options=_recorded,
    )


PRESENTATION_SOURCES = (
    _frames(_FRAME_TABLES),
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
        columns=(
            "component_revision.stored_intent",
            "component_revision.resolved_payload",
            "component_revision.frame_rendering",
        ),
        options=_recorded,
    ),
    TableSource(
        "presentation_share.payload",
        _objects("s.payload", "presentation.share s"),
        _json_count("presentation.share", "payload"),
        columns=("share.payload",),
    ),
    # A component names its dataset beside the version it is pinned to, or the one it is drawn on.
    # The `legacy_` members of an editing state copy component_revision and share_slot rows.
    TableSource(
        "v2_component",
        _row("c.source_dataset", "coalesce(c.source_version, c.drawn_on)")
        + "FROM presentation.v2_component c WHERE c.source_dataset IS NOT NULL UNION ALL "
        + _row(
            "r.editing_state -> 'source' ->> 'dataset'",
            "coalesce(r.editing_state -> 'source' ->> 'version', r.drawn_version)",
        )
        + "FROM presentation.v2_component_revision r "
        + "WHERE jsonb_typeof(r.editing_state -> 'source' -> 'dataset') = 'string'",
        "SELECT (SELECT count(source_dataset) FROM presentation.v2_component) + (SELECT count(*) "
        "FROM presentation.v2_component_revision WHERE jsonb_path_exists(editing_state, "
        "'$.source.dataset ? (@.type() == \"string\")')) AS n",
        columns=(
            "v2_component.source_dataset",
            "v2_component.source_version",
            "v2_component.drawn_on",
            "v2_component_revision.editing_state",
            "v2_component_revision.drawn_version",
        ),
    ),
)

_KEY = "the key of a version_record row, which is read"
_COPY = "it repeats facts of the version its row is keyed by"
_OWN = "a name, state, stamp or digest of the service's own"
_PROOF = "a proof that a recipe computes an identity version 2 dataset"
_DATASET = "the id of a spec_registry row, which is read"
_VERSION = "it names a version without its dataset. The v2_version row that states both is read"
_OPERATOR = "who withdrew or checked a version, and why"
_CLOSED = (
    "a version a takedown closed or named, whose version_record, version_revocation or v2_version "
    "row is read"
)
_LOAD = "an identity load wrote it"
_PIN = "admin migrate-pins and the cited-frame backfill write it from pins and citations"
_COMPONENT = "it names components, shares or people, whose own rows are read"
_REQUEST = "what a request asked for, whose finished version is a version_record row"
_WRITE = (
    "a card write's request. Its component_revision row is read once it commits, and a lost or "
    "abandoned one stays here"
)


def _declared(*groups: tuple[str, str, str]) -> Mapping[str, str]:
    """The reason of each `schema.table.column`, from groups of a table, its columns and one
    reason."""
    return MappingProxyType(
        {
            f"{table}.{column}": reason
            for table, columns, reason in groups
            for column in columns.split()
        }
    )


_CALLER = "a keyed digest of a caller's address or key"
_TOKEN = "a digest of a write token or of the request made with one"
_SERIES = "a series of the graph and the deployment that lists it, which name no dataset"
_CONTENT = "digests of what a definition says and of the sources its rows were read from"
_ROWS = "names of the graph and years, which name no dataset"
_MIGRATIONS = "the names and checksums of applied migration files"

UNREAD = _declared(
    ("datasets.analysis_answer", "request_key", _OWN),
    ("datasets.analysis_answer", "subject_id content_version", _KEY),
    ("datasets.analysis_answer", "body facts_basis", _COPY),
    ("datasets.artifact_inventory", "artifact_digest", _OWN),
    ("datasets.artifact_location", "artifact_digest tier bucket object_name", _OWN),
    ("datasets.artifact_reference", "subject_id content_version", _KEY),
    ("datasets.artifact_reference", "principal artifact_digest reference_kind", _OWN),
    ("datasets.caller_allowance", "kind", _OWN),
    ("datasets.caller_allowance", "caller_key", _CALLER),
    ("datasets.capped_place_list", "stat_var backend", _SERIES),
    ("datasets.component_hold", "component_id", _COMPONENT),
    ("datasets.component_hold", "drawn", _VERSION),
    ("datasets.component_live_subscription", "component_id dataset_id", _COMPONENT),
    ("datasets.component_live_subscription", "drawn_on checked_on", _VERSION),
    ("datasets.component_settlement", "intent_key state", _OWN),
    ("datasets.component_settlement", "component_id live_dataset_id", _COMPONENT),
    ("datasets.component_settlement", "counts", _CALLER),
    (
        "datasets.component_settlement",
        "versions kept_versions cited_versions withdrawn_version live_drawn_on live_checked_on",
        _VERSION,
    ),
    ("datasets.copy_claim", "claim_key generation state spends artifact_digest", _OWN),
    ("datasets.daily_count", "class", _OWN),
    ("datasets.daily_count", "caller_key", _CALLER),
    ("datasets.dataset_block", "dataset_id", _DATASET),
    ("datasets.dataset_block", "version_id", _VERSION),
    ("datasets.dataset_block", "reason_code", _OWN),
    ("datasets.dataset_block", "content_names", _CONTENT),
    ("datasets.dataset_block", "set_by lifted_by lift_reason", _OPERATOR),
    ("datasets.dataset_store_schema_migrations", "version content_sha256", _MIGRATIONS),
    ("datasets.description_record", "subject_id content_version", _KEY),
    ("datasets.description_record", "basis record", _COPY),
    ("datasets.export", "subject_id content_version", _KEY),
    ("datasets.export", "export_id artifact_digest bucket object_name", _OWN),
    ("datasets.export", "body", _COPY),
    ("datasets.file_read", "subject_id content_version", _KEY),
    ("datasets.file_read", "artifact_digest", _OWN),
    ("datasets.frame_recipe", "subject_id content_version", _KEY),
    ("datasets.frame_recipe", "normal_form_hash replay_key", _OWN),
    ("datasets.frame_recipe_preimage", "subject_id content_version", _KEY),
    (
        "datasets.frame_recipe_preimage",
        "run_id normal_form_hash replay_key swept_normal_form_hash swept_replay_key",
        _OWN,
    ),
    (
        "datasets.frame_recipe_preimage",
        "recipe swept_recipe",
        "a copy of a frame_recipe row's recipe, before and after a sweep",
    ),
    ("datasets.frame_run_warning", "subject_id content_version", _KEY),
    (
        "datasets.frame_run_warning",
        "policy_key overlapping_reporters summed_reporters warnings reporting_organisation_count_of",
        _COPY,
    ),
    ("datasets.head_source", "dataset_id", _DATASET),
    ("datasets.head_source", "source revision known_by", _OWN),
    ("datasets.held_id", "old_id reason taxonomy_digest", _LOAD),
    ("datasets.hold", "version_id", _VERSION),
    ("datasets.hold", "holder_kind holder_id", _COMPONENT),
    ("datasets.hold", "charge", _CALLER),
    ("datasets.id_map", "old_id new_id kind support", _LOAD),
    ("datasets.identity_quarantine", "id_kind trace_id", _OWN),
    (
        "datasets.identity_quarantine",
        "held_bytes incoming_bytes",
        "the two documents that share the quarantined id, which is read",
    ),
    ("datasets.materialisation", "subject_id content_version", _KEY),
    (
        "datasets.materialisation",
        "trigger materialiser_build frame_grammar_version code_index_stamp origin_catalogue_build_id coverage_stamp graph_generation trace_id",
        _OWN,
    ),
    ("datasets.materialisation", "dependencies selection conversion", _COPY),
    (
        "datasets.memo",
        "versions_hash question_hash datasets",
        "a cached answer or model reply, which expires after 168 hours",
    ),
    ("datasets.move_facts", "subject_id content_version", _KEY),
    ("datasets.move_facts", "artifact_digest stamp judged", _OWN),
    ("datasets.move_facts", "move_facts", _COPY),
    ("datasets.operation", "subject_id content_version", _KEY),
    ("datasets.operation", "request_identity options inputs", _REQUEST),
    ("datasets.operation", "caller", _CALLER),
    (
        "datasets.operation",
        "id coverage_stamp state refusal_code execution_coverage_stamp origin_catalogue_build_id refusal family resume_state kind fingerprint priority problem waiting_on",
        _OWN,
    ),
    ("datasets.operation", "dataset", _DATASET),
    ("datasets.operation", "result_version", _VERSION),
    ("datasets.ops_proof", "normal_form_hash release out_digest input_versions dataset_id", _PROOF),
    ("datasets.pinned_version_map", "old_dataset old_version dataset_id new_version support", _PIN),
    ("datasets.rendering_name", "enrichment_stamp", _OWN),
    (
        "datasets.spec_registry",
        "identity_bytes",
        "the canonical bytes of the id beside it, which is read",
    ),
    ("datasets.spec_registry", "identity_digest trace_id", _OWN),
    ("datasets.subject_head", "subject_id content_version", _KEY),
    ("datasets.subject_head", "signal dependencies family", _COPY),
    ("datasets.v2_dataset", "dataset_id", _DATASET),
    ("datasets.v2_dataset", "identity_version", _OWN),
    ("datasets.v2_dataset", "latest_version", _VERSION),
    (
        "datasets.v2_dataset",
        "head_refused",
        "why the build of the next version was refused and the input versions it read, whose "
        "v2_version rows are read",
    ),
    (
        "datasets.v2_version",
        "release facts files window_end resolved_periods manifest description",
        _COPY,
    ),
    ("datasets.version_artifact", "rendering_key media_type", _OWN),
    ("datasets.version_artifact", "move_facts", _COPY),
    ("datasets.version_artifact_head", "subject_id content_version head_content_version", _KEY),
    ("datasets.version_artifact_head", "rendering_key code_index_stamp", _OWN),
    (
        "datasets.version_record",
        "subject_kind trace_id frame_grammar_version series_coverage_stamp frame_sha256 labels_incomplete reporter_policy_key",
        _OWN,
    ),
    (
        "datasets.version_record",
        "immutable_body definition coverage citation trace warnings output_profile series_conversions input_content_versions composed_stat_vars continuations incomplete_after missing_year",
        _COPY,
    ),
    ("datasets.version_revocation", "subject_id content_version", _KEY),
    ("datasets.version_revocation", "reason trace_id", _OWN),
    ("datasets.version_source", "version_id", _VERSION),
    ("datasets.version_source", "source revision known_by", _OWN),
    ("datasets.version_stat_vars", "subject_id content_version", _KEY),
    ("datasets.version_stat_vars", "stat_vars", _COPY),
    ("datasets.version_sum_refusal", "subject_id content_version", _KEY),
    (
        "datasets.version_sum_refusal",
        "options_sha256 rendered_under method_status axis precondition",
        _OWN,
    ),
    ("datasets.version_write", "version_id object_name inputs", _VERSION),
    ("datasets.version_write", "tier", _OWN),
    ("datasets.takedown_cause", "closed root", _CLOSED),
    ("datasets.takedown_cause", "why", _OWN),
    ("datasets.takedown_cause", "set_by freed_by free_reason", _OPERATOR),
    ("datasets.takedown_search", "root", _CLOSED),
    ("datasets.takedown_search", "replaced_by", _VERSION),
    ("datasets.takedown_search", "reason set_by", _OPERATOR),
    ("datasets.withdrawal", "version_id replaced_by", _VERSION),
    ("datasets.withdrawal", "withdrawn_by reason", _OPERATOR),
    ("datasets.withdrawal_ended", "closed", _CLOSED),
    ("datasets.withdrawal_ended", "replaced_by", _VERSION),
    ("datasets.withdrawal_ended", "withdrawn_by reason verified_by", _OPERATOR),
    ("datasets.withdrawal_ended", "trace_id ended_by", _OWN),
    ("datasets.withdrawal_purge", "version_id", _VERSION),
    ("datasets.withdrawal_purge", "verified_by", _OPERATOR),
    ("datasets.withheld_rows", "version_id", _VERSION),
    ("datasets.withheld_rows", "stat_var source nodes first_period last_period", _ROWS),
    ("datasets.withheld_rows", "set_by", _OPERATOR),
    ("presentation.component", "component_id composition_id", _COMPONENT),
    ("presentation.component", "write_token_sha256 create_request_sha256", _TOKEN),
    ("presentation.component_mapping_cursor", "resume_after", _COMPONENT),
    ("presentation.component_revision", "component_id", _COMPONENT),
    ("presentation.component_revision", "catalog_version formatter_profile", _OWN),
    (
        "presentation.component_revision",
        "series_coordinates",
        "the coordinates of a card's series, which name no dataset",
    ),
    ("presentation.component_subject", "owner_kind owner state moved_to", _COMPONENT),
    (
        "presentation.component_withdrawal",
        "component_id cause withdrawn_by purge_tags earlier_cause earlier_withdrawn_by",
        _COMPONENT,
    ),
    (
        "presentation.component_write",
        "intent_key actor_key dedup_key component_id state failure",
        _COMPONENT,
    ),
    ("presentation.component_write", "request", _WRITE),
    ("presentation.composition", "composition_id", _COMPONENT),
    ("presentation.composition", "write_token_sha256", _TOKEN),
    ("presentation.composition_revision", "composition_id blocks actor", _COMPONENT),
    ("presentation.presentation_store_schema_migrations", "version content_sha256", _MIGRATIONS),
    ("presentation.served_frame", "share_id component_id", _COMPONENT),
    ("presentation.share", "id kind mode title owner", _COMPONENT),
    ("presentation.share", "write_token_sha256 create_request_sha256", _TOKEN),
    ("presentation.share_revision", "share_id", _COMPONENT),
    ("presentation.share_slot", "share_id component_id", _COMPONENT),
    ("presentation.share_slot_check", "share_id component_id freshness", _COMPONENT),
    ("presentation.v2_component", "id kind owner_kind owner address_key share_code", _COMPONENT),
    ("presentation.v2_component", "fallback history", _VERSION),
    ("presentation.v2_component_map", "old_id comp_id kind authority legacy_owner", _COMPONENT),
    ("presentation.v2_component_revision", "component_id intent_key", _COMPONENT),
    ("presentation.v2_component_version", "version_id", _VERSION),
    ("presentation.v2_component_version", "comp_id role", _COMPONENT),
    ("presentation.v2_page_item", "page_id item_id", _COMPONENT),
)
"""Why no reference is taken from each of these columns. The reason excuses none of them from the
search for ids. The live test compares the declared columns with a migrated database's, so a
migration that adds a column fails it until the column is declared."""

COMPUTED_FRAMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "datasets.analysis_answer.body": (
            "{frame_content_version}",
            "{summary,frame_content_version}",
        )
    }
)
"""The paths of a JSON column that hold the digest of a computed frame, by column. The digest has
the form of a dataset version and names none: the frame's own pair is `ops_` and `ocv_`. An answer
states it for its result (`requests.AnalysisResult.body`), and no step or root of it has one. The
second path is for stored rows of answer format 16 and earlier, whose `summary` states it again."""

COMPONENT_FRAMES: Mapping[str, str] = MappingProxyType(
    {
        "datasets.version_record.immutable_body": "{trace,components}",
        "datasets.version_record.trace": "{components}",
        "datasets.v2_version.manifest": "{trace,components}",
    }
)
"""The path of the components a composite's frame was composed from, by the JSON column that has its
trace (`composite.ComponentSummary.as_trace_entry`). The `content_version` of each is the digest of
the frame its rows alone make. That frame is composed in memory and never stored, the entry has no
dataset id beside the digest, and no reader of the entries takes the digest, so it is no reference.
Every other member of an entry, and every other key of the trace, is searched."""

_MINTS, _ANCHORS, _FRAMES = "mints/", "anchors/", "frames/"
_EXPORTS = ("exports/conversation-frames/", "exports/identity-references/")
BUCKET_COLUMNS = MappingProxyType(
    {
        f"ai_bucket.{_MINTS}": Column(treatment="read", sources=("mint_records",)),
        f"ai_bucket.{_ANCHORS}": Column(treatment="read", sources=("anchors",)),
        FRAME_OBJECTS: Column(
            treatment="unread",
            reason="the names of frame objects, which are no record that apis serves an id from. The "
            "names are searched, and no frame is read",
        ),
        **{
            f"ai_bucket.{prefix}": Column(
                treatment="unread",
                reason="files an export of ai's database wrote, whose rows ai's part reads. The "
                "names are searched, and no file is read",
            )
            for prefix in _EXPORTS
        },
    }
)
"""The prefixes of `ai`'s frame bucket, accounted for as columns. An object under any other stops
the run."""


class RecordObjects(Protocol):
    """The bucket reads the run needs (`GcsNamedObjects`)."""

    def names(self, prefix: str) -> list[str]: ...

    def read(self, object_name: str) -> bytes: ...


@dataclass
class _Found:
    """The ids and versions one column's text holds."""

    ids: set[str] = field(default_factory=set)
    occurrences: int = 0
    versions: set[str] = field(default_factory=set)
    """Each version, as `<id>@<version>` where it follows its id."""
    expires: dict[str, datetime] = field(default_factory=dict)
    """When the last row holding each id and version expires, for the rows of a cache."""

    def add(self, matches: Sequence[str], *, expires: datetime | None = None) -> None:
        """Add matches of `IN_TEXT`."""
        for match in matches:
            spec_id, version = split_match(match)
            named = [entry := "@".join(filter(None, (spec_id, version)))]
            if version is not None:
                self.versions.add(entry)
            if spec_id is not None:
                self.ids.add(spec_id)
                self.occurrences += 1
                named.append(spec_id)
            if expires is not None:
                self.expires |= {i: max(expires, self.expires.get(i, expires)) for i in named}


@dataclass
class _Collected:
    """What the run has written so far, for its trailer."""

    out: TextIO
    counts: dict[str, int] = field(default_factory=dict)
    collections: Counter[str] = field(default_factory=Counter)
    other_ids: Counter[str] = field(default_factory=Counter)
    written: Counter[str] = field(default_factory=Counter)
    absent: dict[str, str] = field(default_factory=lambda: dict(ABSENT))
    uncreated: dict[str, str] = field(default_factory=dict)
    """The tables of `EXPECTED_TABLES` the databases lack, each with its migration."""
    unlisted: set[str] = field(default_factory=set)
    named: set[str] = field(default_factory=set)
    """The ids lines name, the versions they name, and each id and version of one line as
    `<id>@<version>`."""
    identity_v2: set[str] = field(default_factory=set)
    v2_versions: dict[str, str] = field(default_factory=dict)
    """The dataset of each version of an identity version 2 dataset (`_V2_VERSIONS_SQL`)."""
    versions: dict[tuple[str, str], Options] = field(default_factory=dict)
    """The options of each version a `version_record` row holds."""
    rendered: int = 0
    schemas: set[str] = field(default_factory=set)
    columns: dict[str, Column] = field(default_factory=dict)
    found: dict[str, _Found] = field(default_factory=dict)
    cached: dict[str, _Found] = field(default_factory=dict)
    computed_frames: Counter[str] = field(default_factory=Counter)
    objects: dict[str, Objects] = field(default_factory=dict)
    read_at: dict[str, tuple[datetime, datetime]] = field(default_factory=dict)

    def note(
        self,
        source: str,
        spec_id: str | None,
        content_version: str | None,
        *,
        is_collection: bool = False,
        dataset_version: str | None = None,
        version_dropped: bool = False,
        options: Options = None,
        definition: dict[str, Any] | None = None,
    ) -> None:
        """Write one reference, or count a row whose id is outside the grammar."""
        if spec_id is None:
            (self.collections if is_collection else self.other_ids)[source] += 1
            return
        line = ReferenceLine(
            key=secrets.token_hex(16),
            source=source,
            spec_id=spec_id,
            content_version=content_version,
            dataset_version=dataset_version,
            version_dropped=version_dropped or None,
            definition=definition,
            options=options,
        )
        self.out.write(encode(line))
        self.written[source] += 1
        if source == "version_records" and content_version is not None:
            self.versions[spec_id, content_version] = options
        self.named.add(spec_id)
        for version in (content_version, dataset_version):
            if version is not None:
                self.named |= {version, f"{spec_id}@{version}"}

    def note_v2(self, spec_id: str) -> None:
        if spec_id not in self.identity_v2:
            self.out.write(encode(IdentityV2Line(identity_v2=spec_id)))
            self.identity_v2.add(spec_id)

    def note_rendered(self, rendered: Rendered) -> None:
        self.out.write(encode(RenderedLine(rendered=rendered)))
        self.rendered += 1

    @contextmanager
    def timed(self, store: str) -> Generator[None]:
        started = datetime.now(UTC)
        yield
        self.read_at[store] = (started, datetime.now(UTC))

    def unnamed_versions(self, found: _Found) -> list[str]:
        """The versions of `found` that no line names."""
        return sorted(found.versions - self.named)

    def trailer(self) -> Trailer:
        accounted = self.named | self.identity_v2
        frames = self.found.get(FRAME_OBJECTS, _Found())
        in_columns: dict[str, list[str]] = {}
        for column, found in sorted(self.found.items()):
            for entry in self.unnamed_versions(found) if column != FRAME_OBJECTS else ():
                in_columns.setdefault(entry, []).append(column)
        misplaced = {e for e in in_columns if e.rpartition("@")[2] in self.v2_versions}
        unextracted = sorted(in_columns.keys() - misplaced)
        return Trailer(
            counts=self.counts,
            collections=dict(self.collections),
            other_ids=dict(self.other_ids),
            absent=self.absent,
            uncreated=self.uncreated,
            unlisted=tuple(sorted(self.unlisted)),
            identity_v2=len(self.identity_v2),
            rendered=self.rendered,
            schemas=tuple(sorted(self.schemas)),
            columns=self.columns,
            text_ids={
                column: TextIds(
                    found=len(found.ids),
                    occurrences=found.occurrences,
                    unextracted=(
                        () if column == FRAME_OBJECTS else tuple(sorted(found.ids - accounted))
                    ),
                )
                for column, found in self.found.items()
            },
            unextracted_versions=tuple(unextracted),
            version_columns={entry: tuple(in_columns[entry]) for entry in unextracted},
            identity_v2_versions=tuple(sorted(misplaced)),
            computed_frames=dict(self.computed_frames),
            definitions_withheld=(),
            unnamed_frames=UnnamedFrames(
                ids=tuple(sorted(frames.ids - accounted)),
                versions=tuple(self.unnamed_versions(frames)),
            ),
            cached_ids={
                column: CachedIds(
                    found=len(found.ids),
                    occurrences=found.occurrences,
                    unextracted=tuple(ids := sorted(found.ids - accounted)),
                    unextracted_versions=tuple(versions := self.unnamed_versions(found)),
                    latest_expiry=max((found.expires[i] for i in ids + versions), default=None),
                )
                for column, found in self.cached.items()
            },
            objects=self.objects,
            read_at=self.read_at,
        )


def _listed_sql(rows: str) -> str:
    """`rows` with each id and version outside its grammar replaced by null in the database."""
    return (
        f"SELECT CASE WHEN q.spec_id ~ '{VERSION_ID_PATTERN}' THEN q.spec_id END AS spec_id, "
        f"CASE WHEN q.content_version ~ '{CONTENT_VERSION_PATTERN}' THEN q.content_version END "
        f"AS content_version, q.content_version !~ '{CONTENT_VERSION_PATTERN}' AS version_dropped, "
        f"q.spec_id ~ '{COLLECTION_ID_PATTERN}' AS is_collection, "
        f"q.rendering, q.definition FROM ({rows}) q"
    )


_DIGEST = "^cv_[0-9a-f]{32}$"


def search_sql(table: str, columns: Sequence[str], *, also: Sequence[str] = ()) -> str:
    """One row per row of `table`: for each of `columns`, the ids and versions in the text of the
    whole value (`IN_TEXT`), repeats included, as `c0`, `c1` and so on, then the columns `also` as
    they are. The text of a column of `COMPUTED_FRAMES` or `COMPONENT_FRAMES` is without the digests
    at its paths, and `computed0` and so on count them. No other text is returned. `_snapshot` makes `::text` print the printable bytes of a `bytea` as they are,
    also inside an array, a domain or a row."""
    texts, counts = [f't."{name}"' for name in columns], ""
    for i, name in enumerate(columns):
        if paths := COMPUTED_FRAMES.get(f"{table}.{name}"):
            held = [f"coalesce({texts[i]} #>> '{path}' ~ '{_DIGEST}', false)" for path in paths]
            counts += f", {' + '.join(f'({digest})::int' for digest in held)} AS computed{i}"
            # Deleting the empty path leaves the value as it is.
            texts[i] = f"({texts[i]}" + "".join(
                f" #- CASE WHEN {digest} THEN '{path}' ELSE '{{}}' END::text[]"
                for path, digest in zip(paths, held, strict=True)
            )
            texts[i] += ")"
        elif path := COMPONENT_FRAMES.get(f"{table}.{name}"):
            document, held = texts[i], f"coalesce(one ->> 'content_version' ~ '{_DIGEST}', false)"
            listed = f"jsonb_typeof({document} #> '{path}') = 'array'"
            entries = f"jsonb_array_elements({document} #> '{path}')"
            counts += (
                f", CASE WHEN {listed} THEN (SELECT count(*) FROM {entries} AS one "
                f"WHERE {held}) ELSE 0 END AS computed{i}"
            )
            texts[i] = (
                f"(CASE WHEN {listed} THEN jsonb_set({document}, '{path}', (SELECT "
                f"coalesce(jsonb_agg(CASE WHEN {held} THEN one - 'content_version' ELSE one END "
                f"ORDER BY n), '[]') FROM {entries} WITH ORDINALITY AS e(one, n))) "
                f"ELSE {document} END)"
            )
    return (
        "SELECT "
        + ", ".join(
            f"ARRAY(SELECT m[1] FROM regexp_matches({text}::text, '{IN_TEXT}', 'g') AS m) AS c{i}"
            for i, text in enumerate(texts)
        )
        + counts
        + "".join(f", t.{name}" for name in also)
        + f" FROM {table} t"
    )


_COLUMNS_SQL = (
    "SELECT n.nspname::text AS schema_name, c.relname::text AS table_name, "
    "a.attname::text AS column_name, format_type(a.atttypid, NULL) AS type_name, "
    "has_schema_privilege(n.oid, 'USAGE') AND has_column_privilege(c.oid, a.attnum, 'SELECT') "
    "AS granted FROM pg_catalog.pg_attribute a "
    "JOIN pg_catalog.pg_class c ON c.oid = a.attrelid "
    "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname <> 'information_schema' AND n.nspname !~ '^pg_' "
    "AND c.relkind IN ('r', 'p', 'f', 'm', 'v') "
    "AND a.attnum > 0 AND NOT a.attisdropped ORDER BY n.nspname, c.relname, a.attnum"
)
"""Every column of the database outside the system schemas. `information_schema` would leave out
those the role cannot read."""

_CACHE = "datasets.memo"
_CACHED_KINDS = ("answer", "extraction", "model")
"""The kinds of a memo row that expire 168 hours after they are written. A `definition` row lives a
year from its last use, and a kind not listed here is searched as any other row."""

_FILES_SQL = (
    "SELECT a.subject_id AS spec_id, a.content_version, a.artifact_digest, CASE WHEN EXISTS ("
    "SELECT 1 FROM datasets.rendering_name n WHERE n.spec_id = a.subject_id AND "
    "n.content_version = a.content_version AND n.artifact_digest = a.artifact_digest) "
    "THEN NULL ELSE a.rendering END AS rendering FROM datasets.version_artifact a"
)
"""Each linked file, with its rendering unless a `rendering_name` row names the frame read from
it. A file linked before that table existed has no row until a mint lists it again."""

_REGISTERED_V2_SQL = "SELECT spec_id AS id FROM datasets.spec_registry WHERE identity_version = '2'"
_DEFINED_V2_SQL = (
    "SELECT m.key_hash AS id FROM (SELECT key_hash, CASE WHEN kind = 'definition' "
    "THEN convert_from(payload, 'UTF8')::jsonb END AS body FROM datasets.memo) m "
    "WHERE m.body ->> 'identity_version' = '2'"
)

_V2_VERSIONS_SQL = (
    "SELECT v.id, v.dataset_id FROM datasets.v2_version v JOIN datasets.v2_dataset d "
    "ON d.dataset_id = v.dataset_id WHERE d.identity_version = '2'"
)
"""The versions of identity version 2 datasets. `datasets.v2_version` holds those of version 1
datasets too, and one whose dataset has no row counts as version 1."""


@contextmanager
def _snapshot(store: DatasetStore) -> Generator[Transaction]:
    """A read-only repeatable-read transaction of `store`. Each statement times out after five
    sixths of the socket's bound, so the database ends a slow one before the client gives up on
    the connection. `DATASET_STORE_CONNECT_TIMEOUT` raises the bound of the Datasets store. Bytes
    cast to text keep their printable characters, so the search finds an id in them. A row
    policy that would hide a row makes the read fail."""
    timeout_ms = int(store.bounds.connect * 1000 * 5 / 6)
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        tx.execute(f"SET LOCAL statement_timeout = '{timeout_ms}ms'")
        tx.execute("SET LOCAL bytea_output = 'escape'")
        tx.execute("SET LOCAL row_security = off")
        yield tx


def _stream(tx: Transaction, sql: str, *, rows: int) -> Iterator[Mapping[str, object]]:
    """The rows of `sql`, `rows` at a time."""
    tx.execute(f"DECLARE identity_rows NO SCROLL CURSOR FOR {sql}")
    while fetched := tx.fetch_all(f"FETCH {rows} FROM identity_rows"):
        yield from fetched
    tx.execute("CLOSE identity_rows")


def _treatments(
    tx: Transaction, collected: _Collected, schema: str, sources: Sequence[TableSource]
) -> dict[str, dict[str, Column]]:
    """The treatment of each column of the database, by table.

    Raises:
        CollectionRefused: The database has a table outside `schema`, or a column that is neither
            read nor declared and whose type can hold an id, or that the role has no grant on and
            `UNGRANTED` does not list.
    """
    readers: dict[str, list[str]] = {}
    for source in sources:
        for column in source.columns:
            readers.setdefault(f"{schema}.{column}", []).append(source.name)
    tables: dict[str, dict[str, Column]] = {}
    foreign: set[str] = set()
    undeclared: list[str] = []
    ungranted: list[str] = []
    for row in tx.fetch_all(_COLUMNS_SQL):
        found_in, relation, column, type_name = (
            cast(str, row[name])
            for name in ("schema_name", "table_name", "column_name", "type_name")
        )
        table = f"{found_in}.{relation}"
        name = f"{table}.{column}"
        if found_in != schema:
            foreign.add(table)
            continue
        collected.schemas.add(found_in)
        if name in readers:
            treated = Column(treatment="read", sources=tuple(readers[name]))
        elif name in UNREAD:
            treated = Column(treatment="unread", reason=UNREAD[name])
        elif cannot_hold_id(type_name):
            treated = Column(treatment="type", reason=type_name)
        else:
            undeclared.append(name)
            continue
        if treated.searched and row["granted"] is not True:
            if name not in UNGRANTED["apis"]:
                ungranted.append(name)
                continue
            treated = Column(treatment="ungranted", reason=UNREAD[name])
        tables.setdefault(table, {})[column] = treated
    for problem, names in (
        ("tables outside the declared schemas", sorted(foreign)),
        ("columns no source reads and no reason excuses", undeclared),
        ("columns the role has no grant on", ungranted),
    ):
        if names:
            raise CollectionRefused(f"{problem}: {names}")
    return tables


_MIGRATIONS_TABLES = MappingProxyType(
    {
        "datasets": "datasets.dataset_store_schema_migrations",
        "presentation": "presentation.presentation_store_schema_migrations",
    }
)
"""The store's own record of applied migrations, by schema."""


def _uncreated(
    tx: Transaction, schema: str, tables: Mapping[str, Mapping[str, Column]]
) -> dict[str, str]:
    """The tables of `EXPECTED_TABLES` that `schema` lacks, `tables` being those it has, each with
    the migration that creates it.

    Migrations are applied in file order, each in one transaction with its record. So a table is
    not created yet only when the record stops before its migration, and has every migration that
    created a table the database has.

    Raises:
        CollectionRefused: A table is missing in any other case, or the store's record of applied
            migrations is missing, empty, or out of the role's reach.
    """
    record = _MIGRATIONS_TABLES[schema]
    if record not in tables:
        raise CollectionRefused(f"tables missing that every migrated store has: {[record]}")
    own = {t: file for t, file in CREATED_BY.items() if t.startswith(f"{schema}.")}
    missing = {t: file for t, file in own.items() if t in EXPECTED_TABLES and t not in tables}
    if not missing:
        return {}
    if "version" not in tables[record] or not tables[record]["version"].searched:
        raise CollectionRefused(
            f"the database lacks {sorted(missing)}, and the role cannot read {record}, which says "
            "whether their migrations were applied. Run as a role with SELECT on it"
        )
    applied = {cast(str, row["version"]) for row in tx.fetch_all(f"SELECT version FROM {record}")}
    if not applied:
        raise CollectionRefused(f"{record} has no migration, so no table can be shown uncreated")
    for problem, names in (
        (
            "tables missing although their migration is recorded",
            (
                t
                for t, file in own.items()
                if t not in tables and file in applied and DROPPED_BY.get(t) not in applied
            ),
        ),
        (
            "tables whose migration is not recorded",
            (t for t, file in own.items() if t in tables and file not in applied),
        ),
    ):
        if refused := sorted(names):
            raise CollectionRefused(f"{problem}: {refused}. Tables missing: {sorted(missing)}")
    if pending := sorted({file for file in missing.values() if file < max(applied)}):
        raise CollectionRefused(
            f"the {schema} store has a later migration and not {pending}, which create "
            f"{sorted(t for t, file in missing.items() if file in pending)}. If they were never "
            "applied, apply them, then run again. If a table was there before, restore it first"
        )
    return missing


_TABLE = re.compile(r"\b(?:datasets|presentation)\.[a-z_0-9]+")


def _lacks(sql: str, uncreated: Collection[str]) -> list[str]:
    """The tables of `uncreated` that `sql` reads."""
    return sorted(set(_TABLE.findall(sql)).intersection(uncreated))


def _readable(source: TableSource, schema: str, uncreated: Collection[str]) -> TableSource | None:
    """`source` without its tables of `uncreated`, or `None` when its own table is one of them.

    Raises:
        CollectionRefused: The source of a table that version 1 has cannot be read without them.
    """
    if source.name == "frame_spec_id" and (
        tables := [t for t in _FRAME_TABLES if f"{schema}.{t[0]}" not in uncreated]
    ):
        source = _frames(tables)
    lacked = _lacks(f"{source.rows} {source.count}", uncreated)
    if not lacked:
        return source
    if source.name in CAN_BE_ABSENT and f"{schema}.{CAN_BE_ABSENT[source.name][0]}" in lacked:
        return None
    raise CollectionRefused(f"{source.name} reads tables that are not created yet: {lacked}")


def _collect_schema(
    tx: Transaction, collected: _Collected, schema: str, sources: Sequence[TableSource]
) -> None:
    tables = _treatments(tx, collected, schema, sources)
    uncreated = _uncreated(tx, schema, tables)
    collected.uncreated |= uncreated
    collected.unlisted |= tables.keys() - EXPECTED_TABLES - {_MIGRATIONS_TABLES[schema]}
    for declared in sources:
        source = _readable(declared, schema, uncreated)
        if source is None:
            collected.absent[declared.name] = CAN_BE_ABSENT[declared.name][1]
            collected.counts[declared.name] = 0
            continue
        for row in _stream(tx, _listed_sql(source.rows), rows=FETCH_ROWS):
            rendering = cast("Mapping[str, object] | None", row["rendering"])
            collected.note(
                source.name,
                cast("str | None", row["spec_id"]),
                cast("str | None", row["content_version"]),
                is_collection=row["is_collection"] is True,
                dataset_version=(
                    cast("str | None", rendering["dataset_version"])
                    if rendering is not None and source.options is _name
                    else None
                ),
                version_dropped=row["version_dropped"] is True,
                options=None if rendering is None else source.options(rendering),
                definition=cast("dict[str, Any] | None", row["definition"]),
            )
        collected.counts[source.name] = sum(
            int(cast(int, row["n"])) for row in _stream(tx, source.count, rows=SEARCH_ROWS)
        )
    for table, columns in tables.items():
        collected.columns |= {f"{table}.{name}": column for name, column in columns.items()}
        if searched := [name for name, column in columns.items() if column.searched]:
            _search(tx, collected, table, searched)


def _search(tx: Transaction, collected: _Collected, table: str, columns: Sequence[str]) -> None:
    """Count the ids and versions in the text of `columns`, those of cached answers apart."""
    names = [f"{table}.{column}" for column in columns]
    found = [collected.found.setdefault(name, _Found()) for name in names]
    cached = [
        collected.cached.setdefault(name, _Found()) if name in CACHED_COLUMNS else None
        for name in names
    ]
    also = ("kind", "expires_at") if table == _CACHE else ()
    for row in _stream(tx, search_sql(table, columns, also=also), rows=SEARCH_ROWS):
        expiring = row.get("kind") in _CACHED_KINDS
        for i, name in enumerate(names):
            if (name in COMPUTED_FRAMES or name in COMPONENT_FRAMES) and row[f"computed{i}"]:
                collected.computed_frames[name] += cast(int, row[f"computed{i}"])
        for i, (kept, cache) in enumerate(zip(found, cached, strict=True)):
            matches = cast("list[str]", row[f"c{i}"])
            if expiring and cache is not None:
                cache.add(matches, expires=cast(datetime, row["expires_at"]))
            else:
                kept.add(matches)


def _collect_rendered(tx: Transaction, collected: _Collected) -> None:
    """Write the options of each frame whose file has options and no `rendering_name` row, under
    the names `ai` can have given it: `groupby.by` sorted or as given, and the file's digest in the
    name or not. A name that took an enrichment stamp cannot be computed, since a file does not
    record the stamp, so the assembler counts a reference to it as `options_unknown`."""
    if lacked := _lacks(_FILES_SQL, collected.uncreated):
        raise CollectionRefused(f"linked files are read from tables not created yet: {lacked}")
    for row in _stream(tx, _FILES_SQL, rows=FETCH_ROWS):
        if row["rendering"] is None:
            continue
        rendering = complete_rendering(cast("Mapping[str, object]", row["rendering"]))
        options = options_of(rendering)
        spec_id, version = cast(str, row["spec_id"]), cast(str, row["content_version"])
        if not options or not _VERSION_ID.fullmatch(spec_id):
            continue
        try:
            names = {
                frame_version_for(
                    content_version=version,
                    columns=options.get("columns", []),
                    groupby=options.get("groupby"),
                    without_party_totals=options.get("without_party_totals") is True,
                    enrichment_stamp=None,
                    artifact_digest=digest,
                    keep_by_order=as_given,
                )
                for digest in (None, cast(str, row["artifact_digest"]))
                for as_given in (False, True)
            }
        except (KeyError, TypeError):
            # `frame_name.link_name` gives such a rendering no name.
            continue
        # The name is of the file's own options, and its frame can also have those of its version.
        stated = _file(options, collected.versions.get((spec_id, version)))
        if stated is None:
            continue
        for name in sorted(names):
            collected.note_rendered(Rendered(spec_id=spec_id, content_version=name, options=stated))


def collect_databases(
    collected: _Collected, *, datasets: DatasetStore, presentation: DatasetStore
) -> None:
    """Read both databases, each in one snapshot, Presentation first."""
    with collected.timed("presentation"), _snapshot(presentation) as tx:
        _collect_schema(tx, collected, "presentation", PRESENTATION_SOURCES)
    with collected.timed("datasets"), _snapshot(datasets) as tx:
        _collect_schema(tx, collected, "datasets", DATASETS_SOURCES)
        for sql in (_REGISTERED_V2_SQL, _DEFINED_V2_SQL):
            if not _lacks(sql, collected.uncreated):
                for row in _stream(tx, sql, rows=FETCH_ROWS):
                    collected.note_v2(cast(str, row["id"]))
        if not _lacks(_V2_VERSIONS_SQL, collected.uncreated):
            for row in _stream(tx, _V2_VERSIONS_SQL, rows=FETCH_ROWS):
                collected.v2_versions[cast(str, row["id"])] = cast(str, row["dataset_id"])
        _collect_rendered(tx, collected)
        collected.counts.update(dict.fromkeys(ABSENT, 0))


_VERSION_ID = re.compile(VERSION_ID_PATTERN)
_CONTENT_VERSION = re.compile(CONTENT_VERSION_PATTERN)
_COLLECTION_ID = re.compile(COLLECTION_ID_PATTERN)
_IN_TEXT = re.compile(IN_TEXT)
_NAMED_IN_RECORD = re.compile(rb'"spec_id"\s*:\s*"')


def _note_pair(
    collected: _Collected, source: str, pair: Mapping[str, object], options: Options
) -> None:
    """Write the reference `pair` makes, an id or version outside its grammar left out."""
    spec_id, version = pair.get("spec_id"), pair.get("content_version")
    named = isinstance(version, str) and _CONTENT_VERSION.fullmatch(version) is not None
    collected.note(
        source,
        spec_id if isinstance(spec_id, str) and _VERSION_ID.fullmatch(spec_id) else None,
        version if named else None,
        is_collection=isinstance(spec_id, str) and _COLLECTION_ID.fullmatch(spec_id) is not None,
        version_dropped=version is not None and not named,
        options=options,
    )


def _minted(
    collected: _Collected, record: Mapping[str, object], stated: Mapping[str, object]
) -> Options:
    """The options of the pairs of a mint record that states `stated`, over those of the dataset
    version it names."""
    own = _stated(stated)
    dataset = cast("Mapping[str, object]", record["dataset"])
    match dataset.get("spec_id"), dataset.get("content_version"):
        case str(spec_id), str(version):
            return own and _over(own, collected.versions.get((spec_id, version)))
    # `_note_pair` counts the damaged id, or marks the version dropped.
    return own and _over(own, None)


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
    records (`anchors/<layout>/<key>.json`), of every layout version the bucket has, and the names
    of its frame objects.

    A mint record is two references, each with the record's options over those of its dataset
    version (`_minted`): the dataset pair it was minted from, and the frame pair it names. An
    anchor record is one per root and per population.
    The count of mint references is two for each object listed and not gone, and that of anchors is
    of the `spec_id` members in the bytes read. No lifecycle rule deletes from this bucket, so a
    record missing at its read was deleted by hand or replaced by a tombstone after the listing.
    It is counted as gone (`Objects`), and the ids and versions in its name are kept. The name of
    an anchor record holds none.

    Raises:
        CollectionRefused: The bucket has an object outside the prefixes of `BUCKET_COLUMNS`, or an
            object is not a record of its kind. The message names the prefix or the object.
    """
    collected.columns |= BUCKET_COLUMNS
    with collected.timed("ai_bucket"), ThreadPoolExecutor(BUCKET_READS) as reads:
        listed = objects.names("")
        if undeclared := _undeclared(listed):
            raise CollectionRefused(f"bucket prefixes no source reads or excuses: {undeclared}")
        for source, prefix in (("mint_records", _MINTS), ("anchors", _ANCHORS)):
            names = [name for name in listed if name.startswith(prefix)]
            missing = _Found()
            found = collected.found.setdefault(f"ai_bucket.{prefix}", _Found())
            gone = members = 0
            for name, data in zip(
                names, reads.map(lambda name: _read(objects, name), names), strict=True
            ):
                if data is None:
                    gone += 1
                    for searched in (found, missing):
                        searched.add(_IN_TEXT.findall(name))
                    continue
                record = _record(name, data)
                found.add(_IN_TEXT.findall(data.decode(errors="replace")))
                members += len(_NAMED_IN_RECORD.findall(data))
                options: Options = None
                pairs: Iterable[Mapping[str, object]] = _pairs(record)
                if source == "mint_records":
                    stated = record.get("options")
                    pairs = [
                        pair
                        for member in ("dataset", "frame")
                        if isinstance(pair := record.get(member), Mapping)
                    ]
                    if len(pairs) != 2 or not isinstance(stated, Mapping):
                        raise CollectionRefused(f"{name} is no mint record")
                    options = _minted(collected, record, stated)
                for pair in pairs:
                    _note_pair(collected, source, pair, options)
            collected.objects[prefix] = Objects(
                listed=len(names),
                gone=gone,
                gone_ids=tuple(sorted(missing.ids)),
                gone_versions=tuple(sorted(missing.versions)),
            )
            collected.counts[source] = (
                2 * (len(names) - gone) if source == "mint_records" else members
            )
        for prefix in (_FRAMES, *_EXPORTS):
            names = [name for name in listed if name.startswith(prefix)]
            collected.objects[prefix] = Objects(listed=len(names), gone=0)
            found = collected.found.setdefault(f"ai_bucket.{prefix}", _Found())
            for name in names:
                found.add(_IN_TEXT.findall(name))


def _undeclared(names: Iterable[str]) -> dict[str, int]:
    """How many of the objects `names` are outside every prefix of `BUCKET_COLUMNS`, by the
    shortest prefix that no declared one is under. An object with no such prefix counts under an
    empty one, since its name could hold any text."""
    declared = tuple(column.removeprefix("ai_bucket.") for column in BUCKET_COLUMNS)
    outside: Counter[str] = Counter()
    for name in names:
        if not name.startswith(declared):
            ends = (match.end() for match in re.finditer("/", name))
            outside[
                next(
                    (
                        name[:end]
                        for end in ends
                        if not any(prefix.startswith(name[:end]) for prefix in declared)
                    ),
                    "",
                )
            ] += 1
    return dict(sorted(outside.items()))


def _read(objects: RecordObjects, name: str) -> bytes | None:
    try:
        return objects.read(name)
    except ObjectMissing:
        return None


def _record(name: str, data: bytes) -> dict[str, Any]:
    try:
        record = json.loads(data)
    except ValueError:
        raise CollectionRefused(f"{name} is not JSON") from None
    if not isinstance(record, dict):
        raise CollectionRefused(f"{name} is not a JSON object")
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
        CollectionRefused: A source's count differs from its rows, a column is not declared, a
            table is missing that the store's record does not show uncreated, or a bucket
            object is no record. The part has no trailer then.
    """
    out.write(encode(Header(store="apis", release=release, started_at=datetime.now(UTC))))
    collected = _Collected(out)
    collect_databases(collected, datasets=datasets, presentation=presentation)
    collect_records(collected, objects)
    differing = {
        source: {"counted": count, "read": read}
        for source, count in collected.counts.items()
        if (
            read := collected.written[source]
            + collected.collections[source]
            + collected.other_ids[source]
        )
        != count
    }
    if differing:
        raise CollectionRefused(f"rows read differ from the counts: {differing}")
    trailer = collected.trailer()
    out.write(encode(trailer))
    return trailer


def collect_identity_references_command(*, ai_bucket: str, out: str) -> int:
    """Write the part to the new local file or new `gs://` object `out`. The part is written to a
    scratch file first, so a failed run leaves nothing at `out`. It writes one
    `datasets_identity_references_collected` line with the counts, a `WARNING` when a column's
    text holds an id or a version no line names or a row's id is damaged, and exits 0. Any failure exits 1 with one
    `datasets_maintenance_failed` line. Once the run reads, an error of the database or a parser
    can quote a stored value, so the line has the message of a
    `CollectionRefused` or a failed connection alone, and the SQLSTATE."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider

    reading = False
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
            reading = True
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
            error=(
                failure_text(exc)
                if not reading or isinstance(exc, (CollectionRefused, DatasetStoreConnectionError))
                else "a read or the write failed; error_type and traceback say where"
            ),
            error_type=type(exc).__name__,
            sqlstate=extract_sqlstate(exc),
            traceback=failure_trace(exc),
        )
        return 1
    unextracted = {
        column: len(ids.unextracted) for column, ids in trailer.text_ids.items() if ids.unextracted
    }
    emit(
        "datasets_identity_references_collected",
        sys.stderr,
        severity=(
            "WARNING"
            if unextracted or trailer.unextracted_versions or trailer.other_ids
            else "INFO"
        ),
        release=release,
        counts=trailer.counts,
        absent=trailer.absent,
        uncreated=trailer.uncreated,
        unlisted=trailer.unlisted,
        collections=trailer.collections,
        other_ids=trailer.other_ids,
        objects={prefix: stated.model_dump() for prefix, stated in trailer.objects.items()},
        identity_v2=trailer.identity_v2,
        unextracted=unextracted,
        unextracted_versions=len(trailer.unextracted_versions),
        computed_frames=trailer.computed_frames,
        cached_unextracted={
            column: len(ids.unextracted) for column, ids in trailer.cached_ids.items()
        },
    )
    return 0


__all__ = [
    "ABSENT",
    "DATASETS_SOURCES",
    "PRESENTATION_SOURCES",
    "UNREAD",
    "CollectionRefused",
    "RecordObjects",
    "TableSource",
    "collect_databases",
    "collect_identity_references_command",
    "collect_part",
    "collect_records",
    "search_sql",
]
