"""Postgres writers for immutable version records and mutable subject heads.

`LiveVersionRecordWriter` stores a version and its artefact links in one transaction. A version's
facts go in their columns (`dfo_apis.stores.dataset_records.version_facts.VERSION_FACT_COLUMNS`), and `immutable_body`
has the body those facts encode (`dfo_apis.datasets.versions.manifests.manifest.version_body`). Nothing in this image
reads the column. The writer keeps filling it for any image that decodes version bodies from it.
Version inserts use `ON CONFLICT DO NOTHING`, so records are immutable and retries are idempotent.
Two facts a version stored before versions had them are filled once, by a later write of the
same version: a published frame's `continuations` (`_write_description`), and the year members
and member nouns of a dataset version's `coverage` (`fill_year_coverage`). A later write of a
version, dataset or computed, also replaces its judged record, the `incomplete_after` and a
dataset version's `coverage.held_back` runs judged with it, with the one that write judged,
unless an older catalogue build judged it than the stored one's (`_refresh_judged_record`), and
replaces an output profile whose labels the graph read could not give with one whose labels were
read (`_refresh_labelled_profile`).
Every version insert goes through `_insert_version`, which also writes the version's description
record (`datasets.description_record`) in the same transaction when the record includes a
`VersionDescriber` (`_record_description`), so a failed record insert rolls the version row back.
Store errors become `DatasetsStoreUnavailable` after the transaction exits, except a describer's
`DescriptionDiverges`, which propagates as raised, and `SnapshotRevoked`.

A takedown orders itself against `record_version`, `write_version` and
`LiveHeadStore.advance_head` by the retention lock (`v2_versions.lock_retention`), which each
takes shared before any other lock. Each waits for a lock at most `WRITE_LOCK_WAIT`, since it has
one of the store's few connections while it waits, and then fails with a retryable
`DatasetsStoreUnavailable`. A takedown that commits first leaves a block on the dataset or a
withdrawn base or input, and the write refuses with `SnapshotRevoked`. One that comes second
finds what the write recorded.

A build after the lift can make the withdrawn rows again. A version whose every cause the lift
freed is issued again (`_end_revocation`): its revocation moves to the history in the transaction
that writes it. For any other, `write_version` stores the version
with its revocation, and the caller moves the head to it, so later reads refuse from the store and
build nothing until the head is due for a rebuild. The build has written its files, so a
`datasets_takedown_files_left` line names them, as the takedown's own does. `record_version`
refuses such rows.

`record_version` uses `RETURNING` to report whether its insert created the
row. Concurrent first writes have one winner, without a racy existence read. It refuses a derived
frame computed from a withdrawn version in the same transaction (`_refuse_withdrawn`).
Every artefact link identifies the frame read from its file in the transaction that links it
(`_insert_link_name`, `datasets.rendering_name`), keeping a name already on record.
`record_rendering_names` inserts the names a mint or a poll lists, for files linked before the
table existed, under the link locks of their versions, and `LiveVersionLister.read_rendering_name`
reads one back.
`record_artifact` adds an idempotent rendering in its transaction, and
`record_replacement_artifact` does the same while copying the references of the digest it
replaces.
`write_inventory` writes the inventory rows a serve's stored artefacts owe
(`dfo_apis.stores.artifacts.inventory.write_entry`) in one transaction, and `write_version`
stores the rest of the serve's write in another: the record and its links, the
rendered links and collapsed version when the stored record has the body they
were rendered from, and the served version read back.
`LiveVersionLister.list_versions` reads a subject's versions by `recorded_at`, newest first,
each with the renderings of the files linked under it. Its second statement selects and orders
those files as `LiveSnapshotReader.read_artifact_locations` does, so a rendering read from the
list is the one a read of that version's locations gives. `list_head_versions` reads the
versions one raw head made or is the recorded base of, each with every link and the heads it
records, servable or not. `list_servable_versions` reads one page of the versions recorded under
a set of subject ids in the same order, reading each from the record the snapshot door's read
chooses and leaving out the versions that record shows revoked under any of them, as that read
does. `read_frame_stat_vars`, `record_frame_stat_vars`, `read_sum_refused` and
`record_sum_refused` read and write what an analysis root's first read of a version found
(`datasets.version_stat_vars`, `datasets.version_sum_refusal`), each insert leaving a row
already there.

An artefact link keeps its digest while that digest is servable, and a new rendering under
the same key replaces it once it is not (`insert_artifact`). A link under a derived version
records every raw head a write of its version was rendered from
(`datasets.version_artifact_head`), with the code index and render format the last such write
rendered it under (`versions.rendering_stamp`).
No statement here deletes a link. Every link write and
every pin reference write takes `lock_version_links` first, so a pin cannot complete for a
digest a concurrent re-render is unlinking.

`now` defaults to UTC and can be injected to control `recorded_at`.
`rendering_key` hashes sorted JSON options, giving equivalent mappings the
same key. Definition retrieval uses the same function.

`subject_head` has two timestamps. `confirmed_at` is when a freshness check or materialisation
last confirmed the stored `content_version` current. `materialised_at` is when a materialisation
last wrote it. `LiveHeadStore.advance_head` inserts the run's `datasets.materialisation` row and, in
the same transaction, sets both timestamps, the run's id and its dependencies, updating a head only
while it names the run the caller observed (`expected_materialisation_id`, `None` for no head).
Postgres applies the conflict update under the row lock, so concurrent writers with the same
expectation have one winner, including two that produce the version already at the head, and a
head this store writes names the run that produced its version. A losing writer keeps its run's row.
A worker run passes its claim as a `HeadFence`, and the same transaction first takes a share lock on
that `datasets.operation` row and checks it is still `running` at the claim's attempt
(`_holds_fence`). The lock conflicts with a claim's update, so a claim either commits first and the
advance raises `HeadFenceLost` having written nothing, or waits until the advance commits.
Both writes store the head's `family`, the member family the run or the confirming check stated
with the confirmation it was stated at and its basis, in one JSON object
(`dfo_data_tools.materialise.vocabulary.trace.recorded_family_json`).
`confirm_head` updates only `confirmed_at` and `family` while the version matches. `read_head`
reports no dependencies for a head whose run made another version, as a head another writer
advanced without naming its run does. The `signal` column keeps its default on every head this
store writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import cast

from dfo_apis.datasets.frames.frame_name import link_name
from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.identities.dataset_ids import build_block, linked_ids
from dfo_apis.datasets.models.manifest import DERIVED_JUDGED, year_coverage_counted
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests.coverage import (
    with_held_back,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    version_body,
    with_stat_vars_within_trace,
)
from dfo_apis.datasets.versions.storage.description_store import (
    fill_late_fields,
    insert_description,
    read_description,
)
from dfo_apis.datasets.versions.storage.withheld_inputs import bases_under, refused_input
from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    RENDER_FORMAT,
    SUM_RULE,
    ArtifactRecord,
    BuildStart,
    DerivedRecordWrite,
    DescriptionDiverges,
    LateFields,
    RenderingName,
    VersionDescriber,
    VersionRecord,
    VersionWrite,
    WrittenVersion,
    carries_party_kind,
    holds_frame_cells,
    link_stamp,
    log_description_build_failure,
    party_role_names,
    sums,
)
from dfo_apis.datasets.wire.warnings import with_rebuilt_warnings
from dfo_apis.stores.artifacts.errors import ArtifactRecordConflictError
from dfo_apis.stores.artifacts.inventory import InventoryEntry, write_entry
from dfo_apis.stores.artifacts.named import NamedReads
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    dataset_blocks,
    takedown_causes,
    v2_versions,
    withdrawals,
    withheld_rows,
)
from dfo_apis.stores.database.pinned_map import withdrawn_references
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.takedown_causes import pair_name
from dfo_apis.stores.database.withheld_rows import NOT_CHECKED, RowsChecked, WithheldRows
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    WORKING_TIER_RETENTION,
    BuildBlocked,
    NamedRowsRead,
    SnapshotRevoked,
    VersionState,
    version_state_in,
    with_inputs_judged,
)
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.dataset_records.version_facts import (
    VERSION_FACT_COLUMNS,
    FrameLineage,
    ManifestFacts,
    VersionFacts,
    own_column_coverage,
    stored_coverage,
    version_fact_values,
)
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


def rendering_key(rendering: Mapping[str, object]) -> str:
    """The key a file of `rendering` is linked under: the SHA-256 of its sorted JSON, with a
    frame-layout file's keyed beside `RENDER_FORMAT` (`holds_frame_cells`) and a summing
    rendering's beside `SUM_RULE` (`sums`), so a file whose cells an earlier format wrote, or
    whose sums an earlier rule added, matches no request."""
    return rendering_key_under(
        rendering,
        None,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
        party_roles=party_role_names(),
    )


def json_key(keyed: Mapping[str, object]) -> str:
    canonical = json.dumps(dict(keyed), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def enriched_rendering_key(rendering: Mapping[str, object], enrichment_digest: str | None) -> str:
    """The key a file of `rendering` is linked under when it was rendered under
    `enrichment_digest` (`versions.link_digest`).

    A rendering that `carries_party_kind` is keyed by the rendering and the digest, so a change
    to a party's kind or whole markers leaves its old link matching no request, and the next
    request re-renders. Any other rendering, and any call with no digest, keys as
    `rendering_key` does. The digest salts the key only. `rendering` itself, which a caller
    selects an artefact by, never has it.
    """
    return rendering_key_under(
        rendering,
        enrichment_digest,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
        party_roles=party_role_names(),
    )


def rendering_key_under(
    rendering: Mapping[str, object],
    enrichment_digest: str | None,
    *,
    render_format: str | None,
    sum_rule: str | None,
    party_roles: Sequence[str] | None,
) -> str:
    """The key a file of `rendering` rendered under `enrichment_digest` is linked under when
    frame-layout files are written in `render_format` (`versions.RENDER_FORMAT`), sums are
    added by `sum_rule` (`versions.SUM_RULE`) and the flow's party roles are `party_roles`
    (`versions.party_role_names`), as `enriched_rendering_key` keys it. `None` for any of them
    is the key a file had before keys included it: no `render_format`, `sum_rule` or
    `party_roles` member. Only a frame-layout file's key (`holds_frame_cells`) depends on
    `render_format`, only a summing rendering's (`sums`) on `sum_rule`, and only a key salted
    with `NO_PARTY_ROLE` on `party_roles`."""
    salted: dict[str, object] = {"rendering": dict(rendering)}
    if enrichment_digest is not None and carries_party_kind(rendering):
        salted["enrichment_digest"] = enrichment_digest
        if enrichment_digest == NO_PARTY_ROLE and party_roles is not None:
            salted["party_roles"] = list(party_roles)
    if render_format is not None and holds_frame_cells(rendering):
        salted["render_format"] = render_format
    if sum_rule is not None and sums(rendering):
        salted["sum_rule"] = sum_rule
    if len(salted) == 1:
        return json_key(dict(rendering))
    return json_key(salted)


def current_rendering_keys(
    rendering: Mapping[str, object], enrichment_digest: str | None
) -> tuple[str, ...]:
    """The keys a current file of `rendering` can be linked under while the code index has
    `enrichment_digest`: salted with the digest for a frame with a party role, and with
    `NO_PARTY_ROLE` for one without. A lookup does not need any fact about the frame, since a file is
    linked under one of the two only. A rendering `carries_party_kind` rejects, and a call
    with no digest, have the one unsalted key."""
    key = enriched_rendering_key(rendering, enrichment_digest)
    if enrichment_digest is None or not carries_party_kind(rendering):
        return (key,)
    return (key, enriched_rendering_key(rendering, NO_PARTY_ROLE))


# Two-key advisory locks live apart from the one-key space `operation_store` uses.
_VERSION_LINK_LOCK_CLASS = 0x4446_4F4C  # "DFOL" packed into an int4


def lock_version_links(tx: Transaction, *, subject_id: str, content_version: str) -> None:
    """Serialise this transaction with every other link write, pin reference write, coverage
    fill (`fill_year_coverage`) and party-kind backfill
    (`maintenance.run_backfill_party_kind_coverage`) for one version, until it ends.

    Run the advisory lock in a separate statement before the guarded write. Under READ COMMITTED the next
    statement then takes its snapshot after the lock, so it sees every row a previous holder
    committed. A link upsert sees the pinned location a completed pin wrote, and a pin sees a
    replacement a completed upsert wrote.
    """
    tx.execute(
        "SELECT pg_advisory_xact_lock(%s, hashtext(%s))",
        (_VERSION_LINK_LOCK_CLASS, json.dumps([subject_id, content_version])),
    )


def insert_move_facts(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    move_facts: Mapping[str, object],
    now: datetime,
) -> None:
    """Insert `move_facts`, a row of the move facts of a file of `{subject_id,
    content_version}` (`manifest_models.facts_row`), under the digest and key it names, unless
    a row of them is stored, which it keeps (`datasets.move_facts`)."""
    tx.execute(
        "INSERT INTO datasets.move_facts "
        "(subject_id, content_version, artifact_digest, stamp, judged, move_facts, written_at) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (subject_id, content_version, artifact_digest, stamp, judged) DO NOTHING",
        (
            subject_id,
            content_version,
            str(move_facts["artifact_digest"]),
            str(move_facts["stamp"]),
            str(move_facts["judged"]),
            dict(move_facts),
            now,
        ),
    )


class ArtifactLinkMissing(Exception):
    """The link `insert_artifact` only upserted is not there inside its transaction. The
    store broke its contract, so a retry cannot help: it propagates as raised, not as
    `DatasetsStoreUnavailable`, and answers 500."""

    def __init__(self, *, subject_id: str, content_version: str) -> None:
        super().__init__(
            f"the artifact link of subject_id {subject_id!r} content_version "
            f"{content_version!r} is missing inside the transaction that wrote it"
        )


def insert_artifact(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
    now: datetime,
    head_content_version: str | None = None,
    code_index_stamp: str | None = None,
) -> str:
    """Link `artifact` under its rendering key and return the digest the link has. An existing link is kept while its digest has
    a servable location, so a version lists the same bytes under one key for as long as they
    can be served. A link whose digest has none is replaced: re-rendered bytes can differ once
    the graph metadata a bundle reads has changed, and a stale link would otherwise hide them
    from snapshot reads and pins for good.

    The `WHERE` mirrors `select_servable_locations` in `dfo_apis.stores.dataset_records.snapshot`, which stays
    the one Python definition: a `pinned` location, or a `working` location no older than
    `WORKING_TIER_RETENTION` at `now` (`working_tier_expired`). Postgres evaluates it under
    the conflicting row's lock, so concurrent replacements of one stale link have one winner.

    `lock_version_links` runs first. A pin promotes a digest by copying it to the pinned tier
    and then writing its reference under the same lock, after checking the digest is still
    linked. The `WHERE` therefore reads either the pinned location of a pin that completed, or
    a link no pin has completed for yet, whose pin then refuses.

    `head_content_version` names the raw version `artifact` was rendered from, for a link under
    a derived version. The link records it alongside the stored heads
    (`datasets.version_artifact_head`), whether the upsert kept the old digest or not, since
    either way a rendering from that head made this version. A link written with none keeps the
    stored heads. `code_index_stamp` is the stamp of the code index and render format the
    file was rendered under (`versions.rendering_stamp`), which the head's row records, with the
    sum rule for a summing rendering (`versions.link_stamp`), in place of the one an earlier
    write left. A write with none leaves the row's as it is.

    `artifact.move_facts`, the row of the facts its render read, is inserted beside the link
    under the digest and key it names (`insert_move_facts`), keeping a row already stored: a
    row is final for its key, so whichever render or refill wrote it first, the same bytes
    under the same key have the same facts. The link's `move_facts` column is left as it
    is.

    The frame read from the linked file is named in the same transaction
    (`_insert_link_name`), under the digest the upsert left linked, so a link never commits
    without its name.
    """
    lock_version_links(tx, subject_id=subject_id, content_version=content_version)
    key = enriched_rendering_key(artifact.rendering, artifact.enrichment_digest)
    if code_index_stamp is not None:
        code_index_stamp = link_stamp(code_index_stamp, artifact.rendering)
    tx.execute(
        "INSERT INTO datasets.version_artifact "
        "(subject_id, content_version, artifact_digest, rendering_key, "
        "rendering, media_type) VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (subject_id, content_version, rendering_key) DO UPDATE SET "
        "artifact_digest = EXCLUDED.artifact_digest, "
        "rendering = EXCLUDED.rendering, "
        "media_type = EXCLUDED.media_type "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.artifact_location al "
        "WHERE al.artifact_digest = datasets.version_artifact.artifact_digest "
        "AND (al.tier = 'pinned' OR (al.tier = 'working' AND al.stored_at >= %s)))",
        (
            subject_id,
            content_version,
            artifact.artifact_digest,
            key,
            dict(artifact.rendering),
            artifact.media_type,
            now - WORKING_TIER_RETENTION,
        ),
    )
    # The upsert keeps a link whose digest is servable, so the linked digest is read.
    linked = tx.fetch_one(
        "SELECT artifact_digest FROM datasets.version_artifact "
        "WHERE subject_id = %s AND content_version = %s AND rendering_key = %s",
        (subject_id, content_version, key),
    )
    if linked is None:
        raise ArtifactLinkMissing(subject_id=subject_id, content_version=content_version)
    linked_digest = cast(str, linked["artifact_digest"])
    _insert_link_name(
        tx,
        subject_id=subject_id,
        content_version=content_version,
        artifact=artifact,
        artifact_digest=linked_digest,
        now=now,
    )
    if artifact.move_facts is not None:
        insert_move_facts(
            tx,
            subject_id=subject_id,
            content_version=content_version,
            move_facts=artifact.move_facts,
            now=now,
        )
    if head_content_version is None:
        return linked_digest
    tx.execute(
        "INSERT INTO datasets.version_artifact_head "
        "(subject_id, content_version, rendering_key, head_content_version, code_index_stamp) "
        "VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (subject_id, content_version, rendering_key, head_content_version) "
        "DO UPDATE SET code_index_stamp = EXCLUDED.code_index_stamp "
        "WHERE EXCLUDED.code_index_stamp IS NOT NULL",
        (subject_id, content_version, key, head_content_version, code_index_stamp),
    )
    return linked_digest


def _insert_link_name(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
    artifact_digest: str,
    now: datetime,
) -> None:
    """Insert the name of the frame read from the file `artifact_digest` linked under
    `artifact`'s key (`frame_name.link_name`), keeping a row already there. The stamp is the
    link's enrichment digest, the `enrichment_stamp` its manifest entry states, unless that is
    `NO_PARTY_ROLE`. The first link or mint to write a name dates it.

    `insert_artifact` runs with the version's link lock acquired (`lock_version_links`) here, and the mint
    and poll repair (`LiveVersionRecordWriter.record_rendering_names`) takes the lock of every
    version it names before it inserts, so every writer acquires that version lock
    first and the name rows of one version are written by one transaction at a time."""
    stamp = artifact.enrichment_digest
    name = link_name(
        spec_id=subject_id,
        content_version=content_version,
        rendering=artifact.rendering,
        artifact_digest=artifact_digest,
        enrichment_stamp=None if stamp == NO_PARTY_ROLE else stamp,
    )
    if name is None:
        return
    tx.execute(
        _INSERT_RENDERING_NAMES_SQL.format(rows="(%s, %s, %s, %s, %s, %s, %s)"),
        (*_rendering_name_values(name), now),
    )


_FACT_COLUMN_LIST = ", ".join(VERSION_FACT_COLUMNS)
_RECORD_PLACEHOLDERS = ", ".join(["%s"] * (12 + len(VERSION_FACT_COLUMNS)))

_INSERT_VERSION_SQL = (
    "INSERT INTO datasets.version_record "
    "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
    "trace_id, recorded_at, base_content_version, frame_grammar_version, frame_sha256, "
    f"frame_summed, reporter_policy_key, {_FACT_COLUMN_LIST}) "
    f"VALUES ({_RECORD_PLACEHOLDERS}) "
    "ON CONFLICT (subject_id, content_version) DO NOTHING "
    "RETURNING subject_id"
)


# The protection `verify-compatible` asks an image for before a rollback to it: its `/api` writes
# honour the block a takedown puts on a dataset.
HONOURS = "dataset_blocks_in_api"


# How long a write waits for any one lock, a takedown's hold on the retention lock included.
WRITE_LOCK_WAIT = timedelta(seconds=5)


def lock_for_write(tx: Transaction) -> None:
    """Take the retention lock shared, bounding it and every later lock wait of the transaction
    by `WRITE_LOCK_WAIT`."""
    v2_versions.limit_lock_waits(tx, WRITE_LOCK_WAIT)
    v2_versions.lock_retention(tx)


def refuse_blocked_build(
    tx: Transaction,
    subject_id: str,
    *,
    read_at: datetime | None,
    facts: VersionFacts | None = None,
) -> None:
    """Raise `BuildBlocked`, naming the version taken down, when a block refuses a build of
    `subject_id` that began reading at `read_at`, or that has yet to begin when it is `None`
    (`dataset_ids.build_block`). `facts` are those of the version built, which say what it read. A
    write calls it under the retention lock."""
    sources = source_refs_of(facts.trace) if isinstance(facts, ManifestFacts) else None
    block = build_block(tx, subject_id, read_at=read_at, sources=sources)
    if block is not None:
        raise BuildBlocked(
            id=block.dataset_id,
            content_version=block.version_id,
            reason=dataset_blocks.takedown_reason(tx, block),
        )


def _rows_refusal(tx: Transaction, rows: WithheldRows) -> NamedRowsRead:
    """The refusal of a build that read `rows`, naming the version taken down that showed them."""
    block = dataset_blocks.block_of_version(tx, rows.version_id)
    # Rows count only while a block of their version refuses builds.
    assert block is not None
    return NamedRowsRead(
        id=block.dataset_id,
        content_version=block.version_id,
        reason=dataset_blocks.takedown_reason(tx, block),
    )


def _withdrawal_of_rows(tx: Transaction, record: VersionRecord) -> SnapshotRevoked | None:
    """The refusal of `record` when a takedown withdrew the v2 version that holds its rows, or
    those of the version it groups or cuts, under an id its definition has or, when a stored
    version says what the rows are, can have in v2 (`linked_ids`, `withdrawals.withdrawal_of_rows`). A takedown
    can revoke only a v1 version that exists, and a lifted block refuses no build, so without this
    check a build after the lift would serve the withdrawn rows again. Another dataset with equal
    rows is not refused, and neither is a new grouping of a version recorded without a digest. A
    version that a build issued again has withdrawn rows by the operator's choice, so neither it nor
    a grouping of it is refused for them."""
    if not record.subject_id.startswith("spec_"):
        return None
    rows, version = record.frame_sha256, record.content_version
    if record.base_content_version is not None:
        version = record.base_content_version
        base = tx.fetch_one(
            "SELECT frame_sha256 FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (record.subject_id, version),
        )
        rows = None if base is None else cast("str | None", base["frame_sha256"])
    if rows is None:
        return None
    ids = linked_ids(tx, [record.subject_id])[record.subject_id]
    withdrawal = withdrawals.withdrawal_of_rows(tx, ids, rows)
    if withdrawal is None or takedown_causes.issued_again(
        tx, [pair_name((record.subject_id, version))]
    ):
        return None
    return SnapshotRevoked(id=record.subject_id, content_version=version, reason=withdrawal.reason)


def _refuse_withdrawn_base(tx: Transaction, record: VersionRecord, base: str) -> None:
    """Raise `SnapshotRevoked` when `base`, the version `record` groups or cuts, is withdrawn
    (`pinned_map.withdrawn_references`), as an analysis over the grouping is judged."""
    if not withdrawn_references(tx, {(record.subject_id, base)}):
        return
    row = tx.fetch_one(
        "SELECT reason FROM datasets.version_revocation "
        "WHERE subject_id = %s AND content_version = %s",
        (record.subject_id, base),
    )
    raise SnapshotRevoked(
        id=record.subject_id,
        content_version=base,
        reason=None if row is None else cast("str | None", row["reason"]),
    )


def _revoked(tx: Transaction, record: VersionRecord) -> bool:
    """Whether the version of `record` is revoked: one read by key, before the reads of its causes
    and of the clock that few writes need."""
    return (
        tx.fetch_one(
            "SELECT 1 AS revoked FROM datasets.version_revocation "
            "WHERE subject_id = %s AND content_version = %s",
            (record.subject_id, record.content_version),
        )
        is not None
    )


def _end_revocation(tx: Transaction, record: VersionRecord, *, read_at: datetime | None) -> bool:
    """End the revocation of the version of `record` for a build that began reading at `read_at`,
    when a lift freed its every cause (`takedown_causes.may_end`), and return whether it did. The
    caller refuses a withdrawn base in the same transaction. The rows of a grouping whose base has
    no digest on record can be those withdrawn, so its revocation stays. A version on record keeps
    its facts and takes the base of `record`, since a read refuses a grouping of a revoked base."""
    key = (record.subject_id, record.content_version)
    base = record.base_content_version
    if read_at is None or not takedown_causes.may_end(
        tx, pair_name(key), takedown_causes.Build(read_at=read_at, knows_source=base is not None)
    ):
        return False
    if (
        base is not None
        and tx.fetch_one(
            "SELECT 1 AS known FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s AND frame_sha256 IS NOT NULL",
            (record.subject_id, base),
        )
        is None
    ):
        return False
    if not takedown_causes.end(tx, pair_name(key), read_at=read_at, job="/api"):
        return False
    tx.execute(
        "UPDATE datasets.version_record SET base_content_version = %s, frame_summed = %s "
        "WHERE subject_id = %s AND content_version = %s",
        (base, record.frame_summed, *key),
    )
    return True


def _insert_version(
    tx: Transaction,
    record: VersionRecord,
    *,
    trace_id: str | None,
    now: datetime,
    judged_built_at: datetime | None = None,
    revoke_withdrawn: bool = False,
) -> bool:
    """Insert `record` and link its artefacts, each under the head a derived record was
    rendered from (`base_content_version`). `True` when this call created the row. It refuses
    rows that a takedown withdrew (`_withdrawal_of_rows`), so the caller holds the retention
    lock. With `revoke_withdrawn` it stores a version with such rows and its revocation
    together, and still refuses a grouping or cut of one.
    `judged_built_at` is the build that judged this write's record (`VersionWrite`), which
    orders the reads a rebuild stores on a version already on record
    (`_refresh_rebuilt_reads`). A version already on record whose profile's labels were not
    read takes `record`'s profile when its labels were (`_refresh_labelled_profile`), and one
    whose reporter verdict was counted under another overlap policy, or none, takes
    `record`'s verdict and policy stamp, and each takes its warning of the unit asked for
    (`refresh_rebuilt_warnings`)."""
    withdrawn = _withdrawal_of_rows(tx, record)
    if withdrawn is not None and not (revoke_withdrawn and record.base_content_version is None):
        raise withdrawn
    inserted_row = tx.fetch_one(
        _INSERT_VERSION_SQL,
        (
            record.subject_id,
            record.subject_kind,
            record.content_version,
            record.schema_version,
            version_body(record),
            trace_id,
            now,
            record.base_content_version,
            record.frame_grammar_version,
            record.frame_sha256,
            record.frame_summed,
            record.reporter_policy_key,
            *version_fact_values(record.facts),
        ),
    )
    for artifact in record.artifacts:
        insert_artifact(
            tx,
            subject_id=record.subject_id,
            content_version=record.content_version,
            artifact=artifact,
            now=now,
            head_content_version=record.base_content_version,
            code_index_stamp=record.code_index_stamp,
        )
    created = inserted_row is not None
    if not created:
        fill_year_coverage(tx, record)
        _refresh_judged_record(tx, record)
        _refresh_rebuilt_reads(tx, record, judged_built_at=judged_built_at)
        _refresh_labelled_profile(tx, record)
        refresh_rebuilt_warnings(tx, record)
    if record.describer is not None:
        _record_description(tx, record, created=created, now=now)
    if withdrawn is not None:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, trace_id, revoked_at) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (subject_id, content_version) DO NOTHING",
            (record.subject_id, record.content_version, withdrawn.reason, trace_id, now),
        )
    return created


def refresh_rebuilt_warnings(tx: Transaction, record: VersionRecord) -> None:
    """Store the reporter verdict `record` counted, its `reporters_summed` or
    `reporters_combined` warning or none, with the key of the overlap policy it was counted
    under (`VersionRecord.reporter_policy_key`), on its version, already on record, when the
    stored row's verdict was counted under another policy or under none: a collapse stored
    before versions counted their reporters, which the backfill leaves, takes its verdict when
    a mint renders it again. The verdict replaces the stored reporter warning in the
    `warnings` column and in the `warnings` of `immutable_body` (`with_rebuilt_warnings`), and
    the stamp is written with it, so the two never disagree. The warning that the figures are not in
    the unit asked for (`UNIT_NOT_AS_STATED`) is replaced under any policy, since the build
    found it. A record including no key is of no build and changes nothing. It runs under the version's link lock, as
    `fill_year_coverage` does, and reads the row `FOR UPDATE`, so a warnings rewrite another
    writer commits meanwhile is read and kept rather than written over."""
    facts = record.facts
    if record.reporter_policy_key is None or not isinstance(facts, ManifestFacts):
        return
    key = (record.subject_id, record.content_version)
    lock_version_links(tx, subject_id=record.subject_id, content_version=record.content_version)
    # The row lock blocks every other writer of the warnings between this read and the
    # write below: the format rewrite and the backfills do not take any link lock.
    row = tx.fetch_one(
        "SELECT reporter_policy_key, warnings, immutable_body -> 'warnings' AS body_warnings "
        "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s "
        "FOR UPDATE",
        key,
    )
    if row is None:
        return
    counted = row["reporter_policy_key"] != record.reporter_policy_key
    stored = cast("list[Mapping[str, object]]", row["warnings"] or [])
    now = with_rebuilt_warnings(stored, facts.warnings, reporters=counted)
    if not counted and now == stored:
        return
    assignments = ["reporter_policy_key = %s", "warnings = %s::jsonb"]
    values: list[object] = [record.reporter_policy_key, json.dumps(now)]
    body = cast("list[Mapping[str, object]] | None", row["body_warnings"])
    if body is not None:
        assignments.append("immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb)")
        values.append(json.dumps(with_rebuilt_warnings(body, facts.warnings, reporters=counted)))
    tx.execute(
        f"UPDATE datasets.version_record SET {', '.join(assignments)} "
        "WHERE subject_id = %s AND content_version = %s",
        (*values, *key),
    )


def fill_year_coverage(tx: Transaction, record: VersionRecord) -> None:
    """Store `record`'s `coverage` on its version, already on record, when the stored one was
    never counted (`year_coverage_counted`) and `record`'s was. The column and the `coverage`
    of `immutable_body` take it whole: the two describe one frame, so they differ only in
    the year members and the member nouns. The body's other keys are kept as they stand when
    the row is written, so a concurrent writer of another key, such as the warning rewrite
    (`warning_formats.rewrite_old_formats`), keeps its write.

    The read and the write run under the version's link lock, so of two writers the second
    reads the first's coverage, finds it counted and writes nothing, and both read back one
    record.
    """
    facts = record.facts
    if not isinstance(facts, ManifestFacts) or not year_coverage_counted(facts.coverage):
        return
    key = (record.subject_id, record.content_version)
    lock_version_links(tx, subject_id=record.subject_id, content_version=record.content_version)
    row = tx.fetch_one(
        "SELECT coverage FROM datasets.version_record "
        "WHERE subject_id = %s AND content_version = %s",
        key,
    )
    stored = None if row is None else row["coverage"]
    if not isinstance(stored, Mapping) or year_coverage_counted(
        cast("Mapping[str, object]", stored)
    ):
        return
    coverage = json.dumps(stored_coverage(facts.coverage))
    tx.execute(
        "UPDATE datasets.version_record SET coverage = %s::jsonb, missing_year = %s::jsonb, "
        "immutable_body = CASE WHEN jsonb_typeof(immutable_body) = 'object' "
        "THEN jsonb_set(immutable_body, '{coverage}', %s::jsonb) ELSE immutable_body END "
        "WHERE subject_id = %s AND content_version = %s",
        (coverage, own_column_coverage(facts.coverage), coverage, *key),
    )


def _refresh_judged_record(tx: Transaction, record: VersionRecord) -> None:
    """Store the judged record `record` has on its version, already on record, in place of
    the stored one when they differ: its `incomplete_after` and, for a dataset version, the
    `held_back` runs of its `coverage`, judged together (`manifest.judged_record`). A dataset
    version's record is as its later mint judged it (`ManifestFacts.incomplete_after`), and
    a derived version's copies its base's. A computed version's is as its republish derived it
    from its inputs' records (`FrameLineage.incomplete_after`) and states no runs. A write
    that could not judge it (`None`) changes neither member. The frame's rows are the same, so
    only the partial periods its sources mark can differ: a version recorded before versions
    stored them, or under a release whose partial period has since completed, takes the later
    judgement.

    A judgement goes with the `built_at` of the catalogue build that made it, a computed
    version's with the newest build among the input judgements it read
    (`ManifestFacts.incomplete_after_built_at`, `FrameLineage.incomplete_after_built_at`). A
    write judged by an older build than the stored judgement's, or by no known build, leaves
    the stored record standing, so an instance still bound to the previous build during a
    rollout, or a republish that read an input's older judgement, cannot undo a newer one; a
    write judged by the same or a later build replaces it. The `coverage` column and the
    `coverage` of `immutable_body` take the refreshed coverage whole, as `fill_year_coverage`
    writes them. It runs under the version's link lock, as `fill_year_coverage` does.
    """
    facts = record.facts
    if facts.incomplete_after is None:
        return
    built_at = facts.incomplete_after_built_at
    key = (record.subject_id, record.content_version)
    lock_version_links(tx, subject_id=record.subject_id, content_version=record.content_version)
    row = tx.fetch_one(
        "SELECT incomplete_after, incomplete_after_built_at, coverage "
        "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
        key,
    )
    if row is None:
        return
    if _judged_by_older_build(built_at, stored=row["incomplete_after_built_at"]):
        return
    stored_built_at = cast("datetime | None", row["incomplete_after_built_at"])
    judged = [dict(entry) for entry in facts.incomplete_after]
    if row["incomplete_after"] != judged or stored_built_at != built_at:
        tx.execute(
            "UPDATE datasets.version_record "
            "SET incomplete_after = %s, incomplete_after_built_at = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps(judged), built_at, *key),
        )
    stored = row["coverage"]
    if not isinstance(facts, ManifestFacts) or not isinstance(stored, Mapping):
        return
    stored = cast("Mapping[str, object]", stored)
    runs = cast("Sequence[Mapping[str, object]]", facts.coverage.get("held_back") or [])
    refreshed = with_held_back(stored, runs)
    if refreshed == stored:
        return
    coverage = json.dumps(dict(refreshed))
    tx.execute(
        "UPDATE datasets.version_record SET coverage = %s::jsonb, "
        "immutable_body = CASE WHEN jsonb_typeof(immutable_body) = 'object' "
        "THEN jsonb_set(immutable_body, '{coverage}', %s::jsonb) ELSE immutable_body END "
        "WHERE subject_id = %s AND content_version = %s",
        (coverage, coverage, *key),
    )


def _judged_by_older_build(built_at: datetime | None, *, stored: object) -> bool:
    """Whether a write judged by the catalogue build of `built_at` is older than the stored
    judgement's build (`stored`), or judged by no known build while the stored one is known,
    so the write leaves what that judgement goes with standing. An instance still bound to the
    previous build during a rollout writes such judgements."""
    stored_built_at = cast("datetime | None", stored)
    return stored_built_at is not None and (built_at is None or built_at < stored_built_at)


def _refresh_rebuilt_reads(
    tx: Transaction, record: VersionRecord, *, judged_built_at: datetime | None
) -> None:
    """Store on `record`'s version, already on record, the reads of the frame that a rebuild
    makes again: the members its trace resolved (`resolved_stat_vars`) and the rows its
    coverage counts (`rows`), each where `record` states it and the stored record differs. A
    rebuild of the same frame reads both afresh, so a record written before traces included the
    members, or one whose row count misstates the frame, stops refusing the renders it reads
    them for (`current.plan_stored_render`) once its version is rebuilt. The `trace` and
    `coverage` columns and the same keys of `immutable_body` take the refreshed values, and
    every other key is kept as it stands, under the version's link lock, as
    `fill_year_coverage` writes them. A version that takes `record`'s members takes, in its
    stored output profile, `record`'s word on whether every `StatVar` of the frame is among them
    (`manifest.with_stat_vars_within_trace`), since the stored word was said of the members
    they replace.

    Writers are ordered as `_refresh_judged_record` orders them, by the catalogue build that
    judged each write, here the build that judged this call's record (`judged_built_at`,
    `VersionWrite.judged_built_at`, `None` when it judged none), never the stored judgement
    `record` may include: against a stored judgement of a known build, a write judged by no known
    build or by an older one leaves the stored reads standing, so an instance still bound to
    the previous build during a rollout, or one whose catalogue judged nothing, cannot write
    its reads back over a newer image's. A version no known build judged has no order to keep,
    so any rebuild of it stores its reads.
    """
    facts = record.facts
    if not isinstance(facts, ManifestFacts):
        return
    key = (record.subject_id, record.content_version)
    lock_version_links(tx, subject_id=record.subject_id, content_version=record.content_version)
    row = tx.fetch_one(
        "SELECT trace, coverage, output_profile, incomplete_after_built_at "
        "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
        key,
    )
    if row is None:
        return
    if _judged_by_older_build(judged_built_at, stored=row["incomplete_after_built_at"]):
        return
    members_taken = False
    for column, member, rebuilt in (
        ("trace", "resolved_stat_vars", facts.trace),
        ("coverage", "rows", facts.coverage),
    ):
        stored = row[column]
        if member not in rebuilt or not isinstance(stored, Mapping):
            continue
        stored = cast("Mapping[str, object]", stored)
        value = _as_stored(rebuilt[member])
        if stored.get(member) == value:
            continue
        _refresh_body_member(tx, key, column=column, value={**stored, member: value})
        members_taken = members_taken or column == "trace"
    profile = row["output_profile"]
    if not members_taken or not isinstance(profile, Mapping):
        return
    profile = cast("Mapping[str, object]", profile)
    refreshed = with_stat_vars_within_trace(profile, of=facts.output_profile)
    if refreshed is not None and refreshed != profile:
        _refresh_body_member(tx, key, column="output_profile", value=refreshed)


def _refresh_body_member(
    tx: Transaction, key: tuple[str, str], *, column: str, value: Mapping[str, object]
) -> None:
    """Store `value` in the version's `column` and the same key of its `immutable_body`."""
    refreshed = json.dumps(dict(value))
    tx.execute(
        f"UPDATE datasets.version_record SET {column} = %s::jsonb, "
        "immutable_body = CASE WHEN jsonb_typeof(immutable_body) = 'object' "
        f"THEN jsonb_set(immutable_body, '{{{column}}}', %s::jsonb) ELSE immutable_body END "
        "WHERE subject_id = %s AND content_version = %s",
        (refreshed, refreshed, *key),
    )


def _refresh_labelled_profile(tx: Transaction, record: VersionRecord) -> None:
    """Store `record`'s output profile on its version, already on record, when the stored
    profile's labels were not read (`ManifestFacts.labels_incomplete`) and `record`'s were, and
    clear the stored marker. The `output_profile` column and the `output_profile` of
    `immutable_body` take the profile, and every other key of the body is kept as it stands,
    under the version's link lock, as `fill_year_coverage` writes them. A stored profile with
    no marker is never replaced, and a `record` whose labels were not read either changes
    nothing, so only a read of the labels moves a profile. The frame is the same, so the
    profiles differ only in what the graph read gives.
    """
    facts = record.facts
    if (
        not isinstance(facts, ManifestFacts)
        or facts.output_profile is None
        or facts.labels_incomplete is not None
    ):
        return
    key = (record.subject_id, record.content_version)
    lock_version_links(tx, subject_id=record.subject_id, content_version=record.content_version)
    profile = json.dumps(dict(facts.output_profile))
    tx.execute(
        "UPDATE datasets.version_record SET output_profile = %s::jsonb, "
        "labels_incomplete = NULL, "
        "immutable_body = CASE WHEN jsonb_typeof(immutable_body) = 'object' "
        "THEN jsonb_set(immutable_body, '{output_profile}', %s::jsonb) ELSE immutable_body END "
        "WHERE subject_id = %s AND content_version = %s AND labels_incomplete IS NOT NULL",
        (profile, profile, *key),
    )


def _record_description(
    tx: Transaction, record: VersionRecord, *, created: bool, now: datetime
) -> None:
    """Write the version's description record once, and settle the stored record.

    A version without a record gets the one `record.describer` builds from the version as
    stored, so a write that found the row already there describes the stored facts and frame,
    the frame named by the hash its row records. A version recorded before frame hashes takes
    the hash on `record`. Only `PublishDescriber` reads that hash, and the publish door matches
    the stored frame to it before it records (`_recorded_frame_matches`). Every writer since
    records a hash, so a row inserted by a concurrent writer keeps its hash. The describer
    adds late fields to the version record, including one a concurrent writer inserted first.
    If those fields fill any member, the version row also records their continuations
    (`LateFields.continuations`). A describer that raises anything but `DescriptionDiverges` has
    a defect: it is logged and the version is stored without touching its record, before any
    record statement runs, so the transaction stays sound. When a concurrent writer filled them
    first, the describer settles again against what it filled, so a contradiction still raises.

    A stored row that fails validation reads as no record (`read_description`), so the version
    gets the record its describer builds, which replaces the row (`insert_description`). A row
    of a later schema version, a later image's, reads as no record too, and stands. Late
    fields that would leave the stored record invalid are a describer defect too: the
    `ValueError` `fill_late_fields` raises comes before its `UPDATE`, so it is logged and the
    record is left as it was. `DescriptionDiverges` still propagates: a stored record that
    states other step facts than the posted ones refuses the write, as a diverging lineage
    does.
    """
    try:
        _write_description(tx, record, created=created, now=now)
    except ValueError:
        log_description_build_failure(record)


def _write_description(
    tx: Transaction, record: VersionRecord, *, created: bool, now: datetime
) -> None:
    describer = record.describer
    assert describer is not None
    key = {"id": record.subject_id, "content_version": record.content_version}
    stored = None if created else read_description(tx, **key)
    if created:
        version = record
    else:
        state = _state(tx, record)
        version = replace(
            record,
            facts=state.version.facts,
            frame_sha256=(
                record.frame_sha256
                if state.version.frame_sha256 is None
                else state.version.frame_sha256
            ),
        )
    if stored is None:
        base = (
            None
            if record.base_content_version is None
            else read_description(
                tx, id=record.subject_id, content_version=record.base_content_version
            )
        )
        try:
            built = describer.describe(version, base=base)
        except Exception:
            log_description_build_failure(version)
            return
        if built is None or insert_description(tx, built, recorded_at=now):
            return
        # A concurrent writer recorded the version first, or a later image has a record of
        # a later schema version, which this image neither reads nor settles.
        stored = read_description(tx, **key)
        if stored is None:
            return
    late = _settled(describer, stored, version=version)
    if late is None:
        return
    filled = fill_late_fields(
        tx, **key, values=late.values, derived=late.derived, arrived=now, basis=late.basis
    )
    if filled and late.continuations is not None:
        tx.execute(
            "UPDATE datasets.version_record SET continuations = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps(list(late.continuations)), record.subject_id, record.content_version),
        )
    if not filled:
        refilled = read_description(tx, **key)
        assert refilled is not None
        _settled(describer, refilled, version=version)


def _settled(
    describer: VersionDescriber, stored: DescriptionRecord, *, version: VersionRecord
) -> LateFields | None:
    """`describer.settle`, with a defect logged and treated as nothing to fill.
    `DescriptionDiverges` propagates."""
    try:
        return describer.settle(stored, version=version)
    except DescriptionDiverges:
        raise
    except Exception:
        log_description_build_failure(version)
        return None


def _state(tx: Transaction, record: VersionRecord) -> VersionState:
    state = version_state_in(
        tx,
        subject_id=record.subject_id,
        content_version=record.content_version,
        # The callers read the version alone.
        facts_stamp=NO_FACTS,
    )
    assert state is not None, "version record missing inside the transaction that wrote it"
    return state


def _refuse_withdrawn(tx: Transaction, record: VersionRecord) -> None:
    """Refuse a derived frame computed from withdrawn data, in the transaction that records it.
    The row is written first, so its inputs are read as any later read finds them, and the
    refusal rolls it back."""
    state = with_inputs_judged(
        tx,
        _state(tx, record),
        subject_id=record.subject_id,
        content_version=record.content_version,
        recipe_roots=record.recipe_roots,
    )
    if state.revocation is not None:
        raise SnapshotRevoked(
            id=record.subject_id,
            content_version=record.content_version,
            reason=state.revocation.reason,
        )


def _inputs_of(record: VersionRecord) -> set[str] | None:
    """The versions that `record` groups, cuts or was computed from, `None` for a version whose rows
    were read from a source."""
    if record.base_content_version is not None:
        return {record.base_content_version}
    if not isinstance(record.facts, FrameLineage):
        return None
    roots = {version for _, version in record.recipe_roots if version}
    return {*record.facts.input_content_versions, *roots}


def _as_stored(value: object) -> object:
    """`value` as a JSON column stores it: tuples read back as lists. `prepared_at`, a timestamp
    column, compares as the datetime it is."""
    if isinstance(value, datetime):
        return value
    return json.loads(json.dumps(value))


class _InputsNotCompared(Exception):
    """Source rows are named that the version being recorded was not compared with."""


class LiveVersionRecordWriter:
    """`VersionRecordWriter` over `store`. `reads` reads the stored rows of the versions that an
    analysis or a grouping is made from, by bucket tier, for the comparison with the source rows an
    operator named (`withheld_inputs.refused_input`). A version in a tier it lacks counts as one
    whose rows are gone."""

    def __init__(
        self,
        *,
        store: DatasetStore,
        reads: Mapping[Tier, NamedReads] = MappingProxyType({}),
        now: Clock = utc_now,
    ) -> None:
        self._store = store
        self._reads = reads
        self._now = now

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> bool:
        """See `VersionRecordWriter.record_version`. The rows of the inputs are read only while
        source rows are named, and between two transactions, since the write holds the retention
        lock."""
        try:
            return self._record_version(record, None, trace_id=trace_id)
        except _InputsNotCompared:
            pass
        return self._record_version(record, self._compared_inputs(record), trace_id=trace_id)

    def _compared_inputs(self, record: VersionRecord) -> RowsChecked:
        """What `record`, new, was compared with: the named rows and the variables of the base
        versions that it groups, cuts or was computed from.

        Raises:
            NamedRowsRead: One of those versions has a named row.
        """
        inputs = _inputs_of(record)
        if inputs is None:
            return NOT_CHECKED
        index = get_index()
        try:
            with self._store.transaction() as tx:
                named = withheld_rows.refusing(tx, read_at=None)
                bases = bases_under(tx, inputs)
            read = refused_input(bases, named, reads=self._reads, index=index)
        except Exception as exc:
            failure = (
                f"comparing the inputs of subject_id {record.subject_id!r} content_version "
                f"{record.content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        else:
            if read is not None:
                raise self.rows_refusal(read)
            return checked_rows(named, [base.variables for base in bases])
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def _record_version(
        self, record: VersionRecord, checked: RowsChecked | None, *, trace_id: str | None
    ) -> bool:
        """One attempt at `record_version`, of a version compared as `checked` says.

        Raises:
            _InputsNotCompared: `checked` is `None`, the version is new and rows are named.
        """
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        created = False
        try:
            with self._store.transaction() as tx:
                lock_for_write(tx)
                # A grouping is made from a stored version, which this transaction checks, so it
                # is as new as the transaction.
                issued_again = (
                    record.base_content_version is not None
                    and _revoked(tx, record)
                    and _end_revocation(tx, record, read_at=v2_versions.database_now(tx))
                )
                created = _insert_version(tx, record, trace_id=trace_id, now=recorded_at)
                if record.content_version.startswith("ocv_"):
                    _refuse_withdrawn(tx, record)
                # A dataset version on record adds no figures, so a read that renders or
                # describes it again is not refused under a block. A new grouping of a version
                # that stands adds none either.
                if (created or issued_again) and record.base_content_version is not None:
                    _refuse_withdrawn_base(tx, record, record.base_content_version)
                elif created:
                    refuse_blocked_build(tx, record.subject_id, read_at=None, facts=record.facts)
                if created or issued_again:
                    since = withheld_rows.set_since(tx, checked or NOT_CHECKED, read_at=None)
                    if since is not None and checked is None:
                        raise _InputsNotCompared
                    if since is not None:
                        raise _rows_refusal(tx, since)
        except (DescriptionDiverges, ArtifactLinkMissing, SnapshotRevoked, _InputsNotCompared):
            raise
        except Exception as exc:
            # Save only safe diagnostics, then raise after leaving this exception handler.
            failure = (
                f"recording version subject_id {record.subject_id!r} content_version "
                f"{record.content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return created

    def write_inventory(
        self, entries: Sequence[InventoryEntry], *, subject_id: str, content_version: str
    ) -> None:
        now = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                for entry in entries:
                    write_entry(tx, entry, now=now)
        except ArtifactRecordConflictError as exc:
            exc.subject_id = subject_id
            exc.content_version = content_version
            raise
        except Exception as exc:
            failure = (
                f"writing the inventory of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def refuse_blocked(self, subject_id: str) -> BuildStart:
        try:
            with self._store.transaction() as tx:
                refuse_blocked_build(tx, subject_id, read_at=None)
                return BuildStart(
                    read_at=v2_versions.database_now(tx),
                    withheld=withheld_rows.refusing(tx, read_at=None),
                )
        except SnapshotRevoked:
            raise
        except Exception as exc:
            failure = (
                f"reading the blocks of subject_id {subject_id!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def rows_refusal(self, rows: WithheldRows) -> NamedRowsRead:
        """See `VersionRecordWriter.rows_refusal`."""
        try:
            with self._store.transaction() as tx:
                return _rows_refusal(tx, rows)
        except Exception as exc:
            failure = f"reading the block of {rows.version_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        now = self._now()
        record = write.record
        failure: str | None = None
        sqlstate: str | None = None
        written: WrittenVersion | None = None
        try:
            with self._store.transaction() as tx:
                lock_for_write(tx)
                refuse_blocked_build(
                    tx, record.subject_id, read_at=write.read_at, facts=record.facts
                )
                since = withheld_rows.set_since(tx, write.rows_checked, read_at=write.read_at)
                if since is not None:
                    raise _rows_refusal(tx, since)
                issued_again = _revoked(tx, record) and _end_revocation(
                    tx, record, read_at=write.read_at
                )
                created = _insert_version(
                    tx,
                    record,
                    trace_id=trace_id,
                    now=now,
                    judged_built_at=write.judged_built_at,
                    revoke_withdrawn=True,
                )
                if (created or issued_again) and record.base_content_version is not None:
                    _refuse_withdrawn_base(tx, record, record.base_content_version)
                written = WrittenVersion(created=created, state=_state(tx, record))
        except (DescriptionDiverges, ArtifactLinkMissing, SnapshotRevoked):
            raise
        except Exception as exc:
            failure = (
                f"writing version subject_id {record.subject_id!r} content_version "
                f"{record.content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        assert written is not None
        if written.state.revocation is not None:
            self._log_files_left(record)
        return written

    def _log_files_left(self, record: VersionRecord) -> None:
        """Name the objects of a version stored revoked and those this build wrote, which can have
        other bytes than the file the version links. An object that a version still served needs
        too is named apart. The version is committed, so a failed read is logged by its type and
        changes nothing else."""
        version = f"{record.subject_id}@{record.content_version}"
        lines: list[dict[str, object]] = []
        try:
            with self._store.transaction() as tx:
                found = withdrawals.api_objects(
                    tx,
                    [(record.subject_id, record.content_version)],
                    digests={artifact.artifact_digest for artifact in record.artifacts},
                )
            for elsewhere in sorted(set(found.values())):
                objects = [each for each, needed in found.items() if needed is elsewhere]
                lines.append({"linked_elsewhere": elsewhere, "objects": objects})
        except Exception as exc:
            lines = [{"objects": None, "objects_unread": type(exc).__name__}]
        for fields in lines:
            logger.warning(
                "Datasets build of %s stored files of a version that is taken down",
                version,
                extra={
                    JSON_FIELDS_ATTR: {
                        "event": "datasets_takedown_files_left",
                        "version": version,
                        **fields,
                    }
                },
            )

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> str:
        now = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        linked: str | None = None
        try:
            with self._store.transaction() as tx:
                linked = insert_artifact(
                    tx,
                    subject_id=subject_id,
                    content_version=content_version,
                    artifact=artifact,
                    now=now,
                )
        except ArtifactLinkMissing:
            raise
        except Exception as exc:
            failure = (
                f"recording artifact subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        assert linked is not None
        return linked

    def record_move_facts(
        self, *, subject_id: str, content_version: str, move_facts: Mapping[str, object]
    ) -> None:
        """See `VersionRecordWriter.record_move_facts`."""
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                insert_move_facts(
                    tx,
                    subject_id=subject_id,
                    content_version=content_version,
                    move_facts=move_facts,
                    now=self._now(),
                )
        except Exception as exc:
            failure = (
                f"recording move facts subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def store_derived_facts(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact_digest: str,
        move_facts: Mapping[str, object],
    ) -> DerivedRecordWrite:
        """See `VersionRecordWriter.store_derived_facts`. The record is upserted as the row of
        the stamp it names in `datasets.move_facts`, with `manifest_models.DERIVED_JUDGED`,
        while the version links the file, read under `lock_version_links`, which every link
        write takes (`insert_artifact`), and returned as the row has it after this write."""
        stamp = str(move_facts["stamp"])
        failure: str | None = None
        sqlstate: str | None = None
        links = 0
        stored: object = None
        try:
            with self._store.transaction() as tx:
                lock_version_links(tx, subject_id=subject_id, content_version=content_version)
                linked = tx.fetch_one(
                    "SELECT COUNT(*) AS links FROM datasets.version_artifact "
                    "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s",
                    (subject_id, content_version, artifact_digest),
                )
                links = cast(int, linked["links"]) if linked is not None else 0
                if links:
                    row = tx.fetch_one(
                        "INSERT INTO datasets.move_facts "
                        "(subject_id, content_version, artifact_digest, stamp, judged, "
                        "move_facts, written_at) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (subject_id, content_version, artifact_digest, stamp, "
                        "judged) DO UPDATE SET move_facts = EXCLUDED.move_facts, "
                        "written_at = EXCLUDED.written_at "
                        "RETURNING move_facts",
                        (
                            subject_id,
                            content_version,
                            artifact_digest,
                            stamp,
                            DERIVED_JUDGED,
                            dict(move_facts),
                            self._now(),
                        ),
                    )
                    stored = None if row is None else row["move_facts"]
        except Exception as exc:
            failure = (
                f"storing derived move facts subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return DerivedRecordWrite(
            updated=links,
            stored=cast("Mapping[str, object]", stored) if isinstance(stored, Mapping) else None,
        )

    def read_derived_facts(
        self, *, subject_id: str, content_version: str, artifact_digest: str, stamp: str
    ) -> Mapping[str, object] | None:
        """See `VersionRecordWriter.read_derived_facts`."""
        failure: str | None = None
        sqlstate: str | None = None
        row: Mapping[str, object] | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT move_facts FROM datasets.move_facts "
                    "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s "
                    "AND stamp = %s AND judged = %s",
                    (subject_id, content_version, artifact_digest, stamp, DERIVED_JUDGED),
                )
        except Exception as exc:
            failure = (
                f"reading derived move facts subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        stored = None if row is None else row["move_facts"]
        return cast("Mapping[str, object]", stored) if isinstance(stored, Mapping) else None

    def record_replacement_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        replaces: str,
        frame_sha256: str | None = None,
    ) -> None:
        """Link `artifact` and copy every `artifact_reference` row the version has on the
        `replaces` digest, live or removed, to it, in one transaction. A converted artefact then
        counts as referenced exactly as the one it replaces, by `reconciliation.sweep` and by
        anything else that reads references per digest. `frame_sha256`, when given, is set as
        the version's frame hash in the same transaction if the version records none, so a
        hash already recorded is kept. A rerun changes nothing."""
        now = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                insert_artifact(
                    tx,
                    subject_id=subject_id,
                    content_version=content_version,
                    artifact=artifact,
                    now=now,
                )
                tx.execute(
                    "INSERT INTO datasets.artifact_reference "
                    "(principal, artifact_digest, subject_id, content_version, reference_kind, "
                    "created_at, removed_at) "
                    "SELECT principal, %s, subject_id, content_version, reference_kind, "
                    "created_at, removed_at FROM datasets.artifact_reference "
                    "WHERE artifact_digest = %s AND subject_id = %s AND content_version = %s "
                    "ON CONFLICT (principal, artifact_digest, subject_id, content_version, "
                    "reference_kind) DO NOTHING",
                    (artifact.artifact_digest, replaces, subject_id, content_version),
                )
                if frame_sha256 is not None:
                    tx.execute(_FILL_FRAME_SHA256_SQL, (frame_sha256, subject_id, content_version))
        except ArtifactLinkMissing:
            raise
        except Exception as exc:
            failure = (
                f"recording replacement artifact subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def record_rendering_names(self, names: Sequence[RenderingName]) -> None:
        """See `VersionRecordWriter.record_rendering_names`. A name already on record keeps its
        row, so the first link or mint to write a name dates it.

        The transaction first takes the link lock (`lock_version_links`) for each version
        referenced by a proposed name, in `(spec_id, content_version)` order, as a link write has its version's
        lock while it names the link (`_insert_link_name`). One statement then inserts every
        name, in `(spec_id, frame_version)` order. Two repairs take their locks in one order, and
        a repair and a link write meet on the version lock before either touches a name row."""
        ordered = sorted({(name.spec_id, name.frame_version): name for name in names}.items())
        if not ordered:
            return
        now = self._now()
        rows = [(*_rendering_name_values(name), now) for _key, name in ordered]
        versions = sorted({(name.spec_id, name.content_version) for _key, name in ordered})
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                for spec_id, content_version in versions:
                    lock_version_links(tx, subject_id=spec_id, content_version=content_version)
                tx.execute(
                    _INSERT_RENDERING_NAMES_SQL.format(
                        rows=", ".join(["(%s, %s, %s, %s, %s, %s, %s)"] * len(rows))
                    ),
                    tuple(value for row in rows for value in row),
                )
        except Exception as exc:
            failure = (
                f"recording the rendering names of subject_id {names[0].spec_id!r} "
                f"content_version {names[0].content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def record_frame_sha256(
        self, *, subject_id: str, content_version: str, frame_sha256: str
    ) -> None:
        """Set `frame_sha256` as the version's frame hash if it records none, so a hash already
        recorded is kept and a rerun changes nothing."""
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                tx.execute(_FILL_FRAME_SHA256_SQL, (frame_sha256, subject_id, content_version))
        except Exception as exc:
            failure = (
                f"recording the frame hash of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)


_INSERT_RENDERING_NAMES_SQL = (
    "INSERT INTO datasets.rendering_name "
    "(spec_id, frame_version, content_version, rendering, artifact_digest, enrichment_stamp, "
    "created_at) VALUES {rows} "
    "ON CONFLICT (spec_id, frame_version) DO NOTHING"
)


def _rendering_name_values(name: RenderingName) -> tuple[object, ...]:
    return (
        name.spec_id,
        name.frame_version,
        name.content_version,
        dict(name.rendering),
        name.artifact_digest,
        name.enrichment_stamp,
    )


_FILL_FRAME_SHA256_SQL = (
    "UPDATE datasets.version_record SET frame_sha256 = %s "
    "WHERE subject_id = %s AND content_version = %s AND frame_sha256 IS NULL"
)
"""Set a version's frame hash where it records none."""
