"""Postgres writers for immutable version records and mutable subject heads.

`LiveVersionRecordWriter` stores a version and its artefact links in one transaction. A version's
facts go in their columns (`dfo_apis.stores.dataset_records.snapshot.VERSION_FACT_COLUMNS`), and `immutable_body`
has the body those facts encode (`dfo_apis.datasets.versions.manifests.manifest.version_body`). Nothing in this image
reads the column. The writer keeps filling it for any image that decodes version bodies from it.
Version inserts use `ON CONFLICT DO NOTHING`, so records are immutable and retries are idempotent.
Two facts a version stored before versions had them are filled once, by a later write of the
same version: a published frame's `continuations` (`_write_description`), and the year members
and member nouns of a dataset version's `coverage` (`_fill_year_coverage`). A later write of a
version, dataset or computed, also replaces its judged record, the `incomplete_after` and a
dataset version's `coverage.held_back` runs judged with it, with the one that write judged,
unless an older catalogue build judged it than the stored one's (`_refresh_judged_record`), and
replaces an output profile whose labels the graph read could not give with one whose labels were
read (`_refresh_labelled_profile`).
Every version insert goes through `_insert_version`, which also writes the version's description
record (`datasets.description_record`) in the same transaction when the record includes a
`VersionDescriber` (`_record_description`), so a failed record insert rolls the version row back.
Store errors become `DatasetsStoreUnavailable` after the transaction exits, except a describer's
`DescriptionDiverges`, which propagates as raised.

`record_version` uses `RETURNING` to report whether its insert created the
row. Concurrent first writes have one winner, without a racy existence read.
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
the same key replaces it once it is not (`_insert_artifact`). A link under a derived version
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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import cast

from dfo_apis.datasets.frames.frame_name import link_name
from dfo_apis.datasets.versions.manifests.manifest import (
    version_body,
    with_held_back,
    with_stat_vars_within_trace,
)
from dfo_apis.datasets.versions.storage.description_store import (
    fill_late_fields,
    insert_description,
    read_description,
)
from dfo_apis.datasets.wire.models.manifest import DERIVED_JUDGED, year_coverage_counted
from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    RENDER_FORMAT,
    SUM_RULE,
    ArtifactRecord,
    DerivedRecordWrite,
    DescriptionDiverges,
    HeadFence,
    HeadFenceLost,
    HeadLink,
    HeadVersion,
    LateFields,
    ListedVersion,
    MaterialisationRecord,
    ReadRendering,
    RenderingName,
    StoredHeadRead,
    SubjectHead,
    VersionDescriber,
    VersionRecord,
    VersionsPageKey,
    VersionWrite,
    WrittenVersion,
    carries_party_kind,
    holds_frame_cells,
    holds_party_role,
    link_stamp,
    log_description_build_failure,
    party_role_names,
    sums,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.warnings import REPORTER_CODES, with_verdict_in_place
from dfo_apis.stores.artifacts.errors import ArtifactRecordConflictError
from dfo_apis.stores.artifacts.inventory import InventoryEntry, write_entry
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    VERSION_FACT_COLUMNS,
    WORKING_TIER_RETENTION,
    ManifestFacts,
    VersionState,
    own_column_coverage,
    stored_coverage,
    version_fact_values,
    version_state_in,
)
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.materialise.vocabulary.trace import (
    RecordedFamily,
    StatedFamily,
    parse_recorded_family,
    recorded_family_json,
)
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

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


def _json_key(keyed: Mapping[str, object]) -> str:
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
        return _json_key(dict(rendering))
    return _json_key(salted)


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
    fill (`_fill_year_coverage`) and party-kind backfill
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
    """The link `_insert_artifact` only upserted is not there inside its transaction. The
    store broke its contract, so a retry cannot help: it propagates as raised, not as
    `DatasetsStoreUnavailable`, and answers 500."""

    def __init__(self, *, subject_id: str, content_version: str) -> None:
        super().__init__(
            f"the artifact link of subject_id {subject_id!r} content_version "
            f"{content_version!r} is missing inside the transaction that wrote it"
        )


def _insert_artifact(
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

    `_insert_artifact` runs with the version's link lock acquired (`lock_version_links`) here, and the mint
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


def _insert_version(
    tx: Transaction,
    record: VersionRecord,
    *,
    trace_id: str | None,
    now: datetime,
    judged_built_at: datetime | None = None,
) -> bool:
    """Insert `record` and link its artefacts, each under the head a derived record was
    rendered from (`base_content_version`). `True` when this call created the row.
    `judged_built_at` is the build that judged this write's record (`VersionWrite`), which
    orders the reads a rebuild stores on a version already on record
    (`_refresh_rebuilt_reads`). A version already on record whose profile's labels were not
    read takes `record`'s profile when its labels were (`_refresh_labelled_profile`), and one
    whose reporter verdict was counted under another overlap policy, or none, takes
    `record`'s verdict and policy stamp (`_refresh_reporter_verdict`)."""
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
        _insert_artifact(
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
        _fill_year_coverage(tx, record)
        _refresh_judged_record(tx, record)
        _refresh_rebuilt_reads(tx, record, judged_built_at=judged_built_at)
        _refresh_labelled_profile(tx, record)
        _refresh_reporter_verdict(tx, record)
    if record.describer is not None:
        _record_description(tx, record, created=created, now=now)
    return created


def _refresh_reporter_verdict(tx: Transaction, record: VersionRecord) -> None:
    """Store the reporter verdict `record` counted, its `reporters_summed` or
    `reporters_combined` warning or none, with the key of the overlap policy it was counted
    under (`VersionRecord.reporter_policy_key`), on its version, already on record, when the
    stored row's verdict was counted under another policy or under none: a collapse stored
    before versions counted their reporters, which the backfill leaves, takes its verdict when
    a mint renders it again. The verdict replaces the stored reporter warning in the
    `warnings` column and in the `warnings` of `immutable_body` (`with_verdict_in_place`), and
    the stamp is written with it, so the two never disagree. A record including no key counted
    no verdict and changes nothing. It runs under the version's link lock, as
    `_fill_year_coverage` does, and reads the row `FOR UPDATE`, so a warnings rewrite another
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
    if row is None or row["reporter_policy_key"] == record.reporter_policy_key:
        return
    verdict = [dict(w) for w in facts.warnings if w.get("code") in REPORTER_CODES]
    stored = cast("list[Mapping[str, object]]", row["warnings"] or [])
    assignments = ["reporter_policy_key = %s", "warnings = %s::jsonb"]
    values: list[object] = [
        record.reporter_policy_key,
        json.dumps(with_verdict_in_place(stored, verdict)),
    ]
    body = cast("list[Mapping[str, object]] | None", row["body_warnings"])
    if body is not None:
        assignments.append("immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb)")
        values.append(json.dumps(with_verdict_in_place(body, verdict)))
    tx.execute(
        f"UPDATE datasets.version_record SET {', '.join(assignments)} "
        "WHERE subject_id = %s AND content_version = %s",
        (*values, *key),
    )


def _fill_year_coverage(tx: Transaction, record: VersionRecord) -> None:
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
    `coverage` of `immutable_body` take the refreshed coverage whole, as `_fill_year_coverage`
    writes them. It runs under the version's link lock, as `_fill_year_coverage` does.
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
    `_fill_year_coverage` writes them. A version that takes `record`'s members takes, in its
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
    under the version's link lock, as `_fill_year_coverage` writes them. A stored profile with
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


def _as_stored(value: object) -> object:
    """`value` as a JSON column stores it: tuples read back as lists. `prepared_at`, a timestamp
    column, compares as the datetime it is."""
    if isinstance(value, datetime):
        return value
    return json.loads(json.dumps(value))


class LiveVersionRecordWriter:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> bool:
        recorded_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        created = False
        try:
            with self._store.transaction() as tx:
                created = _insert_version(tx, record, trace_id=trace_id, now=recorded_at)
        except (DescriptionDiverges, ArtifactLinkMissing):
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

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        now = self._now()
        record = write.record
        failure: str | None = None
        sqlstate: str | None = None
        written: WrittenVersion | None = None
        try:
            with self._store.transaction() as tx:
                created = _insert_version(
                    tx,
                    record,
                    trace_id=trace_id,
                    now=now,
                    judged_built_at=write.judged_built_at,
                )
                written = WrittenVersion(created=created, state=_state(tx, record))
        except (DescriptionDiverges, ArtifactLinkMissing):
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
        return written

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
                linked = _insert_artifact(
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
        write takes (`_insert_artifact`), and returned as the row has it after this write."""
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
                _insert_artifact(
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


_LINKED_RENDERINGS_SQL = (
    "SELECT va.content_version AS content_version, va.rendering AS rendering, "
    "va.rendering_key AS rendering_key "
    "FROM datasets.version_artifact va "
    "JOIN datasets.artifact_inventory ai "
    "ON ai.artifact_digest = va.artifact_digest "
    "JOIN datasets.artifact_location al "
    "ON al.artifact_digest = va.artifact_digest "
    "WHERE {where} "
    "ORDER BY COALESCE((va.rendering ->> 'statistics') = 'series', false), "
    "va.artifact_digest, va.rendering_key, al.tier"
)


# The names of the role columns a version's stored output profile lists, as a JSON array, and
# NULL for a version stored without one. Reading only these keeps the listing independent of the
# rest of the profile's shape.
_ROLE_COLUMNS_SQL = (
    "jsonb_path_query_array(output_profile, '$.columns[*] ? (@.kind == \"role\").name') "
    "AS role_columns"
)


def _placeholders(count: int) -> str:
    return ", ".join(["%s"] * count)


class _ServedIdFailed(Exception):
    """Includes an exception `read_stored_heads`' `served_id` raised out of its transaction, so
    it reaches the caller as raised and not as a store failure."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _served_ids(
    definitions: Mapping[str, StoredDefinition],
    spec_ids: Sequence[str],
    *,
    served_id: Callable[[StoredDefinition], str | None],
) -> dict[str, str]:
    """The served id `served_id` gives each of `spec_ids`, leaving out those it gives none."""
    served: dict[str, str] = {}
    for spec_id in spec_ids:
        try:
            resolved = served_id(definitions[spec_id])
        except Exception as exc:
            raise _ServedIdFailed(exc) from exc
        if resolved is not None:
            served[spec_id] = resolved
    return served


def _listed_versions(
    rows: Sequence[Mapping[str, object]],
    linked: Sequence[Mapping[str, object]],
    role_columns: Mapping[str, Sequence[str]],
) -> list[ListedVersion]:
    """The versions `rows` have, in their order, each with the renderings in `linked` for
    its content version, in theirs, and whether its frame has a party role, read from the
    its role columns in `role_columns` (`_listed_holds_party_role`)."""
    renderings: dict[str, list[Mapping[str, object]]] = {}
    party_free: set[str] = set()
    for link in linked:
        content_version = cast(str, link["content_version"])
        rendering = cast("Mapping[str, object]", link["rendering"])
        renderings.setdefault(content_version, []).append(rendering)
        if carries_party_kind(rendering) and link["rendering_key"] == enriched_rendering_key(
            rendering, NO_PARTY_ROLE
        ):
            party_free.add(content_version)
    return [
        ListedVersion(
            content_version=(content_version := cast(str, row["content_version"])),
            base_content_version=cast("str | None", row["base_content_version"]),
            recorded_at=cast(datetime, row["recorded_at"]),
            renderings=tuple(renderings.get(content_version, ())),
            holds_party_role=_listed_holds_party_role(
                role_columns.get(content_version), party_free_link=content_version in party_free
            ),
        )
        for row in rows
    ]


def _listed_holds_party_role(
    role_columns: Sequence[str] | None, *, party_free_link: bool
) -> bool | None:
    """`ListedVersion.holds_party_role` of a version whose stored output profile names
    `role_columns` (`_ROLE_COLUMNS_SQL`), `None` when it stored none, and which links a file
    that `carries_party_kind` under `NO_PARTY_ROLE` when `party_free_link`."""
    if role_columns is not None:
        return holds_party_role(role_columns)
    return False if party_free_link else None


def _unrevoked(record: str, in_subjects: str) -> str:
    """The predicate that the version record aliased `record` is revoked under none of the
    subjects `in_subjects` binds, neither its content version nor its base version."""
    return (
        "NOT EXISTS (SELECT 1 FROM datasets.version_revocation r "
        f"WHERE r.subject_id IN ({in_subjects}) "
        f"AND (r.content_version = {record}.content_version "
        f"OR r.content_version = {record}.base_content_version))"
    )


def _servable_page_query(
    subjects: Sequence[str], *, after: VersionsPageKey | None, limit: int
) -> tuple[str, tuple[object, ...]]:
    """The statement and parameters reading the page of `subjects`' unrevoked versions after
    `after`, newest first, with `content_version` ordering versions recorded at one instant.
    Each row identifies the subject whose record it reads.

    One subject reads its rows through `version_record_recency` (migration 0037): the primary
    key makes `content_version` unique within a subject, so no choice is needed, and the row
    comparison bounds the index scan at the cursor and ends it at `limit`. Several subjects
    choose one record per `content_version` first, the one recorded under the earliest of
    `subjects`, as `doors.snapshot.read_under_served_id` reads the first subject in served
    order that records the version. Revocation is then checked against the chosen record, and
    the version lists at its `recorded_at`."""
    in_subjects = _placeholders(len(subjects))
    keyset_params = () if after is None else (after.recorded_at, after.content_version)
    if len(subjects) == 1:
        keyset = "" if after is None else "AND (vr.recorded_at, vr.content_version) < (%s, %s) "
        return (
            "SELECT vr.subject_id, vr.content_version, vr.base_content_version, vr.recorded_at "
            "FROM datasets.version_record vr "
            f"WHERE vr.subject_id = %s AND {_unrevoked('vr', in_subjects)} "
            f"{keyset}"
            "ORDER BY vr.recorded_at DESC, vr.content_version DESC LIMIT %s",
            (*subjects, *subjects, *keyset_params, limit),
        )
    served_rank = " ".join(f"WHEN %s THEN {rank}" for rank in range(len(subjects)))
    keyset = "" if after is None else "AND (chosen.recorded_at, chosen.content_version) < (%s, %s) "
    return (
        "SELECT chosen.subject_id, chosen.content_version, chosen.base_content_version, "
        "chosen.recorded_at FROM ("
        "SELECT vr.subject_id, vr.content_version, vr.base_content_version, vr.recorded_at, "
        "ROW_NUMBER() OVER (PARTITION BY vr.content_version "
        f"ORDER BY CASE vr.subject_id {served_rank} END) AS served_rank "
        "FROM datasets.version_record vr "
        f"WHERE vr.subject_id IN ({in_subjects})) chosen "
        f"WHERE chosen.served_rank = 1 AND {_unrevoked('chosen', in_subjects)} "
        f"{keyset}"
        "ORDER BY chosen.recorded_at DESC, chosen.content_version DESC LIMIT %s",
        (*subjects, *subjects, *subjects, *keyset_params, limit),
    )


class LiveVersionLister:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def list_versions(self, subject_id: str) -> list[ListedVersion]:
        """The subject's versions, newest first, each with the renderings of the files linked
        under it, read in one transaction."""
        error: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        links: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT content_version, base_content_version, recorded_at, "
                    f"{_ROLE_COLUMNS_SQL} "
                    "FROM datasets.version_record WHERE subject_id = %s "
                    # `content_version` orders versions recorded at one instant.
                    "ORDER BY recorded_at DESC, content_version DESC",
                    (subject_id,),
                )
                links = tx.fetch_all(
                    _LINKED_RENDERINGS_SQL.format(where="va.subject_id = %s"), (subject_id,)
                )
        except Exception as exc:
            error = f"listing versions subject_id {subject_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if error is not None:
            raise DatasetsStoreUnavailable(error, sqlstate=sqlstate)
        return _listed_versions(rows, links, _stored_role_columns(rows))

    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]:
        """The subject's versions that link a file made from `head_content_version` or are
        recorded as derived from it, newest first, each with every file linked under it, the
        heads that link records and whether its profile's labels were read, read in one
        transaction. Links are read without their
        locations, since an expired file still says which heads made the version."""
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        links: list[Mapping[str, object]] = []
        heads: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT content_version, base_content_version, labels_incomplete "
                    "FROM datasets.version_record WHERE subject_id = %s "
                    "AND (base_content_version = %s OR content_version IN ("
                    "SELECT content_version FROM datasets.version_artifact_head "
                    "WHERE subject_id = %s AND head_content_version = %s)) "
                    # `content_version` orders versions recorded at one instant.
                    "ORDER BY recorded_at DESC, content_version DESC",
                    (subject_id, head_content_version, subject_id, head_content_version),
                )
                if rows:
                    # Placeholders the in-memory test store binds as well as Postgres does.
                    listed = (subject_id, *(row["content_version"] for row in rows))
                    in_listed = ", ".join("%s" for _ in rows)
                    links = tx.fetch_all(
                        "SELECT content_version, rendering_key, rendering "
                        "FROM datasets.version_artifact "
                        f"WHERE subject_id = %s AND content_version IN ({in_listed}) "
                        "ORDER BY rendering_key",
                        listed,
                    )
                    heads = tx.fetch_all(
                        "SELECT content_version, rendering_key, head_content_version, "
                        "code_index_stamp, read_at FROM datasets.version_artifact_head "
                        f"WHERE subject_id = %s AND content_version IN ({in_listed})",
                        listed,
                    )
        except Exception as exc:
            failure = (
                f"listing versions subject_id {subject_id!r} made from "
                f"{head_content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        made_from: dict[tuple[str, str], dict[str, Mapping[str, object]]] = {}
        for head in heads:
            key = (cast(str, head["content_version"]), cast(str, head["rendering_key"]))
            made_from.setdefault(key, {})[cast(str, head["head_content_version"])] = head
        linked: dict[str, list[HeadLink]] = {}
        for link in links:
            content_version = cast(str, link["content_version"])
            head_rows = made_from.get((content_version, cast(str, link["rendering_key"])), {})
            linked.setdefault(content_version, []).append(
                HeadLink(
                    rendering=cast("Mapping[str, object]", link["rendering"]),
                    heads=frozenset(head_rows),
                    rendered_under={
                        head: cast(str, row["code_index_stamp"])
                        for head, row in head_rows.items()
                        if row["code_index_stamp"] is not None
                    },
                    read_at={
                        head: cast(datetime, row["read_at"])
                        for head, row in head_rows.items()
                        if row["read_at"] is not None
                    },
                )
            )
        return [
            HeadVersion(
                content_version=(content_version := cast(str, row["content_version"])),
                base_content_version=cast("str | None", row["base_content_version"]),
                links=tuple(linked.get(content_version, ())),
                labels_incomplete=row["labels_incomplete"] is not None,
            )
            for row in rows
        ]

    def list_read_renderings(self, subject_id: str, *, read_since: datetime) -> list[ReadRendering]:
        """Each rendering of the subject's links an analysis root read as made from any head at
        or after `read_since`, once with its latest read, latest first, read in one
        transaction. Equal renderings linked under several versions, made from several heads,
        are one rendering."""
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT va.rendering, vah.read_at "
                    "FROM datasets.version_artifact_head vah "
                    "JOIN datasets.version_artifact va ON va.subject_id = vah.subject_id "
                    "AND va.content_version = vah.content_version "
                    "AND va.rendering_key = vah.rendering_key "
                    "WHERE vah.subject_id = %s AND vah.read_at >= %s "
                    # `rendering_key` orders reads recorded at one instant.
                    "ORDER BY vah.read_at DESC, vah.rendering_key",
                    (subject_id, read_since),
                )
        except Exception as exc:
            failure = (
                f"listing renderings read of subject_id {subject_id!r} failed: "
                f"{safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        read: dict[str, ReadRendering] = {}
        for row in rows:
            rendering = cast("Mapping[str, object]", row["rendering"])
            read.setdefault(
                _json_key(rendering),
                ReadRendering(rendering=rendering, read_at=cast(datetime, row["read_at"])),
            )
        return list(read.values())

    def renderings_read_since(self, subject_id: str, *, read_since: datetime) -> bool:
        """Whether a head row of the subject records a read at or after `read_since`, read with
        one `EXISTS`."""
        failure: str | None = None
        sqlstate: str | None = None
        row: Mapping[str, object] | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT EXISTS (SELECT 1 FROM datasets.version_artifact_head "
                    "WHERE subject_id = %s AND read_at >= %s) AS found",
                    (subject_id, read_since),
                )
        except Exception as exc:
            failure = (
                f"checking renderings read of subject_id {subject_id!r} failed: "
                f"{safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return row is not None and bool(row["found"])

    def mark_rendering_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        head_content_version: str,
        rendering_keys: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Set `read_at` on the head rows of the links under `content_version` keyed by any of
        `rendering_keys` for `head_content_version`, unless a row records a read at or after
        `unless_read_since`, in one statement."""
        if not rendering_keys:
            return
        failure: str | None = None
        sqlstate: str | None = None
        keys = ", ".join("%s" for _ in rendering_keys)
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "UPDATE datasets.version_artifact_head SET read_at = %s "
                    "WHERE subject_id = %s AND content_version = %s "
                    f"AND head_content_version = %s AND rendering_key IN ({keys}) "
                    "AND (read_at IS NULL OR read_at < %s)",
                    (
                        read_at,
                        subject_id,
                        content_version,
                        head_content_version,
                        *rendering_keys,
                        unless_read_since,
                    ),
                )
        except Exception as exc:
            failure = (
                f"marking a read of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def mark_files_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        artifact_digests: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Upsert `read_at` into the `datasets.file_read` row of each of `artifact_digests`
        under `{subject_id, content_version}`, keeping a row that records a read at or after
        `unless_read_since`, in one statement. The rows are written in digest order, so two
        listings of one version lock them in the same order and neither deadlocks the other."""
        digests = sorted(set(artifact_digests))
        if not digests:
            return
        failure: str | None = None
        sqlstate: str | None = None
        values = ", ".join("(%s, %s, %s, %s)" for _ in digests)
        params: list[object] = []
        for digest in digests:
            params.extend((subject_id, content_version, digest, read_at))
        try:
            with self._store.transaction() as tx:
                tx.execute(
                    "INSERT INTO datasets.file_read AS r "
                    "(subject_id, content_version, artifact_digest, read_at) "
                    f"VALUES {values} "
                    "ON CONFLICT (subject_id, content_version, artifact_digest) "
                    "DO UPDATE SET read_at = EXCLUDED.read_at WHERE r.read_at < %s",
                    (*params, unless_read_since),
                )
        except Exception as exc:
            failure = (
                f"marking a read of the files of subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def read_frame_stat_vars(self, subject_id: str, content_version: str) -> list[str] | None:
        """The version's `datasets.version_stat_vars` row's statistical variables, else `None`."""
        row = self._root_read_statement(
            "reading the StatVars",
            subject_id,
            content_version,
            lambda tx: tx.fetch_one(
                "SELECT stat_vars FROM datasets.version_stat_vars "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, content_version),
            ),
        )
        return None if row is None else [str(ref) for ref in cast("list[object]", row["stat_vars"])]

    def record_frame_stat_vars(
        self,
        subject_id: str,
        content_version: str,
        *,
        stat_vars: Sequence[str],
        recorded_at: datetime,
    ) -> None:
        """Insert the version's `datasets.version_stat_vars` row, leaving one already there."""
        self._root_read_statement(
            "recording the StatVars",
            subject_id,
            content_version,
            lambda tx: tx.execute(
                "INSERT INTO datasets.version_stat_vars "
                "(subject_id, content_version, stat_vars, recorded_at) "
                "VALUES (%s, %s, %s::jsonb, %s) "
                "ON CONFLICT (subject_id, content_version) DO NOTHING",
                (subject_id, content_version, json.dumps(list(stat_vars)), recorded_at),
            ),
        )

    def read_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
    ) -> dict[str, str] | None:
        """The version's `datasets.version_sum_refusal` row for `options_sha256` under
        `rendered_under`, `fold_version` and `method_status`, as `{axis, precondition}`, else
        `None`."""
        row = self._root_read_statement(
            "reading a refused sum",
            subject_id,
            content_version,
            lambda tx: tx.fetch_one(
                "SELECT axis, precondition FROM datasets.version_sum_refusal "
                "WHERE subject_id = %s AND content_version = %s AND options_sha256 = %s "
                "AND rendered_under = %s AND fold_version = %s AND method_status = %s",
                (
                    subject_id,
                    content_version,
                    options_sha256,
                    rendered_under,
                    fold_version,
                    method_status,
                ),
            ),
        )
        if row is None:
            return None
        return {"axis": str(row["axis"]), "precondition": str(row["precondition"])}

    def record_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
        refused: Mapping[str, str],
        recorded_at: datetime,
    ) -> None:
        """Insert the version's `datasets.version_sum_refusal` row for `options_sha256` under
        `rendered_under`, `fold_version` and `method_status`, leaving one already there."""
        self._root_read_statement(
            "recording a refused sum",
            subject_id,
            content_version,
            lambda tx: tx.execute(
                "INSERT INTO datasets.version_sum_refusal "
                "(subject_id, content_version, options_sha256, rendered_under, fold_version, "
                "method_status, axis, precondition, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (subject_id, content_version, options_sha256, rendered_under, "
                "fold_version, method_status) DO NOTHING",
                (
                    subject_id,
                    content_version,
                    options_sha256,
                    rendered_under,
                    fold_version,
                    method_status,
                    refused["axis"],
                    refused["precondition"],
                    recorded_at,
                ),
            ),
        )

    def read_rendering_name(self, spec_id: str, frame_version: str) -> RenderingName | None:
        """See `VersionLister.read_rendering_name`."""
        failure: str | None = None
        sqlstate: str | None = None
        row: Mapping[str, object] | None = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT spec_id, frame_version, content_version, rendering, "
                    "artifact_digest, enrichment_stamp, created_at "
                    "FROM datasets.rendering_name WHERE spec_id = %s AND frame_version = %s",
                    (spec_id, frame_version),
                )
        except Exception as exc:
            failure = (
                f"reading the rendering name of spec_id {spec_id!r} frame_version "
                f"{frame_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            return None
        return RenderingName(
            spec_id=str(row["spec_id"]),
            frame_version=str(row["frame_version"]),
            content_version=str(row["content_version"]),
            rendering=cast("Mapping[str, object]", row["rendering"]),
            artifact_digest=cast("str | None", row["artifact_digest"]),
            enrichment_stamp=cast("str | None", row["enrichment_stamp"]),
            created_at=cast(datetime, row["created_at"]),
        )

    def _root_read_statement[T](
        self,
        action: str,
        subject_id: str,
        content_version: str,
        statement: Callable[[Transaction], T],
    ) -> T:
        """Run `statement` in one transaction, a store error raised as
        `DatasetsStoreUnavailable` naming `action` once the transaction exits.

        Raises:
            DatasetsStoreUnavailable: The statement failed.
        """
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with self._store.transaction() as tx:
                return statement(tx)
        except Exception as exc:
            failure = (
                f"{action} of subject_id {subject_id!r} content_version {content_version!r} "
                f"failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)

    def list_servable_versions(
        self, subject_ids: Sequence[str], *, after: VersionsPageKey | None, limit: int
    ) -> list[ListedVersion]:
        """The page of `subject_ids`' versions after `after`, as `VersionLister` states, read in
        one transaction. It reads the page's rows, then the renderings linked under, and the
        output profiles stored by, the record each row reads.

        A version recorded under several of the ids lists once, from the record under the
        earliest of them, as the snapshot door reads it (`_servable_page_query`), at that
        record's `recorded_at`. The revocation filter reads `datasets.version_revocation` in
        the statement that reads the rows, so a revocation that statement sees removes the
        version from the page."""
        subjects = list(dict.fromkeys(subject_ids))
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        linked: list[Mapping[str, object]] = []
        profiles: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(*_servable_page_query(subjects, after=after, limit=limit))
                chosen = [(row["subject_id"], row["content_version"]) for row in rows]
                if chosen:
                    in_chosen = ", ".join(["(%s, %s)"] * len(chosen))
                    chosen_params = tuple(value for pair in chosen for value in pair)
                    linked = tx.fetch_all(
                        _LINKED_RENDERINGS_SQL.format(
                            where=f"(va.subject_id, va.content_version) IN ({in_chosen})"
                        ),
                        chosen_params,
                    )
                    profiles = tx.fetch_all(
                        f"SELECT content_version, {_ROLE_COLUMNS_SQL} "
                        "FROM datasets.version_record "
                        f"WHERE (subject_id, content_version) IN ({in_chosen}) "
                        "AND output_profile IS NOT NULL",
                        chosen_params,
                    )
        except Exception as exc:
            failure = f"listing versions subject_ids {subjects!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return _listed_versions(rows, linked, _stored_role_columns(profiles))


def _stored_role_columns(rows: Sequence[Mapping[str, object]]) -> dict[str, Sequence[str]]:
    """The role columns of the output profile each of `rows` stored, by content version. `rows`
    have one record per content version."""
    return {
        cast(str, row["content_version"]): cast("Sequence[str]", row["role_columns"])
        for row in rows
        if row["role_columns"] is not None
    }


# A head's columns with its fingerprint kept only while its run produced its version,
# whether its version's record has a profile whose labels were not read, and the record's
# coverage, whose applied window `_head` reads.
_JUDGED_HEADS = (
    "SELECT h.subject_id, h.content_version, h.confirmed_at, h.materialised_at, "
    "h.materialisation_id, "
    "CASE WHEN m.content_version = h.content_version THEN h.dependencies END AS dependencies, "
    "h.family, "
    "v.labels_incomplete IS NOT NULL AS labels_incomplete, "
    "v.coverage "
    "FROM datasets.subject_head h "
    "LEFT JOIN datasets.materialisation m ON m.id = h.materialisation_id "
    "LEFT JOIN datasets.version_record v "
    "ON v.subject_id = h.subject_id AND v.content_version = h.content_version "
)
_JUDGED_HEAD_SELECT = _JUDGED_HEADS + "WHERE h.subject_id = %s"


def _insert_materialisation(
    tx: Transaction, materialisation: MaterialisationRecord, *, now: datetime
) -> int:
    row = tx.fetch_one(
        "INSERT INTO datasets.materialisation "
        '(subject_id, content_version, materialised_at, "trigger", materialiser_build, '
        "frame_grammar_version, code_index_stamp, origin_catalogue_build_id, coverage_stamp, "
        "graph_generation, dependencies, selection, conversion, trace_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (
            materialisation.subject_id,
            materialisation.content_version,
            now,
            materialisation.trigger,
            materialisation.materialiser_build,
            materialisation.frame_grammar_version,
            materialisation.code_index_stamp,
            materialisation.origin_catalogue_build_id,
            materialisation.coverage_stamp,
            materialisation.graph_generation,
            dict(materialisation.dependencies),
            dict(materialisation.selection),
            dict(materialisation.conversion) if materialisation.conversion is not None else None,
            materialisation.trace_id,
        ),
    )
    assert row is not None  # an INSERT ... RETURNING without a conflict clause returns its row
    return cast(int, row["id"])


def _holds_fence(tx: Transaction, fence: HeadFence) -> bool:
    """Whether the fence's operation is still `running` at its attempt, with a share lock on
    the row until the transaction ends. Under READ COMMITTED a lock that waited on a claim's
    update re-checks the committed row, so a claimed row reads as lost."""
    row = tx.fetch_one(
        "SELECT 1 AS held FROM datasets.operation "
        "WHERE id = %s AND state = 'running' AND attempt_count = %s FOR SHARE",
        (fence.operation_id, fence.attempt),
    )
    return row is not None


def _judged_head(tx: Transaction, subject_id: str) -> Mapping[str, object] | None:
    """The subject's head as a head read states it (`_JUDGED_HEADS`), read in `tx` after the
    write that moved it, so a head a write returns equals the one a later read returns."""
    return tx.fetch_one(_JUDGED_HEAD_SELECT, (subject_id,))


def _head(subject_id: str, row: Mapping[str, object]) -> SubjectHead:
    """The head a `_JUDGED_HEADS` row has."""
    labels_incomplete = row.get("labels_incomplete")
    return SubjectHead(
        subject_id=subject_id,
        content_version=cast(str, row["content_version"]),
        confirmed_at=cast(datetime, row["confirmed_at"]),
        materialised_at=cast(datetime, row["materialised_at"]),
        materialisation_id=cast("int | None", row["materialisation_id"]),
        dependencies=cast("Mapping[str, object] | None", row["dependencies"]),
        family=parse_recorded_family(row["family"]),
        labels_incomplete=None if labels_incomplete is None else bool(labels_incomplete),
        mixed_latest_window=_mixed_latest_window(row.get("coverage")),
    )


def _mixed_latest_window(coverage: object) -> bool:
    """Whether a version record's `coverage` stores a `latest` applied window whose start and
    end years differ."""
    if not isinstance(coverage, Mapping):
        return False
    window = cast("Mapping[str, object]", coverage).get("window")
    return (
        isinstance(window, Mapping)
        and window.get("kind") == "latest"
        and window.get("start_year") != window.get("end_year")
    )


class LiveHeadStore:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def advance_head(
        self,
        *,
        materialisation: MaterialisationRecord,
        family: StatedFamily,
        basis: str,
        expected_materialisation_id: int | None,
        fence: HeadFence | None = None,
    ) -> SubjectHead | None:
        now = self._now()
        subject_id = materialisation.subject_id
        content_version = materialisation.content_version
        failure: str | None = None
        sqlstate: str | None = None
        fence_lost = False
        row = None
        try:
            with self._store.transaction() as tx:
                # The fence is the first statement, so the operation row is locked before any
                # write and the transaction writes nothing when the claim has moved on.
                fence_lost = fence is not None and not _holds_fence(tx, fence)
                if not fence_lost:
                    materialisation_id = _insert_materialisation(tx, materialisation, now=now)
                    row = tx.fetch_one(
                        "INSERT INTO datasets.subject_head "
                        "(subject_id, content_version, confirmed_at, materialised_at, "
                        "materialisation_id, dependencies, family) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (subject_id) DO UPDATE SET "
                        "content_version = EXCLUDED.content_version, "
                        "confirmed_at = EXCLUDED.confirmed_at, "
                        "materialised_at = EXCLUDED.materialised_at, "
                        "materialisation_id = EXCLUDED.materialisation_id, "
                        "dependencies = EXCLUDED.dependencies, "
                        "family = EXCLUDED.family "
                        "WHERE datasets.subject_head.materialisation_id "
                        "IS NOT DISTINCT FROM %s "
                        "RETURNING subject_id",
                        (
                            subject_id,
                            content_version,
                            now,
                            now,
                            materialisation_id,
                            dict(materialisation.dependencies),
                            recorded_family_json(
                                RecordedFamily(stated=family, confirmed_at=now, basis=basis)
                            ),
                            expected_materialisation_id,
                        ),
                    )
                    if row is not None:
                        row = _judged_head(tx, subject_id)
        except Exception as exc:
            failure = (
                f"advancing head subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if fence is not None and fence_lost:
            raise HeadFenceLost(fence)
        if row is None:
            # The head names a run other than `expected_materialisation_id`. The caller rereads it.
            return None
        return _head(subject_id, row)

    def confirm_head(
        self, *, subject_id: str, content_version: str, family: StatedFamily, basis: str
    ) -> SubjectHead | None:
        confirmed_at = self._now()
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "UPDATE datasets.subject_head SET confirmed_at = %s, family = %s "
                    "WHERE subject_id = %s AND content_version = %s "
                    "RETURNING subject_id",
                    (
                        confirmed_at,
                        recorded_family_json(
                            RecordedFamily(stated=family, confirmed_at=confirmed_at, basis=basis)
                        ),
                        subject_id,
                        content_version,
                    ),
                )
                if row is not None:
                    row = _judged_head(tx, subject_id)
        except Exception as exc:
            failure = (
                f"confirming head subject_id {subject_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            # No matching head exists at this version.
            return None
        return _head(subject_id, row)

    def read_head(self, subject_id: str) -> SubjectHead | None:
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(_JUDGED_HEAD_SELECT, (subject_id,))
        except Exception as exc:
            failure = f"reading head subject_id {subject_id!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        if row is None:
            return None
        return _head(subject_id, row)

    def read_stored_heads(
        self, spec_ids: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
    ) -> dict[str, StoredHeadRead]:
        asked = list(dict.fromkeys(spec_ids))
        if not asked:
            return {}
        failure: str | None = None
        sqlstate: str | None = None
        reads: dict[str, StoredHeadRead] = {}
        try:
            with self._store.transaction() as tx:
                reads = _stored_heads_in(tx, asked, served_id=served_id)
        except _ServedIdFailed as exc:
            # Not a store failure: raise what resolving the served id raised.
            raise exc.error from None
        except Exception as exc:
            failure = f"reading stored heads of {asked!r} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return reads


def _stored_heads_in(
    tx: Transaction, asked: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
) -> dict[str, StoredHeadRead]:
    """`LiveHeadStore.read_stored_heads` inside `tx`, the asked ids distinct: their stored
    definitions and bindings, the quarantine of every id a stored read of them refuses on, the
    heads of their served ids, and the record and revocations of each head's version, one
    statement each over the whole batch."""
    quarantined, definitions = read_stored_definitions(tx, asked)
    registered = [spec_id for spec_id in asked if spec_id in definitions]
    if not registered:
        return {}
    bound: dict[str, set[str]] = {}
    for row in tx.fetch_all(
        "SELECT posted_spec_id, served_spec_id FROM datasets.spec_alias "
        f"WHERE posted_spec_id IN ({_placeholders(len(registered))})",
        tuple(registered),
    ):
        bound.setdefault(cast(str, row["posted_spec_id"]), set()).add(
            cast(str, row["served_spec_id"])
        )
    served = _served_ids(definitions, registered, served_id=served_id)
    resolved = sorted(set(served.values()) - set(registered))
    if resolved:
        quarantined |= {
            cast(str, row["subject_id"])
            for row in tx.fetch_all(
                "SELECT subject_id FROM datasets.identity_quarantine WHERE id_kind = %s "
                f"AND subject_id IN ({_placeholders(len(resolved))})",
                ("spec", *resolved),
            )
        }
    readable = {
        spec_id: served_id_
        for spec_id, served_id_ in served.items()
        if quarantined.isdisjoint({spec_id, served_id_, *bound.get(spec_id, ())})
    }
    subjects = sorted(set(readable.values()))
    heads = (
        {
            cast(str, row["subject_id"]): _head(cast(str, row["subject_id"]), row)
            for row in tx.fetch_all(
                _JUDGED_HEADS + f"WHERE h.subject_id IN ({_placeholders(len(subjects))})",
                tuple(subjects),
            )
        }
        if subjects
        else {}
    )
    named = sorted({(head.subject_id, head.content_version) for head in heads.values()})
    bases: dict[tuple[str, str], str | None] = {}
    revoked: set[tuple[str, str]] = set()
    if named:
        for row in tx.fetch_all(
            "SELECT subject_id, content_version, base_content_version "
            "FROM datasets.version_record WHERE "
            + " OR ".join(["(subject_id = %s AND content_version = %s)"] * len(named)),
            tuple(value for pair in named for value in pair),
        ):
            key = (cast(str, row["subject_id"]), cast(str, row["content_version"]))
            bases[key] = cast("str | None", row["base_content_version"])
        revoking = sorted({*readable, *subjects})
        versions = sorted(
            {cv for _, cv in named} | {base for base in bases.values() if base is not None}
        )
        revoked = {
            (cast(str, row["subject_id"]), cast(str, row["content_version"]))
            for row in tx.fetch_all(
                "SELECT subject_id, content_version FROM datasets.version_revocation "
                f"WHERE subject_id IN ({_placeholders(len(revoking))}) "
                f"AND content_version IN ({_placeholders(len(versions))})",
                (*revoking, *versions),
            )
        }
    reads: dict[str, StoredHeadRead] = {}
    for spec_id, subject_id in readable.items():
        head = heads.get(subject_id)
        if head is None:
            reads[spec_id] = StoredHeadRead(head=None)
            continue
        key = (subject_id, head.content_version)
        if key not in bases:
            reads[spec_id] = StoredHeadRead(head=head, withdrawn=True)
            continue
        withdrawing = {
            (revoker, cv)
            for revoker in (subject_id, spec_id)
            for cv in (head.content_version, bases[key])
            if cv is not None
        }
        reads[spec_id] = StoredHeadRead(head=head, withdrawn=not revoked.isdisjoint(withdrawing))
    return reads


def delete_aged_file_reads(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Callable[[], datetime] = utc_now,
    batch_size: int = 1_000,
) -> int:
    """Delete the `datasets.file_read` rows whose last read is more than `older_than` ago, so
    the table contains the reads a move facts sweep may still select
    (`operations.move_facts_sweep.FILE_READ_RETENTION`). A later listing of the file writes
    its row again (`LiveVersionLister.mark_files_read`). Each batch of at most `batch_size`
    rows commits in its transaction, and the run stops at the first short batch. The delete
    checks the read's age again on each row it locks, so a listing that writes a fresh read of
    a selected row while the batch runs keeps it. Returns the number of rows deleted.

    Raises:
        DatasetsStoreUnavailable: A batch failed. The batches before it stay deleted.
    """
    cutoff = now() - older_than
    sql = (
        "DELETE FROM datasets.file_read WHERE (subject_id, content_version, artifact_digest) "
        "IN (SELECT subject_id, content_version, artifact_digest FROM datasets.file_read "
        "WHERE read_at < %s LIMIT %s) AND read_at < %s RETURNING subject_id"
    )
    deleted = 0
    while True:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with store.transaction() as tx:
                batch = len(tx.fetch_all(sql, (cutoff, batch_size, cutoff)))
        except Exception as exc:
            failure = f"deleting aged file reads failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        deleted += batch
        if batch < batch_size:
            return deleted


def delete_aged_sum_refusals(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Callable[[], datetime] = utc_now,
    batch_size: int = 1_000,
) -> int:
    """Delete the `datasets.version_sum_refusal` rows recorded more than `older_than` ago, so
    the table has the refusals of that window alone. A read after its row is gone folds the
    sum once more and records it again (`LiveVersionLister.record_sum_refused`). Each batch of
    at most `batch_size` rows commits in its transaction, and the run stops at the first
    short batch. Returns the number of rows deleted.

    Raises:
        DatasetsStoreUnavailable: A batch failed. The batches before it stay deleted.
    """
    cutoff = now() - older_than
    sql = (
        "DELETE FROM datasets.version_sum_refusal WHERE (subject_id, content_version, "
        "options_sha256, rendered_under, fold_version, method_status) IN (SELECT subject_id, "
        "content_version, options_sha256, rendered_under, fold_version, method_status FROM "
        "datasets.version_sum_refusal WHERE recorded_at < %s LIMIT %s) RETURNING subject_id"
    )
    deleted = 0
    while True:
        failure: str | None = None
        sqlstate: str | None = None
        try:
            with store.transaction() as tx:
                batch = len(tx.fetch_all(sql, (cutoff, batch_size)))
        except Exception as exc:
            failure = f"deleting aged sum refusals failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        deleted += batch
        if batch < batch_size:
            return deleted
