"""Builds and publishes the origin catalogue.

A run skips under an ingestion lock or an unchanged build identity, takes a create-only lease,
builds from Spanner and our mixer (reusing unchanged stages), and refuses to publish on any
`Refusal`. Publication is discarded if the import moved during the build. A failed or incomplete UN
read reuses the published UN stage whole, so a UN outage delays no other update and no build has a
partial UN table. An identity refused twice for the same reasons is held, unless the UN read can
account for all of them. A heartbeat is logged on every return, so an alert on its absence catches a
stopped job.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import entry_points
from pathlib import Path
from typing import Final, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.arc_spec import arc_spec
from dfo_data_tools.indexes.origin_catalogue.build.arc_reads import (
    ResolverIndex,
    iter_base_index,
    read_catalogue_arcs,
    read_index_subjects,
    resolver_base_variables,
)
from dfo_data_tools.indexes.origin_catalogue.build.enumerate import (
    EnumerationError,
    build_base_tables,
)
from dfo_data_tools.indexes.origin_catalogue.build.job_identity import (
    ARC_STAGE_RESERVE_SECONDS,
    BASE_ARC_MODULES,
    BASE_INDEX_URI,
    DEFAULT_CYCLE_SECONDS,
    ENUMERATION_MODULES,
    JOB_MODULES,
    MAX_RUN_SECONDS,
    MAX_SOURCE_SUBJECTS,
    PROVENANCE_PROPERTIES,
    PUBLISH_RESERVE_SECONDS,
    REFUSAL_FILE,
    REFUSAL_RETRY_SECONDS,
    SOURCE_NODES_PER_REQUEST,
    STATE_FILE,
    UN_MIRROR_MODULES,
    UN_STAGE_RESERVE_SECONDS,
    USER_AGENT,
    WALK_STAGE_RESERVE_SECONDS,
    WEEK_SECONDS,
    BaseIndexReader,
    BaseTablesBuilder,
    CatalogueBuildError,
    CatalogueGraph,
    CataloguePointerReadError,
    CatalogueRefusedError,
    ProvenanceStage,
    Refusal,
    UnGraph,
    base_tables_key,
    citation_facts,
    identity_inputs,
    iso_week,
    provenance_dataset,
    published_base_tables_key,
    published_un_mirror_key,
    read_dfo_holdings,
    read_parents,
    source_digest,
    title,
    un_mirror_key,
    walk_code,
)
from dfo_data_tools.indexes.origin_catalogue.build.job_stages import (
    UnReadError,
    UnStage,
    dfo_rows,
    provenance_row,
    read_un_stage,
    sources_without_variables,
    successor_refusals,
    un_registry_refusals,
)
from dfo_data_tools.indexes.origin_catalogue.build.walk_table import (
    budget_order,
    read_walk_table,
    walk_without,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import (
    arc_resident_bytes,
    encode_build,
    load_tables,
    read_arc_tables,
    read_build_un_tables,
    read_manifest,
    read_un_mirror,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    DEFAULT_MAX_RESIDENT_BYTES,
    CatalogueArtifactError,
    CataloguePublishDeferred,
    EncodedBuild,
    StagedBuild,
    budget_bytes,
    format_root,
    publish_build,
    stage_build,
)
from dfo_data_tools.indexes.origin_catalogue.serving.card_facts import (
    PROVENANCE_TYPE,
    without_unresolved,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseTables,
    CardFacts,
    CatalogueTableError,
    CatalogueTables,
    ProvenanceRow,
    SourceDocumentation,
    SourceRef,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    DUPLICATE_LONE_NODE_READS_ENV,
    UN_BASE_URL,
    UN_BASE_URL_ENV,
    UN_DUPLICATE_LONE_NODE_READS_ENV,
    duplicate_lone_node_reads_from_env,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    UN_OBSERVATION_GET_URL_BUDGET_BYTES,
    UN_TYPE_ARC_CHUNK_SIZE,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    ArcTables,
    ArcTablesError,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.node_reads import iter_node_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, UN_SYSTEM
from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    Registry,
    RegistryError,
    packaged_registry,
    parse_registry,
    registry_hash,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import (
    CatalogueManifest,
    CataloguePointer,
    UnCarryForward,
    WalkRequest,
    identity_key,
)
from dfo_data_tools.indexes.origin_catalogue.tables.successors import (
    derive_successors,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    UnArc,
    UnGroupCounts,
    UnMirror,
    UnSiteClient,
    registry_exclusions,
    un_site_url,
)
from dfo_data_tools.platform.publication import POINTER_FILE
from dfo_data_tools.platform.publication.jobs import (
    AliasOnlySettings,
    BigQueryReader,
    LiveBigQuery,
    acquire_lease,
    emit,
    new_build_id,
    prune_versions,
    read_import_key_bq,
    release_lease,
    tracked_stamp,
    unpublished_seconds,
)
from dfo_data_tools.platform.publication.reader_formats import check_reader_formats
from dfo_data_tools.platform.publication.uri import (
    join_uri,
    read_uri_bytes,
    read_uri_bytes_and_generation,
    write_uri_bytes,
)

logger = logging.getLogger(__name__)


class JobSettings(AliasOnlySettings):
    """Job settings from the environment, failing fast at construction. Each
    field's `alias` is the only environment variable name read; construct
    by field name to override one. `bq_project` defaults to
    `bq_connection`'s leading segment."""

    model_config = SettingsConfigDict(frozen=True)

    publish_documents: bool = Field(False, alias="DFO_PUBLISH_DOCUMENTS")
    datacommons_service: str | None = Field(None, alias="DATACOMMONS_SERVICE_NAME")
    document_graph_url: str | None = Field(None, alias="GRAPH_DCP_BASE_URL")
    release_uri: str | None = Field(None, alias="GRAPH_RELEASE_URI")
    artifact_uri: str = Field(min_length=1, alias="ORIGIN_CATALOGUE_URI")
    bq_connection: str = Field(min_length=1, alias="ORIGIN_CATALOGUE_BQ_CONNECTION")
    bq_project: str = Field(default="", alias="ORIGIN_CATALOGUE_BQ_PROJECT")
    graph_base_url: str = Field(min_length=1, alias="DATASETS_GRAPH_BASE_URL")
    graph_token: str | None = Field(default=None, alias="DATASETS_GRAPH_TOKEN")
    un_base_url: str = Field(default=UN_BASE_URL, min_length=1, alias=UN_BASE_URL_ENV)
    un_site_url: str = Field(default="", alias="UN_SITE_BASE_URL")
    base_index_uri: str = Field(
        default=BASE_INDEX_URI, min_length=1, alias="ORIGIN_CATALOGUE_BASE_INDEX_URI"
    )
    graph_timeout_seconds: float = Field(
        default=120.0, alias="ORIGIN_CATALOGUE_GRAPH_TIMEOUT_SECONDS"
    )
    cycle_seconds: float = Field(
        default=DEFAULT_CYCLE_SECONDS, alias="ORIGIN_CATALOGUE_CYCLE_SECONDS"
    )
    max_resident_bytes: int = Field(
        default=DEFAULT_MAX_RESIDENT_BYTES, gt=0, alias="ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES"
    )

    @field_validator("graph_token", mode="before")
    @classmethod
    def _empty_token_to_none(cls, value: object) -> object:
        return value or None

    @model_validator(mode="after")
    def _validate_document_service(self) -> Self:
        # File-backed builds can inject a local publication provider. The CLI only supports Graph
        # document publication to cloud storage.
        if not self.publish_documents or self.artifact_uri.startswith("file:"):
            return self
        if not re.fullmatch(
            r"projects/[^/\s]+/locations/[^/\s]+/services/[^/\s]+", self.datacommons_service or ""
        ):
            raise ValueError(
                "DFO_PUBLISH_DOCUMENTS requires DATACOMMONS_SERVICE_NAME in the form "
                "projects/PROJECT/locations/REGION/services/SERVICE"
            )
        return self

    def check_document_inputs(self) -> None:
        """Runs before opening clients or acquiring a lease."""
        if not self.publish_documents or self.artifact_uri.startswith("file:"):
            return
        if not (self.release_uri or "").strip():
            raise ValueError("Graph publication requires GRAPH_RELEASE_URI")
        if (self.document_graph_url or "").rstrip("/") != self.graph_base_url.rstrip("/"):
            raise ValueError(
                "GRAPH_DCP_BASE_URL and DATASETS_GRAPH_BASE_URL must use the same mixer"
            )

    @model_validator(mode="after")
    def _default_bq_project(self) -> Self:
        if not self.bq_project:
            object.__setattr__(self, "bq_project", self.bq_connection.split(".")[0])
        return self

    @model_validator(mode="after")
    def _default_un_site_url(self) -> Self:
        if not self.un_site_url:
            derived = un_site_url(self.un_base_url)
            if derived is None:
                raise ValueError(
                    f"{UN_BASE_URL_ENV} {self.un_base_url!r} does not end in /core/api, so "
                    "UN_SITE_BASE_URL must name the UN site root"
                )
            object.__setattr__(self, "un_site_url", derived)
        return self


def _source_subjects(registry: Registry, graph: CatalogueGraph) -> dict[str, tuple[str, ...]]:
    """Reads the arc from both ends, since the mixer can answer one end and leave it out at the
    other. Raises `CatalogueBuildError` for a truncated list.
    """

    def listed(dcid: str, prop: str) -> tuple[str, ...]:
        page = graph.node_subjects(dcid, property=prop, max_results=MAX_SOURCE_SUBJECTS)
        if page.truncated:
            raise CatalogueBuildError(
                f"{dcid!r} has more than {MAX_SOURCE_SUBJECTS} `<-{prop}` subjects"
            )
        return page.dcids

    # Keyed by dcid in place of a set, which keeps the mixer's order.
    subjects = {
        entry.source: dict.fromkeys(listed(entry.source, "source")) for entry in registry.base
    }
    provenances = listed(PROVENANCE_TYPE, "typeOf")
    # A provenance answered with no arcs is read again alone.
    for provenance, arcs in iter_node_arcs(
        graph,
        provenances,
        arc=arc_spec(("source", "typeOf")),
        per_request=SOURCE_NODES_PER_REQUEST,
    ):
        for target in arcs.get("source", {}).get("nodes", []):
            if target.get("dcid") in subjects:
                subjects[target["dcid"]][provenance] = None
    return {source: tuple(found) for source, found in subjects.items()}


def build_provenance_table(
    *,
    registry: Registry,
    dfo_provenances: frozenset[str],
    graph: CatalogueGraph,
) -> ProvenanceStage:
    """Base rows are the provenances of each registered base source, minus DFO's and the entry's
    exclusions, and DFO rows come from Spanner.
    """
    refusals: list[Refusal] = []
    subjects = _source_subjects(registry, graph)
    to_read = sorted({dcid for dcids in subjects.values() for dcid in dcids} | dfo_provenances)
    arcs = without_unresolved(graph.node_arcs_many(to_read, properties=PROVENANCE_PROPERTIES))
    parents = read_parents(graph, arcs)

    rows: dict[str, ProvenanceRow] = {}
    by_source: dict[str, tuple[str, ...]] = {}
    for entry in registry.base:
        held = [
            dcid
            for dcid in subjects[entry.source]
            if PROVENANCE_TYPE in (arcs.get(dcid) or {}).get("typeOf", ())
        ]
        excluded = {exclusion.provenance for exclusion in entry.exclusions or ()}
        named = excluded | {exclusion.provenance for exclusion in entry.series_exclusions}
        refusals.extend(
            Refusal(
                kind="exclusion_not_held",
                subject=provenance,
                detail=(
                    f"{entry.source} excludes {provenance} or series of it, which it does not hold"
                ),
            )
            for provenance in sorted(named - set(held))
        )
        admitted: list[str] = []
        for provenance in held:
            if provenance in dfo_provenances or provenance in excluded:
                continue
            if provenance in rows:
                logger.warning(
                    "%s is held by %s and %s; its row names the first",
                    provenance,
                    rows[provenance].source.ref,
                    entry.source,
                )
                continue
            dataset = provenance_dataset(arcs.get(provenance), parents)
            row = provenance_row(
                provenance,
                arcs.get(provenance),
                origin=BASE,
                source=SourceRef(ref=entry.source, label=entry.label),
                name=title(provenance, arcs.get(provenance), dataset, parents),
                refusals=refusals,
                dataset=dataset,
            )
            if row is not None:
                rows[provenance] = row
                admitted.append(provenance)
        by_source[entry.source] = tuple(admitted)

    rows.update(
        dfo_rows(
            registry,
            dfo_provenances,
            arcs=arcs,
            parents=parents,
            graph=graph,
            refusals=refusals,
        )
    )
    rows, dataset_facts, source_documentation = citation_facts(graph, rows, arcs, parents)
    return ProvenanceStage(
        rows=rows,
        by_source=by_source,
        dataset_facts=dataset_facts,
        source_documentation=source_documentation,
        refusals=tuple(refusals),
    )


def _read_published(root: str) -> tuple[CataloguePointer | None, str | None]:
    """A malformed pointer returns `(None, generation)`, so publication can replace it. Other read
    failures raise `CataloguePointerReadError`.
    """
    uri = join_uri(root, POINTER_FILE)
    try:
        found = read_uri_bytes_and_generation(uri)
    except Exception as exc:
        raise CataloguePointerReadError(f"couldn't read {uri!r}: {exc}") from exc
    if found is None:
        return None, None
    raw, generation = found
    try:
        return CataloguePointer.from_json(raw), generation
    except ValueError:
        logger.warning("origin_catalogue: current.json at %r is malformed; rebuilding", uri)
        return None, generation


@dataclass(frozen=True, slots=True)
class _CarriedUn:
    rows: Mapping[str, ProvenanceRow]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    blocked_places: frozenset[str]
    read_mirror: Callable[[], UnMirror]
    mirror_key: str | None
    from_build: str

    def copied_mirror(self, key: str) -> UnMirror | None:
        """Unreadable tables are enumerated again."""
        if self.mirror_key != key:
            return None
        try:
            return self.read_mirror()
        except CatalogueArtifactError as exc:
            logger.warning("origin_catalogue: published UN tables unreadable, enumerating: %s", exc)
            return None

    def stage(self, registry: Registry, *, reason: str, refusals: list[Refusal]) -> UnStage:
        """The reused UN rows of agencies `registry` still lists, with current labels and reused
        facts.

        A row whose segment changed, reused tables with other excluded indicators, and agencies the
        registry omits or lists under another provenance are refused, since admission reads the
        tables.
        """
        rows: dict[str, ProvenanceRow] = {}
        for agency in registry.un_system:
            row = self.rows.get(agency.provenance)
            if row is None:
                continue
            if row.segment != agency.segment:
                refusals.append(
                    Refusal(
                        kind="un_carried_segment_mismatch",
                        subject=agency.provenance,
                        detail=(
                            f"{agency.provenance} carries segment {row.segment!r} from build "
                            f"{self.from_build}, and the registry names {agency.segment!r}"
                        ),
                    )
                )
                continue
            rows[agency.provenance] = replace(
                row, source=SourceRef(ref=agency.provenance, label=agency.label), name=agency.label
            )
        try:
            mirror = self.read_mirror()
        except CatalogueArtifactError as exc:
            raise CatalogueBuildError(
                f"{reason}, and the published build's UN tables are unreadable: {exc}"
            ) from exc
        carried, current = mirror.exclusions, registry_exclusions(registry)
        refusals.extend(
            Refusal(
                kind="un_carried_exclusions_mismatch",
                subject=series,
                detail=(
                    f"the UN tables carried from build {self.from_build} exclude {series} as "
                    f"superseded by {carried.get(series)!r}, and the registry names "
                    f"{current.get(series)!r}"
                ),
            )
            for series in sorted(carried.keys() | current.keys())
            if carried.get(series) != current.get(series)
        )
        listed = {agency.segment: agency.provenance for agency in registry.un_system}
        carried_provenance = {
            row.segment: provenance for provenance, row in self.rows.items() if row.segment
        }
        refusals.extend(
            Refusal(
                kind="un_carried_agency_mismatch",
                subject=segment,
                detail=(
                    f"the UN tables carried from build {self.from_build} hold agency segment "
                    f"{segment!r} under provenance {carried_provenance.get(segment)!r}, and the "
                    f"registry lists {listed.get(segment)!r} for it"
                ),
            )
            for segment in sorted(mirror.agencies)
            if listed.get(segment) is None or listed[segment] != carried_provenance.get(segment)
        )
        refs = [entry_ref(row) for row in rows.values()]
        return UnStage(
            rows=rows,
            dataset_facts={ref: self.dataset_facts.get(ref, CardFacts()) for ref in refs},
            source_documentation={
                ref: self.source_documentation.get(ref, SourceDocumentation()) for ref in refs
            },
            blocked_places=self.blocked_places,
            mirror=mirror,
            mirror_source="carried",
            carried_forward=UnCarryForward(from_build=self.from_build, reason=reason),
        )


@dataclass(frozen=True, slots=True)
class _CarriedArcs:
    """`absent` are resolver-index subjects the mixer did not have."""

    base: Mapping[str, tuple[UnArc, ...]]
    absent: frozenset[str]
    walk: Mapping[str, tuple[UnArc, ...]] = field(default_factory=dict)
    walk_labels: Mapping[str, str | None] = field(default_factory=dict)


_NO_CARRIED_ARCS: Final = _CarriedArcs(base={}, absent=frozenset())


@dataclass(frozen=True, slots=True)
class _CarriedBase:
    tables: BaseTables
    read_arcs: Callable[[], ArcTables]
    arcs_current: bool
    walk_selection: tuple[WalkRequest, ...] | None = None

    def arcs(self) -> _CarriedArcs:
        """Nothing when other code read them or they are unreadable, so everything is read again.
        The key has the ISO week, so a subject that gains a node mid-week is read when the week
        turns.
        """
        if not self.arcs_current:
            return _NO_CARRIED_ARCS
        try:
            arcs = self.read_arcs()
        except CatalogueArtifactError as exc:
            logger.warning("origin_catalogue: published arc tables unreadable, reading: %s", exc)
            return _NO_CARRIED_ARCS
        absent = frozenset(node for node, rows in arcs.dfo.items() if not rows)
        if self.walk_selection is None:
            return _CarriedArcs(base=arcs.base, absent=absent)
        return _CarriedArcs(
            base=arcs.base,
            absent=absent,
            walk=arcs.walk,
            walk_labels={dcid: arcs.labels[dcid] for dcid in arcs.walk_targets},
        )


def _load_published(base_uri: str) -> tuple[CatalogueManifest, CatalogueTables] | None:
    """`None` when unreadable, so the build starts afresh. The arc and UN tables are left unread so
    the whole published build is never in memory.
    """
    try:
        return load_tables(base_uri)
    except CatalogueArtifactError as exc:
        logger.warning("origin_catalogue: published build unreadable, building afresh: %s", exc)
        return None


def _carried_base(
    base_uri: str,
    manifest: CatalogueManifest,
    tables: CatalogueTables,
    *,
    key: str,
    base_arc_code: str,
    walk_code: str,
) -> _CarriedBase | None:
    """Reused tables are re-encoded into the new build directory, since a later prune deletes the
    old one.
    """
    if published_base_tables_key(manifest, tables) != key:
        return None
    selection = manifest.walk_pages.selection
    walk_current = (
        manifest.identity_inputs.get("walk_code") == walk_code and selection.sweep_complete
    )
    return _CarriedBase(
        tables=BaseTables(
            base_variables=tables.base_variables,
            provenance_places=tables.provenance_places,
            withheld_variables=tables.withheld_variables,
            topics=tables.topics,
            scan_places=tables.scan_places,
            scan_levels=tables.scan_levels,
        ),
        read_arcs=lambda: read_arc_tables(base_uri, manifest),
        arcs_current=manifest.identity_inputs.get("base_arc_code") == base_arc_code,
        walk_selection=selection.requests if walk_current else None,
    )


def read_carried_un(
    base_uri: str, manifest: CatalogueManifest, tables: CatalogueTables
) -> _CarriedUn:
    earlier = manifest.un_carried_forward
    rows = {pid: row for pid, row in tables.provenances.items() if row.data_commons == UN_SYSTEM}
    refs = {entry_ref(row) for row in rows.values()}
    return _CarriedUn(
        rows=rows,
        dataset_facts={ref: tables.dataset_facts[ref] for ref in refs},
        source_documentation={ref: tables.source_documentation[ref] for ref in refs},
        blocked_places=tables.un_blocked_places,
        read_mirror=lambda: read_un_mirror(base_uri, manifest),
        mirror_key=published_un_mirror_key(manifest),
        from_build=manifest.build_id if earlier is None else earlier.from_build,
    )


def prune_old_versions(base_uri: str, *, now: Callable[[], float] = time.time) -> tuple[str, ...]:
    return prune_versions(
        format_root(base_uri),
        pointer_build_id=lambda raw: CataloguePointer.from_json(raw).build_id,
        grace_seconds=MAX_RUN_SECONDS,
        now=now,
    )


def _prune(base_uri: str, clock: Callable[[], float]) -> None:
    pruned = prune_old_versions(base_uri, now=clock)
    if pruned:
        emit("origin_catalogue_job_pruned", builds=list(pruned))


def _track_stale(
    settings: JobSettings, *, identity: str, published: str | None, clock: Callable[[], float]
) -> None:
    if published == identity:
        return
    behind = unpublished_seconds(
        format_root(settings.artifact_uri), state_file=STATE_FILE, stamp=identity, now=clock()
    )
    if behind > settings.cycle_seconds:
        emit(
            "origin_catalogue_publish_stale",
            reason="identity_unpublished",
            identity=identity,
            published_identity=published,
            seconds_behind=round(behind, 1),
        )


def _track_stale_under_lock(settings: JobSettings, *, clock: Callable[[], float]) -> None:
    """The import key moves during a load, so check the identity the last unlocked run saw."""
    root = format_root(settings.artifact_uri)
    pending = tracked_stamp(root, state_file=STATE_FILE)
    if pending is None:
        return
    published, _ = _read_published(root)
    _track_stale(
        settings,
        identity=pending,
        published=published.identity if published is not None else None,
        clock=clock,
    )


@dataclass(frozen=True, slots=True)
class _RecordedRefusal:
    """`held` says the build before was refused for the same reasons."""

    build_id: str
    refused_at: float
    held: bool
    refusals: tuple[Refusal, ...]

    @property
    def faults(self) -> frozenset[tuple[str, str]]:
        return _faults(self.refusals)


def _faults(refusals: Sequence[Refusal]) -> frozenset[tuple[str, str]]:
    """A refusal's `detail` can include counts, so it is not compared."""
    return frozenset((refusal.kind, refusal.subject) for refusal in refusals)


def _recorded_refusal(root: str, *, identity: str) -> _RecordedRefusal | None:
    """The record only saves work, so an unreadable one is logged and the build runs."""
    uri = join_uri(root, REFUSAL_FILE)
    try:
        record = json.loads(read_uri_bytes(uri))
        if record["identity"] != identity:
            return None
        return _RecordedRefusal(
            build_id=record["build_id"],
            refused_at=float(record["refused_at"]),
            held=record["held"],
            refusals=tuple(Refusal(**refusal) for refusal in record["refusals"]),
        )
    except FileNotFoundError:
        return None
    except Exception:
        logger.warning("origin_catalogue: refusal record %r unreadable", uri, exc_info=True)
        return None


def _raise_held_refusal(
    settings: JobSettings, recorded: _RecordedRefusal, *, identity: str, clock: Callable[[], float]
) -> None:
    """Logs the heartbeat before raising, since no run returns while the identity is held."""
    retry_at = recorded.refused_at + REFUSAL_RETRY_SECONDS
    if not recorded.held or clock() >= retry_at:
        return
    emit(
        "origin_catalogue_job_skipped",
        reason="identity_refused",
        identity=identity,
        build_id=recorded.build_id,
        retry_at=datetime.fromtimestamp(retry_at, UTC).isoformat(),
        refusals=[asdict(refusal) for refusal in recorded.refusals],
    )
    _heartbeat(settings, clock=clock)
    raise CatalogueRefusedError(recorded.refusals)


def _heartbeat(settings: JobSettings, *, clock: Callable[[], float]) -> None:
    """Logs `origin_catalogue_publish_stale` first when the build is older than a week plus one run
    and cycle, as the ISO week in the identity makes a healthy job publish weekly.
    """
    published, _ = _read_published(format_root(settings.artifact_uri))
    if published is None:
        emit("origin_catalogue_job_heartbeat", build_id=None, built_at=None, age_seconds=None)
        return
    try:
        built_at = read_manifest(settings.artifact_uri, published.build_id).built_at
    except CatalogueArtifactError as exc:
        emit(
            "origin_catalogue_job_heartbeat",
            severity="WARNING",
            build_id=published.build_id,
            built_at=None,
            age_seconds=None,
            error=str(exc),
        )
        return
    age = round(clock() - built_at.timestamp(), 1)
    limit = WEEK_SECONDS + MAX_RUN_SECONDS + settings.cycle_seconds
    if age > limit:
        emit(
            "origin_catalogue_publish_stale",
            reason="published_build_age",
            build_id=published.build_id,
            age_seconds=age,
            limit_seconds=limit,
        )
    emit(
        "origin_catalogue_job_heartbeat",
        build_id=published.build_id,
        built_at=built_at.isoformat(),
        age_seconds=age,
    )


def _un_stage_or_carried(
    registry: Registry,
    *,
    un_graph: UnGraph,
    un_group_counts: UnGroupCounts,
    scan_places: Sequence[str],
    carried: _CarriedUn | None,
    mirror_key: str,
    refusals: list[Refusal],
    deadline: float,
) -> UnStage:
    """A fresh stage, or the published one when a UN read fails or is incomplete. With nothing to
    reuse, either fails the build.
    """
    try:
        return read_un_stage(
            registry,
            un_graph=un_graph,
            un_group_counts=un_group_counts,
            scan_places=scan_places,
            refusals=refusals,
            published_mirror=(
                None if carried is None else lambda: carried.copied_mirror(mirror_key)
            ),
            deadline=deadline,
        )
    except UnReadError as exc:
        if carried is None:
            raise CatalogueBuildError(
                f"{exc}, and no published build holds UN rows to carry forward"
            ) from exc
        return carried.stage(registry, reason=str(exc), refusals=refusals)


def _carried_from_build(build_uri: str) -> tuple[_CarriedUn, str]:
    """Checks neither format nor ISO week, so a local build can reuse UN tables without UN reads. The
    reason omits the local path.
    """
    try:
        found = read_build_un_tables(build_uri)
    except CatalogueArtifactError as exc:
        raise CatalogueBuildError(f"--carry-un-from {build_uri!r}: {exc}") from exc
    carried = _CarriedUn(
        rows=found.rows,
        dataset_facts=found.dataset_facts,
        source_documentation=found.source_documentation,
        blocked_places=found.blocked_places,
        read_mirror=lambda: found.mirror,
        mirror_key=None,
        from_build=found.build_id,
    )
    reason = f"--carry-un-from build {found.build_id}, format {found.format_version}"
    return carried, reason


def _published_carries_un(base_uri: str, build_id: str) -> bool:
    """An unreadable manifest counts as reused, so the run rebuilds."""
    try:
        return read_manifest(base_uri, build_id).un_carried_forward is not None
    except CatalogueArtifactError as exc:
        logger.warning("origin_catalogue: published manifest unreadable, rebuilding: %s", exc)
        return True


def _emit_un_carried(un: UnStage, *, retrying: bool, identity: str, build_id: str) -> None:
    assert un.carried_forward is not None
    emit(
        "origin_catalogue_job_un_retry_failed"
        if retrying
        else "origin_catalogue_job_un_carried_forward",
        severity="WARNING",
        identity=identity,
        build_id=build_id,
        from_build=un.carried_forward.from_build,
        reason=un.carried_forward.reason,
    )


@dataclass(frozen=True, slots=True)
class FittedBuild:
    """`dropped` are the walk requests taken out. `walk_bytes` is `None` for a build that fit as it
    came, since measuring it costs another encode.
    """

    build: EncodedBuild
    dropped: tuple[WalkRequest, ...]
    needed_bytes: int
    walk_bytes: int | None
    walk_labels: int


def fit_walk_to_budget(
    encode: Callable[[ArcTables, WalkPages], EncodedBuild],
    *,
    arcs: ArcTables,
    pages: WalkPages,
    max_resident_bytes: int,
    measure: Callable[[ArcTables, WalkPages], int] = arc_resident_bytes,
) -> FittedBuild:
    """The build with the fewest walk families removed that fits `max_resident_bytes`, dropping the
    smallest pages first so the largest cold walks keep their table.

    Raises `CatalogueBuildError` when the build does not fit even without its walk table.
    """
    build = encode(arcs, pages)
    needed = budget_bytes(build.manifest)
    if needed <= max_resident_bytes:
        return FittedBuild(
            build=build,
            dropped=(),
            needed_bytes=needed,
            walk_bytes=None,
            walk_labels=len(arcs.walk_targets),
        )
    fixed = (
        needed - build.manifest.arc_tables.resident_bytes - build.manifest.walk_pages.resident_bytes
    )
    bare = (
        needed
        if not arcs.walk and not pages.pages
        else fixed + measure(*walk_without(arcs, pages, pages.pages))
    )
    if bare > max_resident_bytes:
        raise CatalogueBuildError(
            f"the build needs {bare} bytes in memory with no walk table, over the "
            f"{max_resident_bytes}-byte budget the serving loader enforces"
        )
    del build
    order = budget_order(pages, arcs)
    # `low` takes out too few and `high` enough.
    low, high = 0, len(order)
    while high - low > 1:
        middle = (low + high) // 2
        if fixed + measure(*walk_without(arcs, pages, order[:middle])) <= max_resident_bytes:
            high = middle
        else:
            low = middle
    dropped = tuple(order[:high])
    kept_arcs, kept_pages = walk_without(arcs, pages, dropped)
    build = encode(kept_arcs, kept_pages)
    fitted = budget_bytes(build.manifest)
    if fitted > max_resident_bytes:
        raise CatalogueBuildError(
            f"the build needs {fitted} bytes in memory after taking {len(dropped)} walk "
            f"families out, over the {max_resident_bytes}-byte budget"
        )
    return FittedBuild(
        build=build,
        dropped=dropped,
        needed_bytes=needed,
        walk_bytes=fitted - bare,
        walk_labels=len(kept_arcs.walk_targets),
    )


def run(
    settings: JobSettings,
    *,
    bq: BigQueryReader,
    graph: GraphClient,
    un_graph: UnGraph,
    un_group_counts: UnGroupCounts,
    build_base_tables: BaseTablesBuilder,
    read_base_index: BaseIndexReader,
    registry_raw: bytes,
    clock: Callable[[], float] = time.time,
    carry_un_from: str | None = None,
) -> None:
    """One job run.

    Raises `CatalogueRefusedError` for a refused or held build. Other skips, discards and lost races
    return. `carry_un_from` serves local runs only and raises `CatalogueBuildError` unless the build
    publishes to `file://`.
    """
    settings.check_document_inputs()
    _build(
        settings,
        bq=bq,
        graph=graph,
        un_graph=un_graph,
        un_group_counts=un_group_counts,
        build_base_tables=build_base_tables,
        read_base_index=read_base_index,
        registry_raw=registry_raw,
        clock=clock,
        carry_un_from=carry_un_from,
    )
    _heartbeat(settings, clock=clock)


def _build(
    settings: JobSettings,
    *,
    bq: BigQueryReader,
    graph: GraphClient,
    un_graph: UnGraph,
    un_group_counts: UnGroupCounts,
    build_base_tables: BaseTablesBuilder,
    read_base_index: BaseIndexReader,
    registry_raw: bytes,
    clock: Callable[[], float],
    carry_un_from: str | None,
) -> None:
    if carry_un_from is not None and urlsplit(settings.artifact_uri).scheme != "file":
        raise CatalogueBuildError(
            f"--carry-un-from serves local builds only, and the catalogue URI "
            f"{settings.artifact_uri!r} is not file://"
        )
    connection = settings.bq_connection
    import_key = read_import_key_bq(bq, connection=connection)
    if import_key is None:
        raise CatalogueBuildError("IngestionHistory has no row to key the build on")
    if import_key.lock_owner is not None:
        emit("origin_catalogue_job_skipped", reason="ingestion_lock_held")
        _track_stale_under_lock(settings, clock=clock)
        return

    registry = parse_registry(registry_raw)
    registry_digest = registry_hash(registry_raw)
    week = iso_week(datetime.fromtimestamp(clock(), UTC))
    enumeration_code = source_digest(ENUMERATION_MODULES)
    base_arc_code = source_digest(BASE_ARC_MODULES)
    un_mirror_code = source_digest(UN_MIRROR_MODULES)
    current_walk_code = walk_code()
    inputs = identity_inputs(
        registry_digest=registry_digest,
        dfo_stamp=import_key.stamp,
        week=week,
        job_code=source_digest(JOB_MODULES),
        enumeration_code=enumeration_code,
        base_arc_code=base_arc_code,
        un_mirror_code=un_mirror_code,
        walk_code=current_walk_code,
        base_index=settings.base_index_uri,
    )
    identity = identity_key(inputs)

    root = format_root(settings.artifact_uri)
    published, published_generation = _read_published(root)
    published_identity = published.identity if published is not None else None
    _track_stale(settings, identity=identity, published=published_identity, clock=clock)
    if not import_key.buildable:
        emit("origin_catalogue_job_skipped", reason="import_not_successful", identity=identity)
        return
    retrying_un = False
    if published is not None and published.identity == identity:
        if not _published_carries_un(settings.artifact_uri, published.build_id):
            emit("origin_catalogue_job_noop", identity=identity)
            _prune(settings.artifact_uri, clock)
            return
        retrying_un = True

    build_id = new_build_id()
    lease = acquire_lease(root, build_id=build_id, ttl_seconds=MAX_RUN_SECONDS, now=clock)
    if lease is None:
        emit("origin_catalogue_job_skipped", reason="lease_held", identity=identity)
        return
    started = time.monotonic()
    try:
        # Read under the lease, so a run that waited out a refused build sees its record.
        recorded = _recorded_refusal(root, identity=identity)
        if recorded is not None:
            _raise_held_refusal(settings, recorded, identity=identity, clock=clock)
        un_deadline = started + MAX_RUN_SECONDS - PUBLISH_RESERVE_SECONDS
        walk_deadline = un_deadline - UN_STAGE_RESERVE_SECONDS
        arc_deadline = walk_deadline - WALK_STAGE_RESERVE_SECONDS
        published_build = _load_published(settings.artifact_uri) if published else None
        carried_un = (
            read_carried_un(settings.artifact_uri, *published_build) if published_build else None
        )
        un_refusals: list[Refusal] = []

        def read_un(scan_places: Sequence[str]) -> UnStage:
            if carry_un_from is not None:
                from_build, reason = _carried_from_build(carry_un_from)
                return from_build.stage(registry, reason=reason, refusals=un_refusals)
            return _un_stage_or_carried(
                registry,
                un_graph=un_graph,
                un_group_counts=un_group_counts,
                scan_places=scan_places,
                carried=carried_un,
                mirror_key=un_mirror_key(
                    registry_digest=registry_digest, week=week, un_mirror_code=un_mirror_code
                ),
                refusals=un_refusals,
                deadline=un_deadline,
            )

        # A retry reads the UN first, so a UN still down costs no other reads.
        un: UnStage | None = None
        un_scan_places: tuple[str, ...] | None = None
        if retrying_un and published_build is not None:
            un_scan_places = published_build[1].scan_places
            un = read_un(un_scan_places)
            if un.carried_forward is not None:
                _emit_un_carried(un, retrying=True, identity=identity, build_id=build_id)
                return

        dfo = read_dfo_holdings(bq, connection=connection)
        stage = build_provenance_table(
            registry=registry, dfo_provenances=dfo.provenances, graph=graph
        )
        base_rows = stage.base_rows
        key = base_tables_key(
            registry_digest=registry_digest,
            base_provenances=base_rows,
            dfo_provenances=stage.dfo_ids,
            week=week,
            enumeration_code=enumeration_code,
        )
        carried_base = (
            _carried_base(
                settings.artifact_uri,
                *published_build,
                key=key,
                base_arc_code=base_arc_code,
                walk_code=current_walk_code,
            )
            if published_build
            else None
        )
        del published_build
        if carried_base is None:
            base = build_base_tables(
                graph=graph,
                registry=registry,
                admitted_base_provenances=base_rows,
                dfo_provenances=stage.dfo_ids,
                deadline=arc_deadline - ARC_STAGE_RESERVE_SECONDS,
            )
        else:
            base = carried_base.tables
        index_subjects = read_index_subjects(bq, connection=connection)
        resolver_index = ResolverIndex(
            ours=index_subjects.subjects,
            unedged=index_subjects.unedged,
            base=resolver_base_variables(
                read_base_index(settings.base_index_uri),
                topics=base.topics,
            ),
        )
        carried_arcs = carried_base.arcs() if carried_base is not None else _NO_CARRIED_ARCS
        arcs = read_catalogue_arcs(
            bq,
            connection=connection,
            observed=dfo.variables,
            base_variables=base.base_variables,
            resolver_index=resolver_index,
            carried_base=carried_arcs.base,
            carried_absent=carried_arcs.absent,
            withheld=base.withheld_variables,
            graph=graph,
            deadline=arc_deadline,
        )
        walk = read_walk_table(
            graph,
            tables=arcs.tables,
            selection=carried_base.walk_selection if carried_base is not None else None,
            carried_rows=carried_arcs.walk,
            carried_labels=carried_arcs.walk_labels,
            deadline=walk_deadline,
        )
        # The new tables share the reused rows, so the decoded published tables can go.
        del carried_arcs
        index_presence = arcs.index_presence
        arc_counts = {
            "dfo_variables_without_node": sorted(arcs.dfo.without_node),
            "base_arcs_read": arcs.base_read,
            "base_arcs_carried": arcs.base_carried,
            "arc_target_labels_read": arcs.labels_read,
            "resolver_index_absent": arcs.index_absent,
            "resolver_index_held_by_mixer": arcs.index_held_by_mixer,
            "resolver_index_base": arcs.index_base,
            "resolver_index_carried": index_presence.carried,
            "resolver_index_read": index_presence.read,
        }
        del arcs
        if un is None or un_scan_places != base.scan_places:
            # The UN stage probes the scan places the build publishes.
            un_refusals.clear()
            un = read_un(base.scan_places)
        refusals = [*stage.refusals, *un_refusals]
        refusals.extend(
            un_registry_refusals(registry, dfo_provenances=dfo.provenances, un_rows=un.rows)
        )
        without_variables = sources_without_variables(stage.by_source, base)
        refusals.extend(without_variables)
        successors = derive_successors(
            registry,
            withheld_variables=base.withheld_variables,
            dfo_variables=dfo.variables,
            mirror=un.mirror,
        )
        refusals.extend(successor_refusals(successors, un.mirror))

        def import_moved() -> str | None:
            current = read_import_key_bq(bq, connection=connection)
            if current is not None and current.lock_owner is not None:
                return "ingestion_lock_acquired_during_build"
            if current is None or not current.buildable or current.stamp != import_key.stamp:
                return "fingerprint_moved_during_build"
            return None

        if refusals:
            emit(
                "origin_catalogue_job_refused",
                identity=identity,
                build_id=build_id,
                refusals=[asdict(refusal) for refusal in refusals],
            )
            # A refusal an unsuccessful UN read can account for in full is never held.
            un_answered = un.carried_forward is None and not un.incomplete
            held = (
                bool(un_answered or stage.refusals or without_variables)
                and recorded is not None
                and recorded.faults == _faults(refusals)
            )
            try:
                # A build that a load overlapped says nothing about the data the load leaves.
                if import_moved() is None:
                    record = {
                        "identity": identity,
                        "build_id": build_id,
                        "refused_at": clock(),
                        "held": held,
                        "refusals": [asdict(refusal) for refusal in refusals],
                    }
                    write_uri_bytes(
                        join_uri(root, REFUSAL_FILE), json.dumps(record).encode("utf-8")
                    )
            except Exception:
                # The record only saves work, so the refusal is raised without it.
                logger.warning(
                    "origin_catalogue: the refusal of %s was not recorded", identity, exc_info=True
                )
            raise CatalogueRefusedError(refusals)
        if un.carried_forward is not None:
            _emit_un_carried(un, retrying=retrying_un, identity=identity, build_id=build_id)
            if retrying_un:
                return

        def import_still_current() -> bool:
            reason = import_moved()
            if reason is not None:
                emit("origin_catalogue_job_discarded", reason=reason, identity=identity)
            return reason is None

        if not import_still_current():
            return

        tables = CatalogueTables(
            provenances={**stage.rows, **un.rows},
            dfo_variables=dfo.variables,
            base_variables=base.base_variables,
            provenance_places=base.provenance_places,
            withheld_variables=base.withheld_variables,
            topics=base.topics,
            scan_places=base.scan_places,
            scan_levels=base.scan_levels,
            dataset_facts={**stage.dataset_facts, **un.dataset_facts},
            source_documentation={**stage.source_documentation, **un.source_documentation},
            un_blocked_places=un.blocked_places,
            superseded=successors.rows,
        )
        built_at = datetime.fromtimestamp(clock(), UTC)
        build_seconds = time.monotonic() - started

        def encode(walk_arcs: ArcTables, walk_pages: WalkPages) -> EncodedBuild:
            return encode_build(
                tables,
                build_id=build_id,
                built_at=built_at,
                build_seconds=build_seconds,
                identity_inputs=inputs,
                registry_hash=registry_digest,
                un_carried_forward=un.carried_forward,
                un_mirror=un.mirror,
                arcs=walk_arcs,
                index_presence=index_presence,
                ingestion=import_key.newest.ingestion,
                walk_pages=walk_pages,
                walk_selection=walk.selection,
            )

        fitted = fit_walk_to_budget(
            encode,
            arcs=walk.arcs,
            pages=walk.pages,
            max_resident_bytes=settings.max_resident_bytes,
        )
        build = fitted.build
        if fitted.dropped:
            emit(
                "origin_catalogue_job_walk_trimmed",
                identity=identity,
                build_id=build_id,
                max_resident_bytes=settings.max_resident_bytes,
                needed_bytes=fitted.needed_bytes,
                resident_bytes=budget_bytes(build.manifest),
                walk_families_dropped=[
                    {
                        "dcid": request.dcid,
                        "property": request.property,
                        "filters": dict(request.filters),
                    }
                    for request in fitted.dropped
                ],
            )
        published_build_landed = _try_publish(
            settings,
            build,
            expected_generation=published_generation,
            started=started,
            import_still_current=import_still_current,
        )
        if published_build_landed is None:
            if published_generation is not None and settings.publish_documents:
                _prune(settings.artifact_uri, clock)
            return
        if not published_build_landed:
            emit(
                "origin_catalogue_job_lost_publish_race",
                identity=identity,
                build_id=build_id,
                published_generation=published_generation,
            )
            return
        emit(
            "origin_catalogue_job_published",
            identity=identity,
            build_id=build_id,
            base_tables="carried" if carried_base is not None else "built",
            row_counts=dict(build.manifest.row_counts),
            dfo_pairs=dfo.pairs,
            arc_row_counts=dict(build.manifest.arc_tables.row_counts),
            arc_resident_bytes=build.manifest.arc_tables.resident_bytes,
            **arc_counts,
            un_blocked_places=sorted(un.blocked_places),
            un_carried_from=(
                un.carried_forward.from_build if un.carried_forward is not None else None
            ),
            un_mirror=un.mirror_source,
            un_row_counts=dict(build.manifest.un_mirror.row_counts),
            un_resident_bytes=build.manifest.un_mirror.resident_bytes,
            family_row_counts=dict(build.manifest.families.row_counts),
            family_resident_bytes=build.manifest.families.resident_bytes,
            walk_families=walk.families,
            walk_swept=walk.swept,
            walk_selected=len(walk.selection.requests),
            walk_sweep_complete=walk.selection.sweep_complete,
            walk_pages=build.manifest.walk_pages.row_counts["walk_pages"],
            walk_left_out=walk.left_out,
            walk_trimmed=len(fitted.dropped),
            walk_rows_read=walk.rows_read,
            walk_rows_carried=walk.rows_carried,
            walk_labels_read=walk.labels_read,
            walk_reverse_reads=walk.reverse_reads,
            walk_node_requests=walk.node_requests,
            walk_seconds=round(walk.seconds, 1),
            walk_pages_resident_bytes=build.manifest.walk_pages.resident_bytes,
            walk_arc_rows=build.manifest.arc_tables.row_counts["walk_arcs"],
            walk_labels=fitted.walk_labels,
            walk_resident_bytes=fitted.walk_bytes,
            successors={
                name: count
                for name, count in asdict(successors).items()
                if name not in {"rows", "ambiguous"}
            },
            overlaps=len(build.manifest.overlaps),
            resident_bytes=build.manifest.resident_bytes,
            total_resident_bytes=budget_bytes(build.manifest),
            max_resident_bytes=settings.max_resident_bytes,
            build_seconds=round(build.manifest.build_seconds, 1),
        )
    finally:
        if not release_lease(root, lease):
            logger.warning("origin_catalogue: lease for %s was reclaimed before release", build_id)
    _prune(settings.artifact_uri, clock)


def _try_publish(
    settings: JobSettings,
    build: EncodedBuild,
    *,
    expected_generation: str | None,
    started: float,
    import_still_current: Callable[[], bool] | None = None,
) -> bool | None:
    """`None` means a discard or deferral, distinct from losing a pointer race. With no current
    catalogue there is nothing to verify, so wait for the release tick while reserving time to
    publish.
    """
    candidate = stage_build(settings.artifact_uri, build) if settings.publish_documents else build
    deadline = started + MAX_RUN_SECONDS
    wait_until = min(time.monotonic() + 300, deadline - PUBLISH_RESERVE_SECONDS)
    while True:
        try:
            return _publish(
                settings,
                candidate,
                expected_generation=expected_generation,
                deadline=deadline,
                import_still_current=import_still_current,
            )
        except CataloguePublishDeferred as exc:
            fields = {"reason": exc.reason, "build_id": build.manifest.build_id}
            if (
                expected_generation is not None
                or exc.reason
                not in {
                    "release_lease_held",
                    "release_pointer_moved",
                    "release_pointer_missing",
                    "serving_revision_moved",
                }
                or time.monotonic() + 30 > wait_until
            ):
                emit("origin_catalogue_job_skipped", **fields)
                return None
            emit("origin_catalogue_job_waiting", **fields)
            time.sleep(30)


def _publish(
    settings: JobSettings,
    build: EncodedBuild | StagedBuild,
    *,
    expected_generation: str | None,
    deadline: float | None = None,
    import_still_current: Callable[[], bool] | None = None,
) -> bool | None:
    """Keeps immutable uploads outside the release lease, including on retries."""
    uri = settings.artifact_uri
    if not settings.publish_documents:
        return publish_build(uri, build, expected_generation=expected_generation)

    staged = build if isinstance(build, StagedBuild) else stage_build(uri, build)
    (provider,) = entry_points(group="dfo.catalogue", name="prepare")
    with provider.load()(
        staged.build,
        graph_base_url=settings.graph_base_url,
        ttl_seconds=PUBLISH_RESERVE_SECONDS,
        datacommons_service=settings.datacommons_service,
    ) as check_release:
        # Preparation reads the live mixer on each attempt, so recheck ingestion after it.
        if import_still_current is not None and not import_still_current():
            return None

        def before_commit() -> None:
            check_release()
            # A staged build must still be within the catalogue lease and pruning grace.
            if deadline is not None and time.monotonic() >= deadline:
                raise CataloguePublishDeferred("catalogue_lease_expired", "No safe time to publish")

        return publish_build(
            uri, staged, expected_generation=expected_generation, before_commit=before_commit
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dfo_data_tools.indexes.origin_catalogue.build.job"
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        help="publish under this local directory in place of ORIGIN_CATALOGUE_URI",
    )
    parser.add_argument(
        "--carry-un-from",
        type=Path,
        help=(
            "carry the UN rows, refused places and UN tables of this build directory, of any "
            "format, into the build in place of reading the UN deployment; local builds only"
        ),
    )
    args = parser.parse_args(argv)
    check_reader_formats()
    logging.basicConfig(level=logging.INFO)
    overrides = {"artifact_uri": args.local_dir.resolve().as_uri()} if args.local_dir else {}
    settings = JobSettings(**overrides)
    if settings.artifact_uri.startswith("file:") and settings.publish_documents:
        parser.error("Local catalogue builds require DFO_PUBLISH_DOCUMENTS=false")

    settings.check_document_inputs()
    bq = LiveBigQuery(project=settings.bq_project)
    graph = GraphClient(
        base_url=settings.graph_base_url,
        token=settings.graph_token,
        timeout=settings.graph_timeout_seconds,
        user_agent=USER_AGENT,
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(DUPLICATE_LONE_NODE_READS_ENV),
    )
    un_graph = GraphClient(
        base_url=settings.un_base_url,
        timeout=settings.graph_timeout_seconds,
        user_agent=USER_AGENT,
        observation_get_url_budget_bytes=UN_OBSERVATION_GET_URL_BUDGET_BYTES,
        type_arc_chunk_size=UN_TYPE_ARC_CHUNK_SIZE,
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(
            UN_DUPLICATE_LONE_NODE_READS_ENV
        ),
    )
    un_site = UnSiteClient(
        site_url=settings.un_site_url,
        timeout=settings.graph_timeout_seconds,
        user_agent=USER_AGENT,
    )
    with graph, un_graph, closing(un_site):
        try:
            run(
                settings,
                bq=bq,
                graph=graph,
                un_graph=un_graph,
                un_group_counts=un_site,
                build_base_tables=build_base_tables,
                read_base_index=iter_base_index,
                registry_raw=packaged_registry().read_bytes(),
                carry_un_from=(
                    args.carry_un_from.resolve().as_uri() if args.carry_un_from else None
                ),
            )
        except (
            ArcTablesError,
            CatalogueBuildError,
            CataloguePointerReadError,
            CatalogueTableError,
            EnumerationError,
            GraphReadError,
            RegistryError,
        ) as exc:
            emit("origin_catalogue_job_failed", error=str(exc))
            logger.error("origin catalogue job failed: %s", exc)
            return 1
        except CatalogueRefusedError as exc:
            logger.error("origin catalogue job %s", exc)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "JobSettings",
    "build_provenance_table",
    "main",
    "prune_old_versions",
    "run",
]
