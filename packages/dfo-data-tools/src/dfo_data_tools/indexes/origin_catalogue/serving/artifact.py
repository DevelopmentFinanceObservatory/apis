"""Writes and reads a published origin catalogue build: small tables as JSON, large ones as Parquet,
with `manifest.json` written last so a build directory with one is complete.

The manifest records each file's SHA-256 and the loader refuses a mismatch, so no file from another
build or edited by hand loads. `encode_build` decodes what it encodes, so a build the job can
publish is one the loader accepts. Changing a file's encoding affects `read_build_un_tables`, which
reads UN files across formats.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any, Final

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    ALL_FILES,
    ARC_ROWS_SCHEMA,
    ARC_TABLE_TARGETS_SCHEMA,
    ARC_TABLES_FILES,
    ARC_TARGETS_SCHEMA,
    BASE_VARIABLES_SCHEMA,
    FAMILY_FILES,
    FILES,
    PROVENANCE_PLACES_SCHEMA,
    SUPERSEDED_VARIABLES_SCHEMA,
    TOPICS_SCHEMA,
    UN_EXCLUDED_VARIABLES_SCHEMA,
    UN_FACTS_FORMAT,
    UN_MIRROR_FILES,
    UN_VARIABLES_SCHEMA,
    VARIABLE_SCHEMA,
    WALK_FILES,
    BuildUnTables,
    CatalogueArtifactError,
    CatalogueTooLargeError,
    EncodedBuild,
    arc_row_counts,
    bitset_width,
    budget_bytes,
    check_arc_scope,
    check_walk_pages,
    checked_walk_bytes,
    decode_family_tables,
    decode_walk_pages,
    encode_arc_tables,
    encode_base_variables,
    encode_dataset_facts,
    encode_families,
    encode_parquet,
    encode_provenance_places,
    encode_provenances,
    encode_scan,
    encode_source_documentation,
    encode_un_mirror,
    encode_variables,
    encode_walk_pages,
    family_row_counts,
    format_root,
    parquet_rows,
    resident_bytes,
    row_counts,
    un_entries,
    un_row_counts,
    walk_pages_from,
    walk_row_counts,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseVariable,
    CardFacts,
    CatalogueSnapshot,
    CatalogueTableError,
    CatalogueTables,
    DatasetRef,
    Licence,
    ProvenanceRow,
    SourceDocumentation,
    SourceRef,
    UnTables,
    entry_ref,
    without_series,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    EMPTY_ARC_TABLES,
    EMPTY_WALK_PAGES,
    ArcTables,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import (
    FamilyTables,
    family_tables,
    summarise_table,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    ORIGINS,
    UN_SYSTEM,
    DataCommons,
)
from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry
from dfo_data_tools.indexes.origin_catalogue.tables.schema import (
    ARC_TARGETS_FILE,
    BASE_ARCS_FILE,
    BASE_VARIABLES_FILE,
    CATALOGUE_FORMAT_VERSION,
    DATASET_FACTS_FILE,
    DFO_ARCS_FILE,
    DFO_VARIABLES_FILE,
    FAMILIES_FILE,
    MANIFEST_FILE,
    NO_INDEX_PRESENCE,
    NO_WALK_SELECTION,
    PROVENANCE_PLACES_FILE,
    PROVENANCES_FILE,
    SCAN_FILE,
    SCHEMA_ARCS_FILE,
    SOURCE_DOCUMENTATION_FILE,
    SUPERSEDED_VARIABLES_FILE,
    TOPICS_FILE,
    UN_ARCS_FILE,
    UN_EXCLUDED_VARIABLES_FILE,
    UN_FILE,
    UN_MIRROR_FILE,
    UN_TOPICS_FILE,
    UN_VARIABLES_FILE,
    WALK_ARCS_FILE,
    WALK_PAGES_FILE,
    WITHHELD_VARIABLES_FILE,
    ArcTablesManifest,
    CatalogueManifest,
    CataloguePointer,
    FamilyTablesManifest,
    IndexPresence,
    ScanLevel,
    UnCarryForward,
    UnMirrorManifest,
    WalkPagesManifest,
    WalkSelection,
    agency_counts_from_json,
)
from dfo_data_tools.indexes.origin_catalogue.tables.successors import unheld_successors
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    EMPTY_UN_MIRROR,
    UnArc,
    UnMirror,
    UnVariable,
    foreign_variables,
)
from dfo_data_tools.platform.publication import POINTER_FILE, VERSIONS_PREFIX
from dfo_data_tools.platform.publication.jobs import Ingestion
from dfo_data_tools.platform.publication.uri import (
    join_uri,
    read_uri_bytes,
)
from dfo_data_tools.platform.runtime.executor import map_in_threads
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

logger = logging.getLogger(__name__)

READ_WORKERS: Final[int] = 8
"""Most files are small, so each read is mostly one round trip."""


def encode_build(
    tables: CatalogueTables,
    *,
    build_id: str,
    built_at: datetime,
    build_seconds: float,
    identity_inputs: Mapping[str, str],
    registry_hash: str,
    un_carried_forward: UnCarryForward | None = None,
    un_mirror: UnMirror = EMPTY_UN_MIRROR,
    arcs: ArcTables = EMPTY_ARC_TABLES,
    index_presence: IndexPresence = NO_INDEX_PRESENCE,
    ingestion: Ingestion | None = None,
    walk_pages: WalkPages = EMPTY_WALK_PAGES,
    walk_selection: WalkSelection = NO_WALK_SELECTION,
) -> EncodedBuild:
    """Encodes the tables, family tables and manifest.

    Family tables read the `dfo` and `base` arc tables alone, so `walk` changes none. One decoded
    copy is alive at a time. Refuses, with `CatalogueArtifactError`, arc tables that disagree with
    the listed variables and walk pages whose subjects no arc table has.
    """
    if built_at.tzinfo is None:
        raise ValueError(f"built_at {built_at!r} has no UTC offset")
    label = f"build {build_id!r} before publication"
    check_arc_scope(tables, arcs, label=label)
    check_walk_pages(arcs, walk_pages, label=label)
    families = family_tables(dfo=arcs.dfo, base=arcs.base, un=un_mirror)
    files = {
        PROVENANCES_FILE: encode_provenances(tables.provenances),
        DFO_VARIABLES_FILE: encode_variables(tables.dfo_variables),
        BASE_VARIABLES_FILE: encode_base_variables(tables),
        PROVENANCE_PLACES_FILE: encode_provenance_places(tables),
        WITHHELD_VARIABLES_FILE: encode_variables(tables.withheld_variables),
        TOPICS_FILE: encode_parquet(
            pa.table(
                {
                    "topic": sorted(tables.topics),
                    "leaves": [list(tables.topics[t]) for t in sorted(tables.topics)],
                },
                schema=TOPICS_SCHEMA,
            )
        ),
        SCAN_FILE: encode_scan(tables),
        UN_FILE: json.dumps(
            {"blocked_places": sorted(tables.un_blocked_places)}, sort_keys=True
        ).encode("utf-8"),
        DATASET_FACTS_FILE: encode_dataset_facts(tables.dataset_facts),
        SOURCE_DOCUMENTATION_FILE: encode_source_documentation(tables.source_documentation),
        SUPERSEDED_VARIABLES_FILE: encode_parquet(
            pa.table(
                {
                    "variable": sorted(tables.superseded),
                    "successor": [tables.superseded[v] for v in sorted(tables.superseded)],
                },
                schema=SUPERSEDED_VARIABLES_SCHEMA,
            )
        ),
        **encode_un_mirror(un_mirror),
        **encode_arc_tables(arcs),
        FAMILIES_FILE: encode_families(families),
        WALK_PAGES_FILE: encode_walk_pages(walk_pages),
    }
    tables_bytes = resident_bytes(_decode_tables(files, label=label))
    un_bytes = _checked_un_bytes(files, un_mirror, label=label)
    arc_bytes = _checked_arc_bytes(files, arcs, label=label)
    family_bytes = _checked_family_bytes(files, families, label=label)
    walk_bytes = checked_walk_bytes(files, walk_pages, label=label)
    manifest_files = ALL_FILES
    manifest = CatalogueManifest(
        build_id=build_id,
        built_at=built_at,
        build_seconds=build_seconds,
        identity_inputs=dict(identity_inputs),
        registry_hash=registry_hash,
        row_counts=row_counts(tables),
        resident_bytes=tables_bytes,
        overlaps=tuple(sorted(tables.dfo_variables & tables.base_variables.keys())),
        files=manifest_files,
        file_sha256={
            logical: hashlib.sha256(files[name]).hexdigest()
            for logical, name in manifest_files.items()
        },
        un_carried_forward=un_carried_forward,
        un_mirror=UnMirrorManifest(
            row_counts=un_row_counts(un_mirror),
            agencies=dict(un_mirror.agencies),
            resident_bytes=un_bytes,
        ),
        arc_tables=ArcTablesManifest(
            row_counts=arc_row_counts(arcs),
            resident_bytes=arc_bytes,
            index_presence=index_presence,
        ),
        families=FamilyTablesManifest(
            row_counts=family_row_counts(families), resident_bytes=family_bytes
        ),
        walk_pages=WalkPagesManifest(
            row_counts=walk_row_counts(walk_pages),
            resident_bytes=walk_bytes,
            selection=walk_selection,
        ),
        ingestion=ingestion,
    )
    return EncodedBuild(manifest=manifest, files=files)


def arc_resident_bytes(arcs: ArcTables, walk_pages: WalkPages) -> int:
    """Must measure as `encode_build` does, since a change in walk families changes a build's total
    by exactly the change in this value.
    """
    label = "arc tables being measured"
    arc_bytes = resident_bytes(decode_arc_tables(encode_arc_tables(arcs), label=label))
    walk_files = {WALK_PAGES_FILE: encode_walk_pages(walk_pages)}
    return arc_bytes + resident_bytes(decode_walk_pages(walk_files, label=label))


def _checked_un_bytes(files: Mapping[str, bytes], un_mirror: UnMirror, *, label: str) -> int:
    decoded = decode_un_mirror(files, label=label)
    if decoded != un_mirror:
        raise CatalogueArtifactError(f"{label}: the UN tables do not decode to what was encoded")
    return resident_bytes(decoded)


def _checked_arc_bytes(files: Mapping[str, bytes], arcs: ArcTables, *, label: str) -> int:
    decoded = decode_arc_tables(files, label=label)
    if decoded != arcs:
        raise CatalogueArtifactError(f"{label}: the arc tables do not decode to what was encoded")
    return resident_bytes(decoded)


def _checked_family_bytes(files: Mapping[str, bytes], families: FamilyTables, *, label: str) -> int:
    decoded = decode_family_tables(files, label=label)
    if decoded != families:
        raise CatalogueArtifactError(
            f"{label}: the family tables do not decode to what was encoded"
        )
    return resident_bytes(decoded)


def load_catalogue(
    base_uri: str, *, max_resident_bytes: int | None = None, un_system_enabled: bool = True
) -> CatalogueSnapshot:
    """Loads the build `current.json` names.

    Raises `CatalogueArtifactError` for any missing, malformed or inconsistent file, and
    `CatalogueTooLargeError`, before reading any table, past `max_resident_bytes`, which does not
    count the base family summaries. The registry's excluded series are removed after the checks, so
    they apply to builds published before the registry named them.
    """
    prefix, manifest = _read_build_manifest(base_uri, max_resident_bytes=max_resident_bytes)
    files = _read_files(prefix, manifest, ALL_FILES)
    return _decode_catalogue(prefix, manifest, files, un_system_enabled)


def candidate_catalogue(build: EncodedBuild, *, un_system_enabled: bool) -> CatalogueSnapshot:
    return _decode_catalogue("candidate", build.manifest, dict(build.files), un_system_enabled)


def _decode_catalogue(
    prefix: str, manifest: CatalogueManifest, files: dict[str, bytes], un_system_enabled: bool
) -> CatalogueSnapshot:
    # No group's raw bytes outlive its decode.
    tables = _tables_from(prefix, manifest, _take(files, FILES))
    mirror = _un_mirror_from(prefix, manifest, _take(files, UN_MIRROR_FILES))
    arcs = _arc_tables_from(prefix, manifest, _take(files, ARC_TABLES_FILES))
    families = _family_tables_from(prefix, manifest, _take(files, FAMILY_FILES))
    walk_pages = walk_pages_from(prefix, manifest, _take(files, WALK_FILES))
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    check_arc_scope(tables, arcs, label=label)
    check_walk_pages(arcs, walk_pages, label=label)
    unheld = unheld_successors(tables.superseded, mirror)
    if unheld:
        raise CatalogueArtifactError(
            f"catalogue build {manifest.build_id!r} at {prefix!r}: {len(unheld)} successor(s) "
            f"are not admitted UN variables of the build, e.g. for {unheld[:3]!r}"
        )
    excluded = load_registry().excluded_series()
    served = without_series(tables, excluded)
    refused = served.withheld_variables - served.dfo_variables
    return CatalogueSnapshot(
        manifest=manifest,
        tables=served,
        un=UnTables(mirror=mirror),
        arcs=arcs,
        families=families,
        walk_pages=walk_pages,
        un_system_enabled=un_system_enabled,
        # A graph release answers the DFO half of each family, which joins these.
        base_families=summarise_table(
            {node: rows for node, rows in arcs.base.items() if node not in refused}
        ),
        excluded_series=excluded,
    )


def load_tables(
    base_uri: str, *, max_resident_bytes: int | None = None
) -> tuple[CatalogueManifest, CatalogueTables]:
    """Without the UN and arc tables."""
    prefix, manifest = _read_build_manifest(base_uri, max_resident_bytes=max_resident_bytes)
    return manifest, _tables_from(prefix, manifest, _read_files(prefix, manifest, FILES))


def _read_build_manifest(
    base_uri: str, *, max_resident_bytes: int | None
) -> tuple[str, CatalogueManifest]:
    root = format_root(base_uri)
    uri = join_uri(root, POINTER_FILE)
    try:
        pointer = CataloguePointer.from_json(read_artifact_bytes(uri))
    except ValueError as exc:
        raise CatalogueArtifactError(f"current.json at {uri!r} is malformed: {exc}") from exc
    prefix = join_uri(root, VERSIONS_PREFIX, pointer.build_id)
    manifest = _read_manifest(prefix)
    if manifest.build_id != pointer.build_id or manifest.identity != pointer.identity:
        raise CatalogueArtifactError(
            f"current.json at {root!r} names build {pointer.build_id!r} identity "
            f"{pointer.identity!r}, but the manifest at {prefix!r} carries build "
            f"{manifest.build_id!r} identity {manifest.identity!r}"
        )
    needed = budget_bytes(manifest)
    if max_resident_bytes is not None and needed > max_resident_bytes:
        raise CatalogueTooLargeError(
            f"catalogue build {manifest.build_id!r} needs {needed} bytes in memory "
            f"({manifest.un_mirror.resident_bytes} of them for the UN tables, "
            f"{manifest.arc_tables.resident_bytes} for the arc tables, "
            f"{manifest.families.resident_bytes} for the family tables and "
            f"{manifest.walk_pages.resident_bytes} for the walk pages), over the "
            f"{max_resident_bytes}-byte budget"
        )
    return prefix, manifest


def _tables_from(
    prefix: str, manifest: CatalogueManifest, files: Mapping[str, bytes]
) -> CatalogueTables:
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    tables = _decode_tables(files, label=label)
    counts = row_counts(tables)
    if counts != dict(manifest.row_counts):
        raise CatalogueArtifactError(
            f"{label} has row counts {counts!r}, but its manifest records "
            f"{dict(manifest.row_counts)!r}"
        )
    return tables


def read_manifest(base_uri: str, build_id: str) -> CatalogueManifest:
    return _read_manifest(join_uri(format_root(base_uri), VERSIONS_PREFIX, build_id))


def read_un_mirror(base_uri: str, manifest: CatalogueManifest) -> UnMirror:
    return read_un_mirror_files(
        join_uri(format_root(base_uri), VERSIONS_PREFIX, manifest.build_id), manifest
    )


def read_un_mirror_files(prefix: str, manifest: CatalogueManifest) -> UnMirror:
    return _un_mirror_from(prefix, manifest, _read_files(prefix, manifest, UN_MIRROR_FILES))


def _un_mirror_from(
    prefix: str, manifest: CatalogueManifest, files: Mapping[str, bytes]
) -> UnMirror:
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    mirror = decode_un_mirror(files, label=label)
    if foreign := foreign_variables(mirror):
        raise CatalogueArtifactError(
            f"{label} holds {len(foreign)} UN variable(s) no agency's id prefix starts, "
            f"e.g. {foreign[:3]!r}"
        )
    recorded = manifest.un_mirror
    if un_row_counts(mirror) != dict(recorded.row_counts) or mirror.agencies != recorded.agencies:
        raise CatalogueArtifactError(
            f"{label} has UN row counts {un_row_counts(mirror)!r} and agencies "
            f"{dict(mirror.agencies)!r}, but its manifest records {recorded!r}"
        )
    return mirror


def read_build_un_tables(build_uri: str) -> BuildUnTables:
    """Reads the UN rows, refused places and UN tables of a build of any format.

    The UN files have kept their encoding since format 3. A build before format 7 has no UN entry
    facts. Later ones must have them and match the manifest's SHA-256. Raises
    `CatalogueArtifactError`.
    """
    uri = join_uri(build_uri, MANIFEST_FILE)
    try:
        payload = json.loads(read_artifact_bytes(uri))
        build_id = _string(payload["build_id"])
        format_version = int(payload["format_version"])
        files = {str(logical): str(name) for logical, name in dict(payload["files"]).items()}
        checksums = (
            {str(k): str(v) for k, v in dict(payload["file_sha256"]).items()}
            if format_version >= UN_FACTS_FORMAT
            else {}
        )
        recorded = UnMirrorManifest(
            row_counts={
                str(k): int(v) for k, v in dict(payload["un_mirror"]["row_counts"]).items()
            },
            agencies={
                str(segment): agency_counts_from_json(counts)
                for segment, counts in dict(payload["un_mirror"]["agencies"]).items()
            },
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CatalogueArtifactError(f"manifest at {uri!r} is malformed: {exc!r}") from exc

    def read(logical: str) -> bytes:
        if logical not in files:
            raise CatalogueArtifactError(f"manifest at {uri!r} names no {logical!r} file")
        return read_artifact_bytes(join_uri(build_uri, files[logical]))

    def read_checked(logical: str) -> bytes:
        raw = read(logical)
        recorded = checksums.get(logical)
        if recorded is None or hashlib.sha256(raw).hexdigest() != recorded:
            raise CatalogueArtifactError(
                f"{files[logical]!r} in build {build_id!r} does not match the SHA-256 "
                f"its manifest records for {logical!r} ({recorded!r})"
            )
        return raw

    label = f"catalogue build {build_id!r} at {build_uri!r}"
    required = format_version >= UN_FACTS_FORMAT
    read_files = read_checked if required else read
    try:
        un_rows = _provenance_rows(
            {**item, "licence": item.get("licence", _NO_LICENCE)}
            for item in json.loads(read_files("provenances"))
            if item["data_commons"] == UN_SYSTEM.id
        )
        blocked = frozenset(
            _string(place) for place in json.loads(read_files("un"))["blocked_places"]
        )
        refs = {entry_ref(row) for row in un_rows.values()}
        dataset_facts = _decode_dataset_facts(
            un_entries(read_files, "dataset_facts", files, refs, required=required, label=label)
        )
        documentation = _decode_source_documentation(
            un_entries(
                read_files, "source_documentation", files, refs, required=required, label=label
            )
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc
    mirror = decode_un_mirror(
        {name: read_files(logical) for logical, name in UN_MIRROR_FILES.items()},
        label=label,
    )
    if foreign := foreign_variables(mirror):
        raise CatalogueArtifactError(
            f"{label} holds {len(foreign)} UN variable(s) no agency's id prefix starts, "
            f"e.g. {foreign[:3]!r}"
        )
    if un_row_counts(mirror) != dict(recorded.row_counts) or mirror.agencies != recorded.agencies:
        raise CatalogueArtifactError(
            f"{label} has UN row counts {un_row_counts(mirror)!r} and agencies "
            f"{dict(mirror.agencies)!r}, but its manifest records {recorded!r}"
        )
    return BuildUnTables(
        build_id=build_id,
        format_version=format_version,
        rows=un_rows,
        dataset_facts=dataset_facts,
        source_documentation=documentation,
        blocked_places=blocked,
        mirror=mirror,
    )


def read_arc_tables(base_uri: str, manifest: CatalogueManifest) -> ArcTables:
    return _read_arc_tables(
        join_uri(format_root(base_uri), VERSIONS_PREFIX, manifest.build_id), manifest
    )


def _read_arc_tables(prefix: str, manifest: CatalogueManifest) -> ArcTables:
    return _arc_tables_from(prefix, manifest, _read_files(prefix, manifest, ARC_TABLES_FILES))


def _arc_tables_from(
    prefix: str, manifest: CatalogueManifest, files: Mapping[str, bytes]
) -> ArcTables:
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    arcs = decode_arc_tables(files, label=label)
    counts = arc_row_counts(arcs)
    if counts != dict(manifest.arc_tables.row_counts):
        raise CatalogueArtifactError(
            f"{label} has arc table row counts {counts!r}, but its manifest records "
            f"{dict(manifest.arc_tables.row_counts)!r}"
        )
    return arcs


def _family_tables_from(
    prefix: str, manifest: CatalogueManifest, files: Mapping[str, bytes]
) -> FamilyTables:
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    families = decode_family_tables(files, label=label)
    counts = family_row_counts(families)
    if counts != dict(manifest.families.row_counts):
        raise CatalogueArtifactError(
            f"{label} has family row counts {counts!r}, but its manifest records "
            f"{dict(manifest.families.row_counts)!r}"
        )
    return families


def decode_arc_tables(files: Mapping[str, bytes], *, label: str) -> ArcTables:
    """Nodes share one `UnArc` per target row and strings, so memory scales with distinct values."""
    try:
        strings: dict[str, str] = {}
        targets: list[UnArc] = []
        labels: dict[str, str | None] = {}
        for property, dcid, value, name, kinds, target_label in parquet_rows(
            files[ARC_TARGETS_FILE], ARC_TABLE_TARGETS_SCHEMA
        ):
            targets.append(
                UnArc(
                    property=strings.setdefault(property, property),
                    dcid=dcid,
                    value=value,
                    name=name,
                    types=tuple(strings.setdefault(kind, kind) for kind in kinds),
                )
            )
            target_label = name if target_label == name else target_label
            if dcid is not None and labels.setdefault(dcid, target_label) != target_label:
                raise CatalogueTableError(f"arc target {dcid!r} has two labels")
        tables: list[dict[str, tuple[UnArc, ...]]] = []
        for file_name in (DFO_ARCS_FILE, BASE_ARCS_FILE, SCHEMA_ARCS_FILE, WALK_ARCS_FILE):
            table: dict[str, tuple[UnArc, ...]] = {}
            for node, rows in parquet_rows(files[file_name], ARC_ROWS_SCHEMA):
                if node in table:
                    raise CatalogueTableError(f"node {node!r} appears twice in {file_name}")
                if any(not 0 <= row < len(targets) for row in rows):
                    raise CatalogueTableError(f"node {node!r} names an arc row out of range")
                table[node] = tuple(targets[row] for row in rows)
            tables.append(table)
        dfo, base, schema, walk = tables
        return ArcTables(dfo=dfo, base=base, schema=schema, walk=walk, labels=labels)
    except (ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def decode_un_mirror(files: Mapping[str, bytes], *, label: str) -> UnMirror:
    """Decodes in batches of `UN_DECODE_ROWS`, sharing strings, so memory scales with distinct
    values.
    """
    try:
        properties: dict[str, str] = {}
        types: dict[str, str] = {}
        arcs = [
            UnArc(
                property=properties.setdefault(property, property),
                dcid=dcid,
                value=value,
                name=name,
                types=tuple(types.setdefault(kind, kind) for kind in kinds),
            )
            for property, dcid, value, name, kinds in parquet_rows(
                files[UN_ARCS_FILE], ARC_TARGETS_SCHEMA
            )
        ]
        series_ids: dict[str, str] = {}
        variables: dict[str, UnVariable] = {}
        for variable, series, rows in parquet_rows(files[UN_VARIABLES_FILE], UN_VARIABLES_SCHEMA):
            if variable in variables:
                raise CatalogueTableError(f"UN variable {variable!r} appears twice")
            if any(not 0 <= row < len(arcs) for row in rows):
                raise CatalogueTableError(f"UN variable {variable!r} names an arc row out of range")
            variables[variable] = UnVariable(
                series=series_ids.setdefault(series, series), arcs=tuple(arcs[row] for row in rows)
            )
        excluded_series: dict[str, str] = {}
        excluded: dict[str, str] = {}
        for variable, series in parquet_rows(
            files[UN_EXCLUDED_VARIABLES_FILE], UN_EXCLUDED_VARIABLES_SCHEMA
        ):
            if variable in excluded:
                raise CatalogueTableError(f"excluded UN variable {variable!r} appears twice")
            excluded[variable] = excluded_series.setdefault(series, series)
        payload = json.loads(files[UN_MIRROR_FILE])
        return UnMirror(
            variables=variables,
            excluded_variables=excluded,
            topics=_decode_un_topics(files[UN_TOPICS_FILE], variables),
            exclusions={
                _string(series): _string(provenance)
                for series, provenance in payload["exclusions"].items()
            },
            excluded_series_names={
                _string(series): _string(name) for series, name in payload["series_names"].items()
            },
            agencies={
                _string(segment): agency_counts_from_json(counts)
                for segment, counts in payload["agencies"].items()
            },
        )
    except (ValueError, KeyError, TypeError, AttributeError, pa.ArrowException) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def _decode_un_topics(
    raw: bytes, variables: Mapping[str, UnVariable]
) -> dict[str, tuple[str, ...]]:
    ids = {variable: variable for variable in variables}
    topics: dict[str, tuple[str, ...]] = {}
    for topic, leaves in parquet_rows(raw, TOPICS_SCHEMA):
        if topic in topics:
            raise CatalogueTableError(f"UN topic {topic!r} appears twice")
        topics[topic] = tuple(ids.setdefault(leaf, leaf) for leaf in leaves)
    return topics


def read_artifact_bytes(uri: str) -> bytes:
    try:
        return read_uri_bytes(uri)
    except FileNotFoundError as exc:
        raise CatalogueArtifactError(f"{uri!r} is missing: {exc}") from exc


def _read_manifest(prefix: str) -> CatalogueManifest:
    uri = join_uri(prefix, MANIFEST_FILE)
    raw = read_artifact_bytes(uri)
    try:
        format_version = json.loads(raw).get("format_version")
    except (ValueError, AttributeError) as exc:
        raise CatalogueArtifactError(f"manifest at {uri!r} is malformed: {exc}") from exc
    if format_version != CATALOGUE_FORMAT_VERSION:
        raise CatalogueArtifactError(
            f"manifest at {uri!r} has format_version {format_version!r}; this code reads format "
            f"{CATALOGUE_FORMAT_VERSION} only"
        )
    try:
        return CatalogueManifest.from_json(raw)
    except (ValueError, KeyError, TypeError) as exc:
        raise CatalogueArtifactError(f"manifest at {uri!r} is malformed: {exc!r}") from exc


def _read_files(
    prefix: str, manifest: CatalogueManifest, logical: Mapping[str, str]
) -> dict[str, bytes]:
    """Refuses a file whose SHA-256 the manifest does not record or match, with the error of the
    earliest refused file in `logical` order.
    """

    def read(logical_name: str) -> bytes:
        started = time.monotonic()
        file_name = manifest.files.get(logical_name)
        try:
            uri = join_uri(prefix, _manifest_file(manifest, logical_name))
            raw = read_artifact_bytes(uri)
            recorded = manifest.file_sha256.get(logical_name)
            if recorded is None or hashlib.sha256(raw).hexdigest() != recorded:
                raise CatalogueArtifactError(
                    f"{uri!r} does not match the SHA-256 the manifest of build "
                    f"{manifest.build_id!r} records for {logical_name!r} ({recorded!r})"
                )
        except Exception as exc:
            log_event(
                logger,
                logging.WARNING,
                "origin_catalogue_file_failed",
                build_id=manifest.build_id,
                part=logical_name,
                file=file_name,
                error=type(exc).__name__,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
            raise
        log_event(
            logger,
            logging.INFO,
            "origin_catalogue_file_read",
            build_id=manifest.build_id,
            part=logical_name,
            file=file_name,
            bytes=len(raw),
            duration_ms=round((time.monotonic() - started) * 1000),
        )
        return raw

    started = time.monotonic()
    names = list(logical)
    raws = map_in_threads(
        read, names, max_workers=READ_WORKERS, thread_name_prefix="origin-catalogue-read"
    )
    log_event(
        logger,
        logging.INFO,
        "origin_catalogue_files_read",
        build_id=manifest.build_id,
        files=len(names),
        bytes=sum(len(raw) for raw in raws),
        duration_ms=round((time.monotonic() - started) * 1000),
        workers=READ_WORKERS,
    )
    return {logical[name]: raw for name, raw in zip(names, raws, strict=True)}


def _take(files: dict[str, bytes], logical: Mapping[str, str]) -> dict[str, bytes]:
    return {name: files.pop(name) for name in logical.values()}


def _manifest_file(manifest: CatalogueManifest, logical_name: str) -> str:
    try:
        return manifest.files[logical_name]
    except KeyError as exc:
        raise CatalogueArtifactError(
            f"manifest of build {manifest.build_id!r} names no {logical_name!r} file "
            f"(has {sorted(manifest.files)})"
        ) from exc


def _decode_tables(files: Mapping[str, bytes], *, label: str) -> CatalogueTables:
    try:
        provenances = _decode_provenances(files[PROVENANCES_FILE])
        scan_places, scan_levels = _decode_scan(files[SCAN_FILE])
        return CatalogueTables(
            provenances=provenances,
            dfo_variables=frozenset(
                _read_columns(files[DFO_VARIABLES_FILE], VARIABLE_SCHEMA)["variable"]
            ),
            base_variables=_decode_base_variables(
                files[BASE_VARIABLES_FILE], provenances=provenances, places=len(scan_places)
            ),
            provenance_places=_decode_provenance_places(
                files[PROVENANCE_PLACES_FILE], places=len(scan_places)
            ),
            withheld_variables=frozenset(
                _read_columns(files[WITHHELD_VARIABLES_FILE], VARIABLE_SCHEMA)["variable"]
            ),
            topics=_decode_topics(files[TOPICS_FILE]),
            scan_places=scan_places,
            scan_levels=scan_levels,
            dataset_facts=_decode_dataset_facts(json.loads(files[DATASET_FACTS_FILE])),
            source_documentation=_decode_source_documentation(
                json.loads(files[SOURCE_DOCUMENTATION_FILE])
            ),
            un_blocked_places=frozenset(
                _string(place) for place in json.loads(files[UN_FILE])["blocked_places"]
            ),
            superseded=_decode_superseded(files[SUPERSEDED_VARIABLES_FILE]),
        )
    except (ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def _decode_superseded(raw: bytes) -> dict[str, str | None]:
    schema = SUPERSEDED_VARIABLES_SCHEMA
    table = pq.read_table(io.BytesIO(raw)).select(schema.names).cast(schema)
    variables = table.column("variable")
    if variables.null_count:
        raise ValueError(f"column 'variable' holds {variables.null_count} null(s)")
    successors = table.column("successor").to_pylist()
    superseded: dict[str, str | None] = {
        _string(variable): None if successor is None else _string(successor)
        for variable, successor in zip(variables.to_pylist(), successors, strict=True)
    }
    if len(superseded) != table.num_rows:
        raise CatalogueTableError("a superseded variable appears twice")
    return superseded


def _read_columns(raw: bytes, schema: pa.Schema) -> dict[str, list[Any]]:
    table = pq.read_table(io.BytesIO(raw)).select(schema.names).cast(schema)
    columns: dict[str, list[Any]] = {}
    for name in schema.names:
        column = table.column(name)
        nulls = column.null_count
        if pa.types.is_list(column.type):
            nulls += pc.list_flatten(column).null_count
        if nulls:
            raise ValueError(f"column {name!r} holds {nulls} null(s)")
        columns[name] = column.to_pylist()
    return columns


_NO_LICENCE: Final[Mapping[str, None]] = {"type": None, "label": None, "url": None}


def _decode_provenances(raw: bytes) -> dict[str, ProvenanceRow]:
    return _provenance_rows(json.loads(raw))


def _provenance_rows(items: Iterable[Mapping[str, Any]]) -> dict[str, ProvenanceRow]:
    rows: dict[str, ProvenanceRow] = {}
    for item in items:
        row = ProvenanceRow(
            id=_string(item["id"]),
            data_commons=_origin(item["data_commons"]),
            source=SourceRef(
                ref=_string(item["source"]["ref"]), label=_string(item["source"]["label"])
            ),
            name=_string(item["name"]),
            url=_string(item["url"]),
            segment=None if item["segment"] is None else _string(item["segment"]),
            dataset=(
                None
                if (dataset := item["dataset"]) is None
                else DatasetRef(ref=_string(dataset["ref"]), label=_string(dataset["label"]))
            ),
            licence=Licence(
                type=_optional_string(item["licence"]["type"]),
                label=_optional_string(item["licence"]["label"]),
                url=_optional_string(item["licence"]["url"]),
            ),
        )
        if row.id in rows:
            raise CatalogueTableError(f"provenance {row.id!r} appears twice")
        rows[row.id] = row
    return rows


def _decode_dataset_facts(items: Iterable[Any]) -> dict[str, CardFacts]:
    facts: dict[str, CardFacts] = {}
    for item in items:
        ref = _string(item["ref"])
        if ref in facts:
            raise CatalogueTableError(f"dataset facts for {ref!r} appear twice")
        facts[ref] = CardFacts(
            description=_optional_string(item["description"]),
            license_type=_optional_string(item["license_type"]),
            update_cadence=_optional_string(item["update_cadence"]),
            years_covered=_optional_string(item["years_covered"]),
            source_url=_optional_string(item["source_url"]),
        )
    return facts


def _decode_source_documentation(items: Iterable[Any]) -> dict[str, SourceDocumentation]:
    documentation: dict[str, SourceDocumentation] = {}
    for item in items:
        ref = _string(item["ref"])
        if ref in documentation:
            raise CatalogueTableError(f"source documentation for {ref!r} appears twice")
        documentation[ref] = SourceDocumentation(
            provenances=tuple(_string(provenance) for provenance in item["provenances"]),
            publisher=_optional_string(item["publisher"]),
            source_data_url=_optional_string(item["source_data_url"]),
            citation=_optional_string(item["citation"]),
            license_url=_optional_string(item["license_url"]),
            last_update=_optional_string(item["last_update"]),
            next_expected_update=_optional_string(item["next_expected_update"]),
            documents={
                _string(prop): tuple(_string(value) for value in values)
                for prop, values in dict(item["documents"]).items()
            },
            partial_periods={
                _string(provenance): _string(period)
                for provenance, period in dict(item["partial_periods"]).items()
            },
            # A build written before each child's citation was read has none.
            citations={
                _string(provenance): _string(citation)
                for provenance, citation in dict(item.get("citations", {})).items()
            },
        )
    return documentation


def _decode_base_variables(
    raw: bytes, *, provenances: Mapping[str, ProvenanceRow], places: int
) -> dict[str, BaseVariable]:
    columns = _read_columns(raw, BASE_VARIABLES_SCHEMA)
    width = bitset_width(places)
    # Reusing one object for each id and list makes memory scale with distinct values.
    canonical_ids = {pid: pid for pid in provenances}
    canonical_lists: dict[tuple[str, ...], tuple[str, ...]] = {}
    out: dict[str, BaseVariable] = {}
    for variable, provenance_list, bitset in zip(
        columns["variable"], columns["provenances"], columns["places"], strict=True
    ):
        if len(bitset) != width:
            raise CatalogueTableError(
                f"base variable {variable!r} has a {len(bitset)}-byte place bitset; "
                f"{places} scan places need {width}"
            )
        if variable in out:
            raise CatalogueTableError(f"base variable {variable!r} appears twice")
        key = tuple(canonical_ids.get(pid, pid) for pid in provenance_list)
        out[variable] = BaseVariable(
            provenances=canonical_lists.setdefault(key, key),
            places=int.from_bytes(bitset, "little"),
        )
    return out


def _decode_provenance_places(raw: bytes, *, places: int) -> dict[str, int]:
    columns = _read_columns(raw, PROVENANCE_PLACES_SCHEMA)
    width = bitset_width(places)
    out: dict[str, int] = {}
    for provenance, bitset in zip(columns["provenance"], columns["places"], strict=True):
        if len(bitset) != width:
            raise CatalogueTableError(
                f"provenance {provenance!r} has a {len(bitset)}-byte place bitset; "
                f"{places} scan places need {width}"
            )
        if provenance in out:
            raise CatalogueTableError(f"provenance {provenance!r} has places twice")
        out[provenance] = int.from_bytes(bitset, "little")
    return out


def _decode_topics(raw: bytes) -> dict[str, tuple[str, ...]]:
    columns = _read_columns(raw, TOPICS_SCHEMA)
    # Many leaves name the same variables, so each shares one string.
    canonical: dict[str, str] = {}
    topics: dict[str, tuple[str, ...]] = {}
    for topic, leaves in zip(columns["topic"], columns["leaves"], strict=True):
        if topic in topics:
            raise CatalogueTableError(f"topic {topic!r} appears twice")
        topics[topic] = tuple(canonical.setdefault(leaf, leaf) for leaf in leaves)
    return topics


def _decode_scan(raw: bytes) -> tuple[tuple[str, ...], dict[str, tuple[ScanLevel, ...]]]:
    payload = json.loads(raw)
    places = tuple(_string(place) for place in payload["places"])
    if len(set(places)) != len(places):
        raise CatalogueTableError("scan places repeat a place")
    levels = {
        _string(source): tuple(
            ScanLevel(
                place_type=_string(level["place_type"]),
                within=None if level["within"] is None else _string(level["within"]),
            )
            for level in entries
        )
        for source, entries in payload["levels"].items()
    }
    return places, levels


def _string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogueTableError(f"expected a non-empty string, got {value!r}")
    return value


def _optional_string(value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise CatalogueTableError(f"expected a string or null, got {value!r}")
    return value


def _origin(value: object) -> DataCommons:
    for origin in ORIGINS.values():
        if origin.id == value:
            return origin
    raise CatalogueTableError(f"data_commons {value!r} is not one of {sorted(ORIGINS)!r}")


__all__ = [
    "arc_resident_bytes",
    "decode_arc_tables",
    "decode_un_mirror",
    "encode_build",
    "load_catalogue",
    "load_tables",
    "read_arc_tables",
    "read_build_un_tables",
    "read_manifest",
    "read_un_mirror",
]
