"""Writes and reads a published origin catalogue build.

The catalogue job encodes `CatalogueTables` with `encode_build` and publishes
them with `publish_build`. Dfo-apis loads the published build with
`load_catalogue`. Small tables are JSON and large ones Parquet:

- `provenances.json`: one object per admitted provenance (about 160), with
  its parent Dataset as `dataset` (`{ref, label}`, or null) and its
  `licence` (`{type, label, url}`, each member a string or null).
- `dfo_variables.parquet`: one `variable` column (about 22,000 rows).
- `base_variables.parquet`: `variable`, `provenances` (the admitted base
  provenances that contain it) and `places`, a little-endian bitset over the scan
  places, `ceil(len(scan_places) / 8)` bytes wide (up to about 160,000 rows).
- `provenance_places.parquet`: `provenance` and `places`, the scan places
  where the provenance has a base variable, as the same bitset (one row
  per base provenance with a base variable, about 150).
- `withheld_variables.parquet`: one `variable` column, the variables with
  data at a scan place under a provenance neither admitted nor DFO's, and
  none under an admitted base provenance.
- `topics.parquet`: `topic` and `leaves`, the variables the topic walk
  reaches from it, in walk order.
- `scan.json`: the ordered scan places and the levels scanned per source.
- `un.json`: `blocked_places`, the places the UN front door refuses to have
  named in an observation GET.
- `dataset_facts.json`: one object per source-index entry
  (`catalogue.entry_ref`), a UN agency's included: its `ref` and its
  `CardFacts` members.
- `source_documentation.json`: one object per entry of `dataset_facts.json`:
  its `ref` and its `SourceDocumentation` members, `documents` an object from
  document property to its list of stored values.
- `superseded_variables.parquet`: `variable` and `successor`, each withheld
  variable of a base provenance a UN agency supersedes and the admitted UN
  variable that stands for it, null where none does
  (`dfo_data_tools.indexes.origin_catalogue.tables.successors`).
- `manifest.json`: `CatalogueManifest`, written last, so a build directory
  with one is complete. It records the SHA-256 of every other file, and
  the loader refuses a file whose bytes do not match, so a file from another
  build or edited by hand never loads beside the others.

The UN tables (`un_mirror.UnMirror`) are five more files, which
`load_catalogue` reads into the snapshot beside the other tables:

- `un_variables.parquet`: one row per admitted variable of a registered UN
  agency (about 84,000): `variable`, its `series` (the `populationType`
  target) and `arcs`, row numbers into `un_arcs.parquet`. Together the two
  answer `node_arcs_batch` for a UN variable, and with it every fact shape
  derivation reads from the arcs: the five-tuple, the constraint properties
  and values, `observationProperties`, the name and `typeOf`. The rows of
  one `series` are the members a UN indicator shape takes its slot keys from.
- `un_arcs.parquet`: one row per distinct arc target (`un_mirror.UnArc`):
  `property`, the target's `dcid` or literal `value`, its `name` and its
  `types`. A row's `name` answers `node_labels_batch` for a constraint
  property, a constraint value and an indicator.
- `un_excluded_variables.parquet`: `variable` and `series`, every member
  variable of an indicator the registry excludes. Admission refuses these whole
  dcids. They have no row in `un_variables.parquet`.
- `un_topics.parquet`: `topic` and `leaves`, each UN topic under
  `undata/topic/Root` and the admitted variables the topic walk reaches from
  it, in walk order. It answers the topic expansion of a UN topic.
- `un_mirror.json`: `exclusions`, each excluded indicator and the DFO
  provenance its registry entry names, `series_names`, each excluded
  indicator and its name, and `agencies`, each agency's
  `UnAgencyCounts` by id segment.

The arc tables (`arc_tables.ArcTables`) are five more files, in the UN
tables' shape:

- `dfo_arcs.parquet`, `base_arcs.parquet`, `schema_arcs.parquet` and
  `walk_arcs.parquet`: one row per node, `node` and `arcs`, row numbers into
  `arc_targets.parquet`. An empty `arcs` has the node empty. The first two
  list DFO and base variables, the third the schema nodes their arcs
  depend on, and the fourth lists subjects of walk pages absent from all three,
  with the denominators named by their arcs.
- `arc_targets.parquet`: one row per distinct arc target, with the columns
  of `un_arcs.parquet` and `label`, the label of the node the row names
  (`ArcTables.labels`), null for a literal and for a node with no name.

`walk_pages.parquet` has the walk pages (`arc_tables.WalkPages`): one row
per stored walk request, `dcid`, `property` and `filters` (a list of
`property` and `value` pairs sorted by property) as
`dfo_data_tools.indexes.statvar_members.reverse.reverse_request` forms them, `subjects` in the
graph's order, `truncated` and `cap`. Every subject of a page that is not a UN
dcid is stored by an arc table.

`families.parquet` has the family tables (`families.FamilyTables`), which
`encode_build` computes from the arc tables and the UN tables: one row per
five-tuple family and role class (`families.FamilyKey`, one column per field)
of the `dfo` and `base` variables, `un` false, and one per family of the
admitted UN variables, `un` true. Each row includes `members`, the member
dcids in table order, `properties` and `values`, each constraint property the members assert
and the distinct values they assert for it, `shared`, the properties every
member asserts at one value, and `total` and `total_name`, the family total
and its name, null where the family has none.

`encode_build` decodes what it encoded before returning, so a build the job
can publish is one the loader accepts, and it measures the decoded tables to
record `resident_bytes`, the UN tables' `un_mirror.resident_bytes`, the
arc tables' `arc_tables.resident_bytes`, the family tables'
`families.resident_bytes` and the walk pages' `walk_pages.resident_bytes`.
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
"""Catalogue files `load_catalogue` and the table readers download at once. Most files
are small, so each read is mostly one round trip."""


# --- Writing ---------------------------------------------------------------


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
    """Encodes `tables`, `un_mirror`, `arcs`, the family tables of `arcs` and
    `un_mirror` (`families.family_tables`), `walk_pages` and the manifest
    describing them. The family tables read the `dfo` and `base` arc tables
    alone, so the `walk` table changes none of them. Row counts, the overlap
    list and the five `resident_bytes` are computed here. `un_carried_forward`,
    `index_presence`, `ingestion` and `walk_selection` are recorded as given.
    Each table set is decoded, compared or measured, and released before the
    next is decoded, so one decoded copy is alive at a time beside the tables
    being encoded. The manifest records each file's SHA-256. Refuses, with
    `CatalogueArtifactError`, arc tables that disagree with the variables
    `tables` lists (`check_arc_scope`) and walk pages whose subjects the arc
    tables do not contain (`check_walk_pages`)."""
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
    """The bytes `encode_build` records for `arcs` and `walk_pages`, `arc_tables.resident_bytes`
    plus `walk_pages.resident_bytes`, each encoded, decoded and measured as it does, one at a
    time. The other parts of a manifest do not read the `walk` table, so when only the walk
    families change, a build's total changes by the change in this value."""
    label = "arc tables being measured"
    arc_bytes = resident_bytes(decode_arc_tables(encode_arc_tables(arcs), label=label))
    walk_files = {WALK_PAGES_FILE: encode_walk_pages(walk_pages)}
    return arc_bytes + resident_bytes(decode_walk_pages(walk_files, label=label))


def _checked_un_bytes(files: Mapping[str, bytes], un_mirror: UnMirror, *, label: str) -> int:
    """The size in memory of the UN tables `files` decode to, refusing files
    that do not decode to `un_mirror`."""
    decoded = decode_un_mirror(files, label=label)
    if decoded != un_mirror:
        raise CatalogueArtifactError(f"{label}: the UN tables do not decode to what was encoded")
    return resident_bytes(decoded)


def _checked_arc_bytes(files: Mapping[str, bytes], arcs: ArcTables, *, label: str) -> int:
    """The size in memory of the arc tables `files` decode to, refusing files
    that do not decode to `arcs`."""
    decoded = decode_arc_tables(files, label=label)
    if decoded != arcs:
        raise CatalogueArtifactError(f"{label}: the arc tables do not decode to what was encoded")
    return resident_bytes(decoded)


def _checked_family_bytes(files: Mapping[str, bytes], families: FamilyTables, *, label: str) -> int:
    """The size in memory of the family tables `files` decode to, refusing a file that
    does not decode to `families`."""
    decoded = decode_family_tables(files, label=label)
    if decoded != families:
        raise CatalogueArtifactError(
            f"{label}: the family tables do not decode to what was encoded"
        )
    return resident_bytes(decoded)


# --- Reading ---------------------------------------------------------------


def load_catalogue(
    base_uri: str, *, max_resident_bytes: int | None = None, un_system_enabled: bool = True
) -> CatalogueSnapshot:
    """Loads the build `current.json` names.

    Refuses, with `CatalogueArtifactError`, a missing or malformed pointer or
    file, a manifest of another format or build, a table whose rows disagree
    with the manifest's counts, UN tables whose row counts or agency counts
    disagree with the manifest's, a file whose SHA-256 the manifest does not
    record, arc tables whose row counts disagree with the manifest's, that list
    a node outside their scope or that have no row for a listed variable
    (`check_arc_scope`), tables breaking
    `CatalogueTables`', `UnMirror`'s or `ArcTables`' invariants, family
    tables `decode_family_tables` refuses or whose row counts disagree with the
    manifest's, walk pages `decode_walk_pages` refuses, whose row counts disagree
    with the manifest's or that name a subject no arc table has
    (`check_walk_pages`), and a successor the UN tables do not admit. Refuses with
    `CatalogueTooLargeError`, before reading any table, a build whose
    `resident_bytes`, `un_mirror.resident_bytes`, `arc_tables.resident_bytes`,
    `families.resident_bytes` and `walk_pages.resident_bytes` together exceed
    `max_resident_bytes`.

    The snapshot's walk pages include the manifest's `ingestion`. The snapshot also
    summarises the base arc table alone (`CatalogueSnapshot.base_families`), which
    `max_resident_bytes` does not count.

    The series the packaged registry excludes (`Registry.excluded_series`) are taken out of the
    tables and the base summaries once the build passes its checks, so they hold with a build
    published before the registry named them.
    """
    prefix, manifest = _read_build_manifest(base_uri, max_resident_bytes=max_resident_bytes)
    files = _read_files(prefix, manifest, ALL_FILES)
    return _decode_catalogue(prefix, manifest, files, un_system_enabled)


def candidate_catalogue(build: EncodedBuild, *, un_system_enabled: bool) -> CatalogueSnapshot:
    """Decode a budget-checked candidate without moving the published pointer."""
    return _decode_catalogue("candidate", build.manifest, dict(build.files), un_system_enabled)


def _decode_catalogue(
    prefix: str, manifest: CatalogueManifest, files: dict[str, bytes], un_system_enabled: bool
) -> CatalogueSnapshot:
    # Each group's bytes leave `files` as the group is decoded, so no group's raw bytes
    # outlive its decode.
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
    """The manifest and tables of the build `current.json` names, without
    its UN tables, which `read_un_mirror` reads, and its arc tables, which
    `read_arc_tables` reads. Refuses what
    `load_catalogue` refuses of the pointer, the manifest, the budget and
    these tables."""
    prefix, manifest = _read_build_manifest(base_uri, max_resident_bytes=max_resident_bytes)
    return manifest, _tables_from(prefix, manifest, _read_files(prefix, manifest, FILES))


def _read_build_manifest(
    base_uri: str, *, max_resident_bytes: int | None
) -> tuple[str, CatalogueManifest]:
    """The build directory and manifest `current.json` names. Refuses what `load_catalogue`
    refuses of the pointer, the manifest and the budget."""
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
    """Reads one build's manifest, refusing, with `CatalogueArtifactError`,
    a missing or malformed one or one of another format."""
    return _read_manifest(join_uri(format_root(base_uri), VERSIONS_PREFIX, build_id))


def read_un_mirror(base_uri: str, manifest: CatalogueManifest) -> UnMirror:
    """Reads the UN tables of `manifest`'s build. Refuses, with
    `CatalogueArtifactError`, a missing or malformed file, tables breaking
    `UnMirror`'s invariants, and tables whose row counts or agency counts
    disagree with the manifest's."""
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
    """Reads the UN rows, refused places and UN tables of the build
    directory at `build_uri`, whatever its format: the manifest is read as
    JSON for its build id, file names and UN counts alone, with no format
    check. `un.json` and the five UN table files have kept their encoding
    since format 3, and so have the UN rows of `provenances.json`, apart from
    the empty `licence` format 4 added to every row, which a UN row decodes
    to whether or not its build wrote one. The entries of
    `dataset_facts.json` and `source_documentation.json` keyed by a UN row's
    entry ref are read too. A build before format 7 has none for its UN
    entries and may lack either file, so it reads as with none. Refuses, with
    `CatalogueArtifactError`, a missing or malformed file, a build of format
    7 or later lacking either facts file or a record in it for a UN row's
    entry, and a build of format 7 or later with any file it reads whose
    SHA-256 differs from the manifest's, UN tables breaking
    `UnMirror`'s invariants or with a variable no agency's id prefix
    starts, and UN tables whose row counts or agency counts disagree with the
    manifest's."""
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
    """Reads the arc tables of `manifest`'s build. Refuses, with
    `CatalogueArtifactError`, a missing or malformed file, tables breaking
    `ArcTables`' invariants, and tables whose row counts disagree with the
    manifest's."""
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
    """Decodes the arc table files, keyed by their standard file names.
    Nodes share one `UnArc` per target row and one string per property and
    type, so the tables' memory scales with their distinct values. Refuses
    a missing `label` column, a node twice in one table, a row number out
    of range, two rows naming one node with different labels, and nulls."""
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
            # A label equal to the row's name shares its string.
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
        # CatalogueTableError and ArcTablesError are ValueErrors.
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def decode_un_mirror(files: Mapping[str, bytes], *, label: str) -> UnMirror:
    """Decodes the UN table files, keyed by their standard file names. Rows
    share one `UnArc` per arc row and one string per property, type, indicator
    and variable, so the tables' memory scales with their distinct values.
    Each file is decoded `_UN_DECODE_ROWS` rows at a time, so the lists that
    exist only while decoding have one batch."""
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
        # CatalogueTableError and UnMirrorTableError are ValueErrors.
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def _decode_un_topics(
    raw: bytes, variables: Mapping[str, UnVariable]
) -> dict[str, tuple[str, ...]]:
    """The UN topic table, each leaf sharing its string with `variables`' key."""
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
    """The files `logical` names, each logical name mapped to its standard file name, read
    from where the manifest puts them and keyed by standard name. Refuses a file whose
    SHA-256 the manifest does not record or whose bytes do not match it. Reads
    `READ_WORKERS` files at a time and refuses with the error of the earliest refused file
    in `logical` order. Logs one `origin_catalogue_file_read` line per file read, one
    WARNING `origin_catalogue_file_failed` line per file refused or not read, each naming
    the logical name in `part` and the manifest's file name in `file`, and one
    `origin_catalogue_files_read` line for the batch."""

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
    """The files of one group, `logical` mapping logical names to standard names, removed
    from `files`."""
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
    """Decodes the table files, keyed by their standard file names."""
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
        # CatalogueTableError is a ValueError.
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def _decode_superseded(raw: bytes) -> dict[str, str | None]:
    """The superseded variables, each with its successor or `None`."""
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
    """Each column of `schema` as a Python list, refusing nulls at any depth."""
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
"""The `licence` of a row that states none, as `provenances.json` encodes it."""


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
    # Rows share provenance ids and, mostly, whole provenance lists. Reusing one
    # object for each makes the table's memory scale with its distinct values.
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
    # About 100,000 leaves name about 30,000 variables, so each variable shares one string.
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
    """A graph value as stored, which may be empty, or `None`."""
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
