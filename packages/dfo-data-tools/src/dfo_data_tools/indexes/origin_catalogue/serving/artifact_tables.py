from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Final

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CardFacts,
    CatalogueTableError,
    CatalogueTables,
    ProvenanceRow,
    SourceDocumentation,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    DENOMINATOR_PROPERTY,
    ArcTables,
    WalkPage,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import (
    FamilyKey,
    FamilySummary,
    FamilyTables,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import ORIGINS, UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.schema import (
    ARC_TARGETS_FILE,
    BASE_ARCS_FILE,
    BASE_VARIABLES_FILE,
    DATASET_FACTS_FILE,
    DFO_ARCS_FILE,
    DFO_VARIABLES_FILE,
    FAMILIES_FILE,
    FORMAT_ROOT,
    MANIFEST_FILE,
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
    CatalogueManifest,
    CataloguePointer,
    WalkRequest,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, UnMirror
from dfo_data_tools.platform.publication import POINTER_FILE, VERSIONS_PREFIX
from dfo_data_tools.platform.publication.jobs import Ingestion
from dfo_data_tools.platform.publication.uri import (
    join_uri,
    read_uri_bytes,
    write_uri_bytes_if_unchanged,
)

__all__ = [
    "DEFAULT_MAX_RESIDENT_BYTES",
    "BuildUnTables",
    "CatalogueArtifactError",
    "CataloguePublishDeferred",
    "CatalogueTooLargeError",
    "EncodedBuild",
    "budget_bytes",
    "decode_family_tables",
    "decode_walk_pages",
    "format_root",
    "publish_build",
    "read_published_pointer",
    "resident_bytes",
]


DEFAULT_MAX_RESIDENT_BYTES = 384 * 1024 * 1024
"""The memory budget for one loaded build, against its manifest's recorded sizes.

Loading adds well over the recorded size to the resident set, and two builds are resident during a
swap, which the dfo-dev apis container must fit beside its surfaces. The loader refuses a build past
it, and the job takes walk families out until it fits.
"""


_PARQUET_COMPRESSION = "zstd"


VARIABLE_SCHEMA: Final = pa.schema([pa.field("variable", pa.string(), nullable=False)])


BASE_VARIABLES_SCHEMA: Final = pa.schema(
    [
        pa.field("variable", pa.string(), nullable=False),
        pa.field("provenances", pa.list_(pa.string()), nullable=False),
        pa.field("places", pa.binary(), nullable=False),
    ]
)


PROVENANCE_PLACES_SCHEMA: Final = pa.schema(
    [
        pa.field("provenance", pa.string(), nullable=False),
        pa.field("places", pa.binary(), nullable=False),
    ]
)


TOPICS_SCHEMA: Final = pa.schema(
    [
        pa.field("topic", pa.string(), nullable=False),
        pa.field("leaves", pa.list_(pa.string()), nullable=False),
    ]
)


UN_VARIABLES_SCHEMA: Final = pa.schema(
    [
        pa.field("variable", pa.string(), nullable=False),
        pa.field("series", pa.string(), nullable=False),
        pa.field("arcs", pa.list_(pa.int32()), nullable=False),
    ]
)


ARC_ROWS_SCHEMA: Final = pa.schema(
    [
        pa.field("node", pa.string(), nullable=False),
        pa.field("arcs", pa.list_(pa.int32()), nullable=False),
    ]
)


ARC_TARGETS_SCHEMA: Final = pa.schema(
    [
        pa.field("property", pa.string(), nullable=False),
        pa.field("dcid", pa.string()),
        pa.field("value", pa.string()),
        pa.field("name", pa.string()),
        pa.field("types", pa.list_(pa.string()), nullable=False),
    ]
)


ARC_TABLE_TARGETS_SCHEMA: Final = ARC_TARGETS_SCHEMA.append(pa.field("label", pa.string()))


UN_EXCLUDED_VARIABLES_SCHEMA: Final = pa.schema(
    [
        pa.field("variable", pa.string(), nullable=False),
        pa.field("series", pa.string(), nullable=False),
    ]
)


SUPERSEDED_VARIABLES_SCHEMA: Final = pa.schema(
    [
        pa.field("variable", pa.string(), nullable=False),
        pa.field("successor", pa.string()),
    ]
)


_WALK_FILTER_TYPE: Final = pa.struct(
    [
        pa.field("property", pa.string(), nullable=False),
        pa.field("value", pa.string(), nullable=False),
    ]
)


_WALK_PAGES_SCHEMA: Final = pa.schema(
    [
        pa.field("dcid", pa.string(), nullable=False),
        pa.field("property", pa.string(), nullable=False),
        pa.field("filters", pa.list_(_WALK_FILTER_TYPE), nullable=False),
        pa.field("subjects", pa.list_(pa.string()), nullable=False),
        pa.field("truncated", pa.bool_(), nullable=False),
        pa.field("cap", pa.int32(), nullable=False),
    ]
)


_FAMILIES_SCHEMA: Final = pa.schema(
    [
        pa.field("un", pa.bool_(), nullable=False),
        pa.field("population_type", pa.string(), nullable=False),
        pa.field("measured_property", pa.string(), nullable=False),
        pa.field("stat_type", pa.string(), nullable=False),
        pa.field("measurement_qualifier", pa.string()),
        pa.field("measurement_denominator", pa.string()),
        pa.field("denominator_unresolved", pa.bool_(), nullable=False),
        pa.field("role_bearing", pa.bool_(), nullable=False),
        pa.field("members", pa.list_(pa.string()), nullable=False),
        pa.field("properties", pa.list_(pa.string()), nullable=False),
        pa.field("values", pa.list_(pa.list_(pa.string())), nullable=False),
        pa.field("shared", pa.list_(pa.string()), nullable=False),
        pa.field("total", pa.string()),
        pa.field("total_name", pa.string()),
    ]
)


UN_DECODE_ROWS: Final[int] = 4_096
"""A whole column converted at once is several times the size of the tables it decodes to."""


FILES: Final[dict[str, str]] = {
    "provenances": PROVENANCES_FILE,
    "dfo_variables": DFO_VARIABLES_FILE,
    "base_variables": BASE_VARIABLES_FILE,
    "provenance_places": PROVENANCE_PLACES_FILE,
    "withheld_variables": WITHHELD_VARIABLES_FILE,
    "topics": TOPICS_FILE,
    "scan": SCAN_FILE,
    "un": UN_FILE,
    "dataset_facts": DATASET_FACTS_FILE,
    "source_documentation": SOURCE_DOCUMENTATION_FILE,
    "superseded_variables": SUPERSEDED_VARIABLES_FILE,
}


UN_MIRROR_FILES: Final[dict[str, str]] = {
    "un_variables": UN_VARIABLES_FILE,
    "un_arcs": UN_ARCS_FILE,
    "un_excluded_variables": UN_EXCLUDED_VARIABLES_FILE,
    "un_topics": UN_TOPICS_FILE,
    "un_mirror": UN_MIRROR_FILE,
}


ARC_TABLES_FILES: Final[dict[str, str]] = {
    "dfo_arcs": DFO_ARCS_FILE,
    "base_arcs": BASE_ARCS_FILE,
    "schema_arcs": SCHEMA_ARCS_FILE,
    "walk_arcs": WALK_ARCS_FILE,
    "arc_targets": ARC_TARGETS_FILE,
}


FAMILY_FILES: Final[dict[str, str]] = {"families": FAMILIES_FILE}


WALK_FILES: Final[dict[str, str]] = {"walk_pages": WALK_PAGES_FILE}


ALL_FILES: Final[dict[str, str]] = {
    **FILES,
    **UN_MIRROR_FILES,
    **ARC_TABLES_FILES,
    **FAMILY_FILES,
    **WALK_FILES,
}


class CataloguePublishDeferred(RuntimeError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class CatalogueArtifactError(Exception):
    """A published catalogue is missing, malformed, or disagrees with its manifest."""


class CatalogueTooLargeError(CatalogueArtifactError):
    """A build's tables exceed the loader's memory budget."""


@dataclass(frozen=True, slots=True)
class EncodedBuild:
    manifest: CatalogueManifest
    files: Mapping[str, bytes]


def format_root(base_uri: str) -> str:
    """The only prefix read or written."""
    return join_uri(base_uri, FORMAT_ROOT)


def checked_walk_bytes(files: Mapping[str, bytes], pages: WalkPages, *, label: str) -> int:
    decoded = decode_walk_pages(files, label=label)
    if decoded.pages != pages.pages:
        raise CatalogueArtifactError(f"{label}: the walk pages do not decode to what was encoded")
    return resident_bytes(decoded)


def check_walk_pages(arcs: ArcTables, pages: WalkPages, *, label: str) -> None:
    """Refuses a page subject no arc table has (UN dcids aside), which would read live, and a `walk`
    node that is neither a subject nor a denominator. `walk` may have withheld variables.
    """
    named: set[str] = set()
    unheld: set[str] = set()
    for page in pages.pages.values():
        for subject in page.subjects:
            if subject.startswith(UN_ID_PREFIX):
                continue
            named.add(subject)
            if arcs.arcs(subject) is None and arcs.walk_arcs(subject) is None:
                unheld.add(subject)
    if unheld:
        first = sorted(unheld)[:3]
        raise CatalogueArtifactError(
            f"{label}: no arc table holds {len(unheld)} subject(s) of the walk pages, "
            f"e.g. {first!r}"
        )
    denominators = {
        arc.dcid
        for rows in arcs.walk.values()
        for arc in rows
        if arc.property == DENOMINATOR_PROPERTY and arc.dcid is not None
    }
    if stray := sorted(arcs.walk.keys() - named - denominators):
        raise CatalogueArtifactError(
            f"{label}: {len(stray)} node(s) of the walk arc table are on no walk page and are "
            f"no walk subject's denominator, e.g. {stray[:3]!r}"
        )


def check_arc_scope(tables: CatalogueTables, arcs: ArcTables, *, label: str) -> None:
    """Refuses arc tables that disagree with the listed variables.

    An empty `dfo` node is a confirmed absence, an unlisted resolver-index subject. A `base` node
    may be any node admission admits. No `dfo` or `base` node may be a withheld non-DFO variable,
    whose arcs would reach the family summaries. A `schema` node is not listed, and every listed
    variable is in `dfo` or `base`, so none reads live.
    """
    listed = tables.dfo_variables | tables.base_variables.keys()
    refused = tables.withheld_variables - tables.dfo_variables
    for name, outside in (
        (
            "dfo",
            sorted(
                node
                for node, rows in arcs.dfo.items()
                if (node not in tables.dfo_variables if rows else node in listed) or node in refused
            ),
        ),
        ("base", sorted(arcs.base.keys() & refused)),
        ("schema", sorted(arcs.schema.keys() & listed)),
    ):
        if outside:
            raise CatalogueArtifactError(
                f"{label}: {len(outside)} node(s) of the {name} arc table are outside its "
                f"scope, e.g. {outside[:3]!r}"
            )
    if unheld := sorted(listed - arcs.dfo.keys() - arcs.base.keys()):
        raise CatalogueArtifactError(
            f"{label}: the dfo and base arc tables hold none of {len(unheld)} listed "
            f"variable(s), e.g. {unheld[:3]!r}"
        )


@dataclass(frozen=True, slots=True)
class StagedBuild:
    root: str
    build: EncodedBuild


def stage_build(base_uri: str, build: EncodedBuild) -> StagedBuild:
    """Uploads the manifest last. Unreferenced builds age out like superseded ones."""
    root = format_root(base_uri)
    prefix = join_uri(root, VERSIONS_PREFIX, build.manifest.build_id)
    payloads = [*build.files.items(), (MANIFEST_FILE, build.manifest.to_json().encode("utf-8"))]
    for name, data in payloads:
        uri = join_uri(prefix, name)
        if not write_uri_bytes_if_unchanged(uri, data, expected_generation=None):
            raise CatalogueArtifactError(
                f"{uri} already exists; a build directory is written once, by the run that "
                "created it"
            )
    return StagedBuild(root, build)


def publish_build(
    base_uri: str,
    build: EncodedBuild | StagedBuild,
    *,
    expected_generation: str | None,
    before_commit: Callable[[], None] | None = None,
) -> bool:
    root = format_root(base_uri)
    staged = build if isinstance(build, StagedBuild) else stage_build(base_uri, build)
    if staged.root != root:
        raise CatalogueArtifactError("Cannot publish a build staged under a different root")
    build = staged.build
    pointer = CataloguePointer(build_id=build.manifest.build_id, identity=build.manifest.identity)
    # A slow upload may have exhausted the caller's lease, so check at the pointer write.
    if before_commit is not None:
        before_commit()
    return write_uri_bytes_if_unchanged(
        join_uri(root, POINTER_FILE),
        pointer.to_json().encode("utf-8"),
        expected_generation=expected_generation,
    )


def encode_parquet(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    pq.write_table(table, sink, compression=_PARQUET_COMPRESSION)
    return sink.getvalue()


def encode_variables(variables: frozenset[str]) -> bytes:
    return encode_parquet(pa.table({"variable": sorted(variables)}, schema=VARIABLE_SCHEMA))


def encode_provenances(provenances: Mapping[str, ProvenanceRow]) -> bytes:
    rows = [
        {
            "id": row.id,
            "data_commons": row.data_commons.id,
            "source": {"ref": row.source.ref, "label": row.source.label},
            "name": row.name,
            "url": row.url,
            "segment": row.segment,
            "dataset": (
                None
                if row.dataset is None
                else {"ref": row.dataset.ref, "label": row.dataset.label}
            ),
            "licence": {
                "type": row.licence.type,
                "label": row.licence.label,
                "url": row.licence.url,
            },
        }
        for row in sorted(provenances.values(), key=lambda row: row.id)
    ]
    return json.dumps(rows, sort_keys=True).encode("utf-8")


def encode_dataset_facts(dataset_facts: Mapping[str, CardFacts]) -> bytes:
    rows = [
        {
            "ref": ref,
            "description": facts.description,
            "license_type": facts.license_type,
            "update_cadence": facts.update_cadence,
            "years_covered": facts.years_covered,
            "source_url": facts.source_url,
        }
        for ref, facts in sorted(dataset_facts.items())
    ]
    return json.dumps(rows, sort_keys=True).encode("utf-8")


def encode_source_documentation(documentation: Mapping[str, SourceDocumentation]) -> bytes:
    rows = [
        {
            "ref": ref,
            "provenances": list(entry.provenances),
            "publisher": entry.publisher,
            "source_data_url": entry.source_data_url,
            "citation": entry.citation,
            "license_url": entry.license_url,
            "last_update": entry.last_update,
            "next_expected_update": entry.next_expected_update,
            "documents": {prop: list(values) for prop, values in entry.documents.items()},
            "partial_periods": dict(entry.partial_periods),
            "citations": dict(entry.citations),
        }
        for ref, entry in sorted(documentation.items())
    ]
    return json.dumps(rows, sort_keys=True).encode("utf-8")


def encode_base_variables(tables: CatalogueTables) -> bytes:
    width = bitset_width(len(tables.scan_places))
    variables = sorted(tables.base_variables)
    return encode_parquet(
        pa.table(
            {
                "variable": variables,
                "provenances": [list(tables.base_variables[v].provenances) for v in variables],
                "places": [
                    tables.base_variables[v].places.to_bytes(width, "little") for v in variables
                ],
            },
            schema=BASE_VARIABLES_SCHEMA,
        )
    )


def encode_provenance_places(tables: CatalogueTables) -> bytes:
    width = bitset_width(len(tables.scan_places))
    provenances = sorted(tables.provenance_places)
    return encode_parquet(
        pa.table(
            {
                "provenance": provenances,
                "places": [
                    tables.provenance_places[pid].to_bytes(width, "little") for pid in provenances
                ],
            },
            schema=PROVENANCE_PLACES_SCHEMA,
        )
    )


def encode_scan(tables: CatalogueTables) -> bytes:
    payload = {
        "places": list(tables.scan_places),
        "levels": {
            source: [{"place_type": level.place_type, "within": level.within} for level in levels]
            for source, levels in tables.scan_levels.items()
        },
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def encode_un_mirror(mirror: UnMirror) -> dict[str, bytes]:
    """Rows are numbered over sorted dcids, so equal tables encode to equal bytes."""
    variables = sorted(mirror.variables)
    rows: dict[UnArc, int] = {}
    arc_lists = [
        [rows.setdefault(arc, len(rows)) for arc in mirror.variables[dcid].arcs]
        for dcid in variables
    ]
    excluded = sorted(mirror.excluded_variables)
    topics = sorted(mirror.topics)
    return {
        UN_VARIABLES_FILE: encode_parquet(
            pa.table(
                {
                    "variable": variables,
                    "series": [mirror.variables[dcid].series for dcid in variables],
                    "arcs": arc_lists,
                },
                schema=UN_VARIABLES_SCHEMA,
            )
        ),
        UN_ARCS_FILE: _encode_arc_targets(list(rows)),
        UN_EXCLUDED_VARIABLES_FILE: encode_parquet(
            pa.table(
                {
                    "variable": excluded,
                    "series": [mirror.excluded_variables[dcid] for dcid in excluded],
                },
                schema=UN_EXCLUDED_VARIABLES_SCHEMA,
            )
        ),
        UN_TOPICS_FILE: encode_parquet(
            pa.table(
                {"topic": topics, "leaves": [list(mirror.topics[topic]) for topic in topics]},
                schema=TOPICS_SCHEMA,
            )
        ),
        UN_MIRROR_FILE: json.dumps(
            {
                "exclusions": dict(mirror.exclusions),
                "series_names": dict(mirror.excluded_series_names),
                "agencies": {
                    segment: {
                        "series": counts.series,
                        "variables": counts.variables,
                        "excluded_series": counts.excluded_series,
                        "excluded_variables": counts.excluded_variables,
                    }
                    for segment, counts in mirror.agencies.items()
                },
            },
            sort_keys=True,
        ).encode("utf-8"),
    }


def encode_arc_tables(arcs: ArcTables) -> dict[str, bytes]:
    """Rows are numbered over sorted dcids, so equal tables encode to equal bytes."""
    rows: dict[UnArc, int] = {}
    encoded: dict[str, bytes] = {}
    for name, table in (
        (DFO_ARCS_FILE, arcs.dfo),
        (BASE_ARCS_FILE, arcs.base),
        (SCHEMA_ARCS_FILE, arcs.schema),
        (WALK_ARCS_FILE, arcs.walk),
    ):
        nodes = sorted(table)
        arc_lists = [[rows.setdefault(arc, len(rows)) for arc in table[node]] for node in nodes]
        encoded[name] = encode_parquet(
            pa.table({"node": nodes, "arcs": arc_lists}, schema=ARC_ROWS_SCHEMA)
        )
    encoded[ARC_TARGETS_FILE] = _encode_arc_targets(list(rows), labels=arcs.labels)
    return encoded


def _encode_arc_targets(
    rows: list[UnArc], *, labels: Mapping[str, str | None] | None = None
) -> bytes:
    columns: dict[str, list[Any]] = {
        "property": [arc.property for arc in rows],
        "dcid": [arc.dcid for arc in rows],
        "value": [arc.value for arc in rows],
        "name": [arc.name for arc in rows],
        "types": [list(arc.types) for arc in rows],
    }
    if labels is None:
        return encode_parquet(pa.table(columns, schema=ARC_TARGETS_SCHEMA))
    columns["label"] = [None if arc.dcid is None else labels[arc.dcid] for arc in rows]
    return encode_parquet(pa.table(columns, schema=ARC_TABLE_TARGETS_SCHEMA))


def encode_walk_pages(pages: WalkPages) -> bytes:
    """In request order, so equal pages encode to equal bytes."""
    requests = sorted(pages.pages)
    return encode_parquet(
        pa.table(
            {
                "dcid": [request.dcid for request in requests],
                "property": [request.property for request in requests],
                "filters": [
                    [{"property": key, "value": value} for key, value in request.filters]
                    for request in requests
                ],
                "subjects": [list(pages.pages[request].subjects) for request in requests],
                "truncated": [pages.pages[request].truncated for request in requests],
                "cap": [pages.pages[request].cap for request in requests],
            },
            schema=_WALK_PAGES_SCHEMA,
        )
    )


def encode_families(families: FamilyTables) -> bytes:
    """In key order, so equal tables encode to equal bytes."""
    rows = [
        (un, key, summary)
        for un, table in ((False, families.arcs), (True, families.un))
        for key, summary in sorted(table.items(), key=lambda item: _key_order(item[0]))
    ]
    return encode_parquet(
        pa.table(
            {
                "un": [un for un, _, _ in rows],
                **{
                    name: [key[at] for _, key, _ in rows]
                    for at, name in enumerate(FamilyKey._fields)
                },
                "members": [list(summary.members) for _, _, summary in rows],
                "properties": [list(summary.values) for _, _, summary in rows],
                "values": [
                    [list(found) for found in summary.values.values()] for _, _, summary in rows
                ],
                "shared": [list(summary.shared) for _, _, summary in rows],
                "total": [summary.total for _, _, summary in rows],
                "total_name": [summary.total_name for _, _, summary in rows],
            },
            schema=_FAMILIES_SCHEMA,
        )
    )


def _key_order(key: FamilyKey) -> tuple[tuple[bool, str], ...]:
    return tuple((field is not None, str(field or "")) for field in key)


def family_row_counts(families: FamilyTables) -> dict[str, int]:
    return {"families": len(families.arcs), "un_families": len(families.un)}


def walk_row_counts(pages: WalkPages) -> dict[str, int]:
    return {
        "walk_pages": len(pages.pages),
        "walk_page_subjects": sum(len(page.subjects) for page in pages.pages.values()),
    }


def arc_row_counts(arcs: ArcTables) -> dict[str, int]:
    tables = {
        "dfo_arcs": arcs.dfo,
        "base_arcs": arcs.base,
        "schema_arcs": arcs.schema,
        "walk_arcs": arcs.walk,
    }
    return {
        **{name: len(table) for name, table in tables.items()},
        **{
            f"{name}_empty": sum(not row for row in table.values())
            for name, table in tables.items()
        },
        "arc_targets": len(
            {arc for table in tables.values() for row in table.values() for arc in row}
        ),
    }


def un_row_counts(mirror: UnMirror) -> dict[str, int]:
    return {
        "un_variables": len(mirror.variables),
        "un_arcs": len({arc for variable in mirror.variables.values() for arc in variable.arcs}),
        "un_excluded_variables": len(mirror.excluded_variables),
        "un_excluded_series": len(mirror.exclusions),
        "un_series": len({variable.series for variable in mirror.variables.values()}),
        "un_topics": len(mirror.topics),
    }


def row_counts(tables: CatalogueTables) -> dict[str, int]:
    by_origin = {origin.id: 0 for origin in ORIGINS.values()}
    for row in tables.provenances.values():
        by_origin[row.data_commons.id] += 1
    return {
        "provenances": len(tables.provenances),
        **{f"provenances_{origin}": count for origin, count in by_origin.items()},
        "dfo_variables": len(tables.dfo_variables),
        "base_variables": len(tables.base_variables),
        "provenance_places": len(tables.provenance_places),
        "withheld_variables": len(tables.withheld_variables),
        "topics": len(tables.topics),
        "scan_places": len(tables.scan_places),
        "un_blocked_places": len(tables.un_blocked_places),
        "dataset_facts": len(tables.dataset_facts),
        "source_documentation": len(tables.source_documentation),
        "superseded_variables": len(tables.superseded),
        "successor_variables": sum(
            successor is not None for successor in tables.superseded.values()
        ),
    }


def bitset_width(places: int) -> int:
    return (places + 7) // 8


def resident_bytes(
    tables: CatalogueTables | UnMirror | ArcTables | FamilyTables | WalkPages,
) -> int:
    """Every reachable object counted once, by `sys.getsizeof`."""
    seen: set[int] = set()
    stack: list[Any] = [tables]
    total = 0
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if isinstance(obj, Mapping):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, tuple | list | set | frozenset):
            stack.extend(obj)
        elif is_dataclass(obj) and not isinstance(obj, type):
            stack.extend(getattr(obj, f.name) for f in fields(obj))
    return total


def read_published_pointer(base_uri: str) -> CataloguePointer | None:
    """`None` when missing or malformed."""
    uri = join_uri(format_root(base_uri), POINTER_FILE)
    try:
        return CataloguePointer.from_json(read_uri_bytes(uri))
    except (FileNotFoundError, ValueError):
        return None


def budget_bytes(manifest: CatalogueManifest) -> int:
    return (
        manifest.resident_bytes
        + manifest.un_mirror.resident_bytes
        + manifest.arc_tables.resident_bytes
        + manifest.families.resident_bytes
        + manifest.walk_pages.resident_bytes
    )


UN_FACTS_FORMAT: Final[int] = 7


@dataclass(frozen=True, slots=True)
class BuildUnTables:
    build_id: str
    format_version: int
    rows: Mapping[str, ProvenanceRow]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    blocked_places: frozenset[str]
    mirror: UnMirror


def un_entries(
    read: Callable[[str], bytes],
    logical: str,
    files: Mapping[str, str],
    refs: set[str],
    *,
    required: bool,
    label: str,
) -> list[Any]:
    """Only items in `refs`, so the current decoder reads them whatever the other items' format.
    When `required`, refuses a missing file or ref.
    """
    if logical not in files and not required:
        return []
    entries = [item for item in json.loads(read(logical)) if item["ref"] in refs]
    if required and (missing := refs - {item["ref"] for item in entries}):
        raise CatalogueArtifactError(
            f"{label} is format 7 or later and its {logical!r} file holds no record for "
            f"UN entries {sorted(missing)!r}"
        )
    return entries


def walk_pages_from(
    prefix: str, manifest: CatalogueManifest, files: Mapping[str, bytes]
) -> WalkPages:
    label = f"catalogue build {manifest.build_id!r} at {prefix!r}"
    pages = decode_walk_pages(files, label=label, ingestion=manifest.ingestion)
    counts = walk_row_counts(pages)
    if counts != dict(manifest.walk_pages.row_counts):
        raise CatalogueArtifactError(
            f"{label} has walk page row counts {counts!r}, but its manifest records "
            f"{dict(manifest.walk_pages.row_counts)!r}"
        )
    return pages


def decode_walk_pages(
    files: Mapping[str, bytes], *, label: str, ingestion: Ingestion | None = None
) -> WalkPages:
    try:
        strings: dict[str, str] = {}
        pages: dict[WalkRequest, WalkPage] = {}
        for dcid, property, filters, subjects, truncated, cap in parquet_rows(
            files[WALK_PAGES_FILE], _WALK_PAGES_SCHEMA
        ):
            pairs = [(pair["property"], pair["value"]) for pair in filters]
            request = WalkRequest.of(dcid, property=property, filters=dict(pairs))
            if len(request.filters) != len(pairs):
                raise CatalogueTableError(f"walk request {request!r} names a filter twice")
            if request in pages:
                raise CatalogueTableError(f"walk request {request!r} appears twice")
            if len(subjects) > cap:
                raise CatalogueTableError(f"walk request {request!r} holds more than its cap")
            pages[request] = WalkPage(
                subjects=tuple(strings.setdefault(subject, subject) for subject in subjects),
                truncated=truncated,
                cap=cap,
            )
        return WalkPages(pages=pages, ingestion=ingestion)
    except (ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def decode_family_tables(files: Mapping[str, bytes], *, label: str) -> FamilyTables:
    try:
        strings: dict[str, str] = {}
        tables: tuple[dict[FamilyKey, FamilySummary], dict[FamilyKey, FamilySummary]] = ({}, {})
        for (
            un,
            population_type,
            measured_property,
            stat_type,
            qualifier,
            denominator,
            unresolved,
            role_bearing,
            members,
            properties,
            values,
            shared,
            total,
            total_name,
        ) in parquet_rows(files[FAMILIES_FILE], _FAMILIES_SCHEMA):
            key = FamilyKey(
                population_type=strings.setdefault(population_type, population_type),
                measured_property=strings.setdefault(measured_property, measured_property),
                stat_type=strings.setdefault(stat_type, stat_type),
                measurement_qualifier=qualifier and strings.setdefault(qualifier, qualifier),
                measurement_denominator=denominator
                and strings.setdefault(denominator, denominator),
                denominator_unresolved=unresolved,
                role_bearing=role_bearing,
            )
            table = tables[un]
            if key in table:
                raise CatalogueTableError(f"family {key!r} appears twice")
            if not members or len(set(members)) != len(members):
                raise CatalogueTableError(f"family {key!r} lists its members malformed")
            if len(properties) != len(values) or len(set(properties)) != len(properties):
                raise CatalogueTableError(f"family {key!r} lists its properties malformed")
            if any(not found or len(set(found)) != len(found) for found in values):
                raise CatalogueTableError(f"family {key!r} lists a property's values malformed")
            by_property = {
                strings.setdefault(prop, prop): tuple(strings.setdefault(v, v) for v in found)
                for prop, found in zip(properties, values, strict=True)
            }
            if any(len(by_property.get(prop, ())) != 1 for prop in shared):
                raise CatalogueTableError(f"family {key!r} shares a property it lists malformed")
            if (total is None) != (total_name is None):
                raise CatalogueTableError(f"family {key!r} has a total without a name")
            table[key] = FamilySummary(
                members=tuple(members),
                values=by_property,
                shared={strings[prop]: by_property[prop][0] for prop in shared},
                total=total,
                total_name=total_name,
                un_only=un,
            )
        return FamilyTables(arcs=tables[0], un=tables[1])
    except (ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise CatalogueArtifactError(f"{label}: {exc!r}") from exc


def parquet_rows(raw: bytes, schema: pa.Schema) -> Iterator[tuple[Any, ...]]:
    """Refuses a null in any list item or non-nullable field."""
    batches = pq.ParquetFile(io.BytesIO(raw)).iter_batches(
        batch_size=UN_DECODE_ROWS, columns=schema.names, use_threads=False
    )
    for read in batches:
        batch = read.select(schema.names).cast(schema)
        for column_field, column in zip(schema, batch.columns, strict=True):
            nulls = 0 if column_field.nullable else column.null_count
            if pa.types.is_list(column.type):
                nulls += pc.list_flatten(column).null_count
            if nulls:
                raise ValueError(f"column {column_field.name!r} holds {nulls} null(s)")
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)
