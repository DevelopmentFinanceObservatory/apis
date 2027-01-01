from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from importlib import resources
from typing import Final, Literal, Protocol

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.origin_catalogue.serving.card_facts import (
    CHILD_PROPERTIES,
    DOCUMENT_PROPERTIES,
    DOCUMENTATION_CHILD_PROPERTIES,
    LICENCE_PROPERTIES,
    PROVENANCE_TYPE,
    Arcs,
    card_facts_of,
    first_dataset_parent,
    licence_labels_of,
    licence_of,
    node_label,
    publisher_node_of,
    source_documentation_of,
    without_unresolved,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseTables,
    CardFacts,
    CatalogueTables,
    DatasetRef,
    ProvenanceRow,
    SourceDocumentation,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.origin_catalogue.tables.registry import Registry
from dfo_data_tools.indexes.origin_catalogue.tables.schema import (
    CATALOGUE_FORMAT_VERSION,
    CatalogueManifest,
    identity_key,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnMirrorFaultKind
from dfo_data_tools.platform.publication.jobs import BigQueryReader
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

__all__ = [
    "BASE_ARC_MODULES",
    "BASE_INDEX_URI",
    "ENUMERATION_MODULES",
    "JOB_MODULES",
    "UN_MIRROR_MODULES",
    "WALK_MODULES",
    "WALK_REQUEST_MODULES",
    "BaseIndexReader",
    "BaseTablesBuilder",
    "CatalogueBuildError",
    "CatalogueGraph",
    "CataloguePointerReadError",
    "CatalogueRefusedError",
    "DfoHoldings",
    "ProvenanceStage",
    "Refusal",
    "RefusalKind",
    "UnGraph",
    "base_tables_key",
    "identity_inputs",
    "iso_week",
    "read_dfo_holdings",
    "source_digest",
    "un_mirror_key",
]


STATE_FILE = "catalogue_state.json"


REFUSAL_FILE: Final[str] = "catalogue_refusal.json"

REFUSAL_RETRY_SECONDS: Final[float] = 6 * 3600.0
"""The graph can be corrected without changing the identity, so a held build runs again."""


DEFAULT_CYCLE_SECONDS = 900.0  # Cloud Scheduler's 15-minute cadence.


USER_AGENT = "dfo-origin-catalogue"


MAX_RUN_SECONDS: Final[float] = 7200.0
"""Must equal the Cloud Run Job template's `timeout`. A lease lapses after it, and pruning uses it
as its grace period.
"""


WEEK_SECONDS: Final[float] = 7 * 86_400.0

PUBLISH_RESERVE_SECONDS: Final[float] = 900.0
"""Held back from the UN stage's deadline for the deadline-less topic walk and final writes."""


UN_STAGE_RESERVE_SECONDS: Final[float] = 1800.0
"""Held back from the base-table deadline for the UN stage, which waits on UN rate limits."""


WALK_STAGE_RESERVE_SECONDS: Final[float] = 900.0
"""Held back from the arc stage for the walk stage. A family it cannot finish is left out and the
build publishes.
"""


ARC_STAGE_RESERVE_SECONDS: Final[float] = 1500.0
"""Held back from the base-table deadline for the arc stage. A build that rebuilds the base tables
reads every base variable's arcs again.
"""


MAX_SOURCE_SUBJECTS: Final[int] = 5000
"""A longer list fails the build, since truncating would silently drop provenances."""


SOURCE_NODES_PER_REQUEST: Final[int] = 500

UN_PROBE_VARIABLE: Final[str] = "undata/who/MORT_U5_RATE"
"""The UN front door refuses a GET by its places, whatever the variable."""


COUNTRY_PREFIX = "country/"


PROVENANCE_PROPERTIES: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(
        (
            "typeOf",
            "name",
            "url",
            "source",
            "isPartOf",
            *CHILD_PROPERTIES,
            *DOCUMENTATION_CHILD_PROPERTIES,
        )
    )
)

_PARENT_PROPERTIES: Final[tuple[str, ...]] = ("typeOf", "name", "url", "isPartOf")
"""A Dataset's `isPartOf` names its publisher."""


_DOCUMENTATION_PROPERTIES: Final[tuple[str, ...]] = ("name", *DOCUMENT_PROPERTIES)

BASE_INDEX_URI: Final[str] = (
    "https://storage.googleapis.com/datcom-nl-models/"
    "base_uae_mem_2025_11_03_07_10_42/embeddings.csv"
)
"""The index base Data Commons answers `/v2/resolve` from, as the `catalog.yaml` of
datacommonsorg/website pins for prod.
"""


class CatalogueBuildError(Exception):
    """An input the catalogue cannot represent."""


class CataloguePointerReadError(Exception):
    """`current.json` could not be read for a reason other than absence, and publication needs a
    reliable generation token.
    """


class CatalogueGraph(Protocol):
    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage: ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


class UnGraph(CatalogueGraph, Protocol):
    """`clear` forgets the blocked places, so the probe can name them again."""

    def clear(self) -> None: ...

    def observation_facets_batch(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        domains: tuple[str, ...] | None = None,
    ) -> dict[str, dict[str, list[Facet]]]: ...

    def blocked_observation_entities(self) -> frozenset[str]: ...


class BaseTablesBuilder(Protocol):
    def __call__(
        self,
        *,
        graph: GraphClient,
        registry: Registry,
        admitted_base_provenances: Mapping[str, ProvenanceRow],
        dfo_provenances: frozenset[str],
        deadline: float | None = None,
    ) -> BaseTables: ...


class BaseIndexReader(Protocol):
    def __call__(self, uri: str) -> Iterable[str]: ...


_ROOT: Final = "dfo_data_tools.indexes.origin_catalogue"


_BUILD: Final = f"{_ROOT}.build"


_SERVING: Final = f"{_ROOT}.serving"


_TABLES: Final = f"{_ROOT}.tables"


SourceFiles = tuple[tuple[str, str], ...]

JOB_MODULES: Final[SourceFiles] = (
    (_BUILD, "arc_reads.py"),
    (_TABLES, "arc_tables.py"),
    (_SERVING, "artifact.py"),
    (_SERVING, "artifact_tables.py"),
    (_SERVING, "card_facts.py"),
    (_BUILD, "enumerate.py"),
    (_TABLES, "families.py"),
    (_BUILD, "job.py"),
    (_BUILD, "job_identity.py"),
    (_BUILD, "job_stages.py"),
    (_TABLES, "node_reads.py"),
    (_TABLES, "origins.py"),
    (_TABLES, "registry.py"),
    (_TABLES, "schema.py"),
    (_TABLES, "successors.py"),
    (_TABLES, "topic_walk.py"),
    (_TABLES, "un_mirror.py"),
    (_BUILD, "walk_table.py"),
)
"""Modules whose code shapes a build: a change changes the identity. Serving modules are left out,
so a serving change triggers no build.
"""


ENUMERATION_MODULES: Final[SourceFiles] = ((_BUILD, "enumerate.py"), (_TABLES, "topic_walk.py"))
"""A change rebuilds the base tables."""


BASE_ARC_MODULES: Final[SourceFiles] = (
    (_BUILD, "arc_reads.py"),
    (_TABLES, "arc_tables.py"),
    (_TABLES, "node_reads.py"),
)
"""A change reads every base variable's arcs again. `un_mirror.py` is left out, so a change to it
keeps the reused base arcs.
"""


WALK_MODULES: Final[SourceFiles] = ((_BUILD, "walk_table.py"),)
"""A change here or in `WALK_REQUEST_MODULES` sweeps every walk family again."""


WALK_REQUEST_MODULES: Final[SourceFiles] = (
    ("dfo_data_tools.indexes.statvar_members", "reverse.py"),
)
"""Forms the walk request that keys the walk pages, so it must be in the identity."""


UN_MIRROR_MODULES: Final[SourceFiles] = (
    (_TABLES, "node_reads.py"),
    (_TABLES, "topic_walk.py"),
    (_TABLES, "un_mirror.py"),
)
"""A change enumerates the UN tables again."""


def iso_week(at: datetime) -> str:
    year, week, _ = at.astimezone(UTC).isocalendar()
    return f"{year}-W{week:02d}"


@cache
def source_digest(modules: SourceFiles) -> str:
    digest = hashlib.sha256()
    for package, name in sorted(modules):
        data = resources.files(package).joinpath(name).read_bytes()
        digest.update(f"{package}/{name}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def walk_code() -> str:
    return identity_key(
        {
            "walk": source_digest(WALK_MODULES),
            "walk_request": source_digest(WALK_REQUEST_MODULES),
        }
    )


def identity_inputs(
    *,
    registry_digest: str,
    dfo_stamp: str,
    week: str,
    job_code: str,
    enumeration_code: str,
    base_arc_code: str,
    un_mirror_code: str,
    walk_code: str,
    base_index: str,
) -> dict[str, str]:
    """`enumeration_code`, `base_arc_code`, `un_mirror_code` and `walk_code` are recorded so the
    next build can tell what it may reuse.
    """
    return {
        "format_version": str(CATALOGUE_FORMAT_VERSION),
        "job_code": job_code,
        "enumeration_code": enumeration_code,
        "base_arc_code": base_arc_code,
        "un_mirror_code": un_mirror_code,
        "walk_code": walk_code,
        "registry": registry_digest,
        "dfo_fingerprint": dfo_stamp,
        "iso_week": week,
        "base_index": base_index,
    }


def base_tables_key(
    *,
    registry_digest: str,
    base_provenances: Iterable[str],
    dfo_provenances: Iterable[str],
    week: str,
    enumeration_code: str,
) -> str:
    """Every base-table input besides the graph. DFO's variables are left out, so an ingestion with
    no new provenance reuses the tables.
    """
    return identity_key(
        {
            "format_version": str(CATALOGUE_FORMAT_VERSION),
            "enumeration_code": enumeration_code,
            "registry": registry_digest,
            "base_provenances": "\n".join(sorted(base_provenances)),
            "dfo_provenances": "\n".join(sorted(dfo_provenances)),
            "iso_week": week,
        }
    )


def un_mirror_key(*, registry_digest: str, week: str, un_mirror_code: str) -> str:
    return identity_key(
        {
            "format_version": str(CATALOGUE_FORMAT_VERSION),
            "un_mirror_code": un_mirror_code,
            "registry": registry_digest,
            "iso_week": week,
        }
    )


def published_un_mirror_key(manifest: CatalogueManifest) -> str | None:
    """`None` when that build reused its UN tables, since no enumeration of its week stands behind
    them.
    """
    week = manifest.identity_inputs.get("iso_week")
    un_mirror_code = manifest.identity_inputs.get("un_mirror_code")
    if week is None or un_mirror_code is None or manifest.un_carried_forward is not None:
        return None
    return un_mirror_key(
        registry_digest=manifest.registry_hash, week=week, un_mirror_code=un_mirror_code
    )


def published_base_tables_key(manifest: CatalogueManifest, tables: CatalogueTables) -> str | None:
    week = manifest.identity_inputs.get("iso_week")
    enumeration_code = manifest.identity_inputs.get("enumeration_code")
    if week is None or enumeration_code is None:
        return None
    return base_tables_key(
        registry_digest=manifest.registry_hash,
        base_provenances=(
            pid for pid, row in tables.provenances.items() if row.data_commons == BASE
        ),
        dfo_provenances=tables.dfo_provenances,
        week=week,
        enumeration_code=enumeration_code,
    )


@dataclass(frozen=True, slots=True)
class DfoHoldings:
    provenances: frozenset[str]
    variables: frozenset[str]
    pairs: int


def read_dfo_holdings(bq: BigQueryReader, *, connection: str) -> DfoHoldings:
    """`Observation` joins `TimeSeries` on `facet_id` for its provenance. Spanner refuses `DISTINCT`
    in `EXTERNAL_QUERY`, so BigQuery aggregates. Raises `CatalogueBuildError` for a facet with no
    provenance.
    """
    sql = (
        "SELECT DISTINCT o.variable_measured AS variable, f.provenance AS provenance\n"
        f'FROM EXTERNAL_QUERY("{connection}", '
        '"SELECT variable_measured, facet_id FROM Observation") AS o\n'
        "LEFT JOIN (\n"
        "  SELECT DISTINCT facet_id, provenance\n"
        f'  FROM EXTERNAL_QUERY("{connection}", "SELECT facet_id, provenance FROM TimeSeries")\n'
        ") AS f USING (facet_id)"
    )
    rows = bq.query(sql)
    orphans = sorted({str(row["variable"]) for row in rows if not row["provenance"]})
    if orphans:
        raise CatalogueBuildError(
            f"{len(orphans)} variable(s) have observations whose facet has no TimeSeries "
            f"provenance, e.g. {orphans[:10]!r}"
        )
    return DfoHoldings(
        provenances=frozenset(str(row["provenance"]) for row in rows),
        variables=frozenset(str(row["variable"]) for row in rows),
        pairs=len(rows),
    )


type RefusalKind = (
    Literal[
        "base_source_without_variables",
        "exclusion_not_held",
        "dfo_provenance_under_unreviewed_source",
        "dfo_provenance_without_source",
        "provenance_without_url",
        "un_agency_root_group_missing",
        "un_carried_agency_mismatch",
        "un_carried_exclusions_mismatch",
        "un_carried_segment_mismatch",
        "un_exclusion_provenance_not_held",
        "un_successor_not_held",
        "un_successor_ambiguous",
        "un_successor_not_served",
    ]
    | UnMirrorFaultKind
)


@dataclass(frozen=True, slots=True)
class Refusal:
    """One reason the build may not publish. `subject` is the dcid at fault."""

    kind: RefusalKind
    subject: str
    detail: str


class CatalogueRefusedError(Exception):
    """The build found at least one `Refusal` and published nothing."""

    def __init__(self, refusals: Sequence[Refusal]) -> None:
        self.refusals = tuple(refusals)
        super().__init__(
            f"refused to publish on {len(self.refusals)} refusal(s): "
            + ", ".join(f"{r.kind} {r.subject}" for r in self.refusals)
        )


@dataclass(frozen=True, slots=True)
class ProvenanceStage:
    rows: Mapping[str, ProvenanceRow]
    by_source: Mapping[str, tuple[str, ...]]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    refusals: tuple[Refusal, ...]

    @property
    def base_rows(self) -> dict[str, ProvenanceRow]:
        return {pid: row for pid, row in self.rows.items() if row.data_commons == BASE}

    @property
    def dfo_ids(self) -> frozenset[str]:
        return frozenset(pid for pid, row in self.rows.items() if row.data_commons == DFO)


def first(arcs: Mapping[str, tuple[str, ...]] | None, prop: str) -> str | None:
    for value in (arcs or {}).get(prop, ()):
        if value and value != UNRESOLVED_NODE:
            return value
    return None


type ArcsByDcid = Mapping[str, dict[str, tuple[str, ...]] | None]


def read_parents(
    graph: CatalogueGraph, arcs: ArcsByDcid
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    parents = sorted({p for node in arcs.values() for p in (node or {}).get("isPartOf", ())})
    if not parents:
        return {}
    return without_unresolved(graph.node_arcs_many(parents, properties=_PARENT_PROPERTIES))


def provenance_dataset(arcs: Arcs | None, parents: ArcsByDcid) -> DatasetRef | None:
    ref, parent_arcs = first_dataset_parent((arcs or {}).get("isPartOf", ()), parents)
    if ref is None:
        return None
    return DatasetRef(ref=ref, label=node_label(parent_arcs, ref) or ref)


def title(
    provenance: str, arcs: Arcs | None, dataset: DatasetRef | None, parents: ArcsByDcid
) -> str:
    """A provenance's `name` is usually an import slug, so the parent Dataset's name comes first."""
    return (
        (node_label(parents.get(dataset.ref), dataset.ref) if dataset is not None else None)
        or node_label(arcs, provenance)
        or provenance
    )


def _licence_labels(
    graph: CatalogueGraph, rows: Mapping[str, ProvenanceRow], arcs: ArcsByDcid
) -> dict[str, str]:
    licences = list(
        dict.fromkeys(
            licence
            for provenance in rows
            for licence in (arcs.get(provenance) or {}).get("licenseType", ())
        )
    )
    if not licences:
        return {}
    return licence_labels_of(
        without_unresolved(graph.node_arcs_many(licences, properties=LICENCE_PROPERTIES))
    )


def _entry_facts(
    graph: CatalogueGraph,
    rows: Mapping[str, ProvenanceRow],
    arcs: ArcsByDcid,
    parents: ArcsByDcid,
    licence_labels: Mapping[str, str],
) -> tuple[dict[str, CardFacts], dict[str, SourceDocumentation]]:
    """An orphan is its sole child, documented only when typed `Provenance`."""
    children_of: dict[str, dict[str, Arcs]] = {}
    for provenance in rows:
        node = arcs.get(provenance) or {}
        if PROVENANCE_TYPE not in node.get("typeOf", ()):
            continue
        for parent in node.get("isPartOf", ()):
            children_of.setdefault(parent, {})[provenance] = node
    entries: dict[str, tuple[Arcs | None, dict[str, Arcs], str | None]] = {}
    for row in rows.values():
        ref = entry_ref(row)
        if ref in entries:
            continue
        node = arcs.get(row.id) or {}
        if row.dataset is None:
            entries[ref] = (None, {row.id: node}, publisher_node_of(None, node))
        else:
            dataset_arcs = parents.get(ref)
            entries[ref] = (
                dataset_arcs,
                children_of.get(ref, {}),
                publisher_node_of(dataset_arcs, node),
            )
    publishers = [publisher for _, _, publisher in entries.values() if publisher is not None]
    documented = [child for _, children, _ in entries.values() for child in children]
    targets = sorted({*publishers, *documented})
    batch = (
        without_unresolved(graph.node_arcs_many(targets, properties=_DOCUMENTATION_PROPERTIES))
        if targets
        else {}
    )

    facts: dict[str, CardFacts] = {}
    documentation: dict[str, SourceDocumentation] = {}
    for ref, (dataset_arcs, children, publisher) in entries.items():
        facts[ref] = card_facts_of(dataset_arcs, children, licence_labels)
        entry = source_documentation_of(
            {
                child: {
                    **child_arcs,
                    **{
                        prop: (batch.get(child) or {}).get(prop, ()) for prop in DOCUMENT_PROPERTIES
                    },
                }
                for child, child_arcs in children.items()
            },
            node_label(batch.get(publisher), publisher) if publisher is not None else None,
        )
        if dataset_arcs is None and PROVENANCE_TYPE not in (arcs.get(ref) or {}).get("typeOf", ()):
            entry = replace(entry, provenances=())
        documentation[ref] = entry
    return facts, documentation


def citation_facts(
    graph: CatalogueGraph,
    rows: Mapping[str, ProvenanceRow],
    arcs: ArcsByDcid,
    parents: ArcsByDcid,
) -> tuple[dict[str, ProvenanceRow], dict[str, CardFacts], dict[str, SourceDocumentation]]:
    licence_labels = _licence_labels(graph, rows, arcs)
    licensed = {
        provenance: replace(row, licence=licence_of(arcs.get(provenance), licence_labels))
        for provenance, row in rows.items()
    }
    dataset_facts, source_documentation = _entry_facts(
        graph, licensed, arcs, parents, licence_labels
    )
    return licensed, dataset_facts, source_documentation
