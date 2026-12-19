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
"""The last refused build and whether it holds its identity, beside `STATE_FILE` at the format root."""


REFUSAL_RETRY_SECONDS: Final[float] = 6 * 3600.0
"""How long an identity is held after its last refused build. The graph can be
corrected without a change to the identity, so the build runs again after it."""


DEFAULT_CYCLE_SECONDS = 900.0  # Cloud Scheduler's 15-minute cadence.


USER_AGENT = "dfo-origin-catalogue"


MAX_RUN_SECONDS: Final[float] = 7200.0
"""The catalogue Cloud Run Job's maximum runtime, which its job template's
`timeout` must equal. A lease lapses after it, since Cloud Run has killed
the run holding it by then, and pruning uses it as its grace period."""


WEEK_SECONDS: Final[float] = 7 * 86_400.0
"""How often a new ISO week changes the identity, the longest a healthy job
goes between publishes."""


PUBLISH_RESERVE_SECONDS: Final[float] = 900.0
"""Time kept back from the UN stage's deadline: the base topic walk, whose
reads take no deadline, and the checks and writes that follow the build."""


UN_STAGE_RESERVE_SECONDS: Final[float] = 1800.0
"""Time kept back from the base-table deadline for the UN stage, which
enumerates every agency in about 7 minutes and waits up to 100 seconds on
each read the UN front door rate-limits."""


WALK_STAGE_RESERVE_SECONDS: Final[float] = 900.0
"""Time kept back from the arc stage's deadline for the walk stage
(`dfo_data_tools.indexes.origin_catalogue.build.walk_table`), which runs until the UN stage's reserve
begins. On dev, a sweep of every base family sent 3,966 reverse reads in
150 seconds on a quiet mixer and 1,002 seconds on a loaded one, and the
`->*` and label reads of the 49,716 subjects of the 37 selected families
take about 2,900 requests more. A build that carries the selection reads 36
pages in about 5 seconds and only the subjects the published build lacks. A
family the stage cannot finish by its deadline is left out, and the build
publishes."""


ARC_STAGE_RESERVE_SECONDS: Final[float] = 1500.0
"""Time kept back from the base-table deadline for the arc stage. A build
that rebuilds the base tables carries nothing of the arc tables forward, so
its arc stage reads every base variable's arcs (about 3,400 mixer requests)
and the `->typeOf` of every subject of our resolver index it does not list:
on dev 45,877 subjects, 45,876 of them with no `Edge` row, read 500 a
request in 10 seconds. That arc stage took 632 seconds locally (build
`20261012T075628Z-865e8558`, base tables 554 seconds). The last measured
Cloud Run base-table build took 963 seconds, 2.3 times the local one, and
the reserve covers an arc stage that much slower, while leaving the base
tables 2,100 seconds from the start of the run. A build that carries the
base tables carries the absent subjects too and builds no base tables, so
this reserve does not bound it."""


MAX_SOURCE_SUBJECTS: Final[int] = 5000
"""The most nodes a registered source's `<-source` read, or the listing of
every `Provenance`, may return. A longer list fails the build, since a
truncated one would silently drop provenances."""


SOURCE_NODES_PER_REQUEST: Final[int] = 500
"""Nodes one read of provenance sources names, as many as the arc stage's `->typeOf` read."""


UN_PROBE_VARIABLE: Final[str] = "undata/who/MORT_U5_RATE"
"""The UN variable the blocked-place probe reads. The UN front door refuses a
GET by the places it names, whatever the variable."""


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
"""A provenance's identity arcs and the arcs its licence, card facts and
documentation facts read from every child."""


_PARENT_PROPERTIES: Final[tuple[str, ...]] = ("typeOf", "name", "url", "isPartOf")
"""A parent's type, which decides whether it is a Dataset, its name and URL,
and a Dataset's `isPartOf`, which names its publisher."""


_DOCUMENTATION_PROPERTIES: Final[tuple[str, ...]] = ("name", *DOCUMENT_PROPERTIES)
"""The publisher's `name` and a sole child's documents, read in one batch."""


BASE_INDEX_URI: Final[str] = (
    "https://storage.googleapis.com/datcom-nl-models/"
    "base_uae_mem_2025_11_03_07_10_42/embeddings.csv"
)
"""The base Data Commons embeddings index base Data Commons answers the base side of
`/v2/resolve` from: the `base_uae_mem` index `deploy/helm_charts/dc_website/nl/catalog.yaml`
of datacommonsorg/website pins for its prod environment."""


class CatalogueBuildError(Exception):
    """An input the catalogue cannot represent: an empty `IngestionHistory`
    to key the build on, an observation with no provenance, or a truncated
    `<-source` or `Provenance` list."""


class CataloguePointerReadError(Exception):
    """`current.json` could not be read for a reason other than absence.
    Publication needs a reliable generation token."""


class CatalogueGraph(Protocol):
    """The node reads the provenance stage makes, which `dfo_data_tools.datacommons.graph.client.GraphClient`
    provides."""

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
    """The UN deployment's reads: the provenance stage's node reads, whose
    `/v2/node` POST also enumerates the UN tables, and the observation
    GET the blocked-place probe sends, which `dfo_data_tools.datacommons.graph.client.GraphClient` built
    with an observation GET budget provides. `clear` forgets the blocked
    places, so the probe can name them again."""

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
    """`dfo_data_tools.indexes.origin_catalogue.build.enumerate.build_base_tables`: enumerates the base
    variable, withheld variable and topic tables for the admitted base
    provenances and DFO's provenances through our mixer, finishing by the
    monotonic `deadline`."""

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
    """Reads the dcids of the base resolver index at a URI, as
    `arc_reads.iter_base_index` does."""

    def __call__(self, uri: str) -> Iterable[str]: ...


_ROOT: Final = "dfo_data_tools.indexes.origin_catalogue"


_BUILD: Final = f"{_ROOT}.build"


_SERVING: Final = f"{_ROOT}.serving"


_TABLES: Final = f"{_ROOT}.tables"


SourceFiles = tuple[tuple[str, str], ...]
"""Source files named by `(package, file name)`, as `source_digest` reads them."""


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
"""The `dfo_data_tools.indexes.origin_catalogue` modules whose code shapes a build: the job,
what it enumerates and encodes with, the card-fact derivation, the family summaries, and the
ids and registry it writes. A change to any of them changes the build identity. The other
serving modules (`catalogue`, `graph`, `graph_options`, `graph_reads`, `service`,
`unit_hold`) and the catalogue binding (`dfo_data_tools.indexes.binding.catalogue`) are left
out, so a serving change triggers no build."""


ENUMERATION_MODULES: Final[SourceFiles] = ((_BUILD, "enumerate.py"), (_TABLES, "topic_walk.py"))
"""The modules that build the base variable, withheld variable and topic
tables. A change to any of them rebuilds them, where an unchanged build
carries them forward."""


BASE_ARC_MODULES: Final[SourceFiles] = (
    (_BUILD, "arc_reads.py"),
    (_TABLES, "arc_tables.py"),
    (_TABLES, "node_reads.py"),
)
"""The modules that read the base variables' arcs and shape them into rows.
A change to any of them reads every base variable's arcs again, where an
unchanged build carries the published base arc table forward. The UN
enumeration (`un_mirror.py`) is not among them, so a change to it keeps the
carried base arcs."""


WALK_MODULES: Final[SourceFiles] = ((_BUILD, "walk_table.py"),)
"""The module that selects the walk's families and reads their pages and
arcs. A change to it, or to `WALK_REQUEST_MODULES`, sweeps every family
again and reads every walk subject's arcs again."""


WALK_REQUEST_MODULES: Final[SourceFiles] = (
    ("dfo_data_tools.indexes.statvar_members", "reverse.py"),
)
"""The `dfo_data_tools.indexes.statvar_members` module whose `reverse_request` forms the request
the walk sends, which keys the walk pages. Its code is part of the build
identity, so a change to the request publishes pages under the request the
serving walk sends."""


UN_MIRROR_MODULES: Final[SourceFiles] = (
    (_TABLES, "node_reads.py"),
    (_TABLES, "topic_walk.py"),
    (_TABLES, "un_mirror.py"),
)
"""The modules that enumerate the UN tables. A change to any of them
enumerates them again, where an unchanged build copies them from the
published one."""


def iso_week(at: datetime) -> str:
    """`at`'s ISO 8601 week, e.g. `2026-W40`."""
    year, week, _ = at.astimezone(UTC).isocalendar()
    return f"{year}-W{week:02d}"


@cache
def source_digest(modules: SourceFiles) -> str:
    """SHA-256 over the source of `modules`, each keyed by package and file name."""
    digest = hashlib.sha256()
    for package, name in sorted(modules):
        data = resources.files(package).joinpath(name).read_bytes()
        digest.update(f"{package}/{name}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def walk_code() -> str:
    """The digest of `WALK_MODULES` and `WALK_REQUEST_MODULES`."""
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
    """What a build's identity hashes. A registry edit, an ingestion, a new
    ISO week, a change to `JOB_MODULES` or to the walk's request code
    (`walk_code`) and another base resolver index URI each change it, so
    each produces a new build. `enumeration_code`, `base_arc_code`,
    `un_mirror_code` and `walk_code` are recorded so the next build can
    recompute this one's `base_tables_key` and `un_mirror_key` and tell
    whether its base arc table and walk table were read by the same code."""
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
    """The key under which the base variable, withheld variable and topic
    tables are reused from one build to the next: every input the base-table build reads
    besides the graph, which the weekly rebuild refreshes. DFO's provenance
    ids are among them, since pass 2 withholds no variable on a DFO facet;
    DFO's variables and rows are not, so an ingestion with no new provenance
    reuses the tables. The code of `ENUMERATION_MODULES` is among
    them, so a fix to enumeration rebuilds them."""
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
    """The key under which the UN tables are copied from one build to the
    next: every input their enumeration reads besides the UN deployment,
    which the weekly enumeration refreshes."""
    return identity_key(
        {
            "format_version": str(CATALOGUE_FORMAT_VERSION),
            "un_mirror_code": un_mirror_code,
            "registry": registry_digest,
            "iso_week": week,
        }
    )


def published_un_mirror_key(manifest: CatalogueManifest) -> str | None:
    """The published build's `un_mirror_key`, or `None` when it reused its
    UN tables from an earlier build after an unsuccessful refresh, since no enumeration of its week stands behind them."""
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
    """The data available in our Spanner instance: every provenance with observations, every
    variable with observations, and the count of distinct (variable,
    provenance) pairs."""

    provenances: frozenset[str]
    variables: frozenset[str]
    pairs: int


def read_dfo_holdings(bq: BigQueryReader, *, connection: str) -> DfoHoldings:
    """Reads the distinct (variable, provenance) pairs with observations.

    `Observation` has no provenance. It joins to `TimeSeries` on
    `facet_id`. Spanner's root-partition rules reject `DISTINCT` inside
    `EXTERNAL_QUERY`, so both sides are plain projections and BigQuery
    aggregates. An observation whose facet has no `TimeSeries` provenance
    raises `CatalogueBuildError`.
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
    """The DFO and base rows of the provenance table, each registered base
    source's admitted provenances in registry order, the card facts and
    documentation facts of each row's source-index entry (keyed by
    `entry_ref`), and the refusals found building them."""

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
    """The type, name, URL and `isPartOf` of every `isPartOf` parent the nodes
    in `arcs` name, from one batched read."""
    parents = sorted({p for node in arcs.values() for p in (node or {}).get("isPartOf", ())})
    if not parents:
        return {}
    return without_unresolved(graph.node_arcs_many(parents, properties=_PARENT_PROPERTIES))


def provenance_dataset(arcs: Arcs | None, parents: ArcsByDcid) -> DatasetRef | None:
    """The provenance's first `isPartOf` parent typed Dataset
    (`first_dataset_parent`), labelled with its name, else its dcid. `None`
    for an orphan."""
    ref, parent_arcs = first_dataset_parent((arcs or {}).get("isPartOf", ()), parents)
    if ref is None:
        return None
    return DatasetRef(ref=ref, label=node_label(parent_arcs, ref) or ref)


def title(
    provenance: str, arcs: Arcs | None, dataset: DatasetRef | None, parents: ArcsByDcid
) -> str:
    """A provenance's display name, by the chain datasets citations use: its
    parent Dataset's name, else the provenance's name, else its dcid. A Provenance's
    `name` is usually an import slug (`GeoBoundaries_Jordan`)."""
    return (
        (node_label(parents.get(dataset.ref), dataset.ref) if dataset is not None else None)
        or node_label(arcs, provenance)
        or provenance
    )


def _licence_labels(
    graph: CatalogueGraph, rows: Mapping[str, ProvenanceRow], arcs: ArcsByDcid
) -> dict[str, str]:
    """The label of every `licenseType` node the rows name, from one batched
    read. Rows that name none read nothing."""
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
    """The card facts and documentation facts of each row's source-index
    entry. A Dataset entry's children are the rows typed `Provenance` that
    name the Dataset anywhere in `isPartOf`, the set the documentation reader
    reads for it. An orphan is its sole child, and its documentation
    covers it only when it is typed `Provenance`. `licence_labels` comes from
    `_licence_labels`. One batched read covers every publisher's `name` and
    each sole child's documents."""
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
    sole_children = [
        next(iter(children)) for _, children, _ in entries.values() if len(children) == 1
    ]
    publishers = [publisher for _, _, publisher in entries.values() if publisher is not None]
    targets = sorted({*publishers, *sole_children})
    batch = (
        without_unresolved(graph.node_arcs_many(targets, properties=_DOCUMENTATION_PROPERTIES))
        if targets
        else {}
    )

    facts: dict[str, CardFacts] = {}
    documentation: dict[str, SourceDocumentation] = {}
    for ref, (dataset_arcs, children, publisher) in entries.items():
        facts[ref] = card_facts_of(dataset_arcs, children, licence_labels)
        if len(children) == 1:
            ((child, child_arcs),) = children.items()
            documents = batch.get(child) or {}
            children = {
                child: {
                    **child_arcs,
                    **{prop: documents.get(prop, ()) for prop in DOCUMENT_PROPERTIES},
                }
            }
        entry = source_documentation_of(
            children,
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
    """`rows` with each one's licence (`licence_of`), and each row's entry's card facts and
    documentation facts (`_entry_facts`). `arcs` has every row's `PROVENANCE_PROPERTIES`
    and `parents` their parents' (`read_parents`)."""
    licence_labels = _licence_labels(graph, rows, arcs)
    licensed = {
        provenance: replace(row, licence=licence_of(arcs.get(provenance), licence_labels))
        for provenance, row in rows.items()
    }
    dataset_facts, source_documentation = _entry_facts(
        graph, licensed, arcs, parents, licence_labels
    )
    return licensed, dataset_facts, source_documentation
