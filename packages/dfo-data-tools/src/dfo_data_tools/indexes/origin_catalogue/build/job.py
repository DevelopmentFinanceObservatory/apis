"""Builds and publishes the origin catalogue: `python -m dfo_data_tools.indexes.origin_catalogue.build.job`.

A run:

1. skips while `IngestionLock` is active, after checking that the identity
   the last unlocked run saw is published.
2. computes the build identity from the registry file's hash, the import
   key's stamp (`dfo_data_tools.platform.publication.jobs.ImportKey`, over the newest
   `IngestionHistory` row and the newest successful one), the ISO week,
   the artefact format version and a hash of the job's modules
   (`JOB_MODULES`). It skips while the newest `IngestionHistory` row is
   not a success, and skips when `current.json` already includes the
   identity, unless that build reused its UN stage after a failed or incomplete refresh, in which
   case the run retries the UN stage first, over that build's scan
   places, and goes on to build and publish only if the UN answers;
3. takes the create-only lease `lease.json` at the format root, so
   overlapping scheduler executions do not both build, and skips while
   another run has an unexpired one.
4. reads DFO's provenances and variables from Spanner through BigQuery.
5. builds the DFO and base rows of the provenance table: DFO rows from
   Spanner, base rows from `<-source` on every registered base source
   through our mixer (keeping `typeOf: Provenance`, minus DFO's and each
   entry's exclusions), each row's licence, and each row's source-index
   entry's card facts and documentation facts (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts`).
6. copies the base variable, withheld variable and topic tables and the
   base arc table forward from the published build when (format version,
   enumeration code hash, registry hash, admitted base provenance set, DFO
   provenance set, ISO week) is unchanged, and builds them with
   `dfo_data_tools.indexes.origin_catalogue.build.enumerate.build_base_tables` otherwise. The base arc
   table, and the subjects of our resolver index the published build records
   as absent, are read again when `BASE_ARC_MODULES`' code hash differs from
   the published build's, while the other tables are reused;
7. reads the arc tables (`dfo_data_tools.indexes.origin_catalogue.build.arc_reads`): every DFO
   variable's arcs from Spanner's `Edge` and `Node` through BigQuery, the
   arcs of every base variable the reused table lacks from our
   mixer, the `->typeOf` of every subject of our resolver index the build
   neither lists nor records as absent, and the schema nodes their arcs
   depend on from our mixer. A
   variable with observations that Spanner declares no node for, such as
   `Count_Person`, stays a DFO variable, since Spanner has its
   observations, and its arcs are base Data Commons' node's, which the
   `base` table has. It then reads the member walk's table
   (`dfo_data_tools.indexes.origin_catalogue.build.walk_table`), the first page of the walk's reverse
   read for each base family it selects, more than
   `walk_table.SELECTED_UNLISTED` of whose subjects no arc table has, and
   the `->*` arcs of those subjects. A build that builds the base tables
   reads every family's request to select them. A build reusing the base tables also reuses the selection if `walk_code`
   is unchanged, and the walk rows if it also reuses the base arc rows. The pages are read on
   every build, under the stage's deadline, and a family the stage
   cannot finish is left out.
8. refuses to publish on any `Refusal`, naming each in the log and exiting
   non-zero, so the execution shows failed;
9. reads the UN stage: a row per registered agency, read from the UN
   deployment together with its root group `undata/g/<segment>`, with its
   licence and its entry's card facts and documentation facts computed as
   for an orphan base row, the
   scan-set countries the UN front door refuses to have named in an
   observation GET, so the origin client never pays to find them, and the
   UN tables (`dfo_data_tools.indexes.origin_catalogue.tables.un_mirror`): every member variable of every
   agency with the arcs search derives a shape from, the member variables
   of each excluded indicator, and the UN topic table. The UN tables are
   copied from the published build when (format version, `UN_MIRROR_MODULES`
   code hash, registry hash, ISO week) is unchanged and that build read them
   from the UN, and enumerated otherwise. When a UN read fails or the
   enumeration is incomplete (a read that stops advancing, a variable count
   that differs from the UN deployment's count, a variable naming no indicator,
   a topic answering no arcs, a topic tree yielding no topic, inconsistent tables),
   the build reuses the published build's UN rows and their facts,
   refused places and UN tables as a single stage and records it in the
   manifest, so a UN outage delays no DFO or base update and no build includes
   a partial UN table. With
   no published build to reuse, it fails. A UN row the checks reject,
   an excluded indicator absent from the agency and a reused table that
   disagrees with the registry on excluded indicator or agencies refuse the
   build, as any refusal does;
10. derives the superseded variable table (`dfo_data_tools.indexes.origin_catalogue.tables.successors`)
   from the withheld variables and the UN tables the build publishes,
   enumerated, copied under an unchanged key or reused after an unsuccessful UN refresh: each withheld variable of a base
   provenance a UN agency supersedes, with the UN variable standing for it
   where one does. A successor the UN tables do not admit refuses the
   build.
11. discards the build if the lock was taken or the import key moved while
   it ran, and otherwise publishes it with a conditional `current.json`
   write. The manifest records the successful `IngestionHistory` row the
   build is keyed on, as the coverage manifest does. A build the serving
   loader would refuse for its size publishes within the budget
   (`fit_walk_to_budget`). Walk families come out of it until it fits, and
   one that does not fit with no walk table fails.

Every run prunes old builds. `origin_catalogue_publish_stale` is logged
once an identity has gone unpublished for more than one cycle (reason
`identity_unpublished`), and once the published build is older than a week
plus one run and one cycle (reason `published_build_age`), since the ISO
week in the identity makes a healthy job publish at least weekly. Every run
that returns logs `origin_catalogue_job_heartbeat` last, naming the
published build and its age, so an alert on its absence catches a job that
stopped running.

Environment: `ORIGIN_CATALOGUE_URI` (`gs://` or `file://`),
`ORIGIN_CATALOGUE_BQ_CONNECTION` and `DATASETS_GRAPH_BASE_URL` (our mixer's
API root, including `/core/api`) are required. `UN_GRAPH_BASE_URL`, the UN
deployment's API root, defaults to `dfo_data_tools.indexes.origin_catalogue.serving.graph_options.UN_BASE_URL`. The
serving surfaces read the same variable with the same default, so the build
and serving read one UN deployment. `UN_SITE_BASE_URL`, the UN site root that serves the group counts, defaults
to `UN_GRAPH_BASE_URL` without its `/core/api`. `DATASETS_GRAPH_TOKEN` is optional.
`ORIGIN_CATALOGUE_BQ_PROJECT` defaults to the connection's project, `ORIGIN_CATALOGUE_GRAPH_TIMEOUT_SECONDS` to 120,
`ORIGIN_CATALOGUE_CYCLE_SECONDS` to 900 and `ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES`, the
serving loader's budget, to `artifact.DEFAULT_MAX_RESIDENT_BYTES`. `--local-dir PATH` publishes
under a local directory in place of `ORIGIN_CATALOGUE_URI`. `--carry-un-from
DIR` reuses the UN stage of the build directory `DIR`, of any format and
any ISO week, into the build in place of reading the UN deployment, and is
refused unless the build publishes under a `file://` URI.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Final, Literal, Protocol, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from dfo_data_tools.datacommons.graph.client import (
    UNRESOLVED_NODE,
    Facet,
    GraphClient,
    SubjectPage,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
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
    EncodedBuild,
    budget_bytes,
    format_root,
    publish_build,
)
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
    CatalogueTableError,
    CatalogueTables,
    DatasetRef,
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
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    ArcTables,
    ArcTablesError,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO, UN_SYSTEM, DataCommons
from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    BaseSource,
    Registry,
    RegistryError,
    UnSupersededProvenance,
    packaged_registry,
    parse_registry,
    registry_hash,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import (
    CATALOGUE_FORMAT_VERSION,
    POINTER_FILE,
    CatalogueManifest,
    CataloguePointer,
    UnCarryForward,
    WalkRequest,
    identity_key,
)
from dfo_data_tools.indexes.origin_catalogue.tables.successors import (
    Successors,
    derive_successors,
    unheld_successors,
)
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    EMPTY_UN_MIRROR,
    UnArc,
    UnGroupCounts,
    UnMirror,
    UnMirrorFaultKind,
    UnSiteClient,
    build_un_mirror,
    registry_exclusions,
    un_root_group,
    un_site_url,
)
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
from dfo_data_tools.platform.publication.uri import join_uri, read_uri_bytes_and_generation

logger = logging.getLogger(__name__)

_STATE_FILE = "catalogue_state.json"
_DEFAULT_CYCLE_SECONDS = 900.0  # Cloud Scheduler's 15-minute cadence.
_USER_AGENT = "dfo-origin-catalogue"

_MAX_RUN_SECONDS: Final[float] = 7200.0
"""The catalogue Cloud Run Job's maximum runtime, which its job template's
`timeout` must equal. A lease lapses after it, since Cloud Run has killed
the run holding it by then, and pruning uses it as its grace period."""

_WEEK_SECONDS: Final[float] = 7 * 86_400.0
"""How often a new ISO week changes the identity, the longest a healthy job
goes between publishes."""

_PUBLISH_RESERVE_SECONDS: Final[float] = 900.0
"""Time kept back from the UN stage's deadline: the base topic walk, whose
reads take no deadline, and the checks and writes that follow the build."""

_UN_STAGE_RESERVE_SECONDS: Final[float] = 1800.0
"""Time kept back from the base-table deadline for the UN stage, which
enumerates every agency in about 7 minutes and waits up to 100 seconds on
each read the UN front door rate-limits."""

_WALK_STAGE_RESERVE_SECONDS: Final[float] = 900.0
"""Time kept back from the arc stage's deadline for the walk stage
(`origin_catalogue.walk_table`), which runs until the UN stage's reserve
begins. On dev, a sweep of every base family sent 3,966 reverse reads in
150 seconds on a quiet mixer and 1,002 seconds on a loaded one, and the
`->*` and label reads of the 49,716 subjects of the 37 selected families
take about 2,900 requests more. A build that carries the selection reads 36
pages in about 5 seconds and only the subjects the published build lacks. A
family the stage cannot finish by its deadline is left out, and the build
publishes."""

_ARC_STAGE_RESERVE_SECONDS: Final[float] = 1500.0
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

_MAX_SOURCE_SUBJECTS: Final[int] = 5000
"""The most nodes a registered source's `<-source` read may return. A
source past it refuses the build, since a truncated list would silently
drop provenances."""

_UN_PROBE_VARIABLE: Final[str] = "undata/who/MORT_U5_RATE"
"""The UN variable the blocked-place probe reads. The UN front door refuses a
GET by the places it names, whatever the variable."""

_COUNTRY_PREFIX = "country/"

_PROVENANCE_PROPERTIES: Final[tuple[str, ...]] = tuple(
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
    to key the build on, an observation with no provenance, or a source whose
    `<-source` list is truncated."""


class CataloguePointerReadError(Exception):
    """`current.json` could not be read for a reason other than absence.
    Publication needs a reliable generation token."""


# --- Settings ----------------------------------------------------------------


class JobSettings(AliasOnlySettings):
    """Job settings from the environment, failing fast at construction. Each
    field's `alias` is the only environment variable name read; construct
    by field name to override one. `bq_project` defaults to
    `bq_connection`'s leading segment."""

    model_config = SettingsConfigDict(frozen=True)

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
        default=_DEFAULT_CYCLE_SECONDS, alias="ORIGIN_CATALOGUE_CYCLE_SECONDS"
    )
    max_resident_bytes: int = Field(
        default=DEFAULT_MAX_RESIDENT_BYTES, gt=0, alias="ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES"
    )

    @field_validator("graph_token", mode="before")
    @classmethod
    def _empty_token_to_none(cls, value: object) -> object:
        return value or None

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


# --- Collaborators -----------------------------------------------------------


class CatalogueGraph(Protocol):
    """The node reads the provenance stage makes, which `dc_graph.GraphClient`
    provides."""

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
    """The UN deployment's reads: the provenance stage's node reads, the
    `/v2/node` POST the UN tables are enumerated with, and the observation
    GET the blocked-place probe sends, which `dc_graph.GraphClient` built
    with an observation GET budget provides. `clear` forgets the blocked
    places, so the probe can name them again."""

    def clear(self) -> None: ...

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...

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


# --- Identity ----------------------------------------------------------------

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
    (_TABLES, "node_reads.py"),
    (_TABLES, "origins.py"),
    (_TABLES, "registry.py"),
    (_TABLES, "schema.py"),
    (_TABLES, "successors.py"),
    (_TABLES, "topic_walk.py"),
    (_TABLES, "un_mirror.py"),
    (_BUILD, "walk_table.py"),
)
"""The `origin_catalogue` modules whose code shapes a build: the job, what it
enumerates and encodes with, the card-fact derivation, the family summaries,
and the ids and registry it writes. A change to
any of them changes the build identity. The serving modules (`catalogue`,
`context`, `graph`, `service`) are left out, so a serving change triggers
no build."""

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
"""The `statvar_members` module whose `reverse_request` forms the request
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


def _published_un_mirror_key(manifest: CatalogueManifest) -> str | None:
    """The published build's `un_mirror_key`, or `None` when it reused its
    UN tables from an earlier build after an unsuccessful refresh, since no enumeration of its week stands behind them."""
    week = manifest.identity_inputs.get("iso_week")
    un_mirror_code = manifest.identity_inputs.get("un_mirror_code")
    if week is None or un_mirror_code is None or manifest.un_carried_forward is not None:
        return None
    return un_mirror_key(
        registry_digest=manifest.registry_hash, week=week, un_mirror_code=un_mirror_code
    )


def _published_base_tables_key(manifest: CatalogueManifest, tables: CatalogueTables) -> str | None:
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


# --- DFO stage ---------------------------------------------------------------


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


# --- Provenance stage --------------------------------------------------------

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


def _first(arcs: Mapping[str, tuple[str, ...]] | None, prop: str) -> str | None:
    for value in (arcs or {}).get(prop, ()):
        if value and value != UNRESOLVED_NODE:
            return value
    return None


type _ArcsByDcid = Mapping[str, dict[str, tuple[str, ...]] | None]


def _read_parents(
    graph: CatalogueGraph, arcs: _ArcsByDcid
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """The type, name, URL and `isPartOf` of every `isPartOf` parent the nodes
    in `arcs` name, from one batched read."""
    parents = sorted({p for node in arcs.values() for p in (node or {}).get("isPartOf", ())})
    if not parents:
        return {}
    return without_unresolved(graph.node_arcs_many(parents, properties=_PARENT_PROPERTIES))


def _dataset(arcs: Arcs | None, parents: _ArcsByDcid) -> DatasetRef | None:
    """The provenance's first `isPartOf` parent typed Dataset
    (`first_dataset_parent`), labelled with its name, else its dcid. `None`
    for an orphan."""
    ref, parent_arcs = first_dataset_parent((arcs or {}).get("isPartOf", ()), parents)
    if ref is None:
        return None
    return DatasetRef(ref=ref, label=node_label(parent_arcs, ref) or ref)


def _title(
    provenance: str, arcs: Arcs | None, dataset: DatasetRef | None, parents: _ArcsByDcid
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
    graph: CatalogueGraph, rows: Mapping[str, ProvenanceRow], arcs: _ArcsByDcid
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
    arcs: _ArcsByDcid,
    parents: _ArcsByDcid,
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


def _citation_facts(
    graph: CatalogueGraph,
    rows: Mapping[str, ProvenanceRow],
    arcs: _ArcsByDcid,
    parents: _ArcsByDcid,
) -> tuple[dict[str, ProvenanceRow], dict[str, CardFacts], dict[str, SourceDocumentation]]:
    """`rows` with each one's licence (`licence_of`), and each row's entry's card facts and
    documentation facts (`_entry_facts`). `arcs` has every row's `_PROVENANCE_PROPERTIES`
    and `parents` their parents' (`_read_parents`)."""
    licence_labels = _licence_labels(graph, rows, arcs)
    licensed = {
        provenance: replace(row, licence=licence_of(arcs.get(provenance), licence_labels))
        for provenance, row in rows.items()
    }
    dataset_facts, source_documentation = _entry_facts(
        graph, licensed, arcs, parents, licence_labels
    )
    return licensed, dataset_facts, source_documentation


def build_provenance_table(
    *,
    registry: Registry,
    dfo_provenances: frozenset[str],
    graph: CatalogueGraph,
) -> ProvenanceStage:
    """Builds every admitted DFO and base provenance's row.

    Base rows: the `typeOf: Provenance` nodes whose `source` is a registered
    base source, minus DFO's provenances and the entry's exclusions, labelled
    with the registry's source label. DFO rows: each Spanner provenance with
    its URL and source. A row's `dataset` is its first parent typed Dataset
    (`isPartOf`), its name the Dataset's name (`_title`), and its licence
    what its arcs state (`licence_of`). `dataset_facts` and
    `source_documentation` have each row's entry's card facts and
    documentation facts (`_entry_facts`).
    """
    refusals: list[Refusal] = []
    subjects: dict[str, tuple[str, ...]] = {}
    for entry in registry.base:
        page = graph.node_subjects(
            entry.source, property="source", max_results=_MAX_SOURCE_SUBJECTS
        )
        if page.truncated:
            raise CatalogueBuildError(
                f"{entry.source!r} has more than {_MAX_SOURCE_SUBJECTS} `<-source` subjects"
            )
        subjects[entry.source] = page.dcids
    to_read = sorted({dcid for dcids in subjects.values() for dcid in dcids} | dfo_provenances)
    arcs = without_unresolved(graph.node_arcs_many(to_read, properties=_PROVENANCE_PROPERTIES))
    parents = _read_parents(graph, arcs)

    rows: dict[str, ProvenanceRow] = {}
    by_source: dict[str, tuple[str, ...]] = {}
    for entry in registry.base:
        held = [
            dcid
            for dcid in subjects[entry.source]
            if PROVENANCE_TYPE in (arcs.get(dcid) or {}).get("typeOf", ())
        ]
        excluded = {exclusion.provenance for exclusion in entry.exclusions or ()}
        refusals.extend(
            Refusal(
                kind="exclusion_not_held",
                subject=provenance,
                detail=f"{entry.source} excludes {provenance}, which it does not hold",
            )
            for provenance in sorted(excluded - set(held))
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
            dataset = _dataset(arcs.get(provenance), parents)
            row = _row(
                provenance,
                arcs.get(provenance),
                origin=BASE,
                source=SourceRef(ref=entry.source, label=entry.label),
                name=_title(provenance, arcs.get(provenance), dataset, parents),
                refusals=refusals,
                dataset=dataset,
            )
            if row is not None:
                rows[provenance] = row
                admitted.append(provenance)
        by_source[entry.source] = tuple(admitted)

    rows.update(
        _dfo_rows(
            registry,
            dfo_provenances,
            arcs=arcs,
            parents=parents,
            graph=graph,
            refusals=refusals,
        )
    )
    rows, dataset_facts, source_documentation = _citation_facts(graph, rows, arcs, parents)
    return ProvenanceStage(
        rows=rows,
        by_source=by_source,
        dataset_facts=dataset_facts,
        source_documentation=source_documentation,
        refusals=tuple(refusals),
    )


def _hostname(url: str) -> str | None:
    try:
        return urlsplit(url).hostname or None
    except ValueError:
        return None


def _row(
    provenance: str,
    arcs: Mapping[str, tuple[str, ...]] | None,
    *,
    origin: DataCommons,
    source: SourceRef,
    name: str,
    refusals: list[Refusal],
    segment: str | None = None,
    dataset: DatasetRef | None = None,
) -> ProvenanceRow | None:
    """The provenance's row, or `None` with a refusal when it has no URL or
    its URL has no hostname, since the domain filter matches facets by
    their provenance URL's hostname."""
    url = _first(arcs, "url")
    if url is None or _hostname(url) is None:
        refusals.append(
            Refusal(
                kind="provenance_without_url",
                subject=provenance,
                detail=(
                    f"admitted provenance {provenance} has no url arc"
                    if url is None
                    else f"admitted provenance {provenance} has url {url!r}, which has no hostname"
                ),
            )
        )
        return None
    return ProvenanceRow(
        id=provenance,
        data_commons=origin,
        source=source,
        name=name,
        url=url,
        segment=segment,
        dataset=dataset,
    )


def _dfo_rows(
    registry: Registry,
    dfo_provenances: frozenset[str],
    *,
    arcs: _ArcsByDcid,
    parents: _ArcsByDcid,
    graph: CatalogueGraph,
    refusals: list[Refusal],
) -> dict[str, ProvenanceRow]:
    """DFO rows with the source label from the registry when the source is
    registered, and from the source node's `name` otherwise. A DFO
    provenance under a registered source whose entry states no exclusions
    is refused, since its overlap with that source was not reviewed."""
    entries: dict[str, BaseSource] = {entry.source: entry for entry in registry.base}
    sources = {p: _first(arcs.get(p), "source") for p in sorted(dfo_provenances)}
    unregistered = sorted({s for s in sources.values() if s is not None and s not in entries})
    names = graph.node_arcs_many(unregistered, properties=("name",)) if unregistered else {}
    rows: dict[str, ProvenanceRow] = {}
    for provenance, source in sources.items():
        if source is None:
            refusals.append(
                Refusal(
                    kind="dfo_provenance_without_source",
                    subject=provenance,
                    detail=f"DFO provenance {provenance} has no source arc",
                )
            )
            continue
        entry = entries.get(source)
        if entry is not None and entry.exclusions is None:
            refusals.append(
                Refusal(
                    kind="dfo_provenance_under_unreviewed_source",
                    subject=provenance,
                    detail=(
                        f"DFO provenance {provenance} is under {source}, whose registry entry "
                        "states no exclusions"
                    ),
                )
            )
        label = (
            entry.label if entry is not None else node_label(names.get(source), source) or source
        )
        dataset = _dataset(arcs.get(provenance), parents)
        row = _row(
            provenance,
            arcs.get(provenance),
            origin=DFO,
            source=SourceRef(ref=source, label=label),
            name=_title(provenance, arcs.get(provenance), dataset, parents),
            refusals=refusals,
            dataset=dataset,
        )
        if row is not None:
            rows[provenance] = row
    return rows


def sources_without_variables(
    by_source: Mapping[str, tuple[str, ...]], base: BaseTables
) -> list[Refusal]:
    """A refusal for each registered base source none of whose admitted
    provenances has a variable in the base variable table."""
    holding = {pid for entry in base.base_variables.values() for pid in entry.provenances}
    return [
        Refusal(
            kind="base_source_without_variables",
            subject=source,
            detail=(
                f"{source} has {len(provenances)} admitted provenance(s) and none holds an "
                "admitted variable"
            ),
        )
        for source, provenances in by_source.items()
        if holding.isdisjoint(provenances)
    ]


# --- UN stage ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnStage:
    """The UN rows of the provenance table, the card facts and documentation
    facts of each row's entry (keyed by `entry_ref`), the scan-set countries
    the UN front door refuses to have named in an observation GET, and the
    UN tables. `carried_forward` is set when all of them come from an
    earlier build. `mirror_source` says where the UN tables come from: enumerated by
    this build, copied from the published build under an unchanged
    `un_mirror_key`, or reused after a failed UN read or an
    incomplete enumeration."""

    rows: Mapping[str, ProvenanceRow]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    blocked_places: frozenset[str]
    mirror: UnMirror = EMPTY_UN_MIRROR
    mirror_source: Literal["enumerated", "copied", "carried"] = "enumerated"
    carried_forward: UnCarryForward | None = None


class UnReadError(Exception):
    """A read of the UN deployment failed or its enumeration is incomplete,
    so the UN stage has no result."""


def read_un_stage(
    registry: Registry,
    *,
    un_graph: UnGraph,
    un_group_counts: UnGroupCounts,
    scan_places: Sequence[str],
    refusals: list[Refusal],
    published_mirror: Callable[[], UnMirror | None] | None = None,
    deadline: float | None = None,
) -> UnStage:
    """Reads the UN rows with their entries' facts (`_un_rows`), appending a
    refusal for each row the checks reject, then, when none is refused,
    probes the UN front door over the scan-set countries and reads the UN
    tables: `published_mirror`'s when it returns them, and
    `build_un_mirror`'s otherwise. A fault the registry causes is
    a refusal, and beside one every other fault is too, so one run names
    them all. Raises `UnReadError` when a UN read fails, when `deadline`, an
    absolute `time.monotonic()` value, passes, and when every fault is an
    incomplete enumeration."""
    try:
        found: list[Refusal] = []
        rows, dataset_facts, source_documentation = _un_rows(
            registry, un_graph=un_graph, refusals=found
        )
        refusals.extend(found)
        if found:
            return UnStage(
                rows=rows,
                dataset_facts=dataset_facts,
                source_documentation=source_documentation,
                blocked_places=frozenset(),
            )
        blocked = probe_un_blocked_places(un_graph, scan_places)
        copied = published_mirror() if published_mirror is not None else None
        if copied is not None:
            return UnStage(
                rows=rows,
                dataset_facts=dataset_facts,
                source_documentation=source_documentation,
                blocked_places=blocked,
                mirror=copied,
                mirror_source="copied",
            )
        built = build_un_mirror(
            registry, graph=un_graph, group_counts=un_group_counts, deadline=deadline
        )
    except GraphReadError as exc:
        raise UnReadError(f"UN deployment read failed: {exc}") from exc
    if built.faults and all(fault.incomplete for fault in built.faults):
        faults = "; ".join(
            f"{fault.kind} at {fault.subject}: {fault.detail}" for fault in built.faults
        )
        raise UnReadError(f"UN enumeration incomplete: {faults}")
    refusals.extend(
        Refusal(kind=fault.kind, subject=fault.subject, detail=fault.detail)
        for fault in built.faults
    )
    return UnStage(
        rows=rows,
        dataset_facts=dataset_facts,
        source_documentation=source_documentation,
        blocked_places=blocked,
        mirror=built.mirror or EMPTY_UN_MIRROR,
    )


def un_registry_refusals(
    registry: Registry, *, dfo_provenances: frozenset[str], un_rows: Mapping[str, ProvenanceRow]
) -> list[Refusal]:
    """A refusal for each excluded UN indicator whose `dfo_provenance` DFO does
    not publish, and for each base provenance superseded by a UN agency the
    build has no row for."""
    refusals = [
        Refusal(
            kind="un_exclusion_provenance_not_held",
            subject=exclusion.series,
            detail=(
                f"{agency.provenance} excludes {exclusion.series} as superseded by "
                f"{exclusion.dfo_provenance}, which DFO does not hold"
            ),
        )
        for agency in registry.un_system
        for exclusion in agency.exclusions
        if exclusion.dfo_provenance not in dfo_provenances
    ]
    refusals.extend(
        Refusal(
            kind="un_successor_not_served",
            subject=exclusion.provenance,
            detail=(
                f"{entry.source} excludes {exclusion.provenance} as superseded by "
                f"{exclusion.successor}, which has no row in this build"
            ),
        )
        for entry in registry.base
        for exclusion in entry.exclusions or ()
        if isinstance(exclusion, UnSupersededProvenance) and exclusion.successor not in un_rows
    )
    return refusals


def successor_refusals(successors: Successors, mirror: UnMirror) -> list[Refusal]:
    """A refusal for each successor row naming a variable `mirror` does not
    admit, one of an excluded indicator or one the UN tables do not have, and
    for each superseded variable whose code and constraint pairs two UN
    variables share."""
    return [
        *(
            Refusal(
                kind="un_successor_ambiguous",
                subject=variable,
                detail=(
                    f"{len(matched)} variables of the successor agency hold {variable}'s "
                    f"series code and constraint pairs: {list(matched)!r}"
                ),
            )
            for variable, matched in successors.ambiguous.items()
        ),
        *(
            Refusal(
                kind="un_successor_not_held",
                subject=variable,
                detail=(
                    f"{variable} has successor {successors.rows[variable]}, which is not an "
                    "admitted variable of the build's UN tables"
                ),
            )
            for variable in unheld_successors(successors.rows, mirror)
        ),
    ]


def _un_rows(
    registry: Registry, *, un_graph: CatalogueGraph, refusals: list[Refusal]
) -> tuple[dict[str, ProvenanceRow], dict[str, CardFacts], dict[str, SourceDocumentation]]:
    """UN rows, each agency provenance serving as its source and named
    by the registry's label, as the agency's parent Dataset on the UN
    deployment is the UN Statistics Division for every agency, with each
    row's licence and its entry's card facts and documentation facts read
    from the UN deployment (`_citation_facts`). Each row has no `dataset`,
    so each agency is its entry and its publisher is the `name` of its
    `source` arc on the UN deployment (`undata/s/UN`). An agency whose
    root group `undata/g/<segment>` is absent is refused, and beside a
    refusal the facts are not read, so a failed facts read cannot hide it:
    the rows come back with empty facts."""
    refused_before = len(refusals)
    groups = {agency.provenance: un_root_group(agency) for agency in registry.un_system}
    arcs = without_unresolved(
        un_graph.node_arcs_many([*groups, *groups.values()], properties=_PROVENANCE_PROPERTIES)
    )
    rows: dict[str, ProvenanceRow] = {}
    for agency in registry.un_system:
        group = groups[agency.provenance]
        if arcs.get(group) is None:
            refusals.append(
                Refusal(
                    kind="un_agency_root_group_missing",
                    subject=agency.provenance,
                    detail=f"{agency.provenance}'s root group {group} is absent on the UN deployment",
                )
            )
        row = _row(
            agency.provenance,
            arcs.get(agency.provenance),
            origin=UN_SYSTEM,
            source=SourceRef(ref=agency.provenance, label=agency.label),
            name=agency.label,
            refusals=refusals,
            segment=agency.segment,
        )
        if row is not None:
            rows[agency.provenance] = row
    if len(refusals) > refused_before:
        return rows, {}, {}
    return _citation_facts(un_graph, rows, arcs, parents={})


def probe_un_blocked_places(un_graph: UnGraph, scan_places: Sequence[str]) -> frozenset[str]:
    """The scan-set countries the UN front door refuses to have named in an
    observation GET.

    One read of `_UN_PROBE_VARIABLE` over the countries, through the GET
    path the origin client uses, halves a refused request until each
    refused place stands alone. The client then forgets what it found, and
    each found place is read alone once more. A place counts as refused only
    when the front door refuses it both times, so one stray 403 does not keep
    a place's UN data out of a build.
    """
    countries = [place for place in scan_places if place.startswith(_COUNTRY_PREFIX)]
    if not countries:
        return frozenset()
    un_graph.observation_facets_batch([_UN_PROBE_VARIABLE], countries)
    found = un_graph.blocked_observation_entities() & frozenset(countries)
    if not found:
        return frozenset()
    un_graph.clear()
    for place in sorted(found):
        un_graph.observation_facets_batch([_UN_PROBE_VARIABLE], [place])
    return un_graph.blocked_observation_entities() & found


# --- Publication -------------------------------------------------------------


def _read_published(root: str) -> tuple[CataloguePointer | None, str | None]:
    """Reads the pointer and its version token. A missing pointer returns
    `(None, None)`. A malformed one returns `(None, generation)`, so publication
    can replace it. Other read failures raise `CataloguePointerReadError`."""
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
    """The published build's UN rows, the card facts and documentation facts
    for their entries, its refused places, a reader of its UN
    tables, their `un_mirror_key` (`None` when that build reused them from an earlier build), and the build that last read them from the UN deployment."""

    rows: Mapping[str, ProvenanceRow]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    blocked_places: frozenset[str]
    read_mirror: Callable[[], UnMirror]
    mirror_key: str | None
    from_build: str

    def copied_mirror(self, key: str) -> UnMirror | None:
        """The published UN tables when their key equals `key`, else `None`.
        Unreadable tables are enumerated again."""
        if self.mirror_key != key:
            return None
        try:
            return self.read_mirror()
        except CatalogueArtifactError as exc:
            logger.warning("origin_catalogue: published UN tables unreadable, enumerating: %s", exc)
            return None

    def stage(self, registry: Registry, *, reason: str, refusals: list[Refusal]) -> UnStage:
        """The included rows of the agencies `registry` still lists, each
        keeping its segment and taking the registry's current label,
        with their entries' reused card facts and documentation facts, the
        reused refused places and the reused UN tables, whole. An entry
        the source build has no facts for gets empty `CardFacts` and a
        `SourceDocumentation` covering no provenance, so it reads as
        undocumented. A reused row whose segment is not the registry's is
        refused, since no UN read has checked the new segment's root group. Included UN tables
        whose excluded indicators are not the registry's are refused, since
        their variables were admitted under other exclusions, and so are
        reused UN tables with an agency segment the registry
        omits or lists under another provenance, since admission of a UN
        candidate reads the tables."""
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
    """What a build takes from the published arc tables: the base arc table
    (`base`), the subjects of our resolver index the `dfo` table has
    empty (`absent`), which `held_by_mixer` found absent from the mixer,
    and the `walk` table with the labels of the nodes only it names
    (`walk_labels`)."""

    base: Mapping[str, tuple[UnArc, ...]]
    absent: frozenset[str]
    walk: Mapping[str, tuple[UnArc, ...]] = field(default_factory=dict)
    walk_labels: Mapping[str, str | None] = field(default_factory=dict)


_NO_CARRIED_ARCS: Final = _CarriedArcs(base={}, absent=frozenset())


@dataclass(frozen=True, slots=True)
class _CarriedBase:
    """The published build's base tables, a reader of its arc tables,
    whether the current `BASE_ARC_MODULES` code read those tables, and the
    walk selection it read, `None` unless a complete sweep by the same
    `walk_code` chose it."""

    tables: BaseTables
    read_arcs: Callable[[], ArcTables]
    arcs_current: bool
    walk_selection: tuple[WalkRequest, ...] | None = None

    def arcs(self) -> _CarriedArcs:
        """The published base arc table and absent index subjects, or
        nothing when other code read them or the tables are unreadable, so
        every base variable's arcs and every index subject's presence are
        read again. Both include under the base tables' key, which has the
        ISO week, so a subject that gains a node mid-week is read once the
        week turns. The `walk` table includes with them while the walk
        selection includes."""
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
    """The published build's manifest and tables, or `None` when they are
    unreadable, so the build starts afresh. The arc and UN tables are not
    read here: `_carried_base` and `_carried_un` read and decode them when a
    build takes them, so a base-table build does not have the whole
    published build in memory."""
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
    """The published build's base tables when their include-forward key equals
    `key`, with its base arc table when that build also recorded
    `base_arc_code`, and its walk selection when it recorded `walk_code` and
    a complete sweep chose it. Included tables are re-encoded into the new
    build directory, so the new build does not reference the old one, which
    a later prune deletes."""
    if _published_base_tables_key(manifest, tables) != key:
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


def _carried_un(base_uri: str, manifest: CatalogueManifest, tables: CatalogueTables) -> _CarriedUn:
    """The published build's UN rows, their entries' card facts and
    documentation facts, refused places and UN tables."""
    earlier = manifest.un_carried_forward
    rows = {pid: row for pid, row in tables.provenances.items() if row.data_commons == UN_SYSTEM}
    refs = {entry_ref(row) for row in rows.values()}
    return _CarriedUn(
        rows=rows,
        dataset_facts={ref: tables.dataset_facts[ref] for ref in refs},
        source_documentation={ref: tables.source_documentation[ref] for ref in refs},
        blocked_places=tables.un_blocked_places,
        read_mirror=lambda: read_un_mirror(base_uri, manifest),
        mirror_key=_published_un_mirror_key(manifest),
        from_build=manifest.build_id if earlier is None else earlier.from_build,
    )


def prune_old_versions(base_uri: str, *, now: Callable[[], float] = time.time) -> tuple[str, ...]:
    """Deletes and returns the build ids safe to remove from this format
    root, with `_MAX_RUN_SECONDS` as the grace period."""
    return prune_versions(
        format_root(base_uri),
        pointer_build_id=lambda raw: CataloguePointer.from_json(raw).build_id,
        grace_seconds=_MAX_RUN_SECONDS,
        now=now,
    )


def _prune(base_uri: str, clock: Callable[[], float]) -> None:
    pruned = prune_old_versions(base_uri, now=clock)
    if pruned:
        emit("origin_catalogue_job_pruned", builds=list(pruned))


def _track_stale(
    settings: JobSettings, *, identity: str, published: str | None, clock: Callable[[], float]
) -> None:
    """Logs `origin_catalogue_publish_stale` once `identity` has gone
    unpublished for more than one cycle."""
    if published == identity:
        return
    behind = unpublished_seconds(
        format_root(settings.artifact_uri), state_file=_STATE_FILE, stamp=identity, now=clock()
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
    """`_track_stale` for a run that finds an active `IngestionLock`. The
    import key moves during a load, so the run checks the identity the
    last unlocked run saw, and a lock active past a cycle
    with that identity unpublished still logs `origin_catalogue_publish_stale`."""
    root = format_root(settings.artifact_uri)
    pending = tracked_stamp(root, state_file=_STATE_FILE)
    if pending is None:
        return
    published, _ = _read_published(root)
    _track_stale(
        settings,
        identity=pending,
        published=published.identity if published is not None else None,
        clock=clock,
    )


def _heartbeat(settings: JobSettings, *, clock: Callable[[], float]) -> None:
    """Logs `origin_catalogue_job_heartbeat` with the published build and
    its age in seconds, both `None` when nothing is published and the age
    `None` when the build's manifest is unreadable. Before it, logs
    `origin_catalogue_publish_stale` when the age passes a week plus one
    run and one cycle. The first run of an ISO week may wait a cycle for a
    lease and then build for up to `_MAX_RUN_SECONDS`."""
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
    limit = _WEEK_SECONDS + _MAX_RUN_SECONDS + settings.cycle_seconds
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


# --- Orchestration -----------------------------------------------------------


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
    """The UN stage read afresh, or, when a UN read fails or the enumeration
    is incomplete, the UN stage reused from the published build. A fresh
    stage copies the published UN tables when their key equals `mirror_key`.
    Refusals from either land in `refusals`. With no published build to
    reuse, either fails the build."""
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
    """The UN stage of the build directory at `build_uri`, of any format,
    with its UN facts (`read_build_un_tables`), to reuse as a single stage, and the reason the manifest records for it: the build id and
    format, without the local path, which means nothing beside
    the published build. Neither the build's format nor its ISO week is
    checked, so a local build can reuse UN tables without reading the UN
    deployment."""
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
    """Whether the published build reused its UN stage after a failed or incomplete refresh, so a run
    with its identity must retry the UN. An unreadable manifest counts as
    included, so the run rebuilds."""
    try:
        return read_manifest(base_uri, build_id).un_carried_forward is not None
    except CatalogueArtifactError as exc:
        logger.warning("origin_catalogue: published manifest unreadable, rebuilding: %s", exc)
        return True


def _emit_un_carried(un: UnStage, *, retrying: bool, identity: str, build_id: str) -> None:
    """Logs a UN stage reused after an unsuccessful refresh, as a failed retry when `retrying`."""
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
    """The build `fit_walk_to_budget` encoded: `build`, the walk requests it took out to fit
    the budget, in the order taken (`dropped`), the bytes the build needed with every walk
    family (`needed_bytes`), the bytes `build`'s `walk` arc rows and walk pages add to its
    total (`walk_bytes`), and the nodes only `build`'s `walk` rows name, each with a label
    row (`walk_labels`).

    `walk_bytes` is `None` for a build that fit the budget as it came: measuring the build
    without its walk table encodes and decodes the arc tables once more, which only a build
    over the budget needs."""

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
    """The build `encode` makes of `arcs` and `pages`, with the fewest walk families taken out
    that brings its `artifact.budget_bytes` within `max_resident_bytes`, so the serving
    loader accepts it. Families come out in `walk_table.budget_order`, the family whose page
    has the fewest `walk` subjects first, so the largest cold walks keep their table.

    `measure` gives the arc and walk page bytes of a candidate (`artifact.arc_resident_bytes`).
    The other parts of a manifest do not read the walk table, so a candidate's total is the
    full build's with those bytes swapped. The bytes fall as families come out, so the count
    taken out is found by bisection, one `measure` per step. A build within the budget as it
    comes calls `measure` zero times. Raises `CatalogueBuildError` when the build with no walk
    family passes the budget, which the walk table cannot fix."""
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
    # The fewest families taken out that fit. `low` takes out too few and `high` enough.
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
    """One job run over `registry_raw`, the registry file's bytes.
    `read_base_index` reads the base resolver index at
    `settings.base_index_uri`. Raises
    `CatalogueRefusedError` after logging a refused build. A skip, a discard
    or a lost publish race returns, since a later run publishes. A run that
    returns logs its heartbeat last (`_heartbeat`).

    `carry_un_from` names a build directory, of any format, whose UN stage
    the build reuses as a single stage (`_carried_from_build`) in place of
    reading the UN deployment. It serves local runs only, and a
    `settings.artifact_uri` that is not `file://` raises
    `CatalogueBuildError` before any read."""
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
    """`run` without the heartbeat."""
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
    lease = acquire_lease(root, build_id=build_id, ttl_seconds=_MAX_RUN_SECONDS, now=clock)
    if lease is None:
        emit("origin_catalogue_job_skipped", reason="lease_held", identity=identity)
        return
    started = time.monotonic()
    try:
        un_deadline = started + _MAX_RUN_SECONDS - _PUBLISH_RESERVE_SECONDS
        walk_deadline = un_deadline - _UN_STAGE_RESERVE_SECONDS
        arc_deadline = walk_deadline - _WALK_STAGE_RESERVE_SECONDS
        published_build = _load_published(settings.artifact_uri) if published else None
        carried_un = (
            _carried_un(settings.artifact_uri, *published_build) if published_build else None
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

        # A retry reads the UN first, over the published build's scan places, so a
        # UN still down does not cost any DFO, provenance, base or arc read.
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
        # The published tables can go before the base tables are built.
        del published_build
        if carried_base is None:
            base = build_base_tables(
                graph=graph,
                registry=registry,
                admitted_base_provenances=base_rows,
                dfo_provenances=stage.dfo_ids,
                deadline=arc_deadline - _ARC_STAGE_RESERVE_SECONDS,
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
        # The new tables share the reused rows, so the decoded published tables can go. The
        # walk's tables share the arc stage's, so its result can go once its counts are out.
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
        refusals.extend(sources_without_variables(stage.by_source, base))
        successors = derive_successors(
            registry,
            withheld_variables=base.withheld_variables,
            dfo_variables=dfo.variables,
            mirror=un.mirror,
        )
        refusals.extend(successor_refusals(successors, un.mirror))
        if refusals:
            emit(
                "origin_catalogue_job_refused",
                identity=identity,
                build_id=build_id,
                refusals=[asdict(refusal) for refusal in refusals],
            )
            raise CatalogueRefusedError(refusals)
        if un.carried_forward is not None:
            _emit_un_carried(un, retrying=retrying_un, identity=identity, build_id=build_id)
            if retrying_un:
                # The published build already includes this UN stage.
                return

        current = read_import_key_bq(bq, connection=connection)
        if current is not None and current.lock_owner is not None:
            emit(
                "origin_catalogue_job_discarded",
                reason="ingestion_lock_acquired_during_build",
                identity=identity,
            )
            return
        if current is None or not current.buildable or current.stamp != import_key.stamp:
            emit(
                "origin_catalogue_job_discarded",
                reason="fingerprint_moved_during_build",
                identity=identity,
            )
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
        if not publish_build(
            settings.artifact_uri, build, expected_generation=published_generation
        ):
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
    logging.basicConfig(level=logging.INFO)
    overrides = {"artifact_uri": args.local_dir.resolve().as_uri()} if args.local_dir else {}
    settings = JobSettings(**overrides)

    bq = LiveBigQuery(project=settings.bq_project)
    graph = GraphClient(
        base_url=settings.graph_base_url,
        token=settings.graph_token,
        timeout=settings.graph_timeout_seconds,
        user_agent=_USER_AGENT,
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(DUPLICATE_LONE_NODE_READS_ENV),
    )
    un_graph = GraphClient(
        base_url=settings.un_base_url,
        timeout=settings.graph_timeout_seconds,
        user_agent=_USER_AGENT,
        observation_get_url_budget_bytes=UN_OBSERVATION_GET_URL_BUDGET_BYTES,
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(
            UN_DUPLICATE_LONE_NODE_READS_ENV
        ),
    )
    un_site = UnSiteClient(
        site_url=settings.un_site_url,
        timeout=settings.graph_timeout_seconds,
        user_agent=_USER_AGENT,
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
    "JobSettings",
    "ProvenanceStage",
    "Refusal",
    "RefusalKind",
    "UnGraph",
    "UnReadError",
    "UnStage",
    "base_tables_key",
    "build_provenance_table",
    "identity_inputs",
    "iso_week",
    "main",
    "probe_un_blocked_places",
    "prune_old_versions",
    "read_dfo_holdings",
    "read_un_stage",
    "run",
    "source_digest",
    "sources_without_variables",
    "successor_refusals",
    "un_mirror_key",
    "un_registry_refusals",
]
