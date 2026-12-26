"""The graph release builder, run as `python -m dfo_data_tools.release.jobs.job` every two minutes.

Each tick:

1. Reads the import key in a multi-use read-only snapshot and exits unless it is buildable.
2. Reads the DC service's serving revisions and exits unless each was created after the import
   completed, since the mixer reads the Spanner snapshot from the last ingestion it saw at startup.
3. Forms the inputs (the success row's execution id, the serving revision, `FORMAT`, the
   builder code hash, the declarations hash and, when on, `GRAPH_RELEASE_SOURCE_REVISIONS`)
   and exits when they match the last built inputs
   while the pointer names the release they built, when they match the last failed inputs, when
   the pointer has an operator override, or when they ended unavailable less than `UNAVAILABLE_BACKOFF_SECONDS` ago,
   in which case it logs the recorded `graph_release_unavailable` line again with `backoff`.
4. Takes the build lease, or exits. A tick that exits here with inputs that ended unavailable
   logs their recorded `graph_release_unavailable` line again with `backoff`, since the lease
   holder is retrying them.
5. Reads every input in one snapshot whose first statements re-read the import key, and
   discards the build when the key moved since step 1.
   The series rows come from the table an earlier build of the same import and serving revision
   stored, when there is one (`dfo_data_tools.release.parts.series_cache`), and so from that
   build's snapshot. A build that read them from Spanner stores
   them once the key is confirmed.
6. Builds the platform and DFO parts and gates them, then re-reads the serving revision and
   discards the build, recording nothing, when it moved. A dependency unavailable during the
   build re-reads it at once, with the same discard. Otherwise a finding records the inputs as
   the last failed build, and an unavailable dependency records them as the last unavailable
   inputs, which only the backoff reads.
7. Publishes, unless the release id is the serving one, in which case it records the inputs
   and publishes nothing. Prunes before releasing the lease. A failed
   prune or lease release, or a failed write of the built inputs after the pointer moved, is
   logged and leaves the outcome alone.
8. After a publish, starts an execution of the search catalogue job `SEARCH_CATALOGUE_JOB_NAME`
   names, when it is set, through the Cloud Run Admin API. A failed start logs
   `graph_release_catalogue_trigger_failed` and leaves the outcome alone.

The build reads `DECLARATIONS` less the opt-in datasets `GRAPH_RELEASE_WITHHOLD_DATASETS` names
(`release_declarations`), so a graph whose import does not yet include such a dataset builds a
release. The declarations hash, and so the release id, moves with the datasets withheld. A name
`withhold_datasets` refuses, such as one that is not a declared opt-in dataset, fails the run
before any read.

Every outcome the tick classifies exits 0, a gate finding and an unavailable dependency
included, since their log lines raise the alerts. Only an exception the tick does not classify,
or a timeout or out-of-memory kill, fails the execution. Every tick logs
`graph_release_heartbeat` last, with outcome `error` before re-raising an exception it does not
classify. The no-heartbeat alert's metric leaves out outcomes `error` and `lease_held`. A build
killed by the task timeout or out of memory logs no heartbeat and keeps the lease, and the ticks
that overlap it end `lease_held`, so builds killed on every run raise the alert.

It logs `graph_release_stale` while the newest import of any status has waited more than
`STALE_SECONDS` for a release, unless the pointer has an operator override.

`--wait-for-lease`, which the deploy passes, runs the tick again every `_LEASE_POLL_SECONDS` while
it ends `lease_held`, for up to `LEASE_WAIT_SECONDS`, and logs `graph_release_waiting` before the
first wait. Each repeat reads everything afresh, so a run whose holder published its inputs ends
`inputs_built`. Its task timeout must be `LEASE_WAIT_SECONDS + LEASE_TTL_SECONDS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import resource
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cache, partial
from importlib import resources
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Final, Protocol

from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError
from pydantic import Field
from pydantic_settings import SettingsConfigDict

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import CatalogueArtifactError
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    DUPLICATE_LONE_NODE_READS_ENV,
    duplicate_lone_node_reads_from_env,
)
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.platform.generation.serving_revision import (
    CloudRunAdmin,
    ServingRevision,
    ServingRevisionError,
)
from dfo_data_tools.platform.publication.jobs import (
    AliasOnlySettings,
    ImportKey,
    Lease,
    acquire_lease,
    emit,
    new_build_id,
    read_import_key,
    release_lease,
)
from dfo_data_tools.platform.publication.reader_formats import check_reader_formats
from dfo_data_tools.platform.publication.uri import (
    ArtifactUriError,
    join_uri,
    read_uri_bytes,
    read_uri_bytes_and_generation,
    write_uri_bytes_if_unchanged,
)
from dfo_data_tools.release.format import (
    FORMAT,
    LoadedRelease,
    Manifest,
    Pointer,
    ReleaseFormatError,
    StagedPart,
    manifest_uri,
    open_release,
    pointer_uri,
)
from dfo_data_tools.release.jobs.gate import (
    MAX_PART_BYTES,
    Dependency,
    GateResult,
    GateUnavailable,
    SeriesReader,
    refused,
    run_gate,
)
from dfo_data_tools.release.jobs.publish import PublishStatus, prune_releases, publish_release
from dfo_data_tools.release.parts.declarations import (
    DECLARATIONS,
    WITHHOLD_DATASETS_ENV,
    Declarations,
    withhold_setting,
)
from dfo_data_tools.release.parts.dfo import (
    MissingBaseParties,
    base_party_ids,
    build_dfo_parts,
    dfo_inputs,
    read_base_parties,
    read_national_currency_blob,
    stage_dfo_parts,
)
from dfo_data_tools.release.parts.platform import (
    PlatformRefusal,
    build_platform_parts,
    provenance_value_fingerprints,
    stage_platform_parts,
)
from dfo_data_tools.release.parts.reads import (
    Snapshot,
    read_ingested_imports,
    read_inputs,
    snapshot_at,
)
from dfo_data_tools.release.parts.series_cache import SeriesCache

logger = logging.getLogger(__name__)

STATE_FILE: Final[str] = "builder_state.json"
"""At the release root: the last built inputs and the release they built, the last failed and
last unavailable inputs."""

LEASE_TTL_SECONDS: Final[float] = 1800.0
"""The job's task timeout. The lease has no renewal, so it lapses when the task timeout, counted
from the run's start, would end the run, so it lasts as long as the run can."""

_LEASE_POLL_SECONDS: Final[float] = 30.0
"""How often a run started with `--wait-for-lease` runs the tick again while the lease is held."""

LEASE_WAIT_SECONDS: Final[float] = LEASE_TTL_SECONDS + _LEASE_POLL_SECONDS
"""How long a run started with `--wait-for-lease` waits for the lease: one lease and one poll, so
a dead holder's lease lapses within the wait. Such a run's task timeout is this plus
`LEASE_TTL_SECONDS`, so the build it starts at the end of the wait still has a full lease."""

STALE_SECONDS: Final[float] = 1800.0
"""How long the newest import may wait for a release before `graph_release_stale`. It sits
above the DC restart that follows each import."""

STATE_WRITE_ATTEMPTS: Final[int] = 5
"""How many times a state file change is read and written before `StateConflict`. A conflict
is another tick or `dfo_data_tools.release.jobs.hold` writing between the read and the write."""

UNAVAILABLE_BACKOFF_SECONDS: Final[float] = 600.0
"""How long ticks skip inputs whose build last ended unavailable, so an outage does not repeat
the full Spanner read every tick. Each skipped tick logs the unavailable line again."""

BUILDER_MODULES: Final[Mapping[str, tuple[str, ...]]] = {
    "dfo_data_tools.release": ("format.py",),
    "dfo_data_tools.release.parts": (
        "authored.py",
        "coverage.py",
        "declarations.py",
        "dfo.py",
        "platform.py",
        "reads.py",
        "series_cache.py",
    ),
    "dfo_data_tools.release.serving": ("origin.py", "views.py", "coverage_loader.py"),
    "dfo_data_tools.release.jobs": ("gate.py", "job.py", "publish.py"),
    "dfo_data_tools.datacommons.graph": ("visible_arcs.py",),
    "dfo_data_tools.platform.generation": ("serving_revision.py",),
    "dfo_data_tools.indexes.code_index.exchange": (
        "export.py",
        "export_codes.py",
        "export_statvars.py",
        "loader.py",
        "loader_checks.py",
    ),
    "dfo_data_tools.indexes.code_index.model": (
        "five_tuples.py",
        "query.py",
        "scope_conventions.py",
        "types.py",
    ),
    "dfo_data_tools.indexes.origin_catalogue.tables": ("arc_tables.py", "families.py"),
    "dfo_data_tools.indexes.entity_resolution.pack": ("entities.py",),
    "dfo_data_tools.indexes.series_coverage": ("index.py", "schema.py"),
    "dfo_data_tools.indexes.series_coverage.kernels": (
        "key_codes.py",
        "row_masks.py",
        "year_masks.py",
    ),
    "dfo_data_tools.indexes.series_coverage.reads": (
        "admission.py",
        "filers.py",
        "held_cut.py",
        "latest.py",
        "pair_rows.py",
        "rows.py",
        "series_years.py",
    ),
}
"""The modules whose source `builder_code_hash` covers: what reads, builds, gates and publishes
a release, including the loaders whose refusals `dfo_data_tools.release.jobs.gate.check_views` applies. A
change elsewhere that changes a part still changes the release id, but builds only at the next
import or DC redeploy."""


class StateConflict(Exception):
    """The state file changed under every one of `STATE_WRITE_ATTEMPTS` writes."""


_GRAPH_TIMEOUT_SECONDS: Final[float] = 120.0
_USER_AGENT: Final[str] = "dfo-graph-release"
_SPANNER_ERRORS: Final = (GoogleAPIError, GoogleAuthError)
"""What a Spanner read raises when Spanner, or the credentials it needs, cannot answer."""
_BUCKET_ERRORS: Final = (
    OSError,
    ArtifactUriError,
    GoogleAPIError,
    GoogleAuthError,
    ReleaseFormatError,
    StateConflict,
)
"""What a read or write under the release root raises when it fails."""
_MIXER_ERRORS: Final = (
    GraphReadError,
    GraphCapExceededError,
    MissingBaseParties,
    UpstreamResponseError,
)
"""What reading the base parties (`read_base_parties`) or each place's national currency
(`read_national_currency_blob`) raises when the mixer cannot answer them, a truncated listing
of currency units among them."""


@cache
def builder_code_hash() -> str:
    """SHA-256 over the source of `BUILDER_MODULES`, each keyed by package and file name."""
    digest = hashlib.sha256()
    for package, modules in sorted(BUILDER_MODULES.items()):
        files = resources.files(package)
        for name in sorted(modules):
            data = files.joinpath(name).read_bytes()
            digest.update(f"{package}/{name}\0{len(data)}\0".encode())
            digest.update(data)
    return digest.hexdigest()


class WithholdSettings(AliasOnlySettings):
    """The setting that picks the declarations a build reads, which `dfo_data_tools.release.jobs.verify` reads
    as the build does. Each field's `alias` is the only environment variable name read."""

    model_config = SettingsConfigDict(frozen=True)

    withhold_datasets: str = Field(default="", alias=WITHHOLD_DATASETS_ENV)
    """The opt-in datasets the build withholds, comma-separated, each by its id or its label
    (`release_declarations`). Empty withholds none, so the build reads `DECLARATIONS`."""


class JobSettings(WithholdSettings):
    """Job settings from the environment, failing fast at construction. Each field's `alias` is
    the only environment variable name read; construct by field name to override one."""

    release_uri: str = Field(min_length=1, alias="GRAPH_RELEASE_URI")
    spanner_project: str = Field(min_length=1, alias="GRAPH_RELEASE_SPANNER_PROJECT")
    spanner_instance: str = Field(min_length=1, alias="GRAPH_RELEASE_SPANNER_INSTANCE")
    spanner_database: str = Field(min_length=1, alias="GRAPH_RELEASE_SPANNER_DATABASE")
    datacommons_service: str = Field(
        pattern=r"^projects/[^/]+/locations/[^/]+/services/[^/]+$",
        alias="DATACOMMONS_SERVICE_NAME",
    )
    publish_documents: bool = Field(False, alias="DFO_PUBLISH_DOCUMENTS")
    document_graph_url: str | None = Field(None, alias="GRAPH_DCP_BASE_URL")
    graph_base_url: str = Field(min_length=1, alias="DATASETS_GRAPH_BASE_URL")
    sdmx_base_url: str = Field(min_length=1, alias="DATASETS_SDMX_BASE_URL")
    search_catalogue_job: str = Field(
        default="",
        pattern=r"^(projects/[^/]+/locations/[^/]+/jobs/[^/]+)?$",
        alias="SEARCH_CATALOGUE_JOB_NAME",
    )
    max_part_bytes: int = Field(default=MAX_PART_BYTES, gt=0, alias="GRAPH_RELEASE_MAX_PART_BYTES")
    source_revisions: bool = Field(False, alias="GRAPH_RELEASE_SOURCE_REVISIONS")
    """Whether the series read fingerprints every observation's value and the release carries
    the `source_revisions` part (`dfo_data_tools.release.parts.platform`). Off, the build reads
    and writes what it did before the setting existed."""


def release_declarations(settings: WithholdSettings) -> Declarations:
    """The declarations the build reads: `DECLARATIONS` less the datasets
    `settings.withhold_datasets` names (`dfo_data_tools.release.parts.declarations.withhold_setting`). Raises
    `WithholdRefused` for a name that is not a declared opt-in dataset or that a declared
    composite reads, or whose withholding removes a code system a remaining declaration names,
    so `main` fails before any read."""
    return withhold_setting(DECLARATIONS, settings.withhold_datasets)


@dataclass(frozen=True)
class BuildInputs:
    """What a release is built from. Equal inputs build an equal release. `source_revisions`
    is the setting of that name, which `to_json` records only when it is on, so inputs built
    with it off are recorded as they were before it existed."""

    import_execution_id: str
    dc_serving_revision: str
    format: int
    builder_code_hash: str
    declarations_hash: str
    source_revisions: bool = False

    def to_json(self) -> dict[str, object]:
        encoded = asdict(self)
        if not self.source_revisions:
            del encoded["source_revisions"]
        return encoded


class Database(Protocol):
    """The part of a `google.cloud.spanner` `Database` the job uses."""

    def snapshot(self, **kwargs: Any) -> AbstractContextManager[Snapshot]: ...


class AdminApi(Protocol):
    """`CloudRunAdmin`."""

    def serving(self) -> ServingRevision: ...

    def created_at(self, revision: str) -> datetime: ...

    def run_job(self, job: str) -> str: ...


class Mixer(Protocol):
    """`dfo_data_tools.datacommons.graph.client.GraphClient`'s reads, for the base parties, the mixer differential and the
    blind spots."""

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
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, Mapping[str, object] | None]: ...


@dataclass(frozen=True)
class _Exit:
    """How a tick ended. `failed` marks a gate finding or an unavailable dependency, which an
    unreadable stale check does not replace in the heartbeat."""

    outcome: str
    failed: bool = False


class Unavailable(Exception):
    """A dependency that could not answer. The tick records no finding, and the next tick
    retries. `phases` has the build phases run before it, when a build ran."""

    def __init__(self, *entries: GateUnavailable) -> None:
        super().__init__("; ".join(f"{entry.dependency}: {entry.detail}" for entry in entries))
        self.entries = entries
        self.phases: Mapping[str, Mapping[str, float]] = {}


@contextmanager
def _needs(dependency: Dependency, *errors: type[BaseException]) -> Generator[None]:
    """Turns `errors` raised inside the block into `Unavailable` naming `dependency`."""
    try:
        yield
    except errors as exc:
        raise Unavailable(GateUnavailable(dependency, str(exc))) from exc


class _Phases:
    """Each build phase's wall time and the process's peak RSS when it ended. The peak is a
    high-water mark, so the phase where it rises is the one that raised it."""

    def __init__(self) -> None:
        self.recorded: dict[str, dict[str, float]] = {}

    @contextmanager
    def __call__(self, name: str) -> Generator[None]:
        started = time.monotonic()
        try:
            yield
        finally:
            self.recorded[name] = {
                "seconds": round(time.monotonic() - started, 3),
                "peak_rss_bytes": _peak_rss_bytes(),
            }


def _peak_rss_bytes() -> int:
    """`ru_maxrss` in bytes. macOS reports bytes and Linux KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


type PrepareRelease = Callable[[str, LoadedRelease], Callable[[], None]]


def run(
    settings: JobSettings,
    *,
    database: Database,
    admin: AdminApi,
    graph: Mixer,
    sdmx: SeriesReader,
    declarations: Declarations = DECLARATIONS,
    wait_for_lease: bool = False,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    prepare: PrepareRelease | None = None,
) -> None:
    """One tick. Every outcome it classifies, a gate finding and an unavailable dependency
    included, returns, so the process exits 0; their log lines raise the alerts. A tick that
    published starts the search catalogue job when `settings.search_catalogue_job` names one.
    With `wait_for_lease`, a tick that ends `lease_held` runs again every `_LEASE_POLL_SECONDS`
    for up to `LEASE_WAIT_SECONDS`.
    When provided, `prepare` reads the gated release and returns its document writer.
    The writer runs only after a final mixer revision check and before pointer publication.
    Logs `graph_release_heartbeat` last, with outcome `error` and the exception type before
    re-raising anything the tick does not classify, which fails the execution."""
    started = clock()
    wait_seconds = LEASE_WAIT_SECONDS if wait_for_lease else 0.0
    tick = partial(
        _run,
        settings,
        database=database,
        admin=admin,
        graph=graph,
        sdmx=sdmx,
        declarations=declarations,
        prepare=prepare,
        clock=clock,
        lease_until=started + wait_seconds + LEASE_TTL_SECONDS,
    )
    try:
        result = tick()
        if result.outcome == "lease_held" and wait_for_lease:
            emit("graph_release_waiting", wait_seconds=wait_seconds)
        while result.outcome == "lease_held" and clock() - started < wait_seconds:
            sleep(_LEASE_POLL_SECONDS)
            result = tick()
        if result.outcome == "published" and settings.search_catalogue_job:
            _start_search_catalogue(settings.search_catalogue_job, admin)
    except Exception as exc:
        emit("graph_release_heartbeat", severity="ERROR", outcome="error", error=type(exc).__name__)
        raise
    emit("graph_release_heartbeat", outcome=result.outcome)


def _run(
    settings: JobSettings,
    *,
    database: Database,
    admin: AdminApi,
    graph: Mixer,
    sdmx: SeriesReader,
    declarations: Declarations,
    clock: Callable[[], float],
    lease_until: float,
    prepare: PrepareRelease | None = None,
) -> _Exit:
    key: ImportKey | None = None
    try:
        with (
            _needs(Dependency.SPANNER, *_SPANNER_ERRORS),
            database.snapshot(multi_use=True) as snap,
        ):
            key = read_import_key(snap)
        if key is None:
            result = _skipped("no_import")
        else:
            result = _tick(
                settings,
                key,
                database=database,
                admin=admin,
                graph=graph,
                sdmx=sdmx,
                declarations=declarations,
                prepare=prepare,
                clock=clock,
                lease_until=lease_until,
            )
    except Unavailable as exc:
        result = _unavailable(exc)
    if key is None:
        return result
    try:
        track_stale(settings.release_uri, key, now=clock())
    except Unavailable as exc:
        # Logged whatever the tick's outcome, so a stale check that cannot read stays visible.
        stale_check = _unavailable(exc)
        if not result.failed:
            result = stale_check
    return result


def _tick(
    settings: JobSettings,
    key: ImportKey,
    *,
    database: Database,
    admin: AdminApi,
    graph: Mixer,
    sdmx: SeriesReader,
    declarations: Declarations,
    clock: Callable[[], float],
    lease_until: float,
    prepare: PrepareRelease | None = None,
) -> _Exit:
    if key.lock_owner is not None:
        return _skipped("ingestion_lock_held")
    success = key.newest_success
    if not key.buildable or success is None:
        return _skipped("import_not_successful", status=key.newest.status)

    with _needs(Dependency.ADMIN_API, ServingRevisionError):
        serving = admin.serving()
        created = min(admin.created_at(revision) for revision in serving.revisions)
    completed = success.completed_at
    if completed is None or created <= datetime.fromisoformat(completed):
        return _skipped(
            "serving_revision_before_import",
            revision=serving.token,
            revision_created_at=created.isoformat(),
            import_completed_at=completed,
        )

    inputs = BuildInputs(
        import_execution_id=success.workflow_execution_id,
        dc_serving_revision=serving.token,
        format=FORMAT,
        builder_code_hash=builder_code_hash(),
        declarations_hash=declarations.declarations_hash(),
        source_revisions=settings.source_revisions,
    )
    root = settings.release_uri
    with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
        state = _read_state(root)
        pointer, generation = _read_pointer(root)
    # The pointer must still name what these inputs built: after the override is cleared it names the
    # frozen release, and the tick republishes the newer one.
    built = state.get("last_built") or {}
    if (
        built.get("inputs") == inputs.to_json()
        and pointer is not None
        and pointer.release_id == built.get("release_id")
    ):
        return _skipped("inputs_built")
    if state.get("last_failed") == inputs.to_json():
        return _skipped("inputs_failed")
    if pointer is not None and pointer.hold is not None:
        return _skipped("held", release_id=pointer.hold)
    unavailable = state.get("last_unavailable") or {}
    retrying = unavailable.get("inputs") == inputs.to_json()
    if retrying and clock() - float(unavailable["at"]) < UNAVAILABLE_BACKOFF_SECONDS:
        _repeat_unavailable(unavailable)
        return _Exit("unavailable_backoff")

    try:
        build_id = new_build_id()
        with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
            lease = acquire_lease(
                root, build_id=build_id, ttl_seconds=lease_until - clock(), now=clock
            )
        if lease is None:
            if retrying:
                # The lease holder is retrying these inputs, so the outage has not yet cleared.
                _repeat_unavailable(unavailable)
            return _skipped("lease_held")
        try:
            result = _build(
                settings,
                key,
                inputs,
                pointer=pointer,
                generation=generation,
                database=database,
                admin=admin,
                graph=graph,
                sdmx=sdmx,
                declarations=declarations,
                prepare=prepare,
                clock=clock,
            )
            # Pruning runs under the lease, so no publish can reuse a part it is deleting.
            _prune(root, now=clock())
        finally:
            _release(root, lease)
    except Unavailable as exc:
        _note_unavailable(root, inputs, exc, now=clock())
        raise
    return result


def _start_search_catalogue(job_name: str, admin: AdminApi) -> None:
    """Starts an execution of the search catalogue job `job_name`, which keys its build on the
    release the pointer names. A failed start logs `graph_release_catalogue_trigger_failed` and
    leaves the tick's outcome alone, since the release is published; the next publish or deploy
    starts the job again."""
    try:
        operation = admin.run_job(job_name)
    except ServingRevisionError as exc:
        emit(
            "graph_release_catalogue_trigger_failed",
            severity="WARNING",
            job=job_name,
            detail=str(exc),
        )
        return
    emit("graph_release_catalogue_started", job=job_name, operation=operation)


def _repeat_unavailable(recorded: Mapping[str, Any]) -> None:
    """Logs the recorded `graph_release_unavailable` line again with `backoff`, so the unavailable
    alert sees the outage for as long as it lasts, the retry build included."""
    emit(
        "graph_release_unavailable",
        severity="WARNING",
        unavailable=recorded.get("unavailable", []),
        backoff=True,
    )


def _prune(root: str, *, now: float) -> None:
    """Prunes old releases. A failure is logged as `graph_release_prune_failed` and leaves the
    tick's outcome alone. The next build prunes again."""
    try:
        pruned = prune_releases(root, now=now)
    except _BUCKET_ERRORS as exc:
        emit("graph_release_prune_failed", severity="WARNING", detail=str(exc))
        return
    if pruned:
        emit("graph_release_pruned", deleted=list(pruned))


def _release(root: str, lease: Lease) -> None:
    """Releases the lease. A failure is logged and leaves the tick's outcome alone. The lease
    lapses after `LEASE_TTL_SECONDS`."""
    try:
        released = release_lease(root, lease)
    except _BUCKET_ERRORS:
        logger.warning("graph_release: could not release the lease", exc_info=True)
        return
    if not released:
        logger.warning("graph_release: the lease was reclaimed before release")


def _build(
    settings: JobSettings,
    key: ImportKey,
    inputs: BuildInputs,
    *,
    pointer: Pointer | None,
    generation: str | None,
    database: Database,
    admin: AdminApi,
    graph: Mixer,
    sdmx: SeriesReader,
    declarations: Declarations,
    clock: Callable[[], float],
    prepare: PrepareRelease | None = None,
) -> _Exit:
    """Steps 5 to 7, with the lease. The event that ends the build includes each phase's wall
    time and peak RSS."""
    phases = _Phases()
    try:
        return _build_phases(
            settings,
            key,
            inputs,
            phases,
            pointer=pointer,
            generation=generation,
            database=database,
            admin=admin,
            graph=graph,
            sdmx=sdmx,
            declarations=declarations,
            prepare=prepare,
            clock=clock,
        )
    except Unavailable as exc:
        exc.phases = phases.recorded
        raise


def _build_phases(
    settings: JobSettings,
    key: ImportKey,
    inputs: BuildInputs,
    phases: _Phases,
    *,
    pointer: Pointer | None,
    generation: str | None,
    database: Database,
    admin: AdminApi,
    graph: Mixer,
    sdmx: SeriesReader,
    declarations: Declarations,
    clock: Callable[[], float],
    prepare: PrepareRelease | None = None,
) -> _Exit:
    root = settings.release_uri
    read_at = datetime.fromtimestamp(clock(), UTC)
    series_cache = SeriesCache(
        root_uri=root,
        database=(
            f"projects/{settings.spanner_project}/instances/{settings.spanner_instance}"
            f"/databases/{settings.spanner_database}"
        ),
        import_execution_id=inputs.import_execution_id,
        dc_serving_revision=inputs.dc_serving_revision,
    )
    with (
        phases("reads"),
        _needs(Dependency.SPANNER, *_SPANNER_ERRORS),
        snapshot_at(database, read_timestamp=read_at) as snapshot,
    ):
        raw = read_inputs(
            snapshot,
            declared=[dataset.id for dataset in declarations.datasets],
            value_fingerprints=inputs.source_revisions,
            series_cache=series_cache,
        )
        ingested = read_ingested_imports(snapshot, execution_id=inputs.import_execution_id)
    if raw.import_key != key:
        emit("graph_release_discarded", reason="import_moved", **inputs.to_json())
        return _Exit("import_moved")
    if raw.series_sql is not None:
        with phases("store_series"):
            series_cache.store(raw.series_summary, sql=raw.series_sql)

    with tempfile.TemporaryDirectory(prefix="graph-release-") as scratch:
        staging = Path(scratch) / "staging"
        execution = inputs.import_execution_id
        try:
            try:
                with phases("platform"):
                    platform = build_platform_parts(raw, authored=declarations.authored)
                    fingerprints = (
                        provenance_value_fingerprints(raw.series_summary, platform.facets)
                        if inputs.source_revisions
                        else None
                    )
                    del raw  # the platform parts have everything the build reads from here
                    staged = stage_platform_parts(
                        platform,
                        staging_dir=staging,
                        execution_id=execution,
                        value_fingerprints=fingerprints,
                    )
                with phases("dfo"):
                    release = dfo_inputs(platform, declarations)
                    party_ids = base_party_ids(release)
                    with _needs(Dependency.MIXER, *_MIXER_ERRORS):
                        base_parties = read_base_parties(party_ids, graph=graph)
                        national_currencies = read_national_currency_blob(graph)
                    dfo = build_dfo_parts(release, base_parties, national_currencies)
                    del release
                    staged.extend(stage_dfo_parts(dfo, staging_dir=staging, execution_id=execution))
            except PlatformRefusal as refusal:
                gate = refused(refusal)
            else:
                del platform
                with phases("gate"):
                    gate = run_gate(
                        staged,
                        declarations=declarations,
                        previous=_open_previous(
                            root, pointer, local_dir=Path(scratch) / "previous"
                        ),
                        graph=graph,
                        sdmx=sdmx,
                        seed=key.stamp,
                        max_part_bytes=settings.max_part_bytes,
                    )
        except Unavailable as exc:
            # The read that failed may have failed because the revision moved under it.
            if (moved := _serving_moved(admin, inputs, pending=exc)) is not None:
                return moved
            raise
        # The mixer reads above may have answered from a revision the inputs do not name, so a
        # moved revision discards whatever they decided, a finding or an unavailable read alike.
        if (moved := _serving_moved(admin, inputs)) is not None:
            return moved

        if gate.findings:
            with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
                update_state(root, last_failed=inputs.to_json())
            emit(
                "graph_release_gate_failed",
                **inputs.to_json(),
                **gate.summary(),
                phases=phases.recorded,
            )
            return _Exit("gate_failed", failed=True)
        if gate.unavailable:
            raise Unavailable(*gate.unavailable)

        manifest = _manifest(inputs, key, staged, ingested=ingested, read_at=read_at, gate=gate)
        if prepare is not None:
            # Give the application the gated release without moving the pointer. The
            # staged files already have their final names, so open_release maps them in place.
            try:
                with (
                    phases("prepare"),
                    _needs(Dependency.BUCKET, *_BUCKET_ERRORS, CatalogueArtifactError),
                    _needs(Dependency.MIXER, *_MIXER_ERRORS, TimeoutError),
                ):
                    local = Path(scratch).resolve().as_uri()
                    path = manifest_uri(local, manifest.release_id)
                    if not write_uri_bytes_if_unchanged(
                        path, manifest.to_json(), expected_generation=None
                    ):
                        raise RuntimeError("The staging manifest already exists")
                    write_documents = prepare(
                        root, open_release(local, local_dir=staging, release_id=manifest.release_id)
                    )
            except Unavailable as exc:
                if (moved := _serving_moved(admin, inputs, pending=exc)) is not None:
                    return moved
                raise
            if (moved := _serving_moved(admin, inputs)) is not None:
                return moved
            with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
                write_documents()

        return _publish(
            root,
            inputs,
            manifest,
            staged=staged,
            pointer=pointer,
            generation=generation,
            phases=phases,
            gate=gate,
        )


def _serving_moved(
    admin: AdminApi, inputs: BuildInputs, *, pending: Unavailable | None = None
) -> _Exit | None:
    """Re-reads the serving revision and discards the build, logging
    `graph_release_discarded`, when it differs from the inputs' revision. With an unavailable
    dependency `pending`, an Admin API that cannot answer adds its entry to `pending`'s."""
    try:
        with _needs(Dependency.ADMIN_API, ServingRevisionError):
            serving = admin.serving()
    except Unavailable as exc:
        if pending is None:
            raise
        raise Unavailable(*pending.entries, *exc.entries) from pending
    if serving.token == inputs.dc_serving_revision:
        return None
    emit(
        "graph_release_discarded",
        reason="serving_revision_moved",
        revision=serving.token,
        **inputs.to_json(),
    )
    return _Exit("serving_revision_moved")


def _manifest(
    inputs: BuildInputs,
    key: ImportKey,
    staged: Sequence[StagedPart],
    *,
    ingested: tuple[str, ...],
    read_at: datetime,
    gate: GateResult,
) -> Manifest:
    success = key.newest_success
    assert success is not None and success.completed_at is not None  # checked at step 2
    return Manifest(
        format=inputs.format,
        import_execution_id=inputs.import_execution_id,
        import_completed_at=success.completed_at,
        ingested_imports=ingested,
        read_timestamp=read_at.isoformat(timespec="microseconds"),
        dc_serving_revision=inputs.dc_serving_revision,
        builder_code_hash=inputs.builder_code_hash,
        declarations_hash=inputs.declarations_hash,
        parts=tuple(part.ref for part in staged),
        gates=gate.summary(),
    )


def _publish(
    root: str,
    inputs: BuildInputs,
    manifest: Manifest,
    *,
    staged: Sequence[StagedPart],
    pointer: Pointer | None,
    generation: str | None,
    phases: _Phases,
    gate: GateResult,
) -> _Exit:
    """Publishes `manifest`. The published event includes `gate`'s notices and its
    `blind_spots` report, whose `shared` count the notices alert on."""
    built = {"inputs": inputs.to_json(), "release_id": manifest.release_id}
    if pointer is not None and manifest.release_id == pointer.release_id:
        with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
            update_state(root, last_built=built)
        emit(
            "graph_release_unchanged",
            release_id=manifest.release_id,
            **inputs.to_json(),
            phases=phases.recorded,
        )
        return _Exit("release_unchanged")

    with phases("publish"), _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
        outcome = publish_release(
            root, staged=staged, manifest=manifest, expected_pointer_generation=generation
        )
    match outcome.status:
        case PublishStatus.HELD:
            return _skipped("held")
        case PublishStatus.POINTER_MOVED:
            emit("graph_release_discarded", reason="pointer_moved", release_id=outcome.release_id)
            return _Exit("pointer_moved")
    try:
        update_state(root, last_built=built)
    except _BUCKET_ERRORS as exc:
        # The pointer has moved, so the release is published. The next tick builds the same
        # inputs again, finds the release unchanged and records them.
        emit("graph_release_state_write_failed", severity="WARNING", detail=str(exc))
    rows: dict[str, int] = {}
    for ref in manifest.parts:
        if ref.rows is not None:
            rows[ref.name] = rows.get(ref.name, 0) + ref.rows
    emit(
        "graph_release_published",
        release_id=outcome.release_id,
        rows=rows,
        uploaded=len(outcome.uploaded),
        parts=len(manifest.parts),
        **inputs.to_json(),
        phases=phases.recorded,
        notices=gate.summary()["notices"],
        blind_spots=gate.reports.get("blind_spots"),
    )
    return _Exit("published")


def _open_previous(root: str, pointer: Pointer | None, *, local_dir: Path) -> LoadedRelease | None:
    """The serving release's `edges`, the only part the gate reads from it."""
    if pointer is None:
        return None
    with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
        return open_release(
            root, local_dir=local_dir, release_id=pointer.release_id, parts=("edges",)
        )


def _read_pointer(root: str) -> tuple[Pointer | None, str | None]:
    """The format's pointer and its version token, both `None` when none is published."""
    found = read_uri_bytes_and_generation(pointer_uri(root))
    if found is None:
        return None, None
    return Pointer.from_json(found[0]), found[1]


# --- State file and stale tracking -------------------------------------------


def clear_failed(root: str) -> dict[str, object] | None:
    """Drops the last failed inputs from the state file at `root`, so the next tick builds them
    again. Returns the inputs it dropped, or `None` when none were recorded. Raises
    `StateConflict` as `_change_state` does."""

    def drop(state: dict[str, Any]) -> dict[str, Any] | None:
        if "last_failed" not in state:
            return None
        return {name: value for name, value in state.items() if name != "last_failed"}

    return _change_state(root, drop).get("last_failed")


def last_built_inputs(root: str, release_id: str) -> Mapping[str, Any] | None:
    """The inputs the state file records as the last build of `release_id`, `None` when the state
    file is missing or its last build recorded another release or none. A build whose release id
    equals the serving one records its inputs here and leaves the manifest, which has the
    inputs that first built it. Raises `ValueError` for a state file that is not a JSON object, or
    whose `last_built` is present, not null, and not a JSON object; a tick reads such a file as
    empty (`_read_state`)."""
    try:
        state = json.loads(read_uri_bytes(join_uri(root, STATE_FILE)))
    except FileNotFoundError:
        return None
    if not isinstance(state, dict):
        raise ValueError(f"{STATE_FILE} is not a JSON object")
    built = state.get("last_built")
    if built is None:
        return None
    if not isinstance(built, dict):
        raise ValueError(f"{STATE_FILE}'s last_built is not a JSON object")
    inputs = built.get("inputs")
    if built.get("release_id") != release_id or not isinstance(inputs, dict):
        return None
    return inputs


def _read_state(root: str) -> dict[str, Any]:
    """The state file, empty when it is missing or does not parse."""
    try:
        return _parse_state(read_uri_bytes(join_uri(root, STATE_FILE)))
    except FileNotFoundError:
        return {}


def _parse_state(data: bytes) -> dict[str, Any]:
    try:
        state = json.loads(data)
    except ValueError:
        logger.warning("graph_release: %s does not parse; starting it afresh", STATE_FILE)
        return {}
    return state if isinstance(state, dict) else {}


def _change_state(
    root: str, change: Callable[[dict[str, Any]], dict[str, Any] | None]
) -> dict[str, Any]:
    """Applies `change` to the state file, writing only while the file has the version
    `change` read. Ticks write the unavailable inputs without the lease, so
    another writer can land between the read and the write, and the change is then applied
    again to what that writer left. `change` returns `None` to write nothing. Returns the state
    `change` applied to. Raises `StateConflict` when all `STATE_WRITE_ATTEMPTS` writes find the
    file changed."""
    uri = join_uri(root, STATE_FILE)
    for _ in range(STATE_WRITE_ATTEMPTS):
        found = read_uri_bytes_and_generation(uri)
        state, generation = ({}, None) if found is None else (_parse_state(found[0]), found[1])
        changed = change(state)
        if changed is None:
            return state
        data = json.dumps(changed, sort_keys=True).encode("utf-8")
        if write_uri_bytes_if_unchanged(uri, data, expected_generation=generation):
            return state
    raise StateConflict(f"{uri} changed under {STATE_WRITE_ATTEMPTS} writes")


def update_state(root: str, **fields: object) -> None:
    """Rewrites `fields` in the state file, keeping the other fields. Raises `StateConflict` as
    `_change_state` does."""
    _change_state(root, lambda state: state | fields)


def _note_unavailable(root: str, inputs: BuildInputs, exc: Unavailable, *, now: float) -> None:
    """Records the inputs whose tick ended unavailable and what was unavailable, for the backoff.
    A bucket that cannot take the write is the outage itself, so the failure is logged and the
    backoff skipped."""
    recorded = {"inputs": inputs.to_json(), "at": now, "unavailable": _entries(exc)}
    try:
        update_state(root, last_unavailable=recorded)
    except _BUCKET_ERRORS:
        logger.warning("graph_release: could not record the unavailable inputs", exc_info=True)


def track_stale(root: str, key: ImportKey, *, now: float) -> None:
    """Logs `graph_release_stale` while the newest import, of any status, has completed more
    than `STALE_SECONDS` ago, and the serving release is not built from
    it. A failed import never gets a release, so it raises the line until the next success. A
    pointer with an operator override is a deliberate rollback and raises nothing."""
    newest = key.newest
    if newest.completed_at is None:
        return
    with _needs(Dependency.BUCKET, *_BUCKET_ERRORS):
        pointer, _ = _read_pointer(root)
        if pointer is not None:
            if pointer.hold is not None:
                return
            serving = Manifest.from_json(read_uri_bytes(manifest_uri(root, pointer.release_id)))
            if serving.import_execution_id == newest.workflow_execution_id:
                return
    waited = now - datetime.fromisoformat(newest.completed_at).timestamp()
    if waited > STALE_SECONDS:
        emit(
            "graph_release_stale",
            import_execution_id=newest.workflow_execution_id,
            status=newest.status,
            failed=newest.failed,
            waited_seconds=round(waited, 1),
        )


# --- Exits -------------------------------------------------------------------


def _skipped(reason: str, **fields: object) -> _Exit:
    emit("graph_release_skipped", reason=reason, **fields)
    return _Exit(reason)


def _entries(exc: Unavailable) -> list[dict[str, str]]:
    return [{"dependency": str(e.dependency), "detail": e.detail} for e in exc.entries]


def _unavailable(exc: Unavailable) -> _Exit:
    phases = {"phases": exc.phases} if exc.phases else {}
    emit("graph_release_unavailable", severity="WARNING", unavailable=_entries(exc), **phases)
    return _Exit("unavailable", failed=True)


def main(argv: Sequence[str] | None = None, *, prepare: PrepareRelease | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dfo_data_tools.release.jobs.job")
    parser.add_argument(
        "--local-dir",
        type=Path,
        help="publish under this local directory in place of GRAPH_RELEASE_URI",
    )
    parser.add_argument(
        "--wait-for-lease",
        action="store_true",
        help=f"while another run holds the lease, try again for up to {LEASE_WAIT_SECONDS:.0f}s",
    )
    args = parser.parse_args(argv)
    check_reader_formats()
    logging.basicConfig(level=logging.INFO)
    overrides = {"release_uri": args.local_dir.resolve().as_uri()} if args.local_dir else {}
    settings = JobSettings(**overrides)
    if settings.publish_documents and prepare is None:
        if (settings.document_graph_url or "").rstrip("/") != settings.graph_base_url.rstrip("/"):
            raise ValueError("Graph documents and release job must use the same mixer")
        (provider,) = entry_points(group="dfo.release", name="prepare")
        prepare = provider.load()
    declarations = release_declarations(settings)

    from google.cloud import spanner

    database = (
        spanner.Client(project=settings.spanner_project)
        .instance(settings.spanner_instance)
        .database(settings.spanner_database)
    )
    graph = GraphClient(
        base_url=settings.graph_base_url,
        timeout=_GRAPH_TIMEOUT_SECONDS,
        user_agent=_USER_AGENT,
        duplicate_lone_node_reads=duplicate_lone_node_reads_from_env(DUPLICATE_LONE_NODE_READS_ENV),
    )
    sdmx = SdmxClient(
        base_url=settings.sdmx_base_url, timeout=_GRAPH_TIMEOUT_SECONDS, user_agent=_USER_AGENT
    )
    admin = CloudRunAdmin(service=settings.datacommons_service)
    with graph, sdmx, closing(admin):
        run(
            settings,
            database=database,
            admin=admin,
            graph=graph,
            sdmx=sdmx,
            declarations=declarations,
            wait_for_lease=args.wait_for_lease,
            prepare=prepare,
        )


if __name__ == "__main__":
    main()


__all__ = [
    "BUILDER_MODULES",
    "LEASE_TTL_SECONDS",
    "LEASE_WAIT_SECONDS",
    "STALE_SECONDS",
    "STATE_FILE",
    "STATE_WRITE_ATTEMPTS",
    "UNAVAILABLE_BACKOFF_SECONDS",
    "AdminApi",
    "BuildInputs",
    "Database",
    "JobSettings",
    "Mixer",
    "StateConflict",
    "WithholdSettings",
    "builder_code_hash",
    "clear_failed",
    "last_built_inputs",
    "main",
    "release_declarations",
    "run",
]
