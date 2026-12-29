"""`datasets-maintenance admin write-names [--dry-run]`: write the files with the names for every
stored v2 version that lacks them.

A build writes the canonical Parquet, the named Parquet (`data`), the CSV and the codebook
(`files.write_version_files`). A version `admin migrate-pins` or `admin backfill-cited-frames`
kept has no named Parquet, and neither does one an image without that file built. Until it has
one, its JSON rows and its `parquet` and xlsx files answer `503` with cause `file_pending`.

The run visits each unexpired version whose `files` lack `data`, in id order, working and kept
copies alike. For each it reads the canonical Parquet and checks it against its recorded SHA-256,
reads the graph fields of the nodes the frame names as a build does (`facts.read_build_fields`),
and writes the named Parquet, the CSV and the codebook to the working bucket under a prefix of
the run's own, `{cv}/names-{run}.1/`. A kept version's three files are then copied to the pinned
bucket. The run reads the row again as it starts on the version, and one transaction locks the
row and, while its `files` are still exactly the ones that read gave, records the canonical
Parquet with the three new files (`v2_versions.replace_files`), fails the version's
live xlsx and bundle jobs with `jobs.FILES_REPLACED`, so a running attempt records nothing, and
queues new ones, which the `recover` task dispatches. An xlsx or bundle recorded before is dropped
with the CSV it was written from, and each object a kept version no longer names is logged
(`publication.log_orphaned_pinned`). The version's id, its canonical Parquet, its `release`,
`kept_at`, `expires_at` and `hold` rows and every other fact stay, and no version is deleted.

Our graph and the UN's each name their own nodes. When three reads of one of them fail in a row,
the run asks it for nothing more (`enrichment.NamesByServer`): each later version that needs a
name from it is left at once, and the versions that need none are written.

The names and codes are those the graph and the code index give when the run reads them. The
units take the price basis that the version's build stored in its facts.

Each version commits alone and a version with `data` is not visited, so a run can be stopped at
any point and started again. A version stopped before its transaction keeps the files it had, and
the objects written for it, which no row names, go with the working bucket's age rule or with the
version's pinned objects.

A version left as it was is counted under one reason: `withdrawn`, one a takedown withdrew,
and `expired`, one that expired during the run, both out of scope; `unreadable`, whose canonical
Parquet is gone, has other bytes or is no canonical frame; `names_unread`, whose names a graph
server did not give; `changed`, whose `files` another writer changed while the run wrote its own;
and `failed`, for any other error. The run writes one `datasets_names_unwritten`
`WARNING` line for each version under the last four, then one `datasets_names_written` line, and
exits 1 when any version is left under them. A rerun visits those versions again.

`--dry-run` reads the same rows and canonical Parquet files, reads no graph, writes nothing and
counts what a run would write.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import StrEnum
from typing import cast

from dfo_frame_grammar import Frame, FrameError
from pyarrow import ArrowException
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.runtime.config import DatasetsConfigError, DatasetsSettings
from dfo_apis.datasets.serving.builds.facts import files_facts, frame_refs, read_build_fields
from dfo_apis.datasets.serving.builds.files import (
    CsvEnrichment,
    attempt_names,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.price_basis import quotient_prices, version_price_basis
from dfo_apis.datasets.serving.builds.publication import (
    copy_to_pinned,
    fenced_withdrawal,
    log_orphaned_pinned,
)
from dfo_apis.datasets.serving.operations.jobs import (
    FILES_REPLACED,
    fail_live_file_jobs,
    insert_file_jobs,
)
from dfo_apis.maintenance.run_outcome import RunOutcome, summary_severity
from dfo_apis.maintenance.served_release import bind_served_release
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    NamedCopies,
    NamedObjects,
    NamedReads,
    ObjectMissing,
    ObjectNameTaken,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import v2_versions, write_grants
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, Version
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.reads.enrichment import (
    EnrichmentLookup,
    NamesByServer,
    NamesUnread,
)
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

logger = logging.getLogger(__name__)

TASK = "write-names"
BATCH = 50
"""The most version rows one listing reads."""
NAMES_READ_SECONDS = 60.0
"""How long the graph read of one version's names may take."""
WRITTEN: tuple[FileFormat, ...] = ("data", "csv", "codes")
"""The files the run writes for a version. The canonical Parquet is the one it has."""


class GraphReadSettings(BaseSettings):
    """The graph token and SDMX timeout a build reads with, under the API's names.
    `DatasetsBuildSettings` has both but also reads `DFO_PUBLIC_SITE_URL`, which the job does
    not set."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    graph_token: str = ""
    sdmx_timeout_seconds: int = Field(default=90, ge=1)


class Left(StrEnum):
    """Why a version was left as it was."""

    WITHDRAWN = "withdrawn"
    EXPIRED = "expired"
    UNREADABLE = "unreadable"
    NAMES_UNREAD = "names_unread"
    CHANGED = "changed"
    FAILED = "failed"


OUT_OF_SCOPE = frozenset({Left.WITHDRAWN.value, Left.EXPIRED.value})
"""The reasons that do not fail the run: no route serves the files of such a version."""


class FrameUnreadable(Exception):
    """The version's canonical Parquet is gone, has other bytes or is no canonical frame."""


@dataclass
class NamesRun:
    """What a run found and did. `working` and `kept` count the versions without `data` by the
    copy their files are read from, `written` those that have it now, or would on a dry run, and
    `left` the rest by reason."""

    working: int = 0
    kept: int = 0
    written: int = 0
    left: Counter[str] = field(default_factory=Counter)

    def outcome(self) -> RunOutcome:
        return RunOutcome(
            task=TASK,
            found=self.working + self.kept,
            completed=self.written,
            left=dict(self.left),
            out_of_scope=OUT_OF_SCOPE,
        )


@dataclass(frozen=True)
class NameWriter:
    """What a run reads and writes with: the store, the reads of each bucket, the writes to the
    working bucket, the copies to the pinned one, the names of the graph servers and the
    code index."""

    store: DatasetStore
    reads: Mapping[Tier, NamedReads]
    objects: NamedObjects
    copies: NamedCopies
    enrichment: NamesByServer
    code_index: CodeIndex


def write_names(writer: NameWriter, *, dry_run: bool = False) -> NamesRun:
    """Write the named files of every unexpired version that lacks them, or with `dry_run` count
    them only, as the module docstring describes."""
    run = NamesRun()
    after = ""
    while True:
        with writer.store.transaction() as tx:
            batch = v2_versions.unnamed_versions(tx, after=after, limit=BATCH)
        if not batch:
            return run
        for version in batch:
            if version.kept_at is None:
                run.working += 1
            else:
                run.kept += 1
            left, detail = _visit(writer, version, dry_run=dry_run)
            if left is None:
                run.written += 1
                continue
            run.left[left.value] += 1
            if left.value not in OUT_OF_SCOPE:
                emit(
                    "datasets_names_unwritten",
                    severity="WARNING",
                    version_id=version.version_id,
                    dataset_id=version.dataset_id,
                    copy="working" if version.kept_at is None else "kept",
                    reason=left.value,
                    detail=detail,
                    dry_run=dry_run,
                )
        after = batch[-1].version_id


def _visit(writer: NameWriter, version: Version, *, dry_run: bool) -> tuple[Left | None, str]:
    """Write the named files of `version`, as its row stands now, and return why it was left with
    the evidence, `None` when it has them. A row that gained `data` since it was listed is done.
    An error of one version leaves that version and the run goes on."""
    try:
        with writer.store.transaction() as tx:
            if v2_versions.get_withdrawal(tx, version.version_id) is not None:
                return Left.WITHDRAWN, ""
            row = v2_versions.get_version(tx, version.version_id)
            if row is None or _expired(tx, row):
                return Left.EXPIRED, ""
        if "data" in row.files:
            return None, ""
        frame = _canonical_frame(writer.reads, row)
        return (None if dry_run else _write(writer, row, frame)), ""
    except FrameUnreadable as exc:
        return Left.UNREADABLE, failure_text(exc)
    except NamesUnread as exc:
        return Left.NAMES_UNREAD, failure_text(exc)
    except Exception as exc:
        logger.exception("writing the names of version %s failed", version.version_id)
        return Left.FAILED, failure_text(exc)


def _expired(tx: Transaction, row: Version) -> bool:
    return row.expires_at is not None and row.expires_at <= v2_versions.database_now(tx)


def _canonical_frame(reads: Mapping[Tier, NamedReads], version: Version) -> Frame:
    """The frame in `version`'s canonical Parquet, checked against the recorded SHA-256.

    Raises:
        FrameUnreadable: The object is gone, has other bytes or is no canonical frame.
    """
    tier, name = file_location(version, "parquet")
    try:
        data = reads[tier].read(name)
    except ObjectMissing as exc:
        raise FrameUnreadable(failure_text(exc)) from exc
    if hashlib.sha256(data).hexdigest() != version.files["parquet"].sha256:
        raise FrameUnreadable(f"gs://{reads[tier].bucket}/{name} has other bytes than its record")
    try:
        return read_canonical_frame(data)
    except (FrameError, ArrowException, OSError) as exc:
        raise FrameUnreadable(
            f"gs://{reads[tier].bucket}/{name} does not read as a canonical frame: "
            f"{type(exc).__name__}"
        ) from exc


def _write(writer: NameWriter, version: Version, frame: Frame) -> Left | None:
    """Write the named files of `version`, whose rows are `frame`, and record them."""

    def chunks() -> Iterator[Frame]:
        yield frame

    version_id = version.version_id
    inputs = sorted(set(version.inputs.values()))
    enrichment = CsvEnrichment(
        fields=read_build_fields(
            cast("EnrichmentLookup", writer.enrichment),
            frame_refs(chunks),
            deadline=time.monotonic() + NAMES_READ_SECONDS,
        ),
        code_index=writer.code_index,
        price_basis=version_price_basis(version),
        quotient_prices=quotient_prices(version),
    )
    run = f"names-{uuid.uuid4().hex}"
    with writer.store.transaction() as tx:
        grant = write_grants.register(
            tx,
            version_id,
            "working",
            attempt_names(version_id=version_id, job_id=run, attempt=1, formats=WRITTEN),
            inputs=inputs,
        )
    if isinstance(grant, v2_versions.Withdrawal):
        return Left.WITHDRAWN
    try:
        written = write_version_files(
            chunks,
            version_id=version_id,
            job_id=run,
            attempt=1,
            objects=writer.objects,
            grant=grant,
            enrichment=enrichment,
            formats=WRITTEN,
        )
    except ObjectNameTaken:
        if fenced_withdrawal(writer.store, version_id, inputs=inputs) is None:
            raise
        return Left.WITHDRAWN
    return _record(writer, version, written)


def _record(
    writer: NameWriter, version: Version, written: Mapping[FileFormat, RecordedFile]
) -> Left | None:
    """Record `written` on the row, with the canonical Parquet it has, and replace its file
    jobs, while the row's `files` are exactly `version`'s, the ones the run read. A row with any
    other files is left for a rerun. A kept row takes them once they are in the pinned bucket, so
    a version kept since the run read it is copied and its row locked again."""
    version_id = version.version_id
    files: dict[FileFormat, RecordedFile] = {"parquet": version.files["parquet"], **written}
    kept = version.kept_at is not None
    copied = False
    while True:
        if kept and not copied:
            copy_to_pinned(
                writer.store,
                writer.copies,
                version_id=version_id,
                files=written.values(),
                inputs=version.inputs.values(),
            )
            copied = True
        with writer.store.transaction() as tx:
            v2_versions.lock_retention(tx)
            row, withdrawal = v2_versions.lock_version(tx, version_id)
            if withdrawal is not None:
                return Left.WITHDRAWN
            if row is None or _expired(tx, row):
                return Left.EXPIRED
            if row.files != version.files:
                return Left.CHANGED
            kept = row.kept_at is not None
            if copied or not kept:
                v2_versions.replace_files(tx, version_id, files, facts=files_facts(files))
                if kept:
                    log_orphaned_pinned(row, kept=files)
                fail_live_file_jobs(tx, version_id=version_id, problem=FILES_REPLACED)
                insert_file_jobs(tx, dataset=version.dataset_id, version_id=version_id)
                return None


def write_names_command(*, dry_run: bool = False) -> int:
    """Run `write_names` over the runtime store and the two artefact buckets, with the graph, the
    served release and the published origin catalogue the worker reads, and write the
    `datasets_names_written` line. Exits 1 for unreadable settings, no graph release to open
    (`served_release.RELEASE_UNAVAILABLE`) or a run that raised, with one
    `datasets_maintenance_failed` line, and for a version left under a reason outside
    `OUT_OF_SCOPE`."""
    try:
        reads = GraphReadSettings()
        settings = DatasetsSettings.from_env()
    except (DatasetsConfigError, ValidationError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=TASK, error=failure_text(exc))
        return 1
    try:
        with ExitStack() as stack:
            if not bind_served_release(stack, task=TASK):
                return 1
            store = LiveDatasetStore(connections=shared_pool())
            stack.callback(close_shared_pool)
            stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            graph = build_graph_client(
                base_url=settings.graph_base_url,
                token=reads.graph_token,
                un_base_url=settings.un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=settings.un_graph_base_url, timeout=reads.sdmx_timeout_seconds
                ),
                **settings.graph_cache_options(),
            )
            stack.callback(graph.close)
            artifacts = LiveArtifactStore(
                buckets={
                    Tier.working: settings.artifact_bucket_working,
                    Tier.pinned: settings.artifact_bucket_pinned,
                },
                inventory=LiveArtifactInventory(store=store),
            )
            working = artifacts.named_objects(Tier.working)
            run = write_names(
                NameWriter(
                    store=store,
                    reads={
                        Tier.working: working,
                        Tier.pinned: artifacts.named_objects(Tier.pinned),
                    },
                    objects=working,
                    copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
                    enrichment=NamesByServer(EnrichmentLookup(graph)),
                    code_index=get_index(),
                ),
                dry_run=dry_run,
            )
    except Exception as exc:
        logger.exception("writing the names failed")
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task=TASK,
            error=failure_text(exc),
        )
        return 1
    return report_names(run, dry_run=dry_run)


def report_names(run: NamesRun, *, dry_run: bool) -> int:
    """Write the `datasets_names_written` line of `run` and return its exit code."""
    outcome = run.outcome()
    emit(
        "datasets_names_written",
        severity=summary_severity(outcome),
        dry_run=dry_run,
        working=run.working,
        kept=run.kept,
        written=run.written,
        **{reason.value: run.left[reason.value] for reason in Left},
        exit_code=outcome.exit_code,
    )
    return outcome.exit_code
