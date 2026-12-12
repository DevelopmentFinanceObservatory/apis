from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, cast

from dfo_apis.datasets.frames.frame_name import complete_rendering
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.render.bundle import stored_artifact_entry
from dfo_apis.datasets.render.renditions import incomplete_rendering
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.operations.store import NullOperationStore, OperationStore
from dfo_apis.datasets.serving.operations.task_client import NullTaskClient, TaskClient
from dfo_apis.datasets.versions.manifests.manifest import healed_citation, persisted_manifest
from dfo_apis.datasets.versions.storage.version_store import current_rendering_keys
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CitationModel,
    CitationSource,
    FactsKey,
    Manifest,
    WarningModel,
)
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.records.versions import (
    HeadFence,
    HeadStore,
    NullHeadWriter,
    NullVersionRecordWriter,
    VersionRecordWriter,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
    select_servable_locations,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader

if TYPE_CHECKING:
    from dfo_apis.datasets.admission.ledger import ByteLedger


logger = logging.getLogger(__name__)


# Logs every canonical frame store failure once, with `spec_id` and `content_version`, whether it
# fails the serve alone or beside another write's failure. The value is the name the alert matches.
CANONICAL_FRAME_STORE_FAILED_MARKER = "frame1_store_failed"


# Logs an artefact linked as incomplete because a graph metadata read failed, with the subject,
# `content_version` and cited refs. The next render of that version reads again and links a
# complete artefact beside it on success.
BUNDLE_LINKED_INCOMPLETE_MARKER = "bundle_linked_incomplete"


# Logs an output profile recorded without its labels because their graph read failed, with the
# subject, `content_version` and the reason (`LabelsIncomplete`). The next write of that version
# whose read succeeds replaces the profile (`version_store._refresh_labelled_profile`).
PROFILE_LABELS_INCOMPLETE_MARKER = "profile_labels_incomplete"


_RAW_FETCH_GUARD_MARGIN = 1.5
"""The 1.5 margin covers rows added between the exact coverage snapshot and live SDMX fetch.
Coverage is exact for covered StatVars and overestimates `latest` windows or `ContainedIn`-bounded
roles. Admission runs before fetch. The 50% mid-fetch backstop targets genuine response growth.
"""


class WorkDeadlinePassed(RuntimeError):
    """The run's work deadline passed before a write could start. It is unclassified, so the
    worker takes its transient path."""


def raw_fetch_guard(estimate: Estimate, *, floor: int) -> int:
    """Returns `max(floor, ceil(estimate.rows * _RAW_FETCH_GUARD_MARGIN))` for the materialiser's
    mid-fetch row guard and post-fetch ceiling. `floor` covers uncovered requests and calls lacking
    an estimate. A zero estimate can mean missing coverage or a covered request with no data.
    Definition option rerenders use the floor: `refuse_inline_over_ceiling` admits only an estimate
    at or below it."""
    return max(floor, math.ceil(estimate.rows * _RAW_FETCH_GUARD_MARGIN))


def refs_from_resolved_stat_vars(entries: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    """Extracts refs from live or stored `resolved_stat_vars` trace entries. Both materialised and
    stored-rendering paths use this function."""
    return tuple(cast(str, entry["ref"]) for entry in entries)


@dataclass(frozen=True)
class ServeDeps:
    sdmx: SdmxClient
    graph: GraphReader
    artifact_store: ArtifactStore
    materialiser_build: str
    capability_version: str
    # Default mid-fetch row guard. `raw_fetch_guard` scales it to each coverage estimate.
    ceiling: int
    member_concurrency: int
    enrichment: EnrichmentLookup
    # The code index this request reads, used by rendering and manifest assembly.
    code_index: CodeIndex
    # One process-wide rate-table cache shared by materialisations.
    rate_cache: RateTableCache
    version_writer: VersionRecordWriter = field(default_factory=NullVersionRecordWriter)
    # Reads the version record `version_writer` persists, when the caller's head names the
    # result's version, so a re-mint describes from the stored record (`_persisted_state`).
    # `None` reads nothing.
    snapshot_reader: SnapshotReader | None = None
    # Records each run and advances the head to it. Callers read the head before materialising.
    # The default writer reads nothing and treats writes as no-ops.
    head_store: HeadStore = field(default_factory=NullHeadWriter)
    # Bounds the bytes frames have at once across every door sharing the ledger. A serve reserves
    # one reservation of the build charge for its frame's whole life. `None` disables the bound.
    materialise_ledger: ByteLedger | None = None
    # Absolute monotonic deadline for the ledger wait, SDMX fetches, and every graph read: the
    # citation read, the documentation read, and the code label read. `None` means no deadline.
    deadline: float | None = None
    # Absolute monotonic deadline of a whole worker run, checked before the canonical frame write
    # and before the version record. `None` checks nothing.
    work_deadline: float | None = None
    # A worker run's operation claim, checked in the head advance's transaction
    # (`HeadWriter.advance_head`). `None` fences nothing.
    head_fence: HeadFence | None = None
    # Supplies queue-wait and pivot-cell caps plus capability limits embedded in manifests. The
    # application passes it explicitly. The default serves direct construction.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
    # Where a render that left a file's move facts unread queues their refill
    # (`operations.move_facts_refill`). The defaults queue nothing.
    operation_store: OperationStore = field(default_factory=NullOperationStore)
    task_client: TaskClient = field(default_factory=NullTaskClient)


def _persisted_state(
    snapshot_reader: SnapshotReader | None,
    *,
    subject_id: str,
    content_version: str,
    head_content_version: str | None,
) -> VersionState | None:
    """The stored version and its linked locations when the head names `content_version`, so
    the version is on record, else `None` with no read.

    A version on record that the head does not name, such as one a concurrent first mint recently
    recorded, is found by the write transaction instead (`VersionRecordWriter.write_version`).
    """
    if snapshot_reader is None or content_version != head_content_version:
        return None
    with phase("snapshot_read"):
        return snapshot_reader.read_version_state(subject_id, content_version)


def persisted_response(
    *,
    subject_id: str,
    persisted: StoredVersion,
    locations: Sequence[StoredArtifactLocation],
    served: Manifest,
    reshape_warnings: Sequence[WarningModel],
    now: datetime,
    enrichment_digest: str | None,
    move_facts_stamp: str | None = None,
) -> Manifest:
    """What a write returns when its version record already existed: the stored version.

    The response then equals a snapshot read of that version (`persisted_manifest`).
    `persisted` is the stored record and `locations` the locations linked to it, read after
    this write's links.

    The record stays as stored. The write still links this call's artefacts, each
    under its `rendering_key`. An existing key keeps its artefact while that one is
    servable, and the response lists whichever the store links (`with_linked_artifacts`).
    `enrichment_digest` and `move_facts_stamp` are `with_linked_artifacts`'s.
    """
    return with_linked_artifacts(
        persisted_manifest(stored=persisted, served=served, reshape_warnings=reshape_warnings),
        subject_id=subject_id,
        locations=locations,
        now=now,
        enrichment_digest=enrichment_digest,
        move_facts_stamp=move_facts_stamp,
        judged=stored_judged(persisted),
    )


def with_linked_artifacts(
    manifest: Manifest,
    *,
    subject_id: str,
    locations: Sequence[StoredArtifactLocation],
    now: datetime,
    enrichment_digest: str | None,
    move_facts_stamp: str | None = None,
    judged: str | None = None,
) -> Manifest:
    """`manifest` with each artefact replaced by the one linked under its rendering key in
    `locations`, the version's linked locations, when that one is servable
    (`select_servable_locations`), listed as a snapshot read lists it. An artefact whose key
    has no servable link stays as this call rendered it. An incomplete artefact
    (`incomplete_artifact`) gives way to a servable artefact linked under its complete
    rendering, and otherwise to the one linked under the version being served.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). A file
    with party-kind cells is looked up under the keys it salts
    (`version_store.current_rendering_keys`), so one linked under an older digest is not
    listed: this call's render of it, linked under the current one, is. Each listed file
    includes the digest as its `enrichment_stamp` when it contains party-kind cells read under it
    (`render.stored_artifact_entry`), as this call's render does. With no digest the keys are
    unsalted and no file includes a stamp.

    A linked artefact stays linked while it is servable, so every mint, re-mint and head hit of
    a version lists the same bytes under one key, whatever this call's render read from the
    graph; once it is not, the next linked render replaces it (`version_store`). Every write
    renders from the stored record, so a linked artefact includes the record's `prepared_at` and
    citation whichever writer linked it. A linked artefact includes the move facts stored for its
    bytes under `move_facts_stamp`, the serving code index's (`move_facts.facts_stamp`), and
    the judged digest this call's render read under, else `judged`, the version's
    (`move_facts.stored_judged`), or this call's when none is stored under that key and it
    has the bytes this call rendered.
    """
    if not manifest.artifacts:
        return manifest
    servable = {
        location.rendering_key: location
        for location in select_servable_locations(locations, now=now)
    }
    artifacts: list[ArtifactEntryModel] = []
    for artifact in manifest.artifacts:
        location = next(
            (
                servable[key]
                for rendering in (complete_rendering(artifact.rendering), artifact.rendering)
                for key in current_rendering_keys(rendering, enrichment_digest)
                if key in servable
            ),
            None,
        )
        if location is None:
            artifacts.append(artifact)
            continue
        read_under = artifact.move_facts_judged or judged
        linked = stored_artifact_entry(
            location,
            subject_id=subject_id,
            content_version=manifest.content_version,
            enrichment_digest=enrichment_digest,
            facts_key=(
                FactsKey(stamp=move_facts_stamp, judged=read_under)
                if move_facts_stamp is not None and read_under is not None
                else None
            ),
        )
        if (
            linked.move_facts_stamp is None
            and artifact.move_facts_stamp is not None
            and linked.artifact_digest == artifact.artifact_digest
        ):
            # The same bytes have the same frame, whose facts this call read.
            linked = linked.model_copy(
                update={
                    "move_facts": artifact.move_facts,
                    "move_facts_stamp": artifact.move_facts_stamp,
                    "move_facts_judged": artifact.move_facts_judged,
                }
            )
        artifacts.append(linked)
    return manifest.model_copy(update={"artifacts": artifacts})


def bundle_citations(
    citation: CitationModel,
    *,
    options: MintOptions,
    graph: GraphReader,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> tuple[dict[str, CitationSource], bool]:
    """The sources a render of `options` from the recorded version whose citation is `citation`
    cites by ref, and whether the graph reads behind them answered.

    Only a bundle includes documentation and licences. Its sources come from `healed_citation`,
    which fills the stored citation's empty fields with a read within `deadline`. Any other
    rendering cites the stored citation as it is.
    """
    if not options.bundle:
        return citation.sources_by_ref(), True
    healed, complete = healed_citation(
        citation,
        graph=graph,
        deadline=deadline,
        coverage_index=coverage_index,
    )
    return healed.sources_by_ref(), complete


def incomplete_artifact(
    artifact: ArtifactEntryModel,
    *,
    subject_id: str,
    content_version: str,
    refs: Sequence[str],
    documentation_complete: bool,
    labels_complete: bool,
) -> ArtifactEntryModel:
    """`artifact`, rendered with a failed graph metadata read, under its incomplete rendering
    (`render.incomplete_rendering`), with a `BUNDLE_LINKED_INCOMPLETE_MARKER` warning logged.

    The caller links it under that rendering, so the download link the response lists
    resolves and the digest can be pinned. No request's rendering key matches it, so the next
    render of the version reads the graph again and links a complete artefact beside it.
    """
    logger.warning(
        "%s subject_id=%s content_version=%s refs=%s documentation_read_complete=%s "
        "label_read_complete=%s",
        BUNDLE_LINKED_INCOMPLETE_MARKER,
        subject_id,
        content_version,
        list(refs),
        documentation_complete,
        labels_complete,
    )
    return artifact.model_copy(update={"rendering": incomplete_rendering(artifact.rendering)})
