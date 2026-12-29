"""Record versions as v1 recorded them, for the tests of the code that still reads them.

No service path writes these records any more. Unconverted shares, pinned references and the
maintenance commands read the ones production holds, so their tests seed real records here: a
build recorded with its frame, run and head (`record_build`), and a rendering of it linked to
the version or, for a collapse or a party-totals cut, to the version derived from it
(`record_rendering`).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.default_enrichment import resolve_enrichment
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut
from dfo_apis.datasets.frames.query_options import encode_query_options
from dfo_apis.datasets.models.definition import CanonicalDefinition
from dfo_apis.datasets.models.manifest import ArtifactEntryModel, Manifest, WarningModel
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.bundle import linked_under
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
    render_and_store_series_statistics,
)
from dfo_apis.datasets.render.renditions import (
    is_incomplete_rendering,
    resolved_rendering_keys,
    servable_frame_location,
)
from dfo_apis.datasets.render.reporter_counts import FramedReporters
from dfo_apis.datasets.render.reshape import DerivedVersion, FrameMode
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps, serve_deps
from dfo_apis.datasets.serving.reads.frame_rendering import (
    RenderCitations,
    linked_rendering,
    render_citations,
    rendered_from_frame,
)
from dfo_apis.datasets.serving.reads.persisted_responses import (
    incomplete_artifact,
    persisted_response,
    with_linked_artifacts,
)
from dfo_apis.datasets.serving.reads.serve import (
    ServedDefinition,
    derived_statistics_file,
    labelled_profile,
    measured_derived_profile,
    serve_definition,
)
from dfo_apis.datasets.serving.reads.served_definition import (
    rehydrate_stored,
    resolve_served_definition,
)
from dfo_apis.datasets.serving.reads.stored_reads import (
    StoredFrame,
    StoredRenderPlan,
    load_stored,
    located_frame_charge,
    plan_stored_render,
    read_located_frame,
    refuse_located_frame_past_decode_bound,
)
from dfo_apis.datasets.versions.manifests.coverage import (
    collapsed_incomplete_after,
    merged_warnings,
    reshape_warning_models,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    collapsed_head_manifest,
    frame_code_systems,
    record_collapsed_head_version,
    recorded_output_options,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import collapse_describer
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    HeadStore,
    NullHeadWriter,
    Trigger,
    link_digest,
    rendering_stamp,
)
from dfo_apis.datasets.wire.warnings import REPORTER_CODES
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import InventoryBatch
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts, StoredArtifactLocation
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of, source_refs_of
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.candidates import bound_variable_breadth
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.output.profile import MeasuredProfile
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class RecordingDeps(DefinitionDeps):
    """`DefinitionDeps` with the head store a recorded build advances."""

    head_store: HeadStore = dataclasses.field(default_factory=NullHeadWriter)


def record_build(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    trigger: Trigger,
    deps: RecordingDeps,
    trace_id: str | None = None,
    coverage_snapshot: CoverageSnapshot | None = None,
) -> ServedDefinition:
    """Build `stored` over `requests` and record its version, its run under `trigger` and its
    head, rendering nothing."""
    snapshot = coverage_snapshot if coverage_snapshot is not None else deps.coverage.snapshot()
    with bound_variable_breadth(deps.variable_breadth, refuse_unread=True):
        return serve_definition(
            stored=stored,
            requests=requests,
            deps=dataclasses.replace(serve_deps(deps), head_store=deps.head_store),
            trigger=trigger,
            read_at=deps.version_writer.refuse_blocked(stored.spec_id),
            trace_id=trace_id,
            expected_head=deps.head_store.read_head(stored.spec_id),
            coverage_stamp=snapshot.stamp,
            coverage_index=snapshot.index,
        )


def record_rendering(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    deps: DefinitionDeps,
    trace_id: str | None = None,
    recorded_cut: PartyTotalsCut | None = None,
) -> Manifest:
    """The recorded version's response listing the rendering `options` names, rendered from the
    stored frame and linked when the version does not link it."""
    linked = linked_rendering(
        subject_id=subject_id, content_version=content_version, deps=deps, options=options
    )
    if linked is not None:
        return linked
    manifest = load_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        include_artifacts=True,
        rendering_keys=resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        ),
    )
    rendered = render_stored_rendering(
        subject_id=subject_id,
        content_version=content_version,
        options=resolve_enrichment(options, coverage=manifest.coverage),
        manifest=manifest,
        deps=deps,
        trace_id=trace_id,
        coverage_snapshot=deps.coverage.snapshot(),
        recorded_cut=recorded_cut,
    )
    assert rendered is not None, f"{content_version} has no readable stored frame"
    return rendered


def record_definition(
    spec_id: str,
    *,
    definition: CanonicalDefinition,
    options: MintOptions,
    deps: RecordingDeps,
) -> Manifest:
    """Register `definition` as `spec_id`, record a build of its served definition and link the
    rendering `options` names. The links name `spec_id`."""
    deps.registry.register_definition(
        identity_definition=definition.identity,
        schema_version=definition.schema_version,
        supplied_spec_id=spec_id,
    )
    posted = deps.spec_reader.read_definition(spec_id)
    assert posted is not None
    stored = resolve_served_definition(posted, code_index=deps.code_index, registry=deps.registry)
    served = record_build(
        stored, requests=rehydrate_stored(stored, deps=deps), trigger="mint", deps=deps
    )
    manifest = record_rendering(
        subject_id=stored.spec_id,
        content_version=served.content_version,
        options=options,
        deps=deps,
    )
    return linked_under(
        manifest.model_copy(update={"diagnostics": list(served.manifest.diagnostics)}), spec_id
    )


@dataclass(frozen=True)
class PendingDerived:
    """A head-hit derived version (`render.DerivedVersion`) whose canonical frame and statistics
    are stored, with what recording it takes and no frame (`store_head_hit_derived`).
    `manifest` is its response before it is recorded, without the output options its profile's
    labels decide, `artifact` the rendering linked under it, `profile` its measured output
    profile, whose labels the record reads (`record_head_hit_derived`)."""

    manifest: Manifest
    artifact: ArtifactEntryModel
    reshape_warnings: tuple[WarningModel, ...]
    subject_id: str
    schema_version: int
    base_content_version: str
    content_version: str
    profile: MeasuredProfile
    frame_sha256: str
    frame_record: ArtifactRecord
    figures: SeriesFigures
    summed: bool
    adds: bool
    groupby: GroupbyOptions | None
    reporters_summed: bool
    # The key of the overlap policy its reporter verdict was counted under
    # (`reporter_counts.FramedReporters.policy_key`).
    reporter_policy_key: str


def store_head_hit_derived(
    *,
    manifest: Manifest,
    derived: DerivedVersion,
    artifact: ArtifactEntryModel,
    reshape_warnings: tuple[MaterialisationWarning, ...],
    subject_id: str,
    schema_version: int,
    base_content_version: str,
    deps: DefinitionDeps,
    artifact_store: ArtifactStore,
) -> PendingDerived:
    """Store the canonical frame and statistics of a head-hit derived version
    (`render.DerivedVersion`) to `artifact_store`, the render's `deferred` view of the store: a
    groupby collapse, a party-totals cut, or a collapse of the cut, rendered from the base
    version `manifest` describes, measure its output profile, and build its response, which
    takes `artifact`, this render's file, and the base's body (`collapsed_head_manifest`), with
    no output options. It returns what `record_head_hit_derived` records, which has no
    frame, and reads no graph and writes no record, so a render under its reservation
    writes the inventory rows, reads the profile's labels and records after the reservation
    ends.

    The reporter warning describes the derived version: a collapse's verdict on the
    rows it read (`groupby.ReporterCheck`, among `reshape_warnings`) where the rendering
    collapsed, else the count of the derived frame's rows as they stream
    (`reporter_counts.FramedReporters`)."""
    reporters = FramedReporters(deps.code_index)
    derived_frame_record = render_and_store_canonical_frame(
        frame_chunks=reporters.tap(derived.frame_chunks()),
        subject_id=subject_id,
        content_version=derived.content_version,
        artifact_store=artifact_store,
    )
    derived_statistics = derived_statistics_file(
        derived, continuing=continued_series_of_trace(manifest.trace)
    )
    derived_statistics_artifact = render_and_store_series_statistics(
        data=derived_statistics.data,
        subject_id=subject_id,
        content_version=derived.content_version,
        artifact_store=artifact_store,
    )
    reshape_models = reshape_warning_models(reshape_warnings)
    collapsed = [model for model in reshape_models if model.code in REPORTER_CODES]
    verdict = (
        collapsed if collapsed or derived.summed else reshape_warning_models(reporters.warnings())
    )
    derived_manifest = collapsed_head_manifest(
        manifest=manifest,
        derived=derived,
        artifact=artifact,
        statistics_artifact=derived_statistics_artifact,
        series_count=derived_statistics.series_count,
        output_options=None,
        extra_warnings=reshape_models,
        reporter_warnings=verdict,
    )
    return PendingDerived(
        manifest=derived_manifest,
        artifact=artifact,
        reshape_warnings=tuple(reshape_models),
        subject_id=subject_id,
        schema_version=schema_version,
        base_content_version=base_content_version,
        content_version=derived.content_version,
        profile=measured_derived_profile(derived, parties=deps.code_index.parties),
        frame_sha256=derived.frame_sha256,
        frame_record=derived_frame_record,
        figures=derived_statistics.figures,
        summed=derived.summed,
        adds=derived.adds,
        groupby=derived.groupby,
        reporters_summed=derived.reporters_summed,
        reporter_policy_key=reporters.policy_key,
    )


def record_head_hit_derived(
    pending: PendingDerived, *, deps: DefinitionDeps, trace_id: str | None
) -> Manifest:
    """Record and return the head-hit derived version in `pending`
    (`store_head_hit_derived`).

    Read its output profile's labels first (`serve.labelled_profile`), which decide the
    response's output options while the version is not on record. A version already on record
    answers the options its stored profile offers (`recorded_output_options`). A read that
    fails records the profile without them and why, so the call answers and a later write of
    the version replaces it
    (`version_store._refresh_labelled_profile`). Link its artefact under its rendering, which is an incomplete
    one when its graph metadata
    reads failed (`incomplete_artifact`). Recording the same pair again is harmless. When the
    derived version is already on record, return it as a repeat mint does
    (`persisted_response`): its stored body with the artefacts linked for it, so its stored
    warnings stand. An incomplete render gives way to a complete artefact a concurrent call
    linked under the derived version (`with_linked_artifacts`). The base record precedes the
    render, so every writer dates and cites the derived version as the base does, and the
    derived version's `incomplete_after` derives from the base version's stored one
    (`collapsed_incomplete_after`) and takes its build's `built_at`. The derived version's
    description record derives from the base version's in the transaction that records it
    (`version_descriptions.collapse_describer`), whose labels are read from the graph first.
    It reads no frame.
    """
    subject_id = pending.subject_id
    output_profile, labels_incomplete = labelled_profile(
        pending.profile,
        enrichment=deps.enrichment,
        deadline=deps.deadline,
        subject_id=subject_id,
        content_version=pending.content_version,
    )
    capabilities = build_capabilities(
        capability_version=deps.capability_version,
        build=deps.materialiser_build,
        code_index_stamp=deps.code_index.stamp,
        exported_at=current_release().exported_at,
        declarations=deps.code_index.declarations,
        settings=deps.settings,
    )
    manifest = pending.manifest.model_copy(
        update={
            "output_options": derive_output_options(
                output_profile,
                identity=pending.manifest.definition.identity,
                capabilities=capabilities,
                parties=deps.code_index.parties,
                datasets=source_refs_of(pending.manifest.trace),
                code_systems=frame_code_systems(pending.manifest.trace, index=deps.code_index),
            )
        }
    )
    with phase("snapshot_state"):
        base = deps.snapshot_reader.read_version(subject_id, pending.base_content_version)
    created = record_collapsed_head_version(
        manifest=manifest,
        subject_id=subject_id,
        schema_version=pending.schema_version,
        base_content_version=pending.base_content_version,
        output_profile=output_profile,
        frame_sha256=pending.frame_sha256,
        frame_summed=pending.summed,
        code_index_stamp=rendering_stamp(deps.code_index.stamp.content_hash),
        reporter_policy_key=pending.reporter_policy_key,
        incomplete_after=collapsed_incomplete_after(
            None if base is None else base.facts.incomplete_after, pending.figures
        ),
        incomplete_after_built_at=(
            base.facts.incomplete_after_built_at
            if base is not None and isinstance(base.facts, ManifestFacts)
            else None
        ),
        labels_incomplete=labels_incomplete,
        record_only_artifacts=[pending.frame_record],
        version_writer=deps.version_writer,
        trace_id=trace_id,
        describer_for=functools.partial(
            collapse_describer,
            figures=pending.figures,
            code_index=deps.code_index,
            enrichment=deps.enrichment,
            deadline=deps.deadline,
            summed=pending.summed,
            adds=pending.adds,
            groupby=pending.groupby,
            reporters_summed=pending.reporters_summed,
        ),
    )
    if created and not is_incomplete_rendering(pending.artifact.rendering):
        return manifest
    with phase("snapshot_state"):
        state = deps.snapshot_reader.read_version_state(subject_id, pending.content_version)
    if state is None:
        return manifest
    if created:
        return with_linked_artifacts(
            manifest,
            subject_id=subject_id,
            locations=state.locations,
            now=deps.now(),
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            judged=stored_judged(state.version),
        )
    served = manifest.model_copy(
        update={
            "output_options": recorded_output_options(
                state.version,
                served=manifest.output_options,
                capability_version=deps.capability_version,
                materialiser_build=deps.materialiser_build,
                code_index=deps.code_index,
                settings=deps.settings,
            )
        }
    )
    return persisted_response(
        subject_id=subject_id,
        persisted=state.version,
        locations=state.locations,
        served=served,
        reshape_warnings=pending.reshape_warnings,
        now=deps.now(),
        enrichment_digest=deps.code_index.enrichment_digest,
        move_facts_stamp=deps.facts_stamp,
    )


@dataclass(frozen=True)
class _PendingArtifact:
    """A head-hit rendering of the version itself, stored, with what linking it takes and no
    frame (`_render_frame`). `manifest` is the version's response the render read and
    `reshape_warnings` the render's warnings."""

    manifest: Manifest
    artifact: ArtifactEntryModel
    reshape_warnings: tuple[MaterialisationWarning, ...]
    subject_id: str
    content_version: str


def _link_head_hit_artifact(
    pending: _PendingArtifact, *, deps: DefinitionDeps, trace_id: str | None
) -> Manifest:
    """Link the rendering in `pending` under its version and return the version's response
    listing it, its reshape warnings added, beside the artefacts the response listed. The
    response lists the artefact linked under the request's rendering key when a concurrent call
    linked one first (`with_linked_artifacts`). It reads no frame, so a render records it once
    its reservation has ended."""
    artifact, manifest = pending.artifact, pending.manifest
    link = ArtifactRecord(
        artifact_digest=artifact.artifact_digest,
        rendering=artifact.rendering,
        media_type=artifact.media_type,
        enrichment_digest=link_digest(artifact.rendering, stamp=artifact.enrichment_stamp),
        move_facts=artifact.stored_move_facts(),
    )
    deps.version_writer.record_artifact(
        subject_id=pending.subject_id,
        content_version=pending.content_version,
        artifact=link,
        trace_id=trace_id,
    )
    # Keep any stored `series-statistics/1` artefact. This rendering shares its content version.
    rendered_manifest = manifest.model_copy(
        update={
            "artifacts": [artifact],
            "warnings": merged_warnings(
                manifest.warnings, reshape_warning_models(pending.reshape_warnings)
            ),
        }
    )
    linked_manifest = with_linked_artifacts(
        rendered_manifest,
        subject_id=pending.subject_id,
        locations=deps.snapshot_reader.read_artifact_locations(
            pending.subject_id, pending.content_version
        ),
        now=deps.now(),
        enrichment_digest=deps.code_index.enrichment_digest,
        move_facts_stamp=deps.facts_stamp,
    )
    return linked_manifest.model_copy(
        update={"artifacts": [*linked_manifest.artifacts, *manifest.artifacts]}
    )


def _render_frame(
    read: Callable[[], StoredFrame | None],
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
    plan: StoredRenderPlan,
    citations: RenderCitations,
    artifact_store: ArtifactStore,
    recorded_cut: PartyTotalsCut | None = None,
) -> _PendingArtifact | PendingDerived | None:
    """Render a missing request format on a head hit from the stored frame `read` returns, and
    store it to `artifact_store`, the caller's `deferred` view of the store, returning what
    recording it takes, which has no frame, or `None` when `read` returns none. The caller
    has a ledger reservation from before the read to after this returns, read `citations`
    before it (`render_citations`), and writes the inventory rows the stores owe and records
    the rendering once the reservation has ended (`_link_head_hit_artifact`,
    `record_head_hit_derived`). The frame is bound here alone, so it is freed when this
    returns.

    Use the same provenance, definition, resolved-member population, and `ReproducingCall` as
    fresh rendering. The full population keeps `groupby` completeness checks consistent,
    including zero-row members. `plan` is what `plan_stored_render` read from the stored
    version: a pivot reads its stored output profile, a groupby compares its collapse with the
    recorded frame hash, and its frame mode says how the render reads `frame`. `recorded_cut`
    is the party-totals cut a derived version rendered from this base frame replays
    (`render.render_and_store`).

    When groupby or a party-totals cut changes the frame (`render.DerivedVersion`), store the
    derived version's frame and statistics (`store_head_hit_derived`). A derived version's
    frame (`StoredRenderPlan.frame_mode` other than `RAW`) renders under the version itself. A
    render of it that gives another version records nothing and returns `None`, so the caller
    falls back to the base frame. That happens when the code index changed since the mint, and
    recording it would let a version derived from a derived one escape its raw version's
    revocation. A groupby that leaves the frame unchanged is the base version, whatever frame
    grammar minted its token (`render_and_store`), and its artefact, as every other one, is
    linked under the base version. A party-totals cut is cut from the stored frame, a frame1
    document's included. Render errors propagate to the shared classifier.

    A bundle cites the stored citation with its empty fields filled by a live read
    (`render_citations`). A render whose graph metadata reads failed is linked as incomplete
    (`incomplete_artifact`).
    """
    # The callers read no frame of a version its frame does not serve.
    assert plan.frame_mode is not None
    frame = read()
    if frame is None:
        return None
    rendered, documentation_complete = rendered_from_frame(
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        coverage_index=coverage_index,
        frame=frame,
        plan=plan,
        artifact_store=artifact_store,
        recorded_cut=recorded_cut,
        citations=citations,
    )
    artifact, reshape_warnings, derived = (
        rendered.artifact,
        rendered.warnings,
        rendered.derived,
    )
    if derived is not None and plan.frame_mode is not FrameMode.RAW:
        logger.warning(
            "stored frame render gave another version; falling back to the base frame "
            "subject_id=%s content_version=%s derived_content_version=%s rendering=%s",
            subject_id,
            content_version,
            derived.content_version,
            encode_query_options(options),
        )
        return None
    rendered_content_version = derived.content_version if derived is not None else content_version
    if not (documentation_complete and rendered.labels_complete):
        artifact = incomplete_artifact(
            artifact,
            subject_id=subject_id,
            content_version=rendered_content_version,
            refs=provenance_refs_of(
                cast("list[dict[str, object]]", manifest.trace.get("facets", []))
            ),
            documentation_complete=documentation_complete,
            labels_complete=rendered.labels_complete,
        )
    if derived is not None:
        return store_head_hit_derived(
            manifest=manifest,
            derived=derived,
            artifact=artifact,
            reshape_warnings=reshape_warnings,
            subject_id=subject_id,
            schema_version=manifest.definition.schema_version,
            base_content_version=content_version,
            deps=deps,
            artifact_store=artifact_store,
        )
    return _PendingArtifact(
        manifest=manifest,
        artifact=artifact,
        reshape_warnings=tuple(reshape_warnings),
        subject_id=subject_id,
        content_version=content_version,
    )


def _located_read(
    location: StoredArtifactLocation,
    *,
    deps: DefinitionDeps,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None,
) -> Callable[[], StoredFrame | None]:
    """A read of the stored frame at `location`, one of the version's links
    (`read_located_frame`), returning `None` for missing or corrupt frame bytes, which
    `on_unreadable` is told of with `location`."""

    def read() -> bytes | None:
        try:
            return deps.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            if on_unreadable is not None:
                on_unreadable(location)
            return None

    return functools.partial(read_located_frame, location, read=read)


def _render_read_frame(
    read: Callable[[], StoredFrame | None],
    *,
    charge: Price,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_index: CoverageIndex,
    plan: StoredRenderPlan,
    recorded_cut: PartyTotalsCut | None,
) -> Manifest | None:
    """Render `options` of the version `manifest` describes from the frame `read` returns, and
    record the rendering, or return `None` when `read` returns none or the render falls back
    (`_render_frame`). A bundle's citations are read first (`render_citations`). One ledger
    reservation of `charge` covers work from the read to the end of the render's store writes, and
    only `_render_frame` binds the frame, so it is freed before the reservation is given
    back. The render stores through a `deferred` view of the artefact store, so its writes
    read no inventory for new bytes. Once the reservation has ended, the inventory rows its
    stores owe are written in their transaction (`_record_render_inventory`) and the
    rendering is recorded, a derived version with its profile's labels
    (`_link_head_hit_artifact`, `record_head_hit_derived`), so the holder waits on no graph
    read but the render's label reads and on no record write. A full ledger raises
    retryable `MintBackpressure` (503) once the wait runs out or once a swap replaced the
    request's bound release (`bounded_materialise_slot`)."""
    cited = render_citations(manifest, options=options, deps=deps, coverage_index=coverage_index)
    batch = InventoryBatch()
    with bounded_materialise_slot(
        deps.materialise_ledger,
        charge=charge,
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    ):
        rendered = _render_frame(
            read,
            subject_id=subject_id,
            content_version=content_version,
            options=options,
            manifest=manifest,
            deps=deps,
            coverage_index=coverage_index,
            plan=plan,
            citations=cited,
            artifact_store=deps.artifact_store.deferred(batch),
            recorded_cut=recorded_cut,
        )
    _record_render_inventory(
        batch,
        subject_id=subject_id,
        content_version=content_version if rendered is None else rendered.content_version,
        deps=deps,
    )
    if isinstance(rendered, PendingDerived):
        return record_head_hit_derived(rendered, deps=deps, trace_id=trace_id)
    if isinstance(rendered, _PendingArtifact):
        return _link_head_hit_artifact(rendered, deps=deps, trace_id=trace_id)
    return None


def _record_render_inventory(
    batch: InventoryBatch, *, subject_id: str, content_version: str, deps: DefinitionDeps
) -> None:
    """Write the inventory rows a render's stores owe (`batch`) in their transaction
    (`VersionRecordWriter.write_inventory`), for the version `subject_id` and
    `content_version` name, before anything links them. A render that fell back after storing
    its file still writes them, so its object is inventoried and linked by no version, which
    the reconciliation sweep counts as neither orphaned nor missing."""
    entries = batch.entries
    if not entries:
        return
    with phase("record"):
        deps.version_writer.write_inventory(
            entries, subject_id=subject_id, content_version=content_version
        )


def render_stored_rendering(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    recorded_cut: PartyTotalsCut | None = None,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None = None,
) -> Manifest | None:
    """Render a missing request format from the version's servable stored frame
    (`servable_frame_location`) under one ledger reservation, priced by the frame's recorded
    rows (`located_frame_charge`), and record it after the reservation (`_render_read_frame`,
    with `recorded_cut`). Return `None` for a missing frame location or missing or corrupt
    frame bytes, telling `on_unreadable` of the location whose bytes are missing or corrupt.

    Once a servable frame location exists, and before the reservation and the frame read,
    `plan_stored_render` makes every refusal the stored version determines, and
    `refuse_located_frame_past_decode_bound` refuses a frame1 document past the decode bound on
    its recorded size. A version with no servable frame returns `None` before any plan, so its
    caller rebuilds as it would without the stored record's refusals. Whether a servable
    location's bytes are still in the store is known only by fetching them, so a refusal the
    plan makes also answers a version whose location row is servable and whose object is gone,
    which `datasets-maintenance sweep` reports as a missing object. A plan whose version's
    frame does not serve it (`StoredRenderPlan.frame_mode` `None`) returns `None` before the
    reservation and the frame read.
    """
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    location = servable_frame_location(locations, now=deps.now())
    if location is None:
        return None
    plan = plan_stored_render(
        manifest,
        options=options,
        subject_id=subject_id,
        content_version=content_version,
        read_version=functools.partial(
            deps.snapshot_reader.read_version, subject_id, content_version
        ),
        read_locations=lambda: locations,
        deps=deps,
    )
    if plan.frame_mode is None:
        return None
    refuse_located_frame_past_decode_bound(location, deps=deps)
    charge, plan = located_frame_charge(
        location, options=options, plan=plan, rows=manifest.coverage.rows, deps=deps
    )
    # The frame loads whole, so the load and the render share the ledger that bounds a
    # mint's materialisation.
    return _render_read_frame(
        _located_read(location, deps=deps, on_unreadable=on_unreadable),
        charge=charge,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        trace_id=trace_id,
        coverage_index=coverage_snapshot.index,
        plan=plan,
        recorded_cut=recorded_cut,
    )
