"""`serve_current` serves the current version of a served definition. Every entry point that
can materialise calls it: the mint, `GET /api/datasets/{id}`, `/options`, the frame refresh,
and the operations worker.

`serve_current` owns the head rule. It reads the subject's head, decides whether the head is
current, and either serves the stored version the head names or materialises, records the
version and the run (`versions.MaterialisationRecord`), and advances the head by
compare-and-set in the run's transaction (`HeadStore.advance_head`). Every head,
version, and operation is keyed on the served definition's `spec_id`, the one
`kinds.spec_id.resolve_served_definition` returns.

A head whose run was keyed on an import (`imported_data`, the release's import key that
`dfo_data_tools.materialise.run.dependencies.run_imported_data` records) rebuilds once the bound graph release
includes another key, inside the recheck window or past it. Otherwise a head is current for
`head_recheck_interval` after it was confirmed, with no read. Past that window, a head whose
`materialised_at` is older than its maximum age rebuilds: `head_max_age`, or
`head_imported_data_max_age_seconds` for a head keyed on the bound release's import.
Otherwise one graph read of the `lastDataRefreshDate` of every source and conversion source the head's
dependency fingerprint names builds the fingerprint a run would record now
(`dfo_data_tools.materialise.run.dependencies.refreshed_dependencies`), and `dependency_changes` compares it with
the head's source by source: a match confirms and serves the head, a difference rebuilds. A
head with no fingerprint rebuilds once. The fingerprint of a `latest` head also has the year
the coverage index elected for each member, and the check elects again from the call's
coverage snapshot over the run's counted observation groups, so the head rebuilds when the index elects
another year. A `latest` head whose fingerprint records no year rebuilds once when the index
elects one for a member, and remains valid when it elects none, as for a member outside the index. A
current head whose version is a frame of one year stored before versions recorded year coverage
(`manifest_models.year_coverage_counted`) rebuilds once too, inside the recheck window or past
it, and the rebuild stores that coverage on the version when it makes the same one
(`version_store.LiveVersionRecordWriter`). The graph serving revision is never compared, since it
moves on every graph restart, and neither is the member family the definition admits, since the
run's bytes depend only on the members it serves. A confirmation stores the family the check
resolved on the head, and each run stores a new result with the confirmation it was stated at and the
basis it was resolved under (`adapter.family_basis`). The family decides no freshness. A head
serve states the head's family only while it was stated at the head's `confirmed_at` under the
serving basis, and states it unknown otherwise, as on a head written before families were
recorded, one an image recording no family moved, or one whose family another basis resolved. The
head's next recheck or run states it afresh. A rebuild states its run's family
(`ServedDefinition.family`), derived renderings included. Both replace the version record's, which
keeps the first mint's. A rebuild materialises the definition (`serve.serve_definition`), sharing
one rebuild per subject in this process (`admission.RebuildFlights`), and breaks a single-place
facet tie on the process's whole-variable breadth (`DefinitionDeps.variable_breadth`).

A call with no rendering (`options` `None`, the `/options` route) loads the head's version
without its artefacts. A rebuild records the version, its canonical frame and statistics, and
advances the head, rendering nothing (`serve.serve_definition`). Once its shared turn has ended,
a call that asks for a rendering answers from the version its rebuild recorded as a head hit
answers (`_minted_rendering`), so a first mint, a re-mint and a mint that lost a concurrent write
render through one path. A head hit whose requested rendering is not linked renders it from the
stored frame (`render.servable_frame_location`) under a separate ledger reservation.
`serve_fresh_head` answers from a current head alone and never renders, so it runs on the read
executor and hands every other call to the work executor. `serve_stored_head`, which the GET uses,
also answers from a head past the recheck window, up to `head_serve_stale_max_age_seconds` since
its last materialisation, and submits the head's check to the worker as an operation
(`operations.head_check`), whose run is `serve_current`. A check that failed for good hands
the GET to the work executor.

Each serve sets the `trigger` and `served_from` labels of the call's `datasets.timings` line, the
`rebuild_reason` label of a rebuild, and starts the counts the clients, the store, the signer and
the ledger wait add to (`dfo_data_tools.platform.telemetry.timings.count`): `sdmx_requests`, `graph_requests`,
`db_transactions`, `sign_blob_calls` and `permit_wait_ms`. `sdmx_requests` counts every SDMX
request sent, hedge duplicates included. A read that hedges also counts `sdmx_hedges`, the
duplicates' share, and `sdmx_hedge_wins`, the duplicates whose 2xx CSV response won
(`SdmxClient`). The reason is the fingerprint members that differed, joined by commas
(`dependency_changes`), `schema` for a head with no readable fingerprint, `imported_data`
for a head keyed on an import the bound release does not include, `max_age`, `no_head`,
`labels_incomplete` for a head whose version's profile labels were not read, at most once per
recheck window (`_labels_repair_due`), `scope_unsettled` for a head minted at the countries with
data because the full list of places could not be read, as often (`_scope_repair_due`), or `unservable` for a current head that cannot answer the
call.

A rebuild whose trigger is not `worker`, which ran on a request thread and won the head, queues
the render ahead from the raw version it materialised for the worker once the head's transaction
has committed,
when an analysis root read a rendering of the dataset within the render-ahead window
(`operations.render_ahead_queue`). A worker run renders ahead itself.
"""

from __future__ import annotations

import functools
import hashlib
import io
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import cast

from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
)
from dfo_apis.datasets.admission.ledger import holding
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.default_enrichment import coverage_roles, resolve_enrichment
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import (
    refuse_stored_mixed_latest_sum,
)
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut
from dfo_apis.datasets.frames.query_options import encode_query_options
from dfo_apis.datasets.render.collapse import (
    member_coverage,
)
from dfo_apis.datasets.render.render_and_store import (
    RenderedDefinition,
    render_and_store,
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import (
    artifact_rendering_keys,
    resolved_rendering_keys,
    servable_frame_location,
    stored_frame_sha256,
)
from dfo_apis.datasets.render.reshape import FrameMode, entity_roles
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps, logger
from dfo_apis.datasets.serving.reads.move_facts_refill import queue_move_facts_refill
from dfo_apis.datasets.serving.reads.persisted_responses import (
    bundle_citations,
    incomplete_artifact,
    refs_from_resolved_stat_vars,
    with_linked_artifacts,
)
from dfo_apis.datasets.serving.reads.stored_reads import (
    PendingDerived,
    StoredFrame,
    StoredRenderPlan,
    load_stored,
    located_frame_charge,
    plan_stored_render,
    read_located_frame,
    record_head_hit_derived,
    refuse_located_frame_past_decode_bound,
    render_folds,
    store_head_hit_derived,
)
from dfo_apis.datasets.versions.manifests.coverage import (
    merged_warnings,
    reshape_warning_models,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    provenance_refs_of,
    source_refs_of,
)
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CitationSource,
    Manifest,
    WarningModel,
)
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    Trigger,
    link_digest,
)
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import InventoryBatch
from dfo_apis.stores.artifacts.store import ArtifactSink, ArtifactStore, StoredArtifact, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.download.bundle import ReproducingCall
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.trace import (
    stated_five_tuples,
)

DEFINITION_ROUTE_LIVE = True
"""Whether the definition retrieval route (`GET /api/datasets/{id}`) is
mounted on this deployment. A bundle's reproducing call is only published
once that route exists to serve it. `datasets_api.doors.definition`
mounts it unconditionally, so this is `True` for every deployment that
composes `datasets_api.app.datasets_surface`."""

type RenderCitations = tuple[dict[str, CitationSource], bool]
"""The sources a render from a stored frame cites by ref, and whether the graph reads behind
them answered (`render_citations`)."""


def render_citations(
    manifest: Manifest,
    *,
    options: MintOptions,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
) -> RenderCitations:
    """The sources a head-hit render of `options` from the stored version `manifest` cites,
    and whether the graph reads behind them answered (`serve.bundle_citations`): a bundle's
    stored citation with its empty fields filled by a live graph read within the request
    deadline, and the stored citation unread for any other rendering. It reads records alone,
    so a render reads it before it takes a ledger reservation, and the holder waits on no
    graph read."""
    return bundle_citations(
        manifest.citation,
        options=options,
        graph=deps.graph,
        deadline=deps.deadline,
        coverage_index=coverage_index,
    )


def rendered_from_frame(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
    frame: StoredFrame,
    plan: StoredRenderPlan,
    artifact_store: ArtifactStore,
    recorded_cut: PartyTotalsCut | None,
    citations: RenderCitations,
    move_facts: bool = True,
) -> tuple[RenderedDefinition, bool]:
    """The rendering `options` names, rendered from the stored frame `frame` of the version
    `manifest` and written to `artifact_store` citing `citations`, read before the frame
    (`render_citations`), and whether its bundle documentation is complete. `_render_frame`
    describes the render."""
    # The callers read no frame of a version its frame does not serve.
    assert plan.frame_mode is not None
    table = frame.frame
    # A collapse's kept code axes render as the decoded codes its mint wrote them as.
    entity_columns = entity_roles(frame_entity_columns(table.columns))
    facets = cast("list[dict[str, object]]", manifest.trace.get("facets", []))
    provenance_refs = provenance_refs_of(facets)
    # `plan_stored_render` refused a trace without `resolved_stat_vars`.
    resolved_stat_vars = cast("list[dict[str, object]]", manifest.trace["resolved_stat_vars"])
    resolved_stat_var_refs = refs_from_resolved_stat_vars(resolved_stat_vars)
    spec_dict: dict[str, object] = {
        "schema_version": manifest.definition.schema_version,
        "spec_id": manifest.definition.spec_id,
        "identity": manifest.definition.identity,
    }
    sources, documentation_complete = citations
    rendered = render_and_store(
        facts_stamp=deps.facts_stamp,
        frame_chunks=lambda: iter((table,)),
        frame_rows=table.table.num_rows,
        options=options,
        spec=spec_dict,
        provenance_refs=provenance_refs,
        citation_refs=source_refs_of(manifest.trace),
        citations=sources,
        reproducing_call=(
            ReproducingCall(
                path=f"/api/datasets/{subject_id}",
                options=encode_query_options(options),
            )
            if DEFINITION_ROUTE_LIVE
            else None
        ),
        content_version=content_version,
        prepared_at=manifest.prepared_at,
        site=deps.settings.site,
        artifact_store=artifact_store,
        entity_columns=entity_columns,
        enrichment=deps.enrichment,
        pivot_max_output_cells=deps.settings.pivot_max_output_cells,
        groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
        code_index=deps.code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        # A pivot reads the stored pivot facts. They check its caps before the scan and let a
        # non-unique refusal name the varying columns.
        output_profile=plan.output_profile,
        deadline=deps.deadline,
        # Only a groupby of a frame it has not collapsed yields a collapse frame to compare
        # with the stored one.
        base_frame_sha256=(
            functools.partial(stored_frame_sha256, lambda: table, recorded=plan.frame_sha256)
            if render_folds(options, plan)
            else None
        ),
        frame_mode=plan.frame_mode,
        recorded_cut=recorded_cut,
        partial_years=plan.partial_years,
        facts_sum_priced=plan.sums_facts,
        stated_five_tuples=stated_five_tuples(resolved_stat_vars),
        version_roles=coverage_roles(manifest.coverage),
        move_facts=move_facts,
        member_coverage=member_coverage(
            lambda: coverage_index,
            identity=manifest.definition.identity,
            code_index=deps.code_index,
        ),
        applied_window=manifest.coverage.window,
    )
    return rendered, documentation_complete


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
    queue_move_facts_refill(
        deps,
        subject_id=pending.subject_id,
        content_version=pending.content_version,
        artifact=link,
        judged=artifact.move_facts_judged,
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


def render_frame_read(
    read: Callable[[], StoredFrame | None],
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    plan: StoredRenderPlan,
    charge: Price,
    revoked_under: Sequence[str] = (),
    recorded_cut: PartyTotalsCut | None = None,
) -> Manifest | None:
    """`head_rendering` of `options` from a stored frame the caller reads with `read`, as the
    files door reads a renewed object (`doors.files`): load the version narrowed to the
    rendering (`load_stored`, under `revoked_under`), which answers when it lists the
    rendering, and otherwise render it from the frame `read` returns under one ledger
    reservation of `charge` and record it after the reservation (`_render_read_frame`, with
    `recorded_cut`), sharing one render with every caller asking the version for it
    (`_rendered_once`). `plan` is the `plan_stored_render` decision the caller made from this
    version. It returns `None` when `read` does not return any frame, the plan's frame does not serve
    the rendering, or the render falls back (`_render_frame`)."""
    manifest = _narrowed_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        options=options,
        revoked_under=revoked_under,
    )
    if _lists_rendering(manifest):
        return manifest
    if plan.frame_mode is None:
        return None
    resolved = resolve_enrichment(options, coverage=manifest.coverage)
    return _rendered_once(
        functools.partial(
            _render_read_frame,
            read,
            charge=charge,
            subject_id=subject_id,
            content_version=content_version,
            options=resolved,
            deps=deps,
            trace_id=trace_id,
            coverage_index=coverage_snapshot.index,
            plan=plan,
            recorded_cut=recorded_cut,
        ),
        manifest=manifest,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        resolved=resolved,
        deps=deps,
        revoked_under=revoked_under,
    )


class _MemorySink(io.BytesIO):
    """An `ArtifactSink` that keeps its bytes (`_HeldInMemory`)."""

    def __init__(self) -> None:
        super().__init__()
        self.stored: StoredArtifact | None = None

    def result(self) -> StoredArtifact:
        if self.stored is None:
            raise RuntimeError("result() is read once the open_put block commits")
        return self.stored


class _HeldInMemory:
    """The write half of an `ArtifactStore` that keeps each object in `objects` by digest, so
    a render written through it stores nothing (`render_unstored`). `render.render_and_store`
    and `render.render_and_store_canonical_frame` write through `open_put` alone."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    @contextmanager
    def open_put(self, *, tier: Tier) -> Generator[ArtifactSink]:
        sink = _MemorySink()
        yield sink
        data = sink.getvalue()
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        self.objects[digest] = data
        sink.stored = StoredArtifact(
            digest=digest,
            tier=tier,
            bucket="",
            object_name=digest,
            size_bytes=len(data),
            deduplicated=False,
        )


@dataclass(frozen=True)
class UnstoredFile:
    """A stored frame `render_unstored` made in memory: its media type, digest and bytes."""

    media_type: str
    digest: str
    data: bytes


@dataclass(frozen=True)
class UnstoredRendering:
    """A rendering `render_unstored` made in memory. `content_version` is the version it
    answers: the derived one (`render.DerivedVersion`) when a groupby collapse or a
    party-totals cut changes the frame, else the version read. `artifact` is the rendering's
    entry and `data` its bytes. `rows` counts the rows of the version it answers. `frame` is
    the derived version's canonical frame, `None` when the rendering answers the version
    read. `warnings` are the warnings its render raised, as a stored rendering's manifest
    adds them (`reshape_warning_models`)."""

    content_version: str
    artifact: ArtifactEntryModel
    data: bytes
    rows: int
    frame: UnstoredFile | None
    warnings: tuple[WarningModel, ...] = ()


@dataclass(frozen=True)
class UnstoredPlan:
    """What `plan_unstored` decided from records: the options with a default enrichment
    resolved, the stored frame the render reads, the render plan, and the ledger bytes the
    render has (`located_frame_charge`), which the verification that makes it reserves."""

    options: MintOptions
    location: StoredArtifactLocation
    plan: StoredRenderPlan
    charge: Price


def plan_unstored(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
) -> UnstoredPlan | None:
    """The records half of an in-memory rendering (`render_unstored`): the version's servable
    stored frame, the render plan of `options` over it and the render's ledger charge, which
    has no move facts' summed read (`StoredRenderPlan.facts_fold` off), with every refusal
    they decide made, before any reservation or frame read. `None` where no
    rendering can be made from records: no servable stored frame, or the version's frame
    does not serve the rendering.

    Raises:
        As `plan_stored_render`, `refuse_located_frame_past_decode_bound` and
        `located_frame_charge`.
    """
    options = resolve_enrichment(options, coverage=manifest.coverage)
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
    # An in-memory rendering is stored nowhere, so no record states its move facts: its price
    # has no summed read, and a verification's total has no facts' fold.
    charge, plan = located_frame_charge(
        location,
        options=options,
        plan=replace(plan, facts_fold=False, facts_groups=None),
        rows=manifest.coverage.rows,
        deps=deps,
    )
    return UnstoredPlan(options=options, location=location, plan=plan, charge=charge)


def render_unstored(
    *,
    subject_id: str,
    content_version: str,
    planned: UnstoredPlan,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
) -> UnstoredRendering | None:
    """The rendering `planned` names of the stored version `manifest`, rendered in memory from
    the stored frame it located as `render_stored_rendering` renders it. `planned` is what
    `plan_unstored` decided from records, taken before the caller's reservation, so this reads
    no record. It stores and records nothing: no artefact, link or derived version. Its reads
    move no object between tiers (`ArtifactStore.get`). The rendering's bytes outlive this
    call, so the caller reserves `planned.charge` until it has read them (`analysis.verify_analysis`), and with a
    ledger and no reservation in the current context it raises `RuntimeError` before it reads
    anything.

    Returns `None` when the stored frame's bytes are gone or corrupt, or a derived version's
    frame renders another version (`_render_frame` falls back to the base frame then).

    Raises:
        RuntimeError: `deps` has a ledger and the context has no reservation of it.
        As `render_stored_rendering`.
    """
    if deps.materialise_ledger is not None and not holding():
        raise RuntimeError("an in-memory rendering was asked outside a ledger reservation")
    options, location, plan = planned.options, planned.location, planned.plan

    def read() -> bytes | None:
        try:
            return deps.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            return None

    held = _HeldInMemory()
    # The render writes through `open_put` alone, which `_HeldInMemory` keeps in memory.
    memory = cast("ArtifactStore", held)
    stored_frame = read_located_frame(location, read=read)
    if stored_frame is None:
        return None
    rendered, _ = rendered_from_frame(
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        coverage_index=coverage_snapshot.index,
        frame=stored_frame,
        plan=plan,
        artifact_store=memory,
        recorded_cut=None,
        # The caller's reservation is active here. Its renderings are unbundled analysis roots,
        # whose citations read no graph.
        citations=render_citations(
            manifest, options=options, deps=deps, coverage_index=coverage_snapshot.index
        ),
        # No link keeps an in-memory rendering's facts.
        move_facts=False,
    )
    derived = rendered.derived
    if derived is None:
        frame = None
    elif plan.frame_mode is not FrameMode.RAW:
        return None
    else:
        record = render_and_store_canonical_frame(
            frame_chunks=derived.frame_chunks(),
            subject_id=subject_id,
            content_version=derived.content_version,
            artifact_store=memory,
        )
        frame = UnstoredFile(
            media_type=record.media_type,
            digest=record.artifact_digest,
            data=held.objects[record.artifact_digest],
        )
    return UnstoredRendering(
        content_version=content_version if derived is None else derived.content_version,
        artifact=rendered.artifact,
        data=held.objects[rendered.artifact.artifact_digest],
        rows=manifest.coverage.rows if derived is None else derived.rows,
        frame=frame,
        warnings=reshape_warning_models(rendered.warnings),
    )


def head_rendering(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    options: MintOptions | None,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    render: bool = True,
    revoked_under: Sequence[str] = (),
    recorded_cut: PartyTotalsCut | None = None,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None = None,
) -> Manifest | None:
    """Load the stored version, narrowed to the rendering `options` names. `options` `None`
    loads the version without its artefacts. `revoked_under` is `load_stored`'s. Options asking
    for the default enrichment resolve against the version this one read returns
    (`resolve_enrichment`).

    A rendering not linked to the version renders from the stored frame when `render`
    (`render_stored_rendering`). Return `None`
    when neither the stored nor that rendering can
    serve the request, or the rendering is missing and `render` is false. The caller then
    re-materialises or hands the call on. `coverage_snapshot` feeds an on-demand bundle's
    documentation read.

    The render takes one ledger reservation. Callers asking one version for one rendering
    share one render (`deps.rebuilds`, keyed by `render_flight_key`): a caller arriving while
    another renders it waits for that render, up to its deadline, then reads the version
    again and answers from the rendering it linked, or renders it itself when that render
    linked none. A caller asking for another rendering, or for none, never waits on it. A
    caller with a ledger reservation renders beside it without waiting on another caller's
    render, since a holder waits on no other holder (`pricing`, rule 3).

    A `recorded_cut` argument is the party-totals cut a derived version's trace records, which
    a render of that version from this, its base version's frame, replays
    (`render.render_and_store`). `on_unreadable` is told of a servable stored frame location
    the render found missing or corrupt (`render_stored_rendering`).

    Raises:
        MintBackpressure: The render this caller waited on still runs at its deadline
            (`admission.RebuildFlights.turn`).
    """
    manifest = _narrowed_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        options=options,
        revoked_under=revoked_under,
    )
    if options is None or _lists_rendering(manifest):
        return manifest
    if not render:
        return None
    resolved = resolve_enrichment(options, coverage=manifest.coverage)
    return _rendered_once(
        functools.partial(
            render_stored_rendering,
            subject_id=subject_id,
            content_version=content_version,
            options=resolved,
            deps=deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            recorded_cut=recorded_cut,
            on_unreadable=on_unreadable,
        ),
        manifest=manifest,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        resolved=resolved,
        deps=deps,
        revoked_under=revoked_under,
    )


def _rendered_once(
    render: Callable[..., Manifest | None],
    *,
    manifest: Manifest,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    resolved: MintOptions,
    deps: DefinitionDeps,
    revoked_under: Sequence[str],
) -> Manifest | None:
    """`render(manifest=...)` of the rendering `options` names, `resolved` with its default
    enrichment resolved, from the stored version `manifest`, which does not list it, shared
    with every caller rendering it in this process (`head_rendering`, `render_frame_read`).
    A caller that waited on another's render reads the version narrowed to the rendering
    again, under `revoked_under`, and answers from it when it lists the rendering. A caller
    with a ledger reservation renders without waiting."""
    if holding():
        return render(manifest=manifest)
    with deps.rebuilds.turn(
        render_flight_key(subject_id, content_version, options=resolved, deps=deps),
        deadline=deps.deadline,
        wait_seconds=deps.settings.materialise_wait_seconds,
    ) as waited:
        if waited:
            manifest = _narrowed_stored(
                subject_id=subject_id,
                content_version=content_version,
                deps=deps,
                options=options,
                revoked_under=revoked_under,
            )
            if _lists_rendering(manifest):
                return manifest
        return render(manifest=manifest)


def render_flight_key(
    subject_id: str, content_version: str, *, options: MintOptions, deps: DefinitionDeps
) -> tuple[str, str, str, tuple[str, ...]]:
    """The key one render of the rendering `options` names, its default enrichment resolved,
    from the stored version `content_version` of `subject_id` shares (`head_rendering`): the
    subject, the version and the keys the rendering is linked under
    (`render.artifact_rendering_keys`). A subject's rebuild is keyed by its id alone, so the
    two never meet."""
    keys = artifact_rendering_keys(
        options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
    )
    return ("render", subject_id, content_version, keys)


def _narrowed_stored(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    options: MintOptions | None,
    revoked_under: Sequence[str],
) -> Manifest:
    """The stored version, its artefacts narrowed to the rendering `options` names, or with no
    artefacts for `options` `None` (`load_stored`, under `revoked_under`). Every stored read
    of a rendering, linked or rendered now, passes here, so a `groupby` sum of a stored
    `latest` frame whose window spans several years refuses before it is served
    (`groupby.refuse_stored_mixed_latest_sum`).

    Raises:
        RollupNotSummableError: `options` sums the statistical variables of such a frame.
    """
    keys = (
        resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        )
        if options is not None
        else None
    )
    manifest = load_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        include_artifacts=options is not None,
        rendering_keys=keys,
        revoked_under=revoked_under,
    )
    if options is not None:
        refuse_stored_mixed_latest_sum(options.groupby, manifest.coverage.window)
    return manifest


def _lists_rendering(manifest: Manifest) -> bool:
    """Whether the narrowed stored version `manifest` lists the rendering it was narrowed to.
    The snapshot loader keeps `series-statistics/1` even when that rendering is absent, so this
    looks for an artefact of another rendering."""
    return any(not is_statistics_rendering(a.rendering) for a in manifest.artifacts)


__all__ = [
    "Trigger",
    "UnstoredFile",
    "UnstoredPlan",
    "UnstoredRendering",
    "head_rendering",
    "plan_unstored",
    "render_citations",
    "render_unstored",
]
