"""Render a stored version's frame in memory, for a verification that writes nothing.

`linked_rendering` answers the rendering a version already links. `plan_unstored` decides from
records what rendering any other takes, and `render_unstored` makes it from the version's stored
frame. Neither stores an artefact, a link or a derived version.
"""

from __future__ import annotations

import functools
import hashlib
import io
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import cast

from dfo_apis.datasets.admission.ledger import holding
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.default_enrichment import coverage_roles, resolve_enrichment
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import (
    refuse_stored_mixed_latest_sum,
)
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut
from dfo_apis.datasets.frames.query_options import encode_query_options
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    CitationSource,
    Manifest,
    WarningModel,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.collapse import (
    member_coverage,
)
from dfo_apis.datasets.render.render_and_store import (
    RenderedDefinition,
    render_and_store,
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import (
    resolved_rendering_keys,
    servable_frame_location,
    stored_frame_sha256,
)
from dfo_apis.datasets.render.reshape import FrameMode, entity_roles
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.persisted_responses import (
    bundle_citations,
    refs_from_resolved_stat_vars,
)
from dfo_apis.datasets.serving.reads.stored_reads import (
    StoredFrame,
    StoredRenderPlan,
    load_stored,
    located_frame_charge,
    plan_stored_render,
    read_located_frame,
    refuse_located_frame_past_decode_bound,
    render_folds,
)
from dfo_apis.datasets.versions.manifests.coverage import (
    reshape_warning_models,
)
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactSink, ArtifactStore, StoredArtifact, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
)
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of, source_refs_of
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.download.bundle import ReproducingCall
from dfo_data_tools.materialise.output.formats import frame_entity_columns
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


def linked_rendering(
    *, subject_id: str, content_version: str, deps: DefinitionDeps, options: MintOptions
) -> Manifest | None:
    """The stored version, narrowed to the rendering `options` names, or `None` when the version
    does not link that rendering. It renders nothing. Options asking for the default enrichment
    resolve against the version this one read returns. A `groupby` sum of a stored `latest` frame
    whose window spans several years refuses before it is served.

    Raises:
        RollupNotSummableError: `options` sums the statistical variables of such a frame
            (`groupby.refuse_stored_mixed_latest_sum`).
    """
    manifest = load_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        include_artifacts=True,
        rendering_keys=resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        ),
    )
    refuse_stored_mixed_latest_sum(options.groupby, manifest.coverage.window)
    # The loader lists the statistics even when the version links no such rendering.
    if all(is_statistics_rendering(a.rendering) for a in manifest.artifacts):
        return None
    return manifest


__all__ = [
    "UnstoredFile",
    "UnstoredPlan",
    "UnstoredRendering",
    "linked_rendering",
    "plan_unstored",
    "render_citations",
    "render_unstored",
]
