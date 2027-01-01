"""Render a stored version's frame in memory, for a verification that writes nothing."""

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
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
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
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.vocabulary.trace import (
    stated_five_tuples,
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
) -> RenderedDefinition:
    """Render `options` from the stored frame and write it to `artifact_store`."""
    assert plan.frame_mode is not None
    table = frame.frame
    entity_columns = entity_roles(frame_entity_columns(table.columns))
    facets = cast("list[dict[str, object]]", manifest.trace.get("facets", []))
    provenance_refs = provenance_refs_of(facets)
    resolved_stat_vars = cast("list[dict[str, object]]", manifest.trace["resolved_stat_vars"])
    resolved_stat_var_refs = refs_from_resolved_stat_vars(resolved_stat_vars)
    spec_dict: dict[str, object] = {
        "schema_version": manifest.definition.schema_version,
        "spec_id": manifest.definition.spec_id,
        "identity": manifest.definition.identity,
    }
    return render_and_store(
        facts_stamp=deps.facts_stamp,
        frame_chunks=lambda: iter((table,)),
        frame_rows=table.table.num_rows,
        options=options,
        spec=spec_dict,
        provenance_refs=provenance_refs,
        citation_refs=source_refs_of(manifest.trace),
        citations=manifest.citation.sources_by_ref(),
        content_version=content_version,
        site=deps.settings.site,
        artifact_store=artifact_store,
        entity_columns=entity_columns,
        enrichment=deps.enrichment,
        pivot_max_output_cells=deps.settings.pivot_max_output_cells,
        groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
        code_index=deps.code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        # The stored pivot facts check the caps before the scan and let a non-unique refusal name
        # the varying columns.
        output_profile=plan.output_profile,
        deadline=deps.deadline,
        base_frame_sha256=(
            functools.partial(stored_frame_sha256, lambda: table, recorded=plan.frame_sha256)
            if render_folds(options, plan)
            else None
        ),
        frame_mode=plan.frame_mode,
        partial_years=plan.partial_years,
        facts_sum_priced=plan.sums_facts,
        stated_five_tuples=stated_five_tuples(resolved_stat_vars),
        version_roles=coverage_roles(manifest.coverage),
        move_facts=False,
        member_coverage=member_coverage(
            lambda: coverage_index,
            identity=manifest.definition.identity,
            code_index=deps.code_index,
        ),
        applied_window=manifest.coverage.window,
    )


class _MemorySink(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.stored: StoredArtifact | None = None

    def result(self) -> StoredArtifact:
        if self.stored is None:
            raise RuntimeError("result() is read once the open_put block commits")
        return self.stored


class _HeldInMemory:
    """The write half of an `ArtifactStore` kept in memory. Renders write through `open_put` alone."""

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
    media_type: str
    digest: str
    data: bytes


@dataclass(frozen=True)
class UnstoredRendering:
    """A rendering made in memory. `content_version` differs from the version read when the render
    changes the frame, and `frame` is then the derived canonical frame.
    """

    content_version: str
    artifact: ArtifactEntryModel
    data: bytes
    rows: int
    frame: UnstoredFile | None
    warnings: tuple[WarningModel, ...] = ()


@dataclass(frozen=True)
class UnstoredPlan:
    """What `plan_unstored` decided from records. `charge` is what the caller reserves."""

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
    """The plan and ledger charge of an in-memory rendering, with every refusal made before any
    reservation or frame read. `None` where none can be made from records.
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
    """Render `planned` in memory, storing and recording nothing.

    The caller must already hold a reservation of `planned.charge`, and keep it until it has read
    the bytes. Returns `None` when the stored frame is gone or corrupt.

    Raises:
        RuntimeError: `deps` has a ledger and the context has no reservation of it.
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
    memory = cast("ArtifactStore", held)
    stored_frame = read_located_frame(location, read=read)
    if stored_frame is None:
        return None
    rendered = rendered_from_frame(
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        coverage_index=coverage_snapshot.index,
        frame=stored_frame,
        plan=plan,
        artifact_store=memory,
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
    """The stored version narrowed to the rendering `options` names, `None` when it does not link
    it. Nothing is rendered.

    Raises:
        RollupNotSummableError: a `groupby` sum of a stored `latest` frame spanning years.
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
    if all(is_statistics_rendering(a.rendering) for a in manifest.artifacts):
        return None
    return manifest


__all__ = [
    "UnstoredFile",
    "UnstoredPlan",
    "UnstoredRendering",
    "linked_rendering",
    "plan_unstored",
    "render_unstored",
]
