from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import cast

from dfo_frame_grammar import Frame

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import (
    identity_role_keys,
    refuse_excel_over_stored_rows,
    xlsx_splits_totals,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.groupby import (
    SUMMED_READ_BY,
    recorded_fold_groups,
    recorded_stat_var_bound,
)
from dfo_apis.datasets.frames.move_facts import served_partial_years, stored_judged
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.models.manifest import ArtifactEntryModel, Manifest, WarningModel
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.recorded_rendering import serving_frames
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
    render_and_store_series_statistics,
    states_move_facts,
)
from dfo_apis.datasets.render.renditions import (
    is_incomplete_rendering,
    refuse_frame1_past_decode_bound,
)
from dfo_apis.datasets.render.reporter_counts import FramedReporters
from dfo_apis.datasets.render.reshape import DerivedVersion, FrameMode
from dfo_apis.datasets.render.streaming import refuse_pivot_over_stored_caps
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
    StoredTraceMissingResolvedStatVars,
)
from dfo_apis.datasets.serving.reads.move_facts_refill import queue_move_facts_refill
from dfo_apis.datasets.serving.reads.persisted_responses import (
    persisted_response,
    refs_from_resolved_stat_vars,
    with_linked_artifacts,
)
from dfo_apis.datasets.serving.reads.serve import (
    derived_statistics_file,
    labelled_profile,
    measured_derived_profile,
)
from dfo_apis.datasets.serving.reads.snapshots import read_snapshot_currency, read_snapshot_manifest
from dfo_apis.datasets.store_errors import read_stored_frame
from dfo_apis.datasets.versions.manifests.coverage import (
    collapsed_incomplete_after,
    reshape_warning_models,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    collapsed_head_manifest,
    frame_code_systems,
    record_collapsed_head_version,
    recorded_output_options,
    stored_manifest_facts,
    stored_output_profile,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import collapse_describer
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, link_digest, rendering_stamp
from dfo_apis.datasets.wire.warnings import REPORTER_CODES
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation, StoredVersion
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.output.profile import MeasuredProfile, OutputProfile
from dfo_data_tools.materialise.output.projection import totals_axes
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace

__all__ = [
    "StoredRenderPlan",
    "facts_fold_groups",
    "load_stored",
    "plan_stored_render",
]


def load_stored(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    include_artifacts: bool,
    rendering_keys: Callable[[Manifest], tuple[str, ...]] | None = None,
    revoked_under: Sequence[str] = (),
) -> Manifest:
    """Load a stored version of the served definition through the snapshot loaders.

    The caller has read the definition, so the loaders read no registry row. Both check the
    version and its revocation through `read_servable_version`, in one transaction, under
    `subject_id` and every id in `revoked_under`: a request naming the served id honours
    revocations under it, and a request naming a posted id passes that id, so it honours
    both.
    `include_artifacts=True` uses `read_snapshot_manifest`, which lists servable artefacts under
    their download links and refuses an expired version. Optional `rendering_keys` narrow
    artefacts to the requested rendering. `False` uses `read_snapshot_currency`, which does not return any
    artefacts. A fresh head relies on this as its only existence check. Both time under
    `snapshot_state`.

    Its artefacts have the party-kind files linked under the code index's digest only, each
    including it as `enrichment_stamp` (`read_snapshot_manifest`).
    """
    with phase("snapshot_state"):
        if not include_artifacts:
            return read_snapshot_currency(
                id=subject_id,
                content_version=content_version,
                spec_reader=None,
                snapshot_reader=deps.snapshot_reader,
                now=deps.now,
                settings=deps.settings,
                code_index=deps.code_index,
                revoked_under=revoked_under,
            )
        return read_snapshot_manifest(
            id=subject_id,
            content_version=content_version,
            spec_reader=None,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now,
            settings=deps.settings,
            rendering_keys=rendering_keys,
            revoked_under=revoked_under,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            code_index=deps.code_index,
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
    queue_move_facts_refill(
        deps,
        subject_id=subject_id,
        content_version=pending.content_version,
        artifact=ArtifactRecord(
            artifact_digest=pending.artifact.artifact_digest,
            rendering=pending.artifact.rendering,
            media_type=pending.artifact.media_type,
            enrichment_digest=link_digest(
                pending.artifact.rendering, stamp=pending.artifact.enrichment_stamp
            ),
            move_facts=pending.artifact.stored_move_facts(),
        ),
        judged=pending.artifact.move_facts_judged,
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
class StoredFrame:
    """A version's stored frame (`render.servable_frame_location`) and the frame its verified
    bytes read as (`read_located_frame`)."""

    location: StoredArtifactLocation
    frame: Frame


def render_folds(options: MintOptions, plan: StoredRenderPlan) -> bool:
    """Whether a render of `options` from a stored frame `plan` reads may fold it: a groupby of
    a frame it has not collapsed. This is conservative. Whether the groupby sums
    (`render._probe_groupby_collapse`) reads the code axes of the `stat_var` cells and the
    composite of the `provenance` cells of the frame's first chunk, and the record does not
    bound either: a frame's `stat_var` cells can differ from the trace's
    `resolved_stat_vars`. So a groupby that will collapse nothing still pays the fold's share of
    its charge."""
    return options.groupby is not None and plan.frame_mode is not FrameMode.SUMMED


def refuse_located_frame_past_decode_bound(
    location: StoredArtifactLocation, *, deps: DefinitionDeps
) -> None:
    """Refuse a render from the frame1 document at `location` past
    `DatasetsBuildSettings.frame1_decode_max_bytes`. Its recorded size decides it, so a caller
    makes it before it takes a ledger reservation or requests the object, as
    `plan_stored_render` makes the refusals it decides.

    Raises:
        OverCeilingError: `bytes`, for a frame1 document past the bound.
    """
    refuse_frame1_past_decode_bound(location, max_bytes=deps.settings.frame1_decode_max_bytes)


def located_frame_charge(
    location: StoredArtifactLocation,
    *,
    options: MintOptions,
    plan: StoredRenderPlan,
    rows: int,
    deps: DefinitionDeps,
) -> tuple[Price, StoredRenderPlan]:
    """The price of a render of `options` from the stored frame at `location`, of `rows`
    recorded rows (`pricing.render_with_facts`), by whether the render folds it
    (`render_folds`), its fold priced up to `groupby_fold_max_rows` rows and the groups the
    plan's records bound it to keep (`StoredRenderPlan.fold_groups`), with `plan` stating
    whether that price has the summed read of the file's move facts
    (`StoredRenderPlan.sums_facts`), which the render then runs and otherwise defers. Every
    render from a stored frame prices itself here before it reserves.

    Raises:
        OverCeilingError: `rows`, past the cap of the caller's class (`pricing.render`).
    """
    ask = pricing.render_with_facts(
        location,
        rows=rows,
        folds=render_folds(options, plan),
        fold_max_rows=deps.settings.groupby_fold_max_rows,
        ledger=deps.materialise_ledger,
        groups=plan.fold_groups,
        facts_fold=plan.facts_fold,
        facts_groups=plan.facts_groups,
    )
    return ask.price, replace(plan, sums_facts=ask.sums_facts)


def read_located_frame(
    location: StoredArtifactLocation, *, read: Callable[[], bytes | None]
) -> StoredFrame | None:
    """The stored frame at `location`, its bytes read by `read`, or `None` when `read` finds
    none. The caller has refused a frame1 document past the decode bound before its reservation
    (`refuse_located_frame_past_decode_bound`). The bytes are dropped once decoded, so a
    render has the frame alone.

    Raises:
        StoredFrameUnreadable: The bytes do not read as a frame.
    """
    data = read()
    if data is None:
        return None
    return StoredFrame(
        location=location,
        frame=read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        ),
    )


@dataclass(frozen=True)
class StoredRenderPlan:
    """What `plan_stored_render` read from a stored version before its frame is read: the
    stored output profile a pivot reads, the recorded frame hash a groupby compares its
    collapse with (`StoredVersion.frame_sha256`), and how a render reads the version's
    stored frame (`render.FrameMode`), as the version's serving frames say
    (`recorded_rendering.serving_frames`). `frame_mode` is `None` when the version's frame
    does not serve it, so the version renders from its base version's frame alone.
    `partial_years` are the years the version's frame serves partly reported or projected, read
    from the coverage and judged record the version stores (`move_facts.served_partial_years`),
    as the mint read them, for a file that states move facts (`render.states_move_facts`).
    `fold_groups` is the most groups a groupby's fold keeps as the records bound them
    (`groupby.recorded_fold_groups`), `None` where they bound none, which prices one a row.
    `facts_fold` is whether the render's file states move facts read summed
    (`render.move_facts_tap`): a bare frame-layout Parquet file with no `groupby` of a frame
    that is no sum, whose records bound more than one `StatVar` or none. `facts_groups` bounds
    that read's groups as `fold_groups` bounds a groupby's. `sums_facts` is whether the
    render's price has that read's fold (`located_frame_charge`), so the render runs it."""

    output_profile: OutputProfile | None
    frame_sha256: str | None
    frame_mode: FrameMode | None = FrameMode.RAW
    partial_years: frozenset[int] | None = None
    fold_groups: int | None = None
    facts_fold: bool = False
    facts_groups: int | None = None
    sums_facts: bool = False


def plan_stored_render(
    manifest: Manifest,
    *,
    options: MintOptions,
    subject_id: str,
    content_version: str,
    read_version: Callable[[], StoredVersion | None],
    read_locations: Callable[[], Iterable[StoredArtifactLocation]],
    deps: DefinitionDeps,
) -> StoredRenderPlan:
    """Decide from the stored version alone whether its stored frame can render `options`, so
    a refusal is made before any frame is read, re-uploaded or decoded and before a
    ledger reservation is taken.

    Raise `StoredTraceMissingResolvedStatVars` for a trace without `resolved_stat_vars`,
    which a render needs for the groupby population. A pivot, a groupby, a party-totals cut, a
    file that states move facts (`render.states_move_facts`), whose partial years the version's
    judged record determines, or a plain long `xlsx` whose identity has an axis to split reads the
    version record once (`read_version`). A groupby or a cut reads whether the version is a
    derived one, and a derived one reads its links (`read_locations`) for its serving frames. A
    groupby of a version that is no derived one bounds its fold's groups from the version's
    stored output profile (`_recorded_fold_groups`). With
    no `groupby`, no `columns` and no party-totals cut, a pivot refuses its caps from the
    stored pivot facts (`refuse_pivot_over_stored_caps`). A plain long `xlsx` (no `groupby`,
    no `pivot`, no `columns`, no party-totals cut) refuses `excel_limit` from the stored row
    count (`refuse_excel_over_stored_rows`), since the stored count is then the count the
    writer writes. Where totals can take a second sheet (`_stored_xlsx_splits_totals`), only a
    count past two sheets' room refuses and the writer judges each sheet; a groupby, a cut or a
    pivot changes that count, `columns` refusals come first, and the render decides those.
    """
    if manifest.trace.get("resolved_stat_vars") is None:
        raise StoredTraceMissingResolvedStatVars(
            subject_id=subject_id, content_version=content_version
        )
    reshapes_stored = (
        options.pivot is not None or options.groupby is not None or options.without_party_totals
    )
    stored = read_version() if reshapes_stored or states_move_facts(options) else None
    output_profile: OutputProfile | None = None
    # A groupby, `columns` or a party-totals cut changes what the stored facts count.
    reshaped = (
        options.groupby is not None or options.columns is not None or options.without_party_totals
    )
    if options.pivot is not None:
        output_profile = (
            stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
        )
        if not reshaped:
            refuse_pivot_over_stored_caps(
                options,
                output_profile=output_profile,
                pivot_max_output_cells=deps.settings.pivot_max_output_cells,
            )
    elif not reshaped and options.format == "xlsx":
        # The writer refuses at the first row past a sheet's limit and names that row.
        refuse_excel_over_stored_rows(
            manifest.coverage.rows,
            splits_totals=_stored_xlsx_splits_totals(
                manifest, options=options, read_version=read_version, deps=deps
            ),
        )
    frame_mode: FrameMode | None = FrameMode.RAW
    if reshapes_stored and stored is not None and stored.base_content_version is not None:
        frames = serving_frames(
            stored, renderings=[location.rendering for location in read_locations()]
        )
        frame_mode = next(
            (frame.mode for frame in frames if frame.content_version == content_version), None
        )
    facts_fold = _facts_fold(manifest, options=options, stored=stored, frame_mode=frame_mode)
    return StoredRenderPlan(
        output_profile=output_profile,
        frame_sha256=stored.frame_sha256 if stored is not None else None,
        frame_mode=frame_mode,
        partial_years=(
            served_partial_years(
                manifest.coverage,
                incomplete_after=(
                    stored.facts.incomplete_after
                    if stored is not None and isinstance(stored.facts, ManifestFacts)
                    else None
                ),
            )
            if states_move_facts(options)
            else None
        ),
        fold_groups=_recorded_fold_groups(
            manifest, groupby=options.groupby, stored=stored, deps=deps
        ),
        facts_fold=facts_fold,
        facts_groups=(
            facts_fold_groups(manifest, stored=stored, deps=deps) if facts_fold else None
        ),
    )


def facts_fold_groups(
    manifest: Manifest, *, stored: StoredVersion | None, deps: DefinitionDeps
) -> int | None:
    """The most groups the summed read of a file's move facts keeps of the stored frame of the
    version `manifest` (`render.check_summed_read`, by `groupby.SUMMED_READ_BY`), as its records
    bound them (`_recorded_fold_groups`), `None` where they bound none."""
    return _recorded_fold_groups(
        manifest,
        groupby=GroupbyOptions(by=list(SUMMED_READ_BY), op="sum"),
        stored=stored,
        deps=deps,
    )


def _facts_fold(
    manifest: Manifest,
    *,
    options: MintOptions,
    stored: StoredVersion | None,
    frame_mode: FrameMode | None,
) -> bool:
    """Whether a render of `options` writes a file whose move facts read its frame summed
    (`render.move_facts_tap`): a bare frame-layout Parquet file (`render.states_move_facts`)
    with no `groupby`, of a frame that is no sum, whose records bound more than one `StatVar` or
    none (`groupby.recorded_stat_var_bound`). The tap sums only a file of two or more."""
    if not states_move_facts(options) or options.groupby is not None:
        return False
    if frame_mode is FrameMode.SUMMED:
        return False
    profile = stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
    resolved = manifest.trace.get("resolved_stat_vars")
    bound = recorded_stat_var_bound(
        profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
    )
    return bound is None or bound > 1


def _recorded_fold_groups(
    manifest: Manifest,
    *,
    groupby: GroupbyOptions | None,
    stored: StoredVersion | None,
    deps: DefinitionDeps,
) -> int | None:
    """The most groups `groupby` keeps of the stored frame of the version `manifest`, from its
    stored output profile (`groupby.recorded_fold_groups`). `None`, which prices one group a
    row, with no groupby, for a version stored without a profile, and for a derived version,
    whose profile counts its rows and not those of the frame it renders from."""
    if groupby is None or stored is None or stored.base_content_version is not None:
        return None
    profile = stored_output_profile(stored_manifest_facts(stored))
    if profile is None:
        return None
    return recorded_fold_groups(
        by=groupby.by,
        levels=groupby.levels,
        rows=manifest.coverage.rows,
        profile=profile,
        resolved_stat_var_refs=refs_from_resolved_stat_vars(
            cast("list[dict[str, object]]", manifest.trace["resolved_stat_vars"])
        ),
        index=deps.code_index,
    )


def _stored_xlsx_splits_totals(
    manifest: Manifest,
    *,
    options: MintOptions,
    read_version: Callable[[], StoredVersion | None],
    deps: DefinitionDeps,
) -> bool:
    """`xlsx_splits_totals` for a render of the stored version `manifest`, with the inputs the
    render splits by: the trace's provenances and the stored profile's role columns
    (`stored_output_profile`). A version minted before versions stored a profile takes the
    identity's role keys (`identity_role_keys`), which name the same axes. An identity with no
    axis to split keeps every row on one sheet without reading the version."""
    identity = manifest.definition.identity
    if not totals_axes(identity):
        return False
    stored = read_version()
    profile = stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
    role_columns = (
        [column.name for column in profile.columns if column.kind == "role"]
        if profile is not None
        else identity_role_keys(identity)
    )
    return xlsx_splits_totals(
        options,
        identity=identity,
        role_columns=role_columns,
        parties=deps.code_index.parties,
        datasets=source_refs_of(manifest.trace),
    )
