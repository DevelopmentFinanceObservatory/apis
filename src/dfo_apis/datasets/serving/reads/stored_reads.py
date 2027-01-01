from __future__ import annotations

from collections.abc import Callable, Iterable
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
from dfo_apis.datasets.frames.move_facts import served_partial_years
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.recorded_rendering import serving_frames
from dfo_apis.datasets.render.render_and_store import (
    states_move_facts,
)
from dfo_apis.datasets.render.renditions import (
    refuse_frame1_past_decode_bound,
)
from dfo_apis.datasets.render.reshape import FrameMode
from dfo_apis.datasets.render.streaming import refuse_pivot_over_stored_caps
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
    StoredTraceMissingResolvedStatVars,
)
from dfo_apis.datasets.serving.reads.persisted_responses import (
    refs_from_resolved_stat_vars,
)
from dfo_apis.datasets.serving.reads.snapshots import read_snapshot_currency, read_snapshot_manifest
from dfo_apis.datasets.store_errors import read_stored_frame
from dfo_apis.datasets.versions.manifests.manifest import (
    stored_manifest_facts,
    stored_output_profile,
)
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation, StoredVersion
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.projection import totals_axes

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
) -> Manifest:
    """Load a stored version of the served definition.

    A fresh head relies on the read without artefacts as its only existence check. Artefacts listed
    are those under the code index's enrichment digest.
    """
    with phase("snapshot_state"):
        if not include_artifacts:
            return read_snapshot_currency(
                id=subject_id,
                content_version=content_version,
                snapshot_reader=deps.snapshot_reader,
                now=deps.now,
                settings=deps.settings,
                code_index=deps.code_index,
            )
        return read_snapshot_manifest(
            id=subject_id,
            content_version=content_version,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now,
            settings=deps.settings,
            rendering_keys=rendering_keys,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            code_index=deps.code_index,
        )


@dataclass(frozen=True)
class StoredFrame:
    location: StoredArtifactLocation
    frame: Frame


def render_folds(options: MintOptions, plan: StoredRenderPlan) -> bool:
    """Whether a render may fold the frame. Conservative, as the records do not bound what the first
    chunk shows, so a groupby that collapses nothing still pays for the fold.
    """
    return options.groupby is not None and plan.frame_mode is not FrameMode.SUMMED


def refuse_located_frame_past_decode_bound(
    location: StoredArtifactLocation, *, deps: DefinitionDeps
) -> None:
    """Refuse an oversized frame1 document by its recorded size, before any reservation or object
    request.

    Raises:
        OverCeilingError: `bytes`.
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
    """The price of a render from the stored frame. Every such render prices itself here before it
    reserves.

    Raises:
        OverCeilingError: `rows`, past the caller class's cap.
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
    """The stored frame, `None` when `read` finds no bytes. The caller must already have refused an
    oversized frame1 document.

    Raises:
        StoredFrameUnreadable: the bytes do not read as a frame.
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
    """What `plan_stored_render` read from a stored version before its frame is read.

    `frame_mode` is `None` when the version renders from its base version's frame alone. A
    `fold_groups` of `None` prices one group per row. `sums_facts` says the price includes the
    summed read of move facts, so the render runs it.
    """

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
    """Decide from the stored version alone whether its frame can render `options`, so that refusals
    come before any frame read or ledger reservation.

    Raises:
        StoredTraceMissingResolvedStatVars: the groupby population is unknown.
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
    """Whether the render's file has move facts that read its frame summed."""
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
    """The most groups `groupby` keeps. `None` prices one group per row, as for a derived version,
    whose profile does not count the frame it renders from.
    """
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
    """`xlsx_splits_totals` for a stored version. A version minted before profiles were stored takes
    the identity's role keys, which name the same axes.
    """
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
