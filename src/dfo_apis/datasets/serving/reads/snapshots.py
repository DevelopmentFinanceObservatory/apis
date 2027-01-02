"""Read a stored v1 version and list its servable artefacts, signing nothing. Revocation is checked
before expiry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import cast

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering

# Register the route converter before building routes.
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.models.manifest import (
    FactsKey,
    Manifest,
)
from dfo_apis.datasets.render.bundle import (
    stored_artifact_entry,
)
from dfo_apis.datasets.render.renditions import (
    DATA_LAYOUT_VERSION,
    FRAME_LAYOUT,
    LAYOUT_KEY,
    RENDITION_KEY,
    current_enrichment_locations,
    is_canonical_frame_rendering,
    is_incomplete_rendering,
    rendition_token,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.manifests.manifest import (
    frame_code_systems,
    stored_manifest,
    stored_manifest_facts,
    stored_output_profile,
)
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired
from dfo_apis.datasets.wire.records.artifact_delivery import LISTABLE_MEDIA_TYPES
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
    select_servable_locations,
)
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.runtime.build import build_commit


def _stored_snapshot_manifest(
    stored_version: StoredVersion, *, settings: DatasetsBuildSettings, code_index: CodeIndex
) -> Manifest:
    capabilities = build_capabilities(
        capability_version=DATASETS_CAPABILITY_VERSION,
        build=build_commit(),
        code_index_stamp=code_index.stamp,
        exported_at=current_release().exported_at,
        declarations=code_index.declarations,
        settings=settings,
    )
    facts = stored_manifest_facts(stored_version)
    profile = stored_output_profile(facts)
    return stored_manifest(
        stored_version,
        output_options=(
            derive_output_options(
                profile,
                identity=cast("Mapping[str, object]", facts.definition.get("identity", {})),
                capabilities=capabilities,
                parties=code_index.parties,
                datasets=source_refs_of(facts.trace),
                code_systems=frame_code_systems(facts.trace, index=code_index),
            )
            if profile is not None
            else None
        ),
    )


def servable_listable_locations(
    locations: Sequence[StoredArtifactLocation],
    *,
    now: datetime,
    rendition: str,
    enrichment_digest: str | None,
) -> list[StoredArtifactLocation]:
    """The renderings a snapshot lists at `now`, in order; empty means `artifact_expired`.

    A file that a re-render under `enrichment_digest` replaced does not count. `None` counts every
    link.
    """
    if enrichment_digest is not None:
        locations = current_enrichment_locations(locations, enrichment_digest=enrichment_digest)
    listable = [loc for loc in locations if loc.media_type in LISTABLE_MEDIA_TYPES]
    return _listed_locations(select_servable_locations(listable, now=now), rendition=rendition)


def _superseded_bundle(loc: StoredArtifactLocation, *, rendition: str) -> bool:
    return loc.rendering.get("bundle") is True and loc.rendering.get(RENDITION_KEY) != rendition


def _listed_only_pinned(loc: StoredArtifactLocation, *, rendition: str) -> bool:
    """No request's rendering key matches these, so they are listed only when pinned."""
    return _superseded_bundle(loc, rendition=rendition) or is_incomplete_rendering(loc.rendering)


def _old_bare_layout(loc: StoredArtifactLocation) -> bool:
    return (
        loc.rendering.get("bundle") is not True
        and not is_statistics_rendering(loc.rendering)
        and not is_canonical_frame_rendering(loc.rendering)
        and loc.rendering.get(LAYOUT_KEY) not in (DATA_LAYOUT_VERSION, FRAME_LAYOUT)
    )


def _listing_group(loc: StoredArtifactLocation, *, rendition: str) -> int:
    if is_statistics_rendering(loc.rendering):
        return 4
    if is_canonical_frame_rendering(loc.rendering):
        return 3
    if _listed_only_pinned(loc, rendition=rendition) or _old_bare_layout(loc):
        return 2
    if loc.rendering.get(LAYOUT_KEY) == FRAME_LAYOUT:
        return 1
    return 0


def _listed_locations(
    servable: list[StoredArtifactLocation], *, rendition: str
) -> list[StoredArtifactLocation]:
    """The servable locations a snapshot lists, current long-layout data first, so the first match
    of a format is the current one. Old bare files stay listed, so that a version with only those
    can be opened. An incomplete render with the same bytes as a complete one is listed once, as
    a pin is per digest.
    """
    complete_digests = {
        loc.artifact_digest for loc in servable if not is_incomplete_rendering(loc.rendering)
    }
    listed = [
        loc
        for loc in servable
        if not _listed_only_pinned(loc, rendition=rendition)
        or (
            loc.tier == Tier.pinned.value
            and not (
                is_incomplete_rendering(loc.rendering) and loc.artifact_digest in complete_digests
            )
        )
    ]
    return sorted(listed, key=lambda loc: _listing_group(loc, rendition=rendition))


def _narrow_to_rendering(
    servable: Sequence[StoredArtifactLocation], *, rendering_keys: tuple[str, ...]
) -> list[StoredArtifactLocation]:
    """Statistics artefacts are kept across renderings, as theirs is a fixed key."""
    narrowed = [loc for loc in servable if loc.rendering_key in rendering_keys]
    narrowed_keys = {loc.rendering_key for loc in narrowed}
    narrowed.extend(
        loc
        for loc in servable
        if is_statistics_rendering(loc.rendering) and loc.rendering_key not in narrowed_keys
    )
    return narrowed


def read_snapshot_manifest(
    *,
    id: str,
    content_version: str,
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
    rendering_keys: Callable[[Manifest], tuple[str, ...]] | None = None,
    enrichment_digest: str | None,
    code_index: CodeIndex,
    move_facts_stamp: str | None = None,
) -> Manifest:
    """Load a snapshot and list its servable artefacts.

    With `rendering_keys` an empty result tells the caller to render afresh. The keys come from the
    version read, since a default enrichment follows it. `enrichment_digest` `None` lists every
    link, for a read that serves no listing to a client.

    Raises:
        ArtifactExpired: the default read has no servable artefact.
    """
    read_at = now()
    stored = read_servable_version(
        snapshot_reader, subject_id=id, content_version=content_version, now=read_at
    )
    return servable_snapshot_manifest(
        stored,
        id=id,
        content_version=content_version,
        now=read_at,
        settings=settings,
        rendering_keys=rendering_keys,
        enrichment_digest=enrichment_digest,
        move_facts_stamp=move_facts_stamp,
        code_index=code_index,
    )


def servable_snapshot_manifest(
    stored: ServableVersion,
    *,
    id: str,
    content_version: str,
    now: datetime,
    settings: DatasetsBuildSettings,
    rendering_keys: Callable[[Manifest], tuple[str, ...]] | None,
    enrichment_digest: str | None,
    code_index: CodeIndex,
    move_facts_stamp: str | None = None,
) -> Manifest:
    manifest = _stored_snapshot_manifest(stored.version, settings=settings, code_index=code_index)
    servable = servable_listable_locations(
        stored.servable,
        now=now,
        rendition=rendition_token(settings.site),
        enrichment_digest=enrichment_digest,
    )
    if rendering_keys is None:
        if not servable:
            raise ArtifactExpired(id=id, content_version=content_version)
    else:
        servable = _narrow_to_rendering(servable, rendering_keys=rendering_keys(manifest))
    judged = stored_judged(stored.version)
    facts_key = (
        FactsKey(stamp=move_facts_stamp, judged=judged)
        if move_facts_stamp is not None and judged is not None
        else None
    )
    artifacts = [
        stored_artifact_entry(
            location,
            subject_id=id,
            content_version=content_version,
            enrichment_digest=enrichment_digest,
            facts_key=facts_key,
        )
        for location in servable
    ]
    return manifest.model_copy(update={"artifacts": artifacts})


def read_snapshot_currency(
    *,
    id: str,
    content_version: str,
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
    code_index: CodeIndex,
) -> Manifest:
    """Stored manifest fields with no artefacts, for write-free currency checks."""
    stored = read_servable_version(
        snapshot_reader, subject_id=id, content_version=content_version, now=now()
    )
    return _stored_snapshot_manifest(stored.version, settings=settings, code_index=code_index)
