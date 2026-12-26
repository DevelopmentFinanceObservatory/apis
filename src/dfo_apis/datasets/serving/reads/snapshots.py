"""The snapshot door serves `GET /api/datasets/{id}/{content_version}`.

It reads the stored version and its servable artefacts in one `read_servable_version`
transaction and lists each artefact under its stable download link, signing nothing. The path
id resolves to the served ids the registry binds to it, and a version recorded under the posted
id itself answers too (`read_under_served_id`). A request naming the served id honours
revocations under it, and a request naming a posted id honours revocations under the posted id
and every served id bound to it. A quarantined path id, or a quarantined served id bound to
it, refuses `identity_quarantined`. The links
name the path id, so a click honours the revocations the request did (`render.linked_under`).
`output_options` uses the current capability document. Each listed file states the move facts
stored for it (`ArtifactEntryModel.move_facts`), so a reader picks one rendering's facts by
its digest when the files state different ones and the manifest's shared `move_facts` is
absent. A listed file with no read of its facts stored under the serving key, as after the code
index or the release coverage moved the facts stamp, states none and has its refill queue
offered when the door delivers the manifest (`move_facts_refill.deliver_manifest`), which the
door joins before it answers, for at most `REFILL_OFFER_JOIN_SECONDS`. A reader that reads facts
here alone gains them once the worker's refill stores them. Working artefacts expire 30 days
after `stored_at`. Pinned artefacts are permanent. An empty servable listable-artefact set
returns `artifact_expired`. Revocation returns `snapshot_revoked` before expiry is checked.
A version the v1 records do not have answers from its `datasets.v2_version` row, its canonical
Parquet and CSV listed as its files (`serving.builds.stored_v2`).

Reads run on the surface's read executor (`dfo_apis.datasets.execution.deps`). Full capacity or
shutdown returns retryable 503 `SnapshotBackpressure`. A broken executor logs and
raises an error mapped to 500.

The door also serves `GET /api/datasets/{id}/{content_version}/definition`, the stored
version's `definition` with its `identity` (`read_version_definition`). It reads the version as
the snapshot route does, under the same served ids and revocations, and refuses as it does:
`spec_not_found`, `identity_quarantined`, `snapshot_not_found` and `snapshot_revoked`. It
does not list any artefact, so it answers while the version is stored, after its working files expire,
where the snapshot route answers `artifact_expired`. It rebuilds nothing and is a lookup, so it
logs no `datasets.delivery` line.

It mounts after the meta door. Its `dfo_spec_id` converter accepts only
`spec_` ids, so operation ids cannot match its route.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import cast

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering

# Register the route converter before building routes.
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.frames.output_options import derive_output_options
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
from dfo_apis.datasets.wire.codes.snapshot import ArtifactExpired, SpecNotFound
from dfo_apis.datasets.wire.models.manifest import (
    FactsKey,
    Manifest,
)
from dfo_apis.datasets.wire.records.artifact_delivery import LISTABLE_MEDIA_TYPES
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    ServableVersion,
    SnapshotNotFound,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
    select_servable_locations,
)
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.runtime.build import build_commit


def _stored_snapshot_manifest(
    stored_version: StoredVersion, *, settings: DatasetsBuildSettings, code_index: CodeIndex
) -> Manifest:
    """The stored version's manifest with no artefacts, its `output_options` derived from its
    stored profile and the current capabilities of the serving `dfo_data_tools.indexes.code_index`."""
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


def read_under_served_id[T](
    *,
    id: str,
    spec_reader: SpecReader,
    read: Callable[[str, tuple[str, ...]], T],
) -> T:
    """`read(subject_id, subject_ids)` under the first of `subject_ids`, the
    `served_subject_ids(id)`, whose record of the version answers, so a version-addressed door
    answers under the posted id what it answers under the served one. `read` raises
    `SnapshotNotFound` for a subject that does not record the version and `ArtifactNotFound`
    for one whose record does not link the asked digest; either moves on to the next subject,
    and the last subject's refusal propagates, except that a version some subject records
    refuses `ArtifactNotFound` where the last raises `SnapshotNotFound`.

    A request naming the served id honours revocations under it, and a request naming a posted
    id honours revocations under the posted id and every served id bound to it: `read` checks
    revocation under all of `subject_ids` (`revoked_under`) in the transaction that reads it,
    so moving on never passes a revocation. Raises `SpecNotFound` for an unregistered `id` and
    `IdentityQuarantined` when `id` or a served id bound to it is quarantined."""
    *earlier, last = served_subject_ids(id, spec_reader=spec_reader)
    subject_ids = (*earlier, last)
    unlinked: ArtifactNotFound | None = None
    for subject_id in earlier:
        try:
            return read(subject_id, subject_ids)
        except SnapshotNotFound:
            pass
        except ArtifactNotFound as exc:
            unlinked = unlinked or exc
    try:
        return read(last, subject_ids)
    except SnapshotNotFound:
        if unlinked is None:
            raise
        raise unlinked from None


def read_stored_version(
    *,
    id: str,
    content_version: str,
    spec_reader: SpecReader | None,
    snapshot_reader: SnapshotReader,
    now: datetime,
    revoked_under: Sequence[str] = (),
) -> ServableVersion:
    """The stored version at `content_version` of a registered `id`, neither it nor its base
    version revoked under `id` or any id in `revoked_under`, with its locations judged
    servable at `now` (`read_servable_version`).

    `spec_reader` checks that `id` is registered first. `None` skips that read, for a caller
    that has already read the definition.

    Raises `SpecNotFound` for an unregistered id, `SnapshotNotFound` for an unknown version,
    and `SnapshotRevoked` for a revoked one.
    """
    if spec_reader is not None and spec_reader.read_definition(id) is None:
        raise SpecNotFound(id=id)
    return read_servable_version(
        snapshot_reader,
        subject_id=id,
        content_version=content_version,
        now=now,
        revoked_under=revoked_under,
    )


def servable_listable_locations(
    locations: Sequence[StoredArtifactLocation],
    *,
    now: datetime,
    rendition: str,
    enrichment_digest: str | None,
) -> list[StoredArtifactLocation]:
    """The caller-facing renderings among `locations` a snapshot lists at `now`, in listing
    order (`_listed_locations`). The canonical frame counts. A frame1 document never does. It
    has no entry in `LISTABLE_MEDIA_TYPES`. An unpinned bundle of a superseded rendition or
    unpinned incomplete artefact does not count either. A version for which this is empty
    answers `artifact_expired`.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). A file
    that a re-render under it has replaced does not count (`render.current_enrichment_locations`),
    so a rendering is listed once after a rotation. A superseded or pinned file with no current
    twin counts as before.
    `None` counts every link, for a caller that only asks whether any file is listed."""
    if enrichment_digest is not None:
        locations = current_enrichment_locations(locations, enrichment_digest=enrichment_digest)
    listable = [loc for loc in locations if loc.media_type in LISTABLE_MEDIA_TYPES]
    return _listed_locations(select_servable_locations(listable, now=now), rendition=rendition)


def _superseded_bundle(loc: StoredArtifactLocation, *, rendition: str) -> bool:
    """A bundle rendered under another rendition than `rendition`, or before bundles included
    one."""
    return loc.rendering.get("bundle") is True and loc.rendering.get(RENDITION_KEY) != rendition


def _listed_only_pinned(loc: StoredArtifactLocation, *, rendition: str) -> bool:
    """A superseded bundle, or an artefact a graph metadata read failed for
    (`render.incomplete_rendering`). No request's rendering key matches either, so a snapshot
    lists one only once a caller has pinned its bytes."""
    return _superseded_bundle(loc, rendition=rendition) or is_incomplete_rendering(loc.rendering)


def _old_bare_layout(loc: StoredArtifactLocation) -> bool:
    """A bare data file written in another layout than `DATA_LAYOUT_VERSION` or `FRAME_LAYOUT`,
    or before bare files included one."""
    return (
        loc.rendering.get("bundle") is not True
        and not is_statistics_rendering(loc.rendering)
        and not is_canonical_frame_rendering(loc.rendering)
        and loc.rendering.get(LAYOUT_KEY) not in (DATA_LAYOUT_VERSION, FRAME_LAYOUT)
    )


def _listing_group(loc: StoredArtifactLocation, *, rendition: str) -> int:
    """Where `loc` sorts in a snapshot listing: 0 for a current data artefact in the long
    layout, 1 for a bare file in `FRAME_LAYOUT`, 2 for a superseded bundle, an incomplete
    artefact or an old bare file, 3 for the canonical frame, 4 for a statistics artefact."""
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
    """The servable locations a snapshot lists, in order. Bare artefacts and bundles including
    the current `rendition` are listed. A superseded bundle and an incomplete artefact
    (`_listed_only_pinned`) are listed only when pinned. Current long-layout data artefacts
    come first, then frame-layout files, then superseded bundles, incomplete artefacts and
    bare files in an old layout (`_old_bare_layout`), then the canonical frame, then the
    statistics artefacts (`_listing_group`), so the first artefact matching a format is the
    current long layout. Old bare files stay listed, so a version with only those can be
    opened. The sort is stable, so each group keeps the reader's order.

    An incomplete render and the complete render after it can give the same bytes, and a pin
    is per digest. An incomplete location whose digest a complete rendering also lists is
    left out, so those bytes are listed once, without the marker."""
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
    """The locations among `servable` matching one of `rendering_keys`, followed by every
    statistics artefact among them. A statistics artefact has its fixed key, distinct from
    every `MintOptions` rendering, so it is kept across renderings."""
    narrowed = [loc for loc in servable if loc.rendering_key in rendering_keys]
    narrowed_keys = {loc.rendering_key for loc in narrowed}
    narrowed.extend(
        loc
        for loc in servable
        if is_statistics_rendering(loc.rendering) and loc.rendering_key not in narrowed_keys
    )
    return narrowed


def rendering_servable(
    *,
    subject_id: str,
    content_version: str,
    rendering_keys: tuple[str, ...],
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
) -> bool:
    """Whether a snapshot read of `(subject_id, content_version)` narrowed to `rendering_keys`
    lists an artefact other than statistics.

    It applies the selection `read_snapshot_manifest(rendering_keys=...)` lists from, under the
    rendition `settings.site` gives (`servable_listable_locations`, then
    `_narrow_to_rendering`), so the check and the read agree. It reads artefact locations only:
    no spec or version lookup, no revocation check and no signing. A bundle linked only as
    incomplete, a bundle of a superseded rendition and an expired working-tier artefact all
    answer `False`.

    Derive `rendering_keys` from the request's options with `render.artifact_rendering_keys`.
    """
    servable = servable_listable_locations(
        snapshot_reader.read_artifact_locations(subject_id, content_version),
        now=now(),
        rendition=rendition_token(settings.site),
        # `rendering_keys` are the current keys, so narrowing by them keeps only current links.
        enrichment_digest=None,
    )
    return any(
        not is_statistics_rendering(loc.rendering)
        for loc in _narrow_to_rendering(servable, rendering_keys=rendering_keys)
    )


def read_snapshot_manifest(
    *,
    id: str,
    content_version: str,
    spec_reader: SpecReader | None,
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
    rendering_keys: Callable[[Manifest], tuple[str, ...]] | None = None,
    enrichment_digest: str | None,
    code_index: CodeIndex,
    revoked_under: Sequence[str] = (),
    move_facts_stamp: str | None = None,
) -> Manifest:
    """Load a snapshot and list its servable artefacts under their stable download links.

    `spec_reader` checks the id is registered (`read_stored_version`), and `revoked_under`
    names further ids whose revocation withdraws the version. One
    `read_servable_version` transaction checks the version and its revocation and reads its
    locations. Listing signs nothing. The download link checks revocation again at the click.

    The default read raises `ArtifactExpired` for an empty servable set. A
    rendering-specific read returns matching renderings and statistics
    artefacts (`_narrow_to_rendering`). `rendering_keys` gives the keys from the version read,
    since a default enrichment follows it (`render.resolved_rendering_keys`), so one read
    answers both. An empty result indicates the definition door to
    render that variant fresh. `rendering_servable` answers whether this read lists
    a non-statistics artefact. A bundle under a superseded rendition and an
    incomplete artefact are listed only when pinned, after the current artefacts
    (`_listed_locations`).

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). The
    listing has a party-kind file linked under it in place of an older twin, each rendering
    once (`servable_listable_locations`), and each such file includes it as `enrichment_stamp`
    (`render.stored_artifact_entry`). A file with no twin under it, such as a pinned file or
    an older layout, is listed with no stamp. The callers pass their code index's. `None`
    lists every link and states no stamp, for a read that serves no listing to a client.
    `move_facts_stamp` is the serving code index's facts stamp (`move_facts.facts_stamp`). Each
    file states the move facts stored for it under that stamp and the version's judged digest
    (`move_facts.stored_judged`, `render.stored_artifact_entry`).
    `dfo_data_tools.indexes.code_index` is the serving code index, whose declarations and parties derive the
    manifest's `output_options`.
    """
    read_at = now()
    stored = read_stored_version(
        id=id,
        content_version=content_version,
        spec_reader=spec_reader,
        snapshot_reader=snapshot_reader,
        now=read_at,
        revoked_under=revoked_under,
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
    """The manifest `read_snapshot_manifest` gives of `stored`, a version it read at `now`, for
    a caller that has read the version itself (`read_servable_version`)."""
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
    spec_reader: SpecReader | None,
    snapshot_reader: SnapshotReader,
    now: Clock,
    settings: DatasetsBuildSettings,
    code_index: CodeIndex,
    revoked_under: Sequence[str] = (),
) -> Manifest:
    """Load stored manifest fields for write-free definition currency checks. `revoked_under`
    and `dfo_data_tools.indexes.code_index` are `read_snapshot_manifest`'s.

    Check spec, version, and revocation once, then return an empty artefact list.
    """
    stored = read_stored_version(
        id=id,
        content_version=content_version,
        spec_reader=spec_reader,
        snapshot_reader=snapshot_reader,
        now=now(),
        revoked_under=revoked_under,
    )
    return _stored_snapshot_manifest(stored.version, settings=settings, code_index=code_index)
