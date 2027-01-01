from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

from dfo_frame_grammar import Frame, frame_sha256

from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.frames.default_enrichment import resolve_enrichment
from dfo_apis.datasets.frames.frame_name import (
    METADATA_KEY,
)
from dfo_apis.datasets.frames.groupby import SUMMED_READ_BY
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.runtime.config import Frame1DecodeSettings
from dfo_apis.datasets.store_errors import StoredFrameUnreadable, read_stored_frame
from dfo_apis.datasets.versions.storage.version_store import (
    current_rendering_keys,
    enriched_rendering_key,
)
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
    select_servable_locations,
)
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

logger = logging.getLogger(__name__)


class Frame1PastDecodeBound(CapacityOverCeiling):
    """`too_many_rows` (`bytes`) for a frame1 document recorded past the decode bound
    (`refuse_frame1_past_decode_bound`). The bound is the process's
    `Frame1DecodeSettings.frame1_decode_max_bytes`, derived from its flat charge, so another
    instance can read what this one refuses: it is a refusal for capacity, and a comparison
    records no verdict from it (`ledger.CapacityOverCeiling`). It answers as every `OverCeilingError` does."""


def refuse_frame1_past_decode_bound(location: StoredArtifactLocation, *, max_bytes: int) -> None:
    """Refused on the recorded size, before the object is requested.

    Raises:
        Frame1PastDecodeBound: A frame1 document past `max_bytes`.
    """
    if location.media_type != FRAME1_MEDIA_TYPE:
        return
    if location.size_bytes > max_bytes:
        raise Frame1PastDecodeBound(
            f"the stored frame holds more than {max_bytes} bytes, past the ceiling of a read "
            "that decodes it. Narrow the identity (another slot binding, a shorter window) "
            "to bring the frame under the ceiling.",
            ceiling_kind="bytes",
            count=location.size_bytes,
            cap=max_bytes,
        )


BUNDLE_LAYOUT_VERSION = 5
"""Changing this stops every stored bundle that carries a rendition token from matching."""


_WITHOUT_PARTY_TOTALS_KEY = "without_party_totals"

RENDITION_KEY = "rendition"

LAYOUT_KEY = "layout"
"""A bundle has none, since its rendition token covers the data file inside it."""


METADATA_INCOMPLETE = "incomplete"

DATA_LAYOUT_VERSION = 5
"""Bump with any change to a bare file's columns or cells for unchanged data and options, so a
request cannot match a file written in the old layout.
"""


FRAME_LAYOUT = "frame"
"""The `options.layout` value for bare Parquet in the frame layout, which machine readers parse. A
change to its columns ships under a new value. A change to its cells changes
`versions.RENDER_FORMAT`, which salts the link key.
"""


SUMMED_READ = MintOptions(
    format="parquet",
    bundle=False,
    layout=FRAME_LAYOUT,
    groupby=GroupbyOptions(by=list(SUMMED_READ_BY), op="sum"),
)
"""The options of the summed read that the move facts of a file of two or more StatVars
describe: the frame-layout file, so the read refuses as a render of that file refuses,
`unsummed_axis_values` included (`groupby.refuse_frameless_sum`)."""


def rendition_token(site: PublicSiteSettings) -> str:
    # `v2_links` keys the bundles whose links name `/v2` apart from stored ones that name `/api`.
    identity = [
        BUNDLE_LAYOUT_VERSION,
        site.public_site_url,
        site.site_dataset_links,
        "v2_links",
    ]
    canonical = json.dumps(identity, separators=(",", ":"))
    return f"v{BUNDLE_LAYOUT_VERSION}-{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"


def artifact_rendering(options: MintOptions, *, site: PublicSiteSettings) -> dict[str, object]:
    """The `rendering` an artefact is stored, linked and matched under. Unset fields and a false
    `without_party_totals` are left out, so such a rendering keeps the key it had without them.

    Raises:
        ValueError: `options` has an unresolved `enrichment`.
    """
    if options.enrichment is not None:
        raise ValueError(f"enrichment {options.enrichment!r} is unresolved, so it keys no file")
    rendering = options.model_dump(mode="json", exclude_none=True)
    if not options.without_party_totals:
        del rendering[_WITHOUT_PARTY_TOTALS_KEY]
    if options.bundle:
        rendering[RENDITION_KEY] = rendition_token(site)
    elif options.layout is None:
        rendering[LAYOUT_KEY] = DATA_LAYOUT_VERSION
    return rendering


def is_incomplete_rendering(rendering: Mapping[str, object]) -> bool:
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def artifact_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> tuple[str, ...]:
    """The link keys of a current artefact. Every reader of currency derives them here, so all
    narrow to one rendering. The enrichment salt stays out of `artifact_rendering`, so callers
    select the same rendering under every digest.
    """
    return current_rendering_keys(artifact_rendering(options, site=site), enrichment_digest)


def resolved_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> Callable[[Manifest], tuple[str, ...]]:
    def keys(version: Manifest) -> tuple[str, ...]:
        return artifact_rendering_keys(
            resolve_enrichment(options, coverage=version.coverage),
            site=site,
            enrichment_digest=enrichment_digest,
        )

    return keys


def current_enrichment_locations(
    locations: Sequence[StoredArtifactLocation], *, enrichment_digest: str
) -> list[StoredArtifactLocation]:
    """`locations` without the files a re-render under this digest replaced: those under no current
    key with a same-`rendering` twin under one, which a caller selecting by `rendering` might
    otherwise take. Other stale files stay listed.
    """
    current = [
        location.rendering_key in current_rendering_keys(location.rendering, enrichment_digest)
        for location in locations
    ]
    # A rendering identifies itself by its unsalted key.
    renderings_under_current = {
        enriched_rendering_key(location.rendering, None)
        for location, is_current in zip(locations, current, strict=True)
        if is_current
    }
    return [
        location
        for location, is_current in zip(locations, current, strict=True)
        if is_current
        or enriched_rendering_key(location.rendering, None) not in renderings_under_current
    ]


CANONICAL_FRAME_RENDERING: Mapping[str, object] = {"format": "frame"}
"""Independent of request options, so mints with different options share one row."""


_FRAME1_RENDERING: Mapping[str, object] = {"format": "frame1"}


def is_canonical_frame_rendering(rendering: Mapping[str, object]) -> bool:
    return dict(rendering) == CANONICAL_FRAME_RENDERING


def is_frame1_rendering(rendering: Mapping[str, object]) -> bool:
    return dict(rendering) == _FRAME1_RENDERING


def stored_frame_location(
    locations: Sequence[StoredArtifactLocation],
) -> StoredArtifactLocation | None:
    canonical = next(
        (location for location in locations if is_canonical_frame_rendering(location.rendering)),
        None,
    )
    if canonical is not None:
        return canonical
    return next(
        (location for location in locations if location.media_type == FRAME1_MEDIA_TYPE), None
    )


def stored_frame_sha256(
    read: Callable[[], Frame | None],
    *,
    recorded: str | None,
    locations: Sequence[StoredArtifactLocation] = (),
) -> str | None:
    """The frame hash of a stored version. The frame is read before a frame1 digest is taken, since
    the digest is the frame hash only for a whole document: one predating a column has another.
    """
    if recorded is not None:
        return recorded
    frame = read()
    if frame is not None:
        return frame_sha256(frame)
    frame1 = next((link for link in locations if link.media_type == FRAME1_MEDIA_TYPE), None)
    return None if frame1 is None else frame1.artifact_digest.removeprefix("sha256:")


def servable_frame_location(
    locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """A pinned location wins over a working one."""
    return stored_frame_location(select_servable_locations(locations, now=now))


def _configured_frame1_max_bytes() -> int:
    """Read on each call, since only a version with no frame hash reaches it."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes


def linked_stored_frame(
    locations: Sequence[StoredArtifactLocation],
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    frame1_max_bytes: int | None = None,
) -> Frame | None:
    """The stored frame at the first link that reads, servable ones first. A corrupt or undecodable
    copy is passed over and logged. The caller reserves for every copy this may read.

    Raises:
        Frame1PastDecodeBound: A copy was passed over for size and no other reads.
        StoredFrameUnreadable: A copy does not decode and no later one reads.
    """
    max_bytes = _configured_frame1_max_bytes() if frame1_max_bytes is None else frame1_max_bytes
    unreadable: StoredFrameUnreadable | None = None
    past_cap: Frame1PastDecodeBound | None = None
    servable = select_servable_locations(locations, now=now)
    aged_out = [link for link in locations if link not in servable]
    for group in (servable, aged_out):
        frames = sorted(
            (
                link
                for link in group
                if is_canonical_frame_rendering(link.rendering)
                or link.media_type == FRAME1_MEDIA_TYPE
            ),
            key=lambda link: not is_canonical_frame_rendering(link.rendering),
        )
        for link in frames:
            try:
                refuse_frame1_past_decode_bound(link, max_bytes=max_bytes)
            except Frame1PastDecodeBound as exc:
                past_cap = exc
                continue
            try:
                data = artifact_store.get(
                    artifact_digest=link.artifact_digest, tier=Tier(link.tier)
                )
            except ArtifactNotFoundError:
                continue
            except ArtifactIntegrityError as exc:
                _log_passed_over(link, reason="integrity", computed_digest=exc.computed_digest)
                continue
            try:
                return read_stored_frame(
                    data, media_type=link.media_type, digest=link.artifact_digest
                )
            except StoredFrameUnreadable as exc:
                _log_passed_over(link, reason="undecodable", computed_digest=None)
                unreadable = exc
    if past_cap is not None:
        raise past_cap
    if unreadable is not None:
        raise unreadable
    return None


STORED_FRAME_COPY_PASSED_OVER = "datasets_stored_frame_copy_passed_over"
"""Logged per copy passed over, so corruption that a later copy hides still shows."""


def _log_passed_over(
    link: StoredArtifactLocation, *, reason: str, computed_digest: str | None
) -> None:
    logger.warning(
        "stored frame copy passed over artifact_digest=%s tier=%s reason=%s",
        link.artifact_digest,
        link.tier,
        reason,
        extra={
            JSON_FIELDS_ATTR: {
                "event": STORED_FRAME_COPY_PASSED_OVER,
                "artifact_digest": link.artifact_digest,
                "tier": link.tier,
                "reason": reason,
                "computed_digest": computed_digest,
            }
        },
    )


FRAME_FILE_OPTIONS = MintOptions(format="parquet", bundle=False, layout=FRAME_LAYOUT)


def frame_file_rendering(site: PublicSiteSettings) -> dict[str, object]:
    return artifact_rendering(FRAME_FILE_OPTIONS, site=site)


def frame_file_location(
    locations: Sequence[StoredArtifactLocation], *, site: PublicSiteSettings
) -> StoredArtifactLocation | None:
    rendering = frame_file_rendering(site)
    return next((location for location in locations if location.rendering == rendering), None)
