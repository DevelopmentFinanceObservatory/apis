from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.versions.storage.version_store import rendering_key_under
from dfo_apis.datasets.wire.models.manifest import ArtifactEntryModel, Manifest
from dfo_apis.datasets.wire.records.versions import (
    EARLIER_RENDER_FORMATS,
    NO_PARTY_ROLE,
    SUM_RULE,
    holds_frame_cells,
    party_role_names,
)
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation


def _holds_earlier_format(
    locations: Sequence[StoredArtifactLocation], *, enrichment_digest: str | None
) -> bool:
    """Whether a frame-layout file among `locations` is linked under a key an earlier render
    format wrote (`versions.EARLIER_RENDER_FORMATS`), salted with no digest, with
    `NO_PARTY_ROLE` or with `enrichment_digest`. A version with one was rendered in that
    format, so its rendering made now is another version. A file linked under another
    enrichment digest in the serving format is stale enrichment of a version the serving
    format made, and its render remakes the same version, so it is not an earlier format."""
    return any(
        holds_frame_cells(location.rendering)
        and location.rendering_key
        in {
            # A key of an earlier render format is one whatever sum rule it states.
            rendering_key_under(
                location.rendering,
                digest,
                render_format=render_format,
                sum_rule=sum_rule,
                party_roles=party_roles,
            )
            for render_format in EARLIER_RENDER_FORMATS
            for digest in (None, NO_PARTY_ROLE, enrichment_digest)
            for sum_rule in (None, SUM_RULE)
            for party_roles in (None, party_role_names())
        }
        for location in locations
    )


def _data_artifact(manifest: Manifest) -> ArtifactEntryModel | None:
    return next((a for a in manifest.artifacts if not is_statistics_rendering(a.rendering)), None)
