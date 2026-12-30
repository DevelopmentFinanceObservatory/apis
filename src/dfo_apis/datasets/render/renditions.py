from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

from dfo_frame_grammar import Frame, frame_sha256
from pydantic import ValidationError

from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.frames.default_enrichment import resolve_enrichment
from dfo_apis.datasets.frames.frame_name import (
    METADATA_KEY,
    STATISTICS_RENDERING_KEY,
    STATISTICS_RENDERING_VALUE,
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
    records no verdict from it (`ledger.CapacityOverCeiling`) and moves no replay key
    (`analysis._replayed`). It answers as every `OverCeilingError` does."""


def refuse_frame1_past_decode_bound(location: StoredArtifactLocation, *, max_bytes: int) -> None:
    """Raises `Frame1PastDecodeBound` (`bytes`) when `location` has a frame1 document past
    `max_bytes` (`config.Frame1DecodeSettings.frame1_decode_max_bytes`), on its recorded size,
    before its object is requested. A canonical frame passes: its rows are bounded where they
    are read."""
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
"""The bundle layout `rendition_token` hashes. Bump it with any change to a bundle's files or
their contents for unchanged data and settings (a file added, renamed or reworded, a column or
code described differently), so every version renders and links a new bundle on its next
request while each old bundle stays listed under its own rendering key. Version 3 writes
integer years and keeps total rows out of a CSV or XLSX data table (`_TotalRows`). Version 4
writes each party role's kind in words as `<role>_kind` in place of `<role>_party_kind`. Version 5
writes a pivot's decoded `stat_var_<code_system>` cells as code dcids, describes that column as a
code and names its codes in the codes table."""


_WITHOUT_PARTY_TOTALS_KEY = "without_party_totals"
"""The rendering key `options.without_party_totals` is recorded under, present only when true."""


RENDITION_KEY = "rendition"
"""The bundle rendering's rendition token (`rendition_token`). A bare rendering has none."""


LAYOUT_KEY = "layout"
"""The bare rendering's data layout (`DATA_LAYOUT_VERSION`). A bundle has none, since its
rendition token covers the layout of the data file inside it."""


METADATA_INCOMPLETE = "incomplete"
"""The `METADATA_KEY` value of an artifact rendered without its sources' documentation or
without graph names, because the read failed."""


DATA_LAYOUT_VERSION = 5
"""The column layout of a bare data file. Bump it with any change to a bare file's columns or
cells for unchanged data and options, so a request renders a new file under a new rendering key
and cannot match one written in the old layout. Version 2 is the long layout of
`dfo_data_tools.materialise.output.projection`. Version 3 adds integer years and keeps total rows out of the main
table (`_TotalRows`): a bundle's CSV writes them to a second file, a bare CSV drops them, and an
XLSX moves them to a second sheet. Version 4 writes each party role's kind in words as
`<role>_kind` in place of `<role>_party_kind`. Version 5 writes a pivot's decoded
`stat_var_<code_system>` cells as code dcids. A rendering without `LAYOUT_KEY` predates
version 2."""


FRAME_LAYOUT = "frame"
"""The `options.layout` value that asks for a bare parquet file in the frame layout: the
frame's grammar columns as reshaped (`stat_var`, the roles, decoded `stat_var_<code_system>` axes
holding code dcids, `time_period`, `value`, `unit` with a converted unit as its JCS request text,
`measurementMethod`, `provenance`, `reporting_organisation` where the frame names a reporter,
`status`), the file machine readers parse. A selecting `columns` list keeps a present
`reporting_organisation`, the grammar's optional attribute column, which a frame read needs. Its
rendering carries `LAYOUT_KEY = FRAME_LAYOUT` from the request and no `DATA_LAYOUT_VERSION` stamp. A change to its
columns ships under a new value. A change to its cells for unchanged data and options changes
`versions.RENDER_FORMAT`, which salts the file's link key, so its rendering stays the one a caller
selects it by."""


SUMMED_READ = MintOptions(
    format="parquet",
    bundle=False,
    layout=FRAME_LAYOUT,
    groupby=GroupbyOptions(by=list(SUMMED_READ_BY), op="sum"),
)
"""The options of the summed read an analysis root of two or more StatVars makes of a frame
that states no `groupby` (`analysis_roots.implied_groupby`) when its steps name no axis: the
frame-layout file the root reads, so the read refuses as a render of that file refuses,
`unsummed_axis_values` included (`groupby.refuse_frameless_sum`)."""


def rendition_token(site: PublicSiteSettings) -> str:
    """`v<BUNDLE_LAYOUT_VERSION>-` and 12 hex characters of a SHA-256 over the bundle layout
    version and public link settings, which affect the bundle's bytes."""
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
    """The `rendering` an artefact rendered under `options` is stored, linked and matched under.

    It is `options` without unset fields (`exclude_none=True`, so a defaulted `format` or
    `bundle` always appears and an unset reshape never does) and without a false
    `without_party_totals`, so a rendering that does not leave any totals out has the key of the same
    options with no such field, plus `RENDITION_KEY` for a bundle
    and `LAYOUT_KEY = DATA_LAYOUT_VERSION` for a bare file in the long layout. A frame-layout
    request's `options` already include `LAYOUT_KEY = FRAME_LAYOUT`, so its rendering is the
    options dump as sent. The rendering key hashes this dict
    (`version_store.rendering_key`), so a layout or settings change gives new artefacts a new
    key and leaves old links matching only themselves.

    Raises:
        ValueError: `options` has an unresolved `enrichment`, which names no rendering until
            it is resolved against a version (`default_enrichment.resolve_enrichment`).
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


def incomplete_rendering(rendering: Mapping[str, object]) -> dict[str, object]:
    """The `rendering` an artefact is stored and linked under when a graph metadata read of
    its render failed: `rendering` plus `METADATA_KEY`.

    Its rendering key differs from `rendering`'s, so the artefact is linked and downloadable
    while no request's key matches it (`artifact_rendering_keys`), and the next render of
    `rendering` reads the graph again and links its artefact beside this one.
    """
    return {**rendering, METADATA_KEY: METADATA_INCOMPLETE}


def is_incomplete_rendering(rendering: Mapping[str, object]) -> bool:
    """Whether `rendering` is one `incomplete_rendering` made."""
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def artifact_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> tuple[str, ...]:
    """The rendering keys a current artefact rendered under `options` can be linked under: the
    keys (`version_store.current_rendering_keys`) of `artifact_rendering(options, site=site)`.
    The definition door's currency check, the bundle-link check and the operations poll all
    derive a request's keys here, so they narrow a version to the same rendering.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). A
    rendering that asks for a party-kind cell has two keys, salted with the digest and with
    `versions.NO_PARTY_ROLE`, and its file is linked under the one its frame's roles pick;
    any other rendering has one. The salt stays out of `artifact_rendering`, so the rendering
    a caller selects an artefact by is the same under every digest.
    """
    return current_rendering_keys(artifact_rendering(options, site=site), enrichment_digest)


def resolved_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> Callable[[Manifest], tuple[str, ...]]:
    """`artifact_rendering_keys` as a function of the version it is read on: `options`, a
    default enrichment among them, resolve against that version's coverage
    (`default_enrichment.resolve_enrichment`), so its one read also picks its rendering."""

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
    """`locations` without the files that a re-render under `enrichment_digest` has replaced.

    After a change to a party's kind a version has both generations of a file with party-kind
    cells, with equal `rendering` dicts, and a caller selecting by `rendering` takes the first
    it meets. A file is hidden when it is linked under no current key
    (`version_store.current_rendering_keys`) and a file of the same `rendering` is linked under
    one. That is the only case: a stale file with no current twin stays, so an old layout, a
    superseded or pre-rendition bundle, an incomplete file and a pinned file linked before the
    digest existed are listed unchanged. A hidden link stays downloadable by its digest.
    """
    current = [
        location.rendering_key in current_rendering_keys(location.rendering, enrichment_digest)
        for location in locations
    ]
    # A rendering identifies itself by its unsalted key: `enriched_rendering_key` with no digest.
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


def rendering_options(
    rendering: Mapping[str, object], *, site: PublicSiteSettings
) -> MintOptions | None:
    """The `MintOptions` this build renders `rendering` under, or `None` when no options do.

    `rendering` round-trips through `artifact_rendering`, so `None` covers the stored frame
    (canonical or frame1) and statistics renderings, a bundle of a superseded rendition, a
    bare file in an old layout and an incomplete rendering (`incomplete_rendering`), whose
    `METADATA_KEY` no options produce. The options of an incomplete rendering's complete
    form (`complete_rendering`) render the artefact its request named.
    """
    fields = dict(rendering)
    fields.pop(RENDITION_KEY, None)
    if fields.get(LAYOUT_KEY) == DATA_LAYOUT_VERSION:
        del fields[LAYOUT_KEY]
    try:
        options = MintOptions.model_validate(fields)
    except ValidationError:
        return None
    return options if artifact_rendering(options, site=site) == dict(rendering) else None


CANONICAL_FRAME_RENDERING: Mapping[str, object] = {"format": "frame"}
"""Fixed rendering key for the canonical frame, independent of request options. Mints with
different options therefore reuse the same `version_artifact` row for one frame's bytes."""


_FRAME1_RENDERING: Mapping[str, object] = {"format": "frame1"}
"""The rendering of the frame1 document a version stored before canonical frames holds."""


def is_canonical_frame_rendering(rendering: Mapping[str, object]) -> bool:
    """Matches the canonical frame rendering, which every version's canonical frame includes."""
    return dict(rendering) == CANONICAL_FRAME_RENDERING


def is_frame1_rendering(rendering: Mapping[str, object]) -> bool:
    """Matches the frame1 rendering of a version's stored frame1 document."""
    return dict(rendering) == _FRAME1_RENDERING


def stored_frame_location(
    locations: Sequence[StoredArtifactLocation],
) -> StoredArtifactLocation | None:
    """The version's stored frame among `locations`: its canonical frame, else its frame1
    document, else `None`. Read the bytes with `dfo_apis.datasets.store_errors.read_stored_frame`
    and the location's media type."""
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
    """The frame hash (`dfo_frame_grammar.frame_sha256`) of a stored version, in this order:
    `recorded`, the hash on its record (`StoredVersion.frame_sha256`); else the hash of the
    stored frame `read` returns, as `dfo_apis.datasets.store_errors.read_stored_frame` reads it;
    else, when `read` returns none, the digest of a frame1 document among `locations`, its
    links. Else `None`. `read` is called only when the record has no hash.

    The frame is read before the digest is taken because a frame1 document's digest is its
    frame's hash only for a whole document: one that predates a column the frame has
    (`dfo_data_tools.materialise.output.formats._FRAME1_OPTIONAL_COLUMNS`) has another. A digest names the frame
    only when no bytes are left to read."""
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
    """The servable location of the version's stored frame (`stored_frame_location`).
    Servability follows `select_servable_locations`, so a pinned location wins over a working
    one."""
    return stored_frame_location(select_servable_locations(locations, now=now))


def _configured_frame1_max_bytes() -> int:
    """The process's `Frame1DecodeSettings.frame1_decode_max_bytes`, read from the environment
    on each call, since a read reaches it only for a version recording no frame hash."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes


def linked_stored_frame(
    locations: Sequence[StoredArtifactLocation],
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    frame1_max_bytes: int | None = None,
) -> Frame | None:
    """The version's stored frame read from `artifact_store` at the first of its links
    `locations` whose object a tier still has and reads as a frame, or `None` when no tier
    has one. Its servable locations come first, then those past retention, whose objects may
    outlive it; within each, its canonical frame comes before its frame1 document
    (`stored_frame_location`). An object that does not hash to its digest is passed over as a
    missing one is, as the stored-frame reads in `current` do, and so is one that does not
    decode. Each such copy logs a WARNING (`STORED_FRAME_COPY_PASSED_OVER`).

    A frame1 copy recorded past `frame1_max_bytes`, the process's
    `Frame1DecodeSettings.frame1_decode_max_bytes` unless given, is passed over before its
    object is requested, so a later canonical copy still reads. When no other copy reads, the
    read refuses.

    The caller has a reservation priced on every copy the read may request
    (`pricing.stored_frame_compare`) before it calls this.

    Raises:
        Frame1PastDecodeBound: `bytes`, when a frame1 copy past the cap was passed over and no
            other copy reads.
        StoredFrameUnreadable: A copy does not decode as a stored frame and no later copy reads.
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
"""The event of the WARNING `linked_stored_frame` logs for each stored frame copy it passes over,
so storage corruption a later copy hides still shows."""


def _log_passed_over(
    link: StoredArtifactLocation, *, reason: str, computed_digest: str | None
) -> None:
    """Log `link` as a stored frame copy `linked_stored_frame` passed over: `reason` is
    `integrity` for an object that does not hash to its digest, with the digest it hashes to,
    or `undecodable` for one that does not decode as a frame."""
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


STATISTICS_MEDIA_TYPE = "application/vnd.apache.parquet"
"""Both `series-statistics/1` and requested Parquet use `application/vnd.apache.parquet`. Rendering
metadata identifies statistics with `{"statistics": "series"}`."""


STATISTICS_RENDERING: Mapping[str, object] = {STATISTICS_RENDERING_KEY: STATISTICS_RENDERING_VALUE}
"""Fixed rendering key for series statistics, independent of request options."""


FRAME_FILE_OPTIONS = MintOptions(format="parquet", bundle=False, layout=FRAME_LAYOUT)
"""The bare frame-layout Parquet file a derived frame stores beside its canonical frame
(`render_and_store_frame_file`), the file `?format=parquet&bundle=false&layout=frame` selects."""


def frame_file_rendering(site: PublicSiteSettings) -> dict[str, object]:
    """The rendering a frame file (`FRAME_FILE_OPTIONS`) is stored and linked under. It is
    the same under any `site`, which only a bundle's rendition token reads."""
    return artifact_rendering(FRAME_FILE_OPTIONS, site=site)


def frame_file_location(
    locations: Sequence[StoredArtifactLocation], *, site: PublicSiteSettings
) -> StoredArtifactLocation | None:
    """The version's frame file (`frame_file_rendering`) among `locations`, else `None`."""
    rendering = frame_file_rendering(site)
    return next((location for location in locations if location.rendering == rendering), None)
