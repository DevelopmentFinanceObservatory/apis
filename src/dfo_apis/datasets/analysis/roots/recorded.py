"""The renderings a dataset version's records name, read with no render (`RecordedRenderings`).

A version records the version a `groupby` sum or a party-totals cut of it made, with the minting
options, code index and render format it was made under, so a later read of the same sum or cut
finds it with no render.
"""

from __future__ import annotations

from functools import partial

from dfo_apis.datasets.analysis.roots.plans import Recorded
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import refuse_stored_mixed_latest_sum
from dfo_apis.datasets.models.manifest import ArtifactEntryModel, Manifest
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.recorded_rendering import MintingOptions, mintings_rendered_under
from dfo_apis.datasets.render.renditions import resolved_rendering_keys, servable_frame_location
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.snapshots import servable_snapshot_manifest
from dfo_apis.datasets.wire.records.versions import HeadVersion, rendering_stamp
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotRevoked,
    read_servable_version,
)


def data_artifact(manifest: Manifest) -> ArtifactEntryModel | None:
    return next((a for a in manifest.artifacts if not is_statistics_rendering(a.rendering)), None)


class RecordedRenderings:
    """The renderings a version's records name, read with no render and no write: the rendering
    recorded of a dataset version under the same options, code index and render format, and
    whether its file is served."""

    def __init__(self, *, deps: DefinitionDeps) -> None:
        self._deps = deps

    def read(self, found: Recorded | None, *, file_held: bool = False) -> Manifest | None:
        """The manifest of `found`, the recorded version `lookup` found, when it lists the file of
        its rendering. A version whose stored frame is not served serves nothing, unless a pin is
        checked against the rendering's file (`file_held`) and the version still links and serves
        it."""
        if found is None or (found.frame is None and not file_held):
            return None
        return found.manifest if data_artifact(found.manifest) is not None else None

    def lookup(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        *,
        base: Manifest,
    ) -> Recorded | None:
        """The newest version a link of the minting of `options`, a `groupby` sum or a
        party-totals cut, records as rendered from `content_version` under the serving code index
        and render format (`versions.rendering_stamp`,
        `recorded_rendering.mintings_rendered_under`). `None` for a rendering that mints nothing,
        when no version is recorded so, and when the newest one is revoked: an older recorded
        version never answers in its place. `base` is the manifest of the version
        `content_version`, whose coverage resolves a default enrichment, as the render does
        (`render_and_store`).

        Raises:
            RollupNotSummableError: `options` sums a stored `latest` frame whose window spans
                several years (`groupby.refuse_stored_mixed_latest_sum`).
        """
        deps = self._deps
        lister = deps.version_lister
        minting = MintingOptions(
            groupby=options.groupby, without_party_totals=options.without_party_totals
        )
        if lister is None or (minting.groupby is None and not minting.without_party_totals):
            return None
        refuse_stored_mixed_latest_sum(minting.groupby, base.coverage.window)
        stamp = rendering_stamp(deps.code_index.stamp.content_hash)
        recorded = next(
            (
                version
                for version in lister.list_head_versions(
                    spec_id, head_content_version=content_version
                )
                if minting
                in mintings_rendered_under(
                    version, head_content_version=content_version, code_index_stamp=stamp
                )
            ),
            None,
        )
        if recorded is None:
            return None
        keys = resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        )(base)
        return self.state(spec_id, recorded, tuple(keys))

    def state(
        self,
        spec_id: str,
        recorded: HeadVersion,
        keys: tuple[str, ...],
    ) -> Recorded | None:
        """The recorded version `recorded`, whose rendering's links are keyed by `keys`, with
        its servable state read now (`lookup`): `None` when it is revoked."""
        deps = self._deps
        now = deps.now()
        with phase("snapshot_state"):
            try:
                stored = read_servable_version(
                    deps.snapshot_reader,
                    subject_id=spec_id,
                    content_version=recorded.content_version,
                    now=now,
                )
            except SnapshotRevoked:
                return None
        frame = servable_frame_location(stored.servable, now=now)
        narrowed = partial(
            servable_snapshot_manifest,
            stored,
            id=spec_id,
            content_version=recorded.content_version,
            now=now,
            settings=deps.settings,
            rendering_keys=lambda _: keys,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            code_index=deps.code_index,
        )
        return Recorded(
            frame=frame,
            narrowed=narrowed,
        )
