"""The renderings a dataset version's records name, read with no render (`RecordedRenderings`).

Once a read has recorded the version a `groupby` sum or a party-totals cut makes, a later read
of the same dataset version with the same minting options under the same code index and render
format reads it with no render (`RecordedRenderings.rendering`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from dfo_apis.datasets.analysis.roots.plans import CarriedReads, _Effect, _Recorded, _Unserved
from dfo_apis.datasets.analysis.roots.read_effects import ReadEffects
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import refuse_stored_mixed_latest_sum
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.render.recorded_rendering import MintingOptions, mintings_rendered_under
from dfo_apis.datasets.render.render_and_store import states_move_facts
from dfo_apis.datasets.render.renditions import resolved_rendering_keys, servable_frame_location
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.render_ahead import read_recently
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.snapshots import servable_snapshot_manifest
from dfo_apis.datasets.versions.storage.version_store import rendering_key_under
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    FactsKey,
    Manifest,
    MoveFactsModel,
    facts_row_under,
    linked_move_facts,
)
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.records.versions import (
    EARLIER_RENDER_FORMATS,
    NO_PARTY_ROLE,
    SUM_RULE,
    HeadVersion,
    holds_frame_cells,
    party_role_names,
    rendering_stamp,
)
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
)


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


class RecordedRenderings:
    """The renderings a version's records name, read with no render: the rendering an
    earlier read recorded of a dataset version under the same options, code index and render
    format, its record and keys, whether its file is served, and the move facts a root
    includes. Each read marks what it read once a request (`ReadEffects`, `CarriedReads`)."""

    def __init__(
        self, *, deps: DefinitionDeps, effects: ReadEffects, carried: CarriedReads
    ) -> None:
        self._deps = deps
        self._effects = effects
        self._carried = carried

    def rendering(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        *,
        base: Callable[[], Manifest],
        revoked_under: Sequence[str],
        unserved: bool = False,
    ) -> Manifest | _Unserved | None:
        """The stored version an earlier read made of the dataset version `content_version`
        with the minting options of `options`, a `groupby` sum or a party-totals cut, for an
        analysis root read in that rendering (`RootPlanner.read_of`). It is the newest
        version a link of that minting records as rendered from `content_version` under the
        serving code index and render format (`versions.rendering_stamp`,
        `recorded_rendering.mintings_rendered_under`), listing the file of
        the rendering. `None` for a rendering that mints nothing, when no version is recorded
        so, and when the newest one cannot serve: its stored frame file is not servable, it or
        its recorded base is revoked under `revoked_under`, or it links no file of the
        rendering. The caller then renders, and an older recorded version never answers in
        place of the newest. With `unserved`, a newest version that is recorded and not revoked
        but whose stored frame or file is not served answers `_Unserved`, its version, for a
        caller that renders it later (`_deferred`), unless a file linked under it, served or
        past retention, was written in an earlier render format (`_holds_earlier_format`).

        `base` reads the dataset version `content_version` with its revocation checked under
        `revoked_under`, so a revoked dataset version answers nothing here even when the
        recorded version's record names another base. Its coverage resolves a default
        enrichment, as the render does (`current.head_rendering`). A request repeated thereby
        reads its stored answer with no render.

        A `groupby` sum of a stored `latest` frame whose window spans several years refuses
        before any recorded version is read (`groupby.refuse_stored_mixed_latest_sum`).

        Raises:
            SnapshotRevoked: `base` found the dataset version revoked.
            RollupNotSummableError: `options` sums the statistical variables of such a frame.
        """
        found = self.lookup(
            spec_id, content_version, options, base=base, revoked_under=revoked_under
        )
        recorded, effects = self.read(spec_id, content_version, found, unserved=unserved)
        self._carried.apply(effects)
        return recorded

    def read(
        self,
        spec_id: str,
        content_version: str,
        found: _Recorded | None,
        *,
        unserved: bool,
        file_held: bool = False,
    ) -> tuple[Manifest | _Unserved | None, tuple[_Effect, ...]]:
        """What `found`, the recorded version `lookup` found for `content_version`,
        serves (`rendering`), beside the writes a read of it makes, not yet made, so
        a root that pins a file has its verdict before any of them (`RootPlanner.pinned_link`): the read marked
        (`ReadEffects.read_marked`, `ReadEffects.unserved_marked`) and the files it reads renewed (`ReadEffects.renewals`).
        A version whose stored frame is not served serves nothing, unless a pin is checked
        against the rendering's file (`file_held`) and the version still links and serves
        it."""
        if found is None:
            return None, ()
        deps, recorded, stored, frame = self._deps, found.version, found.stored, found.frame
        # A version an earlier render format wrote renders another version now, so only a
        # version of the serving format is read before its rendering is made again. Its files
        # past retention say so as well as the ones still served.
        unserved = unserved and not _holds_earlier_format(
            [*stored.servable, *stored.aged_out],
            enrichment_digest=deps.code_index.enrichment_digest,
        )
        marked = (
            self._effects.unserved_marked(spec_id, content_version, recorded, found.keys)
            if unserved
            else ()
        )
        left = _Unserved(recorded.content_version, found.keys) if unserved else None
        # The manifest is built only for a version that serves its frame or a checked pin.
        artifact = None if frame is None and not file_held else _data_artifact(found.manifest)
        if frame is None and artifact is None:
            return left, marked
        if artifact is None:
            assert frame is not None, "a version with no file of the rendering serves its frame"
            # The frame is served though the rendering's file is not, so the frame a later
            # render reads is renewed as a served rendering's is.
            return left, (
                *self._effects.renewals(spec_id, recorded.content_version, frame),
                *marked,
            )
        rendering = dict(artifact.rendering)
        last_read = next(
            (
                link.read_at.get(content_version)
                for link in recorded.links
                if dict(link.rendering) == rendering
            ),
            None,
        )
        read = (
            ()
            if read_recently(last_read, now=found.now)
            else self._effects.read_marked(spec_id, content_version, found.manifest)
        )
        renewed = self._effects.renewals(
            spec_id,
            recorded.content_version,
            *(() if frame is None else (frame,)),
            *(loc for loc in stored.servable if dict(loc.rendering) == rendering),
        )
        return found.manifest, (*read, *renewed)

    def lookup(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        *,
        base: Callable[[], Manifest],
        revoked_under: Sequence[str],
    ) -> _Recorded | None:
        """The newest version a link of the minting of `options` records as rendered from
        `content_version` under the serving code index and render format, read with no write
        (`rendering` makes the writes a read of it makes). `None` for a rendering
        that mints nothing, when no version is recorded so, and when it is revoked under
        `revoked_under`.

        Raises:
            SnapshotRevoked: `base` found the dataset version revoked.
        """
        deps = self._deps
        lister = deps.version_lister
        minting = MintingOptions(
            groupby=options.groupby, without_party_totals=options.without_party_totals
        )
        if lister is None or (minting.groupby is None and not minting.without_party_totals):
            return None
        refuse_stored_mixed_latest_sum(minting.groupby, base().coverage.window)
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
        )(base())
        return self.state(spec_id, recorded, tuple(keys), revoked_under=revoked_under)

    def state(
        self,
        spec_id: str,
        recorded: HeadVersion,
        keys: tuple[str, ...],
        *,
        revoked_under: Sequence[str],
    ) -> _Recorded | None:
        """The recorded version `recorded`, whose rendering's links are keyed by `keys`, with
        its servable state read now (`lookup`): `None` when it is revoked under
        `revoked_under`."""
        deps = self._deps
        now = deps.now()
        with phase("snapshot_state"):
            try:
                stored = read_servable_version(
                    deps.snapshot_reader,
                    subject_id=spec_id,
                    content_version=recorded.content_version,
                    now=now,
                    revoked_under=revoked_under,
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
        return _Recorded(
            version=recorded,
            keys=keys,
            stored=stored,
            frame=frame,
            narrowed=narrowed,
            now=now,
        )

    def linked_facts(
        self,
        spec_id: str,
        content_version: str,
        rendering_keys: Sequence[str],
        options: Mapping[str, Any],
    ) -> tuple[MoveFactsModel | None, bool]:
        """The move facts stored for the file the link of `rendering_keys` of `{spec_id,
        content_version}` links, whether or not it is still stored, under the serving key: the
        serving index's facts stamp and the version's judged digest
        (`move_facts.stored_judged`, `manifest_models.facts_row_under`), else `None`, and
        whether no row is stored under that key, which a refill may yet make a read of facts
        (`ResolvedRoot.facts_unread`). The version and its links are read in one transaction.
        A rendering of `options` that states no move facts (`render.states_move_facts`) reads
        no link."""
        if not rendering_keys or not states_move_facts(MintOptions.model_validate(options)):
            return None, False
        state = self._deps.snapshot_reader.read_version_state(spec_id, content_version)
        if state is None:
            return None, False
        location = next(
            (location for location in state.locations if location.rendering_key in rendering_keys),
            None,
        )
        judged = stored_judged(state.version)
        if location is None or judged is None:
            return None, False
        row = facts_row_under(
            location.move_facts,
            FactsKey(stamp=self._deps.facts_stamp, judged=judged),
        )
        facts = linked_move_facts(row, subject_id=spec_id, artifact_digest=location.artifact_digest)
        return facts, row is None
