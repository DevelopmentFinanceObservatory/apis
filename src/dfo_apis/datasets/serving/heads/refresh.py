"""Refresh a recorded frame under its stored rendering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.render.recorded_rendering import (
    MintingOptions,
    RenderingNotRecorded,
    StoredRendering,
    frame_options,
    head_mintings,
    recorded_mintings,
    recorded_party_cut,
    records_plain_file,
    rendering_of,
)
from dfo_apis.datasets.render.renditions import servable_frame_location
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.heads import (
    serve_spec,
    served_spec,
)
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    OperationSubmitted,
)
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.serving.reads.frame_rendering import (
    head_rendering,
)
from dfo_apis.datasets.serving.reads.stored_reads import (
    load_stored,
)
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound, SnapshotReader
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.wire.problem import Refusal

_DERIVED_SPEC_ID_PREFIX = "ops_"


class FramePair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str


class FrameCurrent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["current"] = "current"
    frame: FramePair = Field(description="the named frame, which is its rendering's current one")


class FrameMoved(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["moved"] = "moved"
    frame: FramePair = Field(description="the current frame of the named frame's rendering")


class FramePending(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending"] = "pending"
    operation_id: str = Field(description="the queued rebuild, pollable on the operations route")
    retry_after_s: float = Field(description="seconds to wait before calling again")


def stored_rendering(
    *, spec_id: str, content_version: str, snapshot_reader: SnapshotReader
) -> StoredRendering:
    """Resolve a stored dataset frame's rendering from its version record and linked files
    (`recorded_rendering.rendering_of`).

    A version is recorded under each rendering a file linked under it records, and a raw
    version under the plain rendering too when it links a plain file or no file of minting
    options. A version recorded under several is `ambiguous` and refreshes as the first of its
    `renderings`: the plain one when recorded, else the first minting options by
    `recorded_rendering.ordered_mintings`. The refresh answers it only while all of them render
    the current data as one frame. The registration of `spec_id` is not checked.

    Raises:
        SnapshotNotFound: The dataset has no version at `content_version`.
        RenderingNotRecorded: The version is derived and its linked files record no minting
            options.
    """
    version = snapshot_reader.read_version(spec_id, content_version)
    if version is None:
        raise SnapshotNotFound(id=spec_id, content_version=content_version)
    return rendering_of(
        spec_id=spec_id,
        version=version,
        renderings=[
            location.rendering
            for location in snapshot_reader.read_artifact_locations(spec_id, content_version)
        ],
    )


def refresh_can_answer(*, stored: StoredRendering, target: StoredRendering) -> bool:
    """Whether a frame resolved as `target` is one the refresh of a frame resolved as `stored`
    answers with, for some state of the same dataset's data. The render routes accept a dataset
    target by this rule, so they draw a card on every frame its refresh returns and on no
    other.

    The refresh answers with the frame every rendering `stored` is recorded under makes from the
    head, and links a file of each of its minting options under that frame. A plain rendering
    makes the raw head, so a `stored` recording it answers with a raw version alone. Each of
    `stored.mintings` makes a derived version recording it, or the raw head when it leaves the
    frame unchanged and its file is linked there. So the target is a frame recording every one
    of `stored.mintings`, and a raw one when `stored` records the plain rendering.
    """
    if None in stored.renderings and target.collapsed:
        return False
    return all(minting in target.mintings for minting in stored.mintings)


class _DerivedVersions:
    """The dataset's versions made from one head: those a file linked under them, or their
    record, says one of their mintings made from it (`recorded_rendering.head_mintings`), read with a query by that
    head (`VersionLister.list_head_versions`) on the first lookup after `reread`, and the version
    this refresh's renders and rebuild last made from it with each minting. A lookup of another
    head starts over. `named` is the refreshed frame's version, which a lookup puts first among
    the versions recorded under a minting, else `None` when the frame is read under another id."""

    def __init__(self, *, spec_id: str, named: str | None, deps: DefinitionDeps) -> None:
        self._spec_id = spec_id
        self._named = named
        self._deps = deps
        self._head: str | None = None
        self._made: dict[MintingOptions, str] = {}
        self._listed: list[tuple[list[MintingOptions], str]] | None = None

    def _at(self, head_content_version: str) -> None:
        if self._head != head_content_version:
            self._head = head_content_version
            self._made = {}
            self._listed = None

    def _recorded(self, head_content_version: str) -> list[tuple[list[MintingOptions], str]]:
        if self._listed is None:
            lister = self._deps.version_lister
            self._listed = (
                [
                    (
                        head_mintings(version, head_content_version=head_content_version),
                        version.content_version,
                    )
                    for version in lister.list_head_versions(
                        self._spec_id, head_content_version=head_content_version
                    )
                ]
                if lister is not None
                else []
            )
        return self._listed

    def recorded(self, *, base_content_version: str, minting: MintingOptions) -> str | None:
        """The stored version made from `base_content_version` with `minting`: the one this
        refresh last made from it, else the named version when the read records it under
        `minting`, else the newest the read records under it, or `None`."""
        self._at(base_content_version)
        made = self._made.get(minting)
        if made is not None:
            return made
        candidates = [
            cv for mintings, cv in self._recorded(base_content_version) if minting in mintings
        ]
        if self._named in candidates:
            return self._named
        return next(iter(candidates), None)

    def add(
        self, *, base_content_version: str, minting: MintingOptions, content_version: str
    ) -> None:
        """A render or rebuild of this refresh made `content_version` from
        `base_content_version` with `minting`, replacing what it made with `minting` before."""
        self._at(base_content_version)
        self._made[minting] = content_version

    def reread(self) -> None:
        """Read the recorded versions again on the next lookup, keeping what this refresh made,
        so a lookup sees what another caller recorded meanwhile."""
        self._listed = None


@dataclass(frozen=True)
class _Frame:
    """A stored frame with a servable stored frame file, read without its artefacts, and the
    renderings of the files linked under its version when it was read."""

    manifest: Manifest
    renderings: tuple[Mapping[str, object], ...]

    @property
    def content_version(self) -> str:
        return self.manifest.content_version


def servable_frame(*, spec_id: str, content_version: str, deps: DefinitionDeps) -> _Frame | None:
    """The stored frame at `content_version`, or `None` when no servable stored frame file is
    linked under it. Presentation loads a frame from that file, so an expired one makes the
    frame unloadable there (`missing_rendering`)."""
    locations = deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
    if servable_frame_location(locations, now=deps.now()) is None:
        return None
    return _Frame(
        manifest=load_stored(
            subject_id=spec_id, content_version=content_version, deps=deps, include_artifacts=False
        ),
        renderings=tuple(location.rendering for location in locations),
    )


def rendering_frame(
    *,
    spec_id: str,
    head_content_version: str,
    minting: MintingOptions | None,
    derived: _DerivedVersions,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
) -> _Frame | None:
    """The stored frame of the `minting` rendering under the head, or of the plain rendering
    when `minting` is `None`, answered only while its stored frame file is servable
    (`servable_frame`). The plain frame is the head. A derived rendering is the derived version
    on record under the head (`derived`); with none on record, or with that version's frame file
    expired, the rendering is made from the head's stored frame, as a head-hit groupby read makes
    it. A version on record whose record identifies the head as its base replays the party-totals cut
    its trace records (`recorded_rendering.recorded_party_cut`), so it renders to its version
    whatever the code index and the cut's rule now decide. That trace has the cut its base
    computed, so at any other head, and with none on record, the cut is derived afresh. A
    rendering with a separate version is recorded under it with its canonical frame, and one
    that leaves the frame unchanged is linked under the head. `None` sends the caller to a
    rebuild: the head's frame file has expired or cannot render it."""
    if minting is None:
        return servable_frame(spec_id=spec_id, content_version=head_content_version, deps=deps)
    recorded = derived.recorded(base_content_version=head_content_version, minting=minting)
    recorded_cut = None
    if recorded is not None:
        stored = servable_frame(spec_id=spec_id, content_version=recorded, deps=deps)
        if stored is not None:
            return stored
        version = deps.snapshot_reader.read_version(spec_id, recorded)
        if version is not None and version.base_content_version == head_content_version:
            recorded_cut = recorded_party_cut(version)
    rendered = head_rendering(
        subject_id=spec_id,
        content_version=head_content_version,
        deps=deps,
        options=frame_options(minting),
        trace_id=trace_id,
        coverage_snapshot=coverage_snapshot,
        recorded_cut=recorded_cut,
    )
    if rendered is None:
        return None
    # A recorded version made again as the head is noted too, so this refresh renders that
    # minting from the head once.
    if recorded is not None or rendered.content_version != head_content_version:
        derived.add(
            base_content_version=head_content_version,
            minting=minting,
            content_version=rendered.content_version,
        )
    return servable_frame(spec_id=spec_id, content_version=rendered.content_version, deps=deps)


def _records_every(
    renderings: Iterable[Mapping[str, object]],
    *,
    rendering: StoredRendering,
    base_content_version: str,
    collapsed: bool,
) -> bool:
    """Whether a version linking files of `renderings` is one the refresh of `rendering` answers
    with (`refresh_can_answer`), derived from `base_content_version` when `collapsed`, and links
    a plain file when the plain rendering is one of `rendering`'s, so every rendering it is
    recorded under makes that version."""
    renderings = list(renderings)
    target = StoredRendering(
        base_content_version=base_content_version,
        collapsed=collapsed,
        mintings=tuple(recorded_mintings(renderings)),
    )
    return refresh_can_answer(stored=rendering, target=target) and (
        None not in rendering.renderings or records_plain_file(renderings)
    )


def agreed_frame(
    *,
    spec_id: str,
    content_version: str,
    head_content_version: str,
    rendering: StoredRendering,
    derived: _DerivedVersions,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    rebuilt: bool = False,
) -> _Frame | None:
    """The stored frame every rendering `rendering` is recorded under makes from the head, with
    a file of each linked under it, or `None` when one of them cannot be made from the head's
    frame (`rendering_frame`), which sends the caller to a rebuild. `content_version` is the
    named frame's, and `rebuilt` says the head is the raw version this call's rebuild
    materialised.

    Every rendering is made from the head with the current code index, the first being the one
    the frame refreshes as. A frame recorded under one rendering is that rendering's frame. With
    several, each rendering is looked up by the head that made it (`_DerivedVersions`) even when
    its file is already linked under the first one's frame, since that file may have been made
    from another head. A plain file is linked under the head unless one is, and the frame
    answers once every rendering made the same version and that version links a file of each.
    Each check reads the files the frame's read listed. When the plain rendering is one of
    them, the head is servable, so a rendering that cannot be made from it refuses rather than
    rebuilds.

    Raises:
        RenderingNotRecorded: The renderings make different frames, their files did not all
            link under the one they make, or, with the plain rendering among them, one cannot
            be made from the servable head (`unmade_at_head`), or from the version the rebuild
            materialised when `rebuilt` (`unmade`).
    """
    renderings = rendering.renderings

    def frame_of(minting: MintingOptions | None) -> _Frame | None:
        return rendering_frame(
            spec_id=spec_id,
            head_content_version=head_content_version,
            minting=minting,
            derived=derived,
            deps=deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
        )

    def refusal(*, unmade: bool = False) -> RenderingNotRecorded:
        return RenderingNotRecorded(
            spec_id=spec_id,
            content_version=content_version,
            renderings=len(renderings),
            unmade=unmade and rebuilt,
            unmade_at_head=unmade and not rebuilt,
            plain=None in renderings,
        )

    frame = frame_of(renderings[0])
    if frame is None or len(renderings) == 1:
        return frame
    linked = list(frame.renderings)
    for other in renderings[1:]:
        made = frame_of(other)
        if made is None:
            # With the plain rendering first, `frame` is the servable head, so the rendering
            # cannot be made from a frame a rebuild would only make again.
            if None in renderings:
                raise refusal(unmade=True)
            return None
        if made.content_version != frame.content_version:
            raise refusal()
        # A later read lists every file linked under the version by the time it ran.
        linked = list(made.renderings)
    # The plain rendering, when recorded, is the first, so `frame` is the head.
    if None in renderings and not records_plain_file(frame.renderings):
        plain = head_rendering(
            subject_id=spec_id,
            content_version=head_content_version,
            deps=deps,
            options=frame_options(None),
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
        )
        if plain is not None:
            linked += [artifact.rendering for artifact in plain.artifacts]
    if not _records_every(
        linked,
        rendering=rendering,
        base_content_version=head_content_version,
        collapsed=frame.content_version != head_content_version,
    ):
        raise refusal()
    return frame


def answer_frame_refresh(
    *,
    spec_id: str,
    content_version: str,
    deps: DefinitionDeps,
    trace_id: str | None,
    recorded: StoredRendering | None = None,
) -> FrameCurrent | FrameMoved | FramePending:
    """Answer the refresh of one dataset frame. Runs on the refresh door's executor.

    The named frame's records are read under the id that names it, so a frame recorded under a
    posted id that is not its served id keeps resolving. The head, any rebuild, and the answer
    use the served id (`kinds.spec_id.resolve_served_definition`), so such a frame answers
    `moved` to its served dataset's current frame.

    `recorded` is the frame's rendering as a card revision recorded it when the card was made
    (`presentation.component_revision.frame_rendering`, read by `StoredRendering.from_record`).
    With it the refresh answers under that rendering and reads no rendering from the frame's
    records, so a file of another rendering linked later under the named version changes
    nothing, as on the render routes (`refresh_can_answer`). Without it the rendering is the
    one `stored_rendering` reads today.

    Raises:
        RenderingNotRecorded: The renderings the frame is recorded under make different
            frames from the current data; with the plain rendering among them, one cannot be
            made from the servable head, with no rebuild; or, after a rebuild, one of them
            cannot be made from the raw version it materialised, or they agree on a version
            other than the one it served.
    """
    with phase("resolve"):
        served = served_spec(spec_id=spec_id, deps=deps, trace_id=trace_id)
        rendering = (
            recorded
            if recorded is not None
            else stored_rendering(
                spec_id=spec_id,
                content_version=content_version,
                snapshot_reader=deps.snapshot_reader,
            )
        )
    named_spec_id, spec_id = spec_id, served.spec_id
    minting = rendering.refreshes_as
    derived = _DerivedVersions(
        spec_id=spec_id,
        named=content_version if named_spec_id == spec_id else None,
        deps=deps,
    )
    # The (head, version) pairs `agreed_frame` found every rendering makes from that head, so
    # `_answer` checks only a frame no head read agreed on at the head it was served from.
    agreed: set[tuple[str, str]] = set()

    def _agreed(
        head_content_version: str, coverage_snapshot: CoverageSnapshot, *, rebuilt: bool = False
    ) -> _Frame | None:
        frame = agreed_frame(
            spec_id=spec_id,
            content_version=content_version,
            head_content_version=head_content_version,
            rendering=rendering,
            derived=derived,
            deps=deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            rebuilt=rebuilt,
        )
        if frame is not None:
            agreed.add((head_content_version, frame.content_version))
        return frame

    def _load_head_frame(
        head_content_version: str, coverage_snapshot: CoverageSnapshot
    ) -> Manifest | None:
        """The stored frame of this rendering under the head, read without its artefacts. The
        named frame answers while the head made it with each rendering (`_DerivedVersions`)."""
        if (
            not rendering.ambiguous
            and minting is not None
            and not rendering.collapsed
            and named_spec_id == spec_id
            and head_content_version == content_version
        ):
            # Case 1 of the rule: the named raw version is the head, and a file of the minting
            # is linked under it.
            stored = servable_frame(spec_id=spec_id, content_version=content_version, deps=deps)
            if stored is not None:
                return stored.manifest
        # A head read after another caller's rebuild sees what that rebuild recorded.
        derived.reread()
        frame = _agreed(head_content_version, coverage_snapshot)
        return frame.manifest if frame is not None else None

    # The raw version this call's rebuild materialised, set by `serve_spec`.
    materialised: str | None = None

    def _note_materialised(content_version: str) -> None:
        nonlocal materialised
        materialised = content_version

    def _answer(current_content_version: str) -> FrameCurrent | FrameMoved:
        # A frame recorded under several renderings answers `current` only once every
        # rendering makes the named version, as it answers `moved` only once they agree.
        if rendering.ambiguous and materialised is None:
            # With no rebuild of this call, a head read answered, which agreed on the frame; a
            # frame none agreed on is not established as one rendering.
            if not any(version == current_content_version for _, version in agreed):
                raise RenderingNotRecorded(
                    spec_id=spec_id,
                    content_version=content_version,
                    renderings=len(rendering.renderings),
                    plain=None in rendering.renderings,
                )
        elif rendering.ambiguous and (materialised, current_content_version) not in agreed:
            # A rebuild of this call served the frame, so the renderings are checked against
            # the raw version it materialised, whether or not that became the head, unless a
            # head read agreed on the frame there.
            head_content_version = cast(str, materialised)
            derived.reread()
            if minting is not None and current_content_version != head_content_version:
                derived.add(
                    base_content_version=head_content_version,
                    minting=minting,
                    content_version=current_content_version,
                )
            made = _agreed(head_content_version, deps.coverage.snapshot(), rebuilt=True)
            if made is None or made.content_version != current_content_version:
                raise RenderingNotRecorded(
                    spec_id=spec_id,
                    content_version=content_version,
                    renderings=len(rendering.renderings),
                    agreed_on=made.content_version if made is not None else None,
                    unmade=made is None,
                    plain=None in rendering.renderings,
                )
        frame = FramePair(spec_id=spec_id, content_version=current_content_version)
        if (spec_id, current_content_version) == (named_spec_id, content_version):
            return FrameCurrent(frame=frame)
        return FrameMoved(frame=frame)

    try:
        manifest = serve_spec(
            stored=served,
            options=rendering.options,
            trigger="refresh",
            deps=deps,
            trace_id=trace_id,
            load_head=_load_head_frame,
            on_materialised=_note_materialised,
        )
    except OperationSubmitted as submitted:
        operation = submitted.operation
    else:
        return _answer(manifest.content_version)
    if operation.state == "failed":
        raise RefreshRebuildFailed(
            operation_id=operation.id,
            refusal_code=operation.refusal_code,
            refusal=operation.refusal,
        )
    return FramePending(
        operation_id=operation.id, retry_after_s=OPERATION_SUBMIT_RETRY_AFTER_MS / 1000
    )


class FrameNotRefreshable(Refusal):
    """The named frame is a derived frame. Maps to `frame_not_refreshable` (422)."""

    code = "frame_not_refreshable"

    def __init__(self, *, spec_id: str) -> None:
        super().__init__(
            f"{spec_id!r} is a derived frame; only a dataset frame (`spec_`) is refreshed here"
        )
