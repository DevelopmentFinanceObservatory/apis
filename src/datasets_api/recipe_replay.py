"""Stored recipes computed again on their own root versions, storing nothing.

`StoredRootSource` is an `analysis.RootSource` that reads only what the stores already hold: a
root read with no `columns` is its version's stored frame, and a root read with `columns` is
the frame-layout file of those columns its version links in the render format and code index
the root's recorded frame pair names, so a file a later format rendered is never read under an
earlier pair; a root record carrying `artifact_digest` reads the file of those bytes. A root
is read by the options its frame was read with (`root_options.read_options`): the
`read_options` `maintenance normalise-recipes` recorded where it rewrote the root's `options`,
else its `options`, so a rewritten request never moves the file a replay reads. A version with
no record answers `RootNotStored`, a frame or file the version no longer holds `RootExpired`,
and a frame pair named under no format this build knows `RootRenderingUnreadable`.
A root read from a stored frame1 document past `StoredRootSource.frame1_max_bytes` refuses
`over_ceiling` (`bytes`) when it is located, before any root is read, and each root carries the
rows its version's coverage records, so `analysis.locate_roots` checks the run's root-row cap
first.
It renders nothing and refreshes nothing, so a run through it writes to no store. It serves
expanded recipe roots alone, the dataset roots each recipe it reads names
(`replay_verdict.recorded_roots`), kept with their records as `recipe` reads them; a Spec root,
which the runner would serve by building it, raises `RootRenderingUnreadable`.

`replay_recipe` computes one stored recipe again through the runner's own path
(`analysis.compute_analysis` on the derived root alone, `latest` false) and compares the
result's frame `cv_` and output digest with the stored frame's. The stored frame's digest names
the variables its operations wrote by the stored tree over the roots the run read, each stored
root matched to the root the run read under the same record
(`output_digest.minted_variable_names`), so a run that reads no root or computes nothing
reports the stored frame's `cv_` alone. `Replay.read_options_roots` counts the roots it
located by a recorded `read_options`. Its `Replay.outcome` is one of:

- `equal`: both match, and no root of the recipe is marked `RENDERING_SHARED`;
- `rendering_unproven`: both match, but a root of the recipe is marked `RENDERING_SHARED`, so
  its recorded options may be another request's and which rendering the stored frame was
  computed from cannot be proved; `detail` names those roots. It signs nothing off;
- `differs`: either differs, or the runner refuses or fails on a recipe whose roots and stored
  frame it read, an output past the rows the publish door stores (`analysis_output_rows`)
  included, since the stored output, published under that cap, holds fewer;
- `roots_unreadable`: a root version or its frame is no longer held, the recipe reads a root
  with options the runner does not read, or its verdict refuses a run storing nothing
  (`replay_verdict.recorded_roots`: a body the runner does not walk, or a root stating a scope
  `normalise-recipes` has not cleared);
- `over_ceiling`: the runner refuses past a bound before anything is compared, a tree past the
  node cap (`analysis_nodes`), roots past the root-row cap (`analysis_root_rows`), or a root
  stored as a frame1 document past the decode bound (`bytes`), its `detail` naming the ceiling
  kind;
- `frame_unreadable`: the stored frame itself is no longer held.

`recipe_family` sorts a recipe as `compare` when any of its steps is a `compare`, else `sum_of`
when any is a `sum_of`, else `other`, since those two verbs pair their sides by role and their
counts are read apart.
"""

from __future__ import annotations

import functools
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from dfo_frame_grammar import Frame

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactNotFoundError
from dataset_store.clock import Clock
from dataset_store.snapshot import (
    ManifestFacts,
    SnapshotReader,
    StoredArtifactLocation,
    select_servable_locations,
)
from datasets_api.analysis import (
    AnalysisRequest,
    AnalysisTooLarge,
    Computed,
    DatasetRoot,
    DerivedRoot,
    FrameUnavailable,
    Latest,
    LocatedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    ResolvedRoot,
    RootExpired,
    RootNotStored,
    RootRenderingUnreadable,
    SpecRoot,
    compute_analysis,
)
from datasets_api.analysis_roots import frame_from_frame_layout, frame_ref_under
from datasets_api.derived import root_rendering
from datasets_api.mint_models import MintOptions
from datasets_api.output_digest import minted_variable_names, output_digest
from datasets_api.recipe_store import RENDERING_SHARED, RecipeReader
from datasets_api.render import (
    artifact_rendering,
    complete_rendering,
    is_statistics_rendering,
    refuse_frame1_past_decode_bound,
    stored_frame_location,
)
from datasets_api.replay_verdict import recorded_roots
from datasets_api.root_options import READ_OPTIONS, filled_options, read_options
from datasets_api.store_errors import read_stored_frame
from datasets_api.version_store import rendering_key_under
from datasets_api.versions import KNOWN_RENDER_FORMATS, KNOWN_SUM_RULES, NO_PARTY_ROLE
from dfo_analysis_engine.calls import derive_frame_content_version
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.recipe import derived_nodes
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_platform.config import PublicSiteSettings
from materialise.errors import OverCeilingError

# A frame-layout file's rendering holds no site setting, which only a bundle's names.
_NO_SITE = PublicSiteSettings(public_site_url="https://dfo.invalid")


@dataclass(frozen=True, kw_only=True)
class _Located:
    """What `StoredRootSource.read` reads: a linked frame-layout file, or the stored frame."""

    location: StoredArtifactLocation
    frame_layout: bool


@dataclass(kw_only=True)
class StoredRootSource:
    """`analysis.RootSource` over what the stores hold, for one replay, since it keeps the
    root records of the recipe it expands. `frame1_max_bytes` is Datasets'
    `frame1_decode_max_bytes` (`config.Frame1DecodeSettings`), the largest frame1 document a
    read decodes. See the module docstring."""

    snapshot_reader: SnapshotReader
    artifact_store: ArtifactStore
    recipes: RecipeReader
    now: Clock
    frame1_max_bytes: int
    _records: list[tuple[DatasetRoot, Mapping[str, Any]]] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        """None: a replay computes a stored recipe's op-specs as stored, so a filter value
        on a breakdown column matches only the cells its root frames hold as written."""
        return None

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        """The stored recipe of `{spec_id, content_version}`, or `None`. A recipe whose roots a
        run storing nothing reads (`replay_verdict.recorded_roots`) comes back with each root's
        `options` as it was read (`_as_read`), so the runner names each root by the file it
        read, two roots rewritten to one request among them, and `resolve` finds its record."""
        record = self.recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        if record is None:
            return None
        body = cast("Mapping[str, Any]", record.body)
        if not isinstance(recorded_roots(body), tuple):
            # The runner refuses it by its verdict.
            return body
        read = {**body, "roots": [_as_read(root) for root in body["roots"]]}
        roots = recorded_roots(read)
        if isinstance(roots, tuple):
            self._records.extend(zip(roots, body["roots"], strict=True))
        return read

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """`root` as its stored recipe's record names it. A recipe's roots carry no path words
        (`analysis.PlannedRoot`), so `path_words` and `codes` stay `None`."""
        record = next((held for seen, held in self._records if seen == root), None)
        if record is None or latest:
            raise RootRenderingUnreadable(
                spec_id=root.spec_id,
                content_version=getattr(root, "content_version", ""),
                reason="only a stored recipe's own root versions are read",
            )
        dataset = FrameRef.model_validate(record["dataset"])
        spec_id, content_version = dataset.spec_id, dataset.content_version
        state = self.snapshot_reader.read_version_state(spec_id, content_version)
        if state is None:
            raise RootNotStored(
                spec_id=spec_id, content_version=content_version, reason="no such version is stored"
            )
        servable = select_servable_locations(state.locations, now=self.now())
        read = _as_read(record)
        options = read["options"]
        columns = options.get("columns") or ()
        if columns:
            location = _recorded_file(read, servable)
            if location is None:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason=(
                        "no frame-layout file of its rendering in the render format and code "
                        "index its frame names is held"
                    ),
                )
        else:
            location = stored_frame_location(servable)
            if location is None:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason="no frame of its rendering is held",
                )
        facts = state.version.facts
        return ResolvedRoot(
            frame=FrameRef.model_validate(record["frame"]),
            dataset=dataset,
            record=record,
            rendering=root_rendering(options),
            rows=cast(int, facts.coverage["rows"]) if isinstance(facts, ManifestFacts) else None,
            source=_Located(location=location, frame_layout=bool(columns)),
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root`, whose location is read as it resolves, with a stored frame1 document past
        `frame1_max_bytes` refused on its recorded size.

        Raises:
            OverCeilingError: `bytes`, for a frame1 document past the bound.
        """
        located = root.source
        assert isinstance(located, _Located)
        if not located.frame_layout:
            refuse_frame1_past_decode_bound(located.location, max_bytes=self.frame1_max_bytes)
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        located = root.source
        assert isinstance(located, _Located)
        data = self._bytes(
            located.location,
            spec_id=root.dataset.spec_id,
            content_version=root.dataset.content_version,
        )
        if located.frame_layout:
            return frame_from_frame_layout(data)
        return read_stored_frame(
            data,
            media_type=located.location.media_type,
            digest=located.location.artifact_digest,
        )

    def _bytes(
        self, location: StoredArtifactLocation, *, spec_id: str, content_version: str
    ) -> bytes:
        try:
            return self.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except ArtifactNotFoundError:
            raise RootExpired(
                spec_id=spec_id, content_version=content_version, reason="its bytes are gone"
            ) from None

    def stored_output(self, *, spec_id: str, content_version: str) -> Frame | None:
        """The stored frame of the derived version, or `None` when it is no longer held."""
        state = self.snapshot_reader.read_version_state(spec_id, content_version)
        if state is None:
            return None
        location = stored_frame_location(select_servable_locations(state.locations, now=self.now()))
        if location is None:
            return None
        try:
            data = self._bytes(location, spec_id=spec_id, content_version=content_version)
        except RootExpired:
            return None
        return read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        )


def _as_read(record: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe root record `record` with `options` stating the file its frame was read from
    (`root_options.read_options`), which every read of the root locates by."""
    return {**record, "options": read_options(record)}


def _recorded_file(
    record: Mapping[str, Any], servable: Sequence[StoredArtifactLocation]
) -> StoredArtifactLocation | None:
    """The frame-layout file `record`, a root record as read (`_as_read`) with `columns`,
    read: one of its rendering linked under the key of the render format and code index its
    frame is named by, or `None` when none is held.

    The frame's pair is the only record of the format its file was written in and the rule its
    sums were added by: it is `analysis_roots.frame_ref_under` of the record's options and
    `enrichment_stamp` under one of `versions.KNOWN_RENDER_FORMATS` and one of
    `versions.KNOWN_SUM_RULES`, `None` for either on a root named before the pair carried it,
    so a recipe recorded before a format or sum rule change reads a file linked under that
    format and rule, the file it read. A record whose `enrichment_stamp` is set read a file
    linked under that digest; one without read a file linked under no digest or
    `NO_PARTY_ROLE` (`versions.link_digest`). The newest file matched is read.

    A record carrying `artifact_digest` names its frame by the digest of the file it read
    (data-mcp's `frame_ref_for`), a pair no format here reproduces, so it reads the file of its
    rendering holding those bytes and its pair is not checked.

    Raises:
        RootRenderingUnreadable: The frame's pair is that of no known format, on a record
            without `artifact_digest`, or its options state a file the runner does not read
            (`root_options.filled_options`), which its verdict refuses first.
    """
    options = record.get("options") or {}
    dataset = FrameRef.model_validate(record["dataset"])
    # The members the record leaves out take the route's defaults, where the runner reads them
    # (`root_options.record_rendering`), so a data-mcp record stating the rendering alone reads
    # the frame-layout Parquet file it read. The members it states keep their order, which the
    # file it read was linked under.
    filled = filled_options(options)
    if filled is None:
        raise RootRenderingUnreadable(
            spec_id=dataset.spec_id,
            content_version=dataset.content_version,
            reason="its options state a file the runner does not read",
        )
    wanted = artifact_rendering(MintOptions.model_validate(filled), site=_NO_SITE)
    if (artifact_digest := record.get("artifact_digest")) is not None:
        return next(
            (
                location
                for location in servable
                if location.artifact_digest == artifact_digest
                and not is_statistics_rendering(location.rendering)
                and complete_rendering(location.rendering) == wanted
            ),
            None,
        )
    stamp = record.get("enrichment_stamp")
    frame = FrameRef.model_validate(record["frame"])
    named_under = next(
        (
            (render_format, sum_rule)
            for render_format in (*KNOWN_RENDER_FORMATS, None)
            for sum_rule in KNOWN_SUM_RULES
            if frame_ref_under(
                spec_id=dataset.spec_id,
                content_version=dataset.content_version,
                columns=options["columns"],
                groupby=options.get("groupby"),
                without_party_totals=options.get("without_party_totals") is True,
                enrichment_stamp=stamp,
                render_format=render_format,
                sum_rule=sum_rule,
            )
            == frame
        ),
        None,
    )
    if named_under is None:
        raise RootRenderingUnreadable(
            spec_id=dataset.spec_id,
            content_version=dataset.content_version,
            reason=(
                "its frame is named under a render format or sum rule this runner does not read"
            ),
        )
    render_format, sum_rule = named_under
    digests = (stamp,) if stamp is not None else (None, NO_PARTY_ROLE)
    files = [
        location
        for location in servable
        if not is_statistics_rendering(location.rendering)
        and complete_rendering(location.rendering) == wanted
        and location.rendering_key
        in {
            rendering_key_under(
                location.rendering, digest, render_format=render_format, sum_rule=sum_rule
            )
            for digest in digests
        }
    ]
    if not files:
        return None
    return max(files, key=lambda held: held.created_at)


class ReplayOutcome(StrEnum):
    EQUAL = "equal"
    RENDERING_UNPROVEN = "rendering_unproven"
    DIFFERS = "differs"
    ROOTS_UNREADABLE = "roots_unreadable"
    OVER_CEILING = "over_ceiling"
    FRAME_UNREADABLE = "frame_unreadable"


def recipe_family(tree: Mapping[str, Any]) -> str:
    """`compare`, `sum_of` or `other`. See the module docstring."""
    verbs = {str(node["op_spec"]["verb"]) for node in derived_nodes(tree)}
    if "compare" in verbs:
        return "compare"
    if "sum_of" in verbs:
        return "sum_of"
    return "other"


@dataclass(frozen=True, kw_only=True)
class Replay:
    """One stored recipe computed again. `stored` and `computed` hold each frame's
    `frame_content_version` and `output_digest` where it was read or computed; `detail`
    names why a run differs or could not read, or the roots that leave a match unproven. `read_options_roots` counts the recipe's roots
    located by the `read_options` the sweep recorded, whose request has moved since."""

    spec_id: str
    content_version: str
    family: str
    outcome: ReplayOutcome
    read_options_roots: int = 0
    stored: Mapping[str, str] | None = None
    computed: Mapping[str, str] | None = None
    detail: str | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "content_version": self.content_version,
            "family": self.family,
            "outcome": self.outcome.value,
            "read_options_roots": self.read_options_roots,
            "stored": None if self.stored is None else dict(self.stored),
            "computed": None if self.computed is None else dict(self.computed),
            "detail": self.detail,
        }


def frame_facts(frame: Frame, names: Mapping[str, str]) -> dict[str, str]:
    """A frame's `cv_` and output digest, the two facts a replay compares, with `names` the
    names of the variables its operations wrote (`output_digest.output_digest`)."""
    return {
        "frame_content_version": derive_frame_content_version(frame),
        "output_digest": output_digest(frame, names),
    }


def _stored_root_variables(
    records: Sequence[Mapping[str, Any]], computed: Computed
) -> dict[int, frozenset[str]] | None:
    """The `stat_var` values of each root of the stored recipe, by its index in the stored
    tree, taken from the root the run read under the same record, or `None` when a record has
    no such root. The run numbers its roots in its own order (`analysis._renumbered`), which
    need not be the stored one."""
    variables: dict[int, frozenset[str]] = {}
    for index, record in enumerate(records):
        read = next((at for at, root in enumerate(computed.roots) if root.record == record), None)
        if read is None:
            return None
        variables[index] = computed.root_variables[read]
    return variables


def replay_recipe(
    *,
    spec_id: str,
    content_version: str,
    recipe: Mapping[str, Any],
    source: StoredRootSource,
    permit: Callable[[], AbstractContextManager[object]] = nullcontext,
) -> Replay:
    """Compute the stored recipe of `{spec_id, content_version}` again and compare. See the
    module docstring. The stored frame, the roots and the computed frame are read and compared
    inside one `permit`, and live only in `_replayed`, so they are freed before it is given
    back."""
    with permit():
        return _replayed(
            spec_id=spec_id, content_version=content_version, recipe=recipe, source=source
        )


def _replayed(
    *, spec_id: str, content_version: str, recipe: Mapping[str, Any], source: StoredRootSource
) -> Replay:
    """`replay_recipe` under its caller's reservation."""
    family = recipe_family(recipe["tree"])
    replay = functools.partial(
        Replay,
        spec_id=spec_id,
        content_version=content_version,
        family=family,
        read_options_roots=sum(READ_OPTIONS in root for root in recipe["roots"]),
    )
    stored_frame = source.stored_output(spec_id=spec_id, content_version=content_version)
    if stored_frame is None:
        return replay(outcome=ReplayOutcome.FRAME_UNREADABLE)
    stored = {"frame_content_version": derive_frame_content_version(stored_frame)}
    request = AnalysisRequest(tree=DerivedRoot(spec_id=spec_id, content_version=content_version))
    try:
        computed = compute_analysis(request, source=source)
    except (FrameUnavailable, RecipeFrozen, RecipeNotMigrated) as unreadable:
        # A root it cannot read, or a recipe whose verdict refuses a run storing nothing.
        return replay(outcome=ReplayOutcome.ROOTS_UNREADABLE, stored=stored, detail=str(unreadable))
    except (AnalysisTooLarge, OverCeilingError) as bounded:
        return replay(
            outcome=(
                ReplayOutcome.DIFFERS
                if bounded.ceiling_kind == "analysis_output_rows"
                else ReplayOutcome.OVER_CEILING
            ),
            stored=stored,
            detail=f"{bounded.ceiling_kind}: {bounded}",
        )
    except AnalysisRefused as refused:
        return replay(
            outcome=ReplayOutcome.DIFFERS,
            stored=stored,
            detail=f"refused {refused.refusal.code.value}: {refused.refusal.message}",
        )
    except Exception as failed:
        return replay(
            outcome=ReplayOutcome.DIFFERS,
            stored=stored,
            detail="".join(traceback.format_exception_only(failed)).strip(),
        )
    variables = _stored_root_variables(recipe["roots"], computed)
    if variables is None:
        return replay(
            outcome=ReplayOutcome.DIFFERS,
            stored=stored,
            detail="the run read roots other than those the recipe records",
        )
    stored = frame_facts(stored_frame, minted_variable_names(recipe["tree"], variables))
    facts = {
        "frame_content_version": computed.evaluation.summary["frame_content_version"],
        "output_digest": computed.output_digest,
    }
    if facts != stored:
        return replay(outcome=ReplayOutcome.DIFFERS, stored=stored, computed=facts)
    shared = [
        f"{root['dataset']['spec_id']}@{root['dataset']['content_version']}"
        for root in recipe["roots"]
        if root.get(RENDERING_SHARED) is True
    ]
    if not shared:
        return replay(outcome=ReplayOutcome.EQUAL, stored=stored, computed=facts)
    return replay(
        outcome=ReplayOutcome.RENDERING_UNPROVEN,
        stored=stored,
        computed=facts,
        detail="marked rendering_shared: " + ", ".join(shared),
    )
