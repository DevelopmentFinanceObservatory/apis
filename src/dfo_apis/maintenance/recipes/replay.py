"""Stored recipes computed again on their root versions, storing nothing.

`StoredRootSource` is an `analysis.RootSource` that reads only what the stores already contain: a
root read with no `columns` is its version's stored frame, and a root read with `columns` is
the frame-layout file of those columns its version links in the render format and code index
the root's recorded frame pair names, so a file a later format rendered is never read under an
earlier pair. A root record with `artifact_digest` reads the file of those bytes. A root
is read by the options its frame was read with (`root_options.read_options`): the
`read_options` `maintenance normalise-recipes` recorded where it rewrote the root's `options`,
else its `options`, so a rewritten request never moves the file a replay reads. A version with
no record answers `RootNotStored`, a frame or file the version does not have `RootExpired`,
and a frame pair named under no format this build knows `RootRenderingUnreadable`.
A root or stored frame read from a frame1 document past `StoredRootSource.frame1_max_bytes`
refuses `too_many_rows` (`bytes`) before its document is requested
(`render.Frame1PastDecodeBound`, a refusal for capacity), and each root includes the
rows its version's coverage records, so `analysis.locate_roots` checks the run's root-row cap
first.
It renders nothing and refreshes nothing, so a run through it writes to no store. It serves
expanded recipe roots alone, the dataset roots each recipe it reads names
(`replay_verdict.recorded_roots`), kept with their records as `recipe` reads them; a Spec root,
which the runner would serve by building it, raises `RootRenderingUnreadable`.

`replay_recipe` computes one stored recipe again through the runner's path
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
  computed from cannot be proved. `detail` names those roots. It signs nothing off.
- `differs`: either differs, or the runner refuses or fails on a recipe whose roots and stored
  frame it read, an output past `pricing.MAX_OUTPUT_ROWS` (`analysis_output_rows`)
  included, since the stored output, published under that cap, has fewer;
- `over_job_budget`: a refusal for capacity (`ledger.CapacityOverCeiling`) under the caller's
  budget, before anything is compared: a stored frame or root stored as a frame1 document past
  `frame1_max_bytes` and a sum past the fold ceiling (`render.FoldPastCeiling`) included. Its
  `detail` names the ceiling kind with the count priced and the cap it passes, `rows` for a
  frame past the fold ceiling, and the job's budget when one is set (`_over_budget`). It says
  nothing about the recipe, and every run under the same budget refuses alike;
- `unavailable`: the run could not compute now, for a transient reason outside the recipe: a
  store that failed (`store_errors.DatasetsStoreUnavailable`, `SpecRegistryStoreError`), or
  any failure a door answers as retryable, backpressure (`MintBackpressure`) included
  (`_unavailable`), its `detail` naming it, so a later run computes it again;
- `roots_unreadable`: a root version or its frame is unavailable, the recipe reads a root
  with options the runner does not read, or its verdict refuses a run storing nothing
  (`replay_verdict.recorded_roots`: a body the runner does not walk, or a root stating a scope
  `normalise-recipes` has not cleared);
- `over_ceiling`: the runner refuses past a bound every instance shares before anything is
  compared, a tree past the node cap (`analysis_nodes`) or roots past the root-row cap
  (`analysis_root_rows`), its `detail` naming the ceiling kind;
- `frame_unreadable`: the stored frame itself is unavailable.

`recipe_family` sorts a recipe as `compare` when any of its steps is a `compare`, else `sum_of`
when any is a `sum_of`, else `other`, since those two verbs pair their sides by role and their
counts are read apart.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.calls import derive_frame_content_version
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.recipe import derived_nodes
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.recipes.forms import RENDERING_SHARED
from dfo_apis.datasets.analysis.recipes.output_digest import minted_variable_names, output_digest
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    FrozenReason,
    recorded_roots,
    walks_tree,
)
from dfo_apis.datasets.analysis.recipes.root_options import (
    READ_OPTIONS,
    filled_options,
    read_options,
)
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_under
from dfo_apis.datasets.analysis.roots.source import frame_from_frame_layout
from dfo_apis.datasets.analysis.runner.computing import (
    Computed,
    compute_analysis,
    matched_root_variables,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    AnalysisTooLarge,
    DatasetRoot,
    DerivedRoot,
    FrameUnavailable,
    Latest,
    LocatedRoot,
    RecipeFrozen,
    ResolvedRoot,
    RootExpired,
    RootNotStored,
    RootRenderingUnreadable,
    SpecRoot,
)
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.frames.frame_name import complete_rendering, is_statistics_rendering
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import (
    artifact_rendering,
    refuse_frame1_past_decode_bound,
    stored_frame_location,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, read_stored_frame
from dfo_apis.datasets.versions.storage.version_store import rendering_key_under
from dfo_apis.datasets.wire.records.versions import (
    KNOWN_RENDER_FORMATS,
    KNOWN_SUM_RULES,
    NO_PARTY_ROLE,
    party_role_names,
)
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    StoredArtifactLocation,
    select_servable_locations,
)
from dfo_apis.stores.specs.errors import SpecRegistryStoreError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.telemetry.job_output import failure_text
from dfo_data_tools.platform.wire.problem import Refusal

# A frame-layout file's rendering has no site setting, which only a bundle's names.
NO_SITE = PublicSiteSettings(public_site_url="https://dfo.invalid")


@dataclass(frozen=True, kw_only=True)
class Located:
    """What `StoredRootSource.read` reads: a linked frame-layout file, or the stored frame."""

    location: StoredArtifactLocation
    frame_layout: bool


@dataclass(kw_only=True)
class StoredRootSource:
    """`analysis.RootSource` over what the stores contain, for one replay, since it keeps the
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
        on a breakdown column matches only the cells its root frames have as written."""
        return None

    def is_ratio(self, unit: UnitCell) -> bool:
        """False: a stored recipe is computed again with the steps it has."""
        return False

    def rules(self) -> None:
        """None: a stored recipe is computed again with the steps it has, by the cells of its frames."""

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
        # The runner plans the roots pinned (`analysis.compute_analysis`), so two records of
        # one version and rendering that read two files are two roots, each resolving to its file.
        roots = recorded_roots(read, pinned=True)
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
        """`root` as its stored recipe's record names it. A recipe's roots have no path words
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
            location = recorded_file(read, servable)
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
            source=Located(location=location, frame_layout=bool(columns)),
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root`, whose location is read as it resolves, with a stored frame1 document past
        `frame1_max_bytes` refused on its recorded size.

        Raises:
            Frame1PastDecodeBound: `bytes`, for a frame1 document past the bound.
        """
        located = root.source
        assert isinstance(located, Located)
        if located.frame_layout:
            return LocatedRoot.of(root)
        refuse_frame1_past_decode_bound(located.location, max_bytes=self.frame1_max_bytes)
        return LocatedRoot.of(
            root, read_bytes=pricing.root_read_bytes(located.location, rows=root.rows or 0)
        )

    def read(self, root: LocatedRoot) -> Frame:
        located = root.source
        assert isinstance(located, Located)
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

    def locate_output(self, *, spec_id: str, content_version: str) -> StoredArtifactLocation | None:
        """Where the stored frame of the derived version is stored, read from records alone, or
        `None` when it is unavailable, with a frame1 document past `frame1_max_bytes`
        refused on its recorded size.

        Raises:
            Frame1PastDecodeBound: `bytes`, for a frame1 document past the bound.
        """
        state = self.snapshot_reader.read_version_state(spec_id, content_version)
        if state is None:
            return None
        location = stored_frame_location(select_servable_locations(state.locations, now=self.now()))
        if location is None:
            return None
        refuse_frame1_past_decode_bound(location, max_bytes=self.frame1_max_bytes)
        return location

    def read_output(
        self, location: StoredArtifactLocation, *, spec_id: str, content_version: str
    ) -> Frame | None:
        """The stored frame `locate_output` found at `location`, or `None` when its bytes are
        gone. It reads the bytes alone, so it may run under a reservation."""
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


def recorded_file(
    record: Mapping[str, Any], servable: Sequence[StoredArtifactLocation]
) -> StoredArtifactLocation | None:
    """The frame-layout file `record`, a root record as read (`_as_read`) with `columns`,
    read: one of its rendering linked under the key of the render format and code index its
    frame is named by, or `None` when none is available.

    The frame's pair is the only record of the format its file was written in and the rule its
    sums were added by: it is `analysis_roots.frame_ref_under` of the record's options and
    `enrichment_stamp` under one of `versions.KNOWN_RENDER_FORMATS` and one of
    `versions.KNOWN_SUM_RULES`, `None` for either on a root named before the pair included it,
    so a recipe recorded before a format or sum rule change reads a file linked under that
    format and rule, the file it read. A record whose `enrichment_stamp` is set read a file
    linked under that digest; one without read a file linked under no digest or
    `NO_PARTY_ROLE` (`versions.link_digest`), under today's party roles or before keys included
    them (`versions.party_role_names`). The newest file matched is read.

    A record with `artifact_digest` names its frame by the digest of the file it read
    (data-mcp's `frame_ref_for`), a pair no format here reproduces, so it reads the file of its
    rendering with those bytes and its pair is not checked.

    Raises:
        RootRenderingUnreadable: The frame's pair is that of no known format, on a record
            without `artifact_digest`, or its options state a file the runner does not read
            (`root_options.filled_options`), which its verdict refuses first.
    """
    options = record.get("options") or {}
    dataset = FrameRef.model_validate(record["dataset"])
    # The members the record leaves out take the v1 API's defaults, where the runner reads them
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
    wanted = artifact_rendering(MintOptions.model_validate(filled), site=NO_SITE)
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
                location.rendering,
                digest,
                render_format=render_format,
                sum_rule=sum_rule,
                party_roles=party_roles,
            )
            for digest in digests
            for party_roles in (party_role_names(), None)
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
    OVER_JOB_BUDGET = "over_job_budget"
    FRAME_UNREADABLE = "frame_unreadable"
    UNAVAILABLE = "unavailable"


def _unavailable(exc: Exception) -> bool:
    """Whether `exc`, a failure other than a refusal for capacity, says the run could not
    compute now rather than anything about the recipe (`ReplayOutcome.UNAVAILABLE`): a store
    failure, or a failure a build answers as retryable, each of which a rerun can get
    past."""
    if isinstance(exc, DatasetsStoreUnavailable | SpecRegistryStoreError):
        return True
    if isinstance(exc, Refusal):
        return exc.retryable
    problem = classify_definition_exception(exc)
    return problem is not None and problem.retryable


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
    """One stored recipe computed again. `stored` and `computed` have each frame's
    `frame_content_version` and `output_digest` where it was read or computed. `detail`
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


@dataclass(frozen=True, kw_only=True)
class _ComputedFacts:
    """What a replay keeps of its computed frame, none of it a frame: the frame's `cv_` and
    output digest, and the `stat_var` values of each stored root
    (`analysis.matched_root_variables`)."""

    facts: dict[str, str]
    variables: dict[int, frozenset[str]] | None


def _computed_facts(records: Sequence[Mapping[str, Any]], computed: Computed) -> _ComputedFacts:
    """`compute_analysis`'s `then` for a replay of the recipe whose root records are
    `records`."""
    return _ComputedFacts(
        facts={
            "frame_content_version": computed.evaluation.shape.frame_content_version,
            "output_digest": computed.output_digest,
        },
        variables=matched_root_variables(records, computed),
    )


def replay_recipe(
    *,
    spec_id: str,
    content_version: str,
    recipe: Mapping[str, Any],
    source: StoredRootSource,
    permit: Callable[[], AbstractContextManager[object]] = nullcontext,
    budget_bytes: int | None = None,
) -> Replay:
    """Compute the stored recipe of `{spec_id, content_version}` again and compare. See the
    module docstring.

    It has `permit`, of `budget_bytes` when the caller sizes it, which an `over_job_budget`
    detail names, twice, and reads and writes no record under either: once while the roots
    are read and the frame computed (`compute_analysis`), which keeps only its facts
    (`_ComputedFacts`), and once while the stored frame is read and its facts taken. The
    stored frame is located from records before either, and the names its facts need are
    taken from the computed facts between them. An unreadable stored frame answers
    `frame_unreadable` whatever the computation did, and a refusal for capacity on the stored
    frame's read answers `over_job_budget`, as when both frames were read under one reservation."""
    # A body the runner does not walk names no verbs to sort by and no roots to compute from,
    # and its verdict refuses the run (`roots_unreadable`, detail `body_unreadable`).
    walks = walks_tree(recipe)
    replay = functools.partial(
        Replay,
        spec_id=spec_id,
        content_version=content_version,
        family=recipe_family(recipe["tree"]) if walks else "other",
        read_options_roots=sum(READ_OPTIONS in root for root in recipe["roots"]) if walks else 0,
    )
    try:
        location = source.locate_output(spec_id=spec_id, content_version=content_version)
    except CapacityOverCeiling as capacity:
        return replay(
            outcome=ReplayOutcome.OVER_JOB_BUDGET,
            detail=_over_budget(capacity, budget_bytes=budget_bytes),
        )
    if location is None:
        return replay(outcome=ReplayOutcome.FRAME_UNREADABLE)
    computed = (
        _computed(
            spec_id=spec_id,
            content_version=content_version,
            recipe=recipe,
            source=source,
            permit=permit,
            budget_bytes=budget_bytes,
        )
        if walks
        else (ReplayOutcome.ROOTS_UNREADABLE, FrozenReason.BODY_UNREADABLE.value)
    )
    names = (
        minted_variable_names(recipe["tree"], computed.variables)
        if isinstance(computed, _ComputedFacts) and computed.variables is not None
        else None
    )
    try:
        with permit():
            stored = _stored_facts(
                source, location, spec_id=spec_id, content_version=content_version, names=names
            )
    except CapacityOverCeiling as capacity:
        return replay(
            outcome=ReplayOutcome.OVER_JOB_BUDGET,
            detail=_over_budget(capacity, budget_bytes=budget_bytes),
        )
    if stored is None:
        return replay(outcome=ReplayOutcome.FRAME_UNREADABLE)
    if not isinstance(computed, _ComputedFacts):
        outcome, detail = computed
        return replay(outcome=outcome, stored=stored, detail=detail)
    if computed.variables is None:
        return replay(
            outcome=ReplayOutcome.DIFFERS,
            stored=stored,
            detail="the run read roots other than those the recipe records",
        )
    facts = computed.facts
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


def _over_budget(capacity: CapacityOverCeiling, *, budget_bytes: int | None) -> str:
    """An `over_job_budget` detail: the ceiling kind, the count priced, the bound it passes,
    the caller's budget when given, and the refusal's message."""
    budget = "" if budget_bytes is None else f", job budget {budget_bytes}"
    return f"{capacity.ceiling_kind}: {capacity.count} past {capacity.cap}{budget}: {capacity}"


def _computed(
    *,
    spec_id: str,
    content_version: str,
    recipe: Mapping[str, Any],
    source: StoredRootSource,
    permit: Callable[[], AbstractContextManager[object]],
    budget_bytes: int | None,
) -> _ComputedFacts | tuple[ReplayOutcome, str]:
    """The facts of the recipe computed again under `permit`, or the outcome and detail a
    computation that failed answers once the stored frame has been read."""
    request = AnalysisRequest(tree=DerivedRoot(spec_id=spec_id, content_version=content_version))
    try:
        return compute_analysis(
            request,
            source=source,
            permit=lambda _price: permit(),
            then=functools.partial(_computed_facts, recipe["roots"]),
        )
    except (FrameUnavailable, RecipeFrozen) as unreadable:
        # A root it cannot read, or a recipe whose verdict refuses a run storing nothing.
        return ReplayOutcome.ROOTS_UNREADABLE, failure_text(unreadable)
    except CapacityOverCeiling as capacity:
        return ReplayOutcome.OVER_JOB_BUDGET, _over_budget(capacity, budget_bytes=budget_bytes)
    except (AnalysisTooLarge, OverCeilingError) as bounded:
        outcome = (
            ReplayOutcome.DIFFERS
            if bounded.ceiling_kind == "analysis_output_rows"
            else ReplayOutcome.OVER_CEILING
        )
        return outcome, f"{bounded.ceiling_kind}: {failure_text(bounded)}"
    except AnalysisRefused as refused:
        return (
            ReplayOutcome.DIFFERS,
            f"refused {refused.refusal.code.value}: {refused.refusal.message}",
        )
    except Exception as failed:
        outcome = ReplayOutcome.UNAVAILABLE if _unavailable(failed) else ReplayOutcome.DIFFERS
        return outcome, failure_text(failed)


def _stored_facts(
    source: StoredRootSource,
    location: StoredArtifactLocation,
    *,
    spec_id: str,
    content_version: str,
    names: Mapping[str, str] | None,
) -> dict[str, str] | None:
    """The facts of the stored frame at `location`, its variables named by `names`, or its
    `cv_` alone when the computation did not give any names; `None` when its bytes are gone. The frame
    lives only here, under the caller's reservation."""
    frame = source.read_output(location, spec_id=spec_id, content_version=content_version)
    if frame is None:
        return None
    if names is None:
        return {"frame_content_version": derive_frame_content_version(frame)}
    return frame_facts(frame, names)
