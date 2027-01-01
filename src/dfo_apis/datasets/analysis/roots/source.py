"""The roots of a stored `ops_` recipe a verification reads again (`LiveRootSource`).

A root is a dataset version and the rendering it is read in. A mint record's `options` are the bare
frame-layout Parquet `{"format": "parquet", "bundle": false, "layout": "frame"}`, with `columns`
when the root asks for enrichment, `without_party_totals: true` when it leaves party totals out,
and `groupby` when it reads the frame summed.

- A root read with any of those three is rendered as a definition read renders that mint from
  the version's stored frame. A `groupby` sum or a party-totals cut that changes the frame is a
  separate version (`render.DerivedVersion`), and that version is the root's dataset, as it is
  the `dataset` of data-mcp's mint record.
- With no `columns` the frame is the dataset version's stored frame, its canonical frame (or
  frame1 document).
- With `columns` the frame is the dataset version's frame-layout file of those columns, decoded
  as data-mcp decodes it: every column outside the grammar's reserved set is a role key, an
  empty enrichment cell reads `untyped`, and a text `unit` cell has a unit ref or the JCS text
  of a converted unit.

Every root is planned from records (`LiveRootSource._planned`) to the version it reads, the
options it is read with and its statistical variables (`RootPlan`), or to the fact the records
leave open (`Needs`): statistical variables only the version's stored frame names, or a rendering
no stored file serves. The source acquires that fact (`LiveRootSource._acquire`) and
plans the root again once it is, at most `MOST_PLANS` times. A root refused for its pin reads
nothing more, since its pin is checked first (`planning._pin_verdict`).

Nothing is written: a rendering no stored file serves is planned from records, and made in memory
from that plan where the verification resolves the `RenderNeeded`, under its reservation.

The source's parts each hold one concern, built for each source and living as long as it:
the plan of a root from records (`planning.RootPlanner`), what it learns of a version besides its
records (`version_facts.VersionFacts`) and the renderings records name
(`recorded.RecordedRenderings`). How a root's frame is named is `frame_refs`'s.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from dfo_frame_grammar import (
    Frame,
)
from dfo_frame_grammar.grammar import UnitCell

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.analysis.roots.frame_refs import (
    reads_file,
)
from dfo_apis.datasets.analysis.roots.planning import (
    RootPlanner,
)
from dfo_apis.datasets.analysis.roots.plans import (
    MOST_PLANS,
    FrameLayoutFile,
    Handle,
    LocatedFrame,
    Needs,
    RootPlan,
    UnstoredFrame,
    UnstoredFrameLayout,
)
from dfo_apis.datasets.analysis.roots.recorded import (
    RecordedRenderings,
    data_artifact,
)
from dfo_apis.datasets.analysis.roots.rendering import (
    listed_base,
    pinned_handle,
    recorded_groups,
    rendered_count,
    reported_through,
    resolved_root,
    root_reporters_summed,
    summed_count,
    trace_composite,
    with_summed,
)
from dfo_apis.datasets.analysis.roots.version_facts import (
    VersionFacts,
    sum_refused,
)
from dfo_apis.datasets.analysis.runner.covering import bilateral_flows_alone
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    Latest,
    LocatedRoot,
    PinnedRootRevoked,
    RenderNeeded,
    ResolvedRoot,
    RootExpired,
    RootPin,
    SpecRoot,
    StatVarsNeeded,
)
from dfo_apis.datasets.frames.frame_layout import frame_from_frame_layout
from dfo_apis.datasets.frames.groupby import (
    adds_stat_vars,
    selected_contributors,
)
from dfo_apis.datasets.models.manifest import (
    Manifest,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import (
    refuse_frame1_past_decode_bound,
    servable_frame_location,
)
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.serving.reads.frame_rendering import (
    UnstoredPlan,
    UnstoredRendering,
    plan_unstored,
    render_unstored,
)
from dfo_apis.datasets.store_errors import (
    read_stored_frame,
)
from dfo_apis.datasets.versions.manifests.description_record import summed_refs
from dfo_apis.datasets.versions.manifests.manifest import (
    stored_output_profile,
)
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked, StoredArtifactLocation
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes
from dfo_data_tools.indexes.code_index.views.additivity import is_ratio
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError


class LiveRootSource:
    """`analysis.RootSource` over the Datasets surface's stores, for one verification
    (`analysis.verify_analysis`).

    `deps` is the request's retrieval view (`execution.definition.definition_deps`). The source
    reads a root's rendering where its file is stored, and renders one whose file has aged out in
    memory from the version's stored frame (`frame_rendering.render_unstored`), storing nothing,
    so a verification still reads a version whose stored frame is stored. The root-row bound is
    the caller's (`verification.bounded`).

    `resolve` renders nothing and reads no frame. A version whose trace counts no observations and
    whose statistical variables no read recorded raises `StatVarsNeeded`, and a rendering no stored
    file serves raises `RenderNeeded`, each after the refusals its records decide, and each
    including how to resolve it reading what it needs.

    The read of a stored frame for its statistical variables takes a separate reservation
    (`VersionFacts.stored_stat_vars`). An in-memory rendering takes none, so it is made only under
    the reservation of the verification that priced it."""

    def __init__(self, *, deps: DefinitionDeps, recipes: RecipeReader) -> None:
        self._deps = deps
        self._recipes = recipes
        self._version_facts = VersionFacts(deps=deps)
        self._recorded = RecordedRenderings(deps=deps)
        self._planner = RootPlanner(
            deps=deps, version_facts=self._version_facts, recorded=self._recorded
        )

    @property
    def code_index(self) -> CodeIndex:
        """The request's code index, which breakdown filter values resolve through."""
        return self._deps.code_index

    def is_ratio(self, unit: UnitCell) -> bool:
        """Whether the values in `unit` are ratios (`additivity.is_ratio`)."""
        return is_ratio(unit)

    def rules(self) -> None:
        """None: the cells of its frames decide."""

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """The version `root` is read at (`RootSource.resolve`), planned from records
        (`_planned`). A stated groupby the code index cannot serve refuses first
        (`check_options_supported`), before any version, stored rendering or answer is looked
        up by it.

        Raises:
            QueryOptionsInvalid: As `check_options_supported` refuses `root`'s rendering.
            StatVarsNeeded: The root's options wait on its version's statistical variables. Its
                `read` reads them and resolves the root again.
            RenderNeeded: No stored file serves the root's rendering. Its `read` makes it.
            TypeError: `root` names no version, or `latest` asks for another than it names. Every
                root of a stored recipe has a version, and `AnalysisRequest` refuses a
                verification that asks for `latest`.
        """
        if latest is not False or not isinstance(root, DatasetRoot):
            raise TypeError(f"a verification reads the versions its roots name, not {root!r}")
        return self._resolve_root(root, path_words=path_words, codes=codes)

    def _resolve_root(
        self,
        root: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        count: bool = False,
    ) -> ResolvedRoot:
        """`resolve`, reading a version's `stat_var` column with `count`. The root is planned from
        records (`_planned`). A plan that waits on a fact (`Needs`) acquires it (`_acquire`) and
        the root is planned again, so each plan has more than the last, and at most `MOST_PLANS`
        are made. Every plan decides the pin's verdict from the link again
        (`RootPlanner.pinned_link`)."""
        try:
            for _ in range(MOST_PLANS):
                planned = self._planned(root, path_words=path_words, codes=codes)
                if not isinstance(planned, Needs):
                    return self._final(planned)
                self._acquire(planned, count=count)
        except StatVarsNeeded as needed:
            needed.read = partial(
                self._resolve_root, root, path_words=path_words, codes=codes, count=True
            )
            raise
        except SnapshotRevoked as revoked:
            if (pinned := _pinned_revocation(revoked, root.artifact_digest)) is None:
                raise
            raise pinned from revoked
        raise RuntimeError(f"{root!r} still waits on a fact after {MOST_PLANS} plans")

    def _planned(
        self,
        root: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
    ) -> RootPlan | Needs:
        """The plan of `root` from its records (`RootPlanner.resolution`), or the fact it waits
        on: statistical variables only the version's stored frame names (`stat_vars`), or a
        rendering that no stored file serves (`render`)."""
        plan = self._planner.resolution(root, path_words=path_words, codes=codes)
        if plan.pin_refused is not None or plan.render == "none":
            return plan
        return Needs(kind="stat_vars" if plan.render == "count" else "render", plan=plan)

    def _final(self, plan: RootPlan) -> ResolvedRoot:
        """The root the records serve for a final `plan`.

        Raises:
            PinnedFileReplaced: The plan has its pin's refusal (`RootPlan.pin_refused`).
        """
        if plan.pin_refused is not None:
            raise plan.pin_refused
        served = plan.served
        assert served is not None, "a root the records serve names what serves it"
        content_version = plan.named.content_version
        return self._finished(
            plan,
            self._resolved(
                spec_id=plan.named.spec_id,
                content_version=served.content_version,
                options=plan.options,
                manifest=served,
                base=content_version if served.content_version != content_version else None,
                stat_vars=plan.stat_vars,
            ),
        )

    def _acquire(self, needs: Needs, *, count: bool) -> None:
        """Acquire what `needs` waits on, for the next plan, or raise how the verification
        resolves it.

        - `stat_vars`: with `count`, reads the version's `stat_var` column
          (`VersionFacts.stored_stat_vars`) and keeps it.
        - `render`: plans an in-memory rendering from records, making the refusals they decide
          (`_planned_unstored`).

        Raises:
            StatVarsNeeded: The variables are to be read, without `count`.
            RenderNeeded: The rendering is to be made; its `read` makes it from that plan, reading
                no record.
            RootExpired: A rendering cannot be made from the version's stored frame.
        """
        plan = needs.plan
        named, stored = plan.named, plan.stored
        spec_id, content_version = named.spec_id, named.content_version
        if needs.kind == "stat_vars":
            if not count:
                raise StatVarsNeeded(
                    spec_id=spec_id,
                    content_version=content_version,
                    rows=self._planner.fewest_rows(plan),
                    options=plan.options,
                )
            self._version_facts.keep_stat_vars(
                spec_id,
                content_version,
                self._version_facts.stored_stat_vars(
                    spec_id, content_version, stored.trace, rows=stored.coverage.rows
                ),
            )
            return
        planned = self._planned_unstored(
            spec_id,
            content_version,
            MintOptions.model_validate(plan.options),
            stored,
            pinned=plan.pinned,
        )
        raise RenderNeeded(
            spec_id=spec_id,
            content_version=content_version,
            rows=stored.coverage.rows,
            options=plan.options,
            read=partial(self._in_memory, plan, planned),
            charge=planned.charge.bytes,
        )

    @staticmethod
    def _folds_implied(resolution: RootPlan) -> bool:
        """Whether `resolution` reads the sum the planner implied, so a fold refusing it reads
        the root unsummed (`VersionFacts.record_refusal`), where a stated sum's refusal stands."""
        return resolution.implied is not None and resolution.sum_refused is None

    def _finished(self, resolution: RootPlan, root: ResolvedRoot) -> ResolvedRoot:
        """`root`, read as `resolution` says, with its recorded sum refusal and the
        file its request root pins, its verdict decided already (`RootPlanner.pinned_link`)."""
        return pinned_handle(
            replace(
                root,
                sum_refused=resolution.sum_refused,
                pinned=resolution.pinned,
                newest_year=partial(self._newest_year, resolution),
                bilateral_flows_alone=partial(self._bilateral_flows_alone, resolution),
            ),
            resolution.pinned if resolution.pin_linked is not None else None,
        )

    def _bilateral_flows_alone(self, resolution: RootPlan) -> bool:
        """Whether the version `resolution` reads leaves a provider's core contributions out of
        its own figure (`covering.bilateral_flows_alone`)."""
        stored = resolution.stored
        return bilateral_flows_alone(
            stored.definition.identity, stored.trace, codes=self._deps.code_index
        )

    def _newest_year(self, resolution: RootPlan) -> int | None:
        """The newest year the datasets of the version `resolution` reads report for the
        variables the root reads, those its sum selects (`_selected`) or else all the version
        holds, whatever years its window asked for, from the bound release's coverage
        (`CoverageIndex.reported_through`). `None` where the root reads no variable, or the
        version's trace names no dataset, or the coverage lacks one of the variables."""
        return reported_through(
            self._deps.coverage.snapshot().index,
            resolution.stored.trace,
            of=lambda held: self._selected(held, resolution.options.get("groupby") or {}),
        )

    def _in_memory(self, resolution: RootPlan, planned: UnstoredPlan) -> ResolvedRoot | None:
        """The root `resolution` reads with its rendering made in memory by the plan `planned`
        from the version's stored frame (`current.render_unstored`), storing nothing and reading
        no record, for a verification, which has the reservation that prices it. A fold
        refusing the implied sum is kept for the request (`VersionFacts.record_refusal`) and answers
        `None`, so the next plan reads the root unsummed.

        Raises:
            RootExpired: The version's stored frame cannot make the rendering.
            RuntimeError: The process has a ledger and the context has no reservation of it
                (`current.render_unstored`).
        """
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        try:
            unstored = render_unstored(
                subject_id=spec_id,
                content_version=content_version,
                planned=planned,
                manifest=stored,
                deps=self._deps,
                coverage_snapshot=self._deps.coverage.snapshot(),
            )
        except RollupNotSummableError as refused:
            if not self._folds_implied(resolution):
                raise
            self._version_facts.record_refusal(
                spec_id, content_version, resolution.options, sum_refused(refused)
            )
            return None
        if unstored is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
                pin=resolution.pinned,
            )
        return self._finished(
            resolution,
            self._unstored(
                spec_id=spec_id,
                content_version=content_version,
                options=resolution.options,
                unstored=unstored,
                location=planned.location,
                stored=stored,
                stat_vars=resolution.stat_vars,
            ),
        )

    def _planned_unstored(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        stored: Manifest,
        *,
        pinned: RootPin | None,
    ) -> UnstoredPlan:
        """The plan of an in-memory rendering of `options` from the version
        `content_version`, whose manifest is `stored` (`current.plan_unstored`), read from
        records with nothing, with the refusals they decide made: the render plan's, the
        decode bound, a charge past the caller's class cap and an expired stored frame. The
        plan includes the stored frame to read and the bytes to reserve in the ledger. The
        root-row bound is the caller's (`verification.bounded`).

        Raises:
            RootExpired: The version's stored frame cannot make the rendering.
            OverCeilingError, StoredTraceMissingResolvedStatVars: As `plan_unstored`.
        """
        planned = plan_unstored(
            subject_id=spec_id,
            content_version=content_version,
            options=options,
            manifest=stored,
            deps=self._deps,
        )
        if planned is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
                pin=pinned,
            )
        return planned

    def _stored_profile(self, spec_id: str, content_version: str) -> OutputProfile | None:
        """The stored output profile of the version `content_version`, from its record, `None`
        for a version stored without one or with no manifest facts."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or not isinstance(version.facts, ManifestFacts):
            return None
        return stored_output_profile(version.facts)

    def _resolved(
        self,
        *,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        manifest: Manifest,
        base: str | None = None,
        stat_vars: Sequence[str] | None,
    ) -> ResolvedRoot:
        """The root `manifest`, the version `content_version`, read with `options`. A groupby's
        version names `base`, the dataset version it was made from, else its record's base,
        and counts what it summed over `stat_vars`, the statistical variables with data in the dataset
        version it renders (`RootPlan.stat_vars`)."""
        artifact = data_artifact(manifest) if reads_file(options) else None
        root = resolved_root(
            spec_id=spec_id,
            content_version=content_version,
            options=options,
            artifact=artifact,
            rows=manifest.coverage.rows,
            source=None if artifact is None else FrameLayoutFile(artifact),
            move_facts=manifest.move_facts,
            groups=recorded_groups(
                manifest, profile=self._stored_profile(spec_id, manifest.content_version)
            ),
            reporters_summed=root_reporters_summed(manifest.warnings),
            trace=manifest.trace,
            identity=manifest.definition.identity,
        )
        if "groupby" not in options:
            return root
        # A groupby answers a separate version, which names the dataset version it sums
        # (`listed_base`).
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        base = (
            base
            or (version.base_content_version if version is not None else None)
            or content_version
        )
        root = replace(root, base_content_version=listed_base(options, base))
        rendered = rendered_count(manifest)
        if rendered is not None:
            # A stored warning is a collapse's from before re-keys, so it summed.
            count = summed_count(version, rendered=rendered, contributors=0)
        else:
            assert stat_vars is not None, "a groupby is resolved with its version's StatVars"
            contributors = self._selected(stat_vars, options["groupby"])
            count = summed_count(
                version,
                rendered=None,
                contributors=len(contributors),
                adds=self._adds(contributors, options["groupby"], manifest.trace),
            )
        return with_summed(
            root, count, self._selected(summed_refs(manifest.trace), options["groupby"])
        )

    def _selected(self, contributors: Sequence[str], groupby: Mapping[str, Any]) -> list[str]:
        """`contributors` that `groupby` sums: those its `codes` selection keeps after its
        `levels` roll-up (`selected_contributors`), every one with no selection."""
        return selected_contributors(
            contributors,
            index=self._deps.code_index,
            codes=groupby.get("codes"),
            levels=groupby.get("levels"),
        )

    def _adds(
        self, contributors: Sequence[str], groupby: Mapping[str, Any], trace: Mapping[str, Any]
    ) -> bool:
        """Whether `groupby` adds `contributors`, bare dcids, together (`adds_stat_vars`), on
        the summable axes its `by` keeps, read with the composite the version's `trace` names
        as its provenance (`trace_composite`). A stacked composite's component sum is not
        told apart here; its components share their kept codes, so they add. A spliced
        composite's components are keyed apart, so its splice adds nothing."""
        index = self._deps.code_index
        by = groupby.get("by") or ()
        kept = sorted(summable_axes(index.declarations) & frozenset(by))
        return adds_stat_vars(
            contributors,
            index=index,
            kept=kept,
            levels=dict(groupby.get("levels") or {}),
            components=False,
            composite=trace_composite(index, trace),
        )

    def _unstored(
        self,
        *,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        unstored: UnstoredRendering,
        location: StoredArtifactLocation,
        stored: Manifest,
        stat_vars: Sequence[str] | None,
    ) -> ResolvedRoot:
        """The root `unstored`, a rendering of the version `content_version` whose manifest is
        `stored`, renders: read from its frame-layout bytes when the root names `columns`, else
        from the derived version's canonical frame it made, else, when the rendering answers
        the version read, from that version's stored frame at `location`, the one the
        rendering's plan located, so `locate` reads no record. A groupby names the statistical variables it
        summed as a stored rendering does (`stat_vars_summed`)."""
        columns = bool(options.get("columns"))
        answers_read = "groupby" not in options or unstored.content_version == content_version
        source: Handle
        if columns:
            source = UnstoredFrameLayout(unstored.data)
        elif unstored.frame is not None:
            source = UnstoredFrame(unstored.frame)
        else:
            source = LocatedFrame(location)
        root = resolved_root(
            spec_id=spec_id,
            content_version=unstored.content_version,
            options=options,
            artifact=unstored.artifact if columns else None,
            rows=unstored.rows,
            source=source,
            base_content_version=listed_base(options, content_version),
            # The rendering's facts, as a stored root includes its rendering's.
            move_facts=unstored.artifact.move_facts if unstored.artifact is not None else None,
            # A root rendered in memory is priced by its plan with no groups before it renders
            # (`verification._verification_ask`), so it bounds none. A rendering answering the
            # version read keeps the version's `reporters_summed`, as its servable file's
            # root does (`_resolved`).
            reporters_summed=root_reporters_summed(unstored.warnings)
            or (answers_read and root_reporters_summed(stored.warnings)),
            trace=stored.trace,
            identity=stored.definition.identity,
        )
        if answers_read:
            return root
        assert stat_vars is not None, "a groupby is resolved with its version's StatVars"
        contributors = self._selected(stat_vars, options["groupby"])
        count = summed_count(
            None,
            rendered=None,
            contributors=len(contributors),
            adds=self._adds(contributors, options["groupby"], stored.trace),
        )
        return with_summed(
            root, count, self._selected(summed_refs(stored.trace), options["groupby"])
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root`, with the version's servable stored frame located when `read` reads it, and a
        frame1 document past `DatasetsBuildSettings.frame1_decode_max_bytes` refused on its
        recorded size. A root read from its frame-layout file, or from a rendering made in
        memory, returns as it is.

        Raises:
            RootExpired: The version has no servable stored frame.
            SnapshotRevoked: The version is taken down.
            OverCeilingError: `bytes`, for a frame1 document past the bound.
        """
        try:
            return self._located(root)
        except SnapshotRevoked as revoked:
            pin = None if root.pinned is None else root.pinned.artifact_digest
            if (pinned := _pinned_revocation(revoked, pin)) is None:
                raise
            raise pinned from revoked

    def _located(self, root: ResolvedRoot) -> LocatedRoot:
        if isinstance(root.source, Handle):
            return LocatedRoot.of(root)
        spec_id, content_version = root.dataset.spec_id, root.dataset.content_version
        locations = self._deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
        location = servable_frame_location(locations, now=self._deps.now())
        if location is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired",
                pin=root.pinned,
            )
        refuse_frame1_past_decode_bound(
            location, max_bytes=self._deps.settings.frame1_decode_max_bytes
        )
        return LocatedRoot.of(
            replace(root, source=LocatedFrame(location)),
            read_bytes=pricing.root_read_bytes(location, rows=root.rows or 0),
        )

    def read(self, root: LocatedRoot) -> Frame:
        """The frame of `root` as `locate` returned it.

        Raises:
            RootExpired: Its file or stored frame is gone.
            TypeError: `root` is not located.
        """
        handle = root.source
        if not isinstance(handle, Handle):
            raise TypeError(f"a root is read only once `locate` locates it, not from {handle!r}")
        if isinstance(handle, UnstoredFrameLayout):
            return frame_from_frame_layout(handle.data)
        if isinstance(handle, UnstoredFrame):
            file = handle.file
            return read_stored_frame(file.data, media_type=file.media_type, digest=file.digest)
        store = self._deps.artifact_store
        spec_id, content_version = root.dataset.spec_id, root.dataset.content_version
        if isinstance(handle, FrameLayoutFile):
            assert handle.pin is None or handle.artifact.artifact_digest == handle.pin, (
                "a root reads only the file its pin names"
            )
            try:
                data = store.get(
                    artifact_digest=handle.artifact.artifact_digest, tier=Tier(handle.artifact.tier)
                )
            except ArtifactNotFoundError:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason="its file is gone",
                    pin=root.pinned,
                ) from None
            return frame_from_frame_layout(data)
        location = handle.location
        try:
            data = store.get(artifact_digest=location.artifact_digest, tier=Tier(location.tier))
        except ArtifactNotFoundError:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame is gone",
                pin=root.pinned,
            ) from None
        return read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        )

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        record = self._recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        return None if record is None else record.body


__all__ = [
    "LiveRootSource",
    "frame_from_frame_layout",
]


def _pinned_revocation(revoked: SnapshotRevoked, pin: str | None) -> PinnedRootRevoked | None:
    """`revoked`, met by a root that pins the file `pin`, as the refusal that names its fix
    (`PinnedRootRevoked`), `None` for a root that pins none or a refusal that names it
    already."""
    if pin is None or isinstance(revoked, PinnedRootRevoked):
        return None
    return PinnedRootRevoked(revoked, artifact_digest=pin)
