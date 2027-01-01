"""Reads the roots of a stored `ops_` recipe again for a verification (`LiveRootSource`).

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
plans the root again once it is, at most `MOST_PLANS` times.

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
)
from dfo_apis.datasets.analysis.runner.covering import bilateral_flows_alone
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    Latest,
    LocatedRoot,
    RenderNeeded,
    ResolvedRoot,
    RootExpired,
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
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes
from dfo_data_tools.indexes.code_index.views.additivity import is_ratio
from dfo_data_tools.materialise.output.profile import OutputProfile


class LiveRootSource:
    """`analysis.RootSource` over the Datasets surface's stores, for one verification.

    `resolve` renders nothing and reads no frame: it raises `StatVarsNeeded` or `RenderNeeded`, each
    including how to resolve it. An in-memory rendering takes no ledger reservation itself, so it is
    made only under that of the verification that priced it.
    """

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
        return self._deps.code_index

    def is_ratio(self, unit: UnitCell) -> bool:
        return is_ratio(unit)

    def rules(self) -> None:
        """None: the cells of its frames decide."""

    def resolve(self, root: DatasetRoot, *, latest: Latest) -> ResolvedRoot:
        """The version `root` is read at (`RootSource.resolve`), planned from records
        (`_planned`). A stated groupby the code index cannot serve refuses first
        (`check_options_supported`), before any version, stored rendering or answer is looked
        up by it.

        Raises:
            QueryOptionsInvalid: As `check_options_supported` refuses `root`'s rendering.
            StatVarsNeeded: The root's sum waits on its version's statistical variables. Its
                `read` reads them and resolves the root again.
            RenderNeeded: No stored file serves the root's rendering. Its `read` makes it.
            TypeError: `latest` asks for another version than `root` names.
        """
        if latest:
            raise TypeError(f"a verification reads the versions its roots name, not {root!r}")
        return self._resolve_root(root)

    def _resolve_root(self, root: DatasetRoot, *, count: bool = False) -> ResolvedRoot:
        """`resolve`, reading a version's `stat_var` column with `count`. The root is planned from
        records (`_planned`). A plan that waits on a fact (`Needs`) acquires it (`_acquire`) and
        the root is planned again, so each plan has more than the last, and at most `MOST_PLANS`
        are made."""
        try:
            for _ in range(MOST_PLANS):
                planned = self._planned(root)
                if not isinstance(planned, Needs):
                    return self._final(planned)
                self._acquire(planned, count=count)
        except StatVarsNeeded as needed:
            needed.read = partial(self._resolve_root, root, count=True)
            raise
        raise RuntimeError(f"{root!r} still waits on a fact after {MOST_PLANS} plans")

    def _planned(self, root: DatasetRoot) -> RootPlan | Needs:
        """The plan of `root` from its records (`RootPlanner.resolution`), or the fact it waits
        on: statistical variables only the version's stored frame names (`stat_vars`), or a
        rendering that no stored file serves (`render`)."""
        plan = self._planner.resolution(root)
        if plan.render == "none":
            return plan
        return Needs(kind="stat_vars" if plan.render == "count" else "render", plan=plan)

    def _final(self, plan: RootPlan) -> ResolvedRoot:
        """The root the records serve for a final `plan`."""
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
        """Acquire what `needs` waits on, or raise how the verification resolves it. The refusals
        that records decide for a rendering are made here, before it is made.

        Raises:
            StatVarsNeeded: The variables are to be read and `count` is false.
            RenderNeeded: The rendering is to be made.
            RootExpired: The stored frame cannot make the rendering.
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
        )
        raise RenderNeeded(
            spec_id=spec_id,
            content_version=content_version,
            rows=stored.coverage.rows,
            options=plan.options,
            read=partial(self._in_memory, plan, planned),
            charge=planned.charge.bytes,
        )

    def _finished(self, resolution: RootPlan, root: ResolvedRoot) -> ResolvedRoot:
        """`root`, read as `resolution` says."""
        return replace(
            root,
            newest_year=partial(self._newest_year, resolution),
            bilateral_flows_alone=partial(self._bilateral_flows_alone, resolution),
        )

    def _bilateral_flows_alone(self, resolution: RootPlan) -> bool:
        stored = resolution.stored
        return bilateral_flows_alone(
            stored.definition.identity, stored.trace, codes=self._deps.code_index
        )

    def _newest_year(self, resolution: RootPlan) -> int | None:
        return reported_through(
            self._deps.coverage.snapshot().index,
            resolution.stored.trace,
            of=lambda held: self._selected(held, resolution.options.get("groupby") or {}),
        )

    def _in_memory(self, resolution: RootPlan, planned: UnstoredPlan) -> ResolvedRoot:
        """The root `resolution` reads with its rendering made in memory by the plan `planned`
        from the version's stored frame (`current.render_unstored`), storing nothing and reading
        no record, for a verification, which has the reservation that prices it.

        Raises:
            RootExpired: The stored frame cannot make the rendering.
            RuntimeError: The process has a ledger and the context holds no reservation of it.
        """
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        unstored = render_unstored(
            subject_id=spec_id,
            content_version=content_version,
            planned=planned,
            manifest=stored,
            deps=self._deps,
            coverage_snapshot=self._deps.coverage.snapshot(),
        )
        if unstored is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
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
    ) -> UnstoredPlan:
        """Plan an in-memory rendering from records, making the refusals they decide.

        Raises:
            RootExpired: The stored frame cannot make the rendering.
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
            )
        return planned

    def _stored_profile(self, spec_id: str, content_version: str) -> OutputProfile | None:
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
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        base = (
            base
            or (version.base_content_version if version is not None else None)
            or content_version
        )
        root = replace(root, base_content_version=listed_base(options, base))
        rendered = rendered_count(manifest)
        if rendered is not None:
            # A stored `stat_vars_summed` warning predates re-keys, so that groupby summed.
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
        return selected_contributors(
            contributors,
            index=self._deps.code_index,
            codes=groupby.get("codes"),
            levels=groupby.get("levels"),
        )

    def _adds(
        self, contributors: Sequence[str], groupby: Mapping[str, Any], trace: Mapping[str, Any]
    ) -> bool:
        """Whether `groupby` adds `contributors` together. A spliced composite's components are
        keyed apart and add nothing. A stacked composite's components share their kept codes, so
        they add.
        """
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
            move_facts=unstored.artifact.move_facts if unstored.artifact is not None else None,
            # A root rendered in memory is priced before it renders, so it bounds no groups.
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
        """`root` with the stored frame that `read` needs located.

        Raises:
            RootExpired: The version has no servable stored frame.
            SnapshotRevoked: The version is taken down.
            OverCeilingError: A frame1 document past its decode bound.
        """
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
            )
        refuse_frame1_past_decode_bound(
            location, max_bytes=self._deps.settings.frame1_decode_max_bytes
        )
        return LocatedRoot.of(
            replace(root, source=LocatedFrame(location)),
            read_bytes=pricing.root_read_bytes(location, rows=root.rows or 0),
        )

    def read(self, root: LocatedRoot) -> Frame:
        """Raises:
        RootExpired: The file or stored frame is gone.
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
            try:
                data = store.get(
                    artifact_digest=handle.artifact.artifact_digest, tier=Tier(handle.artifact.tier)
                )
            except ArtifactNotFoundError:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason="its file is gone",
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
