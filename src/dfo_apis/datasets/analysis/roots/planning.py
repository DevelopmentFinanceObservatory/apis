"""Plans an analysis root from records, without rendering or writing."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from dfo_apis.datasets.analysis.recipes.root_options import BASE_OPTIONS, mint_options
from dfo_apis.datasets.analysis.roots.plans import RootPlan
from dfo_apis.datasets.analysis.roots.recorded import RecordedRenderings
from dfo_apis.datasets.analysis.roots.rendering import rendered_count
from dfo_apis.datasets.analysis.roots.version_facts import VersionFacts
from dfo_apis.datasets.analysis.runner.requests import DatasetRoot, RootNotStored
from dfo_apis.datasets.frames.groupby import latest_window_spans_years
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.recorded_rendering import (
    mintings_rendered_under,
    refuse_summed_version,
)
from dfo_apis.datasets.render.reshape import check_options_supported
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.frame_rendering import linked_rendering
from dfo_apis.datasets.serving.reads.stored_reads import load_stored
from dfo_apis.datasets.wire.records.versions import rendering_stamp
from dfo_apis.stores.database.version_facts import ManifestFacts


class RootPlanner:
    def __init__(
        self,
        *,
        deps: DefinitionDeps,
        version_facts: VersionFacts,
        recorded: RecordedRenderings,
    ) -> None:
        self._deps = deps
        self._version_facts = version_facts
        self._recorded = recorded

    def resolution(self, root: DatasetRoot) -> RootPlan:
        """The plan of the dataset version `root` names.

        Raises:
            QueryOptionsInvalid: Its rendering is not supported.
            RootNotStored: No such version is stored.
            SnapshotRevoked: The version is taken down under the id the root posts.
        """
        deps = self._deps
        if root.rendering.groupby is not None:
            check_options_supported(
                MintOptions.model_validate(mint_options(root.rendering)),
                code_index=deps.code_index,
            )
        if deps.snapshot_reader.read_version(root.spec_id, root.content_version) is None:
            raise RootNotStored(
                spec_id=root.spec_id,
                content_version=root.content_version,
                reason="no such version is stored",
            )
        return self.at_version(root)

    def at_version(self, named: DatasetRoot) -> RootPlan:
        """The plan of a named version in the rendering it names. A sum over a party-totals cut is
        read from the cut's base.

        Raises:
            RollupNotSummableError: As `refuse_summed_version`.
        """
        spec_id, content_version = named.spec_id, named.content_version
        stored = load_stored(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            include_artifacts=False,
        )
        self.refuse_summed_version(spec_id, content_version, stored)
        options = mint_options(named.rendering)
        plan = RootPlan(named=named, stored=stored, options=options)
        if "groupby" in options and (base := self.cut_base(spec_id, content_version)) is not None:
            # One rendering of the base makes the cut and the sum, so no file of the cut version
            # is needed.
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self.at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering)
            )
        return self.stated(plan) if "groupby" in options else self.read_of(plan)

    def stated(self, resolution: RootPlan) -> RootPlan:
        """The plan of a root with a stated groupby."""
        spec_id, content_version = resolution.named.spec_id, resolution.named.content_version
        stated = self.read_of(resolution)
        if (
            stated.render == "none"
            and stated.served is not None
            and rendered_count(stated.served) is not None
        ):
            return stated
        stat_vars = self._version_facts.contributing(
            spec_id, content_version, resolution.stored.trace
        )
        if stat_vars is None:
            return replace(resolution, render="count")
        return replace(stated, stat_vars=tuple(stat_vars))

    def read_of(self, resolution: RootPlan) -> RootPlan:
        """`resolution` with what its records serve for its options, else `render`. Only a rendering
        that lists its file is served.

        Raises:
            RootExpired: The rendering the version links lists no file of it.
            RollupNotSummableError: The sum is over a stored `latest` frame spanning several years.
        """
        named, stored, options = resolution.named, resolution.stored, resolution.options
        spec_id, content_version = named.spec_id, named.content_version
        if not options.keys() - BASE_OPTIONS.keys():
            return replace(resolution, served=stored)
        mint = MintOptions.model_validate(options)
        recorded = self._linked(spec_id, content_version, mint, stored)
        if recorded is None:
            return replace(resolution, render="render")
        return replace(resolution, served=recorded)

    def _linked(
        self,
        spec_id: str,
        content_version: str,
        mint: MintOptions,
        stored: Manifest,
    ) -> Manifest | None:
        recorded = self._recorded.read(
            self._recorded.lookup(spec_id, content_version, mint, base=stored)
        )
        if recorded is not None:
            return recorded
        return linked_rendering(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            options=mint,
        )

    def cut_base(self, spec_id: str, content_version: str) -> str | None:
        """The base version of a version a party-totals cut minted, else `None`."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or version.base_content_version is None:
            return None
        return version.base_content_version if version.frame_summed is False else None

    def refuse_summed_version(self, spec_id: str, content_version: str, stored: Manifest) -> None:
        """Refuse, in any rendering, a version a `StatVar` sum recorded from a stored `latest` frame
        spanning several years.

        Raises:
            RollupNotSummableError: `content_version` is such a version.
        """
        window = stored.coverage.window
        if not latest_window_spans_years(window):
            return
        reader = self._deps.snapshot_reader
        refuse_summed_version(
            reader.read_version(spec_id, content_version),
            window,
            (
                location.rendering
                for location in reader.read_artifact_locations(spec_id, content_version)
            ),
        )

    def fewest_rows(self, resolution: RootPlan) -> int:
        """A lower bound, from records, on the rows of a root still waiting for its statistical
        variables. It must never exceed what the run computes, so no tree is refused wrongly.
        """
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        rows = stored.coverage.rows
        lister = self._deps.version_lister
        if lister is None:
            return rows
        stamp = rendering_stamp(self._deps.code_index.stamp.content_hash)
        cut = bool(resolution.options.get("without_party_totals"))
        for version in lister.list_head_versions(spec_id, head_content_version=content_version):
            if not any(
                minting.groupby is not None and minting.without_party_totals == cut
                for minting in mintings_rendered_under(
                    version, head_content_version=content_version, code_index_stamp=stamp
                )
            ):
                continue
            record = self._deps.snapshot_reader.read_version(spec_id, version.content_version)
            if record is not None and isinstance(record.facts, ManifestFacts):
                rows = min(rows, cast(int, record.facts.coverage["rows"]))
        return rows
