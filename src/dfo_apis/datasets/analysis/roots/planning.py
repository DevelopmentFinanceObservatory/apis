"""The plan of an analysis root from records (`RootPlanner`)."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from dfo_apis.datasets.analysis.recipes.root_options import BASE_OPTIONS, mint_options
from dfo_apis.datasets.analysis.roots.frame_refs import record_options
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
    """Plans each root of one source from records (`RootPlan`): the version a root reads and
    the rendering its records name. Planning renders nothing and writes nothing."""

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
        """What the records say of `root`: the dataset version it names, read in the rendering it
        names (`at_version`).

        Raises:
            QueryOptionsInvalid: As `check_options_supported` refuses its rendering.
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
        """The version `named` names, read in the rendering it names, from records: its
        manifest (`load_stored`) and the rendering looked up (`read_of`, or `stated` for a
        groupby). A version a `StatVar` sum recorded from a stored `latest` frame whose window
        spans several years refuses in any rendering (`refuse_summed_version`). A sum over
        a party-totals cut is read from the cut's base.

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
        options = record_options(mint_options(named.rendering), coverage=stored.coverage)
        plan = RootPlan(named=named, stored=stored, options=options)
        if "groupby" in options and (base := self.cut_base(spec_id, content_version)) is not None:
            # The sum is read from the base with the cut in one rendering, the rendering that
            # version's frame would give, so it needs no file of the cut version.
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self.at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering)
            )
        return self.stated(plan) if "groupby" in options else self.read_of(plan)

    def stated(self, resolution: RootPlan) -> RootPlan:
        """`resolution`, a root stated with a groupby, with its rendering looked up (`read_of`)
        and the version's statistical variables (`VersionFacts.contributing`), which count what it
        summed, unless a stored rendering serves it whose `stat_vars_summed` warning counts them.
        A version whose statistical variables only its stored frame names resolves `count`."""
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
        """`resolution` with what its records serve for its options: the stored frame for the
        bare options. Else a version a minting of them records as made from the version
        (`RecordedRenderings.read`). Else the rendering the version links
        (`frame_rendering.linked_rendering`). A rendering none of them serves
        resolves `render`. Each
        lookup answers only a rendering that lists its file.

        Raises:
            RootExpired: The rendering the version links does not list any file of it.
            RollupNotSummableError: The root sums the statistical variables of a stored `latest` frame
                whose window spans several years through a groupby
                (`groupby.refuse_stored_mixed_latest_sum`).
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
        """The stored rendering of `mint` the records of the version `content_version`, whose
        manifest is `stored`, name: the version a minting of them recorded
        (`RecordedRenderings.read`), else the version's link
        (`frame_rendering.linked_rendering`), else `None`."""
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
        """The base version of `content_version` when a party-totals cut minted it (its record
        has a base and `frame_summed` false), else `None`."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or version.base_content_version is None:
            return None
        return version.base_content_version if version.frame_summed is False else None

    def refuse_summed_version(self, spec_id: str, content_version: str, stored: Manifest) -> None:
        """Refuse a root naming a version a `StatVar` sum recorded from a stored `latest` frame
        whose window spans several years, whatever rendering the root names
        (`recorded_rendering.refuse_summed_version`). A derived version's coverage is its
        base's, so only a version storing such a window reads its record and links.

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
        """The fewest rows the root `resolution`, waiting on its version's statistical variables (`count`),
        can be read with once they are known, from records: the fewest any version records
        that a recorded minting with a groupby made from its version, under the serving code
        index and render format, leaving party totals out as the root does. The rows the
        version records when no such version is recorded. A bound taken from it before the
        column is read refuses no tree the run computes, and the root, once read, is bounded
        again with what it reads (`verification._computed_again`)."""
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
