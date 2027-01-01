"""Plans an analysis root from records, without rendering or writing, and implies the sum a request
root that states no `groupby` is read with, so its record and recipe state that sum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.datasets.analysis.recipes.root_options import BASE_OPTIONS, mint_options
from dfo_apis.datasets.analysis.roots.frame_refs import reads_file, record_options
from dfo_apis.datasets.analysis.roots.plans import RootPlan
from dfo_apis.datasets.analysis.roots.recorded import RecordedRenderings, data_artifact
from dfo_apis.datasets.analysis.roots.rendering import rendered_count
from dfo_apis.datasets.analysis.roots.version_facts import VersionFacts
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
    DatasetRoot,
    PinnedFileReplaced,
    RootNotStored,
    RootPin,
)
from dfo_apis.datasets.frames.groupby import latest_window_spans_years, selected_contributors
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
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes


def implied_groupby(
    stat_vars: Sequence[str],
    *,
    path_words: frozenset[str],
    code_index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any] | None:
    """The sum a root with no stated `groupby` is read with: none when a step names `stat_var` or
    the version has fewer than two statistical variables, else `by` `time_period` and the axes
    the steps name.

    It must match the summed read the datasets door's refusal states. `codes` keeps only the
    statistical variables the filters keep, and is dropped when it would select none, since an empty
    sum would hide the values `unmatched_breakdown_values` lists.
    """
    if STAT_VAR_WORD in path_words:
        return None
    if len(stat_vars) < 2:
        return None
    summable = summable_axes(code_index.declarations)
    axes: set[str] = set()
    for dcid in stat_vars:
        if (row := code_index.statvar_by_dcid(dcid)) is not None:
            axes.update(summable.intersection(row.constraint_properties))
    named = {word.removeprefix(STAT_VAR_PREFIX) for word in path_words} & axes
    groupby: dict[str, Any] = {"by": sorted({TIME_PERIOD_COLUMN, *named}), "op": "sum"}
    selected = {axis: sorted(set(kept)) for axis, kept in (codes or {}).items() if axis in named}
    if selected and selected_contributors(stat_vars, index=code_index, codes=selected):
        groupby["codes"] = dict(sorted(selected.items()))
    return groupby


def _pin_verdict(pinned: RootPin, linked: Manifest | None) -> PinnedFileReplaced | None:
    """`None` when `linked` still lists the pinned file, else the refusal."""
    artifact = None if linked is None else data_artifact(linked)
    digest = None if artifact is None else artifact.artifact_digest
    if digest != pinned.artifact_digest:
        return PinnedFileReplaced(pin=pinned, linked=digest)
    return None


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

    def resolution(
        self,
        root: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
    ) -> RootPlan:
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
                pin=None
                if root.artifact_digest is None
                else RootPin(
                    spec_id=root.spec_id,
                    content_version=root.content_version,
                    artifact_digest=root.artifact_digest,
                ),
            )
        return self.at_version(root, path_words=path_words, codes=codes)

    def at_version(
        self,
        named: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        cut: RootPlan | None = None,
    ) -> RootPlan:
        """The plan of a named version in the rendering it names, with the sum `path_words` imply.

        A sum over a party-totals cut is read from the cut's base.

        A pin is decided before anything is read or written, and a refused plan asks for no fact.
        Over a cut, the refusal is dropped if the plan sums from the base. It must be enforced
        before the stored frame is read for statistical variables.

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
        plan = RootPlan(
            named=named,
            stored=stored,
            options=options,
            pinned=None if cut is None else cut.pinned,
            pin_refused=None if cut is None else cut.pin_refused,
        )
        if cut is None and named.artifact_digest is not None:
            pinned = RootPin(
                spec_id=spec_id,
                content_version=content_version,
                artifact_digest=named.artifact_digest,
            )
            plan = self.pinned_link(replace(plan, pinned=pinned))
            # Over a cut the verdict waits until the plan is known not to sum from the base.
            if plan.pin_refused is not None and self.cut_base(spec_id, content_version) is None:
                return plan
        refused = plan.pin_refused
        unsummed = path_words is None and "groupby" not in options
        if unsummed:
            return plan if refused is not None else self.read_of(plan)
        plan = replace(plan, pin_refused=None)
        if path_words is None:
            return self.stated(plan)
        stat_vars = self._version_facts.contributing(spec_id, content_version, stored.trace)
        if stat_vars is None and refused is not None:
            # A root that may yet refuse for its pin must not have its frame read.
            return replace(plan, pin_refused=refused)
        if stat_vars is None:
            return replace(plan, render="count")
        groupby = implied_groupby(
            stat_vars, path_words=path_words, code_index=self._deps.code_index, codes=codes
        )
        if (groupby is not None or "groupby" in options) and (
            base := self.cut_base(spec_id, content_version)
        ) is not None:
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self.at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering),
                path_words=path_words,
                codes=codes,
                cut=replace(plan, pin_refused=refused),
            )
        if groupby is None and "groupby" not in options and refused is not None:
            return replace(plan, pin_refused=refused)
        plan = replace(plan, stat_vars=tuple(stat_vars))
        if groupby is None:
            return self.read_of(plan)
        plan = replace(plan, implied=groupby)
        summed = self.read_of(
            replace(plan, options={**options, "groupby": groupby}, pin_linked=None)
        )
        if summed.render == "none":
            return summed
        # A sum refused on an earlier read is read unsummed, before anything is rendered or folded.
        sum_refused = self._version_facts.recorded_refusal(spec_id, content_version, summed.options)
        if refused is not None and sum_refused is not None:
            return replace(plan, pin_refused=refused)
        if sum_refused is None:
            return summed
        return self.read_of(replace(plan, sum_refused=sum_refused))

    def stated(self, resolution: RootPlan) -> RootPlan:
        """A plan for a root with a stated groupby and no path words."""
        named = resolution.named
        spec_id, content_version = named.spec_id, named.content_version
        if (base := self.cut_base(spec_id, content_version)) is not None:
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self.at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering),
                path_words=None,
                codes=None,
                cut=resolution,
            )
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
        if (linked := resolution.pin_linked) is not None:
            return replace(resolution, served=linked)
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
        *,
        file_held: bool = False,
    ) -> Manifest | None:
        recorded = self._recorded.read(
            self._recorded.lookup(spec_id, content_version, mint, base=stored),
            file_held=file_held,
        )
        if recorded is not None:
            return recorded
        return linked_rendering(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            options=mint,
        )

    def pinned_link(self, plan: RootPlan) -> RootPlan:
        """`plan` with its pin decided against what the version serves now, on every plan, so a link
        that moves refuses on the next one.

        A root reading a stored frame and no file is vouched for at resolution only, since its rows
        are fixed by `content_version`.
        """
        pinned = plan.pinned
        assert pinned is not None, "a verdict is decided for a root that pins a file"
        named = plan.named
        spec_id, content_version = named.spec_id, named.content_version
        if not reads_file(plan.options):
            return plan
        recorded = self._linked(
            spec_id,
            content_version,
            MintOptions.model_validate(plan.options),
            plan.stored,
            file_held=True,
        )
        if (refused := _pin_verdict(pinned, recorded)) is not None:
            return replace(plan, pin_refused=refused)
        assert recorded is not None, "a pin that holds names the file its rendering links"
        return replace(plan, pin_linked=recorded)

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
        sources = [(content_version, cut)]
        if (base := self.cut_base(spec_id, content_version)) is not None:
            sources.append((base, True))
        for head, without_party_totals in sources:
            for version in lister.list_head_versions(spec_id, head_content_version=head):
                if not any(
                    minting.groupby is not None
                    and minting.without_party_totals == without_party_totals
                    for minting in mintings_rendered_under(
                        version, head_content_version=head, code_index_stamp=stamp
                    )
                ):
                    continue
                record = self._deps.snapshot_reader.read_version(spec_id, version.content_version)
                if record is not None and isinstance(record.facts, ManifestFacts):
                    rows = min(rows, cast(int, record.facts.coverage["rows"]))
        return rows
