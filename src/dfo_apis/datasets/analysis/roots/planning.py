"""The plan of an analysis root from records (`RootPlanner`), and the sum a request root
implies (`implied_groupby`).

A request root that states no `groupby`, under a step other than `filter`, and whose
version's frame has more than one `StatVar` with data (`description_record.summed_refs`) is
read summed (`implied_groupby`), unless a step over it names `stat_var`: its options gain
`groupby` `{by: <"time_period" and the summable axes its steps name, sorted>, op: "sum"}`, and
`codes`, the code dcids the filters over it keep on each axis `by` keeps, when they keep some
(`analysis.PlannedRoot`), so its record, the recipe's normal form and the format 2 ref state the
sum.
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
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes


def implied_groupby(
    stat_vars: Sequence[str],
    *,
    path_words: frozenset[str],
    code_index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any] | None:
    """The `groupby` a root read with no stated one is read with, from the statistical variables with data
    in its version, `stat_vars` as bare dcids (`VersionFacts.contributing`), and the words
    the steps over it name: none when the words name `stat_var` or there are fewer than two
    statistical variables, else `{by, op: "sum"}`, `by` `time_period` and the summable axes those statistical variables
    decode (`dfo_data_tools.indexes.code_index` declarations) that the words name, as the axis or as its
    `stat_var_<axis>` column, sorted as `mint_options` sorts a stated `by`: the groupby a
    caller following the refusal's summed read states. The datasets door sums every other
    summable axis away, and `stat_var` with them (conformance C120).

    `codes`, the code dcids the filters over the root keep on each axis
    (`analysis.PlannedRoot`), becomes the groupby's `codes` on each axis `by` keeps, sorted and
    each once as `GroupbyOptions` has them, so the sum reads only the statistical variables whose rows
    those filters keep (conformance C120b); a groupby keeping none of their axes has none, and
    neither has one selecting none of `stat_vars` (`selected_contributors`), whose sum would be
    empty where the filter over the unselected sum lists the values its column has
    (`unmatched_breakdown_values`)."""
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
    """The refusal of a root pinned to `pinned`, whose version links `linked` for the rendering
    it names, `None` for none that is servable: `None` when `linked` lists the pinned file,
    else the refusal naming the file it lists in its place, or none."""
    artifact = None if linked is None else data_artifact(linked)
    digest = None if artifact is None else artifact.artifact_digest
    if digest != pinned.artifact_digest:
        return PinnedFileReplaced(pin=pinned, linked=digest)
    return None


class RootPlanner:
    """Plans each root of one source from records (`RootPlan`): the version a root reads, the
    rendering its records name, the pin it states and the sum its options imply. Planning
    renders nothing and writes nothing."""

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
        """The version `named` names, read in the rendering it names, from records: its
        manifest (`load_stored`), its statistical variables where
        the root's version or record depends on them (`VersionFacts.contributing`), the groupby the
        planner implies from them (`implied_groupby`), and the rendering looked up
        (`read_of`). `path_words` may imply a sum, so they always need the statistical variables. A stated
        groupby needs them only to count what it summed (`_resolved`), so one whose stored
        rendering states that count in its `stat_vars_summed` warning reads none. An implied
        sum no record serves is checked for a refusal an earlier read recorded
        (`VersionFacts.recorded_refusal`), which leaves the read unsummed, before anything renders or
        folds; a recorded sum never refused, so it does not cost any such read. A version whose statistical variables
        only its stored frame names resolves `count`.

        A sum, implied or stated, over a version a party-totals cut minted reads the cut's
        base version with the cut and the sum in one rendering (`cut_base`), the rendering
        that version's frame would give, so the sum does not need the cut version's
        file. That read is planned here again at the base, from the plan of the cut version
        (`cut`), whose pin and verdict it includes. A version a `StatVar` sum recorded from a
        stored `latest` frame whose window spans several years refuses in any rendering
        (`refuse_summed_version`).

        A root that pins a file (`DatasetRoot.artifact_digest`) has its verdict
        (`RootPlan.pin_refused`) decided from the link of the rendering it names before
        anything else is read or written, on every plan (`pinned_link`). A refused plan reads
        nothing more and asks for no fact, so a refused root reads no statistical variables and
        decodes no frame, and `_final` raises its refusal. A root that names columns
        reads the file the verdict found, and a sum the planner implies over it, judged the
        same way, reads a rendering of the same version summed. A root that reads no file of
        the version it names is vouched for by the pin at resolution only and read as the
        unpinned root's is: one that reads a stored frame, a stated sum or cut naming no
        columns or the bare frame (`pinned_link`), and a sum, stated or implied, with columns
        or without, over a party-totals cut, read from the cut's base. A cut version's verdict
        is decided first like any other and recorded on the plan: it stands once the plan reads
        the cut's rows unsummed, at the cut version or at its base, where no sum is implied or
        a recorded refusal leaves the sum unsummed, and it is dropped when the plan sums from
        the base. If the statistical variables needed to decide this are available only in the
        stored frame, enforce the refusal before reading that frame.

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
            # Over a party-totals cut the verdict waits until the plan is known to read the
            # cut's rows unsummed, and dropped when it sums them from the base.
            if plan.pin_refused is not None and self.cut_base(spec_id, content_version) is None:
                return plan
        refused = plan.pin_refused
        unsummed = path_words is None and "groupby" not in options
        if unsummed:
            return plan if refused is not None else self.read_of(plan)
        # A stated groupby sums, so its verdict, had only over a cut, is dropped.
        plan = replace(plan, pin_refused=None)
        if path_words is None:
            return self.stated(plan)
        stat_vars = self._version_facts.contributing(spec_id, content_version, stored.trace)
        if stat_vars is None and refused is not None:
            # Only the stored frame names the statistical variables that decide whether the root sums from
            # the base, and the frame is read for no root that may yet refuse for its pin.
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
        # No record serves the sum: one the door refused on an earlier read, or earlier in this
        # request, is read unsummed, before anything is rendered or folded.
        sum_refused = self._version_facts.recorded_refusal(spec_id, content_version, summed.options)
        if refused is not None and sum_refused is not None:
            return replace(plan, pin_refused=refused)
        if sum_refused is None:
            return summed
        return self.read_of(replace(plan, sum_refused=sum_refused))

    def stated(self, resolution: RootPlan) -> RootPlan:
        """`resolution`, a root stated with a groupby and no path words, read as `at_version`
        reads it: over the base of a party-totals cut (`cut_base`), then the rendering looked
        up (`read_of`), with the version's statistical variables (`VersionFacts.contributing`) unless a stored
        rendering serves it whose `stat_vars_summed` warning counts what it summed."""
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
        """`resolution` with what its records serve for its options: the stored frame for the
        bare options. Else a version a minting of them records as made from the version
        (`RecordedRenderings.read`). Else the rendering the version links
        (`frame_rendering.linked_rendering`). A rendering none of them serves
        resolves `render`. Each
        lookup answers only a rendering that lists its file.

        A root that reads the file its pin names (`RootPlan.pin_linked`) reads the rendering
        its verdict found, which lists the pinned file, and looks up no link again. Any other
        root, pinned or not, is read from its records here.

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
        """The stored rendering of `mint` the records of the version `content_version`, whose
        manifest is `stored`, name: the version a minting of them recorded
        (`RecordedRenderings.read` with `file_held`), else the version's link
        (`frame_rendering.linked_rendering`), else `None`."""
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
        """`plan` with its pin's verdict (`_pin_verdict`) decided from what the version
        `plan.named` names serves now for the rendering it names: the file it reads
        (`RootPlan.pin_linked`), or the refusal (`RootPlan.pin_refused`). Every plan decides
        it again and keeps nothing for the next, so a link that moves between plans or sources
        refuses on the next plan.

        A root that reads the file (`reads_file`) needs it served: the recorded version's
        file (`RecordedRenderings.read` with the file), else the version's link
        (`frame_rendering.linked_rendering`).

        A root that reads its version's stored frame and no file, a sum or cut naming no
        columns or the bare frame, is vouched for by the pin at resolution only: the version
        it names is stored and not taken down (`load_stored`, read before the verdict), and
        the stored frame's rows are fixed by its `content_version`, so no file is looked up
        and the root is read as the unpinned root is, its rendering made again if it must be,
        whatever file that render lists."""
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
        index and render format, leaving party totals out as the root does, or from the base
        a party-totals cut minted it from, which a sum of it reads (`cut_base`). The rows the
        version records when no such version is recorded. A bound taken from it before the
        column is read refuses no tree the run computes, and the root, once read, is bounded
        again with what it reads (`analysis._computed_again`)."""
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
