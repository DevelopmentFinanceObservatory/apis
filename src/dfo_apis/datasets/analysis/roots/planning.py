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
from dfo_apis.datasets.analysis.roots.heads import RequestHeads
from dfo_apis.datasets.analysis.roots.plans import Effect, RootPlan, Unserved
from dfo_apis.datasets.analysis.roots.read_effects import ReadEffects
from dfo_apis.datasets.analysis.roots.recorded import RecordedRenderings, data_artifact
from dfo_apis.datasets.analysis.roots.rendering import rendered_count
from dfo_apis.datasets.analysis.roots.version_facts import VersionFacts
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
    STORED,
    DatasetRoot,
    Latest,
    PinnedFileReplaced,
    RootNotStored,
    RootPin,
    SpecRoot,
)
from dfo_apis.datasets.frames.groupby import latest_window_spans_years, selected_contributors
from dfo_apis.datasets.render.recorded_rendering import (
    mintings_rendered_under,
    refuse_summed_version,
)
from dfo_apis.datasets.render.renditions import resolved_rendering_keys
from dfo_apis.datasets.render.reshape import check_options_supported
from dfo_apis.datasets.serving.heads.heads import served_spec
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.frame_rendering import head_rendering
from dfo_apis.datasets.serving.reads.stored_reads import load_stored
from dfo_apis.datasets.wire.models.manifest import Manifest
from dfo_apis.datasets.wire.models.mint import MintOptions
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
    renders nothing and branches on no mode; it is given none, and reaches the two modes only
    through `ReadEffects` and `VersionFacts`, which decide whether a write is made."""

    def __init__(
        self,
        *,
        deps: DefinitionDeps,
        heads: RequestHeads,
        version_facts: VersionFacts,
        recorded: RecordedRenderings,
        effects: ReadEffects,
    ) -> None:
        self._deps = deps
        self._heads = heads
        self._version_facts = version_facts
        self._recorded = recorded
        self._effects = effects

    def resolution(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        effects: list[Effect],
    ) -> RootPlan:
        """What the records say of `root` read under `latest`, in every mode alike: the
        dataset version it reads (`RequestHeads.stored_head`, `RequestHeads.newest_version`, else the version it pins),
        then that version read as a dataset root naming it is (`at_version`). It renders
        nothing and branches on no mode. A verification (`render` false) writes nothing
        while it reads.

        Raises:
            QueryOptionsInvalid, RootNotStored: As `resolve`.
            HeadsUnsettled: As `RequestHeads.newest_version`.
            AnalysisPending, RefreshRebuildFailed: As `RequestHeads.stored_head`.
            SnapshotRevoked: The version is taken down under the id the root posts.
            _SettleNeeded: As `RequestHeads.newest_version`.
        """
        deps = self._deps
        if root.rendering.groupby is not None:
            check_options_supported(
                MintOptions.model_validate(mint_options(root.rendering)),
                code_index=deps.code_index,
            )
        if (
            isinstance(root, DatasetRoot)
            and deps.snapshot_reader.read_version(root.spec_id, root.content_version) is None
        ):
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
        if latest == STORED:
            head = self._heads.stored_head(root, trace_id=trace_id)
            resolution = self.at_version(
                DatasetRoot(
                    spec_id=head.spec_id,
                    content_version=head.content_version,
                    rendering=root.rendering,
                    artifact_digest=root.artifact_digest,
                ),
                path_words=path_words,
                codes=codes,
                revoked_under=(root.spec_id,),
                unserved=True,
                posted=False,
                effects=effects,
            )
            return replace(resolution, head=head)
        if isinstance(root, SpecRoot) or latest:
            served = served_spec(spec_id=root.spec_id, deps=deps, trace_id=trace_id)
            version = self._heads.newest_version(served, posted=root.spec_id, trace_id=trace_id)
            return self.at_version(
                DatasetRoot(
                    spec_id=served.spec_id,
                    content_version=version,
                    rendering=root.rendering,
                    artifact_digest=root.artifact_digest,
                ),
                path_words=path_words,
                codes=codes,
                revoked_under=(root.spec_id,),
                posted=False,
                effects=effects,
            )
        return self.at_version(root, path_words=path_words, codes=codes, effects=effects)

    def at_version(
        self,
        named: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        revoked_under: Sequence[str] = (),
        unserved: bool = False,
        posted: bool = True,
        cut: RootPlan | None = None,
        effects: list[Effect],
    ) -> RootPlan:
        """The version `named` names, read in the rendering it names, from records: its
        manifest (`load_stored`, revocations judged under `revoked_under`), its statistical variables where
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
        nothing more and asks for no fact, so a refused root reads no statistical variables, decodes no
        frame, marks and renews nothing, and `_final` raises its refusal. The facts an earlier
        plan of it learned stay written: a head settled (`settle_head`) and a sum the fold
        refused (`record_sum_refused`). `posted` is whether `named`
        is the version the request root posts (`RootPin.posted`). A root that names columns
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
        stored frame, enforce the refusal before reading that frame. Record writes made during
        the reads in `effects`.

        Raises:
            RollupNotSummableError: As `refuse_summed_version`.
        """
        spec_id, content_version = named.spec_id, named.content_version
        stored = load_stored(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            include_artifacts=False,
            revoked_under=revoked_under,
        )
        self.refuse_summed_version(spec_id, content_version, stored)
        options = record_options(mint_options(named.rendering), coverage=stored.coverage)
        plan = RootPlan(
            named=named,
            stored=stored,
            revoked_under=tuple(revoked_under),
            options=options,
            pinned=None if cut is None else cut.pinned,
            pin_refused=None if cut is None else cut.pin_refused,
        )
        if cut is None and named.artifact_digest is not None:
            pinned = RootPin(
                spec_id=spec_id,
                content_version=content_version,
                artifact_digest=named.artifact_digest,
                posted=posted,
            )
            plan = self.pinned_link(replace(plan, pinned=pinned), unserved=unserved)
            # Over a party-totals cut the verdict waits until the plan is known to read the
            # cut's rows unsummed, and dropped when it sums them from the base.
            if plan.pin_refused is not None and self.cut_base(spec_id, content_version) is None:
                return plan
        refused = plan.pin_refused
        unsummed = path_words is None and "groupby" not in options
        if unsummed:
            return (
                plan
                if refused is not None
                else self.read_of(plan, unserved=unserved, effects=effects)
            )
        # A stated groupby sums, so its verdict, had only over a cut, is dropped.
        plan = replace(plan, pin_refused=None)
        if path_words is None:
            return self.stated(plan, unserved=unserved, effects=effects)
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
                revoked_under=revoked_under,
                unserved=unserved,
                cut=replace(plan, pin_refused=refused),
                effects=effects,
            )
        if groupby is None and "groupby" not in options and refused is not None:
            return replace(plan, pin_refused=refused)
        plan = replace(plan, stat_vars=tuple(stat_vars))
        if groupby is None:
            return self.read_of(plan, unserved=unserved, effects=effects)
        plan = replace(plan, implied=groupby)
        # The sum's reads are dropped only where the plan has a pin's refusal.
        summing: list[Effect] = []
        summed = self.read_of(
            replace(plan, options={**options, "groupby": groupby}, pin_linked=None, pin_effects=()),
            unserved=unserved,
            effects=summing,
        )
        if summed.render == "none":
            effects.extend(summing)
            return summed
        # No record serves the sum: one the door refused on an earlier read, or earlier in this
        # request, is read unsummed, before anything is rendered or folded.
        sum_refused = self._version_facts.recorded_refusal(spec_id, content_version, summed.options)
        if refused is not None and sum_refused is not None:
            return replace(plan, pin_refused=refused)
        effects.extend(summing)
        if sum_refused is None:
            return summed
        return self.read_of(
            replace(plan, sum_refused=sum_refused), unserved=unserved, effects=effects
        )

    def stated(self, resolution: RootPlan, *, unserved: bool, effects: list[Effect]) -> RootPlan:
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
                revoked_under=resolution.revoked_under,
                unserved=unserved,
                cut=resolution,
                effects=effects,
            )
        stated = self.read_of(resolution, unserved=unserved, effects=effects)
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

    def read_of(self, resolution: RootPlan, *, unserved: bool, effects: list[Effect]) -> RootPlan:
        """`resolution` with what its records serve for its options: the stored frame for the
        bare options. Else a version a minting of them records as made from the version
        (`RecordedRenderings.rendering`), which with `unserved` resolves `same_version` when its frame
        or file is not served. Else the rendering the version links
        (`current.head_rendering` rendering nothing). A minting none of them serves resolves
        `new_version`, and any other rendering `same_version`, at the version named. Each
        lookup answers only a rendering that lists its file.

        A root that reads the file its pin names (`RootPlan.pin_linked`) reads the rendering
        its verdict found, which lists the pinned file, looks up no link again, and makes the
        writes that read has (`RootPlan.pin_effects`). Any other root, pinned or not, is
        read from its records here. The writes its reads make join `effects`.

        Raises:
            RootExpired: The rendering the version links does not list any file of it.
            RollupNotSummableError: The root sums the statistical variables of a stored `latest` frame
                whose window spans several years through a groupby
                (`groupby.refuse_stored_mixed_latest_sum`).
        """
        named, stored, options = resolution.named, resolution.stored, resolution.options
        spec_id, content_version = named.spec_id, named.content_version
        if not options.keys() - BASE_OPTIONS.keys():
            return replace(resolution, served=stored, version=content_version)
        mint = MintOptions.model_validate(options)
        if (linked := resolution.pin_linked) is not None:
            effects.extend(resolution.pin_effects)
            return replace(resolution, served=linked, version=linked.content_version)
        found = self._recorded.lookup(
            spec_id,
            content_version,
            mint,
            base=lambda: stored,
            revoked_under=resolution.revoked_under,
        )
        recorded, read = self._recorded.read(spec_id, content_version, found, unserved=unserved)
        effects.extend(read)
        if isinstance(recorded, Unserved):
            return replace(
                resolution,
                render="same_version",
                version=recorded.content_version,
                rendering_keys=recorded.rendering_keys,
            )
        if recorded is None:
            recorded = head_rendering(
                subject_id=spec_id,
                content_version=content_version,
                deps=self._deps,
                options=mint,
                trace_id=None,
                coverage_snapshot=self._deps.coverage.snapshot(),
                render=False,
                revoked_under=resolution.revoked_under,
            )
            effects.extend(self._effects.read_marked(spec_id, content_version, recorded))
        if recorded is None:
            if mint.groupby is not None or mint.without_party_totals:
                return replace(resolution, render="new_version")
            keys = resolved_rendering_keys(
                mint,
                site=self._deps.settings.site,
                enrichment_digest=self._deps.code_index.enrichment_digest,
            )(stored)
            return replace(
                resolution,
                render="same_version",
                version=content_version,
                rendering_keys=tuple(keys),
            )
        return replace(resolution, served=recorded, version=recorded.content_version)

    def pinned_link(self, plan: RootPlan, *, unserved: bool) -> RootPlan:
        """`plan` with its pin's verdict (`_pin_verdict`) decided from what the version
        `plan.named` names serves now for the rendering it names, with no write a read makes:
        the file it reads (`RootPlan.pin_linked`) and the writes reading it makes
        (`RootPlan.pin_effects`), or the refusal (`RootPlan.pin_refused`). Every plan decides
        it again and keeps nothing for the next, so a link that moves between plans or sources
        refuses on the next plan.

        A root that reads the file (`reads_file`) needs it served: the recorded version's
        file (`RecordedRenderings.read` with the file), which with `unserved` refuses when the
        version serves none, else the version's link (`current.head_rendering` rendering
        nothing).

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
        mint = MintOptions.model_validate(plan.options)
        found = self._recorded.lookup(
            spec_id,
            content_version,
            mint,
            base=lambda: plan.stored,
            revoked_under=plan.revoked_under,
        )
        recorded, effects = self._recorded.read(
            spec_id, content_version, found, unserved=unserved, file_held=True
        )
        if isinstance(recorded, Unserved):
            return replace(plan, pin_refused=PinnedFileReplaced(pin=pinned, linked=None))
        if recorded is None:
            recorded = head_rendering(
                subject_id=spec_id,
                content_version=content_version,
                deps=self._deps,
                options=mint,
                trace_id=None,
                coverage_snapshot=self._deps.coverage.snapshot(),
                render=False,
                revoked_under=plan.revoked_under,
            )
            effects = (
                ()
                if recorded is None
                else self._effects.read_marked(spec_id, content_version, recorded)
            )
        if (refused := _pin_verdict(pinned, recorded)) is not None:
            return replace(plan, pin_refused=refused)
        assert recorded is not None, "a pin that holds names the file its rendering links"
        return replace(plan, pin_linked=recorded, pin_effects=effects)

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
