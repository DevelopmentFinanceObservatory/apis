"""The source a build computes over, which reads each root from a stored version.

A read is priced before it is made. An input whose definition says nothing of a party has that
party's group totals among its rows, so every step reads it without them, and the version warns.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UnitCell

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.kernel.memberships import Amounts, Memberships
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import NOT_KNOWN, onto
from dfo_analysis_engine.run.calls import LeftOutNames
from dfo_analysis_engine.run.missing_years import ZeroYears
from dfo_analysis_engine.run.one_year import SummedRows
from dfo_analysis_engine.run.policy import CoreContributors
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.leave_out import Covered, Covers, LeavingOut, LeftOutMember
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    PLACE_ROLE,
    TYPED_ROLES,
    type_column,
)
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.builds import frame_facts
from dfo_apis.datasets.analysis.builds.absent_codes import (
    may_lack_a_code,
    of_members,
)
from dfo_apis.datasets.analysis.builds.absent_years import (
    BaseYears,
    base_read,
    counted_years,
)
from dfo_apis.datasets.analysis.builds.compared_units import compared_unit
from dfo_apis.datasets.analysis.builds.findings import (
    TotalsCut,
)
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.input_measures import (
    Measured,
)
from dfo_apis.datasets.analysis.builds.plan import Read
from dfo_apis.datasets.analysis.builds.result_measures import (
    computed_node,
)
from dfo_apis.datasets.analysis.builds.row_measures import RowMeasures
from dfo_apis.datasets.analysis.builds.run import Run, Shared
from dfo_apis.datasets.analysis.builds.step_columns import (
    LEVEL_OPS,
    PARTY_COLUMNS,
    PARTY_OPS,
    place_type_cells,
    with_step_columns,
)
from dfo_apis.datasets.analysis.builds.step_kinds import (
    StepsAsked,
    checks_amounts,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.summed_frames import (
    TOTAL,
    lines_with_rows,
    one_row_a_line,
    summed_amounts,
)
from dfo_apis.datasets.analysis.builds.summed_roots import SummedRoot
from dfo_apis.datasets.analysis.builds.tree import (
    latest_asked,
    reads_two_roots,
)
from dfo_apis.datasets.analysis.builds.variable_measures import distinct_cells, measures_apart
from dfo_apis.datasets.analysis.builds.variable_names import (
    resolved_variables,
)
from dfo_apis.datasets.analysis.builds.version_frames import (
    read_version_frame,
    version_rows,
)
from dfo_apis.datasets.analysis.counted_twice import (
    BuildReads,
    run_memberships,
)
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for
from dfo_apis.datasets.analysis.runner.covering import (
    bilateral_flows_alone,
    core_contributors,
    left_out_covers,
)
from dfo_apis.datasets.analysis.runner.planning import column_for
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
    DatasetRoot,
    LatestAsked,
    LocatedRoot,
    ResolvedRoot,
    SpecRoot,
)
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
    recorded_fold_groups,
)
from dfo_apis.datasets.frames.party_totals import cut_party_totals, periods_without_rows
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.datasets.render.collapse import (
    member_coverage,
)
from dfo_apis.datasets.serving.builds.staleness import ServingRelease, rows_of_release
from dfo_apis.datasets.serving.builds.unstated_parties import (
    unstated_parties,
)
from dfo_apis.datasets.versions.manifests.description_facts import CONVERSION_GAP_CODES
from dfo_apis.stores.artifacts.named import NamedReads
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.stored_facts import (
    LeftOutFacts,
    YearsReported,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import (
    Version,
)
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of, trace_datasets
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.additivity import is_ratio
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.reads.enrichment import (
    EnrichmentLookup,
)


def _versions_read(read: Sequence[ResolvedRoot]) -> tuple[str, ...]:
    return tuple(sorted({str(root.source) for root in read}))


@dataclass(kw_only=True)
class StoredVersions:
    """`analysis.RootSource` over stored v2 versions, and the `policy.Rules` of the steps over them.

    A copy made by `dataclasses.replace` with a new `Run` serves another run, sharing `shared`.
    """

    stored_inputs: StoredInputs
    reads: Mapping[Tier, NamedReads]
    enrichment: EnrichmentLookup
    groupby_index: CodeIndex | None = None
    deadline: float | None = None
    # A source without coverage counts no year but the recorded ones.
    coverage: Callable[[], CoverageIndex] | None = None
    serving: ServingRelease | None = None
    # `None` for a build that reads the coverage.
    recorded_years: Mapping[str, YearsReported] | None = None
    # `None` for a build that reads the code index.
    recorded_left_out: Sequence[LeftOutFacts] | None = None
    units_as_stated: bool = False
    checks_codes: bool = False
    keeps_unstated_totals: bool = False
    asked: StepsAsked = field(default_factory=StepsAsked)
    # A summed root's rows have a label and code level that say nothing of what another root's
    # count.
    compares: bool = False
    # One code can be in another where they are not declared to add up.
    adds: bool = False
    latest_asked: LatestAsked | None = None
    states_sums: bool = False
    # Verification requires proof of a nested replay, while a build may record uncertainty instead.
    strict_replay: bool = False
    shared: Shared = field(default_factory=Shared)
    run: Run = field(default_factory=Run, init=False)

    def reading(
        self,
        definition: Mapping[str, Any],
        *,
        lines: Mapping[str, Lines] | None = None,
        period: str | None = None,
    ) -> StoredVersions:
        """`period` is the latest period a rebuild repeats."""
        adds = checks_amounts(definition["steps"])
        return replace(
            self,
            asked=StepsAsked.of(definition, lines=lines),
            compares=reads_two_roots(definition) and adds,
            adds=adds,
            latest_asked=None
            if lines is None
            else replace(latest_asked(definition, lines=lines), period=period),
        )

    @property
    def held_bytes(self) -> int:
        return (
            sum(
                again.frame.table.nbytes + (0 if again.amounts is None else again.amounts.nbytes)
                for again in self.shared.computed_again.values()
                if again is not None
            )
            + sum(summed.rows.nbytes for sums in self.shared.sums.values() for summed in sums or ())
            + sum(
                frame.table.nbytes
                for frame in {
                    id(read.frame): read.frame
                    for of in (*self.shared.code_rows.values(), *self.run.total_rows.values())
                    for read in of.values()
                }.values()
            )
        )

    @property
    def years_reported(self) -> dict[str, YearsReported]:
        return {ref: each.stated for ref, each in self.run.base_years.items() if each is not None}

    @property
    def left_out(self) -> tuple[LeftOutFacts, ...]:
        return tuple(each for _, each in sorted(self.run.left_out.items()))

    @functools.cached_property
    def overlap_reads(self) -> BuildReads:
        return BuildReads(enrichment=self.enrichment, deadline=self.deadline)

    @functools.cached_property
    def memberships(self) -> Memberships:
        """Raises:
        InputUnreadable: The source has no code index.
        """
        if self.groupby_index is None:
            raise InputUnreadable("the members of the party totals need the code index")
        known = run_memberships(codes=self.groupby_index, reads=self.overlap_reads)
        return replace(
            known,
            stored=self._stored_amounts,
            variables=lambda cell: frozenset(
                self.run.summed_variables.get(bare_dcid(cell), (cell,))
            ),
        )

    def _stored_amounts(
        self, version_id: str, frame: Frame, most_rows: int | None
    ) -> Amounts | None:
        """`None` for a derived version `inputs_again` did not compute, or one over `most_rows`."""
        if version_id in self.run.summed:
            return self.run.summed[version_id]
        version = self.stored_inputs.versions.get(version_id)
        if version is None or not version.inputs:
            return None
        if version_id not in self.shared.computed_again:
            return NOT_KNOWN
        again = self.shared.computed_again[version_id]
        return (
            None if again is None else onto(frame, again.frame, again.amounts, most_rows=most_rows)
        )

    def of_members(
        self, predicates: Iterable[Mapping[str, Any]], frame: Frame
    ) -> tuple[Mapping[str, Any], ...]:
        return of_members(predicates, frame.table, types=self._place_types)

    def at_level(self, places: Collection[str], level: str) -> frozenset[str]:
        rows = pa.table({PLACE_ROLE: pa.array(sorted(places), pa.string())})
        predicate = {"kind": "place_level", "column": PLACE_ROLE, "level": level}
        [named] = of_members([predicate], rows, types=self._place_types)
        return frozenset(named["values"])

    def _place_types(self, refs: pa.ChunkedArray) -> pa.ChunkedArray:
        return place_type_cells(refs, self.enrichment, self.deadline, alone=self.run.types_alone)

    @property
    def code_index(self) -> None:
        return None

    def version(self, version_id: str) -> Version:
        return self.stored_inputs.version(version_id)

    def resolve(
        self, root: SpecRoot | DatasetRoot, *, latest: object = False, **_: object
    ) -> ResolvedRoot:
        """The root of an old recipe (`ops_proof`), which a plan's read stands in for."""
        if not isinstance(root, DatasetRoot):
            raise InputUnreadable("a derived build reads its inputs at recorded versions")
        groupby = root.rendering.groupby
        return self.resolve_read(
            Read(
                root.spec_id,
                root.content_version,
                None if groupby is None else groupby.model_dump(exclude_none=True),
            )
        )

    def resolve_read(self, read: Read) -> ResolvedRoot:
        version = self.version(read.version_id)
        dataset = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
        groupby = read.groupby
        # The one root of a derived version with a `groupby` anchors a latest period.
        counted_alone = bool(version.inputs) and groupby is not None
        if (
            groupby is None
            # Any other read is under a `filter` on `value`, whose rows stay apart, or counts the
            # latest period, which is over the total the steps read.
            and (read.one_variable or version.dataset_id not in self.asked.value_filtered)
            and self.reads_total(version)
        ):
            groupby = TOTAL
            # A step that takes one variable is over every other root of this dataset.
            counted_alone = not read.one_variable
        options: dict[str, Any] = {} if groupby is None else {"groupby": groupby}
        frame = (
            dataset
            if groupby is None
            else frame_ref_for(
                spec_id=dataset.spec_id,
                content_version=dataset.content_version,
                columns=(),
                groupby=groupby,
                enrichment_stamp=None,
            )
        )
        self.run.root_versions[frame.content_version] = version.version_id
        record = {
            "schema_version": 1,
            "frame": frame.model_dump(),
            "dataset": dataset.model_dump(),
            "options": options,
        }
        return ResolvedRoot(
            frame=frame,
            dataset=dataset,
            record=record,
            rendering=options,
            source=version.version_id,
            counted_without_codes=True,
            counted_alone=counted_alone,
        )

    def reads_total(self, version: Version) -> bool:
        return (
            version.dataset_id in self.asked.one_variable
            and self.stored_inputs.several_variables(version)
        )

    def _groupby(self, root: ResolvedRoot, version: Version) -> Mapping[str, Any] | None:
        """The root's record does not state the total of a compared input: it names the rows a
        compare gives, and a version is named by them.
        """
        if stated := root.rendering.get("groupby"):
            return stated
        if version.dataset_id in self.asked.compared and self.stored_inputs.several_variables(
            version
        ):
            return TOTAL
        return None

    def rows(self, version: Version) -> int:
        return version_rows(version, reads=self.reads)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root` with the rows of its version, which price its read.

        The resolved root carries none, so the row cap on recorded rows stays off and
        `computing.read_roots` caps the rows read. A `groupby` read folds every row first and is
        priced so.
        """
        version = self.version(str(root.source))
        self.run.unread[version.version_id] += 1
        rows = self.rows(version)
        groupby = self._groupby(root, version)
        types = pricing.PLACE_TYPE_BYTES_PER_ROW * rows * len(self._level_columns(version))
        located = replace(
            LocatedRoot.of(root),
            rows=rows,
            amount_rows=self._amount_rows(version),
            read_bytes=self.read_bytes(version, groupby=groupby, rows=rows) + types,
            optional_bytes=self.copy_bytes(version, groupby=groupby, rows=rows),
        )
        return replace(located, amount_rows=rows) if self._states_amounts(groupby) else located

    def _level_columns(self, version: Version) -> frozenset[str]:
        return self.asked.level_columns.get(version.dataset_id, frozenset())

    def _states_amounts(self, groupby: Mapping[str, Any] | None) -> bool:
        if groupby is None or self.groupby_index is None:
            return False
        declared = self.groupby_index.declarations
        return self.compares or (
            self.adds
            and any(name in declared and not declared[name].summable for name in groupby["by"])
        )

    def read_bytes(self, version: Version, *, groupby: Mapping[str, Any] | None, rows: int) -> int:
        held = (
            pricing.root_read_bytes(None, rows=rows)
            if groupby is None
            else pricing.grouped_read_bytes(
                rows,
                groups=self.fold_groups(version, groupby, rows=rows),
                apart=self._may_sum_apart(version),
            )
        )
        cut = pricing.PARTY_TOTALS_CUT_BYTES_PER_ROW * rows if self.unstated_parties(version) else 0
        return held + cut

    def copy_bytes(self, version: Version, *, groupby: Mapping[str, Any] | None, rows: int) -> int:
        """`0` where no copy can be made. A run with no room reads without one, and then a code
        missing in any row refuses the total.
        """
        copied = groupby == TOTAL and version.dataset_id in self.asked.filtered
        if not copied or not self._may_lack_a_code(version):
            return 0
        return pricing.MEASURE_COPY_BYTES_PER_ROW * rows

    def _may_lack_a_code(self, version: Version) -> bool:
        trace = (self.stored_inputs.rows_of(version) or version).record.trace or {}
        facets = trace.get("facets")
        datasets = provenance_refs_of(facets or ())
        return (
            self.groupby_index is None
            or not datasets
            or any(may_lack_a_code(self.groupby_index, dataset) for dataset in datasets)
        )

    def _may_sum_apart(self, version: Version) -> bool:
        """True unless the trace names the variables of one measure alone."""
        refs = resolved_variables(self.stored_inputs.rows_of(version) or version)
        return (
            self.groupby_index is None
            or not refs
            or len(measures_apart(refs, self.groupby_index)) > 1
        )

    def _amount_rows(self, version: Version) -> int | None:
        again = self.shared.computed_again.get(version.version_id)
        if again is None:
            return None
        if again.amounts is None or again.amounts.parts is None:
            return again.frame.num_rows
        return again.amounts.counted_rows

    def fold_groups(self, version: Version, groupby: Mapping[str, Any], *, rows: int) -> int | None:
        """The most groups `groupby` keeps of `version`'s frame, or `None` where the records bound
        none. Only a base version's manifest describes its frame.
        """
        base = self.stored_inputs.rows_of(version)
        if self.groupby_index is None or base is None:
            return None
        profile, trace = base.record.profile, base.record.trace
        if profile is None or trace is None:
            return None
        if not isinstance(trace.get("resolved_stat_vars"), list):
            return None
        refs = resolved_variables(base)
        # A line has a row for each of its measures (`SummedRoot.summed`).
        measures = len(measures_apart(refs, self.groupby_index))
        groups = recorded_fold_groups(
            by=groupby["by"],
            levels=groupby.get("levels"),
            rows=rows,
            profile=OutputProfile.from_json(profile),
            resolved_stat_var_refs=refs,
            index=self.groupby_index,
        )
        return min(rows, groups * measures)

    def unstated_parties(self, version: Version) -> tuple[str, ...]:
        if self.keeps_unstated_totals:
            return ()
        return unstated_parties(version, definition=lambda: self._definition(version.dataset_id))

    def _definition(self, dataset_id: str) -> Mapping[str, Any]:
        return self.stored_inputs.definition(dataset_id)

    def stored_frame(self, version: Version) -> Frame:
        """The canonical frame less the group totals of each party the definition leaves unstated.

        Raises:
            InputUnreadable: No stored definition, or a party is unstated and there is no code index.
        """
        frame = read_version_frame(version, reads=self.reads)
        roles = self.unstated_parties(version)
        if not roles:
            return frame
        if self.groupby_index is None:
            raise InputUnreadable("the kinds of the parties need the code index")
        cut = cut_party_totals(
            lambda: iter((frame,)), roles=roles, parties=self.groupby_index.parties
        )
        if not cut.left_out:
            return frame
        kept = next(cut.chunks(lambda: iter((frame,)))(), None)
        # A cell keeps a party whenever it has one, so a cut leaves every series a row.
        assert kept is not None
        self.run.cuts[version.version_id] = TotalsCut(
            rows=frame.num_rows - kept.num_rows,
            parties=tuple(
                sorted({ref for entry in cut.trace_entries() for ref in entry["entities"]})
            ),
            periods=periods_without_rows(frame, kept, roles=roles),
        )
        return kept

    def root_frame(self, version: Version, *, groupby: Mapping[str, Any] | None) -> Frame:
        frame = self.stored_frame(version)
        return frame if groupby is None else self._summed_root(version, groupby).summed(frame)

    def _summed_root(self, version: Version, groupby: Mapping[str, Any]) -> SummedRoot:
        if self.groupby_index is None:
            raise InputUnreadable("a summed root needs the code index")
        return SummedRoot(
            version=version,
            groupby=groupby,
            index=self.groupby_index,
            run=self.run,
            shared=self.shared,
            resolved=resolved_variables(self.stored_inputs.rows_of(version) or version),
            ways=self.asked.filtered.get(version.dataset_id, ()),
            of_members=self.of_members,
            held=functools.partial(self._coverage, version),
            keeps_code_rows=self.checks_codes and not version.inputs,
        )

    def rules(self) -> StoredVersions:
        return self

    def covers(self, resolved: Sequence[ResolvedRoot]) -> Callable[[frozenset[int]], Covers] | None:
        """Datasets are read when a member is first asked about, since most definitions leave nobody
        out.
        """
        if self.groupby_index is None:
            return None

        @functools.cache
        def of_roots(roots: frozenset[int]) -> Covers:
            found = left_out_covers(self.groupby_index, self._with_datasets(resolved, roots))
            assert found is not None
            return found(roots)

        return lambda roots: lambda column, member: of_roots(roots)(column, member)

    def core_contributors(
        self, resolved: Sequence[ResolvedRoot]
    ) -> Callable[[frozenset[int]], CoreContributors] | None:
        if self.groupby_index is None:
            return None

        def of_roots(roots: frozenset[int], leaving_out: LeavingOut) -> Sequence[str]:
            named = [
                replace(
                    root,
                    bilateral_flows_alone=functools.partial(
                        self._bilateral_flows_alone, str(root.source)
                    ),
                )
                for root in self._with_datasets(resolved, roots)
            ]
            found = core_contributors(self.groupby_index, named)
            assert found is not None
            return found(roots)(leaving_out)

        return lambda roots: functools.partial(of_roots, roots)

    def _bilateral_flows_alone(self, version_id: str) -> bool:
        assert self.groupby_index is not None
        for version in self.stored_inputs.under(version_id):
            if version.inputs:
                continue
            trace = version.record.trace
            if trace is None:
                return False
            definition = dict(self._definition(version.dataset_id))
            identity = registry_projection(definition, str(definition["identity_version"]))
            if not bilateral_flows_alone(identity, trace, codes=self.groupby_index):
                return False
        return True

    def _with_datasets(
        self, resolved: Sequence[ResolvedRoot], roots: frozenset[int]
    ) -> list[ResolvedRoot]:
        return [
            replace(root, datasets=self._datasets_under(str(root.source))) if at in roots else root
            for at, root in enumerate(resolved)
        ]

    def _datasets_under(self, version_id: str) -> tuple[str, ...] | None:
        """`None` where a base under it does not name its own."""
        found: dict[str, None] = {}
        for version in self.stored_inputs.under(version_id):
            if version.inputs:
                continue
            trace = version.record.trace
            datasets = () if trace is None else trace_datasets(trace)
            if not datasets:
                return None
            found |= dict.fromkeys(datasets)
        return tuple(found)

    def root_sums(self, content_version: str) -> tuple[SummedRows, ...]:
        """A root summed as it is read has a pair of its own, and no sums."""
        return self.shared.sums.get(content_version) or ()

    def root_left_out(self, content_version: str, frame: Frame) -> LeftOutNames:
        """The members the sums behind the version left out. Where it could not be computed again,
        every one it and the versions under it recorded, which can refuse a step needlessly but
        never gives a figure that may include a member.
        """
        version_id = self.run.version_of(content_version)
        if version_id not in self.shared.left_out:
            return {}
        variables = distinct_cells(frame.table, STAT_VAR_WORD)
        if (known := self.shared.left_out[version_id]) is not None:
            if content_version == version_id or not known:
                return known
            return dict.fromkeys(variables, frozenset().union(*known.values()))
        periods = tuple(sorted(distinct_cells(frame.table, TIME_PERIOD_COLUMN)))
        members = {
            LeftOutMember(
                column=column,
                member=facts.member,
                covered=tuple(sorted({facts.member, *facts.refs})),
                refs=tuple(sorted({facts.member, *facts.refs})),
                periods=periods,
                summed_periods=periods,
                group=facts.group,
                unstated=facts.unstated,
                at=column if facts.listed and column in frame.columns else "",
            )
            for version in self.stored_inputs.under(version_id)
            for facts in build_facts(version.facts).left_out
            for column in (column_for(facts.column, frame.columns, parameter="leave_out"),)
        }
        return dict.fromkeys(variables, frozenset(members))

    @property
    def replays(self) -> bool:
        return self.recorded_left_out is not None

    def recorded_covers(
        self, read: Sequence[ResolvedRoot], *, grouped: Collection[str]
    ) -> Covers | None:
        """A group listed in a column of `grouped` covered its own total too."""
        if self.recorded_left_out is None:
            return None
        recorded = {
            (each.versions, each.column, each.member, each.listed): each
            for each in self.recorded_left_out
        }
        versions = _versions_read(read)

        def covers(column: str, member: str) -> Covered:
            if (each := recorded.get((versions, column, member, column in grouped))) is None:
                raise InputUnreadable(f"no version recorded what {member} covers in {column}")
            return Covered(
                refs=frozenset(each.refs), group=each.group, unstated=frozenset(each.unstated)
            )

        return covers

    def record_left_out(
        self,
        read: Sequence[ResolvedRoot],
        entries: Sequence[Mapping[str, Any]],
        *,
        grouped: Collection[str],
    ) -> None:
        versions = _versions_read(read)
        for entry in entries:
            for member, covered in entry.get("covered", {}).items():
                facts = LeftOutFacts(
                    versions=versions,
                    column=entry["column"],
                    member=member,
                    listed=entry["column"] in grouped,
                    **covered,
                )
                self.run.left_out[versions, facts.column, member, facts.listed] = facts

    @functools.cached_property
    def _row_measures(self) -> RowMeasures | None:
        if self.groupby_index is None:
            return None
        return RowMeasures(
            inputs=self.stored_inputs,
            index=self.groupby_index,
            summed_variables=self.run.summed_variables,
        )

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        if self._row_measures is None:
            return None
        return self._row_measures.refusal(frame, computed_node(tree, self.run.version_of))

    def zero_years(self, tree: Mapping[str, Any]) -> ZeroYears | None:
        if self.groupby_index is None or (self.coverage is None and self.recorded_years is None):
            return None

        def without(version_id: str) -> tuple[str, ...]:
            again = [each.cuts for each in self.shared.computed_again.values() if each is not None]
            return tuple(
                period
                for cuts in (self.run.cuts, *again)
                if version_id in cuts
                for period in cuts[version_id].periods
            )

        read = base_read(
            None,
            tree,
            version_of=lambda content: self.version(self.run.version_of(content)),
            stored=self.shared.tree_of,
            without=without,
        )
        if read is None:
            return None
        version = read.version
        warnings = cast("Sequence[Mapping[str, Any]]", version.facts.get("warnings") or ())
        if any(warning["code"] in CONVERSION_GAP_CODES for warning in warnings):
            return None
        if (years := self._years_of(version)) is None:
            return None
        return counted_years(
            read,
            self._definition(version.dataset_id),
            reported=functools.cache(years.reported),
            in_use=functools.cache(years.in_use),
            received=functools.cache(years.received),
        )

    def _newest_told(self, version: Version) -> int | None:
        """The last year it has a row in where its rows are not known to be the release's, else
        `None`.
        """
        if self.has_rows_of_release(version):
            return None
        return int(cast("Mapping[str, Any]", version.facts.get("coverage") or {}).get("to") or 0)

    def has_rows_of_release(self, version: Version) -> bool:
        if self.serving is None:
            return False
        with self.stored_inputs.store.transaction(deadline=self.deadline) as tx:
            return rows_of_release(tx, version, serving=self.serving)

    def _years_of(self, version: Version) -> BaseYears | None:
        """`None` where the version counted none or its amounts do not read a year without a row as
        zero.
        """
        assert self.groupby_index is not None
        version_id = version.version_id
        if version_id not in self.run.base_years:
            refs = resolved_variables(version)
            if self.recorded_years is None:
                assert self.coverage is not None
                found = BaseYears.covered(
                    refs,
                    index=self.groupby_index,
                    coverage=self.coverage,
                    newest=functools.cache(functools.partial(self._newest_told, version)),
                )
            elif (record := self.recorded_years.get(version_id)) is not None:
                found = BaseYears.recorded(refs, index=self.groupby_index, record=record)
            else:
                found = None
            self.run.base_years[version_id] = found
        return self.run.base_years[version_id]

    def is_ratio(self, unit: UnitCell) -> bool:
        """All false for a stored version given again (`units_as_stated`)."""
        return not self.units_as_stated and is_ratio(unit)

    def of_root(self, content_version: str) -> FrameFacts:
        return frame_facts.of_version(self.version(self.run.version_of(content_version)))

    def after(
        self, op_spec: OpSpecVariant, known_by_slot: Mapping[str, FrameFacts], *, name: str
    ) -> FrameFacts:
        return frame_facts.after(op_spec, known_by_slot.values(), name=name)

    def compared_unit(self, unit: UnitCell | None, known: FrameFacts) -> ComparedUnit:
        if self.units_as_stated:
            return ComparedUnit(key=unit)
        return compared_unit(unit, native=known.native)

    @contextmanager
    def explains(self, measured: Mapping[str, Measured] | None = None) -> Generator[None]:
        try:
            yield
        except AnalysisRefused as refused:
            several = {RefusalCode.STAT_VAR_UNRESOLVED, RefusalCode.ROLE_AMBIGUOUS}
            if self.shared.unsummed and refused.code in several:
                fix = {**refused.refusal.fix, "unsummed": self.shared.unsummed}
                refused.refusal = replace(refused.refusal, fix=fix)
            if measured and "years_missing" in refused.refusal.fix:
                measures = {name: asdict(found) for name, found in measured.items()}
                fix = {**refused.refusal.fix, "measures": measures}
                refused.refusal = replace(refused.refusal, fix=fix)
            raise

    def _coverage(self, version: Version) -> MemberCoverage | None:
        base = self.stored_inputs.rows_of(version)
        if self.coverage is None or self.groupby_index is None or base is None:
            return None
        definition = dict(self._definition(base.dataset_id))
        return member_coverage(
            self.coverage,
            identity=registry_projection(definition, str(definition["identity_version"])),
            code_index=self.groupby_index,
        )

    def _stored_once(self, version: Version) -> Frame:
        """Read once for all the roots of a run and kept until the last has it. Each root's price
        counts a frame of its own.
        """
        at = version.version_id
        frame = self.run.kept.pop(at, None)
        if frame is None:
            frame = self.stored_frame(version)
            if version.inputs:
                self.run.several_parties[at] = frozenset(
                    line_rules.party_word(role)
                    for role in frame_entity_columns(frame.columns)
                    if role not in ATTRIBUTE_WORDS
                    and pc.count_distinct(frame.table.column(role)).as_py() > 1
                )
        self.run.unread[at] -= 1
        if self.run.unread[at] > 0:
            self.run.kept[at] = frame
        return frame

    def read(self, root: LocatedRoot) -> Frame:
        version = self.version(str(root.source))
        stated = root.rendering.get("groupby")
        groupby = self._groupby(root, version)
        stored = self._stored_once(version)
        copies = root.optional_bytes > 0
        if groupby is None:
            frame = stored
        elif root.counted_alone:
            name = f"dcid:{version.dataset_id}"
            names = dict.fromkeys(distinct_cells(stored.table, STAT_VAR_WORD), name)
            frame = lines_with_rows(stored, groupby["by"], names=names)
        elif not stated and one_row_a_line(stored):
            if self.groupby_index is not None:
                self._summed_root(version, groupby).check_totals(stored, copies=copies)
            frame = stored
        else:
            frame, stands_for = self._summed_root(version, groupby).total(stored, copies=copies)
            if self._states_amounts(groupby):
                self.run.summed[root.frame.content_version] = summed_amounts(
                    frame,
                    stored,
                    groupby=groupby,
                    code_index=self.groupby_index,
                    apart=stands_for,
                )
        columns, filtered = self._columns_read(frame, version)
        return self._described(
            frame,
            columns,
            of_one=filtered,
            attributes=self.asked.attributes.get(version.dataset_id, ()),
        )

    def _columns_read(self, frame: Frame, version: Version) -> tuple[set[str], set[str]]:
        reads_parties = self.asked.ops & PARTY_OPS or self.asked.attributes.get(version.dataset_id)
        columns = {name for name, _ in PARTY_COLUMNS} if reads_parties else set()
        if self.asked.ops & LEVEL_OPS:
            columns.add(type_column(PLACE_ROLE))
        filtered = {
            type_column(role)
            for role in frame_entity_columns(frame.columns)
            if role in TYPED_ROLES and line_rules.party_word(role) in self._level_columns(version)
        }
        return columns | filtered, filtered

    def asked_for(
        self, root: LocatedRoot, columns: Collection[str], *, without_party_totals: bool
    ) -> Frame:
        """The frame of `root` as version 1 reads it, less the group totals only where the root
        asked (`without_party_totals`).
        """
        version = self.version(str(root.source))
        source = replace(self, keeps_unstated_totals=not without_party_totals)
        frame = source.root_frame(version, groupby=root.rendering.get("groupby"))
        return self._described(frame, columns, of_one=columns)

    def _described(
        self,
        frame: Frame,
        columns: Collection[str],
        *,
        of_one: Collection[str],
        attributes: Collection[str] = (),
    ) -> Frame:
        if self.groupby_index is None or not (columns or attributes):
            return frame
        return with_step_columns(
            frame,
            columns=columns,
            of_one=of_one,
            attributes=attributes,
            code_index=self.groupby_index,
            enrichment=self.enrichment,
            deadline=self.deadline,
            temporary=self.run.temporary_fields,
            alone=self.run.types_alone,
        )

    def recipe(self, **_: object) -> None:
        return None


__all__ = [
    "StoredVersions",
]
