"""The source a build computes over: `StoredVersions` reads each root from a stored version, and
answers the engine's questions about the rows.

It reads each input version's canonical Parquet from the bucket its row names (`version_frames`),
prices the read before it is made (`locate`), sums the variables of a root where a step needs one
value a line (`summed_roots`), and adds the columns the steps read and no version stores
(`step_columns`).

An input whose definition says nothing of a party, such as aid to Kenya, which names no provider,
has the group totals of that party among its rows. Every step reads such an input without them, as
the definition that opens the party is built by default (`serving.builds.unstated_parties`). The
facts name the parties left out, and a warning says how many rows (`findings.TotalsLeftOut`).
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
    """The versions that the roots `read` are of, in id order."""
    return tuple(sorted({str(root.source) for root in read}))


@dataclass(kw_only=True)
class StoredVersions:
    """`analysis.RootSource` over stored v2 versions, and the `policy.Rules` of the steps over them.

    A root is the version it names, read from the canonical Parquet its row records. `stored_inputs`
    has the versions under the calculation and their definitions, for every run of a build. `reading`
    gives the source a definition's steps are computed over, whose frames carry the columns those
    steps read and no version stores.

    `run` has what the run over this source found, and a copy (`dataclasses.replace`) is the source
    of another run, with a `Run` of its own. `shared` is one for them all."""

    stored_inputs: StoredInputs
    reads: Mapping[Tier, NamedReads]
    enrichment: EnrichmentLookup
    groupby_index: CodeIndex | None = None
    deadline: float | None = None
    # The release's coverage, which says in what years a reporting organisation has data, and the
    # release it is of. A build gives both, and a source without them counts no year but the
    # recorded ones.
    coverage: Callable[[], CoverageIndex] | None = None
    serving: ServingRelease | None = None
    # The years donors reported that a rebuild repeats, `None` for a build that reads the coverage.
    recorded_years: Mapping[str, YearsReported] | None = None
    # What each member that a sum leaves out covered in the version a rebuild repeats, `None` for a
    # build that reads the code index.
    recorded_left_out: Sequence[LeftOutFacts] | None = None
    # Whether a step compares units by their cells alone (`build.build_derived`).
    units_as_stated: bool = False
    # Whether the codes that the steps add are checked, for which their rows are kept.
    checks_codes: bool = False
    # Whether a read keeps the group totals of a party its definition leaves unstated.
    keeps_unstated_totals: bool = False
    # What the steps of the definition ask of the rows they read.
    asked: StepsAsked = field(default_factory=StepsAsked)
    # Whether a run may add up rows of two roots. A summed root's rows have a label of the
    # dataset's own and codes of one level, which say nothing of what another root's count.
    compares: bool = False
    # Whether a run may add up rows of one root (`checks_amounts`), of which one code can be in
    # another where they are not declared to add up.
    adds: bool = False
    # How the reader of a run asks for its latest period.
    latest_asked: LatestAsked | None = None
    # Whether the run gives the rows of the sums its result is (`inputs_again`).
    states_sums: bool = False
    # Verification requires proof of a nested replay. A build may record uncertainty instead.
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
        """This source for a run of the derived `definition`'s steps, whose inputs have `lines`
        where they are known. `period` is the latest period a rebuild repeats."""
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
        """The bytes of what `inputs_again` keeps, which a run's price counts."""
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
        """The years that the steps of a run read of each base version, for a rebuild to repeat."""
        return {ref: each.stated for ref, each in self.run.base_years.items() if each is not None}

    @property
    def left_out(self) -> tuple[LeftOutFacts, ...]:
        """What each member that a sum of the run leaves out covered, for a rebuild to repeat."""
        return tuple(each for _, each in sorted(self.run.left_out.items()))

    @functools.cached_property
    def overlap_reads(self) -> BuildReads:
        """The graph reads of the check of what the run counts twice (`memberships`)."""
        return BuildReads(enrichment=self.enrichment, deadline=self.deadline)

    @functools.cached_property
    def memberships(self) -> Memberships:
        """What the places and parties of a run include (`counted_twice.run_memberships`), and what
        the rows of a derived input add up (`inputs_again`).

        Raises:
            InputUnreadable: The source has no code index.
        """
        if self.groupby_index is None:
            raise InputUnreadable("the members of the party totals need the code index")
        known = run_memberships(
            codes=self.groupby_index,
            reads=self.overlap_reads,
            roots=(),
            frames={},
        )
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
        """What the rows of the root `version_id` add up. That is not known for a derived version
        `inputs_again` did not compute, nor for one whose rows add up more than `most_rows`. A
        summed root is named by a pair of its own (`Run.summed`)."""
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
        """`predicates` on the rows of `frame`, with each one on a level of place given as the
        places at that level (`absent_codes.of_members`)."""
        return of_members(predicates, frame.table, types=self._place_types)

    def at_level(self, places: Collection[str], level: str) -> frozenset[str]:
        """Those of `places` that the graph types at `level`."""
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
            # Any other read is under a `filter` on `value`, whose rows stay apart, or one the
            # latest period is counted over, which is the total the steps read.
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
        """Whether a step that takes one statistical variable reads the several of `version` as
        their sum."""
        return (
            version.dataset_id in self.asked.one_variable
            and self.stored_inputs.several_variables(version)
        )

    def _groupby(self, root: ResolvedRoot, version: Version) -> Mapping[str, Any] | None:
        """The `groupby` `root` is read with: the one it was resolved with, else the total of an
        input of several statistical variables a `compare` alone reads. The root's record does not
        state that total: it names the rows a compare gives, and a version is named by them."""
        if stated := root.rendering.get("groupby"):
            return stated
        if version.dataset_id in self.asked.compared and self.stored_inputs.several_variables(
            version
        ):
            return TOTAL
        return None

    def rows(self, version: Version) -> int:
        """The rows of `version` (`version_rows`), which price its read."""
        return version_rows(version, reads=self.reads)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root` with the rows of its version (`rows`), which price its read and the tree's
        work over it (`computing.run_price`). The resolved root carries none, so the row cap
        `computing.locate_roots` applies to recorded rows stays off, as for any root whose
        reader records none, and `computing.read_roots` caps the rows read.

        A root with a `groupby` is read summed (`read`, `grouped_frame`), which folds every
        row before the first engine step, so its read is priced as a stored frame's render
        that folds them all (`pricing.grouped_read_bytes`), keeping the groups its version's
        records bound (`fold_groups`), one a row where they bound none. The types of the places in
        each of its columns that a filter keeps a level of are priced with the read
        (`pricing.PLACE_TYPE_BYTES_PER_ROW`)."""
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
        """Whether a run needs what the rows of a root summed by `groupby` add up (`Run.summed`)."""
        if groupby is None or self.groupby_index is None:
            return False
        declared = self.groupby_index.declarations
        return self.compares or (
            self.adds
            and any(name in declared and not declared[name].summable for name in groupby["by"])
        )

    def read_bytes(self, version: Version, *, groupby: Mapping[str, Any] | None, rows: int) -> int:
        """The bytes a read of the `rows` rows of `version`, summed by `groupby` when it states one,
        needs, with those of the cut of the group totals it leaves out (`unstated_parties`)."""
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
        """The bytes of a copy of the `rows` rows of `version`, over which a total that lacks a
        code is made again of those a filter keeps (`SummedRoot.total`), `0` where none can be. A run with no
        room for them reads without, and then a code missing in any row refuses the total."""
        copied = groupby == TOTAL and version.dataset_id in self.asked.filtered
        if not copied or not self._may_lack_a_code(version):
            return 0
        return pricing.MEASURE_COPY_BYTES_PER_ROW * rows

    def _may_lack_a_code(self, version: Version) -> bool:
        """Whether a total of `version` can be refused for a code of unknown amount, by the dataset
        its trace says its rows are of (`absent_codes.may_lack_a_code`)."""
        trace = ((self.stored_inputs.rows_of(version) or version).manifest or {}).get("trace")
        facets = trace.get("facets") if isinstance(trace, Mapping) else None
        datasets = provenance_refs_of(facets or ())
        return (
            self.groupby_index is None
            or not datasets
            or any(may_lack_a_code(self.groupby_index, dataset) for dataset in datasets)
        )

    def _may_sum_apart(self, version: Version) -> bool:
        """Whether a summed read of `version` may have two measures to keep apart (`SummedRoot.summed`):
        unless its trace names statistical variables of one alone."""
        refs = resolved_variables(self.stored_inputs.rows_of(version) or version)
        return (
            self.groupby_index is None
            or not refs
            or len(measures_apart(refs, self.groupby_index)) > 1
        )

    def _amount_rows(self, version: Version) -> int | None:
        """The rows that state what the rows of `version` add up (`inputs_again`)."""
        again = self.shared.computed_again.get(version.version_id)
        if again is None:
            return None
        if again.amounts is None or again.amounts.parts is None:
            return again.frame.num_rows
        return again.amounts.counted_rows

    def fold_groups(self, version: Version, groupby: Mapping[str, Any], *, rows: int) -> int | None:
        """The most groups `groupby` keeps of `version`'s frame of `rows` rows, from the stored
        output profile and the trace its manifest records (`groupby.recorded_fold_groups`), as
        v1's stored read bounds them. A version that has the rows of a base (`StoredInputs.rows_of`) has no
        more groups than it. For the rest, only a base version's manifest describes the frame read:
        a derived version names the versions it read (`Version.inputs`, `{}` on every base
        version) and stores no manifest, and every manifest written is a base build's or a v1
        base version's kept as it was (`pin_migration.record_basis` refuses a rendering). `None`
        for any other derived version, without the code index, and for a version recording no profile
        or no traced statistical variables."""
        base = self.stored_inputs.rows_of(version)
        manifest = None if base is None else base.manifest
        if self.groupby_index is None or base is None or manifest is None:
            return None
        profile, trace = manifest.get("output_profile"), manifest.get("trace")
        if not isinstance(profile, Mapping) or not isinstance(trace, Mapping):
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
        """The party roles whose group totals a read of `version` leaves out
        (`unstated_parties.unstated_parties`)."""
        if self.keeps_unstated_totals:
            return ()
        return unstated_parties(version, definition=lambda: self._definition(version.dataset_id))

    def _definition(self, dataset_id: str) -> Mapping[str, Any]:
        return self.stored_inputs.definition(dataset_id)

    def stored_frame(self, version: Version) -> Frame:
        """The canonical frame `version` stored (`read_version_frame`), less the group totals of
        each party its definition leaves unstated (`unstated_parties`), which `Run.cuts` records.

        Raises:
            InputUnreadable: The dataset has no stored definition, or a party is unstated and the
                source has no code index.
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
        """The canonical frame `version` stored, summed by `groupby` when it states one
        (`grouped_frame`)."""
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
        """The rules of every step over these versions (`policy.Rules`)."""
        return self

    def covers(self, resolved: Sequence[ResolvedRoot]) -> Callable[[frozenset[int]], Covers] | None:
        """What each member that a sum leaves out covers now in the roots `resolved`, by the datasets
        of the versions under each. Those are read when a member is first asked about, since most
        definitions leave nobody out."""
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
        """The members that a sum over the roots `resolved` leaves out whose core contributions stay
        in it (`covering.core_contributors`), by the bases of the versions under each. Those are
        read for a sum that leaves members out alone."""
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
        """Whether every base under a version is known to leave a provider's core contributions out
        of the provider's own figure (`covering.bilateral_flows_alone`)."""
        assert self.groupby_index is not None
        for version in self.stored_inputs.under(version_id):
            if version.inputs:
                continue
            trace = (version.manifest or {}).get("trace")
            if not isinstance(trace, Mapping):
                return False
            definition = dict(self._definition(version.dataset_id))
            identity = registry_projection(definition, str(definition["identity_version"]))
            if not bilateral_flows_alone(identity, trace, codes=self.groupby_index):
                return False
        return True

    def _with_datasets(
        self, resolved: Sequence[ResolvedRoot], roots: frozenset[int]
    ) -> list[ResolvedRoot]:
        """`resolved`, those at the indices `roots` with the datasets their rows come from."""
        return [
            replace(root, datasets=self._datasets_under(str(root.source))) if at in roots else root
            for at, root in enumerate(resolved)
        ]

    def _datasets_under(self, version_id: str) -> tuple[str, ...] | None:
        """The datasets that the rows of a version come from, `None` where a base under it does not
        name its own."""
        found: dict[str, None] = {}
        for version in self.stored_inputs.under(version_id):
            if version.inputs:
                continue
            trace = (version.manifest or {}).get("trace")
            datasets = trace_datasets(trace) if isinstance(trace, Mapping) else ()
            if not datasets:
                return None
            found |= dict.fromkeys(datasets)
        return tuple(found)

    def root_sums(self, content_version: str) -> tuple[SummedRows, ...]:
        """The rows of the sums that the version `content_version` is, where `inputs_again` computed
        them. A root summed as it is read has a pair of its own, and none."""
        return self.shared.sums.get(content_version) or ()

    def root_left_out(self, content_version: str, frame: Frame) -> LeftOutNames:
        """The members that the sums behind the version that the root of `content_version` reads as
        `frame` left out (`Shared.left_out`). A root summed as it is read names no variable of the
        version, so it left out what any of them did.

        Where the version could not be computed again, they are those it and the versions under it
        recorded, of every variable, each in its own column of `frame`. That may name one that a
        step under it had judged, or a column of another side. So a step can be refused that need
        not be, and no figure is given that may include a member."""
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
        """Whether the run repeats a version."""
        return self.recorded_left_out is not None

    def recorded_covers(
        self, read: Sequence[ResolvedRoot], *, grouped: Collection[str]
    ) -> Covers | None:
        """What each such member covered for a sum over the roots `read` in the version that a
        rebuild repeats, `None` for any other build. A group listed in a column of `grouped` covered
        its own total too."""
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
        """Keep what each member of the `leave_out` `entries` covers (`left_out`)."""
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
        """The refusal of a step that puts the rows of `frame`, which `tree` computed, under one key
        though they are of two measures (`RowMeasures.refusal`)."""
        if self._row_measures is None:
            return None
        return self._row_measures.refusal(frame, computed_node(tree, self.run.version_of))

    def zero_years(self, tree: Mapping[str, Any]) -> ZeroYears | None:
        """The years without a row that a step over years of the frame `tree` computed counts as zero
        (`absent_years`)."""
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
        """The last year that the coverage says anything of for the base `version`: the last it has
        a row in, where its rows are not known to be the release's, and else any (`None`)."""
        if self.has_rows_of_release(version):
            return None
        return int(cast("Mapping[str, Any]", version.facts.get("coverage") or {}).get("to") or 0)

    def has_rows_of_release(self, version: Version) -> bool:
        """Whether the rows of `version` are those of the release whose coverage is read."""
        if self.serving is None:
            return False
        with self.stored_inputs.store.transaction(deadline=self.deadline) as tx:
            return rows_of_release(tx, version, serving=self.serving)

    def _years_of(self, version: Version) -> BaseYears | None:
        """The years of the base `version` that a step counts by, as the version being rebuilt
        recorded them, or else by the coverage. `None` where that version counted none of it, or
        where its amounts are not declared to read a year without a row as zero."""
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
        """Whether the values in `unit` are ratios (`additivity.is_ratio`), which a step may not add
        over years. False for all in a stored version given again (`units_as_stated`)."""
        return not self.units_as_stated and is_ratio(unit)

    def of_root(self, content_version: str) -> FrameFacts:
        """What the version that a root of this run reads states of its rows (`frame_facts`)."""
        return frame_facts.of_version(self.version(self.run.version_of(content_version)))

    def after(
        self, op_spec: OpSpecVariant, known_by_slot: Mapping[str, FrameFacts], *, name: str
    ) -> FrameFacts:
        """What is known of the result of a step (`frame_facts.after`)."""
        return frame_facts.after(op_spec, known_by_slot.values(), name=name)

    def compared_unit(self, unit: UnitCell | None, known: FrameFacts) -> ComparedUnit:
        """`unit`, a cell of a frame of which `known` is known, as a step compares it with its other
        side's (`compared_units`), by the prices the native units of the inputs under it are at."""
        if self.units_as_stated:
            return ComparedUnit(key=unit)
        return compared_unit(unit, native=known.native)

    @contextmanager
    def explains(self, measured: Mapping[str, Measured] | None = None) -> Generator[None]:
        """Add to a refusal of rows of several variables why each dataset's do not add up, as
        `unsummed` of its `fix`, and to one of sides that lack years what each input measures
        (`measured`), as `measures`. `step_refusals` words both."""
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
        """What the release holds of the codes the definition of `version` selects, or of the base
        it has the rows of (`StoredInputs.rows_of`)."""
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
        """`stored_frame` of `version`, read once for all the roots of a run that `locate` placed
        and kept until the last has it. The price of each root counts a frame of its own."""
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
        """The frame of `root`, summed as `locate` priced it, with the columns the steps read."""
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
        """The enrichment columns of `frame` of `version` that the steps read, and those of them
        that a `filter` keeps a level of."""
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
        """The frame of `root` as version 1 reads it: with the enrichment columns `columns` names as
        a root option does, and no other (`party_kind` for every flow role, or
        `observationAbout_type`), and less the group totals of its unbound parties only where the
        root asked for that (`without_party_totals`)."""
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
