"""`build_derived`: builds a version of a derived dataset from the versions of its inputs and
publishes it.

The caller resolves the version of every input (`doors.worker.v2_jobs`) and records them on the
job. The build reads each input's lines (`input_lines`), turns the steps into one analysis
request (`tree.derived_request`) and computes it with nothing stored
(`computing.compute_analysis`) over `StoredVersions`, which reads each input version's
canonical Parquet from the bucket its row names (`keeping.file_location`) and checks its
SHA-256. A `growth` that states no `from` starts at the oldest period at least half the lines
of its input have a value at (`half_start`), read from that input's rows before the tree is
computed: an input read as the tree's root reads it (`tree.input_root`), a step as the subtree
under it computes it, each line counted by the frame column the planner reads its role word as
(`planning.column_for`).

Each read of input rows and the evaluation hold a reservation of their analysis price on the
ledger of the process the build runs in (`derived_permit`), priced from the rows of each input
version (`version_rows`: the count its facts record, else its Parquet footer's) and checked
against the cap of the caller's class first, so a read past it is refused
(`ledger.CapacityOverCeiling`) before it reads the inputs it prices. A `growth` start's read is
priced and held separately, before the tree is priced: a tree past the cap whose `growth`
input fits reads that input first. The start's reservation ends before the tree's begins. The
tree's reservation lasts until the version's files are written and its facts stated, so the
frame is freed before its bytes go back. Publication runs after.

`input_lines` names a base's columns through the node alias table (`derived.column_name`). A
stored definition names nodes by their first names only, and no alias row is keyed by a first
name, so the table leaves each stored column name as stored.

The relative periods of the tree count from one latest period over every input a step with a
relative period reads (`tree.derived_request`), by the rule `half1`. The version records that
period, the rule, each `growth` start it chose and the lines left out (`resolved_periods`), and
a rebuild of a recorded version (`rebuild=cv_...`) reads its inputs, its period and its starts
as recorded, and records the rule and the lines left out as the version recorded them, since a
run under a given period resolves none (`resolution`). A tree with a `growth` start the build
chose and no relative period, such as a `growth` to a year, records the starts alone
(`{"from": ...}`),
and its facts state those starts alone as its `resolved_periods`. The `cv_` hashes the
dataset, the rows, every input's `cv_` and the period, rule and starts
(`version_id.derived_version_id`).

The build registers the names of its files under its `cv_` with its input versions
(`write_grants.register`), which refuses a withdrawn `cv_` or input before anything is
uploaded and lets an input's takedown find the names, then writes the canonical Parquet and the
CSV (`files.write_version_files`), states facts
from the frame (`derived_facts`), each estimate continuation folded into the entry it continues
by the continuations the base versions under its inputs recorded (`input_continuations`), as a
base build's facts fold them, records the sources its inputs' versions recorded, and
publishes (`publication.publish_version`), which locks the input versions and refuses a version
one of whose inputs is withdrawn.

The engine leaves a party that totals other parties out of a sum, a rank or a share, and reads
which parties those are from columns the canonical frame does not store. `StoredVersions.reading`
supplies them for the steps that read them (`_PARTY_OPS`), and the place types a rank and a
share read (`_LEVEL_OPS`), for the length of the run. The version stores none of them.

A sum also needs the members of each total, to tell whether the parties beside it stand for it
(`dfo_analysis_engine.kernel.party_totals`). `counted_twice.total_members` gives them from the code
index and the membership policy. The facts name each party a step left out, with how many rows
(`left_out_warnings`), and the members one side of a share, a compare or a join has and the other
lacks, has in other periods only, or divides by zero (`unmatched_warnings`).

No column says which places include one another either, so the evaluation asks
`counted_twice.run_memberships` for two places or parties a value of the result counts twice, such
as World beside Kenya (`dfo_analysis_engine.run.evaluate.Evaluation.counted_twice`). It reads the
graph only for the places the declared lists do not tell apart. The facts state what it finds as one
`places_or_donors_overlap` warning (`overlap_warning`), whose params name the two, the member both
include, the group it was in for some years only, and the period, or as one with no params where the
check could not be made. A graph read of the check that fails ends the build for a retry, as a
failed read of the labels does, unless the finding is certain without it: a stored version keeps its
facts, so the build stores no doubt that another attempt can settle (`counted_twice.BuildReads`).

Each step states what its values add up, by which the evaluation tells what the last one counts
twice (`dfo_analysis_engine.run.amounts`). A derived version stores no such statement, so before a
tree that adds values is priced, each derived input is computed once more from its own definition
and recorded inputs, under a reservation of its own (`StoredVersions.read_inputs_again`). Where that
cannot be done, what the input's values add up is not known, and the evaluation says that it could
not be checked. A tree that adds nothing is not checked: a filter over an input that itself counts
an amount twice gives a version with no warning, though the input's version has one.

A root read summed over statistical variables, an input whose lines keep a slot, an `aggregate` by
a role at a level or by a code column the input leaves out, or an input with several statistical
variables under any step but a `filter`, is its version's canonical frame summed as v1 renders the
same `groupby` (`grouped_frame`), so each kept axis is a `stat_var_<axis>` column rolled up
to its level.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame, build_frame_from_arrow, stream_frame_sha256
from dfo_frame_grammar.grammar import STATUS_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.memberships import Amounts, CountedTwice, Memberships
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.amounts import NOT_KNOWN, onto, summed_from
from dfo_analysis_engine.run.evaluate import EvaluatedStep, Evaluation, UnmatchedReason
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    UNTYPED,
    class_column,
    kind_column,
    type_column,
    whole_column,
)
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import ByteLedger, CapacityOverCeiling
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.builds import lines as line_rules
from dfo_apis.datasets.analysis.builds.lines import Lines, years_operation
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    compared_inputs,
    derived_request,
    growth_inputs,
    input_root,
    is_difference,
    one_variable_inputs,
    path_to,
    reads_two_roots,
    step_names,
    steps_running,
    subtree_request,
    takes_from_a_difference,
    value_filtered_inputs,
)
from dfo_apis.datasets.analysis.counted_twice import (
    BuildReads,
    counted_twice_message,
    run_memberships,
)
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Computed,
    Permit,
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.planning import column_for, role_columns
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
    AnalysisTooLarge,
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    SpecRoot,
)
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
    levels_in_frame,
    recorded_fold_groups,
    roll_up_levels,
)
from dfo_apis.datasets.render.collapse import KEPT_AXIS_PREFIX
from dfo_apis.datasets.render.reshape import RenderReads, entity_roles, reshape_frame
from dfo_apis.datasets.serving.builds.build import (
    BuildServices,
    JobProgress,
    release_observation,
    release_read_time,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.serving.builds.facts import (
    FACTS_FORMAT,
    files_facts,
    frame_refs,
    preview_facts,
    preview_rows,
    read_build_fields,
    read_entity_fields,
    series_entries,
)
from dfo_apis.datasets.serving.builds.files import (
    ENRICHMENT_SLICE_ROWS,
    CsvEnrichment,
    attempt_names,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.keeping import file_location, lost_files
from dfo_apis.datasets.serving.builds.publication import (
    BuiltVersion,
    Publication,
    fenced_withdrawal,
    publish_version,
    refuse_withdrawn,
)
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_apis.datasets.wire.warnings import (
    DATASETS_WARNING_CATALOGUE,
    PLACES_OR_DONORS_OVERLAP,
)
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing, ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions, write_grants
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    Lineage,
    Version,
    VersionSource,
)
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.inputs import recorded_inputs, resolved_inputs
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.composites import component_of
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import (
    canonical_frame_rows,
    frame_entity_columns,
    read_canonical_frame,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    PARTY_WHOLE_FIELD,
    EnrichmentLookup,
    row_party_cell,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

logger = logging.getLogger(__name__)

HALF_RULE = "half1"

_RANK = "rank"
# The steps whose verbs leave a party's totals out (`kernel.common.without_party_totals`) and
# refuse several parties whose kinds the frame lacks. `growth`, `compare`, `join` and `filter`
# read no kind.
_PARTY_OPS = frozenset({_RANK, "aggregate", "share"})
# The steps whose verbs refuse places of several levels: a rank of them, and a share whose `of`
# sums them, which a keyed share does over each column it does not match on.
_LEVEL_OPS = frozenset({_RANK, "share"})
# The party columns those verbs read: a party's kind, and the class and whole cells that decide
# which totals add up beside other parties.
_PARTY_COLUMNS = (
    (PARTY_KIND_FIELD, kind_column),
    (PARTY_CLASS_FIELD, class_column),
    (PARTY_WHOLE_FIELD, whole_column),
)


def _reduces_years(step: Mapping[str, Any]) -> bool:
    """Whether `step` ranks each line by one value of several years."""
    return step["op"] == _RANK and years_operation(step) is not None


def _keeps_rows(step: Mapping[str, Any]) -> bool:
    """Whether `step` keeps rows of its input, each naming the one amount it counts."""
    return step["op"] == "filter" or (
        step["op"] == _RANK and not _reduces_years(step) and step.get("output") != "position"
    )


def _adds(step: Mapping[str, Any]) -> bool:
    """Whether `step` adds values of its inputs."""
    return (
        step["op"] in ("aggregate", "share")
        or (step["op"] == "compare" and step["operation"] == "sum")
        or _reduces_years(step)
    )


def _checks_amounts(steps: Sequence[Mapping[str, Any]]) -> bool:
    """Whether one of `steps` checks what the values it combines add up (`run.amounts`)."""
    return any(map(_adds, steps)) or takes_from_a_difference(steps)


@dataclass(frozen=True)
class _ComputedAgain:
    """A derived version's `frame` as its definition computes it, and what its rows add up."""

    frame: Frame
    amounts: Amounts | None


# The most statistical variables a refusal names.
_NAMED_VARIABLES = 5

_TOTAL = {"by": [TIME_PERIOD_COLUMN], "op": "sum"}
"""The sum of every statistical variable, which v1 reads a root of several with
(`analysis_roots.implied_groupby`)."""


class InputUnreadable(RuntimeError):
    """An input version's row or Parquet is gone, or its bytes are not the ones its row
    records."""


@dataclass(frozen=True, kw_only=True)
class Recorded:
    """What a rebuild reads as its version recorded it: the latest period of its relative
    periods and each `growth` start, or `None` and empty for a tree with none, and the
    `resolved_periods` document they were read from, which `resolution` carries forward."""

    period: str | None = None
    growth_from: Mapping[str, str] = field(default_factory=dict)
    document: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, resolved_periods: Mapping[str, Any] | None) -> Recorded:
        if not resolved_periods:
            return cls()
        return cls(
            period=resolved_periods.get("period"),
            growth_from=dict(resolved_periods.get("from") or {}),
            document=dict(resolved_periods),
        )


def resolution(
    periods: Any,
    *,
    recorded: Recorded,
    growth_from: Mapping[str, str],
    left_out: list[dict[str, str]],
) -> dict[str, Any] | None:
    """The `resolved_periods` a derived version records: the latest period, rule and lines
    left out (`left_out`) that its run resolved (`periods`), or, for a rebuild under a recorded
    period, which resolves none, the period, rule and lines left out its version recorded;
    with each `growth` start in `growth_from`. The starts alone for a tree with no relative
    period, and `None` for a tree with neither."""
    resolved: dict[str, Any] | None = None
    if periods is not None:
        resolved = {"period": periods.period, "rule": periods.rule, "left_out": left_out}
    elif recorded.period is not None:
        resolved = {
            "period": recorded.period,
            "rule": recorded.document.get("rule", HALF_RULE),
            "left_out": list(recorded.document.get("left_out") or []),
        }
    if growth_from:
        resolved = {**(resolved or {}), "from": dict(sorted(growth_from.items()))}
    return resolved


def derived_definition(stored: StoredDefinition | None) -> dict[str, Any] | None:
    """The canonical derived definition `stored` registers, `None` for a base definition or
    none."""
    if stored is None or stored.identity_version != "2":
        return None
    definition = json.loads(stored.identity_bytes)
    return definition if "steps" in definition else None


def input_lines(
    tx: Transaction,
    definition: Mapping[str, Any],
    *,
    code_index: CodeIndex | None,
    versions: Mapping[str, InputVersion] | None = None,
) -> dict[str, Lines]:
    """Read each input's lines from its owner's definition. A build follows the versions
    it reads, including nested derives. A definition check has no versions yet. `code_index`
    says what a statistical variable is observed at (`lines.variables_between_parties`)."""
    aliases = enabled_rules().aliases
    between_parties = line_rules.variables_between_parties(code_index)
    cache: dict[tuple[str, str | None], Lines] = {}

    def lines_of(dataset_id: str, version_id: str | None = None) -> Lines:
        key = dataset_id, version_id
        if key not in cache:
            _, stored = read_stored_definitions(tx, [dataset_id])
            document = json.loads(stored[dataset_id].identity_bytes)
            if "steps" in document:
                if version_id is None:
                    inputs = resolved_inputs(tx, document["inputs"])
                    inner = {name: lines_of(_dataset_of(value)) for name, value in inputs.items()}
                else:
                    inner = recorded_lines(version_id, document["inputs"])
                cache[key] = line_rules.output_lines(document, inner)
            else:
                cache[key] = line_rules.base_lines(
                    document,
                    between_parties=between_parties,
                    name=lambda word: column_name(word, aliases),
                )
        return cache[key]

    def recorded_lines(version_id: str, inputs: Mapping[str, Any]) -> dict[str, Lines]:
        recorded = recorded_inputs(tx, version_id)
        if recorded.keys() != inputs.keys():
            raise InputUnreadable(f"version {version_id} lacks a recorded input")
        return {name: lines_of(*owner) for name, owner in recorded.items()}

    if versions is not None:
        return {name: lines_of(v.dataset_id, v.version_id) for name, v in versions.items()}
    return {name: lines_of(_dataset_of(value)) for name, value in definition["inputs"].items()}


def _dataset_of(value: Any) -> str:
    return value if isinstance(value, str) else value["dataset"]


@dataclass(kw_only=True)
class StoredVersions:
    """`analysis.RootSource` over stored v2 versions: a root is the version it names, read
    from the canonical Parquet its row records. `reading` gives the source a definition's steps
    are computed over, whose frames carry the columns those steps read and no version stores.
    `ops` are those steps' names, and `temporary_fields` tells of each column a read met whether
    the source supplied it."""

    store: DatasetStore
    reads: Mapping[Tier, NamedReads]
    enrichment: EnrichmentLookup
    groupby_index: CodeIndex | None = None
    deadline: float | None = None
    versions: dict[str, Version] = field(default_factory=dict)
    ops: frozenset[str] = frozenset()
    # What the rows of each derived input add up, `None` where a row names its one amount.
    computed_again: dict[str, _ComputedAgain | None] = field(default_factory=dict)
    # Whether a run may add up rows of two roots. A summed root's rows have a label of the
    # dataset's own and codes of one level, which say nothing of what another root's count.
    compares: bool = False
    # The dataset of each input a step that takes one statistical variable reads
    # (`tree.one_variable_inputs`).
    one_variable: frozenset[str] = frozenset()
    # The dataset of each input a `compare` alone reads (`tree.compared_inputs`).
    compared: frozenset[str] = frozenset()
    # The dataset of each input a `filter` on `value` reads (`tree.value_filtered_inputs`).
    value_filtered: frozenset[str] = frozenset()
    temporary_fields: dict[str, bool] = field(default_factory=dict, init=False)
    # What the rows of each summed root read add up, by its content version.
    summed: dict[str, Amounts] = field(default_factory=dict, init=False)

    def reading(self, definition: Mapping[str, Any]) -> StoredVersions:
        """This source for a run of the derived `definition`'s steps."""
        return replace(
            self,
            ops=frozenset(step["op"] for step in definition["steps"]),
            compares=reads_two_roots(definition) and _checks_amounts(definition["steps"]),
            one_variable=one_variable_inputs(definition),
            compared=compared_inputs(definition),
            value_filtered=value_filtered_inputs(definition),
        )

    @property
    def held_bytes(self) -> int:
        """The bytes of what `read_inputs_again` keeps, which a run's price counts."""
        return sum(
            again.frame.table.nbytes + (0 if again.amounts is None else again.amounts.nbytes)
            for again in self.computed_again.values()
            if again is not None
        )

    @functools.cached_property
    def overlap_reads(self) -> BuildReads:
        """The graph reads of the check of what the run counts twice (`memberships`)."""
        return BuildReads(enrichment=self.enrichment, deadline=self.deadline)

    @functools.cached_property
    def memberships(self) -> Memberships:
        """What the places and parties of a run include (`counted_twice.run_memberships`), and what
        the rows of a derived input add up (`read_inputs_again`).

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
        return replace(known, stored=self._stored_amounts)

    def _stored_amounts(
        self, version_id: str, frame: Frame, most_rows: int | None
    ) -> Amounts | None:
        """What the rows of the root `version_id` add up, not known for a derived version
        `read_inputs_again` did not compute, nor for one whose rows add up more than `most_rows`. A
        summed root is named by a pair of its own, and
        only a base version is read summed (`summed`)."""
        if version_id in self.summed:
            return self.summed[version_id]
        version = self.versions.get(version_id)
        if version is None or not version.inputs:
            return None
        if version_id not in self.computed_again:
            return NOT_KNOWN
        again = self.computed_again[version_id]
        return (
            None if again is None else onto(frame, again.frame, again.amounts, most_rows=most_rows)
        )

    def read_inputs_again(
        self,
        definition: Mapping[str, Any],
        versions: Mapping[str, InputVersion],
        *,
        permit: Permit = nullcontext,
        ledger: ByteLedger | None = None,
    ) -> None:
        """Compute each derived version among `versions` again from its definition and the inputs
        it recorded, for what its rows add up, when a step of `definition` checks it. Each run
        holds `permit` of its own price. A version whose run cannot be made is left out, so what
        its rows add up is not known, and the result says that it could not be checked."""
        steps = definition["steps"]
        if _checks_amounts(steps) or (
            any(step["op"] == "compare" for step in steps)
            and any(map(self._subtracts, versions.values()))
        ):
            # A difference from a difference adds, so it compares the amounts of its two roots.
            self.compares = self.compares or reads_two_roots(definition)
            self._read_again(versions, permit=permit, ledger=ledger)
            return
        # No step adds, and what one takes away holds no difference, so nothing is checked.
        for version in versions.values():
            self.computed_again.setdefault(version.version_id, None)

    def _subtracts(self, version: InputVersion) -> bool:
        """Whether `version` is computed through a difference or a growth, its inputs included, or
        its definition cannot be read to tell."""
        row = self.version(version.version_id)
        if not row.inputs:
            return False
        inputs = self._recorded_inputs(row)
        try:
            definition, _ = self.recorded_definition(row, inputs)
        except InputUnreadable:
            return True
        return any(map(is_difference, definition["steps"])) or any(
            map(self._subtracts, inputs.values())
        )

    def _recorded_inputs(self, version: Version) -> dict[str, InputVersion]:
        return {
            name: InputVersion(
                dataset_id=self.version(version_id).dataset_id, version_id=version_id
            )
            for name, version_id in version.inputs.items()
        }

    def _read_again(
        self,
        versions: Mapping[str, InputVersion],
        *,
        permit: Permit,
        ledger: ByteLedger | None,
    ) -> None:
        for version_id in sorted({version.version_id for version in versions.values()}):
            if version_id in self.computed_again or not self.version(version_id).inputs:
                continue
            try:
                self.computed_again[version_id] = self._computed_again(
                    self.version(version_id), permit=permit, ledger=ledger
                )
            except (
                AnalysisRefused,
                AnalysisTooLarge,
                CapacityOverCeiling,
                DefinitionNotBuildable,
                InputUnreadable,
            ) as exc:
                logger.warning(
                    "What the rows of %s add up is not known: %s", version_id, type(exc).__name__
                )

    def recorded_definition(
        self, version: Version, versions: Mapping[str, InputVersion]
    ) -> tuple[dict[str, Any], dict[str, Lines]]:
        """The derived definition `version` was built from, and the lines of its inputs at
        `versions`."""
        with self.store.transaction() as tx:
            _, stored = read_stored_definitions(tx, [version.dataset_id])
            definition = derived_definition(stored.get(version.dataset_id))
            if definition is None:
                raise InputUnreadable(f"{version.dataset_id} has no derived definition")
            return definition, input_lines(
                tx, definition, code_index=self.groupby_index, versions=versions
            )

    def _computed_again(
        self, version: Version, *, permit: Permit, ledger: ByteLedger | None
    ) -> _ComputedAgain | None:
        versions = self._recorded_inputs(version)
        definition, lines = self.recorded_definition(version, versions)
        steps = definition["steps"]
        source = replace(self.reading(definition), compares=True)
        source._read_again(versions, permit=permit, ledger=ledger)
        if (
            len(versions) == 1
            and all(map(_keeps_rows, steps))
            and not any(each.slots for each in lines.values())
            and not any(
                source._reads_total(self.version(each.version_id)) for each in versions.values()
            )
        ):
            [name] = versions
            below = versions[name].version_id
            read = not self.version(below).inputs or below in self.computed_again
            if read and self.computed_again.get(below) is None:
                return None
        recorded = Recorded.of(version.resolved_periods)
        if any(name not in recorded.growth_from for name, _ in growth_inputs(definition)):
            raise InputUnreadable(f"version {version.version_id} records no growth start")
        return compute_analysis(
            derived_request(
                definition,
                versions=versions,
                lines=lines,
                growth_from=recorded.growth_from,
                period=recorded.period,
            ),
            source=source,
            permit=permit,
            ledger=ledger,
            memberships=replace(source.memberships, with_result=True),
            beside=self.held_bytes,
            then=lambda computed: _ComputedAgain(
                frame=computed.evaluation.frame, amounts=computed.evaluation.amounts
            ),
        )

    @property
    def code_index(self) -> None:
        return None

    def version(self, version_id: str) -> Version:
        if version_id not in self.versions:
            with self.store.transaction() as tx:
                version = v2_versions.get_version(tx, version_id)
            if version is None:
                raise InputUnreadable(f"version {version_id} has no row")
            self.versions[version_id] = version
        return self.versions[version_id]

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: object = False,
        trace_id: str | None = None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        if not isinstance(root, DatasetRoot):
            raise InputUnreadable("a derived build reads its inputs at recorded versions")
        version = self.version(root.content_version)
        dataset = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
        groupby = (
            None
            if root.rendering.groupby is None
            else root.rendering.groupby.model_dump(exclude_none=True)
        )
        if (
            groupby is None
            # A root with no path words is under a `filter` on `value`, whose rows stay apart, or
            # one the latest period is counted over, which is the total the steps read.
            and (path_words is not None or version.dataset_id not in self.value_filtered)
            and self._reads_total(version)
        ):
            groupby = _TOTAL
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
        )

    def _reads_total(self, version: Version) -> bool:
        """Whether a step that takes one statistical variable reads the several of `version` as
        their sum."""
        return version.dataset_id in self.one_variable and _several_variables(version)

    def _groupby(self, root: ResolvedRoot, version: Version) -> Mapping[str, Any] | None:
        """The `groupby` `root` is read with: the one it was resolved with, else the total of an
        input of several statistical variables a `compare` alone reads. The root's record does not
        state that total: it names the rows a compare gives, and a version is named by them."""
        if stated := root.rendering.get("groupby"):
            return stated
        if version.dataset_id in self.compared and _several_variables(version):
            return _TOTAL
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
        records bound (`fold_groups`), one a row where they bound none."""
        version = self.version(str(root.source))
        rows = self.rows(version)
        located = replace(LocatedRoot.of(root), rows=rows, amount_rows=self._amount_rows(version))
        groupby = self._groupby(root, version)
        if groupby is None:
            return located
        if self.compares:
            located = replace(located, amount_rows=rows)
        groups = self.fold_groups(version, groupby, rows=rows)
        return replace(
            located,
            read_bytes=pricing.grouped_read_bytes(rows, groups=groups),
        )

    def _amount_rows(self, version: Version) -> int | None:
        """The rows that state what the rows of `version` add up (`read_inputs_again`)."""
        again = self.computed_again.get(version.version_id)
        if again is None:
            return None
        if again.amounts is None or again.amounts.parts is None:
            return again.frame.num_rows
        return again.amounts.counted_rows

    def fold_groups(self, version: Version, groupby: Mapping[str, Any], *, rows: int) -> int | None:
        """The most groups `groupby` keeps of `version`'s frame of `rows` rows, from the stored
        output profile and the trace its manifest records (`groupby.recorded_fold_groups`), as
        v1's stored read bounds them. Only a base version's manifest describes the frame read:
        a derived version names the versions it read (`Version.inputs`, `{}` on every base
        version) and stores no manifest, and every manifest written is a base build's or a v1
        base version's kept as it was (`pin_migration.record_basis` refuses a rendering). `None`
        for a derived version, without the code index, and for a version recording no profile
        or no traced statistical variables."""
        manifest = version.manifest
        if self.groupby_index is None or version.inputs or manifest is None:
            return None
        profile, trace = manifest.get("output_profile"), manifest.get("trace")
        if not isinstance(profile, Mapping) or not isinstance(trace, Mapping):
            return None
        resolved = trace.get("resolved_stat_vars")
        if not isinstance(resolved, list):
            return None
        return recorded_fold_groups(
            by=groupby["by"],
            levels=groupby.get("levels"),
            rows=rows,
            profile=OutputProfile.from_json(profile),
            resolved_stat_var_refs=[entry["ref"] for entry in resolved],
            index=self.groupby_index,
        )

    def stored_frame(self, version: Version) -> Frame:
        """The canonical frame `version` stored (`read_version_frame`)."""
        return read_version_frame(version, reads=self.reads)

    def root_frame(self, version: Version, *, groupby: Mapping[str, Any] | None) -> Frame:
        """The canonical frame `version` stored, summed by `groupby` when it states one
        (`grouped_frame`)."""
        frame = self.stored_frame(version)
        return frame if groupby is None else self._summed(frame, version, groupby=groupby)

    def _summed(self, frame: Frame, version: Version, *, groupby: Mapping[str, Any]) -> Frame:
        """`frame` of `version` summed by `groupby`. Where its variables do not add up to one total
        (`_TOTAL`), such as two measures or codes that overlap, it is `frame` itself, whose rows
        the step that reads them refuses, as v1 reads such a root."""
        if self.groupby_index is None:
            raise InputUnreadable("a summed root needs the code index")
        if groupby == _TOTAL and not _one_measure(frame, self.groupby_index):
            # The step refuses the rows of several variables in its own words.
            return frame
        try:
            return grouped_frame(
                frame, groupby=groupby, code_index=self.groupby_index, subject_id=version.dataset_id
            )
        except RollupNotSummableError as refused:
            if unknown := _unindexed(frame, self.groupby_index):
                raise DefinitionNotBuildable(
                    f"The code index has no codes for {len(unknown)} of the statistical variables "
                    f"of {version.dataset_id}, so they cannot be added to the others: "
                    f"{', '.join(unknown[:_NAMED_VARIABLES])}. Bind the slots of that dataset to "
                    "codes that leave them out, or try again after the next release of the index."
                ) from refused
            overlapping = [
                name
                for name in groupby["by"]
                if name in self.groupby_index.declarations
                and not self.groupby_index.declarations[name].summable
            ]
            if overlapping:
                raise DefinitionNotBuildable(
                    f"The codes of {' and '.join(overlapping)} overlap, so a step cannot read "
                    f"several of them from {version.dataset_id}. Use one dataset for each code, "
                    "with the slot set to that code."
                ) from refused
            if groupby != _TOTAL:
                raise
            return frame

    def read(self, root: LocatedRoot) -> Frame:
        version = self.version(str(root.source))
        stated = root.rendering.get("groupby")
        groupby = self._groupby(root, version)
        if groupby is None or (stated and not self.compares):
            frame = self.root_frame(version, groupby=groupby)
        elif _one_row_a_line(stored := self.stored_frame(version)) and not stated:
            frame = stored
        else:
            frame = self._summed(stored, version, groupby=groupby)
            if self.compares:
                self.summed[root.frame.content_version] = summed_amounts(
                    frame, stored, groupby=groupby, code_index=self.groupby_index
                )
        columns = {name for name, _ in _PARTY_COLUMNS} if self.ops & _PARTY_OPS else set()
        if self.ops & _LEVEL_OPS:
            columns.add(type_column(PLACE_ROLE))
        return self._described(frame, columns)

    def asked_for(self, root: LocatedRoot, columns: Collection[str]) -> Frame:
        """The frame of `root` with the enrichment columns `columns` names as a version 1 root
        option does, and no other: `party_kind` for every flow role, or
        `observationAbout_type`."""
        version = self.version(str(root.source))
        frame = self.root_frame(version, groupby=root.rendering.get("groupby"))
        return self._described(frame, columns)

    def _described(self, frame: Frame, columns: Collection[str]) -> Frame:
        if self.groupby_index is None or not columns:
            return frame
        return _step_frame(
            frame,
            columns=columns,
            code_index=self.groupby_index,
            enrichment=self.enrichment,
            deadline=self.deadline,
            temporary=self.temporary_fields,
        )

    def recipe(self, **_: object) -> None:
        return None


def _step_frame(
    frame: Frame,
    *,
    columns: Collection[str],
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    temporary: dict[str, bool],
) -> Frame:
    """`frame` with the enrichment `columns` the engine reads: a party column (`_PARTY_COLUMNS`)
    by dataset and year for each flow role with several parties, and a role's graph types."""
    table = frame.table
    roles = frame_entity_columns(frame.columns)
    extra: dict[str, pa.ChunkedArray] = {}
    for role in sorted(PARTY_ROLES.intersection(roles)):
        several = pc.count_distinct(table[role]).as_py() > 1
        for party_field, column_of in _PARTY_COLUMNS:
            if party_field not in columns:
                continue
            name = column_of(role)
            if name in frame.columns:
                temporary[name] = False
            elif several:
                extra[name] = _party_cells(table, party_field, role=role, code_index=code_index)
                temporary.setdefault(name, True)
    for role in roles:
        name = type_column(role)
        if name not in columns:
            continue
        if name in frame.columns:
            temporary[name] = False
        elif (cells := _place_type_cells(table[role], enrichment, deadline)) is not None:
            extra[name] = cells
            temporary.setdefault(name, True)
    if not extra:
        return frame
    table = table.drop([STATUS_COLUMN])
    for name, cells in extra.items():
        table = table.append_column(name, cells)
    return build_frame_from_arrow(table, role_keys=(*roles, *extra))


def without_columns(frame: Frame, names: Sequence[str]) -> Frame:
    """`frame` less the role columns `names`."""
    if not names:
        return frame
    table = frame.table.drop([STATUS_COLUMN, *names])
    return build_frame_from_arrow(table, role_keys=frame_entity_columns(table.column_names))


def _party_cells(
    table: pa.Table, party_field: str, *, role: str, code_index: CodeIndex
) -> pa.ChunkedArray:
    """The `party_field` cell of each row's `role` party (`row_party_cell`), `UNTYPED` where it
    has none. Each distinct party, period and dataset is read once."""

    @functools.cache
    def cell(ref: object, period: object, provenance: object) -> str:
        found = row_party_cell(
            party_field,
            ref,
            role=role,
            parties=code_index.parties,
            period=period,
            provenance=provenance,
        )
        return found or UNTYPED

    batches = table.select([role, TIME_PERIOD_COLUMN, PROVENANCE_COLUMN]).to_batches(
        max_chunksize=ENRICHMENT_SLICE_ROWS
    )
    return pa.chunked_array(
        [
            pa.array(map(cell, *(column.to_pylist() for column in batch.columns)), type=pa.string())
            for batch in batches
        ],
        type=pa.string(),
    )


def _place_type_cells(
    places: pa.ChunkedArray, enrichment: EnrichmentLookup, deadline: float | None
) -> pa.ChunkedArray | None:
    """Look up each distinct place in bounded batches and expand the types to the rows."""
    refs = pc.unique(places)
    if len(refs) < 2:
        return None
    batches: list[pa.Array] = []
    for start in range(0, len(refs), ENRICHMENT_SLICE_ROWS):
        batch = cast("list[str]", refs.slice(start, ENRICHMENT_SLICE_ROWS).to_pylist())
        fields = read_entity_fields(enrichment, batch, deadline=deadline)
        batches.append(pa.array([fields.get(ref, {}).get("type") or UNTYPED for ref in batch]))
    return pa.chunked_array(batches, type=pa.string()).take(pc.index_in(places, value_set=refs))


def _several_variables(version: Version) -> bool:
    """Whether the records of `version` count data for two or more statistical variables."""
    trace = (version.manifest or {}).get("trace")
    return isinstance(trace, Mapping) and len(recorded_contributors(trace) or ()) > 1


def _one_measure(frame: Frame, index: CodeIndex) -> bool:
    """Whether the statistical variables of `frame` differ in the codes they state alone. Two that
    state unlike values of any other property, such as gross and net, are two measures. The parts of
    a composite are of unlike measures by its declaration, so each part is held to this apart."""
    composites = [
        composite
        for composite in COMPOSITES
        if composite.provenance in _distinct(frame.table, PROVENANCE_COLUMN)
    ]
    codes = index.declarations.keys()
    stated: dict[object, dict[str, object]] = {}
    for ref in _distinct(frame.table, STAT_VAR_WORD):
        row = index.statvar_by_dcid(bare_dcid(ref))
        if row is None:
            # The sum refuses it, and `_summed` names it.
            continue
        measure = {
            "population_type": row.population_type,
            "measured_property": row.measured_property,
            "stat_type": row.stat_type,
            "measurement_qualifier": row.measurement_qualifier,
            "measurement_denominator": row.measurement_denominator,
            **{key: code for key, code in row.constraint_properties.items() if key not in codes},
        }
        held = stated.setdefault(tuple(component_of(part, row) for part in composites), {})
        if any(held.setdefault(key, value) != value for key, value in measure.items()):
            return False
    return True


def _unindexed(frame: Frame, index: CodeIndex) -> list[str]:
    """The statistical variables of `frame` that `index` has no row for, or states a code of that
    it has no row for."""
    return [
        bare_dcid(ref)
        for ref in _distinct(frame.table, STAT_VAR_WORD)
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is None
        or any(
            index.code_by_dcid(code) is None
            for system, code in row.constraint_properties.items()
            if system in index.declarations
        )
    ]


def _one_row_a_line(frame: Frame) -> bool:
    """Whether each member of `frame` has one row at most in each period."""
    keys = [*role_columns(frame), TIME_PERIOD_COLUMN]
    return frame.table.group_by(keys).aggregate([]).num_rows == frame.num_rows


def grouped_frame(
    frame: Frame, *, groupby: Mapping[str, Any], code_index: CodeIndex, subject_id: str
) -> Frame:
    """`frame` summed as v1 renders `options.groupby` (`render.reshape.reshape_frame`): every
    summable axis outside `by` summed away, each kept code axis a `stat_var_<axis>` column,
    rolled up to its `levels`. The statistical variables and provenances its rows name stand
    for the version's members and sources.

    Raises:
        DefinitionNotBuildable: The sum leaves the frame as it was, so nothing was summed.
        As `reshape_frame`, `rollup_not_summable` among them.
    """
    table = frame.table
    columns = tuple(table.column_names)
    whole = ReshapeTable(columns=columns, rows=tuple(canonical_frame_rows(table)))
    result = reshape_frame(
        cast("Any", whole),
        options=MintOptions(groupby=GroupbyOptions.model_validate(dict(groupby))),
        entity_columns=entity_roles(frame_entity_columns(columns)),
        reads=RenderReads(enrichment=None, parties={}, known={}, deadline=None),
        pivot_max_output_cells=0,
        code_index=code_index,
        resolved_stat_var_refs=_distinct(table, STAT_VAR_WORD),
        provenance_refs=_distinct(table, "provenance"),
        subject_id=subject_id,
    )
    if result.collapse is None:
        raise DefinitionNotBuildable(f"The sum {dict(groupby)} of {subject_id} sums nothing.")
    return result.collapse.frame


def summed_amounts(
    summed: Frame, stored: Frame, *, groupby: Mapping[str, Any], code_index: CodeIndex | None
) -> Amounts:
    """What each row of `summed`, the `grouped_frame` of `stored`, adds up: the rows of `stored`
    with its codes, each under its own statistical variable. The summed rows are under a variable
    named for the dataset, so the same data in two datasets compares equal by these alone."""
    if code_index is None:
        return NOT_KNOWN
    table = stored.table
    plan = build_decode_plan(stored, index=code_index)
    if plan is not None:
        systems = [system for _, system in plan.requests]
        levels = levels_in_frame(levels=groupby.get("levels"), decoded_code_systems=systems)
        lookup = (
            roll_up_levels(plan.lookup, index=code_index, levels=levels) if levels else plan.lookup
        )
        refs = table.column(STAT_VAR_WORD).cast(pa.string()).combine_chunks().dictionary_encode()
        for system in systems:
            codes = [lookup.get(ref, {}).get(system) for ref in refs.dictionary.to_pylist()]
            table = table.append_column(
                f"{KEPT_AXIS_PREFIX}{system}", pa.array(codes, pa.string()).take(refs.indices)
            )
    return summed_from(summed, stored, coded=table)


def _distinct(table: Any, column: str) -> tuple[str, ...]:
    if column not in table.column_names:
        return ()
    return tuple(sorted({cell for cell in table.column(column).to_pylist() if cell}))


def read_version_frame(version: Version, *, reads: Mapping[Tier, NamedReads]) -> Frame:
    """The canonical frame of `version`, read from the bucket its row names and checked
    against the SHA-256 its row records.

    Raises:
        InputUnreadable: The object is gone or has other bytes.
    """
    tier, name = file_location(version, "parquet")
    reader = reads.get(tier)
    if reader is None:
        raise InputUnreadable(f"no reads of the {tier} bucket")
    try:
        data = reader.read(name)
    except ObjectMissing:
        raise InputUnreadable(f"the Parquet of {version.version_id} is gone") from None
    if hashlib.sha256(data).hexdigest() != version.files["parquet"].sha256:
        raise InputUnreadable(f"the Parquet of {version.version_id} holds other bytes")
    return read_canonical_frame(data)


def half_start(frame: Frame, keys: Sequence[str]) -> str | None:
    """The oldest period at which at least half the lines of `frame` have a value, a line
    being the rows that share every column of `keys`, or `None` when no period has, which
    includes a frame with zero rows.
    Counted with Arrow group-bys over the frame's columns, so it builds zero Python rows."""
    table = frame.table.select([*keys, TIME_PERIOD_COLUMN])
    if table.num_rows == 0:
        return None
    lines = table.group_by(list(keys)).aggregate([]).num_rows if keys else 1
    need = (lines + 1) // 2
    held = (
        table.group_by([*keys, TIME_PERIOD_COLUMN])
        .aggregate([])
        .group_by([TIME_PERIOD_COLUMN])
        .aggregate([([], "count_all")])
    )
    reached = held.filter(pc.field("count_all") >= need)
    # A dictionary-encoded period column has no `min` kernel: decode it to its strings.
    periods = reached[TIME_PERIOD_COLUMN].cast(pa.string())
    return pc.min(periods).as_py()


def build_derived(
    *,
    job: Job,
    definition: Mapping[str, Any],
    versions: Mapping[str, InputVersion],
    recorded: Recorded,
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress | None = None,
) -> Publication:
    """Build the version of `job.dataset`, whose canonical derived definition is `definition`,
    over the input `versions`, and publish it, as the module docstring describes, replacing
    the files of a row that lost one (`keeping.lost_files`).

    Raises:
        DefinitionNotBuildable: A summed root sums nothing.
        GraphReadError: The graph failed the check of what the values count twice, or the labels.
        InputUnreadable: An input version cannot be read.
        As `compute_analysis` and the publication.
    """
    release = current_release()
    read_at = job.claimed_at if job.claimed_at is not None else utc_now()
    source = StoredVersions(
        store=services.store,
        reads=services.reads,
        enrichment=deps.enrichment,
        groupby_index=deps.code_index,
        deadline=deps.deadline,
    ).reading(definition)
    with services.store.transaction() as tx:
        lines = input_lines(tx, definition, code_index=deps.code_index, versions=versions)
    source.read_inputs_again(
        definition, versions, permit=derived_permit(deps), ledger=deps.materialise_ledger
    )
    growth_from = dict(recorded.growth_from)
    for step_name, input_name in growth_inputs(definition):
        if step_name not in growth_from:
            growth_from[step_name] = _start(
                definition, input_name, versions=versions, lines=lines, source=source, deps=deps
            )
    request = derived_request(
        definition,
        versions=versions,
        lines=lines,
        growth_from=growth_from,
        period=recorded.period,
    )
    inputs = {name: version.version_id for name, version in sorted(versions.items())}
    input_ids = sorted(set(inputs.values()))
    observation = release_observation(release, read_at=read_at)

    def written(computed: Computed) -> BuiltVersion | _Withdrawn:
        """The version's files and facts from the computed frame, inside the run's permit."""
        counted_twice = computed.evaluation.counted_twice
        if (unread := source.overlap_reads.unread) is not None and (
            counted_twice is None or counted_twice.doubt
        ):
            raise unread
        frame = computed.evaluation.frame
        # The columns the source supplied belong to the analysis, outside the stored grain.
        frame = without_columns(
            frame, [name for name in frame.columns if source.temporary_fields.get(name)]
        )
        left_out = parties_left_out(computed.evaluation.steps)
        unmatched = keys_left_out(computed.evaluation, definition=definition)
        periods = computed.evaluation.resolved_periods
        resolved = resolution(
            periods,
            recorded=recorded,
            growth_from=growth_from,
            left_out=[] if periods is None else _left_out(periods, request, versions),
        )

        def chunks() -> Iterator[Frame]:
            yield frame

        rows_sha256 = stream_frame_sha256(chunks())
        version_id = derived_version_id(
            dataset_id=job.dataset,
            rows_sha256=rows_sha256,
            inputs=inputs,
            resolved_periods=resolved,
        )
        with services.store.transaction() as tx:
            grant = write_grants.register(
                tx,
                version_id,
                "working",
                attempt_names(version_id=version_id, job_id=job.id, attempt=job.attempt_count),
                inputs=input_ids,
            )
            sources = _input_sources(tx, inputs.values())
            continuing = input_continuations(
                inputs.values(), read=lambda ids: v2_versions.get_lineages(tx, ids)
            )
        if isinstance(grant, v2_versions.Withdrawal):
            return _Withdrawn(version_id=version_id, sources=sources)
        named = [party for entry in left_out for party in entry.parties]
        named += [ref for entry in unmatched for ref in entry.refs]
        if counted_twice is not None:
            named += [ref for ref in (*counted_twice.refs, counted_twice.member) if ref]
        fields = read_build_fields(
            deps.enrichment,
            list(dict.fromkeys([*frame_refs(chunks), *named])),
            deadline=deps.deadline,
        )
        try:
            files = write_version_files(
                chunks,
                version_id=version_id,
                job_id=job.id,
                attempt=job.attempt_count,
                objects=services.objects,
                grant=grant,
                enrichment=CsvEnrichment(fields=fields, code_index=deps.code_index),
                progress=progress,
            )
        except ObjectNameTaken:
            if fenced_withdrawal(services.store, version_id, inputs=input_ids) is None:
                raise
            return _Withdrawn(version_id=version_id, sources=sources)
        facts = derived_facts(
            chunks,
            rows_sha256=rows_sha256,
            fields=fields,
            files=files,
            release=release.release_id,
            resolved=resolved,
            continuing=continuing,
        )
        warnings = left_out_warnings(left_out, definition=definition, fields=fields)
        warnings += unmatched_warnings(unmatched, fields=fields)
        if counted_twice is not None:
            warnings.append(overlap_warning(counted_twice, fields=fields))
        if warnings:
            facts["warnings"] = warnings
        return BuiltVersion(
            dataset_id=job.dataset,
            version_id=version_id,
            read_at=read_at,
            release=release.release_id,
            release_read_at=release_read_time(release),
            activation=release.activation,
            files=files,
            facts=facts,
            sources=sources,
            window_end=None,
            resolved_periods=resolved,
            inputs=inputs,
            manifest=None,
        )

    built = compute_analysis(
        request,
        source=source,
        permit=derived_permit(deps),
        ledger=deps.materialise_ledger,
        memberships=source.memberships,
        beside=source.held_bytes,
        then=written,
    )
    if isinstance(built, _Withdrawn):
        if progress is not None:
            progress.stop()
        return refuse_withdrawn(
            services.store,
            job=job,
            dataset_id=job.dataset,
            version_id=built.version_id,
            observation=observation,
            sources=built.sources,
            inputs=input_ids,
        )
    served = release.service.snapshot() if release.service is not None else release
    if progress is not None:
        progress.stop()
    return publish_version(
        services.store,
        job=job,
        built=built,
        serving=ServingRelease.of(served),
        copies=services.copies,
        lost=lost_files(services.store, services.reads, built.version_id),
    )


@dataclass(frozen=True)
class _Withdrawn:
    """A build whose `cv_` or an input is withdrawn: it uploads nothing more and publication
    refuses it (`publication.refuse_withdrawn`)."""

    version_id: str
    sources: tuple[VersionSource, ...]


def derived_permit(deps: DefinitionDeps) -> Permit:
    """The permit a derived build's input reads and evaluation run under: a reservation of the
    run's analysis price (`computing.run_price`) on the ledger of the process the build runs
    in, as an analysis run's (`doors.computed.analysis.analysis_permit`)."""

    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            deps.materialise_ledger,
            charge=price,
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit


def _start(
    definition: Mapping[str, Any],
    input_name: str,
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    source: StoredVersions,
    deps: DefinitionDeps,
) -> str:
    """The period a `growth` over `input_name` with no `from` starts at (`half_start`), read
    under the permit of its own analysis price (`derived_permit`): the input's root frame
    (`tree.input_root`) priced as one root by the rows its version records, a summed root as a
    fold, or the subtree under it priced as a run. Each line of `input_name` is counted by the
    frame column the planner reads each of its role words as (`planning.column_for`). The
    reservation ends before the main run's begins.

    Raises:
        DefinitionNotBuildable: A role word of the lines names no column of the frame, or no
            period has a value for half the lines.
    """
    lines_of = line_rules.tree_lines(definition["steps"], lines)[input_name]
    words = sorted(line_rules.engine_column(word, slots=lines_of.slots) for word in lines_of.names)

    def start_of(frame: Frame) -> str | None:
        columns = role_columns(frame)
        keys = sorted({column_for(word, columns, parameter="entity_by") for word in words})
        if missing := [key for key in keys if key not in columns]:
            raise DefinitionNotBuildable(
                f"The frame of {input_name} has no column for {', '.join(missing)}, so its lines "
                "cannot be counted to start a growth."
            )
        return half_start(frame, keys)

    permit = derived_permit(deps)
    request = subtree_request(definition, input_name, versions=versions, lines=lines)
    if request is None:
        version = source.version(versions[input_name].version_id)
        rows = source.rows(version)
        root = input_root(definition, input_name, versions=versions, lines=lines)
        groupby = root.get("rendering", {}).get("groupby")
        held = (
            pricing.root_read_bytes(None, rows=rows)
            if groupby is None
            else pricing.grouped_read_bytes(
                rows, groups=source.fold_groups(version, groupby, rows=rows)
            )
        )
        price = pricing.analysis(
            roots=[pricing.RootRead(rows=rows, held=held)],
            steps=[],
            max_join_rows=DEFAULT_BOUNDS.max_join_rows,
            cap=pricing.class_cap(deps.materialise_ledger),
            beside=source.held_bytes,
        )
        with permit(price):
            start = start_of(source.root_frame(version, groupby=groupby))
    else:
        try:
            start = compute_analysis(
                request,
                source=replace(source, compares=False),
                permit=permit,
                ledger=deps.materialise_ledger,
                # The check is of the version's own values, which the main run makes.
                memberships=replace(source.memberships, check=False),
                beside=source.held_bytes,
                then=lambda computed: start_of(computed.evaluation.frame),
            )
        except AnalysisRefused as refused:
            # The run computed the steps up to `input_name` alone.
            above = path_to(definition, input_name)
            if refused.path is not None:
                refused.path = None if above is None else (*above, *refused.path)
            raise
    if start is None:
        raise DefinitionNotBuildable(
            f"No period of {input_name} has a value for half its lines to start a growth from."
        )
    return start


def version_rows(version: Version, *, reads: Mapping[Tier, NamedReads]) -> int:
    """The rows of `version`: the count its facts record (`facts["coverage"]["rows"]`), else
    the one its canonical Parquet's footer records, read by range from the bucket its row
    names.

    Raises:
        InputUnreadable: The facts record no count and the Parquet is gone.
    """
    coverage = version.facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    if type(rows) is int:
        return rows
    tier, name = file_location(version, "parquet")
    reader = reads.get(tier)
    if reader is None:
        raise InputUnreadable(f"no reads of the {tier} bucket")
    try:
        with reader.open_reader(name) as parquet:
            return pq.ParquetFile(parquet).metadata.num_rows
    except ObjectMissing:
        raise InputUnreadable(f"the Parquet of {version.version_id} is gone") from None


def _left_out(
    periods: Any, request: Any, versions: Mapping[str, InputVersion]
) -> list[dict[str, str]]:
    """Each line the latest period left out, as `{input, label}`: the input whose anchor
    root it was read from, and its key cells but the period, joined."""
    by_version = {version.version_id: name for name, version in versions.items()}
    anchors = [by_version[root.content_version] for root in request.anchor_roots or ()]
    return [
        {
            "input": anchors[series.root],
            "label": ", ".join(
                str(value)
                for column, value in sorted(series.coordinates.items())
                if column != TIME_PERIOD_COLUMN
            ),
        }
        for series in periods.left_out
    ]


def _input_sources(tx: Transaction, version_ids: Iterator[str] | Any) -> tuple[VersionSource, ...]:
    """Every source the input versions recorded, once, sorted by source."""
    found: dict[str, VersionSource] = {}
    for version_id in version_ids:
        for source in v2_versions.version_sources(tx, version_id):
            found.setdefault(source.source, source)
    return tuple(found[name] for name in sorted(found))


def input_continuations(
    version_ids: Iterable[str], *, read: Callable[[Sequence[str]], Mapping[str, Lineage]]
) -> tuple[ContinuedSeries, ...]:
    """The continuations the base versions under `version_ids` recorded, each once, in input
    order: a version with a manifest by its trace (`continued_series_of_trace`), a derived one by
    the versions it read. `read` gives the lineages of a list of versions
    (`v2_versions.get_lineages`), and is called once per depth with every version first met
    there, so a tree of derived inputs costs one read per level and holds only lineages. A
    version with no row adds none."""
    found: dict[ContinuedSeries, None] = {}
    level, seen = list(dict.fromkeys(version_ids)), set[str]()
    while level:
        seen.update(level)
        rows = read(level)
        below: list[str] = []
        for version_id in level:
            if (lineage := rows.get(version_id)) is None:
                continue
            if lineage.has_manifest:
                if isinstance(lineage.trace, Mapping):
                    found.update(dict.fromkeys(continued_series_of_trace(lineage.trace)))
            else:
                below.extend(lineage.inputs[name] for name in sorted(lineage.inputs))
        level = [version_id for version_id in dict.fromkeys(below) if version_id not in seen]
    return tuple(found)


@dataclass(frozen=True)
class PartiesLeftOut:
    """The rows of flow parties one step of a tree left out: the engine verb it ran, the kind of
    the parties, the role they are on, how many rows, and each party, sorted."""

    verb: str
    kind: Literal["total", "residual"]
    role: str
    rows: int
    parties: tuple[str, ...]


_LEFT_OUT_KINDS: Mapping[str, Literal["total", "residual"]] = {
    "party_total": "total",
    "party_residual": "residual",
}


def parties_left_out(steps: Iterable[EvaluatedStep]) -> list[PartiesLeftOut]:
    """What each of `steps` left out of its flow roles (`EvaluatedStep.exclusions`), each once: a
    step two others read is computed twice, and both sides of a share can read one input."""
    found: dict[PartiesLeftOut, None] = {}
    for step in steps:
        for record in step.exclusions.records:
            if (kind := _LEFT_OUT_KINDS.get(record.reason)) is None or record.parties is None:
                continue
            (role,) = record.entities
            entry = PartiesLeftOut(
                verb=step.verb,
                kind=kind,
                role=role,
                rows=record.row_count,
                parties=record.parties,
            )
            found[entry] = None
    return list(found)


def left_out_warnings(
    left_out: Iterable[PartiesLeftOut],
    *,
    definition: Mapping[str, Any],
    fields: Mapping[str, Mapping[str, str]],
) -> list[dict[str, object]]:
    """A `members_left_out` warning for each entry of `left_out`: the parties with their labels,
    their kind, how many rows, and the step where one step alone runs its verb."""
    warnings: list[dict[str, object]] = []
    for entry in left_out:
        members = [
            {"id": party, "label": fields.get(party, {}).get("label") or party}
            for party in entry.parties
        ]
        names = steps_running(definition, entry.verb)
        step = names[0] if len(names) == 1 else None
        rows = f"{entry.rows} row{'' if entry.rows == 1 else 's'}"
        why = (
            f"of group totals, such as {members[0]['label']}, because the rows beside them can "
            "include the same amounts"
            if entry.kind == "total"
            else f"of amounts that name no single member, such as {members[0]['label']}"
        )
        warnings.append(
            {
                "code": "members_left_out",
                "severity": "warn",
                "detail": f"{'A step' if step is None else f'The step {step}'} leaves out {rows} {why}.",
                "params": {
                    "members": members,
                    "kind": entry.kind,
                    "rows": entry.rows,
                    **({} if step is None else {"step": step}),
                },
            }
        )
    return warnings


MAX_UNMATCHED_MEMBERS = 20
"""The most members, and the most combinations of members, a warning of a kind in `_KINDS` names.
Its `count` counts every one."""

# The `kind` a `members_left_out` warning states for each reason of the engine.
_KINDS: Mapping[UnmatchedReason, str] = {
    "unmatched_key": "unmatched",
    "period_unmatched": "period_unmatched",
    "zero_denominator": "zero_denominator",
}


@dataclass(frozen=True)
class KeysLeftOut:
    """The keys of the side `input` of the step `step` that it has no row for because of what
    `reason` says of its other side, `other` (`evaluate.UnmatchedKeys`): how many, the first
    `MAX_UNMATCHED_MEMBERS`, and as many `members` of them that no row of the step names."""

    step: str
    input: str
    other: str
    count: int
    keys: tuple[tuple[str, ...], ...]
    members: tuple[str, ...]
    reason: UnmatchedReason

    @property
    def refs(self) -> list[str]:
        """Every member a warning of these keys names."""
        return [*self.members, *(member for key in self.keys for member in key)]


def keys_left_out(evaluation: Evaluation, *, definition: Mapping[str, Any]) -> list[KeysLeftOut]:
    """The keys each two-sided step of `evaluation` left out for want of a match
    (`EvaluatedStep.unmatched`), once for each step, side and reason: a step two others read is
    computed twice."""
    names = step_names(definition, evaluation.tree)
    steps = {step["as"]: step for step in definition["steps"]}
    found: dict[tuple[str, str, str], KeysLeftOut] = {}
    for evaluated in evaluation.steps:
        step = steps[names[evaluated.node]]
        for unmatched in evaluated.unmatched:
            side, other = ("input", "of") if unmatched.slot == "data" else ("of", "input")
            found[step["as"], side, unmatched.reason] = KeysLeftOut(
                step=step["as"],
                input=step[side],
                other=step[other],
                count=len(unmatched.keys),
                keys=unmatched.keys[:MAX_UNMATCHED_MEMBERS],
                members=unmatched.without_rows[:MAX_UNMATCHED_MEMBERS],
                reason=unmatched.reason,
            )
    return list(found.values())


def unmatched_warnings(
    left_out: Iterable[KeysLeftOut], *, fields: Mapping[str, Mapping[str, str]]
) -> list[dict[str, object]]:
    """A `members_left_out` warning for each entry of `left_out`, of the kind its reason has
    (`_KINDS`). Keys of several
    columns are stated as `combinations`, and `members` then names those with no row at all."""

    def label(member: str) -> str:
        return fields.get(member, {}).get("label") or member

    def named(members: Iterable[str]) -> list[dict[str, str]]:
        return [{"id": member, "label": label(member)} for member in members]

    warnings: list[dict[str, object]] = []
    for entry in left_out:
        several = len(entry.keys[0]) > 1
        noun = "combination of members" if several else "member"
        if entry.count > 1:
            noun = "combinations of members" if several else "members"
        example = " with ".join(map(label, entry.keys[0]))
        them = "it" if entry.count == 1 else "them"
        why = {
            "unmatched_key": f"{entry.other} has no match",
            "period_unmatched": (
                f"{entry.input} and {entry.other} have no period in common for {them}"
            ),
            "zero_denominator": f"{entry.other} is zero for {them} in every period both have",
        }[entry.reason]
        warnings.append(
            {
                "code": "members_left_out",
                "severity": "warn",
                "detail": (
                    f"The step {entry.step} leaves out {entry.count} {noun} of {entry.input}, "
                    f"such as {example}, because {why}."
                ),
                "params": {
                    **({"members": named(entry.members)} if entry.members else {}),
                    **({"combinations": [named(key) for key in entry.keys]} if several else {}),
                    "kind": _KINDS[entry.reason],
                    "step": entry.step,
                    "input": entry.input,
                    "count": entry.count,
                },
            }
        )
    return warnings


def overlap_warning(
    found: CountedTwice, *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    """The `places_or_donors_overlap` warning for the two places or parties `found` names, with
    their labels: one member where a value counts one place more than once, and no params where the
    check could not be made."""
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[PLACES_OR_DONORS_OVERLAP]
    names = {
        ref: label
        for ref in (*found.refs, found.member)
        if ref and (label := fields.get(ref, {}).get("label"))
    }

    def node(ref: str) -> dict[str, str]:
        return {"id": ref, "label": names.get(ref, ref)}

    params: dict[str, object] = {}
    if found.refs:
        params["members"] = [node(ref) for ref in dict.fromkeys(found.refs)]
    if found.member is not None:
        params["shared"] = node(found.member)
    if found.in_some_years is not None:
        params["in_some_years_of"] = found.in_some_years
    if found.period:
        params["period"] = found.period
    return {
        "code": PLACES_OR_DONORS_OVERLAP,
        "severity": severity,
        "detail": counted_twice_message(replace(found, names=names)),
        **({"params": params} if params else {}),
    }


def derived_facts(
    chunks: Callable[[], Iterator[Frame]],
    *,
    rows_sha256: str,
    fields: Mapping[str, Mapping[str, str]],
    files: Mapping[Any, Any],
    release: str,
    resolved: Mapping[str, Any] | None,
    continuing: Sequence[ContinuedSeries] = (),
) -> dict[str, object]:
    """The facts of a derived version, read from its frame. They state the rows, the first,
    latest, lowest and highest values of every line, and the span of its periods. They state
    the preview, the files and the resolved periods, with every `growth` start the
    build chose. A row `continuing` admits folds into the `series` entry it continues and into
    `series_total` (`facts.folded_series`)."""
    statistics = SeriesStatisticsSink(continuing=continuing)
    rows = 0
    for chunk in chunks():
        rows += chunk.table.num_rows
        statistics.write(compute_series_statistics_table(chunk))
    finished = statistics.finish()
    series = series_entries(
        finished.data, fields=fields, price_basis=lambda _: None, continuing=continuing
    )
    span = finished.figures.span
    facts: dict[str, object] = {
        "facts_format": FACTS_FORMAT,
        "release": release,
        "rows_sha256": rows_sha256,
        "coverage": {
            "from": _year(span[0]) if span else None,
            "to": _year(span[1]) if span else None,
            "series": finished.figures.series,
            "rows": rows,
        },
        "series": series,
        "series_total": len(series),
        "preview": preview_facts(*preview_rows(chunks), fields=fields),
        "files": files_facts(files),
    }
    if resolved is not None:
        facts["resolved_periods"] = {
            key: resolved[key] for key in ("period", "rule", "left_out", "from") if key in resolved
        }
    return facts


def _year(period: str | None) -> int | None:
    try:
        return int(period[:4]) if period else None
    except ValueError:
        return None


__all__ = [
    "HALF_RULE",
    "InputUnreadable",
    "PartiesLeftOut",
    "Recorded",
    "StoredVersions",
    "build_derived",
    "derived_definition",
    "derived_facts",
    "derived_permit",
    "half_start",
    "input_continuations",
    "input_lines",
    "keys_left_out",
    "left_out_warnings",
    "overlap_warning",
    "parties_left_out",
    "read_version_frame",
    "resolution",
    "unmatched_warnings",
    "version_rows",
    "without_columns",
]
