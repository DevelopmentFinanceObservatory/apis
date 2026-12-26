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
supplies them for the steps that read them (`_PARTY_OPS`), the place types a rank and a share read
(`_LEVEL_OPS`), and the types of each column a filter keeps a level of (`level_columns_read`), for
the length of the run. The version stores none of them.

An input whose definition says nothing of a party, such as aid to Kenya, which names no provider, has
the group totals of that party among its rows. Every step reads such an input without them, as the
definition that opens the party is built by default (`serving.builds.unstated_parties`,
`StoredVersions.stored_frame`). The facts name the parties left out, and a warning says how many rows
(`cut_warnings`). A rebuild of a version computed over every row reads every row again
(`Recorded.keeps_unstated_totals`).

A sum also needs the members of each total, to tell whether the parties beside it stand for it
(`dfo_analysis_engine.kernel.party_totals`). `counted_twice.total_members` gives them from the code
index and the membership policy. The facts name each party a step left out, with how many rows
(`left_out_warnings`). Whatever else a step drops that no predicate, period or limit of it asks
for is named too, with the reason (`keys_left_out_warnings`): the members, or some years of them, that
one side of a share, a compare, a sum or a join lacks, a growth's members with no first or last
year or no change to state, and a rank's with no figure in its period. A step that makes one value of
several years states how many it asks for and which members have fewer (`years_warnings`), and is
served whatever the share of years. A value that adds what two or more organisations of one register
report says that money can be counted twice (`reporters_warning`), a value over years in which a
dataset has two measures says that it mixes them (`measure_changes`), and a sum over codes one of them
has no data for in a year is refused (`absent_codes`). The facts end with the cautions of the inputs
that hold for the rows read (`passed_on`).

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
tree that adds values, or reads a dataset of two measures, is priced, each derived input is computed
once more from its own definition and recorded inputs, under a reservation of its own
(`StoredVersions.read_inputs_again`). Where that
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

import copy
import functools
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame, build_frame_from_arrow, stream_frame_sha256
from dfo_frame_grammar.columnar import unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    StatVarPart,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import group_rows
from dfo_analysis_engine.kernel.common import KeyPairs
from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.kernel.keys import ZeroYears
from dfo_analysis_engine.kernel.memberships import Amounts, CountedTwice, Memberships
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.run.amounts import NOT_KNOWN, onto, summed_from
from dfo_analysis_engine.run.evaluate import DropReason, EvaluatedStep, Evaluation
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    TYPED_ROLES,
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
from dfo_apis.datasets.analysis.builds import reader_words
from dfo_apis.datasets.analysis.builds.absent_codes import (
    AbsentCodes,
    ComputedTree,
    LeftOut,
    SummedCodes,
    check_added_codes,
    differing_systems,
    may_lack_a_code,
    of_members,
    passes,
    rows_of_totals,
    summed_codes,
)
from dfo_apis.datasets.analysis.builds.absent_years import (
    RECEIVED,
    Codes,
    Runs,
    base_read,
    counted_years,
    publisher_variables,
    reported_with,
    runs,
    with_codes,
    years_in,
)
from dfo_apis.datasets.analysis.builds.base_years import (
    BASE_YEAR_UNCHECKED,
    base_year_caution,
    is_base_year_caution,
    places_unchecked,
)
from dfo_apis.datasets.analysis.builds.compared_units import compared_unit
from dfo_apis.datasets.analysis.builds.currency_years import currency_caution, last_years_before
from dfo_apis.datasets.analysis.builds.description import calculation_description
from dfo_apis.datasets.analysis.builds.lines import Lines, years_operation
from dfo_apis.datasets.analysis.builds.measure_changes import (
    MEASURES_MIXED,
    MeasuresMixed,
    SplicedRead,
    combined,
    measure_warnings,
    measures_mixed,
    spliced_read,
)
from dfo_apis.datasets.analysis.builds.passed_on import lacks_codes, passed_on, reads_others
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.result_measures import (
    Measure,
    NotKnown,
    Stated,
    alike,
    computed_node,
    measures,
    stored_node,
)
from dfo_apis.datasets.analysis.builds.shared_series import (
    Asked,
    SeriesWords,
    cautions,
    certain_faults,
    faulty_input,
    named_refs,
    not_checked_again,
    of_places,
    open_again,
    refused,
    series_faults,
    several_series,
    unlisted_series,
)
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    compared_inputs,
    derived_request,
    growth_inputs,
    input_root,
    is_difference,
    kept_by_filters,
    latest_asked,
    level_columns_read,
    one_variable_inputs,
    path_to,
    reads_two_roots,
    step_names,
    steps_running,
    subtree_request,
    takes_from_a_difference,
    value_filtered_inputs,
    verb_of,
)
from dfo_apis.datasets.analysis.builds.variable_names import (
    calculation_words,
    family_name,
    frame_codes,
    frame_variables,
    resolved_variables,
    written_labels,
)
from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads, with_sums
from dfo_apis.datasets.analysis.builds.written_by import WRITTEN_BY, written_by
from dfo_apis.datasets.analysis.builds.years_read import ALL_YEARS, years_read
from dfo_apis.datasets.analysis.counted_twice import (
    BuildReads,
    counted_twice_message,
    run_memberships,
    series_facts,
)
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Computed,
    Permit,
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.planning import column_for, described_steps, role_columns
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
    AnalysisTooLarge,
    DatasetRoot,
    LatestAsked,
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
from dfo_apis.datasets.frames.party_totals import cut_party_totals, periods_without_rows
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.datasets.render.collapse import (
    KEPT_AXIS_PREFIX,
    GroupbyCollapseRendering,
    member_coverage,
)
from dfo_apis.datasets.render.reshape import (
    RenderReads,
    entity_roles,
    frame_rows,
    reshape_frame,
    reslice_chunks,
)
from dfo_apis.datasets.serving.builds.build import (
    BuildServices,
    JobProgress,
    release_observation,
    release_read_time,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.serving.builds.facts import (
    CODES_WITHOUT_DATA,
    FACTS_FORMAT,
    files_facts,
    frame_refs,
    preview_facts,
    preview_rows,
    read_build_fields,
    read_entity_fields,
    read_place_types,
    series_entries,
)
from dfo_apis.datasets.serving.builds.files import (
    ENRICHMENT_SLICE_ROWS,
    CsvEnrichment,
    attempt_names,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.keeping import file_location, lost_files
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.builds.price_basis import (
    KEEPS_AMOUNTS,
    QUOTIENT_PRICES,
    WRITTEN_AMOUNTS,
    NativePrices,
    prices_of,
    versions_under,
    with_written,
    written_amounts,
)
from dfo_apis.datasets.serving.builds.publication import (
    BuiltVersion,
    Publication,
    began_reading_at,
    fenced_withdrawal,
    publish_version,
    refuse_withdrawn,
)
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.builds.unstated_parties import (
    SUMS_COVER_YEARS,
    TOTALS_LEFT_OUT,
    YEARS_REPORTED,
    reads_without_totals,
    states_absent_years,
    unstated_parties,
)
from dfo_apis.datasets.serving.builds.wrong_figures import FIGURES_DIFFER
from dfo_apis.datasets.serving.operations.amounts_check import AMOUNTS_CHECK, AmountsCheck
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.other_amounts import stored_amounts_caution
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.datasets.versions.manifests.description_facts import CONVERSION_GAP_CODES
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_apis.datasets.wire.shared_amounts import AMOUNTS_OVERLAP, STORED_FAULTS
from dfo_apis.datasets.wire.warnings import (
    CURRENCY_NOT_YET_SHARED,
    DATASETS_WARNING_CATALOGUE,
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_SUMMED,
    UNIT_NOT_AS_STATED_CODES,
    reporters_summed_message,
    stored_fault_caution,
)
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing, ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import takedown_causes, v2_versions, write_grants
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    Lineage,
    RecordedFile,
    Version,
    VersionSource,
)
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.inputs import recorded_inputs, resolved_inputs
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules, registry_projection
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.composites import component_of
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.series_relations import SeriesDefinition
from dfo_data_tools.indexes.code_index.model.types import (
    ANY_AXIS,
    CompositeDeclaration,
    PartyRow,
    summable_axes,
)
from dfo_data_tools.indexes.code_index.views.additivity import is_ratio
from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FIRST_YEAR_COLUMN, LAST_YEAR_COLUMN
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
    read_canonical_frame,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.projection import PriceBasis
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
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
from dfo_data_tools.materialise.vocabulary.named_members import (
    MAX_NAMED_MEMBERS,
    key_params,
    labelled,
    newer_period_warning,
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


def _gives_no_amounts(step: Mapping[str, Any]) -> bool:
    """Whether the values of `step` can be other than amounts of what its inputs are amounts of."""
    match step["op"]:
        case "filter" | "join" | "aggregate":
            return False
        case "compare":
            return step["operation"] not in ("sum", "difference")
        case "growth":
            return step["operation"] != "difference"
        case "rank":
            return step.get("output") == "position"
    return True


def _adds_years(step: Mapping[str, Any]) -> bool:
    """Whether `step` may add up values of several years."""
    return _reduces_years(step) or (step["op"] == "aggregate" and step.get("period") == "all")


def _chooses_by_value(step: Mapping[str, Any]) -> bool:
    """Whether `step` keeps some rows, or one, for their values, so that a value it leaves out can
    change its result."""
    match step["op"]:
        case "rank":
            return step.get("limit") != "all"
        case "filter":
            return step["where"]["column"] == "value"
        case "aggregate":
            return step["operation"] in ("max", "min")
    return False


def _is_share(step: Mapping[str, Any]) -> bool:
    return step["op"] == "share" and step["operation"] == "share"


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
    """A derived version's `frame` as its definition computes it, what its rows add up, and the
    `tree` that computed it."""

    frame: Frame
    amounts: Amounts | None
    tree: ComputedTree
    # The group totals its steps left out of their sums, by role (`left_out_totals`).
    totals: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # What its read of each base left out, by version (`StoredVersions.cuts`).
    cuts: Mapping[str, TotalsCut] = field(default_factory=dict)


@dataclass(frozen=True)
class Measured:
    """What a base dataset measures: the `label` its definition gives it, else the one statistical
    `variable` it has, whose name the graph gives, and neither where it has several."""

    label: str | None = None
    variable: str | None = None


def dataset_measure(
    dataset_id: str, *, definition_of: Callable[[str], Mapping[str, Any]], index: CodeIndex
) -> str | None:
    """What `dataset_id` measures by the definitions alone, as `StoredVersions.measured` finds it for
    a version, and `None` where they name nothing."""
    definition = definition_of(dataset_id)
    while steps := definition.get("steps"):
        if (kept := reader_words.kept_input(steps, steps[-1]["as"])) is None:
            return None
        read = definition["inputs"][kept]
        definition = definition_of(read if isinstance(read, str) else read["dataset"])
    return family_name(definition, index=index)


def measure_names(
    measured: Mapping[str, Measured], *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, str | None]:
    """The name of what each input of `measured` measures, `None` where it has none."""
    return {
        name: found.label or fields.get(found.variable or "", {}).get("label")
        for name, found in measured.items()
    }


@dataclass(frozen=True)
class _CodeRows:
    """The `frame` a base version stored, of whose rows one sum read those of `variables`, the
    release's `coverage` of its dataset, and the statistical variables its definition `resolved` to
    of that measure."""

    frame: Frame
    variables: tuple[str, ...]
    coverage: MemberCoverage | None
    resolved: tuple[str, ...]


@dataclass(frozen=True)
class _OfAMeasure:
    """The rows of a stored frame that are of one measure, the statistical `variables` they
    are under, and those with the ones its definition `resolved` to of that measure, which can
    have no row."""

    frame: Frame
    variables: tuple[str, ...]
    resolved: tuple[str, ...]


# The precondition a total fails that lacks a code its reporting organisation may have
# (`reporter_checks.ReporterCheck.refuse_unknown_absence`).
_ABSENT = "missing_members"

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
    `resolved_periods` document they were read from, which `resolution` carries forward.
    `keeps_unstated_totals` says that the version was computed over the group totals of the parties
    its inputs leave unstated. `version_id` is the version the rebuild is of. A rebuild that gives it
    again keeps its figures with a caution, where any other version is refused (`shared_series`).
    `years_reported` are the years its donors reported in, by which it averaged over years
    (`absent_years`), empty for one that averaged the years with a row alone, and `None` for a
    build that is no rebuild. `states_years` says that the version has the member for them, empty or
    not, which its rebuild then writes too. `sums_cover_years` says that its sums over years cover
    those that count as zero, as those of a build that is no rebuild do."""

    period: str | None = None
    growth_from: Mapping[str, str] = field(default_factory=dict)
    document: Mapping[str, Any] = field(default_factory=dict)
    keeps_unstated_totals: bool = False
    version_id: str | None = None
    years_reported: ReportedYears | None = None
    states_years: bool = False
    sums_cover_years: bool = True

    @classmethod
    def of(cls, version: Version | None) -> Recorded:
        """What `version` recorded, and nothing for a build that is no rebuild."""
        if version is None:
            return cls()
        keeps = not reads_without_totals(version.facts)
        reported = cast("ReportedYears", version.facts.get(YEARS_REPORTED) or {})
        states = YEARS_REPORTED in version.facts
        cover = SUMS_COVER_YEARS in version.facts
        resolved_periods = cast("Mapping[str, Any] | None", version.resolved_periods)
        if not resolved_periods:
            return cls(
                keeps_unstated_totals=keeps,
                version_id=version.version_id,
                years_reported=reported,
                states_years=states,
                sums_cover_years=cover,
            )
        return cls(
            keeps_unstated_totals=keeps,
            years_reported=reported,
            states_years=states,
            sums_cover_years=cover,
            version_id=version.version_id,
            period=resolved_periods.get("period"),
            growth_from=dict(resolved_periods.get("from") or {}),
            document=dict(resolved_periods),
        )


type ReportedYears = Mapping[str, Mapping[str, Sequence[Sequence[int]]]]
"""The runs of years in which each donor reported, by base version and the donors of a line, an
empty name for every donor of the dataset, and those in which any donor has an amount under the
codes of a line, by the codes (`absent_years.YEARS_REPORTED`). Beside them is the run from the first
to the last year in which each recipient had aid, by its id after `absent_years.RECEIVED`, empty
where not known."""


@dataclass(frozen=True, slots=True)
class TotalsCut:
    """The group totals a read of an input version left out: how many `rows`, the `parties` they
    name, sorted, and the `periods` in which a line had no other row
    (`party_totals.periods_without_rows`)."""

    rows: int
    parties: tuple[str, ...]
    periods: tuple[str, ...] = ()


def resolution(
    periods: Any,
    *,
    recorded: Recorded,
    growth_from: Mapping[str, str],
    left_out: list[dict[str, str]],
) -> dict[str, Any] | None:
    """The `resolved_periods` a derived version records: the latest period, rule and lines
    left out (`left_out`) that its run resolved (`periods`), with the newer period some of the
    named lack where there is one, or, for a rebuild under a recorded period, which resolves none,
    what its version recorded;
    with each `growth` start in `growth_from`. The starts alone for a tree with no relative
    period, and `None` for a tree with neither."""
    resolved: dict[str, Any] | None = None
    if periods is not None:
        resolved = {"period": periods.period, "rule": periods.rule, "left_out": left_out}
        if periods.newer is not None:
            without = [list(members) for members in periods.newer.without]
            resolved["newer"] = {"period": periods.newer.period, "without": without}
    elif recorded.period is not None:
        resolved = {
            "period": recorded.period,
            "rule": recorded.document.get("rule", HALF_RULE),
            "left_out": list(recorded.document.get("left_out") or []),
            **{key: value for key, value in recorded.document.items() if key == "newer"},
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


_WRONG_UNIT: Mapping[str, str] = {"cause": RefusalCode.CROSS_FRAME_UNIT_MISMATCH.value}
_ADDED_RATIOS: Mapping[str, str] = {"cause": RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED.value}


@dataclass(kw_only=True)
class StoredVersions:
    """`analysis.RootSource` over stored v2 versions: a root is the version it names, read
    from the canonical Parquet its row records. `reading` gives the source a definition's steps
    are computed over, whose frames carry the columns those steps read and no version stores.
    `ops` are those steps' names, and `temporary_fields` tells of each column a read met whether
    the source supplied it. `cuts` has, by version, the group totals its read left out of the
    parties its definition leaves unstated, unless `keeps_unstated_totals`. `coverage` gives the
    release's coverage, which says in what years a reporting organisation has data. `code_rows` has
    the rows of each measure of each base version read with its codes apart, by the name of
    their sum, where `checks_codes` asks for them, by which
    `check_added_codes` checks the steps that add the codes. `total_rows` has the
    rows of each measure of a version read as one total a line, whose codes are not declared to add
    up, by which it finds the codes those totals lack. `adds_reporters` is the versions whose own sum adds
    the rows of two or more reporting organisations."""

    store: DatasetStore
    reads: Mapping[Tier, NamedReads]
    enrichment: EnrichmentLookup
    groupby_index: CodeIndex | None = None
    deadline: float | None = None
    versions: dict[str, Version] = field(default_factory=dict)
    ops: frozenset[str] = frozenset()
    # What the rows of each derived input add up, `None` where a row names its one amount.
    computed_again: dict[str, _ComputedAgain | None] = field(default_factory=dict)
    # The derived inputs that could not be computed again although no step adds, by version.
    not_read_again: set[str] = field(default_factory=set, init=False)
    # What each version reads of spliced composites (`spliced`).
    spliced_reads: dict[str, tuple[SplicedRead, ...]] = field(default_factory=dict)
    # The versions made from a base whose definition is gone, so what it measures is not known.
    base_gone: set[str] = field(default_factory=set, init=False)
    # Whether a run may add up rows of two roots. A summed root's rows have a label of the
    # dataset's own and codes of one level, which say nothing of what another root's count.
    compares: bool = False
    # Whether a run may add up rows of one root (`_checks_amounts`), of which one code can be in
    # another where they are not declared to add up.
    adds: bool = False
    # The dataset of each input a step that takes one statistical variable reads
    # (`tree.one_variable_inputs`).
    one_variable: frozenset[str] = frozenset()
    # The dataset of each input a `compare` alone reads (`tree.compared_inputs`).
    compared: frozenset[str] = frozenset()
    # The dataset of each input a `filter` on `value` reads (`tree.value_filtered_inputs`).
    value_filtered: frozenset[str] = frozenset()
    # The columns of each dataset a `filter` keeps one level of place of (`tree.level_columns_read`).
    level_columns: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # The types of the places asked for alone (`_place_type_cells`), empty where the graph has none.
    types_alone: dict[str, str] = field(default_factory=dict, init=False)
    # What the `filter` steps leave of the rows of each dataset (`tree.kept_by_filters`).
    filtered: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]] = field(default_factory=dict)
    keeps_unstated_totals: bool = False
    # How the reader of a run asks for its latest period.
    latest_asked: LatestAsked | None = None
    # The years donors reported that a rebuild repeats, `None` for a build that reads the coverage.
    recorded_years: ReportedYears | None = None
    # Whether a sum over years covers those that count as zero (`Recorded.sums_cover_years`).
    sums_cover_years: bool = True
    # The graph release that `coverage` is of.
    release: str | None = None
    # The years donors reported that the averages of a run read (`zero_years`).
    years_reported: dict[str, dict[str, Runs]] = field(default_factory=dict, init=False)
    # Whether a step compares units by their cells alone (`build_derived`).
    units_as_stated: bool = False
    coverage: Callable[[], CoverageIndex] | None = None
    checks_codes: bool = False
    code_rows: dict[str, dict[str, _CodeRows]] = field(default_factory=dict)
    adds_reporters: set[str] = field(default_factory=set, init=False)
    total_rows: dict[str, dict[tuple[str, ...], _CodeRows]] = field(
        default_factory=dict, init=False
    )
    # The calculations among the inputs whose every row the last `check_added_codes` checked.
    codes_checked: frozenset[str] = field(default=frozenset(), init=False)
    # The party roles that each calculation read has several members of, as a definition names them.
    several_parties: dict[str, frozenset[str]] = field(default_factory=dict, init=False)
    definitions: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    cuts: dict[str, TotalsCut] = field(default_factory=dict, init=False)
    temporary_fields: dict[str, bool] = field(default_factory=dict, init=False)
    # How many roots of a run have yet to read each version, and the frames kept until the last does.
    unread: Counter[str] = field(default_factory=Counter, init=False)
    kept: dict[str, Frame] = field(default_factory=dict, init=False)
    # The variables each name of a measure summed apart stands for (`_summed`).
    summed_variables: dict[str, tuple[str, ...]] = field(default_factory=dict, init=False)
    # The version each root of a run reads, by the content version of its frame.
    root_versions: dict[str, str] = field(default_factory=dict, init=False)
    # The prices of the native units under each version (`_native_prices`).
    native_prices: dict[str, NativePrices] = field(default_factory=dict, init=False)
    # The base each derived version is the rows of (`_rows_of`), `None` where of none.
    bases: dict[str, Version | None] = field(default_factory=dict, init=False)
    # The variables each base version has data for (`_contributors`), by version.
    contributors: dict[str, Mapping[str, None]] = field(default_factory=dict, init=False)
    # What the rows of a stored result measure (`_measures_of`), by its version and a name.
    result_measures: dict[tuple[str, str | None], frozenset[Measure]] = field(
        default_factory=dict, init=False
    )
    # Why the codes of a dataset a step reads do not add up (`_unsummable_codes`), by its id.
    unsummed: dict[str, dict[str, Any]] = field(default_factory=dict)
    # What the rows of each summed root read add up, by its content version.
    summed: dict[str, Amounts] = field(default_factory=dict, init=False)

    def reading(
        self,
        definition: Mapping[str, Any],
        *,
        lines: Mapping[str, Lines] | None = None,
        period: str | None = None,
    ) -> StoredVersions:
        """This source for a run of the derived `definition`'s steps, whose inputs have `lines`
        where they are known. `period` is the latest period a rebuild repeats."""
        return replace(
            self,
            ops=frozenset(step["op"] for step in definition["steps"]),
            compares=reads_two_roots(definition) and _checks_amounts(definition["steps"]),
            adds=_checks_amounts(definition["steps"]),
            one_variable=one_variable_inputs(definition),
            compared=compared_inputs(definition),
            value_filtered=value_filtered_inputs(definition),
            level_columns=level_columns_read(definition, lines),
            filtered=kept_by_filters(definition),
            latest_asked=None
            if lines is None
            else replace(latest_asked(definition, lines=lines), period=period),
        )

    @property
    def held_bytes(self) -> int:
        """The bytes of what `read_inputs_again` keeps, which a run's price counts."""
        return sum(
            again.frame.table.nbytes + (0 if again.amounts is None else again.amounts.nbytes)
            for again in self.computed_again.values()
            if again is not None
        ) + sum(
            frame.table.nbytes
            for frame in {
                id(read.frame): read.frame
                for of in (*self.code_rows.values(), *self.total_rows.values())
                for read in of.values()
            }.values()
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
        return replace(
            known,
            stored=self._stored_amounts,
            variables=lambda cell: frozenset(self.summed_variables.get(bare_dcid(cell), (cell,))),
        )

    def variables_under(self, version_id: str) -> frozenset[str]:
        """The statistical variables, as bare dcids, that the version `version_id` resolved to, and
        those of the versions it was computed from."""
        version = self.version(version_id)
        return frozenset(map(bare_dcid, resolved_variables(version))).union(
            *map(self.variables_under, version.inputs.values())
        )

    def compares_amounts(
        self, definition: Mapping[str, Any], versions: Mapping[str, InputVersion]
    ) -> bool:
        """Whether a step of `definition` over `versions` checks what the values it combines add
        up. A difference from a difference adds."""
        steps = definition["steps"]
        return _checks_amounts(steps) or (
            any(step["op"] == "compare" for step in steps)
            and any(map(self._subtracts, versions.values()))
        )

    def _stored_amounts(
        self, version_id: str, frame: Frame, most_rows: int | None
    ) -> Amounts | None:
        """What the rows of the root `version_id` add up, not known for a derived version
        `read_inputs_again` did not compute, nor for one whose rows add up more than `most_rows`. A
        summed root is named by a pair of its own (`summed`)."""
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
        if self.compares_amounts(definition, versions):
            self.compares = self.compares or reads_two_roots(definition)
            self._read_again(versions, permit=permit, ledger=ledger)
            return
        # No step adds, and what one takes away holds no difference, so nothing is checked. A value
        # can still rest on two measures of a dataset that its input was made from, or may be made
        # from where a definition is gone.
        ids = [version.version_id for version in versions.values()]
        mixing = {composite.provenance for composite in self._may_mix(ids)}
        spliced = {
            name: each
            for name, each in versions.items()
            if mixing
            and (
                each.version_id in self.base_gone
                or any(
                    read.composite.provenance in mixing for read in self.spliced(each.version_id)
                )
            )
        }
        if spliced:
            self._read_again(spliced, permit=permit, ledger=ledger)
        for version in versions.values():
            if version.version_id not in self.computed_again:
                self.computed_again[version.version_id] = None
                self.not_read_again.add(version.version_id)

    def spliced(self, version_id: str) -> tuple[SplicedRead, ...]:
        """What the version `version_id` reads of each spliced composite, through its inputs too
        (`measure_changes`). A base whose definition is gone names none, and `base_gone` records
        each version made from it."""
        if version_id not in self.spliced_reads:
            version = self.version(version_id)
            if version.inputs:
                found = [each for below in version.inputs.values() for each in self.spliced(below)]
                if self.base_gone.intersection(version.inputs.values()):
                    self.base_gone.add(version_id)
            else:
                try:
                    read = spliced_read(self._definition(version.dataset_id))
                except InputUnreadable:
                    read = None
                    self.base_gone.add(version_id)
                found = [] if read is None else [read]
            self.spliced_reads[version_id] = combined(found)
        return self.spliced_reads[version_id]

    def _may_mix(self, version_ids: Collection[str]) -> list[CompositeDeclaration]:
        """The spliced composites whose measures a value over `version_ids` can mix: those they
        read several measures of between them. A base whose definition is gone can read any measure
        of a composite that another base names, so each of those counts. Where no base names one,
        there is none to check."""
        reads = combined(each for one in version_ids for each in self.spliced(one))
        gone = not self.base_gone.isdisjoint(version_ids)
        return [read.composite for read in reads if gone or read.mixes]

    def measures_mixed(
        self, evaluation: Evaluation, versions: Mapping[str, InputVersion]
    ) -> list[MeasuresMixed]:
        """What the values of `evaluation`, over `versions`, mix of the measures of a spliced
        composite (`measure_changes.measures_mixed`), with the names of the inputs made from it."""
        inputs: dict[str, list[str]] = {}
        for name, version in versions.items():
            for each in self.spliced(version.version_id):
                inputs.setdefault(each.composite.provenance, []).append(name)
        mixed = measures_mixed(
            evaluation.amounts,
            frame=evaluation.frame,
            composites=self._may_mix([version.version_id for version in versions.values()]),
        )
        return [replace(each, inputs=tuple(inputs[each.composite.provenance])) for each in mixed]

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

    def check_added_codes(self, computed: Computed, *, chooses: bool = False) -> AbsentCodes:
        """The codes that the steps of `computed`, and the totals they read (`total_rows`), lack
        where they add codes up (`absent_codes`), in the rows they keep alone. `chooses` says that
        a step chooses rows by their values: one it cut off may rest on a group total, so none is
        taken as left out. A calculation among the inputs that could not be computed again
        (`read_inputs_again`) is not checked, and the check of its amounts says so.

        Raises:
            RollupNotSummableError: A total lacks a code of a system that is declared summable.
        """

        def stored(version_id: str) -> ComputedTree | None:
            again = self.computed_again.get(version_id)
            return None if again is None else again.tree

        tree = ComputedTree(computed.evaluation.tree, computed.roots)
        added, missed = summed_codes(tree, stored=stored)
        self.codes_checked = frozenset(
            version_id
            for version_id, again in self.computed_again.items()
            if again is not None and version_id not in missed
        )
        left_out = None if chooses else self._totals_left_out(computed.evaluation)
        absent = AbsentCodes()
        kept = rows_of_totals(tree)
        for version_id, totals in self.total_rows.items():
            for read in totals.values():
                assert self.groupby_index is not None
                codes = differing_systems(read.resolved, self.groupby_index)
                ways = [self._of_members(way, read.frame) for way in kept.get(version_id, ())]
                absent |= check_added_codes(
                    read.frame,
                    [SummedCodes(added=codes, predicates=way) for way in ways],
                    code_index=self.groupby_index,
                    coverage=read.coverage,
                    resolved=read.resolved,
                    left_out=left_out,
                )
        for version_id, sums in added.items():
            reads = self.code_rows.get(version_id, {})
            for read in reads.values():
                assert self.groupby_index is not None
                absent |= check_added_codes(
                    read.frame if len(reads) == 1 else _rows_of(read.frame, read.variables),
                    [
                        replace(each, predicates=self._of_members(each.predicates, read.frame))
                        for each in sums
                    ],
                    code_index=self.groupby_index,
                    coverage=read.coverage,
                    resolved=read.resolved,
                    left_out=left_out,
                )
        return absent

    def _of_members(
        self, predicates: Iterable[Mapping[str, Any]], frame: Frame
    ) -> tuple[Mapping[str, Any], ...]:
        """`predicates` on the rows of `frame`, each on a level of place as the places at it
        (`absent_codes.of_members`)."""
        return of_members(predicates, frame.table, types=self._place_types)

    def _at_level(self, places: Collection[str], level: str) -> frozenset[str]:
        """Those of `places` that the graph types at `level`."""
        rows = pa.table({PLACE_ROLE: pa.array(sorted(places), pa.string())})
        predicate = {"kind": "place_level", "column": PLACE_ROLE, "level": level}
        [named] = of_members([predicate], rows, types=self._place_types)
        return frozenset(named["values"])

    def _place_types(self, refs: pa.ChunkedArray) -> pa.ChunkedArray:
        return _place_type_cells(refs, self.enrichment, self.deadline, alone=self.types_alone)

    def _totals_left_out(self, evaluation: Evaluation) -> LeftOut | None:
        """The group totals that the steps of `evaluation`, and those of the calculations it reads,
        left out of their sums, `None` where there are none or the rows it counts are not known."""
        parties = left_out_totals(evaluation.steps)
        for again in self.computed_again.values():
            for role, totals in ({} if again is None else again.totals).items():
                parties[role] = parties.get(role, frozenset()) | totals
        amounts = evaluation.amounts
        if not parties or amounts is None or amounts.parts is None:
            return None
        parts = [*amounts.parts, *(part for each in amounts.divisors for part in each.parts)]
        return LeftOut(parties, parts)

    def measured(self, version: InputVersion) -> Measured:
        """What `version` measures: of a calculation, what the input it keeps the measure of does
        (`reader_words.kept_input`), and nothing with a name where it keeps none."""
        stored = self.version(version.version_id)
        if stored.inputs:
            steps = self._definition(stored.dataset_id)["steps"]
            kept = reader_words.kept_input(steps, steps[-1]["as"])
            return (
                Measured() if kept is None else self.measured(self._recorded_inputs(stored)[kept])
            )
        label = None
        if self.groupby_index is not None:
            label = family_name(self._definition(stored.dataset_id), index=self.groupby_index)
        variables = resolved_variables(stored)
        alone = None
        if label is None and len(variables) == 1:
            alone = variables[0].removeprefix("dcid:")
        return Measured(label=label, variable=alone)

    def has_step(
        self,
        definition: Mapping[str, Any],
        versions: Mapping[str, InputVersion],
        *,
        such: Callable[[Mapping[str, Any]], bool],
    ) -> bool:
        """Whether a step of `definition` is `such`, or one of the calculations it is made from."""
        if any(map(such, definition["steps"])):
            return True
        for version in versions.values():
            row = self.version(version.version_id)
            if row.inputs and self.has_step(
                self._definition(row.dataset_id), self._recorded_inputs(row), such=such
            ):
                return True
        return False

    def mixes_years(self, version_id: str) -> bool:
        """Whether the version, or a calculation it is made from, takes several years together or
        chooses between them, so that its rows do not tell every year they come from."""
        row = self.version(version_id)
        return bool(row.inputs) and self.has_step(
            self._definition(row.dataset_id),
            self._recorded_inputs(row),
            such=lambda step: step["op"] == "growth" or _adds_years(step),
        )

    def follows_open(
        self, definition: Mapping[str, Any], versions: Mapping[str, InputVersion]
    ) -> bool:
        """Whether an input that `definition` follows is a calculation whose check a later build may
        settle, and with it the cautions it passes on. One fixed to a version stays as it is."""
        return any(
            isinstance(value, str)
            and AmountsCheck.of(self.version(versions[name].version_id).facts).tries > 0
            for name, value in definition["inputs"].items()
        )

    def is_calculation(self, dataset_id: str) -> bool:
        return bool(self._definition(dataset_id).get("steps"))

    def certain_fault(
        self, version_id: str, wrong_units: bool
    ) -> tuple[str, Mapping[str, Any]] | None:
        """The dataset and the caution of the first version that surely counts amounts twice, or that is a
        calculation of amounts in unlike units or of several years of a ratio (`stored_fault_caution`),
        of `version_id` and those it was computed from, and `None` where none says so. With
        `wrong_units`, a base version whose figures are not in the unit it asks for is one too
        (`stored_amounts_caution`)."""
        version = self.version(version_id)
        if wrong_units and (caution := stored_amounts_caution(version)) is not None:
            return version.dataset_id, {**caution, "params": _WRONG_UNIT}
        for warning in cast("Sequence[Mapping[str, Any]]", version.facts.get("warnings") or ()):
            if "inputs" in warning:
                continue
            if warning["code"] in UNIT_NOT_AS_STATED_CODES and (version.inputs or wrong_units):
                ratios = stored_fault_caution(STORED_FAULTS[_ADDED_RATIOS["cause"]])["detail"]
                params = _ADDED_RATIOS if warning["detail"] == ratios else _WRONG_UNIT
                return version.dataset_id, {**warning, "params": params}
            counted_twice = warning["code"] == AMOUNTS_OVERLAP
            if counted_twice and (warning.get("params") or {}).get("cause"):
                return version.dataset_id, warning
        for each in sorted(set(version.inputs.values())):
            if (found := self.certain_fault(each, wrong_units)) is not None:
                return found
        return None

    def passed_on(
        self,
        definition: Mapping[str, Any],
        *,
        versions: Mapping[str, InputVersion],
        lines: Mapping[str, Lines],
        own: Sequence[Mapping[str, Any]],
        sides: Sides,
        years: Mapping[str, frozenset[int]],
    ) -> list[dict[str, object]]:
        """The cautions of `versions`, the inputs of `definition`, that a version of it states
        beside its `own` (`passed_on.passed_on`). `years` are those it reads of each version."""
        rows = {name: self.version(version.version_id) for name, version in versions.items()}

        def steps_of(name: str) -> Sequence[Mapping[str, Any]]:
            return self._definition(rows[name].dataset_id).get("steps") or ()

        return passed_on(
            definition,
            lines=lines,
            cautions={
                name: [
                    warning
                    for warning in cast("list[dict[str, Any]]", row.facts.get("warnings", ()))
                    if not self._stated_by_own(warning, row.version_id, own=own)
                ]
                for name, row in rows.items()
            },
            own=own,
            steps_of=steps_of,
            sides=sides,
            at_level=self._at_level,
            years={name: years[row.version_id] for name, row in rows.items()},
            several={
                name: self.several_parties.get(row.version_id, frozenset())
                for name, row in rows.items()
            },
        )

    def _stated_by_own(
        self, warning: Mapping[str, Any], version_id: str, *, own: Sequence[Mapping[str, Any]]
    ) -> bool:
        """Whether the check of the calculation itself covered what `warning` of the input
        `version_id` says, so that its `own` cautions alone count."""
        if is_base_year_caution(warning, self.version(version_id)):
            return True
        if warning["code"] == CURRENCY_NOT_YET_SHARED:
            return True
        if warning["code"] == MEASURES_MIXED:
            return self._measures_known(version_id, own=own)
        return lacks_codes(warning) and version_id in self.codes_checked

    def _measures_known(self, version_id: str, *, own: Sequence[Mapping[str, Any]]) -> bool:
        """Whether the measures that a value over the input `version_id` counts are known, so
        that the `own` cautions of the version name those it mixes. Where its bases read one
        measure between them, no value of it mixes two, and where a base is gone and no other
        names a composite, nothing was checked."""
        if not self._may_mix([version_id]):
            return version_id not in self.base_gone
        return version_id not in self.not_read_again and not any(
            each["code"] == MEASURES_MIXED and "spans" not in each["params"] for each in own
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
                RollupNotSummableError,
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
        recorded = Recorded.of(version)
        source = replace(
            self.reading(definition, lines=lines, period=recorded.period),
            compares=True,
            keeps_unstated_totals=recorded.keeps_unstated_totals,
            recorded_years=recorded.years_reported,
            sums_cover_years=recorded.sums_cover_years,
        )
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
                frame=computed.evaluation.frame,
                amounts=computed.evaluation.amounts,
                tree=ComputedTree(computed.evaluation.tree, computed.roots),
                totals=left_out_totals(computed.evaluation.steps),
                cuts=source.cuts,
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
        # The one root of a derived version with a `groupby` anchors a latest period.
        counted_alone = bool(version.inputs) and groupby is not None
        if (
            groupby is None
            # A root with no path words is under a `filter` on `value`, whose rows stay apart, or
            # one the latest period is counted over, which is the total the steps read.
            and (path_words is not None or version.dataset_id not in self.value_filtered)
            and self._reads_total(version)
        ):
            groupby = _TOTAL
            # A step that takes one variable is over every other root of this dataset, and a root
            # under it has path words.
            counted_alone = path_words is None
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
        self.root_versions[frame.content_version] = version.version_id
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

    def _reads_total(self, version: Version) -> bool:
        """Whether a step that takes one statistical variable reads the several of `version` as
        their sum."""
        return version.dataset_id in self.one_variable and self._several_variables(version)

    def _several_variables(self, version: Version) -> bool:
        """Whether `version` has the rows of a base with data for two or more statistical
        variables."""
        base = self._rows_of(version)
        return base is not None and len(self._contributors(base)) > 1

    def _contributors(self, version: Version) -> Mapping[str, None]:
        """The bare statistical variables the records of the base `version` count data for."""
        if version.version_id not in self.contributors:
            trace = (version.manifest or {}).get("trace")
            refs = recorded_contributors(trace) if isinstance(trace, Mapping) else None
            self.contributors[version.version_id] = dict.fromkeys(map(bare_dcid, refs or ()))
        return self.contributors[version.version_id]

    def _rows_of(self, version: Version) -> Version | None:
        """The base whose rows `version` has, each as stored: itself, or the one its `filter` steps
        read. `None` for any other result, and for a `filter` on `value`, whose rows are not those
        of a sum over the variables (`tree.value_filtered_inputs`)."""
        if not version.inputs:
            return version
        if version.version_id not in self.bases:
            self.bases[version.version_id] = self._filtered(version)
        return self.bases[version.version_id]

    def _filtered(self, version: Version) -> Version | None:
        try:
            inputs = self._recorded_inputs(version)
            definition, lines = self.recorded_definition(version, inputs)
        except InputUnreadable:
            return None
        steps = definition["steps"]
        if len(inputs) > 1 or any(
            step["op"] != "filter" or step["where"]["column"] == line_rules.VALUE for step in steps
        ):
            return None
        [name] = inputs
        # A base whose lines keep a code is read summed, under a name of its own.
        if "rendering" in input_root(definition, name, versions=inputs, lines=lines):
            return None
        return self._rows_of(self.version(inputs[name].version_id))

    def _groupby(self, root: ResolvedRoot, version: Version) -> Mapping[str, Any] | None:
        """The `groupby` `root` is read with: the one it was resolved with, else the total of an
        input of several statistical variables a `compare` alone reads. The root's record does not
        state that total: it names the rows a compare gives, and a version is named by them."""
        if stated := root.rendering.get("groupby"):
            return stated
        if version.dataset_id in self.compared and self._several_variables(version):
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
        records bound (`fold_groups`), one a row where they bound none. The types of the places in
        each of its columns that a filter keeps a level of are priced with the read
        (`pricing.PLACE_TYPE_BYTES_PER_ROW`)."""
        version = self.version(str(root.source))
        self.unread[version.version_id] += 1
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
        return self.level_columns.get(version.dataset_id, frozenset())

    def _states_amounts(self, groupby: Mapping[str, Any] | None) -> bool:
        """Whether a run needs what the rows of a root summed by `groupby` add up (`summed`)."""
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
        code is made again of those a filter keeps (`_total`), `0` where none can be. A run with no
        room for them reads without, and then a code missing in any row refuses the total."""
        copied = groupby == _TOTAL and version.dataset_id in self.filtered
        if not copied or not self._may_lack_a_code(version):
            return 0
        return pricing.MEASURE_COPY_BYTES_PER_ROW * rows

    def _may_lack_a_code(self, version: Version) -> bool:
        """Whether a total of `version` can be refused for a code of unknown amount, by the dataset
        its trace says its rows are of (`absent_codes.may_lack_a_code`)."""
        trace = ((self._rows_of(version) or version).manifest or {}).get("trace")
        facets = trace.get("facets") if isinstance(trace, Mapping) else None
        datasets = provenance_refs_of(facets or ())
        return (
            self.groupby_index is None
            or not datasets
            or any(may_lack_a_code(self.groupby_index, dataset) for dataset in datasets)
        )

    def _may_sum_apart(self, version: Version) -> bool:
        """Whether a summed read of `version` may have two measures to keep apart (`_summed`):
        unless its trace names statistical variables of one alone."""
        refs = resolved_variables(self._rows_of(version) or version)
        return (
            self.groupby_index is None or not refs or len(_measures(refs, self.groupby_index)) > 1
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
        v1's stored read bounds them. A version that has the rows of a base (`_rows_of`) has no
        more groups than it. For the rest, only a base version's manifest describes the frame read:
        a derived version names the versions it read (`Version.inputs`, `{}` on every base
        version) and stores no manifest, and every manifest written is a base build's or a v1
        base version's kept as it was (`pin_migration.record_basis` refuses a rendering). `None`
        for any other derived version, without the code index, and for a version recording no profile
        or no traced statistical variables."""
        base = self._rows_of(version)
        manifest = None if base is None else base.manifest
        if self.groupby_index is None or base is None or manifest is None:
            return None
        profile, trace = manifest.get("output_profile"), manifest.get("trace")
        if not isinstance(profile, Mapping) or not isinstance(trace, Mapping):
            return None
        if not isinstance(trace.get("resolved_stat_vars"), list):
            return None
        refs = resolved_variables(base)
        # A line has a row for each of its measures (`_summed`).
        measures = len(_measures(refs, self.groupby_index))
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

    def definition_of(self, dataset_id: str) -> Mapping[str, Any]:
        """The stored definition of `dataset_id`."""
        return self._definition(dataset_id)

    def _definition(self, dataset_id: str) -> Mapping[str, Any]:
        if dataset_id not in self.definitions:
            with self.store.transaction() as tx:
                _, stored = read_stored_definitions(tx, [dataset_id])
            if (found := stored.get(dataset_id)) is None:
                raise InputUnreadable(f"dataset {dataset_id} has no stored definition")
            self.definitions[dataset_id] = json.loads(found.identity_bytes)
        return self.definitions[dataset_id]

    def stored_frame(self, version: Version) -> Frame:
        """The canonical frame `version` stored (`read_version_frame`), less the group totals of
        each party its definition leaves unstated (`unstated_parties`), which `cuts` records.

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
        self.cuts[version.version_id] = TotalsCut(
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
        return frame if groupby is None else self._summed(frame, version, groupby=groupby)

    def _summed(self, frame: Frame, version: Version, *, groupby: Mapping[str, Any]) -> Frame:
        """`frame` of `version` summed by `groupby`, each of its measures apart (`_measures`), so
        that no row adds two. The rows of each are under a variable of their own, and
        `summed_variables` keeps those it stands for, by which `input_refused` knows it."""
        if self.groupby_index is None:
            raise InputUnreadable("a summed root needs the code index")
        summed = []
        for part in self._by_measure(frame, version):
            alone = part.frame is frame
            held = part.frame
            if alone or len(part.variables) > 1 or groupby != _TOTAL:
                name = version.dataset_id
                if not alone:
                    name = f"{name}.{bare_dcid(part.variables[0])}"
                self.summed_variables[name] = part.variables
                if self.checks_codes and not version.inputs:
                    self.code_rows.setdefault(version.version_id, {})[name] = _CodeRows(
                        frame, part.variables, self._coverage(version), part.resolved
                    )
                held = self._summed_as(name, part, version, groupby=groupby)
            else:
                self._check_total(part, version)
            summed.append(held)
            # The next measure's rows are copied once these are dropped.
            del part, held
        if len(summed) == 1:
            return summed[0]
        roles = dict.fromkeys(
            role for part in summed for role in frame_entity_columns(part.columns)
        )
        return _stacked([part.table for part in summed], roles=roles)

    def _total(
        self, frame: Frame, version: Version, *, groupby: Mapping[str, Any], copies: bool
    ) -> tuple[Frame, Mapping[str, Collection[str]]]:
        """`_summed`, which refuses a total that lacks a code only where a step reads it if the run
        has room for `copies` of its rows (`copy_bytes`), and in any row if not, and the variables
        that each name of its rows stands for. A line that every `filter` over `version`
        drops then has a row that states no total: the first of its rows, for a latest period to
        count, under the name of the total it would be in (`_names_beside`)."""
        try:
            return self._summed(frame, version, groupby=groupby), self.summed_variables
        except RollupNotSummableError as missing:
            read = self._rows_read(frame, version, missing) if copies else None
            if read is None:
                raise
        self.total_rows.pop(version.version_id, None)
        kept, dropped = read
        names = self._names_beside(kept, frame, version)
        lines = _lines_with_rows(dropped, groupby["by"], names=names)
        stands_for: dict[str, list[str]] = {}
        for ref, name in names.items():
            stands_for.setdefault(bare_dcid(name), []).append(ref)
        del read, dropped
        if not kept.num_rows:
            return lines, stands_for
        summed = self._summed(kept, version, groupby=groupby)
        roles = dict.fromkeys(
            role for part in (summed, lines) for role in frame_entity_columns(part.columns)
        )
        return _stacked([summed.table, lines.table], roles=roles), stands_for

    def _names_beside(self, kept: Frame, frame: Frame, version: Version) -> dict[str, str]:
        """The name for the rows of each statistical variable of `frame` beside the total of
        `kept`, some of its rows: the one `_summed` gives the total of its measure, or one of its
        own where `kept` has no row of that measure."""
        assert self.groupby_index is not None

        def names(rows: Frame) -> Iterator[tuple[list[str], str]]:
            assert self.groupby_index is not None
            refs = _distinct(rows.table, STAT_VAR_WORD)
            of_each = _measures(refs, self.groupby_index, parts_of=rows)
            for measure in filter(None, of_each):
                name = f"dcid:{version.dataset_id}"
                if len(of_each) > 1:
                    name = f"{name}.{bare_dcid(measure[0])}"
                yield measure, name

        # The total of one variable keeps its name (`render.reshape.reshape_frame`).
        totals = {
            ref: name if len(measure) > 1 else ref
            for measure, name in names(kept)
            for ref in measure
        }
        found: dict[str, str] = {}
        for measure, own in names(frame):
            beside = next((totals[ref] for ref in measure if ref in totals), own)
            found |= {ref: totals.get(ref, beside) for ref in measure}
        return found

    def _check_totals(self, frame: Frame, version: Version, *, copies: bool) -> None:
        """Refuse `frame`, whose every row is its line's total, where one that a step reads lacks a
        code as a sum may (`_check_total`), or any where the run has no room for `copies` of its
        rows."""

        def check(rows: Frame) -> None:
            for part in self._by_measure(rows, version):
                self._check_total(part, version)

        try:
            check(frame)
        except RollupNotSummableError as missing:
            read = self._rows_read(frame, version, missing) if copies else None
            if read is None:
                raise
            self.total_rows.pop(version.version_id, None)
            check(read[0])

    def _rows_read(
        self, frame: Frame, version: Version, missing: RollupNotSummableError
    ) -> tuple[Frame, Frame] | None:
        """The rows of `frame` that a step reads through the `filter` steps over `version`, and those
        that none does, where the sum of all is refused as `missing` a code. `None` where it is
        refused for anything else, or the filters are not known to drop a row."""
        ways = self.filtered.get(version.dataset_id)
        if missing.precondition != _ABSENT or not ways:
            return None
        table = frame.table
        columns = frame.columns
        read = pa.chunked_array([pa.repeat(pa.scalar(False), table.num_rows)])
        for way in ways:
            named = [
                {**each, "column": column_for(each["column"], columns, parameter="predicates")}
                for each in way
            ]
            kept = passes(table, self._of_members(named, frame))
            read = cast("pa.ChunkedArray", pc.or_(read, kept))
        dropped = table.filter(cast("pa.ChunkedArray", pc.invert(read)))
        if not dropped.num_rows:
            return None
        return (
            Frame.from_table(columns=columns, table=table.filter(read)),
            Frame.from_table(columns=columns, table=dropped),
        )

    def _by_measure(self, frame: Frame, version: Version) -> Iterator[_OfAMeasure]:
        """The rows of `frame` of `version` for each measure they are of (`_measures`), with the
        variables its definition resolved to of that measure, which can have no row. The rows are
        `frame` itself where they are of one, and a copy made as each is read where they are not."""
        assert self.groupby_index is not None
        present = _distinct(frame.table, STAT_VAR_WORD)
        absent = set(resolved_variables(self._rows_of(version) or version)).difference(present)
        told = {
            ref: (part, measure)
            for ref, part, measure in _measured(
                absent.union(present), self.groupby_index, parts_of=frame
            )
        }
        measures = _measures(present, self.groupby_index, parts_of=frame)
        for number, refs in enumerate(measures):
            own = [told[ref] for ref in refs]
            # The first has those the index lacks, as `_measures` places them.
            also = [
                ref
                for ref in sorted(absent)
                if told[ref] in own or (told[ref][1] is None and number == 0)
            ]
            rows = frame if len(measures) == 1 else _rows_of(frame, refs)
            yield _OfAMeasure(rows, tuple(refs), (*refs, *also))
            del rows

    def _check_total(self, part: _OfAMeasure, version: Version) -> None:
        """Check `part`, whose every row is the total of its line and may lack a code as a sum may
        (`absent_codes.check_added_codes`). Where its codes are not declared to add up, no code it
        lacks refuses it, so its rows are kept in `total_rows` until the steps tell which they
        read."""
        assert self.groupby_index is not None
        added = differing_systems(part.resolved, self.groupby_index)
        coverage = self._coverage(version)
        if not added <= summable_axes(self.groupby_index.declarations):
            self.total_rows.setdefault(version.version_id, {})[part.variables] = _CodeRows(
                part.frame, part.variables, coverage, part.resolved
            )
            return
        check_added_codes(
            part.frame,
            [SummedCodes(added=added)],
            code_index=self.groupby_index,
            coverage=coverage,
            resolved=part.resolved,
        )

    def rules(self) -> StoredVersions:
        """The rules of every step over these versions (`policy.Rules`)."""
        return self

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        """The refusal of a step that puts the rows of `frame`, which `tree` computed, under one key
        though they are of two measures, which names both, `None` where they are of one. The name of
        a result says nothing of what it measures, so its steps do (`result_measures`)."""
        named = _distinct(frame.table, STAT_VAR_WORD)
        if len(named) < 2 or self.groupby_index is None:
            return None
        reason = "its variables are of two measures"
        node = computed_node(tree, lambda content: self.root_versions.get(content, content))
        found: dict[Measure, None] = {}
        for name in map(bare_dcid, named):
            held = measures(node, name, of_version=self._measures_of)
            found |= dict.fromkeys(
                held or [NotKnown() if _names_a_result(name) else Stated((name,))]
            )
        stated = [each.variables for each in found if isinstance(each, Stated)]
        if differ := _two_measures(stated, self.groupby_index, parts_of=frame):
            refusal = Refusal.stat_var_unresolved(
                reason=reason, distinct_stat_vars=differ["variables"]
            )
            return replace(refusal, fix={**refusal.fix, "two_measures": differ})
        if len(stated) == len(found) or alike(frozenset(found), one=self._of_one_measure):
            return None
        return Refusal.stat_var_unresolved(reason=reason, distinct_stat_vars=[*named])

    def zero_years(self, tree: Mapping[str, Any]) -> ZeroYears | None:
        """The years without a row that a step over years of the frame `tree` computed counts as zero
        (`absent_years`)."""
        if self.groupby_index is None or self.coverage is None:
            return None

        def stored(version_id: str) -> ComputedTree | None:
            again = self.computed_again.get(version_id)
            return None if again is None else again.tree

        def without(version_id: str) -> tuple[str, ...]:
            again = [each.cuts for each in self.computed_again.values() if each is not None]
            return tuple(
                period
                for cuts in (self.cuts, *again)
                if version_id in cuts
                for period in cuts[version_id].periods
            )

        read = base_read(
            None,
            tree,
            version_of=lambda content: self.version(self.root_versions.get(content, content)),
            stored=stored,
            without=without,
        )
        if read is None:
            return None
        version = read.version
        warnings = cast("Sequence[Mapping[str, Any]]", version.facts.get("warnings") or ())
        if any(warning["code"] in CONVERSION_GAP_CODES for warning in warnings):
            return None
        recorded = (
            None if self.recorded_years is None else self.recorded_years.get(version.version_id)
        )
        if self.recorded_years is not None and recorded is None:
            return None
        index, refs = self.groupby_index, resolved_variables(version)
        variables = reported_with(refs, index)
        if not variables:
            return None
        coverage = self.coverage
        found = self.years_reported.setdefault(version.version_id, {})

        def reported(donors: frozenset[str]) -> frozenset[int]:
            key = " ".join(sorted(donors))
            if key not in found:
                found[key] = (
                    [list(run) for run in recorded.get(key, ())]
                    if recorded is not None
                    else runs(
                        coverage().years_held(
                            variables=variables, bound={"donor": donors} if donors else {}
                        )
                        & coverage().years_held(variables=list(map(bare_dcid, refs)))
                    )
                )
            return years_in(found[key])

        to = cast("Mapping[str, Any]", version.facts.get("coverage") or {}).get("to")

        under_codes = with_codes(refs, index)

        def in_use(codes: Codes) -> frozenset[int] | None:
            if (under := under_codes(codes)) is None:
                return None
            held, key = under
            if key not in found:
                found[key] = (
                    [list(run) for run in recorded.get(key, ())]
                    if recorded is not None
                    else runs(coverage().years_held(variables=held))
                )
            return years_in(found[key])

        @functools.cache
        def spans() -> dict[str, tuple[int, int]]:
            held = coverage().grouped(by=("recipient",), variables=publisher_variables(refs, index))
            return {
                row["recipient"]: (row[FIRST_YEAR_COLUMN], row[LAST_YEAR_COLUMN])
                for row in held.to_pylist()
            }

        def received(recipients: frozenset[str]) -> tuple[int, int] | None:
            for each in recipients:
                if (key := RECEIVED + each) not in found:
                    span = spans().get(each, ()) if recorded is None else ()
                    held = [span] if span else (recorded or {}).get(key, ())
                    found[key] = [list(run) for run in held]
            years = [found[RECEIVED + each] for each in recipients]
            if not years or not all(years):
                return None
            return min(run[0][0] for run in years), max(run[-1][1] for run in years)

        years = counted_years(
            read,
            self._definition(version.dataset_id),
            reported=functools.cache(reported),
            in_use=functools.cache(in_use),
            received=functools.cache(received),
            newest=None if version.release == self.release else int(to or 0),
        )
        return None if years is None else replace(years, in_sums=self.sums_cover_years)

    def is_ratio(self, unit: UnitCell) -> bool:
        """Whether the values in `unit` are ratios (`additivity.is_ratio`), which a step may not add
        over years. False for all in a stored version given again (`units_as_stated`)."""
        return not self.units_as_stated and is_ratio(unit)

    def compared_unit(self, unit: UnitCell | None, tree: Mapping[str, Any]) -> ComparedUnit:
        """`unit`, a cell of the frame `tree` computed, as a step compares it with its other side's
        (`compared_units`), by the prices the native units of the inputs under it are at."""
        if self.units_as_stated:
            return ComparedUnit(key=unit)
        return compared_unit(unit, native=self._prices_under(tree))

    def quotient_prices(self, frame: Frame, tree: Mapping[str, Any]) -> PriceBasis | None:
        """The prices of the native units that the quotients in `frame`, which `tree` computed,
        divide. `None` where it has no quotient of a native unit with another unit, or their prices
        are several or not known."""
        column = frame.table.column(UNIT_COLUMN)
        if not any(
            isinstance(unit, ComposedUnit)
            and any(isinstance(side, str) for side in (unit.numerator, unit.denominator))
            and not isinstance(unit.numerator, StatVarPart)
            and not isinstance(unit.denominator, StatVarPart)
            for unit in unit_cells(column, unit_codes(column))
        ):
            return None
        return self._prices_under(tree).one

    def amounts_basis(
        self,
        version_ids: Iterable[str],
        *,
        keeps_amounts: bool,
        written: Mapping[str, SeriesAmount] = MappingProxyType({}),
    ) -> Callable[[object], NativeBasis | None]:
        """What the native units of the rows computed from `version_ids` are at, by `stat_var`
        (`NativePrices.basis_of`), as `price_basis.version_prices` reads it of the version. A value
        with no unit is an amount only where every step `keeps_amounts`. `written` is what the
        variables that calculations wrote are amounts in (`amounts_written`)."""
        prices = NativePrices()
        for version_id in version_ids:
            prices |= self._native_prices(version_id)
        prices = with_written(prices, written)
        return (prices if keeps_amounts else replace(prices, unnamed=False)).basis_of

    def amounts_written(self, tree: Mapping[str, Any]) -> dict[str, SeriesAmount]:
        """What each variable that the steps of `tree` and the calculations it reads wrote is an
        amount in, by id. One computed from amounts of several kinds, or of a kind not known, has
        none."""
        found: dict[str, SeriesAmount] = {}
        pending = [tree]
        while pending:
            node = pending.pop()
            if "root" in node:
                content = node["frame"]["content_version"]
                version = self.version(self.root_versions.get(content, content))
                if not version.inputs:
                    continue
                found |= self._amounts_in(version)
                ref = version.dataset_id
            else:
                pending.extend(node["inputs"].values())
                ref = bare_dcid(node["frame"]["spec_id"])
            if (amount := self._prices_under(node).declared) is not None:
                found[ref] = amount
        return found

    def _amounts_in(self, version: Version) -> dict[str, SeriesAmount]:
        """What the variables that calculations wrote in the stored derived `version` are amounts
        in, by id: as its build recorded them, or, for a version stored without this record, from
        its definition's steps and the step it records for each id (`written_by`). The id of a
        version that records neither has none."""
        if WRITTEN_AMOUNTS in version.facts:
            return written_amounts(version)
        steps = {step["as"]: step for step in self._definition(version.dataset_id)["steps"]}

        def prices(name: str) -> NativePrices:
            if name not in steps:
                return self._native_prices(version.inputs[name])
            step = steps[name]
            under = NativePrices()
            for side in ("input", "of"):
                if side in step:
                    under |= prices(step[side])
            # The per cent of a share is no native unit.
            return replace(under, in_percent=False) if verb_of(step) == "share_of" else under

        found: dict[str, SeriesAmount] = {}
        for version_id in version.inputs.values():
            read = self.version(version_id)
            if read.inputs:
                found |= self._amounts_in(read)
        stored = cast("Mapping[str, str]", version.facts.get(WRITTEN_BY) or {})
        for ref, name in stored.items():
            if (amount := prices(name).declared) is not None:
                found[bare_dcid(ref)] = amount
        return found

    def _prices_under(self, tree: Mapping[str, Any]) -> NativePrices:
        """What is known of the native units of every input that `tree` reads (`_native_prices`)."""
        prices = NativePrices()
        shared = False
        pending = [tree]
        while pending:
            node = pending.pop()
            shared |= "root" not in node and node["op_spec"]["verb"] == "share_of"
            if "root" in node:
                content = node["frame"]["content_version"]
                prices |= self._native_prices(self.root_versions.get(content, content))
            else:
                pending.extend(node["inputs"].values())
        # The per cent of a share is no native unit.
        return replace(prices, in_percent=False) if shared else prices

    def _native_prices(self, version_id: str) -> NativePrices:
        """What is known of the native units of money under `version_id` (`native_prices`): those
        of its own statistical variables, or of every base it was computed from. A version's inputs
        have rows for as long as it has one: a definition is not deleted while a stored derived one
        names it (`v2_versions.delete_definition`)."""
        if version_id not in self.native_prices:
            under = versions_under(
                [version_id], read=lambda ids: {each: self.version(each) for each in ids}
            )
            prices = prices_of(under.values(), self.groupby_index)
            computed = {each.dataset_id for each in under.values() if each and each.inputs}
            if prices.in_percent and any(
                verb_of(step) == "share_of"
                for dataset in computed
                for step in self._definition(dataset)["steps"]
            ):
                prices = replace(prices, in_percent=False)
            self.native_prices[version_id] = prices
        return self.native_prices[version_id]

    def _measures_of(self, version_id: str, name: str | None) -> frozenset[Measure]:
        """What the rows of `version_id` under the variable `name`, or all its rows, measure
        (`result_measures.measures`)."""
        key = version_id, name
        if key not in self.result_measures:
            try:
                self.result_measures[key] = self._measures_read(self.version(version_id), name)
            except InputUnreadable:
                told = name is None or _names_a_result(name)
                self.result_measures[key] = frozenset({NotKnown()} if told else ())
        return self.result_measures[key]

    def _measures_read(self, version: Version, name: str | None) -> frozenset[Measure]:
        assert self.groupby_index is not None
        base = self._rows_of(version)
        if name is not None and name.partition(".")[0] == version.dataset_id:
            # The rows a step reads summed.
            if name in self.summed_variables:
                return frozenset({Stated(tuple(map(bare_dcid, self.summed_variables[name])))})
            refs = {} if base is None else self._contributors(base)
            _, _, variable = name.partition(".")
            of = [each for each in _measures(refs, self.groupby_index) if variable in each]
            return frozenset(
                {Stated(tuple(of[0] if variable and of else refs)) if refs else NotKnown()}
            )
        if base is None:
            steps = self._definition(version.dataset_id)["steps"]
            node = stored_node(steps, version.inputs)
            return measures(node, name, of_version=self._measures_of)
        refs = self._contributors(base)
        if name is not None:
            return frozenset({Stated((name,))} if name in refs else ())
        if not refs:
            return frozenset({NotKnown()})
        return frozenset(Stated(tuple(each)) for each in _measures(refs, self.groupby_index))

    def _of_one_measure(self, stated: Sequence[Stated]) -> bool:
        """Whether the variables of `stated` are of one measure, which the index states of each."""
        assert self.groupby_index is not None
        refs = {ref for each in stated for ref in each.variables}
        return len(refs) == 1 or (
            all(self.groupby_index.statvar_by_dcid(ref) is not None for ref in refs)
            and len(_measures(refs, self.groupby_index)) == 1
        )

    def _summed_as(
        self, name: str, part: _OfAMeasure, version: Version, *, groupby: Mapping[str, Any]
    ) -> Frame:
        """The rows of `part` of `version` summed by `groupby` under the variable `name`. Where
        their codes are not declared to add up and `groupby` is `_TOTAL`, they are as stored, and
        the step that reads them refuses them, as v1 reads such a root."""
        assert self.groupby_index is not None
        frame, resolved = part.frame, part.resolved
        coverage = self._coverage(version)
        try:
            collapse = _grouped(
                frame,
                groupby=groupby,
                code_index=_keeping_apart(self.groupby_index, groupby.get("by", ())),
                subject_id=name,
                coverage=coverage,
                resolved=resolved,
            )
        except RollupNotSummableError as refused:
            if unknown := _unindexed(frame, self.groupby_index):
                raise DefinitionNotBuildable(
                    f"The code index has no codes for {len(unknown)} of the statistical variables "
                    f"of {version.dataset_id}, so they cannot be added to the others: "
                    f"{', '.join(unknown[:_NAMED_VARIABLES])}. Bind the slots of that dataset to "
                    "codes that leave them out, or try again after the next release of the index."
                ) from refused
            # A code of unknown amount leaves the total short, which no step's own words say.
            if groupby != _TOTAL or refused.precondition == _ABSENT:
                raise
            if codes := _unsummable_codes(frame, self.groupby_index):
                self.unsummed[version.dataset_id] = {"column": codes}
            return frame
        if collapse.reporters_summed:
            self.adds_reporters.add(version.version_id)
        return collapse.frame

    def summed_whole(self) -> dict[str, tuple[str, ...]]:
        """The variables with data that each dataset read as one total adds, by its id. A dataset
        read as a total of each of its measures, or whose rows do not add up, has none."""
        return {
            dataset_id: held
            for dataset_id in {version.dataset_id for version in self.versions.values()}
            if dataset_id in self.summed_variables and dataset_id not in self.unsummed
            for held in [self._with_data(dataset_id)]
            if len(held) > 1
        }

    def _with_data(self, dataset_id: str) -> tuple[str, ...]:
        """The variables of `summed_variables` under `dataset_id` that a version of it read has
        data for, or all of them where no version says which do."""
        counted = {
            variable
            for version in list(self.versions.values())
            if version.dataset_id == dataset_id and (base := self._rows_of(version)) is not None
            for variable in self._contributors(base)
        }
        variables = tuple(map(bare_dcid, self.summed_variables[dataset_id]))
        return tuple(each for each in variables if each in counted) or variables

    @contextmanager
    def explains(self, measured: Mapping[str, Measured] | None = None) -> Generator[None]:
        """Add to a refusal of rows of several variables why each dataset's do not add up, as
        `unsummed` of its `fix`, and to one of sides that lack years what each input measures
        (`measured`), as `measures`. `step_refusals` words both."""
        try:
            yield
        except AnalysisRefused as refused:
            several = {RefusalCode.STAT_VAR_UNRESOLVED, RefusalCode.ROLE_AMBIGUOUS}
            if self.unsummed and refused.code in several:
                fix = {**refused.refusal.fix, "unsummed": self.unsummed}
                refused.refusal = replace(refused.refusal, fix=fix)
            if measured and "years_missing" in refused.refusal.fix:
                measures = {name: asdict(found) for name, found in measured.items()}
                fix = {**refused.refusal.fix, "measures": measures}
                refused.refusal = replace(refused.refusal, fix=fix)
            raise

    def _coverage(self, version: Version) -> MemberCoverage | None:
        """What the release holds of the codes the definition of `version` selects, or of the base
        it has the rows of (`_rows_of`)."""
        base = self._rows_of(version)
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
        frame = self.kept.pop(at, None)
        if frame is None:
            frame = self.stored_frame(version)
            if version.inputs:
                self.several_parties[at] = frozenset(
                    line_rules.party_word(role)
                    for role in frame_entity_columns(frame.columns)
                    if pc.count_distinct(frame.table.column(role)).as_py() > 1
                )
        self.unread[at] -= 1
        if self.unread[at] > 0:
            self.kept[at] = frame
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
            names = dict.fromkeys(_distinct(stored.table, STAT_VAR_WORD), name)
            frame = _lines_with_rows(stored, groupby["by"], names=names)
        elif not stated and _one_row_a_line(stored):
            if self.groupby_index is not None:
                self._check_totals(stored, version, copies=copies)
            frame = stored
        else:
            frame, stands_for = self._total(stored, version, groupby=groupby, copies=copies)
            if self._states_amounts(groupby):
                self.summed[root.frame.content_version] = summed_amounts(
                    frame,
                    stored,
                    groupby=groupby,
                    code_index=self.groupby_index,
                    apart=stands_for,
                )
        columns = {name for name, _ in _PARTY_COLUMNS} if self.ops & _PARTY_OPS else set()
        if self.ops & _LEVEL_OPS:
            columns.add(type_column(PLACE_ROLE))
        filtered = {
            type_column(role)
            for role in frame_entity_columns(frame.columns)
            if role in TYPED_ROLES and line_rules.party_word(role) in self._level_columns(version)
        }
        return self._described(frame, columns | filtered, of_one=filtered)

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
        self, frame: Frame, columns: Collection[str], *, of_one: Collection[str]
    ) -> Frame:
        if self.groupby_index is None or not columns:
            return frame
        return _step_frame(
            frame,
            columns=columns,
            of_one=of_one,
            code_index=self.groupby_index,
            enrichment=self.enrichment,
            deadline=self.deadline,
            temporary=self.temporary_fields,
            alone=self.types_alone,
        )

    def recipe(self, **_: object) -> None:
        return None


def _step_frame(
    frame: Frame,
    *,
    columns: Collection[str],
    of_one: Collection[str] = (),
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    temporary: dict[str, bool],
    alone: dict[str, str],
) -> Frame:
    """`frame` with the enrichment `columns` the engine reads: a party column (`_PARTY_COLUMNS`)
    by dataset and year for each flow role with several parties, and the graph types of each role
    with several places. The type columns `of_one` names are given for a role of one place too, as a
    `filter` on its level reads that one, and a place with no type there is asked for alone
    (`_place_type_cells`, with `alone`)."""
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
        elif name in of_one or pc.count_distinct(table[role]).as_py() > 1:
            extra[name] = _place_type_cells(
                table[role], enrichment, deadline, alone=alone if name in of_one else None
            )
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
    places: pa.ChunkedArray,
    enrichment: EnrichmentLookup,
    deadline: float | None,
    *,
    alone: dict[str, str] | None,
) -> pa.ChunkedArray:
    """Look up each distinct place in bounded batches and expand the types to the rows. A place that
    comes back with no type is asked for its types alone once more, and `alone` keeps the answer for
    the run, since a filter on a level leaves such a place out. `None` asks no second time."""
    refs = pc.unique(places)
    batches: list[pa.Array] = []
    for start in range(0, len(refs), ENRICHMENT_SLICE_ROWS):
        batch = cast("list[str]", refs.slice(start, ENRICHMENT_SLICE_ROWS).to_pylist())
        fields = read_entity_fields(enrichment, batch, deadline=deadline)
        types = {ref: fields.get(ref, {}).get("type") for ref in batch}
        untyped = [ref for ref, found in types.items() if not found]
        if untyped and alone is not None:
            if unasked := [ref for ref in untyped if ref not in alone]:
                again = read_place_types(enrichment, unasked, deadline=deadline)
                alone.update({ref: again.get(ref, "") for ref in unasked})
            types |= {ref: alone[ref] for ref in untyped}
        batches.append(pa.array([types[ref] or UNTYPED for ref in batch]))
    return pa.chunked_array(batches, type=pa.string()).take(pc.index_in(places, value_set=refs))


def _keeping_apart(index: CodeIndex, by: Collection[str]) -> CodeIndex:
    """`index` for a read that keeps the code systems among `by` apart. v1 refuses to group by a
    system it does not declare summable, though the read adds none of the codes it keeps apart, so
    each of `by` is declared summable here. Every other system keeps its declaration."""
    kept = {
        name: replace(index.declarations[name], summable=True)
        for name in by
        if name in index.declarations and not index.declarations[name].summable
    }
    if not kept:
        return index
    reading = copy.copy(index)
    reading.declarations = {**index.declarations, **kept}
    return reading


def _measures(
    refs: Iterable[str], index: CodeIndex, *, parts_of: Frame | None = None
) -> list[list[str]]:
    """The statistical variables `refs` that may be added, a list for each measure. The parts of a
    composite that `parts_of` has rows of are of unlike measures by its declaration and serve cells
    of their own, so the first measure of each is in the first list, and so on."""
    found: dict[object, list[dict[str, str | None]]] = {}
    lists: list[list[str]] = [[]]
    for ref, part, measure in _measured(refs, index, parts_of=parts_of):
        held = found.setdefault(part, [])
        if measure is None:
            # The sum refuses it, and `_summed_as` names it.
            lists[0].append(ref)
            continue
        if measure not in held:
            held.append(measure)
        number = held.index(measure)
        lists += [[] for _ in range(number + 1 - len(lists))]
        lists[number].append(ref)
    return lists


def _two_measures(
    stands_for: Iterable[Iterable[str]], index: CodeIndex, *, parts_of: Frame
) -> dict[str, Any] | None:
    """The first `property` that the statistical variables of two names of `parts_of` differ in
    beside their codes, with the two `variables` and the `values` they state of it, `None` for one
    that states none. Two such, as gross and net, are two measures, which no sum may add.
    `stands_for` gives the variables of each name, which a sum has added already. Each part of a
    composite is held to this apart."""
    first: dict[object, _Measured] = {}
    for refs in stands_for:
        held: dict[object, _Measured] = {}
        for ref, part, measure in _measured(refs, index, parts_of=parts_of):
            if measure is not None:
                held.setdefault(part, []).append((ref, measure))
        for part, mine in held.items():
            if found := _unlike(first.setdefault(part, mine), mine):
                return found
    return None


type _Measured = list[tuple[str, dict[str, str | None]]]


def _unlike(ones: _Measured, others: _Measured) -> dict[str, Any] | None:
    """What `_two_measures` states of `ones` and `others`, `None` where they have the same
    measures."""
    for mine, theirs, swapped in ((others, ones, False), (ones, others, True)):
        for ref, measure in mine:
            if any(measure == other for _, other in theirs):
                continue
            other, held = theirs[0]
            pair = [(other, held), (ref, measure)]
            (one, its), (two, twos) = reversed(pair) if swapped else pair
            key = next(key for key in {**its, **twos} if its.get(key) != twos.get(key))
            return {
                "property": key,
                "variables": [bare_dcid(one), bare_dcid(two)],
                "values": [its.get(key), twos.get(key)],
            }
    return None


# What the name of a result starts with, where the name of a statistical variable does not: that of
# a dataset, of a step, and of a stored step (`output_digest.minted_variable_names`).
_RESULTS = ("spec_", "ops_", "mv_")


def _names_a_result(ref: str) -> bool:
    return bare_dcid(ref).startswith(_RESULTS)


def _measured(
    refs: Iterable[str], index: CodeIndex, *, parts_of: Frame | None
) -> Iterator[tuple[str, object, dict[str, str | None] | None]]:
    """Each of the statistical variables `refs` in order, the part it serves of a composite that
    `parts_of` has rows of, and what it measures beside its codes, `None` for one `index` has no row
    for."""
    provenances = () if parts_of is None else _distinct(parts_of.table, PROVENANCE_COLUMN)
    composites = [each for each in COMPOSITES if each.provenance in provenances]
    codes = index.declarations.keys()
    for ref in sorted(refs):
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is None:
            yield ref, None, None
            continue
        stated = {key: code for key, code in row.constraint_properties.items() if key not in codes}
        yield (
            ref,
            tuple(component_of(composite, row) for composite in composites),
            {
                "population_type": row.population_type,
                "measured_property": row.measured_property,
                "stat_type": row.stat_type,
                "measurement_qualifier": row.measurement_qualifier,
                "measurement_denominator": row.measurement_denominator,
                **stated,
            },
        )


def _rows_of(frame: Frame, refs: Collection[str]) -> Frame:
    """The rows of `frame` under the statistical variables `refs`."""
    named = frame.table.column(STAT_VAR_WORD).cast(pa.string())
    table = frame.table.filter(pc.is_in(named, value_set=pa.array(refs, pa.string())))
    return Frame.from_table(columns=frame.columns, table=table)


def _stacked(tables: Sequence[pa.Table], *, roles: Collection[str]) -> Frame:
    """One frame of the rows of `tables`, a column that one lacks null in its rows."""
    table = pa.concat_tables(
        [table.drop([STATUS_COLUMN]) for table in tables], promote_options="permissive"
    )
    return build_frame_from_arrow(table, role_keys=list(roles))


def _unsummable_codes(frame: Frame, index: CodeIndex) -> str | None:
    """The first code column whose codes are not declared to add up that the statistical variables of `frame` state
    several codes of."""
    stated: dict[str, set[str]] = {}
    for ref in _distinct(frame.table, STAT_VAR_WORD):
        if (row := index.statvar_by_dcid(bare_dcid(ref))) is not None:
            for column, code in row.constraint_properties.items():
                stated.setdefault(column, set()).add(code)
    return next(
        (
            column
            for column in sorted(stated.keys() & index.declarations.keys())
            if len(stated[column]) > 1 and not index.declarations[column].summable
        ),
        None,
    )


def _lines_with_rows(frame: Frame, by: Collection[str], *, names: Mapping[str, str]) -> Frame:
    """One row of `frame` for each line and period, with no code column outside `by` and under the
    name that `names` gives its statistical variable. A latest period is counted over the lines
    that have a row in it, so the value of a row is the first of those it stands for."""
    dropped = {
        column
        for column in frame.columns
        if column.startswith(KEPT_AXIS_PREFIX) and column.removeprefix(KEPT_AXIS_PREFIX) not in by
    }
    table = frame.table.drop([STATUS_COLUMN, *dropped])
    refs = table.column(STAT_VAR_WORD).cast(pa.string()).combine_chunks().dictionary_encode()
    stated = cast("list[str]", refs.dictionary.to_pylist())
    label = pa.array([names[ref] for ref in stated], pa.string())
    label = label.take(refs.indices)
    table = table.set_column(table.column_names.index(STAT_VAR_WORD), STAT_VAR_WORD, label)
    beside = {VALUE_COLUMN, REPORTING_ORGANISATION_COLUMN}
    groups = group_rows(table, [name for name in table.column_names if name not in beside])
    rows = groups.indices.take(pa.array(groups.offsets[:-1], type=pa.int64()))
    roles = [role for role in frame_entity_columns(frame.columns) if role not in dropped]
    return build_frame_from_arrow(table.take(rows), role_keys=roles)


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
        As `_grouped`.
    """
    return _grouped(
        frame, groupby=groupby, code_index=code_index, subject_id=subject_id, coverage=None
    ).frame


def _grouped(
    frame: Frame,
    *,
    groupby: Mapping[str, Any],
    code_index: CodeIndex,
    subject_id: str,
    coverage: MemberCoverage | None,
    resolved: Collection[str] = (),
) -> GroupbyCollapseRendering:
    """The collapse behind `grouped_frame`, which reads a code with no row of a reporting
    organisation as zero only in the years `coverage` has data of it. `resolved` names the
    statistical variables the definition resolved to, with rows in `frame` or none.

    Raises:
        DefinitionNotBuildable: The sum leaves the frame as it was, so nothing was summed.
        As `reshape_frame`, `rollup_not_summable` among them.
    """
    table = frame.table
    columns = tuple(table.column_names)
    result = reshape_frame(
        frame_rows(columns, table),
        options=MintOptions(groupby=GroupbyOptions.model_validate(dict(groupby))),
        entity_columns=entity_roles(frame_entity_columns(columns)),
        reads=RenderReads(enrichment=None, parties={}, known={}, deadline=None),
        pivot_max_output_cells=0,
        code_index=code_index,
        resolved_stat_var_refs=sorted({*_distinct(table, STAT_VAR_WORD), *resolved}),
        provenance_refs=_distinct(table, "provenance"),
        subject_id=subject_id,
        # Slices are summed in Arrow, on which a summed read is priced (`pricing.grouped_read_bytes`).
        frame_chunks=reslice_chunks((frame,)),
        member_coverage=coverage,
    )
    if result.collapse is None:
        raise DefinitionNotBuildable(f"The sum {dict(groupby)} of {subject_id} sums nothing.")
    return result.collapse


# The column of the variable a sum gives each row it adds, beside the row's own (`summed_amounts`).
_SUMMED_AS = "summed_as"


def summed_amounts(
    summed: Frame,
    stored: Frame,
    *,
    groupby: Mapping[str, Any],
    code_index: CodeIndex | None,
    apart: Mapping[str, Collection[str]],
) -> Amounts:
    """What each row of `summed`, the `grouped_frame` of `stored`, adds up: the rows of `stored`
    with its codes, each under its own statistical variable. The summed rows are under a variable
    named for the dataset, so the same data in two datasets compares equal by these alone. `apart`
    gives the variables that each name of a measure summed apart stands for."""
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
    names = _distinct(summed.table, STAT_VAR_WORD)
    if len(names) < 2:
        return summed_from(summed, stored, coded=table)
    named = {ref: name for name in names for ref in apart.get(bare_dcid(name), ())}
    refs = table.column(STAT_VAR_WORD).cast(pa.string()).combine_chunks().dictionary_encode()
    labels = [named.get(ref, ref) for ref in refs.dictionary.to_pylist()]
    label = pa.array(labels, pa.string()).take(refs.indices)
    table = table.append_column(_SUMMED_AS, label)
    return summed_from(summed, stored, coded=table, named=_SUMMED_AS)


def _distinct(table: Any, column: str) -> tuple[str, ...]:
    if column not in table.column_names:
        return ()
    return tuple(sorted(filter(None, pc.unique(table.column(column)).to_pylist())))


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
    stored_fault: AnalysisRefused | None = None,
) -> Publication:
    """Build the version of `job.dataset`, whose canonical derived definition is `definition`,
    over the input `versions`, and publish it, as the module docstring describes, replacing
    the files of a row that lost one (`keeping.lost_files`). With `stored_fault`, the refusal of a step
    that `STORED_FAULTS` names, give the stored version that `recorded` is of again with its units
    compared by their cells alone and its years of ratios added, and with a warning of what is wrong with it.

    Raises:
        AnalysisRefused: `stored_fault`, where the build gives another version.
        DefinitionNotBuildable: A summed root sums nothing.
        GraphReadError: The graph failed the check of what the values count twice, or the labels.
        InputUnreadable: An input version cannot be read.
        SharedAmountsRefused: A step surely counts the same amounts twice, and the version is not
            the stored one that `recorded` is of.
        As `compute_analysis` and the publication.
    """
    release = current_release()
    read_at = began_reading_at(services.store, job)
    with services.store.transaction() as tx:
        lines = input_lines(tx, definition, code_index=deps.code_index, versions=versions)
    source = StoredVersions(
        store=services.store,
        reads=services.reads,
        enrichment=deps.enrichment,
        groupby_index=deps.code_index,
        deadline=deps.deadline,
        keeps_unstated_totals=recorded.keeps_unstated_totals,
        recorded_years=recorded.years_reported,
        sums_cover_years=recorded.sums_cover_years,
        release=release.release_id,
        coverage=deps.coverage.current,
        checks_codes=_checks_amounts(definition["steps"]),
        units_as_stated=stored_fault is not None,
    ).reading(definition, lines=lines, period=recorded.period)
    source.read_inputs_again(
        definition, versions, permit=derived_permit(deps), ledger=deps.materialise_ledger
    )
    growth_from = dict(recorded.growth_from)
    for step_name, input_name in growth_inputs(definition):
        if step_name not in growth_from:
            with source.explains():
                growth_from[step_name] = _start(
                    definition, input_name, versions=versions, lines=lines, source=source, deps=deps
                )
    request = derived_request(
        definition,
        versions=versions,
        lines=lines,
        growth_from=growth_from,
        period=recorded.period,
        counts_pairs=True,
    )
    inputs = {name: version.version_id for name, version in sorted(versions.items())}
    input_ids = sorted(set(inputs.values()))
    observation = release_observation(release, read_at=read_at)
    # Hashed by the inputs' definitions and facts, which `staleness` reads as well, so a dataset it
    # finds computed over every row gets another version.
    without_totals = any(
        source.unstated_parties(source.version(version_id)) for version_id in input_ids
    )
    build = takedown_causes.Build(read_at=read_at, knows_source=True)

    measured = {name: source.measured(version) for name, version in versions.items()}

    def series_refs(evaluation: Evaluation) -> list[str]:
        """What the sentences about the series of `evaluation` name, but for the summed roots."""
        refs = {
            variable
            for ref in named_refs(series_faults(evaluation))
            for variable in source.summed_variables.get(bare_dcid(ref), (ref,))
        }
        refs.update(found.variable for found in measured.values() if found.variable)
        return sorted(map(bare_dcid, refs))

    def series_words(sides: Sides, fields: Mapping[str, Mapping[str, str]]) -> SeriesWords:
        held = {
            name: source.variables_under(version.version_id) for name, version in versions.items()
        }
        return SeriesWords(
            definition=definition,
            sides=sides,
            held=held,
            stands_for=source.summed_variables,
            names={ref: label for ref, read in fields.items() if (label := read.get("label"))},
            codes=deps.code_index,
        )

    def refuse_faulty_inputs() -> None:
        """Refuse an input whose own steps, or those under it, surely count amounts twice, as one
        stored before a build refused them does. The first version of `job.dataset` is refused an
        input in a wrong unit too, and a calculation that has a version goes on with its caution."""
        with services.store.transaction() as tx:
            first = not v2_versions.has_version(tx, job.dataset)
        for name, version in sorted(versions.items()):
            if (found := source.certain_fault(version.version_id, first)) is not None:
                dataset_id, caution = found
                measure = dataset_measure(
                    dataset_id, definition_of=source.definition_of, index=deps.code_index
                )
                raise faulty_input(
                    caution,
                    dataset_id=dataset_id,
                    input_name=name,
                    measure=measure,
                    calculated=source.is_calculation(dataset_id),
                )

    def refuse_certain_faults(evaluation: Evaluation, version_id: str | None) -> None:
        """Refuse a certain fault of the inputs or of `evaluation`, whose version is `version_id`,
        but for one that a rebuild gives again."""
        if version_id == recorded.version_id is not None:
            return
        refuse_faulty_inputs()
        faults = certain_faults(evaluation)
        if not faults:
            return
        fields = read_build_fields(deps.enrichment, series_refs(evaluation), deadline=deps.deadline)
        sides = Sides(definition["steps"], measure_names(measured, fields=fields))
        raise refused(faults, evaluation=evaluation, words=series_words(sides, fields))

    def described(
        computed: Computed,
        frame: Frame,
        *,
        naming: v2_versions.Naming,
        continuing: Sequence[ContinuedSeries],
    ) -> StoredDescription | None:
        """How the version was made (`description`), `None` where that cannot be told, which is
        logged: a version is served without it."""
        reads = DescriptionReads(
            datasets=services.store,
            code_index=deps.code_index,
            enrichment=deps.enrichment,
            deadline=deps.deadline,
        )
        try:
            words = calculation_words(
                naming, datasets=services.store, enrichment=deps.enrichment, deadline=deps.deadline
            )
            roots = with_sums(
                computed.roots, summed=source.summed_whole(), reporters=source.adds_reporters
            )
            return calculation_description(
                dataset_id=naming.dataset_id,
                version_id=naming.version_id,
                computed=read_at.date(),
                frame=frame,
                continuing=continuing,
                steps=described_steps(computed.evaluation, roots),
                inputs={each: source.version(each).dataset_id for each in input_ids},
                read=reads.read(input_ids),
                titles={} if words is None else words.titles,
                labels={} if words is None else words.labels,
            )
        except Exception:
            logger.exception("the version %s is stored without a description", naming.version_id)
            return None

    def written(computed: Computed) -> BuiltVersion | _Withdrawn:
        """The version's files and facts from the computed frame, inside the run's permit."""
        absent = source.check_added_codes(
            computed, chooses=source.has_step(definition, versions, such=_chooses_by_value)
        )
        if recorded.version_id is None:
            # Nothing the run resolves can make the version one that is stored.
            refuse_certain_faults(computed.evaluation, None)
        counted_twice = computed.evaluation.counted_twice.found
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
        dropped = keys_left_out(
            computed.evaluation, definition=definition, parties=deps.code_index.parties
        )
        lacking = years_lacking(computed.evaluation, definition=definition, lines=lines)
        short = cells_short(computed.evaluation, definition=definition, lines=lines)
        periods = computed.evaluation.resolved_periods
        resolved = resolution(
            periods,
            recorded=recorded,
            growth_from=growth_from,
            left_out=_lines_left_out(computed.evaluation, versions),
        )

        def chunks() -> Iterator[Frame]:
            yield frame

        rows_sha256 = stream_frame_sha256(chunks())
        version_id = derived_version_id(
            dataset_id=job.dataset,
            rows_sha256=rows_sha256,
            inputs=inputs,
            resolved_periods=resolved,
            party_totals_left_out=without_totals,
        )
        if stored_fault is not None and version_id != recorded.version_id:
            raise stored_fault
        refuse_certain_faults(computed.evaluation, version_id)
        with services.store.transaction() as tx:
            grant = write_grants.register(
                tx,
                version_id,
                "working",
                attempt_names(version_id=version_id, job_id=job.id, attempt=job.attempt_count),
                inputs=input_ids,
                build=build,
            )
            sources = _input_sources(tx, inputs.values())
            continuing = input_continuations(
                inputs.values(), read=lambda ids: v2_versions.get_lineages(tx, ids)
            )
        if isinstance(grant, v2_versions.Withdrawal):
            return _Withdrawn(version_id=version_id, sources=sources)
        named = [party for entry in left_out for party in entry.parties]
        named += [ref for entry in (*dropped, *lacking) for ref in entry.refs]
        cuts = {
            name: source.cuts[version_id]
            for name, version_id in inputs.items()
            if version_id in source.cuts
        }
        lacking_a_code = [key for key, _ in _most(absent.parties)]
        named += [party for key in lacking_a_code for party in key]
        totals = sorted({party for cut in cuts.values() for party in cut.parties})
        named += totals
        if counted_twice is not None:
            named += [ref for ref in (*counted_twice.refs, counted_twice.member) if ref]
        named += series_refs(computed.evaluation)
        unchecked_at = places_unchecked(
            computed.evaluation,
            inputs=[source.version(each) for each in input_ids],
            each_place_alone=not source.has_step(definition, versions, such=reads_others),
        )
        years = dict.fromkeys(input_ids, frozenset[int]())
        for root, read in years_read(computed.evaluation.tree)[1].items():
            read_of = computed.roots[root].dataset.content_version
            years[read_of] |= read
        early = last_years_before(
            computed.evaluation,
            inputs=[
                (source.version(each), ALL_YEARS if source.mixes_years(each) else years[each])
                for each in input_ids
            ],
        )
        named += [*unchecked_at, *early]
        newer = cast("Mapping[str, Any]", (resolved or {}).get("newer") or {})
        named += [member for key in newer.get("without", ()) for member in key]
        fields = read_build_fields(
            deps.enrichment,
            list(dict.fromkeys([*frame_refs(chunks), *named])),
            deadline=deps.deadline,
        )
        of_steps = written_by(definition["steps"], computed.evaluation.tree)
        variables = {ref: None for chunk in chunks() for ref in frame_variables(chunk.table)}
        naming = v2_versions.Naming(version_id, job.dataset, inputs, written_by=of_steps)
        names = written_labels(
            {ref: fields.get(ref, {}).get("label") for ref in variables},
            codes={ref: fields.get(ref, {}).get("label") for ref in frame_codes(frame.table)},
            version=naming,
            datasets=services.store,
            enrichment=deps.enrichment,
            deadline=deps.deadline,
        )
        quotient_at = source.quotient_prices(frame, computed.evaluation.tree)
        keeps_amounts = not source.has_step(definition, versions, such=_gives_no_amounts)
        in_rows = set(map(bare_dcid, variables))
        written = {
            ref: amount
            for ref, amount in source.amounts_written(computed.evaluation.tree).items()
            if ref in in_rows
        }
        price_basis = source.amounts_basis(input_ids, keeps_amounts=keeps_amounts, written=written)
        row_fields = {
            **fields,
            **{ref: {**fields.get(ref, {}), "label": name} for ref, name in names.items()},
        }
        try:
            files = write_version_files(
                chunks,
                version_id=version_id,
                job_id=job.id,
                attempt=job.attempt_count,
                objects=services.objects,
                grant=grant,
                enrichment=CsvEnrichment(
                    fields=row_fields,
                    code_index=deps.code_index,
                    price_basis=price_basis,
                    quotient_prices=quotient_at,
                ),
                progress=progress,
            )
        except ObjectNameTaken:
            if fenced_withdrawal(services.store, version_id, inputs=input_ids, build=build) is None:
                raise
            return _Withdrawn(version_id=version_id, sources=sources)
        facts = derived_facts(
            chunks,
            rows_sha256=rows_sha256,
            fields=row_fields,
            files=files,
            release=release.release_id,
            resolved=resolved,
            continuing=continuing,
            price_basis=price_basis,
        )
        if keeps_amounts:
            facts[KEEPS_AMOUNTS] = True
        if not recorded.keeps_unstated_totals:
            facts[TOTALS_LEFT_OUT] = [labelled(party, fields) for party in totals]
        if recorded.version_id is None or recorded.states_years:
            facts[YEARS_REPORTED] = source.years_reported
        if recorded.sums_cover_years:
            facts[SUMS_COVER_YEARS] = True
        sides = Sides(
            definition["steps"],
            measure_names(measured, fields=fields),
            period=reader_words.period_word(
                cast("list[str]", frame.table.column("time_period").unique().to_pylist())
            ),
        )
        words = series_words(sides, fields)
        asked = Asked(
            years=source.has_step(definition, versions, such=_adds_years),
            share=source.has_step(definition, versions, such=_is_share),
        )
        of_series = cautions(
            computed.evaluation,
            words=words,
            asked=asked,
        )
        of_units = (
            []
            if stored_fault is None
            else [stored_fault_caution(STORED_FAULTS[stored_fault.code.value])]
        )
        if unchecked_at:
            two_series = len(frozenset().union(*words.held.values())) == 2
            caution = base_year_caution(unchecked_at, fields=fields, two_series=two_series)
            facts[BASE_YEAR_UNCHECKED] = {"places": unchecked_at, "detail": caution["detail"]}
            of_units.append(caution)
        if early:
            of_units.append(currency_caution(early, fields=fields))
        warnings = [*of_units, *of_series, *cut_warnings(cuts, sides=sides, fields=fields)]
        warnings += left_out_warnings(left_out, definition=definition, fields=fields)
        warnings += keys_left_out_warnings(dropped, sides=sides, fields=fields)
        if newer:
            warnings.append(newer_period_warning(resolved or {}, fields=fields))
        warnings += years_warnings(lacking, sides=sides, fields=fields)
        warnings += cells_warnings(short, sides=sides)
        if absent:
            warnings.append(absent_codes_warning(absent, fields=fields, code_index=deps.code_index))
        warnings += measure_warnings(
            source.measures_mixed(computed.evaluation, versions), sides=sides
        )
        if (places := of_places(computed.evaluation)) is not None:
            warnings.append(overlap_warning(places, fields=fields))
        elif (
            counted_twice is None
            and computed.evaluation.counted_twice.cut is not None
            and not several_series(words.held)
        ):
            warnings.append(overlap_warning(None, fields=fields))
        if source.adds_reporters or adds_reporters(computed.evaluation):
            warnings.append(reporters_warning())
        if unchecked := [name for name, version in versions.items() if version.unchecked]:
            warnings.append(not_checked_again(unchecked, sides=sides))
        warnings += source.passed_on(
            definition, versions=versions, lines=lines, own=warnings, sides=sides, years=years
        )
        if warnings:
            facts["warnings"] = reader_words.zero_years_said_once(warnings)
        with services.store.transaction() as tx:
            stored = v2_versions.get_version(tx, version_id)
        if of_steps:
            facts[WRITTEN_BY] = of_steps
        if quotient_at is not None:
            facts[QUOTIENT_PRICES] = quotient_at
        if written:
            facts[WRITTEN_AMOUNTS] = {
                ref: {name: value for name, value in asdict(amount).items() if value is not None}
                for ref, amount in written.items()
            }
        facts[AMOUNTS_CHECK] = AmountsCheck.after(
            stored,
            settled=not open_again(
                computed.evaluation, asked=asked, all_defined=unlisted is not None
            )
            and not unchecked
            and not source.follows_open(definition, versions),
        ).document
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
            inputs_built_at={each: source.version(each).built_at for each in input_ids},
            manifest=None,
            description=described(computed, frame, naming=naming, continuing=continuing),
        )

    memberships = replace(source.memberships, states_result=True)
    unlisted: dict[str, SeriesDefinition] | None = {}
    if source.compares_amounts(definition, versions):
        under = [source.variables_under(version_id) for version_id in input_ids]
        unlisted = unlisted_series(
            frozenset().union(*under),
            index=deps.code_index,
            graph=deps.graph,
            deadline=deps.deadline,
        )
        memberships = replace(
            memberships, series=series_facts(deps.code_index, unlisted=unlisted or {})
        )
    with source.explains(measured):
        built = compute_analysis(
            request,
            source=source,
            permit=derived_permit(deps),
            ledger=deps.materialise_ledger,
            memberships=memberships,
            overlapping=overlapping_reporters(deps.code_index),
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
        lost=lost_files(services.store, services.reads, built.version_id)
        or _recautioned_files(services.store, built, steps=definition["steps"]),
    )


def _recautioned_files(
    store: DatasetStore, built: BuiltVersion, *, steps: Sequence[Mapping[str, Any]]
) -> Mapping[FileFormat, RecordedFile] | None:
    """The files of the stored version that `built` gives again and says more of, so that publication
    replaces it whole, and `None` for any other. It was checked under earlier rules, or states other
    cautions of amounts that count twice, or of figures that are not their publisher's. A version
    whose check was settled keeps what it states where a later one could not be made. One that does
    not say how its `steps` count the years without a row (`states_absent_years`) is replaced where
    `built` does."""
    with store.transaction() as tx:
        row = v2_versions.get_version(tx, built.version_id)
    if row is None:
        return None
    if states_absent_years(steps, built.facts) and not states_absent_years(steps, row.facts):
        return row.files
    before, now = AmountsCheck.of(row.facts), AmountsCheck.of(built.facts)
    if before.rules == now.rules and now.tries and not before.tries:
        return None

    def said(facts: Mapping[str, object]) -> list[Mapping[str, object]]:
        warnings = cast("Sequence[Mapping[str, object]]", facts.get("warnings") or ())
        about = {
            AMOUNTS_OVERLAP,
            CURRENCY_NOT_YET_SHARED,
            FIGURES_DIFFER,
            PLACES_OR_DONORS_OVERLAP,
            *UNIT_NOT_AS_STATED_CODES,
        }
        return [each for each in warnings if each["code"] in about]

    return None if before == now and said(row.facts) == said(built.facts) else row.files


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
        held = source.read_bytes(version, groupby=groupby, rows=rows)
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
                source=replace(source, compares=False, adds=False),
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


def _lines_left_out(
    evaluation: Evaluation, inputs: Mapping[str, InputVersion]
) -> list[dict[str, str]]:
    """Each line that the latest period of `evaluation` left out, as `{input, label}`: the input it
    was read from, and its key cells but the period, joined. A pair that two inputs were counted
    in names neither, and neither does a line of a dataset read as two inputs (`inputs` has the
    inputs' versions by name)."""
    resolved = evaluation.resolved_periods
    if resolved is None:
        return []
    entries: list[dict[str, str]] = []
    for series in resolved.left_out:
        read = {
            version: name
            for name, version in inputs.items()
            if version.dataset_id in series.datasets
        }
        label = ", ".join(
            str(value)
            for column, value in sorted(series.coordinates.items())
            if column != TIME_PERIOD_COLUMN
        )
        named = {"input": next(iter(read.values()))} if len(read) == 1 else {}
        entries.append({**named, "label": label})
    return entries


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


def left_out_totals(steps: Iterable[EvaluatedStep]) -> dict[str, frozenset[str]]:
    """The group totals that `steps` left out (`parties_left_out`), by role."""
    found: dict[str, frozenset[str]] = {}
    for each in parties_left_out(steps):
        if each.kind == "total":
            found[each.role] = found.get(each.role, frozenset()) | {*each.parties}
    return found


def cut_warnings(
    cuts: Mapping[str, TotalsCut], *, sides: Sides, fields: Mapping[str, Mapping[str, str]]
) -> list[dict[str, object]]:
    """A `members_left_out` warning for each input of `cuts`, by name: the group totals its read
    left out, with their labels, how many of the input's rows they are, and the periods in which
    a line of the input had no other row."""
    warnings: list[dict[str, object]] = []
    for name, cut in cuts.items():
        params: dict[str, object] = {
            "members": [labelled(party, fields) for party in cut.parties],
            "kind": "total",
            "rows": cut.rows,
            "input": name,
            **({"periods_without_rows": list(cut.periods)} if cut.periods else {}),
        }
        warnings.append(
            _left_out_warning(params, reader_words.totals_cut_text(params, sides=sides))
        )
    return warnings


def _left_out_warning(params: Mapping[str, object], detail: str) -> dict[str, object]:
    return {"code": "members_left_out", "severity": "warn", "detail": detail, "params": params}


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
        names = steps_running(definition, entry.verb)
        params: dict[str, object] = {
            "members": [labelled(party, fields) for party in entry.parties],
            "kind": entry.kind,
            "rows": entry.rows,
            **({"step": names[0]} if len(names) == 1 else {}),
        }
        warnings.append(_left_out_warning(params, reader_words.parties_text(params)))
    return warnings


# The `kind` a `members_left_out` warning states for each reason of the engine.
_KINDS: Mapping[DropReason, str] = {
    "unmatched_key": "unmatched",
    "period_unmatched": "period_unmatched",
    "zero_denominator": "zero_denominator",
    "some_periods_unmatched": "some_periods_unmatched",
    "some_zero_denominators": "some_zero_denominators",
    "first_year_missing": "first_year_missing",
    "last_year_missing": "last_year_missing",
    "no_rate": "no_rate",
    "no_figure_in_period": "no_figure_in_period",
    "unit_unbound": "unit_missing",
    "level_unknown": "level_unknown",
}


@dataclass(frozen=True)
class KeysLeftOut:
    """What the step `step` leaves out of its input `input` for `reason`
    (`evaluate.DroppedKeys`): how many keys, the first `MAX_NAMED_MEMBERS`, the `members` a warning
    lists, and the `rows` where the step keeps other rows of a key. The members are the keys', or for
    keys of several columns those no row of the step names. `other` is the step's `of`, where it has
    one. `of_named` counts the keys by the member a reader names (`EvaluatedStep.of_named`)."""

    step: str
    input: str
    other: str | None
    count: int
    keys: tuple[tuple[str, ...], ...]
    members: tuple[str, ...]
    reason: DropReason
    rows: int | None = None
    of_named: tuple[tuple[str, int, int], ...] = ()

    @property
    def refs(self) -> list[str]:
        """Every member a warning of these keys names."""
        named = (member for member, _, _ in self.of_named)
        return [*self.members, *named, *(member for key in self.keys for member in key)]


@dataclass(frozen=True)
class YearsLacking:
    """The step `step` makes one value of `asked` years, `present` of which have a figure, and
    `count` keys of its input `input` have one in only some of those: the first
    `MAX_NAMED_MEMBERS` are `keys`. With `as_zero`, the years they lack count as zero, and those
    are among the `present`. `zero_year` is a year that counts as zero for `keys`: the first or last
    of a change, or the one year a step reads."""

    step: str
    input: str
    asked: int
    present: int
    count: int
    keys: tuple[tuple[str, ...], ...]
    as_zero: bool = False
    zero_year: int | None = None

    @property
    def refs(self) -> list[str]:
        """Every member a warning of these years names."""
        return [member for key in self.keys for member in key]


def _evaluated_steps(
    evaluation: Evaluation, definition: Mapping[str, Any]
) -> Iterator[tuple[Mapping[str, Any], EvaluatedStep]]:
    """Each step of `evaluation` with the step of `definition` it computes. A step two others read
    is computed twice."""
    names = step_names(definition, evaluation.tree)
    steps = {step["as"]: step for step in definition["steps"]}
    for evaluated in evaluation.steps:
        yield steps[names[evaluated.node]], evaluated


def _is_group(party: PartyRow | None) -> bool:
    """Whether every dataset that lists `party` has it as a total or a residual."""
    return party is not None and "party" not in (party.kinds_over(ANY_AXIS) or {party.kind})


def keys_left_out(
    evaluation: Evaluation,
    *,
    definition: Mapping[str, Any],
    parties: Mapping[str, PartyRow] | None = None,
) -> list[KeysLeftOut]:
    """What each step of `evaluation` left out of its inputs with no predicate, period or limit of
    the step asking it to (`EvaluatedStep.dropped_keys`), once for each step, side and reason. A
    group of `parties`, a total or a residual, sits at no level of place, so none is named as one
    whose level is not known."""
    found: dict[tuple[str, str, str], KeysLeftOut] = {}
    for step, evaluated in _evaluated_steps(evaluation, definition):
        for dropped in evaluated.dropped_keys:
            if dropped.reason == "level_unknown":
                known = tuple(
                    key for key in dropped.keys if not _is_group((parties or {}).get(key[0]))
                )
                if not known:
                    continue
                dropped = replace(dropped, keys=known)
            side, other = ("input", "of") if dropped.slot == "data" else ("of", "input")
            keys = dropped.keys[:MAX_NAMED_MEMBERS]
            alone = bool(keys) and len(keys[0]) == 1
            found[step["as"], side, dropped.reason] = KeysLeftOut(
                step=step["as"],
                input=step[side],
                other=step.get(other),
                count=len(dropped.keys),
                keys=keys,
                members=tuple(member for (member,) in keys)
                if alone
                else dropped.without_rows[:MAX_NAMED_MEMBERS],
                reason=dropped.reason,
                rows=dropped.rows,
                of_named=evaluated.of_named if dropped.reason == "no_figure_in_period" else (),
            )
    return list(found.values())


def _member_keys(keys: Sequence[KeyPairs]) -> tuple[tuple[str, ...], ...]:
    """The members of the first `MAX_NAMED_MEMBERS` of `keys`, none for a key of no column."""
    return tuple(tuple(member for _, member in key) for key in keys[:MAX_NAMED_MEMBERS] if key)


def years_lacking(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[YearsLacking]:
    """The steps of `evaluation` that make one value of several years (`lines.years_operation`)
    and lack a figure in some of them (`EvaluatedStep.years_held`), each once. `lines` are those of
    each input. A step over values of several years each, such as a mean of every country's peak,
    asks for no years (`Lines.spans`). A mean that counts years without a row as zero
    (`absent_years`) has an entry of its own for them, and a change between two years one for each
    year that counts so. So has a step over the latest year alone."""
    over = line_rules.tree_lines(definition["steps"], lines)
    found: dict[tuple[str, bool | str], YearsLacking] = {}
    for step, evaluated in _evaluated_steps(evaluation, definition):
        for year, at_zero in evaluated.keys_at_zero.items():
            found[step["as"], year] = YearsLacking(
                step=step["as"],
                input=step["input"],
                asked=2 if step["op"] == "growth" else 1,
                present=2 if step["op"] == "growth" else 1,
                count=len(at_zero),
                keys=_member_keys(at_zero),
                as_zero=True,
                zero_year=int(year),
            )
        held = evaluated.years_held
        if held is None or years_operation(step) is None or over[step["input"]].spans:
            continue
        for keys, as_zero in ((held.zeros, True), (held.short, False)):
            if not keys and (as_zero or held.present == held.asked):
                continue
            found[step["as"], as_zero] = YearsLacking(
                step=step["as"],
                input=step["input"],
                asked=held.asked,
                present=held.present,
                count=len(keys),
                keys=_member_keys(keys),
                as_zero=as_zero,
            )
    return list(found.values())


@dataclass(frozen=True)
class CellsShort:
    """The step `step` was served though its input `input` has a figure in only `present` of the
    `expected` combinations of `columns`, the words of the step's columns that count, and of years
    where `years` is set."""

    step: str
    input: str
    present: int
    expected: int
    columns: tuple[str, ...]
    years: bool


def _counted_columns(step: Mapping[str, Any], source: Lines) -> tuple[str, ...]:
    """The columns whose combinations the coverage of `step` over `source` counts, sorted. A code
    column, the engine's `stat_var_<axis>`, is none of them."""
    if step["op"] == "rank":
        return tuple(sorted(source.names - source.slots))
    left_out = {line_rules.PERIOD} | source.slots | (source.codes if source.base else frozenset())
    items = line_rules.by_items(step)
    return tuple(sorted(item for item in items if isinstance(item, str) and item not in left_out))


def cells_short(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[CellsShort]:
    """The steps of `evaluation` served below the coverage floor (`EvaluatedStep.cells_short`),
    each once. `lines` are those of each input."""
    over = line_rules.tree_lines(definition["steps"], lines)
    return list(
        {
            step["as"]: CellsShort(
                step=step["as"],
                input=step["input"],
                present=grid.present,
                expected=grid.expected,
                columns=_counted_columns(step, over[step["input"]]),
                years=years_operation(step) is None,
            )
            for step, evaluated in _evaluated_steps(evaluation, definition)
            if (grid := evaluated.cells_short) is not None
        }.values()
    )


def keys_left_out_warnings(
    left_out: Iterable[KeysLeftOut],
    *,
    sides: Sides,
    fields: Mapping[str, Mapping[str, str]],
) -> list[dict[str, object]]:
    """A `members_left_out` warning for each entry of `left_out`, of the kind its reason has
    (`_KINDS`). Keys of several columns are stated as `combinations`, and `members` then names
    those with no row at all. An entry of a step that names no member states its rows alone."""
    warnings: list[dict[str, object]] = []
    for entry in left_out:
        params = {
            **key_params(entry.count, entry.keys, entry.members, fields),
            "kind": _KINDS[entry.reason],
            "step": entry.step,
            "input": entry.input,
            **({} if entry.rows is None else {"rows": entry.rows}),
        }
        named = [(labelled(ref, fields)["label"], out, of) for ref, out, of in entry.of_named]
        text = reader_words.keys_text(params, sides=sides, of_named=named)
        warnings.append(_left_out_warning(params, text))
    return warnings


def years_warnings(
    lacking: Iterable[YearsLacking],
    *,
    sides: Sides,
    fields: Mapping[str, Mapping[str, str]],
) -> list[dict[str, object]]:
    """A `date_coverage_partial` warning for each entry of `lacking`: how many years the step asks
    for, how many have a figure, and the members with a figure in only some of those, or whose
    years without one count as zero."""
    warnings: list[dict[str, object]] = []
    for entry in lacking:
        alone = bool(entry.keys) and len(entry.keys[0]) == 1
        params = {
            **key_params(entry.count, entry.keys, entry.refs if alone else (), fields),
            "step": entry.step,
            "input": entry.input,
            "years": entry.asked,
            "years_present": entry.present,
            **({"counted_as_zero": True} if entry.as_zero else {}),
            **({} if entry.zero_year is None else {"zero_year": entry.zero_year}),
        }
        warnings.append(
            {
                "code": "date_coverage_partial",
                "severity": "warn",
                "detail": reader_words.years_text(params, sides=sides),
                "params": params,
            }
        )
    return warnings


def cells_warnings(short: Iterable[CellsShort], *, sides: Sides) -> list[dict[str, object]]:
    """A `combinations_missing` warning for each entry of `short`."""
    warnings: list[dict[str, object]] = []
    for entry in short:
        params = {
            "step": entry.step,
            "input": entry.input,
            "present": entry.present,
            "expected": entry.expected,
        }
        warnings.append(
            {
                "code": "combinations_missing",
                "severity": "warn",
                "detail": reader_words.cells_text(
                    params, sides=sides, columns=entry.columns, years=entry.years
                ),
                "params": params,
            }
        )
    return warnings


def adds_reporters(evaluation: Evaluation) -> bool:
    """Whether a value of a step of `evaluation` adds the rows of two or more reporting
    organisations (`EvaluatedStep.reporters_summed`)."""
    return any(step.reporters_summed >= 2 for step in evaluation.steps)


def reporters_warning() -> dict[str, object]:
    """The `reporters_summed` warning of a value that adds what several organisations report."""
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[REPORTERS_SUMMED]
    return {"code": REPORTERS_SUMMED, "severity": severity, "detail": reporters_summed_message()}


MAX_ABSENT = 5
"""The most codes, and the most parties without them, that `absent_codes_warning` names."""


def _most[K](counts: Counter[K]) -> list[tuple[K, int]]:
    """The first `MAX_ABSENT` of `counts`, the most frequent first."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:MAX_ABSENT]


def _kind_of_codes(codes: Iterable[str], code_index: CodeIndex) -> str:
    """What a reader calls `codes`: types of aid where each is one."""
    rows = [code_index.code_by_dcid(code) for code in codes]
    kinds = {
        None if row is None else code_index.declarations[row.code_system].plain_name for row in rows
    }
    return "types of aid" if kinds == {"aid type"} else "categories"


def absent_codes_warning(
    absent: AbsentCodes, *, fields: Mapping[str, Mapping[str, str]], code_index: CodeIndex
) -> dict[str, object]:
    """The `coverage_below_scope` warning for a result that adds codes up and lacks some of them:
    the codes and the parties without them, those that lack the most first, and how many there
    are."""

    def code_label(code: str) -> str:
        row = code_index.code_by_dcid(code)
        return code if row is None else row.label

    codes = [{"id": code, "label": code_label(code)} for code, _ in _most(absent.codes)]
    lacking_parties = absent.parties
    if len({len(key) for key in lacking_parties}) > 1:
        # Two sums name the parties of different roles, so each party stands alone.
        lacking_parties = Counter(member for key in lacking_parties for member in {*key})
        lacking_parties = Counter({(member,): count for member, count in lacking_parties.items()})
    keys = [[labelled(member, fields) for member in key] for key, _ in _most(lacking_parties)]
    named: dict[str, object] = (
        {"places": [node for (node,) in keys]} if len(keys[0]) == 1 else {"combinations": keys}
    )
    parties = reader_words.listed(
        [" with ".join(node["label"] for node in reversed(key)) for key in keys],
        total=len(lacking_parties),
    )
    listed = reader_words.listed([code["label"] for code in codes], total=len(absent.codes))
    several = _kind_of_codes(absent.codes, code_index)
    if len(absent.codes) == 1 or len(lacking_parties) == 1:
        have = "has" if len(absent.codes) == 1 else "have"
        lacking = f"{listed} {have} no figure for {parties} in one or more years"
    else:
        # Which of the parties lacks which of the codes would be a list of pairs.
        lacking = (
            "some of them have no figure for some places or donors in one or more years. The "
            f"{several} are {listed}. The places or donors are {parties}"
        )
    return {
        "code": "coverage_below_scope",
        "severity": "warn",
        "detail": (
            f"Some totals add up several {several}, and {lacking}. "
            "There may have been nothing to report, or an amount may be missing from the total."
        ),
        "params": {
            "reasons": [CODES_WITHOUT_DATA],
            "codes": codes,
            "code_count": len(absent.codes),
            **named,
            "count": len(lacking_parties),
        },
    }


def overlap_warning(
    found: CountedTwice | None, *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    """The `places_or_donors_overlap` warning for the two places or parties `found` names, with
    their labels: one member where a value counts one place more than once. `None` says that the
    check could not be made, and gives no params."""
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[PLACES_OR_DONORS_OVERLAP]
    if found is None:
        return {
            "code": PLACES_OR_DONORS_OVERLAP,
            "severity": severity,
            "detail": counted_twice_message(None),
        }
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
        "detail": counted_twice_message(replace(found, names=names), with_refs=False),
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
    price_basis: Callable[[object], NativeBasis | None] = lambda _stat_var: None,
) -> dict[str, object]:
    """The facts of a derived version, read from its frame. They state the rows, the first,
    latest, lowest and highest values of every line, and the span of its periods. They state
    the preview, the files and the resolved periods, with every `growth` start the
    build chose. A row `continuing` admits folds into the `series` entry it continues and into
    `series_total` (`facts.folded_series`). `price_basis` gives that of its native units of money
    by `stat_var` (`StoredVersions.amounts_basis`)."""
    statistics = SeriesStatisticsSink(continuing=continuing)
    rows = 0
    for chunk in chunks():
        rows += chunk.table.num_rows
        statistics.write(compute_series_statistics_table(chunk))
    finished = statistics.finish()
    series = series_entries(
        finished.data, fields=fields, price_basis=price_basis, continuing=continuing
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
    "cells_short",
    "cells_warnings",
    "derived_definition",
    "derived_facts",
    "derived_permit",
    "half_start",
    "input_continuations",
    "input_lines",
    "keys_left_out",
    "keys_left_out_warnings",
    "left_out_warnings",
    "overlap_warning",
    "parties_left_out",
    "read_version_frame",
    "resolution",
    "version_rows",
    "without_columns",
    "years_lacking",
    "years_warnings",
]
