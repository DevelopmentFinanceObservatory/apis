"""Build a version's `DescriptionRecord` from what the site that writes its version row has.

A record has a version's facts and evidence, fixed when the version is made. Three builders
cover the four version-writing sites. Each is pure but for one side effect: `publish_record`
and `backfill_record` can log the `FIGURES_UNORDERED_EVENT` warning through `frame_figures`, and
`published_frame_facts` through `frame_summary`.

- `mint_record` builds a `spec_` version's record from its stored facts (`ManifestFacts`), the
  `SeriesFigures` of its observation-group statistics, and the code index.
- `collapsed_record` derives a multi-contributor collapse's record, at mint or from a collapsed
  head, from its base version's record and the collapse's numbers, adding one step that
  names what was summed.
- `publish_record_of` builds an `ops_` version's record from its lineage (`FrameLineage`), the
  posted step records and the facts read from the published frame before it was freed
  (`published_frame_facts`), since publish stores no statistics artefact. `publish_record`
  builds the same record from the frame itself.
- `backfill_record` builds the record of a version made before records existed, from its
  stored facts, what its artefacts still contain, and today's code index.

A builder states every field. A fact nothing recorded is `None`, and a count of nothing is 0.
Labels are evidence read by the caller: `named_refs` lists the dcids a record's facts name, and
`with_labels` adds the labels read for them. Every text the builders copy in, such as a label,
a source's name and licence, or a pipeline step, passes through `bounded_text`, which drops its
U+0000 characters and clips it to the bound its field has, so a record never fails the mint
or publish whose transaction it is inserted in.

`WARNING_DESTINATIONS` says where each Datasets warning code goes once descriptions include the
version's facts. The builders read the facts behind a step or caveat from the trace, so a
version whose manifest still lists the warning gets the same record as one whose does not.
`backfill_record` is the one builder that reads stored warning codes: a version made before
records existed has some of those facts only in its warnings.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.resources
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal, NamedTuple, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    DeflationBasis,
    Frame,
    collation_sort_keys,
    frame_sha256,
)
from pydantic import MISSING

from dfo_apis.datasets.frames.groupby import selected_contributors
from dfo_apis.datasets.wire.models.mint import GroupbyOptions
from dfo_apis.datasets.wire.records.versions import VersionRecord
from dfo_apis.datasets.wire.warnings import REPORTERS_COMBINED, REPORTERS_SUMMED
from dfo_apis.stores.dataset_records.snapshot import FrameLineage, ManifestFacts, StoredVersion
from dfo_data_tools.description.records.facts import (
    Basis,
    Builds,
    CaveatFact,
    CodeIndexStamp,
    ComposedVariable,
    ComputedFacts,
    DescriptionRecord,
    DimensionFacts,
    DimensionValue,
    Evidence,
    FixedValue,
    InputVersion,
    LabelEvidence,
    PipelineStep,
    RoleCount,
    SeriesFacts,
    SourceEvidence,
    SourceUnitCount,
    Span,
    StatusCounts,
    VariableFacts,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import (
    CONTINUE_SERIES_OP,
    Choice,
    ComposedUnit,
    LeftOut,
    SimpleUnit,
    Step,
    StepRef,
    Summed,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.records.stored import LONG_TEXT_MAX_LENGTH, TEXT_MAX_LENGTH, clipped
from dfo_data_tools.description.text.steps_text import bound_entities
from dfo_data_tools.description.words.vocabulary import MEASUREMENT_DENOMINATOR, Vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.materialise.frames.stated_unit import stated_unit_label
from dfo_data_tools.materialise.frames.statistics import (
    RoleFigure,
    SeriesCounts,
    SeriesFigures,
    SeriesSummary,
    compute_series_statistics_table,
    fold_series_figures,
    summarise_series,
)
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_entries
from dfo_data_tools.materialise.vocabulary.trace import stated_five_tuples
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, axis_for_role, declared_role_for

logger = logging.getLogger(__name__)

FIGURES_UNORDERED_EVENT = "datasets_figures_frame_unordered"
"""The `event` of the line logged when `frame_figures` folds a frame in which a group
appears in more than one run in one pass; it carries the frame's `rows`. It fires only for
frames longer than `FIGURES_SLICE_ROWS`: a shorter frame folds in one pass before group
detection runs."""

WarningDestination = Literal["gap", "diagnostics", "step", "caveat", "warning", "retired"]
"""Where a warning code's fact goes: a description gap, the manifest's diagnostics, a step, a
caveat, the manifest's warnings, or nowhere for a retired code."""


class WarningRoute(NamedTuple):
    """A warning code's destination and the wire member that includes it there."""

    destination: WarningDestination
    member: str | None


WARNING_DESTINATIONS: Mapping[str, WarningRoute] = {
    "revision_unavailable": WarningRoute("gap", "freshness.source_release"),
    "processing_level_undeclared": WarningRoute("diagnostics", "diagnostics"),
    "origin_catalogue_stale": WarningRoute("diagnostics", "diagnostics"),
    "stat_vars_summed": WarningRoute("step", "steps.summed"),
    "facet_default_selected": WarningRoute("step", "steps.choice"),
    "deflator_projected": WarningRoute("caveat", "caveats.estimated"),
    "currency_unmapped_omitted": WarningRoute("step", "steps.left_out"),
    "deflator_missing_omitted": WarningRoute("step", "steps.left_out"),
    "withheld_by_registry": WarningRoute("caveat", "caveats.coverage_gap"),
    "un_system_unavailable": WarningRoute("caveat", "caveats.coverage_gap"),
    "reporters_summed": WarningRoute("caveat", "caveats.reporters_summed"),
    "reporters_combined": WarningRoute("caveat", "caveats.reporters_combined"),
    "coverage_below_scope": WarningRoute("warning", "warnings"),
    "empty_result": WarningRoute("warning", "warnings"),
    "enrichment_unavailable": WarningRoute("warning", "warnings"),
    "official_donors_read": WarningRoute("warning", "warnings"),
    "observation_attributes_in_notes": WarningRoute("warning", "warnings"),
    "members_deduplicated": WarningRoute("retired", None),
}
"""Each Datasets warning code's destination. A code moves into the description when it states a
fact of the version, one every request yielding the same `content_version` shares; a code that
depends on the request, the rendering or the serving instance stays a warning or moves to
diagnostics. `origin_catalogue_stale` also leaves a `sources` gap when a name or licence is
unknown, and the two conversion gaps add a `coverage_gap` caveat pointing at the conversion."""

CHOICE_RANKING = ("places_covered", "years_covered", "observation_count")
"""The ranking a deployment's default facet policy applies, in order."""

_CHOOSE_SOURCE_OP = "choose_source"
_CHOOSE_SOURCE_POLICY = "facet_default_by_coverage"
_SUM_VARIABLES_OP = "sum_variables"
_SUM_VARIABLES_POLICY = "sum_family_members"
_CONVERT_OP = "convert"
_CONVERT_POLICY = "convert_by_rate_and_deflator"
_CONTINUE_SERIES_POLICY = "continue_with_source_estimates"
_STATE_UNIT_OP = "state_unit"
_RANK_OP = "rank"
_PARTY_TOTAL_REASON = "party_total"
_STATE_UNIT_POLICY = "state_unit_for_stat_type"
_RETRIEVE_OP = "retrieve"
_COMBINED = "reporters_combined"

# `dfo_data_tools.materialise.facets.facets` names this reason when a deployment's default policy picks one of
# several candidates that disagree. An unopposed fallback is no choice.
_CHOSEN_OVER_DISAGREEMENT = "most_observations_over_disagreement"
# Conversion gaps a trace minted before conversions counted what they left out names only in
# its warnings: a caveat points at the conversion, with no count.
_CONVERSION_GAP_CODES = ("currency_unmapped_omitted", "deflator_missing_omitted")
MAX_SUMMED_NAMED = 64
_MAX_CHOICE_OTHERS = 32
_DCID_PREFIX = "dcid:"
_YEARS_DIMENSION = "years"
# A collapse's frame names each code axis its groupby keeps `stat_var_<property>`.
_AXIS_COLUMN_PREFIX = "stat_var_"
# Each identity `shape` member a record keeps, and the graph property it names.
_SHAPE_PROPERTIES = {
    "population_type": "populationType",
    "measured_property": "measuredProperty",
    "stat_type": "statType",
    "measurement_qualifier": "measurementQualifier",
}
_METHOD_STATUS_PACKAGE = "dfo_data_tools.indexes.source_facts"
_METHOD_STATUS_FILE = "method_status.json"

ROLE_VALUES_MAX = 500
"""The most values a role dimension stores, each about 50 bytes in the record. A role holding
more keeps those held by the most variables and is `partial`."""


def mint_record(
    version: VersionRecord, *, figures: SeriesFigures, code_index: CodeIndex, title: str | None
) -> DescriptionRecord:
    """The record of a minted `spec_` version.

    Args:
        version: the version as recorded. On a mint that found the version already recorded,
            its facts are the stored ones, so the record cites and dates as the stored row.
        numbers: the version's statistics by observation group (`SeriesStatisticsFile.figures`), which also
            give its open roles' values.
        code_index: the code index the dimension facts are derived through.
        title: the title composed at mint, or `None` when none was composed.

    Raises:
        ValueError: `version` has a published frame's lineage.
    """
    facts = _manifest_facts(version)
    trace = facts.trace
    variables = variable_facts(
        definition=facts.definition,
        trace=trace,
        code_index=code_index,
        roles=figures.entities_by_role,
    )
    series = series_facts(
        figures,
        rows=_coverage_rows(facts.coverage),
        periods=_coverage_years(facts.coverage) if figures.grain == "year" else None,
    )
    steps = mint_steps(
        trace=trace, definition=facts.definition, deflation_basis=shared_deflation_basis(series)
    )
    caveats = _mint_caveats(facts, steps)
    return DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=variables, series=series, steps=steps, caveats=caveats
        ),
        basis="mint",
        index_stamp=_index_stamp(code_index) if variables.dimensions is not None else None,
        variables=variables,
        computed=None,
        series=series,
        steps=steps,
        caveats=caveats,
        evidence=Evidence(
            prepared=facts.prepared_at.date(),
            title=bounded_text(title),
            sources=source_evidence(facts.citation),
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=bounded_text(trace.get("origin_catalogue_build_id")),
                code_index=_trace_index_stamp(trace),
                coverage=bounded_text(facts.series_coverage_stamp),
                method_status=method_status_build(),
            ),
        ),
        late_fields=[],
    )


def collapsed_record(
    base: DescriptionRecord,
    collapsed: VersionRecord,
    *,
    figures: SeriesFigures,
    summed: bool = True,
    adds: bool = True,
    variables: Sequence[str] | None = None,
    reporters_summed: bool = False,
) -> DescriptionRecord:
    """The record of a derived version (`dfo_apis.datasets.render.reshape.DerivedVersion`), derived from
    its base version's record. A `summed` version that `adds` nothing, a re-key keeping each
    `StatVar` in a separate tuple (`groupby.adds_stat_vars`), has no `sum_variables` step and
    keeps the base's steps and caveats. `variables` are the statistical variables the sum added, as bare
    dcids, where a `groupby.codes` selection kept some of those with data
    (`selected_summed_refs`). `None` reads every one with data in the trace (`summed_refs`).
    `reporters_summed` says a total of the sum adds the rows of two or more reporting
    organisations (`groupby.ReporterCheck`): the `sum_variables` step states it and a
    `reporters_summed` caveat points at that step.

    It keeps the base's population, sources and builds, takes its observation-group facts and its
    dimensions from the derived version's numbers and coverage (`_collapsed_variables`).
    A `summed` version, a multi-contributor collapse, adds a `sum_variables` step naming the
    variables with data that were summed. Its caveats are those from the base that still apply to the sum
    (`_collapsed_caveats`), and the base's labels stay for the refs the collapse still names.
    A base whose steps are unknown leaves the steps before the sum unknown, and the record
    records the sum as the next step (`DescriptionRecord.steps_after_unknown`).
    A version that is not `summed`, a party-totals cut of the base's frame, keeps the base's
    steps and caveats.

    Raises:
        ValueError: `collapsed` has a published frame's lineage, or names another subject.
    """
    facts = _manifest_facts(collapsed)
    if collapsed.subject_id != base.id:
        raise ValueError(f"{collapsed.subject_id} collapses no version of {base.id}")
    return _collapsed(
        base,
        facts,
        content_version=collapsed.content_version,
        series=series_facts(
            figures,
            rows=_coverage_rows(facts.coverage),
            periods=_coverage_years(facts.coverage) if figures.grain == "year" else None,
        ),
        columns=_collapse_columns(facts, figures),
        summed=summed,
        adds=adds,
        added=variables,
        reporters_summed=reporters_summed,
    )


def _collapsed(
    base: DescriptionRecord,
    facts: ManifestFacts,
    *,
    content_version: str,
    series: SeriesFacts,
    columns: Mapping[str, RoleFigure | None] | None,
    summed: bool,
    adds: bool = True,
    added: Sequence[str] | None = None,
    reporters_summed: bool = False,
) -> DescriptionRecord:
    """`base` as the record of the derived version `content_version`, with `series` and the
    dimensions its role `columns` keep. A `summed` version that `adds` statistical variables adds, after the
    base's steps, a `sum_variables` step naming `added`, else the variables with data in
    the trace, stating `reporters_summed` (`collapse_steps`), and where the base's steps are
    unknown the sum is the step known to follow them. Its caveats are those from the base that apply
    for the sum, then the `reporters_summed` caveat the sum step gives (`_step_caveats`). Any
    other keeps the base's steps and caveats."""
    variables = (
        None
        if base.variables is None
        else _collapsed_variables(base.variables, columns=columns, summed=summed)
    )
    steps = base.known_steps
    if summed and adds:
        summed_variables = list(added) if added is not None else summed_refs(facts.trace)
        steps = collapse_steps(
            base.known_steps,
            trace=facts.trace,
            variables=summed_variables,
            reporters_summed=reporters_summed,
        )
        update: dict[str, object] = {
            "steps": None if base.steps is None else steps,
            "steps_after_unknown": steps if base.steps is None else MISSING,
            "caveats": None
            if base.caveats is None
            else [
                *_collapsed_caveats(base.caveats, variable=base.id, summed=summed_variables),
                *_reporter_caveats(steps[-1:]),
            ],
        }
    else:
        update = {}
    caveats = cast("list[CaveatFact] | None", update.get("caveats", base.caveats))
    record = base.model_copy(
        update={
            "content_version": content_version,
            "schema_version": lowest_schema_version(
                variables=variables, series=series, steps=steps, caveats=caveats
            ),
            "variables": variables,
            "series": series,
            **update,
            "late_fields": [],
        }
    )
    named = set(named_refs(record))
    labels = base.evidence.labels
    evidence = base.evidence.model_copy(
        update={
            "labels": None if labels is None else [label for label in labels if label.ref in named]
        }
    )
    return record.model_copy(update={"evidence": evidence})


def _collapse_columns(
    facts: ManifestFacts, figures: SeriesFigures | None
) -> Mapping[str, RoleFigure | None] | None:
    """The role columns of a collapse's frame, each with its figure: from `figures`, else
    from the stored output profile with each figure unknown, else `None`."""
    if figures is not None:
        return {figure.role: figure for figure in figures.entities_by_role}
    if facts.output_profile is None:
        return None
    columns = cast("Sequence[Mapping[str, object]]", facts.output_profile.get("columns", ()))
    return {cast(str, column["name"]): None for column in columns if column.get("kind") == "role"}


def _collapsed_variables(
    variables: VariableFacts, *, columns: Mapping[str, RoleFigure | None] | None, summed: bool
) -> VariableFacts:
    """A derived version's population: the base's, with the dimensions its frame keeps.

    A collapse keeps each role as a column, and each code axis its groupby keeps as the column
    `stat_var_<property>` (`dfo_apis.datasets.render.collapse.GroupbyCollapseRendering`); every other axis
    is summed away. A kept dimension takes its values from the derived version's figure for its
    column, unknown when the value is missing. In a `summed` version, a summed-away
    dimension narrowed `within` a code is that code's total, so the code becomes a fixed value,
    and one narrowed to a set is the set's total, a dimension that keeps the set and varies
    over no value. A version that is not `summed` keeps every dimension it has no column for as the base
    states it. With `columns` `None` the derived version's columns are unknown, and so are its
    dimensions.
    """
    if variables.dimensions is None:
        return variables
    if columns is None:
        return variables.model_copy(update={"dimensions": None})
    fixed = list(variables.fixed)
    dimensions = []
    for dimension in variables.dimensions:
        column = next(
            (
                name
                for name in (dimension.property, f"{_AXIS_COLUMN_PREFIX}{dimension.property}")
                if name in columns
            ),
            None,
        )
        if column is not None:
            figure = columns[column]
            kept = (
                dimension.model_copy(
                    update={"values": None, "undeclared_variables": 0, "partial": False}
                )
                if figure is None
                else _role_dimension(figure)
            )
            dimensions.append(
                kept.model_copy(
                    update={
                        "property": dimension.property,
                        "within": dimension.within,
                        "within_set": dimension.within_set,
                    }
                )
            )
        elif not summed:
            dimensions.append(dimension)
        elif dimension.within is not None:
            fixed.append(FixedValue(property=dimension.property, value=dimension.within))
        elif dimension.within_set is not MISSING:
            dimensions.append(
                dimension.model_copy(
                    update={"values": [], "undeclared_variables": 0, "partial": False}
                )
            )
    return variables.model_copy(update={"fixed": fixed, "dimensions": dimensions})


def _collapsed_caveats(
    caveats: Sequence[CaveatFact], *, variable: str, summed: Sequence[str]
) -> list[CaveatFact]:
    """The base's `caveats` on a collapse, whose one `variable` sums the `summed` members.

    A caveat without observation groups stays as it is. One naming groups and no entities, such as an
    estimate, applies to the sum and names `variable`. A caveat naming entities and one member
    says that member has no data there, which applies to the sum only where every summed
    member has none: those entities, in first-appearance order, become one caveat of the kind
    on `variable`, at the place of the first, leaving out any a caveat naming no observation groups
    already names. An entity only some members lack still has a summed value, so it is left
    out, and so is each member caveat's `count`, since a place past a member caveat's names
    is not known to be missing from it.
    """
    collapsed: list[CaveatFact] = []
    missing: dict[str, dict[str, set[str]]] = {}
    ordered: dict[str, dict[str, None]] = {}
    for caveat in caveats:
        if caveat.entities and caveat.series:
            if caveat.kind not in missing:
                collapsed.append(caveat)
            missing.setdefault(caveat.kind, {}).setdefault(caveat.series[0], set()).update(
                caveat.entities
            )
            ordered.setdefault(caveat.kind, {}).update(dict.fromkeys(caveat.entities))
        elif caveat.series:
            collapsed.append(caveat.model_copy(update={"series": [variable]}))
        else:
            collapsed.append(caveat)
    covered = {entity for caveat in collapsed if not caveat.series for entity in caveat.entities}
    result = []
    for caveat in collapsed:
        if not (caveat.entities and caveat.series):
            result.append(caveat)
            continue
        by_member = missing[caveat.kind]
        everywhere = [
            entity
            for entity in ordered[caveat.kind]
            if entity not in covered
            and summed
            and all(entity in by_member.get(member, ()) for member in summed)
        ]
        if everywhere:
            result.append(
                caveat.model_copy(
                    update={"series": [variable], "entities": everywhere, "count": None}
                )
            )
    return result


def collapse_steps(
    steps: Sequence[Step],
    *,
    trace: Mapping[str, object],
    variables: Sequence[str] | None = None,
    reporters_summed: bool = False,
) -> list[Step]:
    """The steps of a multi-contributor collapse of a version whose steps are `steps`: those,
    then a `sum_variables` step naming `variables`, the variables the sum added, else those
    with data in the version's `trace`. The step states `reporters_summed` when a total adds
    the rows of two or more reporting organisations."""
    summed = list(variables) if variables is not None else summed_refs(trace)
    sum_step = Step(
        id=_next_step_id(steps),
        op=_SUM_VARIABLES_OP,
        policy=_SUM_VARIABLES_POLICY,
        summed=Summed(
            count=len(summed),
            variables=[StepRef(ref=ref) for ref in summed[:MAX_SUMMED_NAMED]],
        ),
        reporters_summed=True if reporters_summed else MISSING,
    )
    return [*steps, sum_step]


def summed_refs(trace: Mapping[str, object]) -> list[str]:
    """The variables a collapse of a version with `trace` sums: those with data in it."""
    return [ref for ref, count in _resolved(trace) if count]


def selected_summed_refs(
    version: VersionRecord, *, groupby: GroupbyOptions | None, code_index: CodeIndex
) -> list[str] | None:
    """The variables with data in the derived `version`'s trace (`summed_refs`) that the
    `groupby.codes` selection of the `groupby` that summed it keeps, after its `levels` roll-up
    (`groupby.selected_contributors`), or `None` for a groupby with no selection, which sums
    every one."""
    if groupby is None or not groupby.codes:
        return None
    return selected_contributors(
        summed_refs(_manifest_facts(version).trace),
        index=code_index,
        codes=groupby.codes,
        levels=groupby.levels,
    )


@dataclass(frozen=True)
class PublishedFrameFacts:
    """What a publish's checks and record read of its frame, taken while the frame is stored so
    the frame can be freed before any record is read (`published_frame_facts`).

    Every field is a count, a digest, or a set recorded in its output records: `cells` is
    one entry per distinct `(provenance, stat_var)` cell, as the version's `incomplete_after`
    record lists them (`lineage_incomplete.derived_incomplete_after`), and `summary` one entry
    per distinct provenance, unit and method sequence, as its record's `by_source_unit` list
    does (`dfo_data_tools.materialise.frames.statistics.SeriesSummary`)."""

    frame_sha256: str
    rows: int
    periods: int
    cells: frozenset[tuple[str | None, str]]
    summary: SeriesSummary


def published_frame_facts(frame: Frame) -> PublishedFrameFacts:
    """The `PublishedFrameFacts` of the published `frame`: its hash (`frame_sha256`), its row
    and period counts, its cells and its summary by observation group (`frame_summary`)."""
    table = frame.table
    return PublishedFrameFacts(
        frame_sha256=frame_sha256(frame),
        rows=table.num_rows,
        periods=_period_count(table),
        cells=_frame_cells(table),
        summary=frame_summary(frame),
    )


def _frame_cells(table: pa.Table) -> frozenset[tuple[str | None, str]]:
    """The distinct `(provenance, stat_var)` cells of `table`'s rows, `None` for a frame with no
    `provenance` column."""
    if STAT_VAR_COLUMN not in table.column_names:
        return frozenset()
    stat_vars = table.column(STAT_VAR_COLUMN).to_pylist()
    provenances = (
        table.column(PROVENANCE_COLUMN).to_pylist()
        if PROVENANCE_COLUMN in table.column_names
        else [None] * len(stat_vars)
    )
    return frozenset(
        (provenance, stat_var)
        for stat_var, provenance in zip(stat_vars, provenances, strict=True)
        if isinstance(stat_var, str)
    )


def publish_record(
    version: VersionRecord,
    *,
    steps: Sequence[Step] | None,
    frame: Frame,
    computed_at: datetime.datetime,
) -> DescriptionRecord:
    """The record of a published `ops_` version (`publish_record_of`), from the published
    `frame` itself.

    Raises:
        ValueError: `version` has a dataset version's facts.
    """
    return publish_record_of(
        version, steps=steps, facts=published_frame_facts(frame), computed_at=computed_at
    )


def publish_record_of(
    version: VersionRecord,
    *,
    steps: Sequence[Step] | None,
    facts: PublishedFrameFacts,
    computed_at: datetime.datetime,
) -> DescriptionRecord:
    """The record of a published `ops_` version.

    Its inputs are the root versions its `retrieve` steps name, each with its id. Observation-group facts
    come from the frame's rows, counted from `facts` under the continuations `version`'s
    lineage stores (`SeriesSummary.counted`), as `frame_figures` counts them from the frame.
    Each step that left data out for a gap gets a `coverage_gap` caveat pointing at it, which
    leaves out the party totals a ranking leaves out of a role it ranks when the data is
    counted to lack none of their members and each declares its group (`_left_out_gap`).
    Without steps,
    each input is a posted content version, the frame's immediate lineage, with an unknown id,
    and the caveats and label evidence are unknown until a later publish fills the steps
    (`version_descriptions.PublishDescriber.settle`).

    Args:
        version: the version as recorded, with its frame lineage.
        steps: the posted step records, or `None` when the publish included none.
        facts: what the publish read of its frame (`published_frame_facts`).
        computed_at: when the version was computed, which its citation gives as its date.

    Raises:
        ValueError: `version` has a dataset version's facts.
    """
    lineage = version.facts
    if not isinstance(lineage, FrameLineage):
        raise ValueError(f"{version.subject_id} holds no published frame's lineage")
    return _computed_record(
        version,
        basis="publish",
        steps=steps,
        series=series_facts(
            facts.summary.counted(continued_series_of_entries(lineage.continuations)),
            rows=facts.rows,
            periods=facts.periods,
        ),
        computed_at=computed_at,
    )


def _computed_record(
    version: VersionRecord | StoredVersion,
    *,
    basis: Basis,
    steps: Sequence[Step] | None,
    series: SeriesFacts,
    computed_at: datetime.datetime,
) -> DescriptionRecord:
    lineage = version.facts
    if not isinstance(lineage, FrameLineage):
        raise ValueError(f"{version.subject_id} holds no published frame's lineage")
    return DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=None,
            series=series,
            steps=steps or (),
            caveats=None if steps is None else _step_caveats(steps),
        ),
        basis=basis,
        index_stamp=None,
        variables=None,
        computed=ComputedFacts(
            inputs=(
                [InputVersion(id=None, content_version=cv) for cv in lineage.input_content_versions]
                if steps is None
                else computed_inputs(steps)
            ),
            composed=composed_variables(lineage.composed_stat_vars),
        ),
        series=series,
        steps=None if steps is None else list(steps),
        caveats=None if steps is None else _step_caveats(steps),
        evidence=Evidence(
            prepared=computed_at.date(),
            title=None,
            sources=[],
            source_release=None,
            labels=None if steps is None else [],
            membership=None,
            builds=Builds(
                origin_catalogue=None,
                code_index=None,
                coverage=None,
                method_status=method_status_build(),
            ),
        ),
        late_fields=[],
    )


class BackfilledRecord(NamedTuple):
    """A backfilled record, and the stored warning codes whose fact the backfill could not
    state, each left out of the record."""

    record: DescriptionRecord
    unstated_warnings: list[str]


def backfill_record(
    version: StoredVersion,
    *,
    statistics: SeriesFigures | None,
    frame: Frame | None,
    code_index: CodeIndex,
    recorded_at: datetime.datetime,
    backfilled_at: datetime.datetime,
    base: DescriptionRecord | None = None,
    summed: bool = True,
) -> BackfilledRecord:
    """The record of a version made before records existed, with basis `backfill`.

    A `spec_` version's variable facts derive through today's code index, whose stamp the
    record names, and its open roles' values come from `statistics`; without them each role
    the trace declares and the definition leaves open is a dimension with unknown values. Its observation group, row, provider and year counts come from its stored facts, and
    the counts available only in the statistics by observation group come from `statistics`, unknown without them. Its
    steps and caveats are the mint's, read from the trace and from the stored warning codes
    `WARNING_DESTINATIONS` routes to a step or caveat; a code whose fact cannot be stated is
    left out and listed in `unstated_warnings` (see `stored_warning_facts`).

    A multi-contributor collapse, a `spec_` version with `base_content_version` set, is derived
    from `base`, its base version's record, as `collapsed_record` derives it at mint, with its
    observation-group facts and the dimensions its `statistics`, else its stored output profile, say
    its frame keeps.

    An `ops_` version's inputs are its stored content versions with unknown ids, its composed
    variables come from its stored lineage, its steps and what derives from them (caveats,
    label evidence) are unknown, and its observation-group facts come from `frame`, counted under its
    stored continuations, all unknown when `frame` is `None`.

    Each label today's code index has for a dcid the record names is read on the backfill's
    date.

    Args:
        version: the stored version.
        statistics: a `spec_` version's statistics by observation group, from its observation-group statistics artefact or
            its body's inline statistics. `None` when both are missing.
        frame: an `ops_` version's stored frame. `None` when it is not readable.
        code_index: today's code index.
        recorded_at: when the version row was recorded, an `ops_` version's computed date.
        backfilled_at: when the backfill runs.
        base: a collapse's base version's record. `None` when `version` is no collapse.
        summed: whether a collapse's frame sums the definition's variables
            (`collapsed_record`).

    Raises:
        ValueError: a `spec_` version's stored facts state no observation-group count and `statistics`
            is `None`, or `version` is a collapse and `base` is `None`.
    """
    facts = version.facts
    unstated: list[str] = []
    if isinstance(facts, FrameLineage):
        series = _UNKNOWN_SERIES
        if frame is not None:
            table = frame.table
            series = series_facts(
                frame_figures(frame, lineage=facts),
                rows=table.num_rows,
                periods=_period_count(table),
            )
        record = _computed_record(
            version, basis="backfill", steps=None, series=series, computed_at=recorded_at
        )
    else:
        record, unstated = _backfilled_dataset_record(
            version, facts, statistics=statistics, code_index=code_index
        )
        if version.base_content_version is not None:
            if base is None:
                raise ValueError("a collapse is backfilled from its base version's record")
            record, unstated = (
                _backfilled_collapse(
                    record, facts, base=base, statistics=statistics, summed=summed
                ),
                [],
            )
    labels = {ref: row.label for ref in named_refs(record) if (row := code_index.code_by_dcid(ref))}
    return BackfilledRecord(with_labels(record, labels, read=backfilled_at.date()), unstated)


def _backfilled_dataset_record(
    version: StoredVersion,
    facts: ManifestFacts,
    *,
    statistics: SeriesFigures | None,
    code_index: CodeIndex,
) -> tuple[DescriptionRecord, list[str]]:
    trace = facts.trace
    variables = variable_facts(
        definition=facts.definition,
        trace=trace,
        code_index=code_index,
        roles=None if statistics is None else statistics.entities_by_role,
    )
    series = _stored_series_facts(facts, statistics)
    steps, caveats, unstated = stored_warning_facts(
        facts,
        steps=mint_steps(
            trace=trace,
            definition=facts.definition,
            deflation_basis=shared_deflation_basis(series),
        ),
    )
    record = DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=variables, series=series, steps=steps or (), caveats=caveats
        ),
        basis="backfill",
        index_stamp=_index_stamp(code_index) if variables.dimensions is not None else None,
        variables=variables,
        computed=None,
        series=series,
        steps=steps,
        caveats=caveats,
        evidence=Evidence(
            prepared=facts.prepared_at.date(),
            title=None,
            sources=source_evidence(facts.citation),
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=bounded_text(trace.get("origin_catalogue_build_id")),
                code_index=_trace_index_stamp(trace),
                coverage=bounded_text(facts.series_coverage_stamp),
                method_status=None if statistics is None else method_status_build(),
            ),
        ),
        late_fields=[],
    )
    return record, unstated


def _backfilled_collapse(
    own: DescriptionRecord,
    facts: ManifestFacts,
    *,
    base: DescriptionRecord,
    statistics: SeriesFigures | None,
    summed: bool,
) -> DescriptionRecord:
    """A collapse's backfilled record: derived from `base` with `own`'s observation-group facts and the
    dimensions its `statistics`, else its stored output profile, say its frame keeps. Its sum
    step states `reporters_summed`, and a `reporters_summed` caveat points at it, when the
    stored warnings have that code, as the minted record does (`collapsed_record`)."""
    record = _collapsed(
        base,
        facts,
        content_version=own.content_version,
        series=own.series,
        columns=_collapse_columns(facts, statistics),
        summed=summed,
        reporters_summed=any(warning.get("code") == REPORTERS_SUMMED for warning in facts.warnings),
    )
    return record.model_copy(update={"basis": "backfill"})


_UNKNOWN_SERIES = SeriesFacts(
    series=None,
    rows=None,
    periods=None,
    span=None,
    grain=None,
    latest_period=None,
    series_reaching_latest=None,
    entities_by_role=None,
    by_source_unit=None,
    status=StatusCounts(estimated=None, provisional=None),
)
"""Series facts of a version whose stored facts and artifacts hold none of them."""


def _stored_series_facts(facts: ManifestFacts, statistics: SeriesFigures | None) -> SeriesFacts:
    """Observation-group facts from the stored counts, and from `statistics` for the counts available only in the statistics by observation group."""
    series = facts.series_count
    if series is None and statistics is not None:
        series = statistics.series
    if series is None:
        raise ValueError("the stored facts state no series count and no statistics are held")
    grain = None if statistics is None else statistics.grain
    roles = [
        RoleCount(role=cast(str, dimension["label"]), entities=cast(int, dimension["count"]))
        for dimension in cast(
            "Sequence[Mapping[str, object]]", facts.coverage.get("dimensions", ())
        )
        if dimension.get("label") != _YEARS_DIMENSION
    ]
    if statistics is None:
        return _UNKNOWN_SERIES.model_copy(
            update={
                "series": series,
                "rows": _coverage_rows(facts.coverage),
                "entities_by_role": roles,
            }
        )
    figured = series_facts(
        statistics,
        rows=_coverage_rows(facts.coverage),
        periods=_coverage_years(facts.coverage) if grain == "year" else None,
    )
    return figured.model_copy(update={"series": series, "entities_by_role": roles})


# Stored warnings


def stored_warning_facts(
    facts: ManifestFacts, *, steps: Sequence[Step]
) -> tuple[list[Step] | None, list[CaveatFact], list[str]]:
    """The steps and caveats of a version's stored warning codes, added to the steps its
    trace gives.

    Each code `WARNING_DESTINATIONS` routes to a step or caveat states its fact as the mint
    builders do: a sum adds a `sum_variables` step, a choice of source and the conversion gaps
    are already steps the trace gives, an estimate or conversion gap is a caveat on each
    conversion step, and a registry withholding or an unanswered UN read is a coverage gap
    naming the variable and places its message lists, unless the trace records them
    (`trace.origin_gaps`), as `_mint_caveats` reads them. A code routed to a gap, diagnostics or
    the manifest's warnings adds nothing to the record.

    The codes routed to a step are read first, so a caveat code reads the steps they add.
    `reporters_summed` states the flag on the last `sum_variables` step, the trace's or the
    one `stat_vars_summed` adds, and a `reporters_summed` caveat pointing at it, as the mint
    states them on the sum it appends (`collapse_steps`).

    A code whose fact cannot be stated, because its message names nothing in a format its
    producer wrote or the steps have none for it to point at, adds nothing and is listed in
    the third member. `reporters_summed` with no `sum_variables` step is one. A step it should
    have stated leaves the steps incomplete, so they are `None`, served as a gap, and each
    caveat pointing at a step goes with them.
    """
    steps = list(steps)
    caveats = _mint_caveats(facts, steps)
    unstated: list[str] = []
    steps_incomplete = False
    for warning in sorted(facts.warnings, key=_caveat_route):
        code = warning.get("code")
        route = WARNING_DESTINATIONS.get(code) if isinstance(code, str) else None
        if route is None or route.destination not in ("step", "caveat"):
            continue
        try:
            _STORED_WARNING_TRANSLATIONS[cast(str, code)](warning, facts, steps, caveats)
        except _Unstated:
            unstated.append(cast(str, code))
            steps_incomplete |= route.destination == "step"
    if steps_incomplete:
        return None, [caveat for caveat in caveats if caveat.step is None], unstated
    return steps, caveats, unstated


def _caveat_route(warning: Mapping[str, object]) -> bool:
    """Whether `warning`'s code routes to anything but a step, so step codes sort first."""
    code = warning.get("code")
    route = WARNING_DESTINATIONS.get(code) if isinstance(code, str) else None
    return route is None or route.destination != "step"


class _Unstated(Exception):
    """A stored warning's fact cannot be stated: its message names nothing in a format its
    producer wrote, or the trace has no step for it to point at."""


type _Translation = Callable[
    [Mapping[str, object], ManifestFacts, list[Step], list[CaveatFact]], None
]


def _summed_step(
    warning: Mapping[str, object], facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if any(step.op == _SUM_VARIABLES_OP for step in steps):
        return
    summed = summed_refs(facts.trace)
    count = warning.get("contributing_member_count")
    steps.append(
        Step(
            id=_next_step_id(steps),
            op=_SUM_VARIABLES_OP,
            policy=_SUM_VARIABLES_POLICY,
            summed=Summed(
                count=count if isinstance(count, int) else len(summed),
                variables=[StepRef(ref=ref) for ref in summed[:MAX_SUMMED_NAMED]],
            ),
        )
    )


def _chosen_step(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if not any(step.op == _CHOOSE_SOURCE_OP for step in steps):
        raise _Unstated


def _conversion_gap(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    # `_mint_caveats` points a coverage gap at each conversion step for these codes.
    if not any(step.op == _CONVERT_OP for step in steps):
        raise _Unstated


def _projected_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    conversions = [step.id for step in steps if step.op == _CONVERT_OP]
    if not conversions:
        raise _Unstated
    estimated = {caveat.step for caveat in caveats if caveat.kind == "estimated"}
    caveats.extend(
        CaveatFact(kind="estimated", step=step_id)
        for step_id in conversions
        if step_id not in estimated
    )


def _withheld_caveat(
    warning: Mapping[str, object],
    facts: ManifestFacts,
    _steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    if any(gap.get("code") == "withheld_by_registry" for gap in _origin_gaps(facts)):
        return
    series, _count = _counted_refs(warning, "withheld_members")
    entities, count = _counted_refs(warning, "unserved_entities")
    caveats.append(CaveatFact(kind="coverage_gap", series=series, entities=entities, count=count))


def _un_unread_caveat(
    warning: Mapping[str, object],
    facts: ManifestFacts,
    _steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    if any(gap.get("code") == "un_system_unavailable" for gap in _origin_gaps(facts)):
        return
    entities, count = _counted_refs(warning, "unserved_entities")
    caveats.append(CaveatFact(kind="coverage_gap", entities=entities, count=count))


def _reporters_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    # The caveat points at the last sum step. With none it has nothing to point at.
    summed = [index for index, step in enumerate(steps) if step.op == _SUM_VARIABLES_OP]
    if not summed:
        raise _Unstated
    step = steps[summed[-1]].model_copy(update={"reporters_summed": True})
    steps[summed[-1]] = step
    caveat = CaveatFact(kind="reporters_summed", step=step.id)
    if caveat not in caveats:
        caveats.append(caveat)


def served_record(
    record: DescriptionRecord, *, warnings: Sequence[Mapping[str, object]]
) -> DescriptionRecord:
    """`record` with the reporter verdict `warnings` give, the warnings the version's manifest
    serves: a dataset version's stored warnings, a computed version's derived manifest warnings
    from its serving run row (`derived.served_run_warnings`). The warnings decide which kind
    the description states, as step members and as caveats, so the description and the manifest
    agree whoever wrote the record.

    Where the warnings have `reporters_summed`, the steps the record flags `reporters_summed`
    keep their flags, since the warning names no step and the run that flagged them knew which
    one summed; a record flagging none gets the flag on a dataset version's last sum step, as a
    mint states it, or on a computed version's last step, the step whose result is the frame.
    Each flagged step has a caveat pointing at it, and a record with no step to flag keeps the
    `reporters_summed` caveats it stores. Else, where they have `reporters_combined`, one caveat
    naming nothing counts its `reporting_organisation_count`, and a computed version's last step
    states the same count. Every other reporter flag, count and caveat gives way. A reporter
    caveat the served record states takes the place of a stored one, in order, and one with no
    stored place is appended. A record already stating the verdict is returned as it is. A pure
    function of the warnings, reading no frame. A record whose caveats are unknown keeps them
    unknown, and its steps are restated."""
    summed = any(warning.get("code") == REPORTERS_SUMMED for warning in warnings)
    combined = [] if summed else _combined_caveats(warnings)
    steps = [
        step.model_copy(
            update={
                "reporters_combined": MISSING,
                **({} if summed else {"reporters_summed": MISSING}),
            }
        )
        if step.reporters_combined is not MISSING
        or (not summed and step.reporters_summed is not MISSING)
        else step
        for step in record.steps or ()
    ]
    stated: list[CaveatFact] = []
    if summed:
        flagged = [
            index for index, step in enumerate(steps) if step.reporters_summed is not MISSING
        ]
        if not flagged:
            if record.computed is None:
                flagged = [i for i, step in enumerate(steps) if step.op == _SUM_VARIABLES_OP][-1:]
            elif steps:
                flagged = [len(steps) - 1]
            for index in flagged:
                steps[index] = steps[index].model_copy(update={"reporters_summed": True})
        stated = (
            [CaveatFact(kind="reporters_summed", step=steps[index].id) for index in flagged]
            if flagged
            else [c for c in record.caveats or () if c.kind == "reporters_summed"]
        )
    if combined:
        stated = combined
        if record.computed is not None and steps:
            steps[-1] = steps[-1].model_copy(update={"reporters_combined": combined[0].count})
    caveats = None if record.caveats is None else _in_stored_places(record.caveats, stated)
    served_steps = steps if record.steps is not None else None
    if caveats == record.caveats and served_steps == record.steps:
        return record
    version = lowest_schema_version(
        variables=record.variables,
        series=record.series,
        steps=served_steps or [],
        caveats=caveats or [],
    )
    return record.model_copy(
        update={
            "caveats": caveats,
            "steps": served_steps,
            "schema_version": max(record.schema_version, version),
        }
    )


def _in_stored_places(
    stored: Sequence[CaveatFact], stated: Sequence[CaveatFact]
) -> list[CaveatFact]:
    """`stored` with its reporter caveats replaced, in order, by `stated`: each stored one takes
    the next stated one or is dropped when none is left, and stated ones left over are
    appended."""
    pending = iter(stated)
    served: list[CaveatFact] = []
    for caveat in stored:
        if caveat.kind not in (_COMBINED, "reporters_summed"):
            served.append(caveat)
        elif (replacement := next(pending, None)) is not None:
            served.append(replacement)
    served.extend(pending)
    return served


def _combined_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    _steps: list[Step],
    _caveats: list[CaveatFact],
) -> None:
    """States nothing: a read states a dataset version's `reporters_combined` caveat from its
    stored warnings (`served_record`)."""


def _combined_caveats(warnings: Sequence[Mapping[str, object]]) -> list[CaveatFact]:
    """The `reporters_combined` caveat of a version whose `warnings` have that code, counting
    the reporting organisations its `reporting_organisation_count` states. It names nothing: it
    applies to the whole frame. A warning stated without a count of two or more gives none."""
    for warning in warnings:
        count = warning.get("reporting_organisation_count")
        if warning.get("code") == REPORTERS_COMBINED and isinstance(count, int) and count >= 2:
            return [CaveatFact(kind=_COMBINED, count=count)]
    return []


def _counted_refs(warning: Mapping[str, object], field: str) -> tuple[list[str], int | None]:
    """The bare dcids of the refs a warning's counted `field` includes, and how many it counts
    in all when it includes only some (`CountedRefsModel`). Raises `_Unstated` when the warning
    has no such field."""
    counted = cast("Mapping[str, object] | None", warning.get(field))
    if not counted or not counted.get("refs"):
        raise _Unstated
    refs = [_bare(ref) for ref in cast("Sequence[str]", counted["refs"])]
    total = cast(int, counted["count"])
    return refs, total if total > len(refs) else None


_STORED_WARNING_TRANSLATIONS: Mapping[str, _Translation] = {
    "stat_vars_summed": _summed_step,
    "facet_default_selected": _chosen_step,
    "currency_unmapped_omitted": _conversion_gap,
    "deflator_missing_omitted": _conversion_gap,
    "deflator_projected": _projected_caveat,
    "withheld_by_registry": _withheld_caveat,
    "un_system_unavailable": _un_unread_caveat,
    "reporters_summed": _reporters_caveat,
    "reporters_combined": _combined_caveat,
}
"""How a backfill states each code `WARNING_DESTINATIONS` routes to a step or caveat."""


# Variable facts


def variable_facts(
    *,
    definition: Mapping[str, object],
    trace: Mapping[str, object],
    code_index: CodeIndex,
    roles: Sequence[RoleFigure] | None,
) -> VariableFacts:
    """A `spec_` version's population, from its definition, its trace, the code index and the
    entities filling each role in its observation groups, `None` where nothing recorded them.

    `shape` keeps each member the identity's shape names, by its graph property, and
    `variable` the one variable the trace resolved, when it resolved one. The definition fixes each role it binds to one entity and each constraint its slots bind
    to one code. A role, fixed or open, is named by its graph property, which an identity's
    `entities` key resolves to through `declared_role_for`, as at mint. Every other role in `roles` is an open dimension, and so is every other
    constraint the variables declare. Roles come first, those the definition's entities name
    in its order and then the rest in `roles` order. Then the slots that leave their
    constraint open, in slot order; then the other constraints by name. A role's values
    count the variables with data that have each entity (`role_dimensions`). A slot bound to a
    code with descendants narrows its dimension `within` that code, and a slot bound to a set
    of two or more codes narrows it to that set (`within_set`). With `roles` `None`, each
    role the trace indicates the mint declared and the definition leaves open is a dimension whose
    values are unknown. A constraint's values count
    the variables with data that have each, or every resolved variable where the trace records
    no observation counts. When the index has none of the variables, `dimensions` has the
    role dimensions alone, and is `None` when there are none. A constraint dimension is
    `partial` when a variable with data is missing from the index.
    """
    identity = cast("Mapping[str, object]", definition["identity"])
    resolved = _resolved(trace)
    counts = [count for _, count in resolved]
    with_data = None if None in counts else sum(1 for count in counts if count)
    member_count = trace.get("family_member_count")
    admitted, admitted_from = (
        (member_count, "family_member_count")
        if isinstance(member_count, int)
        else (len(resolved), "resolved_variables")
    )
    counted = [ref for ref, count in resolved if count or with_data is None]
    rows = [row for ref in counted if (row := code_index.statvar_by_dcid(ref)) is not None]
    declared = _declared_roles(trace, roles or ())
    fixed, open_slots = _bindings(identity, code_index, declared=declared)
    role_dims = (
        role_dimensions(identity, roles)
        if roles is not None
        else _unread_role_dimensions(identity, declared)
    )
    dimensions = role_dims or None
    if any(code_index.statvar_by_dcid(ref) is not None for ref, _ in resolved):
        dimensions = [
            *role_dims,
            *_dimensions(
                rows,
                open_slots=open_slots,
                fixed={item.property for item in fixed},
                partial=len(rows) < len(counted),
            ),
        ]
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    denominator = bounded_text(_measurement_denominator(shape, trace))
    return VariableFacts(
        shape=[
            *(
                FixedValue(property=prop, value=value)
                for member, prop in _SHAPE_PROPERTIES.items()
                if (value := bounded_text(shape.get(member))) is not None
            ),
            *(
                [FixedValue(property=MEASUREMENT_DENOMINATOR, value=denominator)]
                if denominator is not None
                else []
            ),
        ],
        variable=bounded_text(resolved[0][0]) if len(resolved) == 1 else None,
        fixed=fixed,
        dimensions=dimensions,
        admitted_at_mint=admitted,
        admitted_from=admitted_from,
        with_data=with_data,
        family=minted_flow_family(identity, trace, code_index=code_index),
    )


def _measurement_denominator(
    shape: Mapping[str, object], trace: Mapping[str, object]
) -> str | None:
    """The `measurementDenominator` the identity's shape names, else the one every variable
    the trace resolved states (`dfo_data_tools.materialise.vocabulary.trace.stated_five_tuples`), else `None`. A shape
    whose denominator search left unresolved names none, and the trace's graph read of the
    variable states it (`PerCapita` for base Data Commons' per capita GDP)."""
    if isinstance(named := shape.get("measurement_denominator"), str):
        return named
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    stated = stated_five_tuples(entries)
    if not entries or len(stated) < len(entries):
        return None
    denominators = {five_tuple.measurement_denominator for five_tuple in stated.values()}
    return denominators.pop() if len(denominators) == 1 else None


def minted_flow_family(
    identity: Mapping[str, object], trace: Mapping[str, object], *, code_index: CodeIndex
) -> FlowFamily | None:
    """The flow family of a `spec_` version with `identity` and `trace` (`flow_family`), over
    the variables the trace resolved with data, or every resolved variable where it records
    no observation counts. `None` reads as `GENERIC_ROLE_WORDING`."""
    resolved = _resolved(trace)
    counts_known = all(count is not None for _, count in resolved)
    counted = [ref for ref, count in resolved if count or not counts_known]
    rows = [row for ref in counted if (row := code_index.statvar_by_dcid(ref)) is not None]
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    return flow_family(
        index=code_index,
        population_type=bounded_text(shape.get("population_type")),
        stat_vars=counted,
        members=[row.constraint_properties for row in rows],
    )


def _declared_roles(trace: Mapping[str, object], roles: Sequence[RoleFigure]) -> tuple[str, ...]:
    """The roles in the version's observation groups, else the roles its trace indicates the mint declared."""
    if roles:
        return tuple(figure.role for figure in roles)
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    declared = (cast("Sequence[str]", entry.get("roles", ())) for entry in entries)
    return tuple(dict.fromkeys(role for named in declared for role in named))


def _bindings(
    identity: Mapping[str, object], code_index: CodeIndex, *, declared: tuple[str, ...]
) -> tuple[list[FixedValue], dict[str, list[str]]]:
    """The values the identity fixes, in its order, and each slot it leaves open with the
    codes it narrows that slot to: one code with descendants, the two or more codes of a set,
    sorted, else none. A set of one code reads as that code bound alone. A role is named by
    the declared role its key resolves to, else by the key. Each property and ref passes
    through `bounded_text`, and one it leaves empty is left out."""
    fixed = [
        FixedValue(property=prop, value=value)
        for key, refs in cast("Mapping[str, Sequence[str]]", identity.get("entities", {})).items()
        if isinstance(refs, list)
        and len(refs) == 1
        and (prop := bounded_text(declared_role_for(key, declared) or key)) is not None
        and (value := bounded_text(refs[0])) is not None
    ]
    open_slots: dict[str, list[str]] = {}
    for slot in cast("Sequence[Mapping[str, object]]", identity.get("slots", ())):
        if (prop := bounded_text(slot["property"])) is None:
            continue
        binding = cast("Mapping[str, object]", slot.get("binding", {}))
        state = binding.get("state")
        ref = bounded_text(binding.get("ref"))
        refs = sorted(
            {
                bounded
                for member in cast("Sequence[object]", binding.get("refs", ()))
                if (bounded := bounded_text(member)) is not None
            }
        )
        if state == "set" and len(refs) == 1:
            state, ref = "value", refs[0]
        if state == "exact" and ref is not None:
            fixed.append(FixedValue(property=prop, value=ref))
        elif state == "value" and ref is not None:
            if len(code_index.expansion(ref)) > 1:
                open_slots[prop] = [ref]
            else:
                fixed.append(FixedValue(property=prop, value=ref))
        elif state == "set":
            open_slots[prop] = refs
        else:
            open_slots[prop] = []
    return fixed, open_slots


class UnrecordedSets(NamedTuple):
    """The sets a `spec_` record written before sets were recorded leaves out
    (`unrecorded_sets`)."""

    fills: dict[int, list[str]]
    """Each dimension the record holds without its set, by its position in
    `variables.dimensions`, with the set a fresh record narrows it to."""
    dropped: list[str]
    """Each property the definition narrows to a set that the record holds no dimension for,
    as a summed collapse made before sets were recorded sums the set's dimension away."""


def unrecorded_sets(
    record: DescriptionRecord, *, definition: Mapping[str, object], code_index: CodeIndex
) -> UnrecordedSets:
    """The sets `definition`, the `spec_` version's stored definition, narrows a dimension of
    `record` to that `record` does not have.

    A slot bound to a set of two or more codes narrows its dimension to that set, read as
    `variable_facts` reads it (`_bindings`). A dimension of that property with neither
    `within` nor `within_set` was recorded before sets were, and is in `fills`. A
    property with no dimension in a record with dimensions is in `dropped`. A record
    whose dimensions are unknown, or a computed one, leaves out none."""
    variables = record.variables
    if variables is None or variables.dimensions is None or record.computed is not None:
        return UnrecordedSets(fills={}, dropped=[])
    identity = cast("Mapping[str, object]", definition["identity"])
    _, open_slots = _bindings(identity, code_index, declared=())
    sets = {prop: refs for prop, refs in open_slots.items() if len(refs) > 1}
    fills = {
        position: sets[dimension.property]
        for position, dimension in enumerate(variables.dimensions)
        if dimension.property in sets
        and dimension.within is None
        and dimension.within_set is MISSING
    }
    held = {dimension.property for dimension in variables.dimensions}
    return UnrecordedSets(fills=fills, dropped=[prop for prop in sets if prop not in held])


def role_dimensions(
    identity: Mapping[str, object], roles: Sequence[RoleFigure]
) -> list[DimensionFacts]:
    """Each role in `roles` the identity does not bind to one entity, as an open dimension.

    An identity's `entities` key resolves to a role through `declared_role_for`, as at mint.
    The roles it names come first, in its order, then the rest in `roles` order. A role
    with more than `ROLE_VALUES_MAX` entities keeps those shared by the most variables, ties by
    ref, and is `partial`; each kept value's count is whole. A role whose name `bounded_text`
    would change is left out, as the record cannot name it.
    """
    held = {figure.role: figure for figure in roles}
    return [_role_dimension(held[role]) for role in _open_roles(identity, tuple(held))]


def _unread_role_dimensions(
    identity: Mapping[str, object], declared: Sequence[str]
) -> list[DimensionFacts]:
    """Each role in `declared` the identity does not bind to one entity, ordered as
    `role_dimensions` orders them, as an open dimension whose values are unknown."""
    return [
        DimensionFacts(
            property=role, within=None, values=None, undeclared_variables=0, partial=False
        )
        for role in _open_roles(identity, tuple(declared))
    ]


def _open_roles(identity: Mapping[str, object], roles: tuple[str, ...]) -> list[str]:
    """The roles of `roles` the identity does not bind to one entity: those its `entities`
    name, in its order, then the rest in `roles` order. A role whose name `bounded_text` would
    change is left out."""
    held = tuple(role for role in roles if bounded_text(role) == role)
    bound: dict[str, int | None] = {}
    entities = cast("Mapping[str, object]", identity.get("entities", {}))
    for key, refs in entities.items():
        if (role := declared_role_for(key, held)) is not None:
            bound[role] = len(refs) if isinstance(refs, list) else None
    ordered = [*bound, *(role for role in held if role not in bound)]
    return [role for role in ordered if bound.get(role) != 1]


def _role_dimension(figure: RoleFigure) -> DimensionFacts:
    ranked = sorted(figure.values, key=lambda value: (-value.variables, value.ref))
    kept = {
        ref: value.variables
        for value in ranked[:ROLE_VALUES_MAX]
        if (ref := bounded_text(_bare(value.ref))) is not None
    }
    return DimensionFacts(
        property=figure.role,
        within=None,
        values=[DimensionValue(value=ref, variables=kept[ref]) for ref in sorted(kept)],
        undeclared_variables=0,
        partial=len(figure.values) > ROLE_VALUES_MAX,
    )


def _dimensions(
    rows: Sequence[StatVarRow],
    *,
    open_slots: Mapping[str, list[str]],
    fixed: set[str],
    partial: bool,
) -> list[DimensionFacts]:
    declared = {prop for row in rows for prop in row.constraint_properties}
    unnamed = sorted(declared - fixed - set(open_slots))
    dimensions = []
    for prop in [*open_slots, *unnamed]:
        held: dict[str, int] = {}
        for row in rows:
            if (value := row.constraint_properties.get(prop)) is not None:
                held[value] = held.get(value, 0) + 1
        narrowed = open_slots.get(prop, [])
        dimensions.append(
            DimensionFacts(
                property=prop,
                within=narrowed[0] if len(narrowed) == 1 else None,
                within_set=narrowed if len(narrowed) > 1 else MISSING,
                values=[
                    DimensionValue(value=value, variables=count)
                    for value, count in sorted(held.items())
                ],
                undeclared_variables=sum(
                    1 for row in rows if prop not in row.constraint_properties
                ),
                partial=partial,
            )
        )
    return dimensions


def _resolved(trace: Mapping[str, object]) -> list[tuple[str, int | None]]:
    """Each resolved variable's bare dcid and observation count, `None` where the trace
    records none."""
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    resolved = []
    for entry in entries:
        count = entry.get("observation_count")
        resolved.append((_bare(cast(str, entry["ref"])), count if isinstance(count, int) else None))
    return resolved


# Observation-group facts


def series_facts(
    figures: SeriesFigures | SeriesCounts, *, rows: int | None, periods: int | None
) -> SeriesFacts:
    """A version's observation-group facts, from its statistics by observation group, or the counts from its group summary
    under its continuations (`SeriesSummary.counted`), and its row and period counts. Role
    names and source refs pass through `bounded_text`, since a published frame's cells have
    longer text than a record does."""
    return SeriesFacts(
        series=figures.series,
        rows=rows,
        periods=periods,
        span=None if figures.span is None else Span(start=figures.span[0], end=figures.span[1]),
        grain=figures.grain,
        latest_period=figures.latest_period,
        series_reaching_latest=figures.series_reaching_latest,
        entities_by_role=[
            RoleCount(role=role, entities=count.entities)
            for count in figures.entities_by_role
            if (role := bounded_text(count.role)) is not None
        ],
        by_source_unit=[
            SourceUnitCount(
                source=None if count.source is None else bounded_text(_bare(count.source)),
                unit=unit_from_cell(count.unit),
                series=count.series,
            )
            for count in figures.by_source_unit
        ],
        status=StatusCounts(
            estimated=figures.status.estimated, provisional=figures.status.provisional
        ),
    )


FIGURES_SLICE_ROWS = 5_000
"""The rows `frame_figures` computes statistics over at once: a slice holds at most this many
unless one `(stat_var, role cells)` group alone holds more, and a short slice may precede a
group longer than the bound. Two cases defeat the bound: a frame in which a group appears in
more than one run is folded in one pass, and group detection reads the `stat_var` and role
columns of the whole frame. Smaller slices lower the peak memory of the record build and add
per-slice time."""


def frame_figures(frame: Frame, *, lineage: FrameLineage) -> SeriesFigures:
    """The statistics by observation group for an `ops_` version's frame, folded as a mint folds its statistics
    tables, an observation group and the estimates continuing it counting once under the continuations its
    `lineage` stores (`FrameLineage.continuations`), as Presentation groups them.

    The statistics are computed over `_series_slices` of the frame and folded with no
    Parquet file, so one pass has at most one slice's rows in working memory; the numbers
    equal one pass over the whole frame. Two cases defeat the slicing: a frame in which a
    group appears in more than one run is folded in one pass (logged as
    `FIGURES_UNORDERED_EVENT`, only for a frame longer than `FIGURES_SLICE_ROWS`; a shorter
    frame folds in one pass before group detection runs), and group detection reads the
    `stat_var` and role columns of the whole frame."""
    return fold_series_figures(
        (
            compute_series_statistics_table(part)
            for part in _series_slices(frame, rows=FIGURES_SLICE_ROWS)
        ),
        continuing=continued_series_of_entries(lineage.continuations),
    )


def frame_summary(frame: Frame) -> SeriesSummary:
    """The summary by observation group for an `ops_` version's frame (`dfo_data_tools.materialise.frames.statistics.SeriesSummary`),
    computed over the slices `frame_figures` folds, so `frame_summary(frame).counted(continuing)`
    gives the numbers `frame_figures` gives under the lineage storing those continuations."""
    return summarise_series(
        compute_series_statistics_table(part)
        for part in _series_slices(frame, rows=FIGURES_SLICE_ROWS)
    )


def _series_slices(frame: Frame, *, rows: int) -> Iterator[Frame]:
    """`frame` in consecutive slices of at most `rows` rows, each cut where the
    `(stat_var, role cells)` group changes, so a group longer than `rows` is one slice.

    An observation group also uses unit, method and provenance to identify its rows, and a continuing row pairs
    with a row of the same group (`continued_series.continuation_leads`), so no observation groups and no
    continuation spans two slices. Slices keep the frame's row order, so the statistics rows of
    the slices, in order, are the rows of the whole frame in its order, and the fold
    (`fold_series_figures`) gives the same numbers.

    A canonical frame orders its rows by `collation_sort_keys` over `stat_var`, the role
    columns, then the rest of its grain (`grammar.derive_columns`), so each group's rows are
    contiguous. A publish checks that order when it hashes the frame (`frame_sha256`). Groups
    contiguous in any order slice alike, and the numbers stay in first-appearance order. A
    frame in which a group appears in more than one run is one slice."""
    table = frame.table
    count = table.num_rows
    if count <= rows:
        yield frame
        return
    starts = _group_starts(frame)
    if starts is None:
        logger.warning(
            "description record: a frame group appears in more than one run, "
            "computing figures in one pass rows=%d",
            count,
            extra={JSON_FIELDS_ATTR: {"event": FIGURES_UNORDERED_EVENT, "rows": count}},
        )
        yield frame
        return
    cut = 0
    while cut < count:
        end = int(starts[np.searchsorted(starts, cut + rows, side="right") - 1])
        if end <= cut:
            end = int(starts[np.searchsorted(starts, cut, side="right")])
        yield Frame(columns=frame.columns, table=table.slice(cut, end - cut))
        cut = end


def _group_starts(frame: Frame) -> np.ndarray | None:
    """The row positions where each `(stat_var, role cells)` group of `frame` starts, then
    its row count, or `None` when a group appears in more than one run (more runs than
    distinct group keys), the one case in which slicing would split a group. The whole-frame
    comparison arrays are freed on return, before the first slice is cut."""
    table = frame.table
    count = table.num_rows
    group_columns = frame.columns[: frame.columns.index(TIME_PERIOD_COLUMN)]
    keys = collation_sort_keys(table, group_columns)
    # Each row against the one before it: `same` where its group key is equal, compared
    # column by column.
    same = pa.repeat(pa.scalar(True), count - 1)
    for column in keys.columns:
        values = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        same = pc.and_(pc.equal(values.slice(1), values.slice(0, count - 1)), same)
    starts = np.concatenate(([0], pc.add(pc.indices_nonzero(pc.invert(same)), 1).to_numpy()))
    if keys.take(starts).group_by(keys.column_names).aggregate([]).num_rows < len(starts):
        return None
    return np.concatenate((starts, [count]))


def _period_count(table: pa.Table) -> int:
    """How many distinct `time_period` cells `table` has, a null counting as one."""
    return pc.count_distinct(table.column(TIME_PERIOD_COLUMN), mode="all").as_py()


def unit_from_cell(cell: str | Mapping[str, object] | None) -> Unit:
    """A frame `unit` cell's JSON form as a stored unit: a ref, a converted unit
    `{currency, prices, base_year, deflation_basis}`, or a composed unit whose sides may count
    a variable. A ref passes through `bounded_text`."""
    if cell is None:
        return None
    if isinstance(cell, str):
        ref = bounded_text(_bare(cell))
        return None if ref is None else SimpleUnit(ref=ref)
    if "numerator" in cell:
        return ComposedUnit(
            numerator=_unit_side(cell["numerator"]), denominator=_unit_side(cell["denominator"])
        )
    return SimpleUnit.model_validate(dict(cell))


def _unit_side(side: object) -> SimpleUnit | VariableSide:
    if isinstance(side, str):
        return SimpleUnit(ref=bounded_text(_bare(side)) or _bare(side))
    side = cast("Mapping[str, object]", side)
    if "stat_var" in side:
        return VariableSide(stat_var=_bare(cast(str, side["stat_var"])))
    return SimpleUnit.model_validate(dict(side))


# Steps and caveats at mint


def mint_steps(
    *,
    trace: Mapping[str, object],
    definition: Mapping[str, object],
    deflation_basis: DeflationBasis | None = None,
) -> list[Step]:
    """The DFO's choices at the mint of a version with `trace` and `definition`, in order:
    each source chosen by the default policy over disagreeing candidates, naming the others in
    rank order where the trace records them (`trace.choices`), then each observation group the same
    source's estimates continue, with the continuing method and the periods it supplies
    (`trace.continuations`), then each unit stated where the source states none, once per unit,
    reason and `statType` (`trace.stated_units`), then each conversion with what it left out
    (`left_out`), into the unit `definition` requests, deflated by `deflation_basis`'s prices
    when that unit's prices are constant (`shared_deflation_basis`)."""
    others_by_axis = {
        cast(str, choice["axis"]): [
            StepRef(ref=_bare(ref))
            for candidate in cast("Sequence[Mapping[str, object]]", choice["candidates"])[1:]
            if isinstance(ref := candidate.get("ref"), str)
        ]
        for choice in cast("Sequence[Mapping[str, object]]", trace.get("choices", ()))
    }
    steps: list[Step] = []
    for facet in cast("Sequence[Mapping[str, object]]", trace.get("facets", ())):
        if (
            facet.get("basis") == "deployment_fallback"
            and facet.get("selection_reason") == _CHOSEN_OVER_DISAGREEMENT
            and isinstance(ref := facet.get("ref"), str)
        ):
            others = others_by_axis.get(cast(str, facet.get("axis")), [])
            steps.append(
                Step(
                    id=_next_step_id(steps),
                    op=_CHOOSE_SOURCE_OP,
                    policy=_CHOOSE_SOURCE_POLICY,
                    choice=Choice(
                        chosen=StepRef(ref=_bare(ref)),
                        others=others[:_MAX_CHOICE_OTHERS],
                        ranking=list(CHOICE_RANKING),
                    ),
                )
            )
    for continuation in cast("Sequence[Mapping[str, object]]", trace.get("continuations", ())):
        steps.append(
            Step(
                id=_next_step_id(steps),
                op=CONTINUE_SERIES_OP,
                policy=_CONTINUE_SERIES_POLICY,
                params={"method": continuation["method"], "periods": continuation["periods"]},
            )
        )
    stated_units = dict.fromkeys(
        (cast(str, entry["unit"]), cast(str, entry["reason"]), cast(str, entry["stat_type"]))
        for entry in cast("Sequence[Mapping[str, object]]", trace.get("stated_units", ()))
    )
    for unit, reason, stat_type in stated_units:
        steps.append(
            Step(
                id=_next_step_id(steps),
                op=_STATE_UNIT_OP,
                policy=_STATE_UNIT_POLICY,
                params={"reason": reason, "stat_type": stat_type},
                unit=SimpleUnit(ref=unit, label=stated_unit_label(unit) or MISSING),
            )
        )
    target = _conversion_target(definition, deflation_basis=deflation_basis)
    for entry in cast("Sequence[Mapping[str, object]]", trace.get("conversion") or ()):
        members = cast("Sequence[Mapping[str, object]]", entry.get("members", ()))
        native = {cast(str, member["native_unit"]) for member in members}
        step = Step(id=_next_step_id(steps), op=_CONVERT_OP, policy=_CONVERT_POLICY)
        update: dict[str, object] = {}
        if len(native) == 1:
            update["converted_from"] = SimpleUnit(ref=_bare(native.pop()))
        if target is not None:
            update["unit"] = target
        if left_out := entry.get("left_out"):
            update["left_out"] = [
                LeftOut.model_validate(item)
                for item in cast("Sequence[Mapping[str, object]]", left_out)
            ]
        steps.append(step.model_copy(update=update) if update else step)
    return steps


def _mint_caveats(facts: ManifestFacts, steps: Sequence[Step]) -> list[CaveatFact]:
    """Values a conversion priced from a projected rate or deflator are estimated. A
    conversion that left data out leaves a coverage gap pointing at it: one whose step counts
    what it left out, and every conversion of a version whose trace predates those counts and
    whose warnings name a conversion gap. Each place a national-currency binding served no row
    at is a coverage gap, one per role and reason (`trace.coverage_gaps`), and so are the places
    a registry withholding or an unanswered UN read left without data (`trace.origin_gaps`),
    naming the variable a withholding names."""
    trace = facts.trace
    conversions = [step for step in steps if step.op == _CONVERT_OP]
    entries = cast("Sequence[Mapping[str, object]]", trace.get("conversion") or ())
    caveats = [
        CaveatFact(kind="estimated", step=step.id, count=projected)
        for step, entry in zip(conversions, entries, strict=True)
        if (projected := cast("Mapping[str, int]", entry.get("projected", {})).get("count"))
    ]
    codes = {cast(str, warning["code"]) for warning in facts.warnings}
    counted = any("left_out" in entry for entry in entries)
    caveats.extend(
        CaveatFact(kind="coverage_gap", step=step.id)
        for step in conversions
        if (isinstance(step.left_out, list) and step.left_out)
        or (not counted and codes.intersection(_CONVERSION_GAP_CODES))
    )
    caveats.extend(
        _entities_caveat(cast("Sequence[str]", gap["entities"]))
        for gap in cast("Sequence[Mapping[str, object]]", trace.get("coverage_gaps", ()))
    )
    caveats.extend(
        _entities_caveat(
            cast("Sequence[str]", gap["entities"]),
            series=[_bare(variable)] if isinstance(variable := gap.get("variable"), str) else [],
        )
        for gap in _origin_gaps(facts)
    )
    return caveats


def _origin_gaps(facts: ManifestFacts) -> Sequence[Mapping[str, object]]:
    """The places the origin reads found the answer has no data at (`trace.origin_gaps`)."""
    return cast("Sequence[Mapping[str, object]]", facts.trace.get("origin_gaps", ()))


def _entities_caveat(entities: Sequence[str], *, series: Sequence[str] = ()) -> CaveatFact:
    """A coverage gap naming every one of `entities` by bare dcid. They are places the request
    named, so the trace with them bounds the caveat; the composer serves up to 50 and
    counts the rest."""
    return CaveatFact(
        kind="coverage_gap",
        series=list(series),
        entities=[_bare(entity) for entity in entities],
    )


def shared_deflation_basis(series: SeriesFacts) -> DeflationBasis | None:
    """Whose prices deflated every constant-price converted unit `series` counts, or `None`
    when those units name different bases, or none."""
    bases = {
        count.unit.deflation_basis
        for count in series.by_source_unit or ()
        if isinstance(count.unit, SimpleUnit)
        and count.unit.currency is not MISSING
        and count.unit.prices == "constant"
    }
    if len(bases) != 1:
        return None
    (basis,) = bases
    return None if basis is MISSING else basis


def stored_unit_request(definition: Mapping[str, object]) -> Mapping[str, object] | None:
    """The unit request a stored definition's identity binds on its `unit` facet, `None`
    when it binds none."""
    identity = cast("Mapping[str, object]", definition.get("identity", {}))
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets", {}))
    request = facets.get("unit", {}).get("request")
    return cast("Mapping[str, object]", request) if isinstance(request, Mapping) else None


def _conversion_target(
    definition: Mapping[str, object], *, deflation_basis: DeflationBasis | None
) -> SimpleUnit | None:
    """The unit the definition asks values converted into (`stored_unit_request`), where it
    names an ISO 4217 currency, deflated by `deflation_basis`'s prices when they are
    constant. A currency keyed by role names no one unit."""
    request = stored_unit_request(definition)
    if request is None:
        return None
    currency = request.get("currency")
    if not (isinstance(currency, str) and len(currency) == 3 and currency.isupper()):
        return None
    unit = {key: request[key] for key in ("currency", "prices", "base_year") if key in request}
    if deflation_basis is not None and unit.get("prices") == "constant":
        unit["deflation_basis"] = deflation_basis
    return SimpleUnit.model_validate(unit)


def _next_step_id(steps: Sequence[Step]) -> str:
    return f"m{len(steps) + 1}"


# Computed facts


def computed_inputs(steps: Sequence[Step]) -> list[InputVersion]:
    """The versions a computed version was computed from: each version its `retrieve` steps
    name, once, in step order, with the id and label of the first step naming it."""
    retrieved: dict[str, InputVersion] = {}
    for step in steps:
        if step.op == _RETRIEVE_OP and isinstance(step.input, VersionRef):
            ref = step.input
            retrieved.setdefault(
                ref.content_version,
                InputVersion.model_validate(ref.model_dump(exclude={"at_mint"})),
            )
    return list(retrieved.values())


def _step_caveats(steps: Sequence[Step]) -> list[CaveatFact]:
    """A `coverage_gap` caveat pointing at each step that left data out for a gap
    (`_left_out_gap`), then a `reporters_summed` caveat pointing at each step that summed the
    rows of several reporting organisations (`_reporter_caveats`)."""
    return [
        *(
            CaveatFact(kind="coverage_gap", step=step.id)
            for step in steps
            if isinstance(step.left_out, list)
            and any(_left_out_gap(step, gap) for gap in step.left_out)
        ),
        *_reporter_caveats(steps),
    ]


def _left_out_gap(step: Step, left_out: LeftOut) -> bool:
    """Whether `left_out`, what `step` left out, is a gap in the data. Every reason is but
    one: the party totals a ranking leaves out of a role it ranks (`rank_by`) when the ranked
    data is known to lack no member of them that the ranking does not rank and no total of
    them has an undeclared group (`unranked_members` and `undeclared_totals` both 0). Data
    covering every party of the role ("all providers to Kenya") lacks none, since a member with
    no row gave nothing. Leaving such a total out keeps a figure from counting twice and
    leaves out no row a ranked party has. A total the data names beside part of its members
    ("DAC countries" beside the United Kingdom and France alone) counts unranked members,
    and its absent members' rows are gone. A total with no declared group has unknown
    members, some of whose rows may be gone. A step that did not count, as one built with no
    code index, states neither count and raises the caveat, since its coverage is unknown. A
    total left out of any other role, such as one pooled under each ranked entity beside part
    of its members, had rows no kept row has, and so did an unallocated residual."""
    if left_out.reason != _PARTY_TOTAL_REASON or step.op != _RANK_OP:
        return True
    ranked = step.params.get("rank_by") if isinstance(step.params, dict) else None
    if not (isinstance(ranked, list) and left_out.role in ranked):
        return True
    return left_out.unranked_members != 0 or left_out.undeclared_totals != 0


def _reporter_caveats(steps: Sequence[Step]) -> list[CaveatFact]:
    """A `reporters_summed` caveat pointing at each of `steps` that states
    `Step.reporters_summed`. No record stores the `reporters_combined` caveat: a read states it
    (`served_record`)."""
    return [
        CaveatFact(kind="reporters_summed", step=step.id)
        for step in steps
        if step.reporters_summed is not MISSING
    ]


def composed_variables(
    entries: Sequence[Mapping[str, object]] | None,
) -> list[ComposedVariable] | None:
    """The composed variables a publish described, by bare dcid; `None` when it described
    none."""
    if not entries:
        return None
    return [
        ComposedVariable(
            variable=_bare(cast(str, entry["stat_var"])),
            relation=cast(str, entry["relation"]),
            first=[_bare(ref) for ref in cast("Sequence[str]", entry["first"])],
            second=[_bare(ref) for ref in cast("Sequence[str]", entry["second"])],
        )
        for entry in entries
    ]


# Evidence


def source_evidence(citation: Mapping[str, object]) -> list[SourceEvidence]:
    """Each cited source once, in citation order, with its name, licence, and the download
    date and pipeline steps of the documentation the mint read. A source the mint read no
    documentation for has neither."""
    seen: set[str] = set()
    sources = []
    for source in cast("Sequence[Mapping[str, object]]", citation.get("sources", ())):
        ref = cast(str, source["ref"])
        if ref in seen:
            continue
        seen.add(ref)
        documentation = cast("Mapping[str, object] | None", source.get("documentation"))
        sources.append(
            SourceEvidence(
                ref=ref,
                name=bounded_text(source.get("label")),
                licence=bounded_text(source.get("license")),
                downloaded=None
                if documentation is None
                else _leading_date(documentation.get("last_update")),
                pipeline_steps=None
                if documentation is None
                else _pipeline_steps(
                    cast(
                        "Sequence[Mapping[str, object]]",
                        documentation.get("transformation_log", ()),
                    )
                ),
            )
        )
    return sources


def named_refs(record: DescriptionRecord, *, dimension_values: bool = True) -> list[str]:
    """The dcids a record's facts name, sorted: its one variable, fixed values, dimension
    values and the codes they narrow to, the refs inside its steps and the entities their
    sides contain or are narrowed to (`bound_entities`), the variables a unit counts, such as
    the population of a per-capita denominator, and the observation groups and entities its caveats
    name. Without `dimension_values` a dimension names only the codes it narrows to."""
    refs: set[str] = set()
    if (variables := record.variables) is not None:
        if variables.variable is not None:
            refs.add(variables.variable)
        refs.update(item.value for item in variables.fixed)
        for dimension in variables.dimensions or []:
            if dimension_values:
                refs.update(value.value for value in dimension.values or ())
            refs.update(dimension.narrowed_to)
    refs.update(step_named_refs(record))
    units: list[Unit] = [count.unit for count in record.series.by_source_unit or []]
    for step in record.known_steps:
        units.extend(unit for unit in (step.unit, step.converted_from) if unit is not MISSING)
    for unit in units:
        if isinstance(unit, ComposedUnit):
            refs.update(
                side.stat_var
                for side in (unit.numerator, unit.denominator)
                if isinstance(side, VariableSide)
            )
    for caveat in record.caveats or []:
        refs.update(caveat.series)
        refs.update(caveat.entities)
    return sorted(refs)


def step_named_refs(record: DescriptionRecord) -> list[str]:
    """The dcids a record's steps name, each once, in step order and then in each step's local
    order: the source a step chose, then the sources it chose over, the variables it summed,
    then the entities present on, or selected for, its sides (`bound_entities`). A step's sentence
    names its first refs first, so a read capped in this order keeps the refs the text
    names."""
    refs: dict[str, None] = {}
    for step in record.known_steps:
        refs.update(dict.fromkeys(ref.ref for ref in _step_refs(step)))
        refs.update(dict.fromkeys(bound_entities(step)))
    return list(refs)


def graph_named_refs(
    record: DescriptionRecord,
    *,
    inputs: Sequence[DescriptionRecord],
    index: CodeIndex,
    indexed: Vocabulary,
    dimension_values: bool = True,
) -> set[str]:
    """The dcids a description of `record` labels from a graph read: those its facts name
    (`named_refs`) and the fixed and dimension properties of its variables that the code index
    does not word (`unlabelled`), with the refs each of `inputs`, the records of the versions
    `record` was computed from, names in its title (`title_named`). `indexed` is a vocabulary
    of the code index's words alone.

    The Datasets description door reads every one. The presentation frame store reads them
    without `dimension_values`: a card labels only the dimension values it draws, which are
    the frame's cells, so the door's set has the frame store's."""
    variables = record.variables
    properties = (
        []
        if variables is None
        else [
            *(fixed.property for fixed in variables.fixed),
            *(dimension.property for dimension in variables.dimensions or []),
        ]
    )
    named = unlabelled(
        named_refs(record, dimension_values=dimension_values),
        properties,
        index=index,
        indexed=indexed,
    )
    return named.union(*(title_named(held, index=index, indexed=indexed) for held in inputs))


def title_refs(record: DescriptionRecord) -> list[str]:
    """The dcids a record's title names (`dfo_data_tools.description.text.compose.version_title`), sorted: its
    one variable, fixed values and the codes its dimensions narrow to. A computed version's
    title names its inputs by their versions' titles, so it names no dcid."""
    if (variables := record.variables) is None or record.computed is not None:
        return []
    refs = {item.value for item in variables.fixed}
    refs.update(code for dimension in variables.dimensions or [] for code in dimension.narrowed_to)
    if variables.variable is not None:
        refs.add(variables.variable)
    return sorted(refs)


def title_named(record: DescriptionRecord, *, index: CodeIndex, indexed: Vocabulary) -> set[str]:
    """The dcids a graph read labels for the record's title (`title_refs`): its variable,
    fixed values and the codes its dimensions narrow to, with the properties of those values,
    less what the code index words (`unlabelled`). A computed version's title names its inputs
    by their titles alone, so it names none."""
    variables = record.variables
    properties = (
        []
        if variables is None or record.computed is not None
        else [
            *(fixed.property for fixed in variables.fixed),
            *(d.property for d in variables.dimensions or [] if d.narrowed_to),
        ]
    )
    return unlabelled(title_refs(record), properties, index=index, indexed=indexed)


def unlabelled(
    refs: Iterable[str], properties: Iterable[str], *, index: CodeIndex, indexed: Vocabulary
) -> set[str]:
    """The `refs` the code index does not give any label, and the `properties` no role, code system or
    measure axis names. `indexed` is a vocabulary of the code index's words alone."""
    return {dcid for dcid in refs if index.code_by_dcid(dcid) is None} | {
        prop
        for prop in properties
        if axis_for_role(prop) is None and indexed.axis_name(prop) is None
    }


def with_labels(
    record: DescriptionRecord, labels: Mapping[str, str], *, read: datetime.date
) -> DescriptionRecord:
    """`record` with the label, read on `read`, of each dcid its facts name that `labels`
    matches and its evidence does not. A label that is empty once its U+0000 characters are
    gone is left out."""
    held = {label.ref for label in record.evidence.labels or []}
    added = [
        LabelEvidence(ref=ref, label=label, read=read)
        for ref in named_refs(record)
        if ref not in held and (label := bounded_text(labels.get(ref))) is not None
    ]
    if not added:
        return record
    evidence = record.evidence.model_copy(
        update={
            "labels": sorted([*(record.evidence.labels or []), *added], key=lambda label: label.ref)
        }
    )
    return record.model_copy(update={"evidence": evidence})


def _step_refs(step: Step) -> Iterable[StepRef]:
    if isinstance(step.choice, Choice):
        yield step.choice.chosen
        yield from step.choice.others
    if isinstance(step.summed, Summed):
        yield from step.summed.variables


@cache
def method_status_build() -> str:
    """The content hash of the packaged measurement-method classification that status counts
    are read through."""
    data = (
        importlib.resources.files(_METHOD_STATUS_PACKAGE) / "data" / _METHOD_STATUS_FILE
    ).read_bytes()
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _index_stamp(code_index: CodeIndex) -> CodeIndexStamp:
    """`dfo_data_tools.indexes.code_index`'s stamp, with the bound release's read time as its `exported_at`."""
    stamp = code_index.stamp
    return CodeIndexStamp(
        content_hash=stamp.content_hash,
        exported_at=current_release().exported_at,
        graph_endpoint=stamp.graph_endpoint,
    )


def _trace_index_stamp(trace: Mapping[str, object]) -> CodeIndexStamp | None:
    stamp = trace.get("code_index_stamp")
    return None if stamp is None else CodeIndexStamp.model_validate(stamp)


def _manifest_facts(version: VersionRecord) -> ManifestFacts:
    if not isinstance(version.facts, ManifestFacts):
        raise ValueError(f"{version.subject_id} holds no dataset version's facts")
    return version.facts


def _coverage_rows(coverage: Mapping[str, object]) -> int | None:
    rows = coverage.get("rows")
    return rows if isinstance(rows, int) else None


def _coverage_years(coverage: Mapping[str, object]) -> int | None:
    for dimension in cast("Sequence[Mapping[str, object]]", coverage.get("dimensions", ())):
        if dimension.get("label") == _YEARS_DIMENSION and isinstance(
            count := dimension.get("count"), int
        ):
            return count
    return None


def _leading_date(value: object) -> datetime.date | None:
    """The calendar date a documentation date starts with, or `None` when it starts with
    none."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.date.fromisoformat(value[:10])
    except ValueError:
        return None


def bounded_text(value: object, *, limit: int = TEXT_MAX_LENGTH) -> str | None:
    """`value` as a record stores text read at mint: without its U+0000 characters, clipped
    to `limit` characters ending in "…" when longer, and `None` when it is not text or contains
    nothing else. Every text the builders copy in passes through here, so text read from the
    graph or a source's document can never fail the record, whose insert would roll back
    the version row."""
    if not isinstance(value, str) or not (text := value.replace("\x00", "")):
        return None
    return clipped(text, limit=limit)


def _pipeline_steps(log: Sequence[Mapping[str, object]]) -> list[PipelineStep]:
    """The source pipeline's steps as the mint read them. A step without a title is left
    out, and one without a description reads as its title."""
    steps = []
    for entry in log:
        if (title := bounded_text(entry.get("transformation"))) is None:
            continue
        description = bounded_text(entry.get("description"), limit=LONG_TEXT_MAX_LENGTH)
        steps.append(PipelineStep(title=title, description=description or title))
    return steps


def _bare(ref: str) -> str:
    return ref.removeprefix(_DCID_PREFIX)
