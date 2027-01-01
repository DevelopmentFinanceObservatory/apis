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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

import pyarrow as pa
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    Frame,
    frame_sha256,
)
from pydantic import MISSING

from dfo_apis.datasets.frames.groupby import selected_contributors
from dfo_apis.datasets.models.options import GroupbyOptions
from dfo_apis.datasets.versions.manifests.description_facts import (
    AXIS_COLUMN_PREFIX,
    CHOOSE_SOURCE_OP,
    COMBINED,
    CONVERT_OP,
    MAX_SUMMED_NAMED,
    SUM_VARIABLES_OP,
    SUM_VARIABLES_POLICY,
    WARNING_DESTINATIONS,
    YEARS_DIMENSION,
    bare,
    bounded_text,
    frame_figures,
    frame_summary,
    period_count,
    resolved_variables,
    role_dimension,
    series_facts,
    variable_facts,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    composed_variables,
    computed_inputs,
    coverage_rows,
    coverage_years,
    index_stamp,
    manifest_facts,
    method_status_build,
    mint_caveats,
    mint_steps,
    named_refs,
    next_step_id,
    origin_gaps,
    reporter_caveats,
    shared_deflation_basis,
    source_evidence,
    step_caveats,
    trace_index_stamp,
    with_labels,
)
from dfo_apis.datasets.wire.records.versions import VersionRecord
from dfo_apis.datasets.wire.warnings import REPORTERS_COMBINED, REPORTERS_SUMMED
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.version_facts import FrameLineage, ManifestFacts
from dfo_data_tools.description.records.facts import (
    Basis,
    Builds,
    CaveatFact,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    FixedValue,
    InputVersion,
    RoleCount,
    SeriesFacts,
    StatusCounts,
    VariableFacts,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import (
    Step,
    StepRef,
    Summed,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.statistics import (
    RoleFigure,
    SeriesFigures,
    SeriesSummary,
)
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_entries
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN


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
    facts = manifest_facts(version)
    trace = facts.trace
    variables = variable_facts(
        definition=facts.definition,
        trace=trace,
        code_index=code_index,
        roles=figures.entities_by_role,
    )
    series = series_facts(
        figures,
        rows=coverage_rows(facts.coverage),
        periods=coverage_years(facts.coverage) if figures.grain == "year" else None,
    )
    steps = mint_steps(
        trace=trace, definition=facts.definition, deflation_basis=shared_deflation_basis(series)
    )
    caveats = mint_caveats(facts, steps)
    return DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=variables, series=series, steps=steps, caveats=caveats
        ),
        basis="mint",
        index_stamp=index_stamp(code_index) if variables.dimensions is not None else None,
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
                code_index=trace_index_stamp(trace),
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
    facts = manifest_facts(collapsed)
    if collapsed.subject_id != base.id:
        raise ValueError(f"{collapsed.subject_id} collapses no version of {base.id}")
    return _collapsed(
        base,
        facts,
        content_version=collapsed.content_version,
        series=series_facts(
            figures,
            rows=coverage_rows(facts.coverage),
            periods=coverage_years(facts.coverage) if figures.grain == "year" else None,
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
    for the sum, then the `reporters_summed` caveat the sum step gives (`step_caveats`). Any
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
                *reporter_caveats(steps[-1:]),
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
                for name in (dimension.property, f"{AXIS_COLUMN_PREFIX}{dimension.property}")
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
                else role_dimension(figure)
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
        id=next_step_id(steps),
        op=SUM_VARIABLES_OP,
        policy=SUM_VARIABLES_POLICY,
        summed=Summed(
            count=len(summed),
            variables=[StepRef(ref=ref) for ref in summed[:MAX_SUMMED_NAMED]],
        ),
        reporters_summed=True if reporters_summed else MISSING,
    )
    return [*steps, sum_step]


def summed_refs(trace: Mapping[str, object]) -> list[str]:
    """The variables a collapse of a version with `trace` sums: those with data in it."""
    return [ref for ref, count in resolved_variables(trace) if count]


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
        summed_refs(manifest_facts(version).trace),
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
        periods=period_count(table),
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
            caveats=None if steps is None else step_caveats(steps),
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
        caveats=None if steps is None else step_caveats(steps),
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
                periods=period_count(table),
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
        index_stamp=index_stamp(code_index) if variables.dimensions is not None else None,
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
                code_index=trace_index_stamp(trace),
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
        if dimension.get("label") != YEARS_DIMENSION
    ]
    if statistics is None:
        return _UNKNOWN_SERIES.model_copy(
            update={
                "series": series,
                "rows": coverage_rows(facts.coverage),
                "entities_by_role": roles,
            }
        )
    figured = series_facts(
        statistics,
        rows=coverage_rows(facts.coverage),
        periods=coverage_years(facts.coverage) if grain == "year" else None,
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
    (`trace.origin_gaps`), as `mint_caveats` reads them. A code routed to a gap, diagnostics or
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
    caveats = mint_caveats(facts, steps)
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
    if any(step.op == SUM_VARIABLES_OP for step in steps):
        return
    summed = summed_refs(facts.trace)
    count = warning.get("contributing_member_count")
    steps.append(
        Step(
            id=next_step_id(steps),
            op=SUM_VARIABLES_OP,
            policy=SUM_VARIABLES_POLICY,
            summed=Summed(
                count=count if isinstance(count, int) else len(summed),
                variables=[StepRef(ref=ref) for ref in summed[:MAX_SUMMED_NAMED]],
            ),
        )
    )


def _chosen_step(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if not any(step.op == CHOOSE_SOURCE_OP for step in steps):
        raise _Unstated


def _conversion_gap(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    # `mint_caveats` points a coverage gap at each conversion step for these codes.
    if not any(step.op == CONVERT_OP for step in steps):
        raise _Unstated


def _projected_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    conversions = [step.id for step in steps if step.op == CONVERT_OP]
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
    if any(gap.get("code") == "withheld_by_registry" for gap in origin_gaps(facts)):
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
    if any(gap.get("code") == "un_system_unavailable" for gap in origin_gaps(facts)):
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
    summed = [index for index, step in enumerate(steps) if step.op == SUM_VARIABLES_OP]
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
                flagged = [i for i, step in enumerate(steps) if step.op == SUM_VARIABLES_OP][-1:]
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
        if caveat.kind not in (COMBINED, "reporters_summed"):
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
            return [CaveatFact(kind=COMBINED, count=count)]
    return []


def _counted_refs(warning: Mapping[str, object], field: str) -> tuple[list[str], int | None]:
    """The bare dcids of the refs a warning's counted `field` includes, and how many it counts
    in all when it includes only some (`CountedRefsModel`). Raises `_Unstated` when the warning
    has no such field."""
    counted = cast("Mapping[str, object] | None", warning.get(field))
    if not counted or not counted.get("refs"):
        raise _Unstated
    refs = [bare(ref) for ref in cast("Sequence[str]", counted["refs"])]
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


# Observation-group facts


# Steps and caveats at mint


# Computed facts


# Evidence
