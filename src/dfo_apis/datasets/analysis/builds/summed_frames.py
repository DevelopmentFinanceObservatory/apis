"""Sums the rows of stored frames, working on frames alone.

Some reads take their version's canonical frame summed as v1 renders the same `groupby`
(`grouped_frame`): a root read summed over statistical variables, an input whose lines keep a slot,
an `aggregate` by a role at a level or by a code column the input leaves out, and an input with
several statistical variables under any step but a `filter`. Each kept axis is then a
`stat_var_<axis>` column rolled up to its level. `summed_roots.SummedRoot` says which rows of a
version are summed together.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
)

from dfo_analysis_engine.kernel.columnar import group_rows
from dfo_analysis_engine.kernel.memberships import Amounts
from dfo_analysis_engine.run.amounts import NOT_KNOWN, summed_from
from dfo_apis.datasets.analysis.builds.variable_measures import distinct_cells
from dfo_apis.datasets.analysis.runner.planning import role_columns
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
)
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
    levels_in_frame,
    roll_up_levels,
)
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.datasets.render.collapse import (
    KEPT_AXIS_PREFIX,
    GroupbyCollapseRendering,
)
from dfo_apis.datasets.render.reshape import (
    RenderReads,
    entity_roles,
    frame_rows,
    reshape_frame,
    reslice_chunks,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
)

TOTAL = {"by": [TIME_PERIOD_COLUMN], "op": "sum"}
"""The sum of every statistical variable, which v1 reads a root of several with
(`analysis_roots.implied_groupby`)."""


def keeping_apart(index: CodeIndex, by: Collection[str]) -> CodeIndex:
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


def rows_under(frame: Frame, refs: Collection[str]) -> Frame:
    """The rows of `frame` under the statistical variables `refs`."""
    named = frame.table.column(STAT_VAR_WORD).cast(pa.string())
    table = frame.table.filter(pc.is_in(named, value_set=pa.array(refs, pa.string())))
    return Frame.from_table(columns=frame.columns, table=table)


def stacked(tables: Sequence[pa.Table], *, roles: Collection[str]) -> Frame:
    """One frame of the rows of `tables`. A column that one table lacks is null in its rows."""
    table = pa.concat_tables(
        [table.drop([STATUS_COLUMN]) for table in tables], promote_options="permissive"
    )
    return build_frame_from_arrow(table, role_keys=list(roles))


def lines_with_rows(frame: Frame, by: Collection[str], *, names: Mapping[str, str]) -> Frame:
    """One row of `frame` for each line and period. It has no code column outside `by`, and is under
    the name that `names` gives its statistical variable. A latest period is counted over the lines
    that have a row in it, so each row takes the value of the first of those it stands for."""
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


def one_row_a_line(frame: Frame) -> bool:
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
        As `collapsed`.
    """
    return collapsed(
        frame, groupby=groupby, code_index=code_index, subject_id=subject_id, coverage=None
    ).frame


def collapsed(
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
    statistical variables the definition resolved to, whether or not they have rows in `frame`.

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
        resolved_stat_var_refs=sorted({*distinct_cells(table, STAT_VAR_WORD), *resolved}),
        provenance_refs=distinct_cells(table, "provenance"),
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
    named for the dataset, so the same data in two datasets compares equal only by the variables of
    the stored rows. `apart` gives the variables that each name of a measure summed apart stands
    for."""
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
    names = distinct_cells(summed.table, STAT_VAR_WORD)
    if len(names) < 2:
        return summed_from(summed, stored, coded=table)
    named = {ref: name for name in names for ref in apart.get(bare_dcid(name), ())}
    refs = table.column(STAT_VAR_WORD).cast(pa.string()).combine_chunks().dictionary_encode()
    labels = [named.get(ref, ref) for ref in refs.dictionary.to_pylist()]
    label = pa.array(labels, pa.string()).take(refs.indices)
    table = table.append_column(_SUMMED_AS, label)
    return summed_from(summed, stored, coded=table, named=_SUMMED_AS)


__all__ = [
    "TOTAL",
    "collapsed",
    "grouped_frame",
    "keeping_apart",
    "lines_with_rows",
    "one_row_a_line",
    "rows_under",
    "stacked",
    "summed_amounts",
]
