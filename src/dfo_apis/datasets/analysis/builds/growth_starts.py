"""Where a `growth` that states no `from` starts: the oldest period at which at least half the lines
of its input have a value. The input's rows are read, priced and released before the tree is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
)

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import AnalysisRefused, PeriodReversed, Refusal
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    growth_inputs,
    input_read,
    path_to,
    subtree_plan,
)
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Permit,
)
from dfo_apis.datasets.analysis.runner.planning import column_for, role_columns
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable


def growth_starts(
    definition: Mapping[str, Any],
    *,
    recorded: Mapping[str, str],
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    source: StoredVersions,
    permit: Permit,
    ledger: ByteLedger | None,
) -> dict[str, str]:
    """The start of each such `growth`, by step: the `recorded` one, else that of its input.

    Raises:
        PeriodReversed: A `growth` ends at or before the year its input starts.
        DefinitionNotBuildable: A line's role word names no column, or no period reaches half.
    """
    starts = dict(recorded)
    of_input: dict[str, str] = {}
    for step_name, input_name, end in growth_inputs(definition):
        if step_name in starts:
            continue
        if input_name not in of_input:
            with source.explains():
                of_input[input_name] = _start(
                    definition,
                    input_name,
                    versions=versions,
                    lines=lines,
                    source=source,
                    permit=permit,
                    ledger=ledger,
                )
        start = of_input[input_name]
        # A year counted from the latest period is checked when the step runs.
        if isinstance(end, int) and int(start[:4]) >= end:
            raise PeriodReversed(
                Refusal.op_spec_invalid(detail=f"{step_name} ends at {end}, its first year"),
                start=start,
                end=str(end),
                verb="growth",
                path=path_to(definition, step_name),
            )
        starts[step_name] = start
    return starts


def _start(
    definition: Mapping[str, Any],
    input_name: str,
    *,
    versions: Mapping[str, InputVersion],
    lines: Mapping[str, Lines],
    source: StoredVersions,
    permit: Permit,
    ledger: ByteLedger | None,
) -> str:
    """The read is held under a `permit` of its own price."""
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

    plan = subtree_plan(definition, input_name, versions=versions, lines=lines)
    if plan is None:
        version = source.version(versions[input_name].version_id)
        rows = source.rows(version)
        root = input_read(definition, input_name, versions=versions, lines=lines)
        groupby = root.groupby
        held = source.read_bytes(version, groupby=groupby, rows=rows)
        price = pricing.analysis(
            roots=[pricing.RootRead(rows=rows, held=held)],
            steps=[],
            max_join_rows=DEFAULT_BOUNDS.max_join_rows,
            cap=pricing.class_cap(ledger),
            beside=source.held_bytes,
        )
        with permit(price):
            start = start_of(source.root_frame(version, groupby=groupby))
    else:
        try:
            start = compute_plan(
                plan,
                source=replace(source, compares=False, adds=False),
                permit=permit,
                ledger=ledger,
                # The main run makes the check of the version's values.
                memberships=replace(source.memberships, check=False),
                beside=source.held_bytes,
                then=lambda computed: start_of(computed.evaluation.frame),
            )
        except AnalysisRefused as refused:
            above = path_to(definition, input_name)
            if refused.path is not None:
                refused.path = None if above is None else (*above, *refused.path)
            raise
    if start is None:
        raise DefinitionNotBuildable(
            f"No period of {input_name} has a value for half its lines to start a growth from."
        )
    return start


def half_start(frame: Frame, keys: Sequence[str]) -> str | None:
    """The oldest period at which at least half the lines (rows sharing every column of `keys`) have
    a value, or `None`. Counted in Arrow, which builds no Python rows.
    """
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


__all__ = [
    "growth_starts",
    "half_start",
]
