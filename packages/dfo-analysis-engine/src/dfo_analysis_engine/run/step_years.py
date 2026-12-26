"""Which steps count years without a row as zero, and the years one side of a ratio lacks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.run.calls import Input
from dfo_analysis_engine.spec.op_spec import AggregateOpSpec, GrowthOpSpec, RankOpSpec, Verb
from dfo_analysis_engine.verbs.aggregate import ZERO_YEAR_AGGREGATIONS


def counts_zero_years(op_spec: OpSpecVariant) -> bool:
    """Whether a year without a row changes a value of `op_spec`, so that it asks which are zero."""
    if isinstance(op_spec, AggregateOpSpec):
        sums = TIME_PERIOD_COLUMN not in op_spec.group_by
    elif isinstance(op_spec, RankOpSpec):
        sums = not op_spec.per_period
    else:
        return isinstance(op_spec, GrowthOpSpec)
    return op_spec.aggregation in ZERO_YEAR_AGGREGATIONS or (sums and op_spec.aggregation == "sum")


def _span_of(frame: Frame) -> tuple[int, int] | None:
    """The first and last year of the one period of `frame`, `None` for any other frame."""
    periods = distinct(frame.table, TIME_PERIOD_COLUMN)
    years = periods[0].split("/") if len(periods) == 1 else []
    if not years or any(len(year) != 4 for year in years):
        return None
    return int(years[0]), int(years[-1])


def lacking_years(
    inputs: Mapping[str, Input], trees: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[int]]:
    """The years each of the two sides `inputs` of a share or quotient lacks of those they cover
    together, by side. Empty unless each side is an input, or a sum, of one period."""
    spans = {
        slot: span
        for slot, each in inputs.items()
        if ("root" in trees[slot] or _sums_years(trees[slot]["op_spec"]))
        and (span := _span_of(each.frame))
    }
    if len({*spans.values()}) != 2:
        return {}
    first, last = min(span[0] for span in spans.values()), max(span[1] for span in spans.values())
    return {
        "numerator" if slot == "frame_ref" else "denominator": years
        for slot, (start, end) in spans.items()
        if (years := [*range(first, start), *range(end + 1, last + 1)])
    }


def _sums_years(op_spec: Mapping[str, Any]) -> bool:
    parameters = op_spec["parameters"]
    return (
        op_spec["verb"] == Verb.AGGREGATE
        and parameters["aggregation"] == "sum"
        and TIME_PERIOD_COLUMN not in parameters["group_by"]
    )


__all__ = ["counts_zero_years", "lacking_years"]
