"""Pins mint-door selection and pivots across CSV, XLSX, and Parquet, including refusals,
cap boundaries, and stable `content_version`. Materialisation and registry are real; graph,
SDMX, and artifact storage are faked.
"""

from __future__ import annotations

from dfo_data_tools.materialise.output.pivot import PivotPlan, ReshapePlan, apply_reshapes
from dfo_data_tools.materialise.output.reshape import Table

"""Names the facet's measurement method, which every long download's default
`measurementMethod_label` reads."""


"""`_SELECTION_KEEP` in the long layout's order (`dfo_data_tools.materialise.output.projection`), each kept code
column followed by its name, a party role's by its party kind too, and `unit` by its split."""
"""A selection naming its columns out of the frame's order."""


def test_selection_and_pivot_plans_never_produce_a_reshape_warning():
    # Selection and pivot have no enrichment plan, so neither emits warnings.
    table = Table(
        columns=("stat_var", "recipient", "time_period", "value"),
        rows=(("dcid:MalariaGrantDisbursements", "country/KEN", "2015", 1000),),
    )

    _selected, select_warnings = apply_reshapes(
        table, plan=ReshapePlan(select=("stat_var", "recipient", "time_period", "value"))
    )
    assert select_warnings == ()

    _pivoted, pivot_warnings = apply_reshapes(
        table,
        plan=ReshapePlan(
            pivot=PivotPlan(
                index="recipient", columns="time_period", column_cap=100, cell_cap=1_000
            )
        ),
    )
    assert pivot_warnings == ()
