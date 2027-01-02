from __future__ import annotations

from dfo_data_tools.materialise.output.pivot import PivotPlan, ReshapePlan, apply_reshapes
from dfo_data_tools.materialise.output.reshape import Table


def test_selection_and_pivot_plans_never_produce_a_reshape_warning():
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
