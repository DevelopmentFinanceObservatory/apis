from __future__ import annotations

import pyarrow as pa
import pytest

from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.amounts import refuse_shared


def test_amounts_are_told_apart_past_what_one_number_holds():
    # Nine columns of 256 cells, a null being one, make 2**72 combinations. In 64 bits the
    # first column's part is lost, and an amount added twice would cancel with another that
    # only that column tells from it.
    columns = [f"dimension_{at}" for at in range(9)]
    fill = [(f"v{at}",) * 9 for at in range(255)]
    twice, taken = fill[0], ("v1", *fill[0][1:])
    amounts = [*fill, twice, taken]
    cells = pa.table(
        {
            "stat_var": ["dcid:SV"] * len(amounts),
            "time_period": ["2020"] * len(amounts),
            **{name: [cells[at] for cells in amounts] for at, name in enumerate(columns)},
            "amounts.cell": [0] * len(amounts),
            "amounts.side": [0] * len(fill) + [1, 1],
            "amounts.count": [1] * len(fill) + [1, -2],
            "amounts.part": [0] * len(amounts),
        }
    )

    with pytest.raises(AnalysisRefused) as refused:
        refuse_shared(cells, memberships=Memberships(parties=lambda ref: None, places=lambda _: ()))

    assert refused.value.refusal.fix["same_data"] is True
