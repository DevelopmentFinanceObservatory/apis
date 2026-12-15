"""`columnar.grouped_in_row_order` gives its groups in first-row order, both where Arrow's
own `group_by` reorders them and where every group comes back reversed."""

from __future__ import annotations

import random

import pyarrow as pa
import pytest

from dfo_data_tools.materialise.frames.columnar import grouped_in_row_order
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests._group_order import reverse_group_by


@pytest.mark.parametrize("reversed_groups", [False, True], ids=["arrow-order", "reversed"])
def test_groups_come_in_first_row_order(
    monkeypatch: pytest.MonkeyPatch, reversed_groups: bool
) -> None:
    # 1,000 rows over 1,000 possible string keys: pyarrow 24 returns these groups out of
    # first-row order with use_threads=False.
    rng = random.Random(0)
    keys = [f"k{rng.randrange(1000)}" for _ in range(1000)]
    table = pa.table({"key": keys, "value": pa.array(range(1000), pa.int64())})
    if reversed_groups:
        reverse_group_by(monkeypatch)

    grouped = grouped_in_row_order(table, keys=("key",), aggregations=(("value", "min"),))

    first_rows = {key: keys.index(key) for key in dict.fromkeys(keys)}
    assert grouped.column_names == ["key", "value_min"]
    assert grouped.column("key").to_pylist() == list(first_rows)
    assert grouped.column("value_min").to_pylist() == list(first_rows.values())


@pytest.mark.parametrize("role", ["__first_row", "__first_row_min"])
def test_a_frame_role_named_like_the_position_column_groups_in_row_order(role: str) -> None:
    # The frame grammar accepts any name as an entity role, so a role can be the name the
    # position column or its generated minimum would take.
    members = ["country/TGO", "country/GHA", "country/FRA", "country/GHA"]
    frame = build_frame(
        role_keys=(role,),
        rows=[
            {
                "stat_var": "dcid:Count",
                role: member,
                "time_period": str(2020 + index),
                "value": float(index),
            }
            for index, member in enumerate(members)
        ],
    )

    grouped = grouped_in_row_order(frame.table, keys=(role,), aggregations=(("value", "sum"),))

    # The grammar sorts a frame's rows, so first-row order is the order of its role column.
    in_frame = frame.table.column(role).to_pylist()
    assert grouped.column_names == [role, "value_sum"]
    assert grouped.column(role).to_pylist() == list(dict.fromkeys(in_frame))
    assert sum(grouped.column("value_sum").to_pylist()) == 6.0
