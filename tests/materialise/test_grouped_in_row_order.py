"""`columnar.grouped_in_row_order` gives its groups in first-row order, both where Arrow's
own `group_by` reorders them and where every group comes back reversed."""

from __future__ import annotations

import random

import pyarrow as pa
import pytest

from materialise.columnar import grouped_in_row_order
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
