"""Reverses every Arrow `group_by` output, so a test can show a caller does not rely on group order.
Arrow states none, and reorders groups past about a hundred distinct keys.
"""

from __future__ import annotations

import pyarrow as pa
import pytest


def reverse_group_by(monkeypatch: pytest.MonkeyPatch) -> None:
    aggregate = pa.TableGroupBy.aggregate

    def reversed_aggregate(self: pa.TableGroupBy, aggregations: object) -> pa.Table:
        grouped = aggregate(self, aggregations)  # ty: ignore[invalid-argument-type]  # passed through as the caller gave it
        return grouped.take(pa.array(range(grouped.num_rows - 1, -1, -1), pa.int64()))

    monkeypatch.setattr(pa.TableGroupBy, "aggregate", reversed_aggregate)
