"""Reverses every Arrow `group_by` output, so a test can show a caller reads its groups by
key or by an order it sets itself. Arrow states no group order, and reorders its groups
once a table holds about a hundred distinct keys."""

from __future__ import annotations

import pyarrow as pa
import pytest


def reverse_group_by(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patches `pa.TableGroupBy.aggregate` to return its groups in reverse order."""
    aggregate = pa.TableGroupBy.aggregate

    def reversed_aggregate(self: pa.TableGroupBy, aggregations: object) -> pa.Table:
        grouped = aggregate(self, aggregations)  # ty: ignore[invalid-argument-type]  # passed through as the caller gave it
        return grouped.take(pa.array(range(grouped.num_rows - 1, -1, -1), pa.int64()))

    monkeypatch.setattr(pa.TableGroupBy, "aggregate", reversed_aggregate)
