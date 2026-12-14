"""Route 11's JSON page reads only the Parquet row groups that hold its rows
(`dfo_apis.v2.datasets.page_rows`)."""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dfo_apis.v2.datasets import page_rows


def _parquet(rows: int, *, group_rows: int) -> io.BytesIO:
    sink = io.BytesIO()
    pq.write_table(pa.table({"n": list(range(rows))}), sink, row_group_size=group_rows)
    sink.seek(0)
    return sink


@pytest.mark.parametrize(
    ("offset", "page_size", "groups", "values"),
    [
        (0, 3, [0], [0, 1, 2]),
        (8, 4, [0, 1], [8, 9, 10, 11]),
        (25, 10, [2], [25, 26, 27, 28, 29]),
        (30, 5, [], []),
    ],
)
def test_a_page_reads_only_the_row_groups_holding_its_rows(
    monkeypatch, offset, page_size, groups, values
):
    read: list[list[int]] = []
    original = pq.ParquetFile.read_row_groups

    def spy(self, row_groups, *args, **kwargs):
        read.append(list(row_groups))
        return original(self, row_groups, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", spy)
    monkeypatch.setattr(pq.ParquetFile, "read", lambda *a, **k: pytest.fail("whole read"))

    rows, total = page_rows(_parquet(30, group_rows=10), offset=offset, page_size=page_size)

    assert [row["n"] for row in rows] == values
    assert total == 30
    assert read == ([groups] if groups else [])
