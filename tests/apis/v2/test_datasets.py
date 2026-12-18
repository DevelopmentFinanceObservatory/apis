"""Route 11's JSON page reads only the Parquet row groups that hold its rows
(`dfo_apis.v2.datasets.page_rows`), within the instance's page reads (`PageReads`), and the
page token and `Prefer: wait=` readers refuse malformed values as `request_invalid`."""

from __future__ import annotations

import base64
import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from starlette.requests import Request

from dfo_apis.v2.datasets import page_rows
from dfo_apis.v2.jobs import prefer_wait
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import PageReads
from dfo_apis.v2.versions import decode_page_token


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


def test_a_deeply_nested_page_token_is_request_invalid() -> None:
    token = base64.urlsafe_b64encode(b"[" * 5_000 + b"]" * 5_000).decode().rstrip("=")

    with pytest.raises(ProblemError) as raised:
        decode_page_token(token)

    assert raised.value.code == "request_invalid"


def _prefer(value: str) -> Request:
    return Request({"type": "http", "headers": [(b"prefer", value.encode())]})


@pytest.mark.parametrize(("value", "wait"), [("wait=9999", 60), ("respond-async, wait=7", 7)])
def test_a_wait_of_four_digits_is_read_and_capped(value: str, wait: int) -> None:
    assert prefer_wait(_prefer(value), default=25) == wait


def test_a_wait_of_more_digits_than_int_reads_is_request_invalid() -> None:
    with pytest.raises(ProblemError) as raised:
        prefer_wait(_prefer("wait=" + "9" * 5_000), default=25)

    assert raised.value.code == "request_invalid"


def test_page_reads_admit_up_to_their_limit_and_free_a_read_as_it_ends() -> None:
    reads = PageReads(limit=1)
    with reads.holding() as first, reads.holding() as second:
        assert (first, second) == (True, False)
    with reads.holding() as again:
        assert again


def test_a_page_states_each_variable_as_its_bare_dcid() -> None:
    sink = io.BytesIO()
    pq.write_table(pa.table({"stat_var": ["dcid:SV_A", "dcid:SV_B"], "value": [1.0, 2.0]}), sink)
    sink.seek(0)

    rows, _ = page_rows(sink, offset=0, page_size=2)

    assert [row["stat_var"] for row in rows] == ["SV_A", "SV_B"]
