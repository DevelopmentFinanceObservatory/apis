"""Exercise the gate predicates offline with the same scalar inputs as BigQuery."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

_SQL = (Path(__file__).parents[2] / "scripts/step_one_weekly.sql").read_text()


@pytest.mark.parametrize(
    ("status", "answered", "problem", "timed_out", "failed"),
    [
        (200, True, None, False, False),
        (200, False, "timeout", True, True),
        (200, False, None, None, True),
        (200, True, "pipeline_error", False, True),
        (200, True, None, True, True),
        (503, True, None, False, True),
    ],
)
def test_stream_outcome(status, answered, problem, timed_out, failed):
    predicate = _SQL.split(" AS wall_ms,", 1)[1].split(" AS failed,", 1)[0]
    for field in (
        "LAX_INT64(json_payload.status)",
        "LAX_BOOL(json_payload.search.answered)",
        "JSON_VALUE(json_payload.search.problem_code)",
        "LAX_BOOL(json_payload.search.timed_out)",
    ):
        predicate = predicate.replace(field, "?")
    with closing(sqlite3.connect(":memory:")) as db:
        row = db.execute(f"SELECT {predicate}", (status, answered, problem, timed_out)).fetchone()
    assert row == (failed,)
    assert "COUNTIF(failed) AS errors" in _SQL
    assert "APPROX_QUANTILES(IF(failed, NULL, wall_ms)" in _SQL
