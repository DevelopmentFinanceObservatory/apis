"""Exercise the gate predicates offline with the same scalar inputs as BigQuery."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from dfo_apis.search.models.request import ResolveRequest
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from search.engine.core import ResolveRecord, note_metrics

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


def test_the_sample_is_the_lines_search_put_its_fields_on():
    """`note_metrics` writes `answered` for every question Search ran, answered or not."""
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    request = ResolveRequest.model_validate({"input": {"kind": "raw_text", "query": "q"}})
    try:
        note_metrics(request, ResolveRecord())
    finally:
        current_metrics.reset(token)
    assert metrics.fields["answered"] is False
    assert "JSON_VALUE(json_payload.search.answered) IS NOT NULL" in _SQL
