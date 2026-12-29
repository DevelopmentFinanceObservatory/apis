"""Measure requests by version without retaining the signed file URL."""

from unittest.mock import Mock

from dfo_apis.datasets.runtime.delivery import delivering, record_file
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics


def test_file_request_identifies_the_optional_rendering():
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        with delivering():
            record_file(
                Mock(subject_id="spec_a", content_version="cv_a", facts=None),
                Mock(rendering={"format": "xlsx", "bundle": True}, url="private"),
            )
    finally:
        current_metrics.reset(token)
    assert metrics.fields == {
        "file_subject": "spec_a",
        "file_version": "cv_a",
        "xlsx": True,
        "bundle": True,
    }


def test_grouped_file_records_its_raw_head_for_the_cohort():
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        with delivering():
            record_file(
                Mock(
                    subject_id="spec_a",
                    content_version="grouped",
                    base_content_version="raw",
                    facts=None,
                ),
                Mock(rendering={"format": "xlsx", "groupby": ["year"]}),
            )
    finally:
        current_metrics.reset(token)
    assert metrics.fields["xlsx"]
    assert metrics.fields["file_version"] == "grouped"
    assert metrics.fields["base_version"] == "raw"
