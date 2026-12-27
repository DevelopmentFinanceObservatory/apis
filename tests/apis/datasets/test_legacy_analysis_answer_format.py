"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from dfo_apis.datasets.analysis.runner import answers, computing
from dfo_apis.datasets.analysis.runner import requests as analysis
from tests.apis.datasets.analysis.runner.test_legacy_analysis_root_pins import _PLAIN, _Rig


def test_an_answer_stored_without_series_points_is_not_served_to_the_next_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A period aggregate stored under format 14 states no `series_points` in its summary. The
    request key of the current format never names it, so the same tree is computed again and
    states them."""
    rig = _Rig()
    rendering = _PLAIN
    group_by = ("stat_var", "time_period")
    wire_summary = analysis.wire_summary

    def without_series_points(summary: Mapping[str, Any]) -> dict[str, Any]:
        served = wire_summary(summary)
        bounded = {k: v for k, v in served["bounded"].items() if k != "series_points"}
        return {**served, "bounded": bounded}

    with monkeypatch.context() as earlier:
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/14")
        earlier.setattr(answers, "ANSWER_FORMAT", "analysis_answer/14")
        earlier.setattr(analysis, "wire_summary", without_series_points)
        earlier.setattr(answers, "wire_summary", without_series_points)
        stored = rig.run(rendering, group_by=group_by)

    answered = rig.run(rendering, group_by=group_by)

    assert stored.status_code == answered.status_code == 200, answered.text
    assert "series_points" not in stored.json()["summary"]["bounded"]
    assert answered.json()["summary"]["bounded"]["series_points"]
