"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.datasets.doors.computed.analysis import AnalysisReady
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, dataset, step
from tests.apis.datasets.analysis.runner.test_analysis_leave_out import (
    _CRS,
    _DONOR,
    _flows,
    _run,
    _sum,
)


@pytest.mark.parametrize(
    ("left_out", "start_only"),
    [
        (None, {"count": 1, "amount": 1528.8, "largest": [("GAVI", 1528.8)]}),
        ("GAVI", {"count": 0, "amount": 0, "largest": []}),
    ],
)
def test_the_answer_states_the_donors_with_a_figure_in_one_of_the_years_compared(
    left_out: str | None, start_only: dict[str, Any]
) -> None:
    """The change is asked over the sum, and again over the sum as a stored derived frame."""
    frame = _flows(
        _DONOR,
        ("GAVI", "2024", 1528.8),
        ("country/GBR", "2025", 20.0),
        ("country/FRA", "2024", 9000.0),
        ("country/FRA", "2025", 5400.0),
    )
    stores = Stores()
    data = dataset(AID, AID_V1)
    total = _sum(data, *([("origin", [left_out])] if left_out else []))
    if left_out is None:
        del total["arguments"]["leave_out"]
    held = _run(stores, total, frame, _CRS).evaluation.ref

    for read in (total, dataset(held.spec_id, held.content_version)):
        change = step(
            "growth",
            read,
            window_start="2024",
            window_end="2025",
            entity_by=[],
            change="absolute",
        )
        body = _run(stores, change, frame, _CRS).body()
        ready = AnalysisReady.model_validate(body).model_dump(mode="json")

        assert ready["one_year_members"] == [
            {
                "frame": held.model_dump(),
                "window_start": "2024",
                "window_end": "2025",
                "end_is_latest": True,
                "roots": [dataset(AID, AID_V1)],
                "role": _DONOR,
                "groups_compared": 1,
                "unit": "USDollar",
                "groups": [
                    {
                        "key": {},
                        "value_start": 9000.0 if left_out else 10528.8,
                        "value_end": 5420.0,
                        "start_only": {
                            **start_only,
                            "largest": [
                                {"member": member, "amount": amount}
                                for member, amount in start_only["largest"]
                            ],
                        },
                        "end_only": {
                            "count": 1,
                            "amount": 20.0,
                            "largest": [{"member": "country/GBR", "amount": 20.0}],
                        },
                    }
                ],
                "groups_omitted": 0,
            }
        ]
    assert "one_year_members" not in _run(stores, total, frame, _CRS).body()
