"""Tests that assembly includes each `RegionResult.cause` in the wire response when present."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.response import Unsupported
from dfo_apis.search.resolve.parts.conjoin import assemble_region
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_data_tools.platform.wire.problem import Cause

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _assemble(region: RegionResult) -> dict:
    response = assemble_region(
        region,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
    )
    return response.model_dump(mode="json", exclude_none=True)


def _no_data_region(*, cause: Cause | None) -> RegionResult:
    return RegionResult(
        variable_text="aid",
        status="no_data",
        specs=(),
        no_data_reason="rate_coverage_gap",
        warnings=(),
        timing_by_step={},
        cause=cause,
    )


def _unsupported_region(*, cause: Cause | None) -> RegionResult:
    return RegionResult(
        variable_text="aid",
        status="unsupported",
        specs=(),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        unsupported=Unsupported(
            code="recipe_not_declared",
            pointer="/input/facets/unit",
            detail="no declared conversion recipe",
            definition={},
            cause=cause,
        ),
    )


class TestCauseReachesTheWireThroughAssembly:
    def test_no_data_part_carries_cause_on_the_wire(self):
        cause = Cause(code="rate_missing", entities=["EntityA@2020"], truncated=False)
        body = _assemble(_no_data_region(cause=cause))
        part = body["parts"][0]
        assert part["no_data"]["cause"] == {
            "code": "rate_missing",
            "entities": ["EntityA@2020"],
            "truncated": False,
        }

    def test_no_data_part_omits_cause_when_region_carries_none(self):
        body = _assemble(_no_data_region(cause=None))
        part = body["parts"][0]
        assert "cause" not in part["no_data"]

    def test_unsupported_part_carries_cause_on_the_wire(self):
        cause = Cause(code="nominal_undeclared")
        body = _assemble(_unsupported_region(cause=cause))
        part = body["parts"][0]
        assert part["unsupported"]["cause"] == {
            "code": "nominal_undeclared",
            "entities": [],
            "truncated": False,
        }

    def test_unsupported_part_omits_cause_when_region_carries_none(self):
        body = _assemble(_unsupported_region(cause=None))
        part = body["parts"][0]
        assert "cause" not in part["unsupported"]
