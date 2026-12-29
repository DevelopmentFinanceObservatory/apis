"""The `datasets.delivery` line: its fields, its measure cap, and when it logs nothing."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from dfo_apis.datasets.runtime.delivery import (
    MEASURES_CAP,
    Delivery,
    delivery_measures,
    log_delivery,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.caller import (
    UNRESOLVED_IDENTITY,
    reset_delivery_identity,
    set_delivery_identity,
)

_LOGGER = "dfo_apis.datasets.runtime.delivery"
_FIELDS = {
    "door",
    "trace_id",
    "admission",
    "caller",
    "caller_source",
    "upstream",
    "surface",
    "client",
    "user_agent",
    "turn_id",
    "mcp_client",
    "spec_id",
    "content_version",
    "measures",
    "measures_truncated",
    "measure_count",
    "series_count",
    "rows_available",
    "rows_served",
    "revalidated",
}


def _lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """The structured fields of every delivery line, each holding exactly `_FIELDS`."""
    lines = [
        fields
        for record in caplog.records
        if record.name == _LOGGER and (fields := getattr(record, JSON_FIELDS_ATTR, None))
    ]
    for fields in lines:
        assert set(fields) == _FIELDS
    return lines


def test_a_long_statvar_list_is_cut_at_the_cap(caplog: pytest.LogCaptureFixture):
    measures = delivery_measures(
        {"resolved_stat_vars": [{"ref": f"dcid:Var{i:04d}"} for i in range(MEASURES_CAP + 1)]}
    )
    assert measures is not None
    delivery = Delivery(spec_id="spec_x", measures=measures, measure_count=len(measures))
    token = set_delivery_identity(UNRESOLVED_IDENTITY)
    try:
        with caplog.at_level(logging.INFO, logger=_LOGGER):
            log_delivery("versions", delivery)
    finally:
        reset_delivery_identity(token)

    (line,) = _lines(caplog)
    assert len(line["measures"]) == MEASURES_CAP
    assert line["measures_truncated"] is True
    assert line["measure_count"] == MEASURES_CAP + 1
    assert line["rows_served"] is None


def test_a_call_that_recorded_no_spec_logs_nothing(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_delivery("mint", Delivery())

    assert _lines(caplog) == []
