"""Each door that serves data logs one `datasets.delivery` line naming who it served and what
(`dfo_apis.datasets.runtime.delivery`), and a vouched Studio caller reaches the allowance doors."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.runtime.delivery import (
    MEASURES_CAP,
    Delivery,
    delivering,
    log_delivery,
    record_analysis,
    record_file,
    record_manifest,
    record_rows_served,
)
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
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
    "export_id",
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


_FILE = {"format": "csv", "bundle": True, "layout": "2"}


@pytest.mark.parametrize(
    ("rendering", "rows_served"),
    [
        pytest.param(_FILE, 7, id="plain-bundle"),
        pytest.param({"format": "parquet", "bundle": False, "layout": "frame"}, 7, id="frame"),
        pytest.param({"statistics": "series"}, 0, id="statistics"),
        pytest.param({**_FILE, "groupby": {"by": ["year"]}}, None, id="groupby"),
        pytest.param({**_FILE, "pivot": {"columns": "year"}}, None, id="pivot"),
        pytest.param({**_FILE, "columns": ["year"]}, 7, id="columns-keeps-rows"),
        pytest.param({**_FILE, "without_party_totals": True}, None, id="party-cut"),
        pytest.param({**_FILE, "bundle": False}, None, id="bare-long-csv-drops-totals"),
    ],
)
def test_a_file_serves_the_versions_rows_only_when_its_rendering_keeps_them(
    rendering: dict[str, object], rows_served: int | None
):
    stored = SimpleNamespace(
        subject_id="spec_x",
        content_version="cv",
        facts=ManifestFacts(
            prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
            definition={"spec_id": "spec_x"},
            coverage={"rows": 7},
            citation={},
            trace={},
            warnings=(),
        ),
    )

    with delivering() as delivery:
        record_file(stored, SimpleNamespace(rendering=rendering))  # ty: ignore[invalid-argument-type]

    assert (delivery.rows_available, delivery.rows_served) == (7, rows_served)


class _UnreadableRendering:
    def get(self, key: str, default: object = None) -> object:
        raise RuntimeError("the stored rendering cannot be read")


def test_a_file_whose_row_count_raises_still_logs_its_line_with_null_rows(
    caplog: pytest.LogCaptureFixture,
):
    stored = SimpleNamespace(
        subject_id="spec_x",
        content_version="cv",
        facts=ManifestFacts(
            prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
            definition={"spec_id": "spec_x"},
            coverage={"rows": 7},
            citation={},
            trace={},
            warnings=(),
        ),
    )
    token = set_delivery_identity(UNRESOLVED_IDENTITY)
    try:
        with caplog.at_level(logging.INFO, logger=_LOGGER), delivering() as delivery:
            assert delivery.rows_served is None
            record_file(stored, SimpleNamespace(rendering=_UnreadableRendering()))  # ty: ignore[invalid-argument-type]
            log_delivery("files", delivery)
    finally:
        reset_delivery_identity(token)

    (line,) = _lines(caplog)
    assert (line["spec_id"], line["rows_available"], line["rows_served"]) == ("spec_x", 7, None)


def test_a_recording_fault_warns_and_leaves_the_call_running(caplog: pytest.LogCaptureFixture):
    # The answer lacks `content_version`. The spec id is readable, and the line must stay empty.
    answer = {
        "ref": {"members": [{"spec": {"spec_id": "ops_x"}}]},
        "rows": 4,
        "stat_var_count": 1,
    }
    with caplog.at_level(logging.INFO, logger=_LOGGER), delivering() as delivery:
        record_analysis(answer)
        record_rows_served(3)
        log_delivery("analysis", delivery)

    assert delivery.rows_served == 3
    assert delivery.spec_id is None
    assert _lines(caplog) == []
    assert [r.levelno for r in caplog.records if r.name == _LOGGER] == [logging.WARNING]


def test_a_long_statvar_list_is_cut_at_the_cap(caplog: pytest.LogCaptureFixture):
    manifest = _manifest_with_stat_vars(MEASURES_CAP + 1)
    token = set_delivery_identity(UNRESOLVED_IDENTITY)
    try:
        with caplog.at_level(logging.INFO, logger=_LOGGER), delivering() as delivery:
            record_manifest(manifest)
            log_delivery("mint", delivery)
    finally:
        reset_delivery_identity(token)

    (line,) = _lines(caplog)
    assert len(line["measures"]) == MEASURES_CAP
    assert line["measures_truncated"] is True
    assert line["measure_count"] == MEASURES_CAP + 1
    assert line["rows_served"] == 0


def test_a_call_that_recorded_no_spec_logs_nothing(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_delivery("mint", Delivery())

    assert _lines(caplog) == []


def _manifest_with_stat_vars(n: int) -> Manifest:
    return Manifest.model_construct(
        definition=SimpleNamespace(spec_id="spec_x"),
        content_version="cv",
        coverage=SimpleNamespace(rows=3),
        series_count=1,
        trace={
            "resolved_stat_vars": [
                {"ref": f"dcid:Var{i:04d}", "roles": [], "observation_count": 1} for i in range(n)
            ]
        },
    )
