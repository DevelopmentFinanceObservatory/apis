from __future__ import annotations

import pytest

from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR


def json_fields(caplog: pytest.LogCaptureFixture, key: str) -> list[dict[str, object]]:
    fields = (getattr(record, JSON_FIELDS_ATTR, None) or {} for record in caplog.records)
    return [one for one in fields if key in one]
