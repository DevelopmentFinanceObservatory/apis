import logging

import pytest

from tests.apis.search.test_app import _stalled_pipeline
from tests.apis.search.test_v1_app import make_client


@pytest.mark.parametrize("transport", ["sse", "buffered", "sse_timeout"])
def test_repeat_metrics_distinguish_answers_from_stream_errors(
    transport, monkeypatch, search_settings, caplog
):
    monkeypatch.setenv("DFO_REQUEST_METRICS", "true")
    timeout = transport == "sse_timeout"
    if timeout:
        search_settings(request_timeout_s=0.05, finalise_grace_s=0.05)
        monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _stalled_pipeline)
    with caplog.at_level(logging.INFO):
        response = make_client().post(
            "/api/search/resolve",
            headers={"accept": "text/event-stream"} if transport != "buffered" else {},
            json={"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}},
        )
    assert response.status_code == 200
    (fields,) = [r.json_fields["search"] for r in caplog.records if r.msg == "request_metrics"]
    assert fields["answered"] is not timeout
    assert fields["timed_out"] is timeout
    assert fields["problem_code"] == ("timeout" if timeout else None)
