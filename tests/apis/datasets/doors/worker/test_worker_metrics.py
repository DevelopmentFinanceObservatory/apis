import logging

from dfo_apis.datasets.serving.heads.kinds import spec_id
from tests.apis.datasets.doors.worker import test_worker_e2e as harness


def test_worker_measures_first_claim_and_materialisation(monkeypatch, caplog):
    monkeypatch.setenv("DFO_REQUEST_METRICS", "true")
    api, _, _ = harness.api_and_worker(
        graph=harness._graph(),
        sdmx=lambda: harness.SdmxClient(
            base_url=harness._BASE_URL, transport=harness._sdmx_transport([])
        ),
        coverage=harness._coverage_service,
    )
    monkeypatch.setattr(spec_id, "within_sync_budget", lambda estimate, **_: False)
    with caplog.at_level(logging.INFO):
        response = api.post("/api/datasets", json=harness._HAPPY_PATH_BODY)
    assert response.status_code == 202
    (worker,) = [
        r.json_fields["search"]
        for r in caplog.records
        if r.msg == "request_metrics" and r.json_fields["search"].get("door") == "worker"
    ]
    assert worker["submission_to_claim_ms"] >= 0
    assert worker["input_resolution_ms"] >= 0
    assert worker["phases_ms"]["materialise"] >= 0
    manifest = api.get(response.headers["location"]).json()["manifest"]
    assert worker["built_subject"] == manifest["definition"]["spec_id"]
    assert worker["built_version"] == manifest["content_version"]
