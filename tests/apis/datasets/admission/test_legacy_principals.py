"""Certificate outages on the rollback frame-refresh endpoint."""

import pytest

from tests.apis.datasets.admission.test_principals import (
    deployed_principal_client as deployed_principal_client,
)


@pytest.mark.parametrize("source", ["secret", "account"])
def test_deployed_refresh_distinguishes_certificate_outage_from_rejection(
    deployed_principal_client, source
):
    client, headers, interrupt_verification = deployed_principal_client

    def request():
        return client.post("/api/datasets/frames/refresh", json={}, headers=headers)

    control = request()
    # The refresh credential passes admission and reaches body validation.
    assert (control.status_code, control.json()["code"]) == (400, "request_invalid")

    interrupt_verification()
    response = request()
    if source == "account":
        assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
        assert response.headers["retry-after"] == "1"
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["trace_id"]
        assert response.json()["retryable"] is True
    else:
        assert response.status_code == control.status_code
