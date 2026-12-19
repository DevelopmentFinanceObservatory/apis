"""Metered search routes return the address bucket with token failures, without taking it."""

import pytest
from fastapi.testclient import TestClient

from dfo_apis.v2.answer.route import PATH
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, READ_HEAVY_CLASS
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.test_route import _app, _services


@pytest.mark.parametrize("metered_class,limit", [(ANSWER_CLASS, 20), (READ_HEAVY_CLASS, 60)])
@pytest.mark.parametrize("remaining", [0, 3])
def test_a_bad_credential_reports_the_address_window_even_when_empty(
    metered_class, limit, remaining
):
    services = _services(Definitions(), Ledger())
    caller = V2Caller(Tier.ANONYMOUS, "unresolved")
    for _ in range(limit - remaining):
        services.buckets.take(caller, metered_class)
    client = TestClient(_app(services))
    headers = {"Authorization": "Bearer invalid"}
    if metered_class == ANSWER_CLASS:
        refusal = client.post(PATH, json={"question": "question"}, headers=headers)
    else:
        refusal = client.get(f"/v2/datasets/spec_{'0' * 32}/options?axis=unit", headers=headers)

    assert (refusal.status_code, refusal.json()["code"]) == (401, "unauthenticated")
    assert refusal.headers["x-ratelimit-limit"] == str(limit)
    assert refusal.headers["x-ratelimit-remaining"] == str(remaining)
    reset = 60 * (limit - remaining) // limit
    assert refusal.headers["x-ratelimit-reset"] == str(reset)
    if remaining:
        assert services.buckets.check(caller, metered_class).remaining == remaining
