"""The tier of a `/v2` caller (`dfo_apis.v2.callers.v2_caller`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.v2.callers import Tier, v2_caller
from dfo_data_tools.platform.runtime.config import CallerSettings

_SETTINGS = CallerSettings.model_construct(
    caller_principal=SecretStr("caller-secret"),
    caller_hmac_key=SecretStr("k"),
    trusted_proxy_hops=0,
)
_PRINCIPALS = Principals(header="x-dfo-principal", secrets=(("first-party", Grant.publish),))


def _request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v2/datasets",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": ("203.0.113.9", 1),
        }
    )


@pytest.mark.parametrize(
    ("headers", "tier"),
    [
        ({"x-dfo-principal": "first-party"}, Tier.FIRST_PARTY),
        (
            {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "user:" + "a" * 32},
            Tier.SIGNED_IN,
        ),
        (
            {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "conversation:" + "b" * 32},
            Tier.ANONYMOUS,
        ),
        (
            {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "ip:" + "c" * 32},
            Tier.ANONYMOUS,
        ),
        ({"x-forwarded-for": "203.0.113.9"}, Tier.ANONYMOUS),
    ],
)
def test_only_a_vouched_account_is_signed_in(headers: dict[str, str], tier: Tier) -> None:
    caller = v2_caller(_request(headers), principals=_PRINCIPALS, caller=_SETTINGS)
    assert caller.tier is tier
    if tier is not Tier.FIRST_PARTY and "x-dfo-caller" in headers:
        assert caller.key == headers["x-dfo-caller"]
