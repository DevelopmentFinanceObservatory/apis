"""The tier of a `/v2` caller (`dfo_apis.v2.callers.v2_caller`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.v2.callers import Tier, v2_caller
from dfo_apis.v2.contract import code_rules
from dfo_apis.v2.problems import ProblemError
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
        (
            {
                "x-dfo-caller-principal": "caller-secret",
                "x-dfo-caller": "user:" + "a" * 32,
                "x-dfo-end-caller": "ip:" + "c" * 32,
            },
            Tier.SIGNED_IN,
        ),
    ],
)
def test_only_a_vouched_account_is_signed_in(headers: dict[str, str], tier: Tier) -> None:
    caller = v2_caller(_request(headers), principals=_PRINCIPALS, caller=_SETTINGS)
    assert caller.tier is tier
    if tier is not Tier.FIRST_PARTY and "x-dfo-caller" in headers:
        assert caller.key == headers["x-dfo-caller"]


_STUDIO = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "conversation:" + "b" * 32}


@pytest.mark.parametrize(
    ("end_caller", "tier"),
    [("user:" + "a" * 32, Tier.SIGNED_IN), ("ip:" + "c" * 32, Tier.ANONYMOUS)],
    ids=["account", "visitor"],
)
def test_a_studio_conversation_counts_under_the_caller_it_serves(
    end_caller: str, tier: Tier
) -> None:
    """A signed-in visitor's Studio turn spends the account's allowance, and a guest's
    the visitor's, never one keyed by the conversation."""
    request = _request({**_STUDIO, "x-dfo-end-caller": end_caller})
    caller = v2_caller(request, principals=_PRINCIPALS, caller=_SETTINGS)
    assert (caller.tier, caller.key) == (tier, end_caller)


@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [
        (
            {"x-dfo-caller-principal": "wrong", "x-dfo-caller": "user:" + "a" * 32},
            401,
            "unauthenticated",
        ),
        (
            {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "nobody"},
            400,
            "request_invalid",
        ),
        ({**_STUDIO, "x-dfo-end-caller": "conversation:" + "b" * 32}, 400, "request_invalid"),
        ({**_STUDIO, "x-dfo-end-caller": "user:edge"}, 400, "request_invalid"),
    ],
)
def test_a_bad_caller_principal_or_vouched_caller_is_refused(
    headers: dict[str, str], status: int, code: str
) -> None:
    with pytest.raises(ProblemError) as raised:
        v2_caller(_request(headers), principals=_PRINCIPALS, caller=_SETTINGS)
    assert raised.value.code == code
    assert code_rules()[code].status == status


@pytest.mark.parametrize(
    ("other", "same"),
    [("2001:db8:0:12ff:1::1", True), ("2001:db8:0:1300::1", False), ("203.0.113.9", False)],
)
def test_an_ipv6_caller_is_keyed_by_its_56(other: str, same: bool) -> None:
    def key(address: str) -> str:
        request = _request({"x-forwarded-for": address})
        return v2_caller(request, principals=_PRINCIPALS, caller=_SETTINGS).key

    assert (key("2001:db8:0:1200::1") == key(other)) is same
