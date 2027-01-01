"""The tier of a `/v2` caller (`dfo_apis.v2.callers.v2_caller`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from dfo_apis.contract import code_rules
from dfo_apis.datasets.admission.oidc import OidcRejected
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSource
from dfo_apis.v2.access import API_KEY_STATE
from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import (
    Tier,
    admit_operation,
    component_caller,
    v2_caller,
)
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.wire.caller import VERIFIED_VISITOR_LOG_FIELDS, address_key
from tests.apis.v2.token_support import ADDRESS, GUEST, JTI, KID, install_signer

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
    assert (caller.tier, caller.key, caller.spend_keys) == (tier, end_caller, (end_caller,))


def test_studio_conversations_that_name_nobody_share_one_spend_key() -> None:
    def named(conversation: str):
        request = _request({**_STUDIO, "x-dfo-caller": "conversation:" + conversation * 32})
        return v2_caller(request, principals=_PRINCIPALS, caller=_SETTINGS)

    one, other = named("b"), named("c")
    assert one.spend_keys == other.spend_keys
    assert one.key != other.key


def test_an_account_spends_under_one_key_however_it_asks(tmp_path, monkeypatch) -> None:
    """`relayed` is what the website's `resolveAccountCaller` names the account `account-1` when
    its `CALLER_HMAC_KEY` is `test-hmac-key`."""
    relayed = "user:fbcea8aed2fc31359e8b8097557a9739"
    settings = _SETTINGS.model_copy(update={"caller_hmac_key": SecretStr("test-hmac-key")})
    token = install_signer(tmp_path, monkeypatch)(sub="account-1")
    keyed = _request({})
    keyed.scope["state"] = {
        API_KEY_STATE: KeyedAccount(account="account-1", key_id="k1", daily_limit=10)
    }
    relay = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": relayed}

    def caller(request: Request, settings: CallerSettings = settings):
        return v2_caller(request, principals=_PRINCIPALS, caller=settings)

    for request in (_request(token), keyed, _request(relay)):
        assert caller(request).spend_keys == (relayed,)
    # The other counts keep the account's id, and so does the spend when no key is set.
    assert caller(_request(token)).key == "account-1"
    unset = settings.model_copy(update={"caller_hmac_key": SecretStr("")})
    assert caller(_request(token), unset).spend_keys == ("account-1",)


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


def test_a_guest_token_beats_a_datasets_grant_and_uses_its_relayed_address(tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)
    token = headers(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
    request = _request({**token, "x-dfo-principal": "first-party"})
    caller = v2_caller(request, principals=_PRINCIPALS, caller=_SETTINGS)
    assert (caller.tier, caller.subject, caller.key, caller.address) == (
        Tier.ANONYMOUS,
        GUEST,
        GUEST,
        ADDRESS,
    )
    assert caller.may("components") and not caller.may("listed")

    stale_relay = _request({**token, "x-dfo-caller-principal": "wrong"})
    with pytest.raises(ProblemError, match="unauthenticated"):
        v2_caller(stale_relay, principals=_PRINCIPALS, caller=_SETTINGS)

    direct = _request(
        {
            **token,
            "x-forwarded-for": "203.0.113.9",
            "x-dfo-end-caller": ADDRESS,
        }
    )
    caller = v2_caller(direct, principals=_PRINCIPALS, caller=_SETTINGS)
    expected = address_key("203.0.113.9", hmac_key="k", ipv6_prefix=56)
    assert (caller.key, caller.address) == (GUEST, expected)


def test_only_a_first_party_visitor_with_the_listed_scope_can_list(tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)
    requests = [
        _request({"x-dfo-principal": "first-party"}),
        _request({**headers(), "x-dfo-principal": "first-party"}),
        _request(headers(tier="first-party", sub="website", scope="components")),
        _request(headers(tier="first-party", scope="components listed")),
    ]
    callers = [v2_caller(req, principals=_PRINCIPALS, caller=_SETTINGS) for req in requests]
    assert [caller.may("listed") for caller in callers] == [False, False, False, True]
    assert callers[1].tier is Tier.SIGNED_IN
    assert callers[1].subject == "website-user"
    assert getattr(requests[1].state, VERIFIED_VISITOR_LOG_FIELDS) == {
        "token_tier": "user",
        "token_kid": KID,
        "token_jti": JTI,
        "sub": "website-user",
    }


def test_a_tokenless_component_write_uses_its_end_address_even_with_a_grant():
    relay = {**_STUDIO, "x-dfo-principal": "first-party", "x-dfo-end-caller": ADDRESS}
    writer = component_caller(_request(relay), principals=_PRINCIPALS, caller=_SETTINGS)
    assert (writer.tier, writer.key, writer.address, writer.subject, writer.token) == (
        Tier.ANONYMOUS,
        ADDRESS,
        ADDRESS,
        None,
        False,
    )
    with pytest.raises(ProblemError, match="unauthenticated"):
        component_caller(
            _request({"x-dfo-end-caller": ADDRESS}), principals=_PRINCIPALS, caller=_SETTINGS
        )
    with pytest.raises(ProblemError, match="request_invalid"):
        component_caller(
            _request({**relay, "x-dfo-end-caller": "user:" + "b" * 32}),
            principals=_PRINCIPALS,
            caller=_SETTINGS,
        )


_SERVICE = "site@dfo-test.iam.gserviceaccount.com"


class _Verifier:
    """A Google ID token verifier that accepts `good.id.token` as `_SERVICE`."""

    def verified_email(self, token: str, *, audience: str) -> str:
        if token != "good.id.token":
            raise OidcRejected(reason="not a service token")
        return _SERVICE


_MODES = {
    "secret": Principals(
        header="x-dfo-principal",
        secrets=(("live", Grant.refresh), ("pin", Grant.pin)),
    ),
    "account": Principals(
        header="x-dfo-principal",
        secrets=(("live", Grant.refresh),),
        source=PrincipalSource.ACCOUNT,
        accounts={Grant.refresh: frozenset({_SERVICE})},
        audience="https://api.test",
        verifier=_Verifier(),  # type: ignore[arg-type]  # a double of LiveOidcVerifier's one method
    ),
}
_PINNED = Principals(
    header="x-dfo-principal",
    secrets=(),
    source=PrincipalSource.ACCOUNT,
    accounts={Grant.pin: frozenset({_SERVICE})},
    audience="https://api.test",
    verifier=_Verifier(),  # type: ignore[arg-type]  # a double of LiveOidcVerifier's one method
)
_PROOF = {
    "secret": {"x-dfo-principal": "live"},
    "account": {"x-dfo-service-token": "good.id.token"},
}
_RELAY = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}


@pytest.mark.parametrize("mode", list(_MODES))
@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ("proof", None),
        ("proof-and-visitor", None),
        ({}, "unauthenticated"),
        ("visitor", "unauthenticated"),
        (_RELAY, "unauthenticated"),
        ({"x-dfo-principal": "wrong"}, "unauthenticated"),
        ({"x-dfo-service-token": "other.id.token"}, "unauthenticated"),
    ],
)
def test_a_first_party_operation_admits_only_the_refresh_proof_of_its_mode(
    tmp_path, monkeypatch, mode, headers, code
):
    token = install_signer(tmp_path, monkeypatch)()
    sent = (
        {
            "proof": _PROOF[mode],
            "proof-and-visitor": {**token, **_PROOF[mode]},
            "visitor": token,
        }.get(headers, headers)
        if isinstance(headers, str)
        else headers
    )
    request = _request(sent)
    if code is None:
        principal = admit_operation(request, principals=_MODES[mode])
        assert Grant.refresh in principal.grants
        return
    with pytest.raises(ProblemError) as refused:
        admit_operation(request, principals=_MODES[mode])
    assert refused.value.code == code


@pytest.mark.parametrize(
    ("principals", "headers"),
    [
        (_MODES["secret"], {"x-dfo-principal": "pin"}),
        (_PINNED, {"x-dfo-service-token": "good.id.token"}),
    ],
    ids=["secret", "account"],
)
def test_a_proof_without_the_refresh_grant_is_forbidden(principals, headers):
    with pytest.raises(ProblemError, match="forbidden"):
        admit_operation(_request(headers), principals=principals)
