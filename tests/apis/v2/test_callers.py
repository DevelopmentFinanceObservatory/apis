"""The tier of a `/v2` caller (`dfo_apis.v2.callers.v2_caller`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from dfo_apis.datasets.admission.oidc import OidcRejected
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSource
from dfo_apis.v2.callers import (
    Tier,
    admit_operation,
    component_caller,
    v2_caller,
)
from dfo_apis.v2.contract import code_rules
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


def test_a_guest_token_beats_a_datasets_grant_and_uses_its_relayed_address(tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)
    token = headers(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
    request = _request({**token, "x-dfo-principal": "first-party"})
    caller = v2_caller(request, principals=_PRINCIPALS, caller=_SETTINGS)
    assert (caller.tier, caller.subject, caller.count_keys) == (
        Tier.ANONYMOUS,
        GUEST,
        (GUEST, ADDRESS),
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
    assert caller.count_keys == (GUEST, expected)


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
    assert (writer.tier, writer.count_keys, writer.subject, writer.token) == (
        Tier.ANONYMOUS,
        (ADDRESS,),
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


@pytest.mark.parametrize("reads_visitor", [False, True])
@pytest.mark.parametrize("mode", list(_MODES))
@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ("proof", None),
        ({}, "unauthenticated"),
        (_RELAY, "unauthenticated"),
        ({"x-dfo-principal": "wrong"}, "unauthenticated"),
        ({"x-dfo-service-token": "other.id.token"}, "unauthenticated"),
    ],
)
def test_a_first_party_operation_admits_the_refresh_proof_of_its_mode(
    mode, reads_visitor, headers, code
):
    sent = _PROOF[mode] if headers == "proof" else headers
    request = _request(sent)
    admit = {"principals": _MODES[mode], "caller": _SETTINGS, "reads_visitor": reads_visitor}
    if code is None:
        assert admit_operation(request, **admit).visitor is None
        return
    with pytest.raises(ProblemError) as refused:
        admit_operation(request, **admit)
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
    for reads_visitor in (False, True):
        with pytest.raises(ProblemError, match="forbidden"):
            admit_operation(
                _request(headers),
                principals=principals,
                caller=_SETTINGS,
                reads_visitor=reads_visitor,
            )


@pytest.mark.parametrize("mode", list(_MODES))
def test_only_an_operation_that_reads_a_visitor_reads_its_token(tmp_path, monkeypatch, mode):
    token = install_signer(tmp_path, monkeypatch)()
    principals = _MODES[mode]
    request = _request({**token, **_PROOF[mode]})
    drawing = admit_operation(request, principals=principals, caller=_SETTINGS, reads_visitor=True)
    assert drawing.visitor is not None
    assert (drawing.visitor.subject, drawing.visitor.tier) == ("website-user", Tier.SIGNED_IN)
    legacy = _request({**token, **_PROOF[mode]})
    assert admit_operation(legacy, principals=principals, caller=_SETTINGS).visitor is None
    with pytest.raises(ProblemError, match="unauthenticated"):
        admit_operation(
            _request(token), principals=principals, caller=_SETTINGS, reads_visitor=True
        )
    bad = _request({"Authorization": "Bearer not-a-token", **_PROOF[mode]})
    with pytest.raises(ProblemError, match="unauthenticated"):
        admit_operation(bad, principals=principals, caller=_SETTINGS, reads_visitor=True)
    assert admit_operation(bad, principals=principals, caller=_SETTINGS).visitor is None
