"""Visitor tokens verify against the configured environment and their tier's claim rules."""

import time
from itertools import count

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from starlette.requests import Request

from dfo_apis.v2.access import TokenKeys, TokenSettings, verify_bearer
from dfo_apis.v2.problems import ProblemError
from tests.apis.v2.token_support import ADDRESS, AUDIENCE, GUEST, ISSUER, JTI, KID, claims, jwks


def _authorization(token):
    return (b"authorization", f"Bearer {token}".encode())


def _request(*headers):
    return Request({"type": "http", "headers": list(headers)})


@pytest.fixture
def signer(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "keys.json"
    jwks(path, key)
    settings = TokenSettings(issuer=ISSUER, audience=AUDIENCE, keys_file=str(path))
    return key, TokenKeys(settings.keys_file), settings


def _verify(signer, payload, *, kid=KID, algorithm="ES256", key=None, **extra):
    signing_key, keys, settings = signer
    token = jwt.encode(
        payload,
        signing_key if key is None else key,
        algorithm=algorithm,
        headers={"kid": kid, **extra},
    )
    return verify_bearer(_request(_authorization(token)), keys, settings)


def test_a_valid_token_uses_only_the_pinned_key(signer):
    visitor = _verify(signer, claims(aud=[AUDIENCE, "other"]), jku="https://never-fetched.test")
    assert (visitor.tier, visitor.sub, visitor.kid, visitor.jti) == (
        "user",
        "website-user",
        KID,
        JTI,
    )
    assert visitor.scopes == {"builds", "components"}
    assert visitor.adr is None


@pytest.mark.parametrize(
    ("algorithm", "key"),
    [
        ("ES256", ec.generate_private_key(ec.SECP256R1())),
        ("HS256", b"public-key-shaped-material-for-algorithm-confusion"),
        ("RS256", rsa.generate_private_key(public_exponent=65537, key_size=2048)),
        ("none", ""),
    ],
)
def test_wrong_keys_and_algorithms_are_refused(signer, algorithm, key):
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify(signer, claims(), algorithm=algorithm, key=key)


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://another-env.test"},
        {"aud": ["another-api"]},
        {"tier": []},
        {"tier": "user", "scope": "listed"},
        {"tier": "guest", "sub": GUEST, "scope": "builds", "adr": ADDRESS},
        {"tier": "guest", "sub": GUEST, "scope": "components"},
        {"tier": "guest", "sub": "bad", "scope": "components", "adr": ADDRESS},
        {"tier": "user", "adr": None},
        {"sub": None},
        {"jti": "bad"},
    ],
)
def test_claims_require_the_issuer_audience_and_tier_shape(signer, overrides):
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify(signer, claims(**overrides))


@pytest.mark.parametrize(
    ("iat", "exp", "accepted"),
    [(-659, -59, True), (-661, -61, False), (61, 661, False), (0, 601, False), (1, 0, False)],
)
def test_lifetime_and_skew(signer, monkeypatch, iat, exp, accepted):
    now = int(time.time())
    monkeypatch.setattr("dfo_apis.v2.access.time.time", lambda: now)
    payload = claims(iat=now + iat, exp=now + exp)
    if accepted:
        assert _verify(signer, payload) is not None
    else:
        with pytest.raises(ProblemError, match="unauthenticated"):
            _verify(signer, payload)


def test_unknown_key_reloads_the_mount_once_per_minute(tmp_path):
    first = ec.generate_private_key(ec.SECP256R1())
    next_key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "keys.json"
    jwks(path, first)
    clock = count(step=1)
    keys = TokenKeys(str(path), clock=clock.__next__)
    settings = TokenSettings(issuer=ISSUER, keys_file=str(path))
    signer = (next_key, keys, settings)
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify(signer, claims(), kid="new")
    jwks(path, next_key, "new")
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify(signer, claims(), kid="new")
    for _ in range(60):
        next(clock)
    assert _verify(signer, claims(), kid="new").kid == "new"


def test_known_key_refreshes_without_a_miss_and_respects_an_empty_set(tmp_path):
    path = tmp_path / "keys.json"
    first = ec.generate_private_key(ec.SECP256R1())
    second = ec.generate_private_key(ec.SECP256R1())
    jwks(path, first)
    now = 0
    keys = TokenKeys(str(path), clock=lambda: now)
    settings = TokenSettings(issuer=ISSUER, keys_file=str(path))
    assert _verify((first, keys, settings), claims()).kid == KID
    jwks(path, second)
    now = 60
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify((first, keys, settings), claims())
    assert _verify((second, keys, settings), claims()).kid == KID
    path.write_text('{"keys": []}', encoding="utf-8")
    now = 120
    assert keys.get(KID) is None


def test_a_failed_miss_reload_cannot_discard_or_extend_a_fresh_key(tmp_path, caplog):
    path = tmp_path / "keys.json"
    jwks(path, ec.generate_private_key(ec.SECP256R1()))
    now = 0
    keys = TokenKeys(str(path), clock=lambda: now)
    current = keys.get(KID)
    assert current is not None
    now = 20
    path.write_text('{"keys": ["private test value"]}', encoding="utf-8")
    assert keys.get("unknown") is None
    assert keys.get(KID) is current
    assert "visitor token key" in caplog.text
    assert "private test value" not in caplog.text
    now = 60
    assert keys.get(KID) is None
    jwks(path, ec.generate_private_key(ec.SECP256R1()))
    now = 80
    assert keys.get(KID) is not None


def test_a_missing_configured_key_file_fails_closed_and_reports_the_error(tmp_path, caplog):
    keys = TokenKeys(str(tmp_path / "missing.json"))
    assert keys.get(KID) is None
    assert "visitor token key" in caplog.text


@pytest.mark.parametrize("issuer,key_file", [("", True), (ISSUER, False)])
def test_an_empty_issuer_or_key_set_fails_closed(signer, issuer, key_file):
    key, keys, settings = signer
    with pytest.raises(ProblemError, match="unauthenticated"):
        _verify(
            (
                key,
                keys if key_file else TokenKeys(""),
                settings.model_copy(update={"issuer": issuer}),
            ),
            claims(),
        )


@pytest.mark.parametrize(
    ("headers", "code", "parameter"),
    [
        ([_authorization("dfo_k_example")], "invalid_api_key", None),
        ([(b"x-api-key", b"dfo_k_example")], "request_invalid", "X-API-Key"),
        (
            [_authorization("dfo_k_example"), (b"x-api-key", b"dfo_k_example")],
            "request_invalid",
            "X-API-Key",
        ),
        ([_authorization("a"), _authorization("a")], "request_invalid", "Authorization"),
        ([_authorization("a"), (b"x-api-key", b"b")], "request_invalid", "X-API-Key"),
        ([_authorization("a..b")], "unauthenticated", None),
        ([(b"authorization", b"Basic value")], "unauthenticated", None),
    ],
)
def test_supplied_credentials_cannot_fall_back_to_anonymous(signer, headers, code, parameter):
    _, keys, settings = signer
    assert verify_bearer(_request(), keys, settings) is None
    with pytest.raises(ProblemError, match=code) as refused:
        verify_bearer(_request(*headers), keys, settings)
    assert refused.value.detail
    assert (refused.value.code, refused.value.parameter) == (code, parameter)
    assert all(value.decode() not in refused.value.detail for _, value in headers if len(value) > 5)
