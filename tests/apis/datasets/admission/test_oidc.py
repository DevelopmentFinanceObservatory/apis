"""Verify Google service-account tokens with a locally generated key and mock cert transport."""

import json
import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected

_AUD = "https://api.step6.test"
_EMAIL = "test@project.iam.gserviceaccount.com"


@pytest.fixture
def mint(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    requests = []

    def certs(_self, url, *, method, timeout):
        requests.append((url, method, timeout))
        return SimpleNamespace(status=200, data=json.dumps({"test": pem.decode()}).encode())

    monkeypatch.setattr(google_requests.Request, "__call__", certs)

    def sign(**claims):
        now = int(time.time())
        return jwt.encode(
            {
                "iss": "https://accounts.google.com",
                "iat": now,
                "exp": now + 600,
                "aud": _AUD,
                "email": _EMAIL,
                "email_verified": True,
                **claims,
            },
            key,
            algorithm="RS256",
            headers={"kid": "test"},
        )

    return sign, requests


def test_worker_allows_slow_certificate_fetch_before_claiming_a_task(mint, monkeypatch):
    from google.auth.exceptions import TransportError

    sign, requests = mint
    fetch = google_requests.Request.__call__

    def delayed(request, url, *, method, timeout):
        if timeout < 3:
            raise TransportError("certificate response took three seconds")
        return fetch(request, url, method=method, timeout=timeout)

    monkeypatch.setattr(google_requests.Request, "__call__", delayed)
    verifier = LiveOidcVerifier()
    verifier.verify(sign(), audience=_AUD, expected_email=_EMAIL)
    assert len(requests) == 1
    assert 3 <= requests[0][2] <= 10


def test_verified_email_is_cached_by_token_and_audience(mint):
    sign, requests = mint
    token = sign()
    verifier = LiveOidcVerifier()
    assert verifier.verified_email(token, audience=_AUD) == _EMAIL
    verifier.verify(token, audience=_AUD, expected_email=_EMAIL)
    assert len(requests) == 1
    assert requests[0][1:] == ("GET", 2.0)
    with pytest.raises(OidcRejected, match="configured invoker"):
        verifier.verify(
            token, audience=_AUD, expected_email="other@project.iam.gserviceaccount.com"
        )
    with pytest.raises(OidcRejected, match="did not verify"):
        verifier.verified_email(token, audience="https://other.test")


@pytest.mark.parametrize(
    "claims",
    [
        {"iss": "https://other.test"},
        {"aud": "https://other.test"},
        {"exp": 1},
        {"email_verified": False},
        {"email_verified": "true"},
        {"email": None},
    ],
)
def test_only_google_tokens_with_matching_audience_expiry_and_verified_email_pass(mint, claims):
    sign, _ = mint
    token = sign(**claims)
    with pytest.raises(OidcRejected) as refused:
        LiveOidcVerifier().verified_email(token, audience=_AUD)
    assert token not in str(refused.value)


def test_cached_claims_expire_at_claim_expiry_or_five_minutes(monkeypatch):
    now = 1_000.0
    calls = []

    def verify(token, request, *, audience):
        calls.append(token)
        expiry = 1_650 if token == "long" else 1_020
        return {"email": _EMAIL, "email_verified": True, "exp": expiry}

    monkeypatch.setattr(id_token, "verify_oauth2_token", verify)
    verifier = LiveOidcVerifier(clock=lambda: now)
    for token in ("short", "long"):
        assert verifier.verified_email(token, audience=_AUD) == _EMAIL
    now = 1_025
    with pytest.raises(OidcRejected, match="expired"):
        verifier.verified_email("short", audience=_AUD)
    assert verifier.verified_email("long", audience=_AUD) == _EMAIL
    assert calls == ["short", "long", "short"]
    now = 1_300
    assert verifier.verified_email("long", audience=_AUD) == _EMAIL
    assert calls == ["short", "long", "short", "long"]
