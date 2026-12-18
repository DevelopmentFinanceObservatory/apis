"""Verify Google service-account tokens with a locally generated key and mock cert transport."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth.exceptions import TransportError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected, OidcUnavailable

_AUD = "https://api.step6.test"
_EMAIL = "test@project.iam.gserviceaccount.com"


@pytest.fixture
def mint(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    requests = []

    def certs(_self, url, *, method, timeout, **kwargs):
        requests.append((url, method, timeout))
        return SimpleNamespace(
            status=200,
            data=json.dumps({"test": pem.decode()}).encode(),
            headers={"Cache-Control": "public, max-age=60"},
        )

    monkeypatch.setattr(google_requests.Request, "__call__", certs)

    def sign(*, key_id="test", **claims):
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
            headers={"kid": key_id},
        )

    return sign, requests


def test_worker_allows_slow_certificate_fetch_before_claiming_a_task(mint, monkeypatch):
    sign, requests = mint
    fetch = google_requests.Request.__call__

    def delayed(request, url, *, method, timeout, **kwargs):
        if timeout < 3:
            raise TransportError("certificate response took three seconds")
        return fetch(request, url, method=method, timeout=timeout, **kwargs)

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


def test_invalid_token_shape_and_unverified_issuer_audience_expiry_skip_the_network(mint):
    sign, requests = mint
    verifier = LiveOidcVerifier()
    for token in (
        "a.b.c",
        sign(iss="unrecognised"),
        sign(aud="https://other.example"),
        sign(exp=1),
    ):
        with pytest.raises(OidcRejected):
            verifier.verified_email(token, audience=_AUD)
    assert requests == []


def test_concurrent_distinct_tokens_share_one_certificate_fetch(mint, monkeypatch):
    sign, requests = mint
    tokens = [sign(sub=str(i)) for i in range(4)]
    ready = Barrier(len(tokens))
    fetching, release = Event(), Event()
    get_certs = google_requests.Request.__call__

    def park(*args, **kwargs):
        fetching.set()
        assert release.wait(5)
        return get_certs(*args, **kwargs)

    monkeypatch.setattr(google_requests.Request, "__call__", park)
    verifier = LiveOidcVerifier()

    def verify(token):
        ready.wait(5)
        return verifier.verified_email(token, audience=_AUD)

    with ThreadPoolExecutor(4) as threads:
        futures = [threads.submit(verify, token) for token in tokens]
        try:
            assert fetching.wait(5)
        finally:
            release.set()
        assert [future.result(5) for future in futures] == [_EMAIL] * len(tokens)
    assert len(requests) == 1
    assert verifier.verified_email(sign(sub="additional"), audience=_AUD) == _EMAIL
    assert len(requests) == 1


def test_a_certificate_outage_is_distinct_and_has_a_bounded_retry(mint, monkeypatch):
    sign, requests = mint
    fetch = google_requests.Request.__call__
    elapsed = 0.0
    outage = True

    def transport(*args, **kwargs):
        if outage:
            requests.append("unavailable")
            raise TransportError("connection timed out")
        return fetch(*args, **kwargs)

    monkeypatch.setattr(google_requests.Request, "__call__", transport)
    verifier = LiveOidcVerifier(certificate_clock=lambda: elapsed)
    for sub in ("one", "two"):
        with pytest.raises(OidcUnavailable):
            verifier.verified_email(sign(sub=sub), audience=_AUD)
    assert requests == ["unavailable"]
    outage = False
    elapsed = 1.1
    assert verifier.verified_email(sign(sub="three"), audience=_AUD) == _EMAIL
    assert len(requests) == 2


def test_unknown_key_refresh_is_limited_and_uses_the_rotated_certificate(mint, monkeypatch):
    sign, requests = mint
    fetch = google_requests.Request.__call__
    elapsed = 0.0
    key_name = "test"

    def rotate(*args, **kwargs):
        response = fetch(*args, **kwargs)
        public_key = json.loads(response.data)["test"]
        return SimpleNamespace(
            status=200,
            data=json.dumps({key_name: public_key}).encode(),
            headers=response.headers,
        )

    monkeypatch.setattr(google_requests.Request, "__call__", rotate)
    verifier = LiveOidcVerifier(certificate_clock=lambda: elapsed)
    assert verifier.verified_email(sign(), audience=_AUD) == _EMAIL
    for kid in ("new", "unused", "another"):
        with pytest.raises(OidcRejected):
            verifier.verified_email(sign(key_id=kid), audience=_AUD)
    assert len(requests) == 1
    key_name = "new"
    elapsed = 31.0
    assert verifier.verified_email(sign(key_id="new"), audience=_AUD) == _EMAIL
    assert len(requests) == 2


def test_known_certificate_can_verify_while_an_unknown_key_refreshes(mint, monkeypatch):
    sign, _ = mint
    fetch = google_requests.Request.__call__
    elapsed = 0.0
    verifier = LiveOidcVerifier(certificate_clock=lambda: elapsed)
    assert verifier.verified_email(sign(sub="prime"), audience=_AUD) == _EMAIL
    known, unknown = sign(sub="known"), sign(key_id="unknown")
    fetching, release = Event(), Event()

    def parked(*args, **kwargs):
        fetching.set()
        assert release.wait(5)
        return fetch(*args, **kwargs)

    monkeypatch.setattr(google_requests.Request, "__call__", parked)
    elapsed = 31.0
    with ThreadPoolExecutor(2) as threads:
        refresh = threads.submit(verifier.verified_email, unknown, audience=_AUD)
        try:
            assert fetching.wait(5)
            verified = threads.submit(verifier.verified_email, known, audience=_AUD)
            assert verified.result(1) == _EMAIL
        finally:
            release.set()
        with pytest.raises(OidcRejected):
            refresh.result(5)


def test_cached_claims_expire_at_claim_expiry_or_five_minutes(mint, monkeypatch):
    sign, _ = mint
    now = 1_000.0
    calls = []

    def verify(token, request, *, audience):
        claims = jwt.decode(token, options={"verify_signature": False})
        calls.append(claims["sub"])
        return claims

    monkeypatch.setattr(id_token, "verify_oauth2_token", verify)
    verifier = LiveOidcVerifier(clock=lambda: now)
    short = sign(iat=1_000, exp=1_020, sub="short")
    long = sign(iat=1_000, exp=1_650, sub="long")
    for token in (short, long):
        assert verifier.verified_email(token, audience=_AUD) == _EMAIL
    now = 1_025
    with pytest.raises(OidcRejected, match="expired"):
        verifier.verified_email(short, audience=_AUD)
    assert verifier.verified_email(long, audience=_AUD) == _EMAIL
    assert calls == ["short", "long"]
    now = 1_300
    assert verifier.verified_email(long, audience=_AUD) == _EMAIL
    assert calls == ["short", "long", "long"]
