"""Verify a Google ID token for a Datasets or Cloud Tasks service account."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from cachetools import TLRUCache

_VERIFIED_MAX = 1_024
_VERIFIED_SECONDS = 300
_MAX_TOKEN_LENGTH = 16_384
_CERT_TIMEOUT_SECONDS = 2.0
# A failed Cloud Tasks delivery waits 28 minutes for another attempt. Give the
# worker more time to fetch certificates without delaying interactive callers.
_WORKER_CERT_TIMEOUT_SECONDS = 10.0
_CERT_RESPONSE_LIMIT = 128 * 1024
_CERT_DEFAULT_TTL = 60
_CERT_MAX_TTL = 300
_UNKNOWN_KEY_REFRESH_SECONDS = 30
_FAILED_FETCH_WAIT_SECONDS = 1
_MAX_AGE = re.compile(r"max-age\s*=\s*(\d+)", re.IGNORECASE | re.ASCII)
_GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")


class OidcRejected(Exception):
    """The bearer token failed verification. The worker route returns `reason` in its 401 body."""

    def __init__(self, *, reason: str) -> None:
        self.reason = reason
        super().__init__(f"OIDC token rejected: {reason}")


class OidcUnavailable(Exception):
    """The certificate service could not verify an otherwise plausible token."""

    def __init__(self) -> None:
        super().__init__("Service-account verification is temporarily unavailable.")


class OidcVerifier(Protocol):
    def verify(self, token: str, *, audience: str, expected_email: str) -> None:
        """Check the token and invoker. Raises `OidcRejected` or `OidcUnavailable`."""
        ...


class FakeOidcVerifier:
    """Accepts listed tokens, or all tokens when `valid_tokens` is unset.

    Use `rejecting()` to reject every token.
    """

    def __init__(self, *, valid_tokens: frozenset[str] | None = None) -> None:
        self._valid_tokens = valid_tokens

    def verify(self, token: str, *, audience: str, expected_email: str) -> None:
        if self._valid_tokens is not None and token not in self._valid_tokens:
            raise OidcRejected(reason="token not in this fake's own accepted set")

    @classmethod
    def rejecting(
        cls, *, reason: str = "fake configured to reject every token"
    ) -> FakeOidcVerifier:
        verifier = cls(valid_tokens=frozenset())
        return verifier


@dataclass(frozen=True, slots=True)
class _VerifiedEmail:
    email: str
    expires: int


@dataclass(frozen=True, slots=True)
class _Certificates:
    """The bounded Google transport response and key IDs from its body."""

    status: int
    data: bytes
    headers: Mapping[str, str]
    key_ids: frozenset[str]


def _response_ttl(headers: Mapping[str, str]) -> int:
    lower = {key.lower(): value for key, value in headers.items()}
    directives = [
        directive.strip().lower() for directive in lower.get("cache-control", "").split(",")
    ]
    if set(directives).intersection({"no-cache", "no-store"}):
        return 0
    max_age = next(
        (match[1] for directive in directives if (match := _MAX_AGE.fullmatch(directive))), None
    )
    try:
        age = max(0, int(lower.get("age", "0")))
        ttl = _CERT_DEFAULT_TTL if max_age is None else int(max_age)
    except ValueError:
        return 0
    return max(0, min(_CERT_MAX_TTL, ttl - age))


def _fetch(url: str, *, method: str, timeout: float) -> _Certificates:
    from google.auth.exceptions import TransportError
    from google.auth.transport import requests as google_requests

    try:
        response = google_requests.Request()(
            url, method=method, timeout=timeout, allow_redirects=False
        )
        if response.status != 200 or len(response.data) > _CERT_RESPONSE_LIMIT:
            raise OidcUnavailable()
        document = json.loads(response.data)
    except (TransportError, UnicodeError, ValueError, RecursionError):
        raise OidcUnavailable() from None
    if not isinstance(document, dict) or not document:
        raise OidcUnavailable()
    if "keys" in document:
        keys = document["keys"]
        if (
            not isinstance(keys, list)
            or not keys
            or not all(
                isinstance(key, dict) and isinstance(key.get("kid"), str) and key["kid"]
                for key in keys
            )
        ):
            raise OidcUnavailable()
        key_ids = frozenset(key["kid"] for key in keys)
    else:
        if not all(key and isinstance(value, str) and value for key, value in document.items()):
            raise OidcUnavailable()
        key_ids = frozenset(document)
    return _Certificates(response.status, response.data, response.headers, key_ids)


class _CertificateCache:
    """Keep one public certificate set. A cold read or refresh has one outbound caller."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._cached: tuple[_Certificates, float] | None = None
        self._refresh_after = 0.0
        self._failed_until = 0.0

    def _current(self, now: float) -> _Certificates | None:
        cached = self._cached
        return cached[0] if cached is not None and cached[1] > now else None

    def request(self, url: str, *, method: str, key_id: str, timeout: float) -> _Certificates:
        # A miss for a new key does not block readers of the current certificate set.
        current = self._current(self._clock())
        if current is not None and key_id in current.key_ids:
            return current
        if not self._lock.acquire(timeout=timeout):
            raise OidcUnavailable()
        try:
            now = self._clock()
            current = self._current(now)
            if current is not None and key_id in current.key_ids:
                return current
            if now < self._failed_until:
                raise OidcUnavailable()
            if current is not None and now < self._refresh_after:
                return current
            try:
                certs = _fetch(url, method=method, timeout=timeout)
            except OidcUnavailable:
                self._failed_until = self._clock() + _FAILED_FETCH_WAIT_SECONDS
                raise
            now = self._clock()
            self._cached = certs, now + _response_ttl(certs.headers)
            self._refresh_after = now + _UNKNOWN_KEY_REFRESH_SECONDS
            return certs
        finally:
            self._lock.release()


def _plausible_key(token: str, *, audience: str, now: float) -> str:
    """Reject unsuitable unverified claims before consulting the certificate service."""
    import jwt

    try:
        header = jwt.get_unverified_header(token)
        claims = jwt.decode(token, options={"verify_signature": False})
    except (jwt.PyJWTError, ValueError, RecursionError):
        raise OidcRejected(reason="token did not verify") from None
    key_id, expiry, issued = header.get("kid"), claims.get("exp"), claims.get("iat")
    if type(expiry) is int and expiry <= now:
        raise OidcRejected(reason="token is expired")
    if (
        claims.get("aud") != audience
        or claims.get("iss") not in _GOOGLE_ISSUERS
        or type(expiry) is not int
        or type(issued) is not int
        or issued > now
        or header.get("alg") != "RS256"
        or not isinstance(key_id, str)
        or not 1 <= len(key_id) <= 128
        or not key_id.isascii()
        or not key_id.isprintable()
    ):
        raise OidcRejected(reason="token did not verify")
    return key_id


class LiveOidcVerifier:
    """Verify claims with Google and cache only validated email results."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
        certificate_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._certificates = _CertificateCache(certificate_clock)
        self._verified: TLRUCache[tuple[str, bytes], _VerifiedEmail] = TLRUCache(
            maxsize=_VERIFIED_MAX,
            ttu=lambda _key, value, now: min(value.expires, now + _VERIFIED_SECONDS),
            timer=clock,
        )

    def verified_email(self, token: str, *, audience: str) -> str:
        """Return the verified email of a Google ID token for `audience`.

        Raises:
            OidcRejected: The token, audience, issuer, expiry or verified email is invalid.
            OidcUnavailable: Google's certificates could not be fetched in time.
        """
        return self._verified_email(token, audience=audience, cert_timeout=_CERT_TIMEOUT_SECONDS)

    def _verified_email(self, token: str, *, audience: str, cert_timeout: float) -> str:
        if not audience:
            raise OidcRejected(reason="no audience is configured")
        if len(token) > _MAX_TOKEN_LENGTH:
            raise OidcRejected(reason="token is too long")
        if not token.isascii():
            raise OidcRejected(reason="token did not verify")
        cache_key = (audience, hashlib.sha256(token.encode()).digest())
        with self._lock:
            cached = self._verified.get(cache_key)
        if cached is not None:
            return cached.email

        from google.auth.exceptions import GoogleAuthError, TransportError
        from google.oauth2 import id_token as google_id_token
        from jwt import PyJWTError

        key_id = _plausible_key(token, audience=audience, now=self._clock())
        request = partial(self._certificates.request, key_id=key_id, timeout=cert_timeout)
        try:
            claims = google_id_token.verify_oauth2_token(token, request, audience=audience)
        except TransportError:
            raise OidcUnavailable() from None
        except (GoogleAuthError, PyJWTError, KeyError, TypeError, ValueError, RecursionError):
            raise OidcRejected(reason="token did not verify") from None
        email = claims.get("email")
        if (
            not isinstance(email, str)
            or not email
            or not email.isascii()
            or not email.isprintable()
            or claims.get("email_verified") is not True
        ):
            raise OidcRejected(reason="token's own email claim is not verified")
        expiry = claims.get("exp")
        if type(expiry) is not int or expiry <= self._clock():
            raise OidcRejected(reason="token is expired")
        with self._lock:
            self._verified[cache_key] = _VerifiedEmail(email=email, expires=expiry)
        return email

    def verify(self, token: str, *, audience: str, expected_email: str) -> None:
        """Verify the claim and require the account configured for the worker route."""
        email = self._verified_email(
            token, audience=audience, cert_timeout=_WORKER_CERT_TIMEOUT_SECONDS
        )
        if email != expected_email:
            raise OidcRejected(reason="token email is not the configured invoker")


__all__ = [
    "FakeOidcVerifier",
    "LiveOidcVerifier",
    "OidcRejected",
    "OidcUnavailable",
    "OidcVerifier",
]
