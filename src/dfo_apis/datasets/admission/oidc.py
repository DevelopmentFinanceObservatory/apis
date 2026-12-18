"""Verify a Google ID token for a Datasets or Cloud Tasks service account."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from cachetools import TLRUCache

_VERIFIED_MAX = 1_024
_VERIFIED_SECONDS = 300
_CERT_TIMEOUT_SECONDS = 2.0
# A failed Cloud Tasks delivery waits 28 minutes for another attempt. Give the
# worker more time to fetch certificates without delaying interactive callers.
_WORKER_CERT_TIMEOUT_SECONDS = 10.0


class OidcRejected(Exception):
    """The bearer token failed verification. The worker route returns `reason` in its 401 body."""

    def __init__(self, *, reason: str) -> None:
        self.reason = reason
        super().__init__(f"OIDC token rejected: {reason}")


class OidcVerifier(Protocol):
    def verify(self, token: str, *, audience: str, expected_email: str) -> None:
        """Raises `OidcRejected` unless the token verifies for `audience` and `expected_email`."""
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


class LiveOidcVerifier:
    """Verify claims with Google and cache only validated email results."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._verified: TLRUCache[tuple[str, bytes], _VerifiedEmail] = TLRUCache(
            maxsize=_VERIFIED_MAX,
            ttu=lambda _key, value, now: min(value.expires, now + _VERIFIED_SECONDS),
            timer=clock,
        )

    def verified_email(self, token: str, *, audience: str) -> str:
        """Return the verified email of a Google ID token for `audience`.

        Raises:
            OidcRejected: The token, audience, issuer, expiry or verified email is invalid.
        """
        return self._verified_email(token, audience=audience, cert_timeout=_CERT_TIMEOUT_SECONDS)

    def _verified_email(self, token: str, *, audience: str, cert_timeout: float) -> str:
        if not audience:
            raise OidcRejected(reason="no audience is configured")
        cache_key = (audience, hashlib.sha256(token.encode()).digest())
        with self._lock:
            cached = self._verified.get(cache_key)
        if cached is not None:
            return cached.email

        from google.auth.exceptions import GoogleAuthError
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token
        from jwt import PyJWTError

        request = partial(google_requests.Request(), timeout=cert_timeout)
        try:
            claims = google_id_token.verify_oauth2_token(token, request, audience=audience)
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


__all__ = ["FakeOidcVerifier", "LiveOidcVerifier", "OidcRejected", "OidcVerifier"]
