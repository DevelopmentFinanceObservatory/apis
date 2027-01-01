"""Google-signed ID tokens for requests to Cloud Run services.

The token goes in `X-Serverless-Authorization`, which Cloud Run checks and strips, and is added only
for `.run.app` hosts over HTTPS, so one client reads every other host unchanged. User ADC names no
service account and cannot mint. Workload Identity Federation ADC needs
`roles/iam.serviceAccountOpenIdTokenCreator` on the account itself. A failed mint is remembered
briefly so concurrent reads fail at once, and the cached token serves until its `exp`.
"""

from __future__ import annotations

import base64
import binascii
import functools
import json
import threading
import time
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Protocol, override

import httpx

if TYPE_CHECKING:
    from google.auth.transport import Request

TOKEN_HEADER = "X-Serverless-Authorization"
REFRESH_MARGIN_S = 300.0
FAILED_MINT_RETRY_S = 60.0
_CLOUD_RUN_HOST_SUFFIX = ".run.app"
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
MINTING_ROUTES = (
    "ID tokens mint from the metadata server, a service-account key file in "
    "GOOGLE_APPLICATION_CREDENTIALS, `gcloud auth application-default login "
    "--impersonate-service-account=<service account>`, or external-account credentials that "
    "impersonate a service account holding roles/iam.serviceAccountOpenIdTokenCreator on itself"
)

type TokenFetcher = Callable[[str], str]
"""Raises `CloudRunAuthError` when it cannot mint."""


class CloudRunAuthError(httpx.RequestError):
    """An `httpx.RequestError`, so a client retries it as it does a failed connection."""


class IdTokenCredentials(Protocol):
    token: str | None

    def refresh(self, request: Request) -> None: ...


class IdTokenMinter:
    """`clock` returns epoch seconds, compared with a token's `exp`."""

    def __init__(
        self,
        *,
        fetch_token: TokenFetcher | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._fetch_token = fetch_token or mint_from_adc
        self._clock = clock
        self._held: dict[str, tuple[str, float]] = {}
        self._failures: dict[str, tuple[str, float]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._locks_lock = threading.Lock()

    def fresh(self, audience: str) -> str | None:
        """Never blocks."""
        held = self._held.get(audience)
        if held is not None and held[1] - self._clock() > REFRESH_MARGIN_S:
            return held[0]
        return None

    def token(self, audience: str, *, request: httpx.Request) -> str:
        """Raises `CloudRunAuthError` with `request` when no token can be had."""
        if (token := self.fresh(audience)) is not None:
            return token
        with self._lock_for(audience):
            if (token := self.fresh(audience)) is not None:
                return token
            now = self._clock()
            failed = self._failures.get(audience)
            if failed is None or now - failed[1] >= FAILED_MINT_RETRY_S:
                try:
                    token = self._fetch_token(audience)
                    expiry = _expiry(token, audience=audience)
                except CloudRunAuthError as exc:
                    failed = self._failures[audience] = (str(exc), now)
                else:
                    self._failures.pop(audience, None)
                    self._held[audience] = (token, expiry)
                    return token
            held = self._held.get(audience)
            if held is not None and held[1] > now:
                return held[0]
            raise CloudRunAuthError(failed[0], request=request)

    def _lock_for(self, audience: str) -> threading.Lock:
        with self._locks_lock:
            return self._locks.setdefault(audience, threading.Lock())


@functools.cache
def id_token_minter() -> IdTokenMinter:
    return IdTokenMinter()


class CloudRunIdTokenAuth(httpx.Auth):
    """Minting blocks, so an async client blocks its event loop for one mint per audience per hour."""

    def __init__(self, *, minter: IdTokenMinter | None = None) -> None:
        self._minter = minter or id_token_minter()

    @override
    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response]:
        host = request.url.host.removesuffix(".")
        if host.endswith(_CLOUD_RUN_HOST_SUFFIX):
            if request.url.scheme != "https":
                raise CloudRunAuthError(
                    f"refusing to send an ID token for {host} over {request.url.scheme}; use https",
                    request=request,
                )
            token = self._minter.token(f"https://{host}", request=request)
            request.headers[TOKEN_HEADER] = f"Bearer {token}"
        yield request


@functools.cache
def cloud_run_auth() -> CloudRunIdTokenAuth:
    return CloudRunIdTokenAuth()


def mint_from_adc(audience: str) -> str:
    """The impersonation route leaks `requests` errors and `ValueError` for a non-JSON error body,
    so both raise `CloudRunAuthError` as a `GoogleAuthError` does.
    """
    import google.auth.exceptions
    import google.auth.transport.requests
    import requests

    request = google.auth.transport.requests.Request()
    try:
        credentials = adc_id_token_credentials(audience, request)
        credentials.refresh(request)
    except (
        google.auth.exceptions.GoogleAuthError,
        requests.RequestException,
        ValueError,
    ) as exc:
        raise CloudRunAuthError(
            f"cannot mint an ID token for {audience}: {exc}. {MINTING_ROUTES}"
        ) from exc
    if not credentials.token:
        raise CloudRunAuthError(f"minting an ID token for {audience} returned none")
    return credentials.token


def adc_id_token_credentials(audience: str, request: Request) -> IdTokenCredentials:
    """Raises `CloudRunAuthError` when the credentials name no service account."""
    import google.auth
    from google.auth import compute_engine, impersonated_credentials
    from google.oauth2 import service_account

    # Unscoped: impersonation scopes the source itself, and a scoped external account would spend a
    # token on its project lookup.
    source, _ = google.auth.default(request=request)
    if isinstance(source, compute_engine.Credentials):
        return compute_engine.IDTokenCredentials(
            request, audience, use_metadata_identity_endpoint=True
        )
    if isinstance(source, service_account.Credentials):
        return service_account.IDTokenCredentials(
            signer=source.signer,
            service_account_email=source.service_account_email,
            # The key file's token endpoint is only private on the credentials.
            token_uri=source._token_uri,
            target_audience=audience,
        )
    if isinstance(source, impersonated_credentials.Credentials):
        target = source
    elif email := getattr(source, "service_account_email", None):
        target = impersonated_credentials.Credentials(
            source_credentials=source,
            target_principal=email,
            # The constructor requires scopes.
            target_scopes=[_CLOUD_PLATFORM_SCOPE],
        )
    else:
        raise CloudRunAuthError(
            f"cannot mint an ID token for {audience}: the default credentials name no "
            f"service account. {MINTING_ROUTES}"
        )
    return impersonated_credentials.IDTokenCredentials(
        target_credentials=target, target_audience=audience, include_email=True
    )


def _expiry(token: str, *, audience: str) -> float:
    """Does not verify the signature."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return float(claims["exp"])
    except (IndexError, KeyError, TypeError, ValueError, binascii.Error) as exc:
        raise CloudRunAuthError(f"the ID token minted for {audience} has no readable exp") from exc
