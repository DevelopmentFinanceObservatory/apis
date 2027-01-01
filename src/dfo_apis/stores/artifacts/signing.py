"""V4 signed GET URLs through IAM `signBlob`.

The service account needs `roles/iam.serviceAccountTokenCreator` on itself. With a GCS emulator
(`STORAGE_EMULATOR_HOST`) and `DFO_LOCAL_STACK=1`, links are unsigned media links; an emulator
without that flag is refused.
"""

from __future__ import annotations

import os
import threading
from datetime import timedelta
from functools import partial
from http.cookiejar import DefaultCookiePolicy
from typing import Literal, Protocol, cast, override
from urllib.parse import quote, urlencode

import google.auth
import requests
from google.api_core.exceptions import GoogleAPICallError
from google.auth import iam
from google.auth.credentials import Signing
from google.auth.transport.requests import Request as _GoogleAuthRequest
from google.cloud import storage
from google.cloud.storage.retry import DEFAULT_RETRY
from google.oauth2.credentials import Credentials as _TokenCredentials
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from dfo_apis.stores.artifacts.errors import ArtifactSigningError, StorageEmulatorRefused

V4_MAX_TTL = timedelta(days=7)

SIGNED_URL_TTL_CEILING = timedelta(hours=1)

# GCS truncates expiry to whole seconds, so shorter TTLs produce expired URLs.
SIGNED_URL_TTL_FLOOR = timedelta(seconds=1)

# A cached URL can be this old, so sign for longer than this.
SIGNED_URL_REUSE_WINDOW = timedelta(minutes=1)

STORAGE_EMULATOR_ENV = "STORAGE_EMULATOR_HOST"

# For an emulator link served on another origin than the emulator.
STORAGE_EMULATOR_LINK_BASE_ENV = "STORAGE_EMULATOR_LINK_BASE"

LOCAL_STACK_ENV = "DFO_LOCAL_STACK"

# Per connect and per read: a silently dead kept connection never answers.
_SIGN_TIMEOUT_SECONDS = 10

# Matches the threads `/v2` signs on, so a burst leaves each connection for the next.
SIGNINGS_PER_INSTANCE = 40


def emulator_host() -> str | None:
    """Raises `StorageEmulatorRefused` when set without `DFO_LOCAL_STACK=1`."""
    host = os.environ.get(STORAGE_EMULATOR_ENV)
    if not host:
        return None
    if os.environ.get(LOCAL_STACK_ENV) != "1":
        raise StorageEmulatorRefused
    return host


class _ServiceAccountCredentials(Protocol):
    service_account_email: str
    token: str | None

    @property
    def valid(self) -> bool: ...

    def refresh(self, request: _GoogleAuthRequest) -> None: ...


def _signing_request() -> _GoogleAuthRequest:
    """A transport that keeps connections open, shared across threads.

    Cookies are refused, as the cookie jar is the state a response could change. A dead kept
    connection is retried once, which is safe since signing twice has no effect.
    """
    session = requests.Session()
    session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
    resend_once = Retry(
        total=1,
        allowed_methods=None,
        status_forcelist=(),
        respect_retry_after_header=False,
        backoff_factor=0,
    )
    session.mount(
        "https://", HTTPAdapter(max_retries=resend_once, pool_maxsize=SIGNINGS_PER_INSTANCE)
    )
    return _GoogleAuthRequest(session)


class _IamSigning(Signing):
    """The token has no expiry here, so only `ProcessCredentials.current` refreshes, under its lock."""

    def __init__(
        self, *, request: _GoogleAuthRequest, email: str, token: str | None, universe_domain: str
    ) -> None:
        self._email = email
        self._signer = iam.Signer(
            partial(request, timeout=_SIGN_TIMEOUT_SECONDS),
            _TokenCredentials(token, universe_domain=universe_domain),
            email,
        )

    @override
    def sign_bytes(self, message: bytes) -> bytes:
        return DEFAULT_RETRY(self._signer.sign)(message)

    @property
    @override
    def signer_email(self) -> str:
        return self._email

    @property
    @override
    def signer(self) -> iam.Signer:
        return self._signer


class ProcessCredentials:
    """This process's ADC, refreshed only when invalid."""

    def __init__(self) -> None:
        self.signing_request = _signing_request()
        self._lock = threading.Lock()
        self._credentials: _ServiceAccountCredentials | None = None

    def current(self) -> _ServiceAccountCredentials:
        with self._lock:
            if self._credentials is None:
                credentials, _project = google.auth.default()
                self._credentials = cast(_ServiceAccountCredentials, credentials)
            if not self._credentials.valid:
                self._credentials.refresh(_GoogleAuthRequest())
            return self._credentials


process_credentials = ProcessCredentials()

SignedMethod = Literal["GET", "HEAD"]
"""Storage refuses a signed URL sent with any other method."""


def sign_get_url(
    *,
    client: storage.Client,
    bucket: str,
    object_name: str,
    digest: str,
    ttl: timedelta,
    response_type: str,
    response_disposition: str,
    method: SignedMethod = "GET",
) -> str:
    """Sign one URL, or return the unsigned media link on the local stack.

    Raises `ValueError` outside the TTL bounds, `StorageEmulatorRefused`, or `ArtifactSigningError`
    with safe details.
    """
    if ttl <= timedelta(0):
        raise ValueError(f"ttl must be positive, got {ttl!r}")
    if ttl < SIGNED_URL_TTL_FLOOR:
        raise ValueError(
            f"ttl {ttl!r} is below this store's {SIGNED_URL_TTL_FLOOR!r} floor -- "
            f"V4 signing serializes ttl with whole-second resolution, so anything "
            f"shorter would sign an already-expired URL"
        )
    if ttl > SIGNED_URL_TTL_CEILING:
        raise ValueError(
            f"ttl {ttl!r} exceeds this store's {SIGNED_URL_TTL_CEILING!r} ceiling "
            f"(V4 signed URLs cap at {V4_MAX_TTL!r} regardless)"
        )
    if emulator := emulator_host():
        return _emulator_media_url(
            os.environ.get(STORAGE_EMULATOR_LINK_BASE_ENV) or emulator,
            bucket=bucket,
            object_name=object_name,
            response_type=response_type,
            response_disposition=response_disposition,
        )
    signing_failed = False
    error_class_name: str | None = None
    error_status_code: int | None = None
    try:
        credentials = process_credentials.current()
        blob = client.bucket(bucket).blob(object_name)
        return blob.generate_signed_url(
            version="v4",
            expiration=ttl,
            method=method,
            credentials=_IamSigning(
                request=process_credentials.signing_request,
                email=credentials.service_account_email,
                token=credentials.token,
                universe_domain=client.universe_domain,
            ),
            response_type=response_type,
            response_disposition=response_disposition,
        )
    except Exception as exc:
        # Capture safe fields, then raise after this block to keep driver context out.
        error_class_name = type(exc).__qualname__
        error_status_code = exc.code if isinstance(exc, GoogleAPICallError) else None
        signing_failed = True
    if signing_failed:
        raise ArtifactSigningError(
            bucket=bucket,
            object_name=object_name,
            digest=digest,
            error_class_name=error_class_name,
            status_code=error_status_code,
        )
    raise AssertionError("unreachable: the try block above either returns or raises")


def emulator_media_path(*, bucket: str, object_name: str) -> str:
    return f"/download/storage/v1/b/{bucket}/o/{quote(object_name, safe='')}?alt=media"


def _emulator_media_url(
    base: str, *, bucket: str, object_name: str, response_type: str, response_disposition: str
) -> str:
    overrides = urlencode(
        {
            "response-content-type": response_type,
            "response-content-disposition": response_disposition,
        },
        quote_via=quote,
    )
    path = emulator_media_path(bucket=bucket, object_name=object_name)
    return f"{base.rstrip('/')}{path}&{overrides}"
