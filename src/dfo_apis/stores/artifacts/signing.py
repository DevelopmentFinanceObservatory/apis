"""Create V4 signed GET URLs through IAM `signBlob`.

Cloud Run uses IAM-managed service-account credentials. ADC is discovered once
per process and refreshed only when its token is missing or expired.
`google-cloud-storage` builds the URL and `google.auth.iam.Signer` signs it with
that token, over connections kept for the process (`_signing_request`).
The account needs `roles/iam.serviceAccountTokenCreator` on itself.

This store caps URLs at one hour, below V4's seven-day maximum.

With `STORAGE_EMULATOR_HOST` set, which `google-cloud-storage` also reads to send every call
to a GCS emulator, and `DFO_LOCAL_STACK=1`, which only the local stack's `local.env` sets,
`sign_get_url` returns the object's unsigned media link, with the response-type and disposition
overrides in its query, and does not need any credentials. `STORAGE_EMULATOR_HOST` set without
`DFO_LOCAL_STACK=1` refuses with `StorageEmulatorRefused` when a `LiveArtifactStore` is built,
at start-up, and on every signing (`emulator_host`). The link is
on `STORAGE_EMULATOR_LINK_BASE` when that is set, as the local stack sets it to the API's
origin, which serves the emulator's media path, and on the emulator otherwise. The emulator
checks no signature and ignores the overrides.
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

# V4's maximum signed-URL lifetime.
V4_MAX_TTL = timedelta(days=7)

# Store-specific lifetime cap for signed URLs.
SIGNED_URL_TTL_CEILING = timedelta(hours=1)

# GCS truncates expiry to whole seconds. Shorter TTLs produce expired URLs.
SIGNED_URL_TTL_FLOOR = timedelta(seconds=1)

# Signed URL reuse window. A cached URL can be this much older than the response including
# it, so a caller signs for longer than this to hand out a URL with time left.
SIGNED_URL_REUSE_WINDOW = timedelta(minutes=1)

# The variable `google-cloud-storage` reads to point its client at a GCS emulator.
STORAGE_EMULATOR_ENV = "STORAGE_EMULATOR_HOST"

# The origin an emulator media link is served on, where it is not the emulator itself.
STORAGE_EMULATOR_LINK_BASE_ENV = "STORAGE_EMULATOR_LINK_BASE"

# Set to 1 by the local stack alone. It is the one setting under which the emulator's unsigned
# links go out.
LOCAL_STACK_ENV = "DFO_LOCAL_STACK"

# Seconds one `signBlob` attempt waits to connect, and then for each read. A signature takes
# about 0.1 s, and a kept connection whose peer has gone silently answers nothing.
_SIGN_TIMEOUT_SECONDS = 10

# The threads `/v2` signs links on in one instance (`dfo_apis.v2.runtime`), and the connections to
# `signBlob` the process keeps open, so a burst on every thread leaves each connection for the next.
SIGNINGS_PER_INSTANCE = 40


def emulator_host() -> str | None:
    """The GCS emulator `STORAGE_EMULATOR_HOST` names, or `None` when it is unset.

    Raises:
        StorageEmulatorRefused: It is set and `DFO_LOCAL_STACK` is not `1`.
    """
    host = os.environ.get(STORAGE_EMULATOR_ENV)
    if not host:
        return None
    if os.environ.get(LOCAL_STACK_ENV) != "1":
        raise StorageEmulatorRefused
    return host


class _ServiceAccountCredentials(Protocol):
    """The ADC surface IAM signing reads. Cloud Run's compute-engine credentials include the
    service-account email that `google.auth.credentials.Credentials` does not declare."""

    service_account_email: str
    token: str | None

    @property
    def valid(self) -> bool: ...

    def refresh(self, request: _GoogleAuthRequest) -> None: ...


def _signing_request() -> _GoogleAuthRequest:
    """A transport that keeps its connections open between calls, for any thread to use.

    The connection pool under a `requests.Session` is thread-safe. The session's cookie jar is
    the state a response could change, so the session accepts no cookies. A call whose kept
    connection turns out closed is sent once more at once, on another connection, since signing
    the same bytes twice has no effect. Every HTTP status is returned to the caller. It keeps up to
    `SIGNINGS_PER_INSTANCE` connections. A call past those opens one that is closed after it.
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
    """Signs as the service account `email` through IAM, with a fixed access `token`.

    The token credentials have no expiry, so signing never refreshes them:
    `ProcessCredentials.current` does, under its lock.
    """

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
    """This process's ADC, discovered on first use and refreshed only when invalid, and the
    transport its signatures go over (`signing_request`).

    `google.auth` reports a credential invalid when it has no token or the token is
    within its refresh threshold of expiry.
    """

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
"""The method a URL is signed for. Storage refuses a URL sent with any other."""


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
    """Sign one URL for a `method` request of `object_name` with the requested response type and disposition
    in its query. `digest` names the bytes in a signing error.

    On the local stack (`emulator_host`), returns the object's unsigned media link instead, on
    `STORAGE_EMULATOR_LINK_BASE` when that is set and on the emulator otherwise.

    Raises `ValueError` outside the store TTL bounds before credential or
    network work, and `StorageEmulatorRefused` for an emulator outside the local stack.
    Signing failures raise `ArtifactSigningError` with safe error details.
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
    """The emulator's media download path for `object_name` in `bucket`, query included."""
    return f"/download/storage/v1/b/{bucket}/o/{quote(object_name, safe='')}?alt=media"


def _emulator_media_url(
    base: str, *, bucket: str, object_name: str, response_type: str, response_disposition: str
) -> str:
    """The media download URL for `object_name` in `bucket` under `base`, with the response
    overrides a signed URL includes."""
    overrides = urlencode(
        {
            "response-content-type": response_type,
            "response-content-disposition": response_disposition,
        },
        quote_via=quote,
    )
    path = emulator_media_path(bucket=bucket, object_name=object_name)
    return f"{base.rstrip('/')}{path}&{overrides}"
