"""Verify an API key sent to `/v2`: its signed tag here, then its account at the website.

The website issues and revokes keys and is the only holder of the records. The tag lets a made-up
key be refused in process. A key it recently confirmed keeps working through a website outage. A
keyed request is never served as an anonymous one. Neither a key nor its hash is logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import re
import string
import time
import zlib
from base64 import urlsafe_b64encode
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol
from urllib.parse import urlsplit

import httpx
from anyio import CapacityLimiter
from anyio.to_thread import run_sync
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.datasets.admission.principals import SERVICE_TOKEN_HEADER
from dfo_apis.v2.access import (
    API_KEY_STATE,
    invalid_key,
    read_key,
    refuse_failed_key,
    valid_subject,
)
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.cloud_run_auth import (
    CloudRunAuthError,
    CloudRunIdTokenAuth,
    IdTokenMinter,
    id_token_minter,
)

logger = logging.getLogger(__name__)

INTROSPECTION_PATH = "/api/internal/api-keys/introspect"
FRESH_SECONDS = 60
OUTAGE_SECONDS = 600
ANSWER_SECONDS = 3.0
"""The longest a request waits for its key's check."""
RETRY_SECONDS = 5
"""How long a failed check, or the answer standing in for it, is reused, so that an outage does not
make every request wait to the deadline.
"""
_CACHE_MAX = 10_000
_ISSUER_TIMEOUT_SECONDS = 3.0
_ISSUER_THREADS = 8
_REPLY_LIMIT = 16_384

_DIGITS = string.digits + string.ascii_uppercase + string.ascii_lowercase
_PREFIX = "dfo_k_"
_KEY = re.compile(r"(dfo_k_[A-Za-z]{32})([0-9A-Za-z]{8})([0-9A-Za-z]{6})", re.ASCII)
_SECRET_MIN = 32


class ApiKeySettings(BaseSettings):
    """`API_KEY_TAG_SECRETS`, the comma-separated secrets a key's tag may be signed with, under
    the name the website reads, and `DFO_API_KEY_ISSUER_URL`, the website's origin."""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    tag_secrets: SecretStr = Field(
        default=SecretStr(""), validation_alias="API_KEY_TAG_SECRETS", repr=False
    )
    issuer_url: str = Field(default="", validation_alias="DFO_API_KEY_ISSUER_URL")


def _account_subject(value: str) -> str:
    if not valid_subject(value, guest=False) or value == "website":
        raise ValueError("not an account subject")
    return value


KeyId = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[\x21-\x7e]+$")]
AccountSubject = Annotated[str, AfterValidator(_account_subject)]


class KeyedAccount(BaseModel):
    """What the website says of a key it knows. A limit it does not name is not set."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    key_id: KeyId
    account: AccountSubject
    rate_limit: Annotated[int, Field(strict=True, ge=1)] | None = None
    daily_limit: Annotated[int, Field(strict=True, ge=1)] | None = None
    key_daily_limit: Annotated[int, Field(strict=True, ge=1)] | None = None


class IssuerUnavailable(Exception):
    """The website did not give a usable answer for a key."""


class KeyIssuer(Protocol):
    def introspect(self, key_hash: str) -> KeyedAccount | None:
        """`None` for a key the website does not know. Blocks. Raises `IssuerUnavailable`."""
        ...

    def close(self) -> None: ...


def _base62(value: int, width: int) -> str:
    out = ""
    for _ in range(width):
        value, digit = divmod(value, 62)
        out = _DIGITS[digit] + out
    return out


def key_tag(signed: str, secret: str) -> str:
    digest = hmac.new(secret.encode(), signed.encode(), hashlib.sha256).digest()
    return _base62(int.from_bytes(digest[:8], "big") % 62**8, 8)


def key_checksum(body: str) -> str:
    return _base62(zlib.crc32(body.encode()), 6)


def tag_holds(key: str, secrets: Sequence[str]) -> bool:
    """Every secret is tried, so the time does not say which one signed it."""
    parts = _KEY.fullmatch(key)
    if parts is None:
        return False
    signed, tag, checksum = parts.groups()
    if key_checksum(signed.removeprefix(_PREFIX) + tag) != checksum:
        return False
    held = False
    for secret in secrets:
        held |= hmac.compare_digest(key_tag(signed, secret), tag)
    return held


def key_hash(key: str) -> str:
    """The form in which the website stores a key: base64url SHA-256 without padding."""
    return urlsafe_b64encode(hashlib.sha256(key.encode()).digest()).rstrip(b"=").decode()


class HttpKeyIssuer:
    """Ask the website for a key's account, proved by a Google ID token for its origin.

    The website reads the token from `X-DFO-Service-Token`. A `.run.app` origin also gets it in
    `X-Serverless-Authorization`, which Cloud Run checks and does not pass on.
    """

    def __init__(
        self,
        origin: str,
        *,
        minter: IdTokenMinter | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._origin = origin
        self._minter = minter or id_token_minter()
        self._client = httpx.Client(
            base_url=origin,
            auth=CloudRunIdTokenAuth(minter=self._minter),
            timeout=_ISSUER_TIMEOUT_SECONDS,
            follow_redirects=False,
            transport=transport,
        )

    def introspect(self, key_hash: str) -> KeyedAccount | None:
        request = self._client.build_request("POST", INTROSPECTION_PATH, json={"hash": key_hash})
        try:
            request.headers[SERVICE_TOKEN_HEADER] = self._minter.token(
                self._origin, request=request
            )
            response = self._client.send(request)
            if response.status_code != 200 or len(response.content) > _REPLY_LIMIT:
                logger.warning("The API key issuer answered %s", response.status_code)
                raise IssuerUnavailable
            reply = response.json()
        except (
            CloudRunAuthError,
            httpx.HTTPError,
            ValueError,
            RecursionError,
            RuntimeError,
        ) as exc:
            logger.warning("The API key issuer gave no answer: %s", type(exc).__name__)
            raise IssuerUnavailable from None
        if not isinstance(reply, dict) or type(reply.get("known")) is not bool:
            logger.warning("The API key issuer's answer has no `known`")
            raise IssuerUnavailable
        if not reply["known"]:
            return None
        try:
            return KeyedAccount.model_validate(reply)
        except ValidationError as exc:
            logger.warning("The API key issuer's answer has %d invalid fields", exc.error_count())
            raise IssuerUnavailable from None

    def close(self) -> None:
        self._client.close()


@dataclass(slots=True)
class _Answer:
    account: KeyedAccount | None
    asked: float
    retry_at: float


@dataclass(slots=True)
class ApiKeyVerifier:
    """The tag secrets, the issuer and the answers kept by key hash. Used from one event loop.

    An answer's age counts from when its call was asked for, so that a revocation the call missed is
    seen within `FRESH_SECONDS`. `max_answers` bounds answers and failed checks separately, so
    failures displace no confirmed key.
    """

    secrets: tuple[str, ...] = field(repr=False)
    issuer: KeyIssuer
    clock: Callable[[], float] = time.monotonic
    max_answers: int = _CACHE_MAX
    answer_seconds: float = ANSWER_SECONDS
    _answers: OrderedDict[str, _Answer] = field(default_factory=OrderedDict)
    _failed: OrderedDict[str, float] = field(default_factory=OrderedDict)
    _asking: dict[str, asyncio.Task[KeyedAccount | None]] = field(default_factory=dict)
    _threads: CapacityLimiter = field(default_factory=lambda: CapacityLimiter(_ISSUER_THREADS))

    async def account(self, key: str) -> KeyedAccount | None:
        """`None` for a key that is malformed, forged or unknown. Raises `IssuerUnavailable`."""
        if not tag_holds(key, self.secrets):
            return None
        hashed = key_hash(key)
        held = self._answers.get(hashed)
        if held is not None and self.clock() < held.retry_at:
            self._answers.move_to_end(hashed)
            return held.account
        if self._failed_lately(hashed):
            raise IssuerUnavailable
        task = self._asking.get(hashed)
        if task is None:
            task = asyncio.create_task(self._ask(hashed))
            self._asking[hashed] = task
            task.add_done_callback(lambda done: self._asked(hashed, done))
        try:
            async with asyncio.timeout(self.answer_seconds):
                # A client that disconnects or times out leaves the call running for the others.
                return await asyncio.shield(task)
        except TimeoutError:
            logger.warning("The API key issuer gave no answer within %s s", self.answer_seconds)
        except IssuerUnavailable:
            pass
        return self._confirmed(hashed)

    def _confirmed(self, hashed: str) -> KeyedAccount | None:
        held = self._answers.get(hashed)
        now = self.clock()
        if held is not None and now < held.retry_at:
            # Another waiter was here first, or the answer came as the wait ended.
            return held.account
        if held is None or held.account is None or now >= held.asked + OUTAGE_SECONDS:
            self._answers.pop(hashed, None)
            if not self._failed_lately(hashed):
                self._failed[hashed] = now + RETRY_SECONDS
                _trim(self._failed, self.max_answers)
            raise IssuerUnavailable
        held.retry_at = min(now + RETRY_SECONDS, held.asked + OUTAGE_SECONDS)
        return held.account

    def _failed_lately(self, hashed: str) -> bool:
        retry_at = self._failed.get(hashed)
        if retry_at is None:
            return False
        if self.clock() < retry_at:
            return True
        del self._failed[hashed]
        return False

    def _asked(self, hashed: str, task: asyncio.Task[KeyedAccount | None]) -> None:
        self._asking.pop(hashed, None)
        if not task.cancelled():
            # Marks the exception as read, since every waiter may have gone.
            task.exception()

    async def _ask(self, hashed: str) -> KeyedAccount | None:
        asked = self.clock()
        account = await run_sync(self.issuer.introspect, hashed, limiter=self._threads)
        self._answers[hashed] = _Answer(account, asked, asked + FRESH_SECONDS)
        self._answers.move_to_end(hashed)
        _trim(self._answers, self.max_answers)
        self._failed.pop(hashed, None)
        return account

    def close(self) -> None:
        self.issuer.close()


def _trim(kept: OrderedDict[str, Any], most: int) -> None:
    while len(kept) > most:
        kept.popitem(last=False)


def verifier_from(settings: ApiKeySettings) -> ApiKeyVerifier | None:
    """Raises `ValueError` for one setting without the other, a secret under 32 characters or an
    issuer that is not an HTTPS origin.
    """
    secrets = tuple(
        secret
        for part in settings.tag_secrets.get_secret_value().split(",")
        if (secret := part.strip())
    )
    origin = settings.issuer_url.strip().rstrip("/")
    if not secrets and not origin:
        return None
    if not secrets or not origin:
        raise ValueError("API_KEY_TAG_SECRETS and DFO_API_KEY_ISSUER_URL are set together")
    if any(len(secret) < _SECRET_MIN for secret in secrets):
        raise ValueError(f"API_KEY_TAG_SECRETS needs secrets of at least {_SECRET_MIN} characters")
    parts = urlsplit(origin)
    if parts.scheme != "https" or not parts.netloc or origin != f"https://{parts.netloc}":
        raise ValueError("DFO_API_KEY_ISSUER_URL must be an HTTPS origin")
    return ApiKeyVerifier(secrets, HttpKeyIssuer(origin))


def api_key_verifier() -> ApiKeyVerifier | None:
    return verifier_from(ApiKeySettings())


class VerifyApiKey:
    def __init__(self, app: ASGIApp, *, verifier: ApiKeyVerifier) -> None:
        self.app = app
        self.verifier = verifier

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            scope.setdefault("state", {})[API_KEY_STATE] = await self._outcome(Request(scope))
        await self.app(scope, receive, send)

    async def _outcome(self, request: Request) -> KeyedAccount | ProblemError | None:
        try:
            key = read_key(request)
            if key is None:
                return None
            return await self.verifier.account(key) or invalid_key()
        except ProblemError as refused:
            return refused
        except IssuerUnavailable:
            return ProblemError(
                "upstream_unavailable",
                detail="The API key could not be checked. Retry shortly.",
                retry_after=RETRY_SECONDS,
            )


def presented_key(request: Request) -> KeyedAccount | None:
    """Raises the `ProblemError` `VerifyApiKey` kept for a key it refused or could not check."""
    refuse_failed_key(request)
    return getattr(request.state, API_KEY_STATE, None)


__all__ = [
    "INTROSPECTION_PATH",
    "ApiKeySettings",
    "ApiKeyVerifier",
    "HttpKeyIssuer",
    "IssuerUnavailable",
    "KeyIssuer",
    "KeyedAccount",
    "VerifyApiKey",
    "api_key_verifier",
    "key_checksum",
    "key_hash",
    "key_tag",
    "presented_key",
    "tag_holds",
    "verifier_from",
]
