"""Verify website-issued visitor tokens with the environment's pinned public keys."""

from __future__ import annotations

import hmac
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NoReturn

import jwt
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePublicKey
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.requests import Request

from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.wire.caller import (
    CALLER_KEY_DIGEST_LENGTH,
    CALLER_KEY_PREFIXES,
    CALLER_PRINCIPAL_HEADER,
)

_KEY_RELOAD_SECONDS = 60
_LEEWAY_SECONDS = 60
_TOKEN_SECONDS = 600
_COMPACT_JWS = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")
ADDRESS_KEY = re.compile(rf"{CALLER_KEY_PREFIXES['address']}[0-9a-f]{{{CALLER_KEY_DIGEST_LENGTH}}}")
_GUEST_SUB = re.compile(r"guest_[a-zA-Z2-7]{26}")
_SUB = re.compile(r"[^\s\x00-\x1f\x7f]{1,256}")
_KID = re.compile(r"[\x21-\x7e]{1,128}")
_JTI = re.compile(r"[A-Za-z0-9_-]{21}[AQgw]")
USER_SCOPES = frozenset({"builds", "components"})
"""What an account may do, whether its user token or its API key names it."""
API_KEY_STATE = "v2_api_key"
"""The request state `api_keys.VerifyApiKey` keeps a key's account or refusal in."""
_KEY_MARK = "dfo_"
_SCOPES = {
    "user": USER_SCOPES,
    "guest": frozenset({"components"}),
    "first-party": frozenset({"builds", "components", "listed"}),
}


class TokenSettings(BaseSettings):
    """The issuer, audience and mounted key set of this API environment."""

    model_config = SettingsConfigDict(env_prefix="DFO_TOKEN_")

    issuer: str = ""
    audience: str = "api.developmentfinance.org"
    keys_file: str = ""


class TokenKeys:
    """Refresh mounted keys at least once per active minute, even for known IDs.

    An unknown ID can trigger an early refresh. A failed read cannot extend
    the old keys' lifetime. A valid empty set revokes all keys immediately.
    """

    def __init__(self, path: str, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        now = clock()
        loaded = self._load()
        self._keys = loaded or {}
        self._expires = now + _KEY_RELOAD_SECONDS
        self._reload_at = self._expires if loaded is None else now

    def get(self, kid: str) -> EllipticCurvePublicKey | None:
        """Return a current key, limiting reads of the mount to one per minute after startup."""
        with self._lock:
            now = self._clock()
            if now >= self._reload_at and (now >= self._expires or kid not in self._keys):
                self._reload_at = now + _KEY_RELOAD_SECONDS
                loaded = self._load()
                if loaded is not None:
                    self._keys = loaded
                    self._expires = self._reload_at
            return self._keys.get(kid) if now < self._expires else None

    def _load(self) -> dict[str, EllipticCurvePublicKey] | None:
        if not self._path:
            return {}
        keys = self._read_keys()
        if keys is None:
            logging.getLogger(__name__).error("Could not load the mounted visitor token key set")
        return keys

    def _read_keys(self) -> dict[str, EllipticCurvePublicKey] | None:
        try:
            jwks = json.loads(Path(self._path).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(jwks, dict) or not isinstance(entries := jwks.get("keys"), list):
            return None
        keys: dict[str, EllipticCurvePublicKey] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            kid = entry.get("kid")
            if (
                not isinstance(kid, str)
                or _KID.fullmatch(kid) is None
                or kid in keys
                or entry.get("kty") != "EC"
                or entry.get("crv") != "P-256"
                or entry.get("alg", "ES256") != "ES256"
                or entry.get("use", "sig") != "sig"
                or "d" in entry
            ):
                return None
            try:
                key = jwt.PyJWK(entry, algorithm="ES256").key
            except (jwt.PyJWTError, ValueError, TypeError):
                return None
            if not isinstance(key, EllipticCurvePublicKey):
                return None
            keys[kid] = key
        return keys


@lru_cache(maxsize=1)
def token_verifier() -> tuple[TokenKeys, TokenSettings]:
    """Load settings and public keys once per process, during `/v2` startup."""
    settings = TokenSettings()
    return TokenKeys(settings.keys_file), settings


@dataclass(frozen=True, slots=True, kw_only=True)
class Visitor:
    """The authenticated identity, grants and log fields of a visitor token."""

    tier: str
    sub: str
    scopes: frozenset[str]
    adr: str | None
    kid: str
    jti: str


class BearerRefused(ProblemError):
    """A 401 that a counted route reports with the anonymous address window."""


REALM = "dfo"
INVALID_TOKEN_CHALLENGE = f'Bearer realm="{REALM}", error="invalid_token"'
"""The `WWW-Authenticate` challenge (RFC 6750) of every `/v2` 401 that names no other."""


def scope_challenge(scope: str) -> dict[str, str]:
    """The `WWW-Authenticate` header of a 401 for a caller whose tier or token lacks `scope`,
    such as a guest past the anonymous build cap (`scope="builds"`), to pass as a
    `ProblemError`'s `headers`."""
    return {
        "WWW-Authenticate": f'Bearer realm="{REALM}", error="insufficient_scope", scope="{scope}"'
    }


def _unauthenticated(detail: str) -> NoReturn:
    raise BearerRefused("unauthenticated", detail=detail) from None


def _bearer(value: str) -> str | None:
    scheme, space, credential = value.partition(" ")
    return credential.strip() if space and scheme.lower() == "bearer" else None


def read_key(request: Request) -> str | None:
    """The key sent with `request`, in `Authorization: Bearer` or `X-API-Key`, unverified.

    Raises:
        ProblemError: `400 request_invalid` for a repeated `X-API-Key`, two different keys, or
            an `X-API-Key` beside another credential, and `401 invalid_api_key` for an
            `X-API-Key` that is not one of the website's keys.
    """
    aliases = [value.strip() for value in request.headers.getlist("x-api-key")]
    if len(aliases) > 1:
        raise ProblemError(
            "request_invalid", detail="Send one X-API-Key header.", parameter="X-API-Key"
        )
    values = [value.strip() for value in request.headers.getlist("authorization")]
    if len(values) > 1:
        # `single_authorization` refuses it.
        return None
    bearer = None
    if values:
        scheme, _, credential = values[0].partition(" ")
        if scheme.lower() == "bearer" and credential.strip().startswith(_KEY_MARK):
            bearer = credential.strip()
    if not aliases:
        return bearer
    if values and bearer != aliases[0]:
        raise ProblemError(
            "request_invalid",
            detail="X-API-Key and Authorization hold different credentials. Send one.",
            parameter="X-API-Key",
        )
    if not aliases[0].startswith(_KEY_MARK):
        raise invalid_key()
    return aliases[0]


def invalid_key() -> ProblemError:
    """The `401` of a key that is malformed, forged, revoked or unknown."""
    return BearerRefused("invalid_api_key", detail="The API key is not valid.")


def keys_verified(request: Request) -> bool:
    """Whether `api_keys.VerifyApiKey` ran on `request`, so its key, if any, is settled."""
    return hasattr(request.state, API_KEY_STATE)


def refuse_failed_key(request: Request) -> None:
    """Raise the refusal `api_keys.VerifyApiKey` kept for the key sent with `request`, if any.

    Raises:
        ProblemError: `401 invalid_api_key`, `400 request_invalid`, or `503
            upstream_unavailable` for a key that could not be checked.
    """
    outcome = getattr(request.state, API_KEY_STATE, None)
    if isinstance(outcome, ProblemError):
        raise outcome


def single_authorization(request: Request) -> list[str]:
    """The request's `Authorization` values, none or one, once the credentials every route that
    reads `Authorization` refuses are ruled out, a failed API key included. It verifies no
    visitor token.

    Raises:
        ProblemError: `400 request_invalid` for a repeated `Authorization`, with `parameter`
            naming the header, and what `refuse_failed_key` raises. Where this service does not
            verify keys itself, any `X-API-Key` header answers `400 request_invalid`.
    """
    if keys_verified(request):
        refuse_failed_key(request)
    elif request.headers.getlist("x-api-key"):
        raise ProblemError(
            "request_invalid",
            detail="/v2 reads no X-API-Key header. Send the visitor token in Authorization.",
            parameter="X-API-Key",
        )
    authorization = request.headers.getlist("authorization")
    if len(authorization) > 1:
        raise ProblemError(
            "request_invalid", detail="Send one Authorization header.", parameter="Authorization"
        )
    return authorization


def verify_bearer(request: Request, keys: TokenKeys, settings: TokenSettings) -> Visitor | None:
    """Read and verify a single visitor credential. No `Authorization` means a tokenless
    request. An API key is refused, since the caller resolver reads a verified one first
    (`api_keys.presented_key`). Where this service verifies keys, a key sent without `Bearer`
    is told how to send it.

    Raises:
        ProblemError: what `single_authorization` raises, and `401` for a credential that is
            unsupported or invalid.
    """
    authorization = single_authorization(request)
    if not authorization:
        return None
    auth = authorization[0].strip()
    bearer = _bearer(auth)
    if auth.startswith(_KEY_MARK) and keys_verified(request):
        raise BearerRefused(
            "invalid_api_key",
            detail="Send the API key as `Authorization: Bearer <key>` or in X-API-Key.",
        )
    if auth.startswith(_KEY_MARK) or (bearer or "").startswith(_KEY_MARK):
        raise BearerRefused("invalid_api_key", detail="API keys must go through the website.")
    if bearer is None or not _COMPACT_JWS.fullmatch(bearer):
        _unauthenticated("Authorization must contain a compact Bearer token.")
    try:
        header = jwt.get_unverified_header(bearer)
    except (jwt.PyJWTError, ValueError, RecursionError):
        _unauthenticated("The token header could not be decoded.")
    kid = header.get("kid")
    if header.get("alg") != "ES256" or header.get("typ") != "JWT":
        _unauthenticated("The token header must specify an ES256 JWT.")
    if not isinstance(kid, str) or not _KID.fullmatch(kid):
        _unauthenticated("The token header needs a valid key ID.")
    key = keys.get(kid)
    if key is None:
        _unauthenticated("The token key ID is unknown.")
    try:
        # Validate issuer, audience and NumericDate shape after signature verification so the
        # order is stable and strings and booleans cannot be coerced to timestamps.
        claims = jwt.decode(
            bearer,
            key=key,
            algorithms=["ES256"],
            leeway=_LEEWAY_SECONDS,
            options={
                "require": ["iss", "aud", "sub", "exp", "iat"],
                "verify_iss": False,
                "verify_aud": False,
                "verify_iat": False,
                "verify_exp": False,
                "verify_nbf": False,
                "verify_sub": False,
                "verify_jti": False,
            },
        )
    except jwt.InvalidSignatureError:
        _unauthenticated("The token signature is invalid.")
    except (jwt.PyJWTError, ValueError, RecursionError):
        _unauthenticated("The token claims could not be decoded.")
    aud = claims["aud"]
    audiences = [aud] if isinstance(aud, str) else aud
    if not settings.issuer or claims["iss"] != settings.issuer:
        _unauthenticated("The token issuer does not match this environment.")
    if (
        not settings.audience
        or not isinstance(audiences, list)
        or any(not isinstance(value, str) for value in audiences)
        or settings.audience not in audiences
    ):
        _unauthenticated("The token audience is not accepted.")
    iat, exp = claims["iat"], claims["exp"]
    now = time.time()
    if (
        type(iat) is not int
        or type(exp) is not int
        or not 0 < exp - iat <= _TOKEN_SECONDS
        or iat > now + _LEEWAY_SECONDS
        or exp < now - _LEEWAY_SECONDS
    ):
        _unauthenticated("The token times are outside the allowed lifetime or clock skew.")
    return _visitor(claims, kid=kid)


def valid_subject(sub: object, *, guest: bool) -> bool:
    """Check a subject in the same namespace as the signed visitor credential."""
    return (
        isinstance(sub, str)
        and sub.isprintable()
        and bool(_SUB.fullmatch(sub))
        and bool(_GUEST_SUB.fullmatch(sub)) == guest
    )


def _visitor(claims: dict[str, Any], *, kid: str) -> Visitor:
    tier = claims.get("tier")
    if not isinstance(tier, str) or tier not in _SCOPES:
        _unauthenticated("The token tier is invalid.")
    scope = claims.get("scope")
    if not isinstance(scope, str):
        _unauthenticated("The token needs a space-separated scope claim.")
    scopes = frozenset(scope.split(" "))
    if not scopes <= _SCOPES[tier]:
        _unauthenticated("The token scope is invalid for its tier.")
    sub = claims["sub"]
    guest = tier == "guest"
    if not valid_subject(sub, guest=guest) or (sub == "website" and tier == "user"):
        _unauthenticated("The token subject is invalid for its tier.")
    adr = claims.get("adr")
    if (guest and (not isinstance(adr, str) or not ADDRESS_KEY.fullmatch(adr))) or (
        not guest and "adr" in claims
    ):
        _unauthenticated("The token address claim is invalid for its tier.")
    jti = claims.get("jti")
    if not isinstance(jti, str) or not _JTI.fullmatch(jti):
        _unauthenticated("The token ID is invalid.")
    return Visitor(tier=tier, sub=sub, scopes=scopes, adr=adr, kid=kid, jti=jti)


def relayed(request: Request, *, caller: CallerSettings, grants: Collection[object]) -> bool:
    """Whether a trusted caller or a Datasets principal vouched for the request."""
    values = request.headers.getlist(CALLER_PRINCIPAL_HEADER)
    secret = caller.caller_principal.get_secret_value()
    return bool(grants) or (
        bool(secret)
        and len(values) == 1
        and hmac.compare_digest(values[0].encode(), secret.encode())
    )
