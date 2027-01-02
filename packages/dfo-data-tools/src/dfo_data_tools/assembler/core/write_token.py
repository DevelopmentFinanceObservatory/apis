"""Write tokens of shares.

A `shw_` token grants replacing and deleting a share. It is 128 random bits, and the store keeps
only its unsalted SHA-256. A client may send its token with the create, so that a retried create
returns what the first made.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Mapping

import rfc8785

__all__ = [
    "SHARE_WRITE_TOKEN_PREFIX",
    "CreateRequestInvalid",
    "mint_write_token",
    "request_digest",
    "require_client_write_token",
    "write_token_digest",
    "write_token_matches",
]

SHARE_WRITE_TOKEN_PREFIX = "shw_"

_TOKEN_BODY = re.compile(r"[A-Za-z0-9_-]{22}")


class CreateRequestInvalid(Exception):
    """`pointer` names the offending body field. Maps to `request_invalid`."""

    def __init__(self, *, pointer: str, detail: str) -> None:
        self.pointer = pointer
        self.detail = detail
        super().__init__(detail)


def mint_write_token(*, prefix: str) -> str:
    return f"{prefix}{secrets.token_urlsafe(16)}"


def write_token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def write_token_matches(*, presented: str | None, stored_digest: bytes | None) -> bool:
    """Constant-time comparison."""
    if presented is None or stored_digest is None:
        return False
    return hmac.compare_digest(write_token_digest(presented), stored_digest)


def require_client_write_token(token: str, *, prefix: str) -> str:
    """Raises:
    CreateRequestInvalid: Not the form `mint_write_token` mints.
    """
    if token.startswith(prefix) and _TOKEN_BODY.fullmatch(token, len(prefix)):
        return token
    raise CreateRequestInvalid(
        pointer="/write_token",
        detail=(
            f"write_token must be {prefix} followed by 22 url-safe base64 characters; "
            f'mint it as "{prefix}" + secrets.token_urlsafe(16) or an equivalent CSPRNG'
        ),
    )


def request_digest(request: Mapping[str, object], *, pointer: str) -> bytes:
    """SHA-256 of the canonical JSON of `request`, independent of key order.

    Raises:
        CreateRequestInvalid: RFC 8785 cannot represent it (an integer beyond 2**53, a
            non-finite number).
    """
    try:
        canonical = rfc8785.dumps(dict(request))  # ty: ignore[invalid-argument-type]  # rfc8785 checks values
    except rfc8785.CanonicalizationError as exc:
        raise CreateRequestInvalid(
            pointer=pointer,
            detail=f"a create that sends write_token needs a request in I-JSON: {exc}",
        ) from exc
    return hashlib.sha256(canonical).digest()
