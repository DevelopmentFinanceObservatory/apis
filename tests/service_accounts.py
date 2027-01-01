"""Google service accounts for tests, local apps and replays.

Tokens are unsigned and accepted only after `serve_local_accounts`, inside `accepting_test_tokens`
or through `granting`'s verifier. `scripts/eval_v2_app.py` loads this file by path beside another
checkout's `dfo_apis`, so it imports little of it.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, override
from unittest.mock import patch

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected
from dfo_apis.datasets.admission.principals import SERVICE_TOKEN_HEADER, Principals
from dfo_apis.datasets.runtime.config import Grant

if TYPE_CHECKING:
    from fastapi import FastAPI

AUDIENCE = "https://apis.dfo-tests.invalid"

type Held = Mapping[str, Grant | Collection[Grant]]


def account(name: str) -> str:
    return f"{name}@dfo-tests.iam.gserviceaccount.com"


def service_token(email: str, *, audience: str = AUDIENCE) -> str:
    claims = json.dumps({"email": email, "aud": audience}).encode()
    return f"test.{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.unsigned"


def service_headers(name: str, *, audience: str = AUDIENCE) -> dict[str, str]:
    return {SERVICE_TOKEN_HEADER: service_token(account(name), audience=audience)}


def _verified_email(token: str, audience: str) -> str:
    head, _, rest = token.partition(".")
    encoded, _, signature = rest.partition(".")
    if (head, signature) != ("test", "unsigned"):
        raise OidcRejected(reason="not a test token")
    claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    if not audience or claims["aud"] != audience:
        raise OidcRejected(reason="a test token for another audience")
    return claims["email"]


class FakeAccountVerifier(LiveOidcVerifier):
    @override
    def verified_email(self, token: str, *, audience: str) -> str:
        return _verified_email(token, audience)


def _accounts(held: Held) -> dict[Grant, frozenset[str]]:
    accounts: dict[Grant, set[str]] = {}
    for name, grants in held.items():
        for grant in {grants} if isinstance(grants, Grant) else grants:
            accounts.setdefault(grant, set()).add(account(name))
    return {grant: frozenset(emails) for grant, emails in accounts.items()}


def granting(held: Held) -> Principals:
    return Principals(accounts=_accounts(held), audience=AUDIENCE, verifier=FakeAccountVerifier())


def principal_settings(held: Held) -> dict[str, Any]:
    return {"service_token_audience": AUDIENCE, "principal_accounts": _accounts(held)}


def principal_environment(held: Held) -> dict[str, str]:
    return {
        "DATASETS_SERVICE_TOKEN_AUDIENCE": AUDIENCE,
        "DATASETS_PRINCIPAL_ACCOUNTS": json.dumps(
            {grant.value: sorted(emails) for grant, emails in _accounts(held).items()}
        ),
    }


@contextmanager
def accepting_test_tokens() -> Generator[list[tuple[str, str]]]:
    """Yields the `(token, audience)` pairs verified."""
    checks: list[tuple[str, str]] = []

    def verified_email(_self: LiveOidcVerifier, token: str, *, audience: str) -> str:
        checks.append((token, audience))
        return _verified_email(token, audience)

    with patch.object(LiveOidcVerifier, "verified_email", verified_email):
        yield checks


def serve_local_accounts() -> None:
    """For a server on this machine alone. A test calls it inside `undoing_local_accounts`.

    Raises `RuntimeError` on Cloud Run, which sets `K_SERVICE`.
    """
    if os.environ.get("K_SERVICE"):
        raise RuntimeError("a service on Cloud Run never takes unsigned test tokens")
    os.environ.update(principal_environment({grant.value: grant for grant in Grant}))
    LiveOidcVerifier.verified_email = FakeAccountVerifier.verified_email  # type: ignore[method-assign]


@contextmanager
def undoing_local_accounts() -> Generator[None]:
    with (
        patch.dict(os.environ),
        patch.object(LiveOidcVerifier, "verified_email", LiveOidcVerifier.verified_email),
    ):
        yield


def create_local_app() -> FastAPI:
    from dfo_apis.app import create_v2_app

    serve_local_accounts()
    return create_v2_app()
