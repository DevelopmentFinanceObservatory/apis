"""Credential cases for the `/v2` caller resolver test (`test_caller_resolution`).

Each case is a list of request headers. A value in braces is a website-signed token that
`headers` mints: `{user}`, `{guest}`, `{first_party}`, `{first_party_listed}` and `{expired}`.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from tests.apis.v2.token_support import ADDRESS, GUEST

SERVICE = "ai@dfo-test.iam.gserviceaccount.com"
SERVICE_TOKEN = "service.id.token"
AUDIENCE = "https://api.test"
ACCOUNT_DIGEST = "user:" + "a" * 32
OTHER_ADDRESS = "ip:" + "c" * 32
CONVERSATION = "conversation:" + "b" * 32
_RELAY = ("x-dfo-caller-principal", "caller-secret")
_SECRET = ("x-dfo-principal", "first-party")

CASES: dict[str, list[tuple[str, str]]] = {
    "none": [],
    "client-address": [("x-forwarded-for", "203.0.113.9")],
    "signed-in-token": [("authorization", "{user}")],
    "guest-token": [("authorization", "{guest}")],
    "guest-token-with-relay": [("authorization", "{guest}"), _RELAY],
    "guest-token-with-datasets-secret": [("authorization", "{guest}"), _SECRET],
    "guest-token-with-wrong-caller-principal": [
        ("authorization", "{guest}"),
        ("x-dfo-caller-principal", "wrong"),
    ],
    "expired-token": [("authorization", "{expired}")],
    "malformed-token": [("authorization", "Bearer not-a-token")],
    "website-first-party-token": [("authorization", "{first_party}")],
    "website-first-party-listed-token": [("authorization", "{first_party_listed}")],
    "user-token-with-datasets-secret": [("authorization", "{user}"), _SECRET],
    "first-party-token-with-datasets-secret": [("authorization", "{first_party}"), _SECRET],
    "api-key": [("authorization", "Bearer dfo_k_" + "a" * 46)],
    "api-key-header": [("x-api-key", "dfo_k_" + "a" * 46)],
    "unprefixed-api-key-header": [("x-api-key", "a" * 52)],
    "datasets-secret-stopgap": [_SECRET],
    "wrong-datasets-secret-falls-back": [("x-dfo-principal", "wrong")],
    "datasets-secret-with-relayed-account": [_SECRET, _RELAY, ("x-dfo-caller", ACCOUNT_DIGEST)],
    "datasets-secret-with-named-address": [_SECRET, ("x-dfo-caller", OTHER_ADDRESS)],
    "datasets-secret-with-end-address": [_SECRET, ("x-dfo-end-caller", OTHER_ADDRESS)],
    "relayed-account-stopgap": [_RELAY, ("x-dfo-caller", ACCOUNT_DIGEST)],
    "relayed-address": [_RELAY, ("x-dfo-caller", ADDRESS)],
    "relayed-without-caller": [_RELAY],
    "relayed-malformed-caller": [_RELAY, ("x-dfo-caller", "nobody")],
    "relayed-conversation": [_RELAY, ("x-dfo-caller", CONVERSATION)],
    "studio-account-stopgap": [
        _RELAY,
        ("x-dfo-caller", CONVERSATION),
        ("x-dfo-end-caller", ACCOUNT_DIGEST),
    ],
    "studio-address": [_RELAY, ("x-dfo-caller", CONVERSATION), ("x-dfo-end-caller", ADDRESS)],
    "studio-repeated-end-caller": [
        _RELAY,
        ("x-dfo-caller", CONVERSATION),
        ("x-dfo-end-caller", ADDRESS),
        ("x-dfo-end-caller", ADDRESS),
    ],
    "studio-malformed-end-caller": [
        _RELAY,
        ("x-dfo-caller", CONVERSATION),
        ("x-dfo-end-caller", CONVERSATION),
    ],
    "wrong-caller-principal": [("x-dfo-caller-principal", "wrong"), ("x-dfo-caller", ADDRESS)],
    "wrong-caller-principal-with-user-token": [
        ("authorization", "{user}"),
        ("x-dfo-caller-principal", "wrong"),
    ],
    "service-token": [("x-dfo-service-token", SERVICE_TOKEN)],
    "service-token-with-named-address": [
        ("x-dfo-service-token", SERVICE_TOKEN),
        ("x-dfo-caller", OTHER_ADDRESS),
    ],
    "wrong-service-token-falls-back": [("x-dfo-service-token", "other.id.token")],
}


def headers(case: str, mint: Callable[..., str]) -> list[tuple[bytes, bytes]]:
    """The raw headers of `case`, its tokens minted by `mint(**claims)`."""
    now = int(time.time())
    tokens = {
        "{user}": {},
        "{guest}": {"tier": "guest", "sub": GUEST, "scope": "components", "adr": ADDRESS},
        "{first_party}": {"tier": "first-party", "sub": "website", "scope": "components"},
        "{first_party_listed}": {"tier": "first-party", "scope": "components listed"},
        "{expired}": {"iat": now - 1_200, "exp": now - 600},
    }
    return [
        (
            name.encode(),
            (f"Bearer {mint(**tokens[value])}" if value in tokens else value).encode(),
        )
        for name, value in CASES[case]
    ]
