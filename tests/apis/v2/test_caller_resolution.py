"""Every `/v2` caller comes from one resolver (`dfo_apis.v2.callers.resolve`).

Every case in `caller_cases.CASES` runs through each of the three sites, a route, a component
write and the rate window, in both principal modes, and each outcome is a literal: tier, key,
address key, whether a token proved it, `may` for `builds`, `components` and `listed`, and the
credential, or the refusal's status and code. The literals other than the credential are what
the parent of the resolver change returned for the same headers. Failed credentials also run
through the routes of each route group this file mounts. Every `/v2` route is declared with
the site that names its caller, so a new route fails until it is declared, and a static sweep
fails when a `/v2` module outside the resolver verifies a credential or builds a caller.

A case whose id ends in `-falls-back` pins today's outcome for a presented credential that fails
its check and is served as a weaker caller. A case whose id ends in `-stopgap` pins a credential
first-party clients depend on until they send service and visitor tokens.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.requests import Request

import dfo_apis.v2 as v2_package
from dfo_apis.contract import code_rules
from dfo_apis.datasets.admission.oidc import OidcRejected
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSource
from dfo_apis.v2.answer.route import PATH
from dfo_apis.v2.callers import (
    Credential,
    Site,
    Tier,
    address_caller,
    component_caller,
    publishes,
    v2_caller,
)
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.v2 import caller_cases
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.test_route import _app, _services
from tests.apis.v2.test_components_routes import NOTE, Store, _client
from tests.apis.v2.token_support import ADDRESS, install_signer

_SETTINGS = CallerSettings.model_construct(
    caller_principal=SecretStr("caller-secret"),
    caller_hmac_key=SecretStr("k"),
    trusted_proxy_hops=0,
)


class _Verifier:
    """A Google ID token verifier that accepts `caller_cases.SERVICE_TOKEN` as its service."""

    def verified_email(self, token: str, *, audience: str) -> str:
        if token != caller_cases.SERVICE_TOKEN or audience != caller_cases.AUDIENCE:
            raise OidcRejected(reason="not a service token")
        return caller_cases.SERVICE


_VOUCHED = ("x-dfo-caller-principal", "caller-secret")
_PRINCIPALS = {
    PrincipalSource.SECRET: Principals(
        header="x-dfo-principal", secrets=(("first-party", Grant.publish),)
    ),
    PrincipalSource.ACCOUNT: Principals(
        header="x-dfo-principal",
        secrets=(),
        source=PrincipalSource.ACCOUNT,
        accounts={Grant.publish: frozenset({caller_cases.SERVICE})},
        audience=caller_cases.AUDIENCE,
        verifier=_Verifier(),  # type: ignore[arg-type]  # a double of LiveOidcVerifier's one method
    ),
}


def _minter(tmp_path, monkeypatch):
    signer = install_signer(tmp_path, monkeypatch)
    return lambda **claims: signer(**claims)["Authorization"].removeprefix("Bearer ")


def _request(case: str, mint) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v2/datasets",
            "headers": caller_cases.headers(case, mint),
            "client": ("203.0.113.9", 1),
        }
    )


def _http_headers(case: str, tmp_path, monkeypatch) -> list[tuple[str, str]]:
    raw = caller_cases.headers(case, _minter(tmp_path, monkeypatch))
    return [(name.decode(), value.decode()) for name, value in raw]


def _at(site: Site, request: Request, principals: Principals):
    """The caller `site` names for `request`, called as production calls it."""
    match site:
        case Site.ROUTE:
            return v2_caller(request, principals=principals, caller=_SETTINGS)
        case Site.COMPONENT_WRITE:
            return component_caller(request, principals=principals, caller=_SETTINGS)
        case Site.RATE_WINDOW:
            return address_caller(request, _SETTINGS, grants=principals.parse(request).grants)


def _outcome(site: Site, request: Request, principals: Principals) -> tuple[object, ...]:
    try:
        caller = _at(site, request, principals)
    except ProblemError as refused:
        return code_rules()[refused.code].status, refused.code
    scopes = tuple(caller.may(scope) for scope in ("builds", "components", "listed"))
    return (
        caller.tier,
        caller.key,
        caller.address_key,
        caller.token,
        scopes,
        caller.credential,
    )


_EXPECTED: dict[tuple[PrincipalSource, Site], dict[str, tuple[object, ...]]] = {
    (PrincipalSource.SECRET, Site.ROUTE): {
        "none": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "client-address": (
            Tier.ANONYMOUS,
            "ip:317fe07e1ac9940e8317b616e8b52823",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "signed-in-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-wrong-caller-principal": (401, "unauthenticated"),
        "expired-token": (401, "unauthenticated"),
        "malformed-token": (401, "unauthenticated"),
        "website-first-party-token": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "website-first-party-listed-token": (
            Tier.FIRST_PARTY,
            "website-user",
            None,
            True,
            (False, True, True),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "user-token-with-datasets-secret": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "api-key": (401, "invalid_api_key"),
        "api-key-header": (400, "request_invalid"),
        "unprefixed-api-key-header": (400, "request_invalid"),
        "datasets-secret-stopgap": (
            Tier.FIRST_PARTY,
            "secret-sha256:4745797f17250f37",
            None,
            False,
            (True, True, False),
            Credential.DATASETS_GRANT,
        ),
        "wrong-datasets-secret-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-relayed-account": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.RELAYED_ACCOUNT,
        ),
        "datasets-secret-with-named-address": (
            Tier.FIRST_PARTY,
            "secret-sha256:4745797f17250f37",
            None,
            False,
            (True, True, False),
            Credential.DATASETS_GRANT,
        ),
        "datasets-secret-with-end-address": (
            Tier.FIRST_PARTY,
            "secret-sha256:4745797f17250f37",
            None,
            False,
            (True, True, False),
            Credential.DATASETS_GRANT,
        ),
        "relayed-account-stopgap": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.RELAYED_ACCOUNT,
        ),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (400, "request_invalid"),
        "relayed-malformed-caller": (400, "request_invalid"),
        "relayed-conversation": (
            Tier.ANONYMOUS,
            "conversation:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            None,
            False,
            (False, False, False),
            Credential.CONVERSATION,
        ),
        "studio-account-stopgap": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.STUDIO_ACCOUNT,
        ),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.STUDIO_ADDRESS,
        ),
        "studio-repeated-end-caller": (400, "request_invalid"),
        "studio-malformed-end-caller": (400, "request_invalid"),
        "wrong-caller-principal": (401, "unauthenticated"),
        "wrong-caller-principal-with-user-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "service-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "service-token-with-named-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-service-token-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
    },
    (PrincipalSource.SECRET, Site.COMPONENT_WRITE): {
        "none": (401, "unauthenticated"),
        "client-address": (401, "unauthenticated"),
        "signed-in-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-wrong-caller-principal": (401, "unauthenticated"),
        "expired-token": (401, "unauthenticated"),
        "malformed-token": (401, "unauthenticated"),
        "website-first-party-token": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "website-first-party-listed-token": (
            Tier.FIRST_PARTY,
            "website-user",
            None,
            True,
            (False, True, True),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "user-token-with-datasets-secret": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "api-key": (401, "invalid_api_key"),
        "api-key-header": (400, "request_invalid"),
        "unprefixed-api-key-header": (400, "request_invalid"),
        "datasets-secret-stopgap": (400, "request_invalid"),
        "wrong-datasets-secret-falls-back": (401, "unauthenticated"),
        "datasets-secret-with-relayed-account": (400, "request_invalid"),
        "datasets-secret-with-named-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "datasets-secret-with-end-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-account-stopgap": (400, "request_invalid"),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (400, "request_invalid"),
        "relayed-malformed-caller": (400, "request_invalid"),
        "relayed-conversation": (400, "request_invalid"),
        "studio-account-stopgap": (400, "request_invalid"),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "studio-repeated-end-caller": (400, "request_invalid"),
        "studio-malformed-end-caller": (400, "request_invalid"),
        "wrong-caller-principal": (401, "unauthenticated"),
        "wrong-caller-principal-with-user-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "service-token": (401, "unauthenticated"),
        "service-token-with-named-address": (401, "unauthenticated"),
        "wrong-service-token-falls-back": (401, "unauthenticated"),
    },
    (PrincipalSource.SECRET, Site.RATE_WINDOW): {
        "none": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "client-address": (
            Tier.ANONYMOUS,
            "ip:317fe07e1ac9940e8317b616e8b52823",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "signed-in-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-wrong-caller-principal": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "expired-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "malformed-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "website-first-party-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "website-first-party-listed-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "user-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "api-key": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "api-key-header": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "unprefixed-api-key-header": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-datasets-secret-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-relayed-account": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-named-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "datasets-secret-with-end-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-account-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-malformed-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-conversation": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-account-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "studio-repeated-end-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-malformed-end-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-caller-principal": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-caller-principal-with-user-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "service-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "service-token-with-named-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-service-token-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
    },
    (PrincipalSource.ACCOUNT, Site.ROUTE): {
        "none": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "client-address": (
            Tier.ANONYMOUS,
            "ip:317fe07e1ac9940e8317b616e8b52823",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "signed-in-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-wrong-caller-principal": (401, "unauthenticated"),
        "expired-token": (401, "unauthenticated"),
        "malformed-token": (401, "unauthenticated"),
        "website-first-party-token": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "website-first-party-listed-token": (
            Tier.FIRST_PARTY,
            "website-user",
            None,
            True,
            (False, True, True),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "user-token-with-datasets-secret": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "api-key": (401, "invalid_api_key"),
        "api-key-header": (400, "request_invalid"),
        "unprefixed-api-key-header": (400, "request_invalid"),
        "datasets-secret-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-datasets-secret-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-relayed-account": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.RELAYED_ACCOUNT,
        ),
        "datasets-secret-with-named-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-end-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-account-stopgap": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.RELAYED_ACCOUNT,
        ),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (400, "request_invalid"),
        "relayed-malformed-caller": (400, "request_invalid"),
        "relayed-conversation": (
            Tier.ANONYMOUS,
            "conversation:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            None,
            False,
            (False, False, False),
            Credential.CONVERSATION,
        ),
        "studio-account-stopgap": (
            Tier.SIGNED_IN,
            "user:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (True, True, False),
            Credential.STUDIO_ACCOUNT,
        ),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.STUDIO_ADDRESS,
        ),
        "studio-repeated-end-caller": (400, "request_invalid"),
        "studio-malformed-end-caller": (400, "request_invalid"),
        "wrong-caller-principal": (401, "unauthenticated"),
        "wrong-caller-principal-with-user-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "service-token": (
            Tier.FIRST_PARTY,
            "account:ai@dfo-test.iam.gserviceaccount.com",
            None,
            False,
            (True, True, False),
            Credential.DATASETS_GRANT,
        ),
        "service-token-with-named-address": (
            Tier.FIRST_PARTY,
            "account:ai@dfo-test.iam.gserviceaccount.com",
            None,
            False,
            (True, True, False),
            Credential.DATASETS_GRANT,
        ),
        "wrong-service-token-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
    },
    (PrincipalSource.ACCOUNT, Site.COMPONENT_WRITE): {
        "none": (401, "unauthenticated"),
        "client-address": (401, "unauthenticated"),
        "signed-in-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "guest_aaaaaaaaaaaaaaaaaaaaaaaaaa",
            "unresolved",
            True,
            (False, True, False),
            Credential.GUEST_TOKEN,
        ),
        "guest-token-with-wrong-caller-principal": (401, "unauthenticated"),
        "expired-token": (401, "unauthenticated"),
        "malformed-token": (401, "unauthenticated"),
        "website-first-party-token": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "website-first-party-listed-token": (
            Tier.FIRST_PARTY,
            "website-user",
            None,
            True,
            (False, True, True),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "user-token-with-datasets-secret": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.FIRST_PARTY,
            "website",
            None,
            True,
            (False, True, False),
            Credential.FIRST_PARTY_TOKEN,
        ),
        "api-key": (401, "invalid_api_key"),
        "api-key-header": (400, "request_invalid"),
        "unprefixed-api-key-header": (400, "request_invalid"),
        "datasets-secret-stopgap": (401, "unauthenticated"),
        "wrong-datasets-secret-falls-back": (401, "unauthenticated"),
        "datasets-secret-with-relayed-account": (400, "request_invalid"),
        "datasets-secret-with-named-address": (401, "unauthenticated"),
        "datasets-secret-with-end-address": (401, "unauthenticated"),
        "relayed-account-stopgap": (400, "request_invalid"),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (400, "request_invalid"),
        "relayed-malformed-caller": (400, "request_invalid"),
        "relayed-conversation": (400, "request_invalid"),
        "studio-account-stopgap": (400, "request_invalid"),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "studio-repeated-end-caller": (400, "request_invalid"),
        "studio-malformed-end-caller": (400, "request_invalid"),
        "wrong-caller-principal": (401, "unauthenticated"),
        "wrong-caller-principal-with-user-token": (
            Tier.SIGNED_IN,
            "website-user",
            None,
            True,
            (True, True, False),
            Credential.USER_TOKEN,
        ),
        "service-token": (400, "request_invalid"),
        "service-token-with-named-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "wrong-service-token-falls-back": (401, "unauthenticated"),
    },
    (PrincipalSource.ACCOUNT, Site.RATE_WINDOW): {
        "none": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "client-address": (
            Tier.ANONYMOUS,
            "ip:317fe07e1ac9940e8317b616e8b52823",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "signed-in-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-relay": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "guest-token-with-wrong-caller-principal": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "expired-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "malformed-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "website-first-party-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "website-first-party-listed-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "user-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "first-party-token-with-datasets-secret": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "api-key": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "api-key-header": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "unprefixed-api-key-header": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-datasets-secret-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-relayed-account": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-named-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "datasets-secret-with-end-address": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-account-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "relayed-without-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-malformed-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "relayed-conversation": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-account-stopgap": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-address": (
            Tier.ANONYMOUS,
            "ip:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "studio-repeated-end-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "studio-malformed-end-caller": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-caller-principal": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "wrong-caller-principal-with-user-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "service-token": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
        "service-token-with-named-address": (
            Tier.ANONYMOUS,
            "ip:cccccccccccccccccccccccccccccccc",
            None,
            False,
            (False, False, False),
            Credential.RELAYED_ADDRESS,
        ),
        "wrong-service-token-falls-back": (
            Tier.ANONYMOUS,
            "unresolved",
            None,
            False,
            (False, False, False),
            Credential.ADDRESS,
        ),
    },
}
"""Each case's outcome at each site and principal mode: `(tier, key, address_key, token,
(may builds, may components, may listed), credential)`, or `(status, code)` for a refusal. In
secret mode no service token is read. A Datasets grant is first-party at a route and vouches
only for a visitor address at a component write and the rate window."""


@pytest.mark.parametrize("case", list(caller_cases.CASES))
@pytest.mark.parametrize("site", list(Site))
@pytest.mark.parametrize("source", list(PrincipalSource))
def test_each_credential_resolves_as_it_does_today(tmp_path, monkeypatch, source, site, case):
    assert _EXPECTED[source, site].keys() == caller_cases.CASES.keys()
    request = _request(case, _minter(tmp_path, monkeypatch))
    assert _outcome(site, request, _PRINCIPALS[source]) == _EXPECTED[source, site][case]


@pytest.mark.parametrize("source", list(PrincipalSource))
@pytest.mark.parametrize(
    ("relay", "refusal"),
    [
        ({"x-dfo-caller-principal": "caller-secret"}, (400, "request_invalid")),
        (
            {"x-dfo-caller-principal": "wrong", "x-dfo-caller": ADDRESS},
            (401, "unauthenticated"),
        ),
    ],
    ids=["no-caller", "wrong-secret"],
)
def test_a_relay_that_misnames_its_caller_is_not_served_as_its_grant(source, relay, refusal):
    granted = {"x-dfo-principal": "first-party", "x-dfo-service-token": caller_cases.SERVICE_TOKEN}
    headers = [(name.encode(), value.encode()) for name, value in {**granted, **relay}.items()]
    request = Request({"type": "http", "headers": headers})
    assert _outcome(Site.ROUTE, request, _PRINCIPALS[source]) == refusal


@pytest.mark.parametrize(
    ("sent", "credential"),
    [
        ([("x-dfo-caller", ADDRESS), _VOUCHED], Credential.MCP_ADDRESS),
        ([("x-dfo-caller", ADDRESS)], Credential.ADDRESS),
        ([("x-dfo-caller", caller_cases.ACCOUNT_DIGEST), _VOUCHED], Credential.RELAYED_ACCOUNT),
        (
            [
                ("x-dfo-caller", caller_cases.CONVERSATION),
                ("x-dfo-end-caller", ADDRESS),
                _VOUCHED,
            ],
            Credential.STUDIO_ADDRESS,
        ),
    ],
    ids=["vouched", "unvouched", "account", "studio"],
)
def test_only_a_vouched_address_that_names_the_mcp_surface_is_an_mcp_address(sent, credential):
    headers = [("x-dfo-surface", "mcp"), ("x-forwarded-for", "203.0.113.9"), *sent]
    raw = [(name.encode(), value.encode()) for name, value in headers]
    request = Request({"type": "http", "headers": raw})
    principals = _PRINCIPALS[PrincipalSource.SECRET]
    assert v2_caller(request, principals=principals, caller=_SETTINGS).credential is credential


@pytest.mark.parametrize("source", list(PrincipalSource))
def test_a_relayed_visitor_has_no_first_party_answer_options(source):
    granted = {"x-dfo-principal": "first-party", "x-dfo-service-token": caller_cases.SERVICE_TOKEN}
    relay = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}

    def publishing(sent: dict[str, str]) -> bool:
        headers = [(name.encode(), value.encode()) for name, value in sent.items()]
        request = Request({"type": "http", "headers": headers})
        principals = _PRINCIPALS[source]
        caller = v2_caller(request, principals=principals, caller=_SETTINGS)
        return publishes(request, caller, principals=principals)

    assert publishing(granted)
    assert not publishing({**granted, **relay})


@pytest.mark.parametrize("operation", ["restore", "share"])
def test_website_grant_admits_the_operation_but_each_visitor_has_a_bucket(monkeypatch, operation):
    from dfo_apis.v2.limits.minute import MinuteBuckets
    from tests.apis.v2.answer.test_route import REFRESH
    from tests.apis.v2.test_components_routes import _REFRESH

    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "caller-secret")
    charges = []
    original = MinuteBuckets.take

    def take(self, caller, metered_class):
        charges.append(caller.key)
        return original(self, caller, metered_class)

    monkeypatch.setattr(MinuteBuckets, "take", take)
    if operation == "restore":
        client = TestClient(_app(_services(Definitions(), Ledger())))
        path = "/internal/search/restore"
        grant = REFRESH
    else:
        client = _client(Store())
        path = "/internal/presentation/shares/invalid"
        grant = _REFRESH

    def send(proof, visitor):
        headers = {
            "x-dfo-principal": proof,
            "x-dfo-caller-principal": "caller-secret",
            "x-dfo-caller": visitor,
        }
        if operation == "restore":
            return client.post(path, headers=headers, json={})
        return client.get(path, headers=headers)

    refused = send("wrong", ADDRESS)
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    assert not charges
    for visitor in [ADDRESS, caller_cases.ACCOUNT_DIGEST]:
        reply = send(grant, visitor)
        expected = (400, "request_invalid") if operation == "restore" else (404, "not_found")
        assert (reply.status_code, reply.json()["code"]) == expected
    assert charges == [ADDRESS, caller_cases.ACCOUNT_DIGEST]
    invalid = send(grant, "bad")
    assert (invalid.status_code, invalid.json()["code"]) == (400, "request_invalid")
    assert charges == [ADDRESS, caller_cases.ACCOUNT_DIGEST]


def test_one_request_keeps_one_caller_per_site(tmp_path, monkeypatch):
    """A route and a component write name different callers for the same headers, and each
    keeps its own on the request."""
    mint = _minter(tmp_path, monkeypatch)
    principals = _PRINCIPALS[PrincipalSource.SECRET]
    request = _request("datasets-secret-with-end-address", mint)
    route = v2_caller(request, principals=principals, caller=_SETTINGS)
    writer = component_caller(request, principals=principals, caller=_SETTINGS)
    assert (route.tier, route.credential) == (Tier.FIRST_PARTY, Credential.DATASETS_GRANT)
    assert (writer.tier, writer.key, writer.credential) == (
        Tier.ANONYMOUS,
        caller_cases.OTHER_ADDRESS,
        Credential.RELAYED_ADDRESS,
    )
    assert v2_caller(request, principals=principals, caller=_SETTINGS) is route
    assert component_caller(request, principals=principals, caller=_SETTINGS) is writer
    fresh = _request("relayed-address", mint)
    assert v2_caller(fresh, principals=principals, caller=_SETTINGS).key == ADDRESS


_FAILED = [
    "expired-token",
    "malformed-token",
    "api-key",
    "api-key-header",
    "unprefixed-api-key-header",
]
_REFUSALS = {
    "expired-token": 401,
    "malformed-token": 401,
    "api-key": 401,
    "api-key-header": 400,
    "unprefixed-api-key-header": 400,
}
"""The status each resolving group answers a failed credential with: `401` for a token that
fails its check, `400` for an `X-API-Key` header, which `/v2` does not read."""
_GROUPS = ["search-answer", "search-options", "components-read", "components-list"]


def _send(group: str, client: TestClient, headers: list[tuple[str, str]]):
    match group:
        case "search-answer":
            return client.post(PATH, json={"question": "question"}, headers=headers)
        case "search-options":
            return client.get(f"/v2/datasets/spec_{'0' * 32}/options?axis=unit", headers=headers)
        case "components-read":
            return client.get(f"/v2/components/{NOTE}", headers=headers)
        case _:
            return client.get("/v2/components", headers=headers)


@pytest.mark.parametrize("name", _FAILED)
@pytest.mark.parametrize("group", _GROUPS)
def test_a_resolving_group_refuses_a_failed_credential(tmp_path, monkeypatch, name, group):
    headers = _http_headers(name, tmp_path, monkeypatch)
    if group.startswith("search"):
        client = TestClient(_app(_services(Definitions(), Ledger())))
    else:
        client = _client(Store())
    assert _send(group, client, headers).status_code == _REFUSALS[name]


@pytest.mark.parametrize("name", [f"{name}-falls-back" for name in _FAILED])
def test_the_service_group_serves_a_failed_credential_as_anyone(tmp_path, monkeypatch, name):
    headers = _http_headers(name.removesuffix("-falls-back"), tmp_path, monkeypatch)
    client = TestClient(build_v2_app([RouteGroup.SERVICE], release_id=lambda: None))
    assert client.get("/v2", headers=headers).status_code == client.get("/v2").status_code


_ROUTES = {
    ("GET", "/v2"): None,
    ("GET", "/v2/openapi.json"): None,
    ("GET", "/v2/graph/node"): None,
    ("GET", "/v2/graph/node/detail"): None,
    ("GET", "/v2/graph/node/members"): None,
    ("GET", "/v2/datasets/{dataset_id}"): None,
    ("POST", "/v2/datasets/{dataset_id}/versions"): Site.ROUTE,
    ("GET", "/v2/datasets/{dataset_id}/versions"): None,
    ("GET", "/v2/datasets/{dataset_id}/versions/{version_id}"): None,
    ("GET", "/v2/datasets/{dataset_id}/versions/{version_id}/data"): Site.ROUTE,
    ("GET", "/v2/datasets/{dataset_id}/options"): Site.ROUTE,
    ("POST", "/v2/datasets"): Site.ROUTE,
    ("GET", "/v2/jobs/{job_id}"): Site.ROUTE,
    ("POST", "/v2/search/resolve"): Site.ROUTE,
    ("GET", "/internal/search/catalogue"): None,
    ("POST", "/internal/search/stated-scope"): None,
    ("POST", "/internal/search/restore"): Site.ROUTE,
    ("GET", "/internal/presentation/shares/{share_id}"): Site.ROUTE,
    ("POST", "/internal/presentation/shares"): Site.ROUTE,
    ("DELETE", "/internal/presentation/shares/{share_id}"): None,
    ("POST", "/internal/presentation/shares/{share_id}/snapshot"): Site.ROUTE,
    ("GET", "/internal/presentation/shares/{share_id}/history"): Site.ROUTE,
    ("GET", "/internal/presentation/shares/{share_id}/slots/{slot}"): Site.ROUTE,
    ("GET", "/internal/presentation/shares/{share_id}/slots/{slot}/data"): Site.ROUTE,
    ("GET", "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/reference"): None,
    ("GET", "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/recipe"): None,
    (
        "GET",
        "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/files/{digest}",
    ): None,
    ("GET", "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/download"): None,
    ("GET", "/internal/datasets/records/{dataset_id}/members"): None,
    ("POST", "/internal/datasets/imports"): Site.ROUTE,
    ("GET", "/internal/datasets/records/{dataset_id}/versions/{version_id}/inputs"): None,
    ("POST", "/internal/datasets/records/{dataset_id}/versions/{version_id}/verify"): None,
    ("GET", "/v2/components"): Site.ROUTE,
    ("GET", "/v2/components/{component_id}"): Site.ROUTE,
    ("POST", "/v2/components"): Site.COMPONENT_WRITE,
    ("PATCH", "/v2/components/{component_id}"): Site.COMPONENT_WRITE,
    ("DELETE", "/v2/components/{component_id}"): Site.COMPONENT_WRITE,
    ("POST", "/v2/components/{component_id}/fix"): Site.COMPONENT_WRITE,
    ("GET", "/internal/components/sample"): None,
    ("POST", "/internal/components/delete-account"): None,
    ("POST", "/internal/components/move-guest"): None,
    ("POST", "/internal/accounts/key-usage"): None,
    ("POST", "/internal/accounts/reset-key-usage"): None,
    ("GET", "/internal/presentation/catalogue"): None,
    ("GET", "/internal/presentation/components/{component_id}/drawing"): Site.ROUTE,
    ("GET", "/internal/presentation/components/{component_id}/legacy"): Site.ROUTE,
    ("GET", "/internal/presentation/components/{component_id}/legacy/data"): Site.ROUTE,
    ("GET", "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/drawing"): (
        Site.ROUTE
    ),
    ("GET", "/internal/graph/schema"): None,
    ("GET", "/internal/graph/schema/terms"): None,
    ("GET", "/internal/graph/schema/terms/un_system"): None,
    ("GET", "/internal/graph/schema/usage"): None,
    ("GET", "/internal/graph/schema/usage/base"): None,
    ("GET", "/internal/graph/schema/usage/un_system"): None,
    ("GET", "/internal/graph/schema/node"): None,
    ("POST", "/internal/graph/schema/check"): None,
    ("GET", "/internal/graph/schema/search"): None,
    ("GET", "/internal/graph/nodes"): None,
    ("GET", "/internal/graph/names"): None,
    ("GET", "/internal/graph/codes"): None,
    ("GET", "/v/{version_id}"): None,
    ("GET", "/v/{version_id}/data"): None,
}
"""Every route the `/v2` app serves and the site that names its caller. `None` is a route that
names no caller: the public reads, which serve a failed credential as anyone, and the private
routes and first-party operations, which admit by a Datasets grant alone. The drawings count
their reader under the route's caller."""

_ENTRY = {
    Site.ROUTE: {"v2_caller", "admission", "admit_operation"},
    Site.COMPONENT_WRITE: {"component_caller"},
}
"""The names through which a module reaches each site's resolver."""


def _path(node: ast.expr, constants: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _path(node.left, constants) + _path(node.right, constants)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            str(part.value)
            if isinstance(part, ast.Constant)
            else constants.get(getattr(getattr(part, "value", None), "id", ""), "?")
            for part in node.values
        )
    return constants.get(getattr(node, "id", ""), "?")


def _routes() -> dict[tuple[str, str], set[str]]:
    """Each decorated route under `dfo_apis.v2` and the names its module refers to. A path
    constant reads the module's own value, imported names included."""
    found: dict[tuple[str, str], set[str]] = {}
    for file in sorted(Path(v2_package.__file__).parent.rglob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        module = _module_name(file)
        constants = {
            name: value
            for name, value in vars(importlib.import_module(module)).items()
            if isinstance(value, str)
        }
        names = {
            name
            for node in ast.walk(tree)
            if (name := getattr(node, "id", None) or getattr(node, "attr", None))
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr in {"get", "post", "patch", "delete", "put"}
                    and decorator.args
                ):
                    path = _path(decorator.args[0], constants)
                    found[decorator.func.attr.upper(), path] = names
    return found


def _module_name(file: Path) -> str:
    parts = file.with_suffix("").parts
    dotted = parts[parts.index("dfo_apis") :]
    return ".".join(dotted[:-1] if dotted[-1] == "__init__" else dotted)


def test_every_v2_route_is_declared_with_the_site_that_names_its_caller():
    routes = _routes()
    assert routes.keys() == _ROUTES.keys(), sorted(routes.keys() ^ _ROUTES.keys())
    for route, site in _ROUTES.items():
        if site is not None:
            assert routes[route] & _ENTRY[site], route


_RESOLVER = {"callers.py", "access.py"}
_CREDENTIAL_CALLS = {
    "verify_bearer",
    "token_verifier",
    "relayed",
    "resolve_caller",
    "resolve_address_key",
    "V2Caller",
}
_ALLOWED = {("mount.py", "token_verifier"), ("limits/spend.py", "V2Caller")}
"""The `/v2` app's startup loads the verifier once, and the spend ledger names the caller of
its shadow comparisons, which serve no request."""


def test_no_v2_module_outside_the_resolver_verifies_a_credential_or_builds_a_caller():
    root = Path(v2_package.__file__).parent
    found = set()
    for file in sorted(root.rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if relative in _RESOLVER:
            continue
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if name in _CREDENTIAL_CALLS:
                    found.add((relative, name))
    assert found, "the sweep found no call, so it read no module"
    assert found <= _ALLOWED, sorted(found - _ALLOWED)
