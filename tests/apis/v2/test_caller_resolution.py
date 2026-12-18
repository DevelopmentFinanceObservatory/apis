"""Every `/v2` caller comes from one resolver (`dfo_apis.v2.callers.resolve`).

A table of credentials runs through each resolving site in both principal modes, and through
the routes of each route group this file can mount. Every `/v2` route is declared with the site
that names its caller, so a new route fails until it is declared, and a static sweep fails when
a `/v2` module outside the resolver verifies a credential or builds a caller of its own.

A row whose id ends in `-falls-back` pins today's outcome for a presented credential that fails
its check and is served as a weaker caller. A row whose id ends in `-stopgap` pins a credential
first-party clients depend on until they send service and visitor tokens.
"""

from __future__ import annotations

import ast
import importlib
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.requests import Request

import dfo_apis.v2 as v2_package
from dfo_apis.datasets.admission.oidc import OidcRejected
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSource
from dfo_apis.v2.answer.route import PATH
from dfo_apis.v2.callers import TRUST_RULES, Credential, Site, resolve
from dfo_apis.v2.contract import code_rules
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.test_route import _app, _services
from tests.apis.v2.test_components_routes import NOTE, Store, _client
from tests.apis.v2.token_support import ADDRESS, GUEST, install_signer

_SERVICE = "ai@dfo-test.iam.gserviceaccount.com"
_SERVICE_TOKEN = "service.id.token"
_AUDIENCE = "https://api.test"
_SETTINGS = CallerSettings.model_construct(
    caller_principal=SecretStr("caller-secret"),
    caller_hmac_key=SecretStr("k"),
    trusted_proxy_hops=0,
)
_ACCOUNT_DIGEST = "user:" + "a" * 32
_CONVERSATION = "conversation:" + "b" * 32


class _Verifier:
    """A Google ID token verifier that accepts `_SERVICE_TOKEN` as `_SERVICE`."""

    def verified_email(self, token: str, *, audience: str) -> str:
        if token != _SERVICE_TOKEN or audience != _AUDIENCE:
            raise OidcRejected(reason="not a service token")
        return _SERVICE


_PRINCIPALS = {
    PrincipalSource.SECRET: Principals(
        header="x-dfo-principal", secrets=(("first-party", Grant.publish),)
    ),
    PrincipalSource.ACCOUNT: Principals(
        header="x-dfo-principal",
        secrets=(),
        source=PrincipalSource.ACCOUNT,
        accounts={Grant.publish: frozenset({_SERVICE})},
        audience=_AUDIENCE,
        verifier=_Verifier(),  # type: ignore[arg-type]  # a double of LiveOidcVerifier's one method
    ),
}


def _request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v2/datasets",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": ("203.0.113.9", 1),
        }
    )


def _credentials(mint) -> dict[str, dict[str, str]]:
    now = int(time.time())
    relay = {"x-dfo-caller-principal": "caller-secret"}
    return {
        "none": {},
        "signed-in-token": mint(),
        "guest-token": mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS),
        "expired-token": mint(iat=now - 1_200, exp=now - 600),
        "malformed-token": {"Authorization": "Bearer not-a-token"},
        "website-first-party-token": mint(
            tier="first-party", sub="website", scope="components listed"
        ),
        "api-key": {"Authorization": "Bearer dfo_k_" + "a" * 46},
        "api-key-header": {"X-API-Key": "dfo_k_" + "a" * 46},
        "unprefixed-api-key-header": {"X-API-Key": "a" * 52},
        "datasets-secret-stopgap": {"x-dfo-principal": "first-party"},
        "wrong-datasets-secret-falls-back": {"x-dfo-principal": "wrong"},
        "relayed-account-stopgap": {**relay, "x-dfo-caller": _ACCOUNT_DIGEST},
        "relayed-address": {**relay, "x-dfo-caller": ADDRESS},
        "studio-account-stopgap": {
            **relay,
            "x-dfo-caller": _CONVERSATION,
            "x-dfo-end-caller": _ACCOUNT_DIGEST,
        },
        "wrong-caller-principal": {"x-dfo-caller-principal": "wrong", "x-dfo-caller": ADDRESS},
        "wrong-caller-principal-with-user-token": {
            **mint(),
            "x-dfo-caller-principal": "wrong",
        },
        "service-token": {"x-dfo-service-token": _SERVICE_TOKEN},
        "wrong-service-token-falls-back": {"x-dfo-service-token": "other.id.token"},
    }


_REFUSED = 401
_INVALID = 400
_EVERYWHERE = {
    "expired-token": _REFUSED,
    "malformed-token": _REFUSED,
    "api-key": _REFUSED,
    "api-key-header": _INVALID,
    "unprefixed-api-key-header": _INVALID,
    "signed-in-token": Credential.USER_TOKEN,
    "guest-token": Credential.GUEST_TOKEN,
    "website-first-party-token": Credential.FIRST_PARTY_TOKEN,
    "wrong-caller-principal-with-user-token": Credential.USER_TOKEN,
}
_ROUTE = {
    "none": Credential.ADDRESS,
    "datasets-secret-stopgap": Credential.DATASETS_GRANT,
    "wrong-datasets-secret-falls-back": Credential.ADDRESS,
    "relayed-account-stopgap": Credential.RELAYED_ACCOUNT,
    "relayed-address": Credential.RELAYED_ADDRESS,
    "studio-account-stopgap": Credential.STUDIO_ACCOUNT,
    "wrong-caller-principal": _REFUSED,
    "service-token": Credential.ADDRESS,
    "wrong-service-token-falls-back": Credential.ADDRESS,
}
_COMPONENT_WRITE = {
    "none": _REFUSED,
    "datasets-secret-stopgap": _INVALID,
    "wrong-datasets-secret-falls-back": _REFUSED,
    "relayed-account-stopgap": _INVALID,
    "relayed-address": Credential.RELAYED_ADDRESS,
    "studio-account-stopgap": _INVALID,
    "wrong-caller-principal": _REFUSED,
    "service-token": _REFUSED,
    "wrong-service-token-falls-back": _REFUSED,
}
_EXPECTED = {
    (PrincipalSource.SECRET, Site.ROUTE): _EVERYWHERE | _ROUTE,
    (PrincipalSource.SECRET, Site.COMPONENT_WRITE): _EVERYWHERE | _COMPONENT_WRITE,
    (PrincipalSource.ACCOUNT, Site.ROUTE): _EVERYWHERE
    | _ROUTE
    | {"datasets-secret-stopgap": Credential.ADDRESS, "service-token": Credential.DATASETS_GRANT},
    (PrincipalSource.ACCOUNT, Site.COMPONENT_WRITE): _EVERYWHERE
    | _COMPONENT_WRITE
    | {"datasets-secret-stopgap": _REFUSED, "service-token": _INVALID},
}
"""Today's outcome of each credential at each site: the credential that proved the caller, or
the status of the refusal. In secret mode no service token is read. In account mode a
verified service token is a Datasets grant, which is first-party at a route and vouches only for
a visitor address at a component write."""


_NAMES = list(_EVERYWHERE | _ROUTE)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("site", [Site.ROUTE, Site.COMPONENT_WRITE])
@pytest.mark.parametrize("source", [PrincipalSource.SECRET, PrincipalSource.ACCOUNT])
def test_each_credential_resolves_as_it_does_today(tmp_path, monkeypatch, source, site, name):
    credentials = _credentials(install_signer(tmp_path, monkeypatch))
    assert _EXPECTED[source, site].keys() == credentials.keys()
    request = _request(credentials[name])
    try:
        caller = resolve(request, site, principals=_PRINCIPALS[source], caller=_SETTINGS)
    except ProblemError as refused:
        assert code_rules()[refused.code].status == _EXPECTED[source, site][name]
        return
    assert caller.credential == _EXPECTED[source, site][name]
    rule = TRUST_RULES[caller.credential]
    assert (caller.tier, caller.proof) == (rule.tier, rule.proof)


def test_one_request_resolves_once_per_site(tmp_path, monkeypatch):
    request = _request(install_signer(tmp_path, monkeypatch)())
    principals = _PRINCIPALS[PrincipalSource.SECRET]
    first = resolve(request, Site.ROUTE, principals=principals, caller=_SETTINGS)
    assert resolve(request, Site.ROUTE, principals=principals, caller=_SETTINGS) is first


_FAILED = [
    "expired-token",
    "malformed-token",
    "api-key",
    "api-key-header",
    "unprefixed-api-key-header",
]
_GROUPS = ["search-answer", "search-options", "components-read", "components-list"]


def _send(group: str, client: TestClient, headers: dict[str, str]):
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
    headers = _credentials(install_signer(tmp_path, monkeypatch))[name]
    if group.startswith("search"):
        client = TestClient(_app(_services(Definitions(), Ledger())))
    else:
        client = _client(Store())
    assert _send(group, client, headers).status_code == _EVERYWHERE[name]


@pytest.mark.parametrize("name", [f"{name}-falls-back" for name in _FAILED])
def test_the_service_group_serves_a_failed_credential_as_anyone(tmp_path, monkeypatch, name):
    headers = _credentials(install_signer(tmp_path, monkeypatch))[name.removesuffix("-falls-back")]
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
    ("GET", "/v2/datasets/{dataset_id}/versions/{version_id}/data"): None,
    ("GET", "/v2/datasets/{dataset_id}/options"): Site.ROUTE,
    ("POST", "/v2/datasets"): Site.ROUTE,
    ("GET", "/v2/jobs/{job_id}"): Site.ROUTE,
    ("POST", "/v2/search/resolve"): Site.ROUTE,
    ("GET", "/v2/components"): Site.ROUTE,
    ("GET", "/v2/components/{component_id}"): Site.ROUTE,
    ("POST", "/v2/components"): Site.COMPONENT_WRITE,
    ("PATCH", "/v2/components/{component_id}"): Site.COMPONENT_WRITE,
    ("DELETE", "/v2/components/{component_id}"): Site.COMPONENT_WRITE,
    ("GET", "/internal/components/sample"): None,
    ("POST", "/internal/components/delete-account"): None,
    ("POST", "/internal/components/move-guest"): None,
    ("GET", "/internal/presentation/catalogue"): None,
    ("GET", "/internal/presentation/components/{component_id}/drawing"): Site.ROUTE,
    ("GET", "/internal/presentation/components/{component_id}/legacy"): Site.ROUTE,
    ("GET", "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/drawing"): (
        Site.ROUTE
    ),
    ("GET", "/internal/graph/nodes"): None,
    ("GET", "/internal/graph/names"): None,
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
