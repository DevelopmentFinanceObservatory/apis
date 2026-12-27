"""Publish admission rejects missing grants before reading the body."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from starlette.types import Message

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.platform.wire.problem import Refusal
from tests.apis.datasets._app_factories import make_app
from tests.apis.datasets.support.fixtures import FakeDatasetStore

_HEADER = "x-dfo-principal"
_SECRETS = {"publish": "publish-secret", "pin": "pin-secret", "refresh": "refresh-secret"}

_PUBLISH_ROUTE = ("POST", "/api/datasets/frames/publish", "publish", "publish_not_permitted")


def _cases(
    routes: tuple[tuple[str, str, str, str], ...],
) -> list[tuple[str, str, str, str, str | None]]:
    cases: list[tuple[str, str, str, str, str | None]] = []
    for method, path, grant, code in routes:
        lacking = [secret for held, secret in _SECRETS.items() if held != grant]
        cases.extend((method, path, code, grant, secret) for secret in [*lacking, None])
    return cases


@pytest.fixture(scope="module")
def app():
    settings = DatasetsBuildSettings(
        principal_header=_HEADER,
        first_party_principal=_SECRETS["publish"],
        pin_first_party_principal=_SECRETS["pin"],
        live_refresh_principal=_SECRETS["refresh"],
    )
    return make_app(registry=LiveSpecRegistry(store=FakeDatasetStore()), settings=settings)


def _call(app, *, method: str, path: str, principal: str | None) -> tuple[int, dict, int]:
    """Send one request whose body stream raises when read. Returns the status, the JSON body,
    and how many times the app pulled the request body."""
    reads = 0
    headers = [(b"content-type", b"application/json"), (b"content-length", b"2")]
    if principal is not None:
        headers.append((_HEADER.encode(), principal.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
        "state": {},
    }
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        raise AssertionError("the request body was read")

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], json.loads(body), reads


@pytest.mark.parametrize(
    ("method", "path", "code", "grant", "principal"),
    _cases((_PUBLISH_ROUTE,)),
    ids=[f"{m} {p} {g} as {s or 'none'}" for m, p, _c, g, s in _cases((_PUBLISH_ROUTE,))],
)
def test_a_principal_lacking_the_grant_is_refused_before_the_body_is_read(
    app, method: str, path: str, code: str, grant: str, principal: str | None
) -> None:
    status, body, reads = _call(app, method=method, path=path, principal=principal)

    assert (status, body["code"]) == (403, code)
    assert reads == 0


def test_the_publisher_grant_reaches_body_validation(app) -> None:
    with TestClient(app) as client:
        response = client.post(_PUBLISH_ROUTE[1], json={}, headers={_HEADER: _SECRETS["publish"]})
    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")


@pytest.mark.parametrize("grant", [Grant.publish, Grant.refresh])
def test_a_refused_principal_carries_no_secret_in_its_repr_or_refusal(grant: Grant) -> None:
    """A caller presenting another grant's secret leaves that secret on no repr or refusal a
    later log line could print."""
    held = next(other for other in Grant if other != grant)
    principals = Principals(header=_HEADER, secrets=((_SECRETS[held], held),))
    request = Request({"type": "http", "headers": [(_HEADER.encode(), _SECRETS[held].encode())]})
    principal = principals.parse(request)

    with pytest.raises(Refusal) as excinfo:
        principals.require(grant)(request)

    refusal = excinfo.value
    assert principal.grants == frozenset({held})
    assert getattr(refusal, "presented", None) is True
    for text in (repr(principal), repr(refusal), str(refusal), repr(vars(refusal))):
        assert _SECRETS[held] not in text
