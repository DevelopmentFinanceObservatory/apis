"""The `/v2` request checks for a `POST` body, at the bounds the contract sets."""

import asyncio
from collections.abc import Iterator
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.types import Message

from dfo_apis.v2.checks import json_body
from dfo_apis.v2.problems import install_problem_handlers
from tests.apis.v2.support import contract

FIRST_PARTY = "https://developmentfinance.org"
BOUNDS = contract()["x-input-bounds"]
CAP = BOUNDS["body_kib"] * 1024
DEPTH = BOUNDS["json_depth"]
pytestmark = pytest.mark.conformance_exempt(
    "the echo route is test-built, to carry the checks", paths=("/v2/echo",)
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = FastAPI()
    install_problem_handlers(app)
    checked = json_body(allowed_origins=[FIRST_PARTY])

    @app.post("/v2/echo")
    def echo(body: Annotated[object, Depends(checked)]) -> object:
        return {"body": body}

    return TestClient(app)


def _json(**headers: str) -> dict[str, str]:
    return {"Content-Type": "application/json", **headers}


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


@pytest.mark.parametrize(
    ("headers", "content"),
    [
        pytest.param(_json(), "{}", id="no-origin"),
        pytest.param(_json(Origin=FIRST_PARTY), "{}", id="first-party-origin"),
        pytest.param({"Content-Type": "application/json; charset=utf-8"}, "{}", id="charset"),
        pytest.param(_json(**{"Content-Encoding": "identity"}), "{}", id="identity"),
        pytest.param(_json(), _nested(DEPTH), id="at-depth-cap"),
        pytest.param(_json(), '["' + "[" * (DEPTH + 5) + '\\""]', id="brackets-in-a-string"),
        pytest.param(_json(), '"' + "a" * (CAP - 2) + '"', id="at-size-cap"),
    ],
)
def test_a_request_inside_every_check_passes(
    client: TestClient, headers: dict[str, str], content: str
) -> None:
    response = client.post("/v2/echo", headers=headers, content=content)
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("headers", "content", "status", "code"),
    [
        pytest.param({}, "{}", 415, "unsupported_media_type", id="no-content-type"),
        pytest.param(
            {"Content-Type": "text/plain"}, "{}", 415, "unsupported_media_type", id="text"
        ),
        pytest.param(
            _json(Origin="https://elsewhere.example"), "{}", 403, "forbidden", id="origin"
        ),
        pytest.param(
            _json(**{"Content-Encoding": "gzip"}), "{}", 400, "request_invalid", id="compressed"
        ),
        pytest.param(_json(), "a" * (CAP + 1), 413, "payload_too_large", id="over-size-cap"),
        pytest.param(_json(), _nested(DEPTH + 1), 400, "request_invalid", id="over-depth-cap"),
        pytest.param(_json(), "{", 400, "request_invalid", id="not-json"),
        pytest.param(_json(), "", 400, "request_invalid", id="empty"),
        pytest.param(_json(), b'{"a": "\xed\xa0\x80"}', 400, "request_invalid", id="not-utf-8"),
        # The sign holds the byte of a quotation mark in UTF-16, which hides the depth.
        pytest.param(
            _json(),
            f'["\u2200", {_nested(DEPTH + 1)}]'.encode("utf-16-le"),
            400,
            "request_invalid",
            id="utf-16",
        ),
    ],
)
def test_a_request_outside_a_check_is_refused(
    client: TestClient, headers: dict[str, str], content: str | bytes, status: int, code: str
) -> None:
    response = client.post("/v2/echo", headers=headers, content=content)
    assert response.status_code == status
    assert response.json()["code"] == code
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("content", "pointer"),
    [
        pytest.param(r'{"a": ["ok", {"b/c": "x\ud800"}]}', "/a/1/b~1c", id="escaped"),
        pytest.param(r'{"a": {"\udfff": 1}}', "/a", id="member-name"),
        pytest.param(r'{"a": "\ude00\ud83d"}', "/a", id="pair-reversed"),
        pytest.param(r'{"a": ["ok", {"b/c": "x\u0000"}]}', "/a/1/b~1c", id="zero-character"),
        pytest.param(r'{"a": {"\u0000": 1}}', "/a", id="zero-character-in-a-member-name"),
    ],
)
def test_text_the_store_cannot_hold_is_refused_where_it_stands(
    client: TestClient, content: str | bytes, pointer: str
) -> None:
    response = client.post("/v2/echo", headers=_json(), content=content)
    assert response.status_code == 400
    assert (response.json()["code"], response.json()["pointer"]) == ("request_invalid", pointer)


def test_an_emoji_pair_and_an_escaped_backslash_are_read_as_written(client: TestClient) -> None:
    content = r'{"a": "\ud83d\ude00", "b": "\\ud800", "c": "\\u0000"}'
    response = client.post("/v2/echo", headers=_json(), content=content)
    assert response.json() == {"body": {"a": "\U0001f600", "b": "\\ud800", "c": "\\u0000"}}


def test_a_body_of_another_media_type_names_the_one_the_route_takes(client: TestClient) -> None:
    response = client.post("/v2/echo", headers={"Content-Type": "text/plain"}, content="{}")
    assert response.headers["accept-post"] == "application/json"


def test_a_streamed_body_is_refused_once_it_passes_the_cap(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        yield b'"'
        for _ in range(CAP // 1024 + 1):
            yield b"a" * 1024
        yield b'"'

    response = client.post("/v2/echo", headers=_json(), content=chunks())
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        pytest.param({}, 415, id="no-content-type"),
        pytest.param({"Content-Type": "text/plain"}, 415, id="text"),
        pytest.param(_json(Origin="https://elsewhere.example"), 200, id="origin"),
        pytest.param(_json(**{"Content-Encoding": "gzip"}), 400, id="compressed"),
    ],
)
def test_without_the_origin_check_every_other_check_runs(
    headers: dict[str, str], status: int
) -> None:
    app = FastAPI()
    install_problem_handlers(app)
    checked = json_body(check_origin=False)

    @app.post("/v2/echo")
    def echo(body: Annotated[object, Depends(checked)]) -> object:
        return {"body": body}

    response = TestClient(app).post("/v2/echo", headers=headers, content="{}")
    assert response.status_code == status


def test_a_caller_that_leaves_while_it_sends_its_body_is_no_server_error(
    client: TestClient,
) -> None:
    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/v2/echo",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", b"2")],
    }

    async def leave() -> None:
        await client.app(scope, receive, send)

    asyncio.run(leave())

    assert sent[0]["status"] == 400
