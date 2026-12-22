"""Every request logs the caller's claimed identity from its Cloud Run token and omits the token,
and the SDK client its `X-DFO-Client` header names."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gc
import io
import json
import logging

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JsonFormatter
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.telemetry.trace import get_cloud_trace_id, get_trace_id
from dfo_data_tools.platform.web import app as app_module
from dfo_data_tools.platform.web.app import Surface, create_app, trace_id_dispatch
from dfo_data_tools.platform.wire import caller
from dfo_data_tools.platform.wire.caller import (
    CallerIdentity,
    caller_identity_from_headers,
    client_fields_from_headers,
)

_EMAIL = "website@dev-fin-observatory.iam.gserviceaccount.com"
_AUD = "https://dfo-dev-apis-abc123-nn.a.run.app"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _jwt(claims: object, *, signature: str = "") -> str:
    """A token as the container sees it, with the signature Cloud Run has already stripped."""
    header = _b64(b'{"alg":"RS256","typ":"JWT"}')
    return f"{header}.{_b64(json.dumps(claims).encode())}.{signature}"


_TOKEN = _jwt({"email": _EMAIL, "aud": _AUD, "sub": "1"})
_PRESENT = CallerIdentity(token_present=True)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, CallerIdentity(token_present=False)),
        ({"X-Serverless-Authorization": ""}, CallerIdentity(token_present=False)),
        (
            {"X-Serverless-Authorization": f"Bearer {_TOKEN}"},
            CallerIdentity(token_present=True, email=_EMAIL, aud=_AUD),
        ),
        (
            {"Authorization": f"bearer {_TOKEN}"},
            CallerIdentity(token_present=True, email=_EMAIL, aud=_AUD),
        ),
        (
            {
                "X-Serverless-Authorization": f"Bearer {_jwt({'email': 'a@b', 'aud': 'x'})}",
                "Authorization": f"Bearer {_TOKEN}",
            },
            CallerIdentity(token_present=True, email="a@b", aud="x"),
        ),
        (
            {"X-Serverless-Authorization": "", "Authorization": f"Bearer {_TOKEN}"},
            CallerIdentity(token_present=True, email=_EMAIL, aud=_AUD),
        ),
        (
            {"Authorization": f"Bearer {_jwt({'email': _EMAIL}, signature='c2ln')}"},
            CallerIdentity(token_present=True, email=_EMAIL),
        ),
        ({"Authorization": f"Bearer {_jwt({'email': 7, 'aud': ['x', 'y']})}"}, _PRESENT),
        ({"Authorization": f"Bearer {_jwt([1, 2])}"}, _PRESENT),
        ({"Authorization": f"Bearer {_jwt('text')}"}, _PRESENT),
        ({"Authorization": f"Bearer h.{_b64(b'not json')}."}, _PRESENT),
        ({"Authorization": f"Bearer h.{_b64(b'\xff\xfe')}."}, _PRESENT),
        ({"Authorization": "Bearer h.!!!!."}, _PRESENT),
        ({"Authorization": "Bearer a.é."}, _PRESENT),
        ({"Authorization": f"Bearer a.{_b64(b'[' * 10_000)}.s"}, _PRESENT),
        ({"Authorization": f"Bearer {_jwt({'email': _EMAIL, 'pad': 'a' * 5000})}"}, _PRESENT),
        ({"Authorization": "Bearer not-a-jwt"}, _PRESENT),
        ({"Authorization": "Bearer"}, _PRESENT),
        ({"Authorization": "Basic dXNlcjpwYXNz"}, _PRESENT),
        ({"Authorization": f"Basic {_TOKEN}"}, _PRESENT),
    ],
    ids=[
        "no-header",
        "empty-header",
        "serverless-header",
        "authorization-fallback",
        "serverless-preferred",
        "empty-serverless-falls-back",
        "signature-stripped-or-kept",
        "claims-of-the-wrong-type",
        "payload-is-a-list",
        "payload-is-a-string",
        "payload-is-not-json",
        "payload-is-not-utf8",
        "payload-is-not-base64",
        "payload-is-not-ascii",
        "payload-is-nested-past-the-recursion-limit",
        "credential-is-over-length",
        "not-a-jwt",
        "scheme-only",
        "basic-credentials",
        "non-bearer-scheme-with-a-jwt",
    ],
)
def test_the_caller_identity_comes_from_the_unverified_token(headers, expected):
    assert caller_identity_from_headers(Headers(headers)) == expected


def test_a_recursion_error_from_the_json_parser_yields_no_claims(monkeypatch):
    def too_deep(_):
        raise RecursionError

    monkeypatch.setattr(caller.json, "loads", too_deep)

    identity = caller_identity_from_headers(Headers({"Authorization": f"Bearer {_TOKEN}"}))

    assert identity == _PRESENT


def test_an_oversized_claim_is_clipped():
    token = _jwt({"email": "a" * 1_000})

    identity = caller_identity_from_headers(Headers({"Authorization": f"Bearer {token}"}))

    assert identity.email is not None
    assert len(identity.email) == 256


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            "dfo-python/0.1.0 (CPython 3.14)",
            {
                "client_header": "dfo-python/0.1.0 (CPython 3.14)",
                "client_name": "dfo-python",
                "client_version": "0.1.0",
                "client_runtime": "CPython 3.14",
            },
        ),
        (
            "dfo-ts/0.1.0",
            {"client_header": "dfo-ts/0.1.0", "client_name": "dfo-ts", "client_version": "0.1.0"},
        ),
        ("my script", {"client_header": "my script"}),
        ("dfo-ts/0.1.0 (browser) extra", {"client_header": "dfo-ts/0.1.0 (browser) extra"}),
        (
            "dfo-ts/0.1.0\x85\xad (browser)",
            {
                "client_header": "dfo-ts/0.1.0 (browser)",
                "client_name": "dfo-ts",
                "client_version": "0.1.0",
                "client_runtime": "browser",
            },
        ),
        ("", {}),
        ("\x1b\x7f ", {}),
    ],
    ids=[
        "full",
        "no-runtime",
        "unparsed",
        "trailing-text",
        "c1-control-and-soft-hyphen",
        "empty",
        "only-controls",
    ],
)
def test_the_client_header_is_cleaned_and_parsed(value, expected):
    assert client_fields_from_headers(Headers({"X-DFO-Client": value})) == expected


@pytest.fixture
def request_lines():
    stream = io.StringIO()
    log = logging.getLogger("dfo_platform.request")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter(project="p-1"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

    def lines(message: str = "request") -> list[dict]:
        entries = [json.loads(line) for line in stream.getvalue().splitlines()]
        return [entry for entry in entries if entry["message"] == message]

    yield lines
    log.removeHandler(handler)
    log.setLevel(logging.NOTSET)
    log.propagate = True


def _client() -> TestClient:
    router = APIRouter()

    @router.get("/api/t/ok")
    async def ok():
        return {}

    @router.get("/api/t/boom")
    async def boom():
        raise RuntimeError("unhandled")

    surface = Surface(name="t", prefix="/api/t", router=router, capability_version="v-t", codes={})
    return TestClient(create_app([surface]), raise_server_exceptions=False)


def test_a_request_logs_one_line_with_the_callers_claimed_identity(request_lines):
    _client().get(
        "/api/t/ok?q=secret",
        headers={"X-Serverless-Authorization": f"Bearer {_TOKEN}", "User-Agent": "dfo-website/1"},
    )

    (entry,) = request_lines()
    assert entry["logger"] == "dfo_platform.request"
    assert entry["severity"] == "INFO"
    assert {k: v for k, v in entry.items() if k.startswith(("http_", "caller_", "user_"))} == {
        "http_method": "GET",
        "http_path": "/api/t/ok",
        "http_status": 200,
        "user_agent": "dfo-website/1",
        "caller_token_present": True,
        "caller_email": _EMAIL,
        "caller_aud": _AUD,
    }


def test_a_request_logs_its_arrival_with_the_trace_id_and_the_requests_in_flight(request_lines):
    seen: list[int] = []
    router = APIRouter()

    @router.get("/api/t/ok")
    async def ok():
        seen.append(app_module.in_flight)
        return {}

    surface = Surface(name="t", prefix="/api/t", router=router, capability_version="v-t", codes={})
    client = TestClient(create_app([surface]))

    response = client.get("/api/t/ok")

    (arrival,) = request_lines("request_received")
    assert arrival["logger"] == "dfo_platform.request"
    assert arrival["trace_id"] == response.headers["x-dfo-trace-id"]
    assert arrival["http_path"] == "/api/t/ok"
    assert arrival["in_flight"] == 1
    assert seen == [1]
    assert app_module.in_flight == 0


@pytest.mark.parametrize(
    ("path", "kind", "opening", "rest"),
    [
        ("/api/presentation/shares/", "share", "ShareAaa", "/slots/2/data"),
        ("/api/presentation/components/", "component", "cmp_" + "0" * 26, "/revisions/1/data"),
        ("/v2/components/", "component", "comp_" + "0" * 26, ""),
        ("/v2/components/", "share", "ShareAaa", ""),
        ("/v2/components/", "share", "ShareAaa", ":2"),
        ("/api/presentation/shares/", "share", "ShareAaa.", ""),
        ("/v2/components/", "share", "comp_" + "0" * 26 + ")", ""),
        ("/s/", "share", "ShareAaa", ""),
        ("/embed/", "share", "ShareAaa", ""),
        ("/api/presentation/share/", "share", "ShareAaa", ""),
        ("/internal/components/", "component", "comp_" + "0" * 26, ""),
        ("/api/t/", "component", "cps_" + "0" * 26, "/blocks"),
    ],
    ids=[
        "share",
        "component",
        "v2-component",
        "v2-by-share",
        "v2-by-slot",
        "share-and-full-stop",
        "component-and-bracket",
        "short-route",
        "embed-route",
        "singular-route",
        "wrong-route",
        "composition-anywhere",
    ],
)
def test_both_request_lines_print_an_id_that_opens_its_page_as_a_digest(
    request_lines, path: str, kind, opening: str, rest: str
):
    _client().get(f"{path}{opening}{rest}")

    lines = [*request_lines("request_received"), *request_lines("request")]
    assert [line["http_path"] for line in lines] == [f"{path}{key_digest(kind, opening)}{rest}"] * 2


def test_a_request_line_prints_a_path_that_names_no_id_as_sent():
    for path in (
        "/v2/components",
        "/internal/components/delete-account",
        "/api/presentation/share-sample",
        "/api/t/ok",
    ):
        assert caller.logged_path(path) == path


def _stream_app(seen: list[int]):
    """An app whose event stream records the in-flight count between its two events."""
    router = APIRouter()

    async def events():
        yield b"data: 1\n\n"
        seen.append(app_module.in_flight)
        yield b"data: 2\n\n"

    @router.get("/api/t/stream")
    async def stream():
        return StreamingResponse(events(), media_type="text/event-stream")

    surface = Surface(name="t", prefix="/api/t", router=router, capability_version="v-t", codes={})
    return create_app([surface])


def _get(path: str) -> dict:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }


def test_an_event_stream_counts_in_flight_through_its_terminal_send():
    """The count covers the request's whole ASGI lifecycle, so a stream counts in flight
    at every send, the terminal empty body included, and leaves the count on return."""
    seen: list[int] = []
    app = _stream_app(seen)
    sent: list[tuple[str, bool, int]] = []

    async def receive():
        await asyncio.sleep(3600)  # the client never disconnects

    async def send(message):
        sent.append((message["type"], message.get("more_body", False), app_module.in_flight))

    asyncio.run(app(_get("/api/t/stream"), receive, send))

    assert seen == [1]
    assert sent[-1] == ("http.response.body", False, 1)
    assert {count for _type, _more, count in sent} == {1}
    assert app_module.in_flight == 0


@pytest.mark.parametrize("failure", ["disconnect", "send_fails"])
def test_a_client_gone_mid_stream_leaves_the_count_as_the_app_returns(failure):
    """A client that disconnects, or whose send fails, ends the request, and it leaves the
    count before the app returns, with no wait on garbage collection or loop shutdown."""
    app = _stream_app([])
    after: list[int] = []

    async def receive():
        if failure == "disconnect":
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)
        raise AssertionError  # unreachable

    async def send(message):
        if failure == "send_fails" and message["type"] == "http.response.body":
            raise OSError("client disconnected")

    async def serve():
        # The stack may wrap the failed send.
        with contextlib.suppress(Exception):
            await app(_get("/api/t/stream"), receive, send)
        after.append(app_module.in_flight)

    gc.disable()
    try:
        asyncio.run(serve())
    finally:
        gc.enable()
    assert after == [0]


@pytest.mark.parametrize(
    ("credential", "secret"),
    [
        (_jwt({"email": _EMAIL}, signature="c2lnbmF0dXJl"), "c2lnbmF0dXJl"),
        ("opaque-credential-value", "opaque-credential-value"),
        ("h.!!!!.sig-segment", "sig-segment"),
    ],
    ids=["signed", "opaque", "undecodable"],
)
def test_the_token_never_reaches_the_log(request_lines, credential, secret):
    _client().get("/api/t/ok", headers={"Authorization": f"Bearer {credential}"})

    output = json.dumps(request_lines())
    assert secret not in output
    assert credential not in output


def test_a_request_logs_the_sdk_client_it_names(request_lines):
    _client().get("/api/t/ok", headers={"X-DFO-Client": "dfo-ts/0.1.0 (browser)"})

    (entry,) = request_lines()
    assert {k: v for k, v in entry.items() if k.startswith("client_")} == {
        "client_header": "dfo-ts/0.1.0 (browser)",
        "client_name": "dfo-ts",
        "client_version": "0.1.0",
        "client_runtime": "browser",
    }


def test_a_hostile_client_header_is_cleaned_and_clipped(request_lines):
    hostile = "dfo-python/\x1b[31m0.1.0\x00\t (CPython 3.14)" + "x" * 1_000

    _client().get("/api/t/ok", headers={"X-DFO-Client": hostile})

    (entry,) = request_lines()
    logged = entry["client_header"]
    assert logged.startswith("dfo-python/[31m0.1.0 (CPython 3.14)xxx")
    assert len(logged) == 256
    assert all(ch.isprintable() for ch in logged)


def test_a_request_without_a_token_logs_it_absent(request_lines):
    _client().get("/api/t/ok")

    (entry,) = request_lines()
    assert not [k for k in entry if k.startswith("client_")]
    assert entry["caller_token_present"] is False
    assert entry["caller_email"] is None
    assert entry["caller_aud"] is None


def test_a_malformed_header_logs_present_with_no_claims_and_still_serves(request_lines):
    response = _client().get("/api/t/ok", headers={"Authorization": "Bearer h.!!!!."})

    assert response.status_code == 200
    (entry,) = request_lines()
    assert entry["caller_token_present"] is True
    assert entry["caller_email"] is None
    assert entry["caller_aud"] is None


def test_an_unhandled_error_still_logs_the_request(request_lines):
    response = _client().get("/api/t/boom", headers={"Authorization": f"Bearer {_TOKEN}"})

    assert response.status_code == 500
    (entry,) = request_lines()
    assert entry["http_status"] == 500
    assert entry["caller_email"] == _EMAIL


def test_a_deeply_nested_token_still_serves_the_response(request_lines):
    nested = f"a.{_b64(b'[' * 10_000)}.s"

    response = _client().get("/api/t/ok", headers={"Authorization": f"Bearer {nested}"})

    assert response.status_code == 200
    (entry,) = request_lines()
    assert entry["caller_token_present"] is True
    assert entry["caller_email"] is None


def test_a_failing_request_log_neither_replaces_the_response_nor_skips_the_reset(
    monkeypatch, caplog
):
    secret = "secret-credential-value"

    def failing_log_request(**_):
        raise RuntimeError("boom")

    monkeypatch.setattr("dfo_data_tools.platform.web.app.log_request", failing_log_request)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/t/ok",
            "query_string": b"",
            "headers": [
                (b"authorization", f"Bearer {secret}".encode()),
                (b"x-cloud-trace-context", b"105445aa7843bc8bf206b12000100000/1;o=1"),
            ],
        }
    )
    seen: dict[str, str | None] = {}

    async def call_next(_):
        seen["trace_id"] = get_trace_id()
        seen["cloud_trace_id"] = get_cloud_trace_id()
        return JSONResponse({})

    async def dispatch():
        response = await trace_id_dispatch(request, call_next, commit="c", caller=CallerSettings())
        return response, get_trace_id(), get_cloud_trace_id()

    with caplog.at_level(logging.WARNING, logger="dfo_data_tools.platform.web.app"):
        response, trace_id_after, cloud_trace_id_after = asyncio.run(dispatch())

    assert response.status_code == 200
    assert seen["cloud_trace_id"] is not None
    assert trace_id_after != seen["trace_id"]
    assert cloud_trace_id_after is None
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert secret not in caplog.text
