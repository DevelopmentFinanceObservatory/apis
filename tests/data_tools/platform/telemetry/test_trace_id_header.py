from __future__ import annotations

from fastapi import APIRouter
from fastapi.testclient import TestClient

from dfo_data_tools.platform.telemetry.trace import TRACE_ID_HEADER
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.wire.problem import ProblemSpec


class _RefusedError(Exception):
    """A surface-classified exception type, dispatched via ExceptionMiddleware."""


def _make_app() -> object:
    router = APIRouter()

    @router.get("/api/t/ping")
    async def ping():
        return {"ok": True}

    @router.get("/api/t/boom")
    async def boom():
        raise RuntimeError("unhandled")

    @router.get("/api/t/refuse")
    async def refuse():
        raise _RefusedError("handled")

    def classify(exc: BaseException) -> ProblemSpec | None:
        if isinstance(exc, _RefusedError):
            return ProblemSpec(status=409, code="refused", retryable=False)
        return None

    surface = Surface(
        name="t",
        prefix="/api/t",
        router=router,
        capability_version="v-t",
        codes={"refused": ("Refused", "detail")},
        classify=classify,
        exception_types=(_RefusedError,),
    )
    return create_app([surface])


def _is_trace_id(value: str) -> bool:
    return len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def test_success_response_carries_the_trace_id_header():
    client = TestClient(_make_app())

    resp = client.get("/api/t/ping")

    assert resp.status_code == 200
    assert _is_trace_id(resp.headers[TRACE_ID_HEADER])


def test_handled_refusal_carries_a_trace_id_header_matching_the_body():
    client = TestClient(_make_app(), raise_server_exceptions=False)

    resp = client.get("/api/t/refuse")

    assert resp.status_code == 409
    assert resp.headers[TRACE_ID_HEADER] == resp.json()["trace_id"]


def test_catchall_500_carries_a_trace_id_header_matching_the_body():
    client = TestClient(_make_app(), raise_server_exceptions=False)

    resp = client.get("/api/t/boom")

    assert resp.status_code == 500
    assert resp.headers[TRACE_ID_HEADER] == resp.json()["trace_id"]


class _UnregisteredCodeError(Exception):
    """A classified exception whose code is missing from the catalogue, forcing `_dispatch`'s
    `UnregisteredCode` arm. It is left out of `exception_types`, so it dispatches via
    `ServerErrorMiddleware`.
    """


def test_unregistered_code_fallback_carries_a_trace_id_header_matching_the_body():
    router = APIRouter()

    @router.get("/api/t/unregistered")
    async def unregistered():
        raise _UnregisteredCodeError("boom")

    def classify(exc: BaseException) -> ProblemSpec | None:
        if isinstance(exc, _UnregisteredCodeError):
            return ProblemSpec(status=409, code="someone_elses_code", retryable=False)
        return None

    surface = Surface(
        name="t",
        prefix="/api/t",
        router=router,
        capability_version="v-t",
        codes={},  # "someone_elses_code" is deliberately not registered here
        classify=classify,
    )
    client = TestClient(create_app([surface]), raise_server_exceptions=False)

    resp = client.get("/api/t/unregistered")

    assert resp.status_code == 500
    assert resp.headers[TRACE_ID_HEADER] == resp.json()["trace_id"]


def test_two_requests_carry_distinct_trace_id_headers():
    client = TestClient(_make_app())

    first = client.get("/api/t/ping").headers[TRACE_ID_HEADER]
    second = client.get("/api/t/ping").headers[TRACE_ID_HEADER]

    assert first != second


def test_trace_id_header_and_server_timing_are_exposed_to_cors_clients():
    app = create_app(
        [
            Surface(
                name="t",
                prefix="/api/t",
                router=APIRouter(),
                capability_version="v-t",
                codes={},
            )
        ],
        cors_origins=["https://app.example.com"],
    )
    client = TestClient(app)
    resp = client.get("/codes/does-not-exist", headers={"Origin": "https://app.example.com"})

    exposed = resp.headers.get("access-control-expose-headers", "")
    assert TRACE_ID_HEADER in exposed
    assert "Server-Timing" in exposed
