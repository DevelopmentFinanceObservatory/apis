"""`/v2` problems take status and action from the contract's registry, and the app's
handlers answer routing and unhandled failures with them."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

import pg8000.exceptions
import pytest
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.testclient import TestClient
from pydantic import BaseModel

from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.stores.database.errors import (
    DatasetStoreConnectionError,
    DeadlinePassed,
    PoolTimeoutError,
)
from dfo_apis.stores.specs.errors import SpecRegistryStoreError
from dfo_apis.v2 import builds, problems
from dfo_apis.v2.problems import (
    ProblemError,
    check_next_request,
    include_routes,
    install_problem_handlers,
    problem_body,
    problem_response,
    record_rate_headers,
)
from dfo_data_tools.platform.web.json_body import CheckedBodyRoute
from tests.apis.v2.support import contract

# `_app()` builds its routes for these tests alone; the service serves none of these paths.
pytestmark = pytest.mark.conformance_exempt(
    "the routes are test-built, to carry the problem handlers",
    paths=(
        "/v2/things",
        "/v2/wait",
        "/v2/typed",
        "/v2/raise",
        "/v2/fail",
        "/v2/over/service_unavailable",
        "/v2/over/request_invalid",
        "/v2/store/no-connection",
        "/v2/store/deadline",
        "/v2/store/ended-wait",
        "/v2/store/store-connection",
        "/v2/store/transport",
        "/v2/store/cut-statement",
        "/v2/store/bad-statement",
        "/v2/counted/problem",
        "/v2/counted/validation",
        "/v2/counted/borrow",
        "/v2/counted/unhandled",
    ),
)


def _registry() -> dict[str, dict]:
    return {
        code: entry
        for code, entry in contract()["x-problem-registry"].items()
        if isinstance(entry, dict)
    }


@pytest.mark.parametrize("code", sorted(_registry()))
def test_every_registered_code_answers_its_status_and_action(code: str) -> None:
    entry = _registry()[code]
    response = problem_response(code)
    assert response.status_code == entry["status"]
    assert response.media_type == "application/problem+json"
    assert response.headers["cache-control"] == "no-store"
    problem = json.loads(response.body)
    assert problem["code"] == code
    assert problem["action"] == entry["action"]
    assert problem["status"] == entry["status"]
    assert problem["type"].endswith("/" + code)
    if entry["action"] == "retry":
        assert int(response.headers["retry-after"]) == problem["retry_after"] >= 0
    else:
        assert "retry-after" not in response.headers
        assert "retry_after" not in problem


def test_an_unregistered_code_is_refused() -> None:
    with pytest.raises(KeyError):
        problem_response("no_such_code")


class _Definition(BaseModel):
    rows: int


class _Body(BaseModel):
    definition: _Definition


_STORE_FAILURES = {
    "no-connection": PoolTimeoutError("no connection"),
    "deadline": DeadlinePassed("late"),
    "ended-wait": TimeoutError(),
    "store-connection": DatasetStoreConnectionError("dead"),
    "transport": pg8000.exceptions.InterfaceError("network error"),
    "cut-statement": pg8000.exceptions.DatabaseError({"C": "57014"}),
}

_COUNT = {"X-RateLimit-Limit": "20", "X-RateLimit-Remaining": "4", "X-RateLimit-Reset": "48"}


def _app() -> FastAPI:
    app = FastAPI()
    install_problem_handlers(app)
    router = APIRouter(route_class=CheckedBodyRoute)

    @router.get("/v2/things")
    def read() -> Response:
        return Response("{}")

    @router.post("/v2/things")
    def write() -> Response:
        return Response("{}")

    @router.post("/v2/typed")
    def typed(body: _Body, limit: int = 1) -> Response:
        return Response("{}")

    @router.get("/v2/raise")
    def raise_problem() -> Response:
        raise ProblemError(
            "rate_limited",
            retry_after=30,
            next_requests=[{"method": "GET", "href": "/v2"}],
        )

    @router.get("/v2/fail")
    def fail() -> Response:
        raise RuntimeError("boom")

    @router.get("/v2/over/{code}")
    def over(code: str) -> Response:
        try:
            raise ValueError("aid to Kenya")
        except ValueError as unread:
            try:
                raise LookupError("aid to Kenya") from unread
            except LookupError:
                raise ProblemError(code) from None

    @router.get("/v2/store/{failure}")
    def store(failure: str) -> Response:
        if failure == "bad-statement":
            raise pg8000.exceptions.DatabaseError({"C": "42601"})
        raise _STORE_FAILURES[failure]

    def count(request: Request) -> None:
        record_rate_headers(request, _COUNT)

    @router.get("/v2/counted/validation", dependencies=[Depends(count)])
    def counted_typed(limit: int) -> Response:
        return Response("{}")

    @router.get("/v2/counted/{failure}")
    def counted(request: Request, failure: str) -> Response:
        record_rate_headers(request, _COUNT)
        if failure == "problem":
            raise ProblemError("request_invalid")
        if failure == "borrow":
            raise PoolTimeoutError("no connection")
        raise RuntimeError("boom")

    include_routes(app, router)
    return app


def test_a_method_the_path_does_not_offer_lists_every_method_it_does() -> None:
    response = TestClient(_app()).put("/v2/things")
    assert response.status_code == 405
    assert response.json()["code"] == "method_not_allowed"
    assert response.json()["action"] == "stop"
    assert response.headers["allow"] == "GET, HEAD, POST"
    assert response.headers["cache-control"] == "no-store"


def test_an_unknown_path_is_not_found() -> None:
    response = TestClient(_app()).get("/v2/nothing")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_a_raised_problem_keeps_its_wait_and_next_requests() -> None:
    response = TestClient(_app()).get("/v2/raise")
    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"
    assert response.json()["retry_after"] == 30
    assert response.json()["next"] == [{"method": "GET", "href": "/v2"}]


def test_an_unhandled_exception_is_a_retryable_internal_error() -> None:
    response = TestClient(_app(), raise_server_exceptions=False).get("/v2/fail")
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert response.json()["action"] == "retry"
    assert "retry-after" in response.headers


def test_the_log_of_an_ended_wait_names_the_line_that_waited(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = FastAPI()
    install_problem_handlers(app)

    @app.get("/v2/wait")
    async def wait() -> None:
        await await_bounded(asyncio.sleep(1), deadline=time.monotonic() + 0.01)

    assert TestClient(app).get("/v2/wait").status_code == 503
    (line,) = [r.getMessage() for r in caplog.records if r.name == problems.__name__]
    assert "/dfo_apis/search/runtime/budgets/deadline.py:" in line


@pytest.mark.parametrize(("code", "lines"), [("service_unavailable", 1), ("request_invalid", 0)])
def test_a_server_error_logs_the_types_it_was_raised_over_once(
    code: str, lines: int, caplog: pytest.LogCaptureFixture
) -> None:
    TestClient(_app()).get(f"/v2/over/{code}")
    logged = [r.getMessage() for r in caplog.records if r.name == problems.__name__]
    assert len(logged) == lines
    for line in logged:
        assert f"code={code} cause=builtins.LookupError < builtins.ValueError at=" in line
        assert "test_problems.py:" in line
        assert "Kenya" not in caplog.text


@pytest.mark.parametrize(
    ("params", "body", "member", "named"),
    [
        ({}, {"definition": {"rows": "many"}}, "pointer", "/definition/rows"),
        ({"limit": "x"}, {"definition": {"rows": 1}}, "parameter", "limit"),
    ],
    ids=["body-member", "query-parameter"],
)
def test_a_validation_failure_names_the_field_the_caller_sent(
    params: dict[str, str], body: dict, member: str, named: str
) -> None:
    response = TestClient(_app()).post("/v2/typed", params=params, json=body)
    assert response.status_code == 400
    problem = response.json()
    assert (problem["code"], problem[member]) == ("request_invalid", named)
    assert {"pointer", "parameter"} & problem.keys() == {member}


@pytest.mark.parametrize("failure", _STORE_FAILURES)
def test_a_store_that_could_not_answer_is_a_retryable_service_unavailable(failure: str) -> None:
    response = TestClient(_app()).get(f"/v2/store/{failure}")

    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
    assert response.json()["action"] == "retry"
    assert response.headers["retry-after"] == str(response.json()["retry_after"])
    assert response.headers["cache-control"] == "no-store"
    assert "x-ratelimit-limit" not in response.headers


def test_a_statement_the_store_refuses_for_good_is_an_internal_error() -> None:
    response = TestClient(_app(), raise_server_exceptions=False).get("/v2/store/bad-statement")

    assert (response.status_code, response.json()["code"]) == (500, "internal_error")


@pytest.mark.parametrize("write", ["promote", "store"])
@pytest.mark.parametrize("transient", [True, False])
def test_a_definition_write_is_retryable_only_when_a_later_try_can_succeed(
    monkeypatch: pytest.MonkeyPatch, write: str, transient: bool
) -> None:
    failure = SpecRegistryStoreError("registering failed", transient=transient)

    def fail(*_: object, **__: object) -> None:
        raise failure

    store = SimpleNamespace(transaction=lambda deadline=None: nullcontext())
    if write == "store":
        monkeypatch.setattr(builds, "store_v2_definition", fail)
    else:
        monkeypatch.setattr(builds.definition_rows, "read_definition_row", fail)

    with pytest.raises((ProblemError, SpecRegistryStoreError)) as raised:
        if write == "store":
            builds.store_definition(cast(Any, store), dataset_id="spec_a", canonical=b"{}")
        else:
            builds.promote_definition(cast(Any, store), "spec_a")

    if transient:
        assert cast(ProblemError, raised.value).code == "service_unavailable"
    else:
        assert raised.value is failure


@pytest.mark.parametrize(
    ("failure", "status"),
    [("problem", 400), ("validation", 400), ("borrow", 503), ("unhandled", 500)],
)
def test_a_problem_answering_a_counted_request_has_the_count(failure: str, status: int) -> None:
    response = TestClient(_app(), raise_server_exceptions=False).get(f"/v2/counted/{failure}")

    assert response.status_code == status
    assert {key: response.headers[key] for key in _COUNT} == _COUNT


def test_a_problem_names_the_query_parameter_and_the_values_it_names() -> None:
    body = problem_body(
        "request_invalid", parameter="rebuild", params={"rows_estimated": 3, "cap": 2}
    )
    assert (body["parameter"], body["params"]) == ("rebuild", {"rows_estimated": 3, "cap": 2})


@pytest.mark.parametrize(
    ("item", "valid"),
    [
        ({"method": "POST", "href": "/v2/datasets", "body": {"base": "ds_1"}}, True),
        ({"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}, True),
        ({"method": "GET", "href": "/v2"}, True),
        ({"method": "POST", "href": "/v2/datasets"}, False),
        ({"method": "PATCH", "href": "/v2/components/c", "body": {}, "body_schema": "X"}, False),
        ({"method": "GET", "href": "/v2", "body": {}}, False),
        ({"method": "GET", "href": "/v2", "tool": "get_data"}, False),
    ],
)
def test_a_next_write_is_a_ready_request_or_a_marked_template(item: dict, valid: bool) -> None:
    if valid:
        assert check_next_request(item) == item
    else:
        with pytest.raises(ValueError):
            check_next_request(item)


@pytest.mark.parametrize(("cause", "wait"), [("spend_in_flight", 5), ("spend_share_spent", 1800)])
def test_a_spend_refusal_carries_its_cause_and_wait(cause: str, wait: int) -> None:
    response = problem_response("model_unavailable", cause=cause, retry_after=wait)
    body = json.loads(response.body)
    assert (response.status_code, body["cause"], body["retry_after"]) == (503, cause, wait)
    assert response.headers["retry-after"] == str(wait)
