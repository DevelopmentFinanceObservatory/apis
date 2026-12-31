"""A refusal a surface's route raises renders at the code registry's status, is logged once, and
passes through the surface's `finish`."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.wire.codes import registered_status
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal, classify_refusal

_SURFACE_CODE = "derive_step_invalid"


class _Invalid(Refusal):
    code = _SURFACE_CODE


class _ServerFault(Refusal):
    code = "internal_error"


class _Boom(RuntimeError):
    """A failure no classifier recognises."""


def _logged(_exc: object = None) -> ProblemSpec:
    return ProblemSpec(
        422, _SURFACE_CODE, retryable=False, log="exemplar", log_level=logging.WARNING
    )


def _admit(request: Request) -> ProblemSpec | None:
    return _logged() if request.url.path == "/api/t/admitted" else None


def _keep(spec: ProblemSpec) -> ProblemSpec:
    return spec


def _client(
    *,
    finish: Callable[[ProblemSpec], ProblemSpec] = _keep,
    classify: Callable[[BaseException], ProblemSpec | None] = classify_refusal,
) -> TestClient:
    router = APIRouter()

    @router.get("/api/t/invalid")
    async def route_invalid() -> None:
        raise _Invalid()

    @router.get("/api/t/admitted")
    async def route_admitted() -> None:
        return None

    @router.get("/api/t/fault")
    async def route_fault() -> None:
        raise _ServerFault()

    @router.get("/api/t/boom")
    async def route_boom() -> None:
        raise _Boom("boom")

    surface = Surface(
        name="t",
        prefix="/api/t",
        router=router,
        capability_version="v-t",
        codes={_SURFACE_CODE: ("Invalid", "invalid")},
        classify=classify,
        exception_types=(_Invalid, _ServerFault),
        middleware=(_admit,),
        finish=finish,
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


def test_a_refusal_renders_at_the_registry_status_of_its_code() -> None:
    response = _client().get("/api/t/invalid")

    assert (response.status_code, response.json()["code"]) == (422, _SURFACE_CODE)


@pytest.mark.parametrize(
    ("code", "status"),
    [
        pytest.param("identity_quarantined", 409, id="v2"),
        pytest.param("method_not_allowed", 405, id="platform-and-v2"),
        pytest.param("code_not_found", 404, id="platform"),
    ],
)
def test_registered_status_reads_the_registry(code: str, status: int) -> None:
    assert registered_status(code) == status


@pytest.mark.parametrize("code", ["tool_not_found", "years_not_final", "no_such_code"])
def test_registered_status_refuses_a_code_with_no_problem_status(code: str) -> None:
    with pytest.raises(LookupError):
        registered_status(code)


@pytest.mark.parametrize("path", ["/api/t/invalid", "/api/t/admitted"])
def test_a_refused_log_line_is_logged_on_the_request_path(
    caplog: pytest.LogCaptureFixture, path: str
) -> None:
    with caplog.at_level(logging.WARNING):
        _client(classify=_logged).get(path)

    (record,) = [
        record for record in caplog.records if record.name == "dfo_data_tools.platform.web.app"
    ]
    assert (record.levelno, record.args) == (logging.WARNING, ("t", "exemplar"))


@pytest.mark.parametrize(
    ("path", "args", "raised"),
    [
        pytest.param(
            "/api/t/fault", ("t", "Refusal internal_error: "), _ServerFault, id="surface-refusal"
        ),
        pytest.param(
            "/api/t/boom", ("Unhandled platform error: boom",), _Boom, id="platform-default"
        ),
    ],
)
def test_a_server_fault_is_logged_once_on_the_request_path_with_its_traceback(
    caplog: pytest.LogCaptureFixture,
    path: str,
    args: tuple[str, ...],
    raised: type[BaseException],
) -> None:
    """`classify_refusal` names the line of a refusal at 5xx a retry cannot clear, and the
    platform default the line of a failure nothing classifies. Neither logs, so the platform
    writes each once, with the failure's traceback."""
    with caplog.at_level(logging.DEBUG):
        response = _client().get(path)

    assert response.status_code == 500, response.text
    (record,) = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert (record.name, record.levelno, record.args) == (
        "dfo_data_tools.platform.web.app",
        logging.ERROR,
        args,
    )
    assert record.exc_info is not None and record.exc_info[0] is raised


def _finished(spec: ProblemSpec) -> ProblemSpec:
    return spec._replace(detail="finished")


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/api/t/invalid", id="classified"),
        pytest.param("/api/t/admitted", id="admission"),
        pytest.param("/api/t/boom", id="platform-default"),
        pytest.param("/api/t/nowhere", id="routing-404"),
    ],
)
def test_finish_runs_on_every_refusal_the_surface_answers(path: str) -> None:
    """`finish` decides a member for each refusal, the platform's default included."""
    assert _client(finish=_finished).get(path).json()["detail"] == "finished"


def test_finish_runs_on_the_platforms_answer_to_an_unregistered_code() -> None:
    """A surface code its catalogue lacks renders the platform's `internal_error`, which
    `finish` decides too."""

    def classify(exc: BaseException) -> ProblemSpec | None:
        return ProblemSpec(status=500, code="no_such_code", retryable=False)

    body = _client(classify=classify, finish=_finished).get("/api/t/invalid").json()

    assert (body["code"], body["detail"]) == ("internal_error", "finished")


def _finish_raises(spec: ProblemSpec) -> ProblemSpec:
    raise KeyError(spec.code)


def test_a_finish_that_raises_renders_the_refusal_as_classified(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        response = _client(finish=_finish_raises).get("/api/t/invalid")

    assert (response.status_code, response.json()["code"]) == (422, _SURFACE_CODE)
    assert "retry_mode" not in response.json()
    assert any("finish() raised" in record.getMessage() for record in caplog.records)
