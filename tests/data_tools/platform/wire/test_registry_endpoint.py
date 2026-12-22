"""A refusal renders at the code registry status of the endpoint its route serves."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
from dfo_spec_kit.registry import REGISTRY
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

from dfo_data_tools.platform.web.app import Surface, SurfaceConfigurationError, create_app
from dfo_data_tools.platform.web.doors import path_registry_endpoints
from dfo_data_tools.platform.wire import codes
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint, registered_status
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal, classify_refusal, refused

_CODE = "facet_binding_unsupported"
# A code the registry gives two statuses, one per endpoint.
_STATUSES = {"t.a": frozenset({422}), "t.b": frozenset({501})}


class _Unsupported(Refusal):
    code = _CODE


class _Boom(RuntimeError):
    """A failure no classifier recognises."""


@pytest.fixture(autouse=True)
def _two_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    real = codes.problem_statuses
    monkeypatch.setattr(
        codes, "problem_statuses", lambda code: _STATUSES if code == _CODE else real(code)
    )


def _admit(request: Request) -> ProblemSpec | None:
    if request.url.path != "/api/t/a/admitted":
        return None
    return refused(_CODE, retryable=False, log="exemplar", log_level=logging.WARNING)


def _keep(spec: ProblemSpec) -> ProblemSpec:
    return spec


def _client(
    *, finish: Callable[[ProblemSpec], ProblemSpec] = _keep, **overrides: object
) -> TestClient:
    router = APIRouter()

    @router.get("/api/t/a")
    async def route_a() -> None:
        raise _Unsupported()

    @router.post("/api/t/a")
    async def route_a_posted() -> None:
        raise _Unsupported()

    @router.get("/api/t/a/admitted")
    async def route_admitted() -> None:
        return None

    @router.get("/api/t/b/{item}")
    async def route_b(item: str) -> None:
        raise _Unsupported()

    @router.get("/api/t/unbound")
    async def route_unbound() -> None:
        raise _Unsupported()

    @router.get("/api/t/boom")
    async def route_boom() -> None:
        raise _Boom("boom")

    surface = Surface(
        name="t",
        prefix="/api/t",
        router=router,
        capability_version="v-t",
        codes={},
        classify=overrides.get("classify", classify_refusal),
        exception_types=(_Unsupported,),
        middleware=(_admit,),
        finish=finish,
        registry_endpoints=overrides.get(
            "registry_endpoints",
            {
                ("GET", "/api/t/a"): "t.a",
                ("POST", "/api/t/a"): "t.b",
                ("GET", "/api/t/a/admitted"): "t.a",
                ("GET", "/api/t/b/{item}"): "t.b",
            },
        ),
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("path", "status"),
    [
        pytest.param("/api/t/a", 422, id="raised-on-a"),
        pytest.param("/api/t/a/admitted", 422, id="admission-check-on-a"),
        pytest.param("/api/t/b/x", 501, id="raised-on-b"),
        # No endpoint is bound and the code has two statuses, so classification fails loudly.
        pytest.param("/api/t/unbound", 500, id="unbound"),
    ],
)
def test_a_refusal_renders_at_the_status_of_its_routes_endpoint(path: str, status: int) -> None:
    response = _client().get(path)

    assert response.status_code == status, response.text


@pytest.mark.parametrize(
    "path",
    [pytest.param("/api/t/a", id="classified"), pytest.param("/api/t/a/admitted", id="admission")],
)
def test_a_refused_log_line_is_logged_on_the_request_path(
    caplog: pytest.LogCaptureFixture, path: str
) -> None:
    def classify(exc: BaseException) -> ProblemSpec | None:
        return refused(_CODE, retryable=False, log="exemplar", log_level=logging.WARNING)

    with caplog.at_level(logging.WARNING):
        _client(classify=classify).get(path)

    (record,) = [
        record for record in caplog.records if record.name == "dfo_data_tools.platform.web.app"
    ]
    assert (record.levelno, record.args) == (logging.WARNING, ("t", "exemplar"))


@pytest.mark.parametrize(
    ("path", "status", "args", "raised"),
    [
        pytest.param(
            "/api/t/b/x", 501, ("t", f"Refusal {_CODE}: "), _Unsupported, id="surface-refusal"
        ),
        pytest.param(
            "/api/t/boom", 500, ("Unhandled platform error: boom",), _Boom, id="platform-default"
        ),
    ],
)
def test_a_server_fault_is_logged_once_on_the_request_path_with_its_traceback(
    caplog: pytest.LogCaptureFixture,
    path: str,
    status: int,
    args: tuple[str, ...],
    raised: type[BaseException],
) -> None:
    """`classify_refusal` names the line of a refusal at 5xx a retry cannot clear, and the
    platform default the line of a failure nothing classifies. Neither logs, so the platform
    writes each once, with the failure's traceback."""
    with caplog.at_level(logging.DEBUG):
        response = _client().get(path)

    assert response.status_code == status, response.text
    (record,) = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert (record.name, record.levelno, record.args) == (
        "dfo_data_tools.platform.web.app",
        logging.ERROR,
        args,
    )
    assert record.exc_info is not None and record.exc_info[0] is raised


def test_a_path_binding_covers_every_method_and_refuses_an_unrouted_path() -> None:
    router = APIRouter()

    @router.get("/api/t/a")
    @router.post("/api/t/a")
    async def route_a() -> None:
        return None

    assert path_registry_endpoints(router, {"/api/t/a": "t.a"}) == {
        ("GET", "/api/t/a"): "t.a",
        ("POST", "/api/t/a"): "t.a",
    }
    with pytest.raises(ValueError, match="/api/t/missing"):
        path_registry_endpoints(router, {"/api/t/missing": "t.a"})


def test_two_methods_on_one_path_serve_their_own_endpoints() -> None:
    assert _client().post("/api/t/a").status_code == 501


def test_a_registry_endpoint_naming_no_route_is_refused() -> None:
    with pytest.raises(SurfaceConfigurationError):
        _client(registry_endpoints={("GET", "/api/t/missing"): "t.a"})


@pytest.mark.parametrize(
    ("statuses", "endpoint", "expected"),
    [
        pytest.param(_STATUSES, "t.b", 501, id="the-bound-endpoints-status"),
        pytest.param({"t.a": frozenset({410})}, "t.b", LookupError, id="unmapped-on-the-bound"),
        pytest.param({"t.a": frozenset({410})}, None, 410, id="unbound-one-status"),
        pytest.param(_STATUSES, None, LookupError, id="unbound-two-statuses"),
        pytest.param(
            {"t.a": frozenset({500}), "v2": frozenset({409})},
            None,
            500,
            id="unbound-leaves-out-v2",
        ),
        pytest.param({"t.a": frozenset({410, 422})}, "t.a", LookupError, id="two-on-endpoint"),
        pytest.param({}, "t.a", LookupError, id="unmapped"),
    ],
)
def test_registered_status_reads_the_bound_endpoint_or_unbound_the_one_status_overall(
    monkeypatch: pytest.MonkeyPatch,
    statuses: dict[str, frozenset[int]],
    endpoint: str | None,
    expected: int | type[Exception],
) -> None:
    monkeypatch.setattr(codes, "problem_statuses", lambda _code: statuses)

    with bound_registry_endpoint(endpoint):
        if isinstance(expected, int):
            assert registered_status(_CODE) == expected
        else:
            with pytest.raises(expected):
                registered_status(_CODE)


def _v1_statuses_beside_another_v2_one() -> dict[str, int]:
    """Each registry code with one status off `V2_ENDPOINT` and another on it, and that one."""
    found = {}
    for entry in REGISTRY:
        by_endpoint = codes.problem_statuses(entry.code)
        v1 = frozenset().union(
            *(s for endpoint, s in by_endpoint.items() if endpoint != codes.V2_ENDPOINT)
        )
        v2 = by_endpoint.get(codes.V2_ENDPOINT, frozenset())
        if len(v1) == 1 and v2 - v1:
            (found[entry.code],) = v1
    return found


_V1_BESIDE_V2 = _v1_statuses_beside_another_v2_one()


def test_some_v1_code_has_another_status_on_v2() -> None:
    assert "identity_quarantined" in _V1_BESIDE_V2


@pytest.mark.parametrize(("code", "status"), sorted(_V1_BESIDE_V2.items()))
def test_registered_status_unbound_reads_a_v1_code_at_its_v1_status_beside_its_v2_one(
    code: str, status: int
) -> None:
    """Each code's `v2` mapping carries another status, which an unbound lookup leaves out."""
    with bound_registry_endpoint(None):
        assert registered_status(code) == status


def _state_endpoint(spec: ProblemSpec) -> ProblemSpec:
    """Writes the endpoint bound while `finish` runs into a member the body carries."""
    return spec._replace(detail=f"bound:{codes.bound_endpoint()}")


@pytest.mark.parametrize(
    ("path", "stated"),
    [
        pytest.param("/api/t/a", "bound:t.a", id="classified"),
        pytest.param("/api/t/a/admitted", "bound:t.a", id="admission"),
        pytest.param("/api/t/boom", "bound:None", id="platform-default"),
        pytest.param("/api/t/nowhere", "bound:None", id="routing-404"),
    ],
)
def test_finish_runs_on_every_refusal_the_surface_answers(path: str, stated: str) -> None:
    """`finish` decides a member for each refusal, the platform's default included, with the
    route's registry endpoint bound."""
    response = _client(finish=_state_endpoint).get(path)

    assert response.json()["detail"] == stated


def test_finish_runs_on_the_platforms_answer_to_an_unregistered_code() -> None:
    """A surface code its catalogue lacks renders the platform's `internal_error`, which
    `finish` decides too."""

    def classify(exc: BaseException) -> ProblemSpec | None:
        return ProblemSpec(status=500, code="no_such_code", retryable=False)

    response = _client(classify=classify, finish=_state_endpoint).get("/api/t/a")

    body = response.json()
    assert (body["code"], body["detail"]) == ("internal_error", "bound:t.a")


def _finish_raises(spec: ProblemSpec) -> ProblemSpec:
    raise KeyError(spec.code)


def test_a_finish_that_raises_renders_the_refusal_as_classified(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        response = _client(finish=_finish_raises).get("/api/t/a")

    assert (response.status_code, response.json()["code"]) == (422, _CODE)
    assert "retry_mode" not in response.json()
    assert any("finish() raised" in record.getMessage() for record in caplog.records)
