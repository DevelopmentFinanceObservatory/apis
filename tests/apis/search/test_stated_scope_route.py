"""Stated-scope interpretation and the protected native read."""

import inspect

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.runtime.config import PrincipalSettings
from dfo_apis.search.models.stated_scope import STATED_SCOPE_MAX_TEXTS, StatedScopeRequest
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.v2.mount import RequestLine
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.search import STATED_SCOPE_PATH, scope_router
from search.engine.stated_scopes import read_scopes


def test_scope_read_preserves_order_and_interprets_words():
    body = StatedScopeRequest(texts=["total US ODA", "net bilateral ODA"])
    readings = read_scopes(body).readings
    assert [(r.total, r.mentions, r.sums_providers) for r in readings] == [
        (True, [], False),
        (False, ["provider:bilateral"], False),
    ]
    assert [(entry.axis, entry.option_id) for entry in readings[1].entries] == [
        ("measure_basis", "measure_basis:net"),
        ("provider", "provider:bilateral"),
    ]
    assert not inspect.iscoroutinefunction(read_scopes)


def test_scope_read_enforces_the_text_limits():
    with pytest.raises(ValidationError):
        StatedScopeRequest(texts=["x"] * (STATED_SCOPE_MAX_TEXTS + 1))
    with pytest.raises(EngineInputError) as error:
        read_scopes(StatedScopeRequest(texts=["x" * (settings().max_query_chars + 1)]))
    assert error.value.code == "request_invalid"
    assert error.value.pointer == "/texts/0"


def test_native_scope_route_requires_the_publish_grant_and_returns_the_read():
    principals = Principals.resolve(
        settings=PrincipalSettings(first_party_principal="ai-secret", verify_principal="other")
    )
    app = FastAPI()
    install_problem_handlers(app)
    app.add_middleware(RequestLine, runtime=RuntimeCell())
    app.include_router(scope_router(lambda: principals))
    body = {"texts": ["total US ODA", "net bilateral ODA"]}
    with TestClient(app, raise_server_exceptions=False) as client:
        missing = client.post(STATED_SCOPE_PATH, json=body)
        forbidden = client.post(STATED_SCOPE_PATH, json=body, headers={"x-dfo-principal": "other"})
        served = client.post(STATED_SCOPE_PATH, json=body, headers={"x-dfo-principal": "ai-secret"})
    assert missing.status_code == 401
    assert forbidden.status_code == 403
    assert served.status_code == 200, served.text
    assert served.headers["cache-control"] == "no-store"
    assert [(r["total"], r["mentions"]) for r in served.json()["readings"]] == [
        (True, []),
        (False, ["flow_scope:bilateral"]),
    ]
    assert [(e["axis"], e["option_id"]) for e in served.json()["readings"][1]["entries"]] == [
        ("measure_basis", "measure_basis:net"),
        ("flow_scope", "flow_scope:bilateral"),
    ]
