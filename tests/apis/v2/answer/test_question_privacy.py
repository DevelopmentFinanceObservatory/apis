"""No line the service writes to its log quotes a question.

The offline `/v2` app answers questions that hold a marked word, under the loggers and levels
of `log-config.json` and the formatter it installs, and the test reads every line written."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from dfo_apis.v2.mount import mount_v2
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JsonFormatter
from dfo_data_tools.platform.web.app import Surface, create_app
from tests.apis.search.support._reading import target
from tests.apis.v2.answer import offline, recorded_questions
from tests.apis.v2.answer.recorded_questions import QuestionLLM

_MARK = "Zqxvmark"
_LOG_CONFIG = Path(__file__).parents[4] / "log-config.json"

_READINGS = {
    f"{_MARK} rate in Kenya": target(measures=[f"{_MARK} rate"], entities=["Kenya"]),
    f"agricultural land area in Kenya and {_MARK}": target(
        measures=["agricultural land area"], entities=["Kenya", _MARK]
    ),
    f"{_MARK}: agricultural land area in Kenya": target(
        measures=["agricultural land area"], entities=["Kenya"]
    ),
    f"what is {_MARK} doing": target("out_of_scope", entities=[_MARK]),
}


@pytest.fixture
def stored_log(monkeypatch: pytest.MonkeyPatch) -> Iterator[io.StringIO]:
    config = json.loads(_LOG_CONFIG.read_text(encoding="utf-8"))
    written = io.StringIO()
    handler = logging.StreamHandler(written)
    handler.setFormatter(JsonFormatter(project=None))
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.getLevelName(config["root"]["level"]))
    for name, logger in config["loggers"].items():
        monkeypatch.setattr(logging.getLogger(name), "level", logging.getLevelName(logger["level"]))
    root.manager._clear_cache()  # type: ignore[attr-defined]
    root.addHandler(handler)
    yield written
    root.removeHandler(handler)
    root.manager._clear_cache()  # type: ignore[attr-defined]


def _ask(question: str, *, accept: str) -> int:
    with offline.offline_app() as app:
        client = TestClient(app, raise_server_exceptions=False)
        return client.post(
            "/v2/search/resolve", json={"question": question}, headers={"accept": accept}
        ).status_code


def _assert_unquoted(log: io.StringIO) -> None:
    lines = log.getvalue().splitlines()
    assert any("resolve {" in json.loads(line)["message"] for line in lines)
    assert [line for line in lines if _MARK.casefold() in line.casefold()] == []


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
@pytest.mark.parametrize("question", _READINGS)
def test_an_answered_question_is_in_no_log_line(monkeypatch, stored_log, question, accept):
    monkeypatch.setitem(recorded_questions.READINGS, question, _READINGS[question])
    assert _ask(question, accept=accept) == 200
    _assert_unquoted(stored_log)


class _FailingLLM(QuestionLLM):
    """Fails each read with an error that quotes the prompt, as pydantic and model clients do."""

    async def generate_structured(self, *, prompt: str, system: str, schema: Any) -> Any:
        try:
            schema.model_validate({"kind": prompt})
        except ValueError as invalid:
            raise RuntimeError(f"the model refused {prompt!r}") from invalid


def test_a_question_whose_answer_fails_is_in_no_log_line(monkeypatch, stored_log):
    monkeypatch.setattr(offline, "QuestionLLM", _FailingLLM)
    assert _ask(f"{_MARK} rate in Kenya", accept="application/json") == 500
    failure = next(
        line
        for line in map(json.loads, stored_log.getvalue().splitlines())
        if line["severity"] == "ERROR"
    )
    assert "in generate_structured" in failure["message"]
    assert "builtins.RuntimeError" in failure["message"]
    _assert_unquoted(stored_log)


MARKED_REQUESTS = {
    "question": ("POST", "/v2/search/resolve", {}, {"question": f"{_MARK} rate in Kenya"}, 200),
    "invalid": ("POST", "/v2/search/resolve", {}, {"question": 7, "note": _MARK}, 400),
    "not-json": ("POST", "/v2/search/resolve", {"content-type": _MARK}, {"question": _MARK}, 415),
    "option-text": ("GET", f"/v2/datasets/spec2_none/options?axis={_MARK}", {}, None, 404),
    "undeclared": ("GET", f"/v2/datasets/spec2_none?{_MARK}={_MARK}", {}, None, 400),
    "query": ("GET", f"/v2/unknown?question={_MARK}", {}, None, 404),
}
"""Requests that hold the marked word, as method, path, headers, body and the status each answers."""


@pytest.mark.parametrize(
    ("method", "path", "headers", "body", "status"),
    [
        *MARKED_REQUESTS.values(),
        ("POST", "/v2/search/resolve", {"x-api-key": f"dfo_k_{_MARK}"}, {"question": "x"}, 400),
        ("GET", "/v2", {"authorization": f"Bearer dfo_k_{_MARK}"}, None, 200),
    ],
    ids=[*MARKED_REQUESTS, "x-api-key", "bearer-key"],
)
def test_the_whole_service_logs_no_question_body_query_or_key(
    monkeypatch, stored_log, method, path, headers, body, status
):
    """Through the platform's own layers, which log every request the public address takes."""
    question = f"{_MARK} rate in Kenya"
    monkeypatch.setitem(recorded_questions.READINGS, question, _READINGS[question])
    with offline.offline_app() as v2:
        other = Surface(
            name="t", prefix="/api/t", router=APIRouter(), capability_version="1", codes={}
        )
        app = create_app([other], caller_settings=CallerSettings())
        mount_v2(app, v2)
        client = TestClient(app, raise_server_exceptions=False)
        content = None if body is None else json.dumps(body)
        sent = {"content-type": "application/json", **headers}
        answered = client.request(method, path, content=content, headers=sent)
    assert answered.status_code == status, answered.text
    lines = stored_log.getvalue().splitlines()
    assert any(json.loads(line)["message"] == "request" for line in lines)
    assert [line for line in lines if _MARK.casefold() in line.casefold()] == []
