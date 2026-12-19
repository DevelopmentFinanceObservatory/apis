"""The contract document as the repository holds it, read independently of the packaged copy."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
import jsonschema
import yaml
from fastapi.testclient import TestClient

if TYPE_CHECKING:
    from dfo_apis.v2.edit_checks import EditChecks

CONTRACT = Path(__file__).resolve().parents[3] / "contract" / "v2" / "openapi.yaml"
# The document with every response-only schema closed, so a member the contract does not
# declare fails a check.
STRICT_CONTRACT = CONTRACT.with_name("openapi.strict.json")


@functools.cache
def contract() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))


@functools.cache
def _strict_contract() -> dict[str, Any]:
    return json.loads(STRICT_CONTRACT.read_text(encoding="utf-8"))


@functools.cache
def _validator(schema_name: str) -> jsonschema.Draft202012Validator:
    schema = {
        "$ref": f"#/components/schemas/{schema_name}",
        "components": _strict_contract()["components"],
    }
    return jsonschema.Draft202012Validator(schema)


def schema_errors(schema_name: str, body: object) -> list[str]:
    """Where `body` breaks the strict contract schema `schema_name`, one line per error."""
    errors = sorted(_validator(schema_name).iter_errors(body), key=str)
    return [f"{list(error.absolute_path)}: {error.message}" for error in errors]


class ComponentClient(TestClient):
    """Sends each component create under a new `Idempotency-Key`, unless the test names one."""

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        if url == "/v2/components":
            headers = kwargs.get("headers") or {}
            kwargs["headers"] = {"Idempotency-Key": uuid4().hex, **headers}
        return super().post(url, **kwargs)


def fake_graph_checks(graph: Any = None) -> Callable[[], EditChecks]:
    """The edit checks a test's `/v2` app passes as `build_v2_app(edit_checks=...)`: route 5's
    checks (`edit_checks.edit_checks`) over the bound release's code index and `graph`, a
    `FakeGraph`, empty when omitted. Each call reads the index the test has bound then."""
    from dfo_apis.v2.edit_checks import edit_checks
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from tests.fixtures import FakeGraph

    read = FakeGraph() if graph is None else graph
    return lambda: edit_checks(code_index=get_index(), graph=read)
