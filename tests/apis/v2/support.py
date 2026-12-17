"""The contract document as the repository holds it, read independently of the packaged copy."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jsonschema
import yaml

if TYPE_CHECKING:
    from dfo_apis.v2.edit_checks import EditChecks

CONTRACT = Path(__file__).resolve().parents[3] / "contract" / "v2" / "openapi.yaml"


@functools.cache
def contract() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))


@functools.cache
def _validator(schema_name: str) -> jsonschema.Draft202012Validator:
    schema = {
        "$ref": f"#/components/schemas/{schema_name}",
        "components": contract()["components"],
    }
    return jsonschema.Draft202012Validator(schema)


def schema_errors(schema_name: str, body: object) -> list[str]:
    """Where `body` breaks the contract schema `schema_name`, one line per error."""
    errors = sorted(_validator(schema_name).iter_errors(body), key=str)
    return [f"{list(error.absolute_path)}: {error.message}" for error in errors]


def fake_graph_checks(graph: Any = None) -> Callable[[], EditChecks]:
    """The edit checks a test's `/v2` app passes as `build_v2_app(edit_checks=...)`: route 5's
    checks (`edit_checks.edit_checks`) over the bound release's code index and `graph`, a
    `FakeGraph`, empty when omitted. Each call reads the index the test has bound then."""
    from dfo_apis.v2.edit_checks import edit_checks
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from tests.fixtures import FakeGraph

    read = FakeGraph() if graph is None else graph
    return lambda: edit_checks(code_index=get_index(), graph=read)
