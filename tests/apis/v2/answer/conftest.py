"""Shared helpers for the answer projection tests: the contract validator and a context."""

from __future__ import annotations

from datetime import date
from typing import Any

import jsonschema
import pytest

from dfo_apis.search.models.doors.request import ParsedInput, RawTextInput
from dfo_apis.v2 import contract
from dfo_apis.v2.answer import request_map
from dfo_apis.v2.answer.projection import ProjectionContext

RELEASE = "9f2c5e1a7b3d48e6a0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3"
CONTEXT = ProjectionContext(
    release=RELEASE, as_of=date(2026, 12, 14), route_auto=0.6, route_offer=0.3
)


def _validator(schema: str) -> jsonschema.Draft202012Validator:
    document = contract.document()
    root = {"$ref": f"#/components/schemas/{schema}", "components": document["components"]}
    return jsonschema.Draft202012Validator(
        root, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )


ANSWER = _validator("Answer")


def schema_errors(answer: dict[str, Any]) -> list[str]:
    """Every way `answer` breaks the packaged contract's `Answer` schema."""
    return [
        f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in ANSWER.iter_errors(answer)
    ]


def _ask_body(request: ParsedInput | RawTextInput) -> dict[str, Any]:
    """A stand-in for the request mapper: the parts of a parsed re-ask as their text."""
    if isinstance(request, RawTextInput):
        return {"question": request.query}
    return {"parts": [{"text": part.variable_text or ""} for part in request.parts]}


@pytest.fixture(autouse=True)
def _request_mapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for `request_map.ask_body` while the request mapper is a stub."""
    try:
        request_map.ask_body(RawTextInput(query="aid to Kenya"))
    except NotImplementedError:
        monkeypatch.setattr(request_map, "ask_body", _ask_body)
