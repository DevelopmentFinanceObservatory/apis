"""Shared helpers for the answer projection tests: the contract validator and a context."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import jsonschema
import pytest

from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.projection import ProjectionContext
from tests.apis.v2.support import STRICT_CONTRACT

RELEASE = "9f2c5e1a7b3d48e6a0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3"
CONTEXT = ProjectionContext(
    release=RELEASE, as_of=date(2026, 12, 14), route_auto=0.6, route_offer=0.3
)


def _validator(schema: str) -> jsonschema.Draft202012Validator:
    """A validator for `schema` in the strict document, where a member the contract does not
    declare fails."""
    document = json.loads(STRICT_CONTRACT.read_text(encoding="utf-8"))
    root = {"$ref": f"#/components/schemas/{schema}", "components": document["components"]}
    return jsonschema.Draft202012Validator(
        root, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )


ANSWER = _validator("Answer")


def schema_errors(answer: dict[str, Any]) -> list[str]:
    """Every way `answer` breaks the strict contract's `Answer` schema."""
    return [
        f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in ANSWER.iter_errors(answer)
    ]


@pytest.fixture
def unchecked_edits() -> Iterator[None]:
    """Edits applied alone (`edit_checks.unchecked`), for tests that call the projection or an
    edit producer directly, outside a route's `checking` scope."""
    with edit_checks.unchecked():
        yield
