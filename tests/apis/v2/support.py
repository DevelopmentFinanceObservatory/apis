"""The contract document as the repository holds it, read independently of the packaged copy."""

from __future__ import annotations

import functools
import json
import secrets
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
import jsonschema
import yaml
from fastapi.testclient import TestClient

from dfo_apis.stores.database.stored_facts import (
    BUILD,
    CALCULATION_RULES,
    FACTS_FORMAT,
    BuildFacts,
    build_facts,
)

if TYPE_CHECKING:
    from dfo_apis.v2.edit_checks import EditChecks

WITH_V1 = False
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


def facts_of(
    *, build: BuildFacts | None = None, rules: int = CALCULATION_RULES, **members: object
) -> dict[str, Any]:
    """The facts of a version as a row stores them, made under the build `rules`, with only the
    `members` a test needs. Each call gives a version rows of its own unless it states their
    `rows_sha256`, which a stored row always has."""
    stated = (build or BuildFacts()).model_copy(update={"rules": rules})
    members.setdefault("rows_sha256", secrets.token_hex(32))
    return {"facts_format": FACTS_FORMAT, **members, BUILD: stated.document}


@functools.cache
def _stored_validator() -> jsonschema.Draft202012Validator:
    """The stored form of a version's facts: the members that the strict contract declares for a
    version and a build writes, its files as sizes and digests, and `build`."""
    base = "#/components/schemas/VersionFactsBase/properties/"
    written = ("data_built_at", "release", "title", "sentence", "rows_sha256", "coverage", "series")
    written += ("series_total", "unit", "preview", "citation", "dimensions", "warnings")
    written += ("party_totals_left_out", "amounts_unit")
    components = _strict_contract()["components"]
    # A route adds `end_is_latest` as it reads an entry (`dfo_apis.v2.latest_ends`).
    entry = dict(components["schemas"]["OneYearMembers"])
    entry["properties"] = {k: v for k, v in entry["properties"].items() if k != "end_is_latest"}
    entry["required"] = [each for each in entry["required"] if each != "end_is_latest"]
    digest = {
        "type": "object",
        "additionalProperties": False,
        "required": ["bytes", "sha256"],
        "properties": {"bytes": {"type": "integer", "minimum": 0}, "sha256": {"type": "string"}},
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            *("facts_format", "rows_sha256", "coverage", "series", "series_total", "files"),
            BUILD,
        ],
        "properties": {
            "facts_format": {"const": FACTS_FORMAT},
            **{name: {"$ref": base + name} for name in written},
            "one_year_members": {"type": ["array", "null"], "items": entry},
            "files": {
                "type": "object",
                "additionalProperties": False,
                "required": ["csv", "parquet"],
                "properties": {"csv": digest, "parquet": digest},
            },
            BUILD: {"type": "object"},
        },
        "components": components,
    }
    return jsonschema.Draft202012Validator(schema)


def stored_facts_errors(stored: Mapping[str, Any]) -> list[str]:
    """Where the facts a version row holds are not in the stored form (`stored_facts`), one line
    per error. `build` is in it where reading it and writing it again changes nothing."""
    found = sorted(_stored_validator().iter_errors(stored), key=str)
    errors = [f"{list(error.absolute_path)}: {error.message}" for error in found]
    if not errors and (again := build_facts(stored).document) != stored[BUILD]:
        errors.append(f"build: {stored[BUILD]} reads as {again}")
    return errors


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
