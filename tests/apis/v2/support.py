"""The contract document as the repository holds it, read independently of the packaged copy."""

import functools
from pathlib import Path
from typing import Any

import jsonschema
import yaml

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
