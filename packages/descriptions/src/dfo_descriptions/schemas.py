"""The packaged schemas and operation list, read from package data."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any


def schema_dir() -> Path:
    return Path(str(resources.files("dfo_descriptions").joinpath("schemas")))


def _load(name: str) -> dict[str, Any]:
    return json.loads((schema_dir() / name).read_text(encoding="utf-8"))


def steps_schema() -> dict[str, Any]:
    return _load("steps.schema.json")


def description_schema() -> dict[str, Any]:
    return _load("description.schema.json")


def operations() -> dict[str, Any]:
    return _load("operations.json")


def operations_schema() -> dict[str, Any]:
    return _load("operations.schema.json")
