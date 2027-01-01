"""The packaged contract files, read from package data."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

# Each names a file of vectors under `rules/`.
RULES = (
    "key-format",
    "credentials-path",
    "cache-dir",
    "credentials-file",
    "key-lookup",
    "base-url",
    "timeout-and-retries",
    "reading-order",
    "client-identity",
    "role-keys",
    "output-digest",
    "output-comparison",
    "operation-outputs",
)


def contract_dir() -> Path:
    return Path(str(resources.files("dfo_client_contract")))


def _load(relative: str) -> Any:
    return json.loads((contract_dir() / relative).read_text(encoding="utf-8"))


def _records(directory: str) -> list[dict[str, Any]]:
    paths = sorted((contract_dir() / directory).glob("*.json"))
    if not paths:
        raise RuntimeError(f"no records found under dfo_client_contract/{directory}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def actions() -> dict[str, Any]:
    return _load("actions.json")


def actions_schema() -> dict[str, Any]:
    return _load("actions.schema.json")


def client_codes() -> dict[str, Any]:
    return _load("client-codes.json")


def client_codes_schema() -> dict[str, Any]:
    return _load("client-codes.schema.json")


def proxy_codes() -> dict[str, Any]:
    return _load("proxy-codes.json")


def proxy_codes_schema() -> dict[str, Any]:
    return _load("proxy-codes.schema.json")


def route_tombstones() -> dict[str, Any]:
    return _load("route-tombstones.json")


def route_tombstones_schema() -> dict[str, Any]:
    return _load("route-tombstones.schema.json")


def warning_codes() -> dict[str, Any]:
    return _load("warning-codes.json")


def warning_codes_schema() -> dict[str, Any]:
    return _load("warning-codes.schema.json")


def dataset_ref_schema() -> dict[str, Any]:
    return _load("dataset-ref.schema.json")


def stored_versions_schema() -> dict[str, Any]:
    return _load("stored-versions.schema.json")


def saved_file_schema() -> dict[str, Any]:
    return _load("saved-file.schema.json")


def provenance_schema() -> dict[str, Any]:
    return _load("provenance.schema.json")


def rules_schema() -> dict[str, Any]:
    return _load("rules/rules.schema.json")


def ref_examples() -> list[dict[str, Any]]:
    """Sorted by file name. Raises RuntimeError when none is installed."""
    return _records("refs")


def saved_file_examples() -> list[dict[str, Any]]:
    """Sorted by file name. Raises RuntimeError when none is installed."""
    return _records("saved-files")


def provenance_examples() -> list[dict[str, Any]]:
    """Sorted by file name. Raises RuntimeError when none is installed."""
    return _records("provenance")


def rule(name: str) -> dict[str, Any]:
    """Raises ValueError when `name` is not in `RULES`."""
    if name not in RULES:
        raise ValueError(f"unknown rule {name!r}; expected one of {RULES}")
    return _load(f"rules/{name}.json")
