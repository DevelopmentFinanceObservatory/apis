"""The v2 contract as the package ships it.

`openapi.json` beside this module is `contract/v2/openapi.yaml` rendered as JSON
(`scripts/sync_v2_openapi.py`), read with `importlib.resources` because the runtime image
installs only the wheel. Route 2 serves its bytes, and the problem statuses and actions, the
cache headers and the request-check bounds are read from it, so the running code and the
published contract state the same numbers.
"""

from __future__ import annotations

import functools
import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

type Action = Literal["retry", "fix", "stop"]


@dataclass(frozen=True, slots=True)
class CodeRule:
    """One problem code's status and action, from the contract's `x-problem-registry`."""

    status: int
    action: Action


@functools.cache
def openapi_bytes() -> bytes:
    """The packaged contract document, as route 2 serves it."""
    return importlib.resources.files(__package__).joinpath("openapi.json").read_bytes()


@functools.cache
def document() -> Mapping[str, Any]:
    """The packaged contract document, parsed."""
    return json.loads(openapi_bytes())


@functools.cache
def code_rules() -> Mapping[str, CodeRule]:
    """Every problem code the contract registers, with its one status and action."""
    registry = document()["x-problem-registry"]
    return {
        code: CodeRule(status=entry["status"], action=entry["action"])
        for code, entry in registry.items()
        if isinstance(entry, dict)
    }


def input_bounds() -> Mapping[str, int]:
    """The contract's request bounds (`x-input-bounds`), such as `body_kib` and `json_depth`."""
    return {k: v for k, v in document()["x-input-bounds"].items() if isinstance(v, int)}


def minute_rates() -> Mapping[str, Mapping[str, int]]:
    """Each tier's per-minute rate of each class (`x-limits`), such as
    `minute_rates()["anonymous"]["build"]`. A class with no `minute` entry is left out."""
    return {
        tier: {
            name: entry["minute"]
            for name, entry in classes.items()
            if isinstance(entry, dict) and isinstance(entry.get("minute"), int)
        }
        for tier, classes in document()["x-limits"].items()
        if isinstance(classes, dict)
    }


def header_const(name: str) -> str:
    """The fixed value the contract gives the response header component `name`."""
    return document()["components"]["headers"][name]["schema"]["const"]
