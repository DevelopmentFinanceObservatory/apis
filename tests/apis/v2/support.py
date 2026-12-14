"""The contract document as the repository holds it, read independently of the packaged copy."""

import functools
from pathlib import Path
from typing import Any

import yaml

CONTRACT = Path(__file__).resolve().parents[3] / "contract" / "v2" / "openapi.yaml"


@functools.cache
def contract() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
