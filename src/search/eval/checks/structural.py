"""``structural``: the response validates against the strict v2 contract of this checkout.

An answer validates as ``Answer`` in ``contract/v2/openapi.strict.json`` and a problem document
(``base.problem_code``) as ``Problem``. The contract is that of the checkout the driver runs
from, which is the head checkout in CI, so the check scores the head app against it and is n/a
on the base side (``ctx.side == "base"``). A driver run from another checkout scores the head
app against that checkout's contract.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from referencing import Registry, Resource

from search.eval.cases import Case
from search.eval.checks.base import (
    NA,
    PASS,
    Result,
    ScoreContext,
    fail,
    problem_code,
    register,
    unverifiable,
)


@lru_cache(maxsize=2)
def _native_validator(name: str) -> Validator:
    path = Path(__file__).resolve().parents[4] / "contract/v2/openapi.strict.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    registry = Registry().with_resource("urn:contract", Resource.opaque(document))
    return Draft202012Validator(
        {"$ref": f"urn:contract#/components/schemas/{name}"}, registry=registry
    )


@register("structural")
def structural(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """The head response validates: a problem document as one, any other body as an answer."""
    if ctx.side == "base":
        return NA
    try:
        validator = _native_validator("Problem" if problem_code(response) is not None else "Answer")
        error = next(iter(validator.iter_errors(response)), None)
    except (OSError, ValueError, KeyError) as exc:
        return unverifiable(f"native strict contract unavailable: {type(exc).__name__}")
    if error is not None:
        return fail(f"native strict contract: {error.json_path} ({error.validator})")
    return PASS
