from __future__ import annotations

import ast
import asyncio
import copy
import dataclasses
import inspect
import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from typing import cast

import pytest
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from dfo_apis.search.runtime.config import settings
from dfo_data_tools.platform.telemetry.trace import current as _trace_current
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.web.version import (
    PLATFORM_CAPABILITY_VERSION,
    compute_platform_capability_version,
)
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE
from dfo_data_tools.platform.wire.problem import ProblemDetails, ProblemSpec
from dfo_data_tools.platform.wire.validation import validation_problem


def test_platform_capability_version_is_pinned():
    """A change to the platform wire contract requires updating the pinned token."""
    # The digest includes the `cause` extension.
    assert PLATFORM_CAPABILITY_VERSION == "plat_7d57e3a5f71e2943"
    assert PLATFORM_CAPABILITY_VERSION.startswith("plat_")
    assert settings().capability_version != PLATFORM_CAPABILITY_VERSION


def test_platform_capability_version_is_stable_across_processes():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dfo_data_tools.platform.web.version import compute_platform_capability_version; "
            "print(compute_platform_capability_version())",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "12345"},
        check=True,
    )
    assert result.stdout.strip() == compute_platform_capability_version()


def test_importing_version_leaves_no_trace_id_bound():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import dfo_data_tools.platform.web.version\n"
            "from dfo_data_tools.platform.telemetry.trace import current\n"
            "print(current.get())\n",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "None"


def test_no_trace_id_bound_after_calling_compute_directly():
    token = _trace_current.set(None)
    try:
        compute_platform_capability_version()
        compute_platform_capability_version()
        assert _trace_current.get() is None
    finally:
        _trace_current.reset(token)


def test_digest_moves_when_a_status_code_entry_changes():
    baseline = compute_platform_capability_version()
    perturbed_policy = copy.deepcopy(refusal.as_canonical_data())
    status_code_map = cast(dict[str, str], perturbed_policy["status_code_map"])
    status_code_map["404"] = "something_else"
    perturbed = compute_platform_capability_version(refusal_policy=perturbed_policy)
    assert perturbed != baseline


def test_digest_moves_when_a_retryable_value_flips():
    baseline = compute_platform_capability_version()
    perturbed_policy = copy.deepcopy(refusal.as_canonical_data())
    timeout_default = cast(dict[str, object], perturbed_policy["timeout_default"])
    timeout_default["retryable"] = False
    perturbed = compute_platform_capability_version(refusal_policy=perturbed_policy)
    assert perturbed != baseline


def test_digest_moves_when_a_catalogue_entry_title_changes():
    baseline = compute_platform_capability_version()
    perturbed_codes = dict(PLATFORM_CODE_CATALOGUE)
    title, detail = perturbed_codes["internal_error"]
    perturbed_codes["internal_error"] = (f"{title} (reworded)", detail)
    perturbed = compute_platform_capability_version(platform_codes=perturbed_codes)
    assert perturbed != baseline


def test_digest_is_unaffected_by_a_reworded_field_description():
    """Rewording a description must not move the wire digest."""
    baseline = compute_platform_capability_version()
    reworded_schema = copy.deepcopy(ProblemDetails.model_json_schema())
    reworded_schema["properties"]["detail"]["description"] = "a totally different description"
    perturbed = compute_platform_capability_version(problem_details_schema=reworded_schema)
    assert perturbed == baseline


def test_digest_moves_when_the_title_field_is_retyped():
    """`title` is also an annotation keyword; retyping the field must still move the digest."""
    baseline = compute_platform_capability_version()
    retyped_schema = copy.deepcopy(ProblemDetails.model_json_schema())
    retyped_schema["properties"]["title"] = {"type": "integer"}
    perturbed = compute_platform_capability_version(problem_details_schema=retyped_schema)
    assert perturbed != baseline


def test_digest_moves_when_the_code_not_found_refusal_status_changes():
    baseline = compute_platform_capability_version()
    perturbed_policy = copy.deepcopy(refusal.as_canonical_data())
    code_not_found_default = cast(dict[str, object], perturbed_policy["code_not_found_default"])
    code_not_found_default["status"] = 400
    perturbed = compute_platform_capability_version(refusal_policy=perturbed_policy)
    assert perturbed != baseline


def test_digest_moves_when_code_for_status_logic_changes(monkeypatch):
    baseline = compute_platform_capability_version()
    monkeypatch.setattr(refusal, "code_for_status", lambda status: "internal_error")
    perturbed = compute_platform_capability_version()
    assert perturbed != baseline


def test_digest_moves_when_render_timeout_refusal_logic_changes(monkeypatch):
    baseline = compute_platform_capability_version()

    def _different_timeout_refusal():
        return ProblemSpec(status=504, code="timeout", retryable=False)

    monkeypatch.setattr(refusal, "render_timeout_refusal", _different_timeout_refusal)
    perturbed = compute_platform_capability_version()
    assert perturbed != baseline


def test_digest_moves_when_render_http_exception_refusal_detail_handling_changes(monkeypatch):
    baseline = compute_platform_capability_version()

    def _always_none_detail(*, status, detail, headers):
        return ProblemSpec(
            status=status,
            code=refusal.code_for_status(status),
            detail=None,
            retryable=refusal.HTTP_EXCEPTION_DEFAULT_RETRYABLE,
            headers=headers,
        )

    monkeypatch.setattr(refusal, "render_http_exception_refusal", _always_none_detail)
    perturbed = compute_platform_capability_version()
    assert perturbed != baseline


def test_digest_moves_when_a_default_exemplar_is_added(monkeypatch):
    baseline = compute_platform_capability_version()
    monkeypatch.setattr(
        refusal,
        "DEFAULT_EXEMPLARS",
        (
            *refusal.DEFAULT_EXEMPLARS,
            StarletteHTTPException(status_code=418, detail=None, headers=None),
        ),
    )
    perturbed = compute_platform_capability_version()
    assert perturbed != baseline


def test_computing_the_token_emits_no_refusal_logger_records(caplog):
    caplog.set_level(logging.DEBUG, logger=refusal.__name__)
    compute_platform_capability_version()
    assert [r for r in caplog.records if r.name == refusal.__name__] == []


def test_refusal_logger_level_restored_after_a_normal_recompute():
    refusal_logger = logging.getLogger(refusal.__name__)
    prior_level = refusal_logger.level
    compute_platform_capability_version()
    assert refusal_logger.level == prior_level


def test_refusal_logger_level_restored_to_notset_after_a_normal_recompute():
    refusal_logger = logging.getLogger(refusal.__name__)
    refusal_logger.setLevel(logging.NOTSET)
    compute_platform_capability_version()
    assert refusal_logger.level == logging.NOTSET


def test_refusal_logger_level_restored_after_an_exemplar_render_raises(monkeypatch):
    refusal_logger = logging.getLogger(refusal.__name__)
    prior_level = refusal_logger.level

    def _raise(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(refusal, "render_timeout_refusal", _raise)
    with pytest.raises(RuntimeError, match="boom"):
        compute_platform_capability_version()
    assert refusal_logger.level == prior_level


def test_every_default_exception_type_has_a_matching_default_exemplar():
    for exception_type in refusal.DEFAULT_EXCEPTION_TYPES:
        assert any(isinstance(exemplar, exception_type) for exemplar in refusal.DEFAULT_EXEMPLARS)


def test_every_default_exemplar_matches_a_declared_default_exception_type():
    for exemplar in refusal.DEFAULT_EXEMPLARS:
        if isinstance(exemplar, refusal.DEFAULT_EXCEPTION_TYPES):
            continue
        # `RuntimeError` stands for the catch-all branch.
        assert type(exemplar) is RuntimeError


def _isinstance_checked_types(func) -> set[type]:
    tree = ast.parse(inspect.getsource(func))
    checked: set[type] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) == 2
        ):
            expr = ast.fix_missing_locations(ast.Expression(node.args[1]))
            checked.add(eval(compile(expr, "<isinstance-arg>", "eval"), vars(refusal)))
    return checked


def test_default_exception_types_matches_default_problems_real_source():
    assert _isinstance_checked_types(refusal.default_problem) == set(
        refusal.DEFAULT_EXCEPTION_TYPES
    )


def test_digest_moves_when_classify_default_branch_order_changes(monkeypatch):
    def _same_order(exc: BaseException) -> ProblemSpec:
        if isinstance(exc, RequestValidationError):
            return validation_problem(exc)
        if isinstance(exc, asyncio.TimeoutError):
            return refusal.render_timeout_refusal()
        if isinstance(exc, StarletteHTTPException):
            return refusal.render_http_exception_refusal(
                status=exc.status_code, detail=exc.detail, headers=exc.headers
            )
        return refusal.render_unhandled_refusal()

    def _reordered(exc: BaseException) -> ProblemSpec:
        if isinstance(exc, StarletteHTTPException):
            return refusal.render_http_exception_refusal(
                status=exc.status_code, detail=exc.detail, headers=exc.headers
            )
        if isinstance(exc, RequestValidationError):
            return validation_problem(exc)
        if isinstance(exc, asyncio.TimeoutError):
            return refusal.render_timeout_refusal()
        return refusal.render_unhandled_refusal()

    baseline = compute_platform_capability_version()
    monkeypatch.setattr(refusal, "classify_default", _same_order)
    assert compute_platform_capability_version() == baseline
    monkeypatch.setattr(refusal, "classify_default", _reordered)
    assert compute_platform_capability_version() != baseline


def _leaf_values(value: object) -> set[object]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        leaves: set[object] = set()
        for f in dataclasses.fields(value):
            leaves |= _leaf_values(getattr(value, f.name))
        return leaves
    if isinstance(value, Mapping):
        leaves = set()
        for key, val in value.items():
            leaves |= _leaf_values(key)
            leaves |= _leaf_values(val)
        return leaves
    if isinstance(value, list | tuple | set | frozenset):
        leaves = set()
        for item in value:
            leaves |= _leaf_values(item)
        return leaves
    return {value}


def _is_represented(leaf: object, canonical_leaves: set[object]) -> bool:
    if leaf in canonical_leaves:
        return True
    if isinstance(leaf, int) and not isinstance(leaf, bool):
        return str(leaf) in canonical_leaves
    return False


def test_every_public_refusal_constant_is_represented_in_canonical_data():
    """A constant missing from `as_canonical_data()` weakens the digest, so add it there rather than
    skip it.
    """
    canonical_leaves = _leaf_values(refusal.as_canonical_data())
    for name, value in vars(refusal).items():
        if name.startswith("_"):
            continue
        if inspect.ismodule(value) or inspect.isclass(value) or callable(value):
            continue
        if type(value).__module__ == "__future__":
            continue
        if name in {"DEFAULT_EXCEPTION_TYPES", "DEFAULT_EXEMPLARS"}:
            # version.py digests the exemplars' bodies, and other tests tie each exception type to
            # an exemplar.
            continue
        missing = {
            leaf for leaf in _leaf_values(value) if not _is_represented(leaf, canonical_leaves)
        }
        assert not missing, (
            f"dfo_data_tools.platform.web.refusal.{name}'s own value(s) {missing!r} do not appear "
            "anywhere inside as_canonical_data()'s output, so "
            "PLATFORM_CAPABILITY_VERSION would not move if this constant changed. "
            "Add it into as_canonical_data() rather than skipping it here."
        )
