"""Static checks on where route 4's refusals take their codes and actions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import dfo_apis.v2.answer

_ANSWER = Path(dfo_apis.v2.answer.__file__).parent


def _literal_actions(tree: ast.AST) -> list[int]:
    """The lines of `tree` that write a string constant as a refusal's `action`: a dict
    display's `"action"` key, a `dict(action=...)` keyword, or a `[...]["action"] = ...`
    assignment."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            lines += [
                value.lineno
                for key, value in zip(node.keys, node.values, strict=True)
                if isinstance(key, ast.Constant)
                and key.value == "action"
                and isinstance(value, ast.Constant)
                and isinstance(value.value, str)
            ]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
        ):
            lines += [
                kw.value.lineno
                for kw in node.keywords
                if kw.arg == "action" and isinstance(kw.value, ast.Constant)
            ]
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            lines += [
                node.lineno
                for target in node.targets
                if isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "action"
            ]
    return lines


@pytest.mark.parametrize("path", sorted(_ANSWER.glob("*.py")), ids=lambda p: p.name)
def test_no_answer_module_writes_a_literal_refusal_action(path: Path) -> None:
    """Every refusal action comes from the contract's code registry (`contract.code_rules`)."""
    assert _literal_actions(ast.parse(path.read_text())) == []


@pytest.mark.parametrize(
    "source",
    [
        '{"code": "x", "action": "stop"}',
        'dict(code="x", action="fix")',
        'refusal["action"] = "retry"',
    ],
)
def test_the_sweep_finds_each_form_of_literal_action(source: str) -> None:
    assert _literal_actions(ast.parse(source)) == [1]
