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


_SRC = Path(dfo_apis.__file__).parents[1]

_UNSUPPORTED_SITES = {
    "Unsupported": ("code", None),
    "UnsupportedDraft": ("code", 0),
    "UnsupportedMaterialise": ("code", 0),
    "build_unsupported_part": ("code", 0),
    "_unsupported": ("code", 1),
    "_unsupported_region": ("code", 1),
}
"""Each call that states an unsupported part's code, with the keyword and position of the
code argument."""

_PASSED_ON = {
    # A wrapper's own `code` parameter: its callers are sites above.
    ("search/engine/assemble.py", "code"),
    ("search/engine/region/phase_shared.py", "code"),
    ("search/engine/region/promote_materialise.py", "code"),
    # An `Unsupported` an earlier site built.
    ("search/engine/conjoin.py", "region.unsupported.code"),
    # An `UnsupportedDraft`, then the `UnsupportedMaterialise` built from it.
    ("search/engine/region/materialise_step.py", "mat_result.code"),
    ("search/engine/region/phase_answer.py", "mat_result.code"),
    ("search/engine/region/phase_place_materialise.py", "outcome.code"),
    ("search/engine/region/promote_materialise.py", "outcome.code"),
    # `UnitRequestUnsupported.code`, a `Literal` checked below.
    ("search/engine/region/phase_place_materialise.py", "unit_outcome.code"),
    # A version 1 resubmit placeholder's posted code, which route 4 never sends.
    ("search/engine/entry/dataset_resubmit.py", "entry.code"),
}
"""The code arguments that pass on a code some other site states, by file and expression."""


def _unsupported_codes() -> list[tuple[str, int, str]]:
    """The file, line and code argument of every call in `src` that states an unsupported
    part's code, the argument as source text."""
    found = []
    for path in sorted(_SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name not in _UNSUPPORTED_SITES:
                continue
            keyword, position = _UNSUPPORTED_SITES[name]
            arg = next((kw.value for kw in node.keywords if kw.arg == keyword), None)
            if arg is None and position is not None and len(node.args) > position:
                arg = node.args[position]
            assert arg is not None, f"{path}:{node.lineno} states no code"
            found.append((path.relative_to(_SRC).as_posix(), node.lineno, ast.unparse(arg)))
    return found


def test_every_unsupported_code_a_route_4_answer_can_carry_is_a_route_refusal_code() -> None:
    """`projection._action` reads the registry action of each unsupported part's code, so a
    code route 4 does not list would answer 500. Every code an unsupported part is built
    with is a string the route lists, or passes on a code another site states."""
    from typing import get_args, get_type_hints

    from dfo_apis.search.reading.words.unit_text import UnitRequestUnsupported
    from dfo_apis.v2 import contract

    listed = frozenset(
        contract.document()["paths"]["/v2/search/resolve"]["post"]["x-refusal-codes"]
    )
    sites = _unsupported_codes()
    literal = {(f, line, code) for f, line, code in sites if code.startswith(("'", '"'))}
    assert {(f, code) for f, _, code in sites} - {(f, c) for f, _, c in literal} <= _PASSED_ON
    assert {ast.literal_eval(code) for _, _, code in literal} <= listed
    assert set(get_args(get_type_hints(UnitRequestUnsupported)["code"])) <= listed
    assert {f for f, _, _ in sites} >= {f for f, _ in _PASSED_ON}
